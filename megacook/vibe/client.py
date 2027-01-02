"""Free-model routing and validated JSON calls for the vibe plan stages.

Stage output is JSON; a reply is accepted only after it passes the stage's
validator.  A rejected reply is sent back with its validation errors, up to
``max_rounds`` attempts, and the stage fails closed (``VibeError``) rather than
writing an unvalidated spec or DAG.
"""
from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request

from ..structured import strip_single_fence


class VibeError(RuntimeError):
    """The vibe plan stage could not produce a validated artifact."""


# ---------------------------------------------------------------------------
# Model routing — free models only, from the configured megacook providers.
# ---------------------------------------------------------------------------

VIBE_ROLES = ("intake", "spec", "dag")

# Directive routing (MEGACOOK VIBE-CODING UPGRADE): spec and DAG are written by
# DeepSeek V4.1 Flash (Go Plus) with Hy4 Flash as backup.  Both are listed
# first so they win as soon as the opencode-go provider is configured; when it
# is not, the strongest configured free models follow and the router's own
# failover still applies.  Only models that are configured, enabled and marked
# ``free = true`` in the validated config are ever candidates.
_SPEC_PREFS = [
    "opencode-go/deepseek-v4.1-flash",
    "opencode-go/hy4-flash",
    "cloudflare/@cf/openai/gpt-oss-20b",
    "gemini/gemini-3.5-flash-lite",
    "groq/openai/gpt-oss-120b",
    "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
    "openrouter/recursive/flint-v1.1:free",
    "openrouter/z-ai/glm-5.3:free",
    "groq/openai/gpt-oss-20b",
]

ROLE_PREFS = {
    "intake": list(_SPEC_PREFS),
    "spec": list(_SPEC_PREFS),
    "dag": list(_SPEC_PREFS),
}


# Provider/model names are printed in reports and sent to the router, so they
# must look like names: bounded, no whitespace/control characters.  A value
# that looks like a credential pasted into the wrong config field is refused
# outright rather than echoed or routed to.
_PROVIDER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9@][A-Za-z0-9@._:/+-]{0,199}$")
_SECRET_LIKE_PREFIXES = (
    "sk-", "sk_", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_",
    "akia", "xoxb-", "xoxp-", "xoxa-", "xoxs-", "-----",
)


def _secret_like(value: str) -> bool:
    return value.lower().startswith(_SECRET_LIKE_PREFIXES)


def _safe_provider_name(value) -> bool:
    return (isinstance(value, str) and bool(_PROVIDER_RE.match(value))
            and not _secret_like(value))


def _safe_model_id(value) -> bool:
    return (isinstance(value, str) and bool(_MODEL_ID_RE.match(value))
            and not _secret_like(value))


def _safe_model_key(value) -> bool:
    if not isinstance(value, str) or "/" not in value:
        return False
    provider, _, mid = value.partition("/")
    return _safe_provider_name(provider) and _safe_model_id(mid)


def _output_cap(model_cfg: dict) -> int:
    """Normalised ``max_output_tokens``: absent keeps the 2048 default, a
    present-but-malformed cap fails closed to 0 (never counts as roomy)."""
    if "max_output_tokens" not in model_cfg:
        return 2048
    value = model_cfg["max_output_tokens"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if isinstance(value, float) and not math.isfinite(value):
        return 0
    if value < 0:
        return 0
    # Clamp absurd caps (also keeps huge ints JSON/report friendly).
    return min(int(value), 100_000_000)


def available_free_models(cfg: dict) -> dict:
    """Configured, enabled, free model keys (``provider/model-id``) with their output cap.

    Fail-closed on malformed config: a non-dict config/providers/models, a
    non-boolean ``enabled``, ``free`` that is not exactly ``True``, or an
    unsafe provider/model name simply yields no candidate for that entry.
    Only the provider name, model id and output cap are ever copied out, so
    credentials elsewhere in the config cannot leak through this mapping.
    """
    out = {}
    if not isinstance(cfg, dict):
        return out
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        return out
    for pname, pcfg in providers.items():
        if not _safe_provider_name(pname) or not isinstance(pcfg, dict):
            continue
        if pcfg.get("enabled", True) is not True:
            continue
        models = pcfg.get("models")
        if not isinstance(models, (list, tuple)):
            continue
        for m in models:
            if not isinstance(m, dict) or m.get("free") is not True:
                continue
            if m.get("enabled", True) is not True:
                continue
            mid = m.get("id")
            if not _safe_model_id(mid):
                continue
            key = f"{pname}/{mid}"
            cap = _output_cap(m)
            if key in out:
                # Duplicate entries are ambiguous; keep the smallest cap so a
                # later duplicate cannot inflate the model's apparent room.
                cap = min(cap, out[key]["max_output_tokens"])
            out[key] = {"provider": pname, "id": mid, "max_output_tokens": cap}
    return out


# A complete spec or DAG JSON does not fit under this many output tokens; such
# models are tried only after the ones with room (the router clamps max_tokens
# to the model's supported cap, so an over-cap reply arrives truncated).
MIN_STAGE_OUTPUT_TOKENS = {"intake": 512, "spec": 2000, "dag": 2000}


def stage_candidates(stage: str, cfg: dict) -> list[str]:
    """Ordered free-model candidates for a stage.

    A ``[roles.<stage>].model`` route in the config is honoured first, provided
    it names a configured free model; then the directive preferences; then any
    other configured free model, with models whose output cap is too small for
    the stage last.  Paid or unconfigured models never appear.
    """
    if not isinstance(stage, str) or stage not in ROLE_PREFS:
        label = stage if _safe_provider_name(stage) else "<invalid>"
        raise VibeError(f"unknown vibe stage: {label}")
    avail = available_free_models(cfg)
    ordered = []

    def add(model):
        if model in avail and model not in ordered:
            ordered.append(model)

    role_model = None
    roles = cfg.get("roles") if isinstance(cfg, dict) else None
    role_cfg = roles.get(stage) if isinstance(roles, dict) else None
    if isinstance(role_cfg, dict) and isinstance(role_cfg.get("model"), str):
        add(role_cfg["model"])
        if role_cfg["model"] in avail:
            role_model = role_cfg["model"]
    for model in ROLE_PREFS[stage]:
        add(model)
    for model in avail:
        add(model)
    if not ordered:
        raise VibeError(f"{stage}: no configured free model available")
    need = MIN_STAGE_OUTPUT_TOKENS.get(stage, 512)
    head = [m for m in ordered if m == role_model]
    rest = [m for m in ordered if m != role_model]
    fit = [m for m in rest if avail[m].get("max_output_tokens", 0) >= need]
    small = [m for m in rest if avail[m].get("max_output_tokens", 0) < need]
    return head + fit + small


def stage_candidate_report(cfg: dict) -> dict:
    """Offline per-stage candidate report: no router call, no credentials.

    For every vibe stage, the ordered free-model candidates exactly as
    ``stage_candidates`` would try them, which of them meet the stage's
    minimum output cap, and warnings for stages with no candidate at all, no
    candidate with room for the stage, or a configured ``[roles.<stage>]``
    model that will be ignored because it is not a configured free model.
    Unlike ``stage_candidates`` this never raises on an empty stage or a
    malformed config, so it can be shown before planning starts.  ``ok`` is
    True when every stage has at least one candidate to attempt.  Only
    provider/model names and output caps are copied from the config, and an
    ignored role model is never echoed, so credentials in the config cannot
    leak through the report.  The result is JSON-serialisable.
    """
    avail = available_free_models(cfg)
    roles = cfg.get("roles") if isinstance(cfg, dict) else None
    stages = {}
    warnings = []
    for stage in VIBE_ROLES:
        need = MIN_STAGE_OUTPUT_TOKENS.get(stage, 512)
        try:
            candidates = stage_candidates(stage, cfg)
        except VibeError:
            candidates = []
        stage_warnings = []
        if not candidates:
            stage_warnings.append(
                f"{stage}: no configured free model available")
        elif not any(avail[m]["max_output_tokens"] >= need for m in candidates):
            stage_warnings.append(
                f"{stage}: no candidate meets the {need}-token minimum "
                "output cap; replies may be truncated")
        role_cfg = roles.get(stage) if isinstance(roles, dict) else None
        if isinstance(role_cfg, dict) and "model" in role_cfg:
            configured = role_cfg["model"]
            if not isinstance(configured, str) or not configured:
                stage_warnings.append(
                    f"{stage}: configured role model is malformed and "
                    "will be ignored")
            elif configured not in avail:
                stage_warnings.append(
                    f"{stage}: configured role model is not a configured "
                    "free model and will be ignored")
        details = [{
            "rank": rank,
            "model": model,
            "provider": avail[model]["provider"],
            "id": avail[model]["id"],
            "max_output_tokens": avail[model]["max_output_tokens"],
            "fits_min_output_tokens": avail[model]["max_output_tokens"] >= need,
        } for rank, model in enumerate(candidates, 1)]
        stages[stage] = {
            "candidates": candidates,
            "candidate_count": len(candidates),
            "min_output_tokens": need,
            "fitting_candidates": [d["model"] for d in details
                                   if d["fits_min_output_tokens"]],
            "candidate_details": details,
            "warnings": stage_warnings,
        }
        warnings.extend(stage_warnings)
    return {
        "ok": all(stages[stage]["candidates"] for stage in VIBE_ROLES),
        "free_model_count": len(avail),
        "stages": stages,
        "warnings": warnings,
    }


_REPORT_WARNING_RE = re.compile(
    r"^(intake|spec|dag): (no configured free model available"
    r"|no candidate meets the [0-9]+-token minimum output cap; "
    r"replies may be truncated"
    r"|configured role model is malformed and will be ignored"
    r"|configured role model is not a configured free model and "
    r"will be ignored)$")


def format_stage_candidate_report(report: dict) -> str:
    """Human-readable rendering of ``stage_candidate_report``.

    Model names that do not look like ``provider/model-id`` names are
    redacted, so a hand-built or tampered report cannot smuggle a credential
    into terminal output through this formatter.
    """
    stages = report.get("stages") if isinstance(report, dict) else None
    if not isinstance(stages, dict):
        stages = {}
    lines = ["vibe stage candidates (offline, free models only)"]
    for stage in VIBE_ROLES:
        row = stages.get(stage)
        if not isinstance(row, dict):
            row = {}
        details = row.get("candidate_details")
        if not isinstance(details, list):
            details = []
        count = row.get("candidate_count")
        if not isinstance(count, int) or isinstance(count, bool):
            count = len(details)
        need = row.get("min_output_tokens")
        if not isinstance(need, int) or isinstance(need, bool):
            need = MIN_STAGE_OUTPUT_TOKENS.get(stage, 512)
        lines.append(f"{stage}: {count} candidate(s), "
                     f"minimum output {need} tokens")
        for detail in details:
            if not isinstance(detail, dict):
                continue
            model = detail.get("model")
            shown = model if _safe_model_key(model) else "<redacted>"
            rank = detail.get("rank")
            if not isinstance(rank, int) or isinstance(rank, bool):
                rank = "?"
            cap = detail.get("max_output_tokens")
            if not isinstance(cap, int) or isinstance(cap, bool):
                cap = 0
            fit = ("fits" if detail.get("fits_min_output_tokens") is True
                   else "below minimum")
            lines.append(f"  {rank}. {shown} "
                         f"(max_output_tokens={cap}, {fit})")
        stage_warnings = row.get("warnings")
        if isinstance(stage_warnings, list):
            for warning in stage_warnings:
                if not isinstance(warning, str) or not warning:
                    continue
                # Only the warning shapes stage_candidate_report generates
                # are echoed; anything else is redacted rather than printed.
                if _REPORT_WARNING_RE.match(warning):
                    lines.append(f"  WARNING: {warning}")
                else:
                    lines.append(f"  WARNING: {stage}: (warning redacted)")
        if not details and not stage_warnings:
            lines.append(f"  WARNING: {stage}: no configured free model available")
    return "\n".join(lines)


class RouterClient:
    """Minimal OpenAI-compatible client for the local megacook router."""

    def __init__(self, base_url: str = "http://127.0.0.1:8787", timeout: float = 60.0,
                 max_tokens: int | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.max_tokens = max_tokens

    def complete(self, role: str, model: str, messages: list, task_id: str):
        payload = {"model": model, "messages": messages}
        if self.max_tokens:
            payload["max_tokens"] = int(self.max_tokens)
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json", "X-Megacook-Task": role,
                     "X-Megacook-Task-Id": task_id})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
                used = resp.headers.get("X-Megacook-Model") or model
        except urllib.error.HTTPError as e:
            # Never include the upstream body: it may echo private prompt text.
            raise VibeError(f"router HTTP {e.code} for {role}") from e
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise VibeError(f"router unreachable for {role}: {type(e).__name__}") from e
        try:
            data = json.loads(raw)
            choice = data["choices"][0]
            content = choice["message"]["content"]
            finish = choice.get("finish_reason")
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise VibeError(f"router gave an unreadable reply for {role}") from e
        if finish == "length":
            # The router clamps max_tokens to the model's cap; a capped reply is
            # cut mid-JSON and must fail over to the next candidate, not be
            # handed to validation as if the model had answered.
            raise VibeError(f"reply truncated at the model output limit for {role}")
        if not isinstance(content, str) or not content.strip():
            raise VibeError(f"router gave an empty reply for {role}")
        return content, used


# ---------------------------------------------------------------------------
# JSON extraction, model calls and the validator-driven repair loop.
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.S)


def extract_json(text: str):
    """Pull the JSON object/array out of a model reply.

    Tolerates markdown fences and prose around the JSON, but decodes from the
    first opening brace/bracket only: a truncated reply must fail rather than
    salvage some inner object as the answer.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty reply")
    chunks = []
    # Shared deterministic normalisation first (issue #244): a single
    # surrounding fence is stripped exactly as the router does it; the
    # looser prose-tolerant extraction below remains vibe-only.
    inner = strip_single_fence(text)
    if inner is not None:
        chunks.append(inner)
    m = _FENCE_RE.search(text)
    if m:
        chunks.append(m.group(1).strip())
    chunks.append(text.strip())
    decoder = json.JSONDecoder()
    for chunk in chunks:
        start = next((i for i, ch in enumerate(chunk) if ch in "{["), None)
        if start is None:
            continue
        try:
            value, _ = decoder.raw_decode(chunk[start:])
        except ValueError:
            continue
        return value
    raise ValueError("no complete JSON object in reply (truncated or malformed)")


def _repair_message(errors) -> str:
    lines = ["Your previous reply was REJECTED. Fix every problem and return the complete JSON again:"]
    lines += [f"- {e}" for e in list(errors)[:12]]
    return "\n".join(lines)


def _call_model(stage: str, client, candidates, messages, call_task: str, calls: list):
    """Try candidates in order; returns ``(text, model_used, error_text)``."""
    last = None
    for model in candidates:
        t0 = time.monotonic()
        try:
            text, used = client.complete(stage, model, messages, call_task)
        except Exception as e:  # client errors are already sanitised VibeErrors
            calls.append({"stage": stage, "model": model, "ok": False,
                          "seconds": round(time.monotonic() - t0, 2),
                          "error": type(e).__name__})
            last = e
            continue
        used = used or model
        if not isinstance(text, str) or not text.strip():
            calls.append({"stage": stage, "model": used, "ok": False,
                          "seconds": round(time.monotonic() - t0, 2), "error": "empty"})
            last = VibeError("empty reply")
            continue
        calls.append({"stage": stage, "model": used, "ok": True,
                      "seconds": round(time.monotonic() - t0, 2), "chars": len(text)})
        return text, used, None
    detail = f"{type(last).__name__}: {last}" if last is not None else "no candidates"
    return None, None, f"no free model answered for {stage}: {detail}"


def ask_json(stage: str, client, cfg: dict, build_messages, validate, *, calls: list,
             task_id: str, max_rounds: int = 3):
    """Ask a stage for JSON, validate it, and send validation errors back.

    ``build_messages(repair_text_or_None) -> messages``.  ``validate(obj)``
    returns a list of error strings (empty list == valid).  Returns
    ``(obj, model_used)``; raises ``VibeError`` when no candidate answers or
    the output still fails validation after ``max_rounds`` attempts.
    """
    if max_rounds < 1:
        raise VibeError("max_rounds must be >= 1")
    candidates = stage_candidates(stage, cfg)
    last_errors: list[str] = []
    repair = None
    for round_no in range(1, max_rounds + 1):
        messages = build_messages(repair)
        text, used, err = _call_model(
            stage, client, candidates, messages, f"{task_id}:{stage}:r{round_no}", calls)
        if err is not None:
            raise VibeError(f"{stage}: {err}")
        try:
            obj = extract_json(text)
        except ValueError as e:
            last_errors = [f"reply was not valid JSON: {e}"]
        else:
            last_errors = list(validate(obj))
            if not last_errors:
                return obj, used
        repair = _repair_message(last_errors)
    raise VibeError(
        f"{stage}: model output failed validation after {max_rounds} round(s): "
        + "; ".join(str(e) for e in last_errors[:8]))


def nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


# A test reference is one concrete test id: a pytest node id or test file path
# (e.g. ``tests/test_app.py::test_add``) or a spec file (``e2e/app.spec.ts``).
# It must be a single token with no spaces, so "manual check" cannot pass as a
# mapped test.
TEST_REF_RE = re.compile(r"^[A-Za-z0-9_./\-\[\]:]+$")


def is_test_ref(value) -> bool:
    if not isinstance(value, str):
        return False
    s = value.strip()
    if s != value or not (4 <= len(s) <= 200) or not TEST_REF_RE.match(s):
        return False
    # A test id is a repo-relative path (optionally followed by a ::node id);
    # refuse traversal and absolute paths instead of accepting "../../x::test".
    if ".." in s or "\\" in s:
        return False
    path = s.split("::", 1)[0]
    if path.startswith("/") or any(part in ("", ".", "..") for part in path.split("/")):
        return False
    low = s.lower()
    return "::" in s or "test" in low or ".spec." in low


PATH_RE = re.compile(r"^[A-Za-z0-9_@+~.\-/*?]+$")


def clean_path(p: str) -> str:
    p = p.strip() if isinstance(p, str) else p
    while isinstance(p, str) and p.startswith("./"):
        p = p[2:]
    return p


def valid_file_pattern(p) -> bool:
    """A repo-relative file path or simple glob; no absolute path, '..' or space."""
    if not isinstance(p, str) or not p or p != p.strip():
        return False
    if p.startswith("/") or p.startswith("~") or "\\" in p:
        return False
    if any(part in ("", "..", ".") for part in p.split("/")):
        return False
    return bool(PATH_RE.match(p))
