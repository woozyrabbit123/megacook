"""Free-model routing and validated JSON calls for the vibe plan stages.

Stage output is JSON; a reply is accepted only after it passes the stage's
validator.  A rejected reply is sent back with its validation errors, up to
``max_rounds`` attempts, and the stage fails closed (``VibeError``) rather than
writing an unvalidated spec or DAG.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request

from ..batch import (
    MAX_ROUTER_RESPONSE_BYTES,
    BatchError,
    validate_router_timeout,
    validate_router_url,
)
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


def available_free_models(cfg: dict) -> dict:
    """Configured, enabled, free model keys (``provider/model-id``) with their output cap."""
    out = {}
    for pname, pcfg in (cfg.get("providers") or {}).items():
        if not isinstance(pcfg, dict) or not pcfg.get("enabled", True):
            continue
        for m in pcfg.get("models") or []:
            if not isinstance(m, dict) or not m.get("enabled", True) or m.get("free") is not True:
                continue
            mid = m.get("id")
            if isinstance(mid, str) and mid:
                out[f"{pname}/{mid}"] = {
                    "provider": pname, "id": mid,
                    "max_output_tokens": m.get("max_output_tokens", 2048),
                }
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
    if stage not in ROLE_PREFS:
        raise VibeError(f"unknown vibe stage: {stage}")
    avail = available_free_models(cfg)
    ordered = []

    def add(model):
        if model in avail and model not in ordered:
            ordered.append(model)

    role_model = None
    role_cfg = (cfg.get("roles") or {}).get(stage) or {}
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


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: stage prompts must stay on the loopback router.

    Returning None makes urllib raise HTTPError for the 30x instead of
    following it, so a process squatting the router port cannot bounce
    the prompt off loopback (same pattern as health.check_router).
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class RouterClient:
    """Minimal OpenAI-compatible client for the local megacook router.

    Loopback only, like the batch client: the base URL must be literal
    ``http://127.0.0.1:<port>`` (or ``[::1]``), environment proxies are
    ignored, redirects are refused, the reply is read with a byte cap,
    and timeout/max_tokens are validated before any socket use.
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8787", timeout: float = 60.0,
                 max_tokens: int | None = None):
        try:
            self.base_url = validate_router_url(base_url)
            self.timeout = validate_router_timeout(timeout)
        except BatchError as e:
            raise VibeError(str(e)) from None
        if max_tokens is not None and (
                isinstance(max_tokens, bool) or not isinstance(max_tokens, int)
                or max_tokens <= 0):
            raise VibeError("max_tokens must be a positive int or None")
        self.max_tokens = max_tokens

    def complete(self, role: str, model: str, messages: list, task_id: str):
        payload = {"model": model, "messages": messages}
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json", "X-Megacook-Task": role,
                     "X-Megacook-Task-Id": task_id})
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect())
        try:
            with opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read(MAX_ROUTER_RESPONSE_BYTES + 1)
                used = resp.headers.get("X-Megacook-Model") or model
            if len(raw) > MAX_ROUTER_RESPONSE_BYTES:
                raise VibeError(f"router reply too large for {role}")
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
