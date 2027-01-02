"""Visual reviewer for the SEE stage.

The reviewer is a model other than the builder: it receives the spec's
acceptance checks, the deterministic SEE report (flow results, console and page
errors, layout probes) and — when a vision model answers — the desktop and
mobile screenshots, then returns a validated verdict.

Design rules:

* Fail closed.  A reply is accepted only after it passes :func:`validate_review`;
  an invalid reply is sent back with its errors and, after ``max_rounds``, the
  next candidate is tried.  Nothing is ever accepted as PASS by default.
* No vision, no visual PASS.  Without a vision model the reviewer may only use
  page structure and console evidence; checks that need pixels must be answered
  ``unknown`` by the model, and the result carries ``"vision": false`` so a
  caller never mistakes structure review for screenshot review.
* Deterministic defects win.  Any blocker/major issue proved by the browser
  (failed flow step, console error, covered control, clipped text, horizontal
  overflow) forces ``verdict = FAIL`` even if the model says otherwise.
* Free models only: the local megacook router is the first choice.  A direct
  Gemini free-tier endpoint is never part of the default chain; it is available
  only behind an explicit ``allow_direct_gemini`` opt-in AND only while the
  kill switch is off and the request is not private.  No paid provider is ever
  called.
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from ..privacy import content_private, kill_switch_on, tagged_private

DEFAULT_ROUTER_URL = "http://127.0.0.1:8787"
DEFAULT_ENV_FILE = "~/.config/megacook/env"
DEFAULT_KILL_SWITCH_PATH = "/etc/megacook/kill-switch"
DIRECT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DIRECT_GEMINI_MODEL = "gemini-3.5-flash-lite"

VERDICTS = ("PASS", "FAIL", "UNVERIFIED")
CHECK_VERDICTS = ("pass", "fail", "unknown")
WHERES = ("desktop", "mobile", "both", "page", "n/a")
SEVERITIES = ("blocker", "major", "minor")

MAX_SPEC_CHARS = 8000
MAX_TEXT_CHARS = 1500
# A reviewer reply is one verdict JSON object (default max_tokens=1600);
# 4 MiB is far above any legitimate reply and bounds what a spewing or
# wrong service can make this process buffer inside the timeout.
MAX_REPLY_BYTES = 4 * 1024 * 1024


class ReviewError(RuntimeError):
    """No reviewer model produced a valid verdict."""


# ---------------------------------------------------------------------------
# Vision / text targets
# ---------------------------------------------------------------------------

def read_env_file(path=DEFAULT_ENV_FILE) -> dict:
    """Read ``KEY=value`` pairs from a megacook env file (never logged)."""
    out: dict[str, str] = {}
    p = Path(os.path.expanduser(str(path)))
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError:
        return out
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _secret(name: str, env_file=DEFAULT_ENV_FILE) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    return read_env_file(env_file).get(name) or None


def _kill_switch_on(kill_switch_path=None) -> bool:
    path = kill_switch_path or DEFAULT_KILL_SWITCH_PATH
    return kill_switch_on({"security": {"kill_switch_path": path}})


def _direct_gemini_refusal(*, allow_direct_gemini: bool, messages=None,
                           kill_switch_path=None) -> str | None:
    """Return why a direct Gemini send is refused, or ``None`` if permitted.

    Direct calls bypass the router, so they must never inherit the router's
    protection by accident.  They require an explicit opt-in, are refused while
    the kill switch is on, and are refused for private/private-pattern content
    because a direct endpoint is not in ``security.private_providers``.
    """
    if not allow_direct_gemini:
        return "direct Gemini requires explicit opt-in"
    if _kill_switch_on(kill_switch_path):
        return "kill switch is active"
    if messages is not None:
        body = {"messages": messages}
        cfg = {"security": {"kill_switch_path": kill_switch_path or DEFAULT_KILL_SWITCH_PATH,
                            "redact_denylist": [], "redact_denylist_file": "",
                            "private_markers": [], "private_patterns": []}}
        if tagged_private(body, None) or content_private(body, cfg):
            return "private content cannot be sent to direct Gemini"
    return None


def default_vision_targets(router_url: str = DEFAULT_ROUTER_URL,
                           env_file=DEFAULT_ENV_FILE, *,
                           allow_direct_gemini: bool = False,
                           kill_switch_path=None) -> list[dict]:
    """Ordered vision backends (free only): router only by default.

    The OpenRouter entries are the free image-capable models the router is
    configured to carry (checked against the OpenRouter catalogue).  A direct
    Gemini target is added only when the caller explicitly opts in with
    ``allow_direct_gemini=True``, a Gemini key is available, the kill switch is
    off, and the request is not private (checked again with the actual messages
    before every send).  The default chain never bypasses the router.
    """
    router = router_url.rstrip("/") + "/v1/chat/completions"
    targets = [
        {"name": "router:gemini/gemini-3.5-flash-lite", "via": "router",
         "url": router, "model": "gemini/gemini-3.5-flash-lite",
         "headers": {"X-Megacook-Task": "review"}},
        {"name": "router:openrouter/nvidia/nemotron-3.5-super-vl:free", "via": "router",
         "url": router, "model": "openrouter/nvidia/nemotron-3.5-super-vl:free",
         "headers": {"X-Megacook-Task": "review"}},
        {"name": "router:openrouter/google/gemma-4-31b-it:free", "via": "router",
         "url": router, "model": "openrouter/google/gemma-4-31b-it:free",
         "headers": {"X-Megacook-Task": "review"}},
    ]
    key = _secret("GEMINI_API_KEY", env_file)
    refusal = _direct_gemini_refusal(allow_direct_gemini=allow_direct_gemini,
                                     kill_switch_path=kill_switch_path)
    if key and refusal is None:
        targets.append({
            "name": "direct-gemini:gemini-3.5-flash-lite", "via": "direct-gemini",
            "url": DIRECT_GEMINI_URL, "model": DIRECT_GEMINI_MODEL,
            "headers": {"Authorization": f"Bearer {key}"},
        })
    return targets


def targets_report(router_url: str = DEFAULT_ROUTER_URL,
                   env_file=DEFAULT_ENV_FILE, *,
                   allow_direct_gemini: bool = False,
                   kill_switch_path=None) -> dict:
    """Offline visual-review plan: sanitized targets, sends nothing.

    ``default_vision_targets`` embeds an Authorization header for the
    direct-Gemini target; this report strips headers entirely and shows
    only name/via/model/host, the kill-switch state, the direct-Gemini
    refusal verdict, and credential env names present/absent (no values).
    """
    from urllib.parse import urlsplit
    targets = []
    for target in default_vision_targets(
            router_url, env_file, allow_direct_gemini=allow_direct_gemini,
            kill_switch_path=kill_switch_path):
        targets.append({
            "name": target.get("name"),
            "via": target.get("via"),
            "model": target.get("model"),
            "host": urlsplit(str(target.get("url") or "")).hostname,
        })
    return {
        "targets": targets,
        "kill_switch_on": _kill_switch_on(kill_switch_path),
        "direct_gemini_refusal": _direct_gemini_refusal(
            allow_direct_gemini=allow_direct_gemini,
            kill_switch_path=kill_switch_path),
        "env": {"GEMINI_API_KEY": "present" if _secret("GEMINI_API_KEY", env_file)
                else "absent"},
    }


# ---------------------------------------------------------------------------
# Model calls
# ---------------------------------------------------------------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: urllib would re-send the request — including the
    direct-Gemini ``Authorization`` key and the spec/screenshot body — to
    whatever host the redirect names. Returning None makes urllib raise
    HTTPError for the redirect status instead (same pattern as the router,
    batch and health clients)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _post_chat(target: dict, messages: list, timeout: float, max_tokens: int) -> tuple[str, str]:
    """POST an OpenAI-compatible chat request; returns ``(content, model_used)``."""
    payload = {"model": target["model"], "messages": messages,
               "max_tokens": int(max_tokens), "temperature": 0}
    headers = {"Content-Type": "application/json"}
    headers.update(target.get("headers") or {})
    req = urllib.request.Request(target["url"], data=json.dumps(payload).encode("utf-8"),
                                 headers=headers, method="POST")
    # ProxyHandler({}) so ambient http_proxy/https_proxy env can never route
    # prompts/screenshots (or the direct-Gemini key) through a proxy the
    # operator never chose for megacook.
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(MAX_REPLY_BYTES + 1)
            used = resp.headers.get("X-Megacook-Model") or target["model"]
    except urllib.error.HTTPError as e:
        # Never include the body: it can echo the spec or prompt. Close it
        # without reading so an error body cannot buffer unbounded either.
        e.close()
        raise ReviewError(f"{target['name']}: HTTP {e.code}") from e
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise ReviewError(f"{target['name']}: {type(e).__name__}") from e
    if len(raw) > MAX_REPLY_BYTES:
        raise ReviewError(
            f"{target['name']}: reply too large "
            f"(over {MAX_REPLY_BYTES} bytes, refused)")
    try:
        data = json.loads(raw)
        message = data["choices"][0]["message"]
        content = message.get("content")
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise ReviewError(f"{target['name']}: unreadable reply") from e
    if not isinstance(content, str) or not content.strip():
        raise ReviewError(f"{target['name']}: empty reply")
    return content, used


_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)```", re.S)


def extract_json(text: str):
    """First JSON object/array in a reply; tolerates fences and prose around it."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty reply")
    chunks = []
    m = _FENCE_RE.search(text)
    if m:
        chunks.append(m.group(1).strip())
    chunks.append(text.strip())
    decoder = json.JSONDecoder()
    for chunk in chunks:
        for i, ch in enumerate(chunk):
            if ch in "{[":
                try:
                    value, _ = decoder.raw_decode(chunk[i:])
                except ValueError:
                    continue
                return value
    raise ValueError("no JSON object in reply")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_review(obj, mode: str = "vision") -> list[str]:
    """Validate a reviewer reply; returns a list of error strings (empty == valid)."""
    errors: list[str] = []
    if not isinstance(obj, dict):
        return ["reply must be one JSON object"]
    verdict = obj.get("verdict")
    if verdict not in VERDICTS:
        errors.append(f"verdict must be one of {', '.join(VERDICTS)}")
    checks = obj.get("checks")
    if not isinstance(checks, list) or not checks:
        errors.append("checks must be a non-empty list (one entry per spec acceptance check)")
        checks = []
    if len(checks) > 40:
        errors.append("checks has more than 40 entries")
    check_verdicts = []
    for i, chk in enumerate(checks[:40]):
        if not isinstance(chk, dict):
            errors.append(f"checks[{i}] must be an object")
            continue
        label = chk.get("id") or chk.get("check")
        if not isinstance(label, str) or not label.strip():
            errors.append(f"checks[{i}] needs a non-empty 'id' or 'check'")
        cv = chk.get("verdict")
        if cv not in CHECK_VERDICTS:
            errors.append(f"checks[{i}].verdict must be pass, fail or unknown")
        else:
            check_verdicts.append(cv)
        if chk.get("where") not in WHERES:
            errors.append(f"checks[{i}].where must be one of {', '.join(WHERES)}")
        if not isinstance(chk.get("evidence"), str):
            errors.append(f"checks[{i}].evidence must be a string")
        if cv in ("pass", "fail") and not str(chk.get("evidence") or "").strip():
            errors.append(f"checks[{i}] ({cv}) needs non-empty evidence")
    issues = obj.get("issues")
    if not isinstance(issues, list):
        errors.append("issues must be a list (possibly empty)")
        issues = []
    if len(issues) > 40:
        errors.append("issues has more than 40 entries")
    issue_sevs = []
    for i, iss in enumerate(issues[:40]):
        if not isinstance(iss, dict):
            errors.append(f"issues[{i}] must be an object")
            continue
        sev = iss.get("severity")
        if sev not in SEVERITIES:
            errors.append(f"issues[{i}].severity must be blocker, major or minor")
        else:
            issue_sevs.append(sev)
        if iss.get("where") not in WHERES:
            errors.append(f"issues[{i}].where must be one of {', '.join(WHERES)}")
        if not isinstance(iss.get("what"), str) or not iss.get("what", "").strip():
            errors.append(f"issues[{i}].what must be a non-empty string")

    any_fail = any(v == "fail" for v in check_verdicts) or any(s in ("blocker", "major") for s in issue_sevs)
    any_unknown = any(v == "unknown" for v in check_verdicts)
    if verdict == "PASS" and any_fail:
        errors.append("verdict PASS contradicts a failed check or blocker/major issue; use FAIL")
    if verdict == "PASS" and any_unknown:
        errors.append("verdict PASS contradicts an unknown check; use UNVERIFIED unless every check passes")
    if verdict == "FAIL" and not any_fail and not errors:
        errors.append("verdict FAIL needs at least one failed check or one blocker/major issue")
    if verdict == "UNVERIFIED" and any_fail:
        errors.append("verdict UNVERIFIED requires no failed check and no blocker/major issue; use FAIL")
    return errors


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

REVIEW_SYSTEM = (
    "You are the visual reviewer for a web-app build. You are NOT the builder: judge only "
    "from the evidence supplied here (screenshots when attached, plus the machine report). "
    "Be strict and literal. A check passes only when the evidence shows it; anything you "
    "cannot confirm from the evidence is unknown; a visible defect against the spec is fail."
)

REVIEW_SCHEMA = (
    'Reply with ONE JSON object and nothing else, no markdown fence:\n'
    '{"verdict": "PASS" | "FAIL" | "UNVERIFIED",\n'
    ' "checks": [{"id": "<spec check id, e.g. A1>", "check": "<short restatement>",\n'
    '             "verdict": "pass" | "fail" | "unknown",\n'
    '             "where": "desktop" | "mobile" | "both" | "n/a",\n'
    '             "evidence": "<what in the screenshot or report shows this>"}],\n'
    ' "issues": [{"severity": "blocker" | "major" | "minor",\n'
    '             "where": "desktop" | "mobile" | "both" | "page" | "n/a",\n'
    '             "what": "<the defect in plain words>",\n'
    '             "evidence": "<the visible clue>"}]}\n'
    "Rules: include one checks entry per acceptance check in the spec, keeping its id. "
    "verdict is FAIL if any check is fail or any issue is blocker/major; PASS only if every "
    "check is pass and there is no blocker/major issue; otherwise UNVERIFIED. "
    "issues may be empty. Do not invent checks that are not in the spec."
)

STRUCTURE_NOTE = (
    "NO SCREENSHOTS ARE ATTACHED for this review: no vision model was available. You may only "
    "use the page-structure data, flow results, console errors and layout probes in the "
    "machine report. Any acceptance check that needs a human/visual look at pixels MUST be "
    "answered \"unknown\" with evidence \"requires vision\". Never answer \"pass\" for a check "
    "you cannot verify from the report."
)


def _one_line(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    s = " ".join(str(text or "").split())
    return s[:limit]


def evidence_text(report: dict) -> str:
    """Compact deterministic evidence block for the reviewer prompt."""
    lines: list[str] = []
    lines.append(f"URL: {report.get('url')}")
    lines.append(f"Viewports: " + ", ".join(f"{k} {v.get('width')}x{v.get('height')}"
                                            for k, v in (report.get("viewports") or {}).items()))
    flow = report.get("flow") or {}
    for vp, steps in flow.items():
        failed = [s for s in steps if not s.get("ok")]
        lines.append(f"Main flow @ {vp}: {len(steps) - len(failed)}/{len(steps)} steps passed")
        for s in failed[:10]:
            lines.append(f"  FAILED step {s.get('index')} {s.get('op')} "
                         f"{s.get('selector') or s.get('text') or ''}: {s.get('error')}")
    if not flow:
        lines.append("Main flow: no flow steps were run")

    # console/page/failed rows: dedupe by message text
    seen, con = set(), []
    for r in report.get("console_errors") or []:
        t = str(r.get("text"))
        if t in seen:
            continue
        seen.add(t)
        con.append(r)
    lines.append(f"Console errors ({len(con)} distinct):")
    for r in con[:10]:
        lines.append(f"  - [{r.get('where') or r.get('viewport')}/{r.get('at')}] {r.get('text')}")
    pe = report.get("page_errors") or []
    lines.append(f"Uncaught page errors ({len(pe)}):")
    for r in pe[:10]:
        lines.append(f"  - [{r.get('viewport')}/{r.get('at')}] {r.get('text')}")
    fr = report.get("failed_requests") or []
    lines.append(f"Failed requests ({len(fr)}):")
    for r in fr[:10]:
        lines.append(f"  - [{r.get('viewport')}] {r.get('url')} {r.get('status') or r.get('failure')}")

    issues = report.get("issues") or []
    lines.append(f"Deterministic layout/flow issues ({len(issues)}):")
    for i in issues[:40]:
        lines.append(f"  - [{i.get('severity')}] {i.get('where')}: {i.get('kind')}: {i.get('detail')}")
    if not issues:
        lines.append("  none")

    for vp, st in (report.get("structure") or {}).items():
        lines.append(f"Page structure @ {vp}:")
        lines.append("  headings: " + "; ".join(f"{h.get('tag')}: {h.get('text')}"
                                                 for h in (st.get("headings") or [])[:12]))
        ctrls = []
        for c in (st.get("controls") or [])[:25]:
            label = c.get("text") or c.get("name") or ""
            ctrls.append(f"{c.get('tag')}[{label}]")
        lines.append("  controls: " + "; ".join(ctrls))
        doc = st.get("document") or {}
        lines.append(f"  horizontal_overflow: {doc.get('horizontal_overflow')} "
                     f"(scrollWidth {doc.get('scrollWidth')} vs viewport {st.get('viewport', {}).get('width')})")
        for key, name in (("clipped", "clipped text"), ("offscreen", "offscreen elements"),
                          ("covered", "covered controls"), ("low_contrast", "low-contrast text")):
            rows = st.get(key) or []
            desc = []
            for r in rows[:8]:
                extra = ""
                if key == "clipped":
                    extra = f" scroll {r.get('scrollWidth')}>box {r.get('clientWidth')}"
                elif key == "low_contrast":
                    extra = f" ratio {r.get('ratio')}:1 < {r.get('min_ratio')}:1"
                elif key == "covered":
                    extra = f" by {r.get('by')}"
                desc.append(f"{r.get('text')!r} ({r.get('path')}){extra}")
            lines.append(f"  {name}: " + ("; ".join(desc) if desc else "none"))
        lines.append("  visible text: " + _one_line(st.get("text") or "", 1200))
    return "\n".join(lines)


def build_messages(report: dict, spec_text: str, images: list[tuple[str, str]] | None,
                   repair: list[str] | None = None) -> list[dict]:
    """Messages for one review call.

    ``images`` is ``None`` for a structure-only review, or a list of
    ``(label, base64_png)`` pairs to attach as screenshots.
    """
    mode_note = "" if images is not None else ("\n\n" + STRUCTURE_NOTE)
    shot_lines = [f"Image {i + 1}: {label}" for i, (label, _) in enumerate(images or [])]
    text = (
        "SPEC (acceptance checks to review against):\n"
        + (spec_text or "").strip()[:MAX_SPEC_CHARS]
        + "\n\nMACHINE EVIDENCE (deterministic, from the headless browser run):\n"
        + evidence_text(report)
        + ("\n\nSCREENSHOTS ATTACHED (in order):\n" + "\n".join(shot_lines) if shot_lines else "")
        + mode_note
        + "\n\n" + REVIEW_SCHEMA
    )
    if repair:
        text += ("\n\nYour previous reply was REJECTED. Fix every problem and return the complete "
                 "JSON object again:\n- " + "\n- ".join(repair[:12]))
    if images is not None:
        content: list[dict] = [{"type": "text", "text": text}]
        for _, b64 in images:
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"}})
        user = {"role": "user", "content": content}
    else:
        user = {"role": "user", "content": text}
    return [{"role": "system", "content": REVIEW_SYSTEM}, user]


# ---------------------------------------------------------------------------
# Review
# ---------------------------------------------------------------------------

def _shot_paths(report: dict) -> list[tuple[str, str]]:
    shots = report.get("screenshots") or {}
    ordered = []
    for vp in ("desktop", "mobile"):
        for key in (vp, vp + "_after"):
            p = shots.get(key)
            if p and Path(p).is_file():
                ordered.append((key, p))
    return ordered


def _load_images(report: dict) -> list[tuple[str, str]]:
    """[(label, base64_png), ...] for every screenshot that exists on disk."""
    out = []
    for key, p in _shot_paths(report):
        b64 = base64.b64encode(Path(p).read_bytes()).decode("ascii")
        out.append((f"{key} ({Path(p).name})", b64))
    return out


def _ask(targets: list[dict], report: dict, spec_text: str,
         images: list[tuple[str, str]] | None, *, max_rounds: int,
         timeout: float, max_tokens: int, calls: list, mode: str,
         allow_direct_gemini: bool = False, kill_switch_path=None):
    """Try each target in order until a validated reply arrives."""
    errors: list[str] = []
    for target in targets:
        repair = None
        for round_no in range(1, max_rounds + 1):
            messages = build_messages(report, spec_text, images, repair=repair)
            if target.get("via") == "direct-gemini":
                refusal = _direct_gemini_refusal(
                    allow_direct_gemini=allow_direct_gemini, messages=messages,
                    kill_switch_path=kill_switch_path)
                if refusal:
                    calls.append({"target": target["name"], "ok": False, "round": round_no,
                                  "error": f"refused: {refusal}"})
                    errors.append(f"{target['name']}: refused ({refusal})")
                    break
            t0 = time.monotonic()
            try:
                content, used = _post_chat(target, messages, timeout, max_tokens)
            except ReviewError as e:
                calls.append({"target": target["name"], "ok": False, "round": round_no,
                              "seconds": round(time.monotonic() - t0, 2), "error": str(e)[:200]})
                errors.append(str(e))
                break  # next target
            try:
                obj = extract_json(content)
            except ValueError as e:
                problems = [f"reply was not valid JSON: {e}"]
            else:
                problems = validate_review(obj, mode)
            if not problems:
                calls.append({"target": target["name"], "ok": True, "round": round_no,
                              "model": used, "seconds": round(time.monotonic() - t0, 2)})
                return obj, target, used
            calls.append({"target": target["name"], "ok": False, "round": round_no,
                          "seconds": round(time.monotonic() - t0, 2),
                          "error": "; ".join(problems)[:240]})
            errors.extend(problems)
            repair = problems
    raise ReviewError("no reviewer model returned a valid verdict: " + " | ".join(errors[:6]))


def _merge_checks(obj: dict) -> list[dict]:
    checks = []
    for c in obj.get("checks") or []:
        checks.append({
            "id": str(c.get("id") or "")[:20],
            "check": str(c.get("check") or "")[:200],
            "verdict": c.get("verdict"),
            "where": c.get("where"),
            "evidence": str(c.get("evidence") or "")[:500],
        })
    return checks


def _merge_issues(obj: dict) -> list[dict]:
    issues = []
    for i in obj.get("issues") or []:
        issues.append({
            "severity": i.get("severity"),
            "where": i.get("where"),
            "what": str(i.get("what") or "")[:300],
            "evidence": str(i.get("evidence") or "")[:300],
        })
    return issues


def review(report: dict, spec_text: str, *, allow_vision: bool = True,
           vision_targets: list[dict] | None = None, text_targets: list[dict] | None = None,
           router_url: str = DEFAULT_ROUTER_URL, env_file=DEFAULT_ENV_FILE,
           allow_direct_gemini: bool = False, kill_switch_path=None,
           max_rounds: int = 2, timeout: float = 150.0, max_tokens: int = 1600) -> dict:
    """Review the SEE ``report`` against ``spec_text``; returns the verdict dict.

    Vision targets are tried first (screenshots attached).  When every vision
    target fails, or ``allow_vision`` is false, the reviewer falls back to a
    text-only model using the machine report, marks ``"vision": false`` and
    tells the model to answer ``unknown`` for checks that need pixels.
    """
    if not isinstance(report, dict) or "issues" not in report:
        raise ReviewError("report must be a SEE capture report")
    if not isinstance(spec_text, str) or not spec_text.strip():
        raise ReviewError("spec_text must be non-empty")

    calls: list[dict] = []
    vision_error = None
    obj = target = used = None
    mode = "vision"

    if allow_vision:
        targets = vision_targets if vision_targets is not None else default_vision_targets(
            router_url=router_url, env_file=env_file,
            allow_direct_gemini=allow_direct_gemini, kill_switch_path=kill_switch_path)
        images = _load_images(report)
        if not images:
            vision_error = "report has no readable screenshots"
        else:
            try:
                obj, target, used = _ask(targets, report, spec_text, images,
                                         max_rounds=max_rounds, timeout=timeout,
                                         max_tokens=max_tokens, calls=calls, mode="vision",
                                         allow_direct_gemini=allow_direct_gemini,
                                         kill_switch_path=kill_switch_path)
            except ReviewError as e:
                vision_error = str(e)[:400]

    if obj is None:
        mode = "structure"
        if text_targets is None:
            text_targets = [{"name": "router:auto", "via": "router",
                             "url": router_url.rstrip("/") + "/v1/chat/completions",
                             "model": "auto", "headers": {"X-Megacook-Task": "review"}}]
        try:
            obj, target, used = _ask(text_targets, report, spec_text, None,
                                     max_rounds=max_rounds, timeout=timeout,
                                     max_tokens=max_tokens, calls=calls, mode="structure",
                                     allow_direct_gemini=allow_direct_gemini,
                                     kill_switch_path=kill_switch_path)
        except ReviewError as e:
            raise ReviewError(f"structure review failed too: {e}"
                              + (f" (vision: {vision_error})" if vision_error else "")) from e

    model_verdict = obj.get("verdict")
    deterministic = report.get("deterministic_verdict") or (
        "FAIL" if any(i.get("severity") in ("blocker", "major")
                      for i in report.get("issues") or []) else "PASS")
    final_verdict = "FAIL" if deterministic == "FAIL" else model_verdict
    overridden = final_verdict != model_verdict

    return {
        "stage": "see_review",
        "verdict": final_verdict,
        "model_verdict": model_verdict,
        "deterministic_verdict": deterministic,
        "overridden_by_deterministic": overridden,
        "mode": mode,
        "vision": mode == "vision",
        "vision_error": vision_error,
        "target": (target or {}).get("name"),
        "model": used,
        "checks": _merge_checks(obj),
        "issues": _merge_issues(obj),
        "deterministic_issues": report.get("issues") or [],
        "attempts": calls,
        "reviewed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "spec_chars": len(spec_text),
    }


def summary_markdown(report: dict, review_result: dict | None = None,
                     shot_prefix: str = "") -> str:
    """Readable PR-comment summary of the SEE evidence and review."""
    lines = []
    verdict = review_result["verdict"] if review_result else (report.get("deterministic_verdict") or "?")
    mode = review_result["mode"] if review_result else "capture-only"
    lines.append(f"### SEE result: {verdict} ({mode})")
    lines.append("")
    lines.append(f"- URL: `{report.get('url')}`")
    for vp, steps in (report.get("flow") or {}).items():
        failed = [s for s in steps if not s.get("ok")]
        lines.append(f"- Main flow @ {vp}: {len(steps) - len(failed)}/{len(steps)} passed")
    lines.append(f"- Console errors: {len(report.get('console_errors') or [])}; "
                 f"page errors: {len(report.get('page_errors') or [])}")
    lines.append(f"- Deterministic issues: {len(report.get('issues') or [])}")
    lines.append("")
    shots = report.get("screenshots") or {}
    lines.append("| viewport | before flow | after flow |")
    lines.append("|---|---|---|")
    for vp in ("desktop", "mobile"):
        before = shots.get(vp)
        after = shots.get(vp + "_after")
        def link(p):
            return f"![{vp}]({shot_prefix}{Path(p).name})" if p else "—"
        lines.append(f"| {vp} | {link(before)} | {link(after)} |")
    lines.append("")
    if review_result:
        lines.append(f"Reviewer: `{review_result.get('model')}` via `{review_result.get('target')}`")
        lines.append("")
        for chk in review_result.get("checks") or []:
            lines.append(f"- [{chk.get('verdict')}] {chk.get('id')} {chk.get('check')} "
                         f"({chk.get('where')}) — {chk.get('evidence')}")
        for iss in review_result.get("issues") or []:
            lines.append(f"- **{iss.get('severity')}** ({iss.get('where')}): {iss.get('what')} "
                         f"— {iss.get('evidence')}")
    issues = report.get("issues") or []
    if issues:
        lines.append("")
        lines.append("Machine-proved defects:")
        for i in issues[:20]:
            lines.append(f"- [{i.get('severity')}] {i.get('where')}: {i.get('detail')}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m megacook.vibe.visual_review",
        description="Review a see-report.json (and its screenshots) against a spec.md")
    parser.add_argument("--report", required=True, help="see-report.json from the SEE stage")
    parser.add_argument("--spec", required=True, help="spec.md with acceptance checks")
    parser.add_argument("--out", help="write the review JSON here (default: next to report)")
    parser.add_argument("--no-vision", action="store_true")
    parser.add_argument("--allow-direct-gemini", action="store_true",
                        help="opt in to the direct Gemini free-tier endpoint (refused while the "
                             "kill switch is on or the content is private)")
    parser.add_argument("--router-url", default=DEFAULT_ROUTER_URL)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    try:
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
        spec_text = Path(args.spec).read_text(encoding="utf-8")
        result = review(report, spec_text, allow_vision=not args.no_vision,
                        allow_direct_gemini=args.allow_direct_gemini,
                        router_url=args.router_url)
    except (OSError, ValueError, ReviewError) as e:
        print(f"REVIEW ERROR: {e}", file=sys.stderr)
        return 2
    out = Path(args.out) if args.out else Path(args.report).with_name("see-review.json")
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"REVIEW {result['verdict']} ({result['mode']}, {result['model']})")
        for iss in result.get("issues", [])[:8]:
            print(f"  - [{iss.get('severity')}] {iss.get('where')}: {iss.get('what')}")
    return {"PASS": 0, "FAIL": 1}.get(result["verdict"], 2)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
