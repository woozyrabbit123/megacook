"""INTAKE stage: plain request -> summary + recorded assumptions + real questions.

Rule from the vibe-coding directive: fill gaps with sensible defaults and record
each assumption; ask only if the answer changes the build.  Questions whose
answer would not change the build are dropped from the ask list (recorded under
``dropped_questions``) so they never block a build.
"""
from __future__ import annotations

from .client import VibeError, ask_json, extract_json, nonempty_str

INTAKE_SYSTEM = """You are the INTAKE stage of a vibe-coding pipeline. Turn a plain-language app request into a buildable brief. You never write code.

Rules:
- Fill every gap that has an obvious sensible default (stack, storage, layout, data shape, initial values, edge-case behaviour) and record each choice as an assumption with the value you chose. Edge cases like "what does the streak show before the first tick" are assumptions, not questions.
- Ask a question ONLY when a different answer would change the core scope, stack or architecture (e.g. whether accounts or a backend are needed, whether it must be multi-user, whether data must sync). Never ask about preferences, semantics, wording or edge-case behaviour.
- Every question must have "changes_build": true. If a gap has a sensible default it belongs in assumptions, not questions.
- Keep the summary to 1-2 plain sentences describing the app.
- Never include secrets, credentials, keys or personal identifiers.
- Return ONLY one JSON object, compact: no indentation, no prose, no markdown fences."""

INTAKE_SCHEMA = """{
  "summary": "<1-2 sentence plain description of the app>",
  "assumptions": [
    {"text": "<the gap you filled>", "default": "<the value you chose>", "why": "<one short reason>"}
  ],
  "questions": [
    {"question": "<only if a different answer changes the build>", "changes_build": true, "why": "<how the answer changes the build>"}
  ]
}
Use [] when there is nothing to record for a list."""


def build_intake_messages(request: str, repair: str | None = None) -> list:
    user = f"REQUEST:\n{request}\n\nReturn JSON with exactly this shape:\n{INTAKE_SCHEMA}"
    if repair:
        user += "\n\n" + repair
    return [{"role": "system", "content": INTAKE_SYSTEM},
            {"role": "user", "content": user}]


def validate_intake(obj) -> list[str]:
    """Return validation errors for a raw intake reply (empty list == valid)."""
    errs: list[str] = []
    if not isinstance(obj, dict):
        return ["top-level JSON must be an object"]
    if not nonempty_str(obj.get("summary")):
        errs.append("summary must be a non-empty string")
    for key in ("assumptions", "questions"):
        if key not in obj:
            errs.append(f"{key} must be a list (use [] when empty)")
    assumptions = obj.get("assumptions")
    if isinstance(assumptions, list):
        for i, item in enumerate(assumptions):
            if not isinstance(item, dict):
                errs.append(f"assumptions[{i}] must be an object")
                continue
            if not nonempty_str(item.get("text")):
                errs.append(f"assumptions[{i}].text must be a non-empty string")
            if not nonempty_str(item.get("default")):
                errs.append(f"assumptions[{i}].default must be a non-empty string")
            if "why" in item and item["why"] is not None and not isinstance(item["why"], str):
                errs.append(f"assumptions[{i}].why must be a string")
    elif "assumptions" in obj:
        errs.append("assumptions must be a list")
    questions = obj.get("questions")
    if isinstance(questions, list):
        for i, item in enumerate(questions):
            if not isinstance(item, dict):
                errs.append(f"questions[{i}] must be an object")
                continue
            if not nonempty_str(item.get("question")):
                errs.append(f"questions[{i}].question must be a non-empty string")
            if not isinstance(item.get("changes_build"), bool):
                errs.append(f"questions[{i}].changes_build must be true or false")
            elif item["changes_build"] and not nonempty_str(item.get("why")):
                errs.append(f"questions[{i}].why must explain how the answer changes the build")
            if "why" in item and item["why"] is not None and not isinstance(item["why"], str):
                errs.append(f"questions[{i}].why must be a string")
    elif "questions" in obj:
        errs.append("questions must be a list")
    return errs


def normalise_intake(obj: dict) -> dict:
    """Normalised intake: stable assumption ids, only build-changing questions kept."""
    assumptions = []
    for i, a in enumerate(obj.get("assumptions") or [], 1):
        assumptions.append({
            "id": f"A-{i}",
            "text": a["text"].strip(),
            "default": a["default"].strip(),
            "why": (a.get("why") or "").strip() if isinstance(a.get("why"), str) else "",
        })
    questions, dropped = [], []
    for q in obj.get("questions") or []:
        item = {"question": q["question"].strip(),
                "changes_build": bool(q.get("changes_build")),
                "why": (q.get("why") or "").strip() if isinstance(q.get("why"), str) else ""}
        if item["changes_build"]:
            questions.append(item)
        else:
            dropped.append(item)
    for i, q in enumerate(questions, 1):
        q["id"] = f"Q-{i}"
    return {
        "summary": obj["summary"].strip(),
        "assumptions": assumptions,
        "questions": questions,
        "dropped_questions": dropped,
        "status": "needs_input" if questions else "ready",
    }


def run_intake(request: str, client, cfg: dict, *, calls: list, task_id: str,
               max_rounds: int = 3) -> dict:
    """Run the INTAKE stage.  Returns the normalised intake (with model/counts)."""
    if not nonempty_str(request):
        raise VibeError("request is empty")
    raw, used = ask_json(
        "intake", client, cfg,
        lambda repair: build_intake_messages(request.strip(), repair),
        validate_intake, calls=calls, task_id=task_id, max_rounds=max_rounds,
    )
    intake = normalise_intake(raw)
    intake["request"] = request.strip()
    intake["model"] = used
    return intake


# ---------------------------------------------------------------------------
# Offline preview: what run_intake would accept/reject, and why.
# ---------------------------------------------------------------------------
# preview_intake sends nothing, writes nothing and takes no client/cfg, so it
# can never spend quota or touch disk.  It applies the exact gates run_intake
# applies (non-empty request, validate_intake on the reply, normalise_intake
# on success) and reports sizes/counts only for the request and prompt: the
# request text is never echoed, so preview output is safe to print or log
# even when the request contains a secret.  Inputs past the caps below are
# refused by the preview itself (fail closed, reason stated) rather than
# copied around unbounded; run_intake has no such caps, and the error says so.

MAX_PREVIEW_REQUEST_CHARS = 20_000
MAX_PREVIEW_REPLY_CHARS = 262_144
_MAX_PREVIEW_ITEMS = 500        # assumptions or questions in one reply
_MAX_PREVIEW_FIELD_CHARS = 10_000
_MAX_IGNORED_KEYS_SHOWN = 20
_LONG_REQUEST_CHARS = 4_000     # warning only: prompt grows with the request
_REPLY_KEYS = ("summary", "assumptions", "questions")


def _preview_reply(reply) -> dict:
    """Validate (and, when valid, normalise) a candidate intake reply offline."""
    out = {"valid": False, "errors": [], "ignored_keys": [],
           "counts": None, "intake": None}
    if isinstance(reply, str):
        if len(reply) > MAX_PREVIEW_REPLY_CHARS:
            out["errors"] = [
                f"reply is {len(reply)} chars, over the "
                f"{MAX_PREVIEW_REPLY_CHARS}-char preview cap (refused, not parsed)"]
            return out
        try:
            reply = extract_json(reply)
        except (ValueError, RecursionError):
            out["errors"] = ["reply was not valid JSON (truncated or malformed)"]
            return out
    if not isinstance(reply, dict):
        out["errors"] = validate_intake(reply)
        return out
    # Bound the work normalise_intake would copy before validating.
    for key in ("assumptions", "questions"):
        value = reply.get(key)
        if isinstance(value, list) and len(value) > _MAX_PREVIEW_ITEMS:
            out["errors"].append(
                f"{key} has {len(value)} items, over the "
                f"{_MAX_PREVIEW_ITEMS}-item preview cap (refused)")
    fields = [reply.get("summary")]
    for key in ("assumptions", "questions"):
        value = reply.get(key)
        if isinstance(value, list):
            for item in value[:_MAX_PREVIEW_ITEMS]:
                if isinstance(item, dict):
                    fields.extend(item.get(f) for f in
                                  ("text", "default", "question", "why"))
    if any(isinstance(f, str) and len(f) > _MAX_PREVIEW_FIELD_CHARS for f in fields):
        out["errors"].append(
            f"a reply field exceeds the {_MAX_PREVIEW_FIELD_CHARS}-char "
            "preview cap (refused)")
    if out["errors"]:
        return out
    out["ignored_keys"] = sorted(
        str(k)[:64] for k in reply if k not in _REPLY_KEYS
    )[:_MAX_IGNORED_KEYS_SHOWN]
    out["errors"] = validate_intake(reply)
    if out["errors"]:
        return out
    intake = normalise_intake(reply)
    out["valid"] = True
    out["intake"] = intake
    out["counts"] = {
        "assumptions": len(intake["assumptions"]),
        "questions": len(intake["questions"]),
        "dropped_questions": len(intake["dropped_questions"]),
    }
    return out


def preview_intake(request, reply=None, *, max_rounds: int = 3) -> dict:
    """Offline preview of the INTAKE stage: sends nothing, writes nothing.

    Reports whether ``run_intake`` would accept ``request`` (and, when a
    candidate model ``reply`` -- dict or raw reply text -- is supplied,
    whether that reply would pass validation and what it would normalise
    to), with the reasons for any rejection.  ``status`` is ``rejected``,
    ``ready_to_send`` (request only), or the normalised intake status
    (``ready`` / ``needs_input``) when a valid reply is previewed.
    """
    errors: list[str] = []
    warnings: list[str] = []
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 1:
        errors.append("max_rounds must be an integer >= 1")
    request_info = {"chars": 0, "stripped_chars": 0}
    prompt = None
    if not isinstance(request, str):
        errors.append("request must be a string (run_intake: request is empty)")
    else:
        stripped = request.strip()
        request_info = {"chars": len(request), "stripped_chars": len(stripped)}
        if not stripped:
            errors.append("request is empty")
        elif len(request) > MAX_PREVIEW_REQUEST_CHARS:
            errors.append(
                f"request is {len(request)} chars, over the "
                f"{MAX_PREVIEW_REQUEST_CHARS}-char preview cap "
                "(refused by preview; run_intake itself has no cap)")
        else:
            messages = build_intake_messages(stripped)
            sizes = [len(m["content"]) for m in messages]
            prompt = {"messages": len(messages), "system_chars": sizes[0],
                      "user_chars": sizes[1], "total_chars": sum(sizes)}
            if len(stripped) > _LONG_REQUEST_CHARS:
                warnings.append(
                    f"long request ({len(stripped)} chars): the whole request "
                    "is sent verbatim in the intake prompt")
    reply_info = _preview_reply(reply) if reply is not None else None
    if reply_info is not None:
        if reply_info["ignored_keys"]:
            warnings.append(
                "reply keys ignored by intake: "
                + ", ".join(reply_info["ignored_keys"]))
        counts = reply_info["counts"]
        if counts and counts["dropped_questions"]:
            warnings.append(
                f"{counts['dropped_questions']} question(s) would be dropped "
                "(changes_build is false) and never block the build")
        if counts and not counts["assumptions"]:
            warnings.append("no assumptions recorded: every gap would need "
                            "to be obvious or asked about")
    accepted = not errors and (reply_info is None or reply_info["valid"])
    if not accepted:
        status = "rejected"
    elif reply_info is not None:
        status = reply_info["intake"]["status"]
    else:
        status = "ready_to_send"
    return {
        "stage": "intake",
        "preview": True,
        "sends": False,
        "writes": False,
        "accepted": accepted,
        "status": status,
        "errors": errors + (reply_info["errors"] if reply_info else []),
        "warnings": warnings,
        "request": request_info,
        "prompt": prompt,
        "max_rounds": max_rounds if isinstance(max_rounds, int)
                      and not isinstance(max_rounds, bool) else None,
        "worst_case_model_calls": max_rounds if not errors else None,
        "reply": reply_info,
    }


def format_intake_preview(preview) -> str:
    """Short human-readable rendering of preview_intake output (bounded)."""
    if not isinstance(preview, dict) or "status" not in preview:
        return "intake preview: rejected (no valid preview to show)"
    lines = [
        f"intake preview: {preview['status']} "
        "(offline: sends nothing, writes nothing)"
    ]
    prompt = preview.get("prompt")
    if isinstance(prompt, dict):
        lines.append(
            f"  prompt: {prompt.get('messages')} messages, "
            f"{prompt.get('total_chars')} chars; worst case "
            f"{preview.get('worst_case_model_calls')} model call(s)")
    for err in (preview.get("errors") or [])[:20]:
        lines.append(f"  rejected: {str(err)[:300]}")
    for warn in (preview.get("warnings") or [])[:20]:
        lines.append(f"  warning: {str(warn)[:300]}")
    reply = preview.get("reply")
    intake = reply.get("intake") if isinstance(reply, dict) else None
    if isinstance(intake, dict):
        lines.append(f"  summary: {str(intake.get('summary', ''))[:300]}")
        counts = reply.get("counts") or {}
        lines.append(
            f"  assumptions: {counts.get('assumptions')}, "
            f"questions: {counts.get('questions')}, "
            f"dropped: {counts.get('dropped_questions')}")
        for q in (intake.get("questions") or [])[:20]:
            lines.append(f"  {q.get('id')}: {str(q.get('question', ''))[:300]}")
    return "\n".join(lines[:60])
