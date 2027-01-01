"""INTAKE stage: plain request -> summary + recorded assumptions + real questions.

Rule from the vibe-coding directive: fill gaps with sensible defaults and record
each assumption; ask only if the answer changes the build.  Questions whose
answer would not change the build are dropped from the ask list (recorded under
``dropped_questions``) so they never block a build.
"""
from __future__ import annotations

from .client import VibeError, ask_json, nonempty_str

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
