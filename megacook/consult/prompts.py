"""Prompt construction: one shared context pack, one different job per seat.

The pack is verbatim -- question plus every context file -- so the seat sees the same
ground truth the caller has.  Roles are mechanical: propose, attack, alternatives.  Every
seat must answer in the same fixed shape (MECHANISM -> FALSIFIER -> cheapest numeric TEST ->
PREDICTION -> CONFIDENCE), tag claims ESTABLISHED or UNVERIFIED, and write real patches and
tests when the question is about code.  Peers do not vote; the caller resolves against live
tests.
"""
from __future__ import annotations

import hashlib
import re

from . import ROLES
from .errors import UsageError

MARKER_PREFIX = "JARVIS-CONSULT-MARKER:"
END_MARKER_PREFIX = "JARVIS-CONSULT-END:"
MARKER_RE = re.compile(r"^[A-Za-z0-9_.:-]{8,80}$")

COMMON_RULES = """\
You are one seat in a Jarvis consult panel. Other seats answer the same question in \
different roles; agreement between seats is not evidence. Use the context pack below as \
your ground truth, not your memory of the world.

Answer rules:
- Tag every factual claim ESTABLISHED (directly visible in the context pack) or UNVERIFIED \
(your reasoning or outside knowledge). Never invent file names, line numbers, commands or \
test results.
- Answer in under 150 words unless you are writing a patch or test code.
- Use exactly this shape:
MECHANISM: <how/why it works or fails>
FALSIFIER: <the observation that would prove you wrong>
TEST: <the cheapest check, with a numeric pass/fail threshold>
PREDICTION: <what you expect to happen when the test runs>
CONFIDENCE: <low|medium|high> - <one reason>
- If the question is about code, write the real patch (unified diff or exact replacement \
lines) and a real test (code that asserts the fix) instead of describing them, and say \
which existing file each one belongs in.
- Do not repeat the marker lines at the start or end of this prompt in your answer.
"""

ROLE_TEXT: dict[str, str] = {
    "propose": (
        "ROLE: PROPOSE.\n"
        "Give the best concrete answer or fix: what to change, where, and the exact patch "
        "plus a test that would fail before the change and pass after it. Prefer the "
        "smallest change that meets the stated goal. Do not spend words on alternatives."
    ),
    "attack": (
        "ROLE: ATTACK (sceptic).\n"
        "Do not restate or praise the plan. Try to break it: name the concrete failure "
        "modes, false assumptions, missing evidence, security or privacy holes, and missing "
        "tests. Rank the attacks by how likely they are to sink it. If an attack is not "
        "supported by the context pack, mark it UNVERIFIED and give the cheapest test that "
        "would confirm or kill it."
    ),
    "alternatives": (
        "ROLE: ALTERNATIVES.\n"
        "Do not defend the current plan. Offer 2-3 genuinely different approaches (not "
        "wording variants). For each: one line on how it differs, its main cost, and the "
        "cheapest test that discriminates it from the others. Finish by naming which you "
        "would pick and why."
    ),
}


def build_pack(item: str | None, question: str,
               context_files: list[tuple[str, str]]) -> str:
    """Assemble the context pack.  Content is verbatim; guard/size checks happen elsewhere."""
    q = (question or "").strip()
    if not q:
        raise UsageError("question is empty")
    lines = ["# JARVIS-CONSULT CONTEXT PACK"]
    if item:
        lines.append(f"ITEM: {item}")
    lines.append("QUESTION:")
    lines.append(q)
    if context_files:
        lines.append(f"CONTEXT FILES ({len(context_files)}):")
        for path, text in context_files:
            lines.append(f"--- FILE {path} ({len(text)} chars) ---")
            lines.append(text.rstrip("\n"))
            lines.append("--- END FILE ---")
    else:
        lines.append("CONTEXT FILES: none supplied.")
    return "\n".join(lines)


def make_marker(consult_id: str, seat_role: str, kind: str = "marker") -> str:
    prefix = END_MARKER_PREFIX if kind == "end" else MARKER_PREFIX
    marker = f"{prefix}{consult_id}:{seat_role}"
    if not MARKER_RE.match(marker):
        raise UsageError(f"invalid consult marker: {marker!r}")
    return marker


def make_end_marker(consult_id: str, seat_role: str) -> str:
    return make_marker(consult_id, seat_role, kind="end")


def build_seat_prompt(role: str, pack: str, marker: str, end_marker: str | None = None) -> str:
    """Build one seat's prompt with unique markers head and tail (delivery proof + slice)."""
    if role not in ROLES:
        raise UsageError(f"unknown seat role {role!r}; expected one of {', '.join(ROLES)}")
    if marker in pack or (end_marker and end_marker in pack):
        raise UsageError("consult marker collides with the context pack; pick a fresh id")
    tail = end_marker or marker
    return (
        marker + "\n"
        + COMMON_RULES
        + "\n" + ROLE_TEXT[role] + "\n"
        + "\n" + pack.strip() + "\n"
        + "\nAnswer now with only your answer (nothing before MECHANISM:). "
        + f"End your answer after CONFIDENCE.\n{tail}\n"
    )


# -- template inventory ------------------------------------------------------------------
# Audit which prompt text is in force (name/kind/size/sha256, plus one combined
# fingerprint to stamp a run or compare two installs) without dumping bodies into logs.
# Bodies are returned only on explicit include_body=True.  Pure reads: no filesystem, no
# writes.  Corrupt template state fails closed -- a partial listing would let an operator
# believe a seat prompt exists when build_seat_prompt would refuse or send something else.

MAX_TEMPLATE_NAME_CHARS = 64


def _validated_templates() -> list[tuple[str, str, str | None, str]]:
    """(name, kind, role, body) for common + each role, or UsageError if state is corrupt."""
    if not isinstance(COMMON_RULES, str) or not COMMON_RULES.strip():
        raise UsageError("prompt templates are corrupt: common rules missing or empty")
    if not isinstance(ROLE_TEXT, dict) or set(ROLE_TEXT) != set(ROLES):
        raise UsageError("prompt templates are corrupt: role texts do not match the roles")
    templates = [("common", "common", None, COMMON_RULES)]
    for role in ROLES:
        body = ROLE_TEXT[role]
        if not isinstance(body, str) or not body.strip():
            raise UsageError(f"prompt templates are corrupt: role {role!r} text is empty")
        templates.append((f"role:{role}", "role", role, body))
    return templates


def _template_entry(name: str, kind: str, role: str | None, body: str) -> dict:
    encoded = body.encode("utf-8")
    return {
        "name": name,
        "kind": kind,
        "role": role,
        "chars": len(body),
        "bytes": len(encoded),
        "lines": body.count("\n") + (0 if body.endswith("\n") else 1),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def list_prompt_templates() -> list[dict]:
    """Metadata for every prompt template (common first, then roles); never the bodies."""
    return [_template_entry(name, kind, role, body)
            for name, kind, role, body in _validated_templates()]


def show_prompt_template(name: str, include_body: bool = False) -> dict:
    """Metadata for one template by canonical name (``common`` / ``role:<role>``).

    The body is included only when ``include_body`` is exactly True.
    """
    if not isinstance(include_body, bool):
        raise UsageError("include_body must be True or False")
    templates = _validated_templates()
    known = [entry_name for entry_name, _kind, _role, _body in templates]
    if (not isinstance(name, str) or not name or len(name) > MAX_TEMPLATE_NAME_CHARS
            or name not in known):
        # Do not echo the rejected name: it is untrusted and may carry terminal escapes.
        raise UsageError(f"unknown prompt template; known: {', '.join(known)}")
    for entry_name, kind, role, body in templates:
        if entry_name == name:
            entry = _template_entry(entry_name, kind, role, body)
            if include_body:
                entry["body"] = body
            return entry
    raise UsageError(f"unknown prompt template; known: {', '.join(known)}")  # unreachable


def prompt_template_fingerprint() -> str:
    """One sha256 over every template's name+hash: changes iff any template text changes."""
    digest = hashlib.sha256()
    for entry in list_prompt_templates():
        digest.update(f"{entry['name']}\0{entry['sha256']}\n".encode("utf-8"))
    return digest.hexdigest()


def format_prompt_templates() -> str:
    """One log-safe line per template: name, chars, bytes, short hash.  No bodies."""
    return "\n".join(
        f"{e['name']:20s} {e['chars']:6d} chars {e['bytes']:6d} bytes  "
        f"sha256:{e['sha256'][:12]}"
        for e in list_prompt_templates())
