"""Prompt construction: one shared context pack, one different job per seat.

The pack is verbatim -- question plus every context file -- so the seat sees the same
ground truth the caller has.  Roles are mechanical: propose, attack, alternatives.  Every
seat must answer in the same fixed shape (MECHANISM -> FALSIFIER -> cheapest numeric TEST ->
PREDICTION -> CONFIDENCE), tag claims ESTABLISHED or UNVERIFIED, and write real patches and
tests when the question is about code.  Peers do not vote; the caller resolves against live
tests.
"""
from __future__ import annotations

import re
from pathlib import Path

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
