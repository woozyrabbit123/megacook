"""Offline consult assembly preview.

Wires consult seat parsing, context-pack/prompt building and the privacy
guard into one dry run: exactly what would be sent to each seat, sized and
hashed, with guard findings and blockers — prompt and question bodies are
never echoed. Sends, claims and writes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

from .consult import MAX_PACK_CHARS
from .consult.errors import ConsultError
from .consult.guard import scan
from .consult.prompts import build_pack, build_seat_prompt, make_end_marker, make_marker
from .consult.seats import parse_seats


def preview_consult(question, seats_spec, context_files=None,
                    consult_id="preview", item=None) -> dict:
    blockers, findings, seats_out = [], [], []
    try:
        seats = parse_seats(seats_spec)
    except ConsultError as exc:
        return {"verdict": "blocked", "seats": [], "findings": [],
                "blockers": [str(exc)], "pack_chars": 0}
    if not seats:
        blockers.append("no seats selected")
    try:
        pack = build_pack(item, question, list(context_files or []))
    except ConsultError as exc:
        return {"verdict": "blocked", "seats": [], "findings": [],
                "blockers": [str(exc)], "pack_chars": 0}
    if len(pack) > MAX_PACK_CHARS:
        blockers.append(
            f"context pack is {len(pack)} chars, over the "
            f"{MAX_PACK_CHARS}-char limit")
    findings = [{"rule": f.rule, "line": f.line, "label": f.label}
                for f in scan(pack)]
    if findings:
        blockers.append("privacy guard findings in context pack")
    for seat in seats:
        try:
            prompt = build_seat_prompt(
                seat.role, pack, make_marker(consult_id, seat.role),
                make_end_marker(consult_id, seat.role))
        except ConsultError as exc:
            blockers.append(str(exc))
            continue
        seats_out.append({
            "role": seat.role, "surface": seat.surface,
            "prompt_chars": len(prompt),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        })
    return {
        "verdict": "blocked" if blockers else "ready",
        "seats": seats_out, "findings": findings,
        "blockers": blockers, "pack_chars": len(pack),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m megacook.consult_preview",
        description="Preview a consult assembly offline; sends nothing.")
    ap.add_argument("question")
    ap.add_argument("--seats", default="propose:gemini,attack:perplexity,"
                                       "alternatives:deepseek")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    result = preview_consult(args.question, args.seats)
    if args.json:
        print(json.dumps(result, indent=1, sort_keys=True))
    else:
        print(f"{result['verdict']}: {len(result['seats'])} seat(s), "
              f"pack {result['pack_chars']} chars, "
              f"blockers={result['blockers']}")
    return 0 if result["verdict"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
