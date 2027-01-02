#!/usr/bin/env python3
"""Weekly roll-up for the council scoreboard.

Reads council/scoreboard.jsonl and answers the board's questions:
  * council win rate vs solo
  * cost per win (all transports used bill nothing per call at the margin, so
    cost is measured in model calls and wall-clock seconds; USD is 0)
  * which models / roles add value, and what to drop
  * routing recommendation per task type

Usage:
    python3 council/rollup.py
    python3 council/rollup.py --in council/scoreboard.jsonl --json-out council/rollup.json --md-out council/rollup.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from council import common  # noqa: E402


# A single arm of one council task cannot legitimately run for a week
# or make a million model calls; caps keep finite per-row values from
# summing to inf (or overflowing float conversion) in the roll-up.
MAX_TIME_S = 7 * 24 * 3600
MAX_CALLS_USED = 1_000_000


def _finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    # Ints are always finite; math.isfinite(huge_int) raises OverflowError.
    return isinstance(value, int) or math.isfinite(value)


def _validate_row(row, index: int) -> None:
    """Refuse forged/malformed rows instead of trusting or crashing on them.

    The roll-up's keep/drop and routing calls are only as honest as the
    rows: a ``winner`` contradicting the recorded scores, NaN/out-of-range
    scores, negative call/time costs or wrong-typed fields raise
    ``ValueError`` naming the row. Optional blocks may be absent (legacy
    rows) but never malformed.
    """
    def bad(reason):
        raise ValueError(f"scoreboard row {index}: {reason}")

    if not isinstance(row, dict):
        bad("not an object")
    if not isinstance(row.get("task_id"), str) or not row["task_id"]:
        bad("task_id must be a non-empty string")
    if "ts" in row and not isinstance(row["ts"], str):
        bad("ts must be a string")
    if "task_type" in row and row["task_type"] is not None \
            and not isinstance(row["task_type"], str):
        bad("task_type must be a string")
    score = row.get("score")
    if not isinstance(score, dict):
        bad("score must be an object")
    for arm in ("solo", "council"):
        value = score.get(arm)
        if not _finite_number(value) or not 0.0 <= value <= 1.0:
            bad(f"score.{arm} must be a finite number in [0, 1]")
    expected = ("council" if score["council"] > score["solo"]
                else "solo" if score["solo"] > score["council"] else "tie")
    if row.get("winner") != expected:
        bad(f"winner {row.get('winner')!r} contradicts scores "
            f"solo={score['solo']} council={score['council']}")
    if "agree" in row and not isinstance(row["agree"], bool):
        bad("agree must be a boolean")
    mismatches = row.get("served_by_mismatches")
    if mismatches is not None and not isinstance(mismatches, dict):
        bad("served_by_mismatches must be an object")
    calls = row.get("calls_used")
    if calls is not None:
        if not isinstance(calls, dict):
            bad("calls_used must be an object")
        for key, value in calls.items():
            if not isinstance(value, int) or isinstance(value, bool) \
                    or not 0 <= value <= MAX_CALLS_USED:
                bad(f"calls_used.{key} must be an int in [0, {MAX_CALLS_USED}]")
    times = row.get("time_s")
    if times is not None:
        if not isinstance(times, dict):
            bad("time_s must be an object")
        for key, value in times.items():
            if not _finite_number(value) or not 0 <= value <= MAX_TIME_S:
                bad(f"time_s.{key} must be a finite number in [0, {MAX_TIME_S}]")
    models = row.get("models")
    if models is not None:
        if not isinstance(models, dict) or not all(
                v is None or isinstance(v, str) for v in models.values()):
            bad("models must map roles to model id strings")
    grader = row.get("grader")
    if grader is not None:
        if not isinstance(grader, dict):
            bad("grader must be an object")
        agrees = grader.get("agrees_with_evidence")
        if agrees is not None and not isinstance(agrees, bool):
            bad("grader.agrees_with_evidence must be a boolean or null")
    verification = row.get("verification")
    if verification is not None:
        if not isinstance(verification, dict):
            bad("verification must be an object")
        proposal = verification.get("proposal")
        if proposal is not None:
            if not isinstance(proposal, dict):
                bad("verification.proposal must be an object")
            prop_score = proposal.get("score")
            if prop_score is not None and (
                    not _finite_number(prop_score)
                    or not 0.0 <= prop_score <= 1.0):
                bad("verification.proposal.score must be finite in [0, 1]")
    council = row.get("council")
    if council is not None:
        if not isinstance(council, dict):
            bad("council must be an object")
        if "arbiter_changed" in council \
                and not isinstance(council["arbiter_changed"], bool):
            bad("council.arbiter_changed must be a boolean")
        falsifier = council.get("falsifier")
        if falsifier is not None:
            if not isinstance(falsifier, dict):
                bad("council.falsifier must be an object")
            verdict = falsifier.get("verdict")
            if verdict is not None and not isinstance(verdict, str):
                bad("council.falsifier.verdict must be a string or null")


def _latest_rows(rows):
    """One row per task_id: the most recent run."""
    latest = {}
    for r in rows:
        k = r["task_id"]
        if k not in latest or r.get("ts", "") >= latest[k].get("ts", ""):
            latest[k] = r
    return latest


def build_rollup(rows):
    if not isinstance(rows, (list, tuple)):
        raise ValueError("scoreboard rows must be a list")
    for i, row in enumerate(rows):
        _validate_row(row, i)
    latest = _latest_rows(rows)
    voided = []
    scored = {}
    for tid, r in sorted(latest.items()):
        mismatches = r.get("served_by_mismatches") or {}
        if mismatches:
            # A role was served by a different model than the one configured
            # (family distinctness lost). The round is void, not a datapoint.
            voided.append({"task_id": tid, "served_by_mismatches": mismatches})
            continue
        scored[tid] = r
    by_task = []
    counts = {"council": 0, "solo": 0, "tie": 0}
    sc = {"council": [], "solo": []}
    calls = {"council": 0, "solo": 0, "grader": 0}
    secs = {"council": 0.0, "solo": 0.0, "grader": 0.0}
    agree = 0
    grader_agree = 0
    grader_judged = 0

    roles = {
        "proposer_only_kept": 0,
        "arbiter_changed": 0,
        "arbiter_change_improved": 0,
        "arbiter_change_hurt": 0,
        "falsifier_flagged": 0,
        "falsifier_flagged_then_improved": 0,
    }
    falsifier_verdicts = defaultdict(int)
    model_stats = defaultdict(lambda: {"roles": set(), "tasks": 0, "wins": 0, "losses": 0, "ties": 0})
    per_type = defaultdict(lambda: {"council": 0, "solo": 0, "tie": 0})

    for tid, r in sorted(scored.items()):
        w = r["winner"]
        counts[w] += 1
        per_type[r.get("task_type") or "?"][w] += 1
        sc["council"].append(r["score"]["council"])
        sc["solo"].append(r["score"]["solo"])
        cu = r.get("calls_used") or {}
        ts = r.get("time_s") or {}
        calls["council"] += cu.get("council", 0)
        calls["solo"] += cu.get("solo", 0)
        calls["grader"] += cu.get("grader", 0)
        secs["council"] += ts.get("council", 0.0)
        secs["solo"] += ts.get("solo", 0.0)
        secs["grader"] += ts.get("grader", 0.0)
        agree += 1 if r.get("agree") else 0
        g = r.get("grader") or {}
        if g.get("agrees_with_evidence") is not None:
            grader_judged += 1
            grader_agree += 1 if g.get("agrees_with_evidence") else 0

        v = r.get("verification") or {}
        prop_score = (v.get("proposal") or {}).get("score")
        final_score = r["score"]["council"]
        fals = (r.get("council") or {}).get("falsifier") or {}
        verdict = (fals.get("verdict") or "").upper()
        if verdict:
            falsifier_verdicts[verdict] += 1
        if verdict == "FLAWED":
            roles["falsifier_flagged"] += 1
        changed = bool((r.get("council") or {}).get("arbiter_changed"))
        if changed:
            roles["arbiter_changed"] += 1
            if prop_score is not None and final_score > prop_score:
                roles["arbiter_change_improved"] += 1
                if verdict == "FLAWED":
                    roles["falsifier_flagged_then_improved"] += 1
            elif prop_score is not None and final_score < prop_score:
                roles["arbiter_change_hurt"] += 1
        else:
            roles["proposer_only_kept"] += 1

        models = r.get("models") or {}
        for role in ("solo", "proposer", "falsifier", "arbiter", "grader"):
            m = models.get(role)
            if not m:
                continue
            st = model_stats[m]
            st["roles"].add(role)
            if role in ("solo", "proposer", "falsifier", "arbiter"):
                st["tasks"] += 1
                side = "solo" if role == "solo" else "council"
                if w == "tie":
                    st["ties"] += 1
                elif w == side:
                    st["wins"] += 1
                else:
                    st["losses"] += 1

        by_task.append({
            "task_id": tid, "task_type": r.get("task_type"), "winner": w,
            "score_solo": r["score"]["solo"], "score_council": r["score"]["council"],
            "proposal_score": prop_score,
            "agree": bool(r.get("agree")),
            "grader_agrees": g.get("agrees_with_evidence"),
            "calls_solo": cu.get("solo"), "calls_council": cu.get("council"),
            "time_s": {"solo": ts.get("solo"), "council": ts.get("council")},
            "falsifier_verdict": verdict or None, "arbiter_changed": changed,
        })

    if not all(math.isfinite(v) for v in secs.values()):
        raise ValueError("scoreboard time_s totals are not finite")
    n = len(scored)
    decisive = counts["council"] + counts["solo"]

    def _mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    def _per_win(total, wins):
        return round(total / wins, 2) if wins else None

    rollup = {
        "schema": "council-rollup/1",
        "generated_at": common.utcnow(),
        "rows_total": len(rows),
        "tasks_scored": n,
        "tasks_voided": len(voided),
        "voided": voided,
        "totals": {
            "council_wins": counts["council"], "solo_wins": counts["solo"], "ties": counts["tie"],
            "council_win_rate_all_tasks": round(counts["council"] / n, 4) if n else None,
            "council_win_rate_decisive": (round(counts["council"] / decisive, 4)
                                          if decisive else None),
            "mean_score": {"solo": _mean(sc["solo"]), "council": _mean(sc["council"])},
            "agree_rate": round(agree / n, 4) if n else None,
            "blind_grader_agreement_rate": (round(grader_agree / grader_judged, 4)
                                            if grader_judged else None),
        },
        "cost": {
            "free_only": True,
            "usd": 0.0,
            "calls": {"solo": calls["solo"], "council": calls["council"], "grader": calls["grader"]},
            "calls_per_win": {"solo": _per_win(calls["solo"], counts["solo"]),
                              "council": _per_win(calls["council"], counts["council"])},
            "seconds": {k: round(v, 2) for k, v in secs.items()},
            "seconds_per_win": {"solo": _per_win(secs["solo"], counts["solo"]),
                                "council": _per_win(secs["council"], counts["council"])},
            "usd_per_win": 0.0 if counts["solo"] or counts["council"] else None,
            "note": "Cost is model calls and wall seconds; the transports recorded per row "
                    "(megacook free-only router, OpenCode Go Plus allowance, local arbiter) "
                    "bill nothing per call at the margin, so USD is 0.",
        },
        "roles": dict(roles, falsifier_verdicts=dict(falsifier_verdicts)),
        "models": {
            m: {"roles": sorted(s["roles"]), "tasks": s["tasks"], "wins": s["wins"],
                "losses": s["losses"], "ties": s["ties"]}
            for m, s in sorted(model_stats.items())
        },
        "routing": {},
        "by_task": by_task,
    }

    # Which roles add value; what to drop.
    keep, drop = [], []
    if roles["arbiter_changed"] == 0:
        drop.append("arbiter: never changed the final answer in %d tasks; the proposal always stood"
                    % n)
    elif roles["arbiter_change_improved"] >= roles["arbiter_change_hurt"] and \
            roles["arbiter_change_improved"] > 0:
        keep.append("arbiter: changed the answer %d times and improved the verified score %d times "
                    "vs %d times hurt" % (roles["arbiter_changed"],
                                          roles["arbiter_change_improved"],
                                          roles["arbiter_change_hurt"]))
    else:
        drop.append("arbiter: its changes did not improve the verified score "
                    "(improved %d, hurt %d)" % (roles["arbiter_change_improved"],
                                                roles["arbiter_change_hurt"]))
    if roles["falsifier_flagged_then_improved"] > 0:
        keep.append("falsifier: %d of %d FLAWED flags led to a better final answer" % (
            roles["falsifier_flagged_then_improved"], roles["falsifier_flagged"]))
    else:
        drop.append("falsifier: %d FLAWED flags produced no verified improvement"
                    % roles["falsifier_flagged"])
    g_rate = rollup["totals"]["blind_grader_agreement_rate"]
    if g_rate is None:
        drop.append("grader: no verdicts recorded")
    elif g_rate >= 0.8:
        keep.append("blind grader: agreed with the verified evidence on %d/%d tasks"
                    % (grader_agree, grader_judged))
    else:
        drop.append("blind grader: agreed with the verified evidence on only %d/%d tasks"
                    % (grader_agree, grader_judged))
    rollup["keep"], rollup["drop"] = keep, drop

    # Routing per task type.
    for ttype, c in sorted(per_type.items()):
        if c["council"] > c["solo"]:
            rec = "council"
        elif c["solo"] > c["council"]:
            rec = "solo"
        else:
            rec = "hold"
        rollup["routing"][ttype] = dict(c, recommend=rec)
    return rollup


def build_trend(rows):
    """Per-day council-vs-solo trend over ALL rounds (not just latest/task).

    build_rollup() deliberately keeps one row per task, so it cannot show
    whether the council is getting better or worse over time. Voided rounds
    (served_by mismatch) and malformed rows are counted, never scored.
    Read-only: writes nothing (unlike main()'s default rollup files).
    """
    days = {}
    voided = malformed = 0
    for r in rows or []:
        if not isinstance(r, dict):
            malformed += 1
            continue
        if r.get("served_by_mismatches"):
            voided += 1
            continue
        ts = r.get("ts")
        day = "unknown"
        if isinstance(ts, str) and len(ts) >= 10:
            # Only a real YYYY-MM-DD date gets its own bucket; arbitrary
            # ts prefixes ("not-a-date", "2026-13-45") must not invent days.
            try:
                from datetime import date as _date
                _date.fromisoformat(ts[:10])
                day = ts[:10]
            except ValueError:
                pass
        winner = r.get("winner")
        score = r.get("score") if isinstance(r.get("score"), dict) else {}
        if isinstance(score.get("solo"), bool) or isinstance(score.get("council"), bool):
            malformed += 1
            continue
        try:
            solo = float(score["solo"]); council = float(score["council"])
        except (KeyError, TypeError, ValueError):
            malformed += 1
            continue
        if not (math.isfinite(solo) and math.isfinite(council)):
            malformed += 1
            continue
        if winner not in ("council", "solo", "tie"):
            malformed += 1
            continue
        slot = days.setdefault(day, {"day": day, "rounds": 0, "council": 0,
                                     "solo": 0, "tie": 0, "_solo": 0.0,
                                     "_council": 0.0, "calls": 0})
        slot["rounds"] += 1
        slot[winner] += 1
        slot["_solo"] += solo; slot["_council"] += council
        calls = r.get("calls_used") if isinstance(r.get("calls_used"), dict) else {}
        total = calls.get("total")
        if isinstance(total, (int, float)) and not isinstance(total, bool) \
                and math.isfinite(total) and total >= 0:
            slot["calls"] += total
    out = []
    for day in sorted(days):
        slot = days[day]
        n = slot["rounds"]
        decisive = slot["council"] + slot["solo"]
        out.append({
            "day": day, "rounds": n, "council_wins": slot["council"],
            "solo_wins": slot["solo"], "ties": slot["tie"],
            "council_win_rate_decisive": (round(slot["council"] / decisive, 4)
                                          if decisive else None),
            "mean_score_solo": round(slot["_solo"] / n, 4),
            "mean_score_council": round(slot["_council"] / n, 4),
            "calls": slot["calls"],
        })
    return {"schema": "council-trend/1", "days": out,
            "rounds_scored": sum(d["rounds"] for d in out),
            "rounds_voided": voided, "rows_malformed": malformed,
            "usd": 0.0, "writes_nothing": True}


def _na(v):
    return "n/a" if v is None else v


def render_md(r):
    t = r["totals"]
    c = r["cost"]
    lines = [
        "# Council scoreboard roll-up",
        "",
        f"Generated {r['generated_at']} · {r['tasks_scored']} tasks scored "
        f"({r['rows_total']} scoreboard rows)",
    ]
    if r.get("tasks_voided"):
        voided = ", ".join(f"{v['task_id']} ({', '.join(sorted(v['served_by_mismatches']))})"
                           for v in r.get("voided", []))
        lines.append(f"- {r['tasks_voided']} round(s) voided for served_by mismatch "
                     f"(substituted model; not scored): {voided}")
    lines += [
        "",
        "## Win rate",
        f"- Council {t['council_wins']} · solo {t['solo_wins']} · ties {t['ties']}",
        f"- Council win rate: {t['council_win_rate_all_tasks']} of all tasks, "
        f"{_na(t['council_win_rate_decisive'])} of decisive tasks",
        f"- Mean verified score: solo {t['mean_score']['solo']} · council {t['mean_score']['council']}",
        f"- Arms agreed on the answer: {t['agree_rate']} of tasks",
        f"- Blind grader agreed with the verified evidence: {_na(t['blind_grader_agreement_rate'])}",
        "",
        "## Cost per win (marginal USD = 0: free router pools / flat-rate allowance)",
        f"- Calls: solo {c['calls']['solo']} ({_na(c['calls_per_win']['solo'])} per solo win) · "
        f"council {c['calls']['council']} ({_na(c['calls_per_win']['council'])} per council win) · "
        f"grader {c['calls']['grader']}",
        f"- Seconds: solo {c['seconds']['solo']} ({_na(c['seconds_per_win']['solo'])} per solo win) · "
        f"council {c['seconds']['council']} ({_na(c['seconds_per_win']['council'])} per council win)",
        "",
        "## Roles",
        f"- proposer kept as final answer: {r['roles']['proposer_only_kept']} · "
        f"arbiter changed it: {r['roles']['arbiter_changed']} "
        f"(improved {r['roles']['arbiter_change_improved']}, hurt {r['roles']['arbiter_change_hurt']})",
        f"- falsifier flagged FLAWED: {r['roles']['falsifier_flagged']} "
        f"(led to improvement {r['roles']['falsifier_flagged_then_improved']}) · "
        f"verdicts {r['roles'].get('falsifier_verdicts')}",
        "",
        "Keep: " + ("; ".join(r["keep"]) if r["keep"] else "nothing yet"),
        "",
        "Drop: " + ("; ".join(r["drop"]) if r["drop"] else "nothing"),
        "",
        "## Routing by task type",
    ]
    for k, v in sorted(r["routing"].items()):
        lines.append(f"- {k}: council {v['council']} · solo {v['solo']} · tie {v['tie']} "
                     f"→ route to **{v['recommend']}**")
    lines += ["", "## Tasks", "",
              "| task | type | solo | council | winner | agree | grader agrees | calls s/c |",
              "|---|---|---|---|---|---|---|---|"]
    for b in r["by_task"]:
        lines.append(f"| {b['task_id']} | {b['task_type']} | {b['score_solo']} | "
                     f"{b['score_council']} | {b['winner']} | {b['agree']} | "
                     f"{b['grader_agrees']} | {b['calls_solo']}/{b['calls_council']} |")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", default=str(common.SCOREBOARD))
    ap.add_argument("--json-out", default=str(common.COUNCIL_DIR / "rollup.json"))
    ap.add_argument("--md-out", default=str(common.COUNCIL_DIR / "rollup.md"))
    ap.add_argument("--trend", action="store_true",
                    help="print per-day trend JSON and write nothing")
    args = ap.parse_args(argv)
    rows = common.read_rows(args.inp)
    if not rows:
        print("no scoreboard rows at", args.inp, file=sys.stderr)
        return 1
    if args.trend:
        print(json.dumps(build_trend(rows), indent=1))
        return 0
    r = build_rollup(rows)
    Path(args.json_out).write_text(
        json.dumps(r, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    Path(args.md_out).write_text(render_md(r), encoding="utf-8")
    print(render_md(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
