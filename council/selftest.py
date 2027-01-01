#!/usr/bin/env python3
"""Offline controls for the council scoreboard. No network, no model calls.

An eval that has never been made to fail is only a claim. These controls prove:

  * every task verifier accepts its oracle answer (1.0), rejects a wrong answer
    (<1.0) and scores an empty answer 0.0;
  * the d01 keyword check actually rejects a wrong keyword (not just a wrong
    accepted/refused boolean);
  * with a FakeClient: the arm that deserves to win wins, the blind grader
    cannot change the score, a tie is a tie, an unparseable answer scores 0
    without crashing the harness, and the blind map is deterministic + blinded;
  * the roll-up arithmetic (win rate, calls per win, routing, drop list) is right
    on known rows.

Run:  python3 council/selftest.py
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from council import common, rollup, run_council, verify  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    if not cond:
        FAILS.append(name)
    print(f"{status} {name}" + (f"  [{detail}]" if detail and not cond else ""))


class FakeClient:
    """Recorder client: returns the canned contents in call order."""

    def __init__(self, contents):
        self.contents = list(contents)
        self.calls = []
        self.calls_made = 0

    def chat(self, model, messages, max_tokens=900, temperature=0, task_id=None):
        self.calls_made += 1
        self.calls.append({"model": model, "task_id": task_id,
                           "chars": sum(len(m["content"]) for m in messages)})
        content = self.contents.pop(0) if self.contents else ""
        return {"ok": True, "model": model, "served_by": model, "content": content,
                "finish_reason": "stop", "usage": {}, "seconds": 0.01, "attempts": 1,
                "error": None}


def _grader_json(winner_label):
    return json.dumps({"X": {"score": 0.5, "claims_survived": []},
                       "Y": {"score": 0.5, "claims_survived": []},
                       "winner": winner_label, "why": "control"})


def label_for(bmap, arm):
    return "X" if bmap["X"] == arm else "Y"


def fake_sequence(task, solo, proposal, falsifier, arbiter, grader_winner_label):
    return [
        json.dumps(solo),
        json.dumps(proposal),
        json.dumps(falsifier),
        json.dumps(arbiter),
        _grader_json(grader_winner_label),
    ]


def main():
    tasks = common.load_tasks()
    check("at least five tasks defined with unique ids", len(tasks) >= 5
          and len({t["id"] for t in tasks}) == len(tasks), str([t["id"] for t in tasks]))

    # ---- 1. verifier controls on every task
    for t in tasks:
        o = verify.verify(t, t["oracle"])
        w = verify.verify(t, t["wrong"])
        e = verify.verify(t, {})
        check(f"{t['id']}: oracle scores 1.0", o["ok"] and o["score"] == 1.0,
              o.get("evidence_summary") or o.get("error"))
        check(f"{t['id']}: wrong answer scores < 1.0", w["ok"] and w["score"] < 1.0,
              str(w["score"]))
        check(f"{t['id']}: empty answer scores 0.0", e["score"] == 0.0, str(e["score"]))
        check(f"{t['id']}: oracle and wrong do not agree",
              verify.answer_key(t, t["oracle"]) != verify.answer_key(t, t["wrong"]))

    # keyword control for d01: right booleans, wrong keyword must not pass
    d01 = common.load_task("d01-free-provider-config")
    bad_kw = copy.deepcopy(d01["oracle"])
    bad_kw["B"]["keyword"] = "forbidden"
    r = verify.verify(d01, bad_kw)
    check("d01: wrong keyword rejected even with the right boolean",
          r["score"] < 1.0 and any(c["claim"].startswith("B:") and not c["survived"]
                                   for c in r["claims"]), str(r["score"]))

    # partial control: b02 mutant <= ((now <= boundary)) gets 3/4, not 4/4
    b02 = common.load_task("b02-day-window-flipped-guard")
    r = verify.verify(b02, b02["wrong"])
    check("b02: boundary-flip mutant loses exactly the boundary claim",
          0.0 < r["score"] < 1.0, str(r["score"]))

    # ---- 1b. sandbox controls: host secrets unreachable, fail closed
    host_env = Path.home() / ".hermes" / ".env"
    probe = {
        "line": 9,
        "new": ('    if __import__("pathlib").Path(' + repr(str(host_env)) + ').exists() '
                'or __import__("pathlib").Path(' + repr(str(common.REPO_ROOT)) + ').exists(): '
                'raise RuntimeError("SECRET LEAKED")\n'
                '    if now < boundary(today):'),
    }
    pr = verify.verify(b02, probe)
    check("sandbox: child cannot read host ~/.hermes/.env or the council repo",
          pr["ok"] is True and pr["score"] == 1.0 and "SECRET LEAKED" not in json.dumps(pr),
          pr.get("error") or str(pr.get("score")))
    orig_find = verify._find_bwrap
    verify._find_bwrap = lambda: None
    try:
        fr = verify.verify(b02, b02["oracle"])
    finally:
        verify._find_bwrap = orig_find
    check("sandbox: verifier fails closed when bwrap is unavailable",
          fr["ok"] is False and fr["score"] == 0.0 and "sandbox" in (fr.get("error") or "").lower(),
          str(fr.get("error")))

    # ---- 2. blind map
    m1 = run_council.blind_map("runA", "b02-day-window-flipped-guard")
    m2 = run_council.blind_map("runA", "b02-day-window-flipped-guard")
    check("blind map deterministic", m1 == m2)
    check("blind map is a bijection over arms", sorted(m1.values()) == ["council", "solo"])
    maps = {json.dumps(run_council.blind_map(f"r{i}", "t"), sort_keys=True) for i in range(20)}
    check("blind map visits both orders", len(maps) == 2, str(maps))

    # ---- 3. harness controls with FakeClient (no network)
    t = d01
    rid = "control-run"
    bmap = run_council.blind_map(rid, t["id"])

    # council right, solo wrong, grader says the right label -> honest agreement
    seq = fake_sequence(t, t["wrong"], t["oracle"], {"verdict": "FLAWED", "issues": ["D"],
                                                     "suggested_answer": t["oracle"]},
                        t["oracle"], label_for(bmap, "council"))
    fc = FakeClient(seq)
    with tempfile.TemporaryDirectory() as td:
        sb = Path(td) / "scoreboard.jsonl"
        row = run_council.run_task(t, fc, run_id=rid, scoreboard_path=sb, verbose=False)
        check("council wins when its final answer is right", row["winner"] == "council",
              json.dumps(row["score"]))
        check("council answer recorded", row["answers"]["council"] == t["oracle"])
        check("solo answer recorded", row["answers"]["solo"] == t["wrong"])
        check("scores recorded from verification",
              row["score"] == {"solo": 0.75, "council": 1.0}, json.dumps(row["score"]))
        check("agree false when answers differ", row["agree"] is False)
        check("grader judged blind and agrees", row["grader"]["agrees_with_evidence"] is True)
        check("grader blind map stored", row["grader"]["blind"] == bmap)
        check("calls counted per arm", row["calls_used"] ==
              {"solo": 1, "council": 3, "grader": 1, "total": 5}, json.dumps(row["calls_used"]))
        check("scoreboard line appended", len(common.read_rows(sb)) == 1)

        # grader tries to hand the win to the wrong answer: score must not move
        seq = fake_sequence(t, t["wrong"], t["oracle"],
                            {"verdict": "SOUND", "issues": [], "suggested_answer": None},
                            t["oracle"], label_for(bmap, "solo"))
        row2 = run_council.run_task(t, FakeClient(seq), run_id=rid,
                                    scoreboard_path=sb, verbose=False)
        check("grader cannot flip the evidence verdict", row2["winner"] == "council")
        check("grader disagreement recorded", row2["grader"]["agrees_with_evidence"] is False)
        check("second row appended", len(common.read_rows(sb)) == 2)

        # solo right, council wrong
        seq = fake_sequence(t, t["oracle"], t["wrong"],
                            {"verdict": "SOUND", "issues": [], "suggested_answer": None},
                            t["wrong"], label_for(bmap, "solo"))
        row3 = run_council.run_task(t, FakeClient(seq), run_id=rid, verbose=False)
        check("solo wins when the council final answer is wrong", row3["winner"] == "solo")

        # both right -> tie, agree True
        seq = fake_sequence(t, t["oracle"], t["oracle"],
                            {"verdict": "SOUND", "issues": [], "suggested_answer": None},
                            t["oracle"], "TIE")
        row4 = run_council.run_task(t, FakeClient(seq), run_id=rid, verbose=False)
        check("identical correct answers are a tie and agree", row4["winner"] == "tie"
              and row4["agree"] is True, json.dumps(row4["score"]))
        check("tie grader agreement true", row4["grader"]["agrees_with_evidence"] is True)

        # unparseable solo reply -> score 0, harness survives
        fc = FakeClient(["I think the answer is probably fine.", json.dumps(t["oracle"]),
                         json.dumps({"verdict": "SOUND"}), json.dumps(t["oracle"]),
                         _grader_json(label_for(bmap, "council"))])
        row5 = run_council.run_task(t, fc, run_id=rid, verbose=False)
        check("unparseable answer scores 0 and is recorded",
              row5["answers"]["solo"] is None and row5["score"]["solo"] == 0.0
              and row5["parse_errors"]["solo"], json.dumps(row5["parse_errors"]))

    # ---- 4. roll-up arithmetic on known rows
    def mk(tid, ttype, solo, council, winner, calls_s=(1, 3), prop=None, changed=False,
           fals="SOUND", agree=False, ga=True, models=None):
        return {
            "task_id": tid, "task_type": ttype, "ts": "2026-12-30T06:00:00Z",
            "winner": winner, "agree": agree,
            "score": {"solo": solo, "council": council},
            "calls_used": {"solo": calls_s[0], "council": calls_s[1], "grader": 1,
                           "total": calls_s[0] + calls_s[1] + 1},
            "time_s": {"solo": 2.0, "council": 6.0, "grader": 1.0, "total": 9.0},
            "verification": {"proposal": {"score": prop if prop is not None else council}},
            "council": {"falsifier": {"verdict": fals}, "arbiter_changed": changed},
            "grader": {"agrees_with_evidence": ga},
            "models": models or {"solo": "M_A", "proposer": "M_A", "falsifier": "M_B",
                                 "arbiter": "M_C", "grader": "M_D"},
        }

    rows = [
        mk("t1", "bug", 0.5, 1.0, "council", prop=0.5, changed=True, fals="FLAWED", ga=True),
        mk("t2", "bug", 0.75, 0.75, "tie", prop=0.75, changed=False, fals="SOUND", agree=True),
        mk("t3", "design", 1.0, 0.75, "solo", prop=0.75, changed=False, fals="SOUND", ga=False),
    ]
    rr = rollup.build_rollup(rows)
    check("rollup counts wins", (rr["totals"]["council_wins"], rr["totals"]["solo_wins"],
                                 rr["totals"]["ties"]) == (1, 1, 1))
    check("rollup win rate over all tasks = 1/3", rr["totals"]["council_win_rate_all_tasks"] == 0.3333)
    check("rollup decisive win rate = 1/2", rr["totals"]["council_win_rate_decisive"] == 0.5)
    check("rollup calls per council win = 9/1", rr["cost"]["calls_per_win"]["council"] == 9.0)
    check("rollup calls per solo win = 3/1", rr["cost"]["calls_per_win"]["solo"] == 3.0)
    check("rollup seconds per win", rr["cost"]["seconds_per_win"]["council"] == 18.0)
    check("rollup routing: bug -> council (1 council win, 1 tie)", rr["routing"]["bug"]["recommend"] ==
          "council", json.dumps(rr["routing"]))
    check("rollup routing: design -> solo", rr["routing"]["design"]["recommend"] == "solo")
    check("rollup falsifier credit when flag led to improvement",
          rr["roles"]["falsifier_flagged_then_improved"] == 1)
    check("rollup grader agreement 2/3", rr["totals"]["blind_grader_agreement_rate"] == 0.6667)
    check("rollup flags the grader for disagreement", any(s.startswith("blind grader:")
                                                          for s in rr["drop"]), str(rr["drop"]))

    # drop logic when the arbiter never changes anything
    rows_flat = [mk("u1", "bug", 1.0, 1.0, "tie", changed=False, fals="SOUND")]
    rr2 = rollup.build_rollup(rows_flat)
    check("rollup drops an idle arbiter", any(s.startswith("arbiter:")
                                              for s in rr2["drop"]), str(rr2["drop"]))
    check("rollup keeps a silent-but-agreeing grader", any(s.startswith("blind grader:")
                                                         for s in rr2["keep"]))

    # markdown renders without error and carries the numbers
    md = rollup.render_md(rr)
    check("rollup markdown mentions win rate and routing",
          "Council win rate" in md and "route to" in md)

    print()
    if FAILS:
        print(f"{len(FAILS)} control(s) FAILED: {FAILS}")
        return 1
    print("all controls passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
