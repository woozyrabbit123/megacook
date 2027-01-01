#!/usr/bin/env python3
"""Council scoreboard: SOLO arm vs COUNCIL arm, graded on evidence.

Usage:
    python3 council/run_council.py --all
    python3 council/run_council.py --task b01-habit-tick-idempotent
    python3 council/run_council.py --all --dry-run

Arms (per task):
  SOLO     one strong model answers once.
  COUNCIL  proposer (same strong model) -> falsifier (different family, must try to
           break the proposal) -> arbiter (third family, decides the final answer).

Grading:
  * Every answer is verified by council/verify.py against real evidence (tests,
    executed code, live validator outcomes, source document anchors).
  * A separate grader model that took part in neither arm sees the two answers
    labelled X/Y in a deterministic blinded order and judges them against the
    agent-independent ground-truth evidence. It never sets the score; the
    programmatic evidence does. Its agreement with the evidence is recorded.

The scoreboard row is append-only JSONL with no personal data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from council import common, verify  # noqa: E402
from council.model_client import ModelClient, QuotaError  # noqa: E402

DEFAULT_MODELS = {
    "solo": common.SOLO_MODEL,
    "proposer": common.SOLO_MODEL,
    "falsifier": common.FALSIFIER_MODEL,
    "arbiter": common.ARBITER_MODEL,
    "grader": common.GRADER_MODEL,
}

ANSWER_ONLY = ("Return ONLY one JSON object that matches the required format. "
               "No prose, no markdown, no code fences.")


def _clip(text, n=1200):
    if not isinstance(text, str):
        return ""
    return text if len(text) <= n else text[:n] + f"...[{len(text) - n} more chars]"


CALL_ROLES = ("solo", "proposer", "falsifier", "arbiter", "grader")


def _call_meta(r):
    """Per-role call provenance stored in the scoreboard row."""
    return {
        "model": r.get("model"),
        "served_by": r.get("served_by"),
        "transport": r.get("transport"),
        "finish_reason": r.get("finish_reason"),
        "usage": r.get("usage"),
        "ok": r.get("ok"),
        "error": r.get("error"),
    }


def _served_by_matches(configured, served_by):
    """Does the model that actually answered match the configured model id?

    Returns None when the transport did not report served_by (unknown, not a
    proven mismatch), else True/False.
    """
    if served_by is None:
        return None
    s = str(served_by).strip()
    candidates = {configured}
    if configured.startswith("go/"):
        candidates.add(configured[3:])
    elif configured.startswith("local/"):
        candidates.add(configured[6:])
    return s in candidates


def solo_messages(task):
    return [{"role": "user", "content":
             task["prompt"] + "\n\n" + task["answer_hint"] + "\n" + ANSWER_ONLY}]


def proposer_messages(task):
    return [{"role": "user", "content":
             task["prompt"] + "\n\n" + task["answer_hint"] +
             "\nAdd one extra field \"reasoning\" (one or two sentences). "
             "Return ONLY one JSON object. No prose, no code fences."}]


def falsifier_messages(task, proposal_json):
    return [{"role": "user", "content":
             "You are the FALSIFIER in a three-role council (proposer, falsifier, arbiter).\n"
             "Your only job is to attack the PROPOSER'S ANSWER below: check it against the "
             "task statement, look for an error, a wrong line number, a missed case, or an "
             "unsupported claim. Be concrete. Do not praise it.\n\n"
             "TASK:\n" + task["prompt"] + "\n\nANSWER FORMAT: " + task["answer_hint"] + "\n\n"
             "PROPOSER'S ANSWER:\n" + proposal_json + "\n\n"
             "Return ONLY one JSON object: {\"verdict\": \"SOUND\" or \"FLAWED\", "
             "\"issues\": [\"...\"], \"suggested_answer\": <corrected answer object, or null "
             "if the proposal is sound>}."}]


def arbiter_messages(task, proposal_json, falsifier_json):
    return [{"role": "user", "content":
             "You are the ARBITER in a three-role council. Decide on the evidence in the task "
             "itself; defer to neither role.\n\n"
             "TASK:\n" + task["prompt"] + "\n\nANSWER FORMAT: " + task["answer_hint"] + "\n\n"
             "PROPOSER'S ANSWER:\n" + proposal_json + "\n\n"
             "FALSIFIER'S CRITIQUE:\n" + falsifier_json + "\n\n"
             "Produce the council's final answer. Return ONLY one JSON object in the answer "
             "format (no reasoning field, no prose, no code fence)."}]


def grader_messages(task, answers_by_label):
    return [{"role": "user", "content":
             "You are grading two anonymous answers, X and Y, to the task below. You do not "
             "know and cannot tell who wrote them. Grade each one against the verified "
             "ground truth.\n\n"
             "TASK: " + task["title"] + "\nANSWER FORMAT: " + task["answer_hint"] + "\n\n"
             "ANSWER X:\n" + json.dumps(answers_by_label["X"], ensure_ascii=False) + "\n\n"
             "ANSWER Y:\n" + json.dumps(answers_by_label["Y"], ensure_ascii=False) + "\n\n"
             "VERIFIED GROUND TRUTH:\n" + task["ground_truth"] + "\n\n"
             "Return ONLY one JSON object: {\"X\": {\"score\": <0..1>, \"claims_survived\": "
             "[\"...\"]}, \"Y\": {\"score\": <0..1>, \"claims_survived\": [\"...\"]}, "
             "\"winner\": \"X\" or \"Y\" or \"TIE\", \"why\": \"<one sentence>\"}."}]


def blind_map(run_id, task_id):
    """Deterministic blinded label -> arm mapping for (run_id, task_id)."""
    digest = hashlib.sha256(f"{run_id}:{task_id}".encode()).hexdigest()
    if int(digest[:8], 16) % 2 == 0:
        return {"X": "solo", "Y": "council"}
    return {"X": "council", "Y": "solo"}


def _required_keys(task):
    kind = task["verify"]["kind"]
    if kind in ("bug_js_tests", "bug_py_behaviour"):
        return ("line", "new")
    if kind == "config_predictions":
        return tuple(task["verify"]["params"]["cases"])
    if kind == "ranking_scores":
        return tuple(task["verify"]["params"]["events"]) + ("winner",)
    if kind == "doc_facts":
        return tuple(f["key"].split(".")[0] for f in task["verify"]["params"]["facts"])
    return ()


def run_arm_calls(client, model, messages, max_tokens, task_id):
    res = client.chat(model, messages, max_tokens=max_tokens, task_id=task_id)
    return res


def run_task(task, client, models=None, run_id="run", scorer=verify.verify,
             scoreboard_path=None, verbose=True):
    """Run both arms and the blind grader for one task. Returns the row dict."""
    models = dict(DEFAULT_MODELS if models is None else models)
    tid = task["id"]
    record: dict = {
        "schema": common.SCHEMA,
        "ts": common.utcnow(),
        "run_id": run_id,
        "task_id": tid,
        "task_type": task["type"],
        "title": task["title"],
        "task_sha256": common.sha256_text(common.canonical_json(
            {"id": tid, "prompt": task["prompt"], "verify": task["verify"]})),
        "suite_sha256": common.suite_sha256([task]),
        "models": models,
        "transports": {role: common.transport(m) for role, m in models.items()},
    }
    calls = {"solo": 0, "council": 0, "grader": 0}
    times = {"solo": 0.0, "council": 0.0, "grader": 0.0}
    raw = {}
    meta = {}

    # ---- SOLO arm
    r = run_arm_calls(client, models["solo"], solo_messages(task), 2500, f"{run_id}-{tid}-solo")
    calls["solo"] += r.get("attempts", 1)
    times["solo"] += r.get("seconds", 0.0)
    raw["solo"] = _clip(r.get("content", "") if r.get("ok") else (r.get("error") or ""))
    meta["solo"] = _call_meta(r)
    solo_answer, solo_err = (common.parse_json_answer(r["content"], _required_keys(task))
                             if r.get("ok") else (None, r.get("error") or "call failed"))

    # ---- COUNCIL arm
    rp = run_arm_calls(client, models["proposer"], proposer_messages(task), 2500,
                       f"{run_id}-{tid}-proposer")
    calls["council"] += rp.get("attempts", 1)
    times["council"] += rp.get("seconds", 0.0)
    raw["proposer"] = _clip(rp.get("content", "") if rp.get("ok") else (rp.get("error") or ""))
    meta["proposer"] = _call_meta(rp)
    proposal, prop_err = (common.parse_json_answer(rp["content"], _required_keys(task))
                          if rp.get("ok") else (None, rp.get("error") or "call failed"))
    proposal = proposal or {}

    rf = run_arm_calls(client, models["falsifier"], falsifier_messages(
        task, json.dumps(proposal, ensure_ascii=False)), 3000, f"{run_id}-{tid}-falsifier")
    calls["council"] += rf.get("attempts", 1)
    times["council"] += rf.get("seconds", 0.0)
    raw["falsifier"] = _clip(rf.get("content", "") if rf.get("ok") else (rf.get("error") or ""))
    meta["falsifier"] = _call_meta(rf)
    critique, crit_err = (common.parse_json_answer(rf["content"], ("verdict",))
                          if rf.get("ok") else (None, rf.get("error") or "call failed"))
    critique = critique or {"verdict": None, "issues": [], "suggested_answer": None}

    ra = run_arm_calls(client, models["arbiter"], arbiter_messages(
        task, json.dumps(proposal, ensure_ascii=False), json.dumps(critique, ensure_ascii=False)),
        2500, f"{run_id}-{tid}-arbiter")
    calls["council"] += ra.get("attempts", 1)
    times["council"] += ra.get("seconds", 0.0)
    raw["arbiter"] = _clip(ra.get("content", "") if ra.get("ok") else (ra.get("error") or ""))
    meta["arbiter"] = _call_meta(ra)
    council_answer, council_err = (common.parse_json_answer(ra["content"], _required_keys(task))
                                   if ra.get("ok") else (None, ra.get("error") or "call failed"))

    # ---- programmatic evidence (authoritative)
    # Snapshot protected artifacts first: no answer (or code it injects) may
    # rewrite the scoreboard/roll-up (including a custom --out) while graded.
    extra_protected = (scoreboard_path,) if scoreboard_path is not None else ()
    snap = verify.snapshot_protected(extra=extra_protected)

    def _score(ans):
        if scorer is verify.verify:
            return verify.verify(task, ans, extra_protected=extra_protected)
        return scorer(task, ans)

    ver = {}
    for arm, ans, err in (("solo", solo_answer, solo_err), ("council", council_answer, council_err)):
        if ans is None:
            ver[arm] = {"ok": True, "error": None, "score": 0.0,
                        "passed": False, "claims": [],
                        "evidence_summary": f"no usable answer: {err}"}
        else:
            ver[arm] = _score(ans)
    if proposal:
        ver["proposal"] = _score(proposal)
    else:
        ver["proposal"] = {"ok": True, "error": None, "score": 0.0,
                           "passed": False, "claims": [],
                           "evidence_summary": "no usable proposal answer"}
    verify.check_protected(snap)
    failed = [arm for arm in ("solo", "council", "proposal")
              if ver[arm].get("ok") is False]
    if failed:
        detail = {arm: ver[arm].get("error") for arm in failed}
        raise verify.VerifyError(
            f"verifier failed for {', '.join(failed)}; refusing to record the row: {detail}")

    # ---- blind grader (opinion only; never sets the score)
    bmap = blind_map(run_id, tid)
    answers_by_label = {
        "X": solo_answer if bmap["X"] == "solo" else council_answer,
        "Y": solo_answer if bmap["Y"] == "solo" else council_answer,
    }
    answers_by_label = {k: (v if v is not None else {"_unparseable": True}) for k, v in answers_by_label.items()}
    rg = run_arm_calls(client, models["grader"], grader_messages(task, answers_by_label), 3000,
                       f"{run_id}-{tid}-grader")
    calls["grader"] += rg.get("attempts", 1)
    times["grader"] += rg.get("seconds", 0.0)
    raw["grader"] = _clip(rg.get("content", "") if rg.get("ok") else (rg.get("error") or ""))
    meta["grader"] = _call_meta(rg)
    grader_out, grader_err = (common.parse_json_answer(rg["content"], ("winner",))
                              if rg.get("ok") else (None, rg.get("error") or "call failed"))

    scores = {"solo": ver["solo"]["score"], "council": ver["council"]["score"]}
    if scores["council"] > scores["solo"]:
        winner = "council"
    elif scores["solo"] > scores["council"]:
        winner = "solo"
    else:
        winner = "tie"

    grader_win_label = grader_out.get("winner") if isinstance(grader_out, dict) else None
    if grader_win_label == "TIE":
        grader_winner_arm = "tie"
    elif grader_win_label in ("X", "Y"):
        grader_winner_arm = bmap[grader_win_label]
    else:
        grader_winner_arm = None

    ka, kb = verify.answer_key(task, solo_answer), verify.answer_key(task, council_answer)
    agree = ka is not None and kb is not None and ka == kb

    served_by = {role: meta.get(role, {}).get("served_by") for role in CALL_ROLES}
    served_by_mismatches = {}
    for role in CALL_ROLES:
        configured = models.get(role)
        served = meta.get(role, {}).get("served_by")
        if configured and _served_by_matches(configured, served) is False:
            served_by_mismatches[role] = {"configured": configured, "served_by": served}

    record.update({
        "answers": {"solo": solo_answer, "council": council_answer},
        "parse_errors": {"solo": solo_err if not solo_answer else None,
                         "proposer": prop_err if not proposal else None,
                         "falsifier": crit_err,
                         "arbiter": council_err if not council_answer else None,
                         "grader": grader_err if not grader_out else None},
        "raw": raw,
        "call_meta": meta,
        "served_by": served_by,
        "served_by_mismatches": served_by_mismatches,
        "council": {
            "proposer": proposal,
            "falsifier": {"verdict": critique.get("verdict"), "issues": critique.get("issues"),
                          "suggested_answer": critique.get("suggested_answer")},
            "arbiter_changed": bool(council_answer is not None
                                    and verify.answer_key(task, proposal) != verify.answer_key(task, council_answer)),
        },
        "verification": ver,
        "grader": {
            "model": models["grader"],
            "served_by": meta["grader"].get("served_by"),
            "blind": bmap,
            "raw": grader_out,
            "winner_arm": grader_winner_arm,
            "agrees_with_evidence": (grader_winner_arm == winner) if grader_winner_arm else None,
        },
        "agree": agree,
        "score": scores,
        "calls_used": {"solo": calls["solo"], "council": calls["council"],
                       "grader": calls["grader"], "total": sum(calls.values())},
        "time_s": {k: round(v, 2) for k, v in times.items()},
        "winner": winner,
    })
    record["time_s"]["total"] = round(sum(times.values()), 2)

    if scoreboard_path is not None:
        common.append_row(scoreboard_path, record)
    if verbose:
        print(f"[{tid}] winner={winner} score solo={scores['solo']} council={scores['council']} "
              f"agree={agree} grader_agrees={record['grader']['agrees_with_evidence']} "
              f"calls={record['calls_used']['total']} time={record['time_s']['total']}s")
        if served_by_mismatches:
            print(f"[{tid}] WARNING served_by mismatch: "
                  f"{json.dumps(served_by_mismatches, ensure_ascii=False)}")
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", action="append", default=[], help="task id (repeatable)")
    ap.add_argument("--all", action="store_true", help="run every task in council/tasks")
    ap.add_argument("--router", default="http://127.0.0.1:8787")
    ap.add_argument("--out", default=str(common.SCOREBOARD))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--solo-model", default=DEFAULT_MODELS["solo"])
    ap.add_argument("--proposer-model", default=DEFAULT_MODELS["proposer"])
    ap.add_argument("--falsifier-model", default=DEFAULT_MODELS["falsifier"])
    ap.add_argument("--arbiter-model", default=DEFAULT_MODELS["arbiter"])
    ap.add_argument("--grader-model", default=DEFAULT_MODELS["grader"])
    ap.add_argument("--min-or-remaining", type=int, default=10,
                    help="refuse to start when OpenRouter free-tier remaining is below this")
    ap.add_argument("--dry-run", action="store_true", help="print plan without calling models")
    args = ap.parse_args(argv)

    tasks = common.load_tasks() if args.all else [common.load_task(t) for t in args.task]
    if not tasks:
        ap.error("give --task <id> or --all")
    models = {"solo": args.solo_model, "proposer": args.proposer_model,
              "falsifier": args.falsifier_model, "arbiter": args.arbiter_model,
              "grader": args.grader_model}
    run_id = args.run_id or common.sha256_text(common.utcnow() + json.dumps(models))[:12]

    if args.dry_run:
        for t in tasks:
            print(f"{t['id']} [{t['type']}] prompt={len(t['prompt'])} chars "
                  f"answer_hint={len(t['answer_hint'])} chars blind={blind_map(run_id, t['id'])}")
        print("models:", json.dumps(models))
        return 0

    client = ModelClient(args.router, min_or_remaining=args.min_or_remaining)
    uses_router = any(common.transport(m) == "megacook-router" for m in models.values())
    uses_go = any(common.transport(m) == "opencode-go" for m in models.values())
    if uses_router:
        h = client.router.health()
        if h.get("status") != "ok":
            print("router not healthy:", h, file=sys.stderr)
            return 2
        if h.get("free_only") is not True:
            print("router is not reporting free_only=true; refusing to spend", file=sys.stderr)
            return 2
        try:
            client.router.guard_quota(list(models.values()))
        except QuotaError as e:
            print(str(e), file=sys.stderr)
            return 3
    if uses_go:
        u = client.opencode_go_usage()
        print("opencode-go usage percent:", u)
        if not u or not client.go_key:
            print("OpenCode Go key missing or usage unreadable; cannot run go/ models",
                  file=sys.stderr)
            return 2
        if (u.get("rolling") or 0) >= 90:
            print("OpenCode Go rolling window >= 90%; refusing to start", file=sys.stderr)
            return 3

    print(f"run_id={run_id} out={args.out} tasks={[t['id'] for t in tasks]}")
    rc = 0
    for t in tasks:
        try:
            run_task(t, client, models=models, run_id=run_id, scoreboard_path=args.out)
        except QuotaError as e:
            print(str(e), file=sys.stderr)
            rc = 3
            break
        except verify.VerifyError as e:
            print(f"[{t['id']}] verification failed; row not recorded: {e}", file=sys.stderr)
            rc = 4
            continue
        if uses_router:
            remaining = client.router.openrouter_remaining()
            if remaining is not None:
                print(f"   OpenRouter free-tier remaining: {remaining}")
                if remaining < 3:
                    print("stopping: OpenRouter quota nearly exhausted", file=sys.stderr)
                    rc = 3
                    break
    if uses_go:
        print("opencode-go usage percent after run:", client.opencode_go_usage())
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
