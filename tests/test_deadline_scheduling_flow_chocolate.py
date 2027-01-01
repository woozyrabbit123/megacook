"""Deadline scheduling flow: offline EDF plan over queue/routing/store shapes."""
import json
import math
import subprocess
import sys

import pytest

from megacook.deadline_scheduling_flow import main, plan_deadline_schedule

NOW = 1_800_000_000.0


def job(jid, deadline_in=None, est=None, **kw):
    row = {"id": jid, "state": "pending"}
    if deadline_in is not None:
        row["deadline_ts"] = NOW + deadline_in
    if est is not None:
        row["estimated_seconds"] = est
    row.update(kw)
    return row


def plan(jobs, **kw):
    payload = {"now": NOW, "jobs": jobs}
    payload.update(kw)
    return plan_deadline_schedule(payload)


def by_id(result):
    return {row["id"]: row for row in result["jobs"]}


# ---------------------------------------------------------------- EDF core

def test_edf_order_slack_and_feasible():
    result = plan([job("late", 300, 60), job("early", 100, 40), job("mid", 200, 50)],
                  options={"slots": 1})
    assert result["verdict"] == "feasible" and result["feasible"] is True
    assert result["admission_order"] == ["early", "mid", "late"]
    rows = by_id(result)
    assert rows["early"]["planned_finish_ts"] == NOW + 40
    assert rows["early"]["slack_seconds"] == 60
    assert rows["mid"]["planned_start_ts"] == NOW + 40
    assert rows["late"]["slack_seconds"] == 300 - 150
    assert all(r["status"] == "on_time" for r in rows.values())
    assert result["counts"]["admitted"] == 3
    assert result["executes"] is False


def test_parallel_slots_and_tie_break_by_id():
    result = plan([job("b", 100, 90), job("a", 100, 90), job("c", 100, 10)],
                  options={"slots": 2})
    assert result["admission_order"] == ["a", "b", "c"]
    rows = by_id(result)
    assert rows["c"]["planned_start_ts"] == NOW + 90
    assert rows["c"]["slack_seconds"] == 0
    assert result["verdict"] == "feasible"


def test_miss_flagged_with_earliest_possible_finish():
    # Single slot: both cannot fit; EDF admits the earlier deadline first.
    result = plan([job("a", 50, 50), job("b", 60, 50)], options={"slots": 1})
    assert result["verdict"] == "infeasible" and result["feasible"] is False
    rows = by_id(result)
    assert rows["a"]["status"] == "on_time"
    assert rows["b"]["status"] == "will_miss"
    assert rows["b"]["earliest_possible_finish_ts"] == NOW + 100
    assert rows["b"]["slack_seconds"] == -40
    assert result["will_miss"] == ["b"]


def test_already_past_deadline_will_miss_even_if_first():
    result = plan([job("a", -10, 5)], options={"slots": 1})
    row = by_id(result)["a"]
    assert row["status"] == "will_miss"
    assert row["earliest_possible_finish_ts"] == NOW + 5
    assert result["verdict"] == "infeasible"


def test_no_deadline_jobs_go_last_and_never_miss():
    result = plan([job("open", None, 10), job("dated", 100, 10)],
                  options={"slots": 1})
    assert result["admission_order"] == ["dated", "open"]
    row = by_id(result)["open"]
    assert row["status"] == "no_deadline" and row["slack_seconds"] is None
    assert result["verdict"] == "feasible"


def test_release_time_delays_start():
    result = plan([job("a", 200, 10, release_ts=NOW + 100)], options={"slots": 1})
    row = by_id(result)["a"]
    assert row["planned_start_ts"] == NOW + 100
    assert row["slack_seconds"] == 90


def test_meta_deadline_and_estimate_from_queue_enqueue_shape():
    row = {"id": "m", "state": "pending", "model": "free/model-x",
           "meta": {"deadline_in_seconds": 120, "estimated_seconds": 30}}
    result = plan([row], options={"slots": 1})
    assert by_id(result)["m"]["slack_seconds"] == 90


def test_iso_deadline_accepted():
    row = job("a", None, 10, deadline_at="2027-01-15T09:00:00Z")
    result = plan_deadline_schedule(
        {"now": NOW, "jobs": [row], "options": {"slots": 1}})
    assert by_id(result)["a"]["deadline_ts"] > NOW


# ------------------------------------------------------- leases never moved

def test_live_lease_pinned_and_blocks_slot():
    leased = {"id": "running", "state": "leased", "estimated_seconds": 80,
              "deadline_ts": NOW + 100,
              "lease": {"lease_id": "secret-lease", "node": "rig",
                        "lease_until_ts": NOW + 120}}
    result = plan([job("waiter", 200, 10), leased], options={"slots": 1})
    assert result["admission_order"] == ["waiter"]
    assert [r["id"] for r in result["pinned"]] == ["running"]
    assert result["pinned"][0]["slack_seconds"] == 20
    assert by_id(result)["waiter"]["planned_start_ts"] == NOW + 80
    assert "secret-lease" not in json.dumps(result)
    assert "rig" not in json.dumps(result)


def test_unknown_lease_never_displaced_and_verdict_unknown():
    leased = {"id": "mystery", "state": "leased", "deadline_ts": NOW + 500,
              "lease": {"lease_until_ts": "not-a-time"}}
    result = plan([job("waiter", 200, 10), leased], options={"slots": 1})
    assert [r["id"] for r in result["pinned"]] == ["mystery"]
    assert result["pinned"][0]["lease"] == "unknown"
    row = by_id(result)["waiter"]
    assert row["planned_finish_ts"] is None
    assert row["status"] == "unprovable"
    # Earliest possible still reported (unknown lease could finish at once).
    assert row["earliest_possible_finish_ts"] == NOW + 10
    assert result["verdict"] == "unknown" and result["feasible"] is False
    assert result["will_miss"] == []


def test_unknown_lease_on_other_slot_does_not_block_proof():
    leased = {"id": "mystery", "state": "leased", "lease": {}}
    result = plan([job("waiter", 200, 10), leased], options={"slots": 2})
    assert by_id(result)["waiter"]["status"] == "on_time"
    assert result["verdict"] == "feasible"


def test_expired_lease_requeued_unless_attempts_exhausted():
    expired = {"id": "stale", "state": "leased", "attempts": 1, "max_attempts": 3,
               "deadline_ts": NOW + 100, "estimated_seconds": 10,
               "lease": {"lease_until_ts": NOW - 5}}
    dead = dict(expired, id="dead", attempts=3)
    result = plan([expired, dead], options={"slots": 1})
    assert result["admission_order"] == ["stale"]
    assert result["counts"]["excluded"] == 1
    assert result["excluded"] == [{"id": "dead", "reason": "attempts_exhausted"}]


def test_queue_status_shape_caps_and_active():
    queue = {
        "caps": {"max_active": 1, "per_node": {}, "default_per_node": 2,
                 "per_worker": 1},
        "lease_seconds": 120,
        "active": [{"job_id": "running", "node": "rig", "worker_id": "w1",
                    "lease_until": "2027-01-15T08:02:00Z", "attempt": 1}],
        "jobs": [
            {"id": "running", "state": "leased", "model": None,
             "lease_until": "2027-01-15T08:02:00Z",
             "deadline_ts": NOW + 1000, "estimated_seconds": 30},
            {"id": "next", "state": "pending", "deadline_ts": NOW + 1000,
             "estimated_seconds": 10},
            {"id": "old", "state": "done"},
        ],
    }
    result = plan_deadline_schedule({"now": NOW, "queue": queue})
    assert result["slots"] == 1
    assert [r["id"] for r in result["pinned"]] == ["running"]
    assert by_id(result)["next"]["planned_start_ts"] == NOW + 30
    assert result["counts"]["excluded"] == 1


# ---------------------------------------------- routing / store composition

def test_only_proven_free_candidates_count_as_capacity():
    candidates = [
        {"provider": "free-a", "model": "m1", "proven_free": True},
        {"provider": "paid-b", "model": "m2", "proven_free": False},
        {"provider": "unmarked", "model": "m3"},
    ]
    result = plan([job("a", 100, 90), job("b", 100, 90)], candidates=candidates)
    assert result["slots"] == 1
    assert result["counts"]["candidates_proven_free"] == 1
    assert result["counts"]["candidates_excluded"] == 2
    assert result["verdict"] == "infeasible"


def test_job_on_unproven_model_is_blocked_not_admitted():
    candidates = [{"provider": "free-a", "model": "m1", "proven_free": True}]
    result = plan([job("a", 100, 10, model="paid-b/m2"),
                   job("b", 100, 10, model="free-a/m1")],
                  candidates=candidates)
    assert result["admission_order"] == ["b"]
    assert result["blocked"] == [{"id": "a", "reason": "no_proven_free_route"}]
    assert result["verdict"] == "unknown"  # blocked deadline job: not proven


def test_no_proven_free_candidate_blocks_everything():
    result = plan([job("a", 100, 10)],
                  candidates=[{"provider": "p", "model": "m"}])
    assert result["slots"] == 0
    assert result["admission_order"] == []
    assert result["blocked"][0]["reason"] == "no_proven_free_route"


def test_store_ranking_p95_used_when_no_estimate():
    timings = [{"model": "free-a/m1", "provider": "free-a", "id": "m1",
                "p50_latency_seconds": 5, "p95_latency_seconds": 20}]
    result = plan([job("a", 100, None, model="free-a/m1")],
                  timings=timings, options={"slots": 1})
    row = by_id(result)["a"]
    assert row["duration_seconds"] == 20
    assert row["duration_source"] == "store_p95"
    assert row["slack_seconds"] == 80


def test_store_provider_ledger_mean_used_when_no_estimate():
    timings = {"free-a": {"mean_latency_seconds": 12,
                          "recent": {"mean_latency_seconds": 9}}}
    result = plan([job("a", 100, None, model="free-a/m1")],
                  timings=timings, options={"slots": 1})
    row = by_id(result)["a"]
    assert row["duration_seconds"] == 9
    assert row["duration_source"] == "store_recent_mean"


def test_unknown_duration_is_unprovable_not_guessed():
    result = plan([job("a", 100, None), job("b", 200, 10)],
                  options={"slots": 1})
    rows = by_id(result)
    assert rows["a"]["duration_seconds"] is None
    assert rows["a"]["status"] == "unprovable"
    assert rows["b"]["planned_finish_ts"] is None
    assert rows["b"]["earliest_possible_finish_ts"] == NOW + 10
    assert result["verdict"] == "unknown"


# ------------------------------------------------------------ hostile input

def test_empty_is_feasible():
    result = plan([], options={"slots": 1})
    assert result["verdict"] == "feasible"
    assert result["admission_order"] == [] and result["counts"]["total"] == 0


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True, "10",
                                 -5, 0, 10 ** 12, None, [1], {"x": 1}])
def test_malformed_estimate_never_crashes_or_proves(bad):
    result = plan([job("a", 100, bad)], options={"slots": 1})
    assert by_id(result)["a"]["duration_seconds"] is None
    assert result["verdict"] == "unknown"


@pytest.mark.parametrize("bad", [math.nan, math.inf, True, "soon", -1, 10 ** 15])
def test_malformed_deadline_is_unprovable(bad):
    row = {"id": "a", "state": "pending", "estimated_seconds": 10,
           "deadline_ts": bad}
    result = plan([row], options={"slots": 1})
    assert by_id(result)["a"]["status"] == "unprovable"
    assert result["verdict"] == "unknown"


def test_duplicate_ids_scheduled_once():
    result = plan([job("a", 100, 10), job("a", 50, 10)], options={"slots": 1})
    assert result["admission_order"] == ["a"]
    assert result["counts"]["duplicate"] == 1
    assert result["blocked"] == [{"id": "a", "reason": "duplicate_id"}]


def test_malformed_rows_counted_never_echoed():
    rows = [None, 42, "x", {"state": "pending"},
            {"id": "../etc/passwd", "state": "pending"},
            {"id": "ok", "state": "pending", "prompt": "SECRET PROMPT",
             "deadline_ts": NOW + 100, "estimated_seconds": 10},
            {"id": "weird", "state": "teleporting"}]
    result = plan(rows, options={"slots": 1})
    assert result["admission_order"] == ["ok"]
    assert result["counts"]["invalid"] == 5
    assert "SECRET" not in json.dumps(result)
    assert "passwd" not in json.dumps(result)


@pytest.mark.parametrize("payload", [None, [], "x", {}, {"now": "x"},
                                     {"now": math.nan}, {"now": True},
                                     {"now": NOW, "jobs": {}},
                                     {"now": NOW, "jobs": [], "options": []},
                                     {"now": NOW, "options": {"slots": 0}},
                                     {"now": NOW, "options": {"slots": True}},
                                     {"now": NOW, "options": {"slots": 10 ** 9}}])
def test_malformed_payload_raises(payload):
    with pytest.raises(ValueError):
        plan_deadline_schedule(payload)


def test_huge_job_list_refused():
    rows = [job("j%d" % i, 100, 1) for i in range(5001)]
    with pytest.raises(ValueError):
        plan(rows, options={"slots": 1})


def test_hostile_numbers_never_crash():
    with pytest.raises(ValueError):
        plan_deadline_schedule({"now": 10 ** 400, "jobs": []})
    with pytest.raises(ValueError):
        plan([], options={"slots": math.inf})
    result = plan([job("a", 100, 10 ** 400)], options={"slots": 1})
    assert by_id(result)["a"]["duration_seconds"] is None
    result = plan([], candidates=[{"provider": "a", "model": "m",
                                   "proven_free": True,
                                   "concurrency": math.inf}])
    assert result["slots"] == 0
    assert result["counts"]["candidates_excluded"] == 1


def test_expired_lease_still_needs_proven_free_route():
    expired = {"id": "a", "state": "leased", "model": "paid/x", "attempts": 1,
               "max_attempts": 3, "deadline_ts": NOW + 100,
               "estimated_seconds": 1, "lease": {"lease_until_ts": NOW - 1}}
    result = plan([expired], candidates=[
        {"provider": "free-a", "model": "m1", "proven_free": True}])
    assert result["admission_order"] == []
    assert result["blocked"][0]["reason"] == "no_proven_free_route"


def test_contradictory_store_timing_is_unknown():
    timings = [{"model": "free-a/m1", "provider": "free-a", "id": "m1",
                "p50_latency_seconds": 50, "p95_latency_seconds": 5}]
    result = plan([job("a", 100, None, model="free-a/m1")],
                  timings=timings, options={"slots": 1})
    assert by_id(result)["a"]["duration_seconds"] is None


def test_input_not_mutated():
    rows = [job("a", 100, 10), job("b", 50, 10)]
    snapshot = json.dumps(rows, sort_keys=True)
    plan(rows, options={"slots": 1})
    assert json.dumps(rows, sort_keys=True) == snapshot


# ---------------------------------------------------------------------- CLI

def test_cli_json_round_trip(capsys, monkeypatch):
    payload = {"now": NOW, "options": {"slots": 1},
               "jobs": [job("a", 100, 10)]}
    monkeypatch.setattr(sys, "stdin", _Stdin(json.dumps(payload)))
    assert main(["--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "feasible" and out["admission_order"] == ["a"]


def test_cli_human_summary_and_bad_input(capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", _Stdin(json.dumps(
        {"now": NOW, "options": {"slots": 1}, "jobs": [job("a", 100, 10)]})))
    assert main([]) == 0
    assert "feasible" in capsys.readouterr().out
    monkeypatch.setattr(sys, "stdin", _Stdin('{"now": NaN}'))
    assert main(["--json"]) == 2
    monkeypatch.setattr(sys, "stdin", _Stdin('{"now": 1, "now": 2}'))
    assert main(["--json"]) == 2
    assert main(["--bogus"]) == 2


def test_cli_module_invocation():
    payload = {"now": NOW, "options": {"slots": 1}, "jobs": [job("a", 100, 10)]}
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.deadline_scheduling_flow", "--json"],
        input=json.dumps(payload), capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["admission_order"] == ["a"]


class _Stdin:
    def __init__(self, text):
        self._text = text

    def read(self, *args):
        return self._text
