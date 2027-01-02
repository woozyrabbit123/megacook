"""Offline checkpoint-resume planner: per-worker resume/restart/skip.

The planner composes worker_checkpoint + crashlog + remote_queue snapshot
shapes and must never write, resume, kill, or break a live lease itself.
"""
from __future__ import annotations

import copy
import json
import math

import pytest

from megacook.checkpoint_resume import (
    count_crashes,
    format_resume_plan,
    plan_checkpoint_resume,
)

NOW = 1_700_000_000.0


def cp(job_id="job-1", status="resumable", **over):
    base = {
        "version": 1, "job_id": job_id, "status": status,
        "session_id": "sess-secret-1", "steps": 3, "attempts": [{}],
        "resume_count": 0, "resumed": False, "owner": None,
        "child_pid": None, "child_start": None,
        "created_at": NOW - 1000, "updated_at": NOW - 500,
        "heartbeat_at": NOW - 500,
        "prompt": "PROMPT-SECRET", "answer": "ANSWER-SECRET",
        "error": "ERROR-SECRET", "workdir": "/secret/workdir",
    }
    base.update(over)
    return base


def queue(jobs=None, active=None, **over):
    state = {"jobs": jobs if jobs is not None else
             [{"id": "job-1", "state": "pending", "attempts": 1,
               "max_attempts": 3}],
             "active": active or [], "max_attempts": 3,
             "caps": {"max_active": 4}}
    state.update(over)
    return state


def plan(checkpoints, **kw):
    kw.setdefault("now", NOW)
    kw.setdefault("queue_state", queue())
    kw.setdefault("owner_alive_fn", lambda owner: False)
    kw.setdefault("child_alive_fn", lambda pid, start: False)
    return plan_checkpoint_resume(checkpoints, **kw)


def only(result):
    assert len(result["decisions"]) == 1
    return result["decisions"][0]


# --- core decisions -------------------------------------------------------

def test_resumable_with_history_resumes_with_ordered_steps():
    result = plan([cp()])
    d = only(result)
    assert d["decision"] == "resume"
    assert d["blockers"] == []
    actions = [s["action"] for s in d["steps"]]
    assert actions.index("recheck_no_live_lease") < actions.index("claim_job")
    assert actions.index("claim_job") < actions.index("resume_session")
    assert [s["order"] for s in d["steps"]] == list(range(1, len(actions) + 1))
    assert result["resume_order"] == ["job-1"]
    assert result["dry_run"] is True and result["writes"] is False
    assert result["summary"] == {"total": 1, "resume": 1, "restart": 0,
                                 "skip": 0, "blocked": 0}


def test_no_history_restarts_fresh():
    d = only(plan([cp(status="claimed", session_id=None, steps=0,
                      attempts=[], heartbeat_at=NOW - 10_000)]))
    assert d["decision"] == "restart"
    assert "no_progress_recorded" in d["reasons"]


@pytest.mark.parametrize("status", ["done", "failed"])
def test_terminal_checkpoint_skips(status):
    d = only(plan([cp(status=status)]))
    assert d["decision"] == "skip"
    assert "checkpoint_terminal" in d["reasons"]
    assert d["steps"] == []


def test_queue_terminal_skips_even_if_checkpoint_resumable():
    q = queue(jobs=[{"id": "job-1", "state": "done", "attempts": 1}])
    d = only(plan([cp()], queue_state=q))
    assert d["decision"] == "skip"
    assert "queue_terminal" in d["reasons"]


def test_missing_queue_job_requeues_before_claim():
    d = only(plan([cp()], queue_state=queue(jobs=[])))
    assert d["decision"] == "resume"
    actions = [s["action"] for s in d["steps"]]
    assert actions.index("requeue_job") < actions.index("claim_job")
    assert "queue_job_missing" in d["warnings"]


def test_resume_order_oldest_resume_first_then_restarts():
    cps = [cp("job-b", created_at=NOW - 100),
           cp("job-a", created_at=NOW - 900),
           cp("job-c", status="claimed", session_id=None, steps=0,
              attempts=[], created_at=NOW - 5000,
              heartbeat_at=NOW - 5000)]
    q = queue(jobs=[{"id": j, "state": "pending", "attempts": 0}
                    for j in ("job-a", "job-b", "job-c")])
    result = plan(cps, queue_state=q)
    assert result["resume_order"] == ["job-a", "job-b", "job-c"]
    flat = result["steps"]
    assert [s["job_id"] for s in flat] == sorted(
        [s["job_id"] for s in flat],
        key=result["resume_order"].index)
    assert [s["order"] for s in flat] == list(range(1, len(flat) + 1))


# --- live-lease safety (never break / double-run) -------------------------

def test_live_lease_blocks_resume_elsewhere():
    q = queue(jobs=[{"id": "job-1", "state": "leased", "attempts": 1,
                     "lease": {"node": "laptop", "worker_id": "w-2",
                               "lease_until_ts": NOW + 60}}])
    d = only(plan([cp()], queue_state=q))
    assert d["decision"] == "skip"
    assert [b["code"] for b in d["blockers"]] == ["live_lease"]
    assert d["blockers"][0]["wait_until"] == NOW + 60
    assert d["lease"]["live"] is True and d["lease"]["worker_id"] == "w-2"


def test_live_lease_in_status_shape_iso_expiry():
    q = queue(jobs=[{"id": "job-1", "state": "leased", "attempts": 1,
                     "lease_node": "laptop",
                     "lease_until": "2023-11-14T22:14:20Z"}],  # NOW + 60
              active=[{"job_id": "job-1", "node": "laptop",
                       "worker_id": "w-2",
                       "lease_until": "2023-11-14T22:14:20Z"}])
    d = only(plan([cp()], queue_state=q))
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "live_lease"


def test_active_entry_blocks_even_if_job_row_says_pending():
    q = queue(active=[{"job_id": "job-1", "node": "n", "worker_id": "w",
                       "lease_until_ts": NOW + 30}])
    d = only(plan([cp()], queue_state=q))
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "live_lease"


@pytest.mark.parametrize("until", [None, "not-a-date", float("nan"),
                                   float("inf"), True, "2023-13-99T99:99:99Z"])
def test_leased_with_unknown_expiry_is_assumed_live(until):
    q = queue(jobs=[{"id": "job-1", "state": "leased", "attempts": 1,
                     "lease": {"node": "n", "worker_id": "w",
                               "lease_until_ts": until}}])
    d = only(plan([cp()], queue_state=q))
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "lease_expiry_unknown"


def test_expired_lease_reclaimable_via_queue_not_forced():
    q = queue(jobs=[{"id": "job-1", "state": "leased", "attempts": 1,
                     "max_attempts": 3,
                     "lease": {"node": "n", "worker_id": "w",
                               "lease_until_ts": NOW - 1}}])
    d = only(plan([cp()], queue_state=q))
    assert d["decision"] == "resume"
    actions = [s["action"] for s in d["steps"]]
    assert "let_queue_expire_lease" in actions
    assert actions.index("let_queue_expire_lease") < actions.index("claim_job")


def test_unknown_queue_state_fails_closed():
    d = only(plan([cp()], queue_state=None))
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "queue_state_unknown"
    d2 = only(plan([cp()], queue_state=None, allow_unknown_queue=True))
    assert d2["decision"] == "resume"
    assert "queue_state_unknown" in d2["warnings"]


def test_live_owner_and_orphan_child_block():
    owner = {"pid": 4242, "start": 7, "instance": "pool-1"}
    d = only(plan([cp(status="running", owner=owner)],
                  owner_alive_fn=lambda o: True))
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "owner_alive"
    assert d["worker"] == "pool-1"

    d = only(plan([cp(status="running", owner=owner, child_pid=99,
                      child_start=5)],
                  child_alive_fn=lambda pid, start: True))
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "orphan_child_alive"


def test_owner_liveness_error_fails_closed():
    def boom(owner):
        raise OSError("proc gone weird")
    d = only(plan([cp(status="running",
                      owner={"pid": 1, "start": 1, "instance": "p"})],
                  owner_alive_fn=boom))
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "owner_liveness_unknown"


def test_missing_owner_recent_heartbeat_blocks_old_does_not():
    recent = only(plan([cp(status="running", owner=None,
                           heartbeat_at=NOW - 5)]))
    assert recent["decision"] == "skip"
    assert recent["blockers"][0]["code"] == "owner_missing_recent_heartbeat"
    old = only(plan([cp(status="running", owner=None,
                        heartbeat_at=NOW - 10_000)]))
    assert old["decision"] == "resume"


def test_attempts_exhausted_skips():
    q = queue(jobs=[{"id": "job-1", "state": "pending", "attempts": 3,
                     "max_attempts": 3}])
    d = only(plan([cp()], queue_state=q))
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "attempts_exhausted"


def test_queue_at_cap_waits_for_capacity_first():
    q = queue(active=[{"job_id": f"other-{i}", "node": "n",
                       "worker_id": "w", "lease_until_ts": NOW + 60}
                      for i in range(4)])
    d = only(plan([cp()], queue_state=q))
    assert d["decision"] == "resume"
    assert "queue_at_cap" in d["warnings"]
    assert d["steps"][0]["action"] == "wait_for_capacity"


# --- corrupt / hostile checkpoint fields ----------------------------------

def test_synthetic_corrupt_checkpoint_restarts_with_confirmation():
    bad = {"version": 1, "job_id": "job-1", "status": "corrupt",
           "created_at": 0, "error": "ERROR-SECRET path /secret"}
    d = only(plan([bad]))
    assert d["decision"] == "restart"
    assert d["requires_confirmation"] is True
    actions = [s["action"] for s in d["steps"]]
    assert actions.index("quarantine_checkpoint") < actions.index("start_fresh")
    assert "operator_confirm_restart" in actions


@pytest.mark.parametrize("over", [
    {"status": "mystery"},
    {"version": 99},
    {"heartbeat_at": float("nan")},
    {"updated_at": float("inf")},
    {"created_at": -5},
    {"heartbeat_at": NOW + 100_000},
    {"steps": -1},
    {"steps": True},
    {"resume_count": 1.5},
    {"session_id": 123},
    {"attempts": "nope"},
    {"owner": "pool-1"},
    {"owner": {"pid": -1}},
    {"child_pid": "99"},
])
def test_corrupt_fields_restart_not_resume(over):
    d = only(plan([cp(**over)]))
    assert d["decision"] == "restart"
    assert "corrupt_checkpoint" in d["reasons"]
    assert d["requires_confirmation"] is True


def test_corrupt_but_live_lease_still_skips():
    q = queue(jobs=[{"id": "job-1", "state": "leased", "attempts": 1,
                     "lease": {"lease_until_ts": NOW + 60}}])
    d = only(plan([cp(status="corrupt")], queue_state=q))
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "live_lease"
    assert "corrupt_checkpoint" in d["reasons"]


def test_duplicate_checkpoints_both_skip():
    result = plan([cp(), cp()])
    assert [d["decision"] for d in result["decisions"]] == ["skip", "skip"]
    assert all(d["blockers"][0]["code"] == "duplicate_checkpoint"
               for d in result["decisions"])
    assert result["resume_order"] == []


def test_invalid_entries_skip_without_crashing():
    result = plan([None, "junk", {"status": "resumable"},
                   cp(job_id="bad\nid"), cp(job_id="")])
    assert len(result["decisions"]) == 5
    assert all(d["decision"] == "skip" for d in result["decisions"])
    assert all(d["job_id"] is None for d in result["decisions"])


def test_duplicate_queue_rows_skip():
    q = queue(jobs=[{"id": "job-1", "state": "pending", "attempts": 0},
                    {"id": "job-1", "state": "pending", "attempts": 0}])
    d = only(plan([cp()], queue_state=q))
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "duplicate_queue_job"


def test_unknown_queue_job_state_skips():
    q = queue(jobs=[{"id": "job-1", "state": "limbo", "attempts": 0}])
    d = only(plan([cp()], queue_state=q))
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "unknown_queue_state"


# --- crash counts ----------------------------------------------------------

def test_crash_threshold_restarts_then_severe_loop_skips():
    d = only(plan([cp()], crash_counts={"job-1": 3}))
    assert d["decision"] == "restart"
    assert "crash_threshold_reached" in d["reasons"]
    assert d["crash_count"] == 3
    d = only(plan([cp()], crash_counts={"job-1": 6}))
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "crash_loop"


def test_crash_counts_match_worker_and_take_max_not_sum():
    owner = {"pid": 1, "start": 1, "instance": "pool-1"}
    d = only(plan([cp(status="running", owner=owner,
                      heartbeat_at=NOW - 10_000)],
                  crash_counts={"job-1": 2, "pool-1": 2}))
    assert d["crash_count"] == 2
    assert d["decision"] == "resume"


@pytest.mark.parametrize("bad", [-1, float("nan"), "3", True, 2.5])
def test_invalid_crash_count_fails_closed(bad):
    d = only(plan([cp()], crash_counts={"job-1": bad}))
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "crash_count_unknown"


def test_count_crashes_from_crashlog_records_withholds_log_lines():
    records = [
        {"unit": "pool-1", "timestamp": "2023-11-14T22:13:20Z",
         "result": "exit-code", "log_lines": ["LOG-SECRET"]},
        {"unit": "pool-1", "log_lines": ["LOG-SECRET-2"]},
        {"unit": "other"},
        {"no_unit": True},
        "junk",
        {"unit": "  "},
    ]
    counts = count_crashes(records)
    assert counts == {"pool-1": 2, "other": 1}
    assert "LOG-SECRET" not in json.dumps(counts)
    d = only(plan([cp()], crash_records=records * 2,
                  crash_counts={"job-1": 1}))
    # records keyed by unit do not match job-1; explicit count still applies
    assert d["crash_count"] == 1


def test_resume_budget_exhausted_restarts():
    d = only(plan([cp(resume_count=5)]))
    assert d["decision"] == "restart"
    assert "resume_budget_exhausted" in d["reasons"]


# --- leakage / purity / argument validation --------------------------------

def test_payload_bodies_never_leak():
    result = plan([cp(status="corrupt"), cp("job-2")],
                  queue_state=queue(jobs=[
                      {"id": "job-1", "state": "pending", "attempts": 0,
                       "prompt": "QUEUE-PROMPT-SECRET"},
                      {"id": "job-2", "state": "pending", "attempts": 0}]),
                  crash_records=[{"unit": "job-2",
                                  "log_lines": ["LOG-SECRET"]}])
    blob = json.dumps(result) + format_resume_plan(result)
    for secret in ("PROMPT-SECRET", "ANSWER-SECRET", "ERROR-SECRET",
                   "QUEUE-PROMPT-SECRET", "LOG-SECRET", "sess-secret-1",
                   "/secret/workdir"):
        assert secret not in blob
    assert result["decisions"][1]["has_session"] is True


def test_inputs_not_mutated_and_result_json_serialisable():
    cps = [cp()]
    q = queue()
    before = copy.deepcopy((cps, q))
    result = plan(cps, queue_state=q)
    assert (cps, q) == before
    json.dumps(result)
    assert math.isfinite(result["generated_at"])


@pytest.mark.parametrize("kw", [
    {"now": float("nan")}, {"now": float("inf")}, {"now": -1},
    {"now": "soon"}, {"crash_restart_threshold": 0},
    {"crash_restart_threshold": True}, {"max_resume_count": -1},
])
def test_bad_arguments_raise(kw):
    with pytest.raises(ValueError):
        plan([cp()], **kw)


def test_max_resume_count_zero_means_never_resume():
    assert only(plan([cp()], max_resume_count=0))["decision"] == "restart"


def test_composes_real_checkpoint_queue_and_crashlog_snapshots(tmp_path):
    """Real API shapes: all_checkpoints() + QueueStore.status() + crash.log."""
    from megacook.crashlog import record_crash
    from megacook.remote_queue import QueueStore
    from megacook.worker_checkpoint import CheckpointStore

    store = CheckpointStore(tmp_path / "checkpoints")
    store.save(cp(), touch=False)
    queue_store = QueueStore(tmp_path / "queue.json", clock=lambda: NOW)
    queue_store.enqueue("do the thing", job_id="job-1")
    claimed = queue_store.claim("laptop", "w-2")
    assert claimed["job"]["id"] == "job-1"

    cfg = {"server": {"state_dir": str(tmp_path / "state")}}
    for _ in range(2):
        record_crash(cfg, "job-1", result="exit-code",
                     log_lines=["LOG-SECRET"], clock=lambda: NOW)
    records = [json.loads(line) for line in
               (tmp_path / "state" / "crash.log").read_text().splitlines()]

    result = plan(store.all_checkpoints(),
                  queue_state=queue_store.status(), crash_records=records)
    d = only(result)
    # The other rig's live lease wins over the resumable checkpoint.
    assert d["decision"] == "skip"
    assert d["blockers"][0]["code"] == "live_lease"
    assert d["crash_count"] == 2
    assert "LOG-SECRET" not in json.dumps(result)


def test_format_plan_is_plain_and_ordered():
    result = plan([cp(), cp("job-2", status="done")],
                  queue_state=queue(jobs=[
                      {"id": "job-1", "state": "pending", "attempts": 0},
                      {"id": "job-2", "state": "done", "attempts": 1}]))
    text = format_resume_plan(result)
    assert "job-1: resume" in text
    assert "job-2: skip" in text
    assert "dry-run" in text
