"""Offline failed-job replay planner: plans only, executes nothing."""
import json

import pytest

from megacook import batch
from megacook.job_replay import (
    ReplayPlanError, plan_from_batch_state, plan_from_manifest, plan_replay,
)

NOW = 1_800_000_000.0
SECRET = "PROMPT-SECRET-xyzzy"


def reasons(plan):
    return {e["job_id"]: e["reason"] for e in plan["excluded"]}


def test_selects_failed_and_expired_excludes_succeeded():
    plan = plan_replay([
        {"id": "a", "state": "failed", "prompt": SECRET, "attempts": 1},
        {"id": "b", "state": "done", "prompt": SECRET},
        {"id": "c", "state": "leased", "lease": {"lease_until_ts": NOW - 5}},
        {"id": "d", "state": "pending"},
        {"id": "e", "status": "error", "error": SECRET},
        {"id": "f", "state": "leased", "lease": {"lease_until_ts": NOW + 500}},
    ], now=NOW)
    assert [j["job_id"] for j in plan["jobs"]] == ["a", "c", "e"]
    assert plan["estimated_free_calls"] == 3
    assert plan["executes"] is False and plan["dry_run"] is True
    assert all(j["prompt_withheld"] is True for j in plan["jobs"])
    assert SECRET not in json.dumps(plan)
    r = reasons(plan)
    assert r["b"] == "succeeded" and r["d"] == "not_failed" and r["f"] == "active"
    assert plan["batch"]["estimated_calls"] == 3
    assert plan["batch"]["exceeds_max_calls"] is False


def test_success_anywhere_in_history_blocks_replay():
    # Duplicate-replay prevention: a later success for the same id wins,
    # whichever order the recorded rows arrive in.
    for rows in (
        [{"id": "a", "state": "failed"}, {"id": "a", "state": "done"}],
        [{"id": "a", "state": "done"}, {"id": "a", "state": "failed"}],
        [{"id": "a", "state": "failed", "success": True}],
    ):
        plan = plan_replay(rows, now=NOW)
        assert plan["jobs"] == []
        assert reasons(plan)["a"] == "succeeded"


def test_paid_and_private_blocked_excluded_fail_closed():
    plan = plan_replay([
        {"id": "p1", "state": "failed", "paid": True},
        {"id": "p2", "state": "failed", "cost_usd": 0.5},
        {"id": "p3", "state": "failed", "provider": "nous", "model": "x/y:free"},
        {"id": "p4", "state": "failed", "provider": "openrouter",
         "model": "openai/gpt-4"},
        {"id": "p5", "state": "failed", "free": False},
        {"id": "v1", "state": "failed", "private": True, "prompt": SECRET},
        {"id": "v2", "state": "failed", "meta": {"private_blocked": True}},
        {"id": "v3", "state": "failed", "privacy": "private"},
        {"id": "ok", "state": "failed", "provider": "openrouter",
         "model": "openai/gpt-oss-20b:free"},
        # A private/paid flag on any duplicate row blocks the whole job.
        {"id": "dup", "state": "failed"},
        {"id": "dup", "state": "failed", "private": True},
    ], now=NOW)
    assert [j["job_id"] for j in plan["jobs"]] == ["ok"]
    r = reasons(plan)
    assert all(r[f"p{i}"] == "paid_or_unverified" for i in range(1, 6))
    assert all(r[f"v{i}"] == "private_blocked" for i in range(1, 4))
    assert r["dup"] == "private_blocked"
    assert SECRET not in json.dumps(plan)


def test_dedupe_by_id_and_request_hash_and_already_planned():
    plan = plan_replay([
        {"id": "a", "state": "failed", "req_hash": "h1"},
        {"id": "a", "state": "failed", "req_hash": "h1"},
        {"id": "b", "state": "failed", "req_hash": "h1"},
        {"id": "c", "state": "failed", "req_hash": "h2"},
        {"id": "d", "state": "failed", "replay_planned": True},
    ], now=NOW, already_planned=["c"])
    assert [j["job_id"] for j in plan["jobs"]] == ["a"]
    assert plan["counts"]["duplicates"] >= 2
    r = reasons(plan)
    assert r["b"] == "duplicate" and r["c"] == "already_planned"
    assert r["d"] == "already_planned"
    # Feeding a prior plan back in prevents planning the same job twice.
    again = plan_replay([{"id": "a", "state": "failed"}], now=NOW,
                        already_planned=plan)
    assert again["jobs"] == [] and reasons(again)["a"] == "already_planned"


def test_attempt_cap_and_not_due():
    plan = plan_replay([
        {"id": "a", "state": "failed", "attempts": 3, "max_attempts": 3},
        {"id": "b", "state": "failed", "attempts": 1, "not_before": NOW + 60},
        {"id": "c", "state": "failed", "attempts": 2},
    ], now=NOW, max_attempts=2)
    assert plan["jobs"] == []
    r = reasons(plan)
    assert r["a"] == "attempts_exhausted" and r["c"] == "attempts_exhausted"
    assert r["b"] == "not_due"


def test_corrupt_rows_excluded_without_leaking_values():
    plan = plan_replay([
        "not-a-row",
        {"state": "failed"},
        {"id": "", "state": "failed"},
        {"id": "x" * 600, "state": "failed"},
        {"id": "bad\nid", "state": "failed"},
        {"id": "a", "state": "failed", "attempts": "many"},
        {"id": "b", "state": "failed", "attempts": True},
        {"id": "c", "state": "mystery", "prompt": SECRET},
        {"id": "d", "state": "failed", "attempts": -1},
        {"id": "ok", "state": "failed", "prompt": SECRET, "result": SECRET,
         "meta": {"note": SECRET}},
    ], now=NOW)
    assert [j["job_id"] for j in plan["jobs"]] == ["ok"]
    assert plan["counts"]["corrupt"] >= 8
    assert SECRET not in json.dumps(plan)
    assert "x" * 600 not in json.dumps(plan)


def test_top_level_corruption_raises_generic_error():
    for bad in (None, "rows", 42, {"nope": []}, {"jobs": "x"},
                {"version": 9, "results": {}, "order": []}):
        with pytest.raises(ReplayPlanError):
            plan_replay(bad, now=NOW)
    with pytest.raises(ReplayPlanError):
        plan_replay([], now=float("nan"))
    with pytest.raises(ReplayPlanError):
        plan_replay([], now=NOW, max_jobs=0)
    with pytest.raises(ReplayPlanError):
        plan_replay([{"id": str(i), "state": "failed"}
                     for i in range(batch.MAX_RECORDS + 1)], now=NOW)


def test_max_calls_truncates_and_estimates():
    rows = [{"id": f"j{i}", "state": "failed", "estimated_calls": 2}
            for i in range(4)]
    plan = plan_replay(rows, now=NOW, max_calls=5)
    assert [j["job_id"] for j in plan["jobs"]] == ["j0", "j1"]
    assert plan["estimated_free_calls"] == 4
    assert reasons(plan)["j2"] == "over_limit"
    assert plan["counts"]["eligible"] == 4


def test_oldest_first_ordering_and_task_class_validation():
    plan = plan_replay([
        {"id": "new", "state": "failed", "finished_ts": NOW - 10,
         "task_class": "code"},
        {"id": "old", "state": "expired", "finished_ts": NOW - 999,
         "task_class": SECRET},
    ], now=NOW)
    assert [j["job_id"] for j in plan["jobs"]] == ["old", "new"]
    assert plan["jobs"][0]["task_class"] is None
    assert plan["jobs"][1]["task_class"] == "code"
    assert SECRET not in json.dumps(plan)


def test_queue_state_shape_and_result_outcome():
    plan = plan_replay({"jobs": [
        {"id": "a", "state": "failed", "prompt": SECRET,
         "result": {"outcome": "failed", "error": SECRET, "answer": SECRET}},
        {"id": "b", "state": "done", "result": {"outcome": "done",
                                                "answer": SECRET}},
    ]}, now=NOW)
    assert [j["job_id"] for j in plan["jobs"]] == ["a"]
    assert SECRET not in json.dumps(plan)


def test_batch_manifest_shape():
    manifest = {
        "version": 1, "kind": "run", "batch_id": "abc", "status": "complete",
        "order": ['"a"', '"b"', '"c"'],
        "results": {
            '"a"': {"status": "error", "model": None, "result": None,
                    "error": SECRET},
            '"b"': {"status": "ok", "model": "groq/x", "result": SECRET},
        },
        "calls_made": 2,
    }
    plan = plan_from_manifest(manifest, now=NOW)
    assert [j["job_id"] for j in plan["jobs"]] == ["a"]
    assert reasons(plan)["b"] == "succeeded"
    assert reasons(plan)["c"] == "not_failed"
    assert SECRET not in json.dumps(plan)


def test_plan_from_batch_state_dir(tmp_path):
    state = tmp_path / "out.jsonl.megacook-batch"
    state.mkdir()
    manifest = {
        "version": 1, "kind": "run", "batch_id": "abc", "status": "paused",
        "order": ['"a"'],
        "results": {'"a"': {"status": "error", "model": None,
                            "result": None, "error": SECRET}},
        "calls_made": 1, "max_calls": 10,
    }
    (state / "manifest.json").write_text(json.dumps(manifest))
    plan = plan_from_batch_state(state, now=NOW)
    assert [j["job_id"] for j in plan["jobs"]] == ["a"]
    assert plan["source"]["batch_status"] == "paused"
    assert SECRET not in json.dumps(plan)
    with pytest.raises(ReplayPlanError):
        plan_from_batch_state(tmp_path / "missing", now=NOW)


class FakeStore:
    def __init__(self, attempts=None, unavailable_keys=()):
        self._attempts = attempts or {}
        self._unavailable = set(unavailable_keys)

    def task_attempts(self, task_id):
        return self._attempts.get(task_id, 0)

    def unavailable(self, key):
        return key in self._unavailable


def test_store_attempts_and_unavailable_model():
    store = FakeStore(attempts={"a": 5},
                      unavailable_keys={"unavailable_model:groq/some-model"})
    plan = plan_replay([
        {"id": "a", "state": "failed", "attempts": 0},
        {"id": "b", "state": "failed", "provider": "groq",
         "model": "some-model"},
        {"id": "c", "state": "failed"},
    ], now=NOW, max_attempts=3, store=store)
    assert [j["job_id"] for j in plan["jobs"]] == ["c"]
    r = reasons(plan)
    assert r["a"] == "attempts_exhausted" and r["b"] == "model_unavailable"


def test_store_failure_fails_closed_without_details():
    class BrokenStore:
        def task_attempts(self, task_id):
            raise RuntimeError(SECRET)

        def unavailable(self, key):
            return False

    plan = plan_replay([{"id": "a", "state": "failed"}], now=NOW,
                       store=BrokenStore())
    assert plan["jobs"] == []
    assert reasons(plan)["a"] == "store_unavailable"
    assert SECRET not in json.dumps(plan)


def test_input_not_mutated():
    rows = [{"id": "a", "state": "failed", "prompt": SECRET,
             "meta": {"x": 1}}]
    snapshot = json.dumps(rows, sort_keys=True)
    plan_replay(rows, now=NOW)
    assert json.dumps(rows, sort_keys=True) == snapshot


def test_contradictory_rows_fail_closed():
    # state=failed but result outcome=done: success anywhere wins.
    plan = plan_replay([
        {"id": "a", "state": "failed", "result": {"outcome": "done"}},
        {"id": "b", "state": "failed", "attempts": 0,
         "result": {"attempt": 9}, "max_attempts": 3},
        {"id": "c", "state": "failed", "provider": "kilo",
         "model": "kilo-auto/free"},
    ], now=NOW)
    assert plan["jobs"] == []
    r = reasons(plan)
    assert r["a"] == "succeeded" and r["b"] == "attempts_exhausted"
    assert r["c"] == "private_blocked"  # training lane: cannot prove public


def test_extra_provider_needs_cfg_allowlist():
    row = {"id": "a", "state": "failed", "provider": "mylane",
           "model": "some-model"}
    assert plan_replay([row], now=NOW)["jobs"] == []
    cfg = {"extra_providers": {"mylane": {"base_url": "https://x.invalid"}}}
    plan = plan_replay([row], now=NOW, cfg=cfg)
    assert [j["job_id"] for j in plan["jobs"]] == ["a"]
    assert plan["jobs"][0]["model"] == "mylane/some-model"
