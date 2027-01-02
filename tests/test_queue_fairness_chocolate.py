"""Queue fairness report: share vs fair-share, starved submitters, and an
advisory rebalance order composed from remote-queue + batch jobs and store
throughput.  Ids/counts only; live leases excluded; nothing is reordered.
"""
import copy
import json
import math

import pytest

from megacook.queue_fairness import queue_fairness_report
from megacook.remote_queue import QueueStore

NOW = 1_800_000_000.0


def job(jid, submitter=None, kind="prompt", state="pending", age=0, **kw):
    row = {"id": jid, "kind": kind, "state": state,
           "created_ts": NOW - age, "prompt": "SECRET PROMPT", "meta": {}}
    if submitter is not None:
        row["meta"]["submitter"] = submitter
    row.update(kw)
    return row


def by_name(report):
    return {row["submitter"]: row for row in report["by_submitter"]}


def test_share_vs_fair_share_and_categories():
    jobs = ([job(f"a{i}", "alice", "summarise") for i in range(3)]
            + [job("b0", "bob", "translate")])
    report = queue_fairness_report(remote_jobs=jobs, now=NOW)
    rows = by_name(report)
    assert report["totals"]["pending"] == 4
    assert report["fair_share"] == 0.5
    assert rows["alice"]["share"] == 0.75
    assert rows["alice"]["deviation"] == 0.25
    assert rows["bob"]["deviation"] == -0.25
    assert rows["alice"]["categories"] == {"summarise": 3}
    cats = {r["category"]: r for r in report["by_category"]}
    assert cats["summarise"]["share"] == 0.75
    assert cats["translate"]["pending"] == 1
    assert report["advisory_only"] is True


def test_starved_submitter_under_skew():
    jobs = ([job(f"a{i}", "alice", state="done") for i in range(20)]
            + [job(f"ap{i}", "alice") for i in range(20)]
            + [job(f"b{i}", "bob", age=7200) for i in range(2)])
    report = queue_fairness_report(remote_jobs=jobs, now=NOW,
                                   starved_after_seconds=3600)
    assert report["starved_submitters"] == ["bob"]
    bob = by_name(report)["bob"]
    assert bob["starved"] is True
    assert "no_completed_work" in bob["starved_reasons"]
    assert bob["oldest_pending_age_seconds"] == 7200
    # Advisory order compensates past service: bob's jobs come first.
    assert report["rebalance_order"][:2] == ["b0", "b1"]


def test_recent_pending_is_not_starved():
    jobs = [job("a0", "alice", state="done"), job("b0", "bob", age=60)]
    report = queue_fairness_report(remote_jobs=jobs, now=NOW)
    assert report["starved_submitters"] == []


def test_live_leases_excluded_expired_leases_pending():
    live = job("live", "alice", state="leased",
               lease={"lease_id": "l-1", "lease_until_ts": NOW + 60})
    expired = job("old", "bob", state="leased",
                  lease={"lease_id": "l-2", "lease_until_ts": NOW - 1})
    no_expiry = job("mystery", "carol", state="leased", lease={"lease_id": "l-3"})
    report = queue_fairness_report(
        remote_jobs=[live, expired, no_expiry, job("p0", "alice")], now=NOW)
    assert report["totals"]["leased_live_excluded"] == 2
    assert report["totals"]["expired_lease_pending"] == 1
    assert report["totals"]["pending"] == 2
    assert "live" not in report["rebalance_order"]
    assert "mystery" not in report["rebalance_order"]
    assert set(report["rebalance_order"]) == {"old", "p0"}
    assert by_name(report)["alice"]["leased_live"] == 1


def test_unknown_submitter_and_no_content_leak():
    jobs = [job("x1"), job("x2", submitter=123), job("x3", submitter="  "),
            job("x4", submitter="bad\nname"), job("x5", submitter="y" * 500)]
    report = queue_fairness_report(remote_jobs=jobs, now=NOW)
    rows = by_name(report)
    assert rows["unknown"]["pending"] == 5  # incl. the over-long label
    assert max(len(name) for name in rows) <= 64
    assert "SECRET PROMPT" not in json.dumps(report)


def test_batch_manifest_composes_with_remote():
    manifest = {"kind": "run", "batch_id": "batch1", "submitter": "alice",
                "order": ["r1", "r2", "r3"],
                "results": {"r1": {"status": "ok", "result": "SECRET"},
                            "r2": {"status": "error"}}}
    report = queue_fairness_report(
        remote_jobs=[job("q1", "bob")], batch_manifests=[manifest], now=NOW)
    rows = by_name(report)
    assert rows["alice"]["pending"] == 1
    assert rows["alice"]["completed"] == 1
    assert rows["alice"]["failed"] == 1
    assert rows["alice"]["categories"] == {"run": 1}
    assert set(report["rebalance_order"]) == {"r3", "q1"}
    assert "SECRET" not in json.dumps(report)


def test_batch_status_shape_without_ids():
    status = {"kind": "document", "total": 10, "completed": 7,
              "errors": 1, "pending": 2}
    report = queue_fairness_report(batch_manifests=[status], now=NOW)
    row = by_name(report)["unknown"]
    assert (row["pending"], row["completed"], row["failed"]) == (2, 7, 1)
    assert report["rebalance_order"] == []  # no ids known, none invented


def test_store_throughput_and_eta():
    usage = {"requests": 120, "successful": 100, "total_tokens": 999}
    jobs = [job(f"j{i}", "alice") for i in range(50)]
    report = queue_fairness_report(remote_jobs=jobs, usage_summary=usage,
                                   now=NOW, window_seconds=3600)
    tp = report["throughput"]
    assert tp["successful"] == 100
    assert tp["success_rate"] == pytest.approx(100 / 120, abs=1e-4)
    assert tp["jobs_per_hour"] == 100.0
    assert tp["eta_hours_for_pending"] == 0.5
    # Without a window no rate is fabricated.
    report = queue_fairness_report(remote_jobs=jobs, usage_summary=usage, now=NOW)
    assert report["throughput"]["jobs_per_hour"] is None
    assert report["throughput"]["eta_hours_for_pending"] is None


def test_hostile_throughput_sanitised():
    usage = {"requests": True, "successful": float("inf")}
    report = queue_fairness_report(usage_summary=usage, now=NOW,
                                   window_seconds=60)
    assert report["throughput"]["requests"] == 0
    assert report["throughput"]["successful"] == 0
    assert report["throughput"]["success_rate"] is None
    assert report["throughput"]["jobs_per_hour"] == 0.0
    assert report["throughput"]["eta_hours_for_pending"] is None


def test_rebalance_round_robin_equal_history_fifo_within_submitter():
    jobs = [job("a2", "alice", age=10), job("a1", "alice", age=100),
            job("b1", "bob", age=50), job("b2", "bob", age=5)]
    report = queue_fairness_report(remote_jobs=jobs, now=NOW)
    # Oldest first within a submitter; submitters alternate.
    assert report["rebalance_order"] == ["a1", "b1", "a2", "b2"]


def test_inputs_not_mutated_and_duplicates_counted_once():
    jobs = [job("dup", "alice"), job("dup", "alice"), job("solo", "bob"),
            {"state": "pending"}, "garbage", {"id": "bad id!", "state": "pending"}]
    before = copy.deepcopy(jobs)
    report = queue_fairness_report(remote_jobs=jobs, now=NOW)
    assert jobs == before
    assert report["totals"]["pending"] == 3  # dup once + solo + bad-id row
    assert report["totals"]["duplicates"] == 1
    assert report["totals"]["skipped_invalid"] == 2
    # Unsafe ids are counted but never echoed into the advisory order.
    assert "bad id!" not in report["rebalance_order"]


def test_future_timestamps_clamped_and_iso_created_at():
    jobs = [job("f1", "alice", age=-9999),
            {"id": "iso", "kind": "prompt", "state": "pending",
             "meta": {"submitter": "bob"},
             "created_at": "2027-01-15T08:00:00Z"}]
    report = queue_fairness_report(remote_jobs=jobs, now=NOW)
    rows = by_name(report)
    assert rows["alice"]["oldest_pending_age_seconds"] == 0
    assert rows["bob"]["oldest_pending_age_seconds"] is not None
    assert rows["bob"]["oldest_pending_age_seconds"] >= 0


def test_huge_input_bounded_and_rebalance_capped():
    jobs = (job(f"j{i}", f"s{i % 5}") for i in range(200_000))
    report = queue_fairness_report(remote_jobs=jobs, now=NOW,
                                   max_rebalance_ids=100)
    assert report["totals"]["truncated"] is True
    assert report["totals"]["examined"] <= 100_000
    assert len(report["rebalance_order"]) == 100
    assert report["rebalance_truncated"] is True


def test_empty_and_bad_arguments():
    report = queue_fairness_report(now=NOW)
    assert report["totals"]["pending"] == 0
    assert report["fair_share"] is None
    assert report["by_submitter"] == []
    assert report["throughput"] is None
    with pytest.raises(ValueError):
        queue_fairness_report(now=float("nan"))
    with pytest.raises(ValueError):
        queue_fairness_report(now=NOW, starved_after_seconds=-1)
    with pytest.raises(ValueError):
        queue_fairness_report(now=NOW, max_rebalance_ids=0)


def test_real_queue_store_status_composes(tmp_path):
    clock = lambda: NOW  # noqa: E731
    store = QueueStore(tmp_path / "q.json", clock=clock, lease_seconds=120)
    store.enqueue("one", job_id="j1", kind="summarise",
                  meta={"submitter": "alice"})
    store.enqueue("two", job_id="j2", kind="summarise",
                  meta={"submitter": "bob"})
    claimed = store.claim("laptop", "w1")
    assert claimed["job"]["id"] == "j1"
    # Full records carry meta/submitter; the leased job is excluded.
    state = json.loads((tmp_path / "q.json").read_text())
    report = queue_fairness_report(remote_jobs=state, now=NOW)
    assert report["totals"]["leased_live_excluded"] == 1
    assert report["rebalance_order"] == ["j2"]
    assert by_name(report)["bob"]["pending"] == 1
    assert math.isfinite(report["fair_share"])


def test_many_distinct_submitters_fold_to_unknown():
    jobs = [job(f"j{i}", f"submitter-{i}") for i in range(1_100)]
    report = queue_fairness_report(remote_jobs=jobs, now=NOW)
    assert len(report["by_submitter"]) <= 1_001
    assert report["totals"]["pending"] == 1_100
    assert by_name(report)["unknown"]["pending"] == 100


def test_success_rate_never_above_one():
    report = queue_fairness_report(
        usage_summary={"requests": 2, "successful": 99}, now=NOW)
    assert report["throughput"]["success_rate"] == 1.0
