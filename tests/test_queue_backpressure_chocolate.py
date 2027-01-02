"""Offline backpressure policy: advisory verdicts, never executes anything."""
import json
import math

import pytest

from megacook.queue_backpressure import Thresholds, assess, assess_sources
from megacook.remote_queue import QueueStore, utcnow

NOW = 1_800_000_000.0


def job(jid, *, state="pending", age=60.0, priority="background", **extra):
    row = {"id": jid, "state": state, "attempts": 0,
           "created_at": utcnow(NOW - age), "lease_until": None,
           "lease_node": None, "finished_at": None, "outcome": None}
    if priority is not None:
        row["priority"] = priority
    row.update(extra)
    return row


def status(jobs, **extra):
    counts = {"pending": 0, "leased": 0, "done": 0, "failed": 0}
    for row in jobs:
        if row.get("state") in counts:
            counts[row["state"]] += 1
    counts["total"] = len(jobs)
    out = {"ok": True, "now": utcnow(NOW), "counts": counts, "jobs": jobs,
           "active": [{"job_id": r["id"]} for r in jobs if r.get("state") == "leased"],
           "caps": {"max_active": 4}, "lease_seconds": 120.0}
    out.update(extra)
    return out


def pending(n, **kw):
    return [job(f"j-{i}", age=60.0 + i, **kw) for i in range(n)]


# ------------------------------------------------------------------- accept
def test_empty_and_small_queue_accept_all_priorities():
    for jobs in ([], pending(3)):
        out = assess(status(jobs), throughput_per_hour=60.0, now=NOW)
        assert out["verdict"] == "accept"
        assert out["admission"] == {"interactive": "accept", "normal": "accept",
                                     "background": "accept"}
        assert out["shed_candidates"] == []
        assert out["retry_after_seconds"] == 0.0
        assert out["advisory_only"] is True and out["executes_nothing"] is True
        json.dumps(out)  # verdict must be plain JSON for callers/loggers


def test_eta_and_age_are_reported_from_depth_and_throughput():
    out = assess(status(pending(30)), throughput_per_hour=30.0, now=NOW)
    assert out["signals"]["pending_depth"] == 30
    assert out["signals"]["eta_drain_seconds"] == pytest.approx(3600.0)
    assert out["signals"]["oldest_pending_age_seconds"] == pytest.approx(89.0)
    assert out["signals"]["throughput_source"] == "supplied"


def test_throughput_derived_from_recent_finished_jobs():
    done = [job(f"d-{i}", state="done", age=7200.0,
                finished_at=utcnow(NOW - 600.0), outcome="done") for i in range(12)]
    old = [job("d-old", state="done", age=90000.0,
               finished_at=utcnow(NOW - 7200.0), outcome="done")]
    out = assess(status(pending(2) + done + old), now=NOW)
    assert out["signals"]["throughput_per_hour"] == pytest.approx(12.0)
    assert out["signals"]["throughput_source"] == "finished_jobs"


# -------------------------------------------------------------------- defer
def test_strained_queue_defers_background_only():
    out = assess(status(pending(25)), throughput_per_hour=600.0, now=NOW)
    assert out["pressure"] == "strained"
    assert out["verdict"] == "defer"
    assert out["admission"]["background"] == "defer"
    assert out["admission"]["normal"] == "accept"
    assert out["admission"]["interactive"] == "accept"
    assert out["shed_candidates"] == []
    assert out["retry_after_seconds"] > 0


def test_old_pending_work_defers_even_at_small_depth():
    jobs = [job("j-old", age=1000.0), job("j-new", age=10.0)]
    out = assess(status(jobs), throughput_per_hour=600.0, now=NOW)
    assert out["verdict"] == "defer"
    assert "oldest_pending_age" in out["reasons"]


def test_slow_throughput_defers_via_eta():
    out = assess(status(pending(10)), throughput_per_hour=10.0, now=NOW)
    assert out["verdict"] == "defer"  # 1h ETA > 30m defer threshold
    assert "eta_drain" in out["reasons"]


def test_no_workers_and_autoscaler_brakes_defer():
    out = assess(status(pending(2)), throughput_per_hour=60.0, now=NOW,
                 autoscaler={"queue_depth": 2, "current_workers": 0,
                             "target_workers": 0, "quota_cap": 4, "brakes": []})
    assert out["verdict"] == "defer" and "no_workers" in out["reasons"]
    out = assess(status(pending(2)), throughput_per_hour=60.0, now=NOW,
                 autoscaler={"queue_depth": 2, "current_workers": 2,
                             "target_workers": 1, "quota_cap": 4, "brakes": ["ram"]})
    assert out["admission"]["background"] == "defer"
    assert "autoscaler_brakes" in out["reasons"]


def test_quota_reserve_defers_background_then_everything():
    def snap(bg, inter):
        return {"p1": {"buckets": {"day": {
            "daily_remaining": inter, "remaining_background": bg,
            "remaining_normal": inter, "remaining_interactive": inter}},
            "cooldowns": {}}}
    out = assess(status(pending(1)), throughput_per_hour=60.0, now=NOW,
                 quota_snapshot=snap(0, 5))
    assert out["admission"] == {"interactive": "accept", "normal": "accept",
                                 "background": "defer"}
    assert "quota_reserve" in out["reasons"]
    out = assess(status(pending(1)), throughput_per_hour=60.0, now=NOW,
                 quota_snapshot=snap(0, 0))
    assert set(out["admission"].values()) == {"defer"}
    assert "quota_exhausted" in out["reasons"]
    # A second provider with capacity means not exhausted.
    two = snap(0, 0)
    two["p2"] = snap(3, 3)["p1"]
    out = assess(status(pending(1)), throughput_per_hour=60.0, now=NOW,
                 quota_snapshot=two)
    assert out["verdict"] == "accept"


def test_recent_rate_limits_defer_background():
    out = assess(status(pending(1)), throughput_per_hour=60.0, now=NOW,
                 recent_rate_limits=9)
    assert out["admission"]["background"] == "defer"
    assert "recent_rate_limits" in out["reasons"]
    ledger = {"p1": {"recent": {"rate_limits": 3.0}},
              "p2": {"recent": {"rate_limits": 2.5}}}
    out = assess(status(pending(1)), throughput_per_hour=60.0, now=NOW,
                 provider_ledger=ledger)
    assert out["admission"]["background"] == "defer"


# --------------------------------------------------------------------- shed
def test_overloaded_queue_sheds_newest_background_first():
    jobs = pending(60)  # ages 60..119; newest are the low ages
    out = assess(status(jobs), throughput_per_hour=6000.0, now=NOW)
    assert out["pressure"] in ("overloaded", "critical")
    assert out["verdict"] == "shed"
    assert out["admission"] == {"interactive": "accept", "normal": "defer",
                                 "background": "shed"}
    # Shed only the excess over the defer depth, newest arrivals first so
    # work that has waited longest keeps its place.
    assert len(out["shed_candidates"]) == 60 - Thresholds().defer_depth
    assert out["shed_candidates"][0] == "j-0"
    assert "j-59" not in out["shed_candidates"]


def test_live_and_unknown_leases_are_never_shed():
    jobs = pending(55)
    jobs += [job("leased-bg", state="leased", lease_until=utcnow(NOW + 60),
                 lease_node="rig"),
             job("pending-but-active"),          # in active list below
             job("pending-with-lease", lease_until=utcnow(NOW + 60)),
             job("unknown-priority", priority=None),
             job("weird-priority", priority="urgent-ish"),
             job("normal-job", priority="normal"),
             job("interactive-job", priority="interactive"),
             job("retried-bg", attempts=1),
             job("meta-bg", priority=None, meta={"priority": "background"}),
             job("dup"), job("dup"),
             {"state": "pending", "priority": "background",
              "created_at": utcnow(NOW - 30)},  # no id
             job("no-created", created_at=None),
             job("done-bg", state="done", finished_at=utcnow(NOW - 30))]
    st = status(jobs)
    st["active"].append({"job_id": "pending-but-active"})
    out = assess(st, throughput_per_hour=6000.0, now=NOW)
    shed = set(out["shed_candidates"])
    for protected in ("leased-bg", "pending-but-active", "pending-with-lease",
                      "unknown-priority", "weird-priority", "normal-job",
                      "interactive-job", "retried-bg", "dup", "no-created",
                      "done-bg"):
        assert protected not in shed, protected
    assert "meta-bg" in shed  # explicit meta priority counts
    assert out["protected"]["leased_or_active"] >= 3
    assert out["protected"]["unknown_priority"] >= 2


def test_shed_pressure_without_candidates_still_defers_normal():
    jobs = pending(60, priority="normal")
    out = assess(status(jobs), throughput_per_hour=6000.0, now=NOW)
    assert out["shed_candidates"] == []
    assert out["admission"]["background"] == "shed"   # reject new low work
    assert out["admission"]["normal"] == "defer"
    assert out["admission"]["interactive"] == "accept"
    assert "no_sheddable_candidates" in out["reasons"]


def test_max_shed_cap_is_respected():
    th = Thresholds(max_shed_per_assessment=5)
    out = assess(status(pending(500)), throughput_per_hour=60000.0, now=NOW,
                 thresholds=th)
    assert len(out["shed_candidates"]) == 5


def test_zero_throughput_with_backlog_sheds_low_priority():
    out = assess(status(pending(30)), throughput_per_hour=0.0, now=NOW)
    assert out["verdict"] == "shed"
    assert "throughput_zero" in out["reasons"]
    assert out["signals"]["eta_drain_seconds"] is None


# --------------------------------------------------------------- hostile in
@pytest.mark.parametrize("bad", [None, [], "x", 42])
def test_non_dict_status_is_a_programmer_error(bad):
    with pytest.raises(ValueError):
        assess(bad, now=NOW)


def test_malformed_status_fails_closed_to_defer_not_shed():
    for st in ({}, {"counts": "nope", "jobs": "nope"},
               {"counts": {"pending": True}, "jobs": [None, 42, "x"]},
               {"counts": {"pending": -5}, "jobs": []}):
        out = assess(st, now=NOW)
        assert out["verdict"] == "defer", st
        assert out["shed_candidates"] == []
        json.dumps(out)


def test_inconsistent_counts_use_the_larger_depth_and_flag_it():
    st = status(pending(3))
    st["counts"]["pending"] = 80  # counts claim far more than rows show
    out = assess(st, throughput_per_hour=6000.0, now=NOW)
    assert out["signals"]["pending_depth"] == 80
    assert "counts_inconsistent" in out["reasons"]
    assert len(out["shed_candidates"]) <= 3  # only real rows can be named


def test_nonfinite_and_bool_numbers_are_unknown_not_crashes():
    for bad in (float("nan"), float("inf"), True, "fast", -1):
        out = assess(status(pending(2)), throughput_per_hour=bad, now=NOW)
        assert out["signals"]["throughput_per_hour"] is None
        json.dumps(out)
    out = assess(status(pending(2)), throughput_per_hour=60.0, now="soon")
    assert out["verdict"] in ("accept", "defer")
    json.dumps(out)


def test_future_created_at_is_clock_skew_not_negative_age():
    jobs = [job("j-future", age=-3600.0)]
    out = assess(status(jobs), throughput_per_hour=60.0, now=NOW)
    assert out["signals"]["oldest_pending_age_seconds"] == 0.0
    assert "clock_skew" in out["reasons"]
    assert out["verdict"] == "accept"


def test_bad_thresholds_rejected():
    with pytest.raises(ValueError):
        Thresholds(defer_depth=50, shed_depth=10)
    with pytest.raises(ValueError):
        Thresholds(defer_eta_seconds=float("nan"))
    with pytest.raises(ValueError):
        Thresholds(max_shed_per_assessment=0)
    with pytest.raises(ValueError):
        assess(status([]), thresholds={"defer_depth": 1}, now=NOW)


def test_input_is_not_mutated():
    st = status(pending(60))
    before = json.dumps(st, sort_keys=True)
    assess(st, throughput_per_hour=60.0, now=NOW)
    assert json.dumps(st, sort_keys=True) == before


# ------------------------------------------------------------ source wiring
class FakeStore:
    def __init__(self):
        self.calls = []

    def quota_snapshot(self):
        self.calls.append("quota_snapshot")
        return {}

    def provider_ledger(self):
        self.calls.append("provider_ledger")
        return {}

    def recent_rate_limits(self, seconds):
        self.calls.append("recent_rate_limits")
        return 0

    def get_state(self, key):
        self.calls.append(("get_state", key))
        return json.dumps({"queue_depth": 1, "current_workers": 2,
                           "target_workers": 2, "quota_cap": 4, "brakes": []})

    def consume(self, *a, **k):  # must never be called by an advisory read
        raise AssertionError("advisory policy consumed quota")

    def set_state(self, *a, **k):
        raise AssertionError("advisory policy wrote state")


def test_assess_sources_reads_only_and_composes_store_and_autoscaler():
    store = FakeStore()
    queue = type("Q", (), {"status": lambda self: status(pending(1))})()
    out = assess_sources(queue=queue, store=store,
                         throughput_per_hour=60.0, now=NOW)
    assert out["verdict"] == "accept"
    assert out["signals"]["workers"] == {"current": 2, "target": 2}
    assert set(c if isinstance(c, str) else c[0] for c in store.calls) <= {
        "quota_snapshot", "provider_ledger", "recent_rate_limits", "get_state"}


def test_assess_sources_source_failure_defers_without_leaking_error_text():
    class Boom:
        def status(self):
            raise RuntimeError("secret-token-in-message")
    out = assess_sources(queue=Boom(), now=NOW)
    assert out["verdict"] == "defer"
    assert out["shed_candidates"] == []
    assert "secret-token-in-message" not in json.dumps(out)
    assert out["source_errors"] == ["queue:RuntimeError"]


def test_real_queue_store_round_trip_leased_job_protected(tmp_path):
    clock = [NOW]
    store = QueueStore(tmp_path / "queue.json", clock=lambda: clock[0],
                       caps={"max_active": 8, "default_per_node": 4,
                             "per_worker": 2})
    for i in range(55):
        store.enqueue(f"work {i}", job_id=f"j-{i}",
                      meta={"priority": "background"})
    claimed = store.claim("rig", "rig-1")
    leased_id = claimed["job"]["id"]
    # QueueStore.status() rows do not carry meta, so enrich priority the way
    # a caller joining its own records would; leased row stays protected.
    st = store.status()
    for row in st["jobs"]:
        row["priority"] = "background"
    out = assess(st, throughput_per_hour=6000.0, now=NOW)
    assert out["verdict"] == "shed"
    assert leased_id not in out["shed_candidates"]
    assert out["signals"]["leased"] == 1
    # Advisory only: queue contents are exactly as before the assessment.
    after = store.status()
    assert after["counts"] == st["counts"]
    assert math.isfinite(out["retry_after_seconds"])
