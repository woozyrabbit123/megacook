"""Per-job queue ETA with confidence interval (megacook.queue_eta_flow).

Offline, deterministic: every clock is injected, no network, no spend.
"""
import copy
import json
import math
import random

import pytest

from megacook.queue_eta_flow import (
    estimate_job_eta,
    estimate_queue_etas,
    service_rates,
)

NOW = 1_800_000_000.0


def samples(cls="code", durations=(10.0, 20.0, 30.0), proven=True, **kw):
    return [{"model_class": cls, "duration_s": d, "proven_free": proven, **kw}
            for d in durations]


def job(jid, cls="code", state="pending", enqueued=NOW, **kw):
    row = {"id": jid, "model_class": cls, "state": state,
           "enqueued_ts": enqueued}
    row.update(kw)
    return row


# ------------------------------------------------------------------ basics

def test_fifo_eta_position_and_ci():
    jobs = [job("a"), job("b", enqueued=NOW + 1), job("c", enqueued=NOW + 2)]
    etas = estimate_queue_etas(jobs, samples(), now=NOW + 10)
    assert [e.job_id for e in etas] == ["a", "b", "c"]
    assert [e.position for e in etas] == [1, 2, 3]
    # mean service 20s, one server: starts 0/20/40, finishes 20/40/60
    assert [e.eta_start_s for e in etas] == [0.0, 20.0, 40.0]
    assert [e.eta_finish_s for e in etas] == [20.0, 40.0, 60.0]
    for e in etas:
        assert e.status == "known" and e.finish_known
        assert e.ci_low_s < e.eta_finish_s < e.ci_high_s
        assert e.mean_service_s == 20.0
        assert e.service_rate_per_hour == pytest.approx(180.0)
        assert e.samples_used == 3
    # uncertainty grows with work ahead
    widths = [e.ci_high_s - e.ci_low_s for e in etas]
    assert widths[0] < widths[1] < widths[2]


def test_parallelism_spreads_starts():
    jobs = [job(str(i), enqueued=NOW + i) for i in range(4)]
    etas = estimate_queue_etas(jobs, samples(), now=NOW, parallelism=2)
    assert [e.eta_start_s for e in etas] == [0.0, 0.0, 20.0, 20.0]
    assert [e.eta_finish_s for e in etas] == [20.0, 20.0, 40.0, 40.0]
    # a job starting now has no start uncertainty from the other server
    assert etas[1].start_ci_low_s == etas[1].start_ci_high_s == 0.0


def test_per_class_service_rates():
    pool = samples("code", (10.0, 20.0, 30.0)) + samples("chat", (2.0, 4.0, 6.0))
    jobs = [job("a", "chat"), job("b", "code", enqueued=NOW + 1)]
    etas = estimate_queue_etas(jobs, pool, now=NOW)
    assert etas[0].eta_finish_s == 4.0
    assert etas[1].eta_start_s == 4.0 and etas[1].eta_finish_s == 24.0
    rates = service_rates(pool)
    assert rates["code"].mean_s == 20.0 and rates["chat"].mean_s == 4.0
    assert rates["chat"].rate_per_hour == pytest.approx(900.0)


def test_single_job_lookup_and_terminal_and_missing():
    jobs = [job("a"), job("done1", state="done", finished_ts=NOW - 5)]
    eta = estimate_job_eta(jobs, samples(), "a", now=NOW)
    assert eta.position == 1 and eta.eta_finish_s == 20.0
    done = estimate_job_eta(jobs, samples(), "done1", now=NOW)
    assert done.status == "terminal" and done.position is None
    assert done.eta_finish_s is None  # known-finished, not a fake zero ETA
    with pytest.raises(KeyError):
        estimate_job_eta(jobs, samples(), "nope", now=NOW)
    # batch covers leased+pending only
    assert [e.job_id for e in estimate_queue_etas(jobs, samples(), now=NOW)] == ["a"]


# ------------------------------------------------------- unknown, not zero

def test_unknown_class_is_unknown_not_zero():
    jobs = [job("a", "mystery")]
    eta = estimate_job_eta(jobs, samples(), "a", now=NOW)
    assert eta.status == "unknown" and not eta.finish_known
    assert eta.eta_finish_s is None and eta.eta_start_s == 0.0
    assert eta.ci_low_s is None and eta.ci_high_s is None
    assert eta.unknown_classes == ("mystery",)
    assert eta.position == 1
    assert eta.deadline_breach_probability is None
    assert eta.deadline_breach_flag is None


def test_insufficient_and_unproven_samples_do_not_make_a_rate():
    pool = samples(durations=(10.0, 20.0))  # only 2 proven, min is 3
    pool += samples(durations=(1.0,) * 20, proven=False)  # unproven: ignored
    pool += [{"model_class": "code", "duration_s": 1.0, "proven_free": "yes"}]
    eta = estimate_job_eta([job("a")], pool, "a", now=NOW)
    assert eta.status == "unknown" and eta.eta_finish_s is None
    assert eta.excluded_unproven_samples == 21
    assert service_rates(pool) == {}


def test_unproven_samples_do_not_skew_proven_rate():
    pool = samples(durations=(10.0, 20.0, 30.0))
    pool += samples(durations=(0.5,) * 50, proven=False)
    eta = estimate_job_eta([job("a")], pool, "a", now=NOW)
    assert eta.mean_service_s == 20.0 and eta.samples_used == 3
    assert eta.excluded_unproven_samples == 50


def test_no_model_class_is_unknown_and_fallbacks_work():
    bare = {"id": "a", "state": "pending", "enqueued_ts": NOW}
    assert estimate_job_eta([bare], samples(), "a", now=NOW).status == "unknown"
    by_kind = {"id": "a", "state": "pending", "kind": "code", "enqueued_ts": NOW}
    assert estimate_job_eta([by_kind], samples(), "a", now=NOW).eta_finish_s == 20.0
    by_model = {"id": "a", "state": "pending", "model": "code", "enqueued_ts": NOW}
    assert estimate_job_eta([by_model], samples(), "a", now=NOW).eta_finish_s == 20.0


def test_unknown_ahead_poisons_only_what_it_must():
    # two servers: unknown job takes one, known job starts now on the other;
    # the third job may have to wait for either, so its start is unknown
    # but bounded above by the known server freeing.
    jobs = [job("u", "mystery"), job("a", enqueued=NOW + 1),
            job("b", enqueued=NOW + 2)]
    etas = {e.job_id: e for e in
            estimate_queue_etas(jobs, samples(), now=NOW, parallelism=2)}
    assert etas["a"].eta_start_s == 0.0 and etas["a"].eta_finish_s == 20.0
    assert etas["b"].eta_start_s is None and etas["b"].eta_finish_s is None
    assert etas["b"].eta_finish_upper_bound_s == 40.0
    assert etas["b"].position == 3


def test_stale_and_future_samples_excluded():
    pool = samples(durations=(10.0, 20.0, 30.0), finished_ts=NOW - 10)
    pool += samples(durations=(100.0, 100.0, 100.0), finished_ts=NOW - 100_000)
    pool += samples(durations=(1.0, 1.0, 1.0), finished_ts=NOW + 100_000)
    eta = estimate_job_eta([job("a")], pool, "a", now=NOW,
                           max_sample_age_s=3600.0)
    assert eta.mean_service_s == 20.0 and eta.samples_used == 3
    assert eta.excluded_stale_samples == 6


# ------------------------------------------------------------- in-flight

def test_inflight_remaining_delays_pending():
    leased = job("run", state="leased", started_ts=NOW - 15,
                 lease_until_ts=NOW + 100)
    jobs = [leased, job("a", enqueued=NOW + 1)]
    etas = {e.job_id: e for e in estimate_queue_etas(jobs, samples(), now=NOW)}
    assert etas["run"].position == 0
    assert etas["run"].eta_finish_s == pytest.approx(5.0)  # 20 mean - 15 elapsed
    assert etas["a"].eta_start_s == pytest.approx(5.0)
    assert etas["a"].eta_finish_s == pytest.approx(25.0)
    assert etas["a"].inflight_count == 1
    assert etas["a"].inflight_remaining_s == pytest.approx(5.0)
    assert etas["run"].inflight_remaining_s == pytest.approx(5.0)


def test_live_lease_is_pinned_against_priority():
    leased = job("run", state="leased", started_ts=NOW,
                 lease_until_ts=NOW + 100)
    hot = job("hot", enqueued=NOW + 1, priority="interactive")
    etas = estimate_queue_etas([leased, hot], samples(), now=NOW)
    assert [e.job_id for e in etas] == ["run", "hot"]
    assert etas[1].eta_start_s == pytest.approx(20.0)


def test_expired_lease_requeues_as_pending():
    dead = job("dead", state="leased", enqueued=NOW - 500,
               started_ts=NOW - 500, lease_until_ts=NOW - 1)
    jobs = [dead, job("a", enqueued=NOW - 400)]
    etas = estimate_queue_etas(jobs, samples(), now=NOW)
    assert [e.job_id for e in etas] == ["dead", "a"]  # FIFO by enqueue
    assert etas[0].position == 1 and etas[0].eta_start_s == 0.0
    assert etas[0].expired_leases_requeued == 1
    assert etas[0].inflight_count == 0


def test_overdue_live_lease_remaining_is_positive_but_bounded():
    leased = job("run", state="leased", started_ts=NOW - 10_000,
                 lease_until_ts=NOW + 100)
    eta = estimate_job_eta([leased], samples(), "run", now=NOW)
    assert 0.0 < eta.eta_finish_s <= 10.0  # at most half the mean


def test_more_leases_than_parallelism_raises_effective_parallelism():
    leased = [job("r%d" % i, state="leased", started_ts=NOW - 10,
                  lease_until_ts=NOW + 100) for i in range(3)]
    jobs = leased + [job("a", enqueued=NOW + 1)]
    eta = estimate_job_eta(jobs, samples(), "a", now=NOW, parallelism=1)
    assert eta.effective_parallelism == 3
    assert eta.eta_start_s == pytest.approx(10.0)  # earliest remaining


def test_unknown_inflight_class_makes_pending_unknown():
    leased = job("run", "mystery", state="leased", started_ts=NOW,
                 lease_until_ts=NOW + 100)
    eta = estimate_job_eta([leased, job("a", enqueued=NOW + 1)],
                           samples(), "a", now=NOW)
    assert eta.eta_start_s is None and eta.eta_finish_s is None
    assert eta.unknown_classes == ("mystery",)


# ------------------------------------------------------- priority / ageing

def test_priority_jump_and_bypass_count():
    jobs = [job("bg", priority="background"),
            job("hot", enqueued=NOW + 1, priority="interactive")]
    etas = estimate_queue_etas(jobs, samples(), now=NOW + 2)
    assert [e.job_id for e in etas] == ["hot", "bg"]
    assert etas[1].priority_jumps_suffered == 1
    assert etas[1].position == 2


def test_priority_jumps_are_bounded():
    jobs = [job("bg", priority="background")]
    jobs += [job("hot%d" % i, enqueued=NOW + 1 + i, priority="interactive")
             for i in range(5)]
    etas = estimate_queue_etas(jobs, samples(), now=NOW + 10,
                               max_priority_jumps=2)
    bg = next(e for e in etas if e.job_id == "bg")
    assert bg.priority_jumps_suffered <= 2
    assert bg.position <= 3  # FIFO position 1 + bound 2
    assert [e.job_id for e in etas[:3]] == ["hot0", "hot1", "bg"]


def test_zero_jump_bound_is_strict_fifo():
    jobs = [job("bg", priority="background"),
            job("hot", enqueued=NOW + 1, priority="interactive")]
    etas = estimate_queue_etas(jobs, samples(), now=NOW + 2,
                               max_priority_jumps=0)
    assert [e.job_id for e in etas] == ["bg", "hot"]


def test_ageing_promotes_long_waiting_background():
    jobs = [job("bg", enqueued=NOW, priority="background"),
            job("hot", enqueued=NOW + 100, priority="interactive")]
    # bg waited 2 ageing intervals by NOW+100: background -> interactive,
    # then FIFO wins.
    etas = estimate_queue_etas(jobs, samples(), now=NOW + 100,
                               ageing_seconds=30.0)
    assert [e.job_id for e in etas] == ["bg", "hot"]
    assert etas[0].effective_priority == "interactive"


def test_unknown_priority_fails_closed_to_normal():
    jobs = [job("bg", priority="background"),
            job("weird", enqueued=NOW + 1, priority="URGENT!!!"),
            job("hot", enqueued=NOW + 2, priority="interactive")]
    etas = estimate_queue_etas(jobs, samples(), now=NOW + 3)
    assert [e.job_id for e in etas] == ["hot", "weird", "bg"]
    assert etas[1].effective_priority == "normal"


def test_jump_bound_invariant_randomised():
    rng = random.Random(20270101)
    for bound in (0, 1, 3, 7):
        jobs = [job("j%02d" % i, enqueued=NOW + i,
                    priority=rng.choice(
                        ["interactive", "normal", "background"]))
                for i in range(40)]
        etas = estimate_queue_etas(jobs, samples(), now=NOW + 40,
                                   max_priority_jumps=bound,
                                   ageing_seconds=10_000.0)  # ageing off-ish
        fifo = {j["id"]: i + 1 for i, j in enumerate(jobs)}
        for e in etas:
            assert e.priority_jumps_suffered <= bound
            assert e.position <= fifo[e.job_id] + bound


# ---------------------------------------------------------------- deadline

def test_deadline_breach_probability_and_flag():
    base = [job("a", deadline_ts=NOW + 20)]  # budget == mean finish
    eta = estimate_job_eta(base, samples(), "a", now=NOW)
    assert eta.deadline_breach_probability == pytest.approx(0.5, abs=0.02)
    assert eta.deadline_breach_flag is True  # default threshold 0.5
    far = estimate_job_eta([job("a", deadline_ts=NOW + 1000)],
                           samples(), "a", now=NOW)
    assert far.deadline_breach_probability < 0.01
    assert far.deadline_breach_flag is False
    tight = estimate_job_eta([job("a", deadline_ts=NOW + 5)],
                             samples(), "a", now=NOW)
    assert tight.deadline_breach_probability > 0.9
    assert tight.deadline_breach_flag is True
    # custom threshold: 0.5 probability is not a flag at 0.9
    calm = estimate_job_eta(base, samples(), "a", now=NOW,
                            breach_threshold=0.9)
    assert calm.deadline_breach_flag is False


def test_passed_deadline_is_certain_breach_even_when_unknown():
    eta = estimate_job_eta([job("a", "mystery", deadline_ts=NOW - 1)],
                           samples(), "a", now=NOW)
    assert eta.eta_finish_s is None
    assert eta.deadline_breach_probability == 1.0
    assert eta.deadline_breach_flag is True


def test_zero_variance_collapses_ci_and_breach_is_step():
    pool = samples(durations=(20.0, 20.0, 20.0, 20.0))
    eta = estimate_job_eta([job("a", deadline_ts=NOW + 21)], pool, "a", now=NOW)
    assert eta.ci_low_s == eta.ci_high_s == 20.0
    assert eta.deadline_breach_probability == 0.0
    late = estimate_job_eta([job("a", deadline_ts=NOW + 19)], pool, "a", now=NOW)
    assert late.deadline_breach_probability == 1.0


def test_confidence_and_sample_size_move_ci_width():
    jobs = [job("a")]
    narrow = estimate_job_eta(jobs, samples(), "a", now=NOW, confidence=0.5)
    wide = estimate_job_eta(jobs, samples(), "a", now=NOW, confidence=0.99)
    assert (wide.ci_high_s - wide.ci_low_s) > (narrow.ci_high_s - narrow.ci_low_s)
    many = samples(durations=tuple([10.0, 20.0, 30.0] * 10))
    surer = estimate_job_eta(jobs, many, "a", now=NOW)
    base = estimate_job_eta(jobs, samples(), "a", now=NOW)
    assert (surer.ci_high_s - surer.ci_low_s) < (base.ci_high_s - base.ci_low_s)


# --------------------------------------------------------------- validation

@pytest.mark.parametrize("kw", [
    {"parallelism": 0}, {"parallelism": True}, {"parallelism": 1.5},
    {"parallelism": 10_000}, {"confidence": 0.0}, {"confidence": 1.0},
    {"confidence": float("nan")}, {"min_samples": 1}, {"min_samples": True},
    {"max_priority_jumps": -1}, {"max_priority_jumps": 1.5},
    {"ageing_seconds": 0}, {"ageing_seconds": float("inf")},
    {"breach_threshold": 0.0}, {"breach_threshold": 1.5},
    {"max_sample_age_s": -5},
])
def test_bad_parameters_rejected(kw):
    with pytest.raises(ValueError):
        estimate_job_eta([job("a")], samples(), "a", now=NOW, **kw)


@pytest.mark.parametrize("bad", [
    {"duration_s": 0.0}, {"duration_s": -1.0}, {"duration_s": float("nan")},
    {"duration_s": float("inf")}, {"duration_s": True},
    {"duration_s": "20"}, {"model_class": ""}, {"model_class": 7},
])
def test_bad_samples_rejected(bad):
    pool = samples()
    row = {"model_class": "code", "duration_s": 20.0, "proven_free": True}
    row.update(bad)
    with pytest.raises(ValueError):
        estimate_job_eta([job("a")], pool + [row], "a", now=NOW)


def test_bad_jobs_rejected():
    with pytest.raises(ValueError):  # duplicate ids
        estimate_queue_etas([job("a"), job("a")], samples(), now=NOW)
    with pytest.raises(ValueError):  # non-finite deadline
        estimate_job_eta([job("a", deadline_ts=float("inf"))],
                         samples(), "a", now=NOW)
    with pytest.raises(ValueError):  # unknown state
        estimate_job_eta([job("a", state="exploded")], samples(), "a", now=NOW)
    with pytest.raises(ValueError):  # missing id
        estimate_queue_etas([{"state": "pending"}], samples(), now=NOW)
    with pytest.raises(ValueError):  # non-finite now
        estimate_job_eta([job("a")], samples(), "a", now=float("nan"))
    with pytest.raises(ValueError):  # oversized queue
        estimate_queue_etas([job("j%d" % i) for i in range(9000)],
                            samples(), now=NOW)


def test_inputs_not_mutated_and_output_json_safe():
    jobs = [job("a", priority="background"),
            job("b", enqueued=NOW + 1, deadline_ts=NOW + 100)]
    pool = samples()
    jobs_before, pool_before = copy.deepcopy(jobs), copy.deepcopy(pool)
    etas = estimate_queue_etas(jobs, pool, now=NOW)
    assert jobs == jobs_before and pool == pool_before
    blob = json.dumps([e.to_dict() for e in etas])
    assert json.loads(blob)[0]["job_id"] in ("a", "b")
    assert all(math.isfinite(v) for e in etas for v in e.to_dict().values()
               if isinstance(v, float))


def test_remote_queue_status_rows_feed_directly(tmp_path):
    """Integration: QueueStore.status() rows (ISO times, kind/model) work."""
    from megacook.remote_queue import QueueStore

    class Clock:
        now = NOW

        def __call__(self):
            return self.now

    store = QueueStore(tmp_path / "q.json", clock=Clock(), lease_seconds=120.0)
    for i in range(3):
        store.enqueue("prompt %d" % i, job_id="j%d" % i, kind="code")
    claimed = store.claim("laptop", "w1")
    assert claimed["job"]["id"] == "j0"
    rows = store.status()["jobs"]
    etas = estimate_queue_etas(rows, samples(), now=NOW)
    assert [e.job_id for e in etas] == ["j0", "j1", "j2"]
    assert etas[0].position == 0  # leased, pinned
    assert etas[1].position == 1 and etas[1].eta_start_s == pytest.approx(20.0)
    assert etas[2].eta_finish_s == pytest.approx(60.0)
