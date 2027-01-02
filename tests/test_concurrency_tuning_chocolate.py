"""Offline concurrency tuning: recommendations only, executes nothing."""
import math

import pytest

from megacook.concurrency_tuning import recommend_concurrency


def obs(workers, throughput, *, provider="groq", model="m1", samples=100,
        errors=0, latency=1.0):
    return {"provider": provider, "model": model, "concurrency": workers,
            "samples": samples, "errors": errors,
            "mean_latency_seconds": latency,
            "throughput_per_second": throughput}


def rec(result, key="groq/m1"):
    return next(r for r in result["recommendations"] if r["key"] == key)


def test_knee_picks_diminishing_returns_point_not_max():
    out = recommend_concurrency(
        [obs(1, 1.0), obs(2, 1.9), obs(4, 3.4), obs(8, 3.6)],
        current={"groq/m1": 2})
    r = rec(out)
    assert r["recommended_workers"] == 4
    assert r["knee_workers"] == 4
    assert r["action"] == "increase"
    assert "diminishing_returns_knee" in r["reasons"]
    assert out["executed"] is False


def test_linear_scaling_recommends_highest_measured():
    out = recommend_concurrency([obs(1, 1.0), obs(2, 2.0), obs(4, 4.0)],
                                current={"groq/m1": 1})
    assert rec(out)["recommended_workers"] == 4


def test_thin_samples_hold_current():
    out = recommend_concurrency([obs(1, 1.0, samples=3), obs(8, 8.0, samples=3)],
                                current={"groq/m1": 3})
    r = rec(out)
    assert r["recommended_workers"] == 3
    assert r["action"] == "hold"
    assert r["confidence"] == "low"
    assert "thin_samples_hold" in r["reasons"]


def test_single_level_holds_even_with_many_samples():
    out = recommend_concurrency([obs(8, 8.0, samples=10000)],
                                current={"groq/m1": 2})
    assert rec(out)["recommended_workers"] == 2
    assert "thin_samples_hold" in rec(out)["reasons"]


def test_error_rate_excludes_fast_but_failing_level():
    out = recommend_concurrency(
        [obs(1, 1.0), obs(2, 1.9), obs(4, 4.0, errors=30)],
        current={"groq/m1": 4})
    r = rec(out)
    assert r["recommended_workers"] == 2
    assert r["action"] == "decrease"
    level4 = next(l for l in r["levels"] if l["workers"] == 4)
    assert level4["eligible"] is False
    assert level4["error_rate"] == pytest.approx(0.30)


def test_all_levels_failing_backs_off_to_smallest():
    out = recommend_concurrency(
        [obs(2, 2.0, errors=50), obs(4, 4.0, errors=60)],
        current={"groq/m1": 4})
    r = rec(out)
    assert r["recommended_workers"] == 2
    assert "no_eligible_level_backoff" in r["reasons"]


def test_latency_budget_excludes_slow_level_and_derives_throughput():
    rows = [{"provider": "groq", "model": "m1", "workers": w, "samples": 50,
             "errors": 0, "mean_latency_seconds": lat}
            for w, lat in [(1, 1.0), (2, 1.1), (4, 9.0)]]
    out = recommend_concurrency(rows, current={"groq/m1": 1},
                                latency_budget_seconds=5.0)
    r = rec(out)
    assert r["recommended_workers"] == 2
    # Little's-law derivation: 2 workers / 1.1s.
    lvl = next(l for l in r["levels"] if l["workers"] == 2)
    assert lvl["throughput_per_second"] == pytest.approx(2 / 1.1)


def test_duplicate_levels_aggregate_weighted_by_samples():
    out = recommend_concurrency(
        [obs(2, 1.0, samples=100, errors=0), obs(2, 3.0, samples=300, errors=30),
         obs(4, 2.6, samples=400, errors=0)],
        current={"groq/m1": 2}, max_error_rate=0.10)
    lvl = next(l for l in rec(out)["levels"] if l["workers"] == 2)
    assert lvl["samples"] == 400
    assert lvl["throughput_per_second"] == pytest.approx(2.5)
    assert lvl["error_rate"] == pytest.approx(30 / 400)


def test_provider_cap_and_zai_hard_cap():
    cfg = {"providers": {"groq": {"max_concurrency": 3},
                         "zai": {"max_concurrency": 8}}}
    out = recommend_concurrency(
        [obs(1, 1.0), obs(8, 8.0),
         obs(1, 1.0, provider="zai"), obs(8, 8.0, provider="zai")],
        current={"groq/m1": 1, "zai/m1": 1}, cfg=cfg)
    assert rec(out)["recommended_workers"] == 3
    assert "provider_cap" in rec(out)["reasons"]
    assert rec(out, "zai/m1")["recommended_workers"] == 1


def test_resource_plan_ceiling_allocates_across_models():
    rows = []
    for model in ("a", "b"):
        rows += [obs(1, 1.0, model=model), obs(8, 8.0, model=model)]
    out = recommend_concurrency(rows, current={"groq/a": 8, "groq/b": 8},
                                resource_plan={"max_workers": 6})
    assert out["resource_ceiling"] == 6
    assert out["total_recommended_workers"] == 6
    assert all(r["recommended_workers"] == 3 for r in out["recommendations"])
    assert all("resource_ceiling" in r["reasons"] for r in out["recommendations"])


def test_resource_facts_compose_resources_plan():
    facts = {"memory": {"effective_total_mb": 16384, "total_mb": 16384,
                        "cgroup_limit_mb": None},
             "cpu": {"logical": 8}, "gpu": {},
             "keys": {"ready_providers": ["groq"]}, "container": False}
    out = recommend_concurrency([obs(1, 1.0), obs(8, 8.0)],
                                current={"groq/m1": 8}, resource_facts=facts)
    # resources.plan: cpu_cap=4, ram_cap large -> ceiling 4.
    assert out["resource_ceiling"] == 4
    assert rec(out)["recommended_workers"] == 4


def test_store_demoted_or_unavailable_never_increases_and_only_reads():
    calls = []

    class FakeStore:
        def provider_health(self, providers):
            calls.append(("health", list(providers)))
            return {"groq": {"demoted": True, "reasons": ["rate_limits"]}}

        def status(self, provider, model):
            calls.append(("status", provider, model))
            return {"available": False}

        def record(self, *a):  # must never be called
            raise AssertionError("executed a write")

    out = recommend_concurrency([obs(1, 1.0), obs(8, 8.0)],
                                current={"groq/m1": 2}, store=FakeStore())
    r = rec(out)
    assert r["recommended_workers"] == 2
    assert "store_demoted_hold" in r["reasons"]
    assert "store_unavailable_hold" in r["reasons"]
    assert {c[0] for c in calls} == {"health", "status"}


def test_store_read_failure_fails_closed_to_current():
    class BrokenStore:
        def provider_health(self, providers):
            raise RuntimeError("db gone")

        def status(self, provider, model):
            raise RuntimeError("db gone")

    out = recommend_concurrency([obs(1, 1.0), obs(8, 8.0)],
                                current={"groq/m1": 2}, store=BrokenStore())
    assert rec(out)["recommended_workers"] == 2
    assert "store_unavailable_hold" in rec(out)["reasons"]


def test_routing_task_exclusion():
    cfg = {"providers": {"groq": {"allowed_classes": ["chat"]}}}
    out = recommend_concurrency([obs(1, 1.0), obs(8, 8.0)],
                                current={"groq/m1": 4}, cfg=cfg, task="code")
    r = rec(out)
    assert r["recommended_workers"] == 0
    assert r["action"] == "exclude"
    assert "excluded_for_task" in r["reasons"]
    with pytest.raises(ValueError):
        recommend_concurrency([], cfg=cfg, task="nonsense")


def test_malformed_rows_rejected_not_silently_used():
    rows = [obs(1, 1.0), obs(2, 2.0),
            {"provider": "groq", "model": "m1", "concurrency": True,
             "samples": 100, "throughput_per_second": 99},
            obs(4, math.inf), obs(4, 4.0, samples=-1),
            {"provider": "bad/name", "model": "m", "concurrency": 4,
             "samples": 100, "throughput_per_second": 99},
            "junk", obs(4, 4.0, errors=101)]
    out = recommend_concurrency(rows, current={"groq/m1": 1})
    assert out["rejected_observations"] == 6
    assert rec(out)["recommended_workers"] == 2


def test_model_ids_with_slashes_and_tuple_current_keys():
    rows = [obs(1, 1.0, provider="openrouter", model="vendor/model:free"),
            obs(2, 1.9, provider="openrouter", model="vendor/model:free")]
    out = recommend_concurrency(
        rows, current={("openrouter", "vendor/model:free"): 1})
    r = rec(out, "openrouter/vendor/model:free")
    assert r["current_workers"] == 1
    assert r["recommended_workers"] == 2


def test_empty_and_bad_params():
    out = recommend_concurrency([])
    assert out["recommendations"] == [] and out["executed"] is False
    for kw in ({"min_samples": 0}, {"min_samples": True},
                {"max_error_rate": 1.5}, {"knee_gain": -0.1},
                {"latency_budget_seconds": math.nan}):
        with pytest.raises(ValueError):
            recommend_concurrency([], **kw)
    with pytest.raises(ValueError):
        recommend_concurrency("not rows")


def test_zero_sample_row_cannot_poison_sampled_level():
    out = recommend_concurrency(
        [obs(2, 1.0, samples=100), obs(2, 1e6, samples=0),
         obs(4, 1.9, samples=100)],
        current={"groq/m1": 2})
    lvl = next(l for l in rec(out)["levels"] if l["workers"] == 2)
    assert lvl["throughput_per_second"] == pytest.approx(1.0)
    assert rec(out)["recommended_workers"] == 4


def test_malformed_cfg_store_and_resource_facts_fail_closed():
    out = recommend_concurrency([obs(1, 1.0), obs(8, 8.0)],
                                current={"groq/m1": 2}, cfg={"providers": []},
                                task="code")
    assert rec(out)["recommended_workers"] == 0

    class WeirdStore:
        def provider_health(self, providers):
            return ["not", "a", "dict"]

        def status(self, provider, model):
            return None

    out = recommend_concurrency([obs(1, 1.0), obs(8, 8.0)],
                                current={"groq/m1": 2}, store=WeirdStore(),
                                resource_facts={"bogus": True})
    assert rec(out)["recommended_workers"] == 0  # resource ceiling 0
    assert out["resource_ceiling"] == 0
