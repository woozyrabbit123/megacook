"""Offline batch sharding planner: balanced, oversized-isolated, no execution."""
import json
import math

import pytest

from megacook import batch_sharding as bs
from megacook.batch import MAX_PROMPT_CHARS, MAX_RECORDS, parse_records

SECRET = "SECRET-PROMPT-TEXT-do-not-echo"


def jobs(*sizes):
    return [{"id": f"j{i}", "estimated_tokens": s} for i, s in enumerate(sizes)]


def shard_ids(plan):
    return [[j["id"] for j in s["jobs"]] for s in plan["shards"]]


def test_balances_by_estimated_tokens_not_job_count():
    # Count-based round robin would give 100+90 vs 10+10; LPT must do better.
    plan = bs.plan_batch_shards(jobs(100, 90, 10, 10), workers=2)
    loads = sorted(w["estimated_tokens"] for w in plan["worker_loads"])
    assert loads == [100, 110]
    assert plan["total_jobs"] == 4 and plan["total_estimated_tokens"] == 210
    assert plan["estimated_calls"] == 4 and plan["executes_nothing"] is True
    assert sorted(i for s in shard_ids(plan) for i in s) == ["j0", "j1", "j2", "j3"]


def test_deterministic_and_ids_in_input_order_within_shard():
    a = bs.plan_batch_shards(jobs(30, 30, 30, 30), workers=2)
    b = bs.plan_batch_shards(jobs(30, 30, 30, 30), workers=2)
    assert a == b
    for ids in shard_ids(a):
        assert ids == sorted(ids)


def test_oversized_job_isolated_by_default_and_explicit_threshold():
    plan = bs.plan_batch_shards(jobs(1000, 10, 10, 10, 10), workers=4)
    over = [s for s in plan["shards"] if s["oversized"]]
    assert len(over) == 1 and [j["id"] for j in over[0]["jobs"]] == ["j0"]
    assert plan["oversized_jobs"] == ["j0"] and plan["oversized_count"] == 1
    # Explicit threshold isolates even when it would not dominate.
    plan2 = bs.plan_batch_shards(jobs(50, 49, 49), workers=2, oversized_tokens=49)
    assert plan2["oversized_jobs"] == ["j0"]
    assert ["j0"] in shard_ids(plan2)


def test_max_shard_tokens_caps_every_normal_shard():
    plan = bs.plan_batch_shards(jobs(60, 60, 40, 40, 40), workers=2,
                                 max_shard_tokens=100)
    assert all(s["estimated_tokens"] <= 100 for s in plan["shards"])
    assert plan["shard_count"] == 3  # 60+40, 60+40, 40
    # A job over the cap is isolated and flagged, never packed with others.
    plan2 = bs.plan_batch_shards(jobs(500, 10, 10), workers=2,
                                  max_shard_tokens=100)
    big = [s for s in plan2["shards"] if s["estimated_tokens"] > 100]
    assert len(big) == 1 and [j["id"] for j in big[0]["jobs"]] == ["j0"]
    assert big[0]["oversized"] is True


def test_prompt_text_estimated_via_context_and_never_echoed():
    plan = bs.plan_batch_shards(
        [{"id": "a", "prompt": SECRET + " x" * 300},
         {"id": "b", "prompt": "hi"}], workers=2)
    assert SECRET not in json.dumps(plan) and SECRET not in bs.format_summary(plan)
    by_id = {j["id"]: j for s in plan["shards"] for j in s["jobs"]}
    assert by_id["a"]["estimated_tokens"] > by_id["b"]["estimated_tokens"] > 0
    assert by_id["a"]["size_bytes"] == len((SECRET + " x" * 300).encode())


def test_template_records_compose_batch_rendering():
    records = parse_records('{"id": 1, "text": "' + SECRET + '"}\n'
                            '{"id": 2, "text": "short"}\n')
    plan = bs.plan_batch_shards(records, workers=2, template="Say {text} please")
    assert SECRET not in json.dumps(plan)
    assert plan["total_jobs"] == 2
    with pytest.raises(bs.BatchShardingError) as exc:
        bs.plan_batch_shards(records, workers=2, template="Say {missing}")
    assert SECRET not in str(exc.value)


def test_messages_and_explicit_estimate_is_a_floor_not_a_lie():
    plan = bs.plan_batch_shards(
        [{"id": "m", "messages": [{"role": "user", "content": "hello world"}]},
         {"id": "x", "prompt": "y" * 900, "estimated_tokens": 1}], workers=2)
    by_id = {j["id"]: j for s in plan["shards"] for j in s["jobs"]}
    assert by_id["m"]["estimated_tokens"] > 0
    assert by_id["x"]["estimated_tokens"] >= 300  # text wins over tiny claim


def test_workers_from_resources_plan_and_facts():
    assert bs.workers_from_resource_plan({"max_workers": 3}) == 3
    plan = bs.plan_batch_shards(jobs(10, 10, 10), workers={"max_workers": 3})
    assert plan["workers"] == 3 and plan["shard_count"] == 3
    facts = {"memory": {"effective_total_mb": 16384, "total_mb": 16384,
                        "cgroup_limit_mb": None},
             "cpu": {"logical": 8}, "keys": {"ready_providers": []},
             "gpu": {}, "container": False}
    plan2 = bs.plan_from_resource_facts(jobs(10, 10), facts)
    assert 1 <= plan2["workers"] <= 4  # resources.plan: one per two CPUs
    assert plan2["resource_max_workers"] == plan2["workers"]


def test_empty_and_more_workers_than_jobs():
    plan = bs.plan_batch_shards([], workers=4)
    assert plan["shards"] == [] and plan["total_jobs"] == 0
    assert plan["idle_workers"] == 4 and plan["imbalance_ratio"] == 1.0
    plan2 = bs.plan_batch_shards(jobs(5, 5), workers=8)
    assert plan2["shard_count"] == 2 and plan2["idle_workers"] == 6


def test_plain_strings_and_tuples_and_generator():
    plan = bs.plan_batch_shards(iter(["aaaa", ("named", "bb")]), workers=2)
    assert sorted((i for s in shard_ids(plan) for i in s), key=str) == [0, "named"]


def test_max_calls_flag_composes_batch_default():
    plan = bs.plan_batch_shards(jobs(1, 1, 1), workers=2, max_calls=2)
    assert plan["exceeds_max_calls"] is True and plan["max_calls"] == 2
    assert bs.plan_batch_shards(jobs(1), workers=1)["exceeds_max_calls"] is False


@pytest.mark.parametrize("bad_workers", [0, -1, True, 2.5, "4", None,
                                         math.nan, math.inf, 10 ** 30, 65])
def test_hostile_worker_counts_refused(bad_workers):
    with pytest.raises(bs.BatchShardingError):
        bs.plan_batch_shards(jobs(1), workers=bad_workers)


@pytest.mark.parametrize("field,value", [
    ("estimated_tokens", math.nan), ("estimated_tokens", math.inf),
    ("estimated_tokens", -5), ("estimated_tokens", True),
    ("estimated_tokens", "10"), ("estimated_tokens", 10 ** 40),
    ("size_bytes", math.nan), ("size_bytes", -1),
])
def test_hostile_job_sizes_refused_without_echo(field, value):
    with pytest.raises(bs.BatchShardingError) as exc:
        bs.plan_batch_shards([{"id": "a", "prompt": SECRET, field: value}],
                             workers=2)
    assert SECRET not in str(exc.value)


@pytest.mark.parametrize("kwargs", [
    {"max_shard_tokens": 0}, {"max_shard_tokens": math.nan},
    {"oversized_tokens": -1}, {"oversized_tokens": math.inf},
    {"reserved_output": math.nan}, {"reserved_output": -1},
    {"max_calls": -1}, {"max_calls": math.inf}, {"max_calls": True},
])
def test_hostile_budgets_refused(kwargs):
    with pytest.raises(bs.BatchShardingError):
        bs.plan_batch_shards(jobs(1), workers=2, **kwargs)


def test_duplicate_and_bad_ids_and_huge_inputs_refused():
    with pytest.raises(bs.BatchShardingError):
        bs.plan_batch_shards([{"id": "a"}, {"id": "a"}], workers=2)
    for bad in ({"id": ""}, {"id": True}, {"id": "x" * 513}, {"id": ["a"]}):
        with pytest.raises(bs.BatchShardingError):
            bs.plan_batch_shards([bad], workers=1)
    with pytest.raises(bs.BatchShardingError):
        bs.plan_batch_shards([{"id": "a", "prompt": "x" * (MAX_PROMPT_CHARS + 1)}],
                             workers=1)
    with pytest.raises(bs.BatchShardingError):
        bs.plan_batch_shards([{"id": i} for i in range(MAX_RECORDS + 1)], workers=1)
    for bad_jobs in (None, "jobs", b"jobs", 42, {"id": "a"}):
        with pytest.raises(bs.BatchShardingError):
            bs.plan_batch_shards(bad_jobs, workers=1)


def test_reserved_output_counts_toward_load():
    plain = bs.plan_batch_shards(jobs(10, 10), workers=2)
    reserved = bs.plan_batch_shards(jobs(10, 10), workers=2, reserved_output=5)
    assert reserved["total_estimated_tokens"] == plain["total_estimated_tokens"] + 10


def test_zero_size_jobs_balance_by_count_and_job_cap():
    plan = bs.plan_batch_shards(jobs(0, 0, 0, 0), workers=2)
    assert sorted(w["jobs"] for w in plan["worker_loads"]) == [2, 2]
    capped = bs.plan_batch_shards(jobs(1, 1, 1, 1, 1), workers=2,
                                   max_jobs_per_shard=2)
    assert capped["shard_count"] == 3
    assert all(s["job_count"] <= 2 for s in capped["shards"])
    with pytest.raises(bs.BatchShardingError):
        bs.plan_batch_shards(jobs(1), workers=1, max_jobs_per_shard=0)
