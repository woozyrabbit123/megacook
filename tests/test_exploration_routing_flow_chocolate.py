"""Offline explore/exploit planner: UCB probes under a hard £0 cap."""
import json
import math
import subprocess
import sys

import pytest

from megacook.exploration_routing_flow import (
    ExplorationError,
    main,
    plan_exploration,
)


def model(mid, quality=0.8, samples=50, quota=100, **extra):
    row = {
        "id": mid,
        "quality_mean": quality,
        "samples": samples,
        "quota_remaining": quota,
        "proven_free": True,
        "private_safe": True,
    }
    row.update(extra)
    return row


def rows_by_id(plan):
    return {row["id"]: row for row in plan["models"]}


def test_ucb_ranks_under_measured_above_slightly_better_proven_model():
    plan = plan_exploration(
        [
            model("prov/proven", quality=0.90, samples=100),
            model("prov/new", quality=0.80, samples=2),
        ],
        total_jobs=100,
        exploration_cap_percent=10,
        confidence_samples=30,
    )
    assert plan["ucb_ranking"][0] == "prov/new"
    assert plan["exploration_order"] == ["prov/new"]
    # Exploit still trusts the measured mean, not the exploration bonus.
    assert plan["exploit_order"] == ["prov/proven", "prov/new"]
    new = rows_by_id(plan)["prov/new"]
    assert new["probe_jobs_needed"] == 28
    assert new["probe_jobs_allocated"] == 10
    assert plan["exploration_jobs"] == 10
    assert plan["exploration_share_percent"] == 10.0
    assert plan["exploit_jobs"] == 90
    assert plan["unallocated_jobs"] == 0


def test_exploration_cap_is_floored_and_budget_is_a_hard_minimum_cap():
    models = [model("p/new", samples=0, quality=None)]
    plan = plan_exploration(models, total_jobs=19, exploration_cap_percent=10)
    assert plan["exploration_budget_cap_jobs"] == 1  # floor(1.9), never round up
    assert plan["exploration_jobs"] == 1

    plan = plan_exploration(
        models, total_jobs=100, exploration_cap_percent=50,
        exploration_budget_jobs=3,
    )
    assert plan["exploration_budget_cap_jobs"] == 3
    assert plan["exploration_jobs"] == 3
    assert plan["exploration_share_percent"] == 3.0


@pytest.mark.parametrize("cap,expected", [(0, 0), (100, 40)])
def test_cap_zero_and_hundred(cap, expected):
    plan = plan_exploration(
        [model("p/new", samples=0, quality=None, quota=100)],
        total_jobs=40, exploration_cap_percent=cap, confidence_samples=100,
    )
    assert plan["exploration_jobs"] == expected
    assert plan["exploit_jobs"] == 40 - expected


def test_probe_allocation_round_robins_in_ucb_order():
    plan = plan_exploration(
        [
            model("p/a", quality=0.7, samples=0),
            model("p/b", quality=0.7, samples=0),
            model("p/c", quality=0.7, samples=0),
        ],
        total_jobs=10, exploration_cap_percent=50, confidence_samples=30,
    )
    # Exact ties break by routing order (input order here), then id.
    assert plan["exploration_order"] == ["p/a", "p/b", "p/c"]
    got = rows_by_id(plan)
    assert [got[k]["probe_jobs_allocated"] for k in ("p/a", "p/b", "p/c")] == [2, 2, 1]


def test_ties_are_deterministic_regardless_of_input_order_with_routing_order():
    models = [model("p/b", quality=0.7, samples=5),
              model("p/a", quality=0.7, samples=5)]
    kwargs = dict(total_jobs=10, routing_order=["p/b", "p/a"])
    first = plan_exploration(models, **kwargs)
    second = plan_exploration(list(reversed(models)), **kwargs)
    assert first["ucb_ranking"] == second["ucb_ranking"] == ["p/b", "p/a"]
    assert first["exploit_order"] == second["exploit_order"] == ["p/b", "p/a"]
    # Without a routing order, exact ties fall back to id order.
    assert plan_exploration(models, total_jobs=10)["ucb_ranking"] == ["p/a", "p/b"]
    assert plan_exploration(list(reversed(models)), total_jobs=10)["ucb_ranking"] == ["p/a", "p/b"]


def test_never_explores_paid_unknown_or_private_unsafe():
    plan = plan_exploration(
        [
            model("p/paid", samples=0, quality=None, paid=True),
            model("p/unknown", samples=0, quality=None, proven_free=False),
            model("p/unsafe", samples=0, quality=None, private_safe=False),
            model("p/safe", samples=0, quality=None),
        ],
        total_jobs=100, exploration_cap_percent=100, confidence_samples=10,
    )
    assert plan["exploration_order"] == ["p/safe"]
    got = rows_by_id(plan)
    for mid in ("p/paid", "p/unknown", "p/unsafe"):
        assert got[mid]["probe_jobs_allocated"] == 0
        assert got[mid]["explore_eligible"] is False
    # Paid / unknown-cost models get no allocation at all (£0 wall);
    # private-unsafe may still exploit a caller-gated public workload...
    assert got["p/paid"]["total_jobs_allocated"] == 0
    assert got["p/unknown"]["total_jobs_allocated"] == 0
    assert "paid" in got["p/paid"]["excluded_reasons"]
    assert "not_proven_free" in got["p/unknown"]["excluded_reasons"]
    assert "not_private_safe" in got["p/unsafe"]["exploration_blocked_reasons"]
    # ...unless the caller requires private safety for everything.
    strict = plan_exploration(
        [model("p/unsafe", samples=50, private_safe=False)],
        total_jobs=10, require_private_safe=True,
    )
    assert strict["exploit_order"] == []
    assert strict["unallocated_jobs"] == 10


def test_string_flags_do_not_prove_free_or_private_safe():
    plan = plan_exploration(
        [model("p/x", samples=0, quality=None,
               proven_free="true", private_safe="yes")],
        total_jobs=10, exploration_cap_percent=100,
    )
    assert plan["exploration_jobs"] == 0
    assert plan["exploit_jobs"] == 0


def test_zero_samples_uses_prior_not_claimed_quality():
    plan = plan_exploration(
        [model("p/new", quality=1.0, samples=0)],
        total_jobs=10, confidence_samples=25,
    )
    row = plan["models"][0]
    assert row["quality_mean"] == 0.5
    assert row["reported_quality_mean"] == 1.0
    assert row["probe_jobs_needed"] == 25
    assert row["under_measured"] is True


def test_quota_zero_and_quota_caps_probe_and_exploit():
    plan = plan_exploration(
        [
            model("p/empty", quality=0.99, samples=0, quota=0),
            model("p/small", quality=0.9, samples=0, quota=4),
            model("p/big", quality=0.8, samples=100, quota=10),
        ],
        total_jobs=100, exploration_cap_percent=50, confidence_samples=30,
    )
    got = rows_by_id(plan)
    assert got["p/empty"]["probe_jobs_allocated"] == 0
    assert got["p/empty"]["total_jobs_allocated"] == 0
    assert "quota_exhausted" in got["p/empty"]["exploration_blocked_reasons"]
    assert got["p/small"]["probe_jobs_allocated"] == 4  # quota, not need/cap
    assert got["p/small"]["exploit_jobs_allocated"] == 0  # quota spent probing
    assert got["p/big"]["exploit_jobs_allocated"] == 10
    assert plan["unallocated_jobs"] == 100 - 14


def test_unknown_quota_allocates_nothing():
    row = model("p/x", samples=0, quality=None)
    del row["quota_remaining"]
    plan = plan_exploration([row], total_jobs=10, exploration_cap_percent=100)
    assert plan["exploration_jobs"] == 0
    assert plan["unallocated_jobs"] == 10
    assert "quota_unknown" in plan["models"][0]["exploration_blocked_reasons"]


def test_composes_quality_summary_routing_and_quota_shapes():
    # quality.py summary shape + separate routing order + quota dict shape.
    models = [
        {"model": "p/a", "quality": 0.9, "samples": 40,
         "proven_free": True, "private_safe": True},
        {"model": "p/b", "quality": 0.6, "samples": 1,
         "proven_free": True, "private_safe": True},
    ]
    plan = plan_exploration(
        models, total_jobs=20, exploration_cap_percent=25,
        confidence_samples=11, routing_order=["p/b", "p/a"],
        quotas={"p/a": {"remaining": 7}, "p/b": 9},
    )
    got = rows_by_id(plan)
    assert got["p/a"]["quota_remaining"] == 7
    assert got["p/b"]["probe_jobs_needed"] == 10
    assert got["p/b"]["probe_jobs_allocated"] == 5
    assert got["p/a"]["exploit_jobs_allocated"] == 7
    assert got["p/b"]["exploit_jobs_allocated"] == 4  # 9 quota - 5 probes


def test_sufficiently_measured_models_need_no_probes():
    plan = plan_exploration(
        [model("p/a", samples=30), model("p/b", samples=31)],
        total_jobs=10, exploration_cap_percent=100, confidence_samples=30,
    )
    assert plan["exploration_order"] == []
    assert plan["exploration_jobs"] == 0
    assert all(r["probe_jobs_needed"] == 0 for r in plan["models"])


@pytest.mark.parametrize("bad", [
    {"quality_mean": math.nan},
    {"quality_mean": math.inf},
    {"quality_mean": 1.5},
    {"quality_mean": -0.1},
    {"quality_mean": True},
    {"samples": -1},
    {"samples": math.nan},
    {"samples": 1.5},
    {"quota_remaining": -1},
    {"quota_remaining": math.inf},
    {"id": ""},
    {"id": "has space"},
])
def test_hostile_model_rows_rejected(bad):
    with pytest.raises(ExplorationError):
        plan_exploration([model("p/x", **bad)], total_jobs=10)


@pytest.mark.parametrize("kwargs", [
    {"total_jobs": -1},
    {"total_jobs": 1.5},
    {"total_jobs": True},
    {"total_jobs": 10, "exploration_cap_percent": -1},
    {"total_jobs": 10, "exploration_cap_percent": 101},
    {"total_jobs": 10, "exploration_cap_percent": math.nan},
    {"total_jobs": 10, "exploration_budget_jobs": -1},
    {"total_jobs": 10, "confidence_samples": 0},
    {"total_jobs": 10, "exploration_coefficient": -1},
    {"total_jobs": 10, "exploration_coefficient": math.inf},
])
def test_hostile_parameters_rejected(kwargs):
    with pytest.raises(ExplorationError):
        plan_exploration([model("p/x")], **kwargs)


def test_duplicate_ids_and_non_dict_rows_rejected():
    with pytest.raises(ExplorationError):
        plan_exploration([model("p/x"), model("p/x")], total_jobs=10)
    with pytest.raises(ExplorationError):
        plan_exploration(["p/x"], total_jobs=10)
    with pytest.raises(ExplorationError):
        plan_exploration("p/x", total_jobs=10)


def test_zero_total_jobs_and_empty_models():
    plan = plan_exploration([model("p/x", samples=0, quality=None)], total_jobs=0,
                            exploration_cap_percent=100)
    assert plan["exploration_jobs"] == 0
    assert plan["exploration_share_percent"] == 0.0
    assert plan_exploration([], total_jobs=5)["unallocated_jobs"] == 5


def test_output_is_plain_json_and_never_echoes_prompt_text():
    plan = plan_exploration(
        [model("p/x", samples=0, quality=None, prompt="secret text",
               response="more secret")],
        total_jobs=10,
    )
    text = json.dumps(plan)
    assert "secret" not in text
    assert plan == json.loads(text)


def test_deterministic_repeated_calls():
    models = [model("p/a", quality=0.7, samples=3),
              model("p/b", quality=0.8, samples=9),
              model("p/c", quality=0.9, samples=80)]
    assert plan_exploration(models, total_jobs=37) == \
        plan_exploration(models, total_jobs=37)


def test_cli_reads_json_file_shape_and_overrides(tmp_path, capsys):
    path = tmp_path / "in.json"
    path.write_text(json.dumps({
        "total_jobs": 100,
        "models": [model("p/new", samples=0, quality=None),
                   model("p/proven", quality=0.9, samples=90)],
    }))
    assert main(["--input", str(path), "--cap-percent", "5"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["exploration_jobs"] == 5
    assert plan["exploit_order"][0] == "p/proven"


def test_cli_rejects_nan_json_and_bad_input(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text('{"models": [{"id": "p/x", "quality_mean": NaN}]}')
    assert main(["--input", str(path)]) == 2
    assert "NaN" not in capsys.readouterr().out
    assert main(["--input", str(tmp_path / "missing.json")]) == 2


def test_module_cli_via_subprocess(tmp_path):
    path = tmp_path / "in.json"
    path.write_text(json.dumps([model("p/x", samples=0, quality=None)]))
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.exploration_routing_flow",
         "--input", str(path), "--total-jobs", "10", "--cap-percent", "20"],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["exploration_jobs"] == 2
