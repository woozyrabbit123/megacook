"""Offline model prefetch/warmup schedule (chocolate).

Composes local_models ids, resources VRAM/RAM shapes and routing/queue
demand shapes into a preload/evict plan.  No network, no downloads, no
spend: the module only plans.
"""
import copy
import io
import json

import pytest

from megacook.model_prefetch_flow import main, plan_prefetch


def payload(**over):
    base = {
        "resources": {"vram_mb": 24000, "ram_mb": 64000},
        "options": {"headroom_mb": 1000},
        "models": [
            {"id": "coder-8b", "size_mb": 5000, "loaded": False,
             "load_seconds": 20},
            {"id": "chat-3b", "size_mb": 2000, "loaded": True,
             "last_used_seconds_ago": 3600},
            {"id": "old-14b", "size_mb": 9000, "loaded": True,
             "last_used_seconds_ago": 86400},
            {"id": "pinned-7b", "size_mb": 4000, "loaded": True,
             "pinned": True},
        ],
        "demand": [
            {"model": "coder-8b", "expected_jobs": 10,
             "starts_in_seconds": 600, "task_class": "code"},
        ],
    }
    base.update(over)
    return base


def actions(plan, action):
    return [s["model"] for s in plan["steps"] if s["action"] == action]


# ------------------------------------------------------------------ basics

def test_preloads_demanded_model_within_headroom():
    plan = plan_prefetch(payload())
    assert actions(plan, "preload") == ["coder-8b"]
    assert actions(plan, "evict") == []  # everything already fits
    assert plan["capacity"]["pool"] == "vram"
    assert plan["capacity"]["budget_mb"] == 23000
    assert plan["capacity"]["used_after_mb"] == 2000 + 9000 + 4000 + 5000
    assert plan["capacity"]["free_after_mb"] == 3000
    assert "coder-8b" in plan["loaded_after"]
    step = plan["steps"][0]
    assert step["ready_at_seconds"] == 20
    assert step["deadline_seconds"] == 600
    assert step["on_time"] is True


def test_evicts_oldest_undemanded_first_never_pinned_or_in_use():
    p = payload()
    p["resources"]["vram_mb"] = 16000  # budget 15000, loaded already 15000
    p["models"][1]["in_use"] = True  # chat-3b protected too
    plan = plan_prefetch(p)
    # Need 5000: only old-14b (9000, oldest, undemanded) may go.
    assert actions(plan, "evict") == ["old-14b"]
    assert actions(plan, "preload") == ["coder-8b"]
    assert plan["steps"][0]["action"] == "evict"  # evictions before loads
    assert set(plan["loaded_after"]) == {"chat-3b", "pinned-7b", "coder-8b"}
    assert plan["capacity"]["used_after_mb"] <= plan["capacity"]["budget_mb"]


def test_no_eviction_when_preload_cannot_fit_even_after_evicting():
    p = payload()
    p["resources"]["vram_mb"] = 11000  # budget 10000
    p["models"][0]["size_mb"] = 9500
    for m in p["models"][1:]:
        m["pinned"] = True  # nothing evictable; 15000 already over budget
    plan = plan_prefetch(p)
    assert actions(plan, "preload") == []
    assert actions(plan, "evict") == []  # no pointless evictions
    assert plan["deferred"][0]["model"] == "coder-8b"
    assert plan["deferred"][0]["reason"] == "insufficient_capacity"
    assert any(f["code"] == "already_over_budget" for f in plan["flags"])


def test_already_loaded_demanded_model_is_kept_not_reloaded():
    p = payload(demand=[{"model": "chat-3b", "expected_jobs": 5,
                         "starts_in_seconds": 60}])
    plan = plan_prefetch(p)
    assert plan["steps"] == []
    assert plan["kept"] == ["chat-3b"]
    assert plan["saving"]["gross_seconds"] == 0


def test_unknown_size_excluded_and_flagged_never_evicted():
    p = payload()
    p["models"].append({"id": "mystery", "loaded": True})
    p["models"].append({"id": "mystery-2"})
    p["demand"].append({"model": "mystery-2", "expected_jobs": 3,
                        "starts_in_seconds": 60})
    plan = plan_prefetch(p)
    codes = {(f["model"], f["code"]) for f in plan["flags"]}
    assert ("mystery", "unknown_size") in codes
    assert ("mystery-2", "unknown_size") in codes
    assert "mystery" not in actions(plan, "evict")
    assert "mystery-2" not in actions(plan, "preload")
    assert any(d["model"] == "mystery-2" and d["reason"] == "unknown_size"
               for d in plan["deferred"])


def test_cloud_model_refused_and_flagged():
    p = payload()
    p["models"].append({"id": "big:cloud", "size_mb": 1000})
    p["demand"].append({"model": "big:cloud", "expected_jobs": 9,
                        "starts_in_seconds": 10})
    plan = plan_prefetch(p)
    assert "big:cloud" not in actions(plan, "preload")
    assert any(f["code"] == "cloud_model_refused" for f in plan["flags"])


def test_demand_for_unknown_model_flagged_not_fatal():
    p = payload(demand=[{"model": "nope-1b", "expected_jobs": 2}])
    plan = plan_prefetch(p)
    assert plan["steps"] == []
    assert any(f["code"] == "unknown_model" for f in plan["flags"])


def test_selection_prefers_value_density_and_orders_by_deadline():
    p = {
        "resources": {"vram_mb": 11000},
        "options": {"headroom_mb": 1000},  # budget 10000
        "models": [
            {"id": "huge", "size_mb": 9000, "load_seconds": 90},
            {"id": "small-a", "size_mb": 4000, "load_seconds": 40},
            {"id": "small-b", "size_mb": 4000, "load_seconds": 10},
        ],
        "demand": [
            {"model": "huge", "expected_jobs": 10, "starts_in_seconds": 100},
            {"model": "small-a", "expected_jobs": 9, "starts_in_seconds": 500},
            {"model": "small-b", "expected_jobs": 9, "starts_in_seconds": 200},
        ],
    }
    plan = plan_prefetch(p)
    # Two small (18 jobs) beat one huge (10); loads ordered by deadline.
    assert actions(plan, "preload") == ["small-b", "small-a"]
    assert [d["model"] for d in plan["deferred"]] == ["huge"]
    steps = plan["steps"]
    assert steps[0]["ready_at_seconds"] == 10
    assert steps[1]["start_offset_seconds"] == 10
    assert steps[1]["ready_at_seconds"] == 50


def test_late_preload_is_flagged_on_time_false():
    p = payload(demand=[{"model": "coder-8b", "expected_jobs": 1,
                         "starts_in_seconds": 5}])  # load takes 20s
    plan = plan_prefetch(p)
    assert plan["steps"][0]["on_time"] is False
    assert plan["steps"][0]["lateness_seconds"] == 15


def test_saving_estimate_counts_one_cold_load_per_model():
    plan = plan_prefetch(payload())
    assert plan["saving"]["gross_seconds"] == 20  # not 20 x 10 jobs
    assert plan["saving"]["warmup_seconds"] == 20
    assert any("one cold load" in a for a in plan["assumptions"])


def test_load_seconds_estimated_from_bandwidth_when_absent():
    p = payload()
    del p["models"][0]["load_seconds"]
    p["options"]["load_bandwidth_mb_s"] = 250
    p["options"]["load_overhead_seconds"] = 2
    plan = plan_prefetch(p)
    assert plan["steps"][0]["load_seconds"] == 5000 / 250 + 2
    assert plan["steps"][0]["load_seconds_estimated"] is True


def test_resources_detect_shape_and_ram_only_pool():
    p = payload(resources={"gpu": {"vram_mb": None},
                           "memory": {"available_mb": 20000,
                                      "effective_total_mb": 32000}})
    plan = plan_prefetch(p)
    assert plan["capacity"]["pool"] == "ram"
    assert plan["capacity"]["capacity_mb"] == 20000  # available, not total
    assert actions(plan, "preload") == ["coder-8b"]


def test_no_capacity_known_fails_closed_no_preload():
    p = payload(resources={"vram_mb": None, "ram_mb": None})
    plan = plan_prefetch(p)
    assert plan["capacity"]["pool"] is None
    assert actions(plan, "preload") == []
    assert any(f["code"] == "capacity_unknown" for f in plan["flags"])


def test_queue_shape_counts_pending_and_leased_only():
    p = payload(demand=[], queue={"jobs": [
        {"model": "coder-8b", "state": "pending"},
        {"model": "coder-8b", "state": "leased"},
        {"model": "coder-8b", "state": "done"},
        {"model": None, "state": "pending"},
    ]})
    plan = plan_prefetch(p)
    assert actions(plan, "preload") == ["coder-8b"]
    assert plan["steps"][0]["expected_jobs"] == 2
    assert any(f["code"] == "unmodelled_queue_jobs" for f in plan["flags"])


def test_duplicate_demand_aggregates_earliest_deadline():
    p = payload(demand=[
        {"model": "coder-8b", "expected_jobs": 2, "starts_in_seconds": 900},
        {"model": "coder-8b", "jobs": 3, "starts_in_seconds": 300},
    ])
    plan = plan_prefetch(p)
    assert plan["steps"][0]["expected_jobs"] == 5
    assert plan["steps"][0]["deadline_seconds"] == 300


def test_headroom_fraction_and_ram_secondary_constraint():
    p = payload(options={"headroom_fraction": 0.25})
    plan = plan_prefetch(p)
    assert plan["capacity"]["headroom_mb"] == 6000
    # RAM too small for the preload's RAM footprint: deferred, no evict.
    p2 = payload()
    p2["resources"]["ram_mb"] = 16000
    p2["models"][0]["ram_mb"] = 20000
    plan2 = plan_prefetch(p2)
    assert actions(plan2, "preload") == []
    assert plan2["deferred"][0]["reason"] == "insufficient_ram"


def test_vram_pool_without_ram_figure_flags_unchecked_ram():
    plan = plan_prefetch(payload(resources={"vram_mb": 24000}))
    assert actions(plan, "preload") == ["coder-8b"]
    assert any(f["code"] == "ram_capacity_unknown" for f in plan["flags"])


def test_min_expected_jobs_threshold():
    p = payload(options={"headroom_mb": 1000, "min_expected_jobs": 20})
    plan = plan_prefetch(p)
    assert plan["steps"] == []
    assert plan["deferred"][0]["reason"] == "below_min_expected_jobs"


def test_deterministic_regardless_of_input_order():
    p = payload()
    q = copy.deepcopy(p)
    q["models"].reverse()
    assert plan_prefetch(p) == plan_prefetch(q)


# ------------------------------------------------------------- validation

@pytest.mark.parametrize("mutate", [
    lambda p: p.update(extra=1),
    lambda p: p["models"][0].update(extra=1),
    lambda p: p["demand"][0].update(extra=1),
    lambda p: p["options"].update(extra=1),
    lambda p: p["resources"].update(extra=1),
    lambda p: p["models"][0].update(size_mb=True),
    lambda p: p["models"][0].update(size_mb=float("nan")),
    lambda p: p["models"][0].update(size_mb=float("inf")),
    lambda p: p["models"][0].update(size_mb=-1),
    lambda p: p["models"][0].update(size_mb=0),
    lambda p: p["models"][0].update(size_mb=10 ** 12),
    lambda p: p["models"][0].update(loaded="yes"),
    lambda p: p["models"][0].update(id="has space"),
    lambda p: p["models"].append(dict(p["models"][0])),
    lambda p: p["demand"][0].update(expected_jobs=True),
    lambda p: p["demand"][0].update(expected_jobs=-1),
    lambda p: p["demand"][0].update(task_class="nonsense"),
    lambda p: p["demand"][0].update(priority=0),
    lambda p: p["resources"].update(vram_mb="24000"),
    lambda p: p["options"].update(headroom_fraction=1.5),
    lambda p: p.update(models={}),
    lambda p: p.update(demand=[{"model": "coder-8b"}]),
    lambda p: p["demand"][0].update(jobs=3),  # both spellings: ambiguous
    lambda p: p.update(queue={"jobs": [{"model": "x", "state": "weird"}]}),
])
def test_malformed_fails_closed(mutate):
    p = payload()
    mutate(p)
    with pytest.raises(ValueError):
        plan_prefetch(p)


def test_caps_enforced():
    p = payload(models=[{"id": f"m{i}", "size_mb": 1} for i in range(300)],
                demand=[])
    with pytest.raises(ValueError):
        plan_prefetch(p)
    p = payload(demand=[{"model": "coder-8b", "expected_jobs": 1}] * 2000)
    with pytest.raises(ValueError):
        plan_prefetch(p)


def test_non_dict_payload_rejected():
    for bad in (None, [], "x", 3, True):
        with pytest.raises(ValueError):
            plan_prefetch(bad)


# --------------------------------------------------------------------- CLI

def run_cli(monkeypatch, capsys, text, argv=("--json",)):
    monkeypatch.setattr("sys.stdin", io.StringIO(text))
    rc = main(list(argv))
    out, err = capsys.readouterr()
    return rc, out, err


def test_cli_json_stdin(monkeypatch, capsys):
    rc, out, _ = run_cli(monkeypatch, capsys, json.dumps(payload()))
    assert rc == 0
    assert json.loads(out)["steps"][0]["model"] == "coder-8b"


def test_cli_human_summary(monkeypatch, capsys):
    rc, out, _ = run_cli(monkeypatch, capsys, json.dumps(payload()), argv=())
    assert rc == 0
    assert "preload coder-8b" in out


@pytest.mark.parametrize("text", [
    "", "not json", '{"a": NaN}', '{"a": 1, "a": 2}', "[1,2]",
    json.dumps(payload(models=[{"id": "x", "size_mb": -1}])),
])
def test_cli_malformed_exit_2(monkeypatch, capsys, text):
    rc, out, err = run_cli(monkeypatch, capsys, text)
    assert rc == 2
    assert out == ""
    assert err.strip()


def test_cli_oversized_stdin_exit_2(monkeypatch, capsys):
    rc, _, err = run_cli(monkeypatch, capsys, " " * (1024 * 1024 + 1))
    assert rc == 2
    assert "too large" in err
