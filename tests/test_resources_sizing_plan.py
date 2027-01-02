"""Sizing-plan report: why max_workers is what it is, and what +1 needs."""
import pytest

from megacook import resources


def facts(logical=8, ram=16384, ready=("groq",)):
    return {
        "flavor": "linux", "arch": "x86_64", "init": "systemd", "container": False,
        "cpu": {"logical": logical, "physical": None, "model": None},
        "memory": {"total_mb": ram, "available_mb": ram // 2,
                   "cgroup_limit_mb": None, "effective_total_mb": ram},
        "gpu": {"vendor": None, "name": None, "count": 0,
                "vram_mb": None, "vram_source": None},
        "keys": {"present": [], "ready_providers": list(ready),
                 "waiting_providers": []},
    }


def test_ram_bound_machine_reports_binding_headroom_and_next_worker_cost():
    # 32 threads -> cpu cap 16; 4096 MB, reserve 512, worker 512 -> ram cap 7.
    r = resources.sizing_plan_report(facts(logical=32, ram=4096))
    assert r["max_workers"] == 7
    assert r["binding_constraint"] == "ram"
    assert r["caps"] == {"cpu": 16, "ram": 7, "worker_limit": resources.MAX_WORKERS_LIMIT}
    assert r["committed_mb"] == 512 + 7 * 512
    assert r["headroom_mb"] == 0
    assert r["cpu_threads_unused"] == 32 - 14
    assert r["next_worker"] == {"target_workers": 8, "blocked_by": ["ram"],
                                 "additional_ram_mb": 512, "additional_logical_cpus": 0}
    assert "ram" in r["summary"] and "7" in r["summary"]


def test_cpu_bound_machine_reports_cpu_binding_and_cpu_cost():
    r = resources.sizing_plan_report(facts(logical=4, ram=65536))
    assert r["max_workers"] == 2
    assert r["binding_constraint"] == "cpu"
    assert r["next_worker"]["blocked_by"] == ["cpu"]
    assert r["next_worker"]["additional_logical_cpus"] == 2
    assert r["next_worker"]["additional_ram_mb"] == 0
    assert r["headroom_mb"] > 0


def test_tied_caps_and_worker_limit_are_named():
    tied = resources.sizing_plan_report(facts(logical=14, ram=4096))  # caps 7 and 7
    assert tied["binding_constraint"] == "cpu+ram"
    assert tied["next_worker"]["blocked_by"] == ["cpu", "ram"]
    big = resources.sizing_plan_report(facts(logical=256, ram=1 << 20))
    assert big["max_workers"] == resources.MAX_WORKERS_LIMIT
    assert big["binding_constraint"] == "worker_limit"
    assert big["next_worker"]["blocked_by"] == ["worker_limit"]


def test_below_reserve_floor_shows_negative_headroom_not_a_fake_fit():
    r = resources.sizing_plan_report(facts(logical=8, ram=512))
    assert r["max_workers"] == 1  # plan() floor
    assert r["binding_constraint"] == "ram"
    assert r["headroom_mb"] < 0
    assert r["ram_committed_pct"] > 100
    assert r["next_worker"]["additional_ram_mb"] > 0


def test_zero_ram_does_not_divide_by_zero():
    r = resources.sizing_plan_report(facts(logical=8, ram=0))
    assert r["ram_committed_pct"] is None
    assert r["binding_constraint"] == "ram"


def test_supplied_plan_must_match_facts():
    f = facts()
    assert resources.sizing_plan_report(f, resources.plan(f))["max_workers"] == 4
    lying = dict(resources.plan(f), max_workers=99)
    with pytest.raises(ValueError):
        resources.sizing_plan_report(f, lying)


@pytest.mark.parametrize("bad", [True, "8", 8.5, -1, float("inf"), float("nan")])
def test_untrustworthy_figures_fail_closed(bad):
    f = facts()
    f["cpu"]["logical"] = bad
    with pytest.raises(ValueError):
        resources.sizing_plan_report(f)


def test_next_worker_ram_crossing_worker_size_threshold_is_honest():
    # ram=4000 sizes workers at 256 MB; adding the naive 96 MB crosses into
    # 512 MB workers and the ram cap collapses, so the quoted extra RAM
    # must actually buy the next worker when fed back through plan().
    r = resources.sizing_plan_report(facts(logical=64, ram=4000))
    extra = r["next_worker"]["additional_ram_mb"]
    assert extra > 96
    assert resources.plan(facts(logical=64, ram=4000 + extra))["caps"]["ram"] >= 14
    assert resources.plan(facts(logical=64, ram=4000 + extra - 1))["caps"]["ram"] < 14


def test_format_is_human_readable_and_secret_free():
    text = resources.format_sizing_plan(resources.sizing_plan_report(facts()))
    assert "max_workers=4" in text
    assert "binding:" in text
    assert "next worker" in text
    assert text.endswith("\n")
