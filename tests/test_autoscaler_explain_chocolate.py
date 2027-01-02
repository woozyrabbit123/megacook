"""Offline autoscaler decision explain: pure what-if, no adapter/store/network."""
import json
import subprocess
import sys

import pytest

from megacook import autoscaler as mod
from megacook.autoscaler import Autoscaler, explain_decision, main


def section(**over):
    a = {
        "dry_run": True, "min_workers": 1, "max_workers": 8,
        "tasks_per_worker": 2, "reserve_mb": 2048, "worker_mb": 512,
        "swap_pressure_fraction": 0.90, "swap_extra_reserve_mb": 1024,
        "requests_per_task": 10, "quota_safety_fraction": 0.80,
        "scale_up_cycles": 2, "scale_down_cycles": 3,
        "adapter": {"type": "command"},
    }
    a.update(over)
    return a


# Plenty of RAM/quota so only demand binds unless a test says otherwise.
ROOMY = dict(available_mb=50000, total_mb=64000, remaining_daily_requests=100000)


def test_demand_bound_scale_up_waits_for_hysteresis():
    out = explain_decision(section(), queue_depth=9, current_workers=1, **ROOMY)
    assert out["demand_workers"] == 5 and out["desired_workers"] == 5
    assert out["target_workers"] == 5 and out["binding_constraints"] == ["demand"]
    assert out["action"] == "wait_hysteresis" and out["apply"] is False
    assert out["reason"] == "waiting for hysteresis (1/2)"
    assert out["would_set_workers"] is False
    json.dumps(out, allow_nan=False)


def test_pending_count_satisfies_hysteresis_but_dry_run_blocks_apply():
    out = explain_decision(section(), queue_depth=9, current_workers=1,
                           pending_count=1, **ROOMY)
    assert out["action"] == "apply_now" and out["apply"] is True
    assert out["reason"] == "hysteresis satisfied"
    assert out["dry_run"] is True and out["would_set_workers"] is False
    live = explain_decision(section(dry_run=False), queue_depth=9,
                            current_workers=1, pending_count=1, **ROOMY)
    assert live["would_set_workers"] is True


def test_ram_cap_binds_and_swap_pressure_raises_reserve():
    out = explain_decision(section(), queue_depth=100, current_workers=2,
                           available_mb=2048 + 512, total_mb=64000,
                           remaining_daily_requests=100000)
    assert out["ram_cap"] == 3 and out["target_workers"] == 3
    assert out["binding_constraints"] == ["ram_cap"]
    swapped = explain_decision(
        section(), queue_depth=100, current_workers=2,
        available_mb=2048 + 1024 + 512, total_mb=64000,
        swap_total_mb=1000, swap_free_mb=50, remaining_daily_requests=100000)
    assert swapped["swap_pressure"] is True and swapped["reserve_mb"] == 3072
    assert swapped["ram_cap"] == 3


def test_quota_cap_binds_and_one_worker_progress_rule():
    out = explain_decision(section(), queue_depth=100, current_workers=1,
                           available_mb=50000, total_mb=64000,
                           remaining_daily_requests=100)  # 100*.8/10 = 8 tasks
    assert out["quota_cap"] == 8
    tight = explain_decision(section(), queue_depth=100, current_workers=1,
                             available_mb=50000, total_mb=64000,
                             remaining_daily_requests=25)  # floor(2.0)=2
    assert tight["quota_cap"] == 2 and tight["target_workers"] == 2
    assert tight["binding_constraints"] == ["quota_cap"]
    # floor(10*.8/10)=0 but a full task is affordable: one worker may run.
    progress = explain_decision(section(), queue_depth=100, current_workers=0,
                                available_mb=50000, total_mb=64000,
                                remaining_daily_requests=10)
    assert progress["quota_cap"] == 1 and progress["target_workers"] == 1
    broke = explain_decision(section(), queue_depth=100, current_workers=1,
                             available_mb=50000, total_mb=64000,
                             remaining_daily_requests=9)
    assert broke["quota_cap"] == 0 and broke["target_workers"] == 0
    assert broke["action"] == "apply_now"  # safety reduction is immediate


def test_brakes_halve_immediately_and_invalid_load_fails_closed():
    a = section(max_load=10.0, ram_brake_fraction=0.85, rate_limit_brake=5)
    out = explain_decision(a, queue_depth=100, current_workers=6,
                           available_mb=5000, total_mb=64000,
                           remaining_daily_requests=100000,
                           load1=float("nan"), recent_rate_limits=9)
    assert out["brakes"] == ["ram", "load", "rate_limits"]
    assert out["load1"] is None  # strict-JSON safe, like tick()
    assert out["target_workers"] == 3  # halved from 6, below the caps
    assert out["action"] == "apply_now"
    assert out["reason"] == "immediate brake: ram,load,rate_limits"
    assert any("brake" in line for line in out["explanation"])


def test_unconfigured_or_unevaluated_brakes_are_named_not_hidden():
    a = section(max_load=10.0, rate_limit_brake=5)
    out = explain_decision(a, queue_depth=0, current_workers=1, **ROOMY)
    assert out["brakes"] == []
    assert out["brakes_not_evaluated"] == ["load", "rate_limits"]
    # Values for unconfigured brakes are ignored, mirroring tick().
    plain = explain_decision(section(), queue_depth=0, current_workers=1,
                             load1=999.0, recent_rate_limits=999, **ROOMY)
    assert plain["brakes"] == [] and plain["load1"] is None
    assert plain["recent_rate_limits"] is None


def test_restart_ramp_and_min_max_binding():
    ramp = explain_decision(section(min_workers=2), queue_depth=100,
                            current_workers=6, restart_ramp=True, **ROOMY)
    assert ramp["target_workers"] == 2 and ramp["action"] == "apply_now"
    assert ramp["reason"] == "restart ramp: start low"
    floor = explain_decision(section(min_workers=2), queue_depth=0,
                             current_workers=2, **ROOMY)
    assert floor["target_workers"] == 2
    assert floor["binding_constraints"] == ["min_workers"]
    assert floor["action"] == "hold" and floor["reason"] == "unchanged"
    ceil = explain_decision(section(), queue_depth=1000, current_workers=8, **ROOMY)
    assert ceil["desired_workers"] == 8
    assert ceil["binding_constraints"] == ["max_workers"]


def test_full_config_dict_accepted_and_unknown_keys_never_echoed():
    cfg = {"autoscaler": section(api_key="LEAKME"), "providers": {"x": "LEAK2"}}
    out = explain_decision(cfg, queue_depth=2, current_workers=1, **ROOMY)
    assert out["target_workers"] == 1
    assert "LEAKME" not in json.dumps(out) and "LEAK2" not in json.dumps(out)


@pytest.mark.parametrize("kwargs", [
    dict(queue_depth=True), dict(queue_depth=-1), dict(current_workers=1.5),
    dict(available_mb=float("nan")), dict(available_mb=-1),
    dict(remaining_daily_requests=-5), dict(pacing_factor=1.5),
    dict(pacing_factor=float("inf")), dict(pending_count=-1),
    dict(recent_rate_limits=-1), dict(total_mb="lots"),
])
def test_invalid_inputs_fail_closed(kwargs):
    base = dict(queue_depth=1, current_workers=1, **ROOMY)
    base.update(kwargs)
    with pytest.raises(ValueError):
        explain_decision(section(), **base)


@pytest.mark.parametrize("over", [
    dict(min_workers=9), dict(max_workers=0), dict(tasks_per_worker=0),
    dict(worker_mb=0), dict(quota_safety_fraction=1.5),
    dict(swap_pressure_fraction=-0.1), dict(scale_up_cycles=0),
    dict(reserve_mb=float("nan")), dict(max_load=-1),
])
def test_invalid_config_section_fails_closed(over):
    with pytest.raises(ValueError):
        explain_decision(section(**over), queue_depth=1, current_workers=1, **ROOMY)


class FakeAdapter:
    def __init__(self, depth, current):
        self.depth, self.current, self.changes = depth, current, []

    def queue_depth(self):
        return self.depth

    def current_workers(self):
        return self.current

    def set_workers(self, n):
        self.changes.append(n)


class FakeStore:
    def clock(self):
        return 0.0

    def set_state(self, *args):
        pass

    def recent_rate_limits(self, window):
        return 9


@pytest.mark.parametrize("over,depth,current,mem,remaining,load", [
    ({}, 9, 1, dict(available_mb=50000, total_mb=64000), 100000, None),
    ({}, 100, 2, dict(available_mb=2560, total_mb=64000), 100000, None),
    ({}, 100, 1, dict(available_mb=50000, total_mb=64000), 25, None),
    ({"max_load": 10.0, "rate_limit_brake": 5}, 100, 6,
     dict(available_mb=50000, total_mb=64000), 100000, 99.0),
    ({"min_workers": 2}, 0, 5, dict(available_mb=50000, total_mb=64000), 100000, None),
])
def test_explain_matches_real_tick(monkeypatch, over, depth, current, mem,
                                   remaining, load):
    a = section(**over)
    monkeypatch.setattr(mod, "remaining_capacity",
                        lambda cfg, store, env=None: [
                            {"remaining": remaining, "pacing_factor": 1.0}])
    scaler = Autoscaler({"autoscaler": a}, FakeStore(),
                        adapter=FakeAdapter(depth, current),
                        memory=lambda: {"swap_total_mb": 0.0, "swap_free_mb": 0.0,
                                        **mem},
                        loadavg=lambda: load)
    decision = scaler.tick()
    out = explain_decision(a, queue_depth=depth, current_workers=current,
                           remaining_daily_requests=remaining, load1=load,
                           recent_rate_limits=9 if "rate_limit_brake" in over else None,
                           **mem)
    for key in ("target_workers", "ram_cap", "quota_cap", "brakes", "apply",
                "reason", "swap_pressure", "reserve_mb"):
        assert out[key] == decision[key], key


def test_cli_json_is_offline_and_never_builds_adapter(monkeypatch, capsys):
    import megacook.config as config_mod
    monkeypatch.setattr(config_mod, "load",
                        lambda path=None: {"autoscaler": section()})
    monkeypatch.setattr(mod, "make_adapter",
                        lambda cfg: (_ for _ in ()).throw(AssertionError("adapter")))
    rc = main(["explain", "--queue-depth", "9", "--current-workers", "1",
               "--available-mb", "50000", "--total-mb", "64000",
               "--remaining-daily-requests", "100000", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["target_workers"] == 5 and out["binding_constraints"] == ["demand"]


def test_cli_human_output_and_bad_input_exit_2(monkeypatch, capsys):
    import megacook.config as config_mod
    monkeypatch.setattr(config_mod, "load",
                        lambda path=None: {"autoscaler": section()})
    rc = main(["explain", "--queue-depth", "0", "--current-workers", "1",
               "--available-mb", "50000", "--remaining-daily-requests", "100000"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "target_workers=1" in text and "hold" in text
    rc = main(["explain", "--queue-depth", "-1", "--current-workers", "1",
               "--available-mb", "50000"])
    assert rc == 2
    assert "autoscaler explain:" in capsys.readouterr().err


def test_module_help_runs():
    proc = subprocess.run([sys.executable, "-m", "megacook.autoscaler",
                           "explain", "--help"], capture_output=True, text=True,
                          timeout=30)
    assert proc.returncode == 0 and "--queue-depth" in proc.stdout


def test_huge_readings_do_not_overflow():
    with pytest.raises(ValueError):
        explain_decision(section(worker_mb=1e-9), queue_depth=1,
                         current_workers=1, available_mb=1e308,
                         remaining_daily_requests=1)
    out = explain_decision(section(), queue_depth=10 ** 9, current_workers=0,
                           available_mb=10 ** 9, total_mb=10 ** 9,
                           remaining_daily_requests=10 ** 12)
    json.dumps(out, allow_nan=False)


def test_co_binding_cap_and_ramp_over_brake_are_named():
    # demand 3 and ram_cap 3 bind together: both must be named.
    out = explain_decision(section(), queue_depth=6, current_workers=1,
                           available_mb=2048 + 2 * 512, total_mb=64000,
                           remaining_daily_requests=100000)
    assert out["target_workers"] == 3
    assert out["binding_constraints"] == ["demand", "ram_cap"]
    # Brakes halve 8->4, then restart ramp cuts to min 2: ramp is final binder.
    ramp = explain_decision(section(min_workers=2, max_load=1.0),
                            queue_depth=100, current_workers=8, load1=99.0,
                            restart_ramp=True, **ROOMY)
    assert ramp["target_workers"] == 2 and ramp["brakes"] == ["load"]
    assert ramp["binding_constraints"] == ["restart_ramp"]


def test_cli_error_is_bounded_and_control_free(monkeypatch, capsys):
    import megacook.config as config_mod

    def boom(path=None):
        raise ValueError("bad\x1b[31m" + "x" * 5000)
    monkeypatch.setattr(config_mod, "load", boom)
    rc = main(["explain", "--queue-depth", "1", "--current-workers", "1",
               "--available-mb", "1024"])
    err = capsys.readouterr().err
    assert rc == 2 and "\x1b" not in err and len(err) < 400
