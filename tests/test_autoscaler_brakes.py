"""Autoscaler worker ceiling above 8 and the optional back-off brakes.

Zenith Bot ruling (2026-12-30 04:49Z): min 8 / max 16 workers, scaling down on
sustained 429s, RAM over 85% or 1-min load over 10. The v0.2.0 cap of 8 lived
in two hardcoded places (config validation and the command adapter), so both
are driven by the configured ceiling here.
"""
import copy

import pytest

from megacook.autoscaler import Autoscaler, make_adapter, read_loadavg
from megacook.config import ConfigError, validate


class FakeAdapter:
    def __init__(self, depth=0, current=1):
        self.depth = depth
        self.current = current
        self.changes = []

    def queue_depth(self):
        return self.depth

    def current_workers(self):
        return self.current

    def set_workers(self, n):
        self.changes.append(n)
        self.current = n


def memory(available=50000, total=64000, swap_free=1000):
    return {"available_mb": available, "total_mb": total, "swap_total_mb": 1000,
            "swap_free_mb": swap_free}


def scaler(cfg, store, env, adapter, mem=None, load=0.5):
    return Autoscaler(cfg, store, adapter, lambda: mem or memory(), env,
                      loadavg=lambda: load)


def test_max_workers_16_validates_and_reaches_the_adapter(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c["autoscaler"]["max_workers"] = 16
    c["autoscaler"]["min_workers"] = 8
    validate(c)

    count = tmp_path / "count"
    count.write_text("8")
    ad = c["autoscaler"]["adapter"]
    ad["queue_depth"].update(command=["printf", "16"])
    ad["current_workers"]["command"] = ["cat", str(count)]
    ad["set_workers"]["command"] = f'printf "%s" "$MEGACOOK_WORKERS" > "{count}"'
    a = make_adapter(c)
    a.set_workers(16)
    assert count.read_text() == "16"
    with pytest.raises(ValueError):
        a.set_workers(17)


def test_max_workers_ceiling_is_bounded(cfg):
    c = copy.deepcopy(cfg)
    c["autoscaler"]["max_workers"] = 33
    with pytest.raises(ConfigError):
        validate(c)
    c["autoscaler"]["max_workers"] = 8
    c["autoscaler"]["min_workers"] = 9
    with pytest.raises(ConfigError):
        validate(c)


def test_adapter_default_ceiling_is_still_8(cfg, tmp_path):
    count = tmp_path / "count"
    count.write_text("2")
    ad = cfg["autoscaler"]["adapter"]
    ad["queue_depth"].update(command=["printf", "2"])
    ad["current_workers"]["command"] = ["cat", str(count)]
    ad["set_workers"]["command"] = f'printf "%s" "$MEGACOOK_WORKERS" > "{count}"'
    a = make_adapter(cfg)
    a.set_workers(8)
    with pytest.raises(ValueError):
        a.set_workers(9)


def brake_cfg(cfg, **keys):
    c = copy.deepcopy(cfg)
    c["autoscaler"]["dry_run"] = False
    c["autoscaler"]["max_workers"] = 16
    c["autoscaler"]["min_workers"] = 8
    c["autoscaler"]["scale_down_cycles"] = 3
    c["autoscaler"].update(keys)
    return c


def test_no_brake_keys_keeps_old_behaviour(cfg, store, env):
    c = brake_cfg(cfg)
    a1 = FakeAdapter(depth=30, current=12)
    d1 = scaler(c, store, env, a1).tick()
    assert d1["brakes"] == []
    assert d1["ram_used_fraction"] is not None

    c2 = brake_cfg(cfg, ram_brake_fraction=0.85, max_load=10.0, rate_limit_brake=5)
    a2 = FakeAdapter(depth=30, current=12)
    d2 = scaler(c2, store, env, a2).tick()
    assert d2["brakes"] == []
    assert d2["target_workers"] == d1["target_workers"]


def test_ram_brake_halves_pool_immediately(cfg, store, env):
    c = brake_cfg(cfg, ram_brake_fraction=0.85)
    # 9000 available of 64000 total = 85.9% used.
    a = FakeAdapter(depth=30, current=12)
    d = scaler(c, store, env, a, mem=memory(available=9000)).tick()
    assert d["brakes"] == ["ram"]
    assert d["ram_used_fraction"] > 0.85
    assert d["target_workers"] == 6 and d["apply"] and d["applied"]
    assert a.changes == [6]
    assert "brake" in d["reason"]

    # Just under the line: no brake.
    a2 = FakeAdapter(depth=30, current=12)
    d2 = scaler(c, store, env, a2, mem=memory(available=11000)).tick()
    assert d2["brakes"] == []


def test_load_brake(cfg, store, env):
    c = brake_cfg(cfg, max_load=10.0)
    a = FakeAdapter(depth=30, current=12)
    d = scaler(c, store, env, a, load=12.0).tick()
    assert d["brakes"] == ["load"] and d["load1"] == 12.0
    assert d["target_workers"] == 6 and a.changes == [6]

    a2 = FakeAdapter(depth=30, current=12)
    assert scaler(c, store, env, a2, load=9.5).tick()["brakes"] == []
    # An unreadable loadavg never brakes.
    assert scaler(c, store, env, a, load=None).tick()["brakes"] == []


def test_rate_limit_brake_uses_window(cfg, store, env, clock):
    c = brake_cfg(cfg, rate_limit_brake=3, rate_limit_window_seconds=600)
    for _ in range(3):
        store.record_rate_limit("openrouter", "m:free")
    assert store.recent_rate_limits(600) == 3
    assert store.recent_rate_limits(1) == 3

    a = FakeAdapter(depth=30, current=12)
    d = scaler(c, store, env, a).tick()
    assert d["brakes"] == ["rate_limits"] and d["recent_rate_limits"] == 3
    assert d["target_workers"] == 6 and a.changes == [6]

    clock.advance(601)
    a2 = FakeAdapter(depth=30, current=12)
    d2 = scaler(c, store, env, a2).tick()
    assert d2["recent_rate_limits"] == 0 and d2["brakes"] == []


def test_brake_never_drops_below_one_worker(cfg, store, env):
    c = brake_cfg(cfg, ram_brake_fraction=0.85)
    a = FakeAdapter(depth=0, current=1)
    d = scaler(c, store, env, a, mem=memory(available=8000)).tick()
    assert d["brakes"] == ["ram"]
    assert d["target_workers"] == 1 and a.changes == []


def test_read_loadavg_reads_first_field(tmp_path):
    p = tmp_path / "loadavg"
    p.write_text("7.25 5.10 4.00 2/900 12345\n")
    assert read_loadavg(str(p)) == 7.25
    assert read_loadavg(str(tmp_path / "missing")) is None
