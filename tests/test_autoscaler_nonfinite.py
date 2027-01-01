"""Autoscaler must fail closed on non-finite memory/load inputs (#253).

Memory figures that are bool / non-numeric / non-finite / negative /
overflowing are invalid input: ValueError, no scaling that cycle (the
existing invalid adapter-count path). A non-finite load average engages
the load brake instead of silently disabling it.
"""
import copy
import math

import pytest

from megacook.autoscaler import Autoscaler, _parse_size_mb, read_loadavg, read_memory

BAD = [math.nan, math.inf, -math.inf, True, -1, -0.5, 10 ** 400, "lots", None]
KEYS = ["available_mb", "total_mb", "swap_total_mb", "swap_free_mb"]


class FakeAdapter:
    def __init__(self, depth=30, current=12):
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


def memory(**over):
    mem = {"available_mb": 50000, "total_mb": 64000,
           "swap_total_mb": 1000, "swap_free_mb": 1000}
    mem.update(over)
    return mem


def scaler(cfg, store, env, adapter, mem=None, load=0.5, **keys):
    c = copy.deepcopy(cfg)
    c["autoscaler"]["dry_run"] = False
    c["autoscaler"]["max_workers"] = 16
    c["autoscaler"]["min_workers"] = 8
    c["autoscaler"].update(keys)
    return Autoscaler(c, store, adapter, lambda: mem or memory(), env,
                      loadavg=lambda: load)


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("bad", BAD)
def test_tick_rejects_bad_memory_figure(cfg, store, env, key, bad):
    a = FakeAdapter()
    s = scaler(cfg, store, env, a, mem=memory(**{key: bad}),
               ram_brake_fraction=0.85, max_load=10.0)
    s.pending_direction, s.pending_count = 1, 2
    with pytest.raises(ValueError):
        s.tick()
    assert a.changes == []
    assert s.pending_direction == 0 and s.pending_count == 0


@pytest.mark.parametrize("load", [math.nan, math.inf, -math.inf, -1.0, True, "high"])
def test_non_finite_or_invalid_load_engages_brake(cfg, store, env, load):
    a = FakeAdapter()
    d = scaler(cfg, store, env, a, load=load, max_load=10.0).tick()
    assert d["brakes"] == ["load"]
    assert d["target_workers"] == 6 and a.changes == [6]
    assert d["load1"] is None


def test_finite_load_unchanged(cfg, store, env):
    a = FakeAdapter()
    d = scaler(cfg, store, env, a, load=9.5, max_load=10.0).tick()
    assert d["brakes"] == [] and d["load1"] == 9.5
    a2 = FakeAdapter()
    d2 = scaler(cfg, store, env, a2, load=None, max_load=10.0).tick()
    assert d2["brakes"] == [] and d2["load1"] is None


@pytest.mark.parametrize("text", ["nan 1 1\n", "inf 1 1\n", "-inf 1 1\n",
                                  "-2.5 1 1\n", "1e999 1 1\n"])
def test_read_loadavg_rejects_non_finite_and_negative(tmp_path, text):
    p = tmp_path / "loadavg"
    p.write_text(text)
    assert read_loadavg(str(p)) is None


def test_read_loadavg_finite_unchanged(tmp_path):
    p = tmp_path / "loadavg"
    p.write_text("0.00 1 1\n")
    assert read_loadavg(str(p)) == 0.0


@pytest.mark.parametrize("raw", ["infM", "nanM", "-infM", "1e999M", "1e308T",
                                 "inf", "nan", "1e999"])
def test_parse_size_mb_rejects_non_finite(raw):
    assert _parse_size_mb(raw) is None


def test_parse_size_mb_finite_unchanged():
    assert _parse_size_mb("2048.00M") == 2048.0
    assert _parse_size_mb("0M") == 0.0
    assert _parse_size_mb("2G") == 2048.0


def test_read_memory_overflowing_figure_raises_runtime_error(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal: 16384000 kB\nMemAvailable: " + "9" * 400 + " kB\n")
    with pytest.raises(RuntimeError):
        read_memory(str(p))


def test_read_memory_finite_unchanged(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal: 16384000 kB\nMemAvailable: 8192000 kB\n"
                 "SwapTotal: 1024000 kB\nSwapFree: 512000 kB\n")
    assert read_memory(str(p)) == {"available_mb": 8000.0, "total_mb": 16000.0,
                                    "swap_total_mb": 1000.0, "swap_free_mb": 500.0}
