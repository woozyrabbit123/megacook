"""Autoscaler adapter counts and memory figures must fail closed.

An adapter (command/HTTP/plugin) or a memory reading that is unbounded,
duplicated, or internally inconsistent must not silently disable the
RAM/swap brakes or drive a scale-up: the cycle refuses and no worker
change is applied.
"""
import copy

import pytest

from megacook.autoscaler import Autoscaler, GenericAdapter, parse_count, read_memory


class FakeAdapter:
    def __init__(self, depth=30, current=1):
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


def memory(available=50000, total=64000, swap_total=1000, swap_free=1000):
    return {"available_mb": available, "total_mb": total,
            "swap_total_mb": swap_total, "swap_free_mb": swap_free}


def scaler(cfg, store, env, adapter, mem):
    c = copy.deepcopy(cfg)
    c["autoscaler"]["dry_run"] = False
    c["autoscaler"]["scale_up_cycles"] = 1
    return Autoscaler(c, store, adapter, lambda: mem, env, loadavg=lambda: 0.5)


# ---------------------------------------------------------------- parse_count

@pytest.mark.parametrize("raw,path", [
    ('{"a": 1, "a": 2}', "a"),            # duplicate keys: last-wins forgery
    ('{"a": [1, 2]}', "a.-1"),            # negative index wraps to the tail
    ('{"a": [1, 2]}', "a.+1"),            # signed index is not a plain index
    ('{"a": 1}', "a.b"),                  # traversing a scalar
    ('{"a": 1}', "missing"),              # missing key
    ('{"a": 1}', "a."),                   # empty path part
    ('{"a": 1}', ".a"),
    ("10000001", ""),                     # absurd count beyond the cap
    ('{"a": 10000001}', "a"),
    (" " * (1024 * 1024) + "1", ""),      # unbounded adapter output
    ('{"a": NaN}', "a"),                  # non-JSON constants
    ('{"a": Infinity}', "a"),
])
def test_parse_count_rejects_forged_or_unbounded_counts(raw, path):
    with pytest.raises(ValueError):
        parse_count(raw, path)


@pytest.mark.parametrize("raw,path,expected", [
    ("0", "", 0),
    ("10000000", "", 10000000),
    ('{"a": {"b": [3, 4]}}', "a.b.1", 4),
    (" 42\n", "", 42),
])
def test_parse_count_accepts_legitimate_counts(raw, path, expected):
    assert parse_count(raw, path) == expected


def test_command_adapter_output_over_cap_is_refused(cfg):
    c = copy.deepcopy(cfg)
    c["autoscaler"]["adapter"]["queue_depth"]["command"] = [
        "python3", "-c", "print(' ' * (1024 * 1024) + '1')"]
    with pytest.raises((ValueError, RuntimeError)):
        GenericAdapter(c["autoscaler"]).queue_depth()


# ---------------------------------------------------------------- tick guards

@pytest.mark.parametrize("mem", [
    memory(available=64001, total=64000),               # available > total
    memory(swap_total=1000, swap_free=1001),            # swap_free > swap_total
    memory(swap_total=0, swap_free=1),                  # free swap with no swap
])
def test_tick_refuses_inconsistent_memory(cfg, store, env, mem):
    adapter = FakeAdapter()
    a = scaler(cfg, store, env, adapter, mem)
    a.pending_direction, a.pending_count = 1, 1
    with pytest.raises(ValueError):
        a.tick()
    assert adapter.changes == []
    assert a.pending_direction == 0 and a.pending_count == 0


@pytest.mark.parametrize("depth,current", [(10000001, 1), (30, 10000001)])
def test_tick_refuses_absurd_adapter_counts(cfg, store, env, depth, current):
    adapter = FakeAdapter(depth=depth, current=current)
    with pytest.raises(ValueError):
        scaler(cfg, store, env, adapter, memory()).tick()
    assert adapter.changes == []


def test_tick_consistent_memory_still_scales(cfg, store, env):
    adapter = FakeAdapter(depth=30, current=1)
    d = scaler(cfg, store, env, adapter, memory()).tick()
    assert d["target_workers"] >= 1
    assert d["ram_used_fraction"] == pytest.approx(1 - 50000 / 64000, abs=1e-4)


def test_tick_total_zero_means_unknown_not_inconsistent(cfg, store, env):
    # Older memory readers omit/zero total_mb; that must keep working.
    adapter = FakeAdapter(depth=0, current=1)
    d = scaler(cfg, store, env, adapter, memory(total=0)).tick()
    assert d["ram_used_fraction"] is None


# ---------------------------------------------------------------- read_memory

@pytest.mark.parametrize("body", [
    # duplicate MemAvailable: last line must not silently win
    "MemTotal: 16384000 kB\nMemAvailable: 1024 kB\nMemAvailable: 8192000 kB\n",
    # negative figure
    "MemTotal: 16384000 kB\nMemAvailable: -8192000 kB\n",
    # wrong unit: figure is not kB, dividing by 1024 would fabricate RAM
    "MemTotal: 16384000 kB\nMemAvailable: 8192 MB\n",
    # available beyond total
    "MemTotal: 1024000 kB\nMemAvailable: 8192000 kB\n",
    # swap_free beyond swap_total
    "MemTotal: 16384000 kB\nMemAvailable: 8192000 kB\n"
    "SwapTotal: 1024000 kB\nSwapFree: 2048000 kB\n",
    # non-UTF-8 junk
    None,
])
def test_read_memory_refuses_forged_meminfo(tmp_path, body):
    p = tmp_path / "meminfo"
    if body is None:
        p.write_bytes(b"MemAvailable: 8192000 kB\n\xff\xfe\n")
    else:
        p.write_text(body)
    with pytest.raises(RuntimeError):
        read_memory(str(p))


def test_read_memory_unbounded_meminfo_refused(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal: 16384000 kB\nMemAvailable: 8192000 kB\n"
                 + "Junk: 1 kB\n" * 200000)
    with pytest.raises(RuntimeError):
        read_memory(str(p))


def test_read_memory_legitimate_meminfo_unchanged(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal: 16384000 kB\nMemFree: 1024000 kB\n"
                 "MemAvailable: 8192000 kB\nBuffers: 512000 kB\n"
                 "SwapTotal: 1024000 kB\nSwapFree: 512000 kB\n"
                 "HugePages_Total: 0\n")
    assert read_memory(str(p)) == {"available_mb": 8000.0, "total_mb": 16000.0,
                                    "swap_total_mb": 1000.0, "swap_free_mb": 500.0}
