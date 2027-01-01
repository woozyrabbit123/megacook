"""Dispatch-bound proof tests for throughput/run_throughput.py.

Every refusal must happen before the (fake) client records a single
completion -- including warm-up -- and, at the CLI layer, before the
router /stats probe. Values are boundary+1 (not astronomical) wherever
running them on unbounded code would hang or materialise a huge work
list, so the fail-on-main proof itself stays cheap and safe.
"""
import importlib.util
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODULE_PATH = ROOT / "throughput" / "run_throughput.py"


def _load():
    spec = importlib.util.spec_from_file_location("run_throughput_bounds", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_throughput_bounds"] = mod
    spec.loader.exec_module(mod)
    return mod


rp = _load()


class CountingClient:
    def __init__(self, error=False):
        self.calls = 0
        self.error = error
        self.lock = threading.Lock()

    def complete(self, prompt):
        with self.lock:
            self.calls += 1
        if self.error:
            raise RuntimeError("HTTP 503: upstream down")
        return {"text": "OK-42", "model": "fake/model",
                "tokens_in": 1, "tokens_out": 1, "cost": 0.0}


def _tasks(n=1):
    return [{"id": f"t{i}", "prompt": "p",
             "grade": {"type": "exact", "expect": "OK-42"}} for i in range(n)]


# ------------------------------------------------------------------ workers

def test_parse_workers_caps_count_and_settings():
    assert rp.parse_workers("8,12,16") == [8, 12, 16]  # sane sweep unchanged
    with pytest.raises(rp.RunnerError):
        rp.parse_workers("100000")
    with pytest.raises(rp.RunnerError):
        rp.parse_workers("65")  # one over the per-setting cap
    with pytest.raises(rp.RunnerError):
        rp.parse_workers(",".join(str(i) for i in range(1, 18)))  # 17 settings


def test_run_setting_refuses_over_cap_before_any_dispatch():
    for kwargs in ({"workers": 65, "reps": 1, "warmup": 0},
                   {"workers": 1, "reps": 101, "warmup": 0},
                   {"workers": 1, "reps": 1, "warmup": 17},
                   {"workers": 1, "reps": 1, "warmup": -1},
                   {"workers": 0, "reps": 1, "warmup": 0},
                   {"workers": 1, "reps": 0, "warmup": 0},
                   {"workers": True, "reps": 1, "warmup": 0},
                   {"workers": 1.5, "reps": 1, "warmup": 0}):
        client = CountingClient()
        with pytest.raises(rp.RunnerError):
            rp.run_setting(client, _tasks(), **kwargs)
        assert client.calls == 0, kwargs


def test_run_setting_total_dispatch_cap():
    # reps is at its own cap and workers is tiny, but reps x tasks
    # (100 x 101 = 10100) exceeds the total-dispatch cap.
    client = CountingClient()
    with pytest.raises(rp.RunnerError):
        rp.run_setting(client, _tasks(101), workers=1, reps=100, warmup=0)
    assert client.calls == 0


def test_run_setting_empty_tasks_refused():
    client = CountingClient()
    with pytest.raises(rp.RunnerError):
        rp.run_setting(client, [], workers=1, reps=1, warmup=1)
    assert client.calls == 0


# ------------------------------------------------------------------- window

@pytest.mark.parametrize("duration", [float("nan"), 0, -1])
def test_window_refuses_non_positive_or_nan_duration(duration):
    client = CountingClient()
    with pytest.raises(rp.RunnerError):
        rp.run_setting_window(client, _tasks(), workers=1, duration=duration,
                              warmup=0)
    assert client.calls == 0


@pytest.mark.parametrize("backoff", [float("nan"), float("inf"), -1, 61])
def test_window_refuses_bad_backoff_before_dispatch(backoff):
    client = CountingClient(error=True)
    with pytest.raises(rp.RunnerError):
        rp.run_setting_window(client, _tasks(), workers=1, duration=0.05,
                              warmup=0, backoff_on_error=backoff)
    assert client.calls == 0


def test_window_refuses_over_cap_workers_and_warmup():
    for kwargs in ({"workers": 65, "warmup": 0}, {"workers": 1, "warmup": 17}):
        client = CountingClient()
        with pytest.raises(rp.RunnerError):
            rp.run_setting_window(client, _tasks(), duration=0.05, **kwargs)
        assert client.calls == 0, kwargs


def test_window_dispatch_cap_bounds_quota_burn(monkeypatch):
    # Even a finite window must not dispatch without limit when the
    # client answers instantly: the total cap (warm-up included) stops it.
    monkeypatch.setattr(rp, "MAX_TOTAL_DISPATCHES", 5, raising=False)
    client = CountingClient()
    s = rp.run_setting_window(client, _tasks(), workers=1, duration=0.3,
                              warmup=1, backoff_on_error=0)
    assert client.calls <= 5
    assert s["dispatches"] <= 4  # one of the five was the warm-up
    assert s["dispatch_cap_reached"] is True


# ---------------------------------------------------------------------- CLI

def _cli_harness(monkeypatch):
    """Record every outward step main() could take; none may fire on refusal."""
    seen = {"probe": 0, "client": 0, "closed": 0, "window": 0}

    def probe(*a, **k):
        seen["probe"] += 1
        return True

    def client_factory(*a, **k):
        seen["client"] += 1
        return CountingClient()

    def closed(*a, **k):
        seen["closed"] += 1
        return {"verified_rate": 1.0}

    def window(*a, **k):
        seen["window"] += 1
        return {"verified_rate": 1.0}

    monkeypatch.setattr(rp, "router_free_only", probe)
    monkeypatch.setattr(rp, "RouterClient", client_factory)
    monkeypatch.setattr(rp, "run_setting", closed)
    monkeypatch.setattr(rp, "run_setting_window", window)
    return seen


@pytest.mark.parametrize("argv", [
    ["--workers", "100000"],
    ["--workers", ",".join(str(i) for i in range(1, 18))],
    ["--reps", "101"],
    ["--reps", "0"],
    ["--warmup", "17"],
    ["--warmup", "-1"],
    ["--duration", "inf"],
    ["--duration=-inf"],
    ["--duration", "nan"],
    ["--duration", "-1"],
    ["--duration", "3601"],
    ["--timeout", "nan"],
    ["--timeout", "inf"],
    ["--timeout", "0"],
    ["--timeout", "-5"],
    ["--timeout", "601"],
    ["--backoff-on-error", "nan"],
    ["--backoff-on-error", "inf"],
    ["--backoff-on-error", "-1"],
    ["--backoff-on-error", "61"],
    ["--max-tokens", "0"],
    ["--max-tokens", "-1"],
    ["--max-tokens", "8193"],
    ["--min-verified-rate", "-0.1"],
    ["--min-verified-rate", "1.1"],
    ["--min-verified-rate", "nan"],
    ["--min-verified-rate", "inf"],
    # Each value under its own cap, total over the cap:
    # 16 settings x 100 reps x 16 tasks = 25600 planned dispatches.
    ["--workers", ",".join(str(i) for i in range(1, 17)), "--reps", "100"],
    # Window mode: settings x warm-up alone cannot exceed the cap, but a
    # huge worker sweep in a long window is refused via the caps above;
    # reps is validated even though --duration ignores it.
    ["--duration", "60", "--reps", "1000000"],
])
def test_cli_refuses_unbounded_config_before_probe_or_dispatch(argv, monkeypatch):
    seen = _cli_harness(monkeypatch)
    rc = rp.main(argv + ["--quiet"])
    assert rc == 2, argv
    assert seen == {"probe": 0, "client": 0, "closed": 0, "window": 0}, argv


def test_cli_sane_sweep_still_runs(monkeypatch):
    seen = _cli_harness(monkeypatch)
    rc = rp.main(["--workers", "8,12,16", "--reps", "2", "--warmup", "1",
                  "--timeout", "150", "--max-tokens", "512",
                  "--min-verified-rate", "0.5", "--quiet"])
    assert rc == 0
    assert seen["probe"] == 1 and seen["closed"] == 3 and seen["window"] == 0


def test_router_client_refuses_bad_timeout_and_max_tokens():
    for kwargs in ({"timeout": float("nan")}, {"timeout": float("inf")},
                   {"timeout": 0}, {"timeout": -1}, {"timeout": 601},
                   {"max_tokens": 0}, {"max_tokens": -1},
                   {"max_tokens": 8193}, {"max_tokens": True}):
        with pytest.raises(rp.RunnerError):
            rp.RouterClient(**kwargs)
    rp.RouterClient(timeout=150.0, max_tokens=512)  # defaults unchanged
