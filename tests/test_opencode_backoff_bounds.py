"""Retry/backoff bounds for the opencode worker pool.

A provider-controlled ``Retry-After`` (parsed from worker stderr), a poisoned
persisted state file, or a malformed config value must never stall the pool
forever (unbounded/infinite backoff, persisted across restarts) or disable
backoff entirely (negative/NaN values hammering a rate-limited free tier).
"""

import json
import math

import pytest

from megacook.opencode_workers import STATE_FILE, WorkerPool, run_worker

NOW = 1000.0


def make_pool(tmp_path, clock=lambda: NOW, **oc):
    cfg = {"server": {"state_dir": str(tmp_path / "state")},
           "opencode_workers": dict(oc)}
    return WorkerPool(cfg, None, runner=lambda *a, **k: None,
                      discover=lambda b: ["big-pickle"],
                      sleep=lambda s: None, clock=clock)


def test_provider_retry_after_is_capped_at_backoff_max(tmp_path):
    pool = make_pool(tmp_path, backoff_base_seconds=30, backoff_max_seconds=600)
    assert pool._apply_backoff(retry_after=10 ** 12) == 600.0
    assert pool._backoff_remaining() == 600.0


@pytest.mark.parametrize("bad", [math.inf, math.nan, -5.0, "soon", True])
def test_non_finite_or_malformed_retry_after_falls_back_to_exponential(tmp_path, bad):
    pool = make_pool(tmp_path, backoff_base_seconds=30, backoff_max_seconds=600)
    remaining = pool._apply_backoff(retry_after=bad)
    assert math.isfinite(remaining)
    assert remaining == 30.0  # first exponential step, not 0 and not inf


def test_retry_after_within_cap_is_honoured(tmp_path):
    pool = make_pool(tmp_path, backoff_base_seconds=30, backoff_max_seconds=600)
    assert pool._apply_backoff(retry_after=45.0) == 45.0


def test_run_worker_bounds_huge_retry_after_digits(tmp_path):
    fake = tmp_path / "fake-opencode"
    fake.write_text("#!/bin/sh\n"
                    "echo 'Error: 429 rate limit; retry-after: " + "9" * 400 + "' >&2\n"
                    "exit 1\n")
    fake.chmod(0o755)
    result = run_worker("opencode/big-pickle", "hello", tmp_path / "work",
                        opencode_bin=str(fake), sandbox=False)
    assert result.rate_limited
    assert result.retry_after is not None
    assert math.isfinite(result.retry_after)
    assert result.retry_after <= 86400.0


@pytest.mark.parametrize("oc", [
    {"backoff_base_seconds": -5, "backoff_max_seconds": math.inf},
    {"backoff_base_seconds": math.nan, "backoff_max_seconds": 10 ** 12},
    {"backoff_base_seconds": "30", "backoff_max_seconds": True},
])
def test_config_backoff_values_are_finite_and_bounded(tmp_path, oc):
    pool = make_pool(tmp_path, **oc)
    assert math.isfinite(pool.backoff_base) and 0 < pool.backoff_base <= 86400.0
    assert math.isfinite(pool.backoff_max) and 0 < pool.backoff_max <= 86400.0
    remaining = pool._apply_backoff(retry_after=10 ** 12)
    assert math.isfinite(remaining) and remaining <= 86400.0


def test_config_retry_counts_and_delays_are_bounded(tmp_path):
    pool = make_pool(tmp_path, max_retries=10 ** 9, max_attempts=10 ** 9,
                     retry_backoff_seconds=math.nan, retry_delay_seconds=-1,
                     poll_seconds=-2)
    assert 0 <= pool.max_retries <= 32
    assert 1 <= pool.max_attempts <= 32
    assert math.isfinite(pool.retry_backoff) and pool.retry_backoff > 0
    assert math.isfinite(pool.retry_delay) and pool.retry_delay >= 0
    assert math.isfinite(pool.poll_seconds) and pool.poll_seconds > 0


@pytest.mark.parametrize("oc", [{"max_retries": math.nan},
                                {"max_retries": "three"},
                                {"max_attempts": math.inf}])
def test_malformed_retry_counts_do_not_crash_pool_construction(tmp_path, oc):
    pool = make_pool(tmp_path, **oc)
    assert 0 <= pool.max_retries <= 32
    assert 1 <= pool.max_attempts <= 32


def test_zero_retry_backoff_and_max_retries_still_honoured(tmp_path):
    pool = make_pool(tmp_path, max_retries=0, retry_backoff_seconds=0)
    assert pool.max_retries == 0
    assert pool.retry_backoff == 0.0


@pytest.mark.parametrize("persisted", [NOW + 10 ** 12, math.inf, math.nan,
                                       "tomorrow", [NOW]])
def test_poisoned_persisted_backoff_is_clamped_on_load(tmp_path, persisted):
    pool = make_pool(tmp_path, backoff_max_seconds=600)
    pool.state_file.parent.mkdir(parents=True, exist_ok=True)
    pool.state_file.write_text(json.dumps(
        {"backoff_until": persisted, "rate_limit_streak": 3,
         "jobs": {"done": 0, "failed": 0}, "tokens": {}, "by_model": {}}))
    pool._load_state()
    remaining = pool._backoff_remaining()
    assert math.isfinite(remaining)
    assert 0 <= remaining <= 600.0


def test_non_dict_persisted_state_does_not_crash_load(tmp_path):
    pool = make_pool(tmp_path)
    pool.state_file.parent.mkdir(parents=True, exist_ok=True)
    pool.state_file.write_text(json.dumps(["not", "a", "dict"]))
    pool._load_state()
    assert pool._backoff_remaining() == 0.0
