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


# -- review follow-up: negative / huge-int consistency -----------------------
# A huge negative int survives an upper-bound-only min() and then raises
# OverflowError in float(); negative counts must fall back to defaults
# rather than clamp to the minimum; huge positive durations/Retry-After
# clamp to the ceiling rather than falling back; poisoned persisted
# counters clamp into a sane range instead of corrupting state writes.


@pytest.mark.parametrize("persisted", [-(10 ** 400), -math.inf, -5])
def test_huge_negative_persisted_backoff_does_not_crash_load(tmp_path, persisted):
    pool = make_pool(tmp_path, backoff_max_seconds=600)
    pool.state_file.parent.mkdir(parents=True, exist_ok=True)
    pool.state_file.write_text(json.dumps({"backoff_until": persisted}))
    pool._load_state()  # must not raise OverflowError
    assert pool._backoff_until == 0.0
    assert pool._backoff_remaining() == 0.0
    pool._write_state()  # drain/startup snapshot path stays usable


@pytest.mark.parametrize("oc", [{"max_retries": -5},
                                {"max_retries": -(10 ** 400)},
                                {"max_attempts": -5},
                                {"max_attempts": -(10 ** 400)}])
def test_negative_retry_counts_fall_back_to_defaults(tmp_path, oc):
    pool = make_pool(tmp_path, **oc)
    # Defaults, not the minimum: a negative max_retries must not silently
    # become 0 (parking every job) and max_attempts must not become 1.
    assert pool.max_retries == 3
    assert pool.max_attempts == 2


def test_huge_positive_seconds_clamp_to_ceiling_not_default(tmp_path):
    pool = make_pool(tmp_path, backoff_base_seconds=10 ** 400,
                     backoff_max_seconds=10 ** 400,
                     poll_seconds=10 ** 400,
                     retry_backoff_seconds=10 ** 400)
    assert pool.backoff_base == 86400.0
    assert pool.backoff_max == 86400.0
    assert pool.poll_seconds == 3600.0
    assert pool.retry_backoff == 86400.0


def test_huge_negative_seconds_fall_back_to_defaults(tmp_path):
    pool = make_pool(tmp_path, backoff_base_seconds=-(10 ** 400),
                     backoff_max_seconds=-(10 ** 400),
                     poll_seconds=-(10 ** 400))
    assert pool.backoff_base == 30.0
    assert pool.backoff_max == 600.0
    assert pool.poll_seconds == 2.0


def test_huge_int_retry_after_clamps_to_cap_not_exponential(tmp_path):
    pool = make_pool(tmp_path, backoff_base_seconds=30, backoff_max_seconds=600)
    assert pool._apply_backoff(retry_after=10 ** 400) == 600.0


def test_huge_negative_retry_after_falls_back_to_exponential(tmp_path):
    pool = make_pool(tmp_path, backoff_base_seconds=30, backoff_max_seconds=600)
    assert pool._apply_backoff(retry_after=-(10 ** 400)) == 30.0


def test_poisoned_persisted_counters_are_clamped(tmp_path):
    pool = make_pool(tmp_path)
    pool.state_file.parent.mkdir(parents=True, exist_ok=True)
    pool.state_file.write_text(json.dumps({
        "backoff_until": 0,
        "rate_limit_streak": -(10 ** 400),
        "jobs": {"done": -5, "failed": 10 ** 400},
        "tokens": {"prompt": 10 ** 400, "completion": 1e308,
                   "total": -1, "reasoning": "many"},
        "by_model": {"bad": 5,
                     "opencode/m": {"ok": -1, "failed": 10 ** 400,
                                    "rate_limited": 2, "tokens": "x"},
                     "opencode/empty": {}},
    }))
    pool._load_state()
    assert pool._rate_limit_streak == 0
    assert pool._jobs == {"done": 0, "failed": 2 ** 63 - 1}
    assert pool._tokens["prompt"] == 2 ** 63 - 1
    assert pool._tokens["completion"] == 2 ** 63 - 1
    assert pool._tokens["total"] == 0
    assert pool._tokens["reasoning"] == 0
    summary = pool.summary()  # must not crash on poisoned by_model
    assert "bad" not in summary["by_model"]
    assert summary["by_model"]["opencode/m"] == {
        "ok": 0, "failed": 2 ** 63 - 1, "rate_limited": 2, "tokens": 0}
    assert summary["by_model"]["opencode/empty"] == {
        "ok": 0, "failed": 0, "rate_limited": 0, "tokens": 0}
    pool._write_state()
    snapshot = json.loads(pool.state_file.read_text())
    assert snapshot["jobs"] == pool._jobs
    assert snapshot["tokens"] == pool._tokens


@pytest.mark.parametrize("desired_doc", [
    {"desired": 10 ** 400, "ts": NOW},
    {"desired": 2, "ts": -(10 ** 400)},
    {"desired": 2, "ts": math.inf},
    {"desired": math.inf, "ts": NOW},
    {"desired": -(10 ** 400), "ts": NOW},
])
def test_poisoned_desired_file_does_not_crash_drain(tmp_path, desired_doc):
    pool = make_pool(tmp_path)
    pool.desired_file.parent.mkdir(parents=True, exist_ok=True)
    pool.desired_file.write_text(json.dumps(desired_doc))
    # Huge desired clamps to max_concurrency, huge-negative clamps to 0,
    # and an untrusted timestamp falls back to the configured concurrency;
    # none of them may raise OverflowError.
    assert pool._desired() in (0, pool.max_concurrency)
