"""Fail-closed hardening for megacook.consult.ratelimit config/state (issue #354).

Deterministic: injected fake clock, tmp homes, no sleeps and no network.
"""
import json
import os

import pytest

from megacook.consult.errors import UsageError
from megacook.consult.ratelimit import DAY, HOUR, RateLimiter

NOW = 1_700_000_000.0


def make(tmp_path, limits=None, usage=None):
    if limits is not None:
        (tmp_path / "limits.json").write_text(
            limits if isinstance(limits, str) else json.dumps(limits),
            encoding="utf-8")
    if usage is not None:
        (tmp_path / "limits-usage.json").write_text(
            usage if isinstance(usage, str) else json.dumps(usage),
            encoding="utf-8")
    return RateLimiter(home=tmp_path, clock=lambda: NOW)


def grok(**knobs):
    return {"surfaces": {"grok": knobs}}


# --------------------------------------------------------------------------- zero limits

@pytest.mark.parametrize("knobs,window", [
    ({"max_per_hour": 0}, HOUR),
    ({"max_per_day": 0}, DAY),
    ({"max_per_hour": 0, "max_per_day": 0}, DAY),
])
def test_zero_limit_refuses_cleanly_and_records_nothing(tmp_path, knobs, window):
    lim = make(tmp_path, limits=grok(min_gap_seconds=0, **knobs))

    ok, reason, wait = lim.check("grok")
    assert ok is False
    assert "grok" in reason
    assert 0 < wait <= window

    ok, reason, wait, recorded = lim.reserve("grok")
    assert ok is False and recorded is None
    assert 0 < wait <= window
    assert not (tmp_path / "limits-usage.json").exists()


def test_zero_limit_refuses_even_with_existing_usage(tmp_path):
    lim = make(tmp_path, limits=grok(min_gap_seconds=0, max_per_hour=0),
               usage={"grok": [NOW - 60]})
    ok, _reason, wait = lim.check("grok")
    assert ok is False and 0 < wait <= HOUR


# --------------------------------------------------------------------------- override validation

@pytest.mark.parametrize("key,bad", [
    ("max_per_hour", 1e308), ("max_per_day", 1e308),
    ("max_per_hour", 61), ("max_per_day", 241),
    ("max_per_hour", 0.5), ("max_per_day", 2.5),
    ("max_per_hour", "5"), ("max_per_day", "5"), ("min_gap_seconds", "30"),
    ("max_per_hour", True), ("min_gap_seconds", False),
    ("min_gap_seconds", DAY + 1), ("min_gap_seconds", 1e308),
    ("max_per_hour", -1), ("min_gap_seconds", -0.5),
])
def test_absurd_fractional_string_bool_overrides_raise(tmp_path, key, bad):
    lim = make(tmp_path, limits=grok(**{key: bad}))
    with pytest.raises(UsageError, match="limits.json"):
        lim.limits_for("grok")


def test_huge_integer_override_raises_usage_error_not_overflow(tmp_path):
    lim = make(tmp_path, limits='{"surfaces": {"grok": {"max_per_hour": 1'
                                + "0" * 400 + "}}}")
    with pytest.raises(UsageError, match="limits.json"):
        lim.limits_for("grok")


def test_caps_and_fractional_gap_and_defaults_unchanged(tmp_path):
    lim = make(tmp_path, limits=grok(min_gap_seconds=0.5, max_per_hour=60,
                                     max_per_day=240))
    assert lim.limits_for("grok") == {"min_gap_seconds": 0.5,
                                      "max_per_hour": 60.0, "max_per_day": 240.0}
    lim = make(tmp_path, limits=grok(min_gap_seconds=DAY))
    assert lim.limits_for("grok")["min_gap_seconds"] == DAY
    (tmp_path / "limits.json").unlink()
    assert lim.limits_for("grok") == {"min_gap_seconds": 30.0,
                                      "max_per_hour": 6.0, "max_per_day": 24.0}
    assert lim.check("grok") == (True, "ok", 0.0)


# --------------------------------------------------------------------------- strict JSON state

@pytest.mark.parametrize("name,payload", [
    ("limits-usage.json", '{"grok": [%f], "grok": []}' % (NOW - 60)),
    ("limits.json", '{"surfaces": {"grok": {"max_per_hour": 1, "max_per_hour": 60}}}'),
    ("limits-usage.json", '{"grok": [NaN]}'),
    ("limits-usage.json", '{"grok": [Infinity]}'),
    ("limits.json", '{"surfaces": {"grok": {"max_per_hour": NaN}}}'),
    ("limits-usage.json", '{"grok": [1e999]}'),
    ("limits-usage.json", "[" * 5000 + "]" * 5000),
    ("limits.json", "[" * 5000 + "]" * 5000),
    ("limits-usage.json", '{"grok": [' + "1" * 5000 + "]}"),
])
def test_duplicate_nonfinite_deep_json_fails_closed(tmp_path, name, payload):
    lim = make(tmp_path)
    (tmp_path / name).write_text(payload, encoding="utf-8")
    with pytest.raises(UsageError):
        lim.check("grok")


def test_oversized_state_file_fails_closed(tmp_path):
    lim = make(tmp_path, usage='{"grok": [' + ",".join([str(NOW - 60)] * 100_000) + "]}")
    with pytest.raises(UsageError, match="limits-usage.json"):
        lim.check("grok")


@pytest.mark.parametrize("name", ["limits.json", "limits-usage.json"])
def test_symlink_hardlink_fifo_state_files_refused(tmp_path, name):
    target = tmp_path / "elsewhere.json"
    target.write_text("{}", encoding="utf-8")
    path = tmp_path / name
    path.symlink_to(target)
    lim = RateLimiter(home=tmp_path, clock=lambda: NOW)
    with pytest.raises(UsageError):
        lim.check("grok")
    path.unlink()

    os.link(target, path)
    with pytest.raises(UsageError):
        lim.check("grok")
    path.unlink()

    os.mkfifo(path)
    with pytest.raises(UsageError):
        lim.check("grok")


def test_blank_and_absent_files_unchanged(tmp_path):
    lim = make(tmp_path, limits="  \n", usage="\n\t")
    assert lim.check("grok") == (True, "ok", 0.0)
    assert lim.reserve("grok")[0] is True


# --------------------------------------------------------------------------- usage timestamps

@pytest.mark.parametrize("stamp", [
    NOW + 10 * 365 * DAY, NOW + 301, -1.0, -NOW,
])
def test_future_beyond_skew_and_negative_stamps_fail_closed(tmp_path, stamp):
    lim = make(tmp_path, usage={"grok": [stamp]})
    with pytest.raises(UsageError, match="limits-usage.json"):
        lim.check("grok")
    with pytest.raises(UsageError, match="limits-usage.json"):
        lim.reserve("grok")


def test_within_skew_future_stamp_stays_conservative_and_bounded(tmp_path):
    lim = make(tmp_path, limits=grok(min_gap_seconds=30, max_per_hour=6,
                                     max_per_day=24),
               usage={"grok": [NOW + 120]})
    ok, _reason, wait = lim.check("grok")
    assert ok is False
    assert wait == pytest.approx(150.0)  # gap plus the skew, never years
    assert lim.usage("grok") == {"hour": 1, "day": 1, "total_recorded": 1}


def test_normal_reserve_still_records_and_refuses_at_limit(tmp_path):
    lim = make(tmp_path, limits=grok(min_gap_seconds=0, max_per_hour=1,
                                     max_per_day=10))
    assert lim.reserve("grok") == (True, "ok", 0.0, NOW)
    ok, _reason, wait, recorded = lim.reserve("grok")
    assert ok is False and recorded is None and 0 < wait <= HOUR
