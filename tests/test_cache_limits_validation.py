"""ResponseCache must reject limits that break its expiry/eviction invariants.

Config validation already requires ttl_seconds finite and > 0 and
max_entries/max_bytes integers >= 1, but ResponseCache itself accepted
anything float()/int() would swallow:

- ttl_seconds=nan: entries expire at nan, ``expires <= now`` is always
  False, so they are served forever and never swept.
- ttl_seconds=inf: entries never expire.
- ttl_seconds<=0 / True: silently a 0/negative/1-second cache.
- max_entries/max_bytes bool, 0, negative or fractional: silently
  truncated/coerced (True -> 1, 2.9 -> 2, -5 -> evict everything).
- ttl_seconds=10**400: float() raised OverflowError, not ValueError.
"""
from __future__ import annotations

import math

import pytest

from megacook.cache import ResponseCache


def _entry(text="ok"):
    return {"model": "m", "body": {"choices": [{"text": text}]}}


@pytest.mark.parametrize("ttl", [math.nan, math.inf, -math.inf, 0, -1, True, False,
                                 "nan", "inf", 10 ** 400, None, "soon"])
def test_constructor_rejects_bad_ttl(ttl, clock):
    with pytest.raises(ValueError):
        ResponseCache(ttl_seconds=ttl, clock=clock)


@pytest.mark.parametrize("kwargs", [
    {"max_entries": 0}, {"max_entries": -1}, {"max_entries": True},
    {"max_entries": 2.9}, {"max_entries": math.nan}, {"max_entries": math.inf},
    {"max_bytes": 0}, {"max_bytes": -100}, {"max_bytes": False},
    {"max_bytes": 10.5}, {"max_bytes": math.nan}, {"max_bytes": math.inf},
])
def test_constructor_rejects_bad_limits(kwargs, clock):
    with pytest.raises(ValueError):
        ResponseCache(clock=clock, **kwargs)


@pytest.mark.parametrize("kwargs", [
    {"ttl_seconds": math.nan}, {"ttl_seconds": math.inf}, {"ttl_seconds": 0},
    {"ttl_seconds": True}, {"max_entries": 0}, {"max_entries": 1.5},
    {"max_bytes": -1}, {"max_bytes": True},
    # A bad value alongside good ones must reject the whole reconfigure.
    {"ttl_seconds": 60, "max_entries": math.nan},
])
def test_reconfigure_rejects_bad_limits_and_keeps_old_ones(kwargs, clock):
    cache = ResponseCache(ttl_seconds=10, max_entries=4, max_bytes=10_000, clock=clock)
    cache.put("k", _entry())
    with pytest.raises(ValueError):
        cache.reconfigure(**kwargs)
    assert cache.ttl == 10
    assert cache.max_entries == 4
    assert cache.max_bytes == 10_000
    assert cache.get("k") == _entry()


def test_nan_ttl_entries_would_never_expire(clock):
    # The concrete harm: with a nan TTL an entry outlives any clock advance.
    with pytest.raises(ValueError):
        ResponseCache(ttl_seconds=math.nan, clock=clock)


def test_valid_limits_still_work(clock):
    cache = ResponseCache(ttl_seconds=10, max_entries=2, max_bytes=10_000, clock=clock)
    cache.put("a", _entry("a"))
    assert cache.get("a") == _entry("a")
    clock.advance(11)
    assert cache.get("a") is None
    # Integral floats / numeric strings keep working as before.
    cache.reconfigure(ttl_seconds="30", max_entries=3.0, max_bytes=20_000.0)
    assert cache.ttl == 30
    assert cache.max_entries == 3
    assert cache.max_bytes == 20_000
    cache.put("b", _entry("b"))
    assert cache.get("b") == _entry("b")
