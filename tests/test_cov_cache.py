"""Behavioural coverage tests for megacook.cache edge paths.

Covers oversized-value refusal, replacing an existing key without leaking byte
accounting, expiry sweeping during put, and Inflight timeout/error delivery.
"""
from __future__ import annotations

import json

import pytest

from megacook.cache import Inflight, ResponseCache


def _entry(choices):
    return {"model": "m", "body": {"choices": choices}}


def _size(value):
    return len(json.dumps(value, ensure_ascii=False).encode())


def test_put_skips_oversized_value_and_keeps_cache_empty(clock):
    cache = ResponseCache(ttl_seconds=10, max_bytes=10, clock=clock)
    value = _entry([{"text": "x" * 100}])
    assert _size(value) > 10
    cache.put("big", value)
    assert cache.get("big") is None
    snap = cache.snapshot()
    assert snap["entries"] == 0
    assert snap["bytes"] == 0
    assert snap["misses"] == 1


def test_put_replacing_key_updates_bytes_and_value(clock):
    cache = ResponseCache(ttl_seconds=10, max_bytes=10_000, clock=clock)
    first = _entry([{"text": "a"}])
    second = _entry([{"text": "a much longer replacement"}])
    cache.put("k", first)
    assert cache.snapshot()["bytes"] == _size(first)
    cache.put("k", second)
    snap = cache.snapshot()
    assert snap["entries"] == 1
    assert snap["bytes"] == _size(second)
    assert cache.get("k")["body"]["choices"] == [{"text": "a much longer replacement"}]


def test_put_evicts_expired_entries_without_a_get(clock):
    cache = ResponseCache(ttl_seconds=10, max_entries=10, max_bytes=10_000, clock=clock)
    cache.put("old", _entry([{"text": "old"}]))
    clock.advance(11)
    fresh = _entry([{"text": "fresh"}])
    cache.put("new", fresh)
    snap = cache.snapshot()
    assert snap["entries"] == 1
    assert snap["bytes"] == _size(fresh)
    assert cache.get("old") is None


def test_inflight_wait_timeout_and_error_propagation():
    inflight = Inflight()
    lead, slot = inflight.lead("k")
    assert lead is True
    with pytest.raises(TimeoutError, match="coalesced request timed out"):
        inflight.wait(slot, 0)

    second, same_slot = inflight.lead("k")
    assert second is False and same_slot is slot
    inflight.finish("k", slot, error=ValueError("upstream failed"))
    with pytest.raises(ValueError, match="upstream failed"):
        inflight.wait(slot, 1)

    # After finish the key is free for a new leader and results are deep-copied.
    again, slot2 = inflight.lead("k")
    assert again is True and slot2 is not slot
    payload = {"choices": [{"text": "ok"}]}
    inflight.finish("k", slot2, result=payload)
    got = inflight.wait(slot2, 1)
    assert got == payload and got is not payload
