"""Non-finite/corrupt unavailable markers must fail closed, never crash or clear.

``Store.unavailable`` already treats corrupt JSON, a wrong shape and a missing
``until`` as live (True). But Python's json accepts ``NaN``/``Infinity``
literals: a NaN expiry compared ``clock() < nan`` as False, so the marker was
silently cleared and a model known to be unavailable became routable again;
an infinite expiry wedged it unavailable forever; a huge integer expiry
raised OverflowError out of ``float()``. ``mark_unavailable`` likewise wrote
non-finite expiries (inf TTL) or an already-expired one (NaN TTL, via
``max(0.0, nan) == 0.0``).
"""
from __future__ import annotations

import json
import math

import pytest


@pytest.mark.parametrize("raw", [
    '{"until": NaN}',
    '{"until": Infinity}',
    '{"until": -Infinity}',
    '{"until": true}',
    '{"until": false}',
    json.dumps({"until": 10 ** 400}),
])
def test_unavailable_nonfinite_or_bool_until_fails_closed(store, raw):
    store.set_state("k", raw)
    assert store.unavailable("k") is True
    # Fail-closed means the marker is not cleared as if it had expired.
    assert store.get_state("k") == raw


@pytest.mark.parametrize("ttl", [math.nan, math.inf, -math.inf, True, False, 10 ** 400, "soon", None])
def test_mark_unavailable_rejects_nonfinite_ttl(store, ttl):
    store.mark_unavailable("k", 3600)
    before = store.get_state("k")
    with pytest.raises(ValueError):
        store.mark_unavailable("k", ttl)
    # A rejected TTL must not overwrite the live marker.
    assert store.get_state("k") == before
    assert store.unavailable("k") is True


def test_mark_unavailable_finite_ttl_still_expires(store, clock):
    store.mark_unavailable("k", 60)
    assert store.unavailable("k") is True
    clock.advance(61)
    assert store.unavailable("k") is False


def test_mark_unavailable_negative_ttl_clamps_to_expired(store):
    # Pre-existing behaviour: negative TTLs clamp to 0 (already expired).
    store.mark_unavailable("k", -5)
    assert store.unavailable("k") is False
