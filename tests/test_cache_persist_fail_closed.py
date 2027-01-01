"""Persisted cache records must fail closed on load.

``ResponseCache._load`` trusted whatever ``*.json`` files it found in the
cache directory:

- ``"expires": NaN`` / ``Infinity`` (both accepted by ``json.loads``) loaded
  and was served forever, because ``expires <= now`` is always False for
  NaN and ``_evict`` uses the same comparison.  A string expiry was silently
  coerced by ``float(...)``.
- A symlinked record pointing outside the cache directory was followed and
  served; a FIFO at a record path blocked startup on read; a hardlink was
  read the same way.  Other state loaders here already refuse planted
  symlink/hardlink/FIFO paths.
- Every file was read whole with no size cap and all entries were loaded
  before ``_evict`` ran once, so planted large files OOM the parent at
  startup regardless of ``max_bytes``/``max_entries``.
- The embedded ``key`` was trusted even when the filename was not the
  ``sha256(key).json`` name ``_persist`` writes, so a misnamed file could
  inject a response under an arbitrary agent/trust/gate key.
- A symlinked cache directory was chmodded 0700 through the link and
  ``clear()`` deleted ``*.json`` through it.

A cache miss is always safe, so anything this cache could not have written
must be discarded as a miss.  Legitimate ``_persist`` records must keep
loading exactly as before.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import pytest

from megacook.cache import ResponseCache

NOW = 1_000.0
TTL = 100


def _value(text="ok"):
    return {"model": "m", "body": {"choices": [{"message": {"content": text}}]}}


def _record_name(key):
    return hashlib.sha256(key.encode()).hexdigest() + ".json"


def _write_record(directory, key, expires, value=None, name=None):
    path = directory / (name or _record_name(key))
    path.write_text(json.dumps(
        {"key": key, "expires": expires, "value": _value() if value is None else value}))
    return path


def _cache(directory, **kwargs):
    kwargs.setdefault("ttl_seconds", TTL)
    kwargs.setdefault("clock", lambda: NOW)
    return ResponseCache(directory=str(directory), **kwargs)


def test_legit_record_round_trips(tmp_path):
    first = _cache(tmp_path)
    first.put("k1", _value("hello"))
    again = _cache(tmp_path)
    assert again.get("k1") == _value("hello")
    assert again.snapshot()["entries"] == 1


@pytest.mark.parametrize("expires", [
    "NaN", "Infinity", "-Infinity", '"1050"', "true", "null",
    str(NOW + TTL + 10_000),  # further out than this cache could have written
    str(NOW - 1),             # already expired
    "1e999",                  # parses to inf
])
def test_bad_expiry_record_is_discarded(tmp_path, expires):
    path = tmp_path / _record_name("k1")
    path.write_text(
        '{"key": "k1", "expires": %s, "value": %s}' % (expires, json.dumps(_value())))
    cache = _cache(tmp_path)
    assert cache.get("k1") is None
    assert cache.snapshot()["entries"] == 0
    assert not path.exists()


def test_symlinked_record_is_not_followed(tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(
        {"key": "k1", "expires": NOW + 50, "value": _value("planted")}))
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    link = cache_dir / _record_name("k1")
    link.symlink_to(outside)
    cache = _cache(cache_dir)
    assert cache.get("k1") is None
    assert outside.exists()  # target untouched
    assert not link.exists()  # planted link discarded


def test_hardlinked_record_is_not_read(tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(
        {"key": "k1", "expires": NOW + 50, "value": _value("planted")}))
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    os.link(outside, cache_dir / _record_name("k1"))
    cache = _cache(cache_dir)
    assert cache.get("k1") is None
    assert outside.exists()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs mkfifo")
def test_fifo_record_does_not_block_startup(tmp_path):
    fifo = tmp_path / _record_name("k1")
    os.mkfifo(fifo)
    cache = _cache(tmp_path)  # must return, not hang on read
    assert cache.get("k1") is None
    assert not fifo.exists()


def test_filename_key_mismatch_is_discarded(tmp_path):
    # A record for k1 hiding under some other name must not poison k1.
    path = _write_record(tmp_path, "k1", NOW + 50, name="deadbeef.json")
    cache = _cache(tmp_path)
    assert cache.get("k1") is None
    assert not path.exists()


def test_oversized_record_is_discarded_without_loading(tmp_path):
    big = _value("x" * 100_000)
    path = _write_record(tmp_path, "big", NOW + 50, value=big)
    cache = _cache(tmp_path, max_bytes=1_000)
    assert cache.get("big") is None
    assert cache.snapshot()["bytes"] == 0
    assert not path.exists()


def test_many_records_load_is_bounded_and_keeps_newest(tmp_path):
    for i in range(50):
        path = _write_record(tmp_path, f"k{i}", NOW + 50, value=_value(f"v{i}"))
        os.utime(path, (NOW + i, NOW + i))
    cache = _cache(tmp_path, max_entries=3, max_bytes=10_000)
    snap = cache.snapshot()
    assert snap["entries"] == 3
    assert cache.get("k49") == _value("v49")
    assert cache.get("k48") == _value("v48")
    assert cache.get("k47") == _value("v47")
    assert cache.get("k0") is None
    # Excess record files are forgotten, not left to grow the directory.
    assert len(list(tmp_path.glob("*.json"))) == 3


def test_symlinked_cache_directory_is_refused(tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    _write_record(target, "k1", NOW + 50)
    link = tmp_path / "cache-link"
    link.symlink_to(target, target_is_directory=True)
    os.chmod(target, 0o755)
    cache = _cache(link)
    assert cache.get("k1") is None
    # The link target must not be chmodded through the symlink...
    assert (target.stat().st_mode & 0o777) == 0o755
    # ...nor emptied by clear(), nor written to by put().
    cache.clear()
    cache.put("k2", _value())
    assert (target / _record_name("k1")).exists()
    assert not (target / _record_name("k2")).exists()


def test_put_refuses_non_finite_body(tmp_path):
    cache = _cache(tmp_path)
    cache.put("k1", _value(math.nan))
    cache.put("k2", {"body": {"choices": [{"message": {"content": math.inf}}]}})
    assert cache.get("k1") is None
    assert cache.get("k2") is None
    assert list(tmp_path.glob("*.json")) == []


@pytest.mark.parametrize("bad_now", [math.nan, math.inf, -math.inf])
def test_non_finite_clock_neither_serves_nor_stores(tmp_path, bad_now):
    cache = ResponseCache(ttl_seconds=TTL, clock=lambda: NOW,
                          directory=str(tmp_path))
    cache.put("k1", _value())
    broken = ResponseCache(ttl_seconds=TTL, clock=lambda: bad_now,
                           directory=str(tmp_path))
    assert broken.get("k1") is None
    broken.put("k2", _value())
    assert broken.get("k2") is None
    # Nothing with a non-finite expiry was persisted for the next start.
    assert not (tmp_path / _record_name("k2")).exists()
    again = _cache(tmp_path)
    assert again.get("k1") == _value()
    assert again.get("k2") is None
