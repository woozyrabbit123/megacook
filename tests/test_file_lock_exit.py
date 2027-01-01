"""Regression: _ReentrantFileLock must release its RLock even when unlock fails.

If fcntl.flock(LOCK_UN) or the file close raises inside __exit__, the old code
skipped self._rlock.release(), leaving every other thread waiting on the lock
blocked forever.  The RLock release belongs in a finally.
"""
from __future__ import annotations

import threading

import pytest

from megacook import opencode_workers as ocw


def _holds_after_exit(tmp_path, monkeypatch):
    """Run a failing unlock in this thread; return whether the lock is free."""
    lock = ocw._file_lock(tmp_path / "q.lock")
    real_flock = ocw.fcntl.flock

    def failing_unlock(fh, op):
        if op == ocw.fcntl.LOCK_UN:
            raise OSError("unlock failed")
        return real_flock(fh, op)

    monkeypatch.setattr(ocw.fcntl, "flock", failing_unlock)
    try:
        with pytest.raises(OSError, match="unlock failed"):
            with lock:
                pass
    finally:
        monkeypatch.setattr(ocw.fcntl, "flock", real_flock)

    got = []

    def other():
        with lock:
            got.append(True)

    t = threading.Thread(target=other, daemon=True)
    t.start()
    t.join(2.0)
    return got == [True]


def test_lock_released_when_unlock_raises(tmp_path, monkeypatch):
    assert _holds_after_exit(tmp_path, monkeypatch), (
        "RLock stayed held after __exit__ raised: another thread blocks forever"
    )


def test_reentrant_acquire_still_works(tmp_path):
    lock = ocw._file_lock(tmp_path / "q.lock")
    seen = []
    with lock:
        with lock:
            seen.append(lock._depth)
    assert seen == [2]
    assert lock._depth == 0
    assert lock._fh is None
