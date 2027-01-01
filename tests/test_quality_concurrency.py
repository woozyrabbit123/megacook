"""QualityStore concurrency: concurrent writers must not lose updates.

The store is written from more than one place at once in normal use: the
server creates a fresh ``QualityStore`` per live-outcome record
(``megacook/server.py``) on a threaded HTTP server, while ``megacook eval
run`` (``megacook/cli.py``) records scores and completion markers from a
separate process.  Every writer must therefore merge with what is on disk
instead of overwriting it with a stale in-memory snapshot; losing a
completion marker makes a resumed eval re-spend free quota.  (Corrupt /
planted ``quality.json`` handling is issue #327, deliberately not here.)
"""
import json
import os
import threading

import pytest

from megacook.quality import QualityStore

A = "openrouter/example/a:free"
B = "openrouter/example/b:free"


def _samples(path, model):
    return QualityStore(path).summary(model, "code")["samples"]


def test_interleaved_instances_do_not_lose_each_others_records(tmp_path):
    path = tmp_path / "quality.json"
    first = QualityStore(path)
    second = QualityStore(path)
    # Both instances snapshot the (empty) store, as two server threads or an
    # eval process plus the server would, then each records one outcome.
    first.summary(A, "code")
    second.summary(B, "code")
    first.record(A, "code", 1.0, source="live")
    second.record(B, "code", 0.0, source="live")
    assert _samples(path, A) == 1
    assert _samples(path, B) == 1


def test_record_does_not_drop_completion_marker_written_meanwhile(tmp_path):
    path = tmp_path / "quality.json"
    eval_store = QualityStore(path)
    live_store = QualityStore(path)
    eval_store.is_completed("set|model|case")
    live_store.summary(A, "code")
    eval_store.mark_completed("set|model|case", "passed", model=A,
                              case_id="case", category="code")
    live_store.record(A, "code", 1.0, source="live")
    # Losing the marker makes a resumed eval re-spend a call on this case.
    assert QualityStore(path).is_completed("set|model|case")
    assert _samples(path, A) == 1


def test_summary_sees_records_written_by_another_instance(tmp_path):
    path = tmp_path / "quality.json"
    reader = QualityStore(path)
    assert reader.summary(A, "code")["samples"] == 0
    QualityStore(path).record(A, "code", 1.0, source="live")
    assert reader.summary(A, "code")["samples"] == 1
    assert not reader.is_completed("k")
    QualityStore(path).mark_completed("k", "passed", model=A, case_id="c",
                                      category="code")
    assert reader.is_completed("k")


def test_concurrent_fresh_instances_all_records_survive(tmp_path):
    path = tmp_path / "quality.json"
    barrier = threading.Barrier(4)
    errors = []

    def worker(n):
        try:
            barrier.wait(timeout=10)
            for i in range(10):
                # Fresh instance per record, mirroring server.py.
                QualityStore(path).record(A, "code", 1.0, source="live",
                                          case_id=f"w{n}-{i}")
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors
    assert _samples(path, A) == 40


def test_planted_symlink_lock_fails_closed(tmp_path):
    path = tmp_path / "quality.json"
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n", encoding="utf-8")
    os.chmod(victim, 0o644)
    (tmp_path / "quality.json.lock").symlink_to(victim)
    with pytest.raises(OSError):
        QualityStore(path).record(A, "code", 1.0, source="live")
    assert victim.read_text(encoding="utf-8") == "keep me\n"
    assert not path.exists()


def test_store_file_stays_private_and_valid_after_concurrent_writes(tmp_path):
    path = tmp_path / "quality.json"
    QualityStore(path).record(A, "code", 1.0, source="live")
    QualityStore(path).record(B, "code", 0.5, source="live")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert set(data["scores"]) == {A, B}
    assert os.stat(path).st_mode & 0o777 == 0o600
