"""Concurrent reservers must stay serialised (at-most-once, #310/#330).

Parallel workers (alert, heartbeat, consult) share one sendguard store,
each constructing a fresh KeyStore per reserve. If the validation fd is
closed after BEGIN IMMEDIATE, Linux releases the process's POSIX fcntl
locks on the file -- including sqlite's -- so reservers run
unserialised: reserves report success but are not persisted, and a
retry of the same key is accepted again (duplicate external send).

Barrier-started forked processes reserve at the same instant; every
reported win must be persisted, with no spurious I/O errors.
"""
import multiprocessing
import os
import sqlite3

from megacook.sendguard import KeyStore, SendGuardError

PROCS = 8
DISTINCT_TRIALS = 5
SAME_TRIALS = 3


def _reserve_worker(store_path, key, result_path, barrier):
    try:
        barrier.wait(timeout=30)
        KeyStore(store_path).reserve(key)
        outcome = "win"
    except SendGuardError as e:
        outcome = "duplicate" if "already used" in str(e) else f"refused:{e}"
    except BaseException as e:  # noqa: BLE001 - report, parent asserts
        outcome = f"error:{type(e).__name__}:{e}"
    fd = os.open(result_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    try:
        os.write(fd, outcome.encode())
    finally:
        os.close(fd)
    os._exit(0)


def _concurrent_reserves(tmp_path, trial, keys):
    store_path = tmp_path / f"keys-{trial}.sqlite3"
    KeyStore(store_path)  # create schema before the race
    ctx = multiprocessing.get_context("fork")
    barrier = ctx.Barrier(len(keys))
    procs = []
    result_paths = []
    for i, key in enumerate(keys):
        result_path = tmp_path / f"result-{trial}-{i}.txt"
        result_paths.append(result_path)
        proc = ctx.Process(
            target=_reserve_worker,
            args=(str(store_path), key, str(result_path), barrier),
        )
        proc.start()
        procs.append(proc)
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0, f"worker exitcode {proc.exitcode}"
    outcomes = [p.read_text(encoding="utf-8") for p in result_paths]
    with sqlite3.connect(store_path) as db:
        persisted = {row[0] for row in db.execute("SELECT key FROM sent_keys")}
    return outcomes, persisted


def test_concurrent_distinct_keys_all_wins_persisted(tmp_path):
    for trial in range(DISTINCT_TRIALS):
        keys = [f"distinct-{trial}-{i}" for i in range(PROCS)]
        outcomes, persisted = _concurrent_reserves(tmp_path, f"d{trial}", keys)
        assert outcomes == ["win"] * PROCS, f"trial {trial}: {outcomes}"
        assert persisted == set(keys), (
            f"trial {trial}: reported wins not persisted: "
            f"missing {sorted(set(keys) - persisted)}"
        )


def test_concurrent_same_key_one_win_rest_duplicate(tmp_path):
    for trial in range(SAME_TRIALS):
        keys = [f"same-{trial}"] * PROCS
        outcomes, persisted = _concurrent_reserves(tmp_path, f"s{trial}", keys)
        assert outcomes.count("win") == 1, f"trial {trial}: {outcomes}"
        assert outcomes.count("duplicate") == PROCS - 1, (
            f"trial {trial}: {outcomes}"
        )
        assert persisted == {f"same-{trial}"}
