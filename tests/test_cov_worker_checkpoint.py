"""Behavioural coverage tests for megacook.worker_checkpoint edge paths.

Covers process-identity refusal branches, malformed ``/proc`` parsing, atomic
write failure cleanup, unreadable/quarantine failures, corrupt checkpoint
listing and terminal-checkpoint pruning.  No production code is patched;
fakes are limited to kernel/OS calls that cannot be provoked safely.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from megacook import worker_checkpoint as wc
from megacook.worker_checkpoint import CheckpointError, CheckpointStore


# --------------------------------------------------------------- validation helpers

def test_load_rejects_non_object_and_wrong_version_checkpoints(tmp_path):
    store = CheckpointStore(tmp_path / "cp")
    path = store.checkpoint_path("non-object")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(CheckpointError, match="not an object"):
        store.load("non-object")

    path.write_text(json.dumps({"version": 999, "job_id": "non-object"}),
                    encoding="utf-8")
    with pytest.raises(CheckpointError, match="unsupported checkpoint version 999"):
        store.load("non-object")


def test_proc_stat_rejects_invalid_pids():
    for pid in (0, -1, -99, True, False, None, "123", 1.5):
        assert wc._proc_stat(pid) is None
    assert wc.proc_start_time(0) is None


def test_proc_stat_parses_valid_and_ignores_malformed_proc_content(monkeypatch):
    class FakePath:
        raw = ""

        def __init__(self, path):
            self.path = path

        def read_text(self, encoding=None, errors=None):
            return type(self).raw

    monkeypatch.setattr(wc, "Path", FakePath)

    FakePath.raw = "123 (fake) S " + " ".join(["1"] * 18) + " 98765"
    assert wc._proc_stat(123) == ("S", 98765)

    # Too few fields after the command name -> IndexError on field 22.
    FakePath.raw = "123 (fake) S 1 2"
    assert wc._proc_stat(123) is None

    # Non-integer start time -> ValueError.
    FakePath.raw = "123 (fake) S " + " ".join(["1"] * 18) + " oops"
    assert wc._proc_stat(123) is None

    # No closing parenthesis at all.
    FakePath.raw = "garbage without a command name"
    assert wc._proc_stat(123) is None


# --------------------------------------------------------------- owner_alive

def test_owner_alive_rejects_invalid_owner_records():
    for owner in (None, "owner", [], {"pid": 0}, {"pid": -5}, {"pid": True},
                  {"pid": False}, {"pid": "1234"}):
        assert wc.owner_alive(owner) is False


@pytest.mark.parametrize("state", ["Z", "X", "x"])
def test_owner_alive_rejects_zombie_and_dead_states(monkeypatch, state):
    monkeypatch.setattr(wc, "_proc_stat", lambda pid: (state, 500))
    assert wc.owner_alive({"pid": 1234, "start": 500}) is False


def test_owner_alive_checks_recorded_start_type_and_value(monkeypatch):
    monkeypatch.setattr(wc, "_proc_stat", lambda pid: ("S", 500))
    assert wc.owner_alive({"pid": 1234, "start": 500}) is True
    assert wc.owner_alive({"pid": 1234, "start": 499}) is False
    # A malformed recorded start is refused; a missing one is trusted.
    assert wc.owner_alive({"pid": 1234, "start": "500"}) is False
    assert wc.owner_alive({"pid": 1234, "start": True}) is False
    assert wc.owner_alive({"pid": 1234}) is True


def test_owner_alive_without_proc_falls_back_to_kill(monkeypatch):
    monkeypatch.setattr(wc, "_proc_stat", lambda pid: None)
    owner = {"pid": 4242, "start": 500}

    def answer_with(exc):
        def fake_kill(pid, sig):
            if exc is not None:
                raise exc
        monkeypatch.setattr(wc.os, "kill", fake_kill)
        return wc.owner_alive(owner)

    assert answer_with(PermissionError("denied")) is True
    assert answer_with(ProcessLookupError("gone")) is False
    assert answer_with(OSError("einval")) is False
    assert answer_with(None) is True


# --------------------------------------------------------------- atomic write

def test_atomic_write_failure_leaves_no_temp_file(tmp_path):
    target = tmp_path / "sub" / "cp.json"
    target.parent.mkdir(parents=True)
    target.mkdir()  # replacing a directory with a file must fail
    with pytest.raises(OSError):
        wc._atomic_write(target, "checkpoint payload")
    assert target.is_dir()
    assert [p.name for p in target.parent.iterdir()] == ["cp.json"]


def test_atomic_write_failure_with_failing_unlink_still_raises(tmp_path, monkeypatch):
    target = tmp_path / "cp.json"
    target.mkdir()

    def blocked_unlink(path):
        raise OSError("unlink blocked")

    monkeypatch.setattr(wc.os, "unlink", blocked_unlink)
    # IsADirectoryError comes from os.replace; a masking cleanup OSError would not match.
    with pytest.raises(IsADirectoryError):
        wc._atomic_write(target, "checkpoint payload")
    # The original error is preserved even when the temp cleanup itself fails.
    leftovers = [p for p in tmp_path.iterdir() if p.name.startswith(".cp.json.")]
    assert len(leftovers) == 1 and leftovers[0].is_file()


def test_atomic_write_durable_succeeds_when_parent_fsync_is_unavailable(tmp_path, monkeypatch):
    target = tmp_path / "cp.json"
    real_open = wc.os.open

    def fake_open(path, *args, **kwargs):
        if str(path) == str(target.parent):
            raise PermissionError("directory fsync unsupported")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(wc.os, "open", fake_open)
    wc._atomic_write(target, '{"ok": true}', durable=True)
    assert target.read_text(encoding="utf-8") == '{"ok": true}'
    assert (target.stat().st_mode & 0o777) == 0o600


# --------------------------------------------------------------- store read/quarantine

def test_load_errors_when_checkpoint_path_is_a_directory(tmp_path):
    store = CheckpointStore(tmp_path / "cp")
    store.checkpoint_path("dir-job").mkdir(parents=True)
    with pytest.raises(CheckpointError, match="cannot read checkpoint"):
        store.load("dir-job")


def test_quarantine_missing_checkpoint_returns_none(tmp_path):
    store = CheckpointStore(tmp_path / "cp")
    assert store.quarantine("never-existed") is None


def test_quarantine_returns_none_when_quarantine_dir_cannot_be_created(tmp_path):
    store = CheckpointStore(tmp_path / "cp")
    store.save({"job_id": "blocked", "status": "running"})
    original = store.checkpoint_path("blocked")
    assert original.exists()
    # A regular file where the quarantine directory belongs makes the move fail.
    (store.root / wc.QUARANTINE_DIR).write_text("not a directory", encoding="utf-8")
    assert store.quarantine("blocked") is None
    assert original.exists()


# --------------------------------------------------------------- corrupt listing

def test_all_checkpoints_recovers_job_id_from_nested_job_spec(tmp_path):
    store = CheckpointStore(tmp_path / "cp")
    key = wc.checkpoint_key("nested-job")
    spec = store.root / f"{key}.job.json"
    spec.write_text(json.dumps({"job": {"id": "nested-job"}}), encoding="utf-8")
    cp = store.root / f"{key}.json"
    cp.write_text("{corrupt", encoding="utf-8")

    items = store.all_checkpoints()
    assert len(items) == 1
    rec = items[0]
    assert rec["job_id"] == "nested-job" and rec["status"] == "corrupt"
    assert "missing job_id" not in rec["error"]
    assert "quarantined" in rec["error"]
    assert not cp.exists() and Path(rec["corrupt_path"]).exists()


def test_job_id_from_spec_returns_none_for_unusable_specs(tmp_path):
    store = CheckpointStore(tmp_path / "cp")
    non_dict_key = wc.checkpoint_key("non-dict-spec")
    non_dict_cp = store.root / f"{non_dict_key}.json"
    non_dict_cp.write_text("{bad", encoding="utf-8")
    (store.root / f"{non_dict_key}.job.json").write_text("[]", encoding="utf-8")
    assert store._job_id_from_spec(non_dict_cp) is None

    bad_id_key = wc.checkpoint_key("bad-id-spec")
    bad_id_cp = store.root / f"{bad_id_key}.json"
    bad_id_cp.write_text("{bad", encoding="utf-8")
    (store.root / f"{bad_id_key}.job.json").write_text(
        json.dumps({"job": {"id": 5}}), encoding="utf-8")
    assert store._job_id_from_spec(bad_id_cp) is None

    no_spec_key = wc.checkpoint_key("no-spec")
    no_spec_cp = store.root / f"{no_spec_key}.json"
    no_spec_cp.write_text("{bad", encoding="utf-8")
    assert store._job_id_from_spec(no_spec_cp) is None


def test_all_checkpoints_quarantines_checkpoint_missing_job_id(tmp_path):
    store = CheckpointStore(tmp_path / "cp")
    store.save_job("m1", {"id": "m1"}, prompt="p")
    cp = store.checkpoint_path("m1")
    cp.write_text(json.dumps({"version": 1, "status": "running", "created_at": 5}),
                  encoding="utf-8")

    items = store.all_checkpoints()
    assert len(items) == 1
    rec = items[0]
    assert rec["job_id"] == "m1" and rec["status"] == "corrupt"
    assert "missing job_id" in rec["error"] and "quarantined" in rec["error"]
    assert not cp.exists() and Path(rec["corrupt_path"]).exists()


# --------------------------------------------------------------- prune

def test_prune_drops_oldest_terminal_checkpoints_and_keeps_running(tmp_path):
    store = CheckpointStore(tmp_path / "cp")
    terminal = [
        ("done0", "done", 0.0, False),
        ("done1", "failed", 1.0, True),
        ("done2", "done", 2.0, True),
        ("done3", "done", 3.0, True),
    ]
    for job_id, status, created, with_extras in terminal:
        store.save({"job_id": job_id, "status": status,
                    "created_at": created, "updated_at": created})
        if with_extras:
            store.save_job(job_id, {"id": job_id})
            store.events_path(job_id).write_text("{}\n", encoding="utf-8")
    store.save({"job_id": "run", "status": "running", "created_at": 0.5})

    assert store.prune(keep_terminal=2) == 2
    # Oldest two terminal jobs are gone, including their job spec and journal.
    for job_id in ("done0", "done1"):
        assert not store.checkpoint_path(job_id).exists()
        assert not store.job_path(job_id).exists()
        assert not store.events_path(job_id).exists()
    # Newer terminal jobs and the active job remain.
    for job_id in ("done2", "done3"):
        assert store.checkpoint_path(job_id).exists()
        assert store.job_path(job_id).exists()
        assert store.events_path(job_id).exists()
    assert store.checkpoint_path("run").exists()

    assert store.prune(keep_terminal=2) == 0
    # A negative keep count is rejected (#264), not silently clamped.
    with pytest.raises(ValueError, match="keep_terminal"):
        store.prune(keep_terminal=-3)
    assert store.prune(keep_terminal=0) == 2
    assert not store.checkpoint_path("done2").exists()
    assert not store.checkpoint_path("done3").exists()
    assert store.checkpoint_path("run").exists()
    assert store.prune() == 0
