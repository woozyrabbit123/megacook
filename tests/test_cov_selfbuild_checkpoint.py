"""Behavioural coverage for megacook.selfbuild.checkpoint edge paths.

Covers atomic-write failure cleanup, the best-effort directory fsync, corrupt and
malformed checkpoints, listing/sorting with unreadable files, request lookup and
event-history truncation.  Everything runs against tmp_path; nothing touches git,
the network or a model.
"""
import json

import pytest

from megacook.selfbuild import checkpoint
from megacook.selfbuild.checkpoint import (
    MAX_EVENTS,
    CheckpointError,
    JobStore,
)


def make_store(tmp_path):
    return JobStore(tmp_path / "state")


def test_atomic_write_failure_removes_temp_and_keeps_previous_checkpoint(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    job = store.create("Build the thing", now="2026-01-01T00:00:00Z")
    path = store.path(job["id"])
    before = path.read_text(encoding="utf-8")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint.os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        store.update(job, stage="prepared")

    assert path.read_text(encoding="utf-8") == before
    assert list(store.jobs_dir.glob("*.tmp")) == []


def test_atomic_write_still_raises_original_error_when_temp_unlink_fails(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    job = store.create("Build the thing", now="2026-01-01T00:00:00Z")

    def boom(src, dst):
        raise OSError("disk full")

    def unlink_boom(path):
        raise OSError("cannot unlink temp")

    monkeypatch.setattr(checkpoint.os, "replace", boom)
    monkeypatch.setattr(checkpoint.os, "unlink", unlink_boom)
    with pytest.raises(OSError, match="disk full"):
        store.update(job, stage="prepared")


def test_atomic_write_tolerates_directory_fsync_failure(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    job = store.create("Build the thing", now="2026-01-01T00:00:00Z")
    real_open = checkpoint.os.open

    def flaky_open(path, flags, *args, **kwargs):
        if flags == checkpoint.os.O_RDONLY and str(path) == str(store.jobs_dir):
            raise OSError("directory fsync unsupported")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(checkpoint.os, "open", flaky_open)
    updated = store.update(job, stage="built")

    assert updated["stage"] == "built"
    assert store.require(job["id"])["stage"] == "built"
    assert list(store.jobs_dir.glob("*.tmp")) == []


def test_load_corrupt_checkpoint_raises_checkpoint_error(tmp_path):
    store = make_store(tmp_path)
    bad = store.path("sb-corrupt")
    bad.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(CheckpointError, match="cannot read checkpoint"):
        store.load("sb-corrupt")

    unreadable = store.path("sb-dir")
    unreadable.mkdir()
    with pytest.raises(CheckpointError, match="cannot read checkpoint"):
        store.load("sb-dir")


def test_load_rejects_non_object_and_wrong_id_checkpoints(tmp_path):
    store = make_store(tmp_path)
    store.path("sb-list").write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(CheckpointError, match="is not a job for sb-list"):
        store.load("sb-list")

    store.path("sb-wrong").write_text(
        json.dumps({"id": "sb-other", "stage": "queued"}), encoding="utf-8")
    with pytest.raises(CheckpointError, match="is not a job for sb-wrong"):
        store.load("sb-wrong")


def test_all_skips_unreadable_files_and_sorts_by_created_at(tmp_path):
    store = make_store(tmp_path)
    late = store.create("Late job", now="2026-01-02T00:00:00Z")
    early = store.create("Early job", now="2026-01-01T00:00:00Z")
    store.path("sb-bad-json").write_text("nope", encoding="utf-8")
    store.path("sb-a-directory").mkdir()

    jobs = store.all()

    assert [j["id"] for j in jobs] == [early["id"], late["id"]]


def test_find_by_request_normalises_and_returns_none_when_absent(tmp_path):
    store = make_store(tmp_path)
    job = store.create("  Add a   mul(a, b) function  ", now="2026-01-01T00:00:00Z")

    found = store.find_by_request("Add a mul(a, b) function")
    assert found is not None and found["id"] == job["id"]
    assert store.find_by_request("something never requested") is None


def test_save_truncates_event_history_to_the_newest_events(tmp_path):
    store = make_store(tmp_path)
    job = store.create("Long-running job", now="2026-01-01T00:00:00Z")
    job["events"] = [{"ts": "t", "kind": "step", "n": i} for i in range(MAX_EVENTS + 7)]

    store.save(job, now="2026-01-02T00:00:00Z")

    loaded = store.require(job["id"])
    assert len(loaded["events"]) == MAX_EVENTS
    assert loaded["events"][0]["n"] == 7
    assert loaded["events"][-1]["n"] == MAX_EVENTS + 6
    assert loaded["updated_at"] == "2026-01-02T00:00:00Z"
