"""Schema validation: malformed checkpoints quarantine, never crash recovery."""
from __future__ import annotations

import json
import math

import pytest

from megacook.worker_checkpoint import CheckpointError, CheckpointStore


def _record(job_id="job-1", **overrides):
    rec = {
        "version": 1, "job_id": job_id, "status": "running",
        "prompt_sha256": "abc", "model": "m", "workdir": "/tmp/w",
        "session_id": "ses_1", "steps": 2,
        "tokens": {"total": 3, "input": 1, "output": 2},
        "attempt_index": 0, "attempts": [{"model": "m"}],
        "resume_count": 0, "resumed": False,
        "owner": {"pid": 123, "start": 456, "instance": "inst"},
        "child_pid": None, "child_start": None,
        "created_at": 100.0, "updated_at": 101.0, "heartbeat_at": 101.0,
        "answer": None, "record": None, "error": None,
    }
    rec.update(overrides)
    return rec


def _write(store, rec, job_id="job-1"):
    store.save_job(job_id, {"id": job_id, "prompt": "do it"}, prompt="do it")
    path = store.checkpoint_path(job_id)
    path.write_text(json.dumps(rec), encoding="utf-8")
    return path


MALFORMED = [
    {"version": True}, {"version": 1.0}, {"version": "1"},
    {"status": "garbage"}, {"status": "corrupt"}, {"status": None},
    {"created_at": "soon"}, {"created_at": {}}, {"created_at": []},
    {"created_at": math.nan}, {"created_at": math.inf},
    {"created_at": -1}, {"created_at": True},
    {"updated_at": "later"}, {"heartbeat_at": math.nan},
    {"steps": -1}, {"steps": 1.5}, {"steps": True}, {"steps": "2"},
    {"attempt_index": -1}, {"attempt_index": 0.5},
    {"resume_count": -2}, {"resume_count": False},
    {"attempts": {}}, {"attempts": "x"}, {"attempts": [42]},
    {"tokens": []}, {"tokens": {"total": -1}}, {"tokens": {"total": True}},
    {"tokens": {"total": math.nan}}, {"tokens": {"total": "3"}},
    {"owner": "me"}, {"owner": {"pid": "123"}}, {"owner": {"pid": 0}},
    {"owner": {"pid": True}}, {"owner": {"pid": 1, "start": "x"}},
    {"owner": {"pid": 1, "start": True}}, {"owner": {"instance": 5}},
    {"child_pid": "9"}, {"child_pid": 0}, {"child_pid": True},
    {"child_start": -1}, {"child_start": "x"},
    {"job_id": "other-job"}, {"job_id": 5}, {"job_id": ""},
    {"session_id": 5}, {"resumed": "yes"}, {"record": []}, {"error": 5},
]


@pytest.mark.parametrize("mutation", MALFORMED)
def test_malformed_checkpoint_quarantines_instead_of_crashing(tmp_path, mutation):
    store = CheckpointStore(tmp_path / "cp")
    path = _write(store, _record(**mutation))

    items = store.all_checkpoints()
    assert len(items) == 1
    assert items[0]["status"] == "corrupt"
    assert items[0]["job_id"] == "job-1"
    assert not path.exists()  # moved to quarantine
    # Callers that used to crash on the malformed fields now complete.
    assert store.summary()["total"] == 0
    assert store.prune(keep_terminal=0) == 0


@pytest.mark.parametrize("mutation", [
    {"created_at": "soon"}, {"created_at": math.nan}, {"status": "garbage"},
])
def test_summary_and_prune_survive_malformed_record_directly(tmp_path, mutation):
    store = CheckpointStore(tmp_path / "cp")
    _write(store, _record(**mutation))
    assert store.summary()["total"] == 0

    store2 = CheckpointStore(tmp_path / "cp2")
    _write(store2, _record(**mutation))
    assert store2.prune(keep_terminal=0) == 0


def test_missing_status_and_job_id_quarantine(tmp_path):
    for drop in ("status", "job_id"):
        store = CheckpointStore(tmp_path / drop)
        rec = _record()
        del rec[drop]
        _write(store, rec)
        items = store.all_checkpoints()
        assert [i["status"] for i in items] == ["corrupt"]


def test_claim_on_unknown_status_fails_loudly_via_quarantine(tmp_path):
    store = CheckpointStore(tmp_path / "cp")
    path = _write(store, _record(status="garbage"))
    with pytest.raises(CheckpointError):
        store.claim({"id": "job-1"}, {"pid": 1, "start": 2, "instance": "i"})
    assert not path.exists()  # quarantined, not wedged/resumed in place


def test_load_rejects_mismatched_job_id(tmp_path):
    store = CheckpointStore(tmp_path / "cp")
    _write(store, _record(job_id="other-job"))
    with pytest.raises(CheckpointError, match="job_id"):
        store.load("job-1")
    with pytest.raises(CheckpointError):
        store.load_or_none("job-1")


def test_corrupt_job_spec_fails_loudly_and_is_not_overwritten(tmp_path):
    store = CheckpointStore(tmp_path / "cp")
    spec = store.job_path("job-1")
    spec.write_text("{corrupt", encoding="utf-8")

    with pytest.raises(CheckpointError):
        store.load_job("job-1")
    with pytest.raises(CheckpointError):
        store.save_job("job-1", {"id": "job-1"}, prompt="new")
    assert spec.read_text(encoding="utf-8") == "{corrupt"
    with pytest.raises(CheckpointError):
        store.claim({"id": "job-1"}, {"pid": 1, "start": 2, "instance": "i"})
    assert spec.read_text(encoding="utf-8") == "{corrupt"
    assert not store.checkpoint_path("job-1").exists()


def test_non_object_job_spec_is_corrupt_not_missing(tmp_path):
    store = CheckpointStore(tmp_path / "cp")
    store.job_path("job-1").write_text("[]", encoding="utf-8")
    with pytest.raises(CheckpointError):
        store.load_job("job-1")


def test_missing_job_spec_still_returns_none_and_saves(tmp_path):
    store = CheckpointStore(tmp_path / "cp")
    assert store.load_job("job-1") is None
    store.save_job("job-1", {"id": "job-1", "accessToken": "nope"}, prompt="p")
    loaded = store.load_job("job-1")
    assert loaded["prompt"] == "p"
    assert "accessToken" not in loaded["job"]  # #239 secret sanitisation


@pytest.mark.parametrize("bad", [-1, True, 1.5, 2.0, "2", math.nan, math.inf, None])
def test_prune_rejects_invalid_keep_terminal(tmp_path, bad):
    store = CheckpointStore(tmp_path / "cp")
    with pytest.raises(ValueError, match="keep_terminal"):
        store.prune(keep_terminal=bad)


@pytest.mark.parametrize("status", ["claimed", "running", "resumable", "done", "failed"])
def test_well_formed_records_round_trip(tmp_path, status):
    store = CheckpointStore(tmp_path / "cp")
    rec = _record(status=status, owner=None, tokens={"total": 1.5})
    _write(store, rec)
    assert store.load("job-1") == rec
    assert store.all_checkpoints() == [rec]
