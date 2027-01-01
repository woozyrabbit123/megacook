"""Fail-closed tests for megacook.selfbuild.checkpoint.

The checkpoint is the resume/PR-dedup source of truth: job ids must never
traverse out of jobs/, invalid states must not persist, planted/corrupt
files must not be adopted, and an id collision must be loud. Tmp dirs
only; no git/network/model.
"""
import json
import math
import os

import pytest

from megacook.selfbuild.checkpoint import CheckpointError, JobStore, new_job


def make_store(tmp_path):
    return JobStore(tmp_path / "state")


BAD_IDS = ["../escape", "../../x", "/abs/path", "a/b", "a\\b", "", ".", "..",
           "sb-../escape", "sb-a.json", "sb a", "sb-a\x00b", "x" * 200,
           None, 123, b"sb-abc", ["sb-abc"]]


@pytest.mark.parametrize("bad_id", BAD_IDS)
def test_traversal_and_malformed_ids_refused_everywhere(tmp_path, bad_id):
    store = make_store(tmp_path)
    with pytest.raises(CheckpointError):
        store.path(bad_id)
    with pytest.raises(CheckpointError):
        store.load(bad_id)
    job = new_job("Build the thing")
    job["id"] = bad_id
    with pytest.raises(CheckpointError):
        store.save(job)
    # Nothing escaped jobs/ (or was written at all outside it).
    assert not (tmp_path / "escape.json").exists()
    assert not (store.root / "escape.json").exists()
    assert list(store.jobs_dir.glob("*.json")) == []


def test_minted_and_legacy_safe_ids_still_work(tmp_path):
    store = make_store(tmp_path)
    job = store.create("Build the thing")
    assert store.load(job["id"])["request"] == "Build the thing"
    legacy = new_job("Legacy job")
    legacy["id"] = "sb-legacy_1"
    store.save(legacy)
    assert store.load("sb-legacy_1")["id"] == "sb-legacy_1"


@pytest.mark.parametrize("field,value", [
    ("stage", "bogus"), ("stage", None), ("stage", 3),
    ("status", "bogus"), ("status", None), ("status", "DONE"),
    ("request", ""), ("request", None), ("request", 42),
    ("rounds", -1), ("rounds", True), ("rounds", 1.5), ("rounds", "2"),
    ("max_rounds", -1), ("max_rounds", False),
    ("events", "nope"), ("events", [42]),
    ("pushed", "yes"),
])
def test_save_refuses_invalid_state_and_writes_nothing(tmp_path, field, value):
    store = make_store(tmp_path)
    job = store.create("Build the thing")
    before = store.path(job["id"]).read_bytes()
    job[field] = value
    with pytest.raises(CheckpointError):
        store.save(job)
    assert store.path(job["id"]).read_bytes() == before


def test_save_refuses_nan_and_unserialisable_without_touching_file(tmp_path):
    store = make_store(tmp_path)
    job = store.create("Build the thing")
    before = store.path(job["id"]).read_bytes()
    for poison in (math.nan, math.inf, -math.inf, object(), {1: "int key"}):
        job["result"] = poison
        with pytest.raises(CheckpointError):
            store.save(job)
        assert store.path(job["id"]).read_bytes() == before
    job["result"] = {"nested": [math.nan]}
    with pytest.raises(CheckpointError):
        store.save(job)
    assert store.path(job["id"]).read_bytes() == before


def test_update_cannot_change_id(tmp_path):
    store = make_store(tmp_path)
    job = store.create("Build the thing")
    with pytest.raises(CheckpointError):
        store.update(job, id="sb-other")
    assert store.load(job["id"])["id"] == job["id"]
    assert store.load("sb-other") is None


def test_event_cannot_forge_ts_or_kind_and_validates_kind(tmp_path):
    store = make_store(tmp_path)
    job = store.create("Build the thing")
    with pytest.raises(CheckpointError):
        store.event(job, "step", ts="1970-01-01T00:00:00Z")
    with pytest.raises(TypeError):  # kind cannot be forged via kwargs at all
        store.event(job, "step", kind="done")
    with pytest.raises(CheckpointError):
        store.event(job, "")
    with pytest.raises(CheckpointError):
        store.event(job, "step", score=math.nan)
    store.event(job, "step", n=1)
    loaded = store.load(job["id"])
    assert loaded["events"][-1]["kind"] == "step"
    assert loaded["events"][-1]["n"] == 1


def _plant(store, job_id, text):
    path = store.jobs_dir / f"{job_id}.json"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_refuses_duplicate_keys_and_nonfinite_constants(tmp_path):
    store = make_store(tmp_path)
    job = new_job("Build the thing")
    text = json.dumps(job)
    dup = text[:-1] + ', "status": "done"}'
    _plant(store, job["id"], dup)
    with pytest.raises(CheckpointError):
        store.load(job["id"])
    for const in ("NaN", "Infinity", "-Infinity"):
        bad = dict(job, result=const)
        _plant(store, job["id"], json.dumps(bad).replace(f'"{const}"', const))
        with pytest.raises(CheckpointError):
            store.load(job["id"])


def test_load_refuses_unknown_status_and_bad_types(tmp_path):
    store = make_store(tmp_path)
    job = new_job("Build the thing")
    for field, value in [("status", "bogus"), ("request", ""), ("rounds", -1),
                         ("events", "nope")]:
        _plant(store, job["id"], json.dumps(dict(job, **{field: value})))
        with pytest.raises(CheckpointError):
            store.load(job["id"])


def test_load_refuses_symlink_fifo_oversized_and_non_utf8(tmp_path):
    store = make_store(tmp_path)
    job = store.create("Build the thing")
    target = tmp_path / "elsewhere.json"
    target.write_text(json.dumps(job), encoding="utf-8")
    path = store.path(job["id"])
    path.unlink()
    path.symlink_to(target)
    with pytest.raises(CheckpointError):
        store.load(job["id"])

    path.unlink()
    os.mkfifo(path)
    with pytest.raises(CheckpointError):
        store.load(job["id"])

    path.unlink()
    path.write_bytes(b'{"id": "' + job["id"].encode() + b'", "x": "' + b"y" * 9_000_000 + b'"}')
    with pytest.raises(CheckpointError):
        store.load(job["id"])

    path.write_bytes(b"\xff\xfe not utf-8")
    with pytest.raises(CheckpointError):
        store.load(job["id"])


def test_create_collision_with_different_request_is_loud(tmp_path):
    store = make_store(tmp_path)
    job = store.create("Build the thing")
    # Simulate a 40-bit id collision / planted checkpoint: same id,
    # different request. create() must not adopt the other job.
    planted = dict(job, request="A completely different request", status="done")
    _plant(store, job["id"], json.dumps(planted))
    with pytest.raises(CheckpointError):
        store.create("Build the thing")


def test_create_same_request_returns_existing_resume_unchanged(tmp_path):
    store = make_store(tmp_path)
    job = store.create("Build the thing")
    store.update(job, stage="built")
    again = store.create("  Build   the thing ")
    assert again["id"] == job["id"]
    assert again["stage"] == "built"


def test_all_skips_planted_invalid_and_never_follows_symlinks(tmp_path):
    store = make_store(tmp_path)
    good = store.create("Good job")
    bad = new_job("Bad job")
    _plant(store, bad["id"], json.dumps(dict(bad, status="bogus")))
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(new_job("Outside job")), encoding="utf-8")
    (store.jobs_dir / "sb-linked.json").symlink_to(outside)
    (store.jobs_dir / "not-a-job.json").write_text("{}", encoding="utf-8")
    assert [j["id"] for j in store.all()] == [good["id"]]
    assert [j["id"] for j in store.active()] == [good["id"]]


def test_symlinked_jobs_dir_refused(tmp_path):
    root = tmp_path / "state"
    root.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (root / "jobs").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(CheckpointError):
        JobStore(root)


def test_round_trip_well_formed_job_unchanged(tmp_path):
    store = make_store(tmp_path)
    job = store.create("Build the thing", repo="/r", base="main", base_branch="main")
    store.event(job, "prepared", worktree="/tmp/wt")
    store.update(job, stage="prepared", rounds=1, pushed=False)
    loaded = store.require(job["id"])
    assert loaded["stage"] == "prepared"
    assert loaded["rounds"] == 1
    assert loaded["events"][-1]["kind"] == "prepared"
    assert store.find_by_request("Build the thing")["id"] == job["id"]
    assert store.load("sb-absent") is None
