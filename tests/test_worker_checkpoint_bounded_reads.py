"""Planted checkpoint/spec files must fail closed, never be trusted or block.

Regression tests for #320: reads were unbounded ``read_text()`` + plain
``json.loads`` (symlink followed, FIFO blocks forever, duplicate keys and
NaN silently accepted, missing spec ``job_id`` accepted) and
``sanitize_job_spec`` recursed without a bound (raw ``RecursionError``).
"""
from __future__ import annotations

import json
import os

import pytest

from megacook import worker_checkpoint as wc
from megacook.worker_checkpoint import CheckpointError, CheckpointStore


def _store(tmp_path):
    return CheckpointStore(tmp_path / "cp")


def _record(job_id="j1", **extra):
    return {"version": 1, "job_id": job_id, "status": "running",
            "created_at": 1, **extra}


def test_symlinked_checkpoint_is_refused(tmp_path):
    store = _store(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_record()))
    store.checkpoint_path("j1").symlink_to(outside)
    with pytest.raises(CheckpointError):
        store.load("j1")


def test_hardlinked_checkpoint_is_refused(tmp_path):
    store = _store(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_record()))
    os.link(outside, store.checkpoint_path("j1"))
    with pytest.raises(CheckpointError):
        store.load("j1")


def test_fifo_checkpoint_does_not_block_and_is_refused(tmp_path):
    store = _store(tmp_path)
    os.mkfifo(store.checkpoint_path("j1"))
    with pytest.raises(CheckpointError):
        store.load("j1")


def test_directory_checkpoint_is_refused(tmp_path):
    store = _store(tmp_path)
    store.checkpoint_path("j1").mkdir()
    with pytest.raises(CheckpointError):
        store.load("j1")


@pytest.mark.parametrize("raw", [
    # duplicate key: last-wins must not silently flip the status
    b'{"version":1,"job_id":"j1","status":"done","status":"running"}',
    b'{"version":1,"job_id":"j1","status":"running","x":NaN}',
    b'{"version":1,"job_id":"j1","status":"running","x":Infinity}',
    b'{"version":1,"job_id":"j1","status":"running","x":-Infinity}',
    b'{"version":1,"job_id":"j1","status":"running","x":"\xff"}',
    b'{"version":1,"job_id":"j1","status":"running","nested":{"a":1,"a":2}}',
])
def test_strict_json_checkpoint_is_corrupt(tmp_path, raw):
    store = _store(tmp_path)
    store.checkpoint_path("j1").write_bytes(raw)
    with pytest.raises(CheckpointError):
        store.load("j1")


def test_oversized_checkpoint_is_refused(tmp_path):
    store = _store(tmp_path)
    pad = "x" * (wc.MAX_CHECKPOINT_BYTES + 1)
    store.checkpoint_path("j1").write_text(json.dumps(_record(answer=pad)))
    with pytest.raises(CheckpointError):
        store.load("j1")


def test_checkpoint_exactly_at_cap_loads(tmp_path):
    store = _store(tmp_path)
    base = json.dumps(_record(answer=""))
    pad = "x" * (wc.MAX_CHECKPOINT_BYTES - len(base))
    text = json.dumps(_record(answer=pad))
    assert len(text.encode()) == wc.MAX_CHECKPOINT_BYTES
    store.checkpoint_path("j1").write_text(text)
    assert store.load("j1")["job_id"] == "j1"


def test_all_checkpoints_quarantines_planted_symlink(tmp_path):
    store = _store(tmp_path)
    store.save(_record("good", status="done"))
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_record("evil")))
    # plant under evil's real filename so only the link is wrong
    store.checkpoint_path("evil").symlink_to(outside)
    items = store.all_checkpoints()
    assert [c["job_id"] for c in items] == ["good"]
    assert not store.checkpoint_path("evil").exists()
    assert outside.exists()  # target untouched


def test_symlinked_job_spec_is_refused(tmp_path):
    store = _store(tmp_path)
    outside = tmp_path / "spec.json"
    outside.write_text(json.dumps(
        {"job_id": "j1", "job": {"id": "j1"}, "prompt": "p"}))
    store.job_path("j1").symlink_to(outside)
    with pytest.raises(CheckpointError):
        store.load_job("j1")


def test_fifo_job_spec_does_not_block_and_is_refused(tmp_path):
    store = _store(tmp_path)
    os.mkfifo(store.job_path("j1"))
    with pytest.raises(CheckpointError):
        store.load_job("j1")


@pytest.mark.parametrize("spec", [
    {"job": {"id": "other"}, "prompt": "p"},                 # no job_id
    {"job_id": None, "job": {"id": "j1"}, "prompt": "p"},
    {"job_id": "other", "job": {"id": "other"}, "prompt": "p"},
    {"job_id": "j1", "job": "not-an-object", "prompt": "p"},
    {"job_id": "j1", "job": {"id": "j1"}, "prompt": 42},
    {"job_id": "j1", "prompt": "p"},                          # no job
])
def test_malformed_job_spec_is_corrupt(tmp_path, spec):
    store = _store(tmp_path)
    store.job_path("j1").write_text(json.dumps(spec))
    with pytest.raises(CheckpointError):
        store.load_job("j1")


@pytest.mark.parametrize("raw", [
    b'{"job_id":"j1","job_id":"j1","job":{"id":"j1"},"prompt":"p"}',
    b'{"job_id":"j1","job":{"id":"j1"},"prompt":"p","x":NaN}',
    b'{"job_id":"j1","job":{"id":"j1"},"prompt":"\xff"}',
])
def test_strict_json_job_spec_is_corrupt(tmp_path, raw):
    store = _store(tmp_path)
    store.job_path("j1").write_bytes(raw)
    with pytest.raises(CheckpointError):
        store.load_job("j1")


def test_oversized_job_spec_is_refused(tmp_path):
    store = _store(tmp_path)
    pad = "x" * (wc.MAX_CHECKPOINT_BYTES + 1)
    store.job_path("j1").write_text(json.dumps(
        {"job_id": "j1", "job": {"id": "j1"}, "prompt": pad}))
    with pytest.raises(CheckpointError):
        store.load_job("j1")


def test_sanitize_deep_spec_fails_closed():
    deep = {}
    cur = deep
    for _ in range(500):
        cur["a"] = {}
        cur = cur["a"]
    with pytest.raises(CheckpointError):
        wc.sanitize_job_spec(deep)


def test_sanitize_cyclic_spec_fails_closed():
    # RecursionError is converted so a failure on unpatched code is a clean
    # assertion, not a thousand-frame traceback.
    for spec in ({"id": "j1"}, {"items": []}):
        if "id" in spec:
            spec["self"] = spec
        else:
            spec["items"].append(spec["items"])
        try:
            wc.sanitize_job_spec(spec)
        except CheckpointError:
            continue
        except RecursionError:
            raise AssertionError("cyclic spec raised RecursionError")
        raise AssertionError("cyclic spec was accepted")


def test_sanitize_wide_spec_fails_closed():
    wide = {"items": [{"i": i} for i in range(100_000)]}
    with pytest.raises(CheckpointError):
        wc.sanitize_job_spec(wide)


def test_sanitize_legit_spec_still_strips_secrets():
    spec = {"id": "j1", "prompt": "p",
            "nested": {"accessToken": "nope", "keep": [1, {"api_key": "x", "v": 2}]}}
    assert wc.sanitize_job_spec(spec) == {
        "id": "j1", "prompt": "p", "nested": {"keep": [1, {"v": 2}]}}


def test_round_trip_unchanged(tmp_path):
    store = _store(tmp_path)
    store.save_job("j1", {"id": "j1", "prompt": "do it"}, prompt="do it")
    assert store.load_job("j1")["prompt"] == "do it"
    store.save(_record("j1", status="done", answer="ok"))
    assert store.load("j1")["answer"] == "ok"
    assert store.summary()["done"] == 1
    assert store.load("missing") is None
    assert store.load_job("missing") is None


def test_all_checkpoints_ignores_spec_naming_another_job(tmp_path):
    store = _store(tmp_path)
    # corrupt checkpoint for j1, but its spec file names a different job:
    # recovery must not synthesise a corrupt entry for that other job.
    store.checkpoint_path("j1").write_text("{corrupt")
    store.job_path("j1").write_text(json.dumps(
        {"job_id": "victim", "job": {"id": "victim"}, "prompt": "p"}))
    assert store.all_checkpoints() == []


def test_sanitize_shared_subobject_is_not_a_cycle():
    shared = {"v": 1}
    assert wc.sanitize_job_spec({"a": shared, "b": shared}) == {
        "a": {"v": 1}, "b": {"v": 1}}


def test_deeply_nested_json_checkpoint_is_corrupt_not_crash(tmp_path):
    store = _store(tmp_path)
    raw = b'{"version":1,"job_id":"j1","status":"running","x":' \
        + b"[" * 500 + b"]" * 500 + b"}"
    store.checkpoint_path("j1").write_bytes(raw)
    try:
        store.load("j1")
    except CheckpointError:
        pass
    except RecursionError:
        raise AssertionError("deep JSON raised RecursionError")
    else:
        raise AssertionError("deep JSON was accepted")
    # all_checkpoints quarantines it instead of crashing recovery
    assert store.all_checkpoints() == []


# --- Milk review #357: writer must not emit what the reader rejects -----

@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 10 ** 100])
def test_claim_rejects_unpersistable_job_values(tmp_path, bad):
    store = _store(tmp_path)
    with pytest.raises(CheckpointError):
        store.claim({"id": "j1", "x": bad}, {"pid": 1})
    # Nothing wedged on disk: a clean claim still works afterwards.
    store.claim({"id": "j1", "x": 1}, {"pid": 1})
    assert store.load_job("j1")["job"]["x"] == 1


@pytest.mark.parametrize("bad", [float("nan"), float("-inf"), 10 ** 65])
def test_save_rejects_unpersistable_record_values(tmp_path, bad):
    store = _store(tmp_path)
    with pytest.raises(CheckpointError):
        store.save(_record(status="done", record={"x": bad}))
    store.save(_record(status="done", record={"x": 1}))
    assert store.load("j1")["record"]["x"] == 1


def test_deep_job_spec_round_trips_or_refuses_at_write(tmp_path):
    store = _store(tmp_path)
    job = {"id": "j1"}
    nested = job
    for _ in range(99):
        nested["n"] = {}
        nested = nested["n"]
    try:
        store.save_job("j1", job)
    except CheckpointError:
        return  # refused at write: acceptable, never wedged
    assert store.load_job("j1") is not None  # written => readable


def test_error_messages_do_not_echo_planted_values(tmp_path):
    store = _store(tmp_path)
    big_key = "k" * 100_000
    path = store.checkpoint_path("j1")
    path.write_text('{"%s": 1, "%s": 2}' % (big_key, big_key))
    with pytest.raises(CheckpointError) as exc:
        store.load("j1")
    assert len(str(exc.value)) < 500
    path.write_text('{"version": 1, "job_id": "j1", "x": 1e999999}')
    with pytest.raises(CheckpointError) as exc:
        store.load("j1")
    assert len(str(exc.value)) < 500
