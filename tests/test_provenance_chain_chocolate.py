"""Offline provenance/lineage verification: batch + checkpoint + store + backup.

The verifier must compose the existing artifacts read-only, build a
job -> model -> checkpoint -> result hash chain, flag gaps/tamper/corruption
as untrusted, and never echo prompt/answer/secret text (hash/size only).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3

import pytest

from megacook import batch
from megacook.backup import backup
from megacook.config import DEFAULT_TEMPLATE, validate
from megacook.provenance_chain import verify_provenance_chain
from megacook.worker_checkpoint import CheckpointStore

PROMPT = "SECRET-PROMPT-sentinel-12345"
ANSWER = "SECRET-ANSWER-sentinel-67890"
SECRET = "SECRET-TOKEN-sentinel-abcde"
MODEL = "fake/free-1"
JOB = "job-1"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def make_batch(tmp_path, *, result=ANSWER, model=MODEL, record_id=JOB):
    inp = tmp_path / "in.jsonl"
    inp.write_text(json.dumps({"id": record_id, "text": PROMPT}) + "\n")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Say {text}")
    out = tmp_path / "out.jsonl"
    batch.run_records(inp, prompt, out, lambda p, t: (result, model))
    return batch.default_state_dir(out)


def make_checkpoint(tmp_path, *, status="done", answer=ANSWER, model=MODEL,
                    prompt=PROMPT, job_id=JOB):
    root = tmp_path / "checkpoints"
    store = CheckpointStore(root)
    job = {"id": job_id, "model": model}
    store.save_job(job_id, job, prompt=prompt)
    cp = {
        "version": 1, "job_id": job_id, "status": status,
        "prompt_sha256": sha(prompt)[:16], "model": model, "workdir": "/tmp/w",
        "session_id": "sess-1", "steps": 1,
        "tokens": {"total": 3, "input": 2, "output": 1, "reasoning": 0,
                   "cache_read": 0, "cache_write": 0},
        "attempt_index": 0,
        "attempts": [{"model": model, "success": status == "done", "rc": 0,
                      "seconds": 0.5, "tokens": {"total": 3},
                      "session_id": "sess-1", "error": None,
                      "rate_limited": False, "resumed": False, "steps": 1}],
        "resume_count": 0, "resumed": False, "owner": None,
        "child_pid": None, "child_start": None,
        "created_at": 100.0, "updated_at": 110.0, "heartbeat_at": 110.0,
        "answer": answer if status == "done" else None,
        "record": {"job_id": job_id, "model": model,
                   "success": status == "done",
                   "prompt_sha256": sha(prompt)[:16]} if status == "done" else None,
        "error": None,
    }
    store.save(cp, touch=False)
    store.events_path(job_id).write_text(
        json.dumps({"type": "step_finish", "sessionID": "sess-1"}) + "\n")
    return root


def record_store(store, *, model=MODEL, job_id=JOB):
    provider, _, mid = model.partition("/")
    store.record(provider, mid, True, 0.5,
                 usage={"prompt_tokens": 2, "completion_tokens": 1,
                        "total_tokens": 3},
                 task_id=job_id, role="opencode-worker")
    store.record_task(job_id, True, role="opencode-worker")
    store.record_task_request(job_id, "a" * 24)


def make_backup(cfg, store, tmp_path):
    config_path = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"',
        f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace('dir = "~/.local/state/megacook/backups"',
                        f'dir = "{tmp_path / "backups"}"')
    text += f"\n# {SECRET}\n"
    config_path.write_text(text)
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 3}
    return backup(validate(cfg), config_path, clock=store.clock)


def codes(report):
    return {f["code"] for f in report["findings"]}


def assert_no_secrets(report):
    blob = json.dumps(report)
    for sentinel in (PROMPT, ANSWER, SECRET):
        assert sentinel not in blob


def snapshot_tree(root):
    out = {}
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        if path.is_symlink():
            out[rel] = ("link", os.readlink(path))
        elif path.is_file():
            out[rel] = ("file", hashlib.sha256(path.read_bytes()).hexdigest(),
                        path.stat().st_mtime_ns, path.stat().st_size)
        elif path.is_dir():
            out[rel] = ("dir", path.stat().st_mtime_ns)
    return out


# ---------------------------------------------------------------------------
# Happy path: full composition
# ---------------------------------------------------------------------------

def test_full_chain_trusted_and_writes_nothing(cfg, store, tmp_path):
    state = make_batch(tmp_path)
    checkpoints = make_checkpoint(tmp_path)
    record_store(store)
    snap = make_backup(cfg, store, tmp_path)
    before = snapshot_tree(tmp_path)

    report = verify_provenance_chain(
        JOB, batch_state_dir=state, checkpoint_dir=checkpoints,
        store_db=store.path, backup_snapshot=snap,
        expected_result_sha256=sha(ANSWER))

    assert report["trusted"] is True, report["findings"]
    assert report["status"] == "trusted"
    assert report["findings"] == []
    assert report["job_id"] == JOB
    assert report["model"] == MODEL
    assert report["result_sha256"] == sha(ANSWER)
    assert report["result_size_bytes"] == len(ANSWER.encode())
    kinds = [link["kind"] for link in report["links"]]
    assert kinds == ["job", "model", "checkpoint", "batch", "result",
                     "store", "backup"]
    prev = "0" * 64
    for link in report["links"]:
        assert link["prev_sha256"] == prev
        assert len(link["sha256"]) == 64 and len(link["link_sha256"]) == 64
        prev = link["link_sha256"]
    assert report["chain_sha256"] == prev
    assert_no_secrets(report)
    assert snapshot_tree(tmp_path) == before  # writes nothing


def test_chain_anchor_detects_tamper(cfg, store, tmp_path):
    checkpoints = make_checkpoint(tmp_path)
    first = verify_provenance_chain(JOB, checkpoint_dir=checkpoints)
    assert first["trusted"] is True
    anchored = verify_provenance_chain(
        JOB, checkpoint_dir=checkpoints,
        expected_chain_sha256=first["chain_sha256"])
    assert anchored["trusted"] is True and anchored["anchored"] is True
    wrong = verify_provenance_chain(
        JOB, checkpoint_dir=checkpoints, expected_chain_sha256="f" * 64)
    assert wrong["trusted"] is False and "chain_anchor_mismatch" in codes(wrong)
    wrong_result = verify_provenance_chain(
        JOB, checkpoint_dir=checkpoints, expected_result_sha256=sha("other"))
    assert wrong_result["trusted"] is False
    assert "result_anchor_mismatch" in codes(wrong_result)


def test_batch_only_aggregate_and_focused(tmp_path):
    state = make_batch(tmp_path)
    agg = verify_provenance_chain(batch_state_dir=state)
    assert agg["trusted"] is True, agg["findings"]
    assert agg["counts"]["batch_records"] == 1
    assert agg["counts"]["batch_ok"] == 1
    assert_no_secrets(agg)
    focused = verify_provenance_chain(JOB, batch_state_dir=state)
    assert focused["trusted"] is True
    assert focused["result_sha256"] == sha(ANSWER)
    missing = verify_provenance_chain("nope", batch_state_dir=state)
    assert missing["trusted"] is False
    assert "batch_record_missing" in codes(missing)


def test_no_sources_is_incomplete_not_crash():
    report = verify_provenance_chain(JOB)
    assert report["trusted"] is False and report["status"] == "incomplete"
    assert "no_sources" in codes(report)
    assert verify_provenance_chain()["trusted"] is False
    assert verify_provenance_chain(123, batch_state_dir=object())["trusted"] is False


# ---------------------------------------------------------------------------
# Gaps / incomplete lineage
# ---------------------------------------------------------------------------

def test_running_checkpoint_is_incomplete(tmp_path):
    checkpoints = make_checkpoint(tmp_path, status="running")
    report = verify_provenance_chain(JOB, checkpoint_dir=checkpoints)
    assert report["trusted"] is False and report["status"] == "incomplete"
    assert "checkpoint_not_terminal" in codes(report)
    assert_no_secrets(report)


def test_missing_job_spec_and_events_are_gaps(tmp_path):
    checkpoints = make_checkpoint(tmp_path)
    store = CheckpointStore(checkpoints)
    store.job_path(JOB).unlink()
    store.events_path(JOB).unlink()
    report = verify_provenance_chain(JOB, checkpoint_dir=checkpoints)
    assert report["trusted"] is False
    assert {"job_spec_missing", "events_missing"} <= codes(report)


def test_store_without_job_rows_is_gap(store, tmp_path):
    checkpoints = make_checkpoint(tmp_path)
    report = verify_provenance_chain(
        JOB, checkpoint_dir=checkpoints, store_db=store.path)
    assert report["trusted"] is False
    assert "store_job_missing" in codes(report)


def test_model_mismatch_across_sources(store, tmp_path):
    checkpoints = make_checkpoint(tmp_path)
    record_store(store, model="other/model-9")
    report = verify_provenance_chain(
        JOB, checkpoint_dir=checkpoints, store_db=store.path)
    assert report["trusted"] is False and "model_mismatch" in codes(report)


def test_result_mismatch_batch_vs_checkpoint(tmp_path):
    state = make_batch(tmp_path, result="different answer")
    checkpoints = make_checkpoint(tmp_path)
    report = verify_provenance_chain(
        JOB, batch_state_dir=state, checkpoint_dir=checkpoints)
    assert report["trusted"] is False and "result_mismatch" in codes(report)
    assert "different answer" not in json.dumps(report)


# ---------------------------------------------------------------------------
# Tamper / corrupt / hostile inputs
# ---------------------------------------------------------------------------

def test_tampered_batch_result_breaks_anchor_and_identity(tmp_path):
    state = make_batch(tmp_path)
    manifest_path = state / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["input_hash"] = "0" * 64  # identity no longer matches batch_id
    manifest_path.write_text(json.dumps(manifest))
    report = verify_provenance_chain(JOB, batch_state_dir=state)
    assert report["trusted"] is False
    assert "batch_identity_mismatch" in codes(report)


def test_batch_complete_with_missing_result_is_gap(tmp_path):
    state = make_batch(tmp_path)
    manifest_path = state / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["results"] = {}
    manifest_path.write_text(json.dumps(manifest))
    report = verify_provenance_chain(JOB, batch_state_dir=state)
    assert report["trusted"] is False
    assert "batch_result_missing" in codes(report)


def test_prompt_hash_mismatch_and_secret_keys(tmp_path):
    checkpoints = make_checkpoint(tmp_path, prompt="a different prompt")
    # checkpoint prompt_sha256 was built from the other prompt; now swap the
    # stored prompt so spec and checkpoint disagree, and plant a secret key
    # the sanitiser would never have written.
    store = CheckpointStore(checkpoints)
    spec = json.loads(store.job_path(JOB).read_text())
    spec["prompt"] = PROMPT
    spec["job"]["api_key"] = SECRET
    store.job_path(JOB).write_text(json.dumps(spec))
    report = verify_provenance_chain(JOB, checkpoint_dir=checkpoints)
    assert report["trusted"] is False
    assert "prompt_hash_mismatch" in codes(report)
    assert "secret_keys_present" in codes(report)
    assert_no_secrets(report)


@pytest.mark.parametrize("payload", [
    "{not json",
    '{"version": 1, "version": 1}',                      # duplicate keys
    '{"version": NaN}',
    '{"version": Infinity}',
    "[" * 500 + "]" * 500,                               # deep nesting
    '{"version": 1, "job_id": "' + JOB + '", "status": "done",'
    ' "created_at": 1e999}',                             # non-finite number
    '{"version": true, "job_id": "' + JOB + '", "status": "done"}',
])
def test_malformed_checkpoint_flagged_not_raised(tmp_path, payload):
    checkpoints = make_checkpoint(tmp_path)
    store = CheckpointStore(checkpoints)
    store.checkpoint_path(JOB).write_text(payload)
    report = verify_provenance_chain(JOB, checkpoint_dir=checkpoints)
    assert report["trusted"] is False and report["status"] == "untrusted"
    assert_no_secrets(report)


def test_symlink_checkpoint_and_manifest_refused(tmp_path):
    checkpoints = make_checkpoint(tmp_path)
    store = CheckpointStore(checkpoints)
    target = tmp_path / "elsewhere.json"
    target.write_text(store.checkpoint_path(JOB).read_text())
    store.checkpoint_path(JOB).unlink()
    store.checkpoint_path(JOB).symlink_to(target)
    report = verify_provenance_chain(JOB, checkpoint_dir=checkpoints)
    assert report["trusted"] is False and "symlink_refused" in codes(report)

    state = make_batch(tmp_path)
    real = tmp_path / "real-manifest.json"
    real.write_text((state / "manifest.json").read_text())
    (state / "manifest.json").unlink()
    (state / "manifest.json").symlink_to(real)
    report = verify_provenance_chain(JOB, batch_state_dir=state)
    assert report["trusted"] is False and "symlink_refused" in codes(report)


def test_symlink_directory_refused(tmp_path):
    checkpoints = make_checkpoint(tmp_path)
    link = tmp_path / "cp-link"
    link.symlink_to(checkpoints, target_is_directory=True)
    report = verify_provenance_chain(JOB, checkpoint_dir=link)
    assert report["trusted"] is False and "symlink_refused" in codes(report)


def test_fifo_and_hardlink_refused_without_blocking(tmp_path):
    checkpoints = make_checkpoint(tmp_path)
    store = CheckpointStore(checkpoints)
    store.events_path(JOB).unlink()
    os.mkfifo(store.events_path(JOB))
    report = verify_provenance_chain(JOB, checkpoint_dir=checkpoints)
    assert report["trusted"] is False and "not_regular_file" in codes(report)

    checkpoints2 = make_checkpoint(tmp_path / "second")
    store2 = CheckpointStore(checkpoints2)
    os.link(store2.checkpoint_path(JOB), tmp_path / "hard.json")
    report = verify_provenance_chain(JOB, checkpoint_dir=checkpoints2)
    assert report["trusted"] is False and "hardlink_refused" in codes(report)


def test_huge_sparse_checkpoint_refused_by_size(tmp_path):
    checkpoints = make_checkpoint(tmp_path)
    store = CheckpointStore(checkpoints)
    with open(store.checkpoint_path(JOB), "wb") as fh:
        fh.truncate(64 * 1024 * 1024)
    report = verify_provenance_chain(JOB, checkpoint_dir=checkpoints)
    assert report["trusted"] is False and "file_too_large" in codes(report)


def test_unsafe_model_text_never_echoed(tmp_path):
    checkpoints = make_checkpoint(tmp_path, model=f"evil {SECRET}\nmodel")
    report = verify_provenance_chain(JOB, checkpoint_dir=checkpoints)
    assert report["trusted"] is False
    assert report["model"] is None
    assert_no_secrets(report)


def test_backup_tamper_and_symlink_member(cfg, store, tmp_path):
    checkpoints = make_checkpoint(tmp_path)
    record_store(store)
    snap = make_backup(cfg, store, tmp_path)
    ok = verify_provenance_chain(
        JOB, checkpoint_dir=checkpoints, backup_snapshot=snap)
    assert ok["trusted"] is True, ok["findings"]
    assert_no_secrets(ok)

    cfg_path = snap / "config.toml"
    cfg_path.write_text(cfg_path.read_text() + "# tampered\n")
    report = verify_provenance_chain(
        JOB, checkpoint_dir=checkpoints, backup_snapshot=snap)
    assert report["trusted"] is False
    assert "backup_hash_mismatch" in codes(report)
    assert_no_secrets(report)

    db_path = snap / "megacook.sqlite3"
    real = tmp_path / "real.sqlite3"
    real.write_bytes(db_path.read_bytes())
    db_path.unlink()
    db_path.symlink_to(real)
    report = verify_provenance_chain(
        JOB, checkpoint_dir=checkpoints, backup_snapshot=snap)
    assert report["trusted"] is False and "symlink_refused" in codes(report)


def test_corrupt_store_db_flagged(store, tmp_path):
    checkpoints = make_checkpoint(tmp_path)
    bad = tmp_path / "bad.sqlite3"
    bad.write_bytes(b"not a database at all" * 64)
    report = verify_provenance_chain(
        JOB, checkpoint_dir=checkpoints, store_db=bad)
    assert report["trusted"] is False
    assert codes(report) & {"store_corrupt", "store_schema_missing"}
    # A planted usage row with NaN-ish / text values must not crash or trust.
    db = sqlite3.connect(store.path)
    db.execute("INSERT INTO usage(model, ts, success, task_id) VALUES(?,?,?,?)",
               (MODEL, "not-a-time", 1, JOB))
    db.commit()
    db.close()
    record_store(store)
    report = verify_provenance_chain(
        JOB, checkpoint_dir=checkpoints, store_db=store.path)
    assert report["trusted"] is False and "store_row_corrupt" in codes(report)


def test_wal_sidecar_flagged_unverified(store, tmp_path):
    checkpoints = make_checkpoint(tmp_path)
    record_store(store)
    wal = store.path.with_name(store.path.name + "-wal")
    wal.write_bytes(b"x" * 128)
    report = verify_provenance_chain(
        JOB, checkpoint_dir=checkpoints, store_db=store.path)
    assert report["trusted"] is False and "wal_unverified" in codes(report)
    assert wal.read_bytes() == b"x" * 128  # untouched


def test_store_only_is_incomplete_with_finding(store):
    record_store(store)
    report = verify_provenance_chain(JOB, store_db=store.path)
    assert report["trusted"] is False and report["status"] == "incomplete"
    assert "result_missing" in codes(report)


def test_hostile_argument_types_do_not_crash(tmp_path):
    checkpoints = make_checkpoint(tmp_path)
    for bad_job in ("\ud800lone-surrogate", "nul\0byte", "", "x" * 5000):
        report = verify_provenance_chain(bad_job, checkpoint_dir=checkpoints)
        assert report["trusted"] is False
    for bad_source in (123, 0, object(), ["x"], {"x": 1}):
        report = verify_provenance_chain(
            JOB, batch_state_dir=bad_source, checkpoint_dir=bad_source,
            store_db=bad_source, backup_snapshot=bad_source)
        assert report["trusted"] is False


def test_batch_aggregate_with_errors_not_trusted(tmp_path):
    inp = tmp_path / "in.jsonl"
    inp.write_text(json.dumps({"id": "a", "text": "x"}) + "\n"
                   + json.dumps({"id": "b", "text": "y"}) + "\n")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Say {text}")
    out = tmp_path / "out.jsonl"

    def flaky(text, task_id):
        if text.endswith(" y"):
            raise batch.BatchCallError(status=500, code="boom")
        return ANSWER, MODEL

    batch.run_records(inp, prompt, out, flaky)
    state = batch.default_state_dir(out)
    agg = verify_provenance_chain(batch_state_dir=state)
    assert agg["trusted"] is False and "batch_has_errors" in codes(agg)
    focused = verify_provenance_chain("a", batch_state_dir=state)
    assert focused["trusted"] is True, focused["findings"]


def test_deterministic_chain(tmp_path):
    checkpoints = make_checkpoint(tmp_path)
    a = verify_provenance_chain(JOB, checkpoint_dir=checkpoints)
    b = verify_provenance_chain(JOB, checkpoint_dir=checkpoints)
    assert a == b
