"""Offline checkpoint-integrity audit: read-only, hash/size only.

Existing reads cannot do this: CheckpointStore.all_checkpoints()/summary()
move corrupt files into quarantine as a side effect, load() follows
symlinks, and nothing reports a per-file hash verdict, the newest
provably-good checkpoint per job, or a dry-run quarantine plan.
"""
from __future__ import annotations

import hashlib
import json
import os

import pytest

from megacook.checkpoint_integrity import audit_checkpoints, render_report
from megacook.worker_checkpoint import VERSION, checkpoint_key

SECRET = "TOP-SECRET-ANSWER-9f3"


def cp(job_id="job-1", status="running", updated=100.0, instance="w1", **kw):
    data = {"version": VERSION, "job_id": job_id, "status": status,
            "created_at": 10.0, "updated_at": updated, "steps": 3,
            "owner": {"pid": 4242, "start": 7, "instance": instance},
            "answer": SECRET}
    data.update(kw)
    return data


def write(root, data, name=None):
    name = name or (checkpoint_key(data["job_id"]) + ".json")
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def by_name(report):
    return {e["name"]: e for e in report["entries"]}


def test_good_checkpoint_hash_size_and_no_content_echo(tmp_path):
    path = write(tmp_path, cp())
    raw = path.read_bytes()
    report = audit_checkpoints(tmp_path)
    (entry,) = report["entries"]
    assert entry["verdict"] == "ok" and entry["ok"] is True
    assert entry["sha256"] == hashlib.sha256(raw).hexdigest()
    assert entry["size_bytes"] == len(raw)
    assert entry["job_id"] == "job-1" and entry["status"] == "running"
    assert entry["worker"] == "w1" and entry["location"] == "live"
    assert SECRET not in json.dumps(report)
    assert report["overall_ok"] is True
    assert report["counts"] == {"total": 1, "good": 1, "bad": 0, "ok": 1}
    assert report["newest_good_by_job"]["job-1"]["sha256"] == entry["sha256"]
    assert report["quarantine_plan"] == []


def test_missing_root_is_empty_report_and_creates_nothing(tmp_path):
    root = tmp_path / "nope"
    report = audit_checkpoints(root)
    assert report["root_exists"] is False and report["entries"] == []
    assert report["overall_ok"] is True and not root.exists()


def test_symlink_root_and_file_root_refused(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError):
        audit_checkpoints(link)
    f = tmp_path / "f"
    f.write_text("x")
    with pytest.raises(ValueError):
        audit_checkpoints(f)


def test_corrupt_and_truncated_and_empty_distinguished(tmp_path):
    write(tmp_path, cp("a"), name=checkpoint_key("a") + ".json")
    (tmp_path / (checkpoint_key("b") + ".json")).write_text("{not json!!}")
    good = json.dumps(cp("c"))
    (tmp_path / (checkpoint_key("c") + ".json")).write_text(good[: len(good) // 2])
    (tmp_path / (checkpoint_key("d") + ".json")).write_text("")
    (tmp_path / (checkpoint_key("e") + ".json")).write_text(good + " trailing")
    entries = by_name(audit_checkpoints(tmp_path))
    assert entries[checkpoint_key("a") + ".json"]["verdict"] == "ok"
    assert entries[checkpoint_key("b") + ".json"]["verdict"] == "corrupt"
    assert entries[checkpoint_key("c") + ".json"]["verdict"] == "truncated"
    assert entries[checkpoint_key("d") + ".json"]["verdict"] == "truncated"
    assert entries[checkpoint_key("e") + ".json"]["verdict"] == "corrupt"
    for e in entries.values():
        if not e["ok"]:
            assert e["sha256"] and e["size_bytes"] is not None
            assert e["job_id"] is None


def test_duplicate_keys_and_nan_are_corrupt(tmp_path):
    (tmp_path / (checkpoint_key("a") + ".json")).write_text(
        '{"version":1,"version":1,"job_id":"a","status":"done"}')
    (tmp_path / (checkpoint_key("b") + ".json")).write_text(
        '{"version":1,"job_id":"b","status":"done","updated_at":NaN}')
    entries = by_name(audit_checkpoints(tmp_path))
    assert {e["verdict"] for e in entries.values()} == {"corrupt"}


def test_schema_and_version_and_filename_mismatch(tmp_path):
    write(tmp_path, cp("a", status="bogus-status-value"))
    write(tmp_path, cp("b", version=VERSION + 1))
    write(tmp_path, cp("c"), name=checkpoint_key("other") + ".json")
    write(tmp_path, cp("d", steps=-1))
    report = audit_checkpoints(tmp_path)
    entries = by_name(report)
    assert entries[checkpoint_key("a") + ".json"]["verdict"] == "schema_invalid"
    assert entries[checkpoint_key("b") + ".json"]["verdict"] == "unsupported_version"
    assert entries[checkpoint_key("other") + ".json"]["verdict"] == "filename_mismatch"
    assert entries[checkpoint_key("d") + ".json"]["verdict"] == "schema_invalid"
    # Schema error text (which embeds field values) is never echoed.
    assert "bogus-status-value" not in json.dumps(report)
    assert report["newest_good_by_job"] == {}


def test_symlink_fifo_hardlink_and_dir_refused_without_reading(tmp_path):
    (tmp_path / "elsewhere").mkdir()
    victim = tmp_path / "elsewhere" / "victim.json"
    victim.write_text(json.dumps(cp("victim")))
    (tmp_path / (checkpoint_key("s") + ".json")).symlink_to(victim)
    os.mkfifo(tmp_path / (checkpoint_key("f") + ".json"))
    orig = write(tmp_path, cp("h"))
    os.link(orig, tmp_path / (checkpoint_key("h2") + ".json"))
    (tmp_path / (checkpoint_key("dir") + ".json")).mkdir()
    report = audit_checkpoints(tmp_path)  # must not block on the FIFO
    entries = by_name(report)
    assert entries[checkpoint_key("s") + ".json"]["verdict"] == "symlink_refused"
    assert entries[checkpoint_key("f") + ".json"]["verdict"] == "not_regular_file"
    assert entries[checkpoint_key("dir") + ".json"]["verdict"] == "not_regular_file"
    assert entries[checkpoint_key("h") + ".json"]["verdict"] == "hardlink_refused"
    assert entries[checkpoint_key("h2") + ".json"]["verdict"] == "hardlink_refused"
    for e in entries.values():
        assert e["ok"] is False and e["sha256"] is None and e["size_bytes"] is None
    assert SECRET not in json.dumps(report)


def test_too_large_refused_by_size_before_parse(tmp_path):
    write(tmp_path, cp(answer="x" * 5000))
    (entry,) = audit_checkpoints(tmp_path, max_bytes=1024)["entries"]
    assert entry["verdict"] == "too_large" and entry["ok"] is False
    assert entry["size_bytes"] > 1024 and entry["sha256"] is None
    with pytest.raises(ValueError):
        audit_checkpoints(tmp_path, max_bytes=0)
    with pytest.raises(ValueError):
        audit_checkpoints(tmp_path, max_bytes=True)


def test_expected_hash_verdict_and_missing_expected(tmp_path):
    path = write(tmp_path, cp())
    name = path.name
    good = hashlib.sha256(path.read_bytes()).hexdigest()
    assert audit_checkpoints(tmp_path, expected_sha256={name: good})["overall_ok"]
    bad = audit_checkpoints(tmp_path, expected_sha256={name: "0" * 64})
    assert bad["entries"][0]["verdict"] == "hash_mismatch"
    assert bad["entries"][0]["ok"] is False and bad["newest_good_by_job"] == {}
    missing = audit_checkpoints(
        tmp_path, expected_sha256={checkpoint_key("ghost") + ".json": "1" * 64})
    assert missing["missing_expected"] == [checkpoint_key("ghost") + ".json"]
    assert missing["overall_ok"] is False
    with pytest.raises(ValueError):
        audit_checkpoints(tmp_path, expected_sha256={name: "not-hex"})


def test_newest_good_per_job_across_live_and_quarantine(tmp_path):
    # Older good generation in quarantine, newer corrupt live, newest good
    # also in quarantine: newest *provably-good* wins, corrupt never does.
    q = tmp_path / "quarantine"
    write(q, cp(updated=50.0), name=f"{checkpoint_key('job-1')}.corrupt.111.json")
    write(q, cp(updated=200.0), name=f"{checkpoint_key('job-1')}.corrupt.222.json")
    (tmp_path / (checkpoint_key("job-1") + ".json")).write_text("{broken")
    write(tmp_path, cp("job-2", updated=5.0, instance="w2"))
    report = audit_checkpoints(tmp_path)
    newest = report["newest_good_by_job"]["job-1"]
    assert newest["updated_at"] == 200.0 and newest["location"] == "quarantine"
    assert report["newest_good_by_worker"]["w1"]["job_id"] == "job-1"
    assert report["newest_good_by_worker"]["w2"]["job_id"] == "job-2"
    # Bad file already in quarantine does not fail overall; live corrupt does.
    assert report["overall_ok"] is False
    assert report["counts"]["total"] == 4


def test_quarantine_plan_is_dry_run_and_deterministic(tmp_path):
    (tmp_path / (checkpoint_key("bad") + ".json")).write_text("{broken")
    (tmp_path / (checkpoint_key("s") + ".json")).symlink_to(tmp_path / "nowhere")
    before = sorted(p.name for p in tmp_path.iterdir())
    r1 = audit_checkpoints(tmp_path)
    r2 = audit_checkpoints(tmp_path)
    assert r1["quarantine_plan"] == r2["quarantine_plan"]
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert not (tmp_path / "quarantine").exists()  # plan creates nothing
    plan = {p["name"]: p for p in r1["quarantine_plan"]}
    bad = plan[checkpoint_key("bad") + ".json"]
    assert bad["action"] == "quarantine" and bad["executed"] is False
    assert bad["destination"].startswith("quarantine/")
    assert bad["destination"].endswith(".json")
    assert plan[checkpoint_key("s") + ".json"]["action"] == "manual_inspection"


def test_job_spec_and_events_presence_warnings_only(tmp_path):
    path = write(tmp_path, cp())
    (entry,) = audit_checkpoints(tmp_path)["entries"]
    assert entry["ok"] is True
    assert "missing_job_spec" in entry["warnings"]
    assert "missing_events" in entry["warnings"]
    stem = path.name[: -len(".json")]
    (tmp_path / f"{stem}.job.json").write_text("{}")
    (tmp_path / f"{stem}.events.jsonl").write_text("{}\n")
    report = audit_checkpoints(tmp_path)
    assert len(report["entries"]) == 1  # companions are not checkpoints
    assert report["entries"][0]["warnings"] == []


def test_symlinked_quarantine_dir_not_followed(tmp_path):
    outside = tmp_path / "outside"
    write(outside, cp("escaped"))
    root = tmp_path / "root"
    root.mkdir()
    (root / "quarantine").symlink_to(outside, target_is_directory=True)
    report = audit_checkpoints(root)
    assert report["entries"] == []
    assert "quarantine_symlink_refused" in report["warnings"]


def test_read_only_modes_and_mtimes_unchanged(tmp_path):
    path = write(tmp_path, cp())
    os.chmod(path, 0o644)
    before = (path.stat().st_mtime_ns, path.read_bytes())
    audit_checkpoints(tmp_path)
    assert (path.stat().st_mtime_ns, path.read_bytes()) == before
    assert (path.stat().st_mode & 0o777) == 0o644  # audit does not chmod


def test_render_report_hash_size_only(tmp_path):
    write(tmp_path, cp())
    (tmp_path / (checkpoint_key("bad") + ".json")).write_text("{broken " + SECRET)
    text = render_report(audit_checkpoints(tmp_path))
    assert "ok" in text and "corrupt" in text and SECRET not in text
    assert "quarantine" in text


def test_huge_timestamp_and_planted_worker_string_do_not_crash_or_echo(tmp_path):
    write(tmp_path, cp("big", updated_at=10 ** 400))
    write(tmp_path, cp("w", instance="x" * 500 + SECRET))
    report = audit_checkpoints(tmp_path)
    entries = by_name(report)
    assert entries[checkpoint_key("big") + ".json"]["verdict"] == "schema_invalid"
    assert entries[checkpoint_key("w") + ".json"]["worker"] is None
    assert SECRET not in json.dumps(report)
