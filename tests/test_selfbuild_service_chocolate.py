"""Offline selfbuild service status/plan report (chocolate).

The report must answer "what would the service do next, and is it alive?"
without starting, stopping, claiming, moving or writing anything, and
without echoing request text, titles or parked reasons.
"""
import json
import os
import time

import pytest

from megacook.selfbuild.checkpoint import JobStore, job_id_for
from megacook.selfbuild.service import service_status_report

NOW = 1_767_225_600.0  # 2026-01-01T00:00:00Z


def make_store(tmp_path):
    return JobStore(tmp_path / "state")


def write_request(store, name, text, *, queue="inbox", mtime=None):
    directory = store.root / queue
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def snapshot(root):
    rows = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in sorted(dirnames + filenames):
            path = os.path.join(dirpath, name)
            info = os.lstat(path)
            rows[os.path.relpath(path, root)] = (
                info.st_mode, info.st_size, info.st_mtime_ns)
    return rows


def test_idle_report_creates_nothing_and_claims_no_liveness(tmp_path):
    store = make_store(tmp_path)
    before = snapshot(store.root)

    report = service_status_report(store, now_epoch=NOW)

    assert snapshot(store.root) == before
    assert report["read_only"] is True
    assert report["generated_at"] == "2026-01-01T00:00:00Z"
    assert report["service"]["running"] == "unknown"
    assert report["service"]["liveness"] == "no_heartbeat"
    assert report["service"]["heartbeat"]["state"] == "missing"
    assert report["service"]["lock"] == {
        "state": "missing", "pid": None, "recorded_at": None}
    assert report["jobs"]["total"] == 0
    assert report["jobs"]["unreadable_checkpoints"] == 0
    assert report["queues"]["inbox"]["state"] == "missing"
    assert report["plan"]["next_action"] == {
        "kind": "idle", "reason": "no_active_job_or_inbox_request"}
    assert report["plan"]["claim_check"] == "not_run"
    json.dumps(report)


def test_resume_active_wins_over_inbox_and_counts_everything(tmp_path):
    store = make_store(tmp_path)
    active = store.create("Resume me", now="2026-01-01T00:00:00Z")
    store.update(active, stage="built", rounds=2)
    done = store.create("Finished job", now="2025-12-31T00:00:00Z")
    store.update(done, status="done", stage="done")
    write_request(store, "later.request", "Wait in the inbox")
    write_request(store, "old.request", "Already done", queue="done")
    write_request(store, "stuck.request", "Needs a human", queue="parked")
    write_request(store, "notes.txt", "ignored", queue="inbox")
    before = snapshot(store.root)

    report = service_status_report(store, now_epoch=NOW)

    assert snapshot(store.root) == before
    assert report["plan"]["next_action"] == {
        "kind": "resume", "job_id": active["id"], "stage": "built"}
    assert report["plan"]["actions"] == [report["plan"]["next_action"]]
    assert report["jobs"]["total"] == 2
    assert report["jobs"]["by_status"]["active"] == 1
    assert report["jobs"]["by_status"]["done"] == 1
    assert report["jobs"]["by_stage"]["built"] == 1
    assert report["queues"]["inbox"] == {
        "state": "present", "requests": 1, "ignored": 1, "truncated": False}
    assert report["queues"]["done"]["requests"] == 1
    assert report["queues"]["parked"]["requests"] == 1
    item = next(j for j in report["jobs"]["items"] if j["id"] == active["id"])
    assert item["rounds"] == 2
    assert set(item) == {"id", "status", "stage", "rounds", "updated_at"}


def test_plan_parks_poison_and_duplicates_then_pickup_oldest_valid(tmp_path):
    store = make_store(tmp_path)
    duplicate = store.create("Already finished", now="2025-12-31T00:00:00Z")
    store.update(duplicate, status="parked")
    write_request(store, "1-bad.request", b"\xff\xfe not utf8", mtime=NOW - 40)
    write_request(store, "2-empty.request", "   \n", mtime=NOW - 30)
    write_request(store, "3-dupe.request", "Already finished", mtime=NOW - 20)
    write_request(store, "4-good.request", "Build the new thing", mtime=NOW - 10)
    write_request(store, "5-later.request", "Build another thing", mtime=NOW)
    before = snapshot(store.root)

    report = service_status_report(store, now_epoch=NOW)

    assert snapshot(store.root) == before
    assert report["plan"]["actions"] == [
        {"kind": "park_request", "reason": "invalid_utf8"},
        {"kind": "park_request", "reason": "empty_request"},
        {"kind": "move_duplicate_to_done", "job_id": duplicate["id"],
         "status": "parked"},
        {"kind": "pickup", "job_id": job_id_for("Build the new thing"),
         "claim_check": "not_run"},
    ]
    assert report["plan"]["next_action"] == report["plan"]["actions"][0]


def test_report_never_echoes_request_title_reason_or_filenames(tmp_path):
    store = make_store(tmp_path)
    job = store.create("SECRET-TITLE do the thing", now="2026-01-01T00:00:00Z")
    store.update(job, status="parked", parked_reason="SECRET-REASON token=abc",
                 branch="SECRET-BRANCH", pr_url="https://example.invalid/SECRET")
    write_request(store, "SECRET-FILENAME.request", "SECRET-PROMPT build it")
    (store.root / "service.heartbeat").write_text("SECRET-HEARTBEAT\n")
    (store.root / "service.lock").write_text("not-a-pid SECRET-LOCK\n")

    report = service_status_report(store, now_epoch=NOW)

    blob = json.dumps(report)
    for secret in ("SECRET-TITLE", "SECRET-REASON", "SECRET-BRANCH",
                   "SECRET-PROMPT", "SECRET-FILENAME", "SECRET-HEARTBEAT",
                   "SECRET-LOCK", "example.invalid"):
        assert secret not in blob
    assert report["service"]["liveness"] == "invalid_heartbeat"
    assert report["service"]["lock"]["pid"] is None


def test_heartbeat_age_staleness_and_lock_record(tmp_path):
    store = make_store(tmp_path)
    (store.root / "service.heartbeat").write_text("2025-12-31T23:59:30Z\n")
    (store.root / "service.lock").write_text("4242 2025-12-31T23:00:00Z\n")

    fresh = service_status_report(store, now_epoch=NOW)
    assert fresh["service"]["liveness"] == "recent_heartbeat"
    assert fresh["service"]["heartbeat"] == {
        "state": "present", "last_beat_at": "2025-12-31T23:59:30Z",
        "age_seconds": 30.0, "stale": False}
    assert fresh["service"]["lock"] == {
        "state": "present", "pid": 4242,
        "recorded_at": "2025-12-31T23:00:00Z"}
    # A fresh heartbeat is evidence, not proof: never claim it is running.
    assert fresh["service"]["running"] == "unknown"

    stale = service_status_report(store, now_epoch=NOW + 3600)
    assert stale["service"]["liveness"] == "stale_heartbeat"
    assert stale["service"]["heartbeat"]["stale"] is True

    future = service_status_report(store, now_epoch=NOW - 3600)
    assert future["service"]["liveness"] == "invalid_heartbeat"
    assert future["service"]["heartbeat"]["stale"] is None


def test_unreadable_checkpoints_counted_not_hidden(tmp_path):
    store = make_store(tmp_path)
    store.create("Readable job", now="2026-01-01T00:00:00Z")
    store.path("sb-corrupt").write_text("{not json SECRET", encoding="utf-8")
    store.path("sb-wrong").write_text(
        json.dumps({"id": "sb-other", "stage": "queued"}), encoding="utf-8")
    (store.jobs_dir / "sb-link.json").symlink_to(store.path("sb-corrupt"))
    (store.jobs_dir / "notes.txt").write_text("ignored", encoding="utf-8")

    report = service_status_report(store, now_epoch=NOW)

    assert report["jobs"]["total"] == 1
    assert report["jobs"]["unreadable_checkpoints"] == 3
    assert "SECRET" not in json.dumps(report)


@pytest.mark.parametrize("kind,reason", [
    ("symlink", "symlink_request"),
    ("fifo", "non_regular_request"),
    ("directory", "non_regular_request"),
    ("hardlink", "hardlinked_request"),
    ("oversized", "oversized_request"),
])
def test_unsafe_oldest_request_blocks_plan_without_following_it(
        tmp_path, kind, reason):
    store = make_store(tmp_path)
    inbox = store.root / "inbox"
    inbox.mkdir()
    target = tmp_path / "outside.txt"
    target.write_text("SECRET-OUTSIDE", encoding="utf-8")
    oldest = inbox / "1-unsafe.request"
    if kind == "symlink":
        oldest.symlink_to(target)
    elif kind == "fifo":
        os.mkfifo(oldest)
    elif kind == "directory":
        oldest.mkdir()
    elif kind == "hardlink":
        os.link(target, oldest)
    else:
        oldest.write_bytes(b"x" * (256 * 1024 + 1))
    write_request(store, "2-good.request", "Good request", mtime=time.time() + 10)

    report = service_status_report(store, now_epoch=NOW)

    assert report["plan"]["next_action"] == {"kind": "blocked", "reason": reason}
    assert "SECRET-OUTSIDE" not in json.dumps(report)


def test_symlinked_queue_and_jobs_dirs_fail_closed(tmp_path):
    store = make_store(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "planted.request").write_text("Planted", encoding="utf-8")
    (store.root / "inbox").symlink_to(elsewhere, target_is_directory=True)

    report = service_status_report(store, now_epoch=NOW)
    assert report["queues"]["inbox"]["state"] == "invalid"
    assert report["plan"]["next_action"] == {
        "kind": "blocked", "reason": "inbox_not_directory"}

    store2 = JobStore(tmp_path / "state2")
    jobs = store2.jobs_dir
    jobs.rmdir()
    jobs.symlink_to(elsewhere, target_is_directory=True)
    report2 = service_status_report(store2, now_epoch=NOW)
    assert report2["jobs"]["state"] == "invalid"
    assert report2["jobs"]["total"] is None
    assert report2["plan"]["next_action"] == {
        "kind": "blocked", "reason": "jobs_not_directory"}


def test_symlink_or_fifo_heartbeat_and_lock_are_invalid(tmp_path):
    store = make_store(tmp_path)
    target = tmp_path / "beat.txt"
    target.write_text("2026-01-01T00:00:00Z\n", encoding="utf-8")
    (store.root / "service.heartbeat").symlink_to(target)
    os.mkfifo(store.root / "service.lock")

    report = service_status_report(store, now_epoch=NOW)

    assert report["service"]["heartbeat"]["state"] == "invalid"
    assert report["service"]["liveness"] == "invalid_heartbeat"
    assert report["service"]["lock"]["state"] == "invalid"


def test_custom_inbox_is_planned_and_default_queues_still_counted(tmp_path):
    store = make_store(tmp_path)
    custom = tmp_path / "custom-inbox"
    custom.mkdir()
    (custom / "a.request").write_text("Custom inbox job", encoding="utf-8")
    write_request(store, "default.request", "Default inbox job")

    report = service_status_report(store, inbox=custom, now_epoch=NOW)

    assert report["plan"]["next_action"] == {
        "kind": "pickup", "job_id": job_id_for("Custom inbox job"),
        "claim_check": "not_run"}
    assert report["queues"]["inbox"]["requests"] == 1


def test_huge_queue_is_bounded_and_plan_refuses_to_guess(tmp_path):
    store = make_store(tmp_path)
    inbox = store.root / "inbox"
    inbox.mkdir()
    for i in range(1001):
        (inbox / f"{i:04d}.request").write_text(f"Job {i}", encoding="utf-8")

    report = service_status_report(store, now_epoch=NOW)

    assert report["queues"]["inbox"] == {
        "state": "present", "requests": None, "ignored": None,
        "truncated": True}
    assert report["plan"]["next_action"] == {
        "kind": "blocked", "reason": "queue_too_large"}


def test_corrupt_job_fields_are_sanitised(tmp_path):
    store = make_store(tmp_path)
    store.path("sb-odd").write_text(json.dumps({
        "id": "sb-odd", "stage": "queued", "status": "active",
        "rounds": "SECRET-ROUNDS", "updated_at": "SECRET-TIME",
        "created_at": "2026-01-01T00:00:00Z"}), encoding="utf-8")

    report = service_status_report(store, now_epoch=NOW)

    assert report["jobs"]["items"] == [{
        "id": "sb-odd", "status": "active", "stage": "queued",
        "rounds": None, "updated_at": None}]
    assert "SECRET" not in json.dumps(report)


@pytest.mark.parametrize("kwargs", [
    {"now_epoch": float("nan")},
    {"now_epoch": -1},
    {"now_epoch": "now"},
    {"stale_after_seconds": 0},
    {"stale_after_seconds": float("inf")},
    {"stale_after_seconds": 86401},
])
def test_invalid_report_arguments_rejected(tmp_path, kwargs):
    store = make_store(tmp_path)
    with pytest.raises(ValueError):
        service_status_report(store, **kwargs)
