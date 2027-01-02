"""Read-only checkpoint inventory (JobStore.report).

`all()`/`read_status` silently drop corrupt checkpoints and echo payload
fields (title, parked_reason, pr_url).  report() is the operator inventory:
counts by status/stage, resumable vs terminal, the unreadable files `all()`
hides (by id + generic reason only), artifact presence, and consistency
issues -- with no request/title/secret-bearing field ever echoed, no writes,
and bounded scanning/rows.  Everything runs against tmp_path.
"""
import json
import os
import threading
from datetime import datetime, timezone

import pytest

from megacook.selfbuild import checkpoint as checkpoint_module
from megacook.selfbuild.checkpoint import CheckpointError, JobStore

NOW = "2026-01-02T00:00:00Z"
CANARY = "CANARY-SECRET-prompt-text-9f3b"


def make_store(tmp_path):
    return JobStore(tmp_path / "state")


def write_raw(store, name, text):
    path = store.jobs_dir / f"{name}.json"
    path.write_text(text, encoding="utf-8")
    return path


def snapshot(store):
    """(name, bytes, mtime_ns) for every entry under jobs/, links not followed."""
    out = []
    for path in sorted(store.jobs_dir.iterdir()):
        info = os.lstat(path)
        body = path.read_bytes() if path.is_file() and not path.is_symlink() else None
        out.append((path.name, body, info.st_mtime_ns))
    return out


def test_report_empty_store_is_zeroed_and_json_ready(tmp_path):
    store = make_store(tmp_path)

    report = store.report(now=NOW)

    assert report["generated_at"] == NOW
    assert report["truncated"] is False
    assert report["jobs"] == [] and report["unreadable"] == []
    assert report["omitted"] == {"jobs": 0, "unreadable": 0}
    counts = report["counts"]
    assert counts["scanned"] == counts["checkpoints"] == 0
    assert counts["readable"] == counts["unreadable"] == counts["ignored"] == 0
    assert counts["resumable"] == counts["terminal"] == counts["inconsistent"] == 0
    assert counts["by_status"] == {
        "active": 0, "done": 0, "parked": 0, "failed": 0, "dry-run": 0,
        "missing": 0}
    assert set(counts["by_stage"].values()) == {0}
    json.dumps(report)  # plain JSON, no Path/datetime leakage


def test_report_counts_rows_age_artifacts_and_no_payload_echo(tmp_path):
    store = make_store(tmp_path)
    active = store.create(f"{CANARY} build the thing",
                          now="2026-01-01T00:00:00Z")
    active.update(stage="built", rounds=2, attempts=[{}, {}],
                  changed_files=["a.py", "b.py"], commit="abc123",
                  parked_reason=CANARY, pr_url=f"https://x/{CANARY}",
                  branch=f"selfbuild/{CANARY}", repo=f"/srv/{CANARY}",
                  result={"note": CANARY}, tests={"out": CANARY},
                  events=[{"kind": "note", "text": CANARY}])
    store.save(active, now="2026-01-01T00:00:00Z")
    done = store.create("Finished job", now="2026-01-01T12:00:00Z")
    done.update(status="done", stage="done", pushed=True,
                commit="def456", pr_url="https://example.invalid/pr/1")
    store.save(done, now="2026-01-01T12:00:00Z")
    (store.jobs_dir / f"{active['id']}.diff").write_text(CANARY, encoding="utf-8")
    (store.jobs_dir / f"{active['id']}.pr.md").write_text("body", encoding="utf-8")
    (store.jobs_dir / "notes.txt").write_text(CANARY, encoding="utf-8")

    report = store.report(now=NOW)

    assert CANARY not in json.dumps(report)
    counts = report["counts"]
    assert (counts["readable"], counts["unreadable"]) == (2, 0)
    assert counts["ignored"] == 3  # .diff, .pr.md, notes.txt
    assert counts["by_status"]["active"] == counts["by_status"]["done"] == 1
    assert counts["by_stage"]["built"] == counts["by_stage"]["done"] == 1
    assert (counts["resumable"], counts["terminal"]) == (1, 1)
    rows = {row["id"]: row for row in report["jobs"]}
    row = rows[active["id"]]
    assert row["status"] == "active" and row["stage"] == "built"
    assert row["resumable"] is True and row["terminal"] is False
    assert row["rounds"] == 2 and row["attempts"] == 2
    assert row["events"] == 1 and row["changed_files"] == 2
    assert row["has_commit"] is True and row["pushed"] is False
    assert row["has_pr"] is True
    assert row["created_at"] == "2026-01-01T00:00:00Z"
    assert row["updated_age_seconds"] == 86400
    assert row["artifacts"]["diff"] == {
        "state": "present", "bytes": len(CANARY)}
    assert row["artifacts"]["pr_body"] == {"state": "present", "bytes": 4}
    assert "pr_without_push" in row["issues"]
    done_row = rows[done["id"]]
    assert done_row["resumable"] is False and done_row["terminal"] is True
    assert done_row["issues"] == []
    assert done_row["artifacts"]["diff"] == {"state": "missing", "bytes": None}
    # Oldest first, matching all().
    assert [r["id"] for r in report["jobs"]] == [active["id"], done["id"]]


def test_report_surfaces_unreadable_without_echoing_contents(tmp_path):
    store = make_store(tmp_path)
    good = store.create("Real job", now="2026-01-01T00:00:00Z")
    write_raw(store, "sb-corrupt", "{not json " + CANARY)
    write_raw(store, "sb-shape", json.dumps(
        {"id": "sb-shape", "stage": CANARY, "status": "active"}))
    write_raw(store, "sb-big", json.dumps(
        {"id": "sb-big", "stage": "queued", "request": CANARY * 400_000}))
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"id": "sb-link", "stage": "queued"}),
                       encoding="utf-8")
    (store.jobs_dir / "sb-link.json").symlink_to(outside)
    os.link(outside, store.jobs_dir / "sb-hard.json")
    os.mkfifo(store.jobs_dir / "sb-fifo.json")
    write_raw(store, "evil", json.dumps({"id": "evil", "stage": "queued"}))

    box = {}
    thread = threading.Thread(
        target=lambda: box.setdefault("r", store.report(now=NOW)), daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "report blocked (planted FIFO?)"
    report = box["r"]

    assert CANARY not in json.dumps(report)
    assert [r["id"] for r in report["jobs"]] == [good["id"]]
    unreadable = {r["id"]: r["reason"] for r in report["unreadable"]}
    assert unreadable == {
        "sb-corrupt": "corrupt",
        "sb-shape": "corrupt",
        "sb-big": "oversized",
        "sb-link": "not_regular_file",
        "sb-hard": "not_regular_file",
        "sb-fifo": "not_regular_file",
    }
    counts = report["counts"]
    assert counts["checkpoints"] == 7
    assert (counts["readable"], counts["unreadable"], counts["ignored"]) == (1, 6, 1)
    assert counts["unreadable_by_reason"] == {
        "corrupt": 2, "oversized": 1, "not_regular_file": 3, "vanished": 0}
    # The unreadable files are exactly what all() hides; report must not
    # change that contract, only make the loss visible.
    assert [j["id"] for j in store.all()] == [good["id"]]


def test_report_flags_inconsistent_jobs_without_trusting_fields(tmp_path):
    store = make_store(tmp_path)
    write_raw(store, "sb-stuck", json.dumps({
        "id": "sb-stuck", "stage": "done", "status": "active",
        "created_at": CANARY, "updated_at": "2026-13-99T99:99:99Z",
        "rounds": True, "attempts": "many", "changed_files": 3,
        "pushed": "yes", "commit": None, "events": []}))
    write_raw(store, "sb-orphan", json.dumps({
        "id": "sb-orphan", "stage": "queued", "events": []}))
    write_raw(store, "sb-earlydone", json.dumps({
        "id": "sb-earlydone", "stage": "built", "status": "done",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z", "events": []}))
    write_raw(store, "sb-pushed", json.dumps({
        "id": "sb-pushed", "stage": "pushed", "status": "active",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "pushed": True, "commit": None, "events": []}))

    report = store.report(now=NOW)

    assert CANARY not in json.dumps(report)
    rows = {row["id"]: row for row in report["jobs"]}
    stuck = rows["sb-stuck"]
    assert stuck["resumable"] is False  # active at done: run_job no-ops forever
    assert stuck["created_at"] is None and stuck["updated_at"] is None
    assert stuck["updated_age_seconds"] is None
    assert stuck["rounds"] is None and stuck["attempts"] is None
    assert stuck["changed_files"] is None and stuck["pushed"] is False
    assert set(stuck["issues"]) == {
        "active_at_done_stage", "bad_created_at", "bad_updated_at",
        "bad_rounds", "bad_attempts", "bad_changed_files", "bad_pushed"}
    orphan = rows["sb-orphan"]
    assert orphan["status"] is None and orphan["resumable"] is False
    assert orphan["terminal"] is False and "missing_status" in orphan["issues"]
    assert "done_status_before_done_stage" in rows["sb-earlydone"]["issues"]
    assert "pushed_without_commit" in rows["sb-pushed"]["issues"]
    counts = report["counts"]
    assert counts["by_status"]["missing"] == 1
    assert counts["resumable"] == 1 and counts["terminal"] == 1
    assert counts["inconsistent"] == 4


def test_report_is_read_only_and_refuses_swapped_jobs_dir(tmp_path):
    store = make_store(tmp_path)
    job = store.create("Real job", now="2026-01-01T00:00:00Z")
    (store.jobs_dir / f"{job['id']}.diff").write_text("diff", encoding="utf-8")
    before = snapshot(store)

    store.report(now=NOW)
    store.report(now=NOW)

    assert snapshot(store) == before

    # jobs/ deleted after open: empty inventory, and report must not
    # recreate it (a read path with a write side effect).
    store.jobs_dir.rename(tmp_path / "moved-jobs")
    report = store.report(now=NOW)
    assert report["counts"]["checkpoints"] == 0 and report["jobs"] == []
    assert not store.jobs_dir.exists()

    # jobs/ swapped for a symlink: fail closed, never inventory the target.
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "sb-planted.json").write_text(
        json.dumps({"id": "sb-planted", "stage": "queued"}), encoding="utf-8")
    store.jobs_dir.symlink_to(outside, target_is_directory=True)
    with pytest.raises(CheckpointError):
        store.report(now=NOW)


def test_report_limit_bounds_rows_but_counts_stay_complete(tmp_path):
    store = make_store(tmp_path)
    for i in range(5):
        store.create(f"Job number {i}", now=f"2026-01-01T00:00:0{i}Z")
    write_raw(store, "sb-corrupt", "{broken")

    report = store.report(limit=2, now=NOW)

    assert len(report["jobs"]) == 2 and len(report["unreadable"]) == 1
    assert report["omitted"] == {"jobs": 3, "unreadable": 0}
    assert report["truncated"] is True
    assert report["counts"]["readable"] == 5
    assert report["counts"]["by_status"]["active"] == 5
    # Deterministic page: the two oldest.
    created = [row["created_at"] for row in report["jobs"]]
    assert created == ["2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z"]


@pytest.mark.parametrize("limit", [0, -1, 1001, True, 1.5, "2", None])
def test_report_refuses_unbounded_or_non_integer_limit(tmp_path, limit):
    store = make_store(tmp_path)
    with pytest.raises(CheckpointError):
        store.report(limit=limit, now=NOW)


@pytest.mark.parametrize("now", [
    "not-a-time", "2026-01-02", 123, datetime(2026, 1, 2),  # naive: no tz
])
def test_report_refuses_bad_now(tmp_path, now):
    store = make_store(tmp_path)
    with pytest.raises(CheckpointError):
        store.report(now=now)


def test_report_accepts_aware_datetime_now(tmp_path):
    store = make_store(tmp_path)
    store.create("Real job", now="2026-01-01T00:00:00Z")

    report = store.report(now=datetime(2026, 1, 2, tzinfo=timezone.utc))

    assert report["generated_at"] == NOW
    assert report["jobs"][0]["updated_age_seconds"] == 86400


def test_report_artifact_symlink_and_fifo_are_refused_not_followed(tmp_path):
    store = make_store(tmp_path)
    job = store.create("Real job", now="2026-01-01T00:00:00Z")
    outside = tmp_path / "secret.diff"
    outside.write_text(CANARY, encoding="utf-8")
    (store.jobs_dir / f"{job['id']}.diff").symlink_to(outside)
    os.mkfifo(store.jobs_dir / f"{job['id']}.pr.md")

    box = {}
    thread = threading.Thread(
        target=lambda: box.setdefault("r", store.report(now=NOW)), daemon=True)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "report blocked on artifact FIFO"

    artifacts = box["r"]["jobs"][0]["artifacts"]
    assert artifacts["diff"] == {"state": "refused", "bytes": None}
    assert artifacts["pr_body"] == {"state": "refused", "bytes": None}
    assert CANARY not in json.dumps(box["r"])


def test_report_scan_cap_declares_truncation(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    for i in range(5):
        store.create(f"Job number {i}", now="2026-01-01T00:00:00Z")
    monkeypatch.setattr(checkpoint_module, "MAX_REPORT_SCAN", 3)

    report = store.report(now=NOW)

    assert report["counts"]["scanned"] == 3
    assert report["counts"]["readable"] == 3
    assert report["truncated"] is True
