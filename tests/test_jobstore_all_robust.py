"""Regression: JobStore.all() must tolerate non-job JSON files in jobs/.

A stray JSON list, scalar or job-shaped dict without a valid id/stage used to
crash ``all()`` (and therefore ``active()`` and ``read_status()``) because the
sort key assumed every parsed value was a job dict.
"""
import json

from megacook.selfbuild.checkpoint import JobStore
from megacook.selfbuild.service import read_status


def make_store(tmp_path):
    return JobStore(tmp_path / "state")


def write_raw(store, name, value):
    store.path(name).write_text(json.dumps(value), encoding="utf-8")


def test_all_active_and_read_status_skip_non_job_json(tmp_path):
    store = make_store(tmp_path)
    late = store.create("Late job", now="2026-01-02T00:00:00Z")
    early = store.create("Early job", now="2026-01-01T00:00:00Z")
    store.update(late, status="done")

    # Files that parse as JSON but are not job checkpoints.
    write_raw(store, "sb-list", [1, 2, 3])
    write_raw(store, "sb-scalar", 42)
    write_raw(store, "sb-string", "not a job")
    write_raw(store, "sb-null", None)
    write_raw(store, "sb-no-id", {"stage": "queued", "status": "active"})
    write_raw(store, "sb-int-id", {"id": 7, "stage": "queued", "status": "active"})
    write_raw(store, "sb-bad-stage", {"id": "sb-bad-stage", "stage": "bogus",
                                      "status": "active"})
    write_raw(store, "sb-mismatch", {"id": "sb-other", "stage": "queued",
                                     "status": "active"})
    # Existing behaviour: corrupt JSON is still skipped.
    store.path("sb-corrupt").write_text("{not valid json", encoding="utf-8")

    jobs = store.all()
    assert [j["id"] for j in jobs] == [early["id"], late["id"]]

    active = store.active()
    assert [j["id"] for j in active] == [early["id"]]

    status = read_status(store)
    assert [j["id"] for j in status["jobs"]] == [early["id"], late["id"]]


def test_all_tolerates_non_string_created_at(tmp_path):
    store = make_store(tmp_path)
    good = store.create("Normal job", now="2026-01-01T00:00:00Z")
    odd = store.path("sb-odd")
    odd.write_text(json.dumps({"id": "sb-odd", "stage": "queued",
                               "status": "active", "created_at": 123}),
                   encoding="utf-8")

    jobs = store.all()

    assert [j["id"] for j in jobs] == ["sb-odd", good["id"]]
