"""Regression: queue rewrites must stay owner-only (0600) under umask 022."""

import json
import os
import stat

import pytest

from megacook.opencode_workers import WorkerPool


@pytest.fixture
def umask_022():
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


def make_pool(tmp_path):
    cfg = {
        "server": {"state_dir": str(tmp_path)},
        "opencode_workers": {"queue_file": str(tmp_path / "opencode_queue.jsonl")},
    }
    return WorkerPool(cfg)


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def tmp_leftovers(pool):
    return [p for p in pool.queue_file.parent.iterdir() if p.name.endswith(".tmp")]


def test_prepend_job_creates_queue_0600_under_umask_022(tmp_path, umask_022):
    pool = make_pool(tmp_path)
    assert pool._prepend_job({"id": "j1", "prompt": "private prompt"}) is True
    assert mode(pool.queue_file) == 0o600
    assert json.loads(pool.queue_file.read_text(encoding="utf-8")) == {
        "id": "j1", "prompt": "private prompt"}
    assert tmp_leftovers(pool) == []


def test_prepend_job_preserves_0600_and_existing_content(tmp_path, umask_022):
    pool = make_pool(tmp_path)
    existing = {"id": "old", "prompt": "keep me"}
    pool.queue_file.write_text(json.dumps(existing) + "\n", encoding="utf-8")
    pool.queue_file.chmod(0o600)

    assert pool._prepend_job({"id": "new", "prompt": "fresh"}) is True

    assert mode(pool.queue_file) == 0o600
    lines = pool.queue_file.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [
        {"id": "new", "prompt": "fresh"}, existing]
    assert tmp_leftovers(pool) == []


def test_prepend_job_tightens_wide_existing_queue(tmp_path, umask_022):
    pool = make_pool(tmp_path)
    pool.queue_file.write_text(json.dumps({"id": "old", "prompt": "x"}) + "\n",
                               encoding="utf-8")
    pool.queue_file.chmod(0o644)

    assert pool._prepend_job({"id": "new", "prompt": "y"}) is True

    assert mode(pool.queue_file) == 0o600
    assert tmp_leftovers(pool) == []


def test_replace_queued_job_preserves_0600_and_content(tmp_path, umask_022):
    pool = make_pool(tmp_path)
    pool.queue_file.write_text(
        json.dumps({"id": "j1", "prompt": "secret"}) + "\n"
        + json.dumps({"id": "j2", "prompt": "untouched"}) + "\n",
        encoding="utf-8",
    )
    pool.queue_file.chmod(0o600)

    assert pool._replace_queued_job("j1", {"id": "j1", "prompt": "replaced"}) is True

    assert mode(pool.queue_file) == 0o600
    lines = pool.queue_file.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [
        {"id": "j1", "prompt": "replaced"}, {"id": "j2", "prompt": "untouched"}]
    assert tmp_leftovers(pool) == []
