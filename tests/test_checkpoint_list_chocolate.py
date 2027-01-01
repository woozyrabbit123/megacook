"""Read-only checkpoint inventory: `python3 -m megacook.worker_checkpoint`.

Checkpoints existed with no inventory: the only enumeration
(CheckpointStore.all_checkpoints/summary) quarantines (moves) corrupt files
and the store constructor mkdirs/chmods, so merely looking mutated state.
These tests pin list/show as strictly read-only, bounded, and fail-closed:
symlink/corrupt/oversized entries are never presented as resumable.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from megacook import worker_checkpoint as wc
from megacook.worker_checkpoint import CheckpointStore, checkpoint_key

ROOT = Path(__file__).resolve().parent.parent
NOW = 1_800_000_000.0


def make(root, job_id="job-1", status="resumable", *, owner=None,
         updated=NOW - 120, spec=True, **extra):
    store = CheckpointStore(root)
    cp = {"version": 1, "job_id": job_id, "status": status,
          "created_at": updated - 60, "updated_at": updated,
          "heartbeat_at": updated, "steps": 3, "resume_count": 1,
          "attempt_index": 0, "attempts": [], "tokens": {"total": 42},
          "owner": owner, "child_pid": None, "child_start": None,
          "session_id": "sess-1", "model": "free/model", "error": None}
    cp.update(extra)
    store.save(cp, touch=False)
    if spec:
        store.save_job(job_id, {"id": job_id, "prompt": "secret prompt"})
    return store


def dead_owner():
    return {"pid": 999_999, "start": 1, "instance": "gone"}


def snapshot(root):
    out = {}
    for p in sorted(Path(root).rglob("*")):
        st = p.lstat()
        out[str(p.relative_to(root))] = (
            st.st_mode, st.st_size, st.st_mtime_ns,
            p.read_bytes() if p.is_file() and not p.is_symlink() else None)
    return out


# --- inventory verdicts ---------------------------------------------------

def test_list_resumable_terminal_and_active(tmp_path):
    root = tmp_path / "cp"
    make(root, "job-resume", "resumable", owner=dead_owner())
    make(root, "job-done", "done", owner=dead_owner(), updated=NOW - 3600)
    make(root, "job-live", "running", owner=wc.current_owner("me"))
    inv = wc.inventory(root, now=NOW)
    by_id = {e["job_id"]: e for e in inv["checkpoints"]}
    assert inv["total"] == 3 and inv["shown"] == 3 and not inv["truncated"]
    r = by_id["job-resume"]
    assert r["status"] == "resumable" and r["verdict"] == "resumable"
    assert r["resumable"] is True and r["age_seconds"] == 120
    assert r["steps"] == 3 and r["has_job_spec"] is True
    assert by_id["job-done"]["verdict"] == "terminal"
    assert by_id["job-done"]["resumable"] is False
    live = by_id["job-live"]
    assert live["verdict"] == "active" and live["resumable"] is False
    assert live["owner_alive"] is True
    # newest first
    assert inv["checkpoints"][0]["age_seconds"] <= inv["checkpoints"][-1]["age_seconds"]


def test_orphaned_running_is_resumable_but_missing_spec_is_not(tmp_path):
    root = tmp_path / "cp"
    make(root, "job-orphan", "running", owner=dead_owner())
    make(root, "job-nospec", "resumable", owner=dead_owner(), spec=False)
    by_id = {e["job_id"]: e for e in wc.inventory(root, now=NOW)["checkpoints"]}
    assert by_id["job-orphan"]["verdict"] == "orphaned"
    assert by_id["job-orphan"]["resumable"] is True
    assert by_id["job-nospec"]["resumable"] is False
    assert by_id["job-nospec"]["verdict"] == "corrupt"
    assert "job spec" in by_id["job-nospec"]["reason"]


def test_no_owner_recorded_fails_closed(tmp_path):
    root = tmp_path / "cp"
    make(root, "job-1", "claimed", owner=None)
    (entry,) = wc.inventory(root, now=NOW)["checkpoints"]
    assert entry["resumable"] is False and entry["verdict"] == "unknown-owner"


def test_corrupt_and_symlink_never_resumable_and_not_quarantined(tmp_path):
    root = tmp_path / "cp"
    make(root, "job-good", "resumable", owner=dead_owner())
    # corrupt JSON with a spec naming the job
    store = CheckpointStore(root)
    store.save_job("job-bad", {"id": "job-bad"})
    (root / (checkpoint_key("job-bad") + ".json")).write_text("{not json")
    # symlink to a perfectly valid resumable checkpoint elsewhere
    outside = tmp_path / "outside.json"
    outside.write_text((root / (checkpoint_key("job-good") + ".json")).read_text()
                       .replace("job-good", "job-link"))
    os.symlink(outside, root / (checkpoint_key("job-link") + ".json"))
    before = snapshot(root)
    inv = wc.inventory(root, now=NOW)
    assert snapshot(root) == before  # read-only: nothing moved/created
    assert not (root / "quarantine").exists()
    by_key = {e["key"]: e for e in inv["checkpoints"]}
    bad = by_key[checkpoint_key("job-bad")]
    assert bad["status"] == "corrupt" and bad["verdict"] == "corrupt"
    assert bad["resumable"] is False and bad["job_id"] == "job-bad"
    link = by_key[checkpoint_key("job-link")]
    assert link["verdict"] == "corrupt" and link["resumable"] is False
    assert "symlink" in link["reason"]
    assert inv["counts"]["corrupt"] == 2


def test_schema_mismatch_and_oversized_are_corrupt(tmp_path):
    root = tmp_path / "cp"
    make(root, "job-1", "resumable", owner=dead_owner())
    path = root / (checkpoint_key("job-1") + ".json")
    data = json.loads(path.read_text())
    data["job_id"] = "someone-else"  # filename no longer matches content
    path.write_text(json.dumps(data))
    make(root, "job-big", "resumable", owner=dead_owner(),
         answer="x" * (wc.MAX_CHECKPOINT_BYTES + 1))
    by_key = {e["key"]: e for e in wc.inventory(root, now=NOW)["checkpoints"]}
    assert by_key[checkpoint_key("job-1")]["verdict"] == "corrupt"
    big = by_key[checkpoint_key("job-big")]
    assert big["verdict"] == "corrupt" and big["resumable"] is False
    assert "too large" in big["reason"]


def test_fifo_checkpoint_does_not_block_and_is_corrupt(tmp_path):
    root = tmp_path / "cp"
    root.mkdir()
    os.mkfifo(root / (checkpoint_key("job-fifo") + ".json"))
    (entry,) = wc.inventory(root, now=NOW)["checkpoints"]
    assert entry["verdict"] == "corrupt" and entry["resumable"] is False


def test_limit_bounds_output_and_reports_truncation(tmp_path):
    root = tmp_path / "cp"
    for i in range(5):
        make(root, f"job-{i}", "done", owner=dead_owner(), updated=NOW - i)
    inv = wc.inventory(root, limit=2, now=NOW)
    assert inv["total"] == 5 and inv["shown"] == 2 and inv["truncated"] is True
    assert inv["counts"]["done"] == 5  # counts cover the whole scan
    with pytest.raises(ValueError):
        wc.inventory(root, limit=0, now=NOW)
    with pytest.raises(ValueError):
        wc.inventory(root, limit=wc.MAX_LIMIT + 1, now=NOW)


def test_missing_root_is_empty_and_not_created(tmp_path):
    root = tmp_path / "nope"
    inv = wc.inventory(root, now=NOW)
    assert inv["total"] == 0 and inv["exists"] is False
    assert not root.exists()
    assert wc.show_checkpoint(root, "job-1", now=NOW) is None
    assert not root.exists()


def test_symlink_root_fails_closed(tmp_path):
    real = tmp_path / "real"
    make(real, "job-1", "resumable", owner=dead_owner())
    link = tmp_path / "link"
    os.symlink(real, link)
    with pytest.raises(wc.CheckpointError):
        wc.inventory(link, now=NOW)


def test_orphan_job_specs_counted(tmp_path):
    root = tmp_path / "cp"
    store = CheckpointStore(root)
    store.save_job("job-gone", {"id": "job-gone"})
    make(root, "job-1", "done", owner=dead_owner())
    inv = wc.inventory(root, now=NOW)
    assert inv["orphan_job_specs"] == 1 and inv["total"] == 1


def test_show_returns_detail_without_prompt_or_answer(tmp_path):
    root = tmp_path / "cp"
    make(root, "job-1", "resumable", owner=dead_owner(), answer="the answer")
    entry = wc.show_checkpoint(root, "job-1", now=NOW)
    assert entry["verdict"] == "resumable" and entry["resumable"] is True
    assert entry["model"] == "free/model" and entry["tokens_total"] == 42
    blob = json.dumps(entry)
    assert "secret prompt" not in blob and "the answer" not in blob
    assert wc.show_checkpoint(root, "job-absent", now=NOW) is None


def test_show_corrupt_checkpoint(tmp_path):
    root = tmp_path / "cp"
    root.mkdir()
    (root / (checkpoint_key("job-1") + ".json")).write_text("[]")
    entry = wc.show_checkpoint(root, "job-1", now=NOW)
    assert entry["verdict"] == "corrupt" and entry["resumable"] is False


# --- CLI ------------------------------------------------------------------

def run_cli(*args, env=None):
    e = dict(os.environ, **(env or {}))
    return subprocess.run([sys.executable, "-m", "megacook.worker_checkpoint", *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=30, env=e)


def test_cli_list_json_and_text(tmp_path):
    root = tmp_path / "cp"
    make(root, "job-1", "resumable", owner=dead_owner(),
         updated=time.time() - 90)
    r = run_cli("list", "--dir", str(root), "--json")
    assert r.returncode == 0, r.stderr
    inv = json.loads(r.stdout)
    assert inv["checkpoints"][0]["job_id"] == "job-1"
    assert inv["checkpoints"][0]["resumable"] is True
    r = run_cli("list", "--dir", str(root), "--limit", "1")
    assert r.returncode == 0 and "job-1" in r.stdout and "resumable" in r.stdout
    r = run_cli("list", "--dir", str(root), "--limit", "0")
    assert r.returncode == 2


def test_cli_show_exit_codes(tmp_path):
    root = tmp_path / "cp"
    make(root, "job-1", "resumable", owner=dead_owner(), updated=time.time())
    r = run_cli("show", "job-1", "--dir", str(root), "--json")
    assert r.returncode == 0 and json.loads(r.stdout)["job_id"] == "job-1"
    r = run_cli("show", "job-absent", "--dir", str(root))
    assert r.returncode == 1
    (root / (checkpoint_key("job-1") + ".json")).write_text("{bad")
    r = run_cli("show", "job-1", "--dir", str(root))
    assert r.returncode == 3 and "corrupt" in r.stdout


def test_cli_text_output_neutralises_terminal_escapes(tmp_path):
    root = tmp_path / "cp"
    make(root, "job-1", "failed", owner=dead_owner(), updated=time.time(),
         error="\x1b[31mboom\x1b[0m\nforged line")
    r = run_cli("show", "job-1", "--dir", str(root))
    assert r.returncode == 0
    assert "\x1b" not in r.stdout and "forged line" in r.stdout
    assert r.stdout.count("\n") == 20  # one line per field; error forges none


def test_cli_env_dir_and_missing_dir(tmp_path):
    root = tmp_path / "cp"
    make(root, "job-1", "done", owner=dead_owner(), updated=time.time())
    r = run_cli("list", "--json", env={"MEGACOOK_CHECKPOINT_DIR": str(root)})
    assert r.returncode == 0 and json.loads(r.stdout)["total"] == 1
    r = run_cli("list", "--dir", str(tmp_path / "missing"), "--json")
    assert r.returncode == 0 and json.loads(r.stdout)["total"] == 0
    assert not (tmp_path / "missing").exists()


def test_resumable_status_with_live_owner_is_active_not_resumable(tmp_path):
    root = tmp_path / "cp"
    make(root, "job-1", "resumable", owner=wc.current_owner("me"))
    (entry,) = wc.inventory(root, now=NOW)["checkpoints"]
    assert entry["verdict"] == "active" and entry["resumable"] is False


def test_events_symlink_fails_closed(tmp_path):
    root = tmp_path / "cp"
    make(root, "job-1", "resumable", owner=dead_owner())
    os.symlink("/etc/passwd", root / (checkpoint_key("job-1") + ".events.jsonl"))
    (entry,) = wc.inventory(root, now=NOW)["checkpoints"]
    assert entry["verdict"] == "corrupt" and entry["resumable"] is False
    assert "events" in entry["reason"]


def test_show_spec_without_checkpoint_is_missing_not_absent(tmp_path):
    root = tmp_path / "cp"
    CheckpointStore(root).save_job("job-1", {"id": "job-1"})
    entry = wc.show_checkpoint(root, "job-1", now=NOW)
    assert entry["status"] == "missing" and entry["resumable"] is False
    r = run_cli("show", "job-1", "--dir", str(root))
    assert r.returncode == 3


def test_inventory_byte_budget_bounds_total_reads(tmp_path, monkeypatch):
    root = tmp_path / "cp"
    for i in range(4):
        make(root, f"job-{i}", "done", owner=dead_owner(), updated=NOW - i)
    monkeypatch.setattr(wc, "MAX_INVENTORY_BYTES", 10)
    inv = wc.inventory(root, now=NOW)
    assert inv["total"] == 4
    assert all(e["resumable"] is False for e in inv["checkpoints"])
    assert inv["counts"].get("unread", 0) >= 1


def test_resolve_dir_precedence(tmp_path):
    assert wc.resolve_checkpoint_dir(str(tmp_path), env={}) == tmp_path
    env = {"MEGACOOK_CHECKPOINT_DIR": str(tmp_path / "a"),
           "MEGACOOK_STATE_DIR": str(tmp_path / "b")}
    assert wc.resolve_checkpoint_dir(env=env) == tmp_path / "a"
    env = {"MEGACOOK_STATE_DIR": str(tmp_path / "b"), "HOME": str(tmp_path)}
    assert wc.resolve_checkpoint_dir(env=env) == tmp_path / "b" / "opencode-checkpoints"
    with pytest.raises(wc.CheckpointError):
        wc.resolve_checkpoint_dir(config_arg=str(tmp_path / "absent.toml"), env={})
