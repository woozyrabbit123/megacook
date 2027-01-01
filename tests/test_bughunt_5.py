"""Regression tests for the bughunt-5 fixes.

Each test was written against the bug first and failed on unmodified main:
backup verify onto itself hung after unlinking the source, NaN rate limits
allowed unlimited consult sends, a NaN eval timeout disabled the timeout,
untrusted catalogue ids injected lines into proposed config/code, and a
symlink bypassed the consult guard's private-store path refusal.
"""
import hashlib
import json
import sqlite3
import threading
import tomllib
from pathlib import Path

import pytest

from megacook import backup as backup_mod
from megacook.consult.errors import PolicyRefusal, UsageError
from megacook.consult.guard import read_context
from megacook.consult.ratelimit import RateLimiter
from megacook.evalset import EvalSetError, validate_oracle
from megacook.freewatch import render_proposal

REPO = Path(__file__).resolve().parent.parent


def _make_snapshot(snap: Path) -> Path:
    snap.mkdir(parents=True)
    db = snap / "megacook.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute("create table t (x integer)")
    conn.execute("insert into t values (42)")
    conn.commit()
    conn.close()
    (snap / "config.toml").write_text("[x]\n", encoding="utf-8")
    lines = [
        f"{hashlib.sha256((snap / name).read_bytes()).hexdigest()}  {name}"
        for name in ("megacook.sqlite3", "config.toml")
    ]
    (snap / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return snap


def test_backup_verify_onto_snapshot_itself_refuses_and_preserves_it(tmp_path):
    snap = _make_snapshot(tmp_path / "snap")
    cfg = {"server": {"state_dir": str(tmp_path / "state")},
           "backup": {"dir": str(tmp_path), "keep": 3}}
    outcome = {}

    def run():
        try:
            outcome["result"] = backup_mod.verify(cfg, snap=snap, dest_dir=snap)
        except BaseException as exc:  # noqa: BLE001 - asserted below
            outcome["error"] = exc

    # Thread + join timeout: the buggy code unlinked the source database and
    # then hung in sqlite backup onto itself instead of refusing.
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=10)
    assert not worker.is_alive(), "verify(dest_dir=snap) hung instead of refusing"
    assert isinstance(outcome.get("error"), backup_mod.BackupError), outcome
    conn = sqlite3.connect(snap / "megacook.sqlite3")
    try:
        assert conn.execute("select x from t").fetchall() == [(42,)]
    finally:
        conn.close()
    assert (snap / "config.toml").read_text(encoding="utf-8") == "[x]\n"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1])
def test_ratelimit_nonfinite_or_negative_override_fails_closed(tmp_path, bad):
    (tmp_path / "limits.json").write_text(json.dumps(
        {"surfaces": {"claude": {"min_gap_seconds": bad,
                                 "max_per_hour": bad,
                                 "max_per_day": bad}}}), encoding="utf-8")
    limiter = RateLimiter(home=tmp_path, clock=lambda: 1_000_000.0)
    with pytest.raises(UsageError):
        limiter.reserve("claude", now=1_000_000.0)


def test_ratelimit_nonfinite_usage_timestamp_fails_closed(tmp_path):
    (tmp_path / "limits-usage.json").write_text(
        json.dumps({"claude": [float("inf")]}), encoding="utf-8")
    limiter = RateLimiter(home=tmp_path, clock=lambda: 1_000_000.0)
    with pytest.raises(UsageError):
        limiter.check("claude", now=1_000_000.0)


def test_evalset_command_timeout_must_be_finite():
    with pytest.raises(EvalSetError):
        validate_oracle(
            {"type": "command", "argv": ["python3", "-c", "pass"],
             "timeout_s": float("nan")}, "task-1")


def test_freewatch_proposal_escapes_untrusted_catalogue_ids():
    evil_toml = 'x"\nenabled = true\n#'
    edits = render_proposal(REPO, {"nvidia": [evil_toml]})
    # The proposed config must still parse, and the injected line must not
    # have become a real enabled=true setting on any model block.
    parsed = tomllib.loads(edits["megacook/config.toml"])
    nvidia_models = parsed["providers"]["nvidia"]["models"]
    injected = [m for m in nvidia_models if m.get("id") == evil_toml]
    assert injected and injected[0].get("enabled") is False
    # The proposed Python must still compile with the id as one string
    # literal, not as injected source lines.
    evil_py = 'x",\nimport os  # injected\n#'
    edits = render_proposal(REPO, {"zen": [evil_py]})
    compile(edits["megacook/opencode_workers.py"], "opencode_workers.py", "exec")
    assert "\nimport os  # injected\n" not in edits["megacook/opencode_workers.py"]


def test_consult_guard_refuses_symlink_into_private_store(tmp_path):
    private = tmp_path / ".config" / "megacook"
    private.mkdir(parents=True)
    env_file = private / "env"
    env_file.write_text("SOME_API_KEY=not-a-real-secret\n", encoding="utf-8")
    link = tmp_path / "notes.txt"
    link.symlink_to(env_file)
    with pytest.raises(PolicyRefusal):
        read_context([str(link)])
