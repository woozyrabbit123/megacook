"""Offline config rollback planner: newest valid prior snapshot, key-name
diff only (never values), corrupt/unknown snapshots untrusted, no writes."""
import hashlib
import os
import sqlite3

import pytest

from megacook.backup import TABLES
from megacook.config import DEFAULT_TEMPLATE, validate
from megacook.config_rollback import plan_config_rollback

SECRET = "join-token-SECRET-must-not-echo-12345"
SECRET2 = "other-SECRET-must-not-echo-67890"


def config_text(tmp_path, *, port=8787, token="", extra=""):
    text = DEFAULT_TEMPLATE.read_text()
    text = text.replace('state_dir = "~/.local/state/megacook"',
                        f'state_dir = "{tmp_path / "state"}"')
    text = text.replace('dir = "~/.local/state/megacook/backups"',
                        f'dir = "{tmp_path / "backups"}"')
    text = text.replace("port = 8787", f"port = {port}")
    text = text.replace('join_token = ""', f'join_token = "{token}"')
    return text + extra


def make_cfg(tmp_path):
    import tomllib
    cfg = validate(tomllib.loads(config_text(tmp_path)))
    return cfg


def make_snapshot(tmp_path, name, text, *, manifest=True, corrupt_hash=False,
                  db=True):
    snap = tmp_path / "backups" / name
    snap.mkdir(parents=True)
    if db:
        conn = sqlite3.connect(snap / "megacook.sqlite3")
        try:
            for table in TABLES:
                conn.execute(f"CREATE TABLE {table} (x INTEGER)")
            conn.commit()
        finally:
            conn.close()
    (snap / "config.toml").write_text(text)
    if manifest:
        lines = []
        for member in ("megacook.sqlite3", "config.toml"):
            path = snap / member
            if path.exists():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if corrupt_hash and member == "config.toml":
                    digest = "0" * 64
                lines.append(f"{digest}  {member}")
        (snap / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return snap


def tree_state(root):
    state = {}
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        if path.is_symlink():
            state[rel] = ("link", os.readlink(path))
        elif path.is_file():
            state[rel] = ("file", hashlib.sha256(path.read_bytes()).hexdigest(),
                          path.stat().st_mtime_ns)
        else:
            state[rel] = ("dir", path.stat().st_mtime_ns)
    return state


def test_picks_newest_valid_prior_and_diffs_key_names_only(tmp_path):
    cfg = make_cfg(tmp_path)
    current = tmp_path / "config.toml"
    current.write_text(config_text(tmp_path, port=9999, token=SECRET,
                                   extra='\n[custom]\nonly_current = true\n'))
    make_snapshot(tmp_path, "20260101T000000Z",
                  config_text(tmp_path, port=1111, token=SECRET2))
    good = make_snapshot(
        tmp_path, "20260102T000000Z",
        config_text(tmp_path, port=8787, token=SECRET2,
                    extra='\n[custom]\nonly_candidate = true\n'))
    # Newer but corrupt (manifest hash mismatch) and unknown-named: untrusted.
    make_snapshot(tmp_path, "20260103T000000Z",
                  config_text(tmp_path, port=2222), corrupt_hash=True)
    make_snapshot(tmp_path, "not-a-stamp", config_text(tmp_path, port=3333))
    before = tree_state(tmp_path)

    plan = plan_config_rollback(cfg, current)

    assert plan["ok"] is True
    assert plan["status"] == "ready"
    assert plan["candidate"]["snapshot"] == str(good)
    assert plan["candidate"]["stamp"] == "20260102T000000Z"
    assert plan["current"]["valid"] is True
    # Diff is key names only, from the rollback's point of view.
    assert "server.port" in plan["diff"]["changed"]
    assert "nodes.join_token" in plan["diff"]["changed"]
    assert "<redacted-key>.<redacted-key>" in plan["diff"]["added"]
    assert "<redacted-key>.<redacted-key>" in plan["diff"]["removed"]
    rejected = {r["snapshot"]: r["reason"] for r in plan["rejected"]}
    assert rejected["20260103T000000Z"] == "manifest_mismatch"
    assert rejected["not-a-stamp"] == "unknown_snapshot"
    # Ordered, safe steps; nothing applied by the planner itself.
    actions = [s["action"] for s in plan["steps"]]
    assert actions == ["reverify_candidate", "stop_services",
                       "preserve_current", "install_candidate",
                       "validate_restored", "restart_services"]
    assert [s["order"] for s in plan["steps"]] == list(range(1, 7))
    assert SECRET not in repr(plan) and SECRET2 not in repr(plan)
    assert tree_state(tmp_path) == before


def test_identical_newest_skipped_then_already_current(tmp_path):
    cfg = make_cfg(tmp_path)
    current = tmp_path / "config.toml"
    current.write_text(config_text(tmp_path, port=8787))
    make_snapshot(tmp_path, "20260101T000000Z",
                  config_text(tmp_path, port=1111))
    make_snapshot(tmp_path, "20260102T000000Z",
                  config_text(tmp_path, port=8787))
    plan = plan_config_rollback(cfg, current)
    assert plan["candidate"]["stamp"] == "20260101T000000Z"
    assert plan["skipped_identical"] == 1

    current.write_text(config_text(tmp_path, port=1111))
    plan = plan_config_rollback(cfg, current)
    # Newest differs now, so it is the candidate again.
    assert plan["candidate"]["stamp"] == "20260102T000000Z"

    (tmp_path / "backups" / "20260102T000000Z" / "config.toml").write_text(
        config_text(tmp_path, port=1111))
    snap = tmp_path / "backups" / "20260102T000000Z"
    lines = []
    for member in ("megacook.sqlite3", "config.toml"):
        digest = hashlib.sha256((snap / member).read_bytes()).hexdigest()
        lines.append(f"{digest}  {member}")
    (snap / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    plan = plan_config_rollback(cfg, current)
    assert plan["ok"] is False
    assert plan["status"] == "already_current"
    assert plan["candidate"] is None
    assert plan["steps"] == []


def test_broken_current_still_plans_to_newest_valid(tmp_path):
    cfg = make_cfg(tmp_path)
    current = tmp_path / "config.toml"
    current.write_text(f'join_token = "{SECRET}"\n[broken\n')
    good = make_snapshot(tmp_path, "20260102T000000Z",
                         config_text(tmp_path, token=SECRET2))
    plan = plan_config_rollback(cfg, current)
    assert plan["ok"] is True
    assert plan["current"]["valid"] is False
    assert plan["current"]["error"] in ("unparseable", "invalid")
    assert plan["candidate"]["snapshot"] == str(good)
    assert plan["diff"] is None
    assert SECRET not in repr(plan) and SECRET2 not in repr(plan)


def test_untrusted_variants_never_chosen(tmp_path):
    cfg = make_cfg(tmp_path)
    current = tmp_path / "config.toml"
    current.write_text(config_text(tmp_path, port=9999))
    # Legacy manifest-less, hidden partial, invalid config, future-dated.
    make_snapshot(tmp_path, "20260101T000000Z", config_text(tmp_path),
                  manifest=False)
    make_snapshot(tmp_path, ".partial-20260102T000000Z-x", config_text(tmp_path))
    make_snapshot(tmp_path, "20260103T000000Z", "[server]\nhost = \"0.0.0.0\"\n")
    make_snapshot(tmp_path, "29990101T000000Z", config_text(tmp_path))
    # Symlinked snapshot dir pointing at a perfectly good tree.
    real = make_snapshot(tmp_path, "20260104T000000Z", config_text(tmp_path))
    elsewhere = tmp_path / "elsewhere"
    real.rename(elsewhere)
    os.symlink(elsewhere, tmp_path / "backups" / "20260105T000000Z")
    # Symlinked config member inside an otherwise good snapshot.
    snap = make_snapshot(tmp_path, "20260106T000000Z", config_text(tmp_path))
    (snap / "config.toml").unlink()
    os.symlink(current, snap / "config.toml")

    plan = plan_config_rollback(cfg, current, now=1_800_000_000)

    assert plan["ok"] is False
    assert plan["status"] == "no_valid_snapshot"
    assert plan["candidate"] is None
    reasons = {r["snapshot"]: r["reason"] for r in plan["rejected"]}
    assert reasons["20260101T000000Z"] == "manifest_missing"
    assert reasons["20260103T000000Z"] == "config_invalid"
    assert reasons["29990101T000000Z"] == "future_dated"
    assert reasons["20260105T000000Z"] == "symlink"
    assert reasons["20260106T000000Z"] in ("symlink", "manifest_mismatch",
                                           "untrusted_snapshot")
    assert ".partial-20260102T000000Z-x" not in reasons or \
        reasons[".partial-20260102T000000Z-x"] == "unknown_snapshot"


def test_no_backups_and_bad_cfg(tmp_path):
    cfg = make_cfg(tmp_path)
    current = tmp_path / "config.toml"
    current.write_text(config_text(tmp_path))
    plan = plan_config_rollback(cfg, current)
    assert plan["status"] == "no_valid_snapshot"
    assert plan["rejected"] == []
    with pytest.raises(ValueError):
        plan_config_rollback({"nope": {}}, current)
    with pytest.raises(ValueError):
        plan_config_rollback("not-a-dict", current)


def test_weird_key_names_redacted_and_lists_are_leaves(tmp_path):
    cfg = make_cfg(tmp_path)
    current = tmp_path / "config.toml"
    current.write_text(config_text(
        tmp_path, extra=f'\n[custom]\n"{SECRET}" = 1\n').replace(
        "private_providers = []", 'private_providers = ["openrouter"]'))
    make_snapshot(tmp_path, "20260101T000000Z", config_text(tmp_path))
    plan = plan_config_rollback(cfg, current)
    assert plan["ok"] is True
    # A list is one leaf key, not per-element paths.
    assert "security.private_providers" in plan["diff"]["changed"]
    assert SECRET not in repr(plan)
    assert any("<redacted-key>" in k for k in plan["diff"]["removed"])


def test_cfg_not_mutated_and_missing_current(tmp_path):
    import copy
    cfg = make_cfg(tmp_path)
    frozen = copy.deepcopy(cfg)
    make_snapshot(tmp_path, "20260101T000000Z", config_text(tmp_path))
    plan = plan_config_rollback(cfg, tmp_path / "absent.toml")
    assert cfg == frozen
    assert plan["ok"] is True
    assert plan["current"]["valid"] is False
    assert plan["current"]["error"] == "missing"
    assert plan["diff"] is None


def test_hostile_shapes_do_not_crash_or_leak(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["backup"]["dir"] = tmp_path / "backups"  # Path, not str
    current = tmp_path / "config.toml"
    deep = "x = " + "[" * 200 + "]" * 200 + "\n"
    current.write_text(config_text(tmp_path, extra="\n[custom]\n" + deep))
    make_snapshot(tmp_path, "20260101T000000Z", config_text(tmp_path))
    plan = plan_config_rollback(cfg, current)
    assert plan["ok"] is True
    assert SECRET not in repr(plan)


def test_diff_cap_reported_not_silent(tmp_path):
    cfg = make_cfg(tmp_path)
    current = tmp_path / "config.toml"
    many = "\n[custom]\n" + "".join(f"k{i} = {i}\n" for i in range(10050))
    current.write_text(config_text(tmp_path, port=9999, extra=many))
    make_snapshot(tmp_path, "20260101T000000Z", config_text(tmp_path))
    plan = plan_config_rollback(cfg, current)
    assert plan["ok"] is True
    assert plan["diff"] is None
    assert plan["diff_error"] == "too_large"
