import hashlib
import json
import os
import sqlite3

import pytest

from megacook.archive_export import (
    ArchiveExportError,
    build_archive_export_manifest,
    format_archive_export_manifest,
    verify_manifest,
)
from megacook.backup import backup
from megacook.config import DEFAULT_TEMPLATE, validate

OR = "recursive/flint-v1.1:free"
SECRET = "sk-" + "A" * 24
PROMPT = "my unpublished prompt about the blue door"


def _config(tmp_path, text='[server]\nstate_dir = "state"\n'):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def _insert(store, sql, params=()):
    db = sqlite3.connect(store.path)
    try:
        db.execute(sql, params)
        db.commit()
    finally:
        db.close()


def _entries(manifest):
    return {e["name"]: e for e in manifest["entries"]}


def test_clean_manifest_lists_filtered_entries_hashes_and_size(cfg, store, tmp_path):
    assert store.consume("openrouter", OR)
    config = _config(tmp_path)
    manifest = build_archive_export_manifest(
        validate(cfg), config_file=config, clock=store.clock)

    assert manifest["dry_run"] is True
    assert manifest["writes_performed"] is False
    assert manifest["shareable"] is True
    assert manifest["blocked_reasons"] == []
    entries = _entries(manifest)
    assert "megacook.sqlite3" not in entries  # raw DB is never shareable
    assert entries["tables/buckets.jsonl"]["rows_included"] >= 1
    assert entries["config.toml"]["sha256"] == hashlib.sha256(
        config.read_bytes()).hexdigest()
    assert entries["config.toml"]["bytes"] == config.stat().st_size
    assert entries["quota.initialized"]["bytes"] == 0
    assert entries["quota.initialized"]["sha256"] == hashlib.sha256(b"").hexdigest()
    for entry in manifest["entries"]:
        assert len(entry["sha256"]) == 64
        int(entry["sha256"], 16)
    payload = sum(e["bytes"] for e in manifest["entries"])
    assert manifest["totals"]["payload_bytes"] == payload
    tar = sum(512 + ((e["bytes"] + 511) // 512) * 512
              for e in manifest["entries"]) + 1024
    assert manifest["totals"]["estimated_tar_bytes"] == tar
    assert manifest["totals"]["rows_included"] == sum(
        e.get("rows_included", 0) for e in manifest["entries"])
    checks = {c["id"]: c["status"] for c in manifest["verification_checklist"]}
    assert checks["database_integrity"] == "pass"
    assert checks["included_payload_rescan"] == "pass"
    assert checks["no_writes_performed"] == "pass"
    assert verify_manifest(manifest) == {"ok": True, "problems": []}
    rendered = format_archive_export_manifest(manifest)
    assert "shareable: yes" in rendered
    assert "tables/buckets.jsonl" in rendered


def test_private_secret_and_always_excluded_rows_counted_never_echoed(
        cfg, store, tmp_path):
    cfg["security"]["redact_denylist"] = ["acme-secret-project"]
    cfg["security"]["private_markers"] = ["operation-nightingale"]
    _insert(store, "INSERT INTO cooldowns VALUES(?,?,?)",
            ("person@example.com", 10.0, 1))
    _insert(store, "INSERT INTO cooldowns VALUES(?,?,?)", (SECRET, 10.0, 1))
    _insert(store, "INSERT INTO cooldowns VALUES(?,?,?)",
            ("operation-nightingale", 10.0, 1))
    _insert(store, "INSERT INTO cooldowns VALUES(?,?,?)", ("clean-provider", 10.0, 1))
    _insert(store, "INSERT INTO buckets VALUES(?,?,?,?,?)",
            ("provider:acme-secret-project", 1.0, 1.0, 1.0, 1.0))
    _insert(store, "INSERT INTO events(model,ts,success,latency,error) "
                   "VALUES(?,?,?,?,?)", ("m", 1.0, 0, 0.1, PROMPT + " " + SECRET))
    _insert(store, "INSERT INTO state VALUES(?,?)", ("k", SECRET))
    _insert(store, "INSERT INTO nodes VALUES(?,?,?,?,?,?,?)",
            ("n1", "node", "deadbeef", "10.0.0.1", "{}", 1.0, 1.0))
    _insert(store, "INSERT INTO task_requests(ts,task_id,req_hash) VALUES(?,?,?)",
            (1.0, "task-1", "abc123"))
    _insert(store, "CREATE TABLE mystery (note TEXT)")
    _insert(store, "INSERT INTO mystery VALUES(?)", (PROMPT,))

    manifest = build_archive_export_manifest(
        validate(cfg), config_file=_config(tmp_path), clock=store.clock)
    blob = json.dumps(manifest) + format_archive_export_manifest(manifest)
    for forbidden in (SECRET, PROMPT, "person@example.com",
                      "acme-secret-project", "operation-nightingale",
                      "10.0.0.1", "deadbeef"):
        assert forbidden not in blob
    tables = manifest["tables"]
    assert tables["cooldowns"]["rows_included"] == 1
    assert tables["cooldowns"]["excluded_private"] == 2
    assert tables["cooldowns"]["excluded_secret"] == 1
    assert tables["buckets"]["excluded_private"] == 1
    for name in ("events", "state", "nodes", "task_requests", "mystery"):
        assert tables[name]["disposition"] == "excluded"
        assert tables[name]["rows_included"] == 0
        assert tables[name]["excluded_table"] == 1
    assert manifest["shareable"] is True


def test_corrupt_rows_counted_and_excluded(cfg, store, tmp_path):
    _insert(store, "INSERT INTO cooldowns VALUES(?,?,?)", ("ok", 10.0, 1))
    _insert(store, "INSERT INTO cooldowns VALUES(?,?,?)", ("bad-type", 10.0, b"\x00\x01"))
    _insert(store, "INSERT INTO buckets VALUES(?,?,?,?,?)",
            ("provider:bad", "lots", 1.0, 1.0, 1.0))
    _insert(store, "INSERT INTO buckets VALUES(?,?,?,?,?)",
            ("provider:neg", 1.0, 1.0, 1.0, -5.0))
    _insert(store, "INSERT INTO buckets VALUES(?,?,?,?,?)",
            ("provider:inf", float("inf"), 1.0, 1.0, 1.0))
    _insert(store, "INSERT INTO structured_counts VALUES(?,?,?,?)",
            ("bad\x01model", 1, 0, 1.0))
    _insert(store, "INSERT INTO structured_counts VALUES(?,?,?,?)",
            ("x" * 5000, 1, 0, 1.0))

    manifest = build_archive_export_manifest(
        validate(cfg), config_file=_config(tmp_path), clock=store.clock)
    tables = manifest["tables"]
    assert tables["cooldowns"]["rows_included"] == 1
    assert tables["cooldowns"]["excluded_corrupt"] == 1
    assert tables["buckets"]["excluded_corrupt"] == 3
    assert tables["structured_counts"]["excluded_corrupt"] == 2
    assert manifest["totals"]["excluded_corrupt"] == 6
    assert manifest["shareable"] is True
    checks = {c["id"]: c["status"] for c in manifest["verification_checklist"]}
    assert checks["corrupt_rows_excluded"] == "warn"


def test_schema_drift_table_fails_closed(cfg, store, tmp_path):
    _insert(store, "ALTER TABLE cooldowns ADD COLUMN note TEXT")
    _insert(store, "INSERT INTO cooldowns VALUES(?,?,?,?)",
            ("clean", 10.0, 1, SECRET))
    manifest = build_archive_export_manifest(
        validate(cfg), config_file=_config(tmp_path), clock=store.clock)
    assert manifest["tables"]["cooldowns"]["rows_included"] == 0
    assert manifest["tables"]["cooldowns"]["excluded_corrupt"] == 1
    assert SECRET not in json.dumps(manifest)


@pytest.mark.parametrize("text,reason", [
    (f'api_key = "{SECRET}"\n', "secret"),
    ('api_key = "short-plain-value"\n', "secret"),
    ('owner = "person@example.com"\n', "private"),
])
def test_unsafe_config_excluded_wholesale(cfg, store, tmp_path, text, reason):
    config = _config(tmp_path, text)
    manifest = build_archive_export_manifest(
        validate(cfg), config_file=config, clock=store.clock)
    assert "config.toml" not in _entries(manifest)
    assert manifest["config"] == {"disposition": "excluded", "reason": reason}
    assert SECRET not in json.dumps(manifest)
    assert "person@example.com" not in json.dumps(manifest)
    assert manifest["shareable"] is True


def test_config_symlink_and_binary_excluded(cfg, store, tmp_path):
    target = _config(tmp_path, f'api_key = "{SECRET}"\n')
    link = tmp_path / "link.toml"
    link.symlink_to(target)
    manifest = build_archive_export_manifest(
        validate(cfg), config_file=link, clock=store.clock)
    assert manifest["config"]["reason"] == "symlink"
    assert SECRET not in json.dumps(manifest)

    binary = tmp_path / "binary.toml"
    binary.write_bytes(b"\xff\xfe\x00secret")
    manifest = build_archive_export_manifest(
        validate(cfg), config_file=binary, clock=store.clock)
    assert manifest["config"]["reason"] == "corrupt"
    assert "config.toml" not in _entries(manifest)


def test_denylist_unavailable_or_bad_pattern_blocks(cfg, store, tmp_path):
    cfg["security"]["redact_denylist_file"] = str(tmp_path / "missing-denylist")
    manifest = build_archive_export_manifest(
        validate(cfg), config_file=_config(tmp_path), clock=store.clock)
    assert manifest["shareable"] is False
    assert manifest["entries"] == []
    assert "denylist_unavailable" in manifest["blocked_reasons"]

    cfg["security"]["redact_denylist_file"] = ""
    cfg["security"]["private_patterns"] = ["(["]
    manifest = build_archive_export_manifest(
        cfg, config_file=_config(tmp_path), clock=store.clock)
    assert manifest["shareable"] is False
    assert manifest["entries"] == []
    assert "invalid_private_pattern" in manifest["blocked_reasons"]


def test_missing_symlink_corrupt_or_incomplete_db_blocks(cfg, store, tmp_path):
    config = _config(tmp_path)
    state = tmp_path / "state"
    db = state / "megacook.sqlite3"
    real = db.read_bytes()

    db.unlink()
    manifest = build_archive_export_manifest(validate(cfg), config_file=config)
    assert manifest["shareable"] is False and manifest["entries"] == []
    assert "database_missing" in manifest["blocked_reasons"]

    db.symlink_to(config)
    manifest = build_archive_export_manifest(validate(cfg), config_file=config)
    assert "database_symlink" in manifest["blocked_reasons"]
    db.unlink()

    db.write_bytes(b"not a database at all" * 10)
    manifest = build_archive_export_manifest(validate(cfg), config_file=config)
    assert manifest["shareable"] is False and manifest["entries"] == []
    assert manifest["blocked_reasons"]

    db.write_bytes(real)
    _insert(store, "DROP TABLE cooldowns")
    manifest = build_archive_export_manifest(validate(cfg), config_file=config)
    assert "core_tables_missing" in manifest["blocked_reasons"]
    assert manifest["entries"] == []


def test_manifest_writes_nothing(cfg, store, tmp_path):
    assert store.consume("openrouter", OR)
    config = _config(tmp_path)

    def snapshot():
        out = {}
        for root in (tmp_path / "state", tmp_path):
            for path in sorted(root.iterdir()):
                if path.is_file() and not path.is_symlink():
                    out[str(path)] = (hashlib.sha256(path.read_bytes()).hexdigest(),
                                      path.stat().st_mtime_ns, path.stat().st_size)
        return out

    before = snapshot()
    build_archive_export_manifest(validate(cfg), config_file=config,
                                  clock=store.clock)
    assert snapshot() == before


def test_backup_snapshots_inventoried_but_never_included(cfg, store, tmp_path):
    assert store.consume("openrouter", OR)
    config = tmp_path / "config.toml"
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"',
        f'state_dir = "{cfg["server"]["state_dir"]}"')
    text = text.replace('dir = "~/.local/state/megacook/backups"',
                        f'dir = "{tmp_path / "backups"}"')
    config.write_text(text)
    cfg["backup"] = {"dir": str(tmp_path / "backups"), "keep": 3}
    snap = backup(validate(cfg), config, clock=store.clock)

    manifest = build_archive_export_manifest(
        validate(cfg), config_file=config, clock=store.clock,
        include_backup_inventory=True)
    assert manifest["backups"]["count"] == 1
    assert manifest["backups"]["latest"] == snap.name
    assert manifest["backups"]["included"] is False
    assert all(snap.name not in e["name"] for e in manifest["entries"])


def test_verify_manifest_detects_tampering(cfg, store, tmp_path):
    manifest = build_archive_export_manifest(
        validate(cfg), config_file=_config(tmp_path), clock=store.clock)
    tampered = json.loads(json.dumps(manifest))
    tampered["totals"]["payload_bytes"] += 1
    result = verify_manifest(tampered)
    assert result["ok"] is False
    assert "payload_bytes_mismatch" in result["problems"]

    tampered = json.loads(json.dumps(manifest))
    tampered["entries"][0]["sha256"] = "not-a-hash"
    assert "invalid_entry_hash" in verify_manifest(tampered)["problems"]

    tampered = json.loads(json.dumps(manifest))
    tampered["blocked_reasons"] = ["database_missing"]
    assert "shareable_with_blockers" in verify_manifest(tampered)["problems"]
    assert verify_manifest({"nonsense": True})["ok"] is False
    assert verify_manifest(None)["ok"] is False


def test_invalid_cfg_and_clock_raise_sanitised(cfg, tmp_path):
    with pytest.raises(ArchiveExportError):
        build_archive_export_manifest({"server": {}}, config_file=_config(tmp_path))
    with pytest.raises(ArchiveExportError):
        build_archive_export_manifest(cfg, config_file=_config(tmp_path),
                                      clock=lambda: float("nan"))
    with pytest.raises(ArchiveExportError):
        build_archive_export_manifest("not-a-cfg")


def test_planted_table_name_never_echoed(cfg, store, tmp_path):
    _insert(store, f'CREATE TABLE "{SECRET}" (note TEXT)')
    _insert(store, f'INSERT INTO "{SECRET}" VALUES(?)', (PROMPT,))
    manifest = build_archive_export_manifest(
        validate(cfg), config_file=_config(tmp_path), clock=store.clock)
    blob = json.dumps(manifest) + format_archive_export_manifest(manifest)
    assert SECRET not in blob and PROMPT not in blob
    assert manifest["tables"]["unrecognised_table"]["excluded_table"] == 1
    assert manifest["shareable"] is True
    assert verify_manifest(manifest)["ok"] is True


def test_blocked_manifest_verifies_and_tampered_render_is_safe(cfg, store, tmp_path):
    cfg["security"]["redact_denylist_file"] = str(tmp_path / "missing")
    manifest = build_archive_export_manifest(
        validate(cfg), config_file=_config(tmp_path), clock=store.clock)
    assert verify_manifest(manifest) == {"ok": True, "problems": []}
    manifest["verification_checklist"].append(
        {"id": "x", "status": "pass", "detail": SECRET})
    manifest["entries"] = [{"name": SECRET, "bytes": 1, "sha256": "0" * 64}]
    assert SECRET not in format_archive_export_manifest(manifest)
