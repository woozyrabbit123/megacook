import json
from megacook.sendguard import KeyStore, main, status

def test_status_missing_store_creates_nothing(tmp_path):
    store = tmp_path / "sub" / "keys.db"
    out = status(store, tmp_path / "KILL", owner="Owner+tag@Example.COM", plus_addressing="strip")
    assert out["store_kind"] == "missing" and out["reserved_count"] is None
    assert out["owner_domain"] == "example.com" and not tmp_path.joinpath("sub").exists()
    assert "Owner" not in json.dumps(out)

def test_status_counts_reservations_without_keys(tmp_path):
    store = tmp_path / "keys.db"
    ks = KeyStore(store); ks.reserve("task-secret-key-1"); ks.reserve("task-secret-key-2")
    out = status(store)
    assert out["reserved_count"] == 2 and out["oldest_reserved_at"] <= out["newest_reserved_at"]
    assert "task-secret" not in json.dumps(out)

def test_status_kill_switch_symlink_and_corrupt(tmp_path):
    kill = tmp_path / "KILL"; kill.touch()
    assert status(None, kill)["kill_switch_active"] is True
    real = tmp_path / "real.db"; real.write_bytes(b"not sqlite")
    link = tmp_path / "link.db"; link.symlink_to(real)
    assert status(link)["store_kind"] == "symlink"
    out = status(real)
    assert out["reserved_count"] is None and out["error"]

def test_cli_exit_codes(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    assert main(["status", "--store", str(tmp_path / "none.db")]) == 0
    kill = tmp_path / "KILL"; kill.touch()
    assert main(["status", "--kill-switch", str(kill)]) == 1
    json.loads(capsys.readouterr().out.split("}\n", 1)[0] + "}")

def test_status_env_kill_switch_is_active(tmp_path, monkeypatch):
    # vet() refuses on MEGACOOK_KILL_SWITCH even with no configured path;
    # status must not report "off"/exit 0 in that state.
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    assert status()["kill_switch_active"] is True
    assert main(["status"]) == 1

def test_status_uncheckpointed_wal_fails_closed(tmp_path):
    import sqlite3
    store = tmp_path / "keys.db"
    ks = KeyStore(store); ks.reserve("k1")
    db = sqlite3.connect(store)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("INSERT INTO sent_keys VALUES('k2', 1)"); db.commit()
    try:
        out = status(store)
        assert out["reserved_count"] is None and "WAL" in out["error"]
    finally:
        db.close()
