import json
import os

from megacook.config import (DEFAULT_TEMPLATE, config_summary, main,
                             render_config_summary)


def test_config_summary_shows_effective_setup_without_secrets(cfg):
    cfg["providers"]["openrouter"]["api_key"] = "sk-should-never-print"
    summary = config_summary(cfg)
    assert summary["server"]["port"] == cfg["server"]["port"]
    names = {p["name"] for p in summary["providers"]}
    assert "openrouter" in names
    assert all("models" in p and "enabled" in p for p in summary["providers"])
    assert "sk-should-never-print" not in json.dumps(summary)
    assert "sk-should-never-print" not in render_config_summary(summary)


def test_config_show_cli_json(tmp_path, monkeypatch, capsys):
    # Hermetic: a locked copy of the shipped template under tmp_path.
    # Never read the developer's real config, never depend on the session
    # fixture locking the shipped template in place, on the autouse dev
    # override, or on whether /etc/megacook exists on the test machine
    # (load() refuses a writable config/dir and, in prod mode, a
    # non-root-owned one with a missing kill-switch directory).
    monkeypatch.setenv("MEGACOOK_DEV_CONFIG", "1")
    text = DEFAULT_TEMPLATE.read_text(encoding="utf-8").replace(
        'kill_switch_path = "/etc/megacook/kill-switch"',
        f'kill_switch_path = "{tmp_path}/kill-switch"')
    assert 'kill_switch_path = "/etc/megacook/kill-switch"' not in text
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(text, encoding="utf-8")
    os.chmod(cfg_path, 0o444)
    os.chmod(tmp_path, 0o555)
    try:
        assert main(["show", "--json", "--config", str(cfg_path)]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["providers"]
        assert "server" in payload
        assert main(["show", "--config", str(cfg_path)]) == 0
        assert "server " in capsys.readouterr().out
    finally:
        os.chmod(tmp_path, 0o755)
        os.chmod(cfg_path, 0o644)


def test_config_show_cli_missing_config_returns_1(tmp_path, capsys):
    assert main(["show", "--config", str(tmp_path / "absent.toml")]) == 1
    assert "config:" in capsys.readouterr().err


def test_config_summary_tolerates_junk_sections():
    summary = config_summary({"providers": [], "server": "x", "cache": "x",
                              "backup": 1, "security": None})
    assert summary["providers"] == [] and summary["server"]["port"] is None
    assert summary["cache_enabled"] is False


def test_config_summary_junk_types_stay_json_safe_and_truthful():
    summary = config_summary({
        "providers": {"p": {"enabled": "false", "models": [{"id": 7}]}},
        "server": {"host": 1, "port": "8080", "state_dir": object()},
        "cache": {"enabled": "yes"},
        "backup": {"keep": True},
        "security": {"kill_switch_path": 3},
    })
    assert summary["providers"] == [
        {"name": "p", "enabled": False, "models": []}]
    assert summary["enabled_providers"] == []
    assert summary["server"] == {"host": None, "port": None, "state_dir": None}
    assert summary["cache_enabled"] is False
    assert summary["backup_keep"] is None
    assert summary["kill_switch_path"] is None
    json.dumps(summary)  # must not raise
    render_config_summary(summary)
