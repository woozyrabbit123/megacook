import json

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


def test_config_show_cli_json(capsys):
    # Explicit template path: never read the developer's real config.
    assert main(["show", "--json", "--config", str(DEFAULT_TEMPLATE)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["providers"]
    assert "server" in payload


def test_config_summary_tolerates_junk_sections():
    summary = config_summary({"providers": [], "server": "x", "cache": "x",
                              "backup": 1, "security": None})
    assert summary["providers"] == [] and summary["server"]["port"] is None
    assert summary["cache_enabled"] is False
