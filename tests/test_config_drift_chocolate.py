"""Config drift flow: effective config vs packaged template, names only."""
import copy
import json
import tomllib

import pytest

from megacook.config import DEFAULT_TEMPLATE
from megacook.config_drift import DriftError, drift_report, render_drift


def template():
    with DEFAULT_TEMPLATE.open("rb") as fh:
        return tomllib.load(fh)


def paths(entries):
    return {e["path"] for e in entries}


def test_identical_to_template_has_no_drift_or_risk():
    report = drift_report(template())
    assert report["ok"] is True
    assert report["has_drift"] is False
    assert report["added"] == report["removed"] == report["changed"] == []
    assert report["risks"] == []
    assert report["counts"] == {"added": 0, "removed": 0, "changed": 0, "risks": 0}


def test_added_removed_changed_by_name_and_section():
    eff = template()
    eff["server"]["port"] = 9999                       # changed
    del eff["ranking"]["half_life_seconds"]            # removed
    eff["custom"] = {"widget": True}                   # added section+key
    eff["providers"]["groq"]["models"][0]["rpm"] = 99  # changed model leaf
    report = drift_report(eff)
    assert report["has_drift"] is True
    assert "server.port" in paths(report["changed"])
    assert "ranking.half_life_seconds" in paths(report["removed"])
    assert "custom.widget" in paths(report["added"])
    assert "providers.groq.models[openai/gpt-oss-20b].rpm" in paths(report["changed"])
    entry = next(e for e in report["changed"] if e["path"] == "server.port")
    assert entry["section"] == "server" and entry["key"] == "port"
    assert entry["kind"] == "changed"
    # Values are never echoed, even innocuous ones.
    assert "9999" not in json.dumps(report)


def test_optional_defaults_do_not_count_as_drift():
    eff = template()
    del eff["backup"]      # OPTIONAL_DEFAULTS supplies it
    del eff["heartbeat"]
    report = drift_report(eff)
    assert not [p for p in paths(report["removed"]) if p.startswith(("backup.", "heartbeat."))]


def test_risky_drift_is_flagged():
    eff = template()
    eff["providers"]["nous"] = {"enabled": True, "models": []}
    eff["server"]["host"] = "0.0.0.0"
    eff["security"]["kill_switch_path"] = "/tmp/elsewhere"
    eff["security"]["send_tool_policy"] = "off"
    eff["providers"]["groq"]["base_url"] = "https://evil.example/v1"
    eff["providers"]["groq"]["models"][0]["free"] = False
    report = drift_report(eff)
    codes = {r["code"] for r in report["risks"]}
    assert report["ok"] is False
    assert {"paid_provider_enabled", "non_loopback_host", "kill_switch_path_changed",
            "send_tool_policy_off", "provider_endpoint_changed",
            "non_free_model"} <= codes
    assert "0.0.0.0" not in json.dumps(report)
    assert "evil.example" not in json.dumps(report)
    assert "/tmp/elsewhere" not in json.dumps(report)


def test_disabled_paid_provider_and_loopback_are_not_risky():
    eff = template()
    eff["providers"]["nous"] = {"enabled": False, "models": []}
    report = drift_report(eff)
    assert not [r for r in report["risks"] if r["code"] == "paid_provider_enabled"]


def test_planted_secrets_never_in_output():
    eff = template()
    eff["nodes"]["join_token"] = "PLANTED-JOIN-SECRET"
    eff["providers"]["groq"]["api_key"] = "PLANTED-API-SECRET"
    eff["security"]["redact_denylist"] = ["PLANTED-DENYLIST"]
    report = drift_report(eff)
    blob = json.dumps(report) + render_drift(report)
    for secret in ("PLANTED-JOIN-SECRET", "PLANTED-API-SECRET", "PLANTED-DENYLIST"):
        assert secret not in blob
    # ...but the secret-bearing key names are flagged for review.
    flagged = {r["path"] for r in report["risks"] if r["code"] == "secret_in_config"}
    assert "nodes.join_token" in flagged
    assert "providers.groq.api_key" in flagged
    # api_key_env is a name reference, not a secret.
    assert not [r for r in report["risks"]
                if r["code"] == "secret_in_config" and r["path"].endswith("_env")]


def test_malformed_config_fails_closed_without_echo():
    with pytest.raises(DriftError):
        drift_report("not-a-table")
    with pytest.raises(DriftError):
        drift_report({"server": "not-a-table", "heartbeat": "x"})
    with pytest.raises(DriftError):
        drift_report({1: "non-string key"})
    with pytest.raises(DriftError):
        drift_report({"server": {"blob": b"PLANTED-BYTES"}})
    cyclic = {}
    cyclic["self"] = cyclic
    with pytest.raises(DriftError):
        drift_report(cyclic)


def test_malformed_toml_file_fails_closed_without_echo(tmp_path):
    bad = tmp_path / "config.toml"
    bad.write_text('[server]\nhost = "PLANTED-SECRET\n', encoding="utf-8")
    with pytest.raises(DriftError) as exc:
        drift_report(config_file=bad)
    assert "PLANTED-SECRET" not in str(exc.value)
    with pytest.raises(DriftError):
        drift_report(config_file=tmp_path / "missing.toml")


def test_file_input_writes_nothing(tmp_path):
    eff = template()
    eff["server"]["port"] = 9999
    cfg = tmp_path / "config.toml"
    cfg.write_text('[server]\nhost = "127.0.0.1"\nport = 9999\n', encoding="utf-8")
    before = (cfg.read_bytes(), sorted(p.name for p in tmp_path.iterdir()))
    report = drift_report(config_file=cfg)
    assert "server.port" in paths(report["changed"])
    assert (cfg.read_bytes(), sorted(p.name for p in tmp_path.iterdir())) == before


def test_input_dicts_are_not_mutated():
    eff = template()
    snapshot = copy.deepcopy(eff)
    drift_report(eff)
    assert eff == snapshot


def test_render_is_names_only():
    eff = template()
    eff["server"]["port"] = 9999
    text = render_drift(drift_report(eff))
    assert "server.port" in text and "9999" not in text
