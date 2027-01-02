import json
from megacook.sendtools import explain_check, main

CFG = {"security": {}, "sendguard": {}}
ENV = {"MEGACOOK_OWNER_EMAIL": "owner@example.com"}

def test_owner_recipient_allowed_without_leaking_addresses():
    out = explain_check("send_email", {"to": "owner@example.com"}, CFG, ENV)
    assert out["verdict"] == "allowed-owner-only" and out["recipient_count"] == 1
    assert "owner@example.com" not in json.dumps(out) and out["sends_nothing"]

def test_stranger_and_missing_recipient_refused():
    out = explain_check("mcp__gmail__send_email", {"to": ["a@example.com", "owner@example.com"]}, CFG, ENV)
    assert out["verdict"] == "refused" and out["recipient_count"] == 2
    assert "a@example.com" not in json.dumps(out)
    assert explain_check("send_email", {}, CFG, ENV)["verdict"] == "refused"

def test_non_send_tool_and_kill_switch(tmp_path):
    assert explain_check("read_file", {"to": "x@example.com"}, CFG, ENV)["verdict"] == "not-a-send-tool"
    kill = tmp_path / "KILL"; kill.touch()
    cfg = {"security": {"kill_switch_path": str(kill)}, "sendguard": {}}
    out = explain_check("send_email", {"to": "owner@example.com"}, cfg, ENV)
    assert out["kill_switch_active"] and out["verdict"] == "refused"

def test_cli_exit_codes(monkeypatch, capsys):
    monkeypatch.setenv("MEGACOOK_OWNER_EMAIL", "owner@example.com")
    assert main(["check", "send_email", "--arguments", '{"to":"owner@example.com"}']) == 0
    assert main(["check", "send_email", "--arguments", '{"to":"x@example.com"}']) == 1
    assert main(["check", "send_email", "--arguments", "not-json"]) == 2
    assert "owner@example.com" not in capsys.readouterr().out

def test_malformed_cfg_env_and_deep_nesting_fail_closed():
    for cfg in ({"security": "x"}, {"sendguard": "x"}):
        out = explain_check("send_email", {"to": "owner@example.com"}, cfg, ENV)
        assert out["verdict"] == "refused"
    for cfg in ("nope", None):
        out = explain_check("send_email", {"to": "owner@example.com"}, cfg, ENV)
        assert out["verdict"] == "allowed-owner-only"
    assert explain_check("send_email", {"to": "owner@example.com"}, CFG, ["x"])["verdict"] == "refused"
    deep = "owner@example.com"
    for _ in range(2000):
        deep = [deep]
    out = explain_check("send_email", {"to": deep}, CFG, ENV)
    assert out["verdict"] == "refused" and out["recipient_count"] == 0
