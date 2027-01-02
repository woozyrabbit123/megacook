"""Crash records must not persist credentials (#376).

Journal lines are where a provider error or debug print can echo a key,
and crash-latest.json is the shareable debugging artifact. Records stay
bounded/0600 as before, but credential shapes and the exact values of
cfg-named secret env vars are redacted before the size caps, mirroring
the doctor's known-credential sweep. Ordinary text is byte-identical.
"""
from __future__ import annotations

import json
from pathlib import Path

from megacook import crashlog
from megacook.crashlog import record_crash

ENV = {
    "P_KEY": "plainsecretvalue123",
    "P_ACCT": "  acctsecretvalue456  ",
    "HB_SECRET": "hbsecretvalue789",
}


def _cfg(cfg):
    cfg["providers"] = {"p": {"api_key_env": "P_KEY",
                               "account_id_env": "P_ACCT"}}
    cfg["heartbeat"] = {"secret_env": "HB_SECRET"}
    return cfg


def _record(cfg, **kw):
    kw.setdefault("result", "exit-code")
    kw.setdefault("exit_code", "exited")
    kw.setdefault("exit_status", "1")
    kw.setdefault("log_lines", ["boom"])
    kw.setdefault("clock", lambda: 1_700_000_000.0)
    kw.setdefault("env", dict(ENV))
    return record_crash(_cfg(cfg), "megacook-router.service", **kw)


def _both_texts(path: Path):
    latest = path.parent / "crash-latest.json"
    return path.read_text(), latest.read_text()


def _record_json(path: Path):
    return json.loads(path.read_text().splitlines()[-1])


def test_credential_shapes_redacted_in_lines_and_latest(cfg):
    lines = [
        "provider failed Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123456789",
        "key sk-abcdefghijklmnopqrstuvwxyz0123456789 rejected",
        "token ghp_abcdefghijklmnopqrstuvwxyz0123456789 seen",
        "api_key=hunter2hunter2 password: correcthorsebattery",
        "fetch https://user:passw0rdpassw0rd@example.com/x failed",
        "auth Authorization: Basic dXNlcjpwYXNzd29yZA==",
    ]
    path = _record(cfg, log_lines=lines)
    for text in _both_texts(path):
        for secret in ("abcdefghijklmnopqrstuvwxyz0123456789",
                       "hunter2hunter2", "correcthorsebattery",
                       "passw0rdpassw0rd", "dXNlcjpwYXNzd29yZA=="):
            assert secret not in text
    record = _record_json(path)
    assert record["log_lines"][0].startswith("provider failed")
    assert "[redacted]" in record["log_lines"][0]
    assert record["log_lines"][4].endswith("@example.com/x failed")


def test_known_secret_values_redacted_raw_stripped_and_in_fields(cfg):
    path = _record(
        cfg,
        result="failed plainsecretvalue123",
        log_lines=[
            "env plainsecretvalue123 and hbsecretvalue789 leaked",
            "acct acctsecretvalue456 trimmed",
            "acct raw   acctsecretvalue456   padded",
        ],
    )
    for text in _both_texts(path):
        for secret in ("plainsecretvalue123", "hbsecretvalue789",
                       "acctsecretvalue456"):
            assert secret not in text
    record = _record_json(path)
    assert record["result"] == "failed [redacted]"


def test_overlapping_known_secrets_redact_longest_first(cfg):
    cfg["providers"] = {"a": {"api_key_env": "A_KEY"},
                        "b": {"api_key_env": "B_KEY"}}
    cfg["heartbeat"] = {}
    env = {"A_KEY": "secretvalue", "B_KEY": "secretvalue-extended"}
    path = record_crash(cfg, "u.service", result="x", log_lines=[
        "leak secretvalue-extended here"], env=env,
        clock=lambda: 1_700_000_000.0)
    record = _record_json(path)
    assert record["log_lines"] == ["leak [redacted] here"]


def test_secret_with_regex_and_json_characters_redacted_exactly(cfg):
    cfg["providers"] = {"a": {"api_key_env": "A_KEY"}}
    cfg["heartbeat"] = {}
    secret = 'a+b*c"d\\e[f]g'
    path = record_crash(cfg, "u.service", result="x",
                        log_lines=[f"leak {secret} end"],
                        env={"A_KEY": secret},
                        clock=lambda: 1_700_000_000.0)
    for text in _both_texts(path):
        assert secret not in text
        assert json.loads(text.splitlines()[-1]) if text.startswith("{") \
            and "\n" not in text.strip() else True
    assert _record_json(path)["log_lines"] == ["leak [redacted] end"]


def test_secret_straddling_truncation_boundary_does_not_leak_prefix(cfg):
    secret = ENV["P_KEY"]
    line = "x" * (crashlog.MAX_LINE_CHARS - 30) + secret + " tail" + "z" * 500
    field = "y" * (crashlog.MAX_FIELD_CHARS - 30) + secret
    path = _record(cfg, result=field, log_lines=[line])
    record = _record_json(path)
    assert secret[:10] not in record["log_lines"][0]
    assert secret[:10] not in record["result"]
    assert record["log_lines"][0].endswith("...[truncated]")
    assert len(record["log_lines"][0]) <= crashlog.MAX_LINE_CHARS
    assert len(record["result"]) <= crashlog.MAX_FIELD_CHARS


def test_huge_line_redacted_and_still_capped(cfg):
    line = "key plainsecretvalue123 " + "z" * 2_000_000
    path = _record(cfg, log_lines=[line])
    record = _record_json(path)
    assert "plainsecretvalue123" not in record["log_lines"][0]
    assert len(record["log_lines"][0]) <= crashlog.MAX_LINE_CHARS


def test_ordinary_text_byte_identical(cfg):
    lines = [
        "megacook listening on http://127.0.0.1:8765/v1",
        "provider failed: HTTP 503 cooling for 30.0s",
        "token count 1234, api_key_env=P_KEY configured",
        "passwords must be rotated quarterly",
    ]
    path = _record(cfg, log_lines=lines)
    assert _record_json(path)["log_lines"] == lines


def test_short_secret_value_not_redacted(cfg):
    cfg["providers"] = {"a": {"api_key_env": "A_KEY"}}
    cfg["heartbeat"] = {}
    path = record_crash(cfg, "u.service", result="x",
                        log_lines=["the abc unit failed"],
                        env={"A_KEY": "abc"},
                        clock=lambda: 1_700_000_000.0)
    assert _record_json(path)["log_lines"] == ["the abc unit failed"]


def test_bytes_line_redacted(cfg):
    path = _record(cfg, log_lines=[b"key plainsecretvalue123 \xff"])
    record = _record_json(path)
    assert "plainsecretvalue123" not in record["log_lines"][0]
    assert "[redacted]" in record["log_lines"][0]


def test_hostile_str_does_not_mask_the_crash(cfg):
    class Hostile:
        def __str__(self):
            raise RuntimeError("nope plainsecretvalue123")

    path = _record(cfg, result=Hostile(), log_lines=[Hostile(), "after"])
    record = _record_json(path)
    assert record["result"] == "<unprintable Hostile>"
    assert record["log_lines"] == ["<unprintable Hostile>", "after"]
    for text in _both_texts(path):
        assert "plainsecretvalue123" not in text


def test_malformed_cfg_still_records_with_pattern_redaction(cfg):
    cfg["providers"] = "bogus"
    cfg["heartbeat"] = {"secret_env": "HB_SECRET"}
    path = record_crash(cfg, "u.service", result="x", log_lines=[
        "key sk-abcdefghijklmnopqrstuvwxyz0123456789 rejected"],
        env=dict(ENV), clock=lambda: 1_700_000_000.0)
    record = _record_json(path)
    assert "abcdefghijklmnopqrstuvwxyz0123456789" not in record["log_lines"][0]
    assert "[redacted]" in record["log_lines"][0]


def test_env_defaults_to_os_environ(cfg, monkeypatch):
    monkeypatch.setenv("P_KEY", ENV["P_KEY"])
    monkeypatch.setenv("HB_SECRET", ENV["HB_SECRET"])
    monkeypatch.delenv("SERVICE_RESULT", raising=False)
    path = _record(cfg, env=None,
                   log_lines=["leak plainsecretvalue123 here"])
    assert "plainsecretvalue123" not in _record_json(path)["log_lines"][0]


def test_surrogate_and_control_line_still_serialises(cfg):
    path = _record(cfg, log_lines=["bad \ud800 line \x1b[2J plainsecretvalue123"])
    record = _record_json(path)
    assert "plainsecretvalue123" not in record["log_lines"][0]
    assert "[redacted]" in record["log_lines"][0]
