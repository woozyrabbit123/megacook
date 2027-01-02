"""Offline log digest: aggregate logfmt lines, crash records, store errors.

The digest is the thing you paste into a bug report, so it must never echo
a secret-bearing message raw, must bound hostile/huge input, and must not
write anything.
"""
from __future__ import annotations

import json
import logging

import pytest

from megacook.log_digest import build_log_digest, parse_log_line
from megacook.logfmt import SafeLogFormatter

SECRET = "sk-" + "A1b2C3d4" * 4


def _line(ts, level, msg):
    return f"{ts} {level} {msg}"


LOGS = [
    _line("2027-01-01 00:00:01,000", "INFO", "router listening on port 8765"),
    _line("2027-01-01 00:00:02,000", "WARNING",
          "router upstream timeout after 30s for job 111"),
    _line("2027-01-01 00:00:03,000", "ERROR",
          "router upstream timeout after 45s for job 222"),
    _line("2027-01-01 00:00:04,000", "ERROR",
          "store: database is locked"),
    "not a log line at all",
    "",
    "  Traceback (most recent call last):",
]


def test_parse_logfmt_line_round_trips_formatter_shape():
    rec = logging.LogRecord("megacook", logging.ERROR, __file__, 1,
                            "router boom %s", (7,), None)
    rec.created = 1798761600.0  # 2027-01-01T00:00:00Z-ish, tz-dependent text
    rendered = SafeLogFormatter().format(rec)
    parsed = parse_log_line(rendered)
    assert parsed["level"] == "ERROR"
    assert parsed["component"] == "router"
    assert parsed["message"] == "router boom 7"
    assert parsed["timestamp"] is not None


def test_counts_by_level_component_and_kind():
    d = build_log_digest(log_lines=LOGS)
    assert d["total_events"] == 4
    assert d["by_level"] == {"ERROR": 2, "INFO": 1, "WARNING": 1}
    assert d["by_component"] == {"router": 3, "store": 1}
    assert d["by_error_kind"]["timeout"] == 2
    assert d["unparsed_lines"] == 1
    assert d["blank_lines"] == 1
    assert d["continuation_lines"] == 1
    assert d["first_seen"] == "2027-01-01T00:00:01Z"
    assert d["last_seen"] == "2027-01-01T00:00:04Z"
    json.dumps(d)  # JSON-serialisable


def test_top_recurring_failures_group_normalised_messages():
    d = build_log_digest(log_lines=LOGS)
    top = d["top_failures"][0]
    assert top["count"] == 2
    assert top["component"] == "router"
    assert top["error_kind"] == "timeout"
    assert top["first_seen"] == "2027-01-01T00:00:02Z"
    assert top["last_seen"] == "2027-01-01T00:00:03Z"
    assert len(top["fingerprint"]) == 16
    assert "timeout" in top["exemplar"]


def test_secret_bearing_message_never_echoed_raw():
    logs = [
        _line("2027-01-01 00:00:01,000", "ERROR",
              f"router auth failed api_key={SECRET} retry"),
        _line("2027-01-01 00:00:02,000", "ERROR",
              f"router auth failed api_key=sk-{'Z9y8X7w6' * 4} retry"),
        _line("2027-01-01 00:00:03,000", "ERROR",
              "router auth failed password=hunter2hunter2 retry"),
    ]
    d = build_log_digest(log_lines=logs)
    blob = json.dumps(d)
    assert SECRET not in blob
    assert "hunter2hunter2" not in blob
    assert "Z9y8X7w6" not in blob
    # Same failure with different secrets still groups together (the
    # whole credential assignment redacts, so api_key= and password=
    # variants of the same failure fold into one group).
    assert d["top_failures"][0]["count"] == 3
    assert d["top_failures"][0]["error_kind"] == "auth"
    assert "[REDACTED]" in d["top_failures"][0]["exemplar"]


def test_crash_records_and_store_errors_compose():
    crash = [{
        "timestamp": "2027-01-01T01:00:00Z", "unit": "megacook-router.service",
        "result": "exit-code", "exit_code": "exited", "exit_status": "1",
        "log_lines": ["connection refused to upstream"],
    }, json.dumps({
        "timestamp": "2027-01-01T02:00:00Z", "unit": "megacook-router.service",
        "result": "signal", "exit_code": "killed", "exit_status": "9",
        "log_lines": [f"boom token={SECRET}"],
    }), "{not json", 42, None]
    store = [
        {"model": "openrouter/some-model", "at": 1798765200.0,
         "error": "HTTP 429 rate limit exceeded"},
        {"model": "openrouter/some-model", "at": 1798768800.0,
         "error": "HTTP 429 rate limit exceeded"},
        {"model": SECRET, "at": "junk", "error": f"failed {SECRET}"},
        "junk", None,
    ]
    d = build_log_digest(log_lines=LOGS, crash_records=crash,
                         store_errors=store)
    assert d["by_source"] == {"crash": 2, "log": 4, "store": 3}
    assert d["by_component"]["megacook-router.service"] == 2
    assert d["by_component"]["openrouter"] == 2
    assert d["by_error_kind"]["rate_limit"] == 2
    assert d["malformed_records"] == 5
    assert SECRET not in json.dumps(d)
    top = d["top_failures"][0]
    assert top["count"] == 2  # a tie broken deterministically


def test_malformed_and_non_utf8_lines_never_raise():
    logs = [b"2027-01-01 00:00:01,000 ERROR router boom \xff\xfe",
            b"\xff\xff garbage",
            "2027-13-99 99:99:99 ERROR router bad clock",
            None, 42, b"", "2027-01-01T00:00:05Z CRITICAL watchdog: dead"]
    d = build_log_digest(log_lines=logs)
    assert d["non_utf8_lines"] == 2
    assert d["total_events"] == 3
    assert d["by_level"]["CRITICAL"] == 1
    assert d["by_component"]["watchdog"] == 1
    assert SECRET not in json.dumps(d)


def test_huge_input_is_bounded():
    def gen():
        while True:
            yield _line("2027-01-01 00:00:01,000", "ERROR",
                        "router timeout " + "x" * 5000)
    d = build_log_digest(log_lines=gen(), max_lines=100)
    assert d["total_events"] == 100
    assert d["truncated_input"] is True
    assert len(json.dumps(d)) < 20000


def test_distinct_components_and_groups_are_capped():
    logs = [_line("2027-01-01 00:00:01,000", "ERROR",
                  f"[comp{i}] failure kind{chr(97 + i % 26)}{chr(97 + i // 26)}")
            for i in range(50)]
    d = build_log_digest(log_lines=logs, max_components=5, max_groups=5)
    assert len(d["by_component"]) <= 6  # 5 + __other__
    assert d["component_overflow"] > 0
    assert d["group_overflow"] > 0
    assert d["total_events"] == 50


def test_writes_nothing_and_empty_input(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = build_log_digest()
    assert d["total_events"] == 0
    assert d["first_seen"] is None and d["last_seen"] is None
    assert d["top_failures"] == []
    build_log_digest(log_lines=LOGS)
    assert list(tmp_path.iterdir()) == []


def test_top_limit_clamped_and_bad_args():
    d = build_log_digest(log_lines=LOGS, top=0)
    assert len(d["top_failures"]) == 1
    with pytest.raises((TypeError, ValueError)):
        build_log_digest(max_lines="lots")
    with pytest.raises((TypeError, ValueError)):
        build_log_digest(top=True)


@pytest.mark.parametrize("message,secret", [
    ("router api\u200b_key=supersecretvalue1 failed", "supersecretvalue1"),
    ("router fetch https://user:p4ssw0rd99@host/x failed", "p4ssw0rd99"),
    ("router Authorization: Bearer abcdefghij123456", "abcdefghij123456"),
    ("router mail bob@example.com timeout", "bob@example.com"),
    ("router boom\x1b[2J timeout", "\x1b"),
])
def test_exemplar_redaction_shapes(message, secret):
    d = build_log_digest(
        log_lines=[f"2027-01-01 00:00:01 ERROR {message}"])
    assert secret not in json.dumps(d)
