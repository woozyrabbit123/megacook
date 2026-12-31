"""Behavioural coverage for megacook.consult.guard edge paths.

Covers placeholder/code-value handling in the credential-assignment rule,
redaction preserving code assignments, non-positive pack limits, and every
read_context error path (missing file, unreadable file, non-UTF-8 text and
oversize totals across files).
"""
import pathlib

import pytest

from megacook.consult import guard
from megacook.consult.errors import PolicyRefusal, UsageError

# Built at runtime so the literal token shape is not stored in the test file.
FAKE_KEY = "sk-" + "a" * 20
PEM_HEADER = "-----BEGIN " + "RSA PRIVATE KEY-----"


def test_looks_like_code_value_handles_blank_and_env_placeholders(monkeypatch):
    assert guard._looks_like_code_value("") is True
    assert guard._looks_like_code_value("   ") is True

    # Exercise the env-var placeholder branch directly, independent of the
    # $ / { prefix shortcuts.
    monkeypatch.setattr(guard, "_CODE_PREFIXES", ())
    assert guard._looks_like_code_value("$API_KEY") is True
    assert guard._looks_like_code_value("${SECRET}") is True
    assert guard._looks_like_code_value("hunter2") is False


def test_credential_assignment_allows_case_insensitive_placeholders():
    for text in ("password = NONE", "secret: Unset", "api_key = null"):
        assert guard.scan(text) == [], f"placeholder should be allowed: {text!r}"


def test_redact_preserves_code_assignments_and_redacts_literals():
    text = (
        "password = os.environ['DB_PASS']\n"
        "api_key = hunter2\n"
        + PEM_HEADER + "\n"
    )

    out = guard.redact(text)

    assert "password = os.environ['DB_PASS']" in out
    assert "hunter2" not in out
    assert "[redacted: literal password / secret assignment]" in out
    assert PEM_HEADER not in out
    assert guard.scan(out) == []


def test_check_pack_size_rejects_non_positive_limit():
    with pytest.raises(UsageError, match="limit must be positive"):
        guard.check_pack_size("x", limit=0)
    with pytest.raises(UsageError, match="limit must be positive"):
        guard.check_pack_size("x", limit=-5)


def test_check_pack_accepts_clean_text_and_refuses_secret_or_oversize():
    guard.check_pack("clean prompt text", limit=100, source="unit")
    with pytest.raises(PolicyRefusal, match="api-key"):
        guard.check_pack("token " + FAKE_KEY, limit=100)
    with pytest.raises(PolicyRefusal, match="over the 5-char limit"):
        guard.check_pack("sixsix", limit=5)


def test_read_context_missing_file_is_usage_error(tmp_path):
    with pytest.raises(UsageError, match="context file not found"):
        guard.read_context([str(tmp_path / "absent.txt")])


def test_read_context_unreadable_file_is_usage_error(tmp_path, monkeypatch):
    target = tmp_path / "locked.txt"
    target.write_text("content", encoding="utf-8")
    real_read_bytes = pathlib.Path.read_bytes

    def failing_read_bytes(self):
        if self == target:
            raise OSError("permission denied")
        return real_read_bytes(self)

    monkeypatch.setattr(pathlib.Path, "read_bytes", failing_read_bytes)
    with pytest.raises(UsageError, match="cannot read context file"):
        guard.read_context([str(target)])


def test_read_context_rejects_non_utf8_text(tmp_path):
    bad = tmp_path / "latin1.txt"
    bad.write_bytes(b"\xff\xfe\xfd not utf-8")
    with pytest.raises(PolicyRefusal, match="not UTF-8 text"):
        guard.read_context([str(bad)])


def test_read_context_total_size_limit_applies_across_files(tmp_path):
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("abcdef", encoding="utf-8")
    second.write_text("ghijkl", encoding="utf-8")

    with pytest.raises(PolicyRefusal, match="total 12 chars"):
        guard.read_context([str(first), str(second)], max_total=10)

    # Exactly at the limit is allowed.
    got = guard.read_context([str(first), str(second)], max_total=12)
    assert [text for _, text in got] == ["abcdef", "ghijkl"]
