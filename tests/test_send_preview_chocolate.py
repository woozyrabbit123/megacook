"""Offline send-preview: verdict + redacted preview, sends/reserves nothing."""
import json

import pytest

from megacook.send_preview import preview_send

OWNER = "owner@example.invalid"
SECRET = "sk-1234567890abcdefghij"


@pytest.fixture(autouse=True)
def _no_env_kill_switch(monkeypatch):
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)


@pytest.fixture
def preview(tmp_path):
    def run(payload, destination=OWNER, **kw):
        kw.setdefault("owner", OWNER)
        kw.setdefault("kill_switch_path", str(tmp_path / "kill-switch"))
        return preview_send(payload, destination, **kw)
    return run


def blob(result):
    return json.dumps(result.to_dict(), default=str) + repr(result)


def test_clean_payload_to_owner_allows_with_redacted_destination(preview, tmp_path):
    payload = {"message": "build finished", "count": 3, "token_count": 42,
               "author": "report", "url": "https://example.invalid/status"}
    result = preview(payload, schema={
        "type": "object",
        "properties": {"message": {"type": "string"}, "count": {"type": "integer"}},
        "required": ["message"],
    })
    assert result.verdict == "allow" and result.allowed
    assert result.reasons == ()
    assert result.redacted_preview == payload
    assert result.redacted_preview is not payload
    assert result.destination_preview == "[REDACTED]"
    assert result.schema_valid is True and result.schema_errors == ()
    assert result.next_action == "proceed_through_existing_guarded_send_path"
    assert OWNER not in blob(result)
    # Previewing twice still allows: nothing was reserved or sent, no files made.
    assert preview(payload).allowed
    assert list(tmp_path.iterdir()) == []


def test_allowlisted_label_destination_allows(preview):
    result = preview("hello", "webhook:alerts", owner=None,
                     allowed_destinations=["webhook:alerts"])
    assert result.allowed and result.destination_preview == "webhook:alerts"
    assert result.schema_valid is None


@pytest.mark.parametrize("destination,kw", [
    ("other@example.invalid", {}),
    ("webhook:alerts", {"owner": None}),
    ("", {}),
    (None, {}),
    (123, {}),
    ("owner@example.invalid\r\nBcc: evil@example.invalid", {}),
])
def test_destination_must_be_owner_or_allowlisted(preview, destination, kw):
    result = preview("hello", destination, **kw)
    assert result.verdict == "block" and not result.allowed
    assert any(r.startswith("destination_") for r in result.reasons)
    assert "evil@example.invalid" not in blob(result)


def test_plus_addressing_policy_is_honoured(preview):
    tagged = "owner+tag@example.invalid"
    assert not preview("hello", tagged).allowed
    assert preview("hello", tagged, plus_addressing="strip").allowed
    assert not preview("hello", OWNER, plus_addressing="bogus").allowed


def test_kill_switch_blocks(preview, tmp_path, monkeypatch):
    switch = tmp_path / "kill-switch"
    switch.write_text("stop")
    result = preview("hello")
    assert not result.allowed and "kill_switch_active" in result.reasons
    assert result.next_action == "do_not_send_kill_switch_active"
    switch.unlink()
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    assert not preview("hello").allowed


@pytest.mark.parametrize("text", [
    f"key is {SECRET}",
    "mail jane.doe@example.co.uk please",
    "card 4111 1111 1111 1111",
    "password=hunter2secret",
    "Authorization: Basic dXNlcjpwYXNzd29yZA==",
    "see https://user:passw0rdvalue@example.invalid/x",
    "see https://example.invalid/x?token=abc123456789",
    "hook https://hooks.slack.com/services/T000/B000/abcdefghijklmnopqrstuvwx",
    "-----BEGIN PRIVATE KEY-----\nabc123secretmaterial\n-----END PRIVATE KEY-----",
    "my health record is bad",
    "call 07123 456789",
    "lives at 12 acacia avenue",
])
def test_secret_or_private_text_blocks_and_is_never_echoed(preview, text):
    result = preview({"note": text})
    assert not result.allowed
    assert "secret_or_private_content" in result.reasons
    assert result.next_action == "remove_or_redact_flagged_content_and_preview_again"
    shown = blob(result)
    for fragment in (SECRET, "jane.doe@example.co.uk", "4111", "hunter2secret",
                     "dXNlcjpwYXNzd29yZA", "passw0rdvalue", "abc123456789",
                     "abcdefghijklmnopqrstuvwx", "abc123secretmaterial",
                     "health record", "07123", "acacia"):
        assert fragment not in shown
    assert "[REDACTED]" in shown


@pytest.mark.parametrize("payload", [
    {"password": "hunter2"},
    {"nested": {"api_key": "shortkey"}},
    {"address": "12 acacia avenue"},
    {SECRET: "value"},
    {"items": [{"client_secret": "abc123"}]},
])
def test_sensitive_keys_and_secret_keys_are_masked(preview, payload):
    result = preview(payload)
    assert not result.allowed
    shown = blob(result)
    for fragment in ("hunter2", "shortkey", "acacia", SECRET, "abc123"):
        assert fragment not in shown


def test_denylist_marker_and_custom_pattern_block_and_mask(preview):
    cfg = {"security": {"private_markers": ["Project Falcon"],
                        "redact_denylist": ["Jane Doe"]}}
    result = preview("Jane Doe works on Project Falcon", cfg=cfg)
    assert not result.allowed
    assert "Jane Doe" not in blob(result) and "Project Falcon" not in blob(result)
    result = preview("codeword-12345", private_patterns=[r"codeword-\d+"])
    assert not result.allowed and "codeword-12345" not in blob(result)


def test_schema_failure_is_sanitised(preview):
    result = preview(SECRET, schema={"enum": ["public"]})
    assert not result.allowed and result.schema_valid is False
    assert SECRET not in blob(result)
    result = preview({SECRET: 1}, schema={
        "type": "object", "properties": {}, "additionalProperties": False})
    assert result.schema_valid is False and SECRET not in blob(result)
    result = preview({"count": "three"}, schema={
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "required": ["message"],
    })
    assert result.schema_valid is False
    assert any("expected type integer" in e for e in result.schema_errors)
    assert any("required field is missing" in e for e in result.schema_errors)
    assert result.next_action == "fix_payload_to_match_schema_and_preview_again"


@pytest.mark.parametrize("schema", [
    "not-a-schema", {"type": "bogus"}, {"pattern": "^x$"},
    {"type": "object", "required": "message"}, {"minimum": "low"},
])
def test_malformed_or_unsupported_schema_fails_closed(preview, schema):
    result = preview("hello", schema=schema)
    assert not result.allowed and result.schema_valid is False


@pytest.mark.parametrize("payload", [
    b"\xff\xfe not utf8",
    "x" * 200_000,
    "",
    "   ",
    None,
    {},
    [],
    {"bad": {1, 2}},
    {"bad": object()},
    {"bad": float("nan")},
    "lone surrogate \udcff here",
    "nul\x00byte",
    {1: "non-string key"},
])
def test_malformed_huge_and_empty_payloads_fail_closed(preview, payload):
    result = preview(payload, schema={"type": "object"})
    assert not result.allowed
    assert result.schema_valid is False


def test_deep_and_cyclic_payloads_fail_closed(preview):
    deep = current = {}
    for _ in range(200):
        current["a"] = {}
        current = current["a"]
    assert not preview(deep).allowed
    cyclic = {}
    cyclic["self"] = cyclic
    result = preview(cyclic)
    assert not result.allowed and "payload_cyclic" in result.reasons


def test_utf8_bytes_payload_and_header_injection(preview):
    assert preview(b"build finished").allowed
    result = preview({"subject": "hi\r\nBcc: evil@example.invalid", "body": "hello"})
    assert not result.allowed and "header_injection_risk" in result.reasons
    assert "evil@example.invalid" not in blob(result)


def test_bad_redaction_config_omits_preview(preview, tmp_path):
    result = preview(f"key {SECRET}", private_patterns=["("])
    assert not result.allowed and SECRET not in blob(result)
    assert "omitted" in str(result.redacted_preview)
    missing = tmp_path / "no-such-denylist.txt"
    result = preview("hello", cfg={"security": {"redact_denylist_file": str(missing)}})
    assert not result.allowed and str(missing) not in blob(result)
    assert not preview("hello", cfg="not-a-dict").allowed
    assert not preview("hello", owner="not-an-email").allowed


def test_card_number_as_int_is_masked_but_schema_result_is_independent(preview):
    result = preview({"bad": 4111111111111111}, schema={"type": "object"})
    assert not result.allowed and result.schema_valid is True
    assert "4111111111111111" not in blob(result)


def test_tagged_private_and_cross_field_split_block(preview):
    result = preview({"metadata": {"private": True}, "text": "hello world"})
    assert not result.allowed and "hello world" not in blob(result)
    result = preview({"a": "my", "b": "health record"})
    assert not result.allowed and "health record" not in blob(result)
    result = preview({"a": "sk-1234567890", "b": "abcdefghij"})
    assert not result.allowed
    result = preview("sort code 12-34-56 account 12345678")
    assert not result.allowed and "12345678" not in blob(result)


def test_original_payload_is_not_mutated(preview):
    payload = {"note": f"key {SECRET}", "items": [1, 2]}
    result = preview(payload)
    result.redacted_preview["items"].append(3)
    assert payload == {"note": f"key {SECRET}", "items": [1, 2]}
