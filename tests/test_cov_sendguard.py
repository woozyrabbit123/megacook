"""Coverage-focused behavioural tests for megacook.sendguard edge paths."""
from email import message_from_bytes

import pytest

from megacook import sendguard
from megacook.sendguard import (
    SendGuard,
    SendGuardError,
    mime_bytes,
    normalize_address,
    reject_header_value,
)

OWNER = "owner@example.invalid"


def test_normalize_address_rejects_bad_policy_and_shapes():
    with pytest.raises(SendGuardError, match="plus_addressing"):
        normalize_address(OWNER, plus_addressing="bogus")
    with pytest.raises(SendGuardError, match="address must be a string"):
        normalize_address(123)
    with pytest.raises(SendGuardError, match="invalid address"):
        normalize_address("@example.invalid")
    with pytest.raises(SendGuardError, match="invalid IDNA"):
        normalize_address("a@" + "x" * 64 + ".invalid")
    with pytest.raises(SendGuardError, match="invalid address"):
        normalize_address("+tag@example.invalid", plus_addressing="strip")
    assert normalize_address("Owner+tag@Example.invalid", "strip") == OWNER


def test_recipient_field_type_and_parse_errors(monkeypatch):
    with pytest.raises(SendGuardError, match="string or a list"):
        sendguard._as_list(123)
    with pytest.raises(SendGuardError, match="string or a list"):
        sendguard._normalize_field([123], "exact")
    with monkeypatch.context() as m:
        m.setattr(sendguard, "getaddresses", lambda addrs: [])
        with pytest.raises(SendGuardError, match="invalid address"):
            sendguard._normalize_field("x", "exact")


def test_sendguard_vet_validation_branches(tmp_path):
    store = tmp_path / "keys.sqlite3"
    switch = tmp_path / "switch"
    with pytest.raises(SendGuardError, match="plus_addressing"):
        SendGuard(OWNER, store, plus_addressing="bogus", kill_switch_path=str(switch))
    guard = SendGuard(OWNER, store, kill_switch_path=str(switch))
    msg = {"to": OWNER, "subject": "s", "body": "b"}
    with pytest.raises(SendGuardError, match="CR or LF"):
        guard.vet(msg, "id\r\nx")
    with pytest.raises(SendGuardError, match="message must be an object"):
        guard.vet(["not", "dict"], "msg-list")
    with pytest.raises(SendGuardError, match="string or a list"):
        guard.vet({"to": 123, "subject": "s", "body": "b"}, "to-int")
    with pytest.raises(SendGuardError, match="To is required"):
        guard.vet({"subject": "s", "body": "b"}, "no-to")
    with pytest.raises(SendGuardError, match="strings"):
        guard.vet({"to": OWNER, "subject": 123, "body": "b"}, "subject-int")
    with pytest.raises(SendGuardError, match="CR or LF"):
        guard.vet({"to": OWNER, "subject": "s", "body": "b",
                   "x-extra": "bad\r\nheader"}, "extra-header")
    vetted = guard.vet({"to": OWNER, "subject": "s", "body": "b", "x-count": 5},
                       "extra-ok")
    assert vetted == sendguard.VettedMessage(
        to=(OWNER,), cc=(), bcc=(), reply_to=(), subject="s", body="b",
        idempotency_key="extra-ok", owner=OWNER,
    )


def test_header_validation_and_decode_failure(monkeypatch):
    with pytest.raises(SendGuardError, match="CR or LF"):
        reject_header_value(123, "subject")
    with monkeypatch.context() as m:
        def boom(value):
            raise ValueError("bad header")

        m.setattr(sendguard, "decode_header", boom)
        reject_header_value("plain", "subject")
        with pytest.raises(SendGuardError, match="CR or LF"):
            reject_header_value("bad\nvalue", "subject")


def test_mime_bytes_with_cc_and_reply_to(tmp_path):
    guard = SendGuard(OWNER, tmp_path / "keys.sqlite3",
                      kill_switch_path=str(tmp_path / "switch"))
    vetted = guard.vet({
        "to": OWNER, "cc": OWNER, "reply_to": OWNER,
        "subject": "hi", "body": "body",
    }, "mime-1")
    raw = mime_bytes(vetted)
    parsed = message_from_bytes(raw)
    assert parsed.get_content_type() == "text/plain"
    assert parsed.get_content_charset() == "utf-8"
    assert parsed.get_payload(decode=True) == b"body"
    assert parsed.get_all("Cc") == [OWNER]
    assert parsed.get("Reply-To") == OWNER
    assert parsed.get("To") == OWNER
    assert parsed.get("Subject") == "hi"
    assert parsed.get_payload() == "body"
