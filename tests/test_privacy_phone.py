"""Regression coverage for the privacy phone-number classifier.

The phone pattern must recognise plausible UK, US, Australian and other E.164
phone numbers while leaving timestamps, test counts and bare digit runs alone.
False positives used to mark ordinary prompts private and refuse them with 403
when private_providers was empty.
"""
from __future__ import annotations

import pytest

from megacook.privacy import (
    DEFAULT_PRIVATE_PATTERNS,
    PHONE_NUMBER_PATTERN,
    classify_trust,
    content_private,
    redact_patterns,
    training_data_ok,
)
from megacook.router import RequestError

UK_PHONES = [
    "07700900000",
    "+44 7700 900000",
    "020 7946 0958",
    "(020) 7946 0958",
    "07700 900 000",
    "+44 (0) 7700 900000",
    "020-7946-0958",
    "+44 20 7946 0958",
    "(0161) 496 0000",
]

US_PHONES = [
    "555-123-4567",
    "(555) 123-4567",
    "+1 555 123 4567",
    "+1-555-123-4567",
    "555.123.4567",
    "555 123 4567",
]

AU_PHONES = [
    "+61 412 345 678",
    "(02) 1234 5678",
    "02 1234 5678",
    "0412 345 678",
    "+61 2 1234 5678",
]

E164_PHONES = [
    "+49 30 12345678",
    "+49 151 12345678",
    "+33 1 23 45 67 89",
    "+81 90 1234 5678",
]

ALL_PHONES = UK_PHONES + US_PHONES + AU_PHONES + E164_PHONES

FALSE_POSITIVES = [
    "20261230-0615",
    "465542 (401",
    "1798613737",
    "10041 (419",
    "1234567890",
    "2026-12-30",
]

# Documented intentional overlap (see SECURITY.md): an 11-digit id starting
# with 01 has the same shape as a UK national 01xxx number, so it is treated
# as a phone. These are false positives we accept rather than narrow away.
DOCUMENTED_OVERLAPS = [
    "01234567890",
]


def body(text):
    return {"messages": [{"role": "user", "content": text}]}


@pytest.mark.parametrize("phone", ALL_PHONES)
def test_phone_numbers_are_private(cfg, phone):
    cfg["security"]["redact_denylist"] = []
    assert content_private(body(f"call {phone} now"), cfg)
    assert classify_trust(body(f"call {phone} now"), None, cfg) == "private"


@pytest.mark.parametrize("text", FALSE_POSITIVES)
def test_digit_runs_and_timestamps_are_not_private(cfg, text):
    cfg["security"]["redact_denylist"] = []
    prompt = f"report {text} tests summary"
    assert not content_private(body(prompt), cfg)
    assert classify_trust(body(prompt), None, cfg) == "public"


@pytest.mark.parametrize("text", DOCUMENTED_OVERLAPS)
def test_eleven_digit_order_id_overlaps_uk_phone_shape(cfg, text):
    # Accepted overlap: "01234567890" is indistinguishable from a real UK
    # 01xxx number (e.g. 01234 567890), so it stays classified private and
    # redacted. SECURITY.md documents this; do not narrow without losing UK
    # national formats.
    cfg["security"]["redact_denylist"] = []
    prompt = f"order id {text} summary"
    assert content_private(body(prompt), cfg)
    assert classify_trust(body(prompt), None, cfg) == "private"
    assert redact_patterns(prompt, DEFAULT_PRIVATE_PATTERNS) == "order id [REDACTED] summary"


def test_default_config_uses_the_tightened_privacy_patterns(cfg):
    assert cfg["security"]["private_patterns"] == list(DEFAULT_PRIVATE_PATTERNS)


def test_redaction_uses_the_same_tightened_phone_pattern():
    # Router redaction substitutes DEFAULT_PRIVATE_PATTERNS; real phones are
    # redacted, while the timestamp/test-count digit runs are preserved.
    for phone in ALL_PHONES:
        assert redact_patterns(phone, DEFAULT_PRIVATE_PATTERNS) == "[REDACTED]"
    for text in FALSE_POSITIVES:
        assert redact_patterns(text, DEFAULT_PRIVATE_PATTERNS) == text


def test_phone_pattern_is_part_of_default_patterns():
    assert PHONE_NUMBER_PATTERN in DEFAULT_PRIVATE_PATTERNS


@pytest.mark.parametrize("phone", ["555-123-4567", "+61 412 345 678", "(02) 1234 5678",
                                  "+49 30 12345678"])
def test_router_redacts_non_uk_phone_before_classifying(cfg, router, upstream, phone):
    # Mask before classification: the phone is redacted in the payload that is
    # sent, so the request is no longer private and routes to a free provider;
    # the raw number never leaves the router.
    for name, provider in cfg["providers"].items():
        provider["enabled"] = name == "groq"
    cfg["security"]["private_providers"] = []
    cfg["security"]["redact_denylist"] = []
    selected, _ = router.complete({
        "model": "groq/openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": f"call {phone} now"}],
    })
    assert selected.startswith("groq/")
    assert len(upstream.calls) == 1
    sent = upstream.calls[0]["body"]["messages"][0]["content"]
    assert phone not in sent
    assert sent == "call [REDACTED] now"


def test_router_routes_prompt_with_false_positive_digit_runs(cfg, router, upstream):
    for name, provider in cfg["providers"].items():
        provider["enabled"] = name == "groq"
    cfg["security"]["private_providers"] = []
    cfg["security"]["redact_denylist"] = []
    prompt = "Evidence 20261230-0615: 465542 (401 tests, epoch 1798613737, 10041 (419"
    selected, _ = router.complete({
        "model": "groq/openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": prompt}],
    })
    assert selected.startswith("groq/")
    assert len(upstream.calls) == 1
    assert prompt in upstream.calls[0]["body"]["messages"][0]["content"]


def test_training_filter_blocks_long_account_numbers_and_spaced_iban(cfg):
    # These shapes used to be caught by the loose phone pattern as a side
    # effect. The tightened phone regex no longer matches bare digit runs, so
    # the account/sort-code (6-12 digits) and spaced-IBAN rules must carry them.
    label = {"X-Megacook-Content-Source": "code"}
    for text in (
        "acct: 00123456789",
        "account number 123456789012",
        "GB29 NWBK 6016 1331 9268 19",
    ):
        assert training_data_ok(body(text), label, cfg, "public") is False
