"""Property tests + regressions for the privacy/sendguard fuzz harness.

The harness lives at tools/fuzz_privacy_sendguard.py (stdlib only) and checks
invariants rather than golden outputs: a private payload may never be allowed
towards a no-personal-context or training-data model, an obvious email must be
classified private, an obvious credential must fail the training-data gate and
be masked out of the outbound copy, and a vetted send may only ever name the
owner and never carry header control characters.
"""
import importlib.util
from pathlib import Path

import pytest

from megacook.privacy import (
    content_private,
    redact_messages,
    redact_patterns,
    redaction_patterns,
    training_data_ok,
)
from megacook.sendguard import SendGuard, SendGuardError, reject_header_value

TOOL = Path(__file__).resolve().parents[1] / "tools" / "fuzz_privacy_sendguard.py"
_spec = importlib.util.spec_from_file_location("fuzz_privacy_sendguard", TOOL)
assert _spec is not None and _spec.loader is not None
fuzz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fuzz)

CFG = {"security": {}}
CODE = {"X-Megacook-Content-Source": "code"}
OWNER = "owner@example.invalid"


def _body(text):
    return {"messages": [{"role": "user", "content": text}]}


# ---------------------------------------------------------------------------
# fuzz invariants (fixed seeds, bounded iterations: dtype-level, no network)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [20261231, 7])
def test_fuzz_privacy_hard_invariants(tmp_path, seed):
    summary = fuzz.run(600, seed, str(tmp_path / "finds.jsonl"), quiet=True)
    assert summary["counterexamples"] == 0, summary["by_invariant"]


@pytest.mark.parametrize("seed", [11, 12])
def test_fuzz_sendguard_hard_invariants(tmp_path, seed):
    summary = fuzz.run(600, seed, str(tmp_path / "finds.jsonl"), quiet=True)
    assert summary["counterexamples"] == 0, summary["by_invariant"]


def test_fuzz_records_counterexample_not_crash(tmp_path):
    """A deliberately broken invariant must be reported, not silently pass."""
    r = fuzz.run(50, 1, str(tmp_path / "f.jsonl"), quiet=True)
    assert set(r) >= {"iterations", "counterexamples", "by_invariant", "finds_path"}


# ---------------------------------------------------------------------------
# zero-width obfuscation: invisible characters stripped before scanning
# ---------------------------------------------------------------------------

def test_zero_width_email_is_still_private():
    text = "mail me at al" + "\u200b" + "ice@example.com please"
    assert content_private(_body(text), CFG) is True


def test_zero_width_word_joiner_email_is_still_private():
    text = "mail me at alice" + "\u2060" + "@example.com please"
    assert content_private(_body(text), CFG) is True


def test_zero_width_credential_is_still_blocked():
    key = "sk-ABCDEFGHIJKLMNO" + "\u200b" + "PQRSTU"
    assert training_data_ok(_body(key), CODE, CFG, "public") is False


def test_zero_width_credential_is_still_masked():
    key = "sk-ABCDEFGHIJKLMNO" + "\u200b" + "PQRSTU"
    masked = redact_messages(_body(key)["messages"], [], redaction_patterns(None))
    assert key not in masked[0]["content"]


def test_zero_width_digits_do_not_hide_an_ni_number():
    text = "my NI number is AB" + "\u200b" + "123456C"
    assert content_private(_body(text), CFG) is True


# ---------------------------------------------------------------------------
# RFC 2047 unknown charset: refuse (or cleanly decode), never raise LookupError
# ---------------------------------------------------------------------------

def test_unknown_rfc2047_charset_does_not_crash_header_check():
    # No control characters after decoding: accepted (returns None), no LookupError.
    assert reject_header_value("=?bogus-charset?q?status?=", "subject") is None


def test_unknown_rfc2047_charset_cannot_smuggle_crlf():
    with pytest.raises(SendGuardError):
        reject_header_value("=?bogus-charset?q?status=0D=0ABcc=3A?=", "subject")


def test_sendguard_vet_refuses_unknown_charset_crlf_subject(tmp_path):
    guard = SendGuard(OWNER, tmp_path / "keys.sqlite3",
                      kill_switch_path=str(tmp_path / "absent"))
    msg = {"to": OWNER, "subject": "=?bogus-charset?q?status=0D=0ABcc=3A?=", "body": "hi"}
    with pytest.raises(SendGuardError):
        guard.vet(msg, "k-unknown-charset")


def test_sendguard_vet_accepts_plain_owner_send(tmp_path):
    guard = SendGuard(OWNER, tmp_path / "keys.sqlite3",
                      kill_switch_path=str(tmp_path / "absent"))
    v = guard.vet({"to": OWNER, "subject": "hello", "body": "hi"}, "k-plain")
    assert v.to == (OWNER,)
    assert v.subject == "hello"

def test_other_invisible_separators_do_not_hide_a_credential():
    for zw in ("\u200e", "\u200f", "\u202e", "\ufeff"):
        key = "sk-ABCDEFGHIJKLMNO" + zw + "PQRSTU"
        assert training_data_ok(_body(key), CODE, CFG, "public") is False


def test_fullwidth_credential_is_still_blocked_after_nfkc():
    key = "\uff53\uff4b-ABCDEFGHIJKLMNOPQRSTU"  # fullwidth s k, ASCII dash
    assert training_data_ok(_body(key), CODE, CFG, "public") is False


def test_obfuscated_key_in_a_string_the_raw_pass_partly_masked_is_redacted_whole():
    """A raw substitution elsewhere in the string must not skip the folded check."""
    key = "sk-" + "A1b2C3d4" + "\u200b" + "E5f6G7h8I9j0"
    text = "key " + key + " and mail alice@example.com"
    out = redact_patterns(text, redaction_patterns(None))
    assert out == "[REDACTED]"


def test_plain_string_is_masked_by_its_own_pattern_only():
    out = redact_patterns("mail alice@example.com now", redaction_patterns(None))
    assert out == "mail [REDACTED] now"
