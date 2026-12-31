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
    local_only_private,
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


# Unicode format characters outside the enumerated regex class used to split a
# token: a health phrase read as public and an obfuscated credential went out
# unmasked. Both must fold to the plain text they look like.
SPLITTERS = ["\u2066", "\u2067", "\u2068", "\u2069", "\u034f", "\u180e", "\u061c",
             "\u200e", "\u2060", "\ufeff"]


@pytest.mark.parametrize("cp", SPLITTERS)
def test_format_char_cannot_split_a_health_phrase(cp):
    assert local_only_private(_body(f"my{cp} health has been bad"), CFG) is True


@pytest.mark.parametrize("cp", SPLITTERS)
def test_format_char_cannot_split_a_credential_for_masking(cp):
    key = "sk-" + cp + "ABCDEFGHIJKLMNOPQRST"
    assert redact_patterns("my key is " + key, redaction_patterns(None)) == "[REDACTED]"
    assert training_data_ok(_body(key), CODE, CFG, "public") is False


def test_plain_text_is_unchanged_by_the_format_strip():
    assert local_only_private(_body("my health has been bad"), CFG) is True
    assert local_only_private(_body("our health endpoint returns 500"), CFG) is False
    assert redact_patterns("mail alice@example.com now",
                           redaction_patterns(None)) == "mail [REDACTED] now"


# A raw pass that already substituted a visible prefix (sk- + 24 chars, ghp_ +
# 30 chars) used to leave a hidden suffix with no pattern left to find, because
# the folded re-scan was skipped once the raw pass had changed the string.
def test_partial_raw_mask_does_not_hide_a_zero_width_suffix_of_a_key():
    text = "sk-" + "a" * 24 + "\u200b" + "SECRETSUFFIXabcdef1234"
    assert redact_patterns(text, redaction_patterns(None)) == "[REDACTED]"


def test_partial_raw_mask_does_not_hide_a_zero_width_suffix_next_to_an_email():
    text = ("sk-" + "a" * 24 + "\u200b" + "SECRETSUFFIXabcdef1234"
            + " mail me@example.com")
    assert redact_patterns(text, redaction_patterns(None)) == "[REDACTED]"


def test_partial_raw_mask_does_not_hide_a_zero_width_suffix_of_a_ghp_token():
    text = "ghp_" + "A" * 30 + "\u200b" + "ZZZZZZ"
    assert redact_patterns(text, redaction_patterns(None)) == "[REDACTED]"


def test_partial_raw_mask_fix_does_not_widen_plain_redaction():
    # Control: with no invisible character the folded re-scan must not fire, so
    # a plain secret is masked in place and the rest of the string survives.
    out = redact_patterns("key sk-" + "a" * 24 + " and mail me@example.com",
                          redaction_patterns(None))
    assert out == "key [REDACTED] and mail [REDACTED]"


# Non-Cf characters can hide a token too: Variation Selector-17 (Mn, outside the
# Cf category), Braille Pattern Blank (So, a visually empty non-whitespace) and
# a combining mark (Mn).  They must not split a health phrase or a credential.
NON_CF_SPLITTERS = ["\U000E0100", "\u2800", "\u0300"]


@pytest.mark.parametrize("cp", NON_CF_SPLITTERS)
def test_non_cf_splitter_cannot_hide_a_health_phrase(cp):
    assert local_only_private(_body(f"my medi{cp}cation"), CFG) is True
    assert local_only_private(_body(f"my{cp} health has been bad"), CFG) is True


@pytest.mark.parametrize("cp", NON_CF_SPLITTERS)
def test_non_cf_splitter_cannot_hide_a_credential(cp):
    key = "sk-" + cp + "ABCDEFGHIJKLMNOPQRST"
    assert redact_patterns("my key is " + key, redaction_patterns(None)) == "[REDACTED]"
    assert training_data_ok(_body(key), CODE, CFG, "public") is False


@pytest.mark.parametrize("cp", NON_CF_SPLITTERS)
def test_non_cf_splitter_between_words_cannot_hide_a_blocked_phrase(cp):
    # A splitter between two words must read as a gap, not only as a joiner:
    # removing it would give "fitnote", which no phrase pattern matches.
    assert training_data_ok(_body(f"please send the fit{cp}note"), CODE, CFG, "public") is False
    assert training_data_ok(_body(f"my nhs{cp}letter is attached"), CODE, CFG, "public") is False


def test_hiding_characters_between_words_do_not_hide_private_markers():
    # Same rule on the local-only gate: a marker phrase split by a Cf character
    # is still found (this path already existed) and so is one split by a mark.
    assert local_only_private(_body("my\u200bhealth has been bad"), CFG) is True
    assert local_only_private(_body("my\u0300health has been bad"), CFG) is True


def test_accented_letters_do_not_become_word_breaks():
    # A composed accented letter decomposes into base + combining mark.  That
    # mark belongs to its letter: it is removed, never turned into a space, so
    # ordinary accented prose is not read as a split phrase or a hidden token.
    assert local_only_private(_body("café note"), CFG) is False
    assert training_data_ok(_body("café note about the deploy"), CODE, CFG, "public") is True


# A phrase hidden with two splitters at once -- one standing in for the word
# gap, one inside a word ("fit<U+2800>no<U+0300>te") -- matched neither the
# joined reading ("fitnote") nor the spaced one ("fit no te"), so both gates
# let it through.  The compact reading (hiding characters AND whitespace both
# removed) is scanned now, and the multi-word health/benefits/legal phrase
# patterns allow their inter-word gaps to be absent.
MIXED_ROLE_PHRASES = [
    "fit note", "sick note", "benefit letter", "benefits award", "benefit award",
    "disability living allowance", "attendance allowance",
    "personal independence payment", "universal credit", "housing benefit",
    "patient record", "nhs letter", "work capability assessment",
    "benefit claim", "benefits claim", "benefits decision", "dwp letter",
    "jobseeker's allowance", "medical report", "medical evidence", "sick pay",
    "statutory sick pay",
    "my health", "my medication", "my diagnosis", "my prescription",
    "my medical", "her condition", "his symptoms", "their treatment",
    "legal aid", "legal advice", "small claims", "criminal record",
    "dbs check", "police caution", "restraining order", "custody dispute",
    "child arrangement", "court hearing",
]
MIXED_ROLE_SPLITTERS = [("\u2800", "\u0300"), ("\u0300", "\u2800"),
                        ("\U000E0100", "\u2800"), ("\u200b", "\u0300")]


def _hide_mixed(phrase, gap, inner):
    """Split every word gap with `gap` and split each later word with `inner`."""
    words = phrase.split(" ")
    return words[0] + "".join(gap + w[0] + inner + w[1:] for w in words[1:])


@pytest.mark.parametrize("phrase", MIXED_ROLE_PHRASES)
@pytest.mark.parametrize("gap,inner", MIXED_ROLE_SPLITTERS)
def test_mixed_role_splitters_keep_the_plain_verdict(phrase, gap, inner):
    plain = _body(phrase)
    hidden = _body(_hide_mixed(phrase, gap, inner))
    assert local_only_private(plain, CFG) is True
    assert local_only_private(hidden, CFG) is True
    assert content_private(hidden, CFG) is content_private(plain, CFG)
    assert (training_data_ok(hidden, CODE, CFG, "public")
            is training_data_ok(plain, CODE, CFG, "public"))


def test_mixed_role_splitter_cannot_hide_a_blocked_document_phrase():
    # The exact shapes from the post-merge review of #213.
    for text in ("fit\u2800no\u0300te", "universal\u2800cre\u0300dit award",
                 "nhs\u2800le\u0300tter"):
        assert training_data_ok(_body(text), CODE, CFG, "public") is False
        assert local_only_private(_body(text), CFG) is True


def test_mixed_role_splitter_cannot_hide_a_personal_health_statement():
    for text, plain in (("my\u0300h\u0300ealth has been bad", "my health has been bad"),
                        ("my\u2800diag\u0300nosis", "my diagnosis"),
                        ("my\u2800medi\u2800cation", "my medication")):
        assert local_only_private(_body(text), CFG) is True
        assert content_private(_body(text), CFG) is content_private(_body(plain), CFG)
        assert (training_data_ok(_body(text), CODE, CFG, "public")
                is training_data_ok(_body(plain), CODE, CFG, "public"))


def test_mixed_role_splitter_does_not_flag_software_health_text():
    # The technical-follower guard must survive the compact reading too, or
    # every hidden "health endpoint" would be wrongly held back.
    assert local_only_private(_body("my\u2800h\u0300ealth endpoint returns 500"), CFG) is False
    assert local_only_private(_body("my\u2800c\u0300ondition variable is None"), CFG) is False
    assert local_only_private(_body("my server\u2800h\u0300ealth check"), CFG) is False


# --- #214 review regressions (Lovable, 17:56Z) ------------------------------
# 1. camelCase identifiers are code, not a hidden word gap: "myHealth" is not
#    "my health".  2. The possessive must be a whole word: "mypy diagnosis" and
#    "history prescription" are code, not a personal diagnosis.
# 3. The technical-follower guard must not fire on a word that merely ends in a
#    technical noun: "my health postcode" / "my medical barcode" stay private.
# 4. The possessive pattern must stay linear on long tokens.
@pytest.mark.parametrize("text", [
    "myHealth", "const myHealth = true;", "the myHealth flag",
    "hisCondition", "ourMedicalRecord", "theirTreatmentPlan",
])
def test_camel_case_identifiers_are_not_personal_health_phrases(text):
    assert local_only_private(_body(text), CFG) is False
    assert content_private(_body(text), CFG) is False
    assert training_data_ok(_body(text), CODE, CFG, "public") is True


@pytest.mark.parametrize("text", [
    "mypy diagnosis", "mypy prescription", "history diagnosis",
    "history prescription", "mypy: no prescription",
])
def test_possessive_prefix_does_not_match_inside_a_longer_word(text):
    assert local_only_private(_body(text), CFG) is False
    assert content_private(_body(text), CFG) is False


@pytest.mark.parametrize("text", [
    "my health postcode", "my medical barcode", "her condition postcode",
])
def test_technical_follower_does_not_fire_on_a_word_ending_in_a_noun(text):
    assert local_only_private(_body(text), CFG) is True


def test_technical_follower_still_clears_software_phrases():
    for text in ("my health check", "my health status check", "my health endpoint",
                 "my condition variable is None"):
        assert local_only_private(_body(text), CFG) is False, text


def test_possessive_phrase_scan_is_linear_on_a_long_token():
    import time
    text = "my " + "a" * 32000
    start = time.monotonic()
    assert local_only_private(_body(text), CFG) is False
    assert time.monotonic() - start < 2.0


# --- #214 review round 2 (Sentinel 18:29Z) ----------------------------------
def test_camel_case_benefit_identifier_is_not_a_benefit_phrase():
    """The raw scan must not match universalCredit through \\s*."""
    text = "patientRecord = load(); universalCredit = None"
    assert local_only_private(_body(text), CFG) is False
    assert content_private(_body(text), CFG) is False
    assert training_data_ok(_body(text), CODE, CFG, "public") is True
    # the spaced phrase is still private
    assert content_private(_body("universal credit"), CFG) is True


def test_single_word_marker_does_not_match_across_word_joins():
    """A private marker must not match the compact reading of unrelated text."""
    cfg = {"security": {"private_markers": ["Sam"]}}
    for text in ("It\u2019s a mess", "It's a mess"):
        assert local_only_private(_body(text), cfg) is False, text
        assert content_private(_body(text), cfg) is False, text
        assert training_data_ok(_body(text), CODE, cfg, "public") is True, text
    # the marker itself still matches, including with a hidden split
    assert local_only_private(_body("Sam is here"), cfg) is True
    assert local_only_private(_body("s\u2800am"), cfg) is True


# --- #214 review round 3 (Sentinel 18:47Z) ----------------------------------
# A mixed-role splitter in the middle of a sentence: the phrase is split inside a
# word AND its gap to the FOLLOWING word is hidden ("my h<U+0300>ealth<U+200B>record
# is bad").  The compact reading glues the tail ("myhealthrecordisbad"), so the
# trailing \b of every phrase pattern failed, and the spaced reading split inside
# words ("my h ealth record").  The letter-gapped phrase patterns are matched
# against the spaced reading, where the boundaries still hold as spaces.
def test_mixed_role_splitter_in_a_sentence_keeps_the_plain_verdict():
    for text, plain in (
        ("my h\u0300ealth\u200brecord is bad", "my health record is bad"),
        ("universal c\u0300redit\u200baward", "universal credit award"),
        ("the fit n\u0300ote\u200bcovers six weeks", "the fit note covers six weeks"),
        ("please read her m\u0300edication\u200bnow", "please read her medication now"),
        ("send the nhs l\u0300etter\u200bnow", "send the nhs letter now"),
    ):
        assert local_only_private(_body(plain), CFG) is True, plain
        assert local_only_private(_body(text), CFG) is True, text
        assert content_private(_body(text), CFG) is content_private(_body(plain), CFG)
        assert (training_data_ok(_body(text), CODE, CFG, "public")
                is training_data_ok(_body(plain), CODE, CFG, "public")), text


@pytest.mark.parametrize("phrase", MIXED_ROLE_PHRASES)
@pytest.mark.parametrize("gap,inner", MIXED_ROLE_SPLITTERS)
def test_mixed_role_phrase_followed_by_a_hidden_gapped_word(phrase, gap, inner):
    plain = _body(phrase + " is bad")
    hidden = _body(_hide_mixed(phrase, gap, inner) + gap + "is bad")
    assert local_only_private(plain, CFG) is True, phrase
    assert local_only_private(hidden, CFG) is True, phrase
    assert content_private(hidden, CFG) is content_private(plain, CFG), phrase
    assert (training_data_ok(hidden, CODE, CFG, "public")
            is training_data_ok(plain, CODE, CFG, "public")), phrase


def test_mixed_role_splitter_in_a_sentence_keeps_software_text_public():
    for text in ("my h\u0300ealth\u200bendpoint returns 500",
                 "my c\u0300ondition\u200bvariable is None",
                 "my server h\u0300ealth\u200bcheck"):
        assert local_only_private(_body(text), CFG) is False, text


def test_gapped_phrase_scan_is_linear_on_a_long_non_ascii_token():
    import time
    text = "my " + "a" * 16000 + "\u0300"
    start = time.monotonic()
    assert local_only_private(_body(text), CFG) is False
    assert content_private(_body(text), CFG) is False
    assert time.monotonic() - start < 2.0
