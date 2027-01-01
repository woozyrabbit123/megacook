"""Privacy filter false positives (t_3fd41107): harmless tool output must not mark a
request private, while real personal data still does."""
import pytest

from megacook.privacy import (
    LEGACY_PRIVATE_PATTERNS,
    MEDICAL_CONTEXT_PATTERN,
    content_private,
    effective_private_patterns,
)


def body(text):
    return {"messages": [{"role": "user", "content": text}]}


CFG = {"security": {}}

HARMLESS = [
    "doctor.py prints a diagnosis for each failed check",
    "exit 1 with an explicit oom diagnosis, not a bare rc=",
    "Diagnosis: the worker lease expired before checkpoint",
    "Author: woozyrabbit123 <12345678+woozyrabbit123@users.noreply.github.com>",
    "From: GitHub <noreply@github.com> CI run failed",
    "Reply-To: notifications@github.com",
    "git clone git@github.com:woozyrabbit123/megacook.git",
    "mailer-daemon@googlemail.com returned the message",
    "the prescription for this bug: add an fsync before rename",
    "systemd[1]: Started user@1000.service - User Manager for UID 1000",
]

PRIVATE = [
    "my diagnosis came back on Tuesday",
    "the GP's prescription ran out",
    "her new diagnosis of ADHD",
    "a repeat prescription request",
    "diagnosis for me was depression",
    "I claim universal credit",
    "personal independence payment form",
    "his medical record shows",
    "email me at zenith@example.com",
    "contact jane.doe@gmail.com about it",
    "AB123456C is my NI number",
]


@pytest.mark.parametrize("text", HARMLESS)
def test_harmless_tool_output_is_public(text):
    assert content_private(body(text), CFG) is False


@pytest.mark.parametrize("text", PRIVATE)
def test_personal_data_still_private(text):
    assert content_private(body(text), CFG) is True


def test_noreply_mask_does_not_hide_a_real_address_beside_it():
    text = "noreply@github.com cc jane.doe@gmail.com"
    assert content_private(body(text), CFG) is True


def test_cgroup_mask_does_not_hide_a_real_address_beside_it():
    text = "user@1000.service; contact jane.doe@gmail.com"
    assert content_private(body(text), CFG) is True


def test_legacy_config_pattern_is_upgraded_not_readded():
    legacy = next(iter(LEGACY_PRIVATE_PATTERNS))
    cfg = {"security": {"private_patterns": [legacy]}}
    pats = effective_private_patterns(cfg["security"]["private_patterns"])
    assert legacy not in pats
    assert MEDICAL_CONTEXT_PATTERN in pats
    assert content_private(body("doctor.py diagnosis output"), cfg) is False
    assert content_private(body("my diagnosis"), cfg) is True


def test_custom_patterns_still_apply():
    cfg = {"security": {"private_patterns": [r"\bdiagnosis\b"]}}
    assert content_private(body("doctor.py diagnosis output"), cfg) is True


def test_shipped_config_template_matches_defaults():
    import tomllib
    from pathlib import Path

    import megacook
    toml = Path(megacook.__file__).with_name("config.toml")
    pats = tomllib.loads(toml.read_text())["security"]["private_patterns"]
    assert MEDICAL_CONTEXT_PATTERN in pats
    assert not set(pats) & set(LEGACY_PRIVATE_PATTERNS)
