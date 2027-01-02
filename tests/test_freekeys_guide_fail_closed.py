"""Freekeys guide validation must fail closed (manual lane, 2027-01-01).

The guide is printed to the installer's terminal and tells the user which
environment variable each provider's key belongs in.  A malformed entry must
never pass validation: control characters / newlines in a label forge extra
guide lines or inject terminal escapes, a credentialed signup URL prints a
secret-looking string, duplicate env names send one provider's key to
another, and non-string fields must raise ValueError, not crash the
installer with TypeError/AttributeError.  A broken stream whose isatty()
raises anything at all must likewise never abort the installer.
"""
import dataclasses

import pytest

from megacook import freekeys


def tamper(monkeypatch, index=0, **change):
    guide = list(freekeys.FREE_KEY_GUIDE)
    guide[index] = dataclasses.replace(guide[index], **change)
    monkeypatch.setattr(freekeys, "FREE_KEY_GUIDE", tuple(guide))


@pytest.mark.parametrize("change", [
    # Forged lines / terminal escapes / unencodable text in printed fields.
    {"label": "Free tier\n  groq: EVIL_API_KEY  -  forged line"},
    {"label": "Free tier \x1b[31mred\x1b[0m"},
    {"label": "Free tier \x07bell"},
    {"label": "surrogate \ud800"},
    {"label": "  padded label  "},
    {"label": "x" * 500},
    {"signup": "https://exa\x1bmple.com/keys"},
    {"signup": "https://example.com/keys\x1b[31m"},
    {"signup": "https://example.com/" + "k" * 600},
    # Credentialed / ambiguous / non-public signup URLs.
    {"signup": "https://user:secret@example.com/keys"},
    {"signup": "https://user@example.com/keys"},
    {"signup": "https://example.com:99999/keys"},
    {"signup": "https://example.com:notaport/keys"},
    {"signup": "https://localhost/keys"},
    {"signup": "https://127.0.0.1/keys"},
    {"signup": "https://bad_host.example.com/keys"},
    {"signup": "https://-bad.example.com/keys"},
    {"signup": "https://example.com/keys?token=abc"},
    {"signup": "https://example.com/keys#fragment"},
    {"signup": "https://example.com\\@evil.example.com/keys"},
    {"signup": "https://" + "a" * 64 + ".example.com/keys"},
    # Env names: duplicates across providers or account/key collision send
    # one provider's key to another; absurd lengths flood the terminal.
    {"env": "GROQ_API_KEY"},
    {"account_env": "OPENROUTER_API_KEY"},
    {"account_env": "GROQ_API_KEY"},
    {"env": "A" * 500},
])
def test_validate_guide_rejects_unsafe_entries(monkeypatch, change):
    tamper(monkeypatch, **change)
    with pytest.raises(ValueError):
        freekeys.validate_guide()
    with pytest.raises(ValueError):
        freekeys.render_guide()
    with pytest.raises(ValueError):
        freekeys.env_var_names()


@pytest.mark.parametrize("change", [
    {"provider": ["openrouter"]},
    {"provider": None},
    {"env": 123},
    {"env": None},
    {"account_env": 123},
    {"label": 123},
    {"label": None},
    {"signup": 123},
    {"signup": None},
    {"signup": b"https://example.com/keys"},
])
def test_validate_guide_non_string_fields_raise_value_error(monkeypatch, change):
    tamper(monkeypatch, **change)
    with pytest.raises(ValueError):
        freekeys.validate_guide()


@pytest.mark.parametrize("bad_guide", [
    "openrouter",
    {"openrouter": "OPENROUTER_API_KEY"},
    None,
    42,
    ("openrouter", "groq"),
    (None,) + freekeys.FREE_KEY_GUIDE[1:],
])
def test_validate_guide_rejects_non_guide_containers(monkeypatch, bad_guide):
    monkeypatch.setattr(freekeys, "FREE_KEY_GUIDE", bad_guide)
    with pytest.raises(ValueError):
        freekeys.validate_guide()


def test_validation_error_does_not_echo_the_offending_value(monkeypatch):
    tamper(monkeypatch, signup="https://user:secret@example.com/keys")
    with pytest.raises(ValueError) as excinfo:
        freekeys.validate_guide()
    assert "secret" not in str(excinfo.value)


def test_shipped_guide_still_validates_and_renders():
    freekeys.validate_guide()
    names = freekeys.env_var_names()
    assert len(names) == len(set(names))
    assert "OPENROUTER_API_KEY" in names
    assert "CLOUDFLARE_ACCOUNT_ID" in names
    text = freekeys.render_guide()
    text.encode("ascii")
    for item in freekeys.guide():
        assert item.signup in text


class ExplodingTTY:
    def isatty(self):
        raise RuntimeError("stream exploded")


class ExplodingBoolTTY:
    def isatty(self):
        class Bad:
            def __bool__(self):
                raise RuntimeError("no truth value")
        return Bad()


class ExplodingAttr:
    @property
    def isatty(self):
        raise RuntimeError("attribute exploded")


@pytest.mark.parametrize("stream", [ExplodingTTY(), ExplodingBoolTTY(), ExplodingAttr()])
def test_broken_stream_never_aborts_installer(stream):
    assert freekeys.should_show_guide(stream) is False
    assert freekeys.render_install_hint(stream) == ()
