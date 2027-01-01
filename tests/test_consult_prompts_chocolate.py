"""[Chocolate] Prompt-template inventory: audit what will be sent without dumping bodies.

Scope: ``megacook/consult/prompts.py`` defines the shared rules plus one role text per seat,
but nothing could list them.  The only inspection route was ``--show-prompts``, which dumps
full prompt bodies (context pack included) -- too much to paste into a log or compare across
runs.  ``list_prompt_templates`` / ``show_prompt_template`` /
``prompt_template_fingerprint`` / ``format_prompt_templates`` give name, kind, size and
sha256 per template, with the body returned only on explicit ``include_body=True``.

Acceptance: deterministic order (common first, then ROLES order); sizes/hash match the real
template text; no body (and no body substring) in default output or errors; unknown,
oversized or non-string names refused; corrupt template state (missing/extra/non-string/
empty) fails closed with no partial listing; read paths write nothing.
"""
from __future__ import annotations

import hashlib

import pytest

from megacook.consult import ROLES, prompts
from megacook.consult.errors import UsageError


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_list_covers_common_and_every_role_in_order():
    entries = prompts.list_prompt_templates()
    assert [e["name"] for e in entries] == ["common"] + [f"role:{r}" for r in ROLES]
    assert entries[0]["kind"] == "common" and entries[0]["role"] is None
    for entry, role in zip(entries[1:], ROLES):
        assert entry["kind"] == "role" and entry["role"] == role


def test_list_sizes_and_hashes_match_real_templates():
    by_name = {e["name"]: e for e in prompts.list_prompt_templates()}
    expected = {"common": prompts.COMMON_RULES}
    expected.update({f"role:{r}": prompts.ROLE_TEXT[r] for r in ROLES})
    for name, text in expected.items():
        entry = by_name[name]
        assert entry["chars"] == len(text)
        assert entry["bytes"] == len(text.encode("utf-8"))
        assert entry["lines"] == text.count("\n") + (0 if text.endswith("\n") else 1)
        assert entry["sha256"] == _sha(text)


def test_list_never_contains_bodies():
    for entry in prompts.list_prompt_templates():
        assert "body" not in entry
        blob = repr(entry)
        # No recognisable slice of any template body leaks into the listing.
        assert "MECHANISM" not in blob and "ROLE:" not in blob
        assert prompts.COMMON_RULES[:40] not in blob


def test_show_defaults_to_metadata_only_and_body_is_opt_in():
    meta = prompts.show_prompt_template("role:attack")
    assert meta["name"] == "role:attack" and "body" not in meta
    assert meta["sha256"] == _sha(prompts.ROLE_TEXT["attack"])
    full = prompts.show_prompt_template("role:attack", include_body=True)
    assert full["body"] == prompts.ROLE_TEXT["attack"]
    assert prompts.show_prompt_template("common", include_body=True)["body"] == (
        prompts.COMMON_RULES)


def test_show_rejects_unknown_oversized_and_non_string_names():
    for bad in ("boss", "role:boss", "", "  ", "common ", "COMMON", "x" * 65,
                "role:attack\x1b[31m", None, 42, b"common", ["common"]):
        with pytest.raises(UsageError):
            prompts.show_prompt_template(bad)  # type: ignore[arg-type]


def test_show_error_names_known_templates_without_leaking_bodies():
    with pytest.raises(UsageError) as excinfo:
        prompts.show_prompt_template("boss")
    message = str(excinfo.value)
    assert "common" in message and "role:propose" in message
    assert "MECHANISM" not in message and "ROLE:" not in message


def test_show_rejects_non_bool_include_body():
    for bad in (1, "yes", None):
        with pytest.raises(UsageError):
            prompts.show_prompt_template("common", include_body=bad)  # type: ignore[arg-type]


def test_fingerprint_is_stable_and_tracks_any_template_change(monkeypatch):
    first = prompts.prompt_template_fingerprint()
    assert first == prompts.prompt_template_fingerprint()
    assert len(first) == 64 and all(c in "0123456789abcdef" for c in first)
    monkeypatch.setitem(prompts.ROLE_TEXT, "attack", prompts.ROLE_TEXT["attack"] + " x")
    assert prompts.prompt_template_fingerprint() != first
    monkeypatch.setattr(prompts, "COMMON_RULES", prompts.COMMON_RULES + " y")
    assert prompts.prompt_template_fingerprint() != first


@pytest.mark.parametrize("corrupt", ["missing", "extra", "non-string", "empty"])
def test_corrupt_role_text_fails_closed(monkeypatch, corrupt):
    broken = dict(prompts.ROLE_TEXT)
    if corrupt == "missing":
        del broken["attack"]
    elif corrupt == "extra":
        broken["boss"] = "ROLE: BOSS."
    elif corrupt == "non-string":
        broken["attack"] = b"bytes"  # type: ignore[dict-item]
    else:
        broken["attack"] = "   "
    monkeypatch.setattr(prompts, "ROLE_TEXT", broken)
    with pytest.raises(UsageError):
        prompts.list_prompt_templates()
    with pytest.raises(UsageError):
        prompts.show_prompt_template("common")
    with pytest.raises(UsageError):
        prompts.prompt_template_fingerprint()


@pytest.mark.parametrize("bad_common", ["", "   ", None, 42])
def test_corrupt_common_rules_fails_closed(monkeypatch, bad_common):
    monkeypatch.setattr(prompts, "COMMON_RULES", bad_common)
    with pytest.raises(UsageError):
        prompts.list_prompt_templates()


def test_format_is_one_line_per_template_without_bodies():
    lines = prompts.format_prompt_templates().splitlines()
    entries = prompts.list_prompt_templates()
    assert len(lines) == len(entries)
    for line, entry in zip(lines, entries):
        assert entry["name"] in line
        assert str(entry["chars"]) in line
        assert entry["sha256"][:12] in line
    blob = "\n".join(lines)
    assert "MECHANISM" not in blob and "ROLE:" not in blob


def test_read_paths_write_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prompts.list_prompt_templates()
    prompts.show_prompt_template("common", include_body=True)
    prompts.prompt_template_fingerprint()
    prompts.format_prompt_templates()
    assert list(tmp_path.iterdir()) == []


def test_listing_is_a_fresh_copy_each_call():
    first = prompts.list_prompt_templates()
    first[0]["name"] = "tampered"
    first.clear()
    again = prompts.list_prompt_templates()
    assert again[0]["name"] == "common" and len(again) == 1 + len(ROLES)
