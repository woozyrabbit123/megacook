"""Behavioural coverage for megacook.freewatch error and edge paths."""
from __future__ import annotations

import json
import runpy
import sys
import urllib.error
from pathlib import Path

import pytest

from megacook import freewatch

REPO = Path(__file__).resolve().parent.parent
OR = "recursive/flint-v1.1:free"


# ------------------------------------------------------------------- headers


def test_headers_adds_provider_auth_and_refuses_missing_keys():
    nv = freewatch._headers(freewatch.SOURCES["nvidia"], {"NVIDIA_API_KEY": " nv-key "})
    assert nv["Authorization"] == "Bearer nv-key"
    assert nv["User-Agent"] == freewatch.USER_AGENT
    assert nv["Accept"] == "application/json"

    gem = freewatch._headers(freewatch.SOURCES["gemini"], {"GEMINI_API_KEY": "gem-key"})
    assert gem["x-goog-api-key"] == "gem-key"
    assert "Authorization" not in gem

    anon = freewatch._headers(freewatch.SOURCES["openrouter"], {})
    assert "Authorization" not in anon and "x-goog-api-key" not in anon

    with pytest.raises(freewatch.WatchError, match="NVIDIA_API_KEY is not set"):
        freewatch._headers(freewatch.SOURCES["nvidia"], {})
    with pytest.raises(freewatch.WatchError, match="GEMINI_API_KEY is not set"):
        freewatch._headers(freewatch.SOURCES["gemini"], {"GEMINI_API_KEY": "   "})


class FakeResponse:
    def __init__(self, body):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


def test_fetch_source_parses_json_and_wraps_network_and_decode_errors(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        seen["timeout"] = timeout
        return FakeResponse(b'{"data": [1]}')

    monkeypatch.setattr(freewatch.urllib.request, "urlopen", fake_urlopen)
    body = freewatch.fetch_source("openrouter", env={}, timeout=5.0)
    assert body == {"data": [1]}
    assert seen["url"] == freewatch.SOURCES["openrouter"]["url"]
    assert seen["timeout"] == 5.0
    assert "authorization" not in seen["headers"]

    def raise_url(*args, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(freewatch.urllib.request, "urlopen", raise_url)
    with pytest.raises(freewatch.WatchError, match="catalogue fetch failed \\(URLError\\)"):
        freewatch.fetch_source("openrouter", env={})

    monkeypatch.setattr(freewatch.urllib.request, "urlopen",
                        lambda *a, **k: FakeResponse(b"not json"))
    with pytest.raises(freewatch.WatchError, match="catalogue is not JSON"):
        freewatch.fetch_source("openrouter", env={})

    # missing key is reported with the source name and never reaches the network
    def fail_if_called(*args, **kwargs):
        raise AssertionError("network must not be called without a key")

    monkeypatch.setattr(freewatch.urllib.request, "urlopen", fail_if_called)
    with pytest.raises(freewatch.WatchError, match="nvidia: NVIDIA_API_KEY is not set"):
        freewatch.fetch_source("nvidia", env={})


# ---------------------------------------------------------------- extraction


def test_zero_pricing_rejects_missing_nonzero_and_non_numeric_fields():
    assert freewatch._zero("not-a-dict") is False
    assert freewatch._zero({"prompt": "0"}) is False  # completion missing
    assert freewatch._zero({"prompt": "0", "completion": "0", "cache": "0.1"}) is False
    assert freewatch._zero({"prompt": "0", "completion": "0", "cache": "n/a"}) is False
    assert freewatch._zero({"prompt": "0", "completion": "0", "cache": None}) is False
    assert freewatch._zero({"prompt": "0", "completion": "0", "cache": 0}) is True


def test_gemini_extraction_skips_non_dict_and_nameless_models():
    payload = {"models": [
        "bad-entry",
        {"name": "", "supportedGenerationMethods": ["generateContent"]},
        {"name": 42, "supportedGenerationMethods": ["generateContent"]},
        {"name": "plain-name", "supportedGenerationMethods": ["generateContent"]},
    ]}
    ids, skipped = freewatch._extract_gemini(payload)
    assert ids == ["plain-name"]
    assert skipped == {}


def test_zen_extraction_skips_non_dict_and_missing_ids():
    payload = {"data": [
        "bad-entry",
        {"type": "chat", "cost": {}},
        {"id": "", "type": "chat"},
        {"id": 99, "type": "chat"},
        {"id": "free-chat", "type": "chat",
         "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}},
    ]}
    ids, skipped = freewatch._extract_zen(payload)
    assert ids == ["free-chat"]
    assert skipped == {}


# -------------------------------------------------------------------- state


def test_load_state_missing_baseline_directory_and_corrupt_shapes(tmp_path):
    assert freewatch.load_state(tmp_path / "missing.json") == {
        "schema": freewatch.SCHEMA, "seen": {}}

    # a directory at the state path is an unreadable OSError, not a first run
    with pytest.raises(freewatch.WatchError, match="could not be read \\(IsADirectoryError\\)"):
        freewatch.load_state(tmp_path)

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text(json.dumps({"schema": freewatch.SCHEMA}), encoding="utf-8")
    with pytest.raises(freewatch.WatchError, match="missing 'seen' object"):
        freewatch.load_state(corrupt)

    corrupt.write_text(json.dumps({"seen": {"openrouter": [1, 2]}}), encoding="utf-8")
    with pytest.raises(freewatch.WatchError, match="not a list of ids"):
        freewatch.load_state(corrupt)

    good = tmp_path / "good.json"
    good.write_text(json.dumps({"schema": freewatch.SCHEMA,
                                "seen": {"openrouter": [OR]}}), encoding="utf-8")
    assert freewatch.load_state(good)["seen"] == {"openrouter": [OR]}


def test_atomic_write_cleans_up_temp_file_when_write_fails(tmp_path, monkeypatch):
    target = tmp_path / "out.txt"
    target.write_text("old", encoding="utf-8")

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(freewatch.os, "fdopen", boom)
    with pytest.raises(OSError, match="disk full"):
        freewatch._atomic_write(target, "new")
    assert target.read_text(encoding="utf-8") == "old"
    assert not list(tmp_path.glob(".out.txt.*.tmp"))


def test_atomic_write_propagates_when_cleanup_unlink_also_fails(tmp_path, monkeypatch):
    target = tmp_path / "out.txt"

    def boom_fdopen(*args, **kwargs):
        raise OSError("fdopen failed")

    def boom_unlink(*args, **kwargs):
        raise OSError("unlink failed")

    monkeypatch.setattr(freewatch.os, "fdopen", boom_fdopen)
    monkeypatch.setattr(freewatch.os, "unlink", boom_unlink)
    with pytest.raises(OSError, match="fdopen failed"):
        freewatch._atomic_write(target, "new")
    assert not target.exists()


def test_atomic_write_swallows_close_failure_during_cleanup(tmp_path, monkeypatch):
    target = tmp_path / "out.txt"

    def boom_fdopen(*args, **kwargs):
        raise OSError("fdopen failed")

    def boom_close(fd):
        # close the real descriptor first so the test never leaks it, then
        # simulate the cleanup close failure
        real_close(fd)
        raise OSError("close failed")

    real_close = freewatch.os.close
    with monkeypatch.context() as m:
        m.setattr(freewatch.os, "fdopen", boom_fdopen)
        m.setattr(freewatch.os, "close", boom_close)
        with pytest.raises(OSError, match="fdopen failed"):
            freewatch._atomic_write(target, "new")
    assert not target.exists()
    assert not list(tmp_path.glob(".out.txt.*.tmp"))


def test_atomic_write_ignores_post_replace_chmod_failure(tmp_path, monkeypatch):
    target = tmp_path / "out.txt"

    def boom_chmod(*args, **kwargs):
        raise OSError("chmod denied")

    monkeypatch.setattr(freewatch.os, "chmod", boom_chmod)
    freewatch._atomic_write(target, "new", mode=0o600)
    assert target.read_text(encoding="utf-8") == "new"


# ---------------------------------------------------------------------- run


def test_run_reports_non_object_catalogue_as_source_failure(tmp_path):
    def fetch(name, env=None, timeout=25.0):
        if name == "openrouter":
            return ["not", "an", "object"]
        return {"data": []}

    report = freewatch.run(tmp_path, fetch=fetch, repo_root=REPO, env={})
    row = report["sources"]["openrouter"]
    assert row["ok"] is False
    assert "openrouter: catalogue is not a JSON object" == row["error"]
    assert "openrouter" not in report["propose"]


def test_short_truncates_with_more_count_and_render_report_lists_skipped():
    assert freewatch._short(["a", "b", "c"], limit=2) == "a, b, ... (+1 more)"
    assert freewatch._short(["a", "b"], limit=2) == "a, b"

    report = {
        "run": "2026-12-31T00:00:00Z", "mode": "appeared", "first_run": False,
        "sources": {"gemini": {
            "ok": True, "verification": "unverified", "catalogue": 2,
            "allowlisted": 1, "new": [], "gone": [],
            "skipped": {"gemini-tts": "non-chat family"}, "appeared": [],
        }},
        "propose": {},
    }
    text = freewatch.render_report(report)
    assert "skipped: gemini-tts (non-chat family)" in text
    assert "proposal: none" in text


# ----------------------------------------------------------- proposal edits


def test_last_block_errors_when_marker_missing_or_unterminated():
    with pytest.raises(freewatch.WatchError, match="template has no"):
        freewatch._last_block("no blocks here\n", "[[providers.gemini.models]]")
    text = '[[providers.gemini.models]]\nid = "a"\nabc'
    with pytest.raises(freewatch.WatchError, match="not terminated by a blank line"):
        freewatch._last_block(text, "[[providers.gemini.models]]")


def test_add_model_blocks_requires_an_id_line():
    block = '[[providers.openrouter.models]]\nname = "no id"\n\n'
    with pytest.raises(freewatch.WatchError, match="block has no id line"):
        freewatch._add_model_blocks(block, "openrouter", ["new/model:free"])


def test_add_free_ids_requires_anchor_and_closing_line():
    with pytest.raises(freewatch.WatchError, match="no FREE_IDS literal for nvidia"):
        freewatch._add_free_ids("FREE_IDS = {}\n", "nvidia", ["x"])
    text = 'FREE_IDS = {\n    "nvidia": frozenset({\n        "a",\n'
    with pytest.raises(freewatch.WatchError, match="unexpected FREE_IDS literal"):
        freewatch._add_free_ids(text, "nvidia", ["x"])


def test_add_tuple_items_requires_anchor_and_closing_paren():
    with pytest.raises(freewatch.WatchError, match="no tuple literal starting with"):
        freewatch._add_tuple_items("OTHER = ()\n", "DEFAULT_MODEL_PRIORITY = (\n", ["x"])
    text = "DEFAULT_MODEL_PRIORITY = (\n    \"a\",\n"
    with pytest.raises(freewatch.WatchError, match="is not closed"):
        freewatch._add_tuple_items(text, "DEFAULT_MODEL_PRIORITY = (\n", ["x"])


# ---------------------------------------------------------------------- CLI


def test_cli_json_flag_prints_the_report_as_json(tmp_path, monkeypatch, capsys):
    fake_report = {"run": "2026-12-31T00:00:00Z", "sources": {}, "propose": {},
                   "first_run": False, "mode": "appeared"}
    monkeypatch.setattr(freewatch, "run", lambda *a, **k: fake_report)
    rc = freewatch.main(["--state-dir", str(tmp_path), "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == fake_report


def test_cli_proposal_write_error_returns_one(tmp_path, monkeypatch, capsys):
    fake_report = {"run": "2026-12-31T00:00:00Z", "sources": {},
                   "propose": {"openrouter": ["new/model:free"]},
                   "first_run": False, "mode": "appeared"}
    monkeypatch.setattr(freewatch, "run", lambda *a, **k: fake_report)

    def boom_write(*a, **k):
        raise freewatch.WatchError("no write")

    monkeypatch.setattr(freewatch, "write_proposal", boom_write)
    rc = freewatch.main(["--state-dir", str(tmp_path), "--proposal-dir",
                         str(tmp_path / "out"), "--propose"])
    assert rc == 1
    assert "proposal not written: no write" in capsys.readouterr().err


def test_module_entrypoint_help_exits_cleanly(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["freewatch", "--help"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("megacook.freewatch", run_name="__main__", alter_sys=True)
    assert exc.value.code == 0
