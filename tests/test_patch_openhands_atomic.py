"""patch_openhands must preflight all three venv files before writing any.

Regression tests for partial/non-atomic patching and marker-only false
success: a failure on any file must leave every file byte-identical, anchor
counts must be exact, and a marker comment alone is not proof of patching.
"""
import os
import stat
import sys
from pathlib import Path

import pytest

CREW = Path(__file__).resolve().parents[1] / "scripts" / "coding_crew"
sys.path.insert(0, str(CREW))

import patch_openhands  # noqa: E402

_LLM_REL = Path("venvs/openhands/lib/python3.12/site-packages/openhands/sdk/llm")
_ANCHOR = '    if llm._prompt_cache_key:\n        out["prompt_cache_key"] = llm._prompt_cache_key\n'
_PATCHED_ANCHOR = (
    '    # [openhands-crew patch] local megacook router rejects prompt_cache_key\n'
    '    if llm._prompt_cache_key and False:\n'
    '        out["prompt_cache_key"] = llm._prompt_cache_key\n'
)


def _options_body(anchors=1, patched=0):
    return ('def to_dict(llm):\n    out = {}\n'
            + _ANCHOR * anchors + _PATCHED_ANCHOR * patched
            + '    return out\n')


def _llm_body(sites=2, patched_sites=0, marker_only=False):
    parts = ["import json\nimport os\n\n\n"]
    if marker_only:
        parts.append("# [openhands-crew patch] extra request headers from env\n")
    for i in range(sites):
        parts.append(
            f"def f{i}():\n    return litellm_completion(\n"
            "        drop_params=self.drop_params,\n    )\n")
    for i in range(patched_sites):
        parts.append(
            f"def g{i}():\n    return litellm_completion(\n"
            "        drop_params=self.drop_params,\n"
            "                    # [openhands-crew patch] extra request headers from env\n"
            '                    extra_headers=(json.loads(os.environ.get("OPENHANDS_EXTRA_HEADERS") or "{}") or None),\n'
            "    )\n")
    if sites == 0 and patched_sites == 0 and not marker_only:
        parts.append("def f():\n    return None\n")
    return "".join(parts)


def _tree(tmp_path, monkeypatch, *, llm=None, chat=None, responses=None):
    monkeypatch.delenv("OPENHANDS_EXTRA_HEADERS", raising=False)
    base = tmp_path / _LLM_REL / "options"
    base.mkdir(parents=True)
    (base / "chat_options.py").write_text(
        _options_body() if chat is None else chat, encoding="utf-8")
    (base / "responses_options.py").write_text(
        _options_body() if responses is None else responses, encoding="utf-8")
    llm_py = tmp_path / _LLM_REL / "llm.py"
    llm_py.write_text(_llm_body() if llm is None else llm, encoding="utf-8")
    monkeypatch.setattr(patch_openhands, "BASE", base)
    monkeypatch.setattr(patch_openhands, "LLM_PY", llm_py)
    return base, llm_py


def _snapshot(base, llm_py):
    snap = {}
    for p in (llm_py, base / "chat_options.py", base / "responses_options.py"):
        snap[p.name] = (p.read_bytes()
                        if p.is_file() and not p.is_symlink() else None)
    return snap


def test_missing_responses_options_writes_nothing(tmp_path, monkeypatch):
    base, llm_py = _tree(tmp_path, monkeypatch)
    (base / "responses_options.py").unlink()
    before = _snapshot(base, llm_py)
    assert patch_openhands.main() == 1
    assert _snapshot(base, llm_py) == before


def test_marker_only_llm_is_not_success_and_writes_nothing(tmp_path, monkeypatch):
    base, llm_py = _tree(
        tmp_path, monkeypatch, llm=_llm_body(sites=0, marker_only=True))
    before = _snapshot(base, llm_py)
    assert patch_openhands.main() == 1
    assert _snapshot(base, llm_py) == before


def test_marker_only_options_is_not_success(tmp_path, monkeypatch):
    marker = ("# [openhands-crew patch] local megacook router rejects "
              "prompt_cache_key\ndef to_dict(llm):\n    return {}\n")
    base, llm_py = _tree(tmp_path, monkeypatch, chat=marker)
    before = _snapshot(base, llm_py)
    assert patch_openhands.main() == 1
    assert _snapshot(base, llm_py) == before


@pytest.mark.parametrize("sites", [0, 1, 3])
def test_llm_anchor_count_must_be_exactly_two(tmp_path, monkeypatch, sites):
    base, llm_py = _tree(tmp_path, monkeypatch, llm=_llm_body(sites=sites))
    before = _snapshot(base, llm_py)
    assert patch_openhands.main() == 1
    assert _snapshot(base, llm_py) == before


def test_llm_partially_patched_sites_fail_closed(tmp_path, monkeypatch):
    # One site already patched, one bare: neither clean state, refuse.
    base, llm_py = _tree(
        tmp_path, monkeypatch, llm=_llm_body(sites=1, patched_sites=1))
    before = _snapshot(base, llm_py)
    assert patch_openhands.main() == 1
    assert _snapshot(base, llm_py) == before


@pytest.mark.parametrize("chat", [
    _options_body(anchors=2),                 # second anchor left behind before
    _options_body(anchors=1, patched=1),      # patched + leftover old anchor
    _options_body(anchors=0, patched=2),      # duplicated patch
    _options_body(anchors=0),                 # anchor drifted away
])
def test_options_anchor_counts_must_be_exact(tmp_path, monkeypatch, chat):
    base, llm_py = _tree(tmp_path, monkeypatch, chat=chat)
    before = _snapshot(base, llm_py)
    assert patch_openhands.main() == 1
    assert _snapshot(base, llm_py) == before


def test_symlinked_target_refused_and_host_file_intact(tmp_path, monkeypatch):
    base, llm_py = _tree(tmp_path, monkeypatch)
    host = tmp_path / "host_llm.py"
    host.write_text(_llm_body(), encoding="utf-8")
    llm_py.unlink()
    llm_py.symlink_to(host)
    before = _snapshot(base, llm_py)
    assert patch_openhands.main() == 1
    assert host.read_text(encoding="utf-8") == _llm_body()
    assert _snapshot(base, llm_py) == before
    assert llm_py.is_symlink()


def test_symlinked_parent_directory_refused(tmp_path, monkeypatch):
    base, llm_py = _tree(tmp_path, monkeypatch)
    host_dir = tmp_path / "host_options"
    host_dir.mkdir()
    for name in ("chat_options.py", "responses_options.py"):
        (host_dir / name).write_text(_options_body(), encoding="utf-8")
        (base / name).unlink()
    base.rmdir()
    base.symlink_to(host_dir, target_is_directory=True)
    before = _snapshot(base, llm_py)
    assert patch_openhands.main() == 1
    assert (host_dir / "chat_options.py").read_text(
        encoding="utf-8") == _options_body()
    assert _snapshot(base, llm_py) == before


def test_non_utf8_target_fails_closed_and_writes_nothing(tmp_path, monkeypatch):
    base, llm_py = _tree(tmp_path, monkeypatch)
    (base / "chat_options.py").write_bytes(b"\xff\xfe" + _options_body().encode())
    before = _snapshot(base, llm_py)
    assert patch_openhands.main() == 1
    assert _snapshot(base, llm_py) == before


def test_directory_target_fails_closed_and_writes_nothing(tmp_path, monkeypatch):
    base, llm_py = _tree(tmp_path, monkeypatch)
    (base / "responses_options.py").unlink()
    (base / "responses_options.py").mkdir()
    before = _snapshot(base, llm_py)
    assert patch_openhands.main() == 1
    assert _snapshot(base, llm_py) == before


def test_oversized_target_fails_closed_and_writes_nothing(tmp_path, monkeypatch):
    padding = "# " + "x" * (8 * 1024 * 1024) + "\n"
    base, llm_py = _tree(tmp_path, monkeypatch, llm=padding + _llm_body())
    before = _snapshot(base, llm_py)
    assert patch_openhands.main() == 1
    assert _snapshot(base, llm_py) == before


@pytest.mark.parametrize("raw", [
    "not json",
    '["x-session"]',
    '"x-session"',
    '{"x-session": 7}',
    '{"x-session": "a\\r\\nb"}',
    '{"": "v"}',
])
def test_invalid_extra_headers_env_fails_closed(tmp_path, monkeypatch, raw):
    base, llm_py = _tree(tmp_path, monkeypatch)
    monkeypatch.setenv("OPENHANDS_EXTRA_HEADERS", raw)
    before = _snapshot(base, llm_py)
    assert patch_openhands.main() == 1
    assert _snapshot(base, llm_py) == before


def test_genuine_patch_compiles_and_rerun_is_no_write_idempotent(
        tmp_path, monkeypatch):
    base, llm_py = _tree(tmp_path, monkeypatch)
    monkeypatch.setenv("OPENHANDS_EXTRA_HEADERS", '{"x-opencode-session": "s-1"}')
    os.chmod(llm_py, 0o640)
    assert patch_openhands.main() == 0
    for p in (llm_py, base / "chat_options.py", base / "responses_options.py"):
        compile(p.read_text(encoding="utf-8"), str(p), "exec")
    llm_text = llm_py.read_text(encoding="utf-8")
    assert llm_text.count("extra_headers=(json.loads(") == 2
    for name in ("chat_options.py", "responses_options.py"):
        text = (base / name).read_text(encoding="utf-8")
        assert text.count("if llm._prompt_cache_key and False:") == 1
        assert _ANCHOR not in text
    assert stat.S_IMODE(llm_py.stat().st_mode) == 0o640
    inodes = {p.name: p.stat().st_ino
              for p in (llm_py, base / "chat_options.py",
                        base / "responses_options.py")}
    assert patch_openhands.main() == 0
    assert {p.name: p.stat().st_ino
            for p in (llm_py, base / "chat_options.py",
                      base / "responses_options.py")} == inodes


def test_write_failure_rolls_back_already_written_files(tmp_path, monkeypatch):
    base, llm_py = _tree(tmp_path, monkeypatch)
    before = _snapshot(base, llm_py)
    real_write = patch_openhands._atomic_write
    state = {"failed": False}

    def flaky(path, text, mode):
        if path.name == "chat_options.py" and not state["failed"]:
            state["failed"] = True
            raise OSError("simulated write failure")
        return real_write(path, text, mode)

    monkeypatch.setattr(patch_openhands, "_atomic_write", flaky)
    assert patch_openhands.main() == 1
    assert _snapshot(base, llm_py) == before
