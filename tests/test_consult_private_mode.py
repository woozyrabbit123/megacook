"""Regression: private consult run files, hook context and vibe plan artifacts are 0600.

Under a normal umask (022) these files used to be written 0644 and were world-readable.
"""
import os
import stat

import pytest

from megacook.consult import hooks, seats
from megacook.vibe import plan


@pytest.fixture
def umask_022():
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


def _assert_private(path, expected_text):
    mode = stat.S_IMODE(path.stat().st_mode)
    assert mode & 0o077 == 0, f"{path.name} is group/world accessible: {oct(mode)}"
    # positive control: the content is still exactly what was written
    assert path.read_text(encoding="utf-8") == expected_text


def test_seats_run_files_are_private(tmp_path, umask_022):
    run_dir = tmp_path / "runs" / "cid1"
    files = {
        "question.md": "# item\n\nprivate question\n",
        "prompt-gemini.md": "private prompt\n",
        "answer-gemini.md": "private answer\n",
        "run.json": '{"id": "cid1"}\n',
    }
    for name, text in files.items():
        seats._write_text(run_dir / name, text)
    for name, text in files.items():
        _assert_private(run_dir / name, text)


def test_hooks_context_file_is_private(tmp_path, umask_022):
    text = "private hook context\n"
    path = hooks._write_context(tmp_path / "home", "pr-review", text)
    _assert_private(path, text)


def test_vibe_plan_artifacts_are_private(tmp_path, umask_022):
    out = tmp_path / "vibe" / "run1"
    out.mkdir(parents=True)
    artifacts = []
    plan._write(out, artifacts, "00-request.md", "private request\n")
    assert artifacts == ["00-request.md"]
    _assert_private(out / "00-request.md", "private request\n")


def test_private_writes_tighten_a_pre_existing_world_readable_file(tmp_path, umask_022):
    path = tmp_path / "runs" / "cid2" / "question.md"
    path.parent.mkdir(parents=True)
    path.write_text("old\n", encoding="utf-8")
    os.chmod(path, 0o644)
    seats._write_text(path, "new private question\n")
    _assert_private(path, "new private question\n")
