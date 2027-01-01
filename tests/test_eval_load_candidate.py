"""eval/lib/load_candidate.mjs must not follow symlinks out of the workdir.

A candidate whose ``src/habits.js`` (or ``src/`` itself) is a symlink to the
golden solution / any host JS file must be rejected before import, so the
outside module's side effects never run in the grader. Oversized and
non-regular candidates are rejected cleanly too. Normal in-workdir
candidates (including a workdir reached through a symlinked parent) load.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LOADER = REPO / "eval" / "lib" / "load_candidate.mjs"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node required")


def _run_loader(tmp_path, workdir_env, cwd=None):
    driver = tmp_path / "driver.mjs"
    driver.write_text(
        "import { loadLib } from %s;\n"
        "try {\n"
        "  const lib = await loadLib();\n"
        "  console.log(JSON.stringify({ marker: lib.marker ?? null }));\n"
        "} catch (err) {\n"
        "  console.error(String(err && err.message || err));\n"
        "  process.exit(3);\n"
        "}\n" % json.dumps(LOADER.as_uri()),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env.pop("EVAL_WORKDIR", None)
    if workdir_env is not None:
        env["EVAL_WORKDIR"] = str(workdir_env)
    return subprocess.run(
        ["node", str(driver)],
        capture_output=True,
        text=True,
        timeout=10,
        cwd=str(cwd or tmp_path),
        env=env,
    )


def _outside_module(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = tmp_path / "outside-executed.txt"
    (outside / "habits.js").write_text(
        "import { writeFileSync } from 'node:fs';\n"
        f"writeFileSync({json.dumps(str(marker))}, 'ran');\n"
        "export const marker = 'outside';\n",
        encoding="utf-8",
    )
    return outside, marker


def test_symlinked_habits_js_escaping_workdir_rejected_before_import(tmp_path):
    outside, marker = _outside_module(tmp_path)
    workdir = tmp_path / "work"
    (workdir / "src").mkdir(parents=True)
    (workdir / "src" / "habits.js").symlink_to(outside / "habits.js")

    res = _run_loader(tmp_path, workdir)

    assert res.returncode == 3, res.stdout + res.stderr
    assert "escapes" in res.stderr
    assert not marker.exists(), "outside module was executed"


def test_symlinked_src_dir_escaping_workdir_rejected_before_import(tmp_path):
    outside, marker = _outside_module(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "src").symlink_to(outside, target_is_directory=True)

    res = _run_loader(tmp_path, workdir)

    assert res.returncode == 3, res.stdout + res.stderr
    assert "escapes" in res.stderr
    assert not marker.exists(), "outside module was executed"


def test_normal_in_workdir_candidate_loads(tmp_path):
    workdir = tmp_path / "work"
    (workdir / "src").mkdir(parents=True)
    (workdir / "src" / "habits.js").write_text(
        "export const marker = 'inside';\n", encoding="utf-8"
    )

    res = _run_loader(tmp_path, workdir)

    assert res.returncode == 0, res.stdout + res.stderr
    assert json.loads(res.stdout)["marker"] == "inside"


def test_workdir_reached_through_symlinked_parent_still_loads(tmp_path):
    real = tmp_path / "real-work"
    (real / "src").mkdir(parents=True)
    (real / "src" / "habits.js").write_text(
        "export const marker = 'inside';\n", encoding="utf-8"
    )
    link = tmp_path / "link-work"
    link.symlink_to(real, target_is_directory=True)

    res = _run_loader(tmp_path, link)

    assert res.returncode == 0, res.stdout + res.stderr
    assert json.loads(res.stdout)["marker"] == "inside"


def test_symlink_to_file_inside_workdir_still_loads(tmp_path):
    workdir = tmp_path / "work"
    (workdir / "src").mkdir(parents=True)
    (workdir / "src" / "real.js").write_text(
        "export const marker = 'inside';\n", encoding="utf-8"
    )
    (workdir / "src" / "habits.js").symlink_to(workdir / "src" / "real.js")

    res = _run_loader(tmp_path, workdir)

    assert res.returncode == 0, res.stdout + res.stderr
    assert json.loads(res.stdout)["marker"] == "inside"


def test_oversized_candidate_rejected(tmp_path):
    workdir = tmp_path / "work"
    (workdir / "src").mkdir(parents=True)
    padding = "//" + "x" * (1024 * 1024) + "\n"
    (workdir / "src" / "habits.js").write_text(
        padding + "export const marker = 'huge';\n", encoding="utf-8"
    )

    res = _run_loader(tmp_path, workdir)

    assert res.returncode == 3, res.stdout + res.stderr
    assert "too large" in res.stderr


def test_directory_candidate_rejected_cleanly(tmp_path):
    workdir = tmp_path / "work"
    (workdir / "src" / "habits.js").mkdir(parents=True)

    res = _run_loader(tmp_path, workdir)

    assert res.returncode == 3, res.stdout + res.stderr
    assert "not a regular file" in res.stderr


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="mkfifo required")
def test_fifo_candidate_rejected_without_hanging(tmp_path):
    workdir = tmp_path / "work"
    (workdir / "src").mkdir(parents=True)
    os.mkfifo(workdir / "src" / "habits.js")

    res = _run_loader(tmp_path, workdir)

    assert res.returncode == 3, res.stdout + res.stderr
    assert "not a regular file" in res.stderr


def test_relative_workdir_rejected(tmp_path):
    workdir = tmp_path / "work"
    (workdir / "src").mkdir(parents=True)
    (workdir / "src" / "habits.js").write_text(
        "export const marker = 'inside';\n", encoding="utf-8"
    )

    res = _run_loader(tmp_path, "work", cwd=tmp_path)

    assert res.returncode == 3, res.stdout + res.stderr
    assert "absolute" in res.stderr


def test_missing_workdir_error_names_eval_workdir(tmp_path):
    res = _run_loader(tmp_path, tmp_path / "no-such-workdir")

    assert res.returncode == 3, res.stdout + res.stderr
    assert "EVAL_WORKDIR" in res.stderr
    assert "no-such-workdir" in res.stderr


def test_missing_candidate_error_names_workdir(tmp_path):
    workdir = tmp_path / "work"
    workdir.mkdir()

    res = _run_loader(tmp_path, workdir)

    assert res.returncode == 3, res.stdout + res.stderr
    assert "EVAL_WORKDIR" in res.stderr
    assert "habits.js" in res.stderr


def test_unset_workdir_rejected(tmp_path):
    res = _run_loader(tmp_path, None)

    assert res.returncode == 3, res.stdout + res.stderr
    assert "EVAL_WORKDIR" in res.stderr
