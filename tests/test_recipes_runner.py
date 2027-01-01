"""Tests for the shared GUI recipe runner (recipes/rec.py).

Each test runs in a temp copy of the recipes tree so the committed
index.json / runs.jsonl are never touched, and no X display is needed.
"""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "recipes")

FAIL_RECIPE = """\
from rec import chk

VERSION = 1
DESCRIPTION = "deliberate failing check"
INPUTS = {}


def run(**inputs):
    chk(True, "first step")
    chk(False, "deliberate failure")
    return {}
"""

OK_RECIPE = """\
from rec import chk

VERSION = 1
DESCRIPTION = "always passes"
INPUTS = {}


def run(**inputs):
    chk(True, "fine")
    return {"done": True}
"""


def _tree(tmp_path):
    dst = os.path.join(str(tmp_path), "recipes")
    shutil.copytree(SRC, dst)
    for name in ("index.json", "runs.jsonl"):
        p = os.path.join(dst, name)
        if os.path.exists(p):
            os.remove(p)
    return dst


def _recipe(dst, name, body):
    path = os.path.join(dst, "recipes", name + ".py")
    with open(path, "w") as f:
        f.write(body)
    return path


def _run(dst, *args):
    return subprocess.run(
        [sys.executable, os.path.join(dst, "rec.py"), *args],
        cwd=dst, capture_output=True, text=True, timeout=60,
    )


def _index(dst):
    with open(os.path.join(dst, "index.json")) as f:
        return json.load(f)


def test_checkfail_exits_2_and_prints_needs_model(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_fail", FAIL_RECIPE)
    r = _run(dst, "run", "zz_fail")
    assert r.returncode == 2, r.stdout + r.stderr
    assert "CHECKFAIL" in r.stdout and "deliberate failure" in r.stdout
    assert "NEEDS_MODEL" in r.stdout
    ent = _index(dst)["zz_fail"]
    assert ent["ok"] == 0 and ent["runs"] == 1
    assert "deliberate failure" in ent["last_error"]
    # a failed run must not be credited as time saved
    assert ent.get("time_saved_s", 0) == 0


def test_success_exits_0_and_records(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_ok", OK_RECIPE)
    r = _run(dst, "run", "zz_ok")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.startswith("OK zz_ok")
    ent = _index(dst)["zz_ok"]
    assert ent["ok"] == 1 and ent["runs"] == 1
    assert ent["time_saved_s"] > 0


def test_success_clears_last_error(tmp_path):
    dst = _tree(tmp_path)
    path = _recipe(dst, "zz_flip", FAIL_RECIPE)
    assert _run(dst, "run", "zz_flip").returncode == 2
    assert "last_error" in _index(dst)["zz_flip"]
    with open(path, "w") as f:
        f.write(OK_RECIPE)
    assert _run(dst, "run", "zz_flip").returncode == 0
    ent = _index(dst)["zz_flip"]
    assert "last_error" not in ent
    assert ent["ok"] == 1 and ent["runs"] == 2
    assert ent["success_rate"] == 0.5


def test_run_and_show_without_name_print_usage(tmp_path):
    dst = _tree(tmp_path)
    for args in (("run",), ("show",)):
        r = _run(dst, *args)
        assert r.returncode == 1, r.stdout + r.stderr
        assert "usage" in r.stdout
        assert "Traceback" not in r.stdout + r.stderr
