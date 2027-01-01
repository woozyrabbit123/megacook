"""recipes/rec.py must fail closed: no path escape, no silent index loss.

The runner executes recipe files by name and keeps the only run history in
index.json/runs.jsonl.  On main: ``run ../evil`` executes a .py outside the
recipes dir, a symlinked recipe/index/runs file is followed, a corrupt or
planted index is silently treated as empty and then overwritten (history
lost), malformed recipe metadata / inputs crash with tracebacks or are
recorded as recipe failures, a non-serialisable result double-records the
run, and an unknown command exits 0.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "recipes")

OK_RECIPE = """\
from rec import chk
VERSION = 1
DESCRIPTION = "always passes"
INPUTS = {}
def run(**inputs):
    chk(True, "fine")
    return {"done": True}
"""

MARKER_RECIPE = """\
import os
VERSION = 1
DESCRIPTION = "writes a marker if executed"
INPUTS = {}
def run(**inputs):
    open(os.path.join(os.path.dirname(__file__), "..", "EXECUTED"), "w").write("x")
    return {}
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


# --- name / path escape ----------------------------------------------------

@pytest.mark.parametrize("name", ["../evil", "..", ".", "a/b", "a.py",
                                  "-x", "", "a b", "a\\b", "/abs"])
def test_run_refuses_non_recipe_names(tmp_path, name):
    dst = _tree(tmp_path)
    # a loadable module sitting outside recipes/recipes/
    with open(os.path.join(dst, "evil.py"), "w") as f:
        f.write(MARKER_RECIPE)
    r = _run(dst, "run", name)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "Traceback" not in r.stdout + r.stderr
    assert not os.path.exists(os.path.join(dst, "EXECUTED"))
    assert not os.path.exists(os.path.join(dst, "index.json"))


def test_symlinked_recipe_not_executed(tmp_path):
    dst = _tree(tmp_path)
    outside = os.path.join(str(tmp_path), "outside.py")
    with open(outside, "w") as f:
        f.write(MARKER_RECIPE)
    os.symlink(outside, os.path.join(dst, "recipes", "zz_link.py"))
    r = _run(dst, "run", "zz_link")
    assert r.returncode == 1, r.stdout + r.stderr
    assert not os.path.exists(os.path.join(dst, "EXECUTED"))
    assert not os.path.exists(os.path.join(dst, "index.json"))


def test_missing_and_broken_recipe_clean_error_no_record(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_syntax", "def run(:\n")
    for name in ("zz_missing", "zz_syntax"):
        r = _run(dst, "run", name)
        assert r.returncode == 1, (name, r.stdout, r.stderr)
        assert "Traceback" not in r.stdout + r.stderr
    assert not os.path.exists(os.path.join(dst, "index.json"))


# --- index integrity: never silently reset / overwrite history --------------

@pytest.mark.parametrize("blob", [
    b"{corrupt",
    b"[1, 2]",
    b'{"zz_ok": {"runs": 1, "runs": 2}}',          # duplicate keys
    b'{"zz_ok": {"runs": NaN}}',                    # non-finite constant
    b'{"zz_ok": "planted"}',                        # entry not an object
    b'{"zz_ok": {"runs": "3", "ok": 1}}',           # counter not an int
    b'{"zz_ok": {"runs": 1, "ok": 2}}',             # ok > runs
    b'{"zz_ok": {"runs": -1, "ok": 0}}',
    b'{"zz_ok": {"runs": true, "ok": 0}}',          # bool is not a counter
    b'{"zz_ok": {"runs": 1, "ok": 1, "manual_seconds": "x"}}',
    b'{"zz_ok": {"runs": 1, "ok": 1, "version": "1"}}',
    b'{"zz_ok": {"runs": 1, "ok": 1, "what": 42}}',
    b'{"zz_ok": {"name": "other", "runs": 1, "ok": 1}}',
    b"\xff\xfe{}",                                   # non-UTF-8
])
def test_corrupt_or_planted_index_refused_and_preserved(tmp_path, blob):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_ok", MARKER_RECIPE)
    idx = os.path.join(dst, "index.json")
    with open(idx, "wb") as f:
        f.write(blob)
    r = _run(dst, "run", "zz_ok")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "Traceback" not in r.stdout + r.stderr
    assert not os.path.exists(os.path.join(dst, "EXECUTED"))
    with open(idx, "rb") as f:
        assert f.read() == blob  # history not overwritten
    r = _run(dst, "list")
    assert r.returncode == 1, r.stdout + r.stderr


def test_symlinked_index_and_runs_not_followed(tmp_path):
    for fname in ("index.json", "runs.jsonl"):
        dst = _tree(tmp_path / fname.replace(".", "_"))
        _recipe(dst, "zz_ok", MARKER_RECIPE)
        victim = os.path.join(str(tmp_path), "victim_" + fname)
        with open(victim, "w") as f:
            f.write("{}" if fname.endswith("json") else "keep\n")
        os.symlink(victim, os.path.join(dst, fname))
        r = _run(dst, "run", "zz_ok")
        assert r.returncode == 1, (fname, r.stdout, r.stderr)
        assert not os.path.exists(os.path.join(dst, "EXECUTED"))
        with open(victim) as f:
            assert f.read() == ("{}" if fname.endswith("json") else "keep\n")


def test_valid_existing_index_preserved_and_updated(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_ok", OK_RECIPE)
    with open(os.path.join(dst, "index.json"), "w") as f:
        json.dump({"other": {"name": "other", "runs": 3, "ok": 2,
                             "success_rate": 0.667, "manual_seconds": 90,
                             "future_field": {"x": 1}}}, f)
    r = _run(dst, "run", "zz_ok")
    assert r.returncode == 0, r.stdout + r.stderr
    idx = _index(dst)
    assert idx["other"]["runs"] == 3 and idx["other"]["future_field"] == {"x": 1}
    assert idx["zz_ok"]["runs"] == 1 and idx["zz_ok"]["ok"] == 1
    # atomic save leaves no temp files behind
    assert [n for n in os.listdir(dst) if n.startswith(".index")] == []


# --- recipe metadata / inputs validated before execution --------------------

@pytest.mark.parametrize("body", [
    'VERSION = "1"\nDESCRIPTION = "x"\ndef run(**i):\n    return {}\n',
    'VERSION = True\nDESCRIPTION = "x"\ndef run(**i):\n    return {}\n',
    'VERSION = -1\nDESCRIPTION = "x"\ndef run(**i):\n    return {}\n',
    'VERSION = 1\nDESCRIPTION = 42\ndef run(**i):\n    return {}\n',
    'VERSION = 1\nDESCRIPTION = "x"\nrun = 42\n',
    'VERSION = 1\nDESCRIPTION = "x"\n',  # no run at all
    'VERSION = 1\nDESCRIPTION = "x"\nINPUTS = [1]\ndef run(**i):\n    return {}\n',
])
def test_bad_recipe_metadata_refused_before_run(tmp_path, body):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_bad", body)
    r = _run(dst, "run", "zz_bad")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "Traceback" not in r.stdout + r.stderr
    assert not os.path.exists(os.path.join(dst, "index.json"))


@pytest.mark.parametrize("args", [["novalue"], ["=v"], ["1x=v"], ["a=1", "a=2"],
                                  ["a b=1"]])
def test_bad_inputs_refused_before_run(tmp_path, args):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_ok", MARKER_RECIPE)
    r = _run(dst, "run", "zz_ok", *args)
    assert r.returncode == 1, r.stdout + r.stderr
    assert not os.path.exists(os.path.join(dst, "EXECUTED"))
    assert not os.path.exists(os.path.join(dst, "index.json"))


def test_good_inputs_still_pass(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_ok", OK_RECIPE)
    r = _run(dst, "run", "zz_ok", "url=https://example.invalid/?a=b", "n=3")
    assert r.returncode == 0, r.stdout + r.stderr


# --- result / error rendering cannot corrupt the record ---------------------

def test_nonserialisable_result_records_once_and_succeeds(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_obj",
            'VERSION = 1\nDESCRIPTION = "x"\n'
            'def run(**i):\n    return {"x": object(), "s": "\\ud800"}\n')
    r = _run(dst, "run", "zz_obj")
    assert r.returncode == 0, r.stdout + r.stderr
    ent = _index(dst)["zz_obj"]
    assert ent["runs"] == 1 and ent["ok"] == 1


def test_surrogate_checkfail_message_exits_2(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_surr",
            'from rec import chk\nVERSION = 1\nDESCRIPTION = "x"\n'
            'def run(**i):\n    chk(False, "bad \\ud800 title")\n')
    r = _run(dst, "run", "zz_surr")
    assert r.returncode == 2, r.stdout + r.stderr
    assert "NEEDS_MODEL" in r.stdout
    assert _index(dst)["zz_surr"]["runs"] == 1


def test_unknown_command_fails(tmp_path):
    dst = _tree(tmp_path)
    r = _run(dst, "frobnicate")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "usage" in (r.stdout + r.stderr).lower()


def test_show_unknown_recipe_is_empty_object(tmp_path):
    dst = _tree(tmp_path)
    r = _run(dst, "show", "zz_none")
    assert r.returncode == 0 and json.loads(r.stdout) == {}


# --- record() unit-level validation ------------------------------------------

def _load_rec(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "rec_under_test", os.path.join(SRC, "rec.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.INDEX = os.path.join(str(tmp_path), "index.json")
    mod.RUNS = os.path.join(str(tmp_path), "runs.jsonl")
    return mod


@pytest.mark.parametrize("kwargs", [
    dict(name="../evil", ok=True, secs=1.0),
    dict(name="zz", ok="yes", secs=1.0),
    dict(name="zz", ok=True, secs=float("nan")),
    dict(name="zz", ok=True, secs=float("inf")),
    dict(name="zz", ok=True, secs=-1.0),
    dict(name="zz", ok=True, secs=True),
    dict(name="zz", ok=True, secs=1.0, version="1"),
    dict(name="zz", ok=True, secs=1.0, desc=42),
    dict(name="zz", ok=True, secs=1.0, err=42),
])
def test_record_rejects_invalid_arguments(tmp_path, kwargs):
    mod = _load_rec(tmp_path)
    with pytest.raises((ValueError, TypeError)):
        mod.record(**kwargs)
    assert not os.path.exists(mod.INDEX)
    assert not os.path.exists(mod.RUNS)


def test_huge_result_rendering_bounded(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_huge",
            'VERSION = 1\nDESCRIPTION = "x"\n'
            'def run(**i):\n    return {"x": "y" * 5000000}\n')
    r = _run(dst, "run", "zz_huge")
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(r.stdout) < 1000
