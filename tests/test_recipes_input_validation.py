"""Unknown recipe inputs are runner errors, not fake recipe failures.

recipes/rec.py promises: "recipe metadata and CLI inputs are validated
before the recipe runs, so a malformed recipe/input is a runner error
(exit 1, nothing recorded), not a fake recipe failure in the history."

On main a typo'd input (``urll=...`` for ``url``) instead reached
``mod.run(**inputs)``: an explicit-signature recipe raised TypeError,
which the runner recorded in index.json/runs.jsonl as a failed run
(success_rate/last_error polluted, self-heal misled), and a
``run(**inputs)`` recipe silently ran with the default value, doing
the wrong GUI job. These tests pin the promised behaviour.
"""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "recipes")

EXPLICIT = """\
VERSION = 1
DESCRIPTION = "explicit signature"
INPUTS = {"url": "https://example.com"}


def run(url="https://example.com"):
    with open("ran.txt", "w") as f:
        f.write(url)
    return {"url": url}
"""

KWARGS = """\
VERSION = 1
DESCRIPTION = "kwargs signature"
INPUTS = {"url": "https://example.com"}


def run(**inputs):
    with open("ran.txt", "w") as f:
        f.write(inputs.get("url", "https://example.com"))
    return {}
"""

NO_INPUTS = """\
VERSION = 1
DESCRIPTION = "no INPUTS declared"


def run(url="https://example.com"):
    with open("ran.txt", "w") as f:
        f.write(url)
    return {}
"""

MISMATCHED = """\
VERSION = 1
DESCRIPTION = "INPUTS declares more than run accepts"
INPUTS = {"url": "https://example.com", "extra": "x"}


def run(url="https://example.com"):
    with open("ran.txt", "w") as f:
        f.write(url)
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
    with open(os.path.join(dst, "recipes", name + ".py"), "w") as f:
        f.write(body)


def _run(dst, *args):
    return subprocess.run(
        [sys.executable, os.path.join(dst, "rec.py"), *args],
        cwd=dst, capture_output=True, text=True, timeout=60,
    )


def _assert_refused_unrecorded(dst, r, bad_name):
    assert r.returncode == 1, r.stdout + r.stderr
    assert "unknown input" in r.stdout
    assert bad_name in r.stdout
    assert "Traceback" not in r.stdout + r.stderr
    # The recipe never ran (no silent default-value GUI job) ...
    assert not os.path.exists(os.path.join(dst, "ran.txt"))
    # ... and nothing was recorded as a (fake) recipe failure.
    assert not os.path.exists(os.path.join(dst, "index.json"))
    assert not os.path.exists(os.path.join(dst, "runs.jsonl"))


def test_typo_input_explicit_signature_refused_unrecorded(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_typo", EXPLICIT)
    r = _run(dst, "run", "zz_typo", "urll=https://example.org")
    _assert_refused_unrecorded(dst, r, "urll")
    assert "url" in r.stdout  # valid inputs are named for the caller


def test_typo_input_kwargs_recipe_does_not_run_with_default(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_kwargs", KWARGS)
    r = _run(dst, "run", "zz_kwargs", "urll=https://example.org")
    _assert_refused_unrecorded(dst, r, "urll")


def test_unknown_input_alongside_valid_one_refused(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_mixed", EXPLICIT)
    r = _run(dst, "run", "zz_mixed",
             "url=https://example.org", "bogus=1")
    _assert_refused_unrecorded(dst, r, "bogus")


def test_typo_input_without_declared_inputs_refused(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_noinputs", NO_INPUTS)
    r = _run(dst, "run", "zz_noinputs", "urll=https://example.org")
    _assert_refused_unrecorded(dst, r, "urll")


def test_declared_input_run_does_not_accept_refused(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_mismatch", MISMATCHED)
    r = _run(dst, "run", "zz_mismatch", "extra=1")
    _assert_refused_unrecorded(dst, r, "extra")


def test_valid_input_still_runs_and_records(tmp_path):
    dst = _tree(tmp_path)
    _recipe(dst, "zz_valid", EXPLICIT)
    r = _run(dst, "run", "zz_valid", "url=https://example.org")
    assert r.returncode == 0, r.stdout + r.stderr
    with open(os.path.join(dst, "ran.txt")) as f:
        assert f.read() == "https://example.org"
    with open(os.path.join(dst, "index.json")) as f:
        ent = json.load(f)["zz_valid"]
    assert ent["ok"] == 1 and ent["runs"] == 1
