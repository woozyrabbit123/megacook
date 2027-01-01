"""Tests for `rec.py stats`: read-only roll-up incl. never-run recipes.

CLI tests run in a temp copy of the recipes tree (like
test_recipes_runner.py) so they never depend on, or touch, the committed
index.json / runs.jsonl.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "rec_stats_under_test", ROOT / "recipes" / "rec.py")
rec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rec)


def _recipes(tmp_path):
    d = tmp_path / "recipes"
    d.mkdir()
    (d / "alpha.py").write_text(
        "import os\nos._exit(99)  # must never execute during stats\n"
        "VERSION = 3\nDESCRIPTION = 'Alpha thing'\n")
    (d / "beta.py").write_text("VERSION = 1\nDESCRIPTION = 'Beta'\n")
    return d


def _tree(tmp_path):
    dst = tmp_path / "recipes"
    shutil.copytree(ROOT / "recipes", dst)
    for name in ("index.json", "runs.jsonl"):
        p = dst / name
        if p.exists():
            p.unlink()
    return dst


def _cli(dst, *args):
    return subprocess.run(
        [sys.executable, str(dst / "rec.py"), *args],
        cwd=dst, capture_output=True, text=True, timeout=60)


def test_stats_includes_never_run_and_missing(tmp_path):
    index = {"alpha": {"runs": 4, "ok": 1, "time_saved_s": 10.5, "version": 2},
             "ghost": {"runs": 2, "ok": 2, "time_saved_s": 5}}
    out = rec.stats(index=index, recipes_dir=_recipes(tmp_path))
    assert out["recipe_count"] == 3 and out["never_run"] == ["beta"]
    assert out["missing_from_disk"] == ["ghost"] and out["worst"] == "alpha"
    assert out["overall_success_rate"] == 0.5 and out["total_time_saved_s"] == 15.5
    alpha = [r for r in out["recipes"] if r["name"] == "alpha"][0]
    assert alpha["version"] == 3 and alpha["description"] == "Alpha thing"


def test_stats_empty_and_junk_index(tmp_path):
    out = rec.stats(index="junk", recipes_dir=tmp_path / "missing")
    assert out["recipe_count"] == 0 and out["overall_success_rate"] is None
    assert out["worst"] is None and out["runs_nothing"]


def test_stats_version_fallback_and_corrupt_counts(tmp_path):
    d = tmp_path / "recipes"
    d.mkdir()
    (d / "alpha.py").write_text("DESCRIPTION = 'A'\n")  # no VERSION on disk
    index = {"alpha": {"runs": 2, "ok": 5, "version": 7},
             "neg": {"runs": -2, "ok": -1}}
    out = rec.stats(index=index, recipes_dir=d)
    alpha = [r for r in out["recipes"] if r["name"] == "alpha"][0]
    assert alpha["version"] == 7 and alpha["ok"] == 2
    assert alpha["success_rate"] == 1.0 and out["overall_success_rate"] == 1.0
    neg = [r for r in out["recipes"] if r["name"] == "neg"][0]
    assert neg["runs"] == 0 and neg["never_run"] is True


def test_stats_junk_fields_stay_json_serialisable(tmp_path):
    index = {"alpha": {"runs": 1, "ok": 1, "version": "x", "what": 42,
                       "last_run": object(), "time_saved_s": 10 ** 400},
             7: {"runs": 1, "ok": 1}}
    out = rec.stats(index=index, recipes_dir=_recipes(tmp_path))
    json.dumps(out, allow_nan=False)  # must not raise
    alpha = [r for r in out["recipes"] if r["name"] == "alpha"][0]
    assert alpha["time_saved_s"] == 0 and alpha["last_run"] is None


def test_stats_symlinked_recipe_meta_not_followed(tmp_path):
    d = _recipes(tmp_path)
    outside = tmp_path / "outside.py"
    outside.write_text("VERSION = 99\nDESCRIPTION = 'planted'\n")
    os.symlink(outside, d / "linked.py")
    out = rec.stats(index={}, recipes_dir=d)
    linked = [r for r in out["recipes"] if r["name"] == "linked"][0]
    assert linked["on_disk"] is True
    assert linked["version"] is None and linked["description"] is None


def test_stats_cli_json_in_temp_tree_writes_nothing(tmp_path):
    dst = _tree(tmp_path)
    proc = _cli(dst, "stats", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = json.loads(proc.stdout)
    assert out["recipe_count"] >= 1 and out["on_disk_count"] >= 1
    assert out["total_runs"] == 0  # temp tree has no index
    assert not (dst / "index.json").exists()
    assert not (dst / "runs.jsonl").exists()


def test_stats_cli_corrupt_index_fails_closed(tmp_path):
    dst = _tree(tmp_path)
    (dst / "index.json").write_text("{not json")
    proc = _cli(dst, "stats", "--json")
    assert proc.returncode == 1
    assert "ERROR" in proc.stdout and "Traceback" not in proc.stdout + proc.stderr
    assert (dst / "index.json").read_text() == "{not json"


def test_stats_cli_text_sanitises_hostile_filename(tmp_path):
    dst = _tree(tmp_path)
    (dst / "recipes" / "evil\nFORGED.py").write_text("VERSION = 1\n")
    proc = _cli(dst, "stats")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "\nFORGED" not in proc.stdout
    out = json.loads(_cli(dst, "stats", "--json").stdout)
    evil = [r for r in out["recipes"] if "evil" in r["name"]][0]
    assert evil["valid_name"] is False


def test_stats_cli_rejects_unknown_args(tmp_path):
    dst = _tree(tmp_path)
    proc = _cli(dst, "stats", "--bogus")
    assert proc.returncode == 1 and "usage" in proc.stdout
