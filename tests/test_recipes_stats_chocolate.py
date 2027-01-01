import importlib.util, json
from pathlib import Path
spec = importlib.util.spec_from_file_location(
    "rec", Path(__file__).resolve().parent.parent / "recipes" / "rec.py")
rec = importlib.util.module_from_spec(spec); spec.loader.exec_module(rec)

def _recipes(tmp_path):
    d = tmp_path / "recipes"; d.mkdir()
    (d / "alpha.py").write_text(
        "import os\nos._exit(99)  # must never execute during stats\n"
        "VERSION = 3\nDESCRIPTION = 'Alpha thing'\n")
    (d / "beta.py").write_text("VERSION = 1\nDESCRIPTION = 'Beta'\n")
    return d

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

def test_stats_cli_json():
    import subprocess, sys
    root = Path(__file__).resolve().parent.parent
    proc = subprocess.run([sys.executable, str(root / "recipes" / "rec.py"), "stats", "--json"],
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["recipe_count"] >= 1

def test_stats_version_fallback_and_corrupt_counts(tmp_path):
    d = tmp_path / "recipes"; d.mkdir()
    (d / "alpha.py").write_text("DESCRIPTION = 'A'\n")  # no VERSION on disk
    index = {"alpha": {"runs": 2, "ok": 5, "version": 7},
             "neg": {"runs": -2, "ok": -1}}
    out = rec.stats(index=index, recipes_dir=d)
    alpha = [r for r in out["recipes"] if r["name"] == "alpha"][0]
    assert alpha["version"] == 7 and alpha["ok"] == 2
    assert alpha["success_rate"] == 1.0 and out["overall_success_rate"] == 1.0
    neg = [r for r in out["recipes"] if r["name"] == "neg"][0]
    assert neg["runs"] == 0 and neg["never_run"] is True
