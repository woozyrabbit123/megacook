import json, os
from megacook.cache import ResponseCache, main, prune_report

def _write(path, expires, key="k"):
    path.write_text(json.dumps({"key": key, "expires": expires,
                                "value": {"body": {"choices": [{"message": {"content": "secret-body"}}]}}}))

def test_prune_report_counts_without_deleting(tmp_path):
    _write(tmp_path / "live.json", 2000); _write(tmp_path / "old.json", 500)
    (tmp_path / "bad.json").write_text("{nope")
    (tmp_path / "note.txt").write_text("x")
    out = prune_report(tmp_path, now=1000)
    assert (out["live"], out["expired"], out["corrupt"], out["other"]) == (1, 1, 1, 1)
    assert out["bytes_reclaimable"] > 0 and out["next_expiry"] == 2000
    assert len(list(tmp_path.iterdir())) == 4 and "secret-body" not in json.dumps(out)

def test_prune_report_missing_and_symlink_create_nothing(tmp_path):
    missing = tmp_path / "sub" / "cache"
    assert prune_report(missing)["exists"] is False and not (tmp_path / "sub").exists()
    real = tmp_path / "real"; real.mkdir(); _write(real / "a.json", 1)
    link = tmp_path / "link"; link.symlink_to(real, target_is_directory=True)
    assert prune_report(link, now=10)["exists"] is False
    # A symlinked entry inside a real dir is 'other', never followed/read.
    os.symlink(real / "a.json", real / "b.json")
    out = prune_report(real, now=10)
    assert out["expired"] == 1 and out["other"] == 1

def test_prune_report_matches_real_cache_dir(tmp_path):
    cache = ResponseCache(ttl_seconds=60, directory=tmp_path, clock=lambda: 1000.0)
    cache.put("k1", {"body": {"choices": [{"message": {"content": "hi"}}]}})
    assert prune_report(tmp_path, now=1030)["live"] == 1
    assert prune_report(tmp_path, now=2000)["expired"] == 1

def test_cli(tmp_path, capsys):
    _write(tmp_path / "a.json", 1)
    assert main(["prune-report", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["files"] == 1

def test_prune_report_rejects_nonfinite_now(tmp_path):
    import pytest
    _write(tmp_path / "old.json", 500)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            prune_report(tmp_path, now=bad)
