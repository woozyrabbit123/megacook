import hashlib, json, os
from megacook.cache import ResponseCache, main, prune_report

def _name(key):
    return hashlib.sha256(key.encode()).hexdigest() + ".json"

def _write(directory, expires, key="k"):
    # Real records live at sha256(key).json; anything else is discarded by
    # ResponseCache._load and must count corrupt, never live.
    path = directory / _name(key)
    path.write_text(json.dumps({"key": key, "expires": expires,
                                "value": {"body": {"choices": [{"message": {"content": "secret-body"}}]}}}))
    return path

def test_prune_report_counts_without_deleting(tmp_path):
    _write(tmp_path, 2000, "live"); _write(tmp_path, 500, "old")
    (tmp_path / "bad.json").write_text("{nope")
    (tmp_path / "note.txt").write_text("x")
    out = prune_report(tmp_path, now=1000)
    assert (out["live"], out["expired"], out["corrupt"], out["other"]) == (1, 1, 1, 1)
    assert out["bytes_reclaimable"] > 0 and out["next_expiry"] == 2000
    assert len(list(tmp_path.iterdir())) == 4 and "secret-body" not in json.dumps(out)

def test_prune_report_missing_and_symlink_create_nothing(tmp_path):
    missing = tmp_path / "sub" / "cache"
    assert prune_report(missing)["exists"] is False and not (tmp_path / "sub").exists()
    real = tmp_path / "real"; real.mkdir(); _write(real, 1)
    link = tmp_path / "link"; link.symlink_to(real, target_is_directory=True)
    assert prune_report(link, now=10)["exists"] is False
    # A symlinked entry inside a real dir is 'other', never followed/read.
    os.symlink(real / _name("k"), real / "b.json")
    out = prune_report(real, now=10)
    assert out["expired"] == 1 and out["other"] == 1

def test_prune_report_matches_real_cache_dir(tmp_path):
    cache = ResponseCache(ttl_seconds=60, directory=tmp_path, clock=lambda: 1000.0)
    cache.put("k1", {"body": {"choices": [{"message": {"content": "hi"}}]}})
    assert prune_report(tmp_path, now=1030)["live"] == 1
    assert prune_report(tmp_path, now=2000)["expired"] == 1

def test_cli(tmp_path, capsys):
    _write(tmp_path, 1)
    assert main(["prune-report", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["files"] == 1

def test_prune_report_rejects_nonfinite_now(tmp_path):
    import pytest
    _write(tmp_path, 500)
    for bad in (float("nan"), float("inf"), True, "1000"):
        with pytest.raises(ValueError):
            prune_report(tmp_path, now=bad)
    # Even for a missing directory: a broken clock must not look like
    # "nothing to reclaim".
    with pytest.raises(ValueError):
        prune_report(tmp_path / "missing", now=float("nan"))
    with pytest.raises(ValueError):
        prune_report(tmp_path, limit="10")

def test_prune_report_corrupt_matches_cache_load(tmp_path):
    # Every record ResponseCache._load would discard is corrupt/reclaimable,
    # never live: string expiry, duplicate keys, hardlink, missing value,
    # and a filename not bound to the record key.
    body = {"body": {"choices": [{"message": {"content": "x"}}]}}
    (tmp_path / _name("s")).write_text(json.dumps(
        {"key": "s", "expires": "9999", "value": body}))
    (tmp_path / _name("d")).write_text(
        '{"key": "d", "expires": 9999, "expires": 9999, "value": '
        + json.dumps(body) + "}")
    hard = _write(tmp_path, 9999, "h")
    os.link(hard, tmp_path / _name("h2"))
    (tmp_path / _name("v")).write_text(json.dumps({"key": "v", "expires": 9999}))
    (tmp_path / "wrong.json").write_text(json.dumps(
        {"key": "w", "expires": 9999, "value": body}))
    os.mkfifo(tmp_path / "fifo.json")
    out = prune_report(tmp_path, now=100)
    assert out["live"] == 0 and out["expired"] == 0
    assert out["corrupt"] == 6 and out["other"] == 1
    assert out["bytes_reclaimable"] == out["bytes_total"] > 0
