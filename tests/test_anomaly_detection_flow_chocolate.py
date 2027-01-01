"""Offline anomaly detection over store usage/latency/error series."""
import json
import math
import sqlite3
import subprocess
import sys

import pytest

from megacook.anomaly_detection_flow import analyze_store, main, robust_zscores

BASE = 3600 * 10000  # bucket-aligned


def make_db(path, paid=False):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT,"
               " model TEXT NOT NULL, ts REAL NOT NULL, success INTEGER NOT NULL,"
               " latency REAL NOT NULL, error TEXT)")
    extra = ", cost_usd REAL" if paid else ""
    db.execute("CREATE TABLE usage (id INTEGER PRIMARY KEY AUTOINCREMENT,"
               " model TEXT NOT NULL, ts REAL NOT NULL, success INTEGER NOT NULL,"
               " prompt_tokens INTEGER, completion_tokens INTEGER,"
               f" total_tokens INTEGER, reasoning_tokens INTEGER, cached_tokens INTEGER{extra})")
    db.commit()
    return db


def add_bucket(db, model, bucket, latency=1.0, errors=0, n=4, tokens=100, paid_cost=None):
    for i in range(n):
        ok = 0 if i < errors else 1
        db.execute("INSERT INTO events(model,ts,success,latency,error) VALUES(?,?,?,?,?)",
                   (model, BASE + bucket * 3600 + i * 10, ok, latency,
                    None if ok else "boom"))
    cols = "model,ts,success,total_tokens" + (",cost_usd" if paid_cost is not None else "")
    vals = (model, BASE + bucket * 3600 + 5, 1, tokens) + \
        ((paid_cost,) if paid_cost is not None else ())
    db.execute(f"INSERT INTO usage({cols}) VALUES({','.join('?' * len(vals))})", vals)


def seed(db, models, buckets=12, **kw):
    for m in models:
        for b in range(buckets):
            add_bucket(db, m, b, latency=1.0 + (b % 3) * 0.1,
                       tokens=100 + (b % 3) * 10, **kw)
    db.commit()


def test_latency_spike_model_scope(tmp_path):
    p = tmp_path / "s.db"; db = make_db(p)
    seed(db, ["provA/m1", "provA/m2", "provB/m3"])
    add_bucket(db, "provA/m1", 12, latency=60.0)
    for m in ("provA/m2", "provB/m3"):
        add_bucket(db, m, 12, latency=1.0)
    db.commit(); db.close()
    r = analyze_store(str(p))
    hits = [a for a in r["anomalies"] if a["metric"] == "latency_seconds"
            and a["model"] == "provA/m1"]
    assert hits and hits[0]["likely_scope"] == "model"
    assert hits[0]["severity"] in ("high", "critical")
    assert hits[0]["direction"] == "up" and hits[0]["z_score"] > 3.5
    assert r["executes_nothing"] is True and r["spend_gbp"] == 0


def test_provider_wide_spike_scope(tmp_path):
    p = tmp_path / "s.db"; db = make_db(p)
    seed(db, ["provA/m1", "provA/m2", "provB/m3", "provB/m4"])
    for m in ("provA/m1", "provA/m2"):
        add_bucket(db, m, 12, latency=60.0)
    for m in ("provB/m3", "provB/m4"):
        add_bucket(db, m, 12, latency=1.0)
    db.commit(); db.close()
    r = analyze_store(str(p))
    hits = [a for a in r["anomalies"] if a["metric"] == "latency_seconds"]
    assert hits and all(a["likely_scope"] == "provider" for a in hits)


def test_rig_wide_error_spike_scope(tmp_path):
    p = tmp_path / "s.db"; db = make_db(p)
    seed(db, ["provA/m1", "provB/m2"])
    for m in ("provA/m1", "provB/m2"):
        add_bucket(db, m, 12, errors=4)
    db.commit(); db.close()
    r = analyze_store(str(p))
    hits = [a for a in r["anomalies"] if a["metric"] == "error_rate"]
    assert len(hits) == 2 and all(a["likely_scope"] == "rig" for a in hits)


def test_usage_spike(tmp_path):
    p = tmp_path / "s.db"; db = make_db(p)
    seed(db, ["provA/m1"])
    add_bucket(db, "provA/m1", 12, tokens=100000)
    db.commit(); db.close()
    r = analyze_store(str(p))
    assert any(a["metric"] == "total_tokens" for a in r["anomalies"])


def test_thin_series_inconclusive_no_anomalies(tmp_path):
    p = tmp_path / "s.db"; db = make_db(p)
    seed(db, ["provA/m1"], buckets=3)
    add_bucket(db, "provA/m1", 3, latency=999.0, tokens=999999, errors=4)
    db.commit(); db.close()
    r = analyze_store(str(p))
    assert r["anomalies"] == []
    assert r["inconclusive"] and all(i["reason"] == "thin_series"
                                     for i in r["inconclusive"])


def test_constant_series_no_false_positive_but_outlier_caught():
    assert robust_zscores([2.0] * 12) == [0.0] * 12
    zs = robust_zscores([2.0] * 11 + [50.0])
    assert zs[-1] > 3.5 and all(math.isfinite(z) for z in zs)
    assert max(abs(z) for z in zs[:-1]) < 3.5


def test_robust_zscores_rejects_nonfinite_and_bool():
    with pytest.raises(ValueError):
        robust_zscores([1.0, float("nan"), 2.0])
    with pytest.raises(ValueError):
        robust_zscores([1.0, float("inf")])
    with pytest.raises(ValueError):
        robust_zscores([1.0, True])


def test_poisoned_rows_skipped_not_crash(tmp_path):
    p = tmp_path / "s.db"; db = make_db(p)
    seed(db, ["provA/m1"])
    # SQLite stores Inf as REAL; NaN becomes NULL despite NOT NULL via binding.
    for lat in (float("inf"), -5.0, "fast", 1e308):
        db.execute("INSERT INTO events(model,ts,success,latency) VALUES(?,?,?,?)",
                   ("provA/m1", BASE + 20 * 3600, 1, lat))
    db.execute("INSERT INTO usage(model,ts,success,total_tokens) VALUES(?,?,?,?)",
               ("provA/m1", BASE + 20 * 3600, 1, -100))
    db.execute("INSERT INTO events(model,ts,success,latency) VALUES(?,?,?,?)",
               ("", BASE, 1, 1.0))
    db.commit(); db.close()
    r = analyze_store(str(p))
    assert r["invalid_rows"] >= 5
    assert all(math.isfinite(a["z_score"]) for a in r["anomalies"])
    json.dumps(r)  # fully JSON-serialisable, no NaN/Infinity


def test_paid_rows_flagged_critical(tmp_path):
    p = tmp_path / "s.db"; db = make_db(p, paid=True)
    seed(db, ["provA/m1"])
    add_bucket(db, "provA/m1", 12, paid_cost=0.42)
    db.commit(); db.close()
    r = analyze_store(str(p))
    paid = [a for a in r["anomalies"] if a["kind"] == "paid_row"]
    assert len(paid) == 1 and paid[0]["severity"] == "critical"
    assert r["paid_rows"] == 1
    assert r["anomalies"][0]["kind"] == "paid_row"  # sorted most severe first


def test_empty_and_missing_tables(tmp_path):
    p = tmp_path / "s.db"; sqlite3.connect(p).close()
    r = analyze_store(str(p))
    assert r["anomalies"] == [] and r["series_examined"] == 0
    with pytest.raises((FileNotFoundError, ValueError)):
        analyze_store(str(tmp_path / "nope.db"))


def test_invalid_params():
    for kw in ({"bucket_seconds": 0}, {"bucket_seconds": float("nan")},
               {"min_samples": 2}, {"threshold": 0}, {"threshold": float("inf")}):
        with pytest.raises(ValueError):
            analyze_store("whatever.db", **kw)


def test_cli_json_and_readonly(tmp_path, capsys):
    p = tmp_path / "s.db"; db = make_db(p)
    seed(db, ["provA/m1"])
    add_bucket(db, "provA/m1", 12, latency=60.0)
    db.commit(); db.close()
    before = p.read_bytes()
    assert main(["--db", str(p), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["anomalies"] and out["executes_nothing"] is True
    assert p.read_bytes() == before  # read-only: store untouched
    assert main(["--db", str(tmp_path / "missing.db"), "--json"]) == 2
    err = json.loads(capsys.readouterr().out)
    assert "error" in err


def test_module_cli_subprocess(tmp_path):
    p = tmp_path / "s.db"; db = make_db(p)
    seed(db, ["provA/m1"]); db.commit(); db.close()
    proc = subprocess.run([sys.executable, "-m", "megacook.anomaly_detection_flow",
                           "--db", str(p), "--json"],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["anomalies"] == []
