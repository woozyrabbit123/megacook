import json

from megacook.heartbeat import encode_message, main, peers_report, render_peers_report

SECRET = "peer-secret"
NOW = 1_000_000.0


def _write(directory, node_id, ts, seq=1, secret=SECRET):
    directory.mkdir(parents=True, exist_ok=True)
    msg = encode_message(node_id, ts, seq, {"router": "ok"}, secret)
    (directory / f"{node_id}.json").write_text(json.dumps(msg))


def test_peers_report_classifies_ok_stale_down_and_missing(tmp_path):
    _write(tmp_path, "alpha", NOW - 10)
    _write(tmp_path, "beta", NOW - 15 * 3)       # degraded boundary
    _write(tmp_path, "gamma", NOW - 15 * 6)      # down boundary
    report = peers_report(tmp_path, now=NOW, interval=15, miss_threshold=3,
                          down_threshold=6, secret=SECRET, expected=["delta"])
    by_id = {p["peer_id"]: p for p in report["peers"]}
    assert [p["peer_id"] for p in report["peers"]] == ["alpha", "beta", "delta", "gamma"]
    assert by_id["alpha"]["status"] == "ok" and by_id["alpha"]["age_seconds"] == 10
    assert by_id["alpha"]["trusted"] is True and by_id["alpha"]["last_seen"] == NOW - 10
    assert by_id["beta"]["status"] == "stale"
    assert by_id["gamma"]["status"] == "down"
    assert by_id["delta"]["status"] == "unknown"
    assert by_id["delta"]["age_seconds"] is None and by_id["delta"]["last_seen"] is None
    assert report["summary"] == {"total": 4, "ok": 1, "stale": 1, "down": 1,
                                 "unknown": 1, "corrupt": 0}
    assert report["generated_at"] == NOW


def test_corrupt_and_forged_records_flagged_not_trusted(tmp_path):
    _write(tmp_path, "forged", NOW - 1, secret="wrong-secret")
    (tmp_path / "broken.json").write_text("{not json")
    _write(tmp_path, "mismatch", NOW - 1)
    data = json.loads((tmp_path / "mismatch.json").read_text())
    data["node_id"] = "someone-else"  # also breaks MAC; either way untrusted
    (tmp_path / "mismatch.json").write_text(json.dumps(data))
    (tmp_path / "linked.json").symlink_to(tmp_path / "forged.json")
    _write(tmp_path, "future", NOW + 3600)
    import os
    os.mkfifo(tmp_path / "pipe.json")  # must not hang the report
    report = peers_report(tmp_path, now=NOW, interval=15, secret=SECRET, max_skew=60)
    by_id = {p["peer_id"]: p for p in report["peers"]}
    for peer in ("forged", "broken", "mismatch", "linked", "future", "pipe"):
        assert by_id[peer]["status"] == "corrupt", peer
        assert by_id[peer]["trusted"] is False
        assert by_id[peer]["last_seen"] is None and by_id[peer]["age_seconds"] is None
        assert by_id[peer]["error"]
    assert report["summary"]["corrupt"] == 6 and report["summary"]["ok"] == 0


def test_without_secret_records_are_not_trusted(tmp_path):
    _write(tmp_path, "alpha", NOW - 1)
    report = peers_report(tmp_path, now=NOW, interval=15)
    (peer,) = report["peers"]
    assert peer["status"] == "corrupt" and peer["trusted"] is False


def test_missing_shared_dir_reports_expected_as_unknown(tmp_path):
    report = peers_report(tmp_path / "nope", now=NOW, secret=SECRET, expected=["alpha"])
    assert report["peers"][0]["status"] == "unknown"
    assert report["summary"]["total"] == 1


def test_text_render_and_module_cli_json_and_text(tmp_path, capsys, monkeypatch):
    _write(tmp_path, "alpha", NOW - 10)
    _write(tmp_path, "gamma", NOW - 15 * 6)
    (tmp_path / "broken.json").write_text("nope")
    report = peers_report(tmp_path, now=NOW, interval=15, secret=SECRET)
    text = render_peers_report(report)
    assert "alpha" in text and "ok" in text and "gamma" in text and "down" in text
    assert "broken" in text and "corrupt" in text

    monkeypatch.setenv("HB_SECRET", SECRET)
    rc = main(["peers", "--shared-dir", str(tmp_path), "--secret-env", "HB_SECRET",
               "--interval", "15", "--now", str(NOW), "--json"])
    assert rc == 1  # down/corrupt present: not all-ok
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["ok"] == 1 and payload["summary"]["corrupt"] == 1

    rc = main(["peers", "--shared-dir", str(tmp_path), "--secret-env", "HB_SECRET",
               "--interval", "15", "--now", str(NOW), "--peer", "delta"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "delta" in out and "unknown" in out


def test_cli_all_ok_exit_zero_and_missing_secret_fails_closed(tmp_path, capsys, monkeypatch):
    _write(tmp_path, "alpha", NOW - 5)
    monkeypatch.setenv("HB_SECRET", SECRET)
    assert main(["peers", "--shared-dir", str(tmp_path), "--secret-env", "HB_SECRET",
                 "--now", str(NOW)]) == 0
    assert "alpha" in capsys.readouterr().out
    monkeypatch.delenv("HB_SECRET")
    assert main(["peers", "--shared-dir", str(tmp_path), "--secret-env", "HB_SECRET",
                 "--now", str(NOW), "--json"]) == 2
    assert "HB_SECRET" in capsys.readouterr().err
