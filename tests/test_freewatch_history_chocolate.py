"""freewatch history/trend: every run is recorded; --history reports offline.

Before this, run() overwrote state.json/last-report.* each time, so there was
no way to see whether a free catalogue is shrinking, which ids vanished, or
which ids flap in and out -- exactly the churn that threatens the £0 wall.
"""
import json
import os
import stat

import pytest

from megacook import freewatch
from megacook.opencode_workers import DEFAULT_MODEL_PRIORITY
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OR = "recursive/flint-v1.1:free"


def payloads(or_ids=(), nv_ids=(), gem_ids=(), zen_ids=()):
    return {
        "openrouter": {"data": [
            {"id": i, "pricing": {"prompt": "0", "completion": "0"}} for i in or_ids]},
        "nvidia": {"data": [{"id": i, "object": "model"} for i in nv_ids]},
        "gemini": {"models": [
            {"name": "models/" + i, "supportedGenerationMethods": ["generateContent"]}
            for i in gem_ids]},
        "zen": {"data": [
            {"id": i, "type": "chat",
             "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}}
            for i in zen_ids]},
    }


def fake_fetch(data):
    def fetch(name, env=None, timeout=25.0):
        value = data[name]
        if isinstance(value, Exception):
            raise value
        return value
    return fetch


def run_with(tmp_path, or_ids):
    data = payloads(or_ids=or_ids, nv_ids=["a/b"],
                    gem_ids=["gemini-3.5-flash-lite"],
                    zen_ids=list(DEFAULT_MODEL_PRIORITY))
    return freewatch.run(tmp_path, fetch=fake_fetch(data), repo_root=REPO, env={})


def test_each_run_appends_one_history_record_and_trend_shows_churn(tmp_path):
    run_with(tmp_path, [OR, "gone/model:free", "flap/model:free"])
    run_with(tmp_path, [OR, "new/model:free"])                      # gone+flap vanish
    run_with(tmp_path, [OR, "new/model:free", "flap/model:free"])   # flap returns

    hist = tmp_path / "history.jsonl"
    lines = hist.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert all(json.loads(line)["schema"] == freewatch.HISTORY_SCHEMA for line in lines)
    assert stat.S_IMODE(hist.stat().st_mode) == 0o600

    report = freewatch.history_report(tmp_path)
    assert report["runs"] == 3 and report["corrupt_lines"] == 0
    row = report["sources"]["openrouter"]
    assert row["runs_ok"] == 3 and row["runs_failed"] == 0
    assert (row["catalogue_first"], row["catalogue_last"], row["catalogue_delta"]) == (3, 3, 0)
    assert row["catalogue_min"] == 2 and row["catalogue_max"] == 3
    assert row["direction"] == "stable"
    assert row["appeared"] == ["new/model:free"]  # flap was in the first snapshot
    assert row["disappeared"] == ["gone/model:free"]
    assert row["flapping"] == ["flap/model:free"]

    text = freewatch.render_history(report)
    assert "openrouter" in text and "flapping" in text
    assert "gone/model:free" in text and "flap/model:free" in text


def test_trend_direction_and_failed_runs_are_not_zero_catalogues(tmp_path):
    run_with(tmp_path, [OR])
    bad = payloads(or_ids=[OR], nv_ids=["a/b"], gem_ids=["gemini-3.5-flash-lite"],
                   zen_ids=list(DEFAULT_MODEL_PRIORITY))
    bad["openrouter"] = freewatch.WatchError("openrouter: catalogue fetch failed (URLError)")
    freewatch.run(tmp_path, fetch=fake_fetch(bad), repo_root=REPO, env={})
    run_with(tmp_path, [OR, "new/model:free", "more/model:free"])

    row = freewatch.history_report(tmp_path)["sources"]["openrouter"]
    assert row["runs_ok"] == 2 and row["runs_failed"] == 1
    # the failed run must not read as catalogue=0 / everything disappeared
    assert (row["catalogue_first"], row["catalogue_last"], row["catalogue_delta"]) == (1, 3, 2)
    assert row["catalogue_min"] == 1 and row["direction"] == "growing"
    assert row["disappeared"] == [] and row["flapping"] == []


def test_history_limit_windows_to_the_most_recent_runs(tmp_path):
    run_with(tmp_path, [OR, "gone/model:free"])
    run_with(tmp_path, [OR])
    run_with(tmp_path, [OR])
    report = freewatch.history_report(tmp_path, limit=2)
    assert report["runs"] == 2
    row = report["sources"]["openrouter"]
    assert row["disappeared"] == [] and row["catalogue_delta"] == 0
    with pytest.raises(freewatch.WatchError):
        freewatch.history_report(tmp_path, limit=0)
    with pytest.raises(freewatch.WatchError):
        freewatch.history_report(tmp_path, limit=True)


def test_empty_and_corrupt_history_never_crash_or_inject(tmp_path):
    report = freewatch.history_report(tmp_path)
    assert report["runs"] == 0
    assert "no history" in freewatch.render_history(report)

    run_with(tmp_path, [OR])
    with (tmp_path / "history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("{truncated\n")                                   # crash mid-append
        fh.write(json.dumps({"schema": "other/9", "sources": {}}) + "\n")
        fh.write(json.dumps({                                      # crafted record
            "schema": freewatch.HISTORY_SCHEMA,
            "run": "2027-01-01T00:00:00Z\nINJECTED",
            "sources": {"openrouter": {"ok": True,
                                       "ids": ["evil\nid", OR, OR, 42]},
                        "bogus-source": {"ok": True, "ids": ["x/y"]}},
        }) + "\n")
    report = freewatch.history_report(tmp_path)
    assert report["runs"] == 2 and report["corrupt_lines"] == 2
    assert set(report["sources"]) == set(freewatch.SOURCES)
    text = freewatch.render_history(report)
    assert "INJECTED" not in text and "evil" not in text
    assert report["sources"]["openrouter"]["catalogue_last"] == 1  # deduped, junk dropped


def test_cli_history_is_offline_and_refuses_propose_mix(tmp_path, monkeypatch, capsys):
    run_with(tmp_path, [OR])
    run_with(tmp_path, [OR, "new/model:free"])

    def boom(*a, **k):
        raise AssertionError("--history must not fetch")
    monkeypatch.setattr(freewatch, "fetch_source", boom)
    before = (tmp_path / "state.json").read_bytes()

    assert freewatch.main(["--state-dir", str(tmp_path), "--history"]) == 0
    out = capsys.readouterr().out
    assert "openrouter" in out and "growing" in out
    assert (tmp_path / "state.json").read_bytes() == before  # read-only

    assert freewatch.main(
        ["--state-dir", str(tmp_path), "--history", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["runs"] == 2
    assert data["sources"]["openrouter"]["catalogue_delta"] == 1

    with pytest.raises(SystemExit):  # --history + --propose is a usage error
        freewatch.main(["--state-dir", str(tmp_path), "--history", "--propose"])
    assert freewatch.main(
        ["--state-dir", str(tmp_path), "--history", "--history-limit", "0"]) == 1


def test_planted_history_symlink_is_refused_not_followed(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n", encoding="utf-8")
    (tmp_path / "history.jsonl").symlink_to(victim)
    with pytest.raises(OSError):
        run_with(tmp_path, [OR])
    assert victim.read_text(encoding="utf-8") == "keep me\n"


def test_history_append_failure_is_loud_not_silent(tmp_path, monkeypatch):
    real_open = os.open

    def failing_open(path, flags, mode=0o777, **kw):
        if str(path).endswith("history.jsonl"):
            raise OSError("disk full")
        return real_open(path, flags, mode, **kw)
    monkeypatch.setattr(freewatch.os, "open", failing_open)
    with pytest.raises(OSError):
        run_with(tmp_path, [OR])


def test_history_fifo_and_huge_line_do_not_hang_or_balloon(tmp_path):
    os.mkfifo(tmp_path / freewatch.HISTORY_FILE)
    with pytest.raises(freewatch.WatchError):
        freewatch.history_report(tmp_path)
    (tmp_path / freewatch.HISTORY_FILE).unlink()
    good = {"schema": freewatch.HISTORY_SCHEMA,
            "run": "2027-01-01T00:00:00Z",
            "sources": {"openrouter": {"ok": True, "ids": [OR]}}}
    with open(tmp_path / freewatch.HISTORY_FILE, "wb") as fh:
        fh.write(b"x" * (freewatch.MAX_HISTORY_LINE_BYTES + 10) + b"\n")
        fh.write((json.dumps(good) + "\n").encode())
    report = freewatch.history_report(tmp_path)
    assert report["runs"] == 1 and report["corrupt_lines"] == 1
    assert report["history_truncated"] is False


def test_history_oversized_id_list_is_corrupt_not_a_trend(tmp_path):
    record = {"schema": freewatch.HISTORY_SCHEMA,
              "run": "2027-01-01T00:00:00Z",
              "sources": {"openrouter": {"ok": True, "ids": [
                  f"a/m{i}:free" for i in range(
                      freewatch.MAX_HISTORY_IDS + 1)]}}}
    (tmp_path / freewatch.HISTORY_FILE).write_text(json.dumps(record) + "\n")
    report = freewatch.history_report(tmp_path)
    assert report["runs"] == 0 and report["corrupt_lines"] == 1
