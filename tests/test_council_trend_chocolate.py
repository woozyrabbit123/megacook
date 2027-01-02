import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from council.rollup import build_trend, main

def row(day, winner, solo=0.5, council=1.0, **kw):
    return {"task_id": kw.pop("task_id", "t1"), "ts": f"{day}T01:00:00Z",
            "winner": winner, "score": {"solo": solo, "council": council},
            "calls_used": {"total": 5}, **kw}

def test_trend_groups_by_day_over_all_rounds():
    rows = [row("2026-12-30", "council"), row("2026-12-30", "solo"),
            row("2026-12-31", "council"), row("2026-12-31", "tie", solo=1.0)]
    out = build_trend(rows)
    assert [d["day"] for d in out["days"]] == ["2026-12-30", "2026-12-31"]
    assert out["days"][0]["council_win_rate_decisive"] == 0.5
    assert out["days"][1]["mean_score_solo"] == 0.75 and out["rounds_scored"] == 4
    assert out["usd"] == 0.0

def test_trend_voided_and_malformed_counted_not_scored():
    rows = [row("2026-12-30", "council", served_by_mismatches={"arbiter": "x"}),
            {"winner": "council"}, "junk", row("2026-12-30", "nobody")]
    out = build_trend(rows)
    assert out["rounds_voided"] == 1 and out["rows_malformed"] == 3
    assert out["days"] == []

def test_trend_cli_writes_nothing(tmp_path, capsys):
    board = tmp_path / "scoreboard.jsonl"
    board.write_text(json.dumps(row("2026-12-30", "council")) + "\n")
    before = sorted(p.name for p in tmp_path.iterdir())
    assert main(["--in", str(board), "--trend",
                 "--json-out", str(tmp_path / "r.json"),
                 "--md-out", str(tmp_path / "r.md")]) == 0
    assert json.loads(capsys.readouterr().out)["rounds_scored"] == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == before

def test_trend_bad_day_bool_score_and_negative_calls():
    rows = [{"ts": "not-a-date!!", "winner": "council",
             "score": {"solo": 0.0, "council": 1.0}, "calls_used": {"total": -5}},
            row("2026-13-45", "solo"),
            {"ts": "2026-12-30T00:00:00Z", "winner": "council",
             "score": {"solo": True, "council": 1.0}}]
    out = build_trend(rows)
    assert [d["day"] for d in out["days"]] == ["unknown"]
    assert out["days"][0]["rounds"] == 2 and out["days"][0]["calls"] == 5
    assert out["rows_malformed"] == 1 and out["rounds_scored"] == 2
