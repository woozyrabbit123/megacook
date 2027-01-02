"""Quality report export: shareable per-model/category scores (read-only)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from megacook.quality import (
    QualityError, QualityStore, build_quality_report, main,
    render_quality_report_markdown,
)

NOW = 1_800_000_000.0
DAY = 86400.0
A = "openrouter/example/alpha:free"
B = "openrouter/example/beta:free"


@pytest.fixture
def qstore(tmp_path):
    return QualityStore(tmp_path / "quality.json", clock=lambda: NOW)


def seed(store):
    for score in (1.0, 1.0, 1.0, 0.0):
        store.record(A, "code", score, source="eval", ts=NOW - DAY)
    store.record(A, "reasoning", 1.0, source="live", ts=NOW - 30 * DAY)
    for _ in range(3):
        store.record(B, "code", 0.0, source="eval", ts=NOW - DAY)
    store.record(B, "tool_calling", 0.0, source="eval", catastrophic=True,
                 ts=NOW - DAY)
    return store


def test_report_rows_scores_samples_decay_and_staleness(qstore):
    report = build_quality_report(seed(qstore), now=NOW)
    assert report["generated_at_ts"] == NOW
    assert report["half_life_seconds"] == 604800.0
    assert report["min_samples"] == 3
    assert report["totals"] == {
        "models": 2, "categories": 3, "buckets": 4, "samples": 9,
        "sufficient_buckets": 1, "stale_buckets": 1, "catastrophic": 1,
    }
    rows = {(r["model"], r["category"]): r for r in report["rows"]}
    alpha_code = rows[(A, "code")]
    assert alpha_code["samples"] == 4
    assert alpha_code["raw_mean"] == 0.75
    assert alpha_code["sources"] == {"eval": 4}
    assert alpha_code["sufficient"] is True
    assert alpha_code["stale"] is False
    assert alpha_code["age_seconds"] == DAY
    assert alpha_code["last_at"] == NOW - DAY
    assert alpha_code["last_at_iso"].endswith("Z")
    # Decayed toward the 0.5 prior: below raw mean, above prior.
    assert 0.5 < alpha_code["quality"] < 0.75
    assert alpha_code["effective_samples"] < 4
    stale = rows[(A, "reasoning")]
    assert stale["stale"] is True
    assert stale["sufficient"] is False
    assert stale["sources"] == {"live": 1}
    assert rows[(B, "tool_calling")]["catastrophic"] == 1
    # Rows sorted by category, then quality descending.
    code_rows = [r for r in report["rows"] if r["category"] == "code"]
    assert [r["model"] for r in code_rows] == [A, B]
    cats = {c["category"]: c for c in report["categories"]}
    assert cats["code"]["models"] == 2
    assert cats["code"]["samples"] == 7
    assert cats["code"]["best_model"] == A
    models = {m["model"]: m for m in report["models"]}
    assert models[A]["samples"] == 5
    assert [r["category"] for r in models[A]["categories"]] == [
        "code", "reasoning"]


def test_report_category_filter_alias_and_invalid(qstore):
    seed(qstore)
    report = build_quality_report(qstore, category="coding", now=NOW)
    assert report["category_filter"] == "code"
    assert {r["category"] for r in report["rows"]} == {"code"}
    assert report["totals"]["buckets"] == 2
    with pytest.raises(QualityError):
        build_quality_report(qstore, category="!!bad!!", now=NOW)


def test_report_empty_store_and_markdown(qstore):
    report = build_quality_report(qstore, now=NOW)
    assert report["rows"] == [] and report["totals"]["samples"] == 0
    md = render_quality_report_markdown(report)
    assert "# megacook quality report" in md
    assert "No quality samples recorded yet" in md


def test_markdown_table_escapes_model_names(qstore):
    qstore.record("prov/we|rd`model\nx", "code", 1.0, ts=NOW)
    seed(qstore)
    md = render_quality_report_markdown(
        build_quality_report(qstore, now=NOW))
    assert "## code" in md
    assert "| Model | Quality |" in md
    assert A in md and "stale" in md and "catastrophic" in md
    assert "we\\|rd" in md
    assert "\nx |" not in md  # newline in a model name cannot break rows
    json.dumps(build_quality_report(qstore, now=NOW))  # JSON-serialisable


def test_report_skips_malformed_planted_buckets(tmp_path):
    path = tmp_path / "quality.json"
    path.write_text(json.dumps({"version": 1, "completed": {}, "scores": {
        A: {"code": [{"ts": NOW, "score": 1.0, "source": "eval"},
                     {"ts": "junk", "score": 9}, "junk", 42],
            "Bad Cat!": [{"ts": NOW, "score": 1.0}],
            "reasoning": "not-a-list"},
        "broken/model": "not-a-dict",
    }}), encoding="utf-8")
    report = build_quality_report(QualityStore(path), now=NOW)
    assert [(r["model"], r["category"]) for r in report["rows"]] == [
        (A, "code")]
    assert report["rows"][0]["raw_mean"] == 1.0
    assert report["rows"][0]["sources"] == {"eval": 1}


def test_report_is_read_only(qstore, tmp_path):
    seed(qstore)
    before = (tmp_path / "quality.json").read_bytes()
    (tmp_path / "quality.json.lock").unlink(missing_ok=True)
    build_quality_report(qstore, now=NOW)
    assert main(["report", "--store", str(tmp_path / "quality.json"),
                 "--json"]) == 0
    assert (tmp_path / "quality.json").read_bytes() == before
    assert not (tmp_path / "quality.json.lock").exists()


def test_cli_json_markdown_category_and_errors(qstore, tmp_path, capsys):
    seed(qstore)
    store = str(tmp_path / "quality.json")
    assert main(["report", "--store", store, "--json",
                 "--category", "code"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["category_filter"] == "code"
    assert len(payload["rows"]) == 2
    assert main(["report", "--store", store]) == 0
    assert "# megacook quality report" in capsys.readouterr().out
    assert main(["report", "--store", store, "--category", "!!"]) == 2
    assert "invalid category" in capsys.readouterr().err
    assert main([]) == 2
    with pytest.raises(SystemExit) as exc:
        main(["bogus"])
    assert exc.value.code == 2


def test_cli_missing_store_is_empty_report_not_error(tmp_path, capsys):
    assert main(["report", "--store", str(tmp_path / "nope.json"),
                 "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["rows"] == []


def test_module_invocation(qstore, tmp_path):
    seed(qstore)
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.quality", "report", "--json",
         "--store", str(tmp_path / "quality.json")],
        capture_output=True, text=True, timeout=60,
        cwd=Path(__file__).resolve().parent.parent)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["totals"]["samples"] == 9


def test_report_honours_ranking_config(qstore):
    seed(qstore)
    cfg = {"ranking": {"quality_half_life_seconds": DAY,
                       "quality_min_samples": 10}}
    report = build_quality_report(qstore, now=NOW, cfg=cfg)
    assert report["half_life_seconds"] == DAY
    assert report["min_samples"] == 10
    assert report["totals"]["sufficient_buckets"] == 0
    # Explicit arguments beat config; junk config falls back to defaults.
    report = build_quality_report(qstore, now=NOW, cfg={"ranking": "junk"},
                                  half_life_seconds=2 * DAY, min_samples=1)
    assert report["half_life_seconds"] == 2 * DAY
    assert report["min_samples"] == 1
