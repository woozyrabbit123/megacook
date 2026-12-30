"""Tests for the fixed megacook benchmark harness.

Positive control: the offline reference engine passes all 8 tasks with 0 tokens.
Negative controls: a failing assertion is recorded as a fail (task and CLI exit),
a demo missing its required hooks fails, and bad usage records are refused.
"""
from __future__ import annotations

import json
import socket

import pytest

from benchmarks import offline_engine, run_bench

REPO = run_bench.REPO_ROOT


def test_offline_dry_run_passes_all_fixed_tasks_with_zero_tokens():
    result = run_bench.run_benchmark()
    summary = result["summary"]
    assert summary["tasks"] == 8
    assert summary["passed"] == 8
    assert summary["failed"] == 0
    assert summary["pass_rate"] == 1.0
    assert summary["ok"] is True
    assert summary["free_tokens"] == 0
    assert summary["paid_tokens"] == 0
    assert summary["total_tokens"] == 0
    assert result["runner"] == "offline"
    assert len(result["suite_sha256"]) == 64

    kinds = {}
    for row in result["tasks"]:
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
        assert row["passed"] is True, row
        assert row["wall_ms"] >= 0
        assert row["checks"] and all(c["ok"] for c in row["checks"])
        assert row["usage"]["free_tokens"] == 0
        assert row["usage"]["paid_tokens"] == 0
        assert row["usage"]["source"] == "dry-run"
    assert kinds == {"demo": 3, "standard": 5}
    ids = {row["id"] for row in result["tasks"]}
    assert {"a01-habit-tracker", "a02-expense-splitter", "a03-markdown-notes"} <= ids


def test_offline_dry_run_uses_no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("benchmark attempted network access")

    monkeypatch.setattr(socket, "socket", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    result = run_bench.run_benchmark()
    assert result["summary"]["passed"] == 8
    assert result["summary"]["ok"] is True


def test_failing_assertion_is_recorded_as_fail_and_cli_exits_nonzero(tmp_path):
    def broken_runner(task, workdir):
        if task["id"] == "s01-slugify-titles":
            (run_bench.Path(workdir) / "output.json").write_text('["wrong"]\n', encoding="utf-8")
            return {"usage": {"free_tokens": 10, "paid_tokens": 0}}
        return offline_engine.solve(task, workdir)

    result = run_bench.run_benchmark(runner=broken_runner)
    summary = result["summary"]
    assert summary["passed"] == 7
    assert summary["failed"] == 1
    assert summary["pass_rate"] == pytest.approx(0.875)
    assert summary["ok"] is False
    failed = [r for r in result["tasks"] if not r["passed"]]
    assert [r["id"] for r in failed] == ["s01-slugify-titles"]
    assert failed[0]["checks"][0]["ok"] is False
    assert "wrong" in failed[0]["checks"][0]["detail"]
    assert failed[0]["usage"]["free_tokens"] == 10

    # CLI: a temp runner file that fails one task exits 1 at the default threshold
    runner_file = tmp_path / "broken_runner.py"
    runner_file.write_text(
        "from benchmarks import offline_engine\n"
        "\n"
        "def run(task, workdir):\n"
        "    if task['id'] == 's01-slugify-titles':\n"
        "        from pathlib import Path\n"
        "        (Path(workdir) / 'output.json').write_text('[1]\\n', encoding='utf-8')\n"
        "        return {'usage': {'free_tokens': 10, 'paid_tokens': 0}}\n"
        "    return offline_engine.solve(task, workdir)\n",
        encoding="utf-8",
    )
    out = tmp_path / "out.json"
    code = run_bench.main(
        ["--runner", f"{runner_file}:run", "--out", str(out), "--json"]
    )
    assert code == 1
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["summary"]["failed"] == 1
    assert written["summary"]["free_tokens"] == 10
    assert written["tasks"][3]["passed"] is False
    # Same failing run passes a lower threshold
    code2 = run_bench.main(
        ["--runner", f"{runner_file}:run", "--min-pass-rate", "0.5"]
    )
    assert code2 == 0


def test_demo_check_catches_missing_hooks():
    def hollow_demo(task, workdir):
        if task["id"] == "a02-expense-splitter":
            page = "<!doctype html><html><body>" + "placeholder " * 20 + "</body></html>"
            (run_bench.Path(workdir) / "index.html").write_text(page, encoding="utf-8")
            return {"usage": {"free_tokens": 0, "paid_tokens": 0}}
        return offline_engine.solve(task, workdir)

    result = run_bench.run_benchmark(runner=hollow_demo)
    failed = [r for r in result["tasks"] if not r["passed"]]
    assert [r["id"] for r in failed] == ["a02-expense-splitter"]
    failing = [c for c in failed[0]["checks"] if not c["ok"]]
    assert any("testids_present" in c["id"] for c in failing)
    assert "missing hooks" in failing[0]["detail"]
    assert result["summary"]["pass_rate"] == pytest.approx(7 / 8)


def test_usage_injection_splits_free_and_paid(tmp_path, capsys):
    usage_path = tmp_path / "usage.json"
    usage_path.write_text(
        json.dumps(
            {
                "a01-habit-tracker": {
                    "free_tokens": 1200,
                    "paid_tokens": 300,
                    "model": "test-model",
                    "provider": "openrouter",
                },
                "s05-log-filter": {"free_tokens": 50, "paid_tokens": 0},
            }
        ),
        encoding="utf-8",
    )
    result = run_bench.run_benchmark(usage_path=usage_path)
    assert result["summary"]["free_tokens"] == 1250
    assert result["summary"]["paid_tokens"] == 300
    assert result["summary"]["total_tokens"] == 1550
    by_id = {r["id"]: r for r in result["tasks"]}
    assert by_id["a01-habit-tracker"]["usage"]["paid_tokens"] == 300
    assert by_id["a01-habit-tracker"]["usage"]["source"] == "usage-file"
    assert by_id["a01-habit-tracker"]["usage"]["model"] == "test-model"
    assert by_id["s01-slugify-titles"]["usage"]["total_tokens"] == 0


def test_bad_usage_records_are_refused(tmp_path):
    cases = [
        {"s01-slugify-titles": {"free_tokens": -1, "paid_tokens": 0}},
        {"s01-slugify-titles": {"free_tokens": 5}},
        {"s01-slugify-titles": {"free_tokens": True, "paid_tokens": 0}},
        {"s01-slugify-titles": {"free_tokens": 5, "paid_tokens": 5, "total_tokens": 99}},
        {"no-such-task": {"free_tokens": 1, "paid_tokens": 0}},
    ]
    for index, payload in enumerate(cases):
        path = tmp_path / f"bad-{index}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(run_bench.BenchmarkError):
            run_bench.run_benchmark(usage_path=path)
    assert run_bench.main(["--usage", str(tmp_path / "missing.json")]) == 2
