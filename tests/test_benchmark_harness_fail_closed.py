"""Benchmark harness must fail closed on hostile suite/usage/artifacts.

A planted suite, usage file or runner artifact must not read outside the
repo/workdir, block on a FIFO, buffer unbounded input, smuggle duplicate
JSON keys / non-finite constants, or lower the pass bar below zero.
"""
from __future__ import annotations

import json
import math
import os

import pytest

from benchmarks import run_bench


def _suite(tmp_path, tasks, raw=None):
    p = tmp_path / "tasks.json"
    p.write_text(raw if raw is not None else json.dumps({"name": "t", "tasks": tasks}),
                 encoding="utf-8")
    return p


def _std(tid="s01-x", checks=None):
    return {"id": tid, "kind": "standard", "prompt": "p", "input": {},
            "checks": checks or [{"type": "file_exists", "path": "output.json"}]}


# --- task ids / suite shape -------------------------------------------------
@pytest.mark.parametrize("tid", ["../escape", "a/b", "/abs", "..", "", 123, None, True,
                                 "x" * 500, "a\\b", ".hidden/../x"])
def test_hostile_task_id_refused(tmp_path, tid):
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [_std(tid)]))


def test_duplicate_keys_and_nonfinite_in_suite_refused(tmp_path):
    raw = '{"tasks": [{"id":"a","id":"b","kind":"standard","prompt":"p","input":{},' \
          '"checks":[{"type":"file_exists","path":"o"}]}]}'
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [], raw=raw))
    raw2 = json.dumps({"tasks": [_std()]}).replace('"input": {}', '"input": NaN')
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [], raw=raw2))


def test_oversized_and_fifo_and_symlink_suite_refused(tmp_path):
    big = _suite(tmp_path, [], raw='{"tasks": [], "pad": "' + "x" * (5 * 1024 * 1024) + '"}')
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(big)
    fifo = tmp_path / "fifo.json"
    os.mkfifo(fifo)
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(fifo)
    real = _suite(tmp_path, [_std()])
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(link)


def test_demo_spec_ref_escaping_repo_refused(tmp_path):
    outside = tmp_path / "spec"
    (outside / "golden").mkdir(parents=True)
    (outside / "task.json").write_text('{"prompt":"p","golden":"golden"}', encoding="utf-8")
    (outside / "golden" / "index.html").write_text("<html><body>x</body></html>", encoding="utf-8")
    task = {"id": "d1", "kind": "demo", "spec_ref": str(outside),
            "checks": [{"type": "html_page"}]}
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [task]), repo_root=tmp_path / "repo")
    task2 = dict(task, spec_ref="../spec")
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [task2]), repo_root=tmp_path / "repo")


def test_demo_golden_escaping_spec_and_nondict_spec_refused(tmp_path):
    repo = tmp_path / "repo"
    spec = repo / "eval" / "d1"
    spec.mkdir(parents=True)
    (tmp_path / "secret.html").write_text("secret", encoding="utf-8")
    (spec / "task.json").write_text(
        json.dumps({"prompt": "p", "golden": "../../.."}), encoding="utf-8")
    task = {"id": "d1", "kind": "demo", "spec_ref": "eval/d1",
            "checks": [{"type": "html_page"}]}
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [task]), repo_root=repo)
    (spec / "task.json").write_text('["not", "a", "dict"]', encoding="utf-8")
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [task]), repo_root=repo)


# --- check paths -------------------------------------------------------------
@pytest.mark.parametrize("rel", ["../secret.txt", "/etc/passwd", "a/../../secret.txt"])
def test_check_path_escape_fails_not_reads(tmp_path, rel):
    (tmp_path / "secret.txt").write_text("TOPSECRET", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    task = {"id": "t", "checks": [{"type": "text_equals", "path": rel,
                                   "expected": "TOPSECRET", "_name": "x"}]}
    [res] = run_bench.run_checks(task, work)
    assert res["ok"] is False
    assert "TOPSECRET" not in res["detail"]


def test_check_symlink_and_fifo_and_huge_artifact_fail(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "secret.txt").write_text("TOPSECRET", encoding="utf-8")
    (work / "output.json").symlink_to(tmp_path / "secret.txt")
    task = {"id": "t", "checks": [{"type": "file_exists", "path": "output.json", "_name": "x"}]}
    [res] = run_bench.run_checks(task, work)
    assert res["ok"] is False
    (work / "output.json").unlink()
    os.mkfifo(work / "output.json")
    [res] = run_bench.run_checks(task, work)
    assert res["ok"] is False
    (work / "output.json").unlink()
    (work / "output.json").write_text("x" * (5 * 1024 * 1024), encoding="utf-8")
    task2 = {"id": "t", "checks": [{"type": "json_equals", "path": "output.json",
                                    "expected": 1, "_name": "x"}]}
    [res] = run_bench.run_checks(task2, work)
    assert res["ok"] is False and "too large" in res["detail"]


def test_no_external_resources_ignores_symlinked_and_huge(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "evil.html").write_text('<a href="https://evil.example">x</a>', encoding="utf-8")
    (work / "index.html").symlink_to(tmp_path / "evil.html")
    task = {"id": "t", "checks": [{"type": "no_external_resources", "_name": "x"}]}
    [res] = run_bench.run_checks(task, work)
    assert res["ok"] is False  # symlinked artifact is not trusted/passed


# --- usage / threshold --------------------------------------------------------
@pytest.mark.parametrize("rec", [
    {"free_tokens": 10 ** 30, "paid_tokens": 0},
    {"free_tokens": 1, "paid_tokens": 0, "model": "m" * 10000},
])
def test_absurd_usage_refused(rec):
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.normalize_usage(rec, "test")


def test_usage_file_duplicate_keys_refused(tmp_path):
    p = tmp_path / "usage.json"
    p.write_text('{"s01-x": {"free_tokens": 999, "free_tokens": 0, "paid_tokens": 0}}',
                 encoding="utf-8")
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_usage_file(p, {"s01-x"})


@pytest.mark.parametrize("rate", [-1.0, -0.1, 1.1, math.inf, -math.inf, math.nan, "0.5", True])
def test_absurd_min_pass_rate_refused(rate):
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.run_benchmark(min_pass_rate=rate)


def test_cli_absurd_min_pass_rate_exits_2():
    assert run_bench.main(["--min-pass-rate", "-1"]) == 2
    assert run_bench.main(["--min-pass-rate", "nan"]) == 2


def test_wellformed_controls_still_pass(tmp_path):
    suite = _suite(tmp_path, [_std()])
    _, tasks, _ = run_bench.load_suite(suite)
    assert tasks[0]["id"] == "s01-x"
    assert run_bench.normalize_usage(
        {"free_tokens": 5, "paid_tokens": 2, "model": "m"}, "t")["total_tokens"] == 7
    work = tmp_path / "work"
    work.mkdir()
    (work / "output.json").write_text('{"a": 1}', encoding="utf-8")
    task = {"id": "t", "checks": [{"type": "json_equals", "path": "output.json",
                                   "expected": {"a": 1}, "_name": "x"}]}
    assert run_bench.run_checks(task, work)[0]["ok"] is True
