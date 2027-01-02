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
    (work / "index.html").unlink()
    (work / "index.html").write_text("x" * (5 * 1024 * 1024), encoding="utf-8")
    [res] = run_bench.run_checks(task, work)
    assert res["ok"] is False and "too large" in res["detail"]  # huge artifact fails


def test_no_external_resources_symlinked_directory_fails(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    evil = tmp_path / "evil-dir"
    evil.mkdir()
    (evil / "a.html").write_text('<a href="https://evil.example">x</a>', encoding="utf-8")
    (work / "linkdir").symlink_to(evil, target_is_directory=True)
    task = {"id": "t", "checks": [{"type": "no_external_resources", "_name": "x"}]}
    [res] = run_bench.run_checks(task, work)
    assert res["ok"] is False and "symlinked directory" in res["detail"]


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


# --- #485 follow-up: unreadable subdir must not grade clean -------------------
def test_no_external_resources_unreadable_subdir_fails(tmp_path, monkeypatch):
    work = tmp_path / "work"
    (work / "sub").mkdir(parents=True)
    (work / "sub" / "a.html").write_text(
        '<a href="https://evil.example">x</a>', encoding="utf-8")
    task = {"id": "t", "checks": [{"type": "no_external_resources", "_name": "x"}]}
    real_scandir = os.scandir

    def denied_scandir(path="."):
        if str(path).endswith("/sub"):
            raise PermissionError(13, "Permission denied", str(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", denied_scandir)
    [res] = run_bench.run_checks(task, work)
    assert res["ok"] is False and "unreadable" in res["detail"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read chmod-000 directories")
def test_no_external_resources_chmod000_subdir_fails(tmp_path):
    work = tmp_path / "work"
    sub = work / "sub"
    sub.mkdir(parents=True)
    (sub / "a.html").write_text('<a href="https://evil.example">x</a>', encoding="utf-8")
    task = {"id": "t", "checks": [{"type": "no_external_resources", "_name": "x"}]}
    sub.chmod(0o000)
    try:
        [res] = run_bench.run_checks(task, work)
    finally:
        sub.chmod(0o755)
    assert res["ok"] is False and "unreadable" in res["detail"]


# --- #485 follow-up: overflow exponents are non-finite too --------------------
@pytest.mark.parametrize("num", ["1e999", "-1e999"])
def test_overflow_exponent_in_suite_refused(tmp_path, num):
    raw = json.dumps({"tasks": [_std()]}).replace(
        '"input": {}', f'"input": {{"nested": [{num}]}}')
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [], raw=raw))
    raw_expected = json.dumps({"tasks": [_std(checks=[
        {"type": "json_equals", "path": "o.json", "expected": 0}])]}).replace(
        '"expected": 0', f'"expected": {num}')
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [], raw=raw_expected))


@pytest.mark.parametrize("num,expected", [("1e999", math.inf), ("-1e999", -math.inf)])
def test_overflow_exponent_in_artifact_fails_json_equals(tmp_path, num, expected):
    work = tmp_path / "work"
    work.mkdir()
    (work / "o.json").write_text('{"x": %s}' % num, encoding="utf-8")
    task = {"id": "t", "checks": [{"type": "json_equals", "path": "o.json",
                                   "expected": {"x": expected}, "_name": "x"}]}
    [res] = run_bench.run_checks(task, work)
    assert res["ok"] is False and "non-finite" in res["detail"]


# --- #485 follow-up: hardlinks escape every root guard ------------------------
def _link(src, dst):
    try:
        os.link(src, dst)
    except OSError as exc:  # pragma: no cover - non-hardlink filesystem
        pytest.skip(f"hardlinks unavailable: {exc}")


def test_hardlinked_artifact_fails_checks_without_leaking(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRET", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    _link(secret, work / "out.txt")
    for check in ({"type": "text_equals", "path": "out.txt", "expected": "TOPSECRET"},
                  {"type": "text_equals", "path": "out.txt", "expected": "other"},
                  {"type": "file_exists", "path": "out.txt"}):
        [res] = run_bench.run_checks({"id": "t", "checks": [dict(check, _name="x")]}, work)
        assert res["ok"] is False and "hardlink" in res["detail"]
        assert "TOPSECRET" not in res["detail"]


def test_hardlinked_tasks_and_usage_files_refused(tmp_path):
    real_tasks = _suite(tmp_path, [_std()])
    linked_tasks = tmp_path / "linked-tasks.json"
    _link(real_tasks, linked_tasks)
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(linked_tasks)
    real_usage = tmp_path / "usage.json"
    real_usage.write_text('{"s01-x": {"free_tokens": 1, "paid_tokens": 0}}', encoding="utf-8")
    linked_usage = tmp_path / "linked-usage.json"
    _link(real_usage, linked_usage)
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_usage_file(linked_usage, {"s01-x"})


def _demo_repo(tmp_path, spec_text='{"prompt": "p", "golden": "golden"}'):
    repo = tmp_path / "repo"
    spec = repo / "eval" / "d1"
    (spec / "golden").mkdir(parents=True)
    (spec / "task.json").write_text(spec_text, encoding="utf-8")
    (spec / "golden" / "index.html").write_text(
        "<html><body>gold</body></html>", encoding="utf-8")
    task = {"id": "d1", "kind": "demo", "spec_ref": "eval/d1",
            "checks": [{"type": "html_page"}]}
    return repo, spec, task


def test_hardlinked_golden_and_spec_refused(tmp_path):
    repo, spec, task = _demo_repo(tmp_path)
    (spec / "golden" / "index.html").unlink()
    outside_html = tmp_path / "outside.html"
    outside_html.write_text("<html><body>gold</body></html>", encoding="utf-8")
    _link(outside_html, spec / "golden" / "index.html")
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [task]), repo_root=repo)
    (spec / "golden" / "index.html").unlink()
    (spec / "golden" / "index.html").write_text(
        "<html><body>gold</body></html>", encoding="utf-8")
    (spec / "task.json").unlink()
    outside_spec = tmp_path / "outside-task.json"
    outside_spec.write_text('{"prompt": "p", "golden": "golden"}', encoding="utf-8")
    _link(outside_spec, spec / "task.json")
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [task]), repo_root=repo)


# --- #485 follow-up: raw OS/resolve errors stay in contract -------------------
def test_unreadable_tasks_file_raises_benchmark_error(tmp_path, monkeypatch):
    suite = _suite(tmp_path, [_std()])

    def denied_open(*args, **kwargs):
        raise PermissionError(13, "Permission denied", args[0] if args else None)

    monkeypatch.setattr(os, "open", denied_open)
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(suite)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read chmod-000 files")
def test_chmod000_tasks_file_raises_benchmark_error(tmp_path):
    suite = _suite(tmp_path, [_std()])
    suite.chmod(0o000)
    try:
        with pytest.raises(run_bench.BenchmarkError):
            run_bench.load_suite(suite)
    finally:
        suite.chmod(0o644)


def test_symlink_loop_and_nul_spec_ref_raise_benchmark_error(tmp_path):
    repo = tmp_path / "repo"
    (repo / "eval").mkdir(parents=True)
    (repo / "eval" / "loop").symlink_to(repo / "eval" / "loop")
    _, _, task = _demo_repo(tmp_path / "other")
    for spec_ref in ("eval/loop", "eval/\x00x"):
        with pytest.raises(run_bench.BenchmarkError):
            run_bench.load_suite(
                _suite(tmp_path, [dict(task, spec_ref=spec_ref)]), repo_root=repo)


def test_symlink_loop_and_nul_golden_raise_benchmark_error(tmp_path):
    repo, spec, task = _demo_repo(tmp_path)
    (spec / "golden" / "index.html").unlink()
    (spec / "golden").rmdir()
    (spec / "golden").symlink_to(spec / "golden")
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [task]), repo_root=repo)
    repo2, _, task2 = _demo_repo(
        tmp_path / "nul", spec_text='{"prompt": "p", "golden": "gold\\u0000en"}')
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [task2]), repo_root=repo2)


@pytest.mark.parametrize("rel", ["a\x00b", "loop/x.txt"])
def test_unresolvable_check_path_fails_cleanly(tmp_path, rel):
    work = tmp_path / "work"
    work.mkdir()
    (work / "loop").symlink_to(work / "loop")
    task = {"id": "t", "checks": [{"type": "text_equals", "path": rel,
                                   "expected": "x", "_name": "x"}]}
    [res] = run_bench.run_checks(task, work)
    assert res["ok"] is False
    assert "unresolvable" in res["detail"]
    assert "check error" not in res["detail"]
    assert str(tmp_path) not in res["detail"]  # no host path leak


def test_nul_tasks_path_raises_benchmark_error(tmp_path):
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(tmp_path / "a\x00b.json")


# --- #485 follow-up: meta validation gaps -------------------------------------
@pytest.mark.parametrize("title", [{"a": 1}, "x" * 5000, "\ud800", None, 123])
def test_standard_title_validated_like_demo(tmp_path, title):
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [dict(_std(), title=title)]))


@pytest.mark.parametrize("prompt", [{"a": 1}, ["p"], None, 123, "\ud800"])
def test_demo_task_prompt_must_be_string(tmp_path, prompt):
    repo, _, task = _demo_repo(tmp_path)
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(
            _suite(tmp_path, [dict(task, prompt=prompt)]), repo_root=repo)


def test_surrogate_meta_refused_everywhere(tmp_path):
    # suite name, check name, check ids entry, usage model
    raw = json.dumps({"name": "\ud800", "tasks": [_std()]})
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [], raw=raw))
    named = _std(checks=[{"type": "file_exists", "path": "o", "name": "\ud800"}])
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [named]))
    long_id = _std(checks=[{"type": "testids_present", "path": "index.html",
                            "ids": ["x" * 5000]}])
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [long_id]))
    surrogate_id = _std(checks=[{"type": "testids_present", "path": "index.html",
                                 "ids": ["\ud800"]}])
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.load_suite(_suite(tmp_path, [surrogate_id]))
    with pytest.raises(run_bench.BenchmarkError):
        run_bench.normalize_usage(
            {"free_tokens": 0, "paid_tokens": 0, "model": "\ud800"}, "t")


def test_run_checks_output_is_encodable_despite_surrogates(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    task = {"id": "t", "checks": [{"type": "text_equals", "path": "a\udcff.txt",
                                   "expected": "x", "_name": "\ud800"}]}
    [res] = run_bench.run_checks(task, work)
    assert res["ok"] is False
    res["id"].encode("utf-8")      # must not raise UnicodeEncodeError
    res["detail"].encode("utf-8")  # must not raise UnicodeEncodeError


# --- #485 follow-up: no_external_resources resource caps ----------------------
def test_no_external_resources_stops_collecting_matches(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    (work / "big.html").write_text(
        '<a href="https://evil.example/x">y</a>' * 30000, encoding="utf-8")
    yielded = []

    class CountingRe:
        def __init__(self, real):
            self.real = real

        def finditer(self, text):
            for match in self.real.finditer(text):
                yielded.append(match)
                yield match

    monkeypatch.setattr(run_bench, "EXTERNAL_ATTR_RE",
                        CountingRe(run_bench.EXTERNAL_ATTR_RE))
    monkeypatch.setattr(run_bench, "EXTERNAL_URL_RE",
                        CountingRe(run_bench.EXTERNAL_URL_RE))
    task = {"id": "t", "checks": [{"type": "no_external_resources", "_name": "x"}]}
    [res] = run_bench.run_checks(task, work)
    assert res["ok"] is False
    assert "evil.example" in res["detail"] and len(res["detail"]) <= 300
    assert len(yielded) <= 5  # stopped early, did not scan all 30000 matches


def test_no_external_resources_directory_flood_fails(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    for i in range(run_bench.MAX_ARTIFACT_FILES + 5):
        (work / f"d{i}").mkdir()
    task = {"id": "t", "checks": [{"type": "no_external_resources", "_name": "x"}]}
    [res] = run_bench.run_checks(task, work)
    assert res["ok"] is False and "too many artifact entries" in res["detail"]
