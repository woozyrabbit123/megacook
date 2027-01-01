"""Shareable Markdown vibe status/acceptance report export (chocolate).

``vibe status`` is terminal/JSON only; these tests pin the capability to
render and export a Markdown report from plan state -- tasks, waves, tests,
acceptance proof and failures -- with untrusted text escaped and an export
that refuses to overwrite anything or follow a symlink.
"""
from __future__ import annotations

import json
import os
import stat

import pytest

from megacook.vibe import build as vibe_build
from megacook.vibe.build import VibeBuildError
from megacook.vibe.dag import parallel_waves, render_dag_md
from megacook.vibe.spec import render_spec_md


def make_plan(tmp_path, title="Widget", statement=None):
    tasks = [
        {"id": "T-1", "title": "Build core", "files": ["a.txt"],
         "depends_on": [], "test": "tests/test_app.py::test_1",
         "acceptance": ["AC-1"], "hard": False},
        {"id": "T-2", "title": "Build shell", "files": ["b.txt"],
         "depends_on": ["T-1"], "test": "tests/test_app.py::test_2",
         "acceptance": ["AC-2"], "hard": False},
    ]
    spec = {
        "title": title, "summary": "A widget.", "goals": ["Build it"],
        "non_goals": [], "requirements": ["It works"], "stack": "python",
        "approach": "Small files.", "plan_steps": ["Build each task"],
        "implementation": {"conventions": [], "files": [
            {"path": "a.txt", "purpose": "core"},
            {"path": "b.txt", "purpose": "shell"}]},
        "converge": ["All checks pass"],
        "acceptance": [
            {"id": "AC-1", "statement": statement or "Core is done.",
             "tests": ["tests/test_app.py::test_1"]},
            {"id": "AC-2", "statement": "Shell is done.",
             "tests": ["tests/test_app.py::test_2"]}],
    }
    waves = parallel_waves(tasks)
    plan = tmp_path / "plan"
    plan.mkdir()
    (plan / "02-spec.json").write_text(json.dumps(spec, indent=2))
    (plan / "dag.json").write_text(
        json.dumps({"tasks": tasks, "waves": waves}, indent=2))
    (plan / "spec.md").write_text(render_spec_md(spec, tasks, waves))
    (plan / "dag.md").write_text(render_dag_md(tasks, waves))
    return plan


def write_state(plan, **over):
    state = {
        "plan_dir": str(plan), "repo": "/secret/repo", "branch": "vibe-build/x",
        "base_commit": "a" * 40, "status": "failed",
        "updated_at": "2027-01-01T00:00:00+00:00",
        "recovered_interrupted": ["T-2"],
        "tasks": {
            "T-1": {"status": "completed", "attempts": 1, "error": None,
                    "commit": "b" * 40, "integrated_commit": "c" * 40,
                    "changed": ["a.txt"], "model": "free-model"},
            "T-2": {"status": "failed", "attempts": 2,
                    "error": "declared test failed: boom"},
        },
    }
    state.update(over)
    (plan / "build-state.json").write_text(json.dumps(state))
    return state


def write_report(plan, **over):
    report = {
        "plan_dir": str(plan), "repo": "/secret/repo",
        "branch": "vibe-build/x", "base_commit": "a" * 40,
        "integration_commit": "c" * 40, "status": "failed",
        "waves": [["T-1"], ["T-2"]], "tasks": {},
        "acceptance": {
            "AC-1": {"statement": "Core is done.", "ok": True, "tests": {
                "tests/test_app.py::test_1":
                    {"ok": True, "rc": 0, "output_tail": "1 passed"}}},
            "AC-2": {"statement": "Shell is done.", "ok": False, "tests": {
                "tests/test_app.py::test_2":
                    {"ok": False, "rc": 1, "output_tail": "assert 1 == 2"}}},
        },
        "recovered_interrupted": ["T-2"],
        "finished_at": "2027-01-01T01:00:00+00:00",
    }
    report.update(over)
    (plan / "build-report.json").write_text(json.dumps(report))
    return report


def test_report_covers_tasks_waves_tests_proof_and_failures(tmp_path):
    plan = make_plan(tmp_path)
    write_state(plan)
    write_report(plan)
    md = vibe_build.render_status_report(plan)
    assert md.startswith("# ")
    assert "Widget" in md
    assert "failed" in md
    # Waves and task rows.
    assert "Wave 1" in md and "Wave 2" in md
    for needle in ("T-1", "Build core", "completed", "T-2", "Build shell",
                   "attempts"):
        assert needle in md
    # Declared tests, acceptance proof with rc, and failure detail.
    assert "tests/test_app.py::test_1" in md
    assert "AC-1" in md and "AC-2" in md
    assert "rc=0" in md and "rc=1" in md
    assert "1 passed" in md and "assert 1 == 2" in md
    assert "declared test failed: boom" in md
    # Counts are recomputed, and local filesystem paths are not leaked into
    # a shareable report.
    assert "1/2" in md
    assert str(plan) not in md and "/secret/repo" not in md
    assert md.endswith("\n")


def test_report_before_any_build_is_pending_not_passed(tmp_path):
    plan = make_plan(tmp_path)
    md = vibe_build.render_status_report(plan)
    assert "not-started" in md
    assert "pending" in md
    assert "not run" in md  # acceptance proof absent, not invented
    assert "PASSED" not in md


def test_passed_verdict_requires_tasks_and_acceptance(tmp_path):
    plan = make_plan(tmp_path)
    state = write_state(plan, status="passed")
    state["tasks"]["T-2"] = {"status": "completed", "attempts": 1,
                             "error": None}
    (plan / "build-state.json").write_text(json.dumps(state))
    report = write_report(plan, status="passed")
    report["acceptance"]["AC-2"] = {
        "statement": "Shell is done.", "ok": True, "tests": {
            "tests/test_app.py::test_2":
                {"ok": True, "rc": 0, "output_tail": "1 passed"}}}
    (plan / "build-report.json").write_text(json.dumps(report))
    assert "PASSED" in vibe_build.render_status_report(plan)
    # A lying status string alone must not produce a passed verdict.
    report["acceptance"]["AC-2"]["ok"] = False
    report["acceptance"]["AC-2"]["tests"][
        "tests/test_app.py::test_2"]["ok"] = False
    (plan / "build-report.json").write_text(json.dumps(report))
    assert "PASSED" not in vibe_build.render_status_report(plan)


def test_untrusted_text_is_escaped(tmp_path):
    plan = make_plan(
        tmp_path,
        title='Evil <script>alert(1)</script> [x](https://evil.example)',
        statement='Done | <img src=x onerror=alert(1)> `code` # head')
    state = write_state(plan)
    state["branch"] = "b`rm` <b>"
    state["tasks"]["T-2"]["error"] = (
        "boom\n# Injected heading\n```\n<script>alert(2)</script>\n"
        "[click](https://evil.example) | pipe \x07bell")
    state["tasks"]["T-1"]["model"] = "<i>model</i>"
    (plan / "build-state.json").write_text(json.dumps(state))
    report = write_report(plan)
    report["acceptance"]["AC-2"]["tests"][
        "tests/test_app.py::test_2"]["output_tail"] = "```\n# fenced evil"
    (plan / "build-report.json").write_text(json.dumps(report))
    md = vibe_build.render_status_report(plan)
    assert "````" in md  # fence outruns the backticks in the output
    assert "<script>" not in md and "<img" not in md and "<i>model" not in md
    assert "[x](https://evil.example)" not in md
    assert "[click](https://evil.example)" not in md
    assert "\n# Injected heading" not in md
    assert "\x07" not in md
    # The text is still present, escaped, not silently dropped.
    assert "alert(1)" in md and "Injected heading" in md


def test_export_writes_new_file_and_refuses_overwrite(tmp_path):
    plan = make_plan(tmp_path)
    write_state(plan)
    out = vibe_build.export_status_report(plan)
    assert out == plan / "status-report.md"
    assert "Widget" in out.read_text()
    assert stat.S_IMODE(out.stat().st_mode) == 0o644  # shareable
    before = out.read_text()
    with pytest.raises(VibeBuildError):
        vibe_build.export_status_report(plan)
    assert out.read_text() == before  # untouched
    # Explicit destination in an existing directory works once.
    dest = tmp_path / "shared.md"
    assert vibe_build.export_status_report(plan, dest) == dest
    with pytest.raises(VibeBuildError):
        vibe_build.export_status_report(plan, dest)


def test_export_refuses_symlink_destination_and_parent(tmp_path):
    plan = make_plan(tmp_path)
    write_state(plan)
    victim = tmp_path / "victim.md"
    victim.write_text("keep me\n")
    link = tmp_path / "link.md"
    link.symlink_to(victim)
    with pytest.raises(VibeBuildError):
        vibe_build.export_status_report(plan, link)
    assert victim.read_text() == "keep me\n"
    # Dangling symlink and symlinked parent are refused too.
    dangling = tmp_path / "dangling.md"
    dangling.symlink_to(tmp_path / "nowhere.md")
    with pytest.raises(VibeBuildError):
        vibe_build.export_status_report(plan, dangling)
    assert not (tmp_path / "nowhere.md").exists()
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    dir_link = tmp_path / "dir-link"
    dir_link.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(VibeBuildError):
        vibe_build.export_status_report(plan, dir_link / "r.md")
    assert list(real_dir.iterdir()) == []
    # Missing parent is an error, not silently created through a chain.
    with pytest.raises(VibeBuildError):
        vibe_build.export_status_report(plan, tmp_path / "nope" / "r.md")


def test_corrupt_state_or_report_refused_not_rendered(tmp_path):
    plan = make_plan(tmp_path)
    (plan / "build-state.json").write_text("{not json")
    with pytest.raises(VibeBuildError):
        vibe_build.render_status_report(plan)
    (plan / "build-state.json").write_text(json.dumps(["not", "a", "dict"]))
    with pytest.raises(VibeBuildError):
        vibe_build.render_status_report(plan)
    write_state(plan)
    (plan / "build-report.json").write_text("{nope")
    with pytest.raises(VibeBuildError):
        vibe_build.render_status_report(plan)
    # Export must not leave a partial file behind on failure.
    out = tmp_path / "out.md"
    with pytest.raises(VibeBuildError):
        vibe_build.export_status_report(plan, out)
    assert not out.exists()


def test_long_untrusted_fields_are_bounded(tmp_path):
    plan = make_plan(tmp_path)
    state = write_state(plan)
    state["tasks"]["T-2"]["error"] = "x" * 100_000
    (plan / "build-state.json").write_text(json.dumps(state))
    md = vibe_build.render_status_report(plan)
    assert len(md) < 20_000
    assert "truncated" in md
    assert os.path.basename(str(plan)) not in md or "plan" in md
