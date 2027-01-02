"""Offline council dry-run flow: composed plan, no models, no writes."""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from council import common, rollup, run_council, verify  # noqa: E402
from megacook import council_dry_run as dry  # noqa: E402

SECRET = "SECRET-PROMPT-CONTENT-9f3b"


def _task(tid="t01-demo", **over):
    task = {
        "id": tid,
        "type": "bug",
        "title": f"title {SECRET}",
        "prompt": f"prompt {SECRET}",
        "answer_hint": "hint",
        "ground_truth": f"truth {SECRET}",
        "verify": {"kind": "bug_py_behaviour", "params": {}},
    }
    task.update(over)
    return task


def test_default_inventory_plan_wires_common_seats_and_rollup():
    tasks = common.load_tasks()
    plan = dry.council_dry_run()
    assert plan["schema"] == "council-dry-run/1"
    assert plan["dry_run"] is True and plan["ready"] is True
    assert plan["blocked_reasons"] == []
    assert plan["inventory"]["tasks"] == len(tasks)
    assert plan["inventory"]["source"] == "council/tasks"
    assert plan["inventory"]["suite_sha256"] == common.suite_sha256(tasks)
    assert [a["task_id"] for a in plan["assignments"]] == [t["id"] for t in tasks]
    assert [s["seat"] for s in plan["seats"]] == list(run_council.CALL_ROLES)
    assert {s["seat"]: s["model"] for s in plan["seats"]} == run_council.DEFAULT_MODELS
    assert all(s["transport"] == common.transport(s["model"]) for s in plan["seats"])
    assert all(s["calls_planned"] == len(tasks) for s in plan["seats"])
    assert plan["totals"]["model_calls_planned"] == 5 * len(tasks)
    assert plan["totals"]["model_calls_made"] == 0
    assert plan["totals"]["writes_made"] == 0
    assert plan["totals"]["spend_planned_usd"] == 0.0
    # Default planned output is the scoreboard: guarded append, not a clobber.
    (out,) = plan["protected_paths"]["outputs"]
    assert out["verdict"] == "guarded_append"
    assert out["protected_match"] == "council/scoreboard.jsonl"
    assert plan["protected_paths"]["ok"] is True
    skel = plan["rollup_skeleton"]
    assert skel["schema"] == rollup.build_rollup([])["schema"]
    assert set(rollup.build_rollup([])) <= set(skel)
    assert skel["dry_run"] is True and skel["generated_at"] is None
    assert skel["tasks_planned"] == len(tasks) and skel["tasks_scored"] == 0
    assert [b["task_id"] for b in skel["by_task"]] == [t["id"] for t in tasks]
    assert all(b["winner"] is None and b["status"] == "planned" for b in skel["by_task"])
    assert sum(r["planned"] for r in skel["routing"].values()) == len(tasks)
    assert all(r["recommend"] == "hold" for r in skel["routing"].values())
    assert skel["cost"]["planned_calls"]["total"] == 5 * len(tasks)


def test_supplied_tasks_and_ids_contents_never_echoed():
    supplied = _task()
    before = copy.deepcopy(supplied)
    plan = dry.council_dry_run([supplied, "b02-day-window-flipped-guard"], run_id="r1")
    assert supplied == before  # input not mutated
    blob = json.dumps(plan)
    assert SECRET not in blob
    assert plan["inventory"]["source"] == "mixed"
    first = plan["assignments"][0]
    assert first["prompt_chars"] == len(supplied["prompt"])
    assert first["verify_kind"] == "bug_py_behaviour"
    assert first["task_sha256"] == common.sha256_text(common.canonical_json(
        {"id": supplied["id"], "prompt": supplied["prompt"], "verify": supplied["verify"]}))
    assert first["blind_labels"] == run_council.blind_map("r1", supplied["id"])
    assert first["seats"] == run_council.DEFAULT_MODELS
    assert dry.council_dry_run([supplied], run_id="r1") == \
        dry.council_dry_run([supplied], run_id="r1")  # deterministic


def test_duplicate_tasks_rejected_without_echoing_contents():
    with pytest.raises(dry.CouncilDryRunError) as exc:
        dry.council_dry_run([_task(), _task()])
    assert "duplicate" in str(exc.value) and SECRET not in str(exc.value)
    real = common.load_tasks()[0]
    with pytest.raises(dry.CouncilDryRunError):
        dry.council_dry_run([real["id"], dict(real)])


@pytest.mark.parametrize("bad", [
    [], "t01-demo", {"id": "t01-demo"}, [42], [None],
    [_task(prompt="")], [_task(prompt=123)], [_task(title="  ")],
    [_task(id="has space")], [_task(id="../escape")], [_task(type="")],
    [_task(verify=None)], [_task(verify={})], [_task(verify={"kind": "nope"})],
    [_task(verify={"kind": "bug_py_behaviour", "params": []})],
    [_task(verify={"kind": []})],
    [_task(verify={"kind": "bug_py_behaviour", "params": {"x": {1, 2}}})],
    [{k: v for k, v in _task().items() if k != "ground_truth"}],
    [{k: v for k, v in _task().items() if k != "prompt"}],
    ["no-such-task-" + SECRET],
])
def test_malformed_task_inputs_rejected_without_echo(bad):
    with pytest.raises(dry.CouncilDryRunError) as exc:
        dry.council_dry_run(bad)
    assert SECRET not in str(exc.value)


def test_task_count_bounded():
    many = [_task(tid=f"t{i:04d}") for i in range(dry.MAX_TASKS + 1)]
    with pytest.raises(dry.CouncilDryRunError):
        dry.council_dry_run(many)


def test_model_overrides_and_seat_conflicts():
    plan = dry.council_dry_run([_task()], models={"falsifier": "local/arbiter-x"})
    seats = {s["seat"]: s for s in plan["seats"]}
    assert seats["falsifier"]["model"] == "local/arbiter-x"
    assert seats["falsifier"]["transport"] == "local-arbiter"
    assert seats["solo"]["model"] == common.SOLO_MODEL and plan["ready"] is True

    conflict = dry.council_dry_run(
        [_task()], models={"falsifier": common.SOLO_MODEL})  # == proposer
    assert conflict["ready"] is False
    assert "seat_conflict:proposer=falsifier" in conflict["blocked_reasons"]
    grader_clash = dry.council_dry_run(
        [_task()], models={"grader": common.ARBITER_MODEL})
    assert grader_clash["ready"] is False
    assert "seat_conflict:arbiter=grader" in grader_clash["blocked_reasons"]

    for bad in ({"nope": "x"}, {"solo": ""}, {"solo": "has space"},
                {"solo": 7}, "solo", [("solo", "x")]):
        with pytest.raises(dry.CouncilDryRunError):
            dry.council_dry_run([_task()], models=bad)


def test_protected_path_verdicts(tmp_path):
    clear = tmp_path / "out.jsonl"
    plan = dry.council_dry_run([_task()], output_paths=[clear])
    assert plan["ready"] is True
    assert plan["protected_paths"]["outputs"][0]["verdict"] == "clear"

    for raw in ("council/rollup.json", "./council/../council/rollup.md",
                str(common.COUNCIL_DIR / "rollup.json")):
        plan = dry.council_dry_run([_task()], output_paths=[raw])
        out = plan["protected_paths"]["outputs"][0]
        assert out["verdict"] == "blocked_protected", raw
        assert plan["ready"] is False and plan["protected_paths"]["ok"] is False
        assert any(r.startswith("output_blocked_protected:")
                   for r in plan["blocked_reasons"])

    link = tmp_path / "sneaky.json"
    link.symlink_to(common.COUNCIL_DIR / "rollup.json")
    plan = dry.council_dry_run([_task()], output_paths=[link])
    assert plan["protected_paths"]["outputs"][0]["verdict"] == "blocked_protected"

    extra = tmp_path / "mine.jsonl"
    plan = dry.council_dry_run([_task()], output_paths=[extra],
                               extra_protected=[extra])
    assert plan["protected_paths"]["outputs"][0]["verdict"] == "blocked_protected"
    # Even the scoreboard is blocked when the caller declares it extra-protected.
    plan = dry.council_dry_run([_task()], extra_protected=[common.SCOREBOARD])
    assert plan["protected_paths"]["outputs"][0]["verdict"] == "blocked_protected"

    # An extra-protected parent directory also blocks the scoreboard append.
    plan = dry.council_dry_run([_task()], extra_protected=[common.COUNCIL_DIR])
    assert plan["protected_paths"]["outputs"][0]["verdict"] == "blocked_protected"

    plan = dry.council_dry_run([_task()], output_paths=[clear, clear])
    assert [o["verdict"] for o in plan["protected_paths"]["outputs"]] == \
        ["clear", "blocked_duplicate"]
    assert plan["ready"] is False

    plan = dry.council_dry_run([_task()], output_paths=[tmp_path])
    assert plan["protected_paths"]["outputs"][0]["verdict"] == "blocked_directory"

    plan = dry.council_dry_run([_task()], output_paths=[])
    assert plan["protected_paths"]["outputs"] == [] and plan["ready"] is True

    for bad in ([""], ["a\0b"], [42], [None]):
        with pytest.raises(dry.CouncilDryRunError):
            dry.council_dry_run([_task()], output_paths=bad)


def test_protected_snapshot_reported_by_hash_not_contents():
    before = {str(p): p.read_bytes() for p in verify.protected_paths()}
    plan = dry.council_dry_run([_task()])
    after = {str(p): p.read_bytes() for p in verify.protected_paths()}
    assert before == after  # dry run writes nothing
    entries = {e["path"]: e for e in plan["protected_paths"]["protected"]}
    assert set(entries) == {"council/scoreboard.jsonl", "council/rollup.json",
                            "council/rollup.md"}
    for path, data in before.items():
        rel = str(Path(path).relative_to(ROOT))
        assert entries[rel]["exists"] is True
        assert entries[rel]["size_bytes"] == len(data)
        assert entries[rel]["sha256"] == hashlib.sha256(data).hexdigest()


def test_no_model_client_imported_and_no_writes_in_fresh_process(tmp_path):
    script = (
        "import sys; sys.path.insert(0, %r)\n"
        "from megacook.council_dry_run import council_dry_run\n"
        "plan = council_dry_run(['b02-day-window-flipped-guard'],"
        " output_paths=[%r])\n"
        "assert plan['ready'] is True\n"
        "assert 'council.model_client' not in sys.modules\n"
        "assert 'council.run_council' not in sys.modules\n"
        "print('ok')\n" % (str(ROOT), str(tmp_path / "out.jsonl")))
    res = subprocess.run([sys.executable, "-c", script],
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert not (tmp_path / "out.jsonl").exists()


def test_render_and_cli(tmp_path, capsys):
    plan = dry.council_dry_run([_task()])
    text = dry.format_council_dry_run(plan)
    assert "t01-demo" in text and "proposer" in text and SECRET not in text

    out = tmp_path / "board.jsonl"
    assert dry.main(["--task", "b02-day-window-flipped-guard",
                     "--out", str(out), "--run-id", "cli1"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["ready"] is True and printed["run_id"] == "cli1"
    assert not out.exists()

    assert dry.main(["--task", "b02-day-window-flipped-guard",
                     "--out", "council/rollup.json"]) == 2
    assert json.loads(capsys.readouterr().out)["ready"] is False

    assert dry.main(["--task", "missing-" + SECRET]) == 2
    err = capsys.readouterr().err
    assert SECRET not in err
