import json

import pytest

from megacook.batch import BatchError, main, resume_plan


def write_manifest(tmp_path, **over):
    manifest = {"version": 1, "kind": "run", "status": "paused",
                # real shape: order entries are _record_key(id)
                "order": ['"a"', '"b"', '"c"'], "results": {
                    '"a"': {"status": "ok", "result": "secret-result"},
                    '"b"': {"status": "error", "error": "secret-error"}},
                "calls_made": 2, "max_calls": 10, "out": "out.jsonl"}
    manifest.update(over)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_resume_plan_pending_and_budget(tmp_path):
    plan = resume_plan(write_manifest(tmp_path))
    assert plan["resumable"] is True
    assert plan["pending_ids"] == ["c"]
    assert plan["error_ids"] == ["b"]
    assert plan["calls_remaining"] == 8
    assert "secret" not in json.dumps(plan)


def test_resume_plan_complete_and_corrupt(tmp_path):
    # status=complete with a pending step is inconsistent: resume would run
    # it (the runner ignores status), so the plan must say so, not "done".
    plan = resume_plan(write_manifest(tmp_path, status="complete"))
    assert plan["resumable"] is True and plan["inconsistent"] is True
    done = write_manifest(tmp_path, status="complete",
                          order=['"a"', '"b"'])
    plan = resume_plan(done)
    assert plan["resumable"] is False
    assert plan["next_action"] == "inspect-errors"  # errors are not retried
    (tmp_path / "manifest.json").write_text("{bad")
    with pytest.raises(BatchError):
        resume_plan(tmp_path)


def test_resume_plan_cli_json(tmp_path, capsys):
    write_manifest(tmp_path)
    assert main(["resume-plan", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["pending"] == 1
    assert main(["resume-plan", str(tmp_path / "missing"), "--json"]) == 1


def test_resume_plan_document_keys_and_error_only(tmp_path):
    # Document batches store raw chunk/reduce keys in order/results.
    write_manifest(tmp_path, kind="document", status="paused",
                   order=["chunk:1", "reduce:1:1"],
                   results={"chunk:1": {"status": "ok", "result": "x"}})
    plan = resume_plan(tmp_path)
    assert plan["pending_ids"] == ["reduce:1:1"] and plan["completed"] == 1


def test_resume_plan_planted_checkpoint_sanitised(tmp_path):
    write_manifest(tmp_path, status="evil\x1b[31m" + "x" * 5000,
                   out="o\x07" + "y" * 5000,
                   order=['"a"', '"a"', '"c"'])
    plan = resume_plan(tmp_path)
    assert plan["status"] == "unknown" and len(plan["out"]) <= 512
    assert "\x07" not in plan["out"]
    assert plan["duplicate_order_entries"] == 1
    assert plan["total"] == 2 and plan["pending_ids"] == ["c"]
    # Planted out-of-range counters are corrupt, refused fail-closed.
    write_manifest(tmp_path, calls_made=10 ** 30, max_calls=-1)
    with pytest.raises(BatchError):
        resume_plan(tmp_path)


def test_resume_plan_oversized_order_refused(tmp_path):
    write_manifest(tmp_path, order=['"x"'] * 200001, results={})
    with pytest.raises(BatchError):
        resume_plan(tmp_path)


def test_resume_plan_on_real_runner_checkpoint(tmp_path):
    # End-to-end shape proof: a checkpoint the runner itself wrote (call
    # limit pauses it) must plan exactly the records it did not finish.
    from megacook import batch
    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps({"id": i, "text": f"r{i}"}) + "\n"
                           for i in range(4)))
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Say {text}")
    state = tmp_path / "state"
    batch.run_records(inp, prompt, tmp_path / "out.jsonl",
                      lambda p, t: ("ok", "fake/free-1"),
                      state_dir=state, concurrency=1, max_calls=2)
    plan = resume_plan(state)
    assert plan["completed"] == 2 and plan["pending_ids"] == ["2", "3"]
    assert plan["resumable"] is True and plan["calls_remaining"] == 0
