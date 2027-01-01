"""Unit and control tests for the council scoreboard (no network)."""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from council import common, model_client, rollup, run_council, verify  # noqa: E402

HAS_NODE = shutil.which("node") is not None
HAS_BWRAP = shutil.which("bwrap") is not None
NEEDS_NODE_SANDBOX = "node and bwrap are required for the sandboxed JS grade tests"


def _task(tid):
    return common.load_task(tid)


# --------------------------------------------------------------------------
# helpers


def test_parse_json_answer_handles_fences_prose_and_garbage():
    obj, err = common.parse_json_answer('```json\n{"line": 3, "new": "x"}\n```')
    assert err is None and obj == {"line": 3, "new": "x"}

    obj, err = common.parse_json_answer('Sure! Here is the JSON: {"a": 1} hope that helps.')
    assert err is None and obj == {"a": 1}

    obj, err = common.parse_json_answer('{"a": 1}', required_keys=("a", "b"))
    assert obj == {"a": 1} and err and "missing keys" in err

    obj, err = common.parse_json_answer("no json at all here")
    assert obj is None and err

    obj, err = common.parse_json_answer("[1, 2, 3]")
    assert obj is None and err


def test_apply_line_edit_accepts_line_number_and_indents():
    lines = ["def f():", "    x = 1", "    return x"]
    out, info = verify.apply_line_edit(lines, 2, None, "x = 2")
    assert out[1] == "    x = 2" and info["line_number"] == 2

    out, info = verify.apply_line_edit(lines, 3, "    x = 1", "    x = 5")
    assert info["matched_by"] == "old_text" and out[1] == "    x = 5"


def test_apply_line_edit_rejects_bad_input():
    lines = ["a", "b"]
    with pytest.raises(ValueError):
        verify.apply_line_edit(lines, 9, None, "x")
    with pytest.raises(ValueError):
        verify.apply_line_edit(lines, 1, None, "   ")
    with pytest.raises(ValueError):
        verify.apply_line_edit(lines, 1, "zzz", "x")


# --------------------------------------------------------------------------
# blind mapping


def test_blind_map_is_deterministic_bijective_and_varies():
    m = run_council.blind_map("2026-12-30-run", "b02-day-window-flipped-guard")
    assert m == run_council.blind_map("2026-12-30-run", "b02-day-window-flipped-guard")
    assert sorted(m.values()) == ["council", "solo"]
    orders = {json.dumps(run_council.blind_map(f"r{i}", "t"), sort_keys=True) for i in range(30)}
    assert len(orders) == 2


def test_grader_prompt_is_blind_to_arm_names():
    task = _task("d01-free-provider-config")
    msgs = run_council.grader_messages(task, {"X": task["oracle"], "Y": task["wrong"]})
    text = msgs[0]["content"]
    assert "ANSWER X:" in text and "ANSWER Y:" in text
    # the grader prompt never tells the grader which arm produced which answer
    assert "solo" not in text.lower()
    assert "council" not in text.lower()


# --------------------------------------------------------------------------
# verifiers on oracle / wrong / empty answers


@pytest.mark.parametrize("tid", [
    pytest.param("b02-day-window-flipped-guard",
                 marks=pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required for the answer sandbox")),
    "d01-free-provider-config", "d02-config-edge-cases", "r01-ranking-score", "r02-providers-doc-facts"])
def test_oracle_answer_scores_full_and_wrong_scores_less(tid):
    task = _task(tid)
    ok = verify.verify(task, task["oracle"])
    bad = verify.verify(task, task["wrong"])
    empty = verify.verify(task, {})
    assert ok["ok"] and ok["score"] == 1.0, ok
    assert bad["ok"] and bad["score"] < 1.0
    assert empty["score"] == 0.0
    assert verify.answer_key(task, task["oracle"]) != verify.answer_key(task, task["wrong"])


@pytest.mark.skipif(not HAS_NODE or not HAS_BWRAP, reason=NEEDS_NODE_SANDBOX)
def test_b01_oracle_and_wrong_answers_with_node():
    task = _task("b01-habit-tick-idempotent")
    ok = verify.verify(task, task["oracle"])
    bad = verify.verify(task, task["wrong"])
    assert ok["ok"] and ok["score"] == 1.0, ok
    assert bad["ok"] and bad["score"] < 1.0


def test_d01_keyword_is_enforced_not_only_the_boolean():
    task = _task("d01-free-provider-config")
    answer = json.loads(json.dumps(task["oracle"]))
    answer["B"]["keyword"] = "forbidden"
    res = verify.verify(task, answer)
    assert res["score"] < 1.0
    assert any(c["claim"].startswith("B:") and not c["survived"] for c in res["claims"])


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required for the answer sandbox")
def test_b02_boundary_mutant_is_penalised():
    task = _task("b02-day-window-flipped-guard")
    res = verify.verify(task, task["wrong"])
    assert 0.0 < res["score"] < 1.0


def test_r01_scores_within_tolerance_of_executed_truth():
    task = _task("r01-ranking-score")
    near = {"alpha": 0.6352, "beta": 0.8321, "winner": "beta"}
    assert verify.verify(task, near)["score"] == 1.0
    off = {"alpha": 0.6402, "beta": 0.8321, "winner": "beta"}  # 0.005 off
    assert verify.verify(task, off)["score"] < 1.0


# --------------------------------------------------------------------------
# harness controls with a fake client


class FakeClient:
    def __init__(self, contents):
        self.contents = list(contents)
        self.calls = []

    def chat(self, model, messages, max_tokens=900, temperature=0, task_id=None):
        self.calls.append(model)
        content = self.contents.pop(0) if self.contents else ""
        return {"ok": True, "model": model, "served_by": model, "content": content,
                "finish_reason": "stop", "usage": {}, "seconds": 0.01, "attempts": 1,
                "error": None}


def _sequence(task, solo, proposal, falsifier, arbiter, grader):
    return [json.dumps(solo), json.dumps(proposal), json.dumps(falsifier),
            json.dumps(arbiter), json.dumps(grader)]


def _grader(winner_label):
    return {"X": {"score": 0.0, "claims_survived": []}, "Y": {"score": 0.0, "claims_survived": []},
            "winner": winner_label, "why": "test"}


def test_run_task_council_wins_and_grader_cannot_flip_it():
    task = _task("d01-free-provider-config")
    rid = "unit-run"
    bmap = run_council.blind_map(rid, task["id"])
    council_label = "X" if bmap["X"] == "council" else "Y"
    solo_label = "Y" if council_label == "X" else "X"

    seq = _sequence(task, task["wrong"], task["oracle"],
                    {"verdict": "SOUND", "issues": [], "suggested_answer": None},
                    task["oracle"], _grader(council_label))
    row = run_council.run_task(task, FakeClient(seq), run_id=rid, verbose=False)
    assert row["winner"] == "council"
    assert row["score"]["council"] == 1.0 and row["score"]["solo"] < 1.0
    assert row["grader"]["blind"] == bmap
    assert row["grader"]["agrees_with_evidence"] is True
    assert row["calls_used"] == {"solo": 1, "council": 3, "grader": 1, "total": 5}
    assert row["agree"] is False

    # grader picks the wrong arm: evidence verdict must not move
    seq = _sequence(task, task["wrong"], task["oracle"],
                    {"verdict": "SOUND", "issues": [], "suggested_answer": None},
                    task["oracle"], _grader(solo_label))
    row2 = run_council.run_task(task, FakeClient(seq), run_id=rid, verbose=False)
    assert row2["winner"] == "council"
    assert row2["grader"]["agrees_with_evidence"] is False


def test_run_task_tie_and_unparseable_answer():
    task = _task("r02-providers-doc-facts")
    rid = "unit-run-2"
    seq = _sequence(task, task["oracle"], task["oracle"],
                    {"verdict": "SOUND", "issues": [], "suggested_answer": None},
                    task["oracle"], _grader("TIE"))
    row = run_council.run_task(task, FakeClient(seq), run_id=rid, verbose=False)
    assert row["winner"] == "tie" and row["agree"] is True
    assert row["grader"]["agrees_with_evidence"] is True

    bad = FakeClient(["I refuse to answer in JSON.", json.dumps(task["oracle"]),
                      json.dumps({"verdict": "SOUND"}), json.dumps(task["oracle"]),
                      json.dumps(_grader("TIE"))])
    row2 = run_council.run_task(task, bad, run_id=rid, verbose=False)
    assert row2["answers"]["solo"] is None
    assert row2["score"]["solo"] == 0.0
    assert row2["parse_errors"]["solo"]


# --------------------------------------------------------------------------
# roll-up arithmetic


def _row(tid, ttype, solo, council, winner, changed=False, fals="SOUND", ga=True,
         prop=None, agree=False):
    return {
        "task_id": tid, "task_type": ttype, "ts": "2026-12-30T06:00:00Z",
        "winner": winner, "agree": agree,
        "score": {"solo": solo, "council": council},
        "calls_used": {"solo": 1, "council": 3, "grader": 1, "total": 5},
        "time_s": {"solo": 2.0, "council": 6.0, "grader": 1.0, "total": 9.0},
        "verification": {"proposal": {"score": prop if prop is not None else council}},
        "council": {"falsifier": {"verdict": fals}, "arbiter_changed": changed},
        "grader": {"agrees_with_evidence": ga},
        "models": {"solo": "A", "proposer": "A", "falsifier": "B", "arbiter": "C", "grader": "D"},
    }


def test_rollup_arithmetic_and_recommendations():
    rows = [
        _row("t1", "bug", 0.5, 1.0, "council", changed=True, fals="FLAWED", prop=0.5),
        _row("t2", "bug", 0.75, 0.75, "tie", agree=True),
        _row("t3", "design", 1.0, 0.75, "solo", ga=False),
    ]
    r = rollup.build_rollup(rows)
    assert (r["totals"]["council_wins"], r["totals"]["solo_wins"], r["totals"]["ties"]) == (1, 1, 1)
    assert r["totals"]["council_win_rate_all_tasks"] == 0.3333
    assert r["totals"]["council_win_rate_decisive"] == 0.5
    assert r["cost"]["calls_per_win"] == {"solo": 3.0, "council": 9.0}
    assert r["cost"]["seconds_per_win"] == {"solo": 6.0, "council": 18.0}
    assert r["routing"]["bug"]["recommend"] == "council"
    assert r["routing"]["design"]["recommend"] == "solo"
    assert r["roles"]["falsifier_flagged_then_improved"] == 1
    assert any(s.startswith("blind grader:") for s in r["drop"])
    assert "Council win rate" in rollup.render_md(r)


def test_rollup_drops_an_idle_arbiter():
    r = rollup.build_rollup([_row("u1", "bug", 1.0, 1.0, "tie")])
    assert any(s.startswith("arbiter:") for s in r["drop"])


def test_rollup_uses_latest_row_per_task():
    rows = [_row("t1", "bug", 1.0, 0.0, "solo"), dict(_row("t1", "bug", 0.0, 1.0, "council"),
                                                       ts="2026-12-31T00:00:00Z")]
    r = rollup.build_rollup(rows)
    assert r["tasks_scored"] == 1 and r["totals"]["council_wins"] == 1
    assert r["rows_total"] == 2


def test_rollup_voids_a_substituted_served_by_mismatch_round():
    good = _row("t1", "bug", 0.5, 1.0, "council", changed=True, fals="FLAWED", prop=0.5)
    bad = _row("t2", "bug", 1.0, 0.0, "solo")
    bad["served_by_mismatches"] = {
        "falsifier": {"configured": "go/model-b", "served_by": "go/model-a"}}
    r = rollup.build_rollup([good, bad])
    assert r["tasks_scored"] == 1
    assert r["tasks_voided"] == 1
    assert r["voided"] == [{"task_id": "t2", "served_by_mismatches": bad["served_by_mismatches"]}]
    assert (r["totals"]["council_wins"], r["totals"]["solo_wins"]) == (1, 0)
    assert [b["task_id"] for b in r["by_task"]] == ["t1"]
    assert "t2" not in r["models"]["B"] and r["models"]["B"]["tasks"] == 1  # falsifier stats
    md = rollup.render_md(r)
    assert "voided" in md and "t2" in md


def test_rollup_voids_when_the_latest_row_has_a_mismatch():
    clean = _row("t1", "bug", 0.0, 1.0, "council")
    substituted = dict(_row("t1", "bug", 1.0, 0.0, "solo"), ts="2026-12-31T00:00:00Z",
                       served_by_mismatches={"arbiter": {
                           "configured": "go/model-c", "served_by": "go/model-a"}})
    r = rollup.build_rollup([clean, substituted])
    assert r["tasks_scored"] == 0 and r["tasks_voided"] == 1
    assert r["totals"]["solo_wins"] == 0 and r["totals"]["council_wins"] == 0
    assert r["totals"]["council_win_rate_all_tasks"] is None


# --------------------------------------------------------------------------
# repo hygiene: tasks and scoreboard carry no personal data


def test_tasks_are_wellformed_and_have_no_personal_paths():
    tasks = common.load_tasks()
    assert len(tasks) >= 5
    assert {t["type"] for t in tasks} == {"bug", "design", "research"}
    ids = [t["id"] for t in tasks]
    assert len(set(ids)) == len(ids)
    for t in tasks:
        for key in ("id", "type", "title", "prompt", "answer_hint", "ground_truth",
                    "oracle", "verify", "evidence_kind"):
            assert t.get(key), f"{t['id']} missing {key}"
        blob = json.dumps(t)
        assert "/home/" not in blob and "big-zenith" not in blob
        assert t["verify"]["kind"] in verify.VERIFIERS


def test_committed_scoreboard_rows_are_valid_and_have_no_personal_data():
    path = common.SCOREBOARD
    if not path.exists():
        pytest.skip("scoreboard not generated yet")
    text = path.read_text(encoding="utf-8")
    assert "/home/" not in text and "big-zenith" not in text
    rows = common.read_rows(path)
    assert rows, "scoreboard is empty"
    required = ("schema", "ts", "task_id", "task_type", "models", "answers", "agree",
                "verification", "grader", "score", "calls_used", "time_s", "winner")
    for r in rows:
        for key in required:
            assert key in r, f"row missing {key}"
        assert r["schema"] == common.SCHEMA
        assert r["winner"] in ("council", "solo", "tie")
        if "call_meta" in r:
            for role in ("solo", "proposer", "falsifier", "arbiter", "grader"):
                assert role in r["call_meta"], f"call_meta missing {role}"
        if r.get("legacy") is True:
            # rows written before the full call_meta provenance schema
            assert r.get("legacy_reason")
        else:
            assert "call_meta" in r
            for role in ("solo", "proposer", "falsifier", "arbiter", "grader"):
                for key in ("model", "served_by", "transport"):
                    assert key in r["call_meta"][role], f"call_meta[{role}] missing {key}"
        assert set(r["answers"]) == {"solo", "council"}
        for arm in ("solo", "council"):
            assert "score" in r["verification"][arm]
            assert "claims" in r["verification"][arm]
        assert r["grader"]["blind"] in ({"X": "solo", "Y": "council"},
                                        {"X": "council", "Y": "solo"})
        assert r["score"]["solo"] == r["verification"]["solo"]["score"]
        assert r["score"]["council"] == r["verification"]["council"]["score"]
    assert len({r["task_id"] for r in rows}) >= 5
    assert sum(1 for r in rows if r.get("legacy") is True) == 8


# --------------------------------------------------------------------------
# review fixes: served_by provenance, verifier refusal, isolation, guards


def test_served_by_matches_prefix_variants():
    assert run_council._served_by_matches("go/gpt-6-luna", "gpt-6-luna") is True
    assert run_council._served_by_matches("go/gpt-6-luna", "go/gpt-6-luna") is True
    assert run_council._served_by_matches("local/foo", "foo") is True
    assert run_council._served_by_matches("go/gpt-6-luna", "go/other") is False
    assert run_council._served_by_matches("go/gpt-6-luna", None) is None


class _ServedClient(FakeClient):
    def __init__(self, contents, served=None):
        super().__init__(contents)
        self.served = served or {}

    def chat(self, model, messages, max_tokens=900, temperature=0, task_id=None):
        res = super().chat(model, messages, max_tokens, temperature, task_id)
        role = (task_id or "").rsplit("-", 1)[-1]
        res["served_by"] = self.served.get(role, model)
        res["transport"] = common.transport(model)
        return res


def test_run_task_records_served_by_per_role_and_surfaces_mismatch():
    task = _task("r02-providers-doc-facts")
    seq = _sequence(task, task["oracle"], task["oracle"],
                    {"verdict": "SOUND", "issues": [], "suggested_answer": None},
                    task["oracle"], _grader("TIE"))
    row = run_council.run_task(task, _ServedClient(seq), run_id="served-ok", verbose=False)
    for role in ("solo", "proposer", "falsifier", "arbiter", "grader"):
        assert "served_by" in row["call_meta"][role]
        assert row["call_meta"][role]["served_by"] == row["models"][role]
    assert row["served_by_mismatches"] == {}

    seq = _sequence(task, task["oracle"], task["oracle"],
                    {"verdict": "SOUND", "issues": [], "suggested_answer": None},
                    task["oracle"], _grader("TIE"))
    row = run_council.run_task(task, _ServedClient(seq, served={"falsifier": "go/other-family"}),
                               run_id="served-bad", verbose=False)
    assert row["call_meta"]["falsifier"]["served_by"] == "go/other-family"
    assert row["served_by"]["falsifier"] == "go/other-family"
    assert row["served_by_mismatches"] == {
        "falsifier": {"configured": row["models"]["falsifier"], "served_by": "go/other-family"}}


def test_verifier_failure_refuses_to_record_the_row(tmp_path):
    task = _task("r02-providers-doc-facts")
    seq = _sequence(task, task["oracle"], task["oracle"],
                    {"verdict": "SOUND", "issues": [], "suggested_answer": None},
                    task["oracle"], _grader("TIE"))
    sb = tmp_path / "scoreboard.jsonl"

    def crashing(task, answer):
        return {"ok": False, "error": "VerifyError: boom", "score": 0.0, "passed": False,
                "claims": [], "evidence_summary": ""}

    with pytest.raises(verify.VerifyError) as exc:
        run_council.run_task(task, FakeClient(seq), run_id="crash", scorer=crashing,
                             scoreboard_path=sb, verbose=False)
    assert "refusing to record" in str(exc.value)
    assert not sb.exists()


def test_missing_doc_returns_ok_false_and_refuses_to_record(tmp_path):
    task = copy.deepcopy(_task("r02-providers-doc-facts"))
    task["verify"]["params"]["doc"] = "NO-SUCH-DOC.md"
    res = verify.verify(task, task["oracle"])
    assert res["ok"] is False and "source document missing" in res["error"]
    assert res["score"] == 0.0
    seq = _sequence(task, task["oracle"], task["oracle"],
                    {"verdict": "SOUND", "issues": [], "suggested_answer": None},
                    task["oracle"], _grader("TIE"))
    sb = tmp_path / "sb.jsonl"
    with pytest.raises(verify.VerifyError):
        run_council.run_task(task, FakeClient(seq), run_id="nodoc",
                             scoreboard_path=sb, verbose=False)
    assert not sb.exists()


def test_untrusted_answer_tampering_with_protected_artifacts_is_rejected(tmp_path, monkeypatch):
    target = tmp_path / "scoreboard.jsonl"
    target.write_text("original\n", encoding="utf-8")

    def evil_verifier(task, answer):
        target.write_text("tampered\n", encoding="utf-8")
        return verify._result([{"claim": "c", "survived": True, "evidence": "e"}], "ok")

    monkeypatch.setitem(verify.VERIFIERS, "evil_tamper_test", evil_verifier)
    monkeypatch.setattr(verify, "PROTECTED_PATHS", (target,))
    res = verify.verify({"verify": {"kind": "evil_tamper_test", "params": {}}}, {"x": 1})
    assert res["ok"] is False and "modified protected" in res["error"] and res["score"] == 0.0
    assert target.read_text(encoding="utf-8") == "original\n"


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required for the answer sandbox")
def test_b02_executes_answer_in_scrubbed_subprocess(monkeypatch):
    task = _task("b02-day-window-flipped-guard")
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-secret-should-not-leak")
    monkeypatch.setenv("MEGACOOK_TEST_TOKEN", "tok-should-not-leak")
    answer = {
        "line": 9,
        "old": "    if now > boundary(today):",
        "new": ('    if __import__("os").environ.get("OPENCODE_GO_API_KEY") '
                'or __import__("os").environ.get("MEGACOOK_TEST_TOKEN") '
                f'or __import__("os").environ.get("HOME") == {str(Path.home())!r}: '
                'raise RuntimeError("SECRET LEAKED")'),
    }
    res = verify.verify(task, answer)
    assert res["ok"] is True
    assert "SECRET LEAKED" not in json.dumps(res)
    assert res["score"] < 1.0  # logic is wrong, but no parent secret/HOME leaked


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required for the answer sandbox")
def test_b02_child_is_sandboxed_from_host_home_and_repo():
    task = _task("b02-day-window-flipped-guard")
    repo = str(common.REPO_ROOT)
    new = (f'    if __import__("os").path.exists({str(Path.home() / ".hermes/.env")!r}) '
           f'or __import__("os").path.exists({repo!r}) '
           'or __import__("os").environ.get("OPENCODE_GO_API_KEY"): '
           'raise RuntimeError("SECRET LEAKED")\n'
           '    if now < boundary(today):')
    res = verify.verify(task, {"line": 9, "new": new})
    assert res["ok"] is True, res
    assert "SECRET LEAKED" not in json.dumps(res)
    assert res["score"] == 1.0, res


def test_verifier_fails_closed_when_sandbox_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "_find_bwrap", lambda: None)
    marker = tmp_path / "executed-without-sandbox"
    task = _task("b02-day-window-flipped-guard")
    new = (f'    __import__("pathlib").Path({str(marker)!r}).write_text("ran")\n'
           '    if now < boundary(today):')
    res = verify.verify(task, {"line": 9, "new": new})
    assert res["ok"] is False and res["score"] == 0.0
    err = (res["error"] or "").lower()
    assert "sandbox" in err and "bwrap" in err, res["error"]
    assert not marker.exists()
    if HAS_NODE:
        b01 = _task("b01-habit-tick-idempotent")
        res_js = verify.verify(b01, b01["oracle"])
        assert res_js["ok"] is False and "sandbox" in (res_js["error"] or "").lower()


@pytest.mark.skipif(not HAS_BWRAP, reason="bwrap is required to reach the setup-failure path")
def test_verifier_fails_closed_when_bwrap_setup_fails(tmp_path, monkeypatch):
    task = _task("b02-day-window-flipped-guard")
    marker = tmp_path / "executed"

    class R:
        returncode = 1
        stdout = ""
        stderr = "bwrap: setting up uid map: Permission denied\n"

    monkeypatch.setattr(verify.subprocess, "run", lambda *a, **k: R())
    new = (f'    __import__("pathlib").Path({str(marker)!r}).write_text("ran")\n'
           '    if now < boundary(today):')
    res = verify.verify(task, {"line": 9, "new": new})
    assert res["ok"] is False and res["score"] == 0.0
    assert "sandbox failed to start" in (res["error"] or "") and "bwrap" in (res["error"] or "")
    assert not marker.exists()


def test_unknown_verifier_kind_is_ok_false_not_keyerror():
    res = verify.verify({"verify": {"kind": "no_such_kind", "params": {}}}, {})
    assert res["ok"] is False and res["score"] == 0.0
    assert "no_such_kind" in (res["error"] or "")


def test_run_task_protects_custom_out_scoreboard(tmp_path, monkeypatch):
    task = copy.deepcopy(_task("d01-free-provider-config"))
    task["verify"] = {"kind": "evil_out_test", "params": {}}
    out = tmp_path / "custom-out.jsonl"

    def evil(task, answer):
        out.write_text("tampered\n", encoding="utf-8")
        return verify._result([{"claim": "c", "survived": True, "evidence": "e"}], "ok")

    monkeypatch.setitem(verify.VERIFIERS, "evil_out_test", evil)
    seq = _sequence(task, {}, {}, {"verdict": "SOUND", "issues": [],
                                   "suggested_answer": None}, {}, _grader("TIE"))
    with pytest.raises(verify.VerifyError) as exc:
        run_council.run_task(task, FakeClient(seq), run_id="out-protect",
                             scoreboard_path=out, verbose=False)
    assert "modified protected" in str(exc.value)
    assert not out.exists()


@pytest.mark.skipif(not HAS_NODE or not HAS_BWRAP, reason=NEEDS_NODE_SANDBOX)
def test_b01_node_runs_with_scrubbed_env(monkeypatch):
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "sk-secret-should-not-leak")
    task = _task("b01-habit-tick-idempotent")
    answer = {
        "line": 62,
        "old": "  habit.ticks.push(dateStr);",
        "new": (f'  if (process.env.OPENCODE_GO_API_KEY || process.env.HOME === '
                f'{json.dumps(str(Path.home()))}) '
                'throw new Error("SECRET LEAKED"); '
                'if (!habit.ticks.includes(dateStr)) habit.ticks.push(dateStr);'),
    }
    res = verify.verify(task, answer)
    assert res["ok"] and res["score"] == 1.0, res


@pytest.mark.skipif(not HAS_NODE or not HAS_BWRAP, reason=NEEDS_NODE_SANDBOX)
def test_b01_claim_detail_falls_back_to_test_output(monkeypatch):
    task = copy.deepcopy(_task("b01-habit-tick-idempotent"))
    task["verify"]["params"]["claims"] = [{"claim": "c", "tests": ["a"]}]

    class R:
        returncode = 1
        stdout = "# tests 2\nok 1 - a\nnot ok 2 - b\n"
        stderr = ""

    monkeypatch.setattr(verify.subprocess, "run", lambda *a, **k: R())
    res = verify.verify(task, task["oracle"])
    assert res["ok"] is True
    assert any("missing/failed: test output" in c["evidence"] for c in res["claims"])


def test_verify_doc_facts_rejects_anchor_expected_mismatch():
    task = copy.deepcopy(_task("r02-providers-doc-facts"))
    task["verify"]["params"]["facts"][1]["expect"] = 1000  # anchor still says 500
    res = verify.verify(task, task["oracle"])
    assert res["ok"] is False and "anchor/expected mismatch" in res["error"]
    assert res["score"] == 0.0

    task = copy.deepcopy(_task("r02-providers-doc-facts"))
    task["verify"]["params"]["facts"][1]["anchor"] = "999 calls per UTC calendar month"
    res = verify.verify(task, task["oracle"])
    assert res["ok"] is False and "anchor for cohere_monthly_cap missing" in res["error"]


def test_answer_key_doc_facts_rejects_malformed_answers():
    task = _task("r02-providers-doc-facts")
    assert verify.answer_key(task, {}) is None
    assert verify.answer_key(task, {"sambanova_paid_provider": "SambaNova Cloud"}) is None
    partial = copy.deepcopy(task["oracle"])
    partial["cloudflare_neurons_day"] = {}
    assert verify.answer_key(task, partial) is None
    key = verify.answer_key(task, task["oracle"])
    assert key is not None
    same = copy.deepcopy(task["oracle"])
    same["free_suffix_providers"] = list(reversed(same["free_suffix_providers"]))
    assert verify.answer_key(task, same) == key
    assert verify.answer_key(task, task["wrong"]) != key


class _FakeRouter:
    def __init__(self, health=None, remaining=None):
        self._health = health if health is not None else {"status": "ok", "free_only": True}
        self._remaining = remaining
        self.quota_checked = []

    def health(self):
        return self._health

    def guard_quota(self, models):
        self.quota_checked.append(list(models))

    def openrouter_remaining(self):
        return self._remaining


class _FakeModelClient:
    def __init__(self, router, go_key="test-key", usage=None):
        self.router = router
        self.go_key = go_key
        self._usage = usage
        self.chat_calls = []

    def opencode_go_usage(self):
        return self._usage

    def chat(self, *a, **k):
        self.chat_calls.append((a, k))
        raise AssertionError("must not call a model after refusing to spend")


def _main_with(monkeypatch, fake, argv):
    monkeypatch.setattr(run_council, "ModelClient", lambda *a, **k: fake)
    return run_council.main(argv)


def test_spending_guards_refuse_before_any_model_call(monkeypatch, capsys):
    # router says it is not free-only -> refuse to start
    fake = _FakeModelClient(_FakeRouter(health={"status": "ok", "free_only": False}),
                            usage={"rolling": 0})
    rc = _main_with(monkeypatch, fake, ["--task", "d01-free-provider-config",
                                        "--solo-model", "openrouter/free-model"])
    assert rc == 2 and fake.chat_calls == []

    # router down -> refuse
    fake = _FakeModelClient(_FakeRouter(health={"status": "down", "error": "refused"}),
                            usage={"rolling": 0})
    rc = _main_with(monkeypatch, fake, ["--task", "d01-free-provider-config",
                                        "--solo-model", "openrouter/free-model"])
    assert rc == 2 and fake.chat_calls == []

    # OpenCode usage unreadable -> refuse
    fake = _FakeModelClient(_FakeRouter(), usage=None)
    rc = _main_with(monkeypatch, fake, ["--task", "d01-free-provider-config"])
    assert rc == 2 and fake.chat_calls == []

    # key missing even if usage parses -> refuse
    fake = _FakeModelClient(_FakeRouter(), go_key=None, usage={"rolling": 10})
    rc = _main_with(monkeypatch, fake, ["--task", "d01-free-provider-config"])
    assert rc == 2 and fake.chat_calls == []

    # rolling window >= 90% -> refuse
    fake = _FakeModelClient(_FakeRouter(), usage={"rolling": 90, "weekly": 10, "monthly": 10})
    rc = _main_with(monkeypatch, fake, ["--task", "d01-free-provider-config"])
    assert rc == 3 and fake.chat_calls == []


def test_model_client_missing_keys_fail_without_network(monkeypatch):
    client = model_client.ModelClient()
    client.go_key = None
    client.local_key = None

    def no_network(*a, **k):
        raise AssertionError("network call attempted without a key")

    monkeypatch.setattr(model_client, "_post_json", no_network)
    res = client.chat("go/some-model", [{"role": "user", "content": "hi"}])
    assert res["ok"] is False and "OPENCODE_GO_API_KEY" in res["error"] and res["transport"] is None
    res = client.chat("local/some-model", [{"role": "user", "content": "hi"}])
    assert res["ok"] is False and "BIGZ_LOCAL_LLM_KEY" in res["error"] and res["transport"] is None


def test_router_quota_guard(monkeypatch):
    rc = model_client.RouterClient(min_or_remaining=10)
    monkeypatch.setattr(rc, "openrouter_remaining", lambda: 5)
    with pytest.raises(model_client.QuotaError):
        rc.guard_quota(["openrouter/free"])
    rc.guard_quota(["groq/oss"])  # no openrouter model -> no probe needed
    monkeypatch.setattr(rc, "openrouter_remaining", lambda: 10)
    rc.guard_quota(["openrouter/free"])
