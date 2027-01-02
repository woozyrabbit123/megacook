"""Offline result-merge plan: batch rows + structured schema + quality.

The plan only ever reports ids, sources, models, hashes and sizes; result
and error text must never appear in it, and planning writes nothing.
"""
import hashlib
import json

import pytest

from megacook.result_merge import (
    ResultMergeError, main, plan_result_merge,
)

SECRET = "TOP-SECRET-RESULT-TEXT"


def row(rid, result, model="m1", status="ok", **extra):
    return {"id": rid, "status": status, "model": model,
            "result": result, **extra}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def test_consensus_beats_quality_and_duplicates_collapse():
    plan = plan_result_merge(
        [("a", [row(1, "same", "weak"), row(2, "only-a")]),
         ("b", [row(1, "same", "weak")]),
         ("c", [row(1, "different", "strong")])],
        quality_scores={"weak": 0.1, "strong": 0.99})
    assert plan["kind"] == "result_merge_plan"
    assert plan["dry_run"] is True and plan["writes_nothing"] is True
    winner = plan["winners"][0]
    assert winner["id"] == 1 and winner["source"] == "a"
    assert winner["result_sha256"] == sha("same")
    assert winner["result_chars"] == 4 and winner["result_bytes"] == 4
    assert winner["consensus_sources"] == 2
    assert winner["conflict"] is True and winner["reason"] == "consensus"
    assert winner["duplicate_rows"] == 1
    assert [w["id"] for w in plan["winners"]] == [1, 2]  # first-seen order
    assert plan["duplicates"] == [{
        "id": 1, "result_sha256": sha("same"), "rows": 2,
        "sources": ["a", "b"]}]
    conflict = plan["conflicts"][0]
    assert conflict["id"] == 1 and conflict["distinct_hashes"] == 2
    assert [c["selected"] for c in conflict["candidates"]] == [True, False, False]
    assert plan["totals"]["rows"] == 4 and plan["totals"]["valid"] == 4
    assert plan["complete"] is True and plan["needs_review"] is True


def test_quality_then_source_order_break_ties():
    plan = plan_result_merge(
        [("a", [row("x", "from-a", "weak"), row("y", "first", "m1")]),
         ("b", [row("x", "from-b", "strong"), row("y", "second", "m1")])],
        quality_scores={"weak": 0.2, "strong": 0.9, "m1": 0.5})
    by_id = {w["id"]: w for w in plan["winners"]}
    assert by_id["x"]["source"] == "b" and by_id["x"]["reason"] == "quality"
    assert by_id["y"]["source"] == "a"
    assert by_id["y"]["reason"] == "source_order"
    # Unknown model gets the neutral prior, flagged unknown.
    plan2 = plan_result_merge([("a", [row(1, "r", "mystery")])],
                              quality_scores={"other": 0.9})
    assert plan2["winners"][0]["quality"] == 0.5
    assert plan2["winners"][0]["quality_known"] is False
    assert plan2["winners"][0]["reason"] == "only_candidate"


def test_invalid_rows_excluded_and_never_echoed():
    plan = plan_result_merge(
        [("a", [
            row(1, SECRET, status="error", error=SECRET),
            row(2, None),
            row(3, "   "),
            {"id": True, "status": "ok", "model": "m", "result": SECRET},
            {"status": "ok", "result": SECRET},
            "not-an-object",
            row(4, SECRET, model="bad\nmodel"),
            row(5, "kept"),
            row(6, SECRET, status="weird-" + SECRET),
        ])],
        expected_ids=[1, 5, 99])
    reasons = [e["reason"] for e in plan["excluded"]]
    assert reasons == ["status_not_ok", "result_not_text", "empty_result",
                       "invalid_id", "invalid_id", "not_object",
                       "invalid_model", "status_not_ok"]
    assert plan["excluded"][0]["status"] == "error"
    assert plan["excluded"][-1]["status"] == "unknown"  # raw status not echoed
    assert [w["id"] for w in plan["winners"]] == [5]
    assert plan["unresolved"] == [1, 2, 3, 4, 6]
    assert plan["missing"] == [1, 99]
    assert plan["complete"] is False and plan["needs_review"] is True
    assert SECRET not in json.dumps(plan)


def test_schema_validation_excludes_without_echoing_values():
    schema = {"type": "object", "properties": {
        "answer": {"type": "string", "enum": ["yes"]}},
        "required": ["answer"], "additionalProperties": False}
    plan = plan_result_merge(
        [("a", [row(1, '{"answer": "yes"}'),
                row(2, '{"answer": "' + SECRET + '"}'),
                row(3, "not json " + SECRET),
                row(4, '```json\n{"answer": "yes"}\n```'),
                row(5, '{"answer": "yes", "answer": "yes"}'),
                row(6, '{"answer": NaN}')])],
        schema=schema)
    assert [w["id"] for w in plan["winners"]] == [1, 4]
    assert [e["id"] for e in plan["excluded"]] == [2, 3, 5, 6]
    assert all(e["reason"] == "schema_invalid" for e in plan["excluded"])
    assert all(e["schema_error_count"] >= 1 for e in plan["excluded"])
    assert SECRET not in json.dumps(plan)


def test_same_source_conflict_cannot_inflate_consensus():
    plan = plan_result_merge(
        [("a", [row(1, "dup", "m1"), row(1, "dup", "m1"),
                 row(1, "other", "m1")]),
         ("b", [row(1, "other", "m1")])])
    winner = plan["winners"][0]
    # "other" has 2 distinct sources; "dup" repeated in one source is 1.
    assert winner["result_sha256"] == sha("other")
    assert winner["source"] == "a" and winner["consensus_sources"] == 2
    assert winner["intra_source_conflict"] is True
    assert {d["result_sha256"] for d in plan["duplicates"]} == {
        sha("dup"), sha("other")}


def test_int_and_string_ids_are_distinct():
    plan = plan_result_merge([("a", [row(1, "int"), row("1", "str")])])
    assert [w["id"] for w in plan["winners"]] == [1, "1"]
    assert plan["conflicts"] == []


def test_quality_store_composition():
    class Store:
        def summary(self, model, category):
            assert category == "code"
            return {"quality": 0.8 if model == "good" else 0.5,
                    "sufficient": model == "good"}
    plan = plan_result_merge(
        [("a", [row(1, "from-a", "meh")]),
         ("b", [row(1, "from-b", "good")])],
        quality_store=Store(), category="coding")  # alias normalised
    assert plan["winners"][0]["source"] == "b"
    assert plan["winners"][0]["quality"] == 0.8
    assert plan["winners"][0]["quality_known"] is True


@pytest.mark.parametrize("sources,kwargs", [
    ([], {}),
    ([("a", []), ("a", [])], {}),                    # duplicate label
    ([("bad\nlabel", [])], {}),
    ([("a", [row(1, "x")])], {"quality_scores": {"m1": 1.5}}),
    ([("a", [row(1, "x")])], {"quality_scores": {"m1": float("nan")}}),
    ([("a", [row(1, "x")])], {"quality_scores": {"m1": True}}),
    ([("a", [row(1, "x")])], {"schema": "not-a-schema"}),
    ([("a", [row(1, "x")])], {"expected_ids": [1, 1]}),
    ([("a", [row(1, "x")])], {"expected_ids": [True]}),
    ("not-sources", {}),
    ([("a", [row(1, "x")])], {"quality_scores": {}, "quality_store": object(),
                               "category": "code"}),
    ([("a", [row(1, "x")])], {"quality_store": object()}),  # no category
])
def test_caller_errors_raise(sources, kwargs):
    with pytest.raises(ResultMergeError):
        plan_result_merge(sources, **kwargs)


def test_hostile_values_fail_closed():
    plan = plan_result_merge([("a", [
        row(1, "x", status=["ok"]),          # unhashable status
        row(2, "y", model=["m"]),            # unhashable model
        row(3, "z"),
    ])], schema={})  # empty schema: plain text results still valid
    assert [e["reason"] for e in plan["excluded"]] == [
        "status_not_ok", "invalid_model"]
    assert [w["id"] for w in plan["winners"]] == [3]
    with pytest.raises(ResultMergeError):
        plan_result_merge([("a", [row(1, "x")])],
                          quality_scores={"m1": 10 ** 400})
    empty = plan_result_merge([("a", []), ("b", [row(1, "x")])])
    assert empty["empty_sources"] == ["a"]
    assert empty["complete"] is False and empty["needs_review"] is True


def _write(path, rows):
    path.write_text("".join(
        (r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))


def test_cli_json_writes_nothing_and_exit_codes(tmp_path, capsys):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write(a, [row(1, SECRET), row(2, "two")])
    _write(b, [row(1, SECRET), "{broken json", row(2, "TWO")])
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    code = main(["--json", str(a), str(b)])
    out = capsys.readouterr().out
    plan = json.loads(out)
    assert code == 1  # conflict on id 2 + invalid line needs review
    assert SECRET not in out
    assert [e["reason"] for e in plan["excluded"]] == ["invalid_json"]
    assert plan["excluded"][0]["index"] == 1
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before

    c = tmp_path / "c.jsonl"
    _write(c, [row(1, "one")])
    assert main(["--json", str(c)]) == 0
    capsys.readouterr()
    assert main([str(c)]) == 0  # human summary
    human = capsys.readouterr().out
    assert "one" not in human and sha("one")[:12] in human
    assert main(["--json", str(tmp_path / "missing.jsonl")]) == 2
    assert SECRET not in capsys.readouterr().err


def test_cli_schema_quality_expected_files(tmp_path, capsys):
    src = tmp_path / "out.jsonl"
    _write(src, [row(1, '{"answer": "yes"}', "weak"),
                 row(1, '{"answer": "no"}', "strong")])
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"type": "object", "properties": {
        "answer": {"enum": ["yes", "no"]}}, "required": ["answer"]}))
    quality = tmp_path / "quality.json"
    quality.write_text(json.dumps({"weak": 0.1, "strong": 0.9}))
    expected = tmp_path / "in.jsonl"
    _write(expected, [{"id": 1, "text": "q"}, {"id": 2, "text": "q2"}])
    code = main(["--json", "--schema", str(schema), "--quality",
                 str(quality), "--expected", str(expected), str(src)])
    plan = json.loads(capsys.readouterr().out)
    assert code == 1  # id 2 missing
    assert plan["missing"] == [2]
    assert plan["winners"][0]["model"] == "strong"
    assert plan["winners"][0]["reason"] == "quality"
    # Bad caller files are usage errors, never echoed.
    quality.write_text('{"weak": "' + SECRET + '"}')
    assert main(["--json", "--quality", str(quality), str(src)]) == 2
    assert SECRET not in capsys.readouterr().err
