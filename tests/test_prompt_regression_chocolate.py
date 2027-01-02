"""Offline prompt-version regression comparison (chocolate).

Recorded results only: no model is ever called. Prompt text (and case /
response text) must never appear in a report -- hash and size only.
"""
import hashlib
import json
import math

import pytest

from megacook.prompt_regression import (
    PromptRegressionError,
    compare_evalset_prompt_versions,
    compare_prompt_versions,
    main,
    prompt_identity,
)

SECRET_OLD = "OLD-SECRET-PROMPT-TEXT-zzz"
SECRET_NEW = "NEW-SECRET-PROMPT-TEXT-yyy"


def cases(n=6, category="code", prefix="case"):
    return [
        {"id": f"{prefix}-{i:02d}", "category": category,
         "prompt": f"case prompt {i} SECRET-CASE-TEXT",
         "oracle": {"type": "equals", "expected": "yes"}}
        for i in range(n)
    ]


def run(version, prompt, outputs, scores=None):
    results = []
    for i, (cid, out) in enumerate(outputs.items()):
        row = {"id": cid, "output": out}
        if scores is not None:
            row["score"] = scores[i]
        results.append(row)
    return {"version": version, "prompt": prompt, "results": results}


def outputs(cs, passing):
    return {c["id"]: ("yes" if i < passing else "no-SECRET-OUTPUT")
            for i, c in enumerate(cs)}


def test_regression_flagged_per_category_with_deltas():
    code = cases(6, "code", "code")
    ext = cases(6, "extraction", "ext")
    cs = code + ext
    old = run("v1", SECRET_OLD, {**outputs(code, 6), **outputs(ext, 3)})
    new = run("v2", SECRET_NEW, {**outputs(code, 3), **outputs(ext, 6)})
    report = compare_prompt_versions(cs, old, new)
    assert report["verdict"] == "regression"
    assert report["conclusive"] is True
    assert report["prompt_changed"] is True
    cat = report["by_category"]["code"]
    assert cat["status"] == "regression"
    assert (cat["n"], cat["old_passed"], cat["new_passed"]) == (6, 6, 3)
    assert cat["old_pass_rate"] == 1.0 and cat["new_pass_rate"] == 0.5
    assert cat["pass_rate_delta"] == -0.5 and cat["score_delta"] == -0.5
    assert cat["regressed_case_ids"] == ["code-03", "code-04", "code-05"]
    assert report["by_category"]["extraction"]["status"] == "improvement"
    assert [r["category"] for r in report["regressions"]] == ["code"]
    assert report["overall"]["old_passed"] == 9
    assert report["overall"]["new_passed"] == 9
    assert report["overall"]["pass_rate_delta"] == 0.0
    assert report["case_changes"]["regressed"] == [
        "code-03", "code-04", "code-05"]
    assert report["case_changes"]["improved"] == [
        "ext-03", "ext-04", "ext-05"]
    assert report["cases"]["count"] == 12
    assert report["cases"]["fingerprint"]


def test_prompt_and_case_text_never_echoed():
    cs = cases(6)
    report = compare_prompt_versions(
        cs, run("v1", SECRET_OLD, outputs(cs, 6)),
        run("v2", SECRET_NEW, outputs(cs, 0)))
    blob = json.dumps(report)
    for secret in (SECRET_OLD, SECRET_NEW, "SECRET-CASE-TEXT",
                   "SECRET-OUTPUT"):
        assert secret not in blob
    assert report["old"]["prompt_sha256"] == hashlib.sha256(
        SECRET_OLD.encode()).hexdigest()
    assert report["old"]["prompt_bytes"] == len(SECRET_OLD.encode())
    assert report["old"]["prompt_chars"] == len(SECRET_OLD)
    assert report["new"]["version"] == "v2"
    # Unicode: bytes and chars differ, hash is over UTF-8.
    ident = prompt_identity("héllo")
    assert ident["prompt_bytes"] == 6 and ident["prompt_chars"] == 5
    assert ident["prompt_sha256"] == hashlib.sha256(
        "héllo".encode()).hexdigest()


def test_thin_sample_guard_blocks_regression_claim():
    cs = cases(2)
    report = compare_prompt_versions(
        cs, run("v1", SECRET_OLD, outputs(cs, 2)),
        run("v2", SECRET_NEW, outputs(cs, 0)))
    cat = report["by_category"]["code"]
    assert cat["thin_sample"] is True
    assert cat["status"] == "insufficient_data"
    assert cat["pass_rate_delta"] == -1.0  # delta shown, not claimed
    assert report["regressions"] == []
    assert report["verdict"] == "insufficient_data"
    assert report["conclusive"] is False
    assert report["thin_categories"] == ["code"]


def test_mixed_thin_and_sufficient_is_not_conclusive():
    code, ext = cases(6, "code", "code"), cases(2, "extraction", "ext")
    cs = code + ext
    report = compare_prompt_versions(
        cs,
        run("v1", SECRET_OLD, {**outputs(code, 6), **outputs(ext, 2)}),
        run("v2", SECRET_NEW, {**outputs(code, 6), **outputs(ext, 0)}))
    assert report["verdict"] == "no_regression"
    assert report["conclusive"] is False
    assert report["thin_categories"] == ["extraction"]
    # Lowering the guard makes the same data a flagged regression.
    report2 = compare_prompt_versions(
        cs,
        run("v1", SECRET_OLD, {**outputs(code, 6), **outputs(ext, 2)}),
        run("v2", SECRET_NEW, {**outputs(code, 6), **outputs(ext, 0)}),
        min_samples=2)
    assert report2["verdict"] == "regression"
    assert report2["conclusive"] is True


def test_score_delta_alone_flags_regression():
    cs = cases(6)
    old = run("v1", SECRET_OLD, outputs(cs, 6), scores=[1.0] * 6)
    new = run("v2", SECRET_NEW, outputs(cs, 6), scores=[0.8] * 6)
    report = compare_prompt_versions(cs, old, new)
    cat = report["by_category"]["code"]
    assert cat["pass_rate_delta"] == 0.0
    assert cat["score_delta"] == pytest.approx(-0.2)
    assert cat["status"] == "regression"
    assert report["verdict"] == "regression"


def test_threshold_boundary_is_inclusive():
    cs = cases(20)
    old = run("v1", SECRET_OLD, outputs(cs, 20))
    new = run("v2", SECRET_NEW, outputs(cs, 19))  # delta exactly -0.05
    assert compare_prompt_versions(cs, old, new)["verdict"] == "regression"
    assert compare_prompt_versions(
        cs, old, new, regression_threshold=0.06)["verdict"] == "no_regression"


def test_missing_results_fail_and_are_listed():
    cs = cases(6)
    old_out = outputs(cs, 6)
    new_out = outputs(cs, 6)
    del new_out["case-00"]
    report = compare_prompt_versions(
        cs, run("v1", SECRET_OLD, old_out), run("v2", SECRET_NEW, new_out))
    assert report["missing"] == {"old": [], "new": ["case-00"]}
    assert report["by_category"]["code"]["new_passed"] == 5
    assert report["case_changes"]["regressed"] == ["case-00"]


def test_structured_invalid_forces_failure():
    cs = []
    for i in range(6):
        cs.append({
            "id": f"json-{i:02d}", "category": "extraction",
            "prompt": "return json",
            "oracle": {"type": "contains", "all": ["answer"]},
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "r", "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "integer"}},
                    "required": ["answer"],
                    "additionalProperties": False}}},
        })
    good = {c["id"]: '{"answer": 1}' for c in cs}
    # Oracle text present but not valid structured JSON / wrong type.
    bad = {c["id"]: "the answer is 1" for c in cs}
    report = compare_prompt_versions(
        cs, run("v1", SECRET_OLD, good), run("v2", SECRET_NEW, bad))
    cat = report["by_category"]["extraction"]
    assert cat["old_passed"] == 6 and cat["new_passed"] == 0
    assert cat["structured"]["checked"] == 6
    assert cat["structured"]["old_valid"] == 6
    assert cat["structured"]["new_valid"] == 0
    assert cat["structured"]["valid_rate_delta"] == -1.0
    assert report["verdict"] == "regression"
    # A single surrounding fence is normalised by structured validation.
    fenced = {c["id"]: '```json\n{"answer": 1}\n```' for c in cs}
    report2 = compare_prompt_versions(
        cs, run("v1", SECRET_OLD, good), run("v2", SECRET_NEW, fenced))
    assert report2["by_category"]["extraction"]["new_passed"] == 6


def test_tool_call_cases_and_catastrophic_increase():
    tool = {"type": "function", "function": {
        "name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}},
            "required": ["city"]}}}
    cs = [{"id": f"tool-{i:02d}", "category": "tool_calling",
           "prompt": "weather?", "tools": [tool],
           "oracle": {"type": "tool_call", "name": "get_weather",
                      "arguments": {"city": "Paris"}}} for i in range(6)]

    def completion(args):
        return {"choices": [{"message": {"tool_calls": [
            {"function": {"name": "get_weather", "arguments": args}}]}}]}

    def tool_run(version, prompt, response):
        return {"version": version, "prompt": prompt, "results": [
            {"id": c["id"], "response": response} for c in cs]}

    # Old: wrong city (fail, catastrophic). New: no tool call at all.
    old = tool_run("v1", SECRET_OLD, completion('{"city": "Paris"}'))
    new = tool_run("v2", SECRET_NEW,
                   {"choices": [{"message": {"content": "sunny"}}]})
    report = compare_prompt_versions(cs, old, new)
    cat = report["by_category"]["tool_calling"]
    assert cat["old_passed"] == 6 and cat["new_passed"] == 0
    assert cat["old_catastrophic"] == 0 and cat["new_catastrophic"] == 6
    assert report["verdict"] == "regression"


def test_identical_prompt_warns():
    cs = cases(6)
    report = compare_prompt_versions(
        cs, run("v1", SECRET_OLD, outputs(cs, 6)),
        run("v1", SECRET_OLD, outputs(cs, 6)))
    assert report["prompt_changed"] is False
    assert "identical_prompt" in report["warnings"]
    assert "identical_version_label" in report["warnings"]
    assert report["verdict"] == "no_regression"
    assert report["conclusive"] is True


@pytest.mark.parametrize("mutate", [
    lambda cs, o, n: n["results"].append({"id": "nope-99", "output": "yes"}),
    lambda cs, o, n: n["results"].append(dict(n["results"][0])),
    lambda cs, o, n: n["results"][0].update(score=math.nan),
    lambda cs, o, n: n["results"][0].update(score=True),
    lambda cs, o, n: n["results"][0].update(score=1.5),
    lambda cs, o, n: n.update(version="v2 with spaces SECRET"),
    lambda cs, o, n: n.update(prompt=123),
    lambda cs, o, n: n.update(extra="x"),
    lambda cs, o, n: n["results"][0].update(response={"choices": []}),
    lambda cs, o, n: n["results"][0].pop("output"),
    lambda cs, o, n: cs.append(dict(cs[0])),
    lambda cs, o, n: cs[0].update(oracle={"type": "command",
                                          "argv": ["python3", "x.py"]}),
])
def test_invalid_inputs_raise_without_echoing_prompt(mutate):
    cs = cases(6)
    old = run("v1", SECRET_OLD, outputs(cs, 6))
    new = run("v2", SECRET_NEW, outputs(cs, 6))
    mutate(cs, old, new)
    with pytest.raises(PromptRegressionError) as exc:
        compare_prompt_versions(cs, old, new)
    assert SECRET_OLD not in str(exc.value)
    assert SECRET_NEW not in str(exc.value)


@pytest.mark.parametrize("kwargs", [
    {"min_samples": 0}, {"min_samples": True}, {"min_samples": 2.5},
    {"regression_threshold": 0}, {"regression_threshold": math.nan},
    {"regression_threshold": 1.5}, {"regression_threshold": True},
])
def test_invalid_guard_parameters_raise(kwargs):
    cs = cases(6)
    with pytest.raises(PromptRegressionError):
        compare_prompt_versions(
            cs, run("v1", SECRET_OLD, outputs(cs, 6)),
            run("v2", SECRET_NEW, outputs(cs, 6)), **kwargs)


def test_empty_cases_raise():
    with pytest.raises(PromptRegressionError):
        compare_prompt_versions(
            [], run("v1", SECRET_OLD, {}), run("v2", SECRET_NEW, {}))


def _evalset_tasks():
    tasks = []
    for i in range(6):
        tasks.append({"id": f"shell-{i:02d}", "prompt": "do it SECRET",
                      "category": "shell", "difficulty": "easy",
                      "oracle": {"type": "equals", "expected": "done"}})
    for i in range(6):
        tasks.append({"id": f"file-{i:02d}", "prompt": "write it",
                      "category": "file_edit", "difficulty": "easy",
                      "oracle": {"type": "file_equals", "path": "out.txt",
                                 "content": "hello"}})
    return tasks


def test_evalset_mode_composes_evalset_grader():
    tasks = _evalset_tasks()
    old_rows = ([{"id": f"shell-{i:02d}", "output": "done"}
                 for i in range(6)]
                + [{"id": f"file-{i:02d}", "files": {"out.txt": "hello"}}
                   for i in range(6)])
    new_rows = ([{"id": f"shell-{i:02d}", "output": "done"}
                 for i in range(3)]
                + [{"id": f"file-{i:02d}", "files": {"out.txt": "hello"}}
                   for i in range(6)])
    report = compare_evalset_prompt_versions(
        tasks,
        {"version": "v1", "prompt": SECRET_OLD, "results": old_rows},
        {"version": "v2", "prompt": SECRET_NEW, "results": new_rows})
    assert report["mode"] == "evalset"
    assert report["verdict"] == "regression"
    assert report["by_category"]["shell"]["pass_rate_delta"] == -0.5
    assert report["by_category"]["file_edit"]["status"] == "stable"
    assert report["missing"]["new"] == ["shell-03", "shell-04", "shell-05"]
    assert SECRET_OLD not in json.dumps(report)


def test_evalset_command_oracle_refused_no_execution():
    tasks = _evalset_tasks()
    tasks[0]["oracle"] = {"type": "command", "argv": ["python3", "x.py"]}
    with pytest.raises(PromptRegressionError):
        compare_evalset_prompt_versions(
            tasks, {"version": "v1", "prompt": SECRET_OLD, "results": []},
            {"version": "v2", "prompt": SECRET_NEW, "results": []})


def test_cli_exit_codes_and_no_prompt_echo(tmp_path, capsys):
    cs = cases(6)
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text("\n".join(json.dumps(c) for c in cs))
    old_path, new_path = tmp_path / "old.json", tmp_path / "new.json"
    old_path.write_text(json.dumps(run("v1", SECRET_OLD, outputs(cs, 6))))
    new_path.write_text(json.dumps(run("v2", SECRET_NEW, outputs(cs, 0))))
    assert main([str(cases_path), str(old_path), str(new_path)]) == 1
    out = capsys.readouterr().out
    assert json.loads(out)["verdict"] == "regression"
    assert SECRET_OLD not in out and SECRET_NEW not in out
    new_path.write_text(json.dumps(run("v2", SECRET_NEW, outputs(cs, 6))))
    assert main([str(cases_path), str(old_path), str(new_path)]) == 0
    capsys.readouterr()
    # Thin sample via CLI guard.
    assert main(["--min-samples", "99", str(cases_path),
                 str(old_path), str(new_path)]) == 2
    capsys.readouterr()
    # Bad input is a distinct error code, prompt still not echoed.
    new_path.write_text('{"version": "v2", "prompt": "%s", "results": '
                        '[{"id": "nope-99", "output": "x"}]}' % SECRET_NEW)
    assert main([str(cases_path), str(old_path), str(new_path)]) == 3
    captured = capsys.readouterr()
    assert SECRET_NEW not in captured.out + captured.err


def test_cli_evalset_mode(tmp_path, capsys):
    tasks = _evalset_tasks()
    set_path = tmp_path / "set.jsonl"
    set_path.write_text("\n".join(json.dumps(t) for t in tasks))
    rows = [{"id": t["id"], "output": "done",
             "files": {"out.txt": "hello"}} for t in tasks]
    old_path, new_path = tmp_path / "old.json", tmp_path / "new.json"
    old_path.write_text(json.dumps(
        {"version": "v1", "prompt": SECRET_OLD, "results": rows}))
    new_path.write_text(json.dumps(
        {"version": "v2", "prompt": SECRET_NEW, "results": rows}))
    assert main(["--evalset", str(set_path),
                 str(old_path), str(new_path)]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "evalset"


def test_module_runs_no_models_or_network():
    import megacook.prompt_regression as mod
    source = open(mod.__file__, encoding="utf-8").read()
    for forbidden in ("urllib", "socket", "subprocess", "requests",
                      "http.client"):
        assert forbidden not in source


def test_builtin_cases_from_load_cases_accepted():
    from megacook.quality import load_cases
    cs = load_cases()  # tags built-ins with _builtin
    report = compare_prompt_versions(
        cs, {"version": "v1", "prompt": SECRET_OLD, "results": []},
        {"version": "v2", "prompt": SECRET_NEW, "results": []})
    assert report["cases"]["count"] == len(cs)
    assert report["missing"]["old"] == [c["id"] for c in cs]


def test_surrogate_prompt_and_deep_tool_args_fail_closed():
    with pytest.raises(PromptRegressionError):
        prompt_identity("\ud800")
    tool = {"type": "function", "function": {
        "name": "get_weather", "parameters": {"type": "object"}}}
    cs = [{"id": f"tool-{i:02d}", "category": "tool_calling",
           "prompt": "weather?", "tools": [tool],
           "oracle": {"type": "tool_call", "name": "get_weather",
                      "arguments": {}}} for i in range(6)]
    deep = "[" * 5000 + "]" * 5000
    response = {"choices": [{"message": {"tool_calls": [
        {"function": {"name": "get_weather", "arguments": deep}}]}}]}
    run_deep = {"version": "v2", "prompt": SECRET_NEW, "results": [
        {"id": c["id"], "response": response} for c in cs]}
    report = compare_prompt_versions(
        cs, {"version": "v1", "prompt": SECRET_OLD, "results": []},
        run_deep)
    assert report["by_category"]["tool_calling"]["new_passed"] == 0


def test_overall_status_respects_thin_guard():
    code, ext = cases(6, "code", "code"), cases(2, "extraction", "ext")
    cs = code + ext
    report = compare_prompt_versions(
        cs,
        run("v1", SECRET_OLD, {**outputs(code, 6), **outputs(ext, 2)}),
        run("v2", SECRET_NEW, {**outputs(code, 6), **outputs(ext, 0)}))
    assert report["overall"]["thin_sample"] is True
    assert report["overall"]["status"] == "insufficient_data"


def test_structured_checked_counted_when_both_missing():
    cs = [{"id": f"json-{i:02d}", "category": "extraction",
           "prompt": "json", "oracle": {"type": "contains", "all": ["a"]},
           "response_format": {"type": "json_object"}} for i in range(6)]
    report = compare_prompt_versions(
        cs, {"version": "v1", "prompt": SECRET_OLD, "results": []},
        {"version": "v2", "prompt": SECRET_NEW, "results": []})
    structured = report["by_category"]["extraction"]["structured"]
    assert structured["checked"] == 6
    assert structured["old_valid"] == structured["new_valid"] == 0
