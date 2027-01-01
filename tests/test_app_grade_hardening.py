"""Proof tests for eval/lib/app_grade.mjs timeout/id/hostile-value hardening.

On main these fail: a hanging case hangs runCases forever (the harness
watchdog reports HUNG instead of hanging CI), duplicate/missing ids emit
ambiguous ok rows, an error with a throwing `message` getter aborts the
remaining cases, and emit() throws on BigInt/circular output. After the
fix every scenario yields bounded {id, ok, detail} rows / one JSON line,
and normal pass/fail rows keep their exact shape and 300-char cap.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

# Every test drives app_grade.mjs through node; the clean-container CI
# job (python:3.12-slim) has no node, so skip there instead of failing.
pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="node not installed"
)

REPO = Path(__file__).resolve().parents[1]
APP_GRADE = REPO / "eval" / "lib" / "app_grade.mjs"

PRELUDE = (
    f'import {{ assert, runCases, emit }} from {json.dumps(APP_GRADE.as_uri())};\n'
    "const sleep = (ms) => new Promise((r) => setTimeout(r, ms));\n"
    # Watchdog so a hanging runCases fails fast on main instead of
    # hanging the proof gate / CI.
    "async function guarded(p, ms = 3000) {\n"
    "  return Promise.race([p, sleep(ms).then(() => 'HUNG')]);\n"
    "}\n"
    "function show(v) { console.log(JSON.stringify(v)); }\n"
)


def run_node(body: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["node", "--input-type=module", "-e", PRELUDE + body],
        capture_output=True, text=True, timeout=30,
    )


def run_json(body: str):
    res = run_node(body)
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout.strip().splitlines()[-1])


def test_hanging_case_times_out_and_next_case_runs():
    out = run_json(
        "const rows = await guarded(runCases([\n"
        "  { id: 'hang', fn: () => new Promise(() => {}) },\n"
        "  { id: 'after', fn: async () => 'fine' },\n"
        "], { timeoutMs: 50 }));\n"
        "show(rows);\n"
    )
    assert out != "HUNG", "runCases hung on a never-resolving case"
    assert [r["id"] for r in out] == ["hang", "after"]
    assert out[0]["ok"] is False
    assert "timeout" in out[0]["detail"].lower()
    assert "50" in out[0]["detail"]
    assert out[1] == {"id": "after", "ok": True, "detail": "fine"}


def test_per_case_timeout_overrides_options_and_late_rejection_is_safe():
    res = run_node(
        "const rows = await guarded(runCases([\n"
        "  { id: 'slow', timeoutMs: 40,\n"
        "    fn: () => sleep(120).then(() => { throw new Error('late'); }) },\n"
        "  { id: 'ok-case', fn: async () => undefined },\n"
        "], { timeoutMs: 5000 }));\n"
        "show(rows);\n"
        "await sleep(250);\n"  # late rejection must not crash the process
        "console.log('SURVIVED');\n"
    )
    assert res.returncode == 0, res.stderr
    lines = res.stdout.strip().splitlines()
    assert lines[-1] == "SURVIVED"
    rows = json.loads(lines[0])
    assert rows[0]["ok"] is False and "timeout" in rows[0]["detail"].lower()
    assert rows[1] == {"id": "ok-case", "ok": True, "detail": "ok"}


@pytest.mark.parametrize("cases_js", [
    "null",
    "'not-an-array'",
    "[null]",
    "[{ fn: async () => 1 }]",                                # missing id
    "[{ id: '', fn: async () => 1 }]",                        # empty id
    "[{ id: '   ', fn: async () => 1 }]",                     # blank id
    "[{ id: 42, fn: async () => 1 }]",                        # non-string id
    "[{ id: 'x', fn: async () => 1 }, { id: 'x', fn: async () => 2 }]",  # dup
    "[{ id: 'x' }]",                                          # missing fn
    "[{ id: 'x', fn: 'nope' }]",                              # non-function fn
    "[{ id: 'x', fn: async () => 1, timeoutMs: 0 }]",
    "[{ id: 'x', fn: async () => 1, timeoutMs: -5 }]",
    "[{ id: 'x', fn: async () => 1, timeoutMs: NaN }]",
    "[{ id: 'x', fn: async () => 1, timeoutMs: Infinity }]",
    "[{ id: 'x', fn: async () => 1, timeoutMs: '50' }]",
    # hostile id getter
    "[{ get id() { throw new Error('boom'); }, fn: async () => 1 }]",
])
def test_invalid_cases_rejected_before_any_case_runs(cases_js):
    out = run_json(
        "let ran = 0;\n"
        f"const cases = {cases_js};\n"
        "if (Array.isArray(cases)) for (const c of cases) {\n"
        "  try { if (c && typeof c.fn === 'function') {\n"
        "    const orig = c.fn; c.fn = async () => { ran++; return orig(); };\n"
        "  } } catch {}\n"
        "}\n"
        "let outcome;\n"
        "try { outcome = { rows: await guarded(runCases(cases)) }; }\n"
        "catch (e) { outcome = { error: String(e && e.message || e) }; }\n"
        "show({ outcome, ran });\n"
    )
    assert "error" in out["outcome"], f"invalid cases accepted: {out}"
    assert out["ran"] == 0, "a case ran despite invalid input"


@pytest.mark.parametrize("options_js", [
    "null", "'x'", "{ timeoutMs: 0 }", "{ timeoutMs: NaN }",
    "{ timeoutMs: '50' }", "{ get timeoutMs() { throw new Error('boom'); } }",
])
def test_invalid_options_rejected(options_js):
    out = run_json(
        "let outcome;\n"
        "try {\n"
        f"  outcome = {{ rows: await guarded(runCases("
        f"[{{ id: 'x', fn: async () => 1 }}], {options_js})) }};\n"
        "} catch (e) { outcome = { error: String(e && e.message || e) }; }\n"
        "show(outcome);\n"
    )
    assert "error" in out, f"invalid options accepted: {out}"


def test_hostile_thrown_values_yield_rows_and_continue():
    out = run_json(
        "const circular = {}; circular.self = circular;\n"
        "const rows = await guarded(runCases([\n"
        "  { id: 'getter', fn: async () => { throw {\n"
        "      get message() { throw new Error('getter boom'); } }; } },\n"
        "  { id: 'bigint-msg', fn: async () => { throw { message: 7n }; } },\n"
        "  { id: 'symbol', fn: async () => { throw Symbol('s'); } },\n"
        "  { id: 'bigint', fn: async () => { throw 9n; } },\n"
        "  { id: 'circular', fn: async () => { throw circular; } },\n"
        "  { id: 'null', fn: async () => { throw null; } },\n"
        "  { id: 'after', fn: async () => 'still here' },\n"
        "]));\n"
        "show(rows);\n"
    )
    assert out != "HUNG"
    assert [r["id"] for r in out] == [
        "getter", "bigint-msg", "symbol", "bigint", "circular", "null", "after"]
    for row in out[:-1]:
        assert row["ok"] is False
        assert isinstance(row["detail"], str) and 0 < len(row["detail"]) <= 300
    assert out[-1] == {"id": "after", "ok": True, "detail": "still here"}


def test_hostile_returned_detail_is_bounded_row():
    out = run_json(
        "const evil = { toString() { throw new Error('nope'); },\n"
        "               [Symbol.toPrimitive]() { throw new Error('nope'); } };\n"
        "const rows = await guarded(runCases([\n"
        "  { id: 'evil-detail', fn: async () => evil },\n"
        "  { id: 'bigint-detail', fn: async () => 3n },\n"
        "  { id: 'symbol-detail', fn: async () => Symbol('d') },\n"
        "  { id: 'after', fn: async () => 'ok2' },\n"
        "]));\n"
        "show(rows);\n"
    )
    assert [r["id"] for r in out] == [
        "evil-detail", "bigint-detail", "symbol-detail", "after"]
    for row in out:
        assert row["ok"] is True
        assert isinstance(row["detail"], str) and len(row["detail"]) <= 300


def test_normal_rows_shape_and_detail_cap_unchanged():
    out = run_json(
        "const rows = await runCases([\n"
        "  { id: 'pass', fn: async () => 'x'.repeat(500) },\n"
        "  { id: 'pass-undefined', fn: async () => undefined },\n"
        "  { id: 'fail', fn: async () => assert(false, 'y'.repeat(500)) },\n"
        "  { id: 'fail-plain', fn: async () => { throw new Error('nope'); } },\n"
        "]);\n"
        "show(rows);\n"
    )
    assert out[0] == {"id": "pass", "ok": True, "detail": "x" * 300}
    assert out[1] == {"id": "pass-undefined", "ok": True, "detail": "ok"}
    assert out[2] == {"id": "fail", "ok": False, "detail": "y" * 300}
    assert out[3] == {"id": "fail-plain", "ok": False, "detail": "nope"}
    assert run_json("show(await runCases([]));") == []


@pytest.mark.parametrize("emit_js,check", [
    ("emit({ a: 1n });", lambda o: o == {"a": "1n"}),
    ("const c = { n: 1 }; c.self = c; emit(c);",
     lambda o: o["n"] == 1 and isinstance(o["self"], str)),
    ("emit({ get boom() { throw new Error('g'); }, ok: 2 });",
     lambda o: o["ok"] == 2 and isinstance(o["boom"], str)),
    ("emit({ toJSON() { throw new Error('j'); } });",
     lambda o: isinstance(o, (dict, str))),
    ("emit(undefined);", lambda o: o is None),
    ("emit({ xs: [1n, Symbol('s'), undefined, NaN] });",
     lambda o: o["xs"][0] == "1n" and o["xs"][2] is None and o["xs"][3] is None),
    # shared (non-circular) reference must survive twice, not be
    # mislabelled circular
    ("const s = { v: 5 }; emit({ a: s, b: s });",
     lambda o: o == {"a": {"v": 5}, "b": {"v": 5}}),
    ("emit({ task_id: 'a01', tests: [{ id: 'x', ok: true, detail: 'ok' }] });",
     lambda o: o == {"task_id": "a01",
                      "tests": [{"id": "x", "ok": True, "detail": "ok"}]}),
])
def test_emit_always_one_json_line(emit_js, check):
    res = run_node(emit_js + "\n")
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert len(lines) == 1, f"emit wrote {len(lines)} lines: {res.stdout!r}"
    assert check(json.loads(lines[0]))


def test_grade_scripts_still_load():
    scripts = sorted(REPO.glob("eval/tasks/a0*/grade/run.mjs"))
    assert len(scripts) == 4
    for script in scripts:
        res = subprocess.run(
            ["node", "--check", str(script)],
            capture_output=True, text=True, timeout=30,
        )
        assert res.returncode == 0, f"{script}: {res.stderr}"
