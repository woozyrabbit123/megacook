"""`python3 -m megacook.context plan`: offline context-fit planning.

The estimator/compactor were internal-only; an operator could not ask
"will this prompt/request fit model X's window, and how much must go?"
without sending it (and learning from a 413). These tests pin the CLI.
"""
import json
import subprocess
import sys

import pytest

from megacook.context import MAX_PLAN_INPUT_BYTES, main, plan_context


def run_cli(*args, stdin=b""):
    return subprocess.run(
        [sys.executable, "-m", "megacook.context", *args],
        input=stdin, capture_output=True, timeout=60)


def test_text_fits_and_overflow_verdicts():
    plan = plan_context(b"a" * 300, limit=200, model="prov/m1")
    assert plan["input_kind"] == "text"
    assert plan["estimated_tokens"] == 100
    assert plan["total_tokens"] == 100
    assert plan["fits"] is True
    assert plan["headroom_tokens"] == 100
    assert plan["overflow_tokens"] == 0
    assert plan["trim_tokens"] == 0
    assert plan["model"] == "prov/m1"

    over = plan_context(b"a" * 300, limit=60)
    assert over["fits"] is False
    assert over["overflow_tokens"] == 40
    assert over["trim_tokens"] == 40
    # Estimator charges ~1 token / 3 bytes, so trimming ~120 bytes of
    # this ASCII text removes the overflow.
    assert over["approx_trim_bytes"] == 120
    assert over["headroom_tokens"] == -40


def test_reserved_output_counts_against_limit():
    plan = plan_context(b"a" * 300, limit=150, reserved_output=60)
    assert plan["estimated_tokens"] == 100
    assert plan["reserved_output_tokens"] == 60
    assert plan["total_tokens"] == 160
    assert plan["fits"] is False
    assert plan["overflow_tokens"] == 10


def test_no_limit_reports_estimate_without_verdict():
    plan = plan_context("hello world")
    assert plan["limit_tokens"] is None
    assert plan["fits"] is None
    assert plan["headroom_tokens"] is None
    assert plan["overflow_tokens"] is None


def test_request_json_uses_request_estimator_and_compaction_plan():
    body = {"model": "m", "messages": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old " * 100},
        {"role": "assistant", "content": "old reply " * 100},
        {"role": "user", "content": "new question"},
    ], "tools": [{"type": "function", "function": {"name": "f"}}]}
    raw = json.dumps(body).encode()
    full = plan_context(raw)
    assert full["input_kind"] == "request"
    tight = plan_context(raw, limit=full["total_tokens"] - 50)
    assert tight["fits"] is False
    comp = tight["compaction"]
    assert comp["possible"] is True
    assert comp["removed_turns"] == 1
    assert comp["removed_messages"] == 2
    assert comp["compacted_total_tokens"] <= tight["limit_tokens"]


def test_messages_list_and_protected_overflow():
    msgs = [{"role": "system", "content": "x" * 900},
            {"role": "user", "content": "hi"}]
    plan = plan_context(json.dumps(msgs).encode(), limit=50)
    assert plan["input_kind"] == "messages"
    assert plan["fits"] is False
    # System + latest turn are protected: compaction cannot save this.
    assert plan["compaction"]["possible"] is False


def test_explicit_format_rejects_bad_shape():
    with pytest.raises(ValueError):
        plan_context(b"not json", input_format="request")
    with pytest.raises(ValueError):
        plan_context(b'{"nope": 1}', input_format="messages")
    # Auto mode treats unparseable / non-request JSON as literal text.
    assert plan_context(b'{"nope": 1}')["input_kind"] == "text"


def test_non_utf8_and_oversize_fail_closed():
    with pytest.raises(ValueError):
        plan_context(b"\xff\xfe\x00bad")
    with pytest.raises(ValueError):
        plan_context(b"a" * (MAX_PLAN_INPUT_BYTES + 1))
    with pytest.raises(ValueError):
        plan_context(b"hi", limit=0)
    with pytest.raises(ValueError):
        plan_context(b"hi", limit=-5)
    with pytest.raises(ValueError):
        plan_context(b"hi", reserved_output=-1)
    with pytest.raises(ValueError):
        plan_context(b"hi", model="bad\nmodel")


def test_cli_stdin_json_and_exit_codes():
    ok = run_cli("plan", "--limit", "200", "--model", "prov/m1", "--json",
                 stdin=b"a" * 300)
    assert ok.returncode == 0, ok.stderr
    plan = json.loads(ok.stdout)
    assert plan["fits"] is True and plan["model"] == "prov/m1"

    over = run_cli("plan", "--limit", "60", "--json", stdin=b"a" * 300)
    assert over.returncode == 1
    assert json.loads(over.stdout)["overflow_tokens"] == 40


def test_cli_file_text_output(tmp_path):
    p = tmp_path / "prompt.txt"
    p.write_bytes(b"a" * 300)
    r = run_cli("plan", str(p), "--limit", "60")
    assert r.returncode == 1
    out = r.stdout.decode()
    assert "100" in out and "60" in out
    assert "overflow" in out.lower() or "does not fit" in out.lower()
    assert "40" in out


def test_cli_bad_input_exit_2_no_estimate():
    r = run_cli("plan", "--limit", "60", "--json", stdin=b"\xff\xfe")
    assert r.returncode == 2
    assert r.stdout == b""
    assert b"utf-8" in r.stderr.lower()
    missing = run_cli("plan", "/nonexistent/prompt.txt")
    assert missing.returncode == 2
    bad_limit = run_cli("plan", "--limit", "0", stdin=b"hi")
    assert bad_limit.returncode == 2


def test_main_in_process(capsys):
    assert main(["plan", "--limit", "10", "--json"], stdin_bytes=b"hi") == 0
    assert json.loads(capsys.readouterr().out)["fits"] is True


def test_deeply_nested_json_does_not_crash():
    raw = b"[" * 100_000 + b"]" * 100_000
    assert plan_context(raw)["input_kind"] == "text"
    with pytest.raises(ValueError):
        plan_context(raw, input_format="messages")
    r = run_cli("plan", "--limit", "10", stdin=raw)
    assert r.returncode in (0, 1)
    assert b"Traceback" not in r.stderr
