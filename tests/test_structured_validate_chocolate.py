"""Offline `python3 -m megacook.structured validate` CLI.

The validator already exists for the router/vibe client; this pins the
file-based front door: same semantics, fail-closed bounded file parsing,
exit 0 valid / 1 invalid / 2 usage, bounded error output.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from megacook import structured

ROOT = Path(__file__).resolve().parents[1]
CAP = 1024 * 1024

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "age": {"type": "integer", "minimum": 0},
        "kind": {"enum": ["person", "org"]},
    },
    "required": ["name"],
    "additionalProperties": False,
}


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "megacook.structured", *args],
        cwd=ROOT, capture_output=True, text=True, timeout=30)


def write(tmp_path, name, content):
    path = tmp_path / name
    if isinstance(content, bytes):
        path.write_bytes(content)
    elif isinstance(content, str):
        path.write_text(content, encoding="utf-8")
    else:
        path.write_text(json.dumps(content), encoding="utf-8")
    return str(path)


def validate(tmp_path, schema, data, *extra):
    return run_cli("validate", write(tmp_path, "schema.json", schema),
                   write(tmp_path, "data.json", data), *extra)


def test_valid_text_and_json(tmp_path):
    proc = validate(tmp_path, SCHEMA, {"name": "Ada", "age": 36})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "valid\n"
    assert proc.stderr == ""

    proc = validate(tmp_path, SCHEMA, {"name": "Ada"}, "--json")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {
        "valid": True, "errors": [], "error_count": 0, "truncated": False}


def test_json_flag_before_operands(tmp_path):
    proc = run_cli("validate", "--json",
                   write(tmp_path, "s.json", SCHEMA),
                   write(tmp_path, "d.json", {"name": "Ada"}))
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["valid"] is True


def test_invalid_reuses_validator_exactly(tmp_path):
    data = {"age": -1, "kind": "alien", "extra": True}
    proc = validate(tmp_path, SCHEMA, data, "--json")
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["valid"] is False
    # Byte-for-byte the existing validator's verdict: no weaker/stronger CLI.
    assert payload["errors"] == structured.validate_schema(data, SCHEMA)
    assert payload["error_count"] == len(payload["errors"]) > 1
    assert payload["truncated"] is False

    proc = validate(tmp_path, SCHEMA, data)
    assert proc.returncode == 1
    for error in structured.validate_schema(data, SCHEMA):
        assert error in proc.stdout
    assert "Traceback" not in proc.stderr


def test_unknown_keywords_ignored_like_router(tmp_path):
    # Documented subset semantics: pattern/unknown type are not failures.
    proc = validate(tmp_path, {"type": "string", "pattern": "^z"}, '"abc"')
    assert proc.returncode == 0, proc.stdout
    proc = validate(tmp_path, {"type": "funky"}, 1)
    assert proc.returncode == 0, proc.stdout


def test_empty_schema_accepts_anything(tmp_path):
    for data in ({"a": 1}, [1, 2], '"x"', "null", "3.5"):
        proc = validate(tmp_path, {}, data)
        assert proc.returncode == 0, (data, proc.stdout)


@pytest.mark.parametrize("schema", [[], "x", None, True, 1])
def test_non_object_schema_fails_closed(tmp_path, schema):
    # validate_schema alone returns [] for these; the CLI must not pass
    # everything just because the schema file held the wrong shape.
    proc = validate(tmp_path, schema, {"anything": True}, "--json")
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["valid"] is False
    assert payload["errors"][0].startswith("schema:")


def test_error_list_bounded(tmp_path):
    proc = validate(tmp_path, {"type": "array", "items": {"type": "string"}},
                    list(range(100)), "--json")
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert len(payload["errors"]) == 20
    assert payload["error_count"] == 100
    assert payload["truncated"] is True

    proc = validate(tmp_path, {"type": "array", "items": {"type": "string"}},
                    list(range(100)))
    assert proc.returncode == 1
    lines = proc.stdout.strip().splitlines()
    assert len(lines) == 21
    assert "80 more" in lines[-1]


def test_each_error_bounded(tmp_path):
    proc = validate(tmp_path, {"enum": ["x" * 5000]}, '"y"', "--json")
    assert proc.returncode == 1
    (error,) = json.loads(proc.stdout)["errors"]
    assert len(error) <= 500
    assert error.endswith("…")


@pytest.mark.parametrize("label", ["schema", "data"])
@pytest.mark.parametrize("content", ["{not json", "", "  ", '{"a":1} trailing'])
def test_malformed_json_fails_closed(tmp_path, label, content):
    schema = content if label == "schema" else SCHEMA
    data = content if label == "data" else {"name": "Ada"}
    proc = validate(tmp_path, schema, data, "--json")
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["valid"] is False
    assert payload["errors"][0].startswith(label + ":")
    assert "Traceback" not in proc.stderr


@pytest.mark.parametrize("label", ["schema", "data"])
def test_non_utf8_and_bom_fail_closed(tmp_path, label):
    bad = b'{"name": "\xff"}'
    schema = bad if label == "schema" else SCHEMA
    data = bad if label == "data" else {"name": "Ada"}
    proc = validate(tmp_path, schema, data, "--json")
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["errors"][0].startswith(label + ":")

    bom = b"\xef\xbb\xbf{}"
    schema = bom if label == "schema" else SCHEMA
    data = bom if label == "data" else {"name": "Ada"}
    proc = validate(tmp_path, schema, data)
    assert proc.returncode == 1


@pytest.mark.parametrize("label", ["schema", "data"])
def test_huge_file_fails_closed(tmp_path, label):
    huge = '"' + "x" * CAP + '"'  # valid JSON string, over the cap
    schema = huge if label == "schema" else {"type": "string"}
    data = huge if label == "data" else "ok"
    proc = validate(tmp_path, schema, data, "--json")
    assert proc.returncode == 1
    error = json.loads(proc.stdout)["errors"][0]
    assert error.startswith(label + ":")
    assert str(CAP) in error


def test_file_exactly_at_cap_is_read(tmp_path):
    data = '"' + "x" * (CAP - 2) + '"'
    assert len(data.encode()) == CAP
    proc = validate(tmp_path, {"type": "string"}, data)
    assert proc.returncode == 0, proc.stdout[:200]


def test_missing_and_directory_and_fifo_fail_closed(tmp_path):
    schema = write(tmp_path, "s.json", SCHEMA)
    proc = run_cli("validate", schema, str(tmp_path / "nope.json"), "--json")
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["errors"][0].startswith("data:")

    proc = run_cli("validate", str(tmp_path), schema, "--json")
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["errors"][0].startswith("schema:")

    fifo = tmp_path / "pipe.json"
    os.mkfifo(fifo)
    proc = run_cli("validate", schema, str(fifo), "--json")
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["errors"][0].startswith("data:")


def test_symlink_to_regular_file_works(tmp_path):
    target = write(tmp_path, "real.json", {"name": "Ada"})
    link = tmp_path / "link.json"
    link.symlink_to(target)
    proc = run_cli("validate", write(tmp_path, "s.json", SCHEMA), str(link))
    assert proc.returncode == 0, proc.stdout


@pytest.mark.parametrize("label,content", [
    ("data", "NaN"), ("data", "Infinity"), ("data", "-Infinity"),
    ("data", "1e999"), ("schema", '{"minimum": NaN}'),
    ("schema", '{"minimum": 1e999}'),
])
def test_non_finite_numbers_rejected(tmp_path, label, content):
    schema = content if label == "schema" else {}
    data = content if label == "data" else 1
    proc = validate(tmp_path, schema, data, "--json")
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["errors"][0].startswith(label + ":")


@pytest.mark.parametrize("label", ["schema", "data"])
def test_duplicate_keys_rejected(tmp_path, label):
    dup = '{"type": "string", "type": "integer"}' if label == "schema" \
        else '{"name": "Ada", "name": "Bob"}'
    schema = dup if label == "schema" else SCHEMA
    data = dup if label == "data" else {"name": "Ada"}
    proc = validate(tmp_path, schema, data, "--json")
    assert proc.returncode == 1
    assert "duplicate" in json.loads(proc.stdout)["errors"][0]


@pytest.mark.parametrize("label", ["schema", "data"])
def test_lone_surrogate_rejected(tmp_path, label):
    bad = r'{"x": "\ud800"}'
    schema = bad if label == "schema" else {}
    data = bad if label == "data" else 1
    proc = validate(tmp_path, schema, data, "--json")
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["errors"][0].startswith(label + ":")


def test_deeply_nested_fails_closed_without_traceback(tmp_path):
    proc = validate(tmp_path, {}, "[" * 5000 + "]" * 5000, "--json")
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["valid"] is False
    assert "Traceback" not in proc.stderr

    deep_schema = '{"anyOf": [' * 200 + '{"type": "integer"}' + "]}" * 200
    proc = validate(tmp_path, deep_schema, 1, "--json")
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["errors"][0].startswith("schema:")
    assert "Traceback" not in proc.stderr


def test_too_many_values_fails_closed(tmp_path):
    proc = validate(tmp_path, {}, [0] * 100_001, "--json")
    assert proc.returncode == 1
    assert json.loads(proc.stdout)["errors"][0].startswith("data:")


def test_control_chars_in_names_sanitised_in_text(tmp_path):
    data = {"a\nb\x1b[31mred": 1}
    proc = validate(tmp_path, {"type": "object", "properties": {},
                               "additionalProperties": False}, data)
    assert proc.returncode == 1
    assert "\x1b" not in proc.stdout
    assert len(proc.stdout.strip().splitlines()) == 1


def test_usage_errors_exit_2_and_help_exit_0(tmp_path):
    assert run_cli().returncode == 2
    assert run_cli("bogus").returncode == 2
    assert run_cli("validate").returncode == 2
    assert run_cli("validate", "only-one.json").returncode == 2
    assert run_cli("validate", "a.json", "b.json", "c.json").returncode == 2
    assert run_cli("validate", "a.json", "b.json", "--bogus").returncode == 2

    proc = run_cli("--help")
    assert proc.returncode == 0
    assert "validate" in proc.stdout
    proc = run_cli("validate", "--help")
    assert proc.returncode == 0
    assert "--json" in proc.stdout
    assert str(CAP) in proc.stdout


def test_depth_boundary(tmp_path):
    ok = "[" * 100 + "]" * 100
    assert validate(tmp_path, {}, ok).returncode == 0
    deep = "[" * 101 + "]" * 101
    assert validate(tmp_path, {}, deep).returncode == 1


def test_abbreviated_flag_is_usage_error(tmp_path):
    proc = run_cli("validate", write(tmp_path, "s.json", SCHEMA),
                   write(tmp_path, "d.json", {"name": "Ada"}), "--jso")
    assert proc.returncode == 2


def test_broken_pipe_returns_1_without_traceback(tmp_path, monkeypatch):
    class DeadBuffer:
        def write(self, _data):
            raise BrokenPipeError

    class DeadStdout:
        buffer = DeadBuffer()

        def fileno(self):
            raise OSError

    monkeypatch.setattr(sys, "stdout", DeadStdout())
    rc = structured.main(["validate", write(tmp_path, "s.json", SCHEMA),
                          write(tmp_path, "d.json", {"name": "Ada"})])
    assert rc == 1


def test_nul_in_path_fails_closed(tmp_path):
    rc = structured.main(["validate", "bad\0path.json",
                          write(tmp_path, "d.json", {"name": "Ada"}), "--json"])
    assert rc == 1
