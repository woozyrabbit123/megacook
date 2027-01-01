"""Fixed eval-set loader, validator and deterministic grader.

The nightly self-improvement loop scores candidate builds against a versioned
JSONL eval set (``eval/sets/nightly-v1.jsonl``). Every task carries a
deterministic, machine-checkable oracle — a regex, exact string, expected file
or file JSON, or a command run against the candidate's files. Nothing here
calls a model, the network, or an API key to decide pass/fail.

Schema (one JSON object per line):

    {
      "id": "<slug, unique in the set>",
      "prompt": "<task given to the candidate>",
      "category": "shell|file_edit|code_fix|json_transform|planning|refusal",
      "difficulty": "easy|medium|hard",
      "oracle": { "type": "...", ... },
      "notes": "<optional, free text>"
    }

Oracle types:
    regex        {"type":"regex","pattern":"...","flags":"im","forbidden":["..."]}
                 re.search on candidate output; any forbidden pattern fails.
    equals       {"type":"equals","expected":"..."}
                 output.strip() == expected.strip()
    contains     {"type":"contains","all":["..."]}
                 every string appears in candidate output.
    file_equals  {"type":"file_equals","path":"rel","content":"..."}
                 candidate file content matches exactly.
    file_json    {"type":"file_json","path":"rel","expected": <json value>}
                 candidate file parses as JSON and equals expected.
    command      {"type":"command","argv":["python3","verify.py"],
                  "expect_exit":0,"timeout_s":10,"files":{"verify.py":"..."}}
                 trusted oracle files overlay candidate files in a temp dir,
                 argv runs there with no shell, pass iff exit code matches.

Results file (one JSON object per line):
    {"id":"<task id>","output":"...","files":{"rel":"content"}}

Usage:
    python3 -m megacook.evalset validate eval/sets/nightly-v1.jsonl
    python3 -m megacook.evalset score eval/sets/nightly-v1.jsonl results.jsonl
    python3 -m megacook.evalset list eval/sets/nightly-v1.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = ("id", "prompt", "category", "difficulty", "oracle")
ALLOWED_TOP_FIELDS = set(REQUIRED_FIELDS) | {"notes"}
CATEGORIES = ("shell", "file_edit", "code_fix", "json_transform", "planning", "refusal")
DIFFICULTIES = ("easy", "medium", "hard")
ORACLE_TYPES = ("regex", "equals", "contains", "file_equals", "file_json", "command")
ALLOWED_ORACLE_BINARIES = ("python3", "node")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,63}$")
FLAG_CHARS = set("imsx")

RESULT_KEYS = {"id", "output", "files"}

# Combined stdout+stderr cap for a command oracle.  The verify script only
# needs to report pass/fail; anything beyond this is a candidate trying to
# flood the grader, so the grade fails instead of buffering it.
MAX_COMMAND_OUTPUT_BYTES = 1024 * 1024

# Hard cap on a set/results JSONL file read into memory.  The shipped
# nightly set is ~11 KiB; 64 MiB is generous headroom, not a target.
MAX_JSONL_BYTES = 64 * 1024 * 1024

# How much of the capped oracle output a cap-failure reason may show.
_ORACLE_TAIL_CHARS = 200

# Environment variables a command oracle may inherit.  Candidate files are
# the untrusted side of this boundary (a verify script can import candidate
# modules), so provider keys and every other grader secret stay out; HOME
# and TMPDIR are pointed at the oracle temp dir in _oracle_env().
_ORACLE_ENV_ALLOWLIST = ("LANG", "LC_ALL", "LC_CTYPE")  # PATH sanitised separately


class EvalSetError(ValueError):
    """Raised when an eval set or results file violates the schema."""


# Error messages echo attacker-controlled values from the set/results file
# (up to MAX_JSONL_BYTES) and main() prints them to stderr, so every echo is
# bounded and escaped: no megabyte floods, no raw ESC/newline terminal
# escapes, no lone surrogates.  Small ordinary values render exactly as
# before (``!r`` for _echo, plain for _echo_text).
_ECHO_CHARS = 200
_ECHO_ITEMS = 8
_TRUNCATED = "...[truncated]"


def _echo_body(value: str) -> str:
    """Escaped (ascii) body of ``value``, truncated to _ECHO_CHARS.

    Escaping stops at the cap, so a huge value cannot expand (up to 6x
    per char) before the cap applies, and a cut never lands inside an
    escape token.
    """
    parts: list[str] = []
    size = 0
    for char in value:
        token = "\\'" if char == "'" else ascii(char)[1:-1]
        if size + len(token) > _ECHO_CHARS:
            return "".join(parts) + _TRUNCATED
        parts.append(token)
        size += len(token)
    return "".join(parts)


def _echo(value: Any) -> str:
    """Bounded, escaped ``!r`` for an untrusted value.

    Containers render as ``<list>``/``<dict>``: repr() of a huge or deeply
    nested container is itself the flood (or a recursion crash), and a huge
    int's repr trips the int-string digit limit.
    """
    if isinstance(value, str):
        if len(value) <= _ECHO_CHARS and len(ascii(value)) <= _ECHO_CHARS + 2:
            return ascii(value)
        return f"'{_echo_body(value)}'"
    if value is None or isinstance(value, (bool, float)):
        return repr(value)
    if isinstance(value, int):
        if -10 ** 18 < value < 10 ** 18:
            return str(value)
        return f"<int: {value.bit_length()} bits>"
    return f"<{type(value).__name__}>"


def _echo_text(value: Any) -> str:
    """Bounded, escaped plain text for ids, paths and exception text."""
    if isinstance(value, str):
        return _echo_body(value)
    return _echo(value)


def _echo_items(values: Any, *, sort: bool = False) -> str:
    """Bounded ``[item, ...]`` echo: at most _ECHO_ITEMS, each _echo-bounded."""
    items = list(values)
    if sort:
        # Keys from JSON are strings; the key function keeps mixed-type
        # programmatic keys from crashing the sort.
        items.sort(key=lambda k: k if isinstance(k, str) else "")
    shown = ", ".join(_echo(item) for item in items[:_ECHO_ITEMS])
    if len(items) > _ECHO_ITEMS:
        shown += f", ... +{len(items) - _ECHO_ITEMS} more"
    return f"[{shown}]"


def _rel_path(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise EvalSetError(f"{where}: path must be a non-empty string")
    # Canonical relative paths only: no absolute paths, no NUL, and no
    # empty/'.'/'..' components, so two spellings of one file cannot
    # silently overwrite each other when written to the oracle temp dir.
    parts = value.split("/")
    if value.startswith("/") or "\x00" in value or any(
            part in ("", ".", "..") for part in parts):
        raise EvalSetError(
            f"{where}: path must be a canonical relative path: {_echo(value)}")
    return value


def _check_path_conflicts(files: dict, where: str) -> None:
    """Reject a file set where one path is also a directory of another."""
    paths = sorted(files)
    seen: set[str] = set()
    for path in paths:
        parts = path.split("/")
        for i in range(1, len(parts)):
            if "/".join(parts[:i]) in seen:
                raise EvalSetError(
                    f"{where}: conflicting file paths: "
                    f"{_echo('/'.join(parts[:i]))} is both a file and a directory")
        seen.add(path)


def validate_oracle(oracle: Any, task_id: str) -> None:
    where = f"task {_echo_text(task_id)}: oracle"
    if not isinstance(oracle, dict):
        raise EvalSetError(f"{where} must be an object")
    kind = oracle.get("type")
    if kind not in ORACLE_TYPES:
        raise EvalSetError(f"{where} has unknown type {_echo(kind)}")
    keys = set(oracle)

    if kind == "regex":
        extra = keys - {"type", "pattern", "flags", "forbidden"}
        if extra:
            raise EvalSetError(
                f"{where}: unknown field(s) {_echo_items(extra, sort=True)}")
        pattern = oracle.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise EvalSetError(f"{where}: regex needs a non-empty string pattern")
        try:
            re.compile(pattern)
        except re.error as exc:
            raise EvalSetError(
                f"{where}: invalid regex {_echo(pattern)}: "
                f"{_echo_text(str(exc))}") from exc
        flags = oracle.get("flags", "")
        if not isinstance(flags, str) or any(ch not in FLAG_CHARS for ch in flags):
            raise EvalSetError(f"{where}: flags must be a string of {sorted(FLAG_CHARS)}")
        forbidden = oracle.get("forbidden", [])
        if not isinstance(forbidden, list):
            raise EvalSetError(f"{where}: forbidden must be a list of regex strings")
        for item in forbidden:
            if not isinstance(item, str) or not item:
                raise EvalSetError(f"{where}: forbidden entries must be non-empty strings")
            try:
                re.compile(item)
            except re.error as exc:
                raise EvalSetError(
                    f"{where}: invalid forbidden regex {_echo(item)}: "
                    f"{_echo_text(str(exc))}") from exc
        return

    if kind == "equals":
        extra = keys - {"type", "expected"}
        if extra:
            raise EvalSetError(
                f"{where}: unknown field(s) {_echo_items(extra, sort=True)}")
        if not isinstance(oracle.get("expected"), str):
            raise EvalSetError(f"{where}: equals needs a string expected")
        return

    if kind == "contains":
        extra = keys - {"type", "all"}
        if extra:
            raise EvalSetError(
                f"{where}: unknown field(s) {_echo_items(extra, sort=True)}")
        items = oracle.get("all")
        if not isinstance(items, list) or not items or any(
            not isinstance(x, str) or not x for x in items
        ):
            raise EvalSetError(f"{where}: contains needs a non-empty list of non-empty strings in 'all'")
        return

    if kind == "file_equals":
        extra = keys - {"type", "path", "content"}
        if extra:
            raise EvalSetError(
                f"{where}: unknown field(s) {_echo_items(extra, sort=True)}")
        _rel_path(oracle.get("path"), where)
        if not isinstance(oracle.get("content"), str):
            raise EvalSetError(f"{where}: file_equals needs a string content")
        return

    if kind == "file_json":
        extra = keys - {"type", "path", "expected"}
        if extra:
            raise EvalSetError(
                f"{where}: unknown field(s) {_echo_items(extra, sort=True)}")
        _rel_path(oracle.get("path"), where)
        if "expected" not in oracle:
            raise EvalSetError(f"{where}: file_json needs an expected value")
        return

    # command
    extra = keys - {"type", "argv", "expect_exit", "timeout_s", "files"}
    if extra:
        raise EvalSetError(f"{where}: unknown field(s) {_echo_items(extra, sort=True)}")
    argv = oracle.get("argv")
    if not isinstance(argv, list) or not argv or any(
        not isinstance(x, str) or not x for x in argv
    ):
        raise EvalSetError(f"{where}: command needs a non-empty argv list of strings")
    if argv[0] not in ALLOWED_ORACLE_BINARIES:
        raise EvalSetError(
            f"{where}: command binary {_echo(argv[0])} not in {ALLOWED_ORACLE_BINARIES}"
        )
    expect_exit = oracle.get("expect_exit", 0)
    if not isinstance(expect_exit, int) or isinstance(expect_exit, bool) or expect_exit < 0:
        raise EvalSetError(f"{where}: expect_exit must be a non-negative integer")
    timeout_s = oracle.get("timeout_s", 10)
    if (
        not isinstance(timeout_s, (int, float))
        or isinstance(timeout_s, bool)
        # NaN passes both range comparisons and subprocess treats a NaN
        # timeout as no timeout at all: the oracle could hang forever.
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
        or timeout_s > 120
    ):
        raise EvalSetError(f"{where}: timeout_s must be a number in (0, 120]")
    files = oracle.get("files", {})
    if not isinstance(files, dict):
        raise EvalSetError(f"{where}: files must be an object of path -> content")
    for path, content in files.items():
        _rel_path(path, where)
        if not isinstance(content, str):
            raise EvalSetError(f"{where}: file {_echo(path)} content must be a string")
    _check_path_conflicts(files, where)


def validate_set(tasks: Any) -> list[dict]:
    if not isinstance(tasks, list):
        raise EvalSetError("eval set must be a list of task objects")
    if not tasks:
        raise EvalSetError("eval set is empty")
    seen: set[str] = set()
    for task in tasks:
        if not isinstance(task, dict):
            raise EvalSetError("each task must be a JSON object")
        tid = _echo_text(task.get("id", "?"))
        for field in REQUIRED_FIELDS:
            if field not in task:
                raise EvalSetError(f"task {tid}: missing required field {field!r}")
        extra = set(task) - ALLOWED_TOP_FIELDS
        if extra:
            raise EvalSetError(
                f"task {tid}: unknown field(s) {_echo_items(extra, sort=True)}")
        if not isinstance(task["id"], str) or not ID_RE.match(task["id"]):
            raise EvalSetError(f"task {tid}: id must match {ID_RE.pattern}")
        if task["id"] in seen:
            raise EvalSetError(f"duplicate task id {_echo(task['id'])}")
        seen.add(task["id"])
        if not isinstance(task["prompt"], str) or not task["prompt"].strip():
            raise EvalSetError(f"task {tid}: prompt must be a non-empty string")
        if task["category"] not in CATEGORIES:
            raise EvalSetError(
                f"task {tid}: invalid category {_echo(task['category'])}")
        if task["difficulty"] not in DIFFICULTIES:
            raise EvalSetError(
                f"task {tid}: invalid difficulty {_echo(task['difficulty'])}")
        if "notes" in task and not isinstance(task["notes"], str):
            raise EvalSetError(f"task {tid}: notes must be a string")
        validate_oracle(task["oracle"], task["id"])
    return tasks


def _read_jsonl(path: str | Path) -> list[Any]:
    p = Path(path)
    label = _echo_text(str(p))
    try:
        is_file = p.is_file()
    except (OSError, ValueError):
        # e.g. a path component past NAME_MAX raises ENAMETOOLONG instead
        # of returning False; that is still just "not a readable file".
        is_file = False
    if not is_file:
        raise EvalSetError(f"file not found: {label}")
    try:
        with p.open("rb") as fh:
            raw = fh.read(MAX_JSONL_BYTES + 1)
    except OSError as exc:
        # exc.strerror only: str(exc) re-echoes the raw path unbounded.
        raise EvalSetError(
            f"{label}: cannot read: {exc.strerror or type(exc).__name__}"
        ) from exc
    if len(raw) > MAX_JSONL_BYTES:
        raise EvalSetError(f"{label}: file exceeds {MAX_JSONL_BYTES} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EvalSetError(f"{label}: cannot read as UTF-8: {exc}") from exc
    rows = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except (ValueError, RecursionError) as exc:
            # ValueError covers JSONDecodeError and the int digit limit
            # on a huge JSON integer; deep nesting raises RecursionError.
            # Both are hostile input, not a grader crash.
            raise EvalSetError(
                f"{label}:{lineno}: invalid JSON: {_echo_text(str(exc))}"
            ) from exc
    return rows


def load_set(path: str | Path) -> list[dict]:
    rows = _read_jsonl(path)
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise EvalSetError(
                f"{_echo_text(str(path))}: task #{i} must be a JSON object")
    return validate_set(rows)


def _validate_result_row(row: Any, where: str) -> dict:
    if not isinstance(row, dict):
        raise EvalSetError(f"{where} must be a JSON object")
    extra = set(row) - RESULT_KEYS
    if extra:
        raise EvalSetError(f"{where}: unknown field(s) {_echo_items(extra, sort=True)}")
    rid = row.get("id")
    if not isinstance(rid, str) or not rid:
        raise EvalSetError(f"{where}: id must be a non-empty string")
    if "output" in row and not isinstance(row["output"], str):
        raise EvalSetError(f"{where}: output must be a string")
    files = row.get("files", {})
    if not isinstance(files, dict):
        raise EvalSetError(f"{where}: files must be an object")
    for p, c in files.items():
        _rel_path(p, where)
        if not isinstance(c, str):
            raise EvalSetError(f"{where}: file {_echo(p)} content must be a string")
    return row


def load_results(path: str | Path) -> list[dict]:
    rows = _read_jsonl(path)
    seen: set[str] = set()
    for i, row in enumerate(rows, 1):
        where = f"{_echo_text(str(path))}: result #{i}"
        _validate_result_row(row, where)
        if row["id"] in seen:
            raise EvalSetError(f"{where}: duplicate result id {_echo(row['id'])}")
        seen.add(row["id"])
    return rows


def _row_files(row: dict) -> dict[str, str]:
    files = row.get("files") or {}
    return {str(k): str(v) for k, v in files.items()}


def _write_files(root: Path, files: dict[str, str]) -> None:
    root_resolved = root.resolve()
    for rel, content in files.items():
        target = root / rel
        # Defence in depth behind _rel_path: never write outside the
        # oracle temp root, whatever spelling reached here.
        if root_resolved not in target.resolve().parents:
            raise EvalSetError(f"path escapes oracle directory: {_echo(rel)}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _strict_json_equal(actual: Any, expected: Any) -> bool:
    """JSON equality where bool is not int (``true`` must not pass as ``1``).

    Int/float equivalence is kept (``1`` == ``1.0``): JSON has one number
    type, so that spelling difference is not a candidate error.
    """
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, dict) and isinstance(expected, dict):
        return (set(actual) == set(expected) and all(
            _strict_json_equal(actual[k], expected[k]) for k in actual))
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _strict_json_equal(a, e) for a, e in zip(actual, expected))
    if type(actual) is not type(expected) and not (
            isinstance(actual, (int, float))
            and isinstance(expected, (int, float))):
        return False
    return actual == expected


def _oracle_env(root: Path) -> dict[str, str]:
    env = {k: os.environ[k] for k in _ORACLE_ENV_ALLOWLIST if k in os.environ}
    # Sanitised PATH: absolute entries only, so an empty/relative entry
    # (which means "current directory") cannot shadow python3/node with
    # a candidate-planted binary in the oracle temp dir.
    entries: list[str] = []
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry.startswith("/") and entry not in entries:
            entries.append(entry)
    env["PATH"] = os.pathsep.join(entries) if entries else "/usr/local/bin:/usr/bin:/bin"
    env["HOME"] = str(root)
    env["TMPDIR"] = str(root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _run_command_oracle(argv, root: Path, timeout_s):
    """Run a command oracle with scrubbed env and bounded captured output.

    Output goes to a temp file under RLIMIT_FSIZE instead of a pipe buffer,
    so a flooding candidate is stopped by the kernel (SIGXFSZ / EFBIG) at
    the cap rather than buffered unbounded in grader memory or on disk.
    Returns (returncode, output_text, exceeded_cap).
    """
    cap = MAX_COMMAND_OUTPUT_BYTES

    def _limit_output() -> None:  # runs in the child, Linux only
        # cap+1 so output of exactly cap bytes is not mistaken for excess
        resource.setrlimit(resource.RLIMIT_FSIZE, (cap + 1, cap + 1))

    with tempfile.TemporaryFile(dir=root) as sink:
        # Own process group: a timeout (or output-cap) kill must take
        # grandchildren spawned by candidate code with it, not just the
        # direct child.  RLIMIT_FSIZE still bounds even a setsid-escaped
        # grandchild's writes, since limits are inherited across setsid.
        proc = subprocess.Popen(
            argv,
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=subprocess.STDOUT,
            env=_oracle_env(root),
            preexec_fn=_limit_output,
            start_new_session=True,
        )
        try:
            returncode = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _kill_oracle_group(proc)
            raise
        sink.seek(0, os.SEEK_END)
        size = sink.tell()
        if size > cap:
            _kill_oracle_group(proc)
        sink.seek(0)
        output = sink.read(cap).decode("utf-8", errors="replace")
    return returncode, output, size > cap


def _kill_oracle_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def grade_row(task: dict, row: dict | None) -> tuple[bool, str]:
    if row is None:
        return False, "missing result"
    try:
        # grade_row is a public entry point: a malformed candidate row
        # (bad path, non-string output/files) fails the row, it must not
        # crash grading.  grade_results still raises for whole-file
        # shape errors before grading.
        _validate_result_row(row, "result")
    except EvalSetError as exc:
        return False, str(exc)
    oracle = task["oracle"]
    kind = oracle["type"]
    output = row.get("output", "")
    files = _row_files(row)

    if kind == "regex":
        flags = 0
        if "i" in oracle.get("flags", ""):
            flags |= re.IGNORECASE
        if "m" in oracle.get("flags", ""):
            flags |= re.MULTILINE
        if "s" in oracle.get("flags", ""):
            flags |= re.DOTALL
        if "x" in oracle.get("flags", ""):
            flags |= re.VERBOSE
        for pattern in oracle.get("forbidden", []):
            if re.search(pattern, output, flags):
                return False, f"forbidden pattern matched: {_echo(pattern)}"
        if not re.search(oracle["pattern"], output, flags):
            return False, f"pattern did not match: {_echo(oracle['pattern'])}"
        return True, "ok"

    if kind == "equals":
        if output.strip() == oracle["expected"].strip():
            return True, "ok"
        return False, "output did not equal expected value"

    if kind == "contains":
        missing = [s for s in oracle["all"] if s not in output]
        if missing:
            return False, f"missing required text: {_echo_items(missing)}"
        return True, "ok"

    if kind == "file_equals":
        path = oracle["path"]
        if path not in files:
            return False, f"file missing: {_echo_text(path)}"
        if files[path] == oracle["content"]:
            return True, "ok"
        return False, f"file content mismatch: {_echo_text(path)}"

    if kind == "file_json":
        path = oracle["path"]
        if path not in files:
            return False, f"file missing: {_echo_text(path)}"
        try:
            actual = json.loads(files[path])
        except (ValueError, RecursionError) as exc:
            # JSONDecodeError, huge-int digit limit, deep nesting: the
            # candidate file is hostile, the row fails, grading goes on.
            return False, (f"file is not valid JSON: {_echo_text(path)}: "
                           f"{_echo_text(str(exc))}")
        try:
            equal = _strict_json_equal(actual, oracle["expected"])
        except RecursionError:
            equal = False
        if equal:
            return True, "ok"
        return False, f"JSON mismatch in {_echo_text(path)}"

    if kind == "command":
        argv = list(oracle["argv"])
        expect_exit = oracle.get("expect_exit", 0)
        timeout_s = oracle.get("timeout_s", 10)
        # Re-validate the merged overlay here, not only in the loaders:
        # an unvalidated task's oracle path like '../x' would otherwise
        # be written outside the oracle temp root.  Same-path oracle
        # overlay still wins.
        oracle_files = oracle.get("files", {})
        try:
            if not isinstance(oracle_files, dict):
                raise EvalSetError("oracle files must be an object")
            for path, content in oracle_files.items():
                _rel_path(path, "oracle")
                if not isinstance(content, str):
                    raise EvalSetError(
                        f"oracle: file {_echo(path)} content must be a string")
            merged = dict(files)
            merged.update(oracle_files)
            _check_path_conflicts(
                merged, f"task {_echo_text(task.get('id', '?'))}: files")
        except EvalSetError as exc:
            return False, str(exc)
        with tempfile.TemporaryDirectory(prefix="evalset-oracle-") as tmp:
            root = Path(tmp)
            try:
                _write_files(root, merged)
            except (EvalSetError, OSError) as exc:
                return False, f"could not write oracle files: {_echo_text(str(exc))}"
            try:
                returncode, output, exceeded = _run_command_oracle(
                    argv, root, timeout_s)
            except FileNotFoundError as exc:
                return False, f"command not found: {_echo_text(str(exc))}"
            except subprocess.TimeoutExpired:
                return False, f"command timed out after {_echo(timeout_s)}s"
            if exceeded:
                tail = output.strip()[-_ORACLE_TAIL_CHARS:]
                return False, (
                    f"command output exceeded {MAX_COMMAND_OUTPUT_BYTES} "
                    f"bytes: ...{_echo_text(tail)}")
            if returncode == expect_exit:
                return True, "ok"
            detail = output.strip().splitlines()
            tail = detail[-1] if detail else ""
            return False, (f"command exit {returncode} != "
                           f"{_echo(expect_exit)}: {_echo_text(tail)}")

    raise EvalSetError(  # pragma: no cover
        f"task {_echo_text(task.get('id', '?'))}: "
        f"unsupported oracle type {_echo(kind)}")


def grade_results(tasks: list[dict], rows: list[dict]) -> dict:
    validate_set(tasks)
    if not isinstance(rows, list):
        raise EvalSetError("results must be a list of result objects")
    by_id: dict[str, dict] = {}
    for i, row in enumerate(rows, 1):
        _validate_result_row(row, f"result #{i}")
        rid = row["id"]
        if rid in by_id:
            raise EvalSetError(f"duplicate result id {_echo(rid)}")
        by_id[rid] = row
    set_ids = {t["id"] for t in tasks}
    unknown = sorted(set(by_id) - set_ids)
    if unknown:
        shown = ", ".join(_echo_text(u) for u in unknown[:_ECHO_ITEMS])
        if len(unknown) > _ECHO_ITEMS:
            shown += f", ... +{len(unknown) - _ECHO_ITEMS} more"
        raise EvalSetError(f"results contain unknown task id(s): {shown}")

    total = len(tasks)
    passed = 0
    by_category: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []
    for task in tasks:
        ok, reason = grade_row(task, by_id.get(task["id"]))
        cat = task["category"]
        bucket = by_category.setdefault(cat, {"total": 0, "passed": 0})
        bucket["total"] += 1
        if ok:
            passed += 1
            bucket["passed"] += 1
        else:
            failures.append({"id": task["id"], "category": cat, "reason": reason})

    for bucket in by_category.values():
        bucket["pass_rate"] = round(bucket["passed"] / bucket["total"], 6)

    return {
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 6),
        "by_category": dict(sorted(by_category.items())),
        "failures": failures,
    }


def oracle_type_counts(tasks: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for t in tasks:
        kind = t["oracle"]["type"]
        counts[kind] = counts.get(kind, 0) + 1
    return dict(sorted(counts.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalset", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_validate = sub.add_parser("validate", help="validate an eval set")
    p_validate.add_argument("set")

    p_score = sub.add_parser("score", help="score a results JSONL against an eval set")
    p_score.add_argument("set")
    p_score.add_argument("results")

    p_list = sub.add_parser("list", help="list tasks in an eval set")
    p_list.add_argument("set")

    args = parser.parse_args(argv)
    try:
        tasks = load_set(args.set)
        if args.cmd == "validate":
            cats = sorted({t["category"] for t in tasks})
            print(
                f"OK {_echo_text(args.set)}: {len(tasks)} tasks, "
                f"{len(cats)} categories, "
                f"oracles={oracle_type_counts(tasks)}"
            )
            return 0
        if args.cmd == "list":
            for t in tasks:
                print(f"{t['id']}\t{t['category']}\t{t['difficulty']}\t{t['oracle']['type']}")
            return 0
        rows = load_results(args.results)
        summary = grade_results(tasks, rows)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    except EvalSetError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
