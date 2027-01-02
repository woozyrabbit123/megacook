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
    python3 -m megacook.evalset list eval/sets/nightly-v1.jsonl [--json] [--category shell]
    python3 -m megacook.evalset show eval/sets/nightly-v1.jsonl <task-id> [--json]

``list``/``show`` print only a fixed-size summary per task (id, category,
difficulty, oracle type, prompt byte/char size, prompt SHA-256 fingerprint);
the prompt, oracle and notes themselves are never printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import resource
import signal
import stat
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
# Reads are O_NOFOLLOW + regular-file/single-link fstat (mirroring
# alert.read_alerts), so a planted symlink/hardlink/FIFO at the set or
# results path is refused instead of followed or blocked on.
MAX_JSONL_BYTES = 64 * 1024 * 1024

# Hard cap on rows one ``list`` call prints.  A 64 MiB set can hold hundreds
# of thousands of tiny tasks; listing them all would flood the caller.
# Narrow with --category or inspect one task with ``show`` instead.
MAX_LIST_TASKS = 1000

# How much of the capped oracle output a cap-failure reason may show.
_ORACLE_TAIL_CHARS = 200

# Environment variables a command oracle may inherit.  Candidate files are
# the untrusted side of this boundary (a verify script can import candidate
# modules), so provider keys and every other grader secret stay out; HOME
# and TMPDIR are pointed at the oracle temp dir in _oracle_env().
_ORACLE_ENV_ALLOWLIST = ("LANG", "LC_ALL", "LC_CTYPE")  # PATH sanitised separately


class EvalSetError(ValueError):
    """Raised when an eval set or results file violates the schema."""


def _no_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise EvalSetError(f"duplicate key {key!r} in JSON object")
        obj[key] = value
    return obj


def _reject_constant(name):
    raise EvalSetError(f"invalid JSON constant {name!r}")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        # 1e999 is finite syntax that overflows to inf; parse_constant
        # never sees it, and inf == inf would pass a wrong answer.
        raise EvalSetError(f"non-finite JSON number {text!r}")
    return value


def _reject_lone_surrogates(value) -> None:
    """Lone surrogates cannot encode as UTF-8; left in, they crash file
    writes during command grading instead of failing the row. Paired
    surrogates decode to a real character in json.loads, so any
    U+D800..U+DFFF code point left here is lone."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            if any(0xD800 <= ord(ch) <= 0xDFFF for ch in item):
                raise EvalSetError("lone surrogate in JSON string (not UTF-8 encodable)")
        elif isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)


def _strict_json_loads(text: str):
    """json.loads that fails closed: no duplicate keys (never last-wins, so
    a candidate file cannot overwrite its own wrong value into a pass), no
    NaN/Infinity constants, no overflow-to-inf floats, no lone surrogates.
    Raises EvalSetError, JSONDecodeError (a ValueError), or RecursionError
    on pathological nesting; callers map those to their own error surface."""
    value = json.loads(text, object_pairs_hook=_no_duplicates,
                       parse_constant=_reject_constant,
                       parse_float=_finite_float)
    _reject_lone_surrogates(value)
    return value


def _rel_path(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise EvalSetError(f"{where}: path must be a non-empty string")
    # Canonical relative paths only: no absolute paths, no NUL, and no
    # empty/'.'/'..' components, so two spellings of one file cannot
    # silently overwrite each other when written to the oracle temp dir.
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise EvalSetError(
            f"{where}: path is not UTF-8 encodable") from None
    parts = value.split("/")
    if value.startswith("/") or "\x00" in value or any(
            part in ("", ".", "..") for part in parts):
        raise EvalSetError(
            f"{where}: path must be a canonical relative path: {value!r}")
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
                    f"{'/'.join(parts[:i])!r} is both a file and a directory")
        seen.add(path)


def validate_oracle(oracle: Any, task_id: str) -> None:
    where = f"task {task_id}: oracle"
    if not isinstance(oracle, dict):
        raise EvalSetError(f"{where} must be an object")
    kind = oracle.get("type")
    if kind not in ORACLE_TYPES:
        raise EvalSetError(f"{where} has unknown type {kind!r}")
    keys = set(oracle)

    if kind == "regex":
        extra = keys - {"type", "pattern", "flags", "forbidden"}
        if extra:
            raise EvalSetError(f"{where}: unknown field(s) {sorted(extra)}")
        pattern = oracle.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise EvalSetError(f"{where}: regex needs a non-empty string pattern")
        try:
            re.compile(pattern)
        except re.error as exc:
            raise EvalSetError(f"{where}: invalid regex {pattern!r}: {exc}") from exc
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
                raise EvalSetError(f"{where}: invalid forbidden regex {item!r}: {exc}") from exc
        return

    if kind == "equals":
        extra = keys - {"type", "expected"}
        if extra:
            raise EvalSetError(f"{where}: unknown field(s) {sorted(extra)}")
        if not isinstance(oracle.get("expected"), str):
            raise EvalSetError(f"{where}: equals needs a string expected")
        return

    if kind == "contains":
        extra = keys - {"type", "all"}
        if extra:
            raise EvalSetError(f"{where}: unknown field(s) {sorted(extra)}")
        items = oracle.get("all")
        if not isinstance(items, list) or not items or any(
            not isinstance(x, str) or not x for x in items
        ):
            raise EvalSetError(f"{where}: contains needs a non-empty list of non-empty strings in 'all'")
        return

    if kind == "file_equals":
        extra = keys - {"type", "path", "content"}
        if extra:
            raise EvalSetError(f"{where}: unknown field(s) {sorted(extra)}")
        _rel_path(oracle.get("path"), where)
        if not isinstance(oracle.get("content"), str):
            raise EvalSetError(f"{where}: file_equals needs a string content")
        return

    if kind == "file_json":
        extra = keys - {"type", "path", "expected"}
        if extra:
            raise EvalSetError(f"{where}: unknown field(s) {sorted(extra)}")
        _rel_path(oracle.get("path"), where)
        if "expected" not in oracle:
            raise EvalSetError(f"{where}: file_json needs an expected value")
        return

    # command
    extra = keys - {"type", "argv", "expect_exit", "timeout_s", "files"}
    if extra:
        raise EvalSetError(f"{where}: unknown field(s) {sorted(extra)}")
    argv = oracle.get("argv")
    if not isinstance(argv, list) or not argv or any(
        not isinstance(x, str) or not x for x in argv
    ):
        raise EvalSetError(f"{where}: command needs a non-empty argv list of strings")
    if argv[0] not in ALLOWED_ORACLE_BINARIES:
        raise EvalSetError(
            f"{where}: command binary {argv[0]!r} not in {ALLOWED_ORACLE_BINARIES}"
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
            raise EvalSetError(f"{where}: file {path!r} content must be a string")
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
        tid = task.get("id", "?")
        for field in REQUIRED_FIELDS:
            if field not in task:
                raise EvalSetError(f"task {tid}: missing required field {field!r}")
        extra = set(task) - ALLOWED_TOP_FIELDS
        if extra:
            raise EvalSetError(f"task {tid}: unknown field(s) {sorted(extra)}")
        # fullmatch, not match: the $ anchor would accept a trailing
        # newline in the id, breaking list/log output carrying it.
        if not isinstance(task["id"], str) or not ID_RE.fullmatch(task["id"]):
            raise EvalSetError(f"task {tid}: id must match {ID_RE.pattern}")
        if task["id"] in seen:
            raise EvalSetError(f"duplicate task id {task['id']!r}")
        seen.add(task["id"])
        if not isinstance(task["prompt"], str) or not task["prompt"].strip():
            raise EvalSetError(f"task {tid}: prompt must be a non-empty string")
        if task["category"] not in CATEGORIES:
            raise EvalSetError(f"task {tid}: invalid category {task['category']!r}")
        if task["difficulty"] not in DIFFICULTIES:
            raise EvalSetError(f"task {tid}: invalid difficulty {task['difficulty']!r}")
        if "notes" in task and not isinstance(task["notes"], str):
            raise EvalSetError(f"task {tid}: notes must be a string")
        validate_oracle(task["oracle"], task["id"])
    return tasks


def _read_jsonl(path: str | Path) -> list[Any]:
    p = Path(path)
    # O_NONBLOCK so opening a planted FIFO cannot hang the grader before
    # the fstat below refuses it; it is a no-op for regular files.
    try:
        fd = os.open(p, os.O_RDONLY | os.O_NONBLOCK
                     | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        raise EvalSetError(f"file not found: {p}") from None
    except OSError as exc:
        raise EvalSetError(f"{p}: cannot open safely: {exc}") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise EvalSetError(f"{p}: not a regular file")
        if info.st_size > MAX_JSONL_BYTES:
            raise EvalSetError(
                f"{p}: file exceeds {MAX_JSONL_BYTES} bytes "
                f"({info.st_size} bytes)")
        chunks = []
        remaining = MAX_JSONL_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except EvalSetError:
        raise
    except OSError as exc:
        raise EvalSetError(f"{p}: cannot read: {exc}") from exc
    finally:
        os.close(fd)
    if len(raw) > MAX_JSONL_BYTES:
        raise EvalSetError(f"{p}: exceeds the {MAX_JSONL_BYTES}-byte cap")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EvalSetError(f"{p}: cannot read as UTF-8: {exc}") from exc
    rows = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(_strict_json_loads(line))
        except EvalSetError as exc:
            raise EvalSetError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
        except (ValueError, RecursionError) as exc:
            # ValueError covers JSONDecodeError and oversized int literals;
            # RecursionError is pathological nesting, not a grader crash.
            raise EvalSetError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def load_set(path: str | Path) -> list[dict]:
    rows = _read_jsonl(path)
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise EvalSetError(f"{path}: task #{i} must be a JSON object")
    return validate_set(rows)


def _validate_result_row(row: Any, where: str) -> dict:
    if not isinstance(row, dict):
        raise EvalSetError(f"{where} must be a JSON object")
    extra = set(row) - RESULT_KEYS
    if extra:
        raise EvalSetError(f"{where}: unknown field(s) {sorted(extra)}")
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
            raise EvalSetError(f"{where}: file {p!r} content must be a string")
        try:
            c.encode("utf-8")
        except UnicodeEncodeError:
            raise EvalSetError(
                f"{where}: file {p!r} content is not UTF-8 encodable") from None
    return row


def load_results(path: str | Path) -> list[dict]:
    rows = _read_jsonl(path)
    seen: set[str] = set()
    for i, row in enumerate(rows, 1):
        where = f"{path}: result #{i}"
        _validate_result_row(row, where)
        if row["id"] in seen:
            raise EvalSetError(f"{where}: duplicate result id {row['id']!r}")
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
            raise EvalSetError(f"path escapes oracle directory: {rel!r}")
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
                return False, f"forbidden pattern matched: {pattern!r}"
        if not re.search(oracle["pattern"], output, flags):
            return False, f"pattern did not match: {oracle['pattern']!r}"
        return True, "ok"

    if kind == "equals":
        if output.strip() == oracle["expected"].strip():
            return True, "ok"
        return False, "output did not equal expected value"

    if kind == "contains":
        missing = [s for s in oracle["all"] if s not in output]
        if missing:
            return False, f"missing required text: {missing!r}"
        return True, "ok"

    if kind == "file_equals":
        path = oracle["path"]
        if path not in files:
            return False, f"file missing: {path}"
        if files[path] == oracle["content"]:
            return True, "ok"
        return False, f"file content mismatch: {path}"

    if kind == "file_json":
        path = oracle["path"]
        if path not in files:
            return False, f"file missing: {path}"
        try:
            actual = _strict_json_loads(files[path])
            equal = _strict_json_equal(actual, oracle["expected"])
        except (ValueError, RecursionError) as exc:
            # Duplicate keys / NaN / Infinity / deep nesting in candidate
            # content fail this row; they must never pass by last-wins or
            # crash the grader with a raw RecursionError.
            return False, f"file is not valid JSON: {path}: {exc}"
        if equal:
            return True, "ok"
        return False, f"JSON mismatch in {path}"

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
                        f"oracle: file {path!r} content must be a string")
            merged = dict(files)
            merged.update(oracle_files)
            _check_path_conflicts(merged, f"task {task['id']}: files")
        except EvalSetError as exc:
            return False, str(exc)
        with tempfile.TemporaryDirectory(prefix="evalset-oracle-") as tmp:
            root = Path(tmp)
            try:
                _write_files(root, merged)
            except (EvalSetError, OSError) as exc:
                return False, f"could not write oracle files: {exc}"
            try:
                returncode, output, exceeded = _run_command_oracle(
                    argv, root, timeout_s)
            except FileNotFoundError as exc:
                return False, f"command not found: {exc}"
            except subprocess.TimeoutExpired:
                return False, f"command timed out after {timeout_s}s"
            if exceeded:
                tail = output.strip()[-_ORACLE_TAIL_CHARS:]
                return False, (
                    f"command output exceeded {MAX_COMMAND_OUTPUT_BYTES} "
                    f"bytes: ...{tail}")
            if returncode == expect_exit:
                return True, "ok"
            detail = output.strip().splitlines()
            tail = detail[-1] if detail else ""
            return False, f"command exit {returncode} != {expect_exit}: {tail}"

    raise EvalSetError(f"task {task['id']}: unsupported oracle type {kind!r}")  # pragma: no cover


def grade_results(tasks: list[dict], rows: list[dict]) -> dict:
    validate_set(tasks)
    if not isinstance(rows, list):
        raise EvalSetError("results must be a list of result objects")
    by_id: dict[str, dict] = {}
    for i, row in enumerate(rows, 1):
        _validate_result_row(row, f"result #{i}")
        rid = row["id"]
        if rid in by_id:
            raise EvalSetError(f"duplicate result id {rid!r}")
        by_id[rid] = row
    set_ids = {t["id"] for t in tasks}
    unknown = sorted(set(by_id) - set_ids)
    if unknown:
        raise EvalSetError(f"results contain unknown task id(s): {', '.join(unknown)}")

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


def _bounded_repr(value: str) -> str:
    """repr() of user input, length-bounded and control-char escaped."""
    if len(value) > 64:
        return repr(value[:64]) + "..."
    return repr(value)


def task_summary(task: dict) -> dict:
    """Fixed-size, leak-free summary of one validated task.

    Only id/category/difficulty/oracle type plus the prompt's byte/char
    size and SHA-256 fingerprint: the prompt, oracle and notes are never
    included, so summaries are safe to log or diff between set versions.
    """
    prompt = task["prompt"]
    try:
        prompt_bytes = prompt.encode("utf-8")
    except UnicodeEncodeError as exc:
        # A JSON "\ud800" escape loads as a lone surrogate, which has no
        # UTF-8 encoding (hence no byte size or fingerprint).  Fail cleanly
        # without echoing any of the prompt.
        raise EvalSetError(
            f"task {task['id']}: prompt is not encodable as UTF-8") from exc
    return {
        "id": task["id"],
        "category": task["category"],
        "difficulty": task["difficulty"],
        "oracle_type": task["oracle"]["type"],
        "prompt_bytes": len(prompt_bytes),
        "prompt_chars": len(prompt),
        "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evalset", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_validate = sub.add_parser("validate", help="validate an eval set")
    p_validate.add_argument("set")

    p_score = sub.add_parser("score", help="score a results JSONL against an eval set")
    p_score.add_argument("set")
    p_score.add_argument("results")

    p_list = sub.add_parser("list", help="list task summaries in an eval set")
    p_list.add_argument("set")
    p_list.add_argument("--json", action="store_true", dest="as_json",
                        help="print summaries as a JSON array")
    p_list.add_argument("--category", metavar="CATEGORY",
                        help=f"only tasks in this category ({'|'.join(CATEGORIES)})")

    p_show = sub.add_parser("show", help="show one task summary by id")
    p_show.add_argument("set")
    p_show.add_argument("task_id", metavar="ID")
    p_show.add_argument("--json", action="store_true", dest="as_json",
                        help="print the summary as a JSON object")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "list" and args.category is not None \
                and args.category not in CATEGORIES:
            raise EvalSetError(
                f"unknown category {_bounded_repr(args.category)}: "
                f"expected one of {', '.join(CATEGORIES)}")
        tasks = load_set(args.set)
        if args.cmd == "validate":
            cats = sorted({t["category"] for t in tasks})
            print(
                f"OK {args.set}: {len(tasks)} tasks, {len(cats)} categories, "
                f"oracles={oracle_type_counts(tasks)}"
            )
            return 0
        if args.cmd == "list":
            selected = [t for t in tasks
                        if args.category is None or t["category"] == args.category]
            if len(selected) > MAX_LIST_TASKS:
                raise EvalSetError(
                    f"too many tasks to list: {len(selected)} > {MAX_LIST_TASKS}; "
                    "narrow with --category or use show")
            if args.as_json:
                # Summarise everything before printing anything, so a bad
                # prompt fails the whole call instead of half a listing.
                summaries = [task_summary(t) for t in selected]
                print(json.dumps(summaries, indent=2))
            else:
                # Plain list keeps its original four columns exactly, so
                # existing consumers parsing them do not break; sizes and
                # fingerprints are in --json list and show.
                for t in selected:
                    print(f"{t['id']}\t{t['category']}\t{t['difficulty']}\t{t['oracle']['type']}")
            return 0
        if args.cmd == "show":
            task = next((t for t in tasks if t["id"] == args.task_id), None)
            if task is None:
                raise EvalSetError(
                    f"unknown task id {_bounded_repr(args.task_id)}")
            summary = task_summary(task)
            if args.as_json:
                print(json.dumps(summary, indent=2))
            else:
                for key, value in summary.items():
                    print(f"{key}={value}")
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
