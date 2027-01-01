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
                 Candidate code executes inside the oracle, so it runs with
                 a scrubbed allowlist environment (no inherited API keys),
                 capped stdout/stderr, and a process-group timeout kill.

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
import signal
import subprocess
import sys
import tempfile
import time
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

# Bound for untrusted JSONL inputs.  The shipped nightly set is ~11 KiB;
# this is generous for legitimate sets/results while keeping a hostile or
# broken candidate from exhausting the grader's memory.
MAX_JSONL_BYTES = 64 * 1024 * 1024

_ORACLE_POLL_SECONDS = 0.02
_ORACLE_TAIL_BYTES = 64 * 1024

# How much of the capped oracle output a cap-failure reason may show.
_ORACLE_TAIL_CHARS = 200


class EvalSetError(ValueError):
    """Raised when an eval set or results file violates the schema."""


def _rel_path(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise EvalSetError(f"{where}: path must be a non-empty string")
    # Canonical relative paths only: no absolute paths, no NUL, and no
    # empty/'.'/'..' components, so two spellings of one file cannot
    # silently overwrite each other when written to the oracle temp dir.
    # Split on '/' ourselves: Path() collapses 'a//b' and 'a/./b'.
    # Length caps keep an overlong component/total from reaching the
    # writer as a raw OSError (ENAMETOOLONG) mid-grading.
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        raise EvalSetError(
            f"{where}: path is not UTF-8 encodable") from None
    parts = value.split("/")
    if (
        value.startswith("/")
        or "\x00" in value
        or any(part in ("", ".", "..") for part in parts)
        or any(len(part.encode("utf-8")) > 255 for part in parts)
        or len(encoded) > 4096
    ):
        raise EvalSetError(
            f"{where}: path must be a canonical relative path: {value!r}")
    return value


def _path_conflict(paths) -> tuple[str, str] | None:
    """First file-vs-directory conflict among relative paths, if any.

    ``{"a": ..., "a/b": ...}`` cannot be materialised in either order;
    detecting it up front turns a raw ``OSError`` crash mid-grading into
    a clean validation error / failed row.
    """
    files: set[str] = set()
    dirs: set[str] = set()
    for path in paths:
        parts = path.split("/")
        for i in range(1, len(parts)):
            ancestor = "/".join(parts[:i])
            if ancestor in files:
                return ancestor, path
            dirs.add(ancestor)
        if path in dirs:
            return path, next(p for p in paths if p.startswith(path + "/"))
        files.add(path)
    return None


def _check_file_map(files: Any, where: str) -> dict:
    """Validate a path -> content map: shape, paths, and conflicts."""
    if not isinstance(files, dict):
        raise EvalSetError(f"{where}: files must be an object of path -> content")
    for path, content in files.items():
        _rel_path(path, where)
        if not isinstance(content, str):
            raise EvalSetError(f"{where}: file {path!r} content must be a string")
        try:
            content.encode("utf-8")
        except UnicodeEncodeError:
            raise EvalSetError(
                f"{where}: file {path!r} content is not UTF-8 encodable"
            ) from None
    conflict = _path_conflict(files)
    if conflict:
        raise EvalSetError(
            f"{where}: conflicting file paths {conflict[0]!r} and "
            f"{conflict[1]!r} (file vs directory)"
        )
    return files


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
    _check_file_map(oracle.get("files", {}), where)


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
        if not isinstance(task["id"], str) or not ID_RE.match(task["id"]):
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
    if not p.is_file():
        raise EvalSetError(f"file not found: {p}")
    try:
        with p.open("rb") as fh:
            raw = fh.read(MAX_JSONL_BYTES + 1)
    except OSError as exc:
        raise EvalSetError(f"{p}: cannot read as UTF-8: {exc}") from exc
    if len(raw) > MAX_JSONL_BYTES:
        raise EvalSetError(f"{p}: file exceeds {MAX_JSONL_BYTES} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EvalSetError(f"{p}: cannot read as UTF-8: {exc}") from exc
    rows = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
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
    if "files" in row:
        _check_file_map(row["files"], where)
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


def _oracle_env(home: Path, tmpdir: Path) -> dict[str, str]:
    """Allowlist environment for oracle subprocesses.

    Candidate code runs inside the oracle (``verify.py`` imports
    ``solution.py``), so inheriting the grader's environment would hand
    it every exported provider API key, ``PYTHONPATH`` injection point
    and proxy setting.  Only a sanitised ``PATH`` (absolute entries
    only, so a ``.`` entry cannot shadow ``python3``/``node`` with a
    candidate-planted binary) plus temp-dir ``HOME``/``TMPDIR`` and
    fixed locale/determinism settings cross the boundary.  This is not
    a filesystem sandbox: candidate code still runs as the same uid.
    """
    entries: list[str] = []
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry.startswith("/") and entry not in entries:
            entries.append(entry)
    if not entries:
        entries = ["/usr/local/bin", "/usr/bin", "/bin"]
    return {
        "PATH": os.pathsep.join(entries),
        "HOME": str(home),
        "TMPDIR": str(tmpdir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "0",
    }


# Tiny supervisor exec'd in place of the oracle argv: it applies rlimits
# then execs the real command (same pid/process group).  It runs under
# `python -I` so the candidate cwd is not on sys.path: a planted
# resource.py/os.py in the work root must not shadow the stdlib before
# limits are set.  RLIMIT_FSIZE is per-file and inherited by
# grandchildren even if they setsid-escape the group; RLIMIT_CPU bounds
# a setsid escapee's CPU (its wall lifetime is not otherwise bounded --
# this is not a sandbox).  +1 on the file cap lets the parent tell an
# exactly-at-cap stream from a truncated one.  RLIMIT_CORE=0 keeps a
# crashing candidate from dumping a core file.  A supervisor avoids
# preexec_fn, which is unsafe when the grader process has other threads.
_ORACLE_SUPERVISOR = (
    "import os, resource, signal, sys\n"
    "cap = int(sys.argv[1])\n"
    "cpu = int(sys.argv[2])\n"
    "signal.signal(signal.SIGXFSZ, signal.SIG_DFL)\n"
    "resource.setrlimit(resource.RLIMIT_FSIZE, (cap + 1, cap + 1))\n"
    "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
    "resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))\n"
    "try:\n"
    "    os.execvpe(sys.argv[3], sys.argv[3:], os.environ)\n"
    "except OSError as exc:\n"
    "    print(f'megacook-evalset: command not found: {sys.argv[3]}',\n"
    "          file=sys.stderr)\n"
    "    raise SystemExit(127)\n"
)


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


def _oracle_tail(fh) -> str:
    """Tail of an oracle output file, read through the held fd.

    Never reopen by path: candidate code runs as the same uid and could
    swap a named output path for a FIFO (hanging the read past the
    timeout) or a symlink (leaking another file into the reason).
    """
    try:
        size = os.fstat(fh.fileno()).st_size
        start = max(0, size - _ORACLE_TAIL_BYTES)
        return os.pread(fh.fileno(), size - start, start).decode(
            "utf-8", "replace")
    except OSError:
        return ""


def _run_oracle(argv: list, root: Path, home: Path, tmpdir: Path,
                timeout_s: float, expect_exit: int) -> tuple[bool, str]:
    """Run one command oracle with bounded output, time and lifetime.

    Stdout/stderr go to files, not pipes/memory: a flooding candidate
    cannot OOM the grader, and an escaped grandchild holding a pipe
    cannot hang reaping.  The child leads its own process group so a
    timeout or output-cap kill takes grandchildren with it.  The cap is
    the combined stdout+stderr total, as before.
    """
    cap = MAX_COMMAND_OUTPUT_BYTES
    # Unnamed temp files, read/stat'd only through held fds: candidate
    # code cannot unlink/replace them with a FIFO or symlink to hang or
    # mislead the grader (named ../stdout paths allowed exactly that).
    with tempfile.TemporaryFile(dir=root.parent) as out_fh, \
            tempfile.TemporaryFile(dir=root.parent) as err_fh:
        def _cap_failure() -> tuple[bool, str]:
            # Split the tail budget so a long stderr traceback cannot
            # push the stdout tail (the flooding stream) out entirely.
            half = _ORACLE_TAIL_CHARS // 2
            tail = (_oracle_tail(err_fh).strip()[-half:]
                    + _oracle_tail(out_fh).strip()[-half:])
            return False, f"command output exceeded {cap} bytes: ...{tail}"

        def _output_size() -> int:
            try:
                return (os.fstat(out_fh.fileno()).st_size
                        + os.fstat(err_fh.fileno()).st_size)
            except OSError:
                return cap + 1

        cpu_s = max(1, math.ceil(timeout_s)) + 1
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _ORACLE_SUPERVISOR,
                 str(cap), str(cpu_s), *argv],
                cwd=root,
                stdin=subprocess.DEVNULL,
                stdout=out_fh,
                stderr=err_fh,
                env=_oracle_env(home, tmpdir),
                start_new_session=True,
            )
        except FileNotFoundError as exc:
            return False, f"command not found: {exc}"
        except OSError as exc:
            return False, f"command could not start: {exc}"
        deadline = time.monotonic() + timeout_s
        while True:
            returncode = proc.poll()
            if returncode is not None:
                break
            if _output_size() > cap:
                _kill_oracle_group(proc)
                return _cap_failure()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_oracle_group(proc)
                return False, f"command timed out after {timeout_s}s"
            time.sleep(min(_ORACLE_POLL_SECONDS, remaining))
        # Leader exited: still kill the group so background grandchildren
        # do not outlive grading (setsid escapees keep only the rlimits).
        _kill_oracle_group(proc)
        if _output_size() > cap:
            return _cap_failure()
        if (returncode == 127
                and "megacook-evalset: command not found:"
                in _oracle_tail(err_fh)):
            # A missing binary is never a pass, even if expect_exit==127.
            return False, f"command not found: {argv[0]}"
        if returncode == expect_exit:
            return True, "ok"
        detail = (_oracle_tail(err_fh) or _oracle_tail(out_fh)) \
            .strip().splitlines()
        tail = detail[-1] if detail else ""
        return False, f"command exit {returncode} != {expect_exit}: {tail}"

def grade_row(task: dict, row: dict | None) -> tuple[bool, str]:
    if row is None:
        return False, "missing result"
    # The candidate row is untrusted: a malformed one fails the row
    # instead of crashing grading.  Trusted-side entry points
    # (load_results / grade_results / validate_set) still raise.
    try:
        _validate_result_row(row, "result")
    except EvalSetError as exc:
        return False, str(exc)
    oracle = task["oracle"]
    kind = oracle["type"]
    output = row.get("output", "")
    files = row.get("files", {})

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
            actual = json.loads(files[path])
        except json.JSONDecodeError as exc:
            return False, f"file is not valid JSON: {path}: {exc}"
        if _strict_json_equal(actual, oracle["expected"]):
            return True, "ok"
        return False, f"JSON mismatch in {path}"

    if kind == "command":
        argv = list(oracle["argv"])
        expect_exit = oracle.get("expect_exit", 0)
        timeout_s = oracle.get("timeout_s", 10)
        # Validate the merged overlay here, not only in the loaders:
        # grade_row is a public entry point, and an unvalidated
        # candidate path like '../x' would otherwise be written
        # outside the oracle temp dir.  Same-path oracle files win.
        # The oracle map itself is trusted configuration, so its own
        # malformation raises instead of failing the candidate's row;
        # a conflict only in the merged map is the candidate's fault.
        # A bad oracle path (../, absolute, surrogate) fails the row
        # without writing anywhere, as on main; a file-vs-directory
        # conflict inside the trusted oracle map still raises (grader
        # bug, not the candidate's fault).
        raw_oracle_files = oracle.get("files", {})
        if isinstance(raw_oracle_files, dict):
            for oracle_path in raw_oracle_files:
                try:
                    _rel_path(oracle_path, "oracle")
                except EvalSetError as exc:
                    return False, str(exc)
        oracle_files = _check_file_map(raw_oracle_files, "oracle")
        try:
            merged = _check_file_map({**files, **oracle_files}, "oracle")
        except EvalSetError as exc:
            return False, str(exc)
        with tempfile.TemporaryDirectory(prefix="evalset-oracle-") as tmp:
            base = Path(tmp)
            root = base / "work"
            home = base / "home"
            tmpdir = base / "tmp"
            for directory in (root, home, tmpdir):
                directory.mkdir()
            try:
                _write_files(root, merged)
            except (EvalSetError, OSError) as exc:
                return False, f"could not write oracle files: {exc}"
            return _run_oracle(argv, root, home, tmpdir,
                               timeout_s, expect_exit)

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
                f"OK {args.set}: {len(tasks)} tasks, {len(cats)} categories, "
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
