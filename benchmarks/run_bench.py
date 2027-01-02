#!/usr/bin/env python3
"""Fixed megacook benchmark runner.

Runs the fixed suite in ``benchmarks/tasks.json`` (3 demo apps from eval/ plus
5 standard string/JSON/CSV/file/log tasks) in a fresh workdir per task, grades
each with declared pass/fail checks, and records wall-clock time per task, pass
rate, and token usage split free vs paid.

Default run: the built-in deterministic offline engine. No network, no provider
sign-in, no model calls, 0 tokens. Pluggable model runner: ``--runner mod:fn``
(or ``path/to/file.py:fn``) receives the task dict and a workdir, writes the
candidate artifacts, and returns a usage record:

    {"usage": {"free_tokens": 1200, "paid_tokens": 0, "model": "...", "provider": "..."}}

``--usage usage.json`` injects recorded usage records by task id (mapping
task_id -> {"free_tokens": n, "paid_tokens": m, ...}); it overrides runner
usage and rejects negative numbers or unknown task ids.

``--keep`` leaves the per-task workdirs (one ``megacook-bench-*`` root under the
system temp dir) on disk and prints each path to stderr; by default the whole
tree is removed on exit. Per-task ``wall_ms`` covers both the runner and the
grading checks. Non-offline runners do not receive the demo golden
``reference`` path.

Exit codes: 0 pass rate >= --min-pass-rate (default 1.0), 1 below threshold,
2 harness/config/usage error. Usage: ``python3 benchmarks/run_bench.py --help``.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import importlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import stat
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

try:
    from . import offline_engine
except ImportError:  # pragma: no cover - direct script execution
    if str(BENCH_DIR) not in sys.path:
        sys.path.insert(0, str(BENCH_DIR))
    import offline_engine

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_TASKS = BENCH_DIR / "tasks.json"
CHECK_TYPES = (
    "html_page",
    "testids_present",
    "no_external_resources",
    "json_equals",
    "text_equals",
    "file_equals",
    "file_exists",
)
EXTERNAL_ATTR_RE = re.compile(r"\b(?:src|href)\s*=\s*[\"'](https?://|//)[^\"']*[\"']", re.I)
EXTERNAL_URL_RE = re.compile(r"url\(\s*[\"']?https?://[^)]*\)", re.I)
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_ARTIFACT_BYTES = 4 * 1024 * 1024
MAX_TOKENS = 1_000_000_000
MAX_META_LEN = 200
MAX_TASKS = 1000
MAX_CHECKS = 100
MAX_ARTIFACT_FILES = 1000
MAX_EXTERNAL_MATCHES = 5
TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class BenchmarkError(ValueError):
    """Invalid suite, runner or usage record — fail loud, never guess."""


def _strict_json(raw: bytes, what: str):
    def no_dupes(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise BenchmarkError(f"{what}: duplicate JSON key {key!r}")
            out[key] = value
        return out

    def no_const(name):
        raise BenchmarkError(f"{what}: non-finite JSON constant {name}")

    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):  # e.g. 1e999 overflows to inf
            raise BenchmarkError(f"{what}: non-finite JSON number {text}")
        return value

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=no_dupes,
                          parse_constant=no_const, parse_float=finite_float)
    except BenchmarkError:
        raise
    except Exception as exc:
        raise BenchmarkError(f"invalid JSON {what}: {exc}") from exc


def _encodable(value: str) -> bool:
    """True if the string survives UTF-8 output (no lone surrogates)."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _clean_meta(value) -> bool:
    """A short, printable metadata string (title, name, model, ...)."""
    return isinstance(value, str) and len(value) <= MAX_META_LEN and _encodable(value)


def _safe_text(value) -> str:
    """String with lone surrogates replaced, safe to print or encode."""
    return str(value).encode("utf-8", errors="replace").decode("utf-8")


def _resolve(path: Path, what: str) -> Path:
    """Path.resolve() under the BenchmarkError contract.

    Symlink loops raise RuntimeError and NUL/surrogate bytes raise
    ValueError; neither may escape raw (or leak host paths in details).
    """
    try:
        return path.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise BenchmarkError(f"{what}: unresolvable path") from exc


def _read_regular(path: Path, cap: int, what: str) -> bytes:
    """Bounded read of a regular, non-symlink, non-hardlinked file.

    Never blocks on a FIFO. A hardlink (st_nlink != 1) can point outside
    every root/symlink guard, so it is refused like a symlink. All OS
    errors surface as BenchmarkError; messages carry only ``what``, never
    the host path, so check details cannot leak it.
    """
    try:
        st = path.lstat()
    except (OSError, ValueError) as exc:
        raise BenchmarkError(f"{what} not found") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise BenchmarkError(f"{what} is not a regular file")
    if st.st_nlink != 1:
        raise BenchmarkError(f"{what} is hardlinked (link count {st.st_nlink})")
    if st.st_size > cap:
        raise BenchmarkError(f"{what} too large ({st.st_size} > {cap} bytes)")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except (OSError, ValueError) as exc:
        raise BenchmarkError(f"{what} is not readable") from exc
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or fst.st_nlink != 1 or fst.st_size > cap:
            raise BenchmarkError(f"{what} is not a regular bounded file")
        chunks, total = [], 0
        while True:
            chunk = os.read(fd, min(65536, cap + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > cap:
                raise BenchmarkError(f"{what} too large (> {cap} bytes)")
        return b"".join(chunks)
    except BenchmarkError:
        raise
    except (OSError, ValueError) as exc:
        raise BenchmarkError(f"{what} is not readable") from exc
    finally:
        os.close(fd)


def _within(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- suite
def load_suite(tasks_path: str | Path = DEFAULT_TASKS, repo_root: Path = REPO_ROOT):
    path = Path(tasks_path)
    raw = _read_regular(path, MAX_JSON_BYTES, "tasks file")
    suite = _strict_json(raw, "tasks file")
    if not isinstance(suite, dict) or not isinstance(suite.get("tasks"), list) or not suite["tasks"]:
        raise BenchmarkError(f"{path}: expected an object with a non-empty 'tasks' list")
    if len(suite["tasks"]) > MAX_TASKS:
        raise BenchmarkError(f"{path}: too many tasks ({len(suite['tasks'])} > {MAX_TASKS})")
    for key in ("name", "version"):
        if key in suite and not _clean_meta(suite[key]):
            raise BenchmarkError(f"{path}: {key!r} must be a short string")
    tasks = resolve_tasks(suite, path, repo_root)
    validate_tasks(tasks)
    suite_sha = hashlib.sha256(raw).hexdigest()
    return suite, tasks, suite_sha


def resolve_tasks(suite: dict, tasks_path: Path, repo_root: Path):
    root = _resolve(Path(repo_root), "repo root")
    resolved = []
    for entry in suite["tasks"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) \
                or not TASK_ID_RE.match(entry["id"]) or ".." in entry["id"]:
            raise BenchmarkError(f"{tasks_path}: every task needs a safe 'id'")
        task = dict(entry)
        kind = task.get("kind")
        if kind == "demo":
            spec_ref = task.get("spec_ref")
            if not isinstance(spec_ref, str) or not spec_ref or Path(spec_ref).is_absolute():
                raise BenchmarkError(f"task {task['id']}: demo task needs a relative 'spec_ref'")
            spec_dir = _resolve(root / spec_ref, f"task {task['id']} spec_ref")
            if not _within(spec_dir, root):
                raise BenchmarkError(f"task {task['id']}: spec_ref escapes the repo: {spec_ref!r}")
            spec_file = spec_dir / "task.json"
            spec = _strict_json(
                _read_regular(spec_file, MAX_JSON_BYTES, f"task {task['id']} spec"),
                f"task {task['id']} spec")
            if not isinstance(spec, dict):
                raise BenchmarkError(f"task {task['id']}: spec must be a JSON object")
            for key in ("prompt", "title"):
                if key in spec and not isinstance(spec[key], str):
                    raise BenchmarkError(f"task {task['id']}: spec {key!r} must be a string")
            task.setdefault("prompt", spec.get("prompt", ""))
            if not isinstance(task["prompt"], str) or not _encodable(task["prompt"]):
                raise BenchmarkError(f"task {task['id']}: prompt must be a string")
            task["title"] = task.get("title") or spec.get("title") or task["id"]
            if not _clean_meta(task["title"]):
                raise BenchmarkError(f"task {task['id']}: title must be a short string")
            golden = spec.get("golden", "golden")
            if not isinstance(golden, str) or not golden or Path(golden).is_absolute():
                raise BenchmarkError(f"task {task['id']}: golden must be a relative path")
            reference = _resolve(spec_dir / golden / "index.html",
                                 f"task {task['id']} golden")
            if not _within(reference, spec_dir):
                raise BenchmarkError(f"task {task['id']}: golden escapes the spec dir")
            _read_regular(reference, MAX_ARTIFACT_BYTES,
                          f"task {task['id']} reference artifact")
            task["reference"] = str(reference)
        elif kind == "standard":
            if not isinstance(task.get("prompt"), str) or not task["prompt"].strip() \
                    or not _encodable(task["prompt"]):
                raise BenchmarkError(f"task {task['id']}: standard task needs a 'prompt'")
            if "input" not in task:
                raise BenchmarkError(f"task {task['id']}: standard task needs 'input'")
        resolved.append(task)
    return resolved


def validate_tasks(tasks: list[dict]) -> None:
    seen_ids = set()
    for task in tasks:
        tid = task["id"]
        if tid in seen_ids:
            raise BenchmarkError(f"duplicate task id: {tid}")
        seen_ids.add(tid)
        if task.get("kind") not in ("demo", "standard"):
            raise BenchmarkError(f"task {tid}: kind must be 'demo' or 'standard'")
        if "title" in task and not _clean_meta(task["title"]):
            raise BenchmarkError(f"task {tid}: title must be a short string")
        checks = task.get("checks")
        if not isinstance(checks, list) or not checks or len(checks) > MAX_CHECKS:
            raise BenchmarkError(f"task {tid}: needs 1..{MAX_CHECKS} checks")
        seen_names = set()
        for index, check in enumerate(checks):
            if not isinstance(check, dict) or check.get("type") not in CHECK_TYPES:
                raise BenchmarkError(f"task {tid}: check {index} has unknown type {check!r}")
            if "path" in check and (not isinstance(check["path"], str)
                                     or "\x00" in check["path"]
                                     or not _encodable(check["path"])):
                raise BenchmarkError(f"task {tid}: check {index} 'path' must be a string")
            if "ids" in check and (not isinstance(check["ids"], list)
                                    or len(check["ids"]) > MAX_CHECKS
                                    or not all(_clean_meta(i) for i in check["ids"])):
                raise BenchmarkError(
                    f"task {tid}: check {index} 'ids' must be a list of short strings")
            name = check.get("name") or check["type"]
            if not _clean_meta(name):
                raise BenchmarkError(f"task {tid}: check {index} name must be a short string")
            if name in seen_names:
                name = f"{name}-{index}"
            seen_names.add(name)
            check["_name"] = name


# --------------------------------------------------------------------------- checks
def _artifact(work: Path, rel):
    """(path, error): a regular non-symlink artifact inside the workdir."""
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
        return None, f"unsafe artifact path {rel!r}"
    try:
        root = _resolve(work, "workdir")
        path = _resolve(root / rel, "artifact path")
    except BenchmarkError:
        return None, f"artifact path is unresolvable: {rel!r}"
    if not _within(path, root) or path == root:
        return None, f"artifact path escapes workdir: {rel!r}"
    try:
        st = (root / rel).lstat()
    except ValueError:
        # NUL in the path cannot resolve to a real file.
        return None, f"artifact path is unresolvable: {rel!r}"
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            # Path.resolve() no longer raises on symlink loops (3.13+);
            # the loop is still an unresolvable artifact path.
            return None, f"artifact path is unresolvable: {rel!r}"
        return None, f"{rel} is missing"
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None, f"{rel} is not a regular file"
    if st.st_nlink != 1:
        return None, f"{rel} is hardlinked (link count {st.st_nlink})"
    return path, None


def _artifact_text(work: Path, rel):
    path, err = _artifact(work, rel)
    if err:
        return None, err
    try:
        raw = _read_regular(path, MAX_ARTIFACT_BYTES, f"artifact {rel}")
    except BenchmarkError as exc:
        return None, str(exc)
    return raw.decode("utf-8", errors="replace"), None


def _html_page(work: Path, spec: dict):
    rel = spec.get("path", "index.html")
    text, err = _artifact_text(work, rel)
    if err:
        return False, err
    ok = (
        len(text.strip()) >= 100
        and re.search(r"<html[\s>]", text, re.I) is not None
        and re.search(r"<body[\s>]", text, re.I) is not None
    )
    return ok, f"{len(text)} bytes" if ok else "page too small or missing <html>/<body>"


def _testids_present(work: Path, spec: dict):
    rel = spec.get("path", "index.html")
    text, err = _artifact_text(work, rel)
    if err:
        return False, err
    ids = spec.get("ids") or []
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        return False, "ids must be a list of strings"
    missing = [
        tid
        for tid in ids
        if re.search(
            r"data-testid[\"']?\s*(?:=|,)\s*[\"']" + re.escape(tid) + r"[\"']", text
        )
        is None
    ]
    if missing:
        return False, "missing hooks: " + ", ".join(missing)
    return True, f"all {len(ids)} hooks present"


def _no_external_resources(work: Path, spec: dict):
    found = []
    try:
        root = _resolve(work, "workdir")
    except BenchmarkError:
        return False, "workdir is unresolvable"
    walk_errors = []

    def onerror(exc):
        # os.walk ignores scandir errors by default: an unreadable subdir
        # must fail the check, never grade as "no external resources".
        walk_errors.append(exc)

    entries = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=onerror):
        if walk_errors:
            return False, "unreadable directory in workdir"
        entries += len(dirnames) + len(filenames)
        if entries > MAX_ARTIFACT_FILES:
            return False, f"too many artifact entries (> {MAX_ARTIFACT_FILES})"
        for name in list(dirnames):
            if (Path(dirpath) / name).is_symlink():
                return False, f"symlinked directory in workdir: {_safe_text(name)}"
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() not in (".html", ".htm", ".css"):
                continue
            rel = path.relative_to(root)
            text, err = _artifact_text(root, str(rel))
            if err:
                return False, err
            for regex in (EXTERNAL_ATTR_RE, EXTERNAL_URL_RE):
                for match in regex.finditer(text):
                    found.append(f"{_safe_text(rel)}: {match.group(0)[:80]}")
                    if len(found) >= MAX_EXTERNAL_MATCHES:
                        # Enough evidence: stop scanning instead of building
                        # an unbounded match list from a hostile artifact.
                        return False, "; ".join(found)[:300]
    if walk_errors:
        return False, "unreadable directory in workdir"
    if found:
        return False, "; ".join(found)[:300]
    return True, "no external resources"


def _json_equals(work: Path, spec: dict):
    rel = spec.get("path")
    if not rel:
        return False, "json_equals check missing 'path'"
    path, err = _artifact(work, rel)
    if err:
        return False, err
    try:
        actual = _strict_json(
            _read_regular(path, MAX_ARTIFACT_BYTES, f"artifact {rel}"), f"artifact {rel}")
    except BenchmarkError as exc:
        return False, f"{rel} is not valid bounded JSON: {exc}"
    if actual == spec.get("expected"):
        return True, "matches expected JSON"
    return False, f"got {json.dumps(actual, ensure_ascii=False)[:240]}"


def _text_equals(work: Path, spec: dict):
    rel = spec.get("path")
    if not rel:
        return False, "text_equals check missing 'path'"
    text, err = _artifact_text(work, rel)
    if err:
        return False, err
    actual = text.strip()
    expected = str(spec.get("expected", "")).strip()
    if actual == expected:
        return True, "matches expected text"
    return False, f"got {actual[:240]!r}"


def _file_equals(work: Path, spec: dict):
    rel = spec.get("path")
    if not rel:
        return False, "file_equals check missing 'path'"
    actual, err = _artifact_text(work, rel)
    if err:
        return False, err
    expected = str(spec.get("content", ""))
    if actual == expected:
        return True, "matches expected content"
    return False, f"got {actual[:200]!r}"


def _file_exists(work: Path, spec: dict):
    rel = spec.get("path")
    if not rel:
        return False, "file_exists check missing 'path'"
    path, err = _artifact(work, rel)
    if err:
        return False, err
    try:
        size = path.stat().st_size
    except (OSError, ValueError):
        return False, f"{rel} is missing"
    if size > MAX_ARTIFACT_BYTES:
        return False, f"{rel} too large ({size} > {MAX_ARTIFACT_BYTES} bytes)"
    if size == 0 and spec.get("nonempty", True):
        return False, f"{rel} is empty"
    return True, f"{size} bytes"


CHECK_FUNCS = {
    "html_page": _html_page,
    "testids_present": _testids_present,
    "no_external_resources": _no_external_resources,
    "json_equals": _json_equals,
    "text_equals": _text_equals,
    "file_equals": _file_equals,
    "file_exists": _file_exists,
}


def run_checks(task: dict, workdir: Path) -> list[dict]:
    results = []
    for check in task.get("checks") or []:
        ctype = check["type"]
        cid = f"{task['id']}-{check.get('_name') or ctype}"
        try:
            ok, detail = CHECK_FUNCS[ctype](workdir, check)
        except Exception as exc:  # a broken check is a failed check, loudly
            # Type only: exception text can carry host paths or surrogates.
            ok, detail = False, f"check error: {type(exc).__name__}"
        results.append({"id": _safe_text(cid), "ok": bool(ok),
                        "detail": _safe_text(detail)[:300]})
    return results


# --------------------------------------------------------------------------- runner
def load_runner(spec):
    if callable(spec):
        label = f"callable:{getattr(spec, '__name__', 'runner')}"
        return spec, label
    if spec == "offline":
        return offline_engine.solve, "offline"
    if not isinstance(spec, str) or ":" not in spec:
        raise BenchmarkError(
            f"runner must be 'offline' or module:function (or file.py:function), got {spec!r}"
        )
    target, func_name = spec.rsplit(":", 1)
    if target.endswith(".py"):
        try:
            path = _resolve(Path(target).expanduser(), "runner file")
        except (BenchmarkError, RuntimeError) as exc:
            raise BenchmarkError("runner file path is unresolvable") from exc
        if not path.is_file():
            raise BenchmarkError(f"runner file not found: {path}")
        mod_name = "bench_runner_" + hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:10]
        mspec = importlib.util.spec_from_file_location(mod_name, path)
        if mspec is None or mspec.loader is None:
            raise BenchmarkError(f"cannot load runner file: {path}")
        mod = importlib.util.module_from_spec(mspec)
        sys.modules[mod_name] = mod
        mspec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    fn = getattr(mod, func_name, None)
    if not callable(fn):
        raise BenchmarkError(f"runner {spec!r}: {func_name} is not callable")
    return fn, spec


# --------------------------------------------------------------------------- usage
def normalize_usage(record, where: str) -> dict:
    if not isinstance(record, dict):
        raise BenchmarkError(f"{where}: usage record must be an object")
    inner = record.get("usage") if isinstance(record.get("usage"), dict) else record
    meta = {k: v for k, v in record.items() if k != "usage"}
    meta.update(inner)
    free = meta.get("free_tokens")
    paid = meta.get("paid_tokens")
    for key, value in (("free_tokens", free), ("paid_tokens", paid)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0 \
                or value > MAX_TOKENS:
            raise BenchmarkError(
                f"{where}: {key} must be an integer in 0..{MAX_TOKENS}, got {value!r}"
            )
    total = free + paid
    if "total_tokens" in meta:
        declared = meta["total_tokens"]
        if isinstance(declared, bool) or not isinstance(declared, int) or declared != total:
            raise BenchmarkError(
                f"{where}: total_tokens {declared!r} != free_tokens + paid_tokens ({total})"
            )
    out = {"free_tokens": free, "paid_tokens": paid, "total_tokens": total}
    for key in ("model", "provider", "source", "note"):
        if key in meta and meta[key] is not None:
            if not _clean_meta(meta[key]):
                raise BenchmarkError(f"{where}: {key} must be a short string")
            if meta[key]:
                out[key] = meta[key]
    return out


def load_usage_file(path: str | Path, task_ids: set[str]) -> dict[str, dict]:
    p = Path(path)
    raw = _strict_json(_read_regular(p, MAX_JSON_BYTES, "usage file"), "usage file")
    if not isinstance(raw, dict):
        raise BenchmarkError(f"{p}: usage file must map task_id -> usage record")
    out = {}
    for task_id, record in raw.items():
        if task_id not in task_ids:
            raise BenchmarkError(f"{p}: unknown task id {task_id!r}")
        out[task_id] = normalize_usage(record, f"{p}: task {task_id}")
        out[task_id].setdefault("source", "usage-file")
    return out


# --------------------------------------------------------------------------- run
def run_benchmark(
    tasks_path: str | Path = DEFAULT_TASKS,
    runner="offline",
    usage_path: str | Path | None = None,
    min_pass_rate: float = 1.0,
    repo_root: Path = REPO_ROOT,
    keep: bool = False,
) -> dict:
    if isinstance(min_pass_rate, bool) or not isinstance(min_pass_rate, (int, float)) \
            or not math.isfinite(min_pass_rate) or not 0.0 <= min_pass_rate <= 1.0:
        raise BenchmarkError(
            f"min_pass_rate must be a finite number in [0, 1], got {min_pass_rate!r}")
    suite, tasks, suite_sha = load_suite(tasks_path, repo_root)
    runner_fn, runner_label = load_runner(runner)
    task_ids = {t["id"] for t in tasks}
    usage_records = load_usage_file(usage_path, task_ids) if usage_path else {}

    started_at = utc_now()
    results = []
    loop_start = time.perf_counter()
    tmp = tempfile.mkdtemp(prefix="megacook-bench-")
    try:
        for task in tasks:
            workdir = Path(tmp) / task["id"]
            workdir.mkdir(parents=True, exist_ok=True)
            error = None
            runner_usage = None
            task_start = time.perf_counter()
            try:
                public_task = {k: v for k, v in task.items() if k not in ("checks", "reference")}
                if runner_label == "offline" and "reference" in task:
                    public_task["reference"] = task["reference"]
                returned = runner_fn(public_task, str(workdir))
                if returned is not None:
                    if not isinstance(returned, dict):
                        raise BenchmarkError("runner must return a dict or None")
                    if any(k in returned for k in ("usage", "free_tokens", "paid_tokens")):
                        runner_usage = normalize_usage(returned, f"runner task {task['id']}")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            checks = run_checks(task, workdir) if error is None else []
            wall_ms = (time.perf_counter() - task_start) * 1000.0
            passed = error is None and bool(checks) and all(c["ok"] for c in checks)

            usage = {
                "free_tokens": 0,
                "paid_tokens": 0,
                "total_tokens": 0,
                "source": "dry-run" if runner_label == "offline" else "none",
            }
            if runner_usage is not None:
                usage.update(runner_usage)
                usage["source"] = runner_usage.get(
                    "source", "dry-run" if runner_label == "offline" else "runner"
                )
            if task["id"] in usage_records:
                injected = usage_records[task["id"]]
                usage.update(injected)
                usage["source"] = injected.get("source", "usage-file")

            record = {
                "id": task["id"],
                "kind": task["kind"],
                "title": task.get("title", task["id"]),
                "passed": passed,
                "wall_ms": round(wall_ms, 3),
                "checks": checks,
                "usage": usage,
            }
            if error is not None:
                record["error"] = error
            results.append(record)
            if keep:
                print(f"kept workdir: {workdir}", file=sys.stderr)
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)
    total_wall_ms = (time.perf_counter() - loop_start) * 1000.0

    passed_count = sum(1 for r in results if r["passed"])
    total_count = len(results)
    pass_rate = passed_count / total_count if total_count else 0.0
    free_tokens = sum(r["usage"]["free_tokens"] for r in results)
    paid_tokens = sum(r["usage"]["paid_tokens"] for r in results)
    ok = (pass_rate + 1e-12) >= float(min_pass_rate)
    summary = {
        "tasks": total_count,
        "passed": passed_count,
        "failed": total_count - passed_count,
        "pass_rate": round(pass_rate, 6),
        "min_pass_rate": float(min_pass_rate),
        "ok": ok,
        "wall_ms": round(total_wall_ms, 3),
        "free_tokens": free_tokens,
        "paid_tokens": paid_tokens,
        "total_tokens": free_tokens + paid_tokens,
    }
    return {
        "benchmark": "megacook-fixed",
        "suite": suite.get("name", "megacook-fixed"),
        "suite_version": suite.get("version", "0"),
        "suite_sha256": suite_sha,
        "started_at": started_at,
        "finished_at": utc_now(),
        "host": platform.node(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "runner": runner_label,
        "tasks": results,
        "summary": summary,
    }


# --------------------------------------------------------------------------- cli
def format_table(result: dict) -> str:
    lines = [
        f"{'task':<26} {'kind':<9} {'status':<6} {'ms':>9} {'checks':>8} {'free':>7} {'paid':>7}",
        "-" * 78,
    ]
    for row in result["tasks"]:
        checks = row["checks"]
        passed_checks = sum(1 for c in checks if c["ok"])
        usage = row["usage"]
        lines.append(
            f"{row['id']:<26} {row['kind']:<9} {'PASS' if row['passed'] else 'FAIL':<6} "
            f"{row['wall_ms']:>9.3f} {passed_checks}/{len(checks):<6} "
            f"{usage['free_tokens']:>7} {usage['paid_tokens']:>7}"
        )
    s = result["summary"]
    lines.append("")
    lines.append(
        f"SUMMARY {s['passed']}/{s['tasks']} passed ({s['pass_rate'] * 100:.1f}%) "
        f"in {s['wall_ms']:.3f} ms | tokens free={s['free_tokens']} paid={s['paid_tokens']} "
        f"total={s['total_tokens']} | runner={result['runner']} | ok={s['ok']}"
    )
    failed = [row for row in result["tasks"] if not row["passed"]]
    for row in failed:
        if row.get("error"):
            lines.append(f"FAIL {row['id']}: {row['error']}")
        for check in row["checks"]:
            if not check["ok"]:
                lines.append(f"FAIL {check['id']}: {check['detail']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the fixed megacook benchmark.")
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS), help="path to tasks.json")
    parser.add_argument(
        "--runner",
        default="offline",
        help="'offline' (default dry run) or module:function / file.py:function",
    )
    parser.add_argument("--usage", default=None, help="JSON file mapping task_id -> usage record")
    parser.add_argument("--out", default=None, help="write full JSON result to this path")
    parser.add_argument("--min-pass-rate", type=float, default=1.0, help="threshold (default 1.0)")
    parser.add_argument("--json", action="store_true", help="print full JSON result to stdout")
    parser.add_argument("--keep", action="store_true", help="keep task workdirs")
    args = parser.parse_args(argv)

    try:
        result = run_benchmark(
            tasks_path=args.tasks,
            runner=args.runner,
            usage_path=args.usage,
            min_pass_rate=args.min_pass_rate,
            keep=args.keep,
        )
    except Exception as exc:
        print(f"run_bench: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_table(result))
    return 0 if result["summary"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
