"""Execute a vibe plan: parallel sandboxed task waves with verification and resume.

``megacook vibe plan`` writes ``spec.md`` / ``02-spec.json`` / ``dag.json``;
this module is the BUILD stage that runs that DAG:

* the plan is revalidated (``check_run_dir``) and the target repository must
  be a clean git checkout -- a dirty tree, a missing bubblewrap, or an active
  kill switch all refuse the run before anything is touched;
* each dependency wave runs in parallel (bounded by ``max_parallel``), every
  task in its own git worktree based on the integration tip left by the
  completed previous wave, driven by the existing sandboxed selfbuild worker
  (free opencode models, or a ``--worker-cmd`` scripted worker);
* after a task, changes outside its declared files are rejected -- including
  symlink escapes, path traversal and ``.git`` tampering -- and the task's
  declared test runs inside the sandbox;
* successful tasks are cherry-picked, in wave order, into a dedicated local
  integration branch.  A merge conflict or a failed test gets a bounded
  retry; after that the task fails, its dependents are marked blocked, and
  unrelated tasks continue;
* state is persisted (privately, mode 600) in the plan directory after every
  task, so re-running resumes without repeating completed tasks.  A task
  left ``running`` by an interruption is reported in the state and safely
  rebuilt from a clean worktree;
* finally every acceptance check's mapped tests run in the integration
  worktree and a private report maps each check to its result.  The run
  passes only when every task completed and every check passes.

The user's current branch and working tree are never modified: all work
happens in worktrees under the plan directory (or ``--work-root``), the only
repository mutation is the dedicated local integration branch, and nothing
is ever pushed or turned into a pull request.
"""
from __future__ import annotations

import fcntl
import fnmatch
import hashlib
import json
import math
import os
import re
import shutil
import stat
import stat as _stat
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from .client import VibeError
from .dag import normalise_tasks
from .plan import check_run_dir

STATE_NAME = "build-state.json"
REPORT_NAME = "build-report.json"
# Pool bounds: generous ceilings over the defaults (4 parallel, 1 retry,
# 900s test timeout) so a malformed value can never unbound the worker
# pool, the retry loop, or a test run.
MAX_PARALLEL = 64
MAX_RETRIES = 10
MAX_TEST_TIMEOUT = 604800.0  # 7 days, matching the CLI duration cap
MAX_STATE_BYTES = 8 * 1024 * 1024
_ROW_STATUSES = ("pending", "running", "completed", "failed", "blocked")
_STATE_STATUSES = ("running", "passed", "failed")
STATUS_REPORT_NAME = "status-report.md"
JUNK_PARTS = ("__pycache__", ".pytest_cache", ".mypy_cache")
_GIT_IDENTITY = ("-c", "user.name=megacook-vibe", "-c", "user.email=vibe@localhost",
                 "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null",
                 "-c", "core.fsmonitor=")


class VibeBuildError(VibeError):
    """The build cannot start (invalid plan, dirty repo, no sandbox, ...)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git(repo, *args, check=True, timeout=300.0):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_TERMINAL_PROMPT"] = "0"
    proc = subprocess.run(
        ["git", "-C", str(repo), *_GIT_IDENTITY, *args],
        capture_output=True, text=True, errors="replace", timeout=timeout,
        stdin=subprocess.DEVNULL, env=env)
    if check and proc.returncode != 0:
        detail = ((proc.stderr or "") + (proc.stdout or "")).strip()[-400:]
        raise VibeBuildError(f"git {' '.join(args[:3])} failed ({proc.returncode}): {detail}")
    return proc


def _write_private(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    # Best-effort directory fsync so the rename itself survives a crash;
    # the state file is already durable and in place if this is refused.
    try:
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _short(value) -> str:
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def _validate_pool_bounds(max_parallel, retries, test_timeout):
    """Normalise pool bounds or raise ``VibeBuildError`` before anything runs."""
    if isinstance(max_parallel, bool) or not isinstance(max_parallel, int) \
            or not 1 <= max_parallel <= MAX_PARALLEL:
        raise VibeBuildError(
            f"max_parallel must be an integer between 1 and {MAX_PARALLEL}, "
            f"got {_short(max_parallel)})")
    if isinstance(retries, bool) or not isinstance(retries, int) \
            or not 0 <= retries <= MAX_RETRIES:
        raise VibeBuildError(
            f"retries must be an integer between 0 and {MAX_RETRIES}, "
            f"got {_short(retries)})")
    if isinstance(test_timeout, bool) \
            or not isinstance(test_timeout, (int, float)):
        raise VibeBuildError(
            f"test_timeout must be a finite number of seconds, "
            f"got {_short(test_timeout)})")
    try:
        timeout = float(test_timeout)
    except OverflowError:
        raise VibeBuildError(
            f"test_timeout must be at most {MAX_TEST_TIMEOUT:g} seconds, "
            f"got {_short(test_timeout)})") from None
    if not math.isfinite(timeout) or not 0 < timeout <= MAX_TEST_TIMEOUT:
        raise VibeBuildError(
            f"test_timeout must be finite, > 0 and at most "
            f"{MAX_TEST_TIMEOUT:g} seconds, got {_short(test_timeout)})")
    return max_parallel, retries, timeout


def _strict_json(raw: bytes):
    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate key {key!r}")
            obj[key] = value
        return obj

    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"non-finite number {text!r}")
        return value

    def no_constant(text):
        raise ValueError(f"non-finite constant {text!r}")

    return json.loads(raw.decode("utf-8"), object_pairs_hook=no_duplicates,
                      parse_float=finite_float, parse_constant=no_constant)


def _validate_state(state, name: str) -> dict:
    """Shape-check resume state; anything untrustworthy is unreadable.

    Unknown extra fields are allowed (forward compatibility), but every
    field the build relies on must have the type it assumes, so poisoned
    state fails closed here instead of crashing or being trusted later.
    """
    def bad(detail):
        raise VibeBuildError(f"{name} is unreadable: {detail}")

    if not isinstance(state, dict):
        bad("top level is not an object")
    if "status" in state and state["status"] not in _STATE_STATUSES:
        bad(f"unknown status {_short(state['status'])}")
    for field in ("plan_dir", "repo", "branch", "base_commit",
                  "started_at", "updated_at"):
        if state.get(field) is not None and not isinstance(state[field], str):
            bad(f"{field} is not a string")
    recovered = state.get("recovered_interrupted")
    if recovered is not None and (not isinstance(recovered, list)
                                  or not all(isinstance(x, str) for x in recovered)):
        bad("recovered_interrupted is not a list of strings")
    rows = state.setdefault("tasks", {})
    if not isinstance(rows, dict):
        bad("tasks is not an object")
    for tid, row in rows.items():
        if not isinstance(row, dict):
            bad(f"task {tid!r} row is not an object")
        if "status" in row and row["status"] not in _ROW_STATUSES:
            bad(f"task {tid!r} has unknown status {_short(row['status'])}")
        attempts = row.get("attempts", 0)
        if isinstance(attempts, bool) or not isinstance(attempts, int) \
                or not 0 <= attempts <= 1_000_000:
            bad(f"task {tid!r} attempts is not a bounded count")
        for field in ("error", "model", "commit", "integrated_commit"):
            if row.get(field) is not None and not isinstance(row[field], str):
                bad(f"task {tid!r} {field} is not a string")
        changed = row.get("changed")
        if changed is not None and (not isinstance(changed, list)
                                    or not all(isinstance(x, str) for x in changed)):
            bad(f"task {tid!r} changed is not a list of strings")
        row.setdefault("status", "pending")
        row.setdefault("attempts", 0)
    return state


def _read_state(path: Path) -> dict | None:
    """Read resume state bounded and no-follow; ``None`` when absent.

    A planted symlink/FIFO/device/hardlink, an oversized file, strict-JSON
    violations, or a malformed shape all raise ``VibeBuildError`` -- the
    same fail-closed refusal corrupt JSON already produced.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as e:
        raise VibeBuildError(f"{path.name} is unreadable: {e}") from e
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
            raise VibeBuildError(
                f"{path.name} is unreadable: not a plain private file")
        chunks, remaining = [], MAX_STATE_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except VibeBuildError:
        raise
    except OSError as e:
        raise VibeBuildError(f"{path.name} is unreadable: {e}") from e
    finally:
        os.close(fd)
    if len(raw) > MAX_STATE_BYTES:
        raise VibeBuildError(
            f"{path.name} is unreadable: exceeds the {MAX_STATE_BYTES}-byte cap")
    try:
        state = _strict_json(raw)
    except (ValueError, RecursionError) as e:
        raise VibeBuildError(f"{path.name} is unreadable: {e}") from e
    return _validate_state(state, path.name)


def load_plan(plan_dir) -> tuple[dict, list[dict], list[list[str]]]:
    """Revalidate the plan directory and return ``(spec, tasks, waves)``."""
    plan = Path(plan_dir).expanduser()
    errors = check_run_dir(plan)
    if errors:
        raise VibeBuildError("invalid vibe plan: " + "; ".join(errors[:8]))
    spec = json.loads((plan / "02-spec.json").read_text(encoding="utf-8"))
    dag = json.loads((plan / "dag.json").read_text(encoding="utf-8"))
    return spec, normalise_tasks({"tasks": dag["tasks"]}), [list(w) for w in dag["waves"]]


def default_branch(plan_dir) -> str:
    plan = Path(plan_dir).expanduser().resolve()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", plan.name).strip("-._") or "plan"
    digest = hashlib.sha1(str(plan).encode("utf-8")).hexdigest()[:8]
    return f"vibe-build/{slug}-{digest}"


def _default_kill_switch(kill_switch_path=None) -> bool:
    from ..privacy import kill_switch_on
    paths = [kill_switch_path, "/etc/megacook/kill-switch",
             str(Path.home() / ".config" / "megacook" / "kill-switch")]
    return any(p and kill_switch_on({"security": {"kill_switch_path": p}}) for p in paths)


def _default_test_runner(worktree, test_id, *, timeout=900.0) -> dict:
    """Run one declared test inside the bwrap sandbox (selfbuild's runner)."""
    from ..selfbuild.runner import BuildConfig, run_tests
    cfg = BuildConfig(repo=Path(worktree), test_cmd=f"python3 -m pytest -q {test_id}",
                      test_timeout=timeout)
    return run_tests(Path(worktree), cfg)


def _test_result(result) -> dict:
    """Normalise a test-runner result; malformed shapes fail the test."""
    if not isinstance(result, dict):
        return {"ok": False, "rc": None,
                "output_tail": f"test runner returned {type(result).__name__}, "
                               "not a result dict"}
    output = result.get("output_tail") or result.get("output") or ""
    rc = result.get("rc")
    return {"ok": bool(result.get("ok")),
            "rc": rc if isinstance(rc, int) and not isinstance(rc, bool) else None,
            "output_tail": output if isinstance(output, str) else ""}


# ---------------------------------------------------------------------------
# Scope enforcement
# ---------------------------------------------------------------------------

def _in_scope(path: str, patterns) -> bool:
    for pat in patterns:
        pat = pat.rstrip("/")
        if path == pat or path.startswith(pat + "/"):
            return True
        if any(c in pat for c in "*?[") and fnmatch.fnmatchcase(path, pat):
            return True
    return False


def _changed_paths(worktree: Path) -> list[str]:
    """Every path git sees as changed/untracked (junk caches filtered out)."""
    proc = _git(worktree, "status", "--porcelain=v1", "-z", "--untracked-files=all",
                check=False)
    if proc.returncode != 0:
        raise VibeBuildError("could not read task worktree status: "
                             + ((proc.stderr or "").strip()[-300:]))
    fields = (proc.stdout or "").split("\0")
    paths: list[str] = []
    i = 0
    while i < len(fields):
        entry = fields[i]
        i += 1
        if len(entry) < 4:
            continue
        status, path = entry[:2], entry[3:]
        candidates = [path]
        if "R" in status or "C" in status:  # rename/copy: next NUL field is the source
            if i < len(fields):
                candidates.append(fields[i])
                i += 1
        for cand in candidates:
            if any(part in cand.split("/") for part in JUNK_PARTS) or cand.endswith(".pyc"):
                continue
            if cand and cand not in paths:
                paths.append(cand)
    return paths


def _scope_and_changed(worktree, task: dict, *, git_marker: bytes | None = None):
    """(violations, changed paths) from a single git status.

    Reasons the task's changes escape its declared files (empty = in scope).

    Covers plain out-of-scope edits, ``.git`` tampering, absolute/traversal
    paths, and symlink escapes: a changed symlink (or a changed path whose
    parent chain contains a symlink) must resolve inside the worktree to a
    path that is itself in scope.
    """
    wt = Path(worktree)
    violations: list[str] = []
    marker = wt / ".git"
    if git_marker is not None:
        try:
            current = marker.read_bytes() if marker.is_file() and not marker.is_symlink() else None
        except OSError:
            current = None
        if current != git_marker:
            violations.append(".git was modified by the worker")
            return violations, []  # do not run host git against a tampered .git
    changed = _changed_paths(wt)
    for path in changed:
        parts = path.split("/")
        if path.startswith("/") or ".." in parts or "" in parts or "." in parts:
            violations.append(f"path traversal outside the worktree: {path}")
            continue
        if ".git" in parts:
            violations.append(f"change inside .git: {path}")
            continue
        if not _in_scope(path, task["files"]):
            violations.append(f"out-of-scope change: {path} "
                              f"(task may touch: {', '.join(task['files'])})")
            continue
        # Symlink escape: walk the parent chain and the path itself.
        cursor = wt
        escaped = False
        for part in parts:
            cursor = cursor / part
            if cursor.is_symlink():
                resolved = cursor.resolve()
                try:
                    rel = resolved.relative_to(wt.resolve()).as_posix()
                except ValueError:
                    violations.append(f"symlink escapes the worktree: {path} -> {resolved}")
                    escaped = True
                    break
                if not _in_scope(rel, task["files"]):
                    violations.append(f"symlink points outside the task's files: "
                                      f"{path} -> {rel}")
                    escaped = True
                    break
        if escaped:
            continue
    return list(dict.fromkeys(violations)), changed


def scope_violations(worktree, task: dict, *, git_marker: bytes | None = None) -> list[str]:
    return _scope_and_changed(worktree, task, git_marker=git_marker)[0]


# ---------------------------------------------------------------------------
# Worktrees
# ---------------------------------------------------------------------------

# git worktree add/remove mutate shared repository metadata; parallel task
# threads must serialise them (worker execution itself stays parallel).
_WORKTREE_LOCK = threading.Lock()


def _remove_worktree(repo: Path, wt: Path) -> None:
    with _WORKTREE_LOCK:
        _remove_worktree_locked(repo, wt)


def _remove_worktree_locked(repo: Path, wt: Path) -> None:
    if wt.exists() or wt.is_symlink():
        proc = _git(repo, "worktree", "remove", "--force", str(wt), check=False)
        if proc.returncode == 0:
            return
        if wt.exists():
            shutil.rmtree(wt, ignore_errors=True)
    _git(repo, "worktree", "prune", check=False)


def _add_worktree(repo: Path, wt: Path, ref: str, *, branch: str | None = None) -> Path:
    wt.parent.mkdir(parents=True, exist_ok=True)
    args = ("worktree", "add", str(wt), branch) if branch is not None else \
        ("worktree", "add", "--detach", str(wt), ref)
    with _WORKTREE_LOCK:
        if _git(repo, *args, check=False).returncode != 0:
            # Stale registration or a leftover worktree from an interrupted run.
            _remove_worktree_locked(repo, wt)
            _git(repo, *args)
    return wt


def _valid_branch(branch: str) -> bool:
    """git check-ref-format --branch, in-process (no subprocess per build)."""
    if not branch or branch.startswith(("-", "/", ".")) or branch.endswith(("/", ".")):
        return False
    if any(c in branch for c in " ~^:?*[\\") or ".." in branch or "//" in branch \
            or "@{" in branch or branch == "@":
        return False
    return all(not part.startswith(".") and not part.endswith(".lock")
               for part in branch.split("/"))


def _branch_exists(repo: Path, branch: str) -> bool:
    return _git(repo, "rev-parse", "--verify", "--quiet",
                f"refs/heads/{branch}", check=False).returncode == 0


def _is_ancestor(repo: Path, commit: str, ref: str) -> bool:
    if not commit:
        return False
    return _git(repo, "merge-base", "--is-ancestor", commit, ref,
                check=False).returncode == 0


def _cherry_pick(integration: Path, commit: str) -> tuple[bool, str]:
    proc = _git(integration, "cherry-pick", "--no-commit", commit, check=False)
    if proc.returncode != 0:
        _git(integration, "cherry-pick", "--abort", check=False)
        _git(integration, "reset", "--hard", "HEAD", check=False)
        _git(integration, "clean", "-fd", check=False)
        detail = ((proc.stderr or "") + (proc.stdout or "")).strip()[-300:]
        return False, detail or "cherry-pick conflict"
    # Commit exactly what the cherry-pick staged (it may be empty when the
    # change is already integrated, e.g. a conflict retry that converged).
    if _git(integration, "diff", "--cached", "--quiet", check=False).returncode == 0 \
            and not _changed_paths(integration):
        return True, ""
    _git(integration, "add", "-A")
    proc = _git(integration, "commit", "--no-verify", "-m",
                f"vibe-build: integrate {commit[:12]}", check=False)
    if proc.returncode != 0:
        _git(integration, "reset", "--hard", "HEAD", check=False)
        _git(integration, "clean", "-fd", check=False)
        return False, ((proc.stderr or "") + (proc.stdout or "")).strip()[-300:]
    return True, ""


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------

def build_status(plan_dir) -> dict:
    """Current build state for a plan (pending tasks when never built)."""
    plan = Path(plan_dir).expanduser()
    spec, tasks, waves = load_plan(plan)
    state = _read_state(plan / STATE_NAME)
    rows = {}
    for task in tasks:
        row = dict((state or {}).get("tasks", {}).get(task["id"]) or {})
        row.setdefault("status", "pending")
        row.setdefault("attempts", 0)
        rows[task["id"]] = row
    return {
        "plan_dir": str(plan),
        "title": spec.get("title"),
        "status": (state or {}).get("status", "not-started"),
        "branch": (state or {}).get("branch"),
        "repo": (state or {}).get("repo"),
        "base_commit": (state or {}).get("base_commit"),
        "waves": waves,
        "tasks": rows,
        "report": str(plan / REPORT_NAME) if (plan / REPORT_NAME).is_file() else None,
        "updated_at": (state or {}).get("updated_at"),
    }


# ---------------------------------------------------------------------------
# Acceptance gate
# ---------------------------------------------------------------------------
# A status view says what a build *claims*; the gate decides whether a saved
# build may be promoted.  It re-verifies build-report.json and
# build-state.json against the current spec/DAG and fails closed on any
# inconsistency (stale spec, missing/extra checks or tasks, a check marked
# ok whose test rc is non-zero, truthy-but-not-True flags, duplicate JSON
# keys, symlinked or oversized artifacts, branch/commit disagreement).
# It never echoes report payloads (statements, test output) into the verdict.

_GATE_MAX_BYTES = 5 * 1024 * 1024
_GATE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_GATE_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")


def _gate_id(value) -> str:
    return value if isinstance(value, str) and _GATE_ID_RE.match(value) else "<invalid id>"


def _gate_json(path: Path, name: str, reasons: list[str]) -> dict | None:
    """Load a gate artifact: regular file only, no symlink, bounded, no dup keys."""
    try:
        # O_NONBLOCK: a planted FIFO must not hang the gate.
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        reasons.append(f"{name} is missing")
        return None
    except OSError as e:
        # ELOOP from O_NOFOLLOW: the artifact is a symlink.
        reasons.append(f"{name} is a symlink; refusing to follow it"
                       if path.is_symlink() else f"{name} is unreadable: {e.strerror or e}")
        return None
    try:
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode) or st.st_size > _GATE_MAX_BYTES:
            reasons.append(f"{name} is too large or not a regular file")
            return None
        chunks, remaining = [], _GATE_MAX_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except OSError as e:
        reasons.append(f"{name} is unreadable: {e.strerror or e}")
        return None
    finally:
        os.close(fd)
    if len(raw) > _GATE_MAX_BYTES:
        reasons.append(f"{name} is too large")
        return None

    def no_dups(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj

    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=no_dups)
    except (ValueError, UnicodeDecodeError) as e:
        reasons.append(f"{name} is unreadable JSON: {str(e)[:200]}")
        return None
    if not isinstance(data, dict):
        reasons.append(f"{name} must be a JSON object")
        return None
    return data


def _gate_tasks(rows, task_ids: list[str], source: str, reasons: list[str]) -> list[str]:
    """Task ids (from the DAG) not shown completed in ``rows``; records reasons."""
    if not isinstance(rows, dict):
        reasons.append(f"{source}: tasks must be an object")
        return list(task_ids)
    extras = sorted(set(rows) - set(task_ids))
    for extra in extras[:20]:  # bounded: a crafted artifact may name 100k
        reasons.append(f"{source}: unknown task {_gate_id(extra)}")
    if len(extras) > 20:
        reasons.append(f"{source}: {len(extras) - 20} more unknown tasks")
    incomplete = []
    for tid in task_ids:
        row = rows.get(tid)
        if not isinstance(row, dict) or row.get("status") != "completed":
            incomplete.append(tid)
            reasons.append(f"{source}: task {tid} is not completed")
    return incomplete


def acceptance_gate(plan_dir) -> dict:
    """Fail-closed pass/fail verdict for promoting a saved vibe build.

    Returns ``ok``/``verdict`` plus bounded ``reasons``; never raises for a
    bad plan/report/state -- every problem becomes a reason.  ``ok`` is True
    only when the plan still validates, report and state both say "passed"
    and agree on branch/base commit, every DAG task is completed in both,
    and every acceptance check in the current spec is present with its exact
    statement and mapped tests, each test ``ok is True`` with ``rc == 0``.
    """
    plan = Path(plan_dir).expanduser()
    reasons: list[str] = []
    gate = {"ok": False, "verdict": "fail", "plan_dir": str(plan), "title": None,
            "branch": None, "integration_commit": None,
            "checks": {"total": 0, "passed": 0, "failed": []},
            "tasks": {"total": 0, "completed": 0, "incomplete": []},
            "reasons": reasons}
    try:
        spec, tasks, waves = load_plan(plan)
    except Exception as e:  # invalid plan: a reason, not a crash
        reasons.append("invalid vibe plan: " + "".join(
            c if c.isprintable() else "?" for c in str(e))[:300])
        return gate
    title = spec.get("title")
    gate["title"] = "".join(c for c in title if c.isprintable())[:200] \
        if isinstance(title, str) else None
    task_ids = [t["id"] for t in tasks]
    checks_spec = {ac["id"]: ac for ac in spec.get("acceptance") or []}
    gate["tasks"]["total"] = len(task_ids)
    gate["checks"]["total"] = len(checks_spec)
    if not task_ids or not checks_spec:
        reasons.append("plan has no tasks or no acceptance checks")

    report = _gate_json(plan / REPORT_NAME, REPORT_NAME, reasons)
    state = _gate_json(plan / STATE_NAME, STATE_NAME, reasons)
    if report is None:
        gate["tasks"]["incomplete"] = list(task_ids)
        gate["checks"]["failed"] = sorted(checks_spec)
        return gate

    if report.get("status") != "passed":
        reasons.append(f"{REPORT_NAME}: status is not 'passed'")
    branch = report.get("branch")
    if not isinstance(branch, str) or len(branch) > 255 \
            or branch in ("main", "master") \
            or not _valid_branch(branch):
        reasons.append(f"{REPORT_NAME}: branch is missing, protected or invalid")
    else:
        gate["branch"] = branch
    for field in ("base_commit", "integration_commit"):
        value = report.get(field)
        if not isinstance(value, str) or not _GATE_SHA_RE.match(value):
            reasons.append(f"{REPORT_NAME}: {field} is not a commit id")
        elif field == "integration_commit":
            gate["integration_commit"] = value
    finished = report.get("finished_at")
    try:
        parsed = datetime.fromisoformat(finished) if isinstance(finished, str) else None
        if parsed is None or parsed.tzinfo is None:
            raise ValueError
    except ValueError:
        reasons.append(f"{REPORT_NAME}: finished_at is not an aware ISO timestamp")
    if report.get("waves") != waves:
        reasons.append(f"{REPORT_NAME}: waves differ from the current DAG")

    incomplete = _gate_tasks(report.get("tasks"), task_ids, REPORT_NAME, reasons)
    gate["tasks"]["incomplete"] = incomplete
    gate["tasks"]["completed"] = len(task_ids) - len(incomplete)

    acceptance = report.get("acceptance")
    failed: list[str] = []
    if not isinstance(acceptance, dict):
        reasons.append(f"{REPORT_NAME}: acceptance must be an object")
        failed = sorted(checks_spec)
    else:
        extras = sorted(set(acceptance) - set(checks_spec))
        for extra in extras[:20]:
            reasons.append(f"{REPORT_NAME}: unknown acceptance check {_gate_id(extra)}")
            failed.append(_gate_id(extra))
        if len(extras) > 20:
            reasons.append(f"{REPORT_NAME}: {len(extras) - 20} more "
                           "unknown acceptance checks")
            failed.append("<invalid id>")
        for ac_id, ac in checks_spec.items():
            row = acceptance.get(ac_id)
            ok = isinstance(row, dict) and row.get("ok") is True \
                and row.get("statement") == ac.get("statement")
            tests = row.get("tests") if isinstance(row, dict) else None
            # A check mapping to zero tests passes vacuously in the build
            # (all() of nothing); the gate requires actual test evidence.
            if not ac.get("tests") or not isinstance(tests, dict) \
                    or set(tests) != set(ac.get("tests") or []):
                ok = False
            else:
                for test_id in ac.get("tests") or []:
                    trow = tests.get(test_id)
                    if not isinstance(trow, dict) or trow.get("ok") is not True \
                            or type(trow.get("rc")) is not int or trow.get("rc") != 0:
                        ok = False
            if not ok:
                failed.append(ac_id)
                reasons.append(f"{REPORT_NAME}: acceptance check {ac_id} "
                               "has not passed against the current spec")
    gate["checks"]["failed"] = failed
    gate["checks"]["passed"] = len(checks_spec) - len(
        [f for f in failed if f in checks_spec])

    if state is not None:
        if state.get("status") != "passed":
            reasons.append(f"{STATE_NAME}: status is not 'passed'")
        if state.get("branch") != report.get("branch"):
            reasons.append(f"{STATE_NAME}: branch disagrees with {REPORT_NAME}")
        if state.get("base_commit") != report.get("base_commit"):
            reasons.append(f"{STATE_NAME}: base_commit disagrees with {REPORT_NAME}")
        _gate_tasks(state.get("tasks"), task_ids, STATE_NAME, reasons)

    gate["reasons"] = list(dict.fromkeys(
        "".join(c if c.isprintable() else "?" for c in r)[:300]
        for r in reasons))[:50]
    gate["ok"] = not gate["reasons"]
    gate["verdict"] = "pass" if gate["ok"] else "fail"
    return gate


def require_acceptance_gate(plan_dir) -> dict:
    """The gate as a check: return the verdict, or raise ``VibeBuildError``."""
    gate = acceptance_gate(plan_dir)
    if not gate["ok"]:
        raise VibeBuildError("vibe acceptance gate failed: "
                             + "; ".join(gate["reasons"][:8]))
    return gate
# Shareable Markdown status / acceptance report
# ---------------------------------------------------------------------------
# ``vibe status`` is terminal/JSON only, which is awkward to share or archive.
# The renderer below turns plan state into one self-contained Markdown file:
# waves, per-task status, declared tests, acceptance proof and failures.
# Everything interpolated comes from model/worker output or on-disk JSON, so
# it is treated as untrusted: control characters are stripped, Markdown and
# HTML metacharacters are escaped, fields are length-bounded, and local
# filesystem paths (plan dir, repo) are deliberately omitted.  The passed
# verdict is recomputed from task + acceptance results, never trusted from
# a status string alone.

_MD_ESCAPE = str.maketrans({c: "\\" + c for c in "\\`*_[]|#!~"})


def _clean(value, limit=500) -> str:
    """One-line, control-free, length-bounded text from an untrusted value."""
    text = "" if value is None else str(value)
    text = "".join(" " if c in "\t\n\r" else c for c in text
                   if c in "\t\n\r" or (ord(c) >= 0x20 and ord(c) != 0x7f))
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit].rstrip() + " … [truncated]"
    return text


def _md(value, limit=500) -> str:
    """Escaped inline Markdown prose (no links, HTML, headings or tables)."""
    text = _clean(value, limit).replace("&", "&amp;") \
        .replace("<", "&lt;").replace(">", "&gt;")
    return text.translate(_MD_ESCAPE) or "—"


def _code(value, limit=300) -> str:
    """Inline code span; backticks/newlines cannot break out of it."""
    text = _clean(value, limit).replace("`", "'") \
        .replace("<", "‹").replace(">", "›")
    return f"`{text}`" if text else "—"


def _code_list(values, limit=50) -> str:
    if not isinstance(values, (list, tuple)):
        return "—"
    items = [_code(v) for v in list(values)[:limit]]
    if len(values) > limit:
        items.append(f"… [{len(values) - limit} more, truncated]")
    return ", ".join(items) or "—"


def _fence(value, limit=1000) -> list[str]:
    """Fenced block whose fence outruns any backtick run in the content."""
    text = "" if value is None else str(value)
    text = "".join(c for c in text
                   if c in "\t\n" or (ord(c) >= 0x20 and ord(c) != 0x7f))
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if len(text) > limit:
        text = text[:limit].rstrip() + "\n… [truncated]"
    longest = max((len(m.group()) for m in re.finditer(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return [fence, text, fence] if text else []


def _load_json_object(path: Path, name: str) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise VibeBuildError(f"{name} is unreadable: {e}") from e
    if not isinstance(data, dict):
        raise VibeBuildError(f"{name} must contain a JSON object")
    return data


def _attempts(row: dict) -> int:
    value = row.get("attempts")
    return value if isinstance(value, int) and not isinstance(value, bool) \
        and value >= 0 else 0


def render_status_report(plan_dir) -> str:
    """Render a shareable Markdown status/acceptance report for a plan.

    Pure: reads the validated plan plus ``build-state.json`` /
    ``build-report.json`` when present and returns Markdown.  Corrupt state
    or report JSON raises ``VibeBuildError`` rather than rendering a guess;
    a plan that was never built renders as pending / not run.
    """
    plan = Path(plan_dir).expanduser()
    spec, tasks, waves = load_plan(plan)
    state = _load_json_object(plan / STATE_NAME, STATE_NAME) or {}
    report = _load_json_object(plan / REPORT_NAME, REPORT_NAME) or {}
    state_tasks = state.get("tasks") if isinstance(state.get("tasks"), dict) else {}
    report_tasks = report.get("tasks") if isinstance(report.get("tasks"), dict) else {}

    rows: dict[str, dict] = {}
    for task in tasks:
        row = {}
        for source in (report_tasks.get(task["id"]), state_tasks.get(task["id"])):
            if isinstance(source, dict):
                row.update(source)
        row.setdefault("status", "pending")
        rows[task["id"]] = row
    unknown = sorted((set(state_tasks) | set(report_tasks))
                     - {t["id"] for t in tasks})

    # Acceptance proof, recomputed: a check passes only when every mapped
    # test has a recorded passing result in the build report.
    proof = report.get("acceptance") if isinstance(
        report.get("acceptance"), dict) else {}
    checks = []
    tests_run = tests_passed = tests_total = 0
    for ac in spec.get("acceptance") or []:
        recorded = proof.get(ac["id"]) if isinstance(
            proof.get(ac["id"]), dict) else {}
        recorded_tests = recorded.get("tests") if isinstance(
            recorded.get("tests"), dict) else {}
        mapped = [t for t in (ac.get("tests") or []) if isinstance(t, str)]
        test_rows = []
        for test_id in mapped + [t for t in recorded_tests if t not in mapped]:
            result = recorded_tests.get(test_id)
            result = result if isinstance(result, dict) else None
            test_rows.append((test_id, result))
            if test_id in mapped:
                tests_total += 1
                if result is not None:
                    tests_run += 1
                    tests_passed += bool(result.get("ok"))
        ok = bool(mapped) and all(
            isinstance(recorded_tests.get(t), dict)
            and recorded_tests[t].get("ok") for t in mapped)
        checks.append({"id": ac["id"], "statement": ac.get("statement"),
                       "ok": ok, "ran": bool(recorded_tests),
                       "tests": test_rows})

    status = _clean(state.get("status") or report.get("status")
                    or "not-started", 60)
    completed = sum(r["status"] == "completed" for r in rows.values())
    checks_passed = sum(c["ok"] for c in checks)
    verdict_passed = (status == "passed" and completed == len(tasks)
                      and bool(checks) and checks_passed == len(checks))

    lines = [f"# Vibe status report: {_md(spec.get('title'), 200)}", ""]
    if spec.get("summary"):
        lines += [_md(spec["summary"], 1000), ""]
    lines += ["## Summary", "",
              f"- **Verdict:** {'PASSED' if verdict_passed else 'not passed'}",
              f"- **Build status:** {_md(status, 60)}",
              f"- **Tasks completed:** {completed}/{len(tasks)}",
              f"- **Acceptance checks passed:** {checks_passed}/{len(checks)}",
              f"- **Acceptance tests passed:** {tests_passed}/{tests_total} "
              f"({tests_run} run)"]
    for label, value in (("Branch", state.get("branch") or report.get("branch")),
                         ("Base commit", state.get("base_commit")
                          or report.get("base_commit")),
                         ("Integration commit", report.get("integration_commit")),
                         ("Updated", state.get("updated_at")),
                         ("Finished", report.get("finished_at"))):
        if value:
            lines.append(f"- **{label}:** {_code(value)}")
    recovered = state.get("recovered_interrupted") \
        or report.get("recovered_interrupted")
    if isinstance(recovered, list) and recovered:
        lines.append("- **Recovered after interruption:** "
                     + _code_list(recovered))
    if unknown:
        lines.append("- **Unknown task ids in build state:** "
                     + _code_list(unknown))
    lines.append("")

    lines += ["## Waves", ""]
    for i, wave in enumerate(waves, 1):
        lines.append(f"- **Wave {i}:** " + _code_list(wave))
    lines.append("")

    lines += ["## Tasks", "",
              "| Task | Title | Status | Attempts | Declared test |",
              "| --- | --- | --- | ---: | --- |"]
    for task in tasks:
        row = rows[task["id"]]
        lines.append(
            f"| {_code(task['id'])} | {_md(task['title'], 200)} "
            f"| {_md(row['status'], 60)} | {_attempts(row)} "
            f"| {_code(task['test'])} |")
    lines.append("")
    for task in tasks:
        row = rows[task["id"]]
        lines += [f"### {_code(task['id'])} — {_md(task['title'], 200)}", "",
                  f"- **Status:** {_md(row['status'], 60)} "
                  f"(attempts: {_attempts(row)})",
                  f"- **Depends on:** {_code_list(task['depends_on'])}",
                  f"- **Files:** {_code_list(task['files'])}",
                  f"- **Declared test:** {_code(task['test'])}",
                  f"- **Acceptance:** {_code_list(task['acceptance'])}"]
        for label, key in (("Model", "model"), ("Commit", "commit"),
                           ("Integrated commit", "integrated_commit")):
            if row.get(key):
                lines.append(f"- **{label}:** {_code(row[key])}")
        if row.get("changed"):
            lines.append(f"- **Changed:** {_code_list(row['changed'])}")
        if row.get("error"):
            lines.append(f"- **Error:** {_md(row['error'], 2000)}")
        lines.append("")

    lines += ["## Acceptance proof", ""]
    for check in checks:
        state_word = "passed" if check["ok"] else \
            ("failed" if check["ran"] else "not run")
        lines += [f"### {_code(check['id'])} — {state_word}", "",
                  _md(check["statement"], 1000), ""]
        for test_id, result in check["tests"]:
            if result is None:
                lines.append(f"- {_code(test_id)}: not run")
                continue
            rc = result.get("rc")
            rc_text = f"rc={rc}" if isinstance(rc, int) \
                and not isinstance(rc, bool) else "rc=unknown"
            lines.append(f"- {_code(test_id)}: "
                         f"{'passed' if result.get('ok') else 'failed'} "
                         f"({rc_text})")
            lines += _fence(result.get("output_tail")
                            or result.get("output"))
        lines.append("")

    lines += ["## Failures", ""]
    failures = []
    for task in tasks:
        row = rows[task["id"]]
        if row["status"] in ("failed", "blocked") or row.get("error"):
            failures.append(f"- **Task {_code(task['id'])}** "
                            f"({_md(row['status'], 60)}): "
                            f"{_md(row.get('error') or 'no error recorded', 2000)}")
    for check in checks:
        for test_id, result in check["tests"]:
            if result is not None and not result.get("ok"):
                failures.append(f"- **Acceptance {_code(check['id'])}** test "
                                f"{_code(test_id)} failed")
    lines += failures or ["No failures recorded."]
    lines.append("")
    return "\n".join(lines)


def export_status_report(plan_dir, out_path=None) -> Path:
    """Write :func:`render_status_report` to a new Markdown file.

    Defaults to ``status-report.md`` inside the plan directory.  Refuses to
    overwrite anything and refuses symlinks: an existing destination (file,
    directory or dangling symlink), a symlinked explicit parent directory,
    or a missing parent all raise ``VibeBuildError`` and write nothing.
    The file is created ``O_EXCL | O_NOFOLLOW`` under a pinned parent
    directory fd, mode 644 so it can be shared as-is.
    """
    plan = Path(plan_dir).expanduser()
    explicit = out_path is not None
    dest = Path(out_path).expanduser() if explicit else plan / STATUS_REPORT_NAME
    if not dest.name or dest.name in (".", ".."):
        raise VibeBuildError(f"invalid report destination: {dest}")
    parent = dest.parent if str(dest.parent) else Path(".")
    if explicit and parent.is_symlink():
        raise VibeBuildError(f"refusing symlinked report directory: {parent}")
    if not parent.is_dir():
        raise VibeBuildError(f"report directory does not exist: {parent}")
    if os.path.lexists(dest):
        raise VibeBuildError(f"refusing to overwrite existing file: {dest}")
    text = render_status_report(plan)  # render first: no partial file on error
    flags = os.O_DIRECTORY | (os.O_NOFOLLOW if explicit else 0)
    try:
        parent_fd = os.open(parent, flags)
    except OSError as e:
        raise VibeBuildError(f"cannot open report directory {parent}: {e}") from e
    try:
        try:
            fd = os.open(dest.name,
                         os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o644, dir_fd=parent_fd)
        except FileExistsError:
            raise VibeBuildError(
                f"refusing to overwrite existing file: {dest}") from None
        except OSError as e:
            raise VibeBuildError(f"cannot create report {dest}: {e}") from e
        try:
            os.fchmod(fd, 0o644)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            try:
                os.unlink(dest.name, dir_fd=parent_fd)
            except OSError:
                pass
            raise
    finally:
        os.close(parent_fd)
    return dest


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def _task_prompt(spec: dict, task: dict, failure: str | None) -> str:
    checks = {ac["id"]: ac for ac in spec.get("acceptance") or []}
    lines = [
        "You are a megacook vibe-build worker inside a git worktree of the "
        "target repository; the current directory is the repository root.",
        "",
        f"PROJECT: {spec.get('title')}",
        str(spec.get("summary") or ""),
        "",
        f"TASK {task['id']}: {task['title']}",
        "Files you may touch (nothing else): " + ", ".join(task["files"]),
        f"Declared test that must pass: {task['test']}",
        "Acceptance checks:",
    ]
    for ac_id in task["acceptance"]:
        ac = checks.get(ac_id) or {}
        lines.append(f"- {ac_id}: {ac.get('statement', '')}")
    lines += [
        "",
        "RULES:",
        "- Edit only the files listed above. Changes anywhere else are rejected.",
        "- Never run git commit, git push, git checkout, git reset, or touch .git.",
        "- Do not add dependencies or read/write outside the current directory.",
        f"- Verify with the declared test: {task['test']}",
        "- Reply with one short line saying what you changed.",
    ]
    if failure:
        lines += ["", "YOUR PREVIOUS ATTEMPT FAILED:", failure[-2000:],
                  "Fix this failure. Do not repeat the same mistake."]
    return "\n".join(lines)


def build_plan(plan_dir, repo, worker, **kw) -> dict:
    """Execute the plan's DAG against ``repo`` and return the report dict.

    Raises ``VibeBuildError`` when the run must refuse to start.  Otherwise
    returns a report whose ``status`` is ``"passed"`` only when every task
    completed and every acceptance check's tests pass.  One build per plan
    directory at a time: a second concurrent run is refused, not merged.
    """
    _validate_pool_bounds(kw.get("max_parallel", 4), kw.get("retries", 1),
                          kw.get("test_timeout", 900.0))
    plan = Path(plan_dir).expanduser().resolve()
    if not plan.is_dir():
        raise VibeBuildError(f"invalid vibe plan: {plan}: missing spec.md")
    lock_path = plan / ".vibe-build.lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise VibeBuildError(
                "another vibe build is already running for this plan directory") from None
        return _build_plan_locked(plan_dir, repo, worker, **kw)
    finally:
        os.close(fd)


def _build_plan_locked(plan_dir, repo, worker, *, branch=None, max_parallel=4, retries=1,
                       work_root=None, test_runner=None, test_timeout=900.0,
                       sandbox_check=None, kill_switch_check=None,
                       kill_switch_path=None) -> dict:
    max_parallel, retries, test_timeout = _validate_pool_bounds(
        max_parallel, retries, test_timeout)
    plan = Path(plan_dir).expanduser().resolve()
    repo_path = Path(repo).expanduser().resolve()
    spec, tasks, waves = load_plan(plan)
    by_id = {t["id"]: t for t in tasks}

    # --- refuse-to-start gates, before touching anything -------------------
    if sandbox_check is None:
        from ..selfbuild.sandbox import sandbox_available
        sandbox_check = sandbox_available
    if not sandbox_check():
        raise VibeBuildError("bubblewrap (bwrap) is not installed; refusing to run "
                             "vibe build unsandboxed")
    if getattr(worker, "sandbox", True) is False:
        raise VibeBuildError("worker is configured without the sandbox; refusing to run")
    kill_check = kill_switch_check or (lambda: _default_kill_switch(kill_switch_path))
    if kill_check():
        raise VibeBuildError("kill switch is active; refusing to run vibe build")
    probe = _git(repo_path, "rev-parse", "--show-toplevel", "HEAD", check=False) \
        if repo_path.is_dir() else None
    if probe is None or probe.returncode != 0:
        raise VibeBuildError(f"not a git repository: {repo_path}")
    top, head = probe.stdout.strip().splitlines()[:2]
    repo_path = Path(top).resolve()
    if plan == repo_path or repo_path in plan.parents:
        raise VibeBuildError("plan directory is inside the target repository; "
                             "build state would dirty the user's working tree")
    root = Path(work_root).expanduser().resolve() if work_root else plan / ".vibe-build"
    if root == repo_path or repo_path in root.parents:
        raise VibeBuildError("work root is inside the target repository; refusing")
    dirty = _git(repo_path, "status", "--porcelain").stdout.strip()
    if dirty:
        raise VibeBuildError("target repository has uncommitted changes; refusing to "
                             "build:\n" + "\n".join(dirty.splitlines()[:10]))
    current = _git(repo_path, "symbolic-ref", "--quiet", "--short", "HEAD",
                   check=False).stdout.strip()
    branch = branch or default_branch(plan)
    if branch in ("main", "master") or branch == current or not _valid_branch(branch):
        raise VibeBuildError(f"refusing integration branch {branch!r} "
                             "(protected, current, or invalid)")

    # --- state / resume ------------------------------------------------------
    state_path = plan / STATE_NAME
    state = _read_state(state_path)
    if state is not None:
        if state.get("repo") not in (None, str(repo_path)):
            raise VibeBuildError(f"build state is for repository {state.get('repo')}, "
                                 f"not {repo_path}; refusing to mix runs")
        if state.get("branch") not in (None, branch):
            raise VibeBuildError(f"build state uses branch {state.get('branch')}, "
                                 f"not {branch}; pass --branch {state.get('branch')} to resume")
    elif _branch_exists(repo_path, branch):
        raise VibeBuildError(f"integration branch {branch} already exists but there is "
                             "no build state; refusing to clobber it (pass --branch)")
    if state is None:
        state = {"plan_dir": str(plan), "repo": str(repo_path), "branch": branch,
                 "base_commit": head, "status": "running", "tasks": {},
                 "recovered_interrupted": [], "started_at": _now()}
    state["status"] = "running"
    state.setdefault("base_commit", head)
    state.setdefault("repo", str(repo_path))
    state.setdefault("branch", branch)
    rows: dict[str, dict] = state.setdefault("tasks", {})
    for task in tasks:
        rows.setdefault(task["id"], {"status": "pending", "attempts": 0})
    recovered = []
    for task in tasks:
        row = rows[task["id"]]
        if row.get("status") == "running":
            # Interrupted with unknown side effects: report it and rebuild
            # from a clean worktree rather than trusting partial edits.
            recovered.append(task["id"])
            row.update(status="pending", error="interrupted; rebuilt from clean worktree")
            _remove_worktree(repo_path, root / "worktrees" / task["id"])
        elif row.get("status") in ("failed", "blocked"):
            row.update(status="pending", attempts=0, error=None)
    if recovered:
        state["recovered_interrupted"] = sorted(
            set(state.get("recovered_interrupted") or []) | set(recovered))
    if not _branch_exists(repo_path, branch):
        _git(repo_path, "branch", branch, state["base_commit"])
    # A completed task whose integrated commit is no longer on the branch
    # (branch reset by hand) must be rebuilt, along with its dependents.
    stale = {tid for tid, row in rows.items()
             if row.get("status") == "completed"
             and not _is_ancestor(repo_path, row.get("integrated_commit") or "", branch)}
    if stale:
        changed = True
        while changed:
            changed = False
            for task in tasks:
                if task["id"] not in stale and stale & set(task["depends_on"]):
                    stale.add(task["id"])
                    changed = True
        for tid in stale:
            rows[tid].update(status="pending", attempts=0, integrated_commit=None,
                             error="integrated commit no longer on the branch; rebuilding")

    lock = threading.Lock()

    def persist() -> None:
        with lock:
            state["updated_at"] = _now()
            _write_private(state_path, state)

    persist()
    integration = root / "integration"
    _add_worktree(repo_path, integration, branch, branch=branch)
    # Our dedicated worktree may hold an interrupted cherry-pick; reset it.
    _git(integration, "cherry-pick", "--abort", check=False)
    _git(integration, "reset", "--hard", "HEAD", check=False)
    _git(integration, "clean", "-fd", check=False)

    run_test = test_runner or (lambda wt, tid: _default_test_runner(
        wt, tid, timeout=test_timeout))
    max_attempts = retries + 1

    def attempt_task(task: dict, base_ref: str, failure: str | None) -> dict:
        """One worker attempt in a fresh worktree. Returns a result dict."""
        wt = root / "worktrees" / task["id"]
        _add_worktree(repo_path, wt, base_ref)
        marker_path = wt / ".git"
        marker = marker_path.read_bytes() if marker_path.is_file() else None
        prompt = _task_prompt(spec, task, failure)
        try:
            res = worker.run_with_failover(prompt, workdir=wt, rotate=0)
        except Exception as e:  # worker could not start / crashed
            return {"ok": False, "error": f"worker error: {e}"[:400], "worktree": str(wt)}
        if not getattr(res, "ok", False):
            return {"ok": False, "worktree": str(wt),
                    "error": f"worker failed: {getattr(res, 'error', None) or 'no answer'}"[:400]}
        violations, changed = _scope_and_changed(wt, task, git_marker=marker)
        if violations:
            return {"ok": False, "worktree": str(wt),
                    "error": "rejected: " + "; ".join(violations[:5])}
        if not changed:
            return {"ok": False, "worktree": str(wt),
                    "error": "worker changed no files"}
        test = _test_result(run_test(wt, task["test"]))
        if not test["ok"]:
            tail = test["output_tail"][-1500:]
            return {"ok": False, "worktree": str(wt),
                    "error": f"declared test {task['test']} failed "
                             f"(rc={test.get('rc')}): {tail}"[:2000]}
        # Re-check scope: the sandboxed test itself must not smuggle edits in.
        violations, changed = _scope_and_changed(wt, task, git_marker=marker)
        if violations:
            return {"ok": False, "worktree": str(wt),
                    "error": "rejected after test: " + "; ".join(violations[:5])}
        if not changed:
            return {"ok": False, "worktree": str(wt),
                    "error": "worker changed no files"}
        _git(wt, "add", "-A", "--", *changed)
        _git(wt, "commit", "--no-verify", "-m",
             f"vibe-build {task['id']}: {task['title']}")
        commit = _git(wt, "rev-parse", "HEAD").stdout.strip()
        model = getattr(res, "model", None)
        return {"ok": True, "worktree": str(wt), "commit": commit,
                "changed": changed,
                "model": model if isinstance(model, str) else None}

    def run_task(task: dict, base_ref: str) -> dict:
        """Bounded retries for worker/scope/test failures, in parallel waves."""
        failure = None
        result = {"ok": False, "error": "not attempted"}
        attempts = 0
        for _ in range(max_attempts):
            attempts += 1
            try:
                result = attempt_task(task, base_ref, failure)
            except Exception as e:
                result = {"ok": False, "error": f"attempt error: {e}"[:400],
                          "worktree": str(root / "worktrees" / task["id"])}
            result["attempts"] = attempts
            if result["ok"]:
                break
            failure = result["error"]
        return result

    for wave in waves:
        runnable = []
        for tid in wave:
            row = rows[tid]
            if row["status"] == "completed":
                continue
            blockers = [d for d in by_id[tid]["depends_on"]
                        if rows[d]["status"] != "completed"]
            if blockers:
                row.update(status="blocked",
                           error="blocked by " + ", ".join(blockers))
                persist()
            else:
                runnable.append(by_id[tid])
        if not runnable:
            continue
        if kill_check():
            raise VibeBuildError("kill switch became active; stopping vibe build "
                                 "(state persisted, re-run to resume)")
        wave_base = _git(repo_path, "rev-parse", branch).stdout.strip()
        for task in runnable:
            rows[task["id"]].update(status="running", error=None)
        persist()
        results: dict[str, dict] = {}
        with ThreadPoolExecutor(max_workers=min(max_parallel, len(runnable))) as pool:
            futures = {pool.submit(run_task, task, wave_base): task
                       for task in runnable}
            for future in as_completed(futures):
                task = futures[future]
                results[task["id"]] = future.result()
        # Integrate in deterministic wave order; a conflict gets the
        # remaining retry budget against the current integration tip.
        for task in runnable:
            row = rows[task["id"]]
            result = results[task["id"]]
            row["attempts"] = int(row.get("attempts") or 0) + result.get("attempts", 1)
            while True:
                if not result["ok"]:
                    row.update(status="failed", error=result["error"])
                    break
                ok, detail = _cherry_pick(integration, result["commit"])
                if ok:
                    integrated = _git(repo_path, "rev-parse", branch).stdout.strip()
                    row.update(status="completed", error=None,
                               commit=result["commit"],
                               integrated_commit=integrated,
                               changed=result.get("changed"),
                               model=result.get("model"))
                    _remove_worktree(repo_path, Path(result["worktree"]))
                    break
                if row["attempts"] >= max_attempts:
                    row.update(status="failed",
                               error=f"merge conflict integrating {task['id']}: {detail}")
                    break
                tip = _git(repo_path, "rev-parse", branch).stdout.strip()
                try:
                    result = attempt_task(
                        task, tip,
                        f"Integrating your previous attempt conflicted: {detail}")
                except Exception as e:
                    result = {"ok": False, "error": f"attempt error: {e}"[:400]}
                row["attempts"] += 1
            persist()

    # --- final integration tests + report ------------------------------------
    acceptance = {}
    all_checks_pass = True
    for ac in spec.get("acceptance") or []:
        test_rows = {}
        for test_id in ac.get("tests") or []:
            try:
                result = _test_result(run_test(integration, test_id))
            except Exception as e:
                result = {"ok": False, "rc": None, "output_tail": f"test error: {e}"}
            test_rows[test_id] = {"ok": result["ok"], "rc": result["rc"],
                                  "output_tail": result["output_tail"][-1000:]}
            all_checks_pass = all_checks_pass and result["ok"]
        acceptance[ac["id"]] = {"statement": ac.get("statement"),
                                "ok": all(r["ok"] for r in test_rows.values()),
                                "tests": test_rows}
    all_tasks_done = all(rows[t["id"]]["status"] == "completed" for t in tasks)
    passed = bool(all_tasks_done and all_checks_pass)
    state["status"] = "passed" if passed else "failed"
    persist()
    report = {
        "plan_dir": str(plan), "repo": str(repo_path), "branch": branch,
        "base_commit": state["base_commit"],
        "integration_commit": _git(repo_path, "rev-parse", branch).stdout.strip(),
        "status": state["status"], "waves": waves,
        "tasks": {tid: dict(row) for tid, row in rows.items()},
        "acceptance": acceptance,
        "recovered_interrupted": state.get("recovered_interrupted") or [],
        "finished_at": _now(),
    }
    _write_private(plan / REPORT_NAME, report)
    _remove_worktree(repo_path, integration)
    return report
