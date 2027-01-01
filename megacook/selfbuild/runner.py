"""The build loop: one plain request -> worktree -> worker rounds -> tests -> gates
-> commit -> push -> draft pull request, resumable from the checkpoint.

Every stage is idempotent and recorded in the job checkpoint (``.checkpoint``)
before the next one starts:

``prepared``   a git worktree on branch ``selfbuild/<id>`` exists
``built``      the worker changed files and the test command passed
``gated``      the tests, gitleaks and the gpt-oss security gate all passed
``committed``  the change is committed on the self-build branch
``pushed``     the branch is on the fork remote
``done``       the pull request exists (or no PR repo was configured)

A resumed job continues from its saved stage: a job killed after the push never
re-runs the worker, and a job whose PR already exists never opens a second one.
A job that cannot converge is *parked* with a reason instead of retrying
forever (max rounds, the same failure signature ``stuck_after`` times, a gate
refusing the change).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .checkpoint import CheckpointError, JobStore, atomic_write_text, job_title
from .sandbox import SANDBOX_PATH, bwrap_argv, masked_paths, sandbox_available
from .worker import WorkerError

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
JUNK_PARTS = ("__pycache__", ".pytest_cache", ".mypy_cache")

# Capture bounds (#481): tests/gates run worker-written code and only a
# small tail of their output is ever used, so retain a capped tail and
# drain-and-discard the rest instead of buffering a flood in this
# long-running service.  git/gh output is parsed, so retain a capped head
# and fail closed on overflow rather than silently truncating.
_TAIL_CAPTURE_BYTES = 256 * 1024
_GIT_CAPTURE_BYTES = 8 * 1024 * 1024
_GH_CAPTURE_BYTES = 1024 * 1024
_MAX_CAPTURE_BYTES = 64 * 1024 * 1024
_PIPE_GRACE_SECONDS = 0.5
_REAP_SECONDS = 5.0
_MAX_RUN_TIMEOUT = 86400.0


@dataclass
class _BoundedProc:
    returncode: int
    stdout: str
    stderr: str
    overflow: bool = False


def _kill_group(proc) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def _drain(stream, cap: int, keep: str, sink: bytearray, overflow: list,
           lock: threading.Lock, _proc) -> None:
    # _proc is held so the Popen object (and its pipe fds) outlives a
    # grandchild that escaped the process group holding the pipes: the
    # reader stays a daemon draining boundedly until EOF, because closing
    # the stream from another thread blocks until that EOF anyway.
    total = 0
    try:
        while True:
            chunk = stream.read1(65536)
            if not chunk:
                return
            total += len(chunk)
            if total > cap:
                overflow[0] = True
            with lock:
                if keep == "head":
                    room = cap - len(sink)
                    if room > 0:
                        sink.extend(chunk[:room])
                else:
                    sink.extend(chunk)
                    if len(sink) > 2 * cap:
                        del sink[:len(sink) - cap]
    except (OSError, ValueError):
        return


def _run_bounded(argv, *, cwd=None, timeout: float, env=None,
                 cap_bytes: int, keep: str = "tail") -> _BoundedProc:
    """Run argv draining both pipes with bounded retention.

    Timeout kills the whole process group (a grandchild must not outlive
    the gate unsupervised) and raises TimeoutExpired like subprocess.run.
    A grandchild still holding the pipes after the leader exits gets a
    short grace, then the same group kill; one that escaped the group
    (setsid) cannot stall the caller — its daemon reader keeps draining
    into the bounded sink until EOF.
    """
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not 0 < timeout <= _MAX_RUN_TIMEOUT
            or not math.isfinite(timeout)):
        raise ValueError(f"run timeout must be in (0, {_MAX_RUN_TIMEOUT:g}]s, "
                         f"got {timeout!r}")
    cap = max(1, min(int(cap_bytes), _MAX_CAPTURE_BYTES))
    proc = subprocess.Popen(
        [str(part) for part in argv], cwd=str(cwd) if cwd is not None else None,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, env=env, start_new_session=True)
    sinks = [bytearray(), bytearray()]
    locks = [threading.Lock(), threading.Lock()]
    overflows = [[False], [False]]
    readers = [threading.Thread(target=_drain,
                                 args=(stream, cap, keep, sink, overflow,
                                       lock, proc),
                                 daemon=True)
               for stream, sink, overflow, lock
               in zip((proc.stdout, proc.stderr), sinks, overflows, locks)]
    for reader in readers:
        reader.start()

    def finish_readers() -> None:
        # Shared deadlines: joining each reader for the full grace in
        # sequence would multiply the stall by the number of pipes.
        deadline = time.monotonic() + _PIPE_GRACE_SECONDS
        for reader in readers:
            reader.join(timeout=max(0.0, deadline - time.monotonic()))
        if any(reader.is_alive() for reader in readers):
            _kill_group(proc)
            # SIGKILL EOF is immediate for in-group grandchildren; a
            # setsid escapee will never EOF, so do not wait the full reap.
            deadline = time.monotonic() + 2.0
            for reader in readers:
                reader.join(timeout=max(0.0, deadline - time.monotonic()))

    try:
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        try:
            proc.wait(timeout=_REAP_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        finish_readers()
        raise subprocess.TimeoutExpired(argv, timeout) from None
    finish_readers()
    # Snapshot under the locks: a reader for an escaped grandchild may
    # still be draining (boundedly) after the leader has exited.
    snapshots = []
    for sink, lock in zip(sinks, locks):
        with lock:
            if keep == "tail" and len(sink) > cap:
                del sink[:len(sink) - cap]
            snapshots.append(bytes(sink))
    return _BoundedProc(
        returncode=rc,
        stdout=snapshots[0].decode("utf-8", errors="replace"),
        stderr=snapshots[1].decode("utf-8", errors="replace"),
        overflow=overflows[0][0] or overflows[1][0])


class GitError(RuntimeError):
    """A git command the build depends on failed."""


class GitOutputTooLarge(GitError):
    """Git output exceeded the capture cap; truncated output is refused."""


@dataclass
class BuildConfig:
    """Everything the build loop needs to know.  No config.toml required."""

    repo: Path
    base: str = "main"                 # git ref the self-build branch starts from
    base_branch: str = "main"          # PR base branch on the PR repo
    work_root: Path | None = None      # default: <state>/selfbuild/worktrees
    test_cmd: str = "python3 -m pytest -q"
    test_timeout: float = 900.0
    max_rounds: int = 3                # worker attempts before the job parks
    stuck_after: int = 2               # identical failure signature this many times -> stuck
    gates: tuple = ("tests", "gitleaks", "secgate")
    gitleaks_bin: str = "gitleaks"
    secgate_cmd: tuple = ()            # default: <python> -m megacook secgate --kind code --file {patch}
    allow_missing_gates: bool = False  # False: a missing gate blocks the PR
    fork_remote: str = "origin"        # git remote the self-build branch is pushed to
    fork_owner: str = "Woozyrabbit"    # fork owner prefix for `gh pr create --head`
    pr_repo: str | None = None         # upstream repo (owner/name) for the PR; None -> no PR
    pr_draft: bool = True
    gh_bin: str = "gh"
    git_name: str = "megacook-selfbuild"
    git_email: str = "selfbuild@localhost"
    max_artifact_chars: int = 20000    # cap on the diff handed to the security gate
    notify = None                      # callable(str) for progress lines


def default_secgate_cmd() -> tuple:
    return (sys.executable, "-m", "megacook", "secgate", "--kind", "code", "--file", "{patch}")


# --------------------------------------------------------------------------- git

def git(repo, *args, check: bool = True, timeout: float = 300.0,
        env: dict | None = None,
        max_output_bytes: int = _GIT_CAPTURE_BYTES) -> _BoundedProc:
    # Non-UTF-8 bytes decode with replacement (see _run_bounded): a staged
    # latin-1 byte must not raise UnicodeDecodeError out of the gates, and
    # the replacement character still carries the surrounding text into
    # the scanned diff.  Overflow fails closed even with check=False: a
    # truncated status/diff would hide worker files from the gates.
    proc = _run_bounded(["git", "-C", str(repo), *args], timeout=timeout,
                        env={**os.environ, **env} if env else None,
                        cap_bytes=max_output_bytes, keep="head")
    if proc.overflow:
        raise GitOutputTooLarge(
            f"git {' '.join(args[:3])} output exceeded "
            f"{max_output_bytes} bytes; refusing truncated output")
    if check and proc.returncode != 0:
        detail = ((proc.stderr or "") + (proc.stdout or "")).strip()[-400:]
        raise GitError(f"git {' '.join(args[:3])} failed ({proc.returncode}): {detail}")
    return proc


GITATTRIBUTES_NAME = ".gitattributes"


def staged_gitattributes(worktree) -> list[str]:
    """Reasons a staged tree could hide file content from the security-gate diff.

    A worker-written `.gitattributes` (`*.py -diff`, `*.py binary`) or a
    `.git/info/attributes` entry makes git omit a file's content from
    `git diff --cached`, so the gate would scan nothing for it.  Fail closed:
    any staged .gitattributes file, or an attributes file inside the git dir,
    is refused before the diff is read.
    """
    reasons = []
    proc = git(worktree, "diff", "--cached", "--name-only", "-z", check=False)
    if proc.returncode != 0:
        reasons.append("could not list the staged files")
    else:
        names = [n for n in (proc.stdout or "").split("\0") if n]
        reasons.extend(n for n in names if Path(n).name == GITATTRIBUTES_NAME)
    info = git(worktree, "rev-parse", "--git-path", "info/attributes", check=False)
    if info.returncode == 0:
        attr = Path((info.stdout or "").strip())
        if not attr.is_absolute():
            attr = Path(worktree) / attr
        try:
            if attr.exists() and attr.stat().st_size > 0:
                reasons.append(str(attr))
        except OSError:
            reasons.append(str(attr))
    return reasons


def changed_files(worktree) -> list[str]:
    """Paths the worker created or modified (git status, junk filtered out)."""
    proc = git(worktree, "status", "--porcelain", check=False)
    out = []
    for line in (proc.stdout or "").splitlines():
        if len(line) < 4:
            continue
        path = line[3:].strip()
        if " -> " in path:  # rename
            path = path.split(" -> ", 1)[1].strip()
        path = path.strip('"')
        if any(part in path for part in JUNK_PARTS) or path.endswith(".pyc"):
            continue
        if path not in out:
            out.append(path)
    return out


def failure_signature(output: str) -> dict:
    """A short, comparable signature of *what* failed (not the whole tail)."""
    text = ANSI_RE.sub("", output or "")
    # Key on the failing test ids, not the assertion values: the same test
    # failing with "assert 5 == 6" then "assert 4 == 6" is the same failure.
    ids = set()
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("FAILED ", "FAIL ", "ERROR ")):
            ids.add(stripped.split(" - ", 1)[0].strip())
    ids = sorted(ids)
    if not ids:
        for line in reversed(text.splitlines()):
            if re.search(r"\b\d+\s+(failed|error)", line):
                ids = [line.strip()[:200]]
                break
    if not ids:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        ids = [lines[-1][:200]] if lines else ["empty-output"]
    joined = " | ".join(ids[:20])
    return {"sig": hashlib.sha1(joined.encode("utf-8")).hexdigest()[:12], "text": joined[:500]}


# --------------------------------------------------------------------------- prompt

def build_prompt(job: dict, round_no: int, failure_tail: str | None, test_cmd: str) -> str:
    parts = [
        "You are megacook's build worker. You are inside a git worktree of the repository; "
        "the current directory is the repository root.",
        "",
        "REQUEST:",
        job["request"],
        "",
        "RULES:",
        "- Implement exactly this request with the smallest clean change.",
        "- Edit files in the current directory only. Do not read or write outside it.",
        "- Never run git commit, git push, git checkout, git reset, or any command that "
        "rewrites history or touches a remote.",
        "- Do not add dependencies.",
        "- Keep existing tests passing and add or update a test that proves the change.",
        f"- Verify with: {test_cmd}",
        "- When finished, reply with one short line saying what you changed.",
    ]
    if failure_tail:
        parts += [
            "",
            f"YOUR PREVIOUS ATTEMPT (round {round_no - 1}) DID NOT PASS THE TESTS. "
            "Test output tail:",
            "```",
            failure_tail[-3000:],
            "```",
            "Fix this failure. Do not repeat the same mistake.",
        ]
    return "\n".join(parts)


# --------------------------------------------------------------------------- stages

def prepare_worktree(job: dict, store: JobStore, cfg: BuildConfig) -> Path:
    """Create (or reuse) the job's git worktree on its self-build branch."""
    repo = Path(cfg.repo).expanduser()
    if not (repo / ".git").exists() and not (repo / ".git").is_file():
        raise GitError(f"not a git checkout: {repo}")
    branch = job["branch"]
    if branch in ("main", "master", cfg.base_branch):
        raise GitError(f"refusing to build on protected branch {branch!r}")
    work_root = Path(cfg.work_root or store.work_root()).expanduser()
    wt = work_root / job["id"]
    if (wt / ".git").exists():
        return wt
    if wt.exists():
        shutil.rmtree(wt)
    work_root.mkdir(parents=True, exist_ok=True)
    git(repo, "worktree", "prune", check=False)
    exists = git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}",
                 check=False).returncode == 0
    if exists:
        git(repo, "worktree", "add", str(wt), branch)
    else:
        git(repo, "worktree", "add", "-b", branch, str(wt), cfg.base)
    return wt


def test_env(worktree) -> dict:
    """The environment the test command runs in.

    Deliberately minimal: the tests get no provider keys or tokens (the service
    loads them from ``~/.config/megacook/env``, and existing tests such as
    ``test_secgate.py`` assume an empty environment — leaking the keys into
    pytest makes them fail).  ``TMPDIR`` is pointed at a scratch dir next to the
    worktree (not ``/tmp``): the sandbox tests run ``bwrap`` with a private
    ``--tmpfs /tmp``, so a tmp_path under ``/tmp`` does not exist inside it.
    """
    env = {}
    for key in ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LANGUAGE",
                "TZ", "VIRTUAL_ENV", "PYTHONPATH", "GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL"):
        if key in os.environ:
            env[key] = os.environ[key]
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    wt = Path(worktree)
    tmp = wt.parent / ".testtmp" / wt.name
    tmp.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(tmp)
    return env


def _bwrap_env() -> dict:
    """Minimal environment for the *bwrap process itself* (no provider keys).

    The command inside the sandbox gets its own clean environment from
    ``bwrap_argv`` (``--clearenv`` + four setenv values); this dict only has to
    be enough to exec bwrap and its namespace helpers.
    """
    return {"PATH": SANDBOX_PATH, "LANG": os.environ.get("LANG", "C.UTF-8")}


def _under(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _masked_by_sandbox(path: Path, home: Path) -> bool:
    """True when one of the sandbox's tmpfs masks would hide *path*.

    Uses the sandbox's own mask list (home, /run, sibling homes, /root, the
    scratch dirs, the credential dirs) so a tool or venv under a sibling home
    or /root is re-bound instead of silently vanishing.
    """
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    for root in masked_paths(home):
        if _under(path, root) or _under(resolved, root):
            return True
    return False


def _venv_prefix(path: Path) -> Path | None:
    """The virtualenv root for an interpreter/script inside a venv, if any."""
    for parent in (path.parent, path.parent.parent):
        if (parent / "pyvenv.cfg").exists():
            return parent
    return None


def _symlink_chain(path: Path) -> list[Path]:
    """*path* followed through symlinks, stopping at the first non-symlink."""
    seen: set[Path] = set()
    cur = path
    chain = [cur]
    while cur.is_symlink() and cur not in seen:
        seen.add(cur)
        target = cur.readlink()
        cur = target if target.is_absolute() else cur.parent / target
        chain.append(cur)
    final = path.resolve()
    if final not in chain:
        chain.append(final)
    return chain


def _python_base(target: Path, home: Path | None = None) -> Path | None:
    """Install prefix of a real python binary (e.g. uv-managed CPython).

    Refuses generic prefixes: a python at ``~/.local/bin/python3`` would make
    ``parent.parent`` the whole of ``~/.local`` (keyrings, credentials, tool
    config) and ``~/bin/python3`` would make it all of home.  Only a dedicated
    install tree is safe to bind; the symlink-chain loop still finds the real
    prefix for a shim there.
    """
    if not target.name.lower().startswith("python"):
        return None
    base = target.parent.parent
    if home is not None:
        home = home.resolve()
        if base.resolve() in (home, Path("/"), Path("/usr"), Path("/usr/local")):
            return None
        if base.name == ".local" and base.parent.resolve() == home:
            return None
    if (base / "lib").is_dir() and (base / "bin").is_dir():
        return base
    return None


def _sandbox_command(argv: list[str], *, workdir, ro_files=(), home=None) -> tuple[list[str], list]:
    """Resolve the command for bwrap and re-bind tools the tmpfs home would hide.

    Commands under the real home (the venv python, a gitleaks or secgate
    binary installed in ~/.local/bin) are invisible inside the sandbox because
    ``$HOME`` is a tmpfs.  Bind the venv prefix and the real python install
    behind its symlinked interpreter read-only after the tmpfs; for a plain
    script bind the resolved file itself.  A bare name that resolves to a
    masked location is rewritten to the resolved path.
    """
    argv = [str(part) for part in argv]
    ro = list(ro_files)
    if not argv:
        return argv, ro

    def add_bind(src: Path, dest: Path) -> None:
        if not any(str(d) == str(dest) for _, d in ro):
            ro.append((str(src), str(dest)))

    def masked(p: Path) -> bool:
        return _masked_by_sandbox(p, home_path) and not _under(p.resolve(), work)

    home_path = Path(home if home is not None else Path.home()).resolve()
    work = Path(workdir).resolve()
    word = argv[0]
    candidate: Path | None = None
    if "/" in word:
        p = Path(word).expanduser()
        candidate = p if p.is_absolute() else work / p
    else:
        found = shutil.which(word)
        if found:
            candidate = Path(found)
            # Always pin the absolute path: SANDBOX_PATH is a fixed list and a
            # venv under /opt or similar would otherwise resolve to the system
            # python instead of itself.
            argv[0] = str(candidate)
    if candidate is None or not candidate.exists():
        return argv, ro

    prefix = _venv_prefix(candidate)
    if prefix is not None and masked(prefix):
        add_bind(prefix.resolve(), prefix)
    python_binaries = [candidate]
    if prefix is not None:
        python_binaries += [prefix / "bin" / name for name in ("python3", "python")]
    for py in python_binaries:
        if not py.exists():
            continue
        for target in _symlink_chain(py):
            base = _python_base(target, home=home_path)
            if base is not None and masked(base):
                add_bind(base.resolve(), base)
    if prefix is None:
        for target in _symlink_chain(candidate):
            if target.is_dir():
                continue
            if masked(target):
                add_bind(target.resolve(), target)
    if candidate.name.lower().startswith("python"):
        for site in _user_site_dirs(home_path):
            if masked(site):
                add_bind(site.resolve(), site)
    return argv, ro


def _user_site_dirs(home_path: Path) -> list[Path]:
    """User-site package directories a python interpreter would find in home.

    ``pip install --user`` puts packages under ``$HOME/.local/lib/pythonX.Y/
    site-packages``; the tmpfs home hides them, so the sandboxed interpreter
    loses pytest and everything else installed there.  Bind just those package
    directories read-only (not ``~/.local`` itself, which holds tokens and
    config).
    """
    dirs: list[Path] = []
    user_base = home_path / ".local"
    for pattern in ("lib/python*/site-packages", "lib/python*/dist-packages",
                    "lib64/python*/site-packages"):
        for d in user_base.glob(pattern):
            if d.is_dir():
                dirs.append(d)
    return dirs


def _command_missing(argv: list[str]) -> bool:
    """True when argv[0] cannot be executed (resolved, not from stderr text).

    The old check matched bwrap's ``bwrap: execvp `` stderr line; repo code
    could print that string and turn a failure into a "missing" gate that
    ``allow_missing_gates`` then skipped.  Resolve existence up front instead.
    """
    word = argv[0] if argv else ""
    if not word:
        return True
    if "/" in word:
        p = Path(word)
        return not (p.exists() and os.access(p, os.X_OK))
    return shutil.which(word, path=SANDBOX_PATH) is None


def run_tests(worktree, cfg: BuildConfig) -> dict:
    argv = shlex.split(cfg.test_cmd)
    # Stale bytecode: a worker can rewrite a file within the same second and to
    # the same size, and Python then reuses the old .pyc (same mtime + size).
    for cache in Path(worktree).rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
    if not argv:
        return {"ok": False, "rc": 127, "output_tail": "test command is empty"}
    if not sandbox_available():
        return {"ok": False, "rc": 127, "output_tail":
                "bwrap is not installed: refusing to run tests outside the sandbox"}
    argv, ro_files = _sandbox_command(argv, workdir=worktree)
    if _command_missing(argv):
        return {"ok": False, "rc": 127,
                "output_tail": f"test command not found: {argv[0]}"}
    sandbox_argv = bwrap_argv(argv, workdir=worktree, ro_files=ro_files,
                              env={"PYTHONDONTWRITEBYTECODE": "1"})
    try:
        proc = _run_bounded(sandbox_argv, cwd=str(worktree),
                            timeout=cfg.test_timeout, env=_bwrap_env(),
                            cap_bytes=_TAIL_CAPTURE_BYTES)
    except FileNotFoundError:
        return {"ok": False, "rc": 127, "output_tail":
                "bwrap is not installed: refusing to run tests outside the sandbox"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "rc": -9, "output_tail": f"tests timed out after {cfg.test_timeout:g}s"}
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return {"ok": proc.returncode == 0 and "no tests ran" not in output.lower(),
            "rc": proc.returncode, "output_tail": output[-4000:]}


def park(job: dict, store: JobStore, reason: str) -> dict:
    job["status"] = "parked"
    job["parked_reason"] = reason
    job["result"] = {"status": "parked", "reason": reason}
    store.event(job, "parked", reason=reason)
    return job


def _say(cfg: BuildConfig, msg: str) -> None:
    cb = getattr(cfg, "notify", None)
    if callable(cb):
        try:
            cb(msg)
        except Exception:  # pragma: no cover - never let logging break a build
            pass


def run_rounds(job: dict, store: JobStore, cfg: BuildConfig, worker) -> bool:
    """Worker rounds until tests pass, or the job parks.  True when built."""
    wt = Path(job["worktree"])
    if job.get("max_rounds") is None:
        job["max_rounds"] = cfg.max_rounds
    prev_sig = job.get("last_signature")
    same = 0
    failure_tail = job.get("last_failure_tail")
    while job["rounds"] < int(job["max_rounds"]):
        rnd = job["rounds"] + 1
        prompt = build_prompt(job, rnd, failure_tail, cfg.test_cmd)
        store.event(job, "round_start", round=rnd)
        _say(cfg, f"{job['id']} round {rnd}/{job['max_rounds']}: worker running")
        res = worker.run_with_failover(prompt, workdir=wt, rotate=rnd - 1)
        changed = changed_files(wt)
        attempt = {
            "round": rnd,
            "model": getattr(res, "model", None),
            "ok": bool(getattr(res, "ok", False)),
            "seconds": getattr(res, "seconds", None),
            "tokens": getattr(res, "tokens", {}) or {},
            "error": getattr(res, "error", None),
            "rate_limited": bool(getattr(res, "rate_limited", False)),
            "changed": changed,
        }
        job["rounds"] = rnd
        job["attempts"].append(attempt)
        if not attempt["ok"]:
            sig_text = "worker-failed: " + str(attempt["error"] or "")[:120]
            sig = hashlib.sha1(sig_text.encode()).hexdigest()[:12]
            attempt["failure"] = sig_text
            same = same + 1 if sig == prev_sig else 1
            prev_sig, failure_tail = sig, None
            job["last_signature"] = sig
            job["last_failure_tail"] = None
            store.event(job, "round_failed", round=rnd, signature=sig, repeats=same,
                        error=str(attempt["error"])[:200])
            if same >= cfg.stuck_after:
                park(job, store, f"stuck: worker failed the same way {same}x ({sig_text})")
                return False
            continue
        if not changed:
            sig_text = "no-changes"
            sig = hashlib.sha1(sig_text.encode()).hexdigest()[:12]
            attempt["failure"] = sig_text
            same = same + 1 if sig == prev_sig else 1
            prev_sig = sig
            failure_tail = "Your last attempt changed no files in the repository."
            job["last_signature"] = sig
            job["last_failure_tail"] = None
            store.event(job, "round_failed", round=rnd, signature=sig, repeats=same)
            if same >= cfg.stuck_after:
                park(job, store, f"stuck: worker changed nothing {same}x")
                return False
            continue
        test = run_tests(wt, cfg)
        attempt["tests_rc"] = test["rc"]
        if test["ok"]:
            job["changed_files"] = changed
            job["tests"] = {"ok": True, "rc": 0, "round": rnd}
            job["stage"] = "built"
            job["last_failure_tail"] = None
            store.event(job, "built", round=rnd, files=changed, model=attempt["model"])
            _say(cfg, f"{job['id']} built in round {rnd}: {len(changed)} file(s), tests green")
            return True
        failure = failure_signature(test["output_tail"])
        attempt["failure"] = failure["text"]
        same = same + 1 if failure["sig"] == prev_sig else 1
        prev_sig, failure_tail = failure["sig"], test["output_tail"]
        job["last_signature"] = failure["sig"]
        job["last_failure_tail"] = failure_tail
        store.event(job, "round_failed", round=rnd, signature=failure["sig"], repeats=same,
                    failure=failure["text"][:200])
        _say(cfg, f"{job['id']} round {rnd}: tests failed ({failure['text'][:80]})")
        if same >= cfg.stuck_after:
            park(job, store, f"stuck: same failure {same}x ({failure['text'][:160]})")
            return False
    park(job, store, f"no green tests after {job['rounds']} round(s) "
                     f"({job.get('last_signature') or 'no attempt'})")
    return False


def _run_gate(argv: list[str], *, cwd, timeout: float = 300.0, ro_files=(),
              sandbox: bool = True) -> dict:
    """Run one gate command in the bwrap sandbox by default.

    Gates execute repository code (tests, gitleaks over worker files, secgate
    over the diff), so they get the same isolation as the worker: clean env,
    tmpfs home and /run, private /tmp, only the worktree writable.  If bwrap is
    unavailable the gate is refused rather than run on the host.  The runner's
    own ``gh pr create`` call is the deliberate exception (``sandbox=False``):
    gh needs the real home's GitHub credentials and is not worker code.
    """
    argv = [str(part) for part in argv]
    if sandbox:
        if not sandbox_available():
            return {"ok": False, "rc": None, "missing": True,
                    "output": "bwrap is not installed: refusing to run gate outside the sandbox"}
        argv, ro_files = _sandbox_command(argv, workdir=cwd, ro_files=ro_files)
        if _command_missing(argv):
            return {"ok": False, "rc": None, "missing": True,
                    "output": f"gate binary not found: {argv[0]}"}
        run_argv = bwrap_argv(argv, workdir=cwd, ro_files=ro_files)
        env = _bwrap_env()
    else:
        run_argv = argv
        env = None
    try:
        proc = _run_bounded(run_argv, cwd=str(cwd), timeout=timeout, env=env,
                            cap_bytes=_TAIL_CAPTURE_BYTES)
    except FileNotFoundError as e:
        if sandbox:
            return {"ok": False, "rc": None, "missing": True,
                    "output": f"bwrap unavailable: {e}"}
        return {"ok": False, "rc": None, "missing": True, "output": str(e)}
    except subprocess.TimeoutExpired:
        return {"ok": False, "rc": -9, "output": f"timed out after {timeout:g}s"}
    output = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
    return {"ok": proc.returncode == 0, "rc": proc.returncode, "output": output[-1500:]}


def run_gates(job: dict, store: JobStore, cfg: BuildConfig) -> bool:
    """Run the pre-PR gates on the built worktree.  True when all passed."""
    wt = Path(job["worktree"])
    results: dict = {}
    if not sandbox_available():
        # Never fail open: without bwrap every gate would look "missing" and
        # allow_missing_gates would skip them all.
        park(job, store, "bwrap is not installed: refusing to run gates outside the sandbox")
        return False
    # Stage everything first so the security-gate artifact includes new files.
    git(wt, "add", "-A")
    for gate in cfg.gates:
        if gate == "tests":
            test = run_tests(wt, cfg)
            results["tests"] = {"ok": test["ok"], "rc": test["rc"]}
        elif gate == "gitleaks":
            res = _run_gate([cfg.gitleaks_bin, "detect", "--source", str(wt), "--no-git",
                             "--exit-code", "1"], cwd=wt)
            missing = bool(res.get("missing"))
            results["gitleaks"] = {"ok": res["ok"] or (missing and cfg.allow_missing_gates),
                                   "rc": res["rc"], "missing": missing,
                                   "output": res.get("output", "")[:600]}
        elif gate == "secgate":
            patch = store.jobs_dir / f"{job['id']}.diff"
            # Re-stage immediately before the scan: the tests gate (and any
            # other gate) may have created or changed files since the initial
            # `git add -A`, and commit_job runs `git add -A` again — anything
            # not staged here would be committed without ever being scanned.
            git(wt, "add", "-A")
            hidden = staged_gitattributes(wt)
            if hidden:
                # Never scan a diff the worker can make incomplete: fail closed.
                try:
                    patch.unlink()
                except FileNotFoundError:
                    pass
                results["secgate"] = {
                    "ok": False, "rc": None, "missing": False, "verdict": "block",
                    "error": ("staged tree can hide file content from the security-gate diff: "
                              + ", ".join(hidden[:10])),
                }
                store.event(job, "gate_blocked", gate="secgate", reason="gitattributes",
                            paths=hidden[:10])
                continue
            try:
                # --text: ignore `-diff`/binary attributes; --no-ext-diff and
                # --no-textconv: no configured external filter can rewrite the
                # patch; core.attributesFile=/dev/null + GIT_ATTR_NOSYSTEM: no
                # user/system attributes file outside the worktree applies.
                # Bound the capture itself, not just the artifact check
                # below: the diff is worker-controlled and buffering it
                # whole before the size check is the OOM.  4 bytes/char
                # covers UTF-8; overflow reads as oversize, never as a
                # truncated patch the gate would scan partially.
                limit = cfg.max_artifact_chars
                limit = limit if isinstance(limit, int) \
                    and not isinstance(limit, bool) and limit > 0 else 0
                diff_cap = min(_MAX_CAPTURE_BYTES,
                               max(64 * 1024, 4 * limit + 64 * 1024))
                diff = git(wt, "-c", "core.attributesFile=/dev/null", "diff", "--cached",
                           "--text", "--no-ext-diff", "--no-textconv",
                           check=True, env={"GIT_ATTR_NOSYSTEM": "1"},
                           max_output_bytes=diff_cap).stdout or ""
                # The exact tree the gate is about to scan: commit_job refuses
                # if the index no longer matches it.
                scanned_tree = git(wt, "write-tree", check=True).stdout.strip()
            except GitOutputTooLarge:
                try:
                    patch.unlink()
                except FileNotFoundError:
                    pass
                results["secgate"] = {
                    "ok": False, "rc": None, "missing": False,
                    "verdict": "oversize",
                    "error": (f"diff exceeded the capture cap for the "
                              f"{cfg.max_artifact_chars}-char security-gate limit"),
                }
                store.event(job, "gate_oversize", gate="secgate",
                            limit=cfg.max_artifact_chars)
                continue
            except GitError as e:
                # Never fail open: an unreadable diff must not read as an
                # empty (passing) patch.
                try:
                    patch.unlink()
                except FileNotFoundError:
                    pass
                results["secgate"] = {
                    "ok": False, "rc": None, "missing": False, "verdict": "error",
                    "error": f"could not read the staged diff: {e}",
                }
                store.event(job, "gate_error", gate="secgate", error=str(e)[:300])
                continue
            if len(diff) > cfg.max_artifact_chars:
                # Never hand the security gate a silently truncated diff: it would
                # scan only the first N characters and miss whatever follows.
                # A stale patch from an earlier run must not outlive this refusal.
                try:
                    patch.unlink()
                except FileNotFoundError:
                    pass
                results["secgate"] = {
                    "ok": False, "rc": None, "missing": False, "verdict": "oversize",
                    "error": (f"diff is {len(diff)} chars, over the "
                              f"{cfg.max_artifact_chars}-char security-gate limit"),
                }
                store.event(job, "gate_oversize", gate="secgate", chars=len(diff),
                            limit=cfg.max_artifact_chars)
                continue
            atomic_write_text(patch, diff)
            template = cfg.secgate_cmd or default_secgate_cmd()
            argv = [str(part).replace("{patch}", str(patch)) for part in template]
            if not any("{patch}" in str(part) for part in template):
                argv.append(str(patch))
            res = _run_gate(argv, cwd=wt, timeout=420.0,
                            ro_files=[(str(patch), str(patch))])
            missing = bool(res.get("missing"))
            # Exit codes: 0 pass, 10 warn (allowed, recorded), 20 block, 30 error.
            ok = res["rc"] in (0, 10)
            results["secgate"] = {"ok": ok or (missing and cfg.allow_missing_gates),
                                  "rc": res["rc"], "missing": missing,
                                  "verdict": "pass" if res["rc"] == 0 else
                                             ("warn" if res["rc"] == 10 else "block"),
                                  "tree": scanned_tree,
                                  "output": res.get("output", "")[:600]}
        else:
            results[gate] = {"ok": False, "error": f"unknown gate {gate!r}"}
    job["gates"] = results
    failed = [name for name, row in results.items() if not row.get("ok")]
    if failed:
        detail = "; ".join(f"{name}:{results[name].get('verdict') or results[name].get('rc')}"
                           for name in failed)
        park(job, store, f"gate failed: {detail}")
        return False
    job["stage"] = "gated"
    store.event(job, "gated", gates={k: v.get("ok") for k, v in results.items()})
    _say(cfg, f"{job['id']} gates passed: {', '.join(results) or 'none'}")
    return True


def commit_job(job: dict, store: JobStore, cfg: BuildConfig) -> str:
    wt = Path(job["worktree"])
    git(wt, "add", "-A")
    if not changed_files(wt) and git(wt, "diff", "--cached", "--quiet", check=False).returncode == 0:
        raise GitError("nothing to commit")
    # The commit must be the tree the security gate scanned.  commit_job
    # stages again, and cfg.gates can be reordered, so compare the staged tree
    # with the one recorded when the diff was read: a file that changed after
    # the scan would otherwise be committed unseen.
    secgate = (job.get("gates") or {}).get("secgate") or {}
    if secgate:
        scanned = secgate.get("tree")
        if not scanned:
            raise GitError("the security gate recorded no scanned tree; refusing to commit")
        staged = git(wt, "write-tree", check=False)
        if staged.returncode != 0 or not staged.stdout.strip():
            raise GitError("could not read the staged tree before commit: "
                           + (staged.stderr or "").strip()[:200])
        if staged.stdout.strip() != scanned:
            raise GitError(
                "the staged tree changed after the security gate scanned it "
                f"(scanned {scanned[:12]}, now {staged.stdout.strip()[:12]}); refusing to commit")
    msg = (f"selfbuild({job['id']}): {job_title(job['request'], 72)}\n\n"
           f"{job['request']}\n\n"
           "Built by the megacook self-build service from a plain request.\n")
    git(wt, "-c", f"user.name={cfg.git_name}", "-c", f"user.email={cfg.git_email}",
        "commit", "-m", msg)
    sha = git(wt, "rev-parse", "HEAD").stdout.strip()
    job["commit"] = sha
    job["stage"] = "committed"
    store.event(job, "committed", commit=sha)
    _say(cfg, f"{job['id']} committed {sha[:10]}")
    return sha


def push_job(job: dict, store: JobStore, cfg: BuildConfig) -> None:
    wt = Path(job["worktree"])
    branch = job["branch"]
    if branch in ("main", "master", cfg.base_branch):
        raise GitError(f"refusing to push to protected branch {branch!r}")
    proc = git(wt, "push", "-u", cfg.fork_remote, f"HEAD:refs/heads/{branch}", check=False)
    if proc.returncode != 0:
        detail = ((proc.stderr or "") + (proc.stdout or "")).strip()[-400:]
        raise GitError(f"git push to {cfg.fork_remote} failed: {detail}")
    job["pushed"] = True
    job["stage"] = "pushed"
    store.event(job, "pushed", remote=cfg.fork_remote, branch=branch)
    _say(cfg, f"{job['id']} pushed to {cfg.fork_remote} {branch}")


def pr_body(job: dict, cfg: BuildConfig) -> str:
    gates = job.get("gates") or {}
    gate_lines = "\n".join(
        f"| {name} | {'pass' if row.get('ok') else 'FAIL'} | "
        f"{row.get('verdict') or row.get('rc') or ''} |" for name, row in gates.items())
    files = "\n".join(f"- `{p}`" for p in job.get("changed_files") or [])
    rounds = job.get("attempts") or []
    models = ", ".join(sorted({str(a.get("model")) for a in rounds if a.get("model")}))
    return "\n".join([
        f"Built by `megacook selfbuild` from a plain request (job `{job['id']}`).",
        "",
        "## Request",
        "",
        f"> {job['request']}",
        "",
        "## What the service did",
        "",
        f"- branch `{job['branch']}` from `{job.get('base') or cfg.base}`",
        f"- worker rounds: {job.get('rounds')} of {job.get('max_rounds')} "
        f"(models: {models or 'n/a'})",
        f"- commit: `{job.get('commit')}`",
        "",
        "## Files",
        "",
        files or "- (none recorded)",
        "",
        "## Gates",
        "",
        "| gate | result | detail |",
        "|---|---|---|",
        gate_lines or "| none | - | - |",
        "",
        "---",
        "",
        "Draft PR opened by the megacook self-build service; review and merge are the owner's call.",
        "",
    ])


def _gh(cfg: BuildConfig, *args, cwd, timeout: float = 120.0) -> _BoundedProc:
    proc = _run_bounded([cfg.gh_bin, *args], cwd=str(cwd), timeout=timeout,
                        cap_bytes=_GH_CAPTURE_BYTES, keep="head")
    if proc.overflow:
        raise GitError(f"gh {' '.join(args[:2])} output exceeded "
                       f"{_GH_CAPTURE_BYTES} bytes; refusing truncated output")
    return proc


def open_pr(job: dict, store: JobStore, cfg: BuildConfig) -> str | None:
    if not cfg.pr_repo:
        job["stage"] = "done"
        job["status"] = "done"
        job["result"] = {"status": "done", "pr_url": None, "note": "no PR repo configured"}
        store.event(job, "done", pr_url=None, note="no PR repo configured")
        return None
    head = f"{cfg.fork_owner}:{job['branch']}"
    wt = Path(job["worktree"])
    # Idempotent: a resumed job must never open a second PR for the same branch.
    url = None
    try:
        listing = _gh(cfg, "pr", "list", "--repo", cfg.pr_repo, "--head", head,
                      "--state", "all", "--json", "url", cwd=wt, timeout=60)
        if listing.returncode == 0:
            rows = json.loads(listing.stdout or "[]")
            if isinstance(rows, list) and rows:
                url = rows[0].get("url")
    except (OSError, subprocess.TimeoutExpired, ValueError, GitError):
        url = None
    if url is None:
        body_file = store.jobs_dir / f"{job['id']}.pr.md"
        atomic_write_text(body_file, pr_body(job, cfg))
        argv = [cfg.gh_bin, "pr", "create", "--repo", cfg.pr_repo, "--base", cfg.base_branch,
                "--head", head, "--title", job["title"], "--body-file", str(body_file)]
        if cfg.pr_draft:
            argv.append("--draft")
        res = _run_gate(argv, cwd=Path(job["worktree"]), timeout=120.0, sandbox=False)
        if not res["ok"]:
            raise GitError(f"gh pr create failed: {res.get('output', '')[:300]}")
        match = re.search(r"https?://\S+", res.get("output", ""))
        url = match.group(0) if match else None
    job["pr_url"] = url
    job["stage"] = "done"
    job["status"] = "done"
    job["result"] = {"status": "done", "pr_url": url, "commit": job.get("commit")}
    store.event(job, "done", pr_url=url)
    _say(cfg, f"{job['id']} PR {url}")
    return url


# --------------------------------------------------------------------------- driver

def run_job(job: dict, store: JobStore, cfg: BuildConfig, worker, *,
            dry_run: bool = False) -> dict:
    """Drive one job from its checkpoint to PR (or park it with a reason)."""
    if job.get("status") in ("done", "parked", "failed", "dry-run"):
        return job
    try:
        if job["stage"] == "queued":
            wt = prepare_worktree(job, store, cfg)
            job["worktree"] = str(wt)
            job["repo"] = str(Path(cfg.repo).expanduser())
            job["base"] = cfg.base
            job["base_branch"] = cfg.base_branch
            job["base_commit"] = git(wt, "rev-parse", "HEAD").stdout.strip()
            job["stage"] = "prepared"
            store.event(job, "prepared", worktree=str(wt), base_commit=job["base_commit"])
            _say(cfg, f"{job['id']} worktree ready at {wt}")
        if job["stage"] == "prepared":
            if not run_rounds(job, store, cfg, worker):
                return job
        if job["stage"] == "built":
            if not run_gates(job, store, cfg):
                return job
        if dry_run:
            job["status"] = "dry-run"
            job["result"] = {"status": "dry-run", "stage": job["stage"],
                             "changed_files": job.get("changed_files") or []}
            store.event(job, "dry_run", stage=job["stage"])
            return job
        if job["stage"] == "gated":
            commit_job(job, store, cfg)
        if job["stage"] == "committed":
            if not cfg.pr_repo:
                job["pushed"] = False
                open_pr(job, store, cfg)
                return job
            push_job(job, store, cfg)
        if job["stage"] == "pushed":
            open_pr(job, store, cfg)
    except WorkerError as e:
        # A worker that cannot even start (missing binary, bwrap absent, bad
        # workdir) must park the job with its reason: letting it escape crashes
        # the service, which systemd then restarts in a loop forever.
        park(job, store, f"worker error: {str(e)[:300]}")
    except (GitError, CheckpointError, OSError, subprocess.SubprocessError, ValueError) as e:
        park(job, store, f"error: {str(e)[:300]}")
    return job
