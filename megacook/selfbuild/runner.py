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
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .. import secgate as _secgate
from .checkpoint import STAGES, TERMINAL_STATUSES, CheckpointError, JobStore, atomic_write_text, job_title
from .sandbox import SANDBOX_PATH, bwrap_argv, masked_paths, sandbox_available
from .worker import WorkerError

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
JUNK_PARTS = ("__pycache__", ".pytest_cache", ".mypy_cache")


class GitError(RuntimeError):
    """A git command the build depends on failed."""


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
    secgate_cmd: tuple = ()            # default: <python> -P -m megacook secgate --kind code --file {patch}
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


# The only provider keys the default secgate may see. They live in
# ~/.config/megacook/env, which the sandbox tmpfs home masks, so without
# handing them over explicitly the gate can never reach a free route and
# blocks every change. Read host-side (this process runs the installed
# package, never worktree code) and pass only these names.
SECGATE_ENV_NAMES = ("GROQ_API_KEY", "NVIDIA_API_KEY",
                     "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID")


def secgate_env() -> dict:
    """Present secgate provider keys, for the default secgate command only."""
    env = {}
    for name in SECGATE_ENV_NAMES:
        value = _secgate.get_env(name)
        if value and "\n" not in value and "\r" not in value:
            env[name] = value
    return env


def default_secgate_cmd() -> tuple:
    # -P (safe path): cwd is the worktree, and without it `python -m megacook`
    # imports the worker's own megacook package from the worktree -- a worker
    # editing megacook/secgate.py to exit 0 would approve its own diff. With
    # -P the installed package runs; the sandbox's clean env (no PYTHONPATH)
    # and read-only binds keep every other sys.path entry worker-proof.
    return (sys.executable, "-P", "-m", "megacook", "secgate", "--kind", "code",
            "--file", "{patch}")


# --------------------------------------------------------------------------- git

def git(repo, *args, check: bool = True, timeout: float = 300.0,
        env: dict | None = None) -> subprocess.CompletedProcess:
    # errors="replace": a staged non-UTF-8 byte (e.g. 0xe9 in a latin-1 file)
    # must not raise UnicodeDecodeError out of the gates.  The replacement
    # character still carries the surrounding text into the scanned diff.
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          errors="replace", timeout=timeout, stdin=subprocess.DEVNULL,
                          env={**os.environ, **env} if env else None)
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
        proc = subprocess.run(sandbox_argv, cwd=str(worktree), capture_output=True, text=True,
                              timeout=cfg.test_timeout, stdin=subprocess.DEVNULL,
                              env=_bwrap_env())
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
        proc = subprocess.run(run_argv, cwd=str(cwd), capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL, env=env)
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
                diff = git(wt, "-c", "core.attributesFile=/dev/null", "diff", "--cached",
                           "--text", "--no-ext-diff", "--no-textconv",
                           check=True, env={"GIT_ATTR_NOSYSTEM": "1"}).stdout or ""
                # The exact tree the gate is about to scan: commit_job refuses
                # if the index no longer matches it.
                scanned_tree = git(wt, "write-tree", check=True).stdout.strip()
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
            # Keys only for the default (installed-package) secgate, as a
            # 0600 env file bound over the masked ~/.config/megacook/env
            # (never in argv, where ps would show them; never the whole
            # real env file, which holds every provider key). An
            # operator-supplied custom command gets no keys at all.
            ro_files = [(str(patch), str(patch))]
            env_file = None
            if not cfg.secgate_cmd:
                # Bind the trusted installed package read-only at its own
                # path: an editable install lives under the masked home,
                # so without this the gate cannot import it at all. If
                # this process itself is running from the worktree, there
                # is no independent gate -- fail closed instead.
                trusted_pkg = Path(_secgate.__file__).resolve().parent
                if _under(trusted_pkg, wt.resolve()):
                    results["secgate"] = {
                        "ok": False, "rc": None, "missing": False,
                        "verdict": "block",
                        "error": ("installed megacook package is inside the "
                                  "worktree; no independent secgate"),
                    }
                    store.event(job, "gate_blocked", gate="secgate",
                                reason="secgate-not-independent")
                    continue
                ro_files.append((str(trusted_pkg), str(trusted_pkg)))
                keys = secgate_env()
                if keys:
                    env_file = store.jobs_dir / f"{job['id']}.secgate-env"
                    atomic_write_text(
                        env_file, "".join(f"{k}={v}\n" for k, v in keys.items()))
                    ro_files.append((str(env_file), str(_secgate.ENV_PATH)))
            try:
                res = _run_gate(argv, cwd=wt, timeout=420.0, ro_files=ro_files)
            finally:
                if env_file is not None:
                    try:
                        env_file.unlink()
                    except FileNotFoundError:
                        pass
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


def _gh(cfg: BuildConfig, *args, cwd, timeout: float = 120.0) -> subprocess.CompletedProcess:
    return subprocess.run([cfg.gh_bin, *args], cwd=str(cwd), capture_output=True, text=True,
                          timeout=timeout, stdin=subprocess.DEVNULL)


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
    except (OSError, subprocess.TimeoutExpired, ValueError):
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


# --------------------------------------------------------------------------- plan
# ``run_job(dry_run=True)`` still creates a worktree, runs the worker and the
# gates, and writes checkpoints -- it only stops before commit/push/PR.  The
# plan below is the missing preflight: a pure, offline preview of what a job
# *would* do.  It runs no git/worker/test/gate command, reads no environment
# values, and writes nothing (not even test_env's scratch dir).  The prompt
# and request are withheld -- size and SHA-256 only -- environment is shown
# as names only, and secret-looking command arguments are redacted.  Hostile
# or malformed jobs fail closed: ``valid`` is False, ``steps`` is empty, and
# blocker messages name the field, never echo its value.

_PLAN_JOB_ID_RE = re.compile(r"sb-[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_PLAN_SENSITIVE_RE = re.compile(
    r"(key|token|secret|passw|auth|credential|private|cookie|session)", re.I)
_PLAN_SECRET_TOKEN_RE = re.compile(
    r"^(sk-|ghp_|gho_|github_pat_|xox[bap]-|AKIA[0-9A-Z]{16})")
_PLAN_SANDBOX_ENV = ["PATH", "HOME", "TMPDIR", "LANG"]
_PLAN_MAX_REQUEST = 100_000      # worker.MAX_PROMPT_CHARS
_PLAN_MAX_CMD = 4096
_PLAN_MAX_ARGV = 64


def _plan_ref_ok(ref) -> bool:
    """A git ref that cannot be read as a flag, a path escape or a range."""
    if not isinstance(ref, str) or not 1 <= len(ref) <= 200:
        return False
    if ref[0] in "-/." or ref[-1] in "/." or ref.endswith(".lock"):
        return False
    if any(c in ref for c in " ~^:?*[\\") or ".." in ref or "//" in ref \
            or "@{" in ref or any(ord(c) < 32 for c in ref):
        return False
    return all(not part.startswith(".") and not part.endswith(".lock")
               for part in ref.split("/"))


def _plan_path(value) -> str | None:
    if isinstance(value, Path):
        value = str(value)
    if not isinstance(value, str) or not 1 <= len(value) <= 4096:
        return None
    if any(ord(c) < 32 for c in value):
        return None
    return value


def _plan_redact_argv(argv) -> list:
    out, redact_next = [], False
    for token in argv:
        token = str(token)
        if redact_next:
            out.append("<redacted>")
            redact_next = False
            continue
        name, eq, _ = token.partition("=")
        if eq and _PLAN_SENSITIVE_RE.search(name):
            out.append(f"{name}=<redacted>")       # --token=val / password=val
            continue
        if eq and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) and name.isupper():
            out.append(f"{name}=<redacted>")       # env assignment: value withheld
            continue
        if ":" in token and _PLAN_SENSITIVE_RE.search(token.split(":", 1)[0]):
            out.append(token.split(":", 1)[0] + ": <redacted>")  # Authorization: ...
            continue
        if token.startswith("-") and _PLAN_SENSITIVE_RE.search(token):
            out.append(token)
            redact_next = True
            continue
        if token.lower() in ("bearer", "basic"):
            out.append(token)
            redact_next = True
            continue
        token = re.sub(r"(://)[^/@\s]+@", r"\1<redacted>@", token)
        if _PLAN_SECRET_TOKEN_RE.match(token):
            token = "<redacted>"
        out.append(token)
    return out


def _plan_int(value, lo, hi) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) \
        and lo <= value <= hi


def runner_plan(job, cfg, *, work_root=None, jobs_dir=None) -> dict:
    """Offline dry-run plan for *job* under *cfg*: steps, no execution.

    Pure: no subprocess, no filesystem access, no environment reads, and the
    job dict is not mutated.  ``work_root``/``jobs_dir`` only pin the paths
    the real run would use (defaults come from ``cfg.work_root`` and a
    ``<jobs>`` placeholder).  A plan with ``valid`` False has no steps.
    """
    blockers: list[str] = []
    plan = {"dry_run": True, "executes": False, "writes": False,
            "valid": False, "blockers": blockers, "job_id": None,
            "stage": None, "status": None, "branch": None, "base": None,
            "base_branch": None, "repo": None, "worktree": None,
            "rounds_done": None, "max_rounds": None, "rounds_remaining": None,
            "prompt": None, "steps": []}
    if not isinstance(cfg, BuildConfig):
        blockers.append("config is not a BuildConfig")
        return plan
    if not isinstance(job, dict) or len(job) > 64:
        blockers.append("job is not an object with a bounded field count")
        return plan
    for field in ("changed_files", "attempts", "events"):
        value = job.get(field)
        if value is not None and (not isinstance(value, list) or len(value) > 1000):
            blockers.append(f"job {field} is not a bounded list")

    job_id = job.get("id")
    if isinstance(job_id, str) and _PLAN_JOB_ID_RE.fullmatch(job_id):
        plan["job_id"] = job_id
    else:
        blockers.append("job id is missing or not a safe sb-* id")
    stage, status = job.get("stage"), job.get("status", "active")
    if stage in STAGES:
        plan["stage"] = stage
    else:
        blockers.append("job stage is missing or unknown")
    if status == "active" or status in TERMINAL_STATUSES:
        plan["status"] = status
    else:
        blockers.append("job status is unknown")
    branch = job.get("branch")
    if _plan_ref_ok(branch) and branch not in ("main", "master", cfg.base_branch):
        plan["branch"] = branch
    else:
        blockers.append("job branch is missing, unsafe or protected")
    request = job.get("request")
    if not isinstance(request, str) or not request.strip() \
            or len(request) > _PLAN_MAX_REQUEST:
        blockers.append("job request is missing, empty or oversized")
        request = None
    tail = job.get("last_failure_tail")
    if tail is not None and (not isinstance(tail, str)
                             or len(tail) > _PLAN_MAX_REQUEST):
        blockers.append("job last_failure_tail is malformed or oversized")
        tail = None

    repo = _plan_path(cfg.repo)
    if repo is None:
        blockers.append("config repo is not a usable path")
    plan["repo"] = repo
    if job.get("repo") is not None and _plan_path(job["repo"]) != repo:
        blockers.append("job repo does not match the configured repo")
    for field, value in (("base", cfg.base), ("base_branch", cfg.base_branch)):
        if _plan_ref_ok(value):
            plan[field] = value
        else:
            blockers.append(f"config {field} is not a safe git ref")
        if stage not in (None, "queued") and job.get(field) is not None \
                and job[field] != value:
            blockers.append(f"job {field} does not match the configuration")
    if not _plan_int(cfg.max_rounds, 1, 100) \
            or not _plan_int(cfg.stuck_after, 1, 100):
        blockers.append("config round limits are out of range")
    if not isinstance(cfg.test_timeout, (int, float)) \
            or isinstance(cfg.test_timeout, bool) \
            or not 0 < cfg.test_timeout <= 86_400:
        blockers.append("config test_timeout is out of range")
    if not _plan_int(cfg.max_artifact_chars, 1, 10_000_000):
        blockers.append("config max_artifact_chars is out of range")
    rounds = job.get("rounds", 0)
    max_rounds = cfg.max_rounds if job.get("max_rounds") is None else job["max_rounds"]
    if not _plan_int(rounds, 0, 100) or not _plan_int(max_rounds, 1, 100):
        blockers.append("job rounds/max_rounds are out of range")
    else:
        plan["rounds_done"] = rounds
        plan["max_rounds"] = max_rounds
        plan["rounds_remaining"] = max(0, max_rounds - rounds)
        if stage in ("queued", "prepared") and rounds >= max_rounds:
            blockers.append("no worker rounds remain for this job")

    root = _plan_path(work_root if work_root is not None else cfg.work_root) \
        if (work_root is not None or cfg.work_root is not None) else None
    if (work_root is not None or cfg.work_root is not None) and root is None:
        blockers.append("work_root is not a usable path")
    jobs = _plan_path(jobs_dir) if jobs_dir is not None else "<jobs>"
    if jobs_dir is not None and jobs is None:
        blockers.append("jobs_dir is not a usable path")
        jobs = "<jobs>"
    worktree = f"{root}/{job_id}" if root and plan["job_id"] else \
        (f"<worktrees>/{job_id}" if plan["job_id"] else None)
    recorded = job.get("worktree")
    if recorded is not None:
        recorded = _plan_path(recorded)
        if recorded is None or ".." in Path(recorded).parts \
                or (root is not None and recorded != worktree):
            blockers.append("job worktree escapes the configured work root")
        elif root is None:
            worktree = recorded
    plan["worktree"] = worktree

    test_argv = None
    if not isinstance(cfg.test_cmd, str) or len(cfg.test_cmd) > _PLAN_MAX_CMD:
        blockers.append("config test_cmd is missing or oversized")
    else:
        try:
            test_argv = shlex.split(cfg.test_cmd)
        except ValueError:
            blockers.append("config test_cmd does not parse")
        if test_argv is not None and not 1 <= len(test_argv) <= _PLAN_MAX_ARGV:
            blockers.append("config test_cmd has too many arguments")
            test_argv = None
    gates = cfg.gates
    if not isinstance(gates, (tuple, list)) or len(gates) > 16 \
            or any(g not in ("tests", "gitleaks", "secgate") for g in gates) \
            or len(set(gates)) != len(gates):
        blockers.append("config gates contain an unknown or duplicate gate")
        gates = ()
    if not isinstance(cfg.fork_remote, str) \
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", cfg.fork_remote):
        blockers.append("config fork_remote is not a plain remote name")
    if cfg.pr_repo is not None and (not isinstance(cfg.pr_repo, str)
            or not re.fullmatch(r"[A-Za-z0-9-]{1,39}/[A-Za-z0-9._-]{1,100}",
                                cfg.pr_repo)
            or not isinstance(cfg.fork_owner, str)
            or not re.fullmatch(r"[A-Za-z0-9-]{1,39}", cfg.fork_owner)):
        blockers.append("config pr_repo/fork_owner are not plain owner/name values")
    for field in ("gitleaks_bin", "gh_bin"):
        value = getattr(cfg, field)
        if _plan_path(value) is None or any(c.isspace() for c in str(value)):
            blockers.append(f"config {field} is not a usable path")

    if request is not None and isinstance(cfg.test_cmd, str) \
            and len(cfg.test_cmd) <= _PLAN_MAX_CMD \
            and plan["rounds_done"] is not None:
        prompt = build_prompt({"request": request},
                              min(rounds + 1, max_rounds), tail, cfg.test_cmd)
        try:
            encoded = prompt.encode("utf-8")
        except UnicodeEncodeError:
            blockers.append("worker prompt is not encodable text")
            encoded = b""
        plan["prompt"] = {
            "withheld": True, "round": min(rounds + 1, max_rounds),
            "chars": len(prompt), "bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest() if encoded else None,
        }
        if len(prompt) > _PLAN_MAX_REQUEST:
            blockers.append("worker prompt exceeds the worker size limit")

    if blockers:
        return plan
    plan["valid"] = True
    if status in TERMINAL_STATUSES or stage == "done":
        return plan

    wt, patch = worktree, f"{jobs}/{job_id}.diff"
    steps = []
    order = STAGES.index(stage)
    if order <= STAGES.index("queued"):
        steps.append({
            "name": "prepare_worktree", "env": "inherited", "env_names": [],
            "argv": ["git", "-C", repo, "worktree", "add", "-b", branch, wt,
                     cfg.base],
            "note": "reuses the worktree/branch instead if either exists; "
                    "refuses a protected branch"})
    if order <= STAGES.index("prepared"):
        steps.append({
            "name": "worker_rounds", "workdir": wt, "env": "sandbox-clean",
            "env_names": list(_PLAN_SANDBOX_ENV), "prompt": plan["prompt"],
            "max_rounds": plan["rounds_remaining"],
            "stuck_after": cfg.stuck_after,
            "note": "bwrap sandbox required, fail closed; prompt withheld"})
    if order <= STAGES.index("built"):
        for gate in gates:
            if gate == "tests":
                steps.append({
                    "name": "gate:tests", "workdir": wt, "env": "sandbox-clean",
                    "env_names": _PLAN_SANDBOX_ENV + ["PYTHONDONTWRITEBYTECODE"],
                    "argv": _plan_redact_argv(test_argv),
                    "timeout_seconds": cfg.test_timeout,
                    "note": "bwrap sandbox required, fail closed"})
            elif gate == "gitleaks":
                steps.append({
                    "name": "gate:gitleaks", "workdir": wt,
                    "env": "sandbox-clean", "env_names": list(_PLAN_SANDBOX_ENV),
                    "argv": _plan_redact_argv(
                        [cfg.gitleaks_bin, "detect", "--source", wt,
                         "--no-git", "--exit-code", "1"]),
                    "allow_missing": bool(cfg.allow_missing_gates)})
            else:
                template = cfg.secgate_cmd or default_secgate_cmd()
                if not isinstance(template, (tuple, list)) \
                        or not 1 <= len(template) <= _PLAN_MAX_ARGV \
                        or any(not isinstance(p, str) or len(p) > _PLAN_MAX_CMD
                               for p in template):
                    plan["valid"] = False
                    blockers.append("config secgate_cmd is malformed or oversized")
                    return plan
                argv = [p.replace("{patch}", patch) for p in template]
                if not any("{patch}" in p for p in template):
                    argv.append(patch)
                steps.append({
                    "name": "gate:secgate", "workdir": wt,
                    "env": "sandbox-clean", "env_names": list(_PLAN_SANDBOX_ENV),
                    "argv": _plan_redact_argv(argv), "patch": patch,
                    "timeout_seconds": 420,
                    "max_artifact_chars": cfg.max_artifact_chars,
                    "allow_missing": bool(cfg.allow_missing_gates),
                    "note": "staged diff only; oversize or hidden-content "
                            "trees block, never truncate"})
    if order <= STAGES.index("gated"):
        steps.append({
            "name": "commit", "env": "inherited", "env_names": [],
            "argv": ["git", "-C", wt, "commit", "-m", "<message withheld>"],
            "note": "stages all files first; refuses if the staged tree "
                    "differs from the security-gate scanned tree"
                    + ("" if cfg.pr_repo else
                       "; no PR repo configured, so no push or PR follows")})
    if cfg.pr_repo and order <= STAGES.index("committed"):
        steps.append({
            "name": "push", "env": "inherited", "env_names": [],
            "network": True,
            "argv": ["git", "-C", wt, "push", "-u", cfg.fork_remote,
                     f"HEAD:refs/heads/{branch}"]})
    if cfg.pr_repo and order <= STAGES.index("pushed"):
        argv = [cfg.gh_bin, "pr", "create", "--repo", cfg.pr_repo,
                "--base", cfg.base_branch, "--head", f"{cfg.fork_owner}:{branch}",
                "--title", "<title withheld>",
                "--body-file", f"{jobs}/{job_id}.pr.md"]
        if cfg.pr_draft:
            argv.append("--draft")
        steps.append({"name": "open_pr", "env": "inherited", "env_names": [],
                      "network": True, "argv": _plan_redact_argv(argv),
                      "note": "reuses an existing PR for the branch if one exists"})
    plan["steps"] = steps
    return plan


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
