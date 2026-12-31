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

from .checkpoint import CheckpointError, JobStore, atomic_write_text, job_title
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

def git(repo, *args, check: bool = True, timeout: float = 300.0) -> subprocess.CompletedProcess:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          timeout=timeout, stdin=subprocess.DEVNULL)
    if check and proc.returncode != 0:
        detail = ((proc.stderr or "") + (proc.stdout or "")).strip()[-400:]
        raise GitError(f"git {' '.join(args[:3])} failed ({proc.returncode}): {detail}")
    return proc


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


def run_tests(worktree, cfg: BuildConfig) -> dict:
    argv = shlex.split(cfg.test_cmd)
    # Stale bytecode: a worker can rewrite a file within the same second and to
    # the same size, and Python then reuses the old .pyc (same mtime + size).
    for cache in Path(worktree).rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
    env = test_env(worktree)
    try:
        proc = subprocess.run(argv, cwd=str(worktree), capture_output=True, text=True,
                              timeout=cfg.test_timeout, stdin=subprocess.DEVNULL, env=env)
    except FileNotFoundError as e:
        return {"ok": False, "rc": 127, "output_tail": f"test command not found: {e}"}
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


def _run_gate(argv: list[str], *, cwd, timeout: float = 300.0) -> dict:
    try:
        proc = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL)
    except FileNotFoundError as e:
        return {"ok": False, "rc": None, "missing": True, "output": str(e)}
    except subprocess.TimeoutExpired:
        return {"ok": False, "rc": -9, "output": f"timed out after {timeout:g}s"}
    output = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
    return {"ok": proc.returncode == 0, "rc": proc.returncode, "output": output[-1500:]}


def run_gates(job: dict, store: JobStore, cfg: BuildConfig) -> bool:
    """Run the pre-PR gates on the built worktree.  True when all passed."""
    wt = Path(job["worktree"])
    results: dict = {}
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
            diff = git(wt, "diff", "--cached", check=False).stdout or ""
            atomic_write_text(patch, diff[: cfg.max_artifact_chars])
            template = cfg.secgate_cmd or default_secgate_cmd()
            argv = [str(part).replace("{patch}", str(patch)) for part in template]
            if not any("{patch}" in str(part) for part in template):
                argv.append(str(patch))
            res = _run_gate(argv, cwd=wt, timeout=420.0)
            missing = bool(res.get("missing"))
            # Exit codes: 0 pass, 10 warn (allowed, recorded), 20 block, 30 error.
            ok = res["rc"] in (0, 10)
            results["secgate"] = {"ok": ok or (missing and cfg.allow_missing_gates),
                                  "rc": res["rc"], "missing": missing,
                                  "verdict": "pass" if res["rc"] == 0 else
                                             ("warn" if res["rc"] == 10 else "block"),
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
        res = _run_gate(argv, cwd=Path(job["worktree"]), timeout=120.0)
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
    except (GitError, CheckpointError, OSError, subprocess.SubprocessError) as e:
        park(job, store, f"error: {str(e)[:300]}")
    return job
