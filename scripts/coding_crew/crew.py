#!/usr/bin/env python3
"""crew.py — up to 5 parallel sandboxed coding workers, one git worktree each.

Each job runs one coding engine (openhands | opencode | goose) inside the
bubblewrap sandbox from sandbox_run.py, in its own git worktree on its own
branch, with only its model endpoint reachable.  After the engine stops:

  * the job's `done_check` runs INSIDE a fresh sandbox (never as the host user
    — the worker had rw on the worktree, so the check command or the
    tests it runs may be attacker-controlled);
  * the worktree's `.git` pointer is validated against the admin dir git
    created for it (a worker could repoint it at a fake gitdir with hooks or
    core.fsmonitor);
  * host-side git status/add/commit/push run with core.hooksPath=/dev/null,
    core.fsmonitor=false and commit.gpgsign=false;
  * commits land on the job branch, and with --pr + `open_pr` the branch is
    pushed and a DRAFT PR is opened for Sentinel review.

Branches named `main`/`master` (any spelling) or equal to the job's `base`
are refused before any worktree, commit or push happens; branch/base must be
plain branch names (no `refs/...`, leading dash or refspec), job ids must be
path-safe, duplicate ids/branches and empty jobs / `--parallel < 1` are
refused up front, and a pre-existing branch is never force-reset (`-b`).

Usage:
  crew.py run --jobs jobs.json [--parallel 5] [--out results.json] [--no-pr]

jobs.json:
{
  "jobs": [
    {
      "id": "expense-splitter",
      "engine": "opencode",                  # opencode | goose | openhands
      "model": "deepseek-v4.1-flash",        # engine default if omitted
      "repo": "/abs/path/to/repo",           # required (or --repo)
      "base": "main",
      "branch": "crew/expense-splitter",     # default crew/<id>
      "prompt_file": "prompts/expense.md",   # or "prompt": "...."
      "timeout": 900,
      "done_check": "node --test tests",
      "open_pr": true,
      "pr_title": "Expense splitter demo (draft)",
      "pr_body": "Opened by the sandboxed coding crew; please review."
    }
  ]
}

PRs are opened as drafts against --upstream (default woozyrabbit123/megacook)
from the fork owner --head-owner (default Woozyrabbit).  Nothing is merged.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CREW = Path(__file__).resolve().parent
sys.path.insert(0, str(CREW))
from sandbox_run import run_sandbox  # noqa: E402
from crew_worker import engine_spec  # noqa: E402

PROTECTED_BRANCHES = ("main", "master")
# applied to every host-side git invocation in a worker-owned worktree
GIT_SAFE = ("-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
            "-c", "commit.gpgsign=false")


def sh(cmd, cwd=None, env=None, timeout=120, check=False):
    e = None
    if env:
        import os
        e = dict(os.environ)
        e.update(env)
    p = subprocess.run(cmd, cwd=cwd, env=e, shell=isinstance(cmd, str),
                       capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"{cmd!r} failed rc={p.returncode}: {p.stderr[-500:]}")
    return p


MAX_JOBS = 100
MAX_JOBS_BYTES = 1024 * 1024
_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _validate_ref(name, what: str) -> str:
    """A plain branch name only: no refs/... spelling, dash, refspec, HEAD."""
    if not isinstance(name, str) or not name or len(name) > 200 \
            or not _REF_RE.match(name) or ".." in name or "//" in name \
            or name.endswith(("/", ".")) or name.lower() == "head" \
            or name.startswith("refs/"):
        raise ValueError(f"refusing {what} {name!r}: not a plain branch name")
    for part in name.split("/"):
        if part.startswith(".") or part.lower().endswith(".lock"):
            raise ValueError(f"refusing {what} {name!r}: not a plain branch name")
    return name


def validate_branch(branch: str, base: str) -> str:
    """Refuse protected branches (main/master, any spelling) and branch == base.

    Both names must be plain branch names, so `refs/heads/main`, a leading
    dash (option injection) or a `src:dst` refspec can never reach
    `git worktree add` / `git push` and be force-reset or misparsed.
    """
    b = _validate_ref(branch, "branch")
    base = _validate_ref(base, "base")
    if b.lower() in PROTECTED_BRANCHES or b == base:
        raise ValueError(
            f"refusing to use branch {b!r}: protected branch or equal to base {base!r}")
    return b


def validate_job_id(jid) -> str:
    """Job ids become worktree/log path components: path-safe charset only."""
    if not isinstance(jid, str) or not _JOB_ID_RE.match(jid) \
            or ".." in jid or jid.endswith("."):
        raise ValueError(f"refusing job id {jid!r}: not a path-safe id")
    return jid


def validate_jobs(jobs, parallel) -> None:
    """Validate the whole jobs file before any worktree is created.

    Duplicate ids/branches would race in parallel on the same worktree, log
    and branch; empty jobs / --parallel < 1 must fail cleanly, not crash
    the thread pool after partial setup.
    """
    if isinstance(parallel, bool) or not isinstance(parallel, int) or parallel < 1:
        raise ValueError(f"--parallel must be >= 1, got {parallel!r}")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("jobs must be a non-empty list")
    if len(jobs) > MAX_JOBS:
        raise ValueError(f"too many jobs: {len(jobs)} > {MAX_JOBS}")
    ids, branches = set(), set()
    for job in jobs:
        if not isinstance(job, dict):
            raise ValueError(f"job must be an object, got {job!r}")
        jid = validate_job_id(job.get("id"))
        if not isinstance(job.get("engine"), str) or not job["engine"]:
            raise ValueError(f"job {jid!r}: engine must be a non-empty string")
        branch = validate_branch(job.get("branch", f"crew/{jid}"),
                                 job.get("base", "main"))
        if jid.casefold() in ids:
            raise ValueError(f"duplicate job id {jid!r}")
        if branch.casefold() in branches:
            raise ValueError(f"duplicate branch {branch!r}")
        ids.add(jid.casefold())
        branches.add(branch.casefold())


def safe_git(wt: Path, *argv: str, timeout: float = 60, env: dict | None = None):
    """Host-side git in a worker-owned worktree with hooks/fsmonitor disabled."""
    return sh(["git", "-C", str(wt), *GIT_SAFE, *argv], timeout=timeout, env=env)


def worktree_gitdir_pointer(wt: Path) -> Path:
    """Resolve <wt>/.git as a plain pointer file (no symlink, no junk)."""
    ptr = Path(wt) / ".git"
    if ptr.is_symlink() or not ptr.is_file():
        raise RuntimeError(f"refusing worktree: {ptr} is not a regular .git pointer file")
    lines = ptr.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines or not lines[0].startswith("gitdir:"):
        raise RuntimeError(f"refusing worktree: {ptr} has no gitdir: pointer")
    raw = lines[0][len("gitdir:"):].strip()
    if not raw:
        raise RuntimeError(f"refusing worktree: {ptr} has an empty gitdir pointer")
    gd = Path(raw)
    if not gd.is_absolute():
        gd = Path(wt) / gd
    if not gd.is_dir():
        raise RuntimeError(f"refusing worktree: gitdir {gd} does not exist")
    return gd.resolve()


def validate_worktree_gitdir(wt: Path, expected: Path, common_dir: Path) -> Path:
    """Prove the worktree still points at the admin dir git created for it."""
    gd = worktree_gitdir_pointer(wt)
    exp = expected.resolve()
    common = common_dir.resolve()
    if gd != exp:
        raise RuntimeError(f"refusing worktree: .git points at {gd}, expected {exp}")
    if gd.parent.name != "worktrees" or gd.parent.parent != common:
        raise RuntimeError(
            f"refusing worktree: gitdir {gd} is not under {common / 'worktrees'}")
    return gd


def _resolve_worktree_admin(repo: str, wt: Path):
    """Return (common_git_dir, expected_worktree_gitdir) for a fresh worktree."""
    cg = sh(["git", "-C", repo, "rev-parse", "--path-format=absolute",
             "--git-common-dir"], timeout=60)
    if cg.returncode != 0:
        raise RuntimeError(f"cannot resolve repo common git dir: {cg.stderr[-300:]}")
    eg = sh(["git", "-C", str(wt), "rev-parse", "--absolute-git-dir"], timeout=60)
    if eg.returncode != 0:
        raise RuntimeError(f"cannot resolve worktree gitdir: {eg.stderr[-300:]}")
    return Path(cg.stdout.strip()).resolve(), Path(eg.stdout.strip()).resolve()


def run_job(job: dict, args) -> dict:
    jid = job["id"]
    repo = str(Path(job.get("repo") or args.repo).resolve())
    base = job.get("base", "main")
    branch = job.get("branch", f"crew/{jid}")
    engine = job["engine"]
    model = job.get("model")
    timeout = job.get("timeout", args.timeout)
    res = {"id": jid, "engine": engine, "model": model, "branch": branch, "repo": repo,
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        jid = validate_job_id(jid)
        branch = validate_branch(branch, base)
        base = _validate_ref(base, "base")
    except ValueError as e:
        res["error"] = str(e)
        res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return res
    res["branch"] = branch
    log_path = str(Path(args.log_dir) / f"{jid}.log")
    dc_log = Path(args.log_dir) / f"{jid}.donecheck.log"
    if Path(args.log_dir).is_symlink() or Path(log_path).is_symlink() \
            or dc_log.is_symlink():
        res["error"] = f"refusing symlinked log path under {args.log_dir}"
        res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return res
    wt = Path(args.worktree_root) / jid
    if os.path.lexists(wt):  # incl. broken symlink, which exists() misses
        res["error"] = f"worktree dir exists: {wt}"
        return res
    wt.parent.mkdir(parents=True, exist_ok=True)
    # -b, never -B: refuse to force-reset a pre-existing branch.
    p = sh(["git", "-C", repo, *GIT_SAFE, "worktree", "add", "-b", branch, str(wt), base],
           timeout=120)
    if p.returncode != 0:
        res["error"] = f"git worktree add failed: {p.stderr[-500:]}"
        return res
    res["worktree"] = str(wt)
    try:
        common_dir, expected_gd = _resolve_worktree_admin(repo, wt)
        validate_worktree_gitdir(wt, expected_gd, common_dir)
    except RuntimeError as e:
        res["error"] = str(e)
        res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return res

    if job.get("prompt_file"):
        prompt = Path(job["prompt_file"]).read_text(encoding="utf-8")
    else:
        prompt = job.get("prompt", "")
    session = f"crew-{jid}"
    cmd, env, allow, oc_auth = engine_spec(engine, model, prompt, session)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    meta = run_sandbox(wt, cmd, allow=allow, env=env, opencode_auth=oc_auth,
                       timeout=timeout, job_id=f"crew-{jid}", quiet=True, log_path=log_path)
    res.update({"rc": meta["rc"], "timed_out": meta["timed_out"], "seconds": meta["seconds"],
                "log": log_path, "sandbox_run": meta["run_dir"], "allowed": allow})

    # done check INSIDE a fresh sandbox: the worktree is worker-writable, so the
    # check command and anything it runs must never execute as the host user.
    dc = job.get("done_check")
    if dc:
        dc_timeout = job.get("done_check_timeout", 300)
        dc_log = Path(args.log_dir) / f"{jid}.donecheck.log"
        try:
            dc_log.unlink()
        except OSError:
            pass
        dc_meta = run_sandbox(
            str(wt), ["/bin/sh", "-c", dc], allow=[], env={}, timeout=dc_timeout,
            job_id=f"crew-{jid}-donecheck", quiet=True, log_path=str(dc_log))
        try:
            dc_tail = dc_log.read_text(encoding="utf-8", errors="replace")[-800:]
        except OSError:
            dc_tail = ""
        res["done_check"] = {"cmd": dc, "rc": dc_meta["rc"], "tail": dc_tail,
                             "in_sandbox": True, "sandbox_run": dc_meta["run_dir"]}
    else:
        res["done_check"] = None

    # the worker had rw on the worktree, including its .git pointer file
    try:
        validate_worktree_gitdir(wt, expected_gd, common_dir)
    except RuntimeError as e:
        res["error"] = str(e)
        res["changed"] = True
        res["committed"] = False
        res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return res

    # commit whatever the worker changed (hooks + fsmonitor disabled)
    st = safe_git(wt, "status", "--porcelain", timeout=60)
    changed = bool(st.stdout.strip())
    res["changed"] = changed
    committed = False
    if changed:
        safe_git(wt, "add", "-A", timeout=60)
        title = job.get("pr_title") or f"crew({engine}): {jid}"
        c = safe_git(wt, "-c", "user.name=megacook crew",
                     "-c", "user.email=crew@localhost", "commit", "--no-verify",
                     "-m", f"{title}\n\nsandboxed {engine} worker ({model or 'default'})",
                     timeout=120)
        committed = c.returncode == 0
        if not committed:
            res["commit_error"] = (c.stderr or "")[-400:]
    res["committed"] = committed
    ds = safe_git(wt, "diff", "--stat", f"{base}..HEAD", timeout=60)
    res["diffstat"] = (ds.stdout or "").strip()[-800:]

    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if changed and committed and args.pr and job.get("open_pr", True):
        try:
            validate_branch(branch, base)
            validate_worktree_gitdir(wt, expected_gd, common_dir)
        except (ValueError, RuntimeError) as e:
            res["pushed"] = False
            res["push_error"] = f"refused: {e}"
        else:
            head = f"{args.head_owner}:{branch}"
            push = safe_git(wt, "push", "-u", "origin",
                            f"refs/heads/{branch}:refs/heads/{branch}",
                            timeout=180, env={"GH_ALLOW_MUTATIONS": "1"})
            res["pushed"] = push.returncode == 0
            if not res["pushed"]:
                res["push_error"] = (push.stderr or "")[-400:]
            else:
                title = job.get("pr_title") or f"[crew] {jid}"
                body = job.get("pr_body") or (
                    f"Opened by the sandboxed coding crew (bubblewrap + allowlisted bridge).\n\n"
                    f"- engine: `{engine}` model `{model or 'default'}`\n"
                    f"- done_check: `{dc or 'n/a'}` rc={res.get('done_check', {}).get('rc') if dc else 'n/a'} (in sandbox)\n"
                    f"- sandbox log: `{log_path}`\n\nDraft for Sentinel review; not merged."
                )
                pr = sh(["gh", "pr", "create", "--repo", args.upstream, "--base", base,
                         "--head", head, "--draft", "--title", title, "--body", body], timeout=120)
                res["pr_url"] = (pr.stdout or "").strip().splitlines()[-1] if pr.returncode == 0 else None
                if pr.returncode != 0:
                    res["pr_error"] = (pr.stderr or "")[-400:]
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--jobs", required=True)
    r.add_argument("--repo", default=None)
    r.add_argument("--parallel", type=int, default=5, help="max concurrent workers (default 5)")
    r.add_argument("--timeout", type=int, default=900)
    r.add_argument("--worktree-root", default=str(CREW / "worktrees"))
    r.add_argument("--log-dir", default=str(CREW / "runs"))
    r.add_argument("--out", default=str(CREW / "crew-results.json"))
    r.add_argument("--no-pr", dest="pr", action="store_false", default=False)
    r.add_argument("--pr", dest="pr", action="store_true", default=False, help="open draft PRs for jobs that set open_pr")
    r.add_argument("--upstream", default="woozyrabbit123/megacook")
    r.add_argument("--head-owner", default="Woozyrabbit")
    a = ap.parse_args()

    try:
        raw = Path(a.jobs).read_bytes()
        if len(raw) > MAX_JOBS_BYTES:
            raise ValueError(f"jobs file too large: {len(raw)} > {MAX_JOBS_BYTES} bytes")
        doc = json.loads(raw.decode("utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("jobs file must be a JSON object with a 'jobs' list")
        jobs = doc.get("jobs")
        validate_jobs(jobs, a.parallel)
    except (OSError, ValueError) as e:
        print(f"crew: refusing to run: {e}", file=sys.stderr, flush=True)
        return 2
    n = min(a.parallel, 5, len(jobs))
    print(f"crew: {len(jobs)} job(s), {n} parallel sandboxed worker(s)", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=n) as ex:
        futs = {ex.submit(run_job, j, a): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                res = f.result()
            except Exception as e:  # noqa: BLE001
                res = {"id": j["id"], "error": f"{type(e).__name__}: {e}"}
            results.append(res)
            print(f"  [{res['id']}] engine={res.get('engine')} rc={res.get('rc')} "
                  f"seconds={res.get('seconds')} done_check={((res.get('done_check') or {}).get('rc'))} "
                  f"changed={res.get('changed')} pr={res.get('pr_url')} err={res.get('error')}", flush=True)
    Path(a.out).write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")
    bad = [r for r in results if r.get("error")]
    print(f"crew: wrote {a.out} ({len(results)} results, {len(bad)} error(s))", flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
