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

Branches named `main`/`master` or equal to the job's `base` are refused before
any worktree, commit or push happens.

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


def validate_branch(branch: str, base: str) -> str:
    """Refuse protected branches (main/master) and branch == base."""
    b = (branch or "").strip()
    if not b:
        raise ValueError("branch must not be empty")
    if b in PROTECTED_BRANCHES or b == (base or "").strip():
        raise ValueError(
            f"refusing to use branch {b!r}: protected branch or equal to base {base!r}")
    return b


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
        branch = validate_branch(branch, base)
    except ValueError as e:
        res["error"] = str(e)
        res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        return res
    wt = Path(args.worktree_root) / jid
    if wt.exists():
        res["error"] = f"worktree dir exists: {wt}"
        return res
    wt.parent.mkdir(parents=True, exist_ok=True)
    p = sh(["git", "-C", repo, *GIT_SAFE, "worktree", "add", "-B", branch, str(wt), base],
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
    log_path = str(Path(args.log_dir) / f"{jid}.log")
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
            push = safe_git(wt, "push", "-u", "origin", branch,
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

    jobs = json.loads(Path(a.jobs).read_text(encoding="utf-8"))["jobs"]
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
