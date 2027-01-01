"""``megacook selfbuild`` command line.

    megacook selfbuild run "add a --json flag to stats" --repo . --pr-repo owner/name
    megacook selfbuild submit "the plain request"          # queue it for the service
    megacook selfbuild serve [--once]                      # the persistent service
    megacook selfbuild status [--json]

`run` builds one request now; `submit` + `serve` is the persistent path (the
systemd unit runs `serve`).  No megacook config.toml is needed: defaults live
in `BuildConfig` and every field can be overridden by a flag.
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from .checkpoint import (
    TERMINAL_STATUSES, CheckpointError, JobStore, atomic_write_text, job_id_for, job_title,
)
from .runner import BuildConfig, run_job
from .service import SelfbuildService, read_status
from .worker import CommandWorker, OpencodeCodeWorker, WorkerError

DEFAULT_STATE = "~/.local/state/megacook-selfbuild"
EXIT_OK = 0
EXIT_ERROR = 2
EXIT_PARKED = 10


def default_state() -> str:
    import os
    return os.environ.get("MEGACOOK_SELFBUILD_STATE") or DEFAULT_STATE


def store_for(state) -> JobStore:
    """``--state`` is the self-build root: jobs/, inbox/, worktrees/, service.lock live in it."""
    return JobStore(Path(state).expanduser())


def add_build_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--repo", help="git checkout to self-build from (default: current directory)")
    p.add_argument("--base", default="main", help="git ref the self-build branch starts from (default main)")
    p.add_argument("--base-branch", default="main", help="PR base branch on the PR repo (default main)")
    p.add_argument("--state", default=default_state(), help=f"state directory (default {DEFAULT_STATE})")
    p.add_argument("--test-cmd", default="python3 -m pytest -q", help="test command run in the worktree")
    p.add_argument("--max-rounds", type=int, default=3, help="worker attempts before the job parks (default 3)")
    p.add_argument("--stuck-after", type=int, default=2,
                   help="park when the same failure signature repeats this many times (default 2)")
    p.add_argument("--model", action="append", default=None,
                   help="opencode/<free-model> to use, repeatable (default: the free-model priority list)")
    p.add_argument("--worker-cmd", default=None,
                   help="run this command with the prompt as last argument instead of opencode")
    p.add_argument("--timeout", type=float, default=900.0, help="per worker run timeout in seconds")
    p.add_argument("--no-sandbox", action="store_true",
                   help="run the worker without bwrap (NOT recommended; loses the HOME/secret masking)")
    p.add_argument("--gates", default="tests,gitleaks,secgate",
                   help="comma-separated pre-PR gates (default tests,gitleaks,secgate)")
    p.add_argument("--gitleaks-bin", default="gitleaks")
    p.add_argument("--secgate-cmd", default=None,
                   help='override the secgate command; {patch} is replaced by the diff file path')
    p.add_argument("--allow-missing-gates", action="store_true",
                   help="let the job continue when gate binaries are not installed (default: fail closed)")
    p.add_argument("--fork-remote", default="origin", help="git remote the self-build branch is pushed to")
    p.add_argument("--fork-owner", default="Woozyrabbit", help="fork owner for `gh pr create --head`")
    p.add_argument("--pr-repo", default=None, help="owner/name of the repo that receives the draft PR")
    p.add_argument("--no-pr", action="store_true", help="commit only: do not push or open a PR")
    p.add_argument("--no-draft", action="store_true", help="open the PR ready-for-review instead of draft")
    p.add_argument("--gh-bin", default="gh")
    p.add_argument("--kill-switch-path", default=None,
                   help="also honour this kill-switch file in addition to the configured security.kill_switch_path")
    p.add_argument("--json", action="store_true", help="print one JSON object to stdout")


def build_parser() -> argparse.ArgumentParser:
    """The `selfbuild` subparser tree (attached to the megacook CLI)."""
    p = argparse.ArgumentParser(prog="megacook selfbuild", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="selfbuild_cmd", required=True)

    run = sub.add_parser("run", help="build one plain request now")
    run.add_argument("request", help='the plain request text ("-" reads stdin)')
    run.add_argument("--dry-run", action="store_true", help="stop after the gates: no commit, no push, no PR")
    add_build_options(run)

    serve = sub.add_parser("serve", help="run the persistent self-build service (systemd ExecStart)")
    serve.add_argument("--inbox", default=None, help="inbox directory (default <state>/selfbuild/inbox)")
    serve.add_argument("--poll", type=float, default=5.0, help="seconds between inbox polls")
    serve.add_argument("--once", action="store_true", help="process at most one job, then exit")
    serve.add_argument("--claim-cmd", default=None,
                       help='optional claim command run before a job; "{id}" and "{branch}" are replaced')
    add_build_options(serve)

    submit = sub.add_parser("submit", help="queue a plain request for the service inbox")
    submit.add_argument("request", help='the plain request text ("-" reads stdin)')
    submit.add_argument("--state", default=default_state())
    submit.add_argument("--json", action="store_true")

    status = sub.add_parser("status", help="show job checkpoints")
    status.add_argument("--state", default=default_state())
    status.add_argument("--json", action="store_true")
    return p


def config_from_args(args) -> BuildConfig:
    repo = Path(args.repo).expanduser() if getattr(args, "repo", None) else Path.cwd()
    repo = repo.resolve()
    gates = tuple(g.strip() for g in (args.gates or "").split(",") if g.strip())
    secgate_cmd = tuple(shlex.split(args.secgate_cmd)) if getattr(args, "secgate_cmd", None) else ()
    pr_repo = None if getattr(args, "no_pr", False) else getattr(args, "pr_repo", None)
    # --kill-switch-path ADDS to the configured security.kill_switch_path,
    # never replaces it (help text: "also honour").  Always load the
    # configured path and union the two.  No config at the default path is benign
    # (no config => no custom path; env/user/system defaults still apply),
    # but any other load failure fails closed: proceeding could silently
    # drop the operator's custom kill-switch path.
    flag_path = getattr(args, "kill_switch_path", None)
    try:
        from .. import config as _config
        loaded = _config.load_optional()
        configured = ((loaded or {}).get("security") or {}).get("kill_switch_path")
    except Exception as e:
        raise OSError(
            f"cannot load config to determine kill_switch_path; "
            f"refusing to run ungated: {e}") from e
    kill_switch_path = tuple(
        dict.fromkeys(p for p in (configured, flag_path) if p)) or None
    cfg = BuildConfig(
        repo=repo, base=args.base, base_branch=args.base_branch,
        test_cmd=args.test_cmd, max_rounds=args.max_rounds, stuck_after=args.stuck_after,
        gates=gates, gitleaks_bin=args.gitleaks_bin, secgate_cmd=secgate_cmd,
        allow_missing_gates=args.allow_missing_gates,
        fork_remote=args.fork_remote, fork_owner=args.fork_owner,
        pr_repo=pr_repo, pr_draft=not getattr(args, "no_draft", False),
        gh_bin=args.gh_bin, kill_switch_path=kill_switch_path,
    )
    if not getattr(args, "json", False):
        cfg.notify = lambda msg: print(f"[selfbuild] {msg}", file=sys.stderr, flush=True)
    return cfg


def worker_from_args(args):
    if getattr(args, "worker_cmd", None):
        return CommandWorker(shlex.split(args.worker_cmd), timeout=args.timeout,
                             sandbox=not getattr(args, "no_sandbox", False))
    return OpencodeCodeWorker(models=args.model or None, timeout=args.timeout,
                              sandbox=not getattr(args, "no_sandbox", False))


def _read_request(text: str) -> str:
    if text == "-":
        return sys.stdin.read()
    return text


def _print_job(job: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(job, indent=2, sort_keys=True))
        return
    line = f"{job['id']} {job.get('status')} stage={job.get('stage')} rounds={job.get('rounds')}"
    if job.get("pr_url"):
        line += f" pr={job['pr_url']}"
    if job.get("parked_reason"):
        line += f" reason={job['parked_reason']}"
    print(line)


def cmd_run(args) -> int:
    store = store_for(args.state)
    request = _read_request(args.request)
    try:
        jid = job_id_for(request)
    except CheckpointError as e:
        print(f"megacook selfbuild: {e}", file=sys.stderr)
        return EXIT_ERROR
    existing = store.load(jid)
    if existing is not None and existing.get("status") in TERMINAL_STATUSES:
        _print_job(existing, args.json)
        return EXIT_PARKED if existing.get("status") == "parked" else EXIT_OK
    try:
        cfg = config_from_args(args)
        worker = worker_from_args(args)
    except (WorkerError, OSError) as e:
        print(f"megacook selfbuild: {e}", file=sys.stderr)
        return EXIT_ERROR
    if existing is not None:
        job = existing
        store.event(job, "resume", stage=job.get("stage"))
    else:
        job = store.create(request, repo=cfg.repo, base=cfg.base, base_branch=cfg.base_branch)
    run_job(job, store, cfg, worker, dry_run=getattr(args, "dry_run", False))
    job = store.require(job["id"])
    _print_job(job, args.json)
    return EXIT_OK if job.get("status") in ("done", "dry-run") else EXIT_PARKED


def cmd_serve(args) -> int:
    store = store_for(args.state)
    cfg = config_from_args(args)
    worker = worker_from_args(args)
    claim_cmd = shlex.split(args.claim_cmd) if args.claim_cmd else None
    service = SelfbuildService(store, cfg, worker, inbox=args.inbox, poll=args.poll,
                               claim_cmd=claim_cmd, once=args.once)
    return service.run()


def cmd_submit(args) -> int:
    store = store_for(args.state)
    request = _read_request(args.request)
    try:
        jid = job_id_for(request)
    except CheckpointError as e:
        print(f"megacook selfbuild: {e}", file=sys.stderr)
        return EXIT_ERROR
    inbox = store.root / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    path = inbox / f"{jid}.request"
    if path.exists():
        print(f"{jid} already queued: {path}")
        return EXIT_OK
    atomic_write_text(path, request)
    if args.json:
        print(json.dumps({"id": jid, "title": job_title(request), "request_file": str(path)}))
    else:
        print(f"{jid} queued: {path}")
    return EXIT_OK


def cmd_status(args) -> int:
    store = store_for(args.state)
    data = read_status(store)
    if args.json:
        print(json.dumps(data, indent=2, sort_keys=True))
        return EXIT_OK
    print(f"state: {data['state']}  jobs: {len(data['jobs'])}")
    for job in data["jobs"]:
        extra = f" pr={job['pr_url']}" if job["pr_url"] else ""
        reason = f" reason={job['parked_reason']}" if job["parked_reason"] else ""
        print(f"  {job['id']} {job['status']:<8} stage={job['stage']:<10} "
              f"rounds={job['rounds']}{extra}{reason}  {job['title']}")
    return EXIT_OK


def selfbuild_command(args) -> int:
    cmd = getattr(args, "selfbuild_cmd", None)
    if cmd == "run":
        return cmd_run(args)
    if cmd == "serve":
        return cmd_serve(args)
    if cmd == "submit":
        return cmd_submit(args)
    if cmd == "status":
        return cmd_status(args)
    print(f"megacook selfbuild: unknown command {cmd!r}", file=sys.stderr)
    return EXIT_ERROR


def main(argv=None) -> int:
    """Entry point for ``megacook selfbuild ...``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return selfbuild_command(args)
