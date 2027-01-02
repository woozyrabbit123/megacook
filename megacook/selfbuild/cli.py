"""``megacook selfbuild`` command line.

    megacook selfbuild run "add a --json flag to stats" --repo . --pr-repo owner/name
    megacook selfbuild submit "the plain request"          # queue it for the service
    megacook selfbuild serve [--once]                      # the persistent service
    megacook selfbuild status [--json]
    megacook selfbuild list [--limit N] [--json]           # recent jobs, bounded
    megacook selfbuild show <job-id> [--json]              # one job in detail

`run` builds one request now; `submit` + `serve` is the persistent path (the
systemd unit runs `serve`).  `list`/`show` are the read-only queue views:
`status` dumps every checkpoint unbounded, so `list` shows the most recently
updated jobs (bounded, newest first) and `show` renders one job's request,
result, changed files, tests/gates, attempts and recent events.  Both render
an allowlist of checkpoint fields with secrets redacted and every string and
collection capped, so a huge or hand-edited checkpoint cannot flood the
terminal or leak fields that were never meant for display.  No megacook
config.toml is needed: defaults live in `BuildConfig` and every field can be
overridden by a flag.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import sys
from pathlib import Path

from .checkpoint import (
    TERMINAL_STATUSES, CheckpointError, JobStore, atomic_write_text, job_id_for, job_title,
    utc_now,
)
from .runner import BuildConfig, run_job
from .service import SelfbuildService, read_status
from .worker import CommandWorker, OpencodeCodeWorker, WorkerError

DEFAULT_STATE = "~/.local/state/megacook-selfbuild"
EXIT_OK = 0
EXIT_ERROR = 2
EXIT_PARKED = 10

# list/show bounds: a long-lived state dir (or a corrupt/hand-edited
# checkpoint) must never produce unbounded output.
DEFAULT_LIST_LIMIT = 20
MAX_LIST_LIMIT = 200
MAX_TITLE_CHARS = 120
MAX_REQUEST_CHARS = 1000
MAX_DETAIL_CHARS = 300
MAX_CHANGED_FILES = 50
MAX_GATES = 10
MAX_ATTEMPTS_SHOWN = 10
MAX_EVENTS_SHOWN = 30

_JOB_ID_RE = re.compile(r"sb-[0-9a-f]{10}")
# Checkpoint text is operator/worker-influenced (request, failure tails, gate
# errors): redact credential-shaped substrings before display.  This is a
# display guard on top of the field allowlist, not a secret scanner.
_REDACTIONS = (
    (re.compile(r"-----BEGIN [^-]*PRIVATE KEY-----.*?-----END [^-]*PRIVATE KEY-----",
                re.DOTALL), "[redacted]"),
    (re.compile(r"(://)[^/\s@]+@"), r"\1[redacted]@"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer [redacted]"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
                r"|sk-(?:ant-)?[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}"
                r"|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{20,})\b"),
     "[redacted]"),
    (re.compile(r"(?i)\b([A-Za-z0-9_-]*(?:api[_-]?key|access[_-]?token"
                r"|auth[_-]?token|refresh[_-]?token|token|secret|password"
                r"|passwd|credential|private[_-]?key|authorization)"
                r"[A-Za-z0-9_-]*\s*[:=]\s*)(\"[^\"]*\"|'[^']*'|\S+)"),
     r"\1[redacted]"),
)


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

    list_cmd = sub.add_parser("list", help="list recent jobs, newest first (bounded)")
    list_cmd.add_argument("--state", default=default_state())
    list_cmd.add_argument("--limit", type=_limit_arg, default=DEFAULT_LIST_LIMIT,
                          help=f"jobs to show, 1-{MAX_LIST_LIMIT} "
                               f"(default {DEFAULT_LIST_LIMIT})")
    list_cmd.add_argument("--json", action="store_true")

    show = sub.add_parser("show", help="show one job in detail")
    show.add_argument("job_id", help="job id, e.g. sb-0123456789")
    show.add_argument("--state", default=default_state())
    show.add_argument("--json", action="store_true")
    return p


def _limit_arg(text: str) -> int:
    """argparse type for ``list --limit``: an integer in [1, MAX_LIST_LIMIT]."""
    try:
        value = int(text, 10)
    except (TypeError, ValueError):
        value = None
    if value is None or not 1 <= value <= MAX_LIST_LIMIT:
        shown = " ".join(str(text).split())[:32]
        raise argparse.ArgumentTypeError(
            f"--limit must be an integer between 1 and {MAX_LIST_LIMIT} "
            f"(got {shown!r})")
    return value


def config_from_args(args) -> BuildConfig:
    repo = Path(args.repo).expanduser() if getattr(args, "repo", None) else Path.cwd()
    repo = repo.resolve()
    gates = tuple(g.strip() for g in (args.gates or "").split(",") if g.strip())
    secgate_cmd = tuple(shlex.split(args.secgate_cmd)) if getattr(args, "secgate_cmd", None) else ()
    pr_repo = None if getattr(args, "no_pr", False) else getattr(args, "pr_repo", None)
    cfg = BuildConfig(
        repo=repo, base=args.base, base_branch=args.base_branch,
        test_cmd=args.test_cmd, max_rounds=args.max_rounds, stuck_after=args.stuck_after,
        gates=gates, gitleaks_bin=args.gitleaks_bin, secgate_cmd=secgate_cmd,
        allow_missing_gates=args.allow_missing_gates,
        fork_remote=args.fork_remote, fork_owner=args.fork_owner,
        pr_repo=pr_repo, pr_draft=not getattr(args, "no_draft", False),
        gh_bin=args.gh_bin,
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


# -- list/show rendering ---------------------------------------------------
# Everything below renders an explicit allowlist of checkpoint fields.  Local
# paths (repo/worktree/request_file), failure tails, gate output and any
# unknown/hand-added fields are never shown; strings are redacted, collapsed
# to one line and capped; collections are capped with their true totals kept.

def _clean_text(value, limit: int = MAX_DETAIL_CHARS):
    """A display-safe one-line string, or None for missing/non-string input."""
    if not isinstance(value, str):
        return None
    text = value
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    text = " ".join(text.split())
    if not text:
        return None
    if len(text) > limit:
        text = text[:limit - 1].rstrip() + "…"
    return text


def _as_int(value):
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _as_bool(value):
    return value if isinstance(value, bool) else None


def _as_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def _clean_str_list(value, max_items: int, item_limit: int = 200):
    """(shown, total): capped display strings from a checkpoint list field."""
    if not isinstance(value, list):
        return [], 0
    shown = []
    for item in value:
        if len(shown) >= max_items:
            break
        cleaned = _clean_text(item, item_limit)
        if cleaned is not None:
            shown.append(cleaned)
    return shown, len(value)


def _title_of(job: dict):
    title = _clean_text(job.get("title"), MAX_TITLE_CHARS)
    if title:
        return title
    try:
        return _clean_text(job_title(job.get("request") or ""), MAX_TITLE_CHARS)
    except CheckpointError:
        return "(untitled)"


def _result_view(result):
    if not isinstance(result, dict):
        return None
    view = {}
    for key in ("status", "reason", "note", "stage", "pr_url", "commit"):
        if key in result:
            view[key] = _clean_text(result.get(key))
    if "changed_files" in result:
        view["changed_files"], _total = _clean_str_list(
            result.get("changed_files"), 10)
    return view


def _job_summary(job: dict) -> dict:
    result = job.get("result")
    return {
        "id": _clean_text(job.get("id"), 64),
        "status": _clean_text(job.get("status"), 32),
        "stage": _clean_text(job.get("stage"), 32),
        "result": _clean_text(result.get("status"), 32)
                  if isinstance(result, dict) else None,
        "rounds": _as_int(job.get("rounds")),
        "updated_at": _clean_text(job.get("updated_at"), 40),
        "title": _title_of(job),
    }


def _tests_view(tests):
    if not isinstance(tests, dict):
        return None
    view = {}
    if "ok" in tests:
        view["ok"] = _as_bool(tests.get("ok"))
    for key in ("rc", "round"):
        if key in tests:
            view[key] = _as_int(tests.get(key))
    return view


def _gates_view(gates) -> dict:
    if not isinstance(gates, dict):
        return {}
    view = {}
    for name, row in gates.items():
        if len(view) >= MAX_GATES:
            break
        clean_name = _clean_text(name, 64)
        if clean_name is None or not isinstance(row, dict):
            continue
        gate = {}
        if "ok" in row:
            gate["ok"] = _as_bool(row.get("ok"))
        if "rc" in row:
            gate["rc"] = _as_int(row.get("rc"))
        if "missing" in row:
            gate["missing"] = _as_bool(row.get("missing"))
        for key in ("verdict", "error"):
            if key in row:
                gate[key] = _clean_text(row.get(key))
        view[clean_name] = gate
    return view


def _attempt_view(attempt: dict) -> dict:
    view = {}
    for key in ("round", "tests_rc"):
        if key in attempt:
            view[key] = _as_int(attempt.get(key))
    for key in ("model", "error", "failure"):
        if key in attempt:
            view[key] = _clean_text(attempt.get(key), 200)
    for key in ("ok", "rate_limited"):
        if key in attempt:
            view[key] = _as_bool(attempt.get(key))
    if "seconds" in attempt:
        view["seconds"] = _as_number(attempt.get("seconds"))
    if isinstance(attempt.get("tokens"), dict):
        tokens = {}
        for name, count in attempt["tokens"].items():
            if len(tokens) >= 8:
                break
            clean_name = _clean_text(name, 32)
            number = _as_number(count)
            if clean_name is not None and number is not None:
                tokens[clean_name] = number
        view["tokens"] = tokens
    if "changed" in attempt:
        view["changed"], view["changed_total"] = _clean_str_list(
            attempt.get("changed"), 10)
    return view


_EVENT_INT_KEYS = ("round", "repeats", "chars", "limit", "rc")
_EVENT_TEXT_KEYS = ("stage", "signature", "error", "failure", "reason",
                    "note", "model", "commit", "branch", "remote", "gate",
                    "pr_url")


def _event_view(event: dict) -> dict:
    view = {"ts": _clean_text(event.get("ts"), 40),
            "kind": _clean_text(event.get("kind"), 64)}
    for key in _EVENT_INT_KEYS:
        if key in event:
            view[key] = _as_int(event.get(key))
    for key in _EVENT_TEXT_KEYS:
        if key in event:
            view[key] = _clean_text(event.get(key), 200)
    for key in ("files", "paths"):
        if key in event:
            view[key], _total = _clean_str_list(event.get(key), 5, 120)
    if isinstance(event.get("gates"), dict):
        gates = {}
        for name, ok in event["gates"].items():
            if len(gates) >= MAX_GATES:
                break
            clean_name = _clean_text(name, 64)
            if clean_name is not None:
                gates[clean_name] = _as_bool(ok)
        view["gates"] = gates
    return view


def _capped_views(value, max_items: int, view_fn):
    """(shown views of the most recent items, total, truncated)."""
    if not isinstance(value, list):
        return [], 0, False
    rows = [item for item in value if isinstance(item, dict)]
    shown = [view_fn(item) for item in rows[-max_items:]]
    return shown, len(value), len(value) > len(shown)


def _job_detail(job: dict) -> dict:
    changed, changed_total = _clean_str_list(
        job.get("changed_files"), MAX_CHANGED_FILES)
    attempts, attempts_total, attempts_truncated = _capped_views(
        job.get("attempts"), MAX_ATTEMPTS_SHOWN, _attempt_view)
    events, events_total, events_truncated = _capped_views(
        job.get("events"), MAX_EVENTS_SHOWN, _event_view)
    return {
        "id": _clean_text(job.get("id"), 64),
        "title": _title_of(job),
        "request": _clean_text(job.get("request"), MAX_REQUEST_CHARS),
        "status": _clean_text(job.get("status"), 32),
        "stage": _clean_text(job.get("stage"), 32),
        "created_at": _clean_text(job.get("created_at"), 40),
        "updated_at": _clean_text(job.get("updated_at"), 40),
        "branch": _clean_text(job.get("branch")),
        "base": _clean_text(job.get("base")),
        "base_branch": _clean_text(job.get("base_branch")),
        "base_commit": _clean_text(job.get("base_commit"), 64),
        "commit": _clean_text(job.get("commit"), 64),
        "pushed": _as_bool(job.get("pushed")),
        "pr_url": _clean_text(job.get("pr_url")),
        "rounds": _as_int(job.get("rounds")),
        "max_rounds": _as_int(job.get("max_rounds")),
        "result": _result_view(job.get("result")),
        "parked_reason": _clean_text(job.get("parked_reason")),
        "changed_files": changed,
        "changed_files_total": changed_total,
        "changed_files_truncated": changed_total > len(changed),
        "tests": _tests_view(job.get("tests")),
        "gates": _gates_view(job.get("gates")),
        "attempts": attempts,
        "attempts_total": attempts_total,
        "attempts_truncated": attempts_truncated,
        "events": events,
        "events_total": events_total,
        "events_truncated": events_truncated,
    }


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, list):
        return ",".join(_fmt(item) for item in value) or "-"
    if isinstance(value, dict):
        return ",".join(f"{k}:{_fmt(v)}" for k, v in value.items()) or "-"
    return str(value)


def _kv(row: dict, skip=()) -> str:
    return " ".join(f"{key}={_fmt(value)}" for key, value in row.items()
                    if key not in skip)


def _print_detail(detail: dict) -> None:
    rounds = _fmt(detail["rounds"])
    if detail["max_rounds"] is not None:
        rounds += f"/{detail['max_rounds']}"
    print(f"{_fmt(detail['id'])} {_fmt(detail['status'])} "
          f"stage={_fmt(detail['stage'])} rounds={rounds}")
    print(f"title: {_fmt(detail['title'])}")
    print(f"created_at: {_fmt(detail['created_at'])}")
    print(f"updated_at: {_fmt(detail['updated_at'])}")
    print(f"branch: {_fmt(detail['branch'])}")
    if detail["base"] is not None or detail["base_branch"] is not None:
        print(f"base: {_fmt(detail['base'])} "
              f"base_branch: {_fmt(detail['base_branch'])}")
    if detail["base_commit"] is not None:
        print(f"base_commit: {detail['base_commit']}")
    print(f"commit: {_fmt(detail['commit'])} pushed: {_fmt(detail['pushed'])}")
    print(f"pr_url: {_fmt(detail['pr_url'])}")
    print(f"request: {_fmt(detail['request'])}")
    result = detail["result"]
    print(f"result: {_kv(result) if result else '-'}")
    if detail["parked_reason"] is not None:
        print(f"parked_reason: {detail['parked_reason']}")
    print(f"changed_files ({detail['changed_files_total']}):")
    for path in detail["changed_files"]:
        print(f"  - {path}")
    if detail["changed_files_truncated"]:
        more = detail["changed_files_total"] - len(detail["changed_files"])
        print(f"  … and {more} more")
    tests = detail["tests"]
    print(f"tests: {_kv(tests) if tests else '-'}")
    print("gates:" if detail["gates"] else "gates: -")
    for name, gate in detail["gates"].items():
        print(f"  {name}: {_kv(gate)}")
    attempts_note = (f", showing last {len(detail['attempts'])}"
                     if detail["attempts_truncated"] else "")
    print(f"attempts ({detail['attempts_total']}{attempts_note}):")
    for attempt in detail["attempts"]:
        print(f"  {_kv(attempt, skip=('changed',))} "
              f"changed={len(attempt.get('changed') or [])} file(s)")
    events_note = (f", showing last {len(detail['events'])}"
                   if detail["events_truncated"] else "")
    print(f"events ({detail['events_total']}{events_note}):")
    for event in detail["events"]:
        rest = _kv(event, skip=("ts", "kind"))
        print(f"  {_fmt(event['ts'])} {_fmt(event['kind'])}"
              + (f" {rest}" if rest else ""))


def _cli_error(message) -> int:
    print(f"megacook selfbuild: {_clean_text(str(message)) or 'error'}",
          file=sys.stderr)
    return EXIT_ERROR


def cmd_list(args) -> int:
    limit = getattr(args, "limit", DEFAULT_LIST_LIMIT)
    if _as_int(limit) is None or not 1 <= limit <= MAX_LIST_LIMIT:
        return _cli_error(
            f"--limit must be an integer between 1 and {MAX_LIST_LIMIT}")
    try:
        store = store_for(args.state)
        jobs = store.all()
    except (CheckpointError, OSError) as e:
        return _cli_error(e)
    # Recent first: last update wins, creation then id break ties so the
    # order is deterministic for same-second checkpoints.
    jobs.sort(key=lambda j: (j.get("updated_at") if isinstance(
                                 j.get("updated_at"), str) else "",
                             j.get("created_at") if isinstance(
                                 j.get("created_at"), str) else "",
                             j.get("id") or ""),
              reverse=True)
    rows = [_job_summary(job) for job in jobs[:limit]]
    if getattr(args, "json", False):
        print(json.dumps({
            "state": str(store.root), "generated_at": utc_now(),
            "limit": limit, "count": len(rows), "total": len(jobs),
            "truncated": len(jobs) > len(rows), "jobs": rows,
        }, indent=2, sort_keys=True))
        return EXIT_OK
    print(f"state: {store.root}  jobs: showing {len(rows)} of {len(jobs)} "
          f"(limit {limit})")
    if not rows:
        print("  (no jobs)")
    for row in rows:
        print(f"  {_fmt(row['id'])} {_fmt(row['status']):<8} "
              f"stage={_fmt(row['stage']):<10} rounds={_fmt(row['rounds'])} "
              f"result={_fmt(row['result'])} "
              f"updated={_fmt(row['updated_at'])}  {_fmt(row['title'])}")
    return EXIT_OK


def cmd_show(args) -> int:
    job_id = getattr(args, "job_id", None)
    if not isinstance(job_id, str) or not _JOB_ID_RE.fullmatch(job_id):
        shown = _clean_text(job_id if isinstance(job_id, str) else "", 64)
        return _cli_error(f"invalid job id {shown!r}: "
                          "expected sb-<10 lowercase hex chars>")
    try:
        store = store_for(args.state)
        job = store.load(job_id)
    except (CheckpointError, OSError) as e:
        return _cli_error(e)
    if job is None:
        return _cli_error(f"no selfbuild job {job_id} in {store.root}")
    detail = _job_detail(job)
    if getattr(args, "json", False):
        print(json.dumps(detail, indent=2, sort_keys=True))
    else:
        _print_detail(detail)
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
    if cmd == "list":
        return cmd_list(args)
    if cmd == "show":
        return cmd_show(args)
    print(f"megacook selfbuild: unknown command {cmd!r}", file=sys.stderr)
    return EXIT_ERROR


def main(argv=None) -> int:
    """Entry point for ``megacook selfbuild ...``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return selfbuild_command(args)
