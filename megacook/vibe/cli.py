"""``megacook vibe plan`` / ``check`` / ``build`` / ``status`` handlers."""
from __future__ import annotations

import copy
import json
import shlex
import sys

from .build import VibeBuildError, build_plan, build_status
from .client import RouterClient, VibeError
from .plan import check_run_dir, plan_request, validate_run_id

# Pinned inventory of the ``megacook vibe`` subcommands dispatched by
# ``vibe_command`` below.  It is deliberately *pinned*, not derived: the
# argparse tree is built inside ``megacook.cli.main()``, so there is no
# importable parser to introspect without running ``main``.  The table is
# kept honest by tests that check every name and required/optional argument
# against the real dispatch branches and the real ``megacook vibe ...``
# parser, so drift fails CI instead of silently misleading operators.
# ``side_effect`` classes: ``read_only`` (pure file inspection),
# ``network_and_write`` (loopback-router calls plus run-directory writes),
# ``executes_workers_and_git`` (sandboxed workers/tests, worktrees, branch).
_VIBE_COMMAND_INVENTORY = (
    {
        "name": "check",
        "summary": "verify spec.md acceptance checks map to tests and the "
                   "DAG waves have no file conflicts",
        "handler": "check_run_dir",
        "required_args": ["dir"],
        "optional_args": [],
        "side_effect": "read_only",
        "writes": [],
        "network": False,
        "executes": False,
        "uses_config": False,
        "honours_kill_switch": False,
        "exit_codes": [0, 1],
    },
    {
        "name": "plan",
        "summary": "turn a plain request into intake, spec.md and a task DAG "
                   "via the loopback router",
        "handler": "plan_request",
        "required_args": ["request"],
        "optional_args": ["--out", "--run-id"],
        "side_effect": "network_and_write",
        "writes": ["vibe run directory (request/intake/spec/DAG/state)"],
        "network": True,
        "executes": False,
        "uses_config": True,
        "honours_kill_switch": False,
        "exit_codes": [0, 2, 3],
    },
    {
        "name": "status",
        "summary": "show vibe build state for a plan directory",
        "handler": "build_status",
        "required_args": ["dir"],
        "optional_args": ["--json"],
        "side_effect": "read_only",
        "writes": [],
        "network": False,
        "executes": False,
        "uses_config": False,
        "honours_kill_switch": False,
        "exit_codes": [0, 2],
    },
    {
        "name": "build",
        "summary": "execute a vibe plan: parallel sandboxed task waves into "
                   "a dedicated local branch, with resume",
        "handler": "build_plan",
        "required_args": ["dir", "--repo"],
        "optional_args": ["--branch", "--max-parallel", "--retries",
                          "--worker-cmd", "--model", "--timeout",
                          "--test-timeout", "--work-root",
                          "--kill-switch-path", "--json"],
        "side_effect": "executes_workers_and_git",
        "writes": ["task/integration worktrees", "local integration branch",
                   "build state and build-report.json in the plan directory"],
        # Default opencode worker contacts free models; a local
        # --worker-cmd may not, but the class must not claim offline.
        "network": True,
        "executes": True,
        "uses_config": True,
        "honours_kill_switch": True,
        "exit_codes": [0, 1, 2],
    },
)


def vibe_command_inventory() -> dict:
    """Machine-readable inventory of the ``megacook vibe`` subcommands.

    Returns a fresh, JSON-serialisable dict (mutating it cannot corrupt the
    pinned table) naming each subcommand's required/optional arguments,
    handler, side-effect class, writes/network/executes flags and exit
    codes.  ``source`` is ``"pinned"`` and ``derived_from_parser`` is
    ``False``: the table is maintained beside the real dispatch in
    ``vibe_command`` and verified against it (and the real parser) by
    tests, not introspected from argparse at runtime.  Calling this runs
    no command: no handler, config load, router client, worker, network
    or filesystem write.
    """
    return {
        "command": "vibe",
        "source": "pinned",
        "derived_from_parser": False,
        "dispatch": "megacook.vibe.cli.vibe_command",
        "runs_command": False,
        "commands": copy.deepcopy(list(_VIBE_COMMAND_INVENTORY)),
    }


def vibe_command(args) -> int:
    if args.vibe_command == "check":
        errs = check_run_dir(args.dir)
        if errs:
            for e in errs:
                print(f"FAIL: {e}")
            return 1
        print(f"OK: {args.dir}: acceptance checks all map to tests and the DAG waves "
              "have no file conflicts")
        return 0

    if args.vibe_command == "plan":
        if getattr(args, "run_id", None) is not None:
            try:
                validate_run_id(args.run_id)
            except VibeError as e:
                print(f"megacook vibe: {e}", file=sys.stderr)
                return 2
        from ..config import load
        try:
            cfg = load(args.config)
        except Exception as e:
            print(f"megacook: cannot load config: {e}", file=sys.stderr)
            return 2
        client = RouterClient(base_url=f"http://127.0.0.1:{cfg['server']['port']}")
        try:
            res = plan_request(args.request, client, cfg=cfg,
                               out_root=args.out, run_id=args.run_id)
        except VibeError as e:
            print(f"megacook vibe: {e}", file=sys.stderr)
            return 2
        summary = {k: res.get(k) for k in (
            "run_id", "status", "out_dir", "title", "acceptance_checks",
            "mapped_tests", "tasks", "waves", "models") if k in res}
        if res["status"] == "needs_input":
            summary["questions"] = res.get("questions", [])
        print(json.dumps(summary, indent=2))
        if res["status"] == "needs_input":
            for q in res.get("questions", []):
                print(f"QUESTION {q.get('id', '')}: {q['question']} ({q.get('why', '')})",
                      file=sys.stderr)
            return 3
        return 0

    if args.vibe_command == "status":
        try:
            status = build_status(args.dir)
        except VibeError as e:
            print(f"megacook vibe: {e}", file=sys.stderr)
            return 2
        if getattr(args, "json", False):
            print(json.dumps(status, indent=2, sort_keys=True))
        else:
            print(f"{status['plan_dir']}: {status['status']}"
                  + (f" branch={status['branch']}" if status["branch"] else ""))
            for tid, row in status["tasks"].items():
                extra = f" ({row['error']})" if row.get("error") else ""
                print(f"  {tid} {row['status']} attempts={row.get('attempts', 0)}{extra}")
        return 0

    if args.vibe_command == "build":
        from ..selfbuild.worker import CommandWorker, OpencodeCodeWorker, WorkerError
        # Kill-switch path: explicit flag, else the loaded config's, else the
        # build's defaults (system + user-layout paths are always checked).
        kill_switch_path = getattr(args, "kill_switch_path", None)
        if kill_switch_path is None:
            try:
                from ..config import load
                cfg = load(getattr(args, "config", None))
                kill_switch_path = (cfg.get("security") or {}).get("kill_switch_path")
            except Exception as e:
                if getattr(args, "config", None):
                    print(f"megacook: cannot load config: {e}", file=sys.stderr)
                    return 2
                kill_switch_path = None
        try:
            if getattr(args, "worker_cmd", None):
                worker = CommandWorker(shlex.split(args.worker_cmd),
                                       timeout=args.timeout, sandbox=True)
            else:
                worker = OpencodeCodeWorker(models=args.model or None,
                                            timeout=args.timeout, sandbox=True)
        except WorkerError as e:
            print(f"megacook vibe: {e}", file=sys.stderr)
            return 2
        try:
            report = build_plan(
                args.dir, args.repo, worker, branch=args.branch,
                max_parallel=args.max_parallel, retries=args.retries,
                work_root=args.work_root, test_timeout=args.test_timeout,
                kill_switch_path=kill_switch_path)
        except VibeBuildError as e:
            print(f"megacook vibe build: {e}", file=sys.stderr)
            return 2
        if getattr(args, "json", False):
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(f"vibe build {report['status']}: branch {report['branch']} "
                  f"at {report['integration_commit'][:12]}")
            for tid, row in report["tasks"].items():
                extra = f" ({row['error']})" if row.get("error") else ""
                print(f"  {tid} {row['status']} attempts={row.get('attempts', 0)}{extra}")
            for ac_id, row in report["acceptance"].items():
                print(f"  {ac_id} {'pass' if row['ok'] else 'FAIL'}")
            print(f"report: {args.dir}/build-report.json")
        return 0 if report["status"] == "passed" else 1

    print("megacook vibe: unknown command", file=sys.stderr)
    return 2
