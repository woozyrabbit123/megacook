"""``megacook vibe plan`` / ``check`` / ``build`` / ``status`` handlers.

Every interpolated value in the text (non-JSON) output is escaped with
``logfmt.escape_terminal``: question/why text is raw model output, task
ids/status/errors and branch names come from plan/build state files, and
error text can carry provider or subprocess detail -- none of it may emit
live terminal escapes, forge a ``QUESTION``/status line, or crash the CLI
on a lone surrogate.  JSON output is unchanged (``json.dumps`` already
escapes control characters) and still carries the original values.
"""
from __future__ import annotations

import json
import shlex
import sys

from ..logfmt import escape_terminal as _safe
from .build import VibeBuildError, build_plan, build_status
from .client import RouterClient, VibeError
from .plan import check_run_dir, plan_request, validate_run_id


def vibe_command(args) -> int:
    if args.vibe_command == "check":
        errs = check_run_dir(args.dir)
        if errs:
            for e in errs:
                print(f"FAIL: {_safe(e)}")
            return 1
        print(f"OK: {_safe(args.dir)}: acceptance checks all map to tests and the DAG waves "
              "have no file conflicts")
        return 0

    if args.vibe_command == "plan":
        if getattr(args, "run_id", None) is not None:
            try:
                validate_run_id(args.run_id)
            except VibeError as e:
                print(f"megacook vibe: {_safe(e)}", file=sys.stderr)
                return 2
        from ..config import load
        try:
            cfg = load(args.config)
        except Exception as e:
            print(f"megacook: cannot load config: {_safe(e)}", file=sys.stderr)
            return 2
        client = RouterClient(base_url=f"http://127.0.0.1:{cfg['server']['port']}")
        try:
            res = plan_request(args.request, client, cfg=cfg,
                               out_root=args.out, run_id=args.run_id)
        except VibeError as e:
            print(f"megacook vibe: {_safe(e)}", file=sys.stderr)
            return 2
        summary = {k: res.get(k) for k in (
            "run_id", "status", "out_dir", "title", "acceptance_checks",
            "mapped_tests", "tasks", "waves", "models") if k in res}
        if res["status"] == "needs_input":
            summary["questions"] = res.get("questions", [])
        print(json.dumps(summary, indent=2))
        if res["status"] == "needs_input":
            for q in res.get("questions", []):
                print(f"QUESTION {_safe(q.get('id', ''))}: {_safe(q['question'])} "
                      f"({_safe(q.get('why', ''))})",
                      file=sys.stderr)
            return 3
        return 0

    if args.vibe_command == "status":
        try:
            status = build_status(args.dir)
        except VibeError as e:
            print(f"megacook vibe: {_safe(e)}", file=sys.stderr)
            return 2
        if getattr(args, "json", False):
            print(json.dumps(status, indent=2, sort_keys=True))
        else:
            print(f"{_safe(status['plan_dir'])}: {_safe(status['status'])}"
                  + (f" branch={_safe(status['branch'])}" if status["branch"] else ""))
            for tid, row in status["tasks"].items():
                extra = f" ({_safe(row['error'])})" if row.get("error") else ""
                print(f"  {_safe(tid)} {_safe(row['status'])} "
                      f"attempts={_safe(row.get('attempts', 0))}{extra}")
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
                    print(f"megacook: cannot load config: {_safe(e)}", file=sys.stderr)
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
            print(f"megacook vibe: {_safe(e)}", file=sys.stderr)
            return 2
        try:
            report = build_plan(
                args.dir, args.repo, worker, branch=args.branch,
                max_parallel=args.max_parallel, retries=args.retries,
                work_root=args.work_root, test_timeout=args.test_timeout,
                kill_switch_path=kill_switch_path)
        except VibeBuildError as e:
            print(f"megacook vibe build: {_safe(e)}", file=sys.stderr)
            return 2
        if getattr(args, "json", False):
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(f"vibe build {_safe(report['status'])}: branch {_safe(report['branch'])} "
                  f"at {_safe(str(report['integration_commit'])[:12])}")
            for tid, row in report["tasks"].items():
                extra = f" ({_safe(row['error'])})" if row.get("error") else ""
                print(f"  {_safe(tid)} {_safe(row['status'])} "
                      f"attempts={_safe(row.get('attempts', 0))}{extra}")
            for ac_id, row in report["acceptance"].items():
                print(f"  {_safe(ac_id)} {'pass' if row['ok'] else 'FAIL'}")
            print(f"report: {_safe(args.dir)}/build-report.json")
        return 0 if report["status"] == "passed" else 1

    print("megacook vibe: unknown command", file=sys.stderr)
    return 2
