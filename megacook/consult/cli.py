"""``jarvis-consult`` command line (also reachable as ``megacook consult ...``)."""
from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
from pathlib import Path

from . import (AUTO_PRIORITY, EXIT_OK, EXIT_REFUSED, MAX_PACK_CHARS, ROLES, SURFACES,
               ledger_path, state_home)
from . import guard, hooks, ledger, prompts
from .errors import ConsultError, PolicyRefusal, TransportError, UsageError
from .ratelimit import RateLimiter
from .seats import CDPDriver, parse_seats, run_consult


def _ledger_path(args) -> Path | None:
    home = getattr(args, "home", None)
    if home:
        return Path(home).expanduser() / "jarvis-consult.jsonl"
    return None


def _rate_limiter(args) -> RateLimiter:
    home = getattr(args, "home", None)
    return RateLimiter(home=Path(home).expanduser() if home else None)


# Bounds at the CLI edge: a flag must never silently defeat the limit it names
# (pack cap, answer timeout, poll cadence, send rounds) or dump the ledger.
MAX_ANSWER_TIMEOUT = 3600.0   # seconds; default 150
MIN_POLL = 0.1                # seconds; below this the tab poll busy-loops
MAX_POLL = 60.0               # seconds; default 2
MAX_ROUNDS = 10               # each round re-sends to every seat
MAX_READ_BYTES = 1_000_000    # question/claim/evidence/check files (25x pack cap)


def _bounded_int(lo: int, hi: int | None = None):
    def parse(value: str) -> int:
        try:
            number = int(value, 10)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"must be an integer, got {value!r}") from None
        if number < lo or (hi is not None and number > hi):
            bound = f"between {lo} and {hi}" if hi is not None else f"at least {lo}"
            raise argparse.ArgumentTypeError(f"must be {bound}, got {number}")
        return number
    return parse


def _bounded_float(lo: float, hi: float, *, lo_inclusive: bool = True):
    def parse(value: str) -> float:
        try:
            number = float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"must be a number, got {value!r}") from None
        if not math.isfinite(number):
            raise argparse.ArgumentTypeError(f"must be finite, got {value!r}")
        if number < lo or (number == lo and not lo_inclusive) or number > hi:
            left = "[" if lo_inclusive else "("
            raise argparse.ArgumentTypeError(
                f"must be in {left}{lo:g}, {hi:g}], got {number:g}")
        return number
    return parse


def _read_text(path: str, *, label: str) -> str:
    # Regular files only, size-capped, strict UTF-8: a FIFO/huge/non-UTF-8
    # question file must be a usage error, never a hang, OOM or traceback.
    # O_NONBLOCK + fstat closes the stat/open race (FIFO swapped in after a
    # path check still cannot block the open).
    try:
        fd = os.open(Path(path).expanduser(), os.O_RDONLY | os.O_NONBLOCK)
    except OSError as exc:
        raise UsageError(f"cannot read {label} {path}: {exc}") from None
    try:
        with os.fdopen(fd, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise UsageError(f"cannot read {label} {path}: not a regular file")
            data = handle.read(MAX_READ_BYTES + 1)
    except OSError as exc:
        raise UsageError(f"cannot read {label} {path}: {exc}") from None
    if len(data) > MAX_READ_BYTES:
        raise UsageError(
            f"{label} {path} is too large: over the {MAX_READ_BYTES}-byte limit")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise UsageError(f"cannot read {label} {path}: not valid UTF-8") from None


# -- seats -------------------------------------------------------------------------------

def cmd_seats(args) -> int:
    limiter = _rate_limiter(args)
    probe: dict = {}
    cdp_error = None
    try:
        driver = CDPDriver()
        probe = driver.probe()
    except TransportError as exc:
        cdp_error = str(exc)
    rows = []
    for name in sorted(SURFACES):
        surf = SURFACES[name]
        info = probe.get(name, {})
        if cdp_error:
            live = "cdp-unreachable"
        elif not info:
            live = "not-open"
        elif info.get("challenge"):
            live = "challenge-wall"
        elif info.get("composer"):
            live = "ready"
        else:
            live = "no-composer"
        state = limiter.describe(name)
        rows.append({
            "surface": name, "label": surf.label, "live": live,
            "tab_url": info.get("url", ""), "title": info.get("title", ""),
            "min_gap_seconds": state["limits"]["min_gap_seconds"],
            "max_per_hour": state["limits"]["max_per_hour"],
            "max_per_day": state["limits"]["max_per_day"],
            "hour": state["hour"], "day": state["day"],
            "allowed": state["allowed"], "reason": state["reason"],
        })
    if args.json:
        print(json.dumps({"cdp_error": cdp_error, "surfaces": rows}, indent=2))
        return EXIT_OK
    if cdp_error:
        print(f"CDP: {cdp_error}")
    print(f"{'surface':11s} {'live':16s} {'hour':>4s} {'day':>4s} {'gap':>4s}  label")
    for row in rows:
        print(f"{row['surface']:11s} {row['live']:16s} {row['hour']:4d} {row['day']:4d} "
              f"{row['min_gap_seconds']:4.0f}  {row['label']}")
    print("auto seat order: " + " > ".join(AUTO_PRIORITY))
    return EXIT_OK


# -- run ---------------------------------------------------------------------------------

def cmd_run(args) -> int:
    if bool(args.question) == bool(args.question_file):
        raise UsageError("pass exactly one of --question or --question-file")
    question = args.question if args.question else _read_text(args.question_file,
                                                              label="question file")
    home = Path(args.home).expanduser() if args.home else state_home()
    run = run_consult(
        question=question, context_files=args.context or [], seats=args.seats,
        item=args.item, consult_id=args.id, home=home,
        max_chars=args.max_chars, answer_timeout=args.answer_timeout, poll=args.poll,
        dry_run=args.dry_run, screens_dir=args.screens_dir, rounds=args.rounds,
        ledger_path=_ledger_path(args),
    )
    if args.json:
        print(json.dumps(run, indent=2, ensure_ascii=False))
        return EXIT_OK
    if args.dry_run:
        print(f"DRY RUN {run['id']}: nothing sent. pack {run['pack_chars']} chars, "
              f"{len(run['seats'])} seats")
        for seat, plan in zip(run["seats"], run["plan"]):
            rc = run["rate_checks"][seat["name"]]
            flag = "ok" if rc["allowed"] else f"LIMITED ({rc['reason']})"
            print(f"  {seat['role']:12s} {seat['name']:11s} {plan['prompt_chars']:6d} chars  "
                  f"limit={flag}  marker={plan['marker']}")
            if args.show_prompts:
                print("----- prompt -----")
                print(plan["prompt"])
                print("----- end -----")
        return EXIT_OK
    print(f"consult {run['id']}  item={run['item'] or '-'}  rounds={run['rounds']}  "
          f"pack={run['pack_chars']} chars")
    print(f"run dir: {run['run_dir']}")
    for res in run["results"]:
        extra = ""
        if res.get("screenshot"):
            extra += f" screen={res['screenshot']['path']}"
        if res.get("detail"):
            extra += f" ({res['detail']})"
        print(f"  {res['role']:12s} {res['surface']:11s} {res['status']:16s} "
              f"{len(res.get('text') or ''):5d} chars{extra}")
    for res in run["results"]:
        text = res.get("text") or ""
        if not text:
            continue
        print(f"\n===== {res['role'].upper()} / {res['surface']} ({res['status']}) =====")
        print(text)
    print(f"\nledger: {_ledger_path(args) or ledger_path()} row {run['id']} "
          "(result=unresolved until you record the verified outcome)")
    print(f"record: jarvis-consult log record {run['id']} --result verified-change "
          "--changed '...' --hit-for <surface> --verified")
    return EXIT_OK


# -- hooks -------------------------------------------------------------------------------

def cmd_hook(args) -> int:
    home = Path(args.home).expanduser() if args.home else state_home()
    kind = args.hook_kind
    params: dict = {"seats": args.seats}
    if kind == "stuck":
        params.update({
            "first_failure": args.first_failure, "attempts": args.attempts,
            "question": args.question, "context_files": args.context or [],
            "item": args.item, "stuck_key": args.key,
        })
    elif kind == "pr-review":
        info = hooks.collect_pr(args.repo, args.pr)
        params.update({
            "repo": args.repo, "pr_number": args.pr, "head_sha": info["head_sha"],
            "state": info["state"], "draft": info["draft"], "title": info["title"],
            "body": info["body"], "diff": info["diff"], "url": info["url"],
        })
    elif kind == "before-done":
        claim = args.claim or _read_text(args.claim_file, label="claim file")
        evidence = _read_text(args.evidence, label="evidence file") if args.evidence else ""
        params.update({"claim": claim, "evidence": evidence, "item": args.item})
    elif kind == "nightly":
        if args.queue:
            params["queue"] = args.queue
    out = hooks.dispatch_hook(kind, params=params, home=home, dry_run=not args.run)
    if args.json or not args.run:
        print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    else:
        print(f"hook {kind}: due={out.get('due')} ran={out.get('ran')} "
              f"reason={out.get('reason', '')}")
        run = out.get("run")
        if isinstance(run, dict) and run.get("id"):
            print(f"consult {run['id']} run dir: {run.get('run_dir', '')}")
            for res in run.get("results", []):
                print(f"  {res['role']:12s} {res['surface']:11s} {res['status']}")
    return EXIT_OK


# -- log ---------------------------------------------------------------------------------

def cmd_log(args) -> int:
    ledger_file = _ledger_path(args)
    if args.log_command == "record":
        if not args.result:
            raise UsageError("--result is required for log record")
        row = ledger.record_outcome(
            args.id, result=args.result, changed=args.changed or [], hit_for=args.hit_for or [],
            verified=args.verified, note=args.note, path=ledger_file)
        print(json.dumps(row, indent=2, ensure_ascii=False))
        return EXIT_OK
    rows = ledger.load_rows(ledger_file)
    if args.log_command == "tail":
        rows = rows[-args.n:]
        for row in rows:
            print(json.dumps(row, ensure_ascii=False))
        return EXIT_OK
    found = [r for r in rows if r.get("id") == args.id]
    if not found:
        raise UsageError(f"no consult with id {args.id!r}")
    print(json.dumps(found[-1], indent=2, ensure_ascii=False))
    return EXIT_OK


def cmd_hitrate(args) -> int:
    ledger_file = _ledger_path(args)
    rows = ledger.load_rows(ledger_file)
    info = ledger.summary(rows)
    if args.daily:
        print(ledger.daily_line(rows))
        return EXIT_OK
    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return EXIT_OK
    print(f"consults: {info['consults']}   verified hits: {info['hits']}")
    print(f"results: " + ", ".join(f"{k}={v}" for k, v in info["results"].items()))
    print(f"{'surface':11s} {'hits':>5s} {'consults':>8s} {'rate':>6s}")
    for name, s in info["per_surface"].items():
        print(f"{name:11s} {s['hits']:5d} {s['consults']:8d} {s['rate']:6.1%}")
    best = info["best_win"]
    if isinstance(best, (list, tuple)):
        best = "; ".join(str(x) for x in best)
    print(f"best win: {best or 'none'}")
    return EXIT_OK


def cmd_limits(args) -> int:
    limiter = _rate_limiter(args)
    names = [args.surface] if args.surface else sorted(SURFACES)
    rows = [limiter.describe(n) for n in names]
    if args.json:
        print(json.dumps(rows, indent=2))
        return EXIT_OK
    print(f"{'surface':11s} {'ok':>5s} {'hour':>4s} {'day':>4s} {'gap':>4s}  reason")
    for row in rows:
        print(f"{row['surface']:11s} {str(row['allowed']):>5s} {row['hour']:4d} "
              f"{row['day']:4d} {row['limits']['min_gap_seconds']:4.0f}  {row['reason']}")
    return EXIT_OK


def cmd_check(args) -> int:
    bad = 0
    for path in args.files:
        try:
            text = _read_text(path, label="file")
        except ConsultError as exc:
            print(f"FAIL {path}: {exc}", file=sys.stderr)
            bad += 1
            continue
        findings = guard.scan(text)
        if findings:
            bad += 1
            detail = "; ".join(f.describe(path) for f in findings[:5])
            more = f" (+{len(findings) - 5} more)" if len(findings) > 5 else ""
            print(f"FAIL {path}: {detail}{more}")
        elif len(text) > args.max_chars:
            bad += 1
            print(f"FAIL {path}: {len(text)} chars over the {args.max_chars}-char limit")
        else:
            print(f"PASS {path}: {len(text)} chars, no hard-limit findings")
    return EXIT_REFUSED if bad else EXIT_OK


# -- parser ------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jarvis-consult",
        description="Ask 2-3 browser chatbot seats (propose / attack / alternatives) on a "
                    "question with full context, log the outcome, enforce the hard limits.")
    parser.add_argument("--home", default=None,
                        help="state directory (default ~/.hermes/state/jarvis-consult)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("seats", help="list surfaces, live state over CDP and rate limits")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_seats)

    p = sub.add_parser("run", help="run one consult")
    p.add_argument("--question")
    p.add_argument("--question-file")
    p.add_argument("--context", action="append", default=[],
                   help="context file (repeatable; scanned by the privacy guard first)")
    p.add_argument("--item", help="ledger key or short item name")
    p.add_argument("--seats", default="auto",
                   help="ROLE:SURFACE,... e.g. propose:gemini,attack:perplexity,"
                        "alternatives:deepseek, or auto")
    p.add_argument("--id", help="consult id (default time-based + random)")
    p.add_argument("--max-chars", type=_bounded_int(1, MAX_PACK_CHARS),
                   default=MAX_PACK_CHARS,
                   help=f"pack cap in chars (1..{MAX_PACK_CHARS})")
    p.add_argument("--answer-timeout",
                   type=_bounded_float(0.0, MAX_ANSWER_TIMEOUT, lo_inclusive=False),
                   default=150.0, help="seconds to wait per seat (0..3600]")
    p.add_argument("--poll", type=_bounded_float(MIN_POLL, MAX_POLL), default=2.0,
                   help="seconds between tab polls [0.1..60]")
    p.add_argument("--rounds", type=_bounded_int(1, MAX_ROUNDS), default=1,
                   help=f"send rounds (1..{MAX_ROUNDS})")
    p.add_argument("--screens-dir")
    p.add_argument("--dry-run", action="store_true",
                   help="build and check everything, send nothing")
    p.add_argument("--show-prompts", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("hook", help="evaluate/run an automatic hook")
    hk = p.add_subparsers(dest="hook_kind", required=True)

    q = hk.add_parser("stuck", help="stuck 15+ min or 2+ failed attempts")
    q.add_argument("--first-failure", help="ISO-8601 or epoch of first failed attempt")
    q.add_argument("--attempts", type=int, default=0)
    q.add_argument("--question")
    q.add_argument("--context", action="append", default=[])
    q.add_argument("--item")
    q.add_argument("--key", help="state key for this stuck episode")
    q.add_argument("--seats", default=None)
    q.add_argument("--run", action="store_true")
    q.add_argument("--json", action="store_true")

    q = hk.add_parser("pr-review", help="new head SHA on an open PR")
    q.add_argument("--repo", required=True, help="OWNER/REPO")
    q.add_argument("--pr", required=True, type=int)
    q.add_argument("--seats", default=None)
    q.add_argument("--run", action="store_true")
    q.add_argument("--json", action="store_true")

    q = hk.add_parser("before-done", help="attack a done claim before it is reported")
    q.add_argument("--claim")
    q.add_argument("--claim-file")
    q.add_argument("--evidence", help="file with the evidence supplied so far")
    q.add_argument("--item")
    q.add_argument("--seats", default=None)
    q.add_argument("--run", action="store_true")
    q.add_argument("--json", action="store_true")

    q = hk.add_parser("nightly", help="once-a-day consult from the nightly queue")
    q.add_argument("--queue", help="JSONL queue (default <home>/nightly-queue.jsonl)")
    q.add_argument("--seats", default=None)
    q.add_argument("--run", action="store_true")
    q.add_argument("--json", action="store_true")

    p.set_defaults(func=cmd_hook)

    p = sub.add_parser("log", help="ledger: record outcome, show, tail")
    lg = p.add_subparsers(dest="log_command", required=True)
    q = lg.add_parser("record", help="record the verified outcome for a consult id")
    q.add_argument("id")
    q.add_argument("--result", choices=ledger.RESULT_VALUES)
    q.add_argument("--changed", action="append", default=[])
    q.add_argument("--hit-for", action="append", default=[])
    q.add_argument("--verified", action="store_true")
    q.add_argument("--unverified", action="store_true")
    q.add_argument("--note")
    q = lg.add_parser("show", help="show one ledger row by id")
    q.add_argument("id")
    q = lg.add_parser("tail", help="show the last N rows")
    q.add_argument("-n", type=_bounded_int(1), default=10,
                   help="rows to show (at least 1)")
    p.set_defaults(func=cmd_log)

    p = sub.add_parser("hitrate", help="per-chatbot hit rate (hits / consults sat in)")
    p.add_argument("--daily", action="store_true", help="one-line daily report")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_hitrate)

    p = sub.add_parser("limits", help="per-chatbot rate-limit usage")
    p.add_argument("surface", nargs="?")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_limits)

    p = sub.add_parser("check", help="scan files with the hard-limit guard (sends nothing)")
    p.add_argument("files", nargs="+")
    p.add_argument("--max-chars", type=_bounded_int(1), default=MAX_PACK_CHARS,
                   help="char limit per file (at least 1)")
    p.set_defaults(func=cmd_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "log" and getattr(args, "log_command", "") == "record":
        if args.verified and args.unverified:
            parser.error("--verified and --unverified are mutually exclusive")
        if args.unverified:
            args.verified = False
        # expand comma-separated --hit-for values
        args.hit_for = [x for chunk in args.hit_for for x in chunk.split(",") if x]
    try:
        return int(args.func(args) or EXIT_OK)
    except ConsultError as exc:
        print(f"jarvis-consult: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("jarvis-consult: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
