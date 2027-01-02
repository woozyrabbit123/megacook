"""``jarvis-consult`` command line (also reachable as ``megacook consult ...``)."""
from __future__ import annotations

import argparse
import json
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


def _read_text(path: str, *, label: str) -> str:
    try:
        return Path(path).expanduser().read_text(encoding="utf-8")
    except OSError as exc:
        raise UsageError(f"cannot read {label} {path}: {exc}") from None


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


# -- nightly queue (read-only) --------------------------------------------------
# The nightly hook consumes <home>/nightly-queue.jsonl, but nothing could list
# what was queued (or spot a corrupt line) without running the hook.
# queue_report() is read-only: it creates nothing, sends nothing, counts
# corrupt lines instead of dying on the first one, and by default shows only
# item/key names plus question length -- full question text needs --full.
def queue_report(queue_path, *, limit=50, full=False) -> dict:
    path = Path(queue_path).expanduser()
    out = {"queue": str(path), "exists": path.is_file(), "entries": [],
           "total": 0, "corrupt": 0, "truncated": False,
           "creates_nothing": True, "sends_nothing": True}
    if not out["exists"]:
        return out
    limit = max(0, min(int(limit), 1000))
    try:
        with path.open("rb") as fh:
            raw = fh.read(4_000_001)
        if len(raw) > 4_000_000:
            out["truncated"] = True
            raw = raw[:4_000_000]
            # Drop the partial tail line: counting it would report a
            # phantom corrupt entry (exit refused) for a valid queue.
            raw = raw.rsplit(b"\n", 1)[0] if b"\n" in raw else b""
        # Strict per-line UTF-8: the hook opens the queue as UTF-8 and
        # dies on bad bytes, so errors="replace" would call such a line
        # valid here while the nightly run crashes on it.
        lines = raw.splitlines()
    except OSError as exc:
        raise UsageError(f"cannot read queue {path}: {exc}") from None
    for lineno, raw_line in enumerate(lines, 1):
        try:
            line = raw_line.decode("utf-8")
        except UnicodeDecodeError:
            out["corrupt"] += 1
            continue
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        try:
            row = json.loads(text)
        except ValueError:
            out["corrupt"] += 1
            continue
        if not isinstance(row, dict) or not isinstance(row.get("question"), str) \
                or not row["question"].strip():
            out["corrupt"] += 1
            continue
        out["total"] += 1
        if len(out["entries"]) >= limit:
            out["truncated"] = True
            continue
        entry = {"line": lineno, "item": row.get("item") if isinstance(row.get("item"), str) else None,
                 "keys": sorted(str(k) for k in row),
                 "question_chars": len(row["question"])}
        if full:
            entry["question"] = row["question"]
        out["entries"].append(entry)
    return out


def cmd_queue(args) -> int:
    home = Path(args.home).expanduser() if args.home else state_home()
    path = Path(args.queue).expanduser() if args.queue else home / "nightly-queue.jsonl"
    out = queue_report(path, limit=args.limit, full=args.full)
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(f"queue {out['queue']}: {out['total']} queued, {out['corrupt']} corrupt"
              + ("" if out["exists"] else " (missing)"))
        def clean(text):  # queue text is untrusted: no terminal escapes
            return "".join(c if c.isprintable() else "?" for c in str(text))
        for e in out["entries"]:
            print(f"  line {e['line']}: item={clean(e['item']) if e['item'] else '-'} "
                  f"question={e['question_chars']} chars "
                  f"keys={','.join(clean(k) for k in e['keys'])}")
            if args.full:
                print(f"    {clean(e['question'])}")
    return EXIT_REFUSED if out["corrupt"] else EXIT_OK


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
    p.add_argument("--max-chars", type=int, default=MAX_PACK_CHARS)
    p.add_argument("--answer-timeout", type=float, default=150.0)
    p.add_argument("--poll", type=float, default=2.0)
    p.add_argument("--rounds", type=int, default=1)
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
    q.add_argument("-n", type=int, default=10)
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
    p.add_argument("--max-chars", type=int, default=MAX_PACK_CHARS)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("queue", help="list the nightly queue read-only (sends/creates nothing)")
    p.add_argument("--queue", help="JSONL queue (default <home>/nightly-queue.jsonl)")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--full", action="store_true", help="show full question text")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_queue)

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
