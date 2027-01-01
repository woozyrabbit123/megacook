from __future__ import annotations

import argparse
import sqlite3
import fcntl
import json
import logging
import math
import os
import stat
import sys
import uuid
from pathlib import Path

from . import __version__
from .config import ConfigError, config_path, load, state_dir
from .logfmt import SafeLogFormatter
from .private_fs import open_private_lock
from .store import QuotaStateError


# Generous ceiling for CLI durations: a week.  Anything larger is a typo or
# an attempt to defeat the bound the flag exists to enforce (and huge finite
# values overflow time.sleep / subprocess timeouts downstream).
_MAX_CLI_SECONDS = 7 * 24 * 3600.0


def _seconds(*, allow_zero):
    """argparse type for duration flags: finite, bounded seconds.

    Plain ``type=float`` accepts nan/inf/1e999/1e308 and negatives; handed
    downstream a NaN/inf timeout never fires and an inf wait deadline never
    exhausts, silently defeating the bound.  Reject at parse time instead.
    ``allow_zero`` preserves flags where 0 already meant "use the default"
    or "no wait".
    """
    def parse(value):
        try:
            seconds = float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"invalid seconds value: {value!r}") from None
        low = "at least 0" if allow_zero else "greater than 0"
        if not math.isfinite(seconds) or seconds > _MAX_CLI_SECONDS \
                or seconds < 0 or (seconds == 0 and not allow_zero):
            raise argparse.ArgumentTypeError(
                f"must be {low} and at most {_MAX_CLI_SECONDS:g} seconds, "
                f"got {value!r}")
        return seconds
    return parse


def _configure_logging() -> None:
    """Install the one central log handler.

    All services enter through ``main`` below, so this covers every
    ``megacook`` logger.  ``SafeLogFormatter`` keeps the historical line
    shape but escapes control characters and bounds each record, so
    untrusted logged values (tool names, session scope, job ids, exception
    text) cannot forge log lines, inject terminal escapes or flood the
    journal.  As before, ``basicConfig`` is a no-op if the embedding
    process already configured root handlers.
    """
    handler = logging.StreamHandler()
    handler.setFormatter(SafeLogFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler])


def live_or_local(cfg, router):
    """Prefer the running router, which has the systemd-provided credentials."""
    import urllib.request
    url = f"http://127.0.0.1:{cfg['server']['port']}/stats"
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=2) as resp:
            data = json.load(resp)
        if isinstance(data, dict) and data.get("free_only") is True and isinstance(data.get("models"), list):
            return data
    except (OSError, ValueError):
        pass
    data = router.stats()
    # The interactive shell normally has no provider keys. Report quota readiness only.
    for row in data["models"]:
        status = router.store.status(row["provider"], row["id"])
        if not row["configured"]:
            row["available"] = None if status["available"] else False
    return data


def _service_health(cfg, store):
    from .health import local_health
    report = local_health(cfg, store)
    return {
        "router": report["router"]["status"],
        "autoscaler": report["autoscaler"]["status"],
        "quota": report["quota"]["status"],
    }


def _node_caps():
    from .resources import detect
    facts = detect()
    cpu = facts.get("cpu") or {}
    mem = facts.get("memory") or {}
    gpu = facts.get("gpu") or {}
    caps = {
        "cpu_logical": cpu.get("logical"),
        "cpu_physical": cpu.get("physical"),
        "ram_mb": mem.get("effective_total_mb") or mem.get("total_mb"),
        "platform": facts.get("platform"),
        "arch": facts.get("arch"),
        "flavor": facts.get("flavor"),
    }
    if gpu.get("vendor"):
        caps["gpu"] = {"vendor": gpu.get("vendor"), "name": gpu.get("name"),
                       "count": gpu.get("count"), "vram_mb": gpu.get("vram_mb"),
                       "vram_source": gpu.get("vram_source")}
    return caps


def _node_join_token_arg(args, cfg=None):
    token = getattr(args, "token", None)
    if token:
        return token
    token = os.environ.get("MEGACOOK_NODE_JOIN_TOKEN")
    if token:
        return token
    if cfg:
        t = (cfg.get("nodes") or {}).get("join_token")
        if isinstance(t, str) and t:
            return t
    return None


def _node_http_status(exc):
    """Pull the HTTP status out of _node_http_json's RuntimeError, if present."""
    import re

    m = re.search(r"\bHTTP (\d{3}):", str(exc))
    return int(m.group(1)) if m else None


def _node_http_json(method, url, token, body=None, timeout=10):
    import urllib.error
    import urllib.request
    data = None if body is None else json.dumps(body).encode()
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            obj = json.loads(raw.decode() or "{}")
        except Exception:
            obj = {"error": raw.decode(errors="replace")}
        raise RuntimeError(f"HTTP {e.code}: {obj}") from None
    return json.loads(raw.decode() or "{}")


def _node_config(args):
    """Best-effort config load for the node command (join_token fallback only).

    The node command does not need a local config to work; a missing default
    config is ignored silently, a config named with --config that cannot be
    read is reported on stderr and the env/--token paths are used instead.
    """
    try:
        return load(args.config)
    except (ConfigError, OSError, ValueError) as e:
        if getattr(args, "config", None):
            print(f"megacook: cannot read config {args.config}: {e}", file=sys.stderr)
        return None


def _node_command(args):
    import socket
    import time as _time
    router_url = args.router_url.rstrip("/")
    token = _node_join_token_arg(args, _node_config(args))
    if args.node_command == "leave":
        node_token = getattr(args, "node_token", None) or os.environ.get("MEGACOOK_NODE_TOKEN")
        if not node_token:
            print("megacook: --node-token (or MEGACOOK_NODE_TOKEN) is required for leave", file=sys.stderr)
            return 2
        body = {"node_token": node_token}
        try:
            out = _node_http_json("DELETE", f"{router_url}/v1/nodes/{args.node_id}", token, body)
        except (RuntimeError, OSError, TimeoutError) as e:
            if _node_http_status(e) == 404:
                print(f"megacook: node {args.node_id} is not registered on {router_url} (404); "
                      "nothing to leave", file=sys.stderr)
                return 1
            raise
        print(json.dumps(out, indent=2))
        return 0
    # join
    name = getattr(args, "name", None) or socket.gethostname()
    caps = _node_caps()
    payload = {"name": name, "capabilities": caps}
    reg = _node_http_json("POST", f"{router_url}/v1/nodes/register", token, payload)
    node = reg.get("node") or {}
    node_id = node.get("node_id")
    node_token = node.get("token")
    print(json.dumps({"registered": True, "node_id": node_id, "name": name, "router": router_url,
                      "capabilities": caps, "node_token": node_token}, indent=2))
    if args.once:
        hb = _node_http_json("POST", f"{router_url}/v1/nodes/{node_id}/heartbeat", token,
                             {"node_token": node_token})
        print(json.dumps({"heartbeat": hb}, indent=2))
        return 0
    interval = max(1.0, float(getattr(args, "interval", 30.0) or 30.0))
    backoff = interval
    max_backoff = max(300.0, interval * 8)
    failures = 0
    max_failures = 40  # bounded failure budget, ~3.1 h at the 30s default (30+60+120+240+36*300 = 11250 s)
    print(f"megacook: node {node_id} heartbeating every {interval:.0f}s (Ctrl-C to stop)", file=sys.stderr)
    try:
        while True:
            _time.sleep(interval if failures == 0 else backoff)
            try:
                _node_http_json("POST", f"{router_url}/v1/nodes/{node_id}/heartbeat", token,
                                {"node_token": node_token})
                failures = 0
                backoff = interval
            except (RuntimeError, OSError, TimeoutError) as e:
                status = _node_http_status(e)
                if status == 403:
                    print(f"megacook: node {node_id} unauthorized (403): {e}", file=sys.stderr)
                    return 1
                if status == 404:
                    # Fail closed: a 404 after leave/eviction must not silently
                    # mint a new node identity (and hide its new node_token).
                    print(f"megacook: node {node_id} is not registered on {router_url} "
                          "(404); run `megacook node join` to register again", file=sys.stderr)
                    return 1
                failures += 1
                print(f"megacook: heartbeat failed ({failures}/{max_failures}): {e}; "
                      f"retrying in {backoff:.0f}s", file=sys.stderr)
                if failures >= max_failures:
                    print("megacook: heartbeat failure budget exhausted; exiting", file=sys.stderr)
                    return 1
                backoff = min(max_backoff, backoff * 2)
    except KeyboardInterrupt:
        return 0


def _opencode(cfg, args):
    """megacook opencode ... - Zen free models as `opencode run` CLI workers."""
    from .opencode_workers import WorkerPool, discover_models, resolve_models
    from .store import Store

    oc = cfg["opencode_workers"]
    if args.opencode_command == "models":
        models = resolve_models(oc["models"], discover_models(oc["bin"]))
        for name in models:
            print(name)
        return 0
    pool = WorkerPool(cfg, Store(cfg))
    if args.opencode_command == "run":
        if args.timeout:
            pool.job_timeout = float(args.timeout)
        job = {"id": "cli-" + uuid.uuid4().hex[:10], "prompt": args.prompt}
        for key in ("model", "workdir"):
            value = getattr(args, key, None)
            if value:
                job[key] = value
        record = pool.run_job(job)
        if args.json:
            print(json.dumps(record, indent=2))
        elif record.get("success"):
            print(Path(record["answer_file"]).read_text(encoding="utf-8"))
        else:
            print(f"megacook: opencode worker failed: {record.get('error')}", file=sys.stderr)
        return 0 if record.get("success") else 1
    if args.opencode_command == "submit":
        fields = {"prompt": args.prompt, "id": args.id, "model": args.model,
                  "workdir": args.workdir, "out": args.out}
        print(pool.enqueue({k: v for k, v in fields.items() if v})["id"])
        return 0
    if args.opencode_command == "pool":
        if args.queue:
            pool.queue_file = Path(args.queue).expanduser()
        if args.once:
            print(json.dumps(pool.run_once(max_jobs=args.max_jobs, desired=args.workers), indent=2))
            return 0
        pool.run_forever(max_jobs=args.max_jobs)
        return 0
    if args.opencode_command == "status":
        print(json.dumps(pool.summary(), indent=2))
        return 0
    if args.opencode_command == "requeue":
        job = pool.requeue_dead_letter(args.job_id)
        if job is None:
            print(f"megacook: no parked opencode job with id {args.job_id!r}", file=sys.stderr)
            return 1
        print(job["id"])
        return 0
    return 2


def _eval_command(cfg, args):
    """`megacook eval run`: pinned, capped, resumable quality measurement."""
    from .config import check_free
    from .quality import (QualityError, QualityStore, load_cases,
                          loopback_caller, run_eval)
    models = []
    for chunk in args.models:
        models.extend(m.strip() for m in chunk.split(",") if m.strip())
    configured = set()
    for name, provider in cfg["providers"].items():
        if not provider.get("enabled", True):
            continue
        for spec in provider.get("models") or []:
            if spec.get("enabled", True) and spec.get("paid") is not True:
                check_free(name, spec, extra=cfg["providers"])
                configured.add(f"{name}/{spec['id']}")
    unknown = [m for m in models if m not in configured]
    if unknown:
        print("megacook: not configured free model(s): " + ", ".join(unknown),
              file=sys.stderr)
        return 2
    if args.set_only and not args.eval_set:
        print("megacook: --set-only requires --set <file>", file=sys.stderr)
        return 2
    try:
        cases = load_cases(args.eval_set, include_builtin=not args.set_only)
        summary = run_eval(models, cases, max_calls=args.max_calls,
                           quality_store=QualityStore.for_config(cfg),
                           caller=loopback_caller(
                               cfg, timeout=cfg["server"]["timeout_seconds"]),
                           force=args.force)
    except (QualityError, ValueError) as e:
        print(f"megacook: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"eval: {summary['calls']} call(s), {summary['passed']} passed, "
              f"{summary['failed']} failed, "
              f"{summary['skipped_completed']} already done, "
              f"{summary['skipped_mismatch']} skipped (model mismatch), "
              f"{summary['errors']} error(s); stopped: {summary['stopped_reason']}, "
              f"{summary['remaining']} remaining")
        for row in summary["results"]:
            print(f"  {row['status']:16} {row['model']} {row['case_id']} "
                  f"({row['category']})")
    return 0 if summary["stopped_reason"] in ("complete", "max_calls") else 1


def _batch_command(args):
    """megacook batch ... - resumable record/document processing via the router.

    Needs no provider keys of its own: every call goes to the loopback router,
    which enforces the kill switch, £0 wall, privacy and approval checks.  The
    config is read best-effort for the router port and kill-switch path; a
    missing config falls back to the default port and the system kill switch.
    """
    from . import batch as batch_mod
    from .privacy import kill_switch_on

    cfg = _node_config(args) or {}
    port = ((cfg.get("server") or {}).get("port")) or 8787
    router_url = getattr(args, "router_url", None) or f"http://127.0.0.1:{port}"

    def client():
        return batch_mod.RouterBatchClient(router_url, model=getattr(args, "model", None) or "auto")

    def state_dir():
        if getattr(args, "state_dir", None):
            return Path(args.state_dir)
        if getattr(args, "out", None):
            return batch_mod.default_state_dir(args.out)
        raise batch_mod.BatchError("pass --out <output> or --state-dir <dir> to identify the batch")

    common = {}
    if getattr(args, "batch_command", None) in ("run", "resume", "document"):
        if args.concurrency < 1 or (args.max_calls is not None and args.max_calls < 1) \
                or not math.isfinite(args.max_wait_seconds) \
                or args.max_wait_seconds < 0:
            raise batch_mod.BatchError("--concurrency and --max-calls must be >= 1 and "
                                       "--max-wait-seconds must be >= 0")
        common = {"concurrency": args.concurrency, "max_calls": args.max_calls,
                  "max_wait_seconds": args.max_wait_seconds,
                  "new_batch": bool(getattr(args, "new_batch", False)),
                  "kill_switch_check": lambda: kill_switch_on(cfg)}
    cmd = args.batch_command
    if cmd == "run":
        if args.dry_run:
            print(json.dumps(batch_mod.dry_run_records(args.input, args.prompt_file,
                                                       max_calls=args.max_calls), indent=2))
            return 0
        summary = batch_mod.run_records(args.input, args.prompt_file, args.out, client(),
                                        state_dir=args.state_dir, **common)
    elif cmd == "document":
        out = args.out or f"{Path(args.source).stem or 'document'}.megacook-batch.json"
        if args.dry_run:
            print(json.dumps(batch_mod.dry_run_document(
                args.source, args.task, chunk_chars=args.chunk_chars,
                reduce_group=args.reduce_group, max_calls=args.max_calls), indent=2))
            return 0
        summary = batch_mod.run_document(args.source, args.task, out, client(),
                                         state_dir=args.state_dir,
                                         target_language=args.language,
                                         chunk_chars=args.chunk_chars,
                                         reduce_group=args.reduce_group, **common)
    elif cmd == "resume":
        summary = batch_mod.resume_batch(state_dir(), client(), **common)
    elif cmd == "status":
        print(json.dumps(batch_mod.batch_status(state_dir()), indent=2))
        return 0
    elif cmd == "cancel":
        print(json.dumps(batch_mod.cancel_batch(state_dir()), indent=2))
        return 0
    else:
        return 2
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("status") == "complete" else 1


def _local_command(args):
    """`megacook local discover`: probe loopback only, print, never write."""
    from .local_models import STANDARD_ENDPOINTS, discover, proposed_snippet

    cfg = None
    try:
        cfg = load(args.config)
    except (ConfigError, OSError, ValueError) as e:
        if getattr(args, "config", None):
            print(f"megacook: cannot read config {args.config}: {e}", file=sys.stderr)
            return 2
        # No readable default config: a keyless machine can still discover
        # a running local server on the standard loopback ports.
    section = (cfg or {}).get("local_models") or {}
    configured = [ep["url"] for ep in section.get("endpoints") or []
                  if isinstance(ep, dict) and ep.get("url")]
    endpoints = list(dict.fromkeys(configured + list(STANDARD_ENDPOINTS)))
    timeout = args.timeout if args.timeout is not None else section.get(
        "probe_timeout_seconds", 1)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) \
            or not 0 < timeout <= 30:
        print("megacook: --timeout must be between 0 and 30 seconds", file=sys.stderr)
        return 2
    try:
        results = discover(endpoints, timeout=float(timeout))
    except ValueError as e:
        print(f"megacook: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"endpoints": results,
                          "proposed_config": proposed_snippet(results)}, indent=2))
        return 0
    if not results:
        print("no local model server answered on the configured/standard "
              "loopback ports (llama.cpp :8080, Ollama :11434)")
        return 0
    for r in results:
        print(f"{r['url']}: " + (", ".join(r["models"]) or "no usable models"))
        for mid in r["rejected_cloud_models"]:
            print(f"  refused cloud-backed model: {mid}")
    if any(r["models"] for r in results):
        print()
        print("Proposed config (paste into the read-only config yourself; "
              "discover never rewrites it):")
        print(proposed_snippet(results), end="")
    return 0


def _subparsers_action(parser):
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action
    return None


def command_inventory(parser=None):
    """Every command in the argparse tree: path, help, arguments.

    Passthrough wrappers (``remote-queue``, ``selfbuild``, ``consult``)
    delegate to their own parsers via ``argparse.REMAINDER``; they are
    leaves here, flagged ``passthrough``, since their subcommands are not
    part of this tree.
    """
    rows = []

    def walk(node, path, help_text):
        sub = _subparsers_action(node)
        arguments = []
        passthrough = False
        for action in node._actions:
            if isinstance(action, argparse._SubParsersAction):
                continue
            if action.nargs == argparse.REMAINDER:
                passthrough = True
                continue
            if action.option_strings:
                if set(action.option_strings) <= {"-h", "--help"}:
                    continue
                name = action.option_strings[-1]
                required = bool(action.required)
            else:
                name = action.dest
                required = action.nargs not in ("?", "*")
            arguments.append({
                "name": name, "required": required,
                "help": action.help if isinstance(action.help, str) else None})
        if path:
            rows.append({"path": list(path), "help": help_text,
                         "leaf": sub is None or passthrough,
                         "passthrough": passthrough, "arguments": arguments})
        if sub is not None and not passthrough:
            helps = {c.dest: c.help for c in sub._choices_actions}
            for name, child in sub.choices.items():
                walk(child, path + (name,), helps.get(name))

    walk(parser if parser is not None else build_parser(), (), None)
    return rows


# A reference doc is prose; anything bigger is not one.  Bound the read so a
# stray --path at a huge file cannot balloon memory.
_MAX_CLI_REFERENCE_BYTES = 2_000_000


def check_cli_reference(path):
    """Compare docs/cli-reference.md against the live command tree.

    A leaf command counts as documented when a heading, backtick span or
    fenced code line names it (``megacook batch run ...``); extra tokens
    after a leaf are its arguments.  A plain word where a subcommand is
    expected -- or as the first word after ``megacook`` -- that matches no
    command is reported as unknown (documented but removed/renamed).
    Raises OSError/ValueError for an unreadable reference file.
    """
    import re

    reference = Path(path)
    # Bounded fd read, not stat-then-read: a FIFO/device/racing file must
    # neither hang the check nor balloon memory past the cap.  Symlinks are
    # followed (the operator named the path), non-regular files are not.
    fd = os.open(reference, os.O_RDONLY | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{reference} is not a regular file; "
                             "not a CLI reference")
        if info.st_size > _MAX_CLI_REFERENCE_BYTES:
            raise ValueError(f"{reference} is larger than "
                             f"{_MAX_CLI_REFERENCE_BYTES} bytes; "
                             "not a CLI reference")
        chunks, remaining = [], _MAX_CLI_REFERENCE_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    finally:
        os.close(fd)
    if len(raw) > _MAX_CLI_REFERENCE_BYTES:
        raise ValueError(f"{reference} is larger than "
                         f"{_MAX_CLI_REFERENCE_BYTES} bytes; not a CLI reference")
    text = raw.decode("utf-8")

    inventory = command_inventory()
    leaves = {" ".join(row["path"]) for row in inventory if row["leaf"]}
    tree = {}
    for row in inventory:
        node = tree
        for part in row["path"]:
            node = node.setdefault(part, {})

    snippets = []  # (text, is_heading)
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith(("```", "~~~")):
            in_fence = not in_fence
        elif in_fence:
            snippets.append((line, False))
        elif line.startswith("#"):
            snippets.append((line.lstrip("# "), True))
        else:
            snippets.extend((span, False)
                            for span in re.findall(r"`([^`]+)`", line))

    documented, unknown = set(), set()
    for snippet, is_heading in snippets:
        for match in re.finditer(r"(?<![\w/-])megacook(?=\s|$)", snippet):
            tokens = snippet[match.end():].split()
            # The global --config may precede the command; its value is a
            # path, never a command name.
            while tokens and (tokens[0] == "--config"
                              or tokens[0].startswith("--config=")):
                tokens = tokens[2:] if tokens[0] == "--config" else tokens[1:]
            node, found, rest = tree, [], []
            for index, token in enumerate(tokens):
                word = token.strip(".,;:()[]")
                if word in node:
                    found.append(word)
                    node = node[word]
                    continue
                # Stopped before a leaf: a plain word here was meant as a
                # (sub)command.  Flags/placeholders/paths are arguments.
                if (not found or node) and re.fullmatch(r"[a-z][a-z0-9-]*", word):
                    unknown.add(" ".join(found + [word]))
                rest = tokens[index:]
                break
            if " ".join(found) in leaves:
                documented.add(" ".join(found))
                if is_heading and len(found) > 1:
                    # "## megacook opencode submit, status and requeue"
                    # documents the named siblings too.
                    parent = tree
                    for part in found[:-1]:
                        parent = parent[part]
                    for token in rest:
                        word = token.strip(".,;:()[]")
                        sibling = " ".join(found[:-1] + [word])
                        if word in parent and sibling in leaves:
                            documented.add(sibling)

    missing = sorted(leaves - documented)
    unknown = sorted(unknown)
    return {"ok": not missing and not unknown, "path": str(reference),
            "missing": missing, "unknown": unknown,
            "documented": sorted(documented)}


def _cli_reference_command(args):
    """`megacook cli-reference list|check`: offline, needs no config."""
    if args.cli_reference_command == "list":
        inventory = command_inventory()
        if args.json:
            print(json.dumps({"commands": inventory}, indent=2))
        else:
            for row in inventory:
                print(f"megacook {' '.join(row['path'])}"
                      + (f" - {row['help']}" if row["help"] else ""))
        return 0
    path = args.path or str(Path(__file__).resolve().parent.parent
                             / "docs" / "cli-reference.md")
    try:
        report = check_cli_reference(path)
    except (OSError, ValueError) as e:
        print(f"megacook: cannot read CLI reference {path}: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    elif report["ok"]:
        print(f"cli-reference: no drift; {len(report['documented'])} commands "
              f"documented in {report['path']}")
    else:
        for name in report["missing"]:
            print(f"cli-reference: undocumented command: megacook {name}")
        for name in report["unknown"]:
            print(f"cli-reference: documented but not a command: megacook {name}")
    return 0 if report["ok"] else 1


def build_parser():
    """The full `megacook` argparse tree, built without running anything.

    Split out of ``main`` so the command inventory / docs drift check above
    walk the exact parser users get, never a hand-kept list that can drift.
    """
    parser = argparse.ArgumentParser(prog="megacook", description="Free-only LLM router and worker autoscaler",
                                     allow_abbrev=False)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--config", help="configuration file (default: XDG discovery, then packaged config)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("router", help="run the local OpenAI-compatible router")
    auto = sub.add_parser("autoscaler", help="run the worker autoscaler")
    auto.add_argument("--once", action="store_true", help="run one cycle")
    rank = sub.add_parser("rank", help="show measured model rankings")
    rank.add_argument("--json", action="store_true")
    rank.add_argument("--task", help="explain the quality-aware order for a task class "
                                     "(e.g. code, extraction, reasoning, tool_calling, summarising)")
    ev = sub.add_parser("eval", help="measure free-model quality per task class")
    evsub = ev.add_subparsers(dest="eval_command", required=True)
    ev_run = evsub.add_parser("run", help="run the deterministic eval set through the loopback router")
    ev_run.add_argument("--models", action="append", required=True,
                        help="provider/model-id to pin each call to (repeatable, comma-separated)")
    ev_run.add_argument("--set", dest="eval_set",
                        help="user JSONL file extending the built-in set")
    ev_run.add_argument("--set-only", action="store_true",
                        help="run only the --set file, without the built-in cases")
    ev_run.add_argument("--max-calls", type=int, required=True,
                        help="hard cap on router calls for this run (required)")
    ev_run.add_argument("--force", action="store_true",
                        help="re-run cases already completed for this set")
    ev_run.add_argument("--json", action="store_true")
    sub.add_parser("stats", help="show ranking, quotas and last autoscaler decision")
    use = sub.add_parser("usage", help="show token usage per model")
    use.add_argument("--json", action="store_true")
    cache_cmd = sub.add_parser("cache", help="inspect or clear the persistent response cache")
    cache_sub = cache_cmd.add_subparsers(dest="cache_command", required=True)
    cache_stats = cache_sub.add_parser("stats", help="show persistent cache entries/bytes/limits")
    cache_stats.add_argument("--json", action="store_true")
    cache_sub.add_parser("clear", help="delete all persistent cache entries")
    sub.add_parser("check-config", help="validate configuration without calling providers")
    doc = sub.add_parser("doctor",
                         help="diagnose env, keys (present/absent), providers and GPU")
    doc.add_argument("--json", action="store_true", help="print the report as redacted JSON")
    sub.add_parser("freekeys", help="list the free providers, the env var name for each and where to get a free key")
    local = sub.add_parser("local", help="built-in local model lane (llama.cpp / Ollama)")
    lsub = local.add_subparsers(dest="local_command", required=True)
    ldiscover = lsub.add_parser(
        "discover",
        help="probe configured/standard loopback ports for local models and print a proposed config snippet (never rewrites config, never downloads models)")
    ldiscover.add_argument("--json", action="store_true", help="print results as JSON")
    ldiscover.add_argument("--timeout", type=float, help="per-endpoint probe timeout seconds")
    sub.add_parser("health", help="check local router, autoscaler and quota health")
    hb = sub.add_parser("heartbeat", help="publish and check the peer heartbeat")
    hb.add_argument("--once", action="store_true", help="run one cycle")
    sub.add_parser("backup", help="write a rotated backup of the quota database and config")
    restore = sub.add_parser("restore", help="restore the quota database and config from a backup")
    restore.add_argument("--from", dest="restore_from", help="backup snapshot directory")
    restore.add_argument("--latest", action="store_true", help="restore the newest snapshot")
    restore.add_argument("--i-am-owner", action="store_true",
                         help="required: confirm the owner is restoring interactively")
    sub.add_parser("verify", help="restore the latest backup to a temp directory and check it")
    node = sub.add_parser("node", help="register this machine as a worker node with a router")
    nsub = node.add_subparsers(dest="node_command", required=True)
    nj = nsub.add_parser("join", help="register with a router and heartbeat (one command)")
    nj.add_argument("router_url", help="router base URL, e.g. http://127.0.0.1:8787")
    nj.add_argument("--name", help="node name (default: hostname)")
    nj.add_argument("--token", help="join token (or MEGACOOK_NODE_JOIN_TOKEN / nodes.join_token)")
    nj.add_argument("--interval", type=_seconds(allow_zero=True), default=30.0, help="heartbeat interval seconds")
    nj.add_argument("--once", action="store_true", help="register and send one heartbeat, then exit")
    nl = nsub.add_parser("leave", help="remove a node registration from the router")
    nl.add_argument("router_url")
    nl.add_argument("node_id")
    nl.add_argument("--token", help="join token (or MEGACOOK_NODE_JOIN_TOKEN / nodes.join_token)")
    nl.add_argument("--node-token", help="node token returned by join")
    crash = sub.add_parser("record-crash", help="append the last unit crash reason to the persistent log")
    crash.add_argument("--unit", required=True)
    alert = sub.add_parser("alert", help="raise or clear a deduplicated local alert")
    alert.add_argument("--unit", required=True)
    alert.add_argument("--reason", default="failed")
    alert.add_argument("--clear", action="store_true")
    enable = sub.add_parser("enable-provider", help="clear a hard-disable after the owner has checked the account")
    enable.add_argument("provider")
    sg = sub.add_parser("secgate", help="run the gpt-oss security gate over a checkpoint artifact")
    sg.add_argument("--kind", default="checkpoint",
                    help="merge | code | config | secrets | install | command | checkpoint")
    sg.add_argument("--text", help="artifact text")
    sg.add_argument("--file", action="append", default=[], help="artifact file (repeatable)")
    oc = sub.add_parser("opencode", help="run opencode CLI workers on Zen free models")
    osub = oc.add_subparsers(dest="opencode_command", required=True)
    osub.add_parser("models", help="list the live opencode/* Zen free models the adapter can use")
    oc_run = osub.add_parser("run", help="run one prompt as an opencode worker")
    oc_run.add_argument("prompt")
    oc_run.add_argument("--model", help="opencode/<id> (default: next Zen free model in rotation)")
    oc_run.add_argument("--workdir", help="working directory for the worker")
    oc_run.add_argument("--timeout", type=_seconds(allow_zero=True), help="seconds before the worker is killed")
    oc_run.add_argument("--json", action="store_true", help="print the JSON result record")
    oc_pool = osub.add_parser("pool", help="drain the opencode job queue with concurrent workers")
    oc_pool.add_argument("--once", action="store_true", help="drain the queue once and exit")
    oc_pool.add_argument("--workers", type=int, help="concurrency for this run")
    oc_pool.add_argument("--queue", help="queue JSONL file override")
    oc_pool.add_argument("--max-jobs", type=int, help="stop after this many jobs")
    oc_submit = osub.add_parser("submit", help="append a job to the opencode queue")
    oc_submit.add_argument("prompt")
    oc_submit.add_argument("--id")
    oc_submit.add_argument("--model")
    oc_submit.add_argument("--workdir")
    oc_submit.add_argument("--out")
    osub.add_parser("status", help="show the opencode worker pool state")
    oc_requeue = osub.add_parser("requeue", help="move a parked job back onto the queue")
    oc_requeue.add_argument("job_id", help="job id shown in the dead-letter list")
    # add_help=False + hidden -h/--help: the flag lands here instead of
    # argparse printing this wrapper's "(try: ... --help)" stub, then gets
    # forwarded to the real subcommand parser.
    rq = sub.add_parser("remote-queue",
                        help="shared lease-based queue for workers on several rigs (serve | submit | status | job | work)",
                        add_help=False)
    rq.add_argument("remote_queue_args", nargs=argparse.REMAINDER,
                    help="arguments for `megacook remote-queue` (try: megacook remote-queue --help)")
    rq.add_argument("-h", "--help", dest="remote_queue_help", action="store_true",
                    help=argparse.SUPPRESS)
    sb = sub.add_parser("selfbuild",
                        help="self-build service: build megacook from a plain request (run | serve | submit | status)",
                        add_help=False)
    sb.add_argument("selfbuild_args", nargs=argparse.REMAINDER,
                    help="arguments for `megacook selfbuild` (try: megacook selfbuild --help)")
    sb.add_argument("-h", "--help", dest="selfbuild_help", action="store_true",
                    help=argparse.SUPPRESS)
    cs = sub.add_parser("consult",
                        help="jarvis-consult: ask 2-3 browser chatbot seats on a question with "
                             "full context (seats | run | hook | log | hitrate | limits | check)",
                        add_help=False)
    cs.add_argument("consult_args", nargs=argparse.REMAINDER,
                    help="arguments for `jarvis-consult` (try: megacook consult --help)")
    cs.add_argument("-h", "--help", dest="consult_help", action="store_true",
                    help=argparse.SUPPRESS)
    vibe = sub.add_parser("vibe", help="vibe-coding plan stage: intake, spec.md, task DAG")
    vsub = vibe.add_subparsers(dest="vibe_command", required=True)
    vplan = vsub.add_parser("plan", help="turn a plain request into intake, spec.md and a task DAG")
    vplan.add_argument("request", help="the plain-language request")
    vplan.add_argument("--out", help="run directory (default: state dir /vibe/<run-id>)")
    vplan.add_argument("--run-id", help="run id (default: derived from time and request)")
    vcheck = vsub.add_parser("check", help="verify spec.md acceptance checks map to tests and "
                                            "the DAG waves have no file conflicts")
    vcheck.add_argument("dir", help="vibe run directory to check")
    vbuild = vsub.add_parser("build", help="execute a vibe plan: parallel sandboxed task "
                                            "waves into a dedicated local branch, with resume")
    vbuild.add_argument("dir", help="vibe plan directory (spec.md + dag.json)")
    vbuild.add_argument("--repo", required=True,
                        help="clean git repository to build in (never modified in place)")
    vbuild.add_argument("--branch", help="dedicated local integration branch "
                                         "(default: vibe-build/<plan>-<hash>)")
    vbuild.add_argument("--max-parallel", type=int, default=4,
                        help="maximum tasks running at once within a wave (default 4)")
    vbuild.add_argument("--retries", type=int, default=1,
                        help="bounded retries per task after a failed test or merge "
                             "conflict (default 1)")
    vbuild.add_argument("--worker-cmd", default=None,
                        help="run this command with the task prompt as last argument "
                             "instead of the free opencode worker (still sandboxed)")
    vbuild.add_argument("--model", action="append", default=None,
                        help="opencode/<free-model> to use, repeatable")
    vbuild.add_argument("--timeout", type=_seconds(allow_zero=False), default=900.0,
                        help="per worker run timeout in seconds")
    vbuild.add_argument("--test-timeout", type=_seconds(allow_zero=False), default=900.0,
                        help="per declared-test timeout in seconds")
    vbuild.add_argument("--work-root", default=None,
                        help="where task/integration worktrees live "
                             "(default: <plan-dir>/.vibe-build)")
    vbuild.add_argument("--kill-switch-path", default=None,
                        help="kill-switch file to honour in addition to the system "
                             "and user-layout switches")
    vbuild.add_argument("--json", action="store_true", help="print the build report as JSON")
    vstatus = vsub.add_parser("status", help="show vibe build state for a plan directory")
    vstatus.add_argument("dir", help="vibe plan directory")
    vstatus.add_argument("--json", action="store_true", help="print status as JSON")

    batch = sub.add_parser("batch", help="resumable batch/document processing via the loopback router")
    bsub = batch.add_subparsers(dest="batch_command", required=True)

    def _batch_common(parser_, *, out_required=False, max_calls_default=1000):
        parser_.add_argument("--out", required=out_required, help="output file")
        parser_.add_argument("--state-dir", help="checkpoint directory (default: <out>.megacook-batch)")
        parser_.add_argument("--router-url", help="loopback router URL (default: config port on 127.0.0.1)")
        parser_.add_argument("--model", default="auto", help="model to request (default: auto, free models only)")
        parser_.add_argument("--concurrency", type=int, default=4, help="bounded parallel calls (default: 4)")
        parser_.add_argument("--max-calls", type=int, default=max_calls_default,
                             help="maximum model calls for this batch, including retries (default: 1000)")
        parser_.add_argument("--max-wait-seconds", type=_seconds(allow_zero=True), default=3600.0,
                             help="overall limit for waiting out quota Retry-After (default: 3600)")
        parser_.add_argument("--new-batch", action="store_true",
                             help="discard any checkpoint and start a new batch (required after inputs change)")

    brun = bsub.add_parser("run", help="process a JSONL file, one model call per record")
    brun.add_argument("input", help="input .jsonl; each record needs a stable id")
    brun.add_argument("--prompt-file", required=True,
                      help="template file with {field} placeholders (no code evaluation)")
    brun.add_argument("--dry-run", action="store_true",
                      help="report record count and estimated calls without contacting a model")
    _batch_common(brun, out_required=True)
    bdoc = bsub.add_parser("document", help="summarise/extract/translate text or Markdown, chunked map/reduce")
    bdoc.add_argument("source", help="plain-text/Markdown file or directory")
    bdoc.add_argument("--task", required=True, choices=["summarise", "extract", "translate"])
    bdoc.add_argument("--language", help="target language for --task translate (default: English)")
    bdoc.add_argument("--chunk-chars", type=int, default=6000, help="maximum chunk size (default: 6000)")
    bdoc.add_argument("--reduce-group", type=int, default=4, help="chunks combined per reduce call (default: 4)")
    bdoc.add_argument("--dry-run", action="store_true",
                      help="report chunk count and estimated calls without contacting a model")
    _batch_common(bdoc)
    bresume = bsub.add_parser("resume", help="resume a paused/crashed batch, skipping completed records")
    _batch_common(bresume, max_calls_default=None)
    for name, help_text in (("status", "show batch progress from its checkpoint"),
                            ("cancel", "ask a running batch to stop after in-flight calls")):
        bcmd = bsub.add_parser(name, help=help_text)
        bcmd.add_argument("--out", help="output file identifying the batch")
        bcmd.add_argument("--state-dir", help="checkpoint directory")
    ref = sub.add_parser("cli-reference",
                         help="list CLI commands or check docs/cli-reference.md for drift")
    rsub = ref.add_subparsers(dest="cli_reference_command", required=True)
    rlist = rsub.add_parser("list", help="list every CLI command and its arguments")
    rlist.add_argument("--json", action="store_true",
                       help="print the inventory as JSON")
    rcheck = rsub.add_parser(
        "check",
        help="fail if the CLI reference misses a command or names a removed one")
    rcheck.add_argument("--path",
                        help="reference file to check (default: docs/cli-reference.md "
                             "in the source tree)")
    rcheck.add_argument("--json", action="store_true",
                        help="print the drift report as JSON")
    ask = sub.add_parser(
        "ask", help="ask one question through the loopback router and print the answer",
        description="Ask one question through the loopback router (kill switch, "
                    "£0/free-model wall, privacy and approval checks apply) and "
                    "print the answer. With no prompt words, or a lone '-', the "
                    "prompt is read from stdin. Exit codes: 0 answer printed, "
                    "1 router refused/unreachable (including the kill switch), "
                    "2 usage error.")
    ask.add_argument("prompt", nargs="*",
                     help="the question (words are joined); omit or use '-' to read stdin")
    ask.add_argument("--model", default="auto",
                     help="model to request (default: auto, free models only)")
    ask.add_argument("--json", action="store_true",
                     help="print {answer, model, finish_reason, usage} as JSON")
    ask.add_argument("--router-url",
                     help="loopback router URL (default: config port on 127.0.0.1)")
    ask.add_argument("--timeout", type=_seconds(allow_zero=False),
                     help="seconds to wait for the router (default: config timeout)")
    return parser


def main(argv=None):
    parser = build_parser()
    # Accept --config before or after the subcommand.
    args_in = list(sys.argv[1:] if argv is None else argv)
    for i, value in enumerate(list(args_in)):
        if value == "--config" and i + 1 < len(args_in):
            pair = args_in[i:i + 2]
            del args_in[i:i + 2]
            args_in[0:0] = pair
            break
        if value.startswith("--config="):
            del args_in[i]
            args_in.insert(0, value)
            break
    args = parser.parse_args(args_in)
    _configure_logging()
    try:
        if args.command == "secgate":
            # Advisory gate: needs no router config, only the free gpt-oss route.
            from pathlib import Path
            from .secgate import run_cli
            chunks = []
            if args.text:
                chunks.append(args.text)
            for path in args.file:
                try:
                    chunks.append(f"### FILE {path}\n" + Path(path).read_text(encoding="utf-8", errors="replace"))
                except OSError as e:
                    print(f"megacook: cannot read {path}: {e}", file=sys.stderr)
                    return 30
            if not chunks:
                chunks.append(sys.stdin.read())
            return run_cli(args.kind, "\n".join(chunks))
        if args.command == "selfbuild":
            # Self-build service: needs no router config, only git/gh/opencode.
            from .selfbuild.cli import main as selfbuild_main
            if getattr(args, "selfbuild_help", False):
                args.selfbuild_args = ["--help"]
            if not args.selfbuild_args:
                try:
                    selfbuild_main(["--help"])
                except SystemExit:
                    pass
                return 2
            try:
                return selfbuild_main(args.selfbuild_args)
            except SystemExit as e:  # argparse --help / usage errors
                return e.code if isinstance(e.code, int) else 2
        if args.command == "consult":
            # Jarvis consult: needs no router config, only localhost CDP + logged-in surfaces.
            from .consult.cli import main as consult_main
            if getattr(args, "consult_help", False):
                args.consult_args = ["--help"]
            if not args.consult_args:
                try:
                    consult_main(["--help"])
                except SystemExit:
                    pass
                return 2
            try:
                return consult_main(args.consult_args)
            except SystemExit as e:  # argparse --help / usage errors
                return e.code if isinstance(e.code, int) else 2
        if args.command == "ask":
            # Like batch: no provider keys of its own, loopback router only.
            # Config is best-effort (router port, kill-switch path, timeout).
            from .ask import run_ask
            return run_ask(args.prompt, model=args.model, as_json=args.json,
                           router_url=args.router_url, timeout=args.timeout,
                           cfg=_node_config(args) or {})
        if args.command == "batch":
            from .batch import BatchError
            try:
                return _batch_command(args)
            except BatchError as e:
                print(f"megacook: {e}", file=sys.stderr)
                return 2
        if args.command == "vibe":
            # `vibe check` is pure file inspection; `vibe plan` loads config itself.
            from .vibe.cli import vibe_command
            return vibe_command(args)
        if args.command == "remote-queue":
            # Shared multi-rig queue: needs no router config, only a URL/token.
            from .remote_queue import main as remote_queue_main
            if getattr(args, "remote_queue_help", False):
                args.remote_queue_args = ["--help"]
            if not args.remote_queue_args:
                try:
                    remote_queue_main(["--help"])
                except SystemExit:
                    pass
                return 2
            try:
                return remote_queue_main(args.remote_queue_args)
            except SystemExit as e:  # argparse --help / usage errors
                return e.code if isinstance(e.code, int) else 2
        if args.command == "doctor":
            # Read-only diagnosis: reports a broken config instead of failing on it.
            from .doctor import run_cli
            return run_cli(args.config, as_json=args.json)
        if args.command == "freekeys":
            # Offline guide: needs no config, no network, never reads a key value.
            from .freekeys import render_guide
            print(render_guide())
            return 0
        if args.command == "local":
            return _local_command(args)
        if args.command == "cli-reference":
            return _cli_reference_command(args)
        if args.command == "node":
            # Node join/leave talks to a router over HTTP; no local config required.
            return _node_command(args)
        cfg = load(args.config)
        if args.command == "eval":
            return _eval_command(cfg, args)
        if args.command == "cache":
            from .cache import ResponseCache
            from .router import Router as _Router
            cache_cfg = cfg.get("cache") or {}
            directory = _Router._cache_directory({**cfg, "cache": {**cache_cfg, "persistent": True}})
            cache = ResponseCache(ttl_seconds=cache_cfg.get("ttl_seconds", 300),
                                  max_entries=cache_cfg.get("max_entries", 256),
                                  max_bytes=cache_cfg.get("max_bytes", 8 * 1024 * 1024),
                                  directory=directory)
            if args.cache_command == "clear":
                print(json.dumps({"cleared": cache.clear(), "directory": str(directory)}))
            elif getattr(args, "json", False):
                print(json.dumps(cache.snapshot(), indent=2))
            else:
                snap = cache.snapshot()
                print(f"entries={snap['entries']} bytes={snap['bytes']} "
                      f"ttl_seconds={snap['ttl_seconds']} max_entries={snap['max_entries']} "
                      f"max_bytes={snap['max_bytes']} directory={snap['directory']}")
            return 0
        if args.command == "check-config":
            if cfg.get("heartbeat", {}).get("takeover_command"):
                from .heartbeat import SPLIT_BRAIN_WARNING
                print(SPLIT_BRAIN_WARNING)
            print("configuration OK")
            return 0
        if args.command == "opencode":
            from .opencode_workers import DeadLetterError
            try:
                return _opencode(cfg, args)
            except DeadLetterError as e:
                print(f"megacook: {e}", file=sys.stderr)
                return 2
        if args.command == "record-crash":
            from .crashlog import record_crash
            path = record_crash(cfg, args.unit)
            print(path)
            return 0
        if args.command == "alert":
            from .alert import clear_alert, raise_alert
            key = f"unit-failed:{args.unit}"
            if args.clear:
                clear_alert(cfg, key)
                return 0
            raise_alert(cfg, key, f"{args.unit} entered the failed state ({args.reason})")
            return 0
        if args.command == "backup":
            from .backup import backup
            snap = backup(cfg, config_path(args.config))
            print(snap)
            return 0
        if args.command == "restore":
            from .backup import BackupError, assert_owner_restore, list_backups, restore
            assert_owner_restore(cfg, args.i_am_owner, require_tty=True)
            snap = args.restore_from
            if args.latest or not snap:
                snaps = list_backups(cfg)
                if not snaps:
                    raise BackupError("no backups available to restore")
                snap = snaps[-1]
            restore(cfg, snap, config_path(args.config))
            print(f"restored {snap}")
            return 0
        if args.command == "verify":
            from .backup import verify
            report = verify(cfg)
            print(json.dumps(report, indent=2))
            return 0 if report.get("ok") else 1
        from .router import Router
        from .store import Store
        store = Store(cfg)
        router = Router(cfg, store)
        router.config_path = str(config_path(args.config))
        if args.command == "router":
            from .health import check_router
            from .server import serve
            from .watchdog import start_watchdog
            start_watchdog(lambda: check_router(cfg)["ok"],
                           interval=cfg["health"]["watchdog_interval_seconds"])
            serve(router)
        elif args.command == "autoscaler":
            from .autoscaler import Autoscaler, AdapterNotConfigured
            from .health import check_autoscaler
            from .watchdog import start_watchdog
            lock = open_private_lock(state_dir(cfg) / "autoscaler.lock")
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("another megacook autoscaler is running", file=sys.stderr)
                return 2
            scaler = Autoscaler(cfg, store, ramp_on_start=not args.once)
            if args.once:
                try:
                    print(json.dumps(scaler.tick(), indent=2))
                except AdapterNotConfigured as e:
                    print(str(e), file=sys.stderr)
                    return 2
            else:
                start_watchdog(lambda: check_autoscaler(cfg, store)["ok"],
                               interval=cfg["health"]["watchdog_interval_seconds"])
                scaler.run()
        elif args.command == "heartbeat":
            from .heartbeat import Heartbeat, HeartbeatError
            from .watchdog import start_watchdog
            try:
                node = Heartbeat(cfg, health=lambda: _service_health(cfg, store))
            except HeartbeatError as e:
                print(f"megacook: {e}", file=sys.stderr)
                return 2
            if args.once:
                print(json.dumps(node.tick(), indent=2))
            else:
                stale = max(30.0, cfg["heartbeat"]["interval_seconds"] * 3)
                start_watchdog(
                    lambda: node.last_tick is not None and (node.clock() - node.last_tick) <= stale,
                    interval=cfg["health"]["watchdog_interval_seconds"])
                node.run()
        elif args.command == "health":
            from .health import local_health
            report = local_health(cfg, store)
            print(json.dumps(report, indent=2))
            return 0 if report["ok"] else 1
        elif args.command == "enable-provider":
            if args.provider not in cfg["providers"]:
                raise ConfigError(f"unknown provider {args.provider}")
            store.set_state(f"hard_disabled:{args.provider}", "")
            print(f"{args.provider} hard-disable cleared")
        elif args.command == "stats":
            print(json.dumps(live_or_local(cfg, router), indent=2))
        elif args.command == "rank" and args.task:
            from .quality import normalize_category
            task = normalize_category(args.task)
            if not task:
                print(f"megacook: invalid task class {args.task!r}", file=sys.stderr)
                return 2
            rows = router.explain_rank(task)
            if args.json:
                print(json.dumps(rows, indent=2))
            else:
                print(f"quality-aware order for task class: {task} "
                      f"(quality_aware={'on' if cfg['ranking'].get('quality_aware') else 'off'})")
                print(f"{'MODEL':55} {'COMBINED':>8} {'QUALITY':>7} {'N':>4} "
                      f"{'BASE':>6} {'HEALTH':>6} {'P50(s)':>7}  NOTES")
                for r in rows:
                    notes = []
                    if not r["sufficient"]:
                        notes.append("too few samples: existing order kept")
                    if r["catastrophic"]:
                        notes.append(f"catastrophic x{r['catastrophic']}")
                    if r["demoted"]:
                        notes.append("provider demoted")
                    if not r["available"]:
                        notes.append("unavailable")
                    p50 = "-" if r["p50_latency_seconds"] is None else f"{r['p50_latency_seconds']:.3f}"
                    print(f"{r['model']:55} {r['combined']:8.3f} {r['quality']:7.3f} "
                          f"{r['samples']:4d} {r['base_score']:6.3f} "
                          f"{r['health_score']:6.3f} {p50:>7}  {', '.join(notes)}")
        elif args.command == "rank":
            rows = live_or_local(cfg, router)["models"]
            if args.json:
                print(json.dumps(rows, indent=2))
            else:
                def fmt(v):
                    return "-" if v is None else f"{v:.3f}"
                print(f"{'MODEL':55} {'SCORE':>6} {'SUCCESS':>7} {'P50(s)':>7} {'P95(s)':>7} {'N':>4}  AVAILABLE  LAST ERROR")
                for r in rows:
                    err = r["last_error"]["error"] if r["last_error"] else "-"
                    print(f"{r['model']:55} {fmt(r['score']):>6} {fmt(r['success_rate']):>7} "
                          f"{fmt(r['p50_latency_seconds']):>7} {fmt(r['p95_latency_seconds']):>7} "
                          f"{r['requests']:4d}  {('?' if r['available'] is None else str(r['available'])):9s}  {err}")
        elif args.command == "usage":
            live = live_or_local(cfg, router)
            data = live.get("usage") or {}
            tasks = live.get("tasks") or {}
            providers = live.get("provider_usage") or {}
            health = live.get("provider_health") or {}
            # .get: an older running router without the priority block
            # must not crash the CLI.
            priority = live.get("priority") or {}
            if args.json:
                print(json.dumps({"usage": data, "tasks": tasks, "providers": providers,
                                  "provider_health": health,
                                  "priority": priority}, indent=2))
            else:
                empty = {**{k: 0 for k in ("requests", "successful", "total_tokens", "prompt_tokens",
                                           "completion_tokens", "reasoning_tokens", "cached_tokens")},
                         "tokens_per_success": None}

                def line(name, row):
                    r = {**empty, **(row or {})}
                    tps = "-" if r["tokens_per_success"] is None else f"{float(r['tokens_per_success']):.1f}"
                    print(f"{name:55} {r['requests']:7d} {r['successful']:7d} {r['total_tokens']:11d} "
                          f"{tps:>8} {r['prompt_tokens']:10d} {r['completion_tokens']:8d} "
                          f"{r['reasoning_tokens']:8d} {r['cached_tokens']:8d}")

                print(f"{'MODEL':55} {'REQUESTS':>7} {'OK':>7} {'TOKENS':>11} {'TOK/OK':>8} "
                      f"{'PROMPT':>10} {'COMPLETION':>8} {'REASON':>8} {'CACHED':>8}")
                line("TOTAL", data)
                for name, row in sorted((data.get("by_model") or {}).items()):
                    line(name, row)
                if tasks:
                    print()
                    print(f"{'TASKS':55} {'TASKS':>7} {'OK':>7} {'REQS':>7} {'REQ/OK':>8} "
                          f"{'RETRY/OK':>8} {'TOKENS':>11}")

                    def trow(name, row):
                        def f(v):
                            return "-" if v is None else f"{v:.2f}"
                        print(f"{name:55} {row.get('tasks', 0):7d} {row.get('successful', 0):7d} "
                              f"{row.get('requests', 0):7d} {f(row.get('requests_per_successful_task')):>8} "
                              f"{f(row.get('retries_per_successful_task')):>8} "
                              f"{row.get('total_tokens', 0):11d}")

                    trow("ALL", tasks)
                    for name, row in sorted((tasks.get("by_role") or {}).items()):
                        trow(name, row)
                if providers:
                    print()
                    print(f"{'PROVIDER':24} {'REQS':>6} {'OK':>6} {'429s':>6} {'TODAY':>6} "
                          f"{'TOKENS':>11} {'MEAN(s)':>8} {'RECENT429':>10}  HEALTH")
                    for name in sorted(providers):
                        row = providers[name] or {}
                        h = health.get(name) or {}
                        mean = row.get("mean_latency_seconds")
                        rate = h.get("rate_limit_rate")
                        state = ("demoted:" + ",".join(h.get("reasons") or [])
                                 if h.get("demoted") else "ok")
                        print(f"{name:24} {row.get('requests', 0):6d} "
                              f"{row.get('successes', 0):6d} {row.get('rate_limits', 0):6d} "
                              f"{(row.get('today') or {}).get('requests', 0):6d} "
                              f"{row.get('total_tokens', 0):11d} "
                              f"{('-' if mean is None else f'{float(mean):.2f}'):>8} "
                              f"{('-' if rate is None else f'{float(rate):.3f}'):>10}  {state}")
                by_priority = priority.get("usage_by_priority") or {}
                if by_priority:
                    print()
                    print(f"{'PRIORITY':55} {'REQUESTS':>7} {'OK':>7} {'TOKENS':>11}")
                    for name in ("interactive", "normal", "background", "unknown"):
                        row = by_priority.get(name)
                        if row:
                            print(f"{name:55} {row.get('requests', 0):7d} "
                                  f"{row.get('successful', 0):7d} "
                                  f"{row.get('total_tokens', 0):11d}")
                reserve = priority.get("reserve") or {}
                reserve_lines = []
                for provider in sorted(reserve):
                    for bucket_key in sorted(reserve[provider] or {}):
                        bucket = reserve[provider][bucket_key] or {}
                        if bucket.get("reserve_interactive") or bucket.get("reserve_normal"):
                            reserve_lines.append(
                                f"{bucket_key}: remaining "
                                f"interactive={bucket.get('remaining_interactive')} "
                                f"normal={bucket.get('remaining_normal')} "
                                f"background={bucket.get('remaining_background')} "
                                f"(reserve interactive={bucket.get('reserve_interactive')} "
                                f"normal={bucket.get('reserve_normal')})")
                if reserve_lines:
                    print()
                    print("PRIORITY RESERVE REMAINING")
                    for reserve_line in reserve_lines:
                        print(reserve_line)
        return 0
    except (ConfigError, OSError, ValueError) as e:
        print(f"megacook: {e}", file=sys.stderr)
        return 2
    except (sqlite3.Error, QuotaStateError) as e:
        # Exit 2 is in RestartPreventExitStatus: a damaged quota database will not
        # repair itself, so do not let systemd restart-loop the service.
        print(f"megacook: quota database error ({type(e).__name__}: {e}); refusing to start",
              file=sys.stderr)
        return 2
    except Exception as e:
        from .backup import BackupError
        if isinstance(e, BackupError):
            print(f"megacook: {e}", file=sys.stderr)
            return 2
        raise
