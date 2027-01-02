"""Offline node-join readiness: can this machine join a router as a worker?

``megacook node join`` registers immediately; until now there was no way to
ask "am I ready to join, and what is missing?" without actually joining.
This module composes the existing read-only diagnostics into one ordered
checklist::

    python3 -m megacook.node_join [--router-url URL] [--name NAME] [--json]

Composition (all pre-existing, all read-only):

* provision plan -- :func:`megacook.resources.detect` + ``plan`` (the sizing
  ``install.sh``/provision would write), called with a names-only env so no
  credential value is read here;
* doctor -- :func:`megacook.doctor.run_doctor`, consumed as check
  names/statuses/counts only (detail strings are never copied, so nothing
  a detail might contain can leak through this report);
* heartbeat -- the ``[heartbeat]`` config summary plus the split-brain
  warning from :mod:`megacook.heartbeat`;
* secgate -- :func:`megacook.secgate.attempts` over a names-only env shim
  (routes that *would* be available; the gate itself is never called).

Safety contract:

* **Offline.** Nothing is joined, registered, heartbeated or contacted:
  no router, provider or peer is ever reached.  The report says so
  (``joined``/``contacted`` are always false).
* **Names only.** Environment presence is by variable *name*.  This module
  never reads a token/secret value into the report: a mapping passed as
  ``env_names`` is iterated for its keys only, a raw config's
  ``nodes.join_token`` is tested for key presence only, and the env-file /
  config scanners retain only names and whitelisted non-secret fields --
  for a token they test emptiness only (so the shipped template's
  ``join_token = ""`` counts absent) and never decode, retain or echo a
  non-empty value.  Consequently a present name is reported as
  *unverified* rather than proven -- matching the router's token can only
  be proven by joining.
* **No token flag.** There is deliberately no ``--token`` option (shell
  history / ``ps``); passing one is refused without echoing its value.
  The suggested join command supplies the token via the
  ``MEGACOOK_NODE_JOIN_TOKEN`` name only.
* **Fail closed, never crash.** Malformed inputs become blockers, free
  text from inputs is validated against allowlists or dropped, and a
  plain-HTTP router URL off loopback blocks (the join token would cross
  the LAN in clear; use an SSH tunnel to loopback, per the README).

Exit codes: 0 when ready (warnings allowed), 1 when blocked, 2 on usage
errors.  Linux only, £0: no new dependencies, no paid anything, and the
kill switch / sendguard / leases / yes-gate are untouched.
"""
from __future__ import annotations

import argparse
import itertools
import ipaddress
import json
import math
import os
import re
import socket
import stat
import sys
from pathlib import Path
from urllib.parse import urlsplit

from .config import ENV_NAME, NODE_ID
from .heartbeat import SPLIT_BRAIN_WARNING

DEFAULT_ROUTER_URL = "http://127.0.0.1:8787"
JOIN_TOKEN_ENV = "MEGACOOK_NODE_JOIN_TOKEN"
DEFAULT_HEARTBEAT_SECRET_ENV = "MEGACOOK_HEARTBEAT_SECRET"
SECGATE_ENV_NAMES = ("GROQ_API_KEY", "NVIDIA_API_KEY",
                     "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID")
# Non-secret variables whose *values* the gatherer may pass through to
# doctor/resources (paths and layout flags, never credentials).
_PASSTHROUGH_ENV = ("HOME", "XDG_CONFIG_HOME", "USER", "MEGACOOK_CONFIG",
                    "MEGACOOK_DEV_CONFIG", "MEGACOOK_ENV_FILE",
                    "WSL_DISTRO_NAME", "container")
# Doctor failures that mean "can register, cannot serve yet" rather than
# "must not join".  Every other doctor failure blocks (fail closed).
_DOCTOR_WARN_ONLY_FAILS = frozenset({"providers.routable"})

_NODE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")
_CHECK_NAME = re.compile(r"[a-z][a-z0-9_.-]{0,63}")
_IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_PROVIDER = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_MODEL = re.compile(r"[A-Za-z0-9@][A-Za-z0-9._/-]{0,127}")
_HOSTNAME = re.compile(r"[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?"
                       r"(\.[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?)*")
_MAX_NAMES = 4096
_MAX_CHECKS = 500
_ENV_FILE_CAP = 256 * 1024
_CONFIG_CAP = 1024 * 1024


# --------------------------------------------------------------------------
# Small validators: every value that reaches the report passes one of these
# --------------------------------------------------------------------------

def _names(value) -> set:
    """Valid environment-variable names from a mapping (keys only) or iterable.

    A bare string is not a name set (it would iterate characters).  Mapping
    values are never accessed.
    """
    if value is None or isinstance(value, (str, bytes)):
        return set()
    try:
        items = list(itertools.islice(iter(value), _MAX_NAMES))
    except TypeError:
        return set()
    return {n for n in items
            if isinstance(n, str) and len(n) <= 128 and ENV_NAME.fullmatch(n)}


def _int(value, lo, hi):
    """An int in [lo, hi] (integral floats allowed; bool/str/NaN refused)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (not math.isfinite(value)
                                     or not value.is_integer()):
        return None
    value = int(value)
    return value if lo <= value <= hi else None


def _ident(value, pattern=_IDENT):
    if isinstance(value, str) and len(value) <= 128 and pattern.fullmatch(value):
        return value
    return None


def _step(order, step_id, status, title, detail, action=None):
    return {"order": order, "id": step_id, "status": status, "title": title,
            "detail": detail, "action": action}


def _router_url(value):
    """(sanitised_url_or_None, status, detail) for a proposed router URL.

    Credentials, query/fragment and non-root paths block and are never
    echoed; plain HTTP off loopback blocks (join token in clear).
    """
    if not isinstance(value, str) or not value or len(value) > 2048 \
            or any(ord(c) <= 0x20 or ord(c) == 0x7F for c in value):
        return None, "blocked", "router URL is missing or malformed"
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        return None, "blocked", "router URL is malformed (bad port or brackets)"
    if parts.scheme not in ("http", "https"):
        return None, "blocked", "router URL scheme must be http or https"
    if parts.username or parts.password:
        return None, "blocked", ("router URL must not embed credentials "
                                 "(value not echoed)")
    if parts.query or parts.fragment:
        return None, "blocked", "router URL must not carry a query or fragment"
    if parts.path not in ("", "/"):
        return None, "blocked", ("router URL must be the base URL with no path "
                                 "(join appends /v1/nodes/...)")
    host = (parts.hostname or "").lower()
    if not host or not host.isascii():
        return None, "blocked", "router URL has no usable host"
    loopback = host == "localhost"
    is_ip = False
    try:
        loopback = ipaddress.ip_address(host).is_loopback
        is_ip = True
    except ValueError:
        if not _HOSTNAME.fullmatch(host):
            return None, "blocked", "router URL host is not a valid hostname"
    if parts.scheme == "http" and not loopback:
        return None, "blocked", ("plain http off loopback would send the join "
                                 "token in clear; use an SSH tunnel to "
                                 "127.0.0.1 or https")
    shown_host = f"[{host}]" if is_ip and ":" in host else host
    url = f"{parts.scheme}://{shown_host}" + (f":{port}" if port else "")
    where = "loopback" if loopback else "https"
    return url, "ok", f"{url} ({where}; not contacted)"


def _peer_url_ok(value) -> bool:
    if not isinstance(value, str) or not value or len(value) > 2048 \
            or any(ord(c) <= 0x20 or ord(c) == 0x7F for c in value):
        return False
    try:
        parts = urlsplit(value)
        _ = parts.port
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.hostname) \
        and not parts.username and not parts.password \
        and not parts.query and not parts.fragment


def _config_parts(config):
    """(heartbeat_dict, join_token_present, unknown) from a config summary
    or a raw config dict.  ``nodes.join_token`` is key-presence only."""
    if not isinstance(config, dict):
        return {}, False, True
    hb = config.get("heartbeat")
    hb = hb if isinstance(hb, dict) else {}
    nodes = config.get("nodes")
    join_present = config.get("join_token_present") is True or (
        isinstance(nodes, dict) and "join_token" in nodes)
    return hb, join_present, config.get("unknown") is True


def _env_row(name, env_names, env_file_names):
    sources = []
    if name in env_names:
        sources.append("environment")
    if name in env_file_names:
        sources.append("env-file")
    return {"name": name, "present": bool(sources),
            "source": "+".join(sources) if sources else "absent"}


# --------------------------------------------------------------------------
# The assessor: pure composition over injected, sanitised inputs
# --------------------------------------------------------------------------

def assess_join_readiness(*, router_url=DEFAULT_ROUTER_URL, node_name=None,
                          env_names=(), env_file_names=(), config=None,
                          facts=None, plan=None, doctor=None,
                          secgate_routes=None) -> dict:
    """Ordered join checklist + blockers.  Pure: no I/O, no contact, and
    no token/secret value is read (env inputs are names only)."""
    env_names = _names(env_names)
    env_file_names = _names(env_file_names)
    hb, config_join_token, config_unknown = _config_parts(config)
    steps = []

    # 1. platform ------------------------------------------------------
    facts = facts if isinstance(facts, dict) else {}
    platform_name = _ident(facts.get("platform"))
    flavor = _ident(facts.get("flavor")) or "unknown"
    init = _ident(facts.get("init")) or "unknown"
    arch = _ident(facts.get("arch")) or "unknown"
    cpu = facts.get("cpu") if isinstance(facts.get("cpu"), dict) else {}
    mem = facts.get("memory") if isinstance(facts.get("memory"), dict) else {}
    cpu_logical = _int(cpu.get("logical"), 1, 1 << 20)
    ram_mb = _int(mem.get("effective_total_mb") or mem.get("total_mb"),
                  0, 1 << 31)
    if platform_name != "Linux":
        steps.append(_step(1, "platform", "blocked", "Linux machine",
                           "platform is not Linux (or was not detected); "
                           "node join readiness is Linux-only",
                           "run this on the Linux worker machine"))
    else:
        steps.append(_step(1, "platform", "ok", "Linux machine",
                           f"Linux {flavor}/{arch}, init {init}, "
                           f"{cpu_logical or '?'} logical CPU(s), "
                           f"{ram_mb if ram_mb is not None else '?'} MB RAM"))

    # 2. provision plan -------------------------------------------------
    plan = plan if isinstance(plan, dict) else {}
    caps = plan.get("caps") if isinstance(plan.get("caps"), dict) else {}
    max_workers = _int(plan.get("max_workers"), 1, 32)
    min_workers = _int(plan.get("min_workers"), 0, 32)
    worker_mb = _int(plan.get("worker_mb"), 1, 1 << 20)
    reserve_mb = _int(plan.get("reserve_mb"), 0, 1 << 20)
    cpu_cap = _int(caps.get("cpu"), 0, 1 << 20)
    ram_cap = _int(caps.get("ram"), 0, 1 << 20)
    local = plan.get("local_model") if isinstance(plan.get("local_model"), dict) else {}
    tier = local.get("tier") if local.get("tier") in ("small", "medium", "large") else None
    plan_summary = {"min_workers": min_workers, "max_workers": max_workers,
                    "worker_mb": worker_mb, "reserve_mb": reserve_mb,
                    "caps": {"cpu": cpu_cap, "ram": ram_cap},
                    "local_model_tier": tier}
    if None in (max_workers, min_workers, worker_mb, reserve_mb, cpu_cap, ram_cap) \
            or min_workers > max_workers:
        steps.append(_step(2, "provision_plan", "blocked", "Provision plan",
                           "no sane provision sizing plan (resources detect/plan "
                           "missing or malformed)",
                           "run install.sh --dry-run / python3 -m megacook.resources"))
    else:
        steps.append(_step(2, "provision_plan", "ok", "Provision plan",
                           f"max_workers={max_workers} (cpu cap {cpu_cap}, ram cap "
                           f"{ram_cap}), worker_mb={worker_mb}, "
                           f"reserve_mb={reserve_mb}"
                           + (f", local model tier {tier}" if tier else
                              ", no local model tier")))

    # 3/4. doctor + zero-cost -------------------------------------------
    doctor = doctor if isinstance(doctor, dict) else None
    checks = []
    if doctor is not None and isinstance(doctor.get("checks"), list):
        for row in doctor["checks"][:_MAX_CHECKS]:
            if isinstance(row, dict):
                name = _ident(row.get("name"), _CHECK_NAME)
                status = row.get("status")
                if name and status in ("ok", "info", "warn", "fail"):
                    checks.append({"name": name, "status": status})
    counts = {s: sum(1 for c in checks if c["status"] == s)
              for s in ("ok", "info", "warn", "fail")}
    failed = [c["name"] for c in checks if c["status"] == "fail"]
    warned = [c["name"] for c in checks if c["status"] == "warn"]
    blocking_fails = [n for n in failed if n not in _DOCTOR_WARN_ONLY_FAILS]
    if doctor is None or not checks:
        steps.append(_step(3, "doctor", "blocked", "Doctor",
                           "no doctor report available",
                           "run megacook doctor and fix what it reports"))
    elif blocking_fails:
        steps.append(_step(3, "doctor", "blocked", "Doctor",
                           "doctor check(s) failed: " + ", ".join(blocking_fails),
                           "run megacook doctor and fix the failed check(s)"))
    elif failed or warned:
        notes = []
        if failed:
            notes.append("can register but cannot serve yet: " + ", ".join(failed))
        if warned:
            notes.append("warnings: " + ", ".join(warned))
        steps.append(_step(3, "doctor", "warn", "Doctor", "; ".join(notes),
                           "add a free provider key to serve jobs (names only "
                           "are checked here)"))
    else:
        steps.append(_step(3, "doctor", "ok", "Doctor",
                           f"{counts['ok']} ok, {counts['info']} info, "
                           f"{counts['warn']} warn, {counts['fail']} fail"))

    zero = doctor.get("zero_cost") if doctor else None
    zero = zero if isinstance(zero, dict) else {}
    zero_status = zero.get("status") if zero.get("status") in ("ok", "warn", "fail") else None
    if zero_status == "fail":
        steps.append(_step(4, "zero_cost", "blocked", "£0 mode",
                           "doctor £0 proof failed (NOT READY); joining would "
                           "put a non-£0 machine on the rig",
                           "run megacook doctor; remove paid/unaccounted keys"))
    elif zero_status == "ok" and zero.get("ready") is True:
        steps.append(_step(4, "zero_cost", "ok", "£0 mode",
                           "doctor £0 proof passes with a routable free lane"))
    elif zero_status in ("ok", "warn"):
        steps.append(_step(4, "zero_cost", "warn", "£0 mode",
                           "£0 proof holds but no free lane is routable yet; "
                           "the node can register but cannot serve"))
    else:
        steps.append(_step(4, "zero_cost", "blocked", "£0 mode",
                           "no doctor £0 verdict available; £0 mode unproven",
                           "run megacook doctor"))

    # 5. router URL ------------------------------------------------------
    router, router_status, router_detail = _router_url(router_url)
    steps.append(_step(5, "router_url", router_status, "Router URL",
                       router_detail,
                       None if router_status == "ok" else
                       "use http://127.0.0.1:8787 via an SSH tunnel, or https"))

    # 6. node name --------------------------------------------------------
    name = _ident(node_name, _NODE_NAME)
    if name is None:
        steps.append(_step(6, "node_name", "blocked", "Node name",
                           "node name must match "
                           "[A-Za-z0-9][A-Za-z0-9._:-]{0,63} (value not echoed)",
                           "pass --name with a short hostname-like name"))
    else:
        steps.append(_step(6, "node_name", "ok", "Node name", name))

    # 7. join token source (name only) ------------------------------------
    token_sources = []
    if JOIN_TOKEN_ENV in env_names:
        token_sources.append(f"{JOIN_TOKEN_ENV} in environment")
    if JOIN_TOKEN_ENV in env_file_names:
        token_sources.append(f"{JOIN_TOKEN_ENV} in env file")
    if config_join_token:
        token_sources.append("[nodes] join_token key in config")
    if token_sources:
        steps.append(_step(7, "join_token", "warn", "Join token source",
                           "present by name only (" + "; ".join(token_sources) +
                           "); value not read, so non-empty and matching the "
                           "router are unverified until join",
                           f"ensure {JOIN_TOKEN_ENV} is non-empty and matches "
                           "the router's [nodes] join_token"))
    else:
        steps.append(_step(7, "join_token", "blocked", "Join token source",
                           f"no join token source: {JOIN_TOKEN_ENV} absent from "
                           "environment and env file, no [nodes] join_token "
                           "key in config"
                           + (" (config could not be scanned)" if config_unknown else ""),
                           f"set {JOIN_TOKEN_ENV} in the env file (chmod 600); "
                           "never pass it as a command-line flag"))

    # 8. heartbeat ---------------------------------------------------------
    hb_enabled = hb.get("enabled", False)
    secret_env = _ident(hb.get("secret_env") or DEFAULT_HEARTBEAT_SECRET_ENV,
                        ENV_NAME)
    hb_node = _ident(hb.get("node_id"), NODE_ID)
    hb_peer = _ident(hb.get("peer_id"), NODE_ID)
    transport = hb.get("transport") if hb.get("transport") in ("file", "http") else None
    takeover = hb.get("takeover_command_present") is True or (
        "takeover_command" in hb
        and hb.get("takeover_command") not in ("", None, []))
    secret_present = bool(secret_env) and (
        secret_env in env_names or secret_env in env_file_names)
    hb_summary = {"enabled": hb_enabled if isinstance(hb_enabled, bool) else None,
                  "node_id": hb_node, "peer_id": hb_peer,
                  "transport": transport, "secret_env": secret_env,
                  "secret_present": secret_present,
                  "takeover_command_present": takeover}
    if not isinstance(hb_enabled, bool):
        steps.append(_step(8, "heartbeat", "blocked", "Heartbeat",
                           "[heartbeat] enabled must be true or false",
                           "fix [heartbeat] in config; run megacook check-config"))
    elif config_unknown and not hb:
        steps.append(_step(8, "heartbeat", "warn", "Heartbeat",
                           "config could not be scanned for [heartbeat]; "
                           "heartbeat state unknown (doctor/check-config "
                           "remain the config validators)",
                           "run megacook check-config"))
    elif not hb_enabled:
        steps.append(_step(8, "heartbeat", "warn", "Heartbeat",
                           "two-machine heartbeat is disabled; the registry "
                           "heartbeat from node join still applies, but peer "
                           "down-detection does not",
                           "enable [heartbeat] on both machines to watch each other"))
    elif secret_env is None or hb_node is None or hb_peer is None \
            or hb_node == hb_peer or transport is None:
        steps.append(_step(8, "heartbeat", "blocked", "Heartbeat",
                           "[heartbeat] node_id/peer_id/transport/secret_env "
                           "are missing, invalid, or node_id equals peer_id "
                           "(values not echoed)",
                           "fix [heartbeat] in config; run megacook check-config"))
    elif not secret_present:
        steps.append(_step(8, "heartbeat", "blocked", "Heartbeat",
                           f"heartbeat secret name {secret_env} is absent from "
                           "environment and env file; heartbeat would refuse "
                           "to start",
                           f"set {secret_env} in the env file (chmod 600), "
                           "same value on both machines"))
    elif transport == "http" and "peer_url" in hb \
            and not _peer_url_ok(hb.get("peer_url")):
        # peer_url may legitimately be plain http on the LAN (heartbeats
        # are HMAC-signed), so only credential/malformed shapes block;
        # _router_url's off-loopback-http rule protects the join token.
        steps.append(_step(8, "heartbeat", "blocked", "Heartbeat",
                           "[heartbeat] peer_url is malformed or embeds "
                           "credentials (value not echoed)",
                           "fix [heartbeat] peer_url; no credentials in URLs"))
    elif takeover:
        steps.append(_step(8, "heartbeat", "warn", "Heartbeat",
                           f"enabled ({hb_node} -> {hb_peer}, {transport}); "
                           + SPLIT_BRAIN_WARNING,
                           "keep takeover_command empty unless this node is "
                           "the sole primary"))
    else:
        steps.append(_step(8, "heartbeat", "ok", "Heartbeat",
                           f"enabled ({hb_node} -> {hb_peer}, {transport}); "
                           f"secret name {secret_env} present (value not read)"))

    # 9. secgate routes (names only; gate never called) -------------------
    if secgate_routes is None:
        from . import secgate
        shim = {n: "present" for n in env_names | env_file_names}
        try:
            secgate_routes = secgate.attempts(shim)
        except Exception:
            secgate_routes = []
    routes = []
    if isinstance(secgate_routes, (list, tuple)):
        for item in secgate_routes[:16]:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                provider = _ident(item[0], _PROVIDER)
                model = _ident(item[1], _MODEL)
                if provider and model:
                    routes.append({"provider": provider, "model": model})
    if routes:
        steps.append(_step(9, "secgate", "ok", "Security gate",
                           "free gpt-oss route(s) available by key name: "
                           + ", ".join(f"{r['provider']}:{r['model']}"
                                       for r in routes)
                           + " (gate not called)"))
    else:
        steps.append(_step(9, "secgate", "warn", "Security gate",
                           "no free gpt-oss route configured by key name "
                           f"({'/'.join(SECGATE_ENV_NAMES)}); secgate would "
                           "block checkpoints (gate not called)",
                           "add a free GROQ_API_KEY (name checked only)"))

    # 10. join command ------------------------------------------------------
    blockers = [{"id": s["id"], "detail": s["detail"]}
                for s in steps if s["status"] == "blocked"]
    if blockers:
        steps.append(_step(10, "join_command", "blocked", "Join command",
                           "not ready to join; fix blocker(s) first: "
                           + ", ".join(b["id"] for b in blockers)))
    else:
        steps.append(_step(10, "join_command", "ok", "Join command",
                           f"megacook node join {router} --name {name} --once"
                           f"  # token supplied via {JOIN_TOKEN_ENV} name only; "
                           "drop --once for the heartbeat loop"))
    # Root-cause blockers only: join_command blocked is derivative.
    blockers = [{"id": s["id"], "detail": s["detail"]}
                for s in steps if s["status"] == "blocked"
                and s["id"] != "join_command"]
    warnings = [{"id": s["id"], "detail": s["detail"]}
                for s in steps if s["status"] == "warn"]
    ready = not blockers

    env_rows = [_env_row(JOIN_TOKEN_ENV, env_names, env_file_names)]
    if secret_env and secret_env != JOIN_TOKEN_ENV:
        env_rows.append(_env_row(secret_env, env_names, env_file_names))
    env_rows += [_env_row(n, env_names, env_file_names)
                 for n in SECGATE_ENV_NAMES]

    return {
        "object": "megacook.node_join_readiness",
        "ready": ready,
        "verdict": "READY" if ready else "NOT READY",
        "offline": True,
        "joined": False,
        "contacted": False,
        "router": router,
        "name": name,
        "checklist": steps,
        "blockers": blockers,
        "warnings": warnings,
        "env": env_rows,
        "env_presence": "names-only (values not read; an empty value looks present)",
        "provision": {"platform": platform_name, "flavor": flavor,
                      "init": init, "arch": arch,
                      "cpu_logical": cpu_logical, "ram_mb": ram_mb,
                      "plan": plan_summary},
        "doctor": {"counts": counts, "failed": failed, "warned": warned,
                   "zero_cost_status": zero_status},
        "heartbeat": hb_summary,
        "secgate": {"routes": routes, "called": False},
    }


def render(report: dict) -> str:
    """Human checklist.  Only sanitised report fields are printed."""
    lines = ["megacook node-join readiness (offline; nothing joined or contacted)"]
    for s in report.get("checklist", []):
        lines.append(f"[{s['status']:7}] {s['order']:2}. {s['id']:15} {s['detail']}")
        if s.get("action"):
            lines.append(f"{'':24}-> {s['action']}")
    lines.append("")
    lines.append(f"{report.get('verdict', 'NOT READY')}: "
                 f"{len(report.get('blockers', []))} blocker(s), "
                 f"{len(report.get('warnings', []))} warning(s); "
                 "env presence is names-only")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Names-only file scanners (value bytes discarded, never decoded/retained)
# --------------------------------------------------------------------------

def _read_bounded(path, cap):
    try:
        fd = os.open(Path(path).expanduser(), os.O_RDONLY | os.O_NONBLOCK)
    except (OSError, TypeError, ValueError):
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        chunks, total = [], 0
        while total <= cap:
            chunk = os.read(fd, min(65536, cap + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        return b"".join(chunks) if total <= cap else None
    except OSError:
        return None
    finally:
        os.close(fd)


def env_file_names(path) -> set:
    """Variable *names* in an env file.  Values are discarded undecoded;
    a missing/oversized/non-regular file yields no names (fail closed)."""
    raw = _read_bounded(path, _ENV_FILE_CAP)
    if raw is None:
        return set()
    names = set()
    for line in raw.splitlines()[:_MAX_NAMES]:
        line = line.strip()
        if not line or line.startswith(b"#") or b"=" not in line:
            continue
        if line.startswith(b"export "):
            line = line[7:].lstrip()
        key, _, raw_value = line.partition(b"=")
        key = key.strip()
        # Only emptiness is tested; the value is never decoded, retained
        # or echoed.  An empty assignment counts as absent.
        value = raw_value.strip()
        if len(value) >= 2 and value[:1] == value[-1:] and value[:1] in (b"'", b'"'):
            value = value[1:-1].strip()
        if not value:
            continue
        try:
            key = key.decode("ascii")
        except UnicodeDecodeError:
            continue
        if len(key) <= 128 and ENV_NAME.fullmatch(key):
            names.add(key)
    return names


_SECTION = re.compile(r"\[\[?([A-Za-z0-9_.-]+)\]\]?\s*(#.*)?$")
_KEY = re.compile(r"([A-Za-z0-9_-]+)\s*=\s*(.*)$")
_BASIC_STR = re.compile(r'"([^"\\]*)"\s*(#.*)?$')
_LITERAL_STR = re.compile(r"'([^']*)'\s*(#.*)?$")
_HB_STRINGS = ("node_id", "peer_id", "transport", "secret_env",
               "takeover_priority", "peer_url", "bind", "shared_dir")


def config_summary(path) -> dict:
    """Whitelisted [heartbeat]/[nodes] summary from a config file.

    ``join_token`` contributes key presence only -- its value is discarded
    without inspection.  Anything the line scanner cannot parse confidently
    (duplicates, inline tables, multiline strings) sets ``unknown`` so the
    assessor warns/blocks instead of guessing; doctor/check-config remain
    the real config validators.
    """
    summary = {"heartbeat": {}, "nodes": {}, "join_token_present": False,
               "unknown": False}
    raw = _read_bounded(path, _CONFIG_CAP)
    if raw is None:
        summary["unknown"] = True
        return summary
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        summary["unknown"] = True
        return summary
    section, seen_sections, seen_keys = None, set(), set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        header = _SECTION.fullmatch(stripped)
        if header:
            section = header.group(1)
            if section in ("heartbeat", "nodes"):
                if section in seen_sections:
                    summary["unknown"] = True
                seen_sections.add(section)
            continue
        if stripped.startswith("["):
            summary["unknown"] = True
            section = None
            continue
        match = _KEY.fullmatch(stripped)
        if not match:
            if section in ("heartbeat", "nodes"):
                summary["unknown"] = True
            continue
        key, rhs = match.group(1), match.group(2).strip()
        if section is None and key in ("heartbeat", "nodes"):
            summary["unknown"] = True  # inline table: scanner cannot see inside
            continue
        if section not in ("heartbeat", "nodes"):
            continue
        if (section, key) in seen_keys:
            summary["unknown"] = True
            continue
        seen_keys.add((section, key))
        if rhs.startswith(('"""', "'''")) or (rhs.startswith("[")
                                              and not rhs.endswith("]")):
            summary["unknown"] = True
            continue
        if section == "nodes" and key == "join_token":
            # Only an empty literal is distinguished (the shipped template
            # has join_token = ""); a non-empty value is never decoded,
            # retained or echoed.
            if rhs.split("#")[0].strip() not in ('""', "''"):
                summary["join_token_present"] = True
        elif section == "nodes" and key == "stale_after_seconds":
            try:
                summary["nodes"]["stale_after_seconds"] = float(rhs.split("#")[0])
            except ValueError:
                summary["unknown"] = True
        elif section == "heartbeat" and key == "enabled":
            if rhs.split("#")[0].strip() in ("true", "false"):
                summary["heartbeat"]["enabled"] = rhs.startswith("true")
            else:
                summary["unknown"] = True
        elif section == "heartbeat" and key in _HB_STRINGS:
            m = _BASIC_STR.fullmatch(rhs) or _LITERAL_STR.fullmatch(rhs)
            if m:
                summary["heartbeat"][key] = m.group(1)
            else:
                summary["unknown"] = True
        elif section == "heartbeat" and key in ("takeover_command",
                                                "on_peer_down"):
            present = rhs not in ('""', "''", "[]")
            summary["heartbeat"][f"{key}_present"] = present
    return summary


# --------------------------------------------------------------------------
# Gatherer: wire the real read-only diagnostics in, names-only
# --------------------------------------------------------------------------

def gather_readiness(*, router_url=DEFAULT_ROUTER_URL, node_name=None,
                     config_file=None, env_file=None, env_names=None,
                     env_passthrough=None, config=None, env_file_names=None,
                     doctor_fn=None, detect_fn=None, plan_fn=None) -> dict:
    """Collect provision plan + doctor + heartbeat/secgate inputs and assess.

    Doctor/resources receive a names-only env shim (``"present"`` placeholders
    plus whitelisted non-secret path/flag values), so no credential value is
    read by this module.  Any diagnostic failure becomes a blocker, with the
    exception text discarded.
    """
    if env_names is None:
        env_names = list(os.environ)  # keys only; values never accessed
        if env_passthrough is None:
            env_passthrough = {k: os.environ[k] for k in _PASSTHROUGH_ENV
                               if k in os.environ}
    passthrough = {k: v for k, v in (env_passthrough or {}).items()
                   if k in _PASSTHROUGH_ENV and isinstance(v, str)
                   and len(v) <= 4096}
    names = _names(env_names)
    shim = {n: "present" for n in names if n not in _PASSTHROUGH_ENV}
    shim.update(passthrough)

    if env_file_names is None:
        env_path = env_file or passthrough.get("MEGACOOK_ENV_FILE") \
            or "~/.config/megacook/env"
        env_file_names = env_file_names_scan(env_path)
    if config is None:
        cfg_path = config_file or passthrough.get("MEGACOOK_CONFIG")
        if cfg_path is None:
            try:
                from .config import config_path
                cfg_path = config_path(env=passthrough)
            except Exception:
                cfg_path = None
        config = config_summary(cfg_path) if cfg_path else {
            "heartbeat": {}, "nodes": {}, "join_token_present": False,
            "unknown": True}

    if doctor_fn is None:
        from .doctor import run_doctor as doctor_fn
    try:
        doctor = doctor_fn(config_file, env=shim, env_file=env_file)
    except Exception:
        doctor = None

    if detect_fn is None:
        from .resources import detect as detect_fn
    if plan_fn is None:
        from .resources import plan as plan_fn
    facts = plan = None
    try:
        detect_env = {k: passthrough[k] for k in ("WSL_DISTRO_NAME", "container")
                      if k in passthrough}
        # Nonexistent env file: hardware plan must not read key values;
        # provider readiness comes from doctor instead.
        facts = detect_fn(env=detect_env,
                          env_file=os.path.join(os.sep, "nonexistent",
                                                "megacook-env"))
        plan = plan_fn(facts)
    except Exception:
        facts = plan = None

    return assess_join_readiness(
        router_url=router_url,
        node_name=node_name or socket.gethostname(),
        env_names=names, env_file_names=env_file_names, config=config,
        facts=facts, plan=plan, doctor=doctor)


# Indirection so gather_readiness' parameter name does not shadow the scanner.
def env_file_names_scan(path) -> set:
    return env_file_names(path)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Never echo argv: a mistakenly pasted token must not bounce back
        # into the terminal/log via argparse's "unrecognized arguments".
        self.print_usage(sys.stderr)
        print("megacook node-join: invalid arguments "
              "(there is no --token flag; use the "
              f"{JOIN_TOKEN_ENV} environment name)", file=sys.stderr)
        raise SystemExit(2)


def build_parser():
    parser = _Parser(
        prog="python3 -m megacook.node_join",
        description="Offline node-join readiness checklist "
                    "(joins and contacts nothing; env names only)")
    parser.add_argument("--router-url", default=DEFAULT_ROUTER_URL,
                        help="router base URL (default loopback; use an SSH "
                             "tunnel for remote routers)")
    parser.add_argument("--name", help="node name (default: hostname)")
    parser.add_argument("--config", help="config file to scan for "
                                         "[heartbeat]/[nodes] (names only)")
    parser.add_argument("--env-file", help="env file to scan for variable "
                                           "names only")
    parser.add_argument("--json", action="store_true",
                        help="print the readiness report as JSON")
    return parser


_TOKEN_FLAGS = ("--token", "--node-token", "--secret", "--password")


def main(argv=None, gather=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if any(a in _TOKEN_FLAGS or a.startswith(tuple(f + "=" for f in _TOKEN_FLAGS))
           for a in argv):
        parser.error("token flags are refused")
    args = parser.parse_args(argv)
    try:
        report = (gather or gather_readiness)(
            router_url=args.router_url, node_name=args.name,
            config_file=args.config, env_file=args.env_file)
    except Exception:
        print("megacook node-join: readiness check failed internally",
              file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render(report))
    return 0 if report.get("ready") else 1


if __name__ == "__main__":
    sys.exit(main())
