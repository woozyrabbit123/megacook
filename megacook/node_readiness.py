"""Offline node join-readiness assessment.

Wires together three existing, already-tested pieces without doing any of
the things they can do:

* :mod:`megacook.heartbeat` -- ``classify_peer`` for peer liveness and
  ``decode_message`` to authenticate an injected peer heartbeat;
* :mod:`megacook.resources` -- ``plan()`` over *injected* probe facts (the
  dict :func:`megacook.resources.detect` returns; this module never probes
  the host itself);
* :mod:`megacook.provision` -- the expected systemd ``UNITS`` and the pure
  config renderers, used only to check an injected template renders.

The result is a verdict (``ready`` / ``degraded`` / ``blocked``), per-peer
states, a capacity summary and the missing steps.  Nothing is joined,
sent, written or probed: every input is injected by the caller.  Secret
*values* are used only to verify a heartbeat MAC and to answer
present/absent; they are never copied into the report, and neither are
raw malformed values (exception text from the helpers, which can embed
``repr`` of planted data, is deliberately discarded).
"""
from __future__ import annotations

import math
import re

from . import provision, resources
from .heartbeat import HeartbeatError, classify_peer, decode_message

__all__ = ["assess_node_readiness", "format_readiness"]

MAX_PEERS = 64
# A peer claiming more workers than one node can plan is lying or corrupt;
# resources caps a single node at MAX_WORKERS_LIMIT.
_MAX_PEER_WORKERS = resources.MAX_WORKERS_LIMIT
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.@-]{0,127}$")
_ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,127}$")
_PROVIDER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_ROUTER_STATES = ("ok", "down", "degraded", "unknown")


def _finite(value):
    """float(value) for a non-bool finite int/float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _workers(value):
    """A worker count as an int in range, else None (never coerced)."""
    number = _finite(value)
    if number is None or not number.is_integer():
        return None
    count = int(number)
    return count if 0 <= count <= _MAX_PEER_WORKERS else None


def _clean_names(value, pattern):
    """(valid names, had_malformed) from an injected name list."""
    if value is None:
        return [], False
    if not isinstance(value, (list, tuple)):
        return [], True
    names, malformed = [], False
    for item in value[:256]:
        if isinstance(item, str) and pattern.match(item):
            if item not in names:
                names.append(item)
        else:
            malformed = True
    if len(value) > 256:
        malformed = True
    return names, malformed


class _Report:
    """Accumulates checks/missing steps; verdict is the worst check."""

    def __init__(self):
        self.checks = []
        self.missing = []

    def add(self, name, status, detail, missing=None):
        self.checks.append({"name": name, "status": status, "detail": detail})
        if missing and missing not in self.missing:
            self.missing.append(missing)

    @property
    def verdict(self):
        statuses = {c["status"] for c in self.checks}
        if "blocked" in statuses:
            return "blocked"
        if "degraded" in statuses:
            return "degraded"
        return "ready"


def _capacity(facts, report, min_workers):
    """Capacity summary from injected probe facts via resources.plan()."""
    empty = {"local_max_workers": None, "peer_workers_healthy": 0,
             "total_workers": None, "cpu_cap": None, "ram_cap": None,
             "worker_mb": None, "reserve_mb": None, "providers_ready": [],
             "local_model_tier": None}
    if callable(facts):
        try:
            facts = facts()
        except Exception:
            facts = None
    if not isinstance(facts, dict):
        report.add("capacity", "blocked", "no usable resource probe data",
                   "supply resource probe data (resources.detect facts)")
        return empty, None
    if facts.get("platform") != "Linux":
        report.add("platform", "blocked", "node platform is not Linux",
                   "run the node on Linux")
    try:
        plan = resources.plan(facts)
    except Exception:
        # plan() error text embeds repr() of the offending figure; a planted
        # figure could be a secret, so the detail stays static.
        report.add("capacity", "blocked", "resource probe data is malformed",
                   "fix the resource probe data (finite CPU/RAM figures)")
        return empty, None

    keys = facts.get("keys") if isinstance(facts.get("keys"), dict) else {}
    ready, bad_ready = _clean_names(keys.get("ready_providers"), _PROVIDER_RE)
    waiting, bad_waiting = _clean_names(keys.get("waiting_providers"), _PROVIDER_RE)
    present, bad_present = _clean_names(keys.get("present"), _ENV_RE)
    if bad_ready or bad_waiting or bad_present or not isinstance(facts.get("keys"), dict):
        report.add("provider_keys", "degraded",
                   "provider key report contained malformed names",
                   "re-run key detection so only key names are reported")
    local_model = plan.get("local_model") if isinstance(plan.get("local_model"), dict) else {}
    tier = local_model.get("tier")
    if tier not in ("small", "medium", "large"):
        tier = None
    if not ready and tier is None:
        step = "add a free provider key"
        if waiting:
            step += " for one of: " + ", ".join(waiting)
        report.add("providers", "blocked", "no provider is ready to route", step)
    elif not ready:
        report.add("providers", "degraded",
                   "no cloud provider ready; local model tier only",
                   "add a free provider key")
    else:
        report.add("providers", "ok",
                   f"{len(ready)} provider(s) ready: " + ", ".join(ready))

    max_workers = _workers(plan.get("max_workers"))
    caps = plan.get("caps") if isinstance(plan.get("caps"), dict) else {}
    ram_cap = caps.get("ram")
    ram_cap = ram_cap if type(ram_cap) is int and ram_cap >= 0 else None
    cpu_cap = caps.get("cpu")
    cpu_cap = cpu_cap if type(cpu_cap) is int and cpu_cap >= 0 else None
    if max_workers is None or max_workers < min_workers:
        report.add("capacity", "blocked",
                   "planned workers below the required minimum",
                   f"free CPU/RAM so at least {min_workers} worker(s) fit")
    elif ram_cap == 0:
        report.add("capacity", "degraded",
                   "RAM is below reserve plus one worker; autoscaler holds at its cap",
                   "free RAM or add memory before joining")
    else:
        report.add("capacity", "ok", f"local plan fits {max_workers} worker(s)")

    summary = dict(empty)
    summary.update({
        "local_max_workers": max_workers,
        "total_workers": max_workers,
        "cpu_cap": cpu_cap, "ram_cap": ram_cap,
        "worker_mb": plan.get("worker_mb") if type(plan.get("worker_mb")) is int else None,
        "reserve_mb": plan.get("reserve_mb") if type(plan.get("reserve_mb")) is int else None,
        "providers_ready": ready,
        "local_model_tier": tier,
        "key_names_present": present,
    })
    return summary, plan


def _secrets(env, required, report):
    """Present/absent for each required secret name; values never leave."""
    env = env if isinstance(env, dict) else {}
    names, malformed = _clean_names(list(required) if isinstance(
        required, (list, tuple)) else required, _ENV_RE)
    if malformed:
        report.add("secrets", "degraded", "a required secret name was malformed",
                   "name required secrets by environment variable name only")
    entries = []
    for name in names:
        value = env.get(name)
        present = isinstance(value, str) and bool(value.strip())
        entries.append({"name": name, "present": present})
        if not present:
            report.add("secrets", "blocked", f"secret {name} is absent",
                       f"set {name} in the node env file")
    if names and all(e["present"] for e in entries):
        report.add("secrets", "ok", "all required secrets are present (names only)")
    return entries


def _peer_state(peer, *, now, heartbeat, secret, report):
    """One peer's state; signed messages are authenticated, never echoed."""
    if not isinstance(peer, dict):
        report.add("peers", "degraded", "a peer entry was malformed",
                   "supply peer entries as objects with node_id and last_ts/message")
        return {"node_id": None, "state": "invalid", "age_seconds": None,
                "authenticated": None, "router": None, "capacity_workers": None}
    node_id = peer.get("node_id")
    if not (isinstance(node_id, str) and _NAME_RE.match(node_id)):
        report.add("peers", "degraded", "a peer node_id was malformed",
                   "give every peer a plain node_id")
        node_id = None
    label = node_id or "unnamed peer"

    capacity = None
    if "capacity_workers" in peer or "max_workers" in peer:
        capacity = _workers(peer.get("capacity_workers", peer.get("max_workers")))
        if capacity is None:
            report.add("peers", "degraded",
                       f"peer {label} reported malformed capacity",
                       f"fix peer {label} capacity reporting (finite worker count)")

    authenticated = None
    router = None
    last_ts = peer.get("last_ts")
    message = peer.get("message")
    if message is not None:
        authenticated = False
        if not secret:
            report.add("peers", "blocked",
                       f"cannot authenticate peer {label}: heartbeat secret absent",
                       "set the heartbeat secret before joining")
            return {"node_id": node_id, "state": "unknown", "age_seconds": None,
                    "authenticated": False, "router": None,
                    "capacity_workers": capacity}
        try:
            decoded = decode_message(
                message, secret, now=now,
                max_skew=heartbeat.get("max_skew_seconds", 60),
                expected_node=node_id)
        except (HeartbeatError, TypeError, ValueError):
            report.add("peers", "degraded",
                       f"peer {label} heartbeat failed authentication/validation",
                       f"check peer {label} heartbeat secret and clock")
            return {"node_id": node_id, "state": "invalid", "age_seconds": None,
                    "authenticated": False, "router": None,
                    "capacity_workers": capacity}
        authenticated = True
        last_ts = decoded["ts"]
        status = decoded.get("status") if isinstance(decoded.get("status"), dict) else {}
        router = status.get("router") if status.get("router") in _ROUTER_STATES else None
        if capacity is None and ("capacity_workers" in status or "max_workers" in status):
            capacity = _workers(status.get("capacity_workers", status.get("max_workers")))
            if capacity is None:
                report.add("peers", "degraded",
                           f"peer {label} reported malformed capacity",
                           f"fix peer {label} capacity reporting (finite worker count)")

    last = _finite(last_ts) if last_ts is not None else None
    now_value = _finite(now)
    skew = _finite(heartbeat.get("max_skew_seconds", 60))
    if last_ts is not None and last is None:
        state = "down"  # NaN/inf/bool/string timestamps fail closed
    elif last is not None and now_value is not None and skew is not None \
            and last - now_value > skew:
        # classify_peer alone would call a far-future peer healthy for ages.
        state = "down"
        report.add("peers", "degraded", f"peer {label} timestamp is in the future",
                   f"fix peer {label} clock (NTP) before trusting it")
    else:
        state = classify_peer(
            last_ts, now, heartbeat.get("interval_seconds", 15),
            heartbeat.get("miss_threshold", 3), heartbeat.get("down_threshold", 6))
    age = None
    if last is not None and now_value is not None:
        raw_age = now_value - last
        age = round(raw_age, 3) if math.isfinite(raw_age) else None
    if state == "healthy" and router not in (None, "ok"):
        report.add("peers", "degraded", f"peer {label} router is not ok",
                   f"check peer {label} router before relying on it")
    elif state == "degraded":
        report.add("peers", "degraded", f"peer {label} is missing heartbeats",
                   f"check peer {label} heartbeat transport")
    elif state == "down":
        report.add("peers", "degraded", f"peer {label} is down or stale",
                   f"check peer {label} is running and reachable")
    elif state == "unknown":
        report.add("peers", "degraded", f"peer {label} has not been observed yet",
                   f"observe a heartbeat from peer {label}")
    return {"node_id": node_id, "state": state, "age_seconds": age,
            "authenticated": authenticated, "router": router,
            "capacity_workers": capacity}


def _provision(installed_units, config_template, layout, plan, report):
    """Provisioning checks from injected state; renders, never writes."""
    if installed_units is None:
        report.add("provision", "degraded", "installed units were not reported",
                   "confirm the megacook systemd units are installed")
        units_present, units_missing = [], list(provision.UNITS)
    else:
        installed, malformed = _clean_names(installed_units, _NAME_RE)
        units_present = [u for u in provision.UNITS if u in installed]
        units_missing = [u for u in provision.UNITS if u not in installed]
        if malformed:
            report.add("provision", "degraded",
                       "installed unit report contained malformed names",
                       "report installed units by unit name only")
        if units_missing:
            report.add("provision", "degraded",
                       f"{len(units_missing)} expected unit(s) not installed",
                       "install the missing units: " + ", ".join(units_missing))
        elif not malformed:
            report.add("provision", "ok", "all expected units are installed")

    renders = None
    if config_template is None:
        report.add("provision", "degraded", "config template was not supplied",
                   "confirm the node config renders from the shipped template")
    elif plan is None:
        renders = False
        report.add("provision", "blocked",
                   "config cannot render without a capacity plan",
                   "fix the resource probe data so a plan can be derived")
    else:
        try:
            if layout == "system":
                provision.system_config_text(config_template, plan)
            elif layout == "user":
                provision.user_config_text(config_template, plan)
            else:
                raise ValueError("unknown layout")
            renders = True
            report.add("provision", "ok", "config renders from the template")
        except Exception:
            renders = False
            report.add("provision", "blocked", "config does not render from the template",
                       "fix the config template (autoscaler/security sections)")
    return {"units_present": units_present, "units_missing": units_missing,
            "config_renders": renders, "layout": layout if layout in ("user", "system") else None}


def _scrub(value, sensitive):
    """Last line of defence: no env value appears anywhere in the report,
    even if a planted name field (provider/node/unit) equals a secret."""
    if isinstance(value, str):
        if value.strip() in sensitive:
            return "[redacted]"
        for secret in sensitive:
            if len(secret) >= 4 and secret in value:
                value = value.replace(secret, "[redacted]")
        return value
    if isinstance(value, list):
        return [_scrub(item, sensitive) for item in value
                if not (isinstance(item, str) and item.strip() in sensitive)]
    if isinstance(value, dict):
        return {key: _scrub(item, sensitive) for key, item in value.items()}
    return value


def assess_node_readiness(*, now, facts=None, peers=(), env=None,
                          required_secrets=(), heartbeat=None,
                          installed_units=None, config_template=None,
                          layout="user", min_workers=1) -> dict:
    """Assess whether this node is ready to join, from injected data only.

    ``facts`` is a :func:`megacook.resources.detect` dict (or a zero-arg
    callable returning one, e.g. a bound ``detect`` with injected probes).
    ``peers`` entries carry ``node_id`` plus ``last_ts`` and/or a signed
    heartbeat ``message``.  ``heartbeat`` mirrors the ``[heartbeat]``
    config keys.  The report is JSON-safe, finite, and contains secret
    names/present-absent only.
    """
    report = _Report()
    heartbeat = heartbeat if isinstance(heartbeat, dict) else {}
    env = env if isinstance(env, dict) else {}
    minimum_value = _finite(min_workers)
    minimum = int(minimum_value) if minimum_value is not None \
        and minimum_value.is_integer() and minimum_value >= 1 else None
    if minimum is None:
        minimum = 1
        report.add("capacity", "degraded", "minimum worker requirement was malformed",
                   "state the minimum workers as a finite count")
    minimum = min(minimum, 10000)
    if _finite(now) is None:
        report.add("clock", "blocked", "current time is not a finite timestamp",
                   "fix the node clock before joining")

    capacity, plan = _capacity(facts, report, minimum)

    secret_env = heartbeat.get("secret_env", "MEGACOOK_HEARTBEAT_SECRET")
    required = list(required_secrets) if isinstance(
        required_secrets, (list, tuple)) else required_secrets
    if heartbeat.get("enabled") is True and isinstance(secret_env, str) \
            and isinstance(required, list) and secret_env not in required:
        required = required + [secret_env]
    secrets = _secrets(env, required, report)
    secret = env.get(secret_env) if isinstance(secret_env, str) else None
    secret = secret.strip() if isinstance(secret, str) and secret.strip() else None

    peer_list = list(peers) if isinstance(peers, (list, tuple)) else None
    if peer_list is None:
        report.add("peers", "degraded", "peer list was malformed",
                   "supply peers as a list of peer entries")
        peer_list = []
    if len(peer_list) > MAX_PEERS:
        report.add("peers", "degraded",
                   f"peer list truncated at {MAX_PEERS} entries",
                   "report at most the peers this node actually tracks")
        peer_list = peer_list[:MAX_PEERS]
    if heartbeat.get("enabled") is not True:
        report.add("heartbeat", "degraded", "heartbeat is not enabled",
                   "enable heartbeat so peers can see this node")
    elif not peer_list:
        report.add("peers", "degraded", "no peers have been observed",
                   "observe at least one peer heartbeat before joining")
    peer_states = [_peer_state(peer, now=now, heartbeat=heartbeat,
                               secret=secret, report=report)
                   for peer in peer_list]
    seen_nodes = set()
    for state in peer_states:
        node = state["node_id"]
        if node is not None and node in seen_nodes:
            report.add("peers", "degraded",
                       f"peer {node} was reported more than once",
                       f"report peer {node} once so capacity is not double-counted")
            state["capacity_workers"] = None
        elif node is not None:
            seen_nodes.add(node)
    healthy_workers = sum(
        p["capacity_workers"] for p in peer_states
        if p["state"] == "healthy" and p["capacity_workers"] is not None)
    capacity["peer_workers_healthy"] = healthy_workers
    if capacity["local_max_workers"] is not None:
        capacity["total_workers"] = capacity["local_max_workers"] + healthy_workers

    provision_state = _provision(installed_units, config_template, layout,
                                 plan, report)
    sensitive = [v.strip() for v in list(env.values())[:256]
                 if isinstance(v, str) and v.strip()]
    return _scrub({
        "verdict": report.verdict,
        "checks": report.checks,
        "peer_states": peer_states,
        "capacity": capacity,
        "secrets": secrets,
        "provision": provision_state,
        "missing_steps": report.missing,
    }, sensitive)


def format_readiness(report: dict) -> str:
    """Short human summary.  Safe by construction: the report it reads
    already contains no secret values or raw malformed data."""
    if not isinstance(report, dict):
        return "node readiness: blocked (no report)\n"
    capacity = report.get("capacity") if isinstance(report.get("capacity"), dict) else {}
    lines = [f"node readiness: {report.get('verdict', 'blocked')}",
             f"capacity: local={capacity.get('local_max_workers')} "
             f"healthy_peers={capacity.get('peer_workers_healthy')} "
             f"total={capacity.get('total_workers')} worker(s)"]
    for peer in report.get("peer_states") or []:
        if isinstance(peer, dict):
            lines.append(f"peer {peer.get('node_id') or 'unnamed'}: {peer.get('state')}")
    for step in report.get("missing_steps") or []:
        lines.append(f"missing: {step}")
    return "\n".join(lines) + "\n"
