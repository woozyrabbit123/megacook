"""Offline thermal guard plan: who is hot, and who sheds first.

megacook sizes workers from RAM/CPU/quota (:mod:`megacook.resources`,
:mod:`megacook.autoscaler`) and knows whether a peer is alive
(:mod:`megacook.heartbeat`), but nothing composed those facts with
temperature.  On a small rig running as many free workers as it allows,
heat -- not RAM -- is often the real ceiling, and the operator had no
deterministic answer to "which node sheds, in what order, and who can
safely take the work?".

This module is that answer as a pure, offline plan.  It executes
nothing: no worker is started, stopped, scaled or signalled, nothing is
written, and no network is touched.  The only host reads are the
injectable local probes (:func:`probe_local_temps` over
``/sys/class/thermal`` and the autoscaler's load reader), used only when
the caller did not supply a reading.

Fail-closed rules, matching the rest of megacook:

* an unknown or untrustworthy temperature (missing, bool, string,
  NaN/inf, negative, absurd, or a raw millidegree figure) is verdict
  ``unknown`` and sheds *first*, ahead of a known-hot node -- a dead
  sensor must never read as a cool machine;
* a high load-per-core escalates a verdict one step, and an
  untrustworthy load reading escalates to at least ``warm``; low load
  never clears an unknown temperature;
* ``hot``/``unknown`` recommend 0 workers, ``warm`` halves (keeping at
  least the autoscaler minimum), ``cool`` keeps up to the autoscaler
  ceiling -- recommendations never exceed the caps they were given;
* only a ``cool`` node whose heartbeat peer status is ``healthy`` (or a
  local node with no peer status) may receive shed work.
"""
from __future__ import annotations

import math
import os

from . import resources as resources_mod
from .autoscaler import read_loadavg

DEFAULT_WARM_C = 75.0
DEFAULT_HOT_C = 85.0
# A running rig's sensor outside this band is lying, unconverted
# (millidegrees), or dead; either way it is unknown, never cool.
_MIN_PLAUSIBLE_C = 0.0
_MAX_PLAUSIBLE_C = 150.0
# Load-per-core at/above which a node is working hard enough that its
# temperature verdict understates the risk.
_LOAD_ESCALATION_PER_CORE = 1.0
MAX_NODES = 1024
_MAX_NODE_ID_CHARS = 128
_MAX_WORKERS = 1_000_000
_MAX_THERMAL_ZONES = 64
_PEER_OK = (None, "healthy")
_VERDICT_RANK = {"cool": 0, "warm": 1, "hot": 2, "unknown": 3}


def _finite(value):
    """float(value) for a non-bool finite int/float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _temp_c(value):
    """A trustworthy temperature in °C, or None (unknown, fail closed)."""
    number = _finite(value)
    if number is None or not _MIN_PLAUSIBLE_C <= number <= _MAX_PLAUSIBLE_C:
        return None
    return number


def _thresholds(warm_c, hot_c):
    warm, hot = _finite(warm_c), _finite(hot_c)
    if warm is None or hot is None or not (
            _MIN_PLAUSIBLE_C < warm < hot <= _MAX_PLAUSIBLE_C):
        raise ValueError(
            f"thresholds must satisfy 0 < warm_c < hot_c <= {_MAX_PLAUSIBLE_C:g}, "
            f"got warm_c={warm_c!r}, hot_c={hot_c!r}")
    return warm, hot


def _cap(name, value):
    number = _finite(value)
    if number is None or not number.is_integer() \
            or not 0 <= number <= _MAX_WORKERS:
        raise ValueError(f"{name} must be an integer in [0, {_MAX_WORKERS}], "
                         f"got {value!r}")
    return int(number)


def classify_temp(temp_c, warm_c=DEFAULT_WARM_C, hot_c=DEFAULT_HOT_C) -> str:
    """``cool`` / ``warm`` / ``hot`` / ``unknown`` for one reading."""
    warm, hot = _thresholds(warm_c, hot_c)
    temp = _temp_c(temp_c)
    if temp is None:
        return "unknown"
    if temp >= hot:
        return "hot"
    if temp >= warm:
        return "warm"
    return "cool"


def _node_id(raw):
    node_id = raw.get("node_id", raw.get("id", raw.get("name")))
    if not isinstance(node_id, str) or not node_id.strip() \
            or len(node_id) > _MAX_NODE_ID_CHARS \
            or any(ord(ch) < 32 for ch in node_id):
        raise ValueError(f"node_id must be a short non-empty string, got {node_id!r}")
    return node_id.strip()


def _first(raw, *keys):
    for key in keys:
        if raw.get(key) is not None:
            return raw[key]
    return None


def _workers(value):
    """A trustworthy worker count, or None (unknown, fail closed)."""
    number = _finite(value)
    if number is None or not number.is_integer() \
            or not 0 <= number <= _MAX_WORKERS:
        return None
    return int(number)


def _assess(raw, warm, hot, default_min, default_max):
    if not isinstance(raw, dict):
        raise ValueError(f"each node must be an object, got {raw!r}")
    node_id = _node_id(raw)
    temp = _temp_c(_first(raw, "temp_c", "temperature_c"))
    verdict = classify_temp(temp, warm, hot)
    reasons = []
    if temp is None:
        reasons.append("temperature unknown: fail-closed shed")
    # Load can only escalate, never clear.  An untrustworthy load that
    # was supplied at all is itself a reason not to call the node cool.
    load_raw = _first(raw, "load1", "load")
    load = _finite(load_raw)
    cores = _workers(raw.get("cpu_logical"))
    load_per_core = None
    if load_raw is not None and (load is None or load < 0):
        if verdict == "cool":
            verdict = "warm"
        reasons.append("load reading untrustworthy: escalated")
    elif load is not None and cores:
        load_per_core = round(load / cores, 4)
        if load_per_core >= _LOAD_ESCALATION_PER_CORE and verdict in ("cool", "warm"):
            verdict = "warm" if verdict == "cool" else "hot"
            reasons.append(f"load {load_per_core}/core escalates verdict")
    current_raw = _first(raw, "current_workers", "workers")
    current = _workers(current_raw)
    # Missing count: plan from caps alone.  A supplied-but-untrustworthy
    # count is different -- fail closed to 0 below.
    current_invalid = current_raw is not None and current is None
    node_max = raw.get("max_workers")
    node_min = raw.get("min_workers")
    ceiling = default_max if node_max is None else _cap("max_workers", node_max)
    floor = default_min if node_min is None else _cap("min_workers", node_min)
    if floor > ceiling:
        raise ValueError(f"min_workers {floor} exceeds max_workers {ceiling} "
                         f"for node {node_id!r}")
    if verdict in ("hot", "unknown"):
        worker_cap, action = 0, "shed"
    elif verdict == "warm":
        worker_cap, action = max(floor, ceiling // 2), "scale_down"
    else:
        worker_cap, action = ceiling, "keep"
    if current_invalid:
        recommended = 0
        action = "shed"
        reasons.append("current workers untrustworthy: recommend 0")
    elif current is None:
        recommended = worker_cap
    elif verdict == "warm":
        recommended = min(current, max(floor if current else 0, current // 2),
                          worker_cap) if current else 0
        if recommended == current and current <= worker_cap:
            action = "keep" if current <= floor else action
    else:
        recommended = min(current, worker_cap)
    peer_status = raw.get("peer_status")
    if peer_status is not None and not isinstance(peer_status, str):
        peer_status = "unknown"
    can_receive = verdict == "cool" and peer_status in _PEER_OK \
        and recommended < ceiling
    return {
        "node_id": node_id,
        "temp_c": temp,
        "load1": load if load is not None and load >= 0 else None,
        "load_per_core": load_per_core,
        "peer_status": peer_status,
        "verdict": verdict,
        "action": action,
        "current_workers": current,
        "recommended_workers": recommended,
        "worker_cap": worker_cap,
        "can_receive": can_receive,
        "headroom_workers": max(0, ceiling - recommended) if can_receive else 0,
        "reasons": reasons,
    }


def thermal_guard_plan(nodes, *, warm_c=DEFAULT_WARM_C, hot_c=DEFAULT_HOT_C,
                       min_workers=1, max_workers=8) -> dict:
    """The offline plan for ``nodes``; executes nothing.

    Each node is a mapping with ``node_id`` and, as available,
    ``temp_c``, ``load1``, ``cpu_logical``, ``current_workers``,
    per-node ``min_workers``/``max_workers`` caps, and heartbeat
    ``peer_status``.  ``min_workers``/``max_workers`` are the autoscaler
    caps applied to nodes without their own.  The result is strict-JSON
    safe and deterministic: ``shed_order`` is unknown-temperature nodes
    first, then hottest-first (ties by node id), then warm nodes.
    """
    warm, hot = _thresholds(warm_c, hot_c)
    floor, ceiling = _cap("min_workers", min_workers), _cap("max_workers", max_workers)
    if floor > ceiling:
        raise ValueError(f"min_workers {floor} exceeds max_workers {ceiling}")
    if isinstance(nodes, (str, bytes, dict)) or nodes is None:
        raise ValueError("nodes must be a list of node objects")
    nodes = list(nodes)
    if len(nodes) > MAX_NODES:
        raise ValueError(f"at most {MAX_NODES} nodes per plan, got {len(nodes)}")
    assessed = [_assess(raw, warm, hot, floor, ceiling) for raw in nodes]
    ids = [entry["node_id"] for entry in assessed]
    if len(set(ids)) != len(ids):
        raise ValueError("node_id values must be unique")

    def shed_key(entry):
        # Unknown first, then hottest first; a down peer breaks ties
        # (its workers are the least worth keeping), then node id.
        temp = entry["temp_c"]
        return (-_VERDICT_RANK[entry["verdict"]],
                -(temp if temp is not None else 0.0),
                0 if entry["peer_status"] == "down" else 1,
                entry["node_id"])

    shedding = sorted(
        (e for e in assessed if e["action"] in ("shed", "scale_down")
         and (e["current_workers"] is None
              or e["recommended_workers"] < e["current_workers"])),
        key=shed_key)
    shed_order = [e["node_id"] for e in shedding]
    receivers = sorted(
        (e for e in assessed if e["can_receive"]),
        key=lambda e: (e["temp_c"], e["node_id"]))
    verdict = max((e["verdict"] for e in assessed),
                  key=_VERDICT_RANK.__getitem__, default="cool")
    action = ("shed" if verdict in ("hot", "unknown")
              else "scale_down" if verdict == "warm" else "keep")
    current_total = sum(e["current_workers"] or 0 for e in assessed)
    recommended_total = sum(e["recommended_workers"] for e in assessed)
    return {
        "verdict": verdict,
        "action": action,
        "executes": False,
        "dry_run": True,
        "warm_c": warm,
        "hot_c": hot,
        "nodes": assessed,
        "shed_order": shed_order,
        "scale_down_order": list(shed_order),
        "receivers": [{"node_id": e["node_id"], "temp_c": e["temp_c"],
                       "headroom_workers": e["headroom_workers"]}
                      for e in receivers],
        "current_workers": current_total,
        "recommended_workers": recommended_total,
        "shed_workers": max(0, current_total - recommended_total),
    }


def caps_from_autoscaler(source) -> dict:
    """``min_workers``/``max_workers`` caps from config or a decision.

    Accepts a full config (``{"autoscaler": {...}}``), an autoscaler
    section, or a tick decision: a decision's ``ram_cap``/``quota_cap``
    tighten the ceiling, since thermal headroom must not resurrect
    workers the RAM/quota brakes already removed.
    """
    if not isinstance(source, dict):
        raise ValueError(f"autoscaler source must be an object, got {source!r}")
    section = source.get("autoscaler") if isinstance(
        source.get("autoscaler"), dict) else source
    ceiling = _cap("max_workers", section.get("max_workers", 8))
    for key in ("ram_cap", "quota_cap"):
        if section.get(key) is not None:
            ceiling = min(ceiling, _cap(key, section[key]))
    floor = _cap("min_workers", section.get("min_workers", 1))
    return {"min_workers": min(floor, ceiling), "max_workers": ceiling}


def node_from_resources(facts, sizing=None, *, node_id="local", temp_c=None,
                        load1=None, current_workers=None, peer_status=None) -> dict:
    """Compose one node from :mod:`megacook.resources` facts + plan.

    Temperature/load come from the caller, else from the facts if a
    future probe reports them, else stay ``None`` -- unknown, so the
    plan fails closed instead of assuming a cool machine.
    """
    facts = facts if isinstance(facts, dict) else {}
    cpu = facts.get("cpu") if isinstance(facts.get("cpu"), dict) else {}
    thermal = facts.get("thermal") if isinstance(facts.get("thermal"), dict) else {}
    sizing = sizing if isinstance(sizing, dict) else {}
    if temp_c is None:
        temp_c = _first(thermal, "temp_c", "temperature_c")
    if temp_c is None:
        temp_c = _first(cpu, "temp_c", "temperature_c")
    if temp_c is None:
        temp_c = facts.get("temp_c")
    return {
        "node_id": node_id,
        "temp_c": temp_c,
        "load1": load1 if load1 is not None else facts.get("load1"),
        "cpu_logical": cpu.get("logical"),
        "current_workers": current_workers,
        "min_workers": sizing.get("min_workers"),
        "max_workers": sizing.get("max_workers"),
        "peer_status": peer_status,
    }


def peer_node(peer_id, peer_status, status=None, **extra) -> dict:
    """Compose one node from a heartbeat peer status mapping.

    ``status`` is the peer's published status dict (``last_peer_status``);
    temperature/load/workers are taken from it when the peer published
    them, and stay unknown -- fail closed -- when it did not.
    """
    status = status if isinstance(status, dict) else {}
    node = {
        "node_id": peer_id,
        "temp_c": _first(status, "temp_c", "temperature_c"),
        "load1": _first(status, "load1", "load"),
        "cpu_logical": status.get("cpu_logical"),
        "current_workers": _first(status, "current_workers", "workers"),
        "peer_status": peer_status,
    }
    node.update(extra)
    return node


def probe_local_temps(root="/sys/class/thermal", read=resources_mod.read_text) -> list:
    """Thermal-zone readings from Linux sysfs, hottest usable data only.

    Zones report millidegrees; unparseable, implausible or unreadable
    zones are skipped, so an empty list means "temperature unknown"
    and the plan fails closed.  Bounded to ``_MAX_THERMAL_ZONES`` zones.
    """
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return []
    readings = []
    for name in names:
        if len(readings) >= _MAX_THERMAL_ZONES:
            break
        if not name.startswith("thermal_zone"):
            continue
        raw = read(os.path.join(root, name, "temp"))
        if raw is None:
            continue
        try:
            milli = float(raw.strip())
        except ValueError:
            continue
        temp = _temp_c(milli / 1000.0) if math.isfinite(milli) else None
        if temp is not None:
            readings.append({"zone": name, "temp_c": temp})
    return readings


def local_reading(*, temp_c=None, load1=None, temp_probe=probe_local_temps,
                  load_reader=read_loadavg) -> dict:
    """This machine's reading: caller values win, else local probes.

    The hottest thermal zone is the machine's temperature.  Anything
    still missing stays ``None`` (unknown), never an assumed-cool 0.
    """
    if temp_c is None:
        try:
            zones = temp_probe() or []
        except Exception:
            zones = []
        temps = [_temp_c(z.get("temp_c")) for z in zones if isinstance(z, dict)]
        temps = [t for t in temps if t is not None]
        temp_c = max(temps) if temps else None
    if load1 is None:
        try:
            load1 = load_reader()
        except Exception:
            load1 = None
    return {"temp_c": temp_c, "load1": load1}
