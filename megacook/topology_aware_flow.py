"""Offline topology-aware placement planner (advisory only).

megacook knows what a machine *has* (``resources.detect`` reports CPU,
memory and GPU/VRAM shapes) but not where things *sit*: which NUMA node
a GPU is attached to, whether the wanted model is already resident on a
node, or whether placing a job there means hauling its data across
nodes.  This planner scores candidate nodes for one job from those
shapes plus caller-supplied topology, e.g.::

    plan_placement(
        {"id": "job-1", "model": "llama-8b", "origin_node": "rig-a",
         "preferred_numa": 0, "gpu_required": True, "vram_mb": 8000},
        [{"id": "rig-a", "local": True,
          "cpu": {"logical": 32},
          "memory": {"available_mb": 64000},
          "gpu": {"count": 1, "vram_mb": 24576,
                  "devices": [{"name": "GPU", "vram_mb": 24576,
                               "numa_node": 0}]},
          "topology": {"numa_nodes": [0, 1]},
          "models": ["llama-8b"]}])

or from the CLI::

    python3 -m megacook.topology_aware_flow --nodes-json '[...]' \
        --model llama-8b --gpu-required --vram-mb 8000 --json

Rules that never bend:

* Unknown topology is flagged (``unknown_topology``), heavily
  deprioritised, and *never* assumed local -- no NUMA bonus, no pinning
  recommendation, ``numa_locality == "unknown"``.  A known cross-node
  placement outranks an unknown-topology one, all else equal.
* Private jobs (``private`` true, ambiguous, or ``trust``/``privacy``
  of ``"private"``) are eligible on the local node only.  "Local" must
  be an explicit boolean claim or the ``local_node_id`` argument --
  a truthy non-boolean is never assumed local, and if several nodes
  claim to be local a private job is blocked rather than guessed at.
* Hard fit gates fail closed: a GPU job needs a GPU whose known VRAM
  covers the ask; RAM/CPU asks need known figures that cover them.
* Advisory only: nothing is executed, probed, loaded or contacted.
  The output is a ranking with a full score breakdown and a NUMA
  pinning recommendation for whoever does the placing.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

MAX_NODES = 1000
_MAX_MB = 1 << 20  # 1 TiB, same sanity cap as resources._MAX_VRAM_MB
_MAX_NAME_CHARS = 256
_MAX_NUMA_NODES = 1024

BASE_SCORE = 100
WEIGHTS = {
    "model_colocated": 40,        # wanted model already resident
    "model_numa_local": 10,       # ... on the job's NUMA node
    "model_cold_load": -15,       # known model list, wanted model absent
    "unknown_models_penalty": -5,  # residency unknown: never assumed
    "same_node_as_origin": 30,    # job/data already on this node
    "cross_node_penalty": -25,    # data must move between nodes
    "local_node": 10,             # this machine, no transfer at all
    "gpu_numa_local": 20,         # GPU on the job's NUMA node
    "numa_local": 20,             # CPU/memory NUMA node present (no GPU ask)
    "gpu_numa_remote": -20,       # GPU across the NUMA interconnect
    "gpu_numa_unknown_penalty": -10,  # affinity unreported: no bonus assumed
    "preferred_numa_absent_penalty": -20,  # node lacks that NUMA domain
    "unknown_topology_penalty": -60,  # below a known cross-node placement
}

_PUBLIC_TRUST = {"public", "normal", "standard", "open"}


def _job_figure(name, value, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if value < minimum or value > _MAX_MB:
        raise ValueError(f"{name} must be >= {minimum} and <= {_MAX_MB}, got {value!r}")
    return float(value)


def _known_figure(value, *, maximum=_MAX_MB):
    """A trustworthy positive figure from a node dict, or None (unknown).

    Zero counts as unknown: ``resources.detect`` reports 0 for figures
    it could not read, so 0 must never be read as "definitely none".
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value <= 0 or value > maximum:
        return None
    return float(value)


def _numa_id(value):
    """A NUMA node id (non-negative int), or None when untrustworthy."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0 or value > _MAX_NUMA_NODES:
        return None
    return value


def _name(value, fallback, flags):
    if not isinstance(value, str) or not value.strip():
        flags.append("missing_name")
        return fallback
    if len(value) > _MAX_NAME_CHARS:
        flags.append("name_truncated")
        return value[:_MAX_NAME_CHARS]
    return value


def _normalise_job(job):
    if not isinstance(job, dict):
        raise ValueError(f"job must be a dict, got {job!r}")
    flags = []
    private = False
    if "private" in job:
        if job["private"] is True:
            private = True
        elif job["private"] is not False:
            # Ambiguous privacy fails closed, like privacy.tagged_private.
            private = True
            flags.append("invalid_private_flag")
    for key in ("trust", "privacy"):
        value = job.get(key)
        if isinstance(value, str) and value.strip():
            lowered = value.strip().lower()
            if lowered == "private":
                private = True
            elif lowered not in _PUBLIC_TRUST:
                private = True
                flags.append(f"unknown_{key}_treated_private")
        elif value is not None:
            private = True
            flags.append(f"invalid_{key}_treated_private")

    gpu_required = False
    if "gpu_required" in job or "needs_gpu" in job:
        value = job.get("gpu_required")
        if value is None:
            value = job.get("needs_gpu")
        if value is True:
            gpu_required = True
        elif value is not False:
            gpu_required = True
            flags.append("invalid_gpu_required_flag")
    vram_mb = _job_figure("vram_mb", job["vram_mb"]) \
        if job.get("vram_mb") is not None else None
    if vram_mb:
        gpu_required = True
    ram_mb = _job_figure("ram_mb", job["ram_mb"]) \
        if job.get("ram_mb") is not None else None
    cpu_logical = None
    if job.get("cpu_logical") is not None:
        cpu_logical = _job_figure("cpu_logical", job["cpu_logical"], minimum=1)
    preferred = None
    raw_preferred = job.get("preferred_numa")
    if raw_preferred is None:
        raw_preferred = job.get("numa_node")
    if raw_preferred is not None:
        preferred = _numa_id(raw_preferred)
        if preferred is None:
            raise ValueError(
                f"preferred_numa must be a non-negative integer, got {raw_preferred!r}")
    model = job.get("model")
    if model is not None and (not isinstance(model, str) or not model.strip()):
        raise ValueError(f"model must be a non-empty string, got {model!r}")
    origin = next((job[k] for k in ("origin_node", "home_node", "data_node")
                   if job.get(k) is not None), None)
    if origin is not None and (not isinstance(origin, str) or not origin.strip()):
        raise ValueError(f"origin_node must be a non-empty string, got {origin!r}")
    job_id = job.get("id", job.get("name"))
    return {
        "id": job_id if isinstance(job_id, str) and job_id.strip() else None,
        "model": model.strip() if isinstance(model, str) else None,
        "private": private,
        "origin_node": origin.strip() if isinstance(origin, str) else None,
        "preferred_numa": preferred,
        "gpu_required": gpu_required,
        "vram_mb": vram_mb,
        "ram_mb": ram_mb,
        "cpu_logical": cpu_logical,
        "flags": flags,
    }


def _parse_topology(raw_node):
    """(numa_nodes list or None, flags).  None means topology unknown.

    Accepts ``topology: {numa_nodes: [0, 1]}``, a bare count
    (``numa_nodes: 2`` -> Linux ids 0..1), a list of ids, or a list of
    ``{id: n}`` dicts, at top level or under ``topology``.  Anything
    malformed, empty, duplicated or out of range is unknown -- the
    planner would rather deprioritise than invent a topology.
    """
    raw = raw_node.get("topology")
    if raw is None:
        candidate = raw_node.get("numa_nodes")
    elif isinstance(raw, dict):
        candidate = raw.get("numa_nodes")
    elif isinstance(raw, (list, tuple)):
        candidate = raw
    else:
        # A bare scalar under "topology" (e.g. 42) is not a topology;
        # only an explicit numa_nodes count is read as a count.
        return None, ["unknown_topology", "invalid_topology"]
    if candidate is None:
        return None, ["unknown_topology"]
    if isinstance(candidate, int) and not isinstance(candidate, bool):
        if 1 <= candidate <= _MAX_NUMA_NODES:
            return list(range(candidate)), []
        return None, ["unknown_topology", "invalid_topology"]
    if isinstance(candidate, (list, tuple)) and candidate \
            and len(candidate) <= _MAX_NUMA_NODES:
        ids = []
        for entry in candidate:
            value = entry.get("id", entry.get("numa_node")) \
                if isinstance(entry, dict) else entry
            parsed = _numa_id(value)
            if parsed is None or parsed in ids:
                return None, ["unknown_topology", "invalid_topology"]
            ids.append(parsed)
        return sorted(ids), []
    return None, ["unknown_topology", "invalid_topology"]


def _parse_gpus(raw_node, flags):
    """GPU devices in resources.probe_gpu shape -> [{vram_mb, numa_node}]."""
    gpu = raw_node.get("gpu")
    if gpu is None:
        return []
    if not isinstance(gpu, dict):
        flags.append("invalid_gpu")
        return []
    devices = gpu.get("devices")
    parsed = []
    if devices is not None:
        if not isinstance(devices, (list, tuple)):
            flags.append("invalid_gpu_devices")
            devices = []
        if len(devices) > 64:
            flags.append("gpu_devices_truncated")
        for entry in devices[:64]:  # resources.MAX_GPU_DEVICES
            if not isinstance(entry, dict):
                flags.append("invalid_gpu_device")
                continue
            parsed.append({
                "vram_mb": _known_figure(entry.get("vram_mb")),
                "numa_node": _numa_id(entry.get(
                    "numa_node", entry.get("numa", entry.get("affinity")))),
            })
    if not parsed:
        count = gpu.get("count")
        vram = _known_figure(gpu.get("vram_mb"))
        if (isinstance(count, int) and not isinstance(count, bool) and count > 0) \
                or vram is not None or gpu.get("vendor"):
            parsed.append({"vram_mb": vram,
                           "numa_node": _numa_id(gpu.get("numa_node"))})
    return parsed


def _parse_models(raw_node, flags):
    """Resident models -> {name: numa_node or None}, or None if unknown."""
    raw = None
    for key in ("models", "loaded_models", "resident_models"):
        if key in raw_node:
            raw = raw_node[key]
            break
    else:
        return None
    if not isinstance(raw, (list, tuple)):
        flags.append("invalid_models")
        return None
    if len(raw) > 10_000:
        flags.append("models_truncated")
        raw = raw[:10_000]
    models = {}
    for entry in raw:
        if isinstance(entry, str) and entry.strip():
            models.setdefault(entry.strip(), None)
        elif isinstance(entry, dict):
            name = entry.get("name", entry.get("model", entry.get("id")))
            if isinstance(name, str) and name.strip():
                models.setdefault(name.strip(), _numa_id(entry.get("numa_node")))
            else:
                flags.append("invalid_model_entry")
        else:
            flags.append("invalid_model_entry")
    return models


def _normalise_node(raw, index, local_node_id):
    if not isinstance(raw, dict):
        raise ValueError(f"nodes[{index}] must be a dict, got {raw!r}")
    flags = []
    raw_id = next((raw[k] for k in ("id", "name", "node_id", "hostname")
                   if raw.get(k) is not None), None)
    node_id = _name(raw_id, f"node-{index}", flags)
    if "missing_name" in flags:
        flags[flags.index("missing_name")] = "missing_node_id"

    is_local = False
    for key in ("local", "is_local", "this_node"):
        if key not in raw:
            continue
        if raw[key] is True:
            is_local = True
        elif raw[key] is not False:
            # A truthy non-boolean is never assumed local: for a private
            # job that assumption is exactly the leak to avoid.
            flags.append("invalid_local_flag")
    if local_node_id is not None and node_id == local_node_id:
        is_local = True

    numa_nodes, topology_flags = _parse_topology(raw)
    flags.extend(topology_flags)
    gpus = _parse_gpus(raw, flags)
    models = _parse_models(raw, flags)

    cpu = raw.get("cpu") if isinstance(raw.get("cpu"), dict) else {}
    memory = raw.get("memory") if isinstance(raw.get("memory"), dict) else {}
    return {
        "index": index,
        "node_id": node_id,
        "is_local": is_local,
        "numa_nodes": numa_nodes,
        "topology_known": numa_nodes is not None,
        "gpus": gpus,
        "models": models,
        "cpu_logical": _known_figure(cpu.get("logical"), maximum=1 << 20),
        "ram_available_mb": _known_figure(memory.get("available_mb")),
        "flags": flags,
    }


def _score_node(job, node, *, private_blocked_reason):
    flags = list(node["flags"])
    breakdown = {key: 0 for key in WEIGHTS}
    reasons = []

    # --- hard eligibility gates (fail closed) ---
    if job["private"] and not node["is_local"]:
        reasons.append("private_job_remote_node")
    if private_blocked_reason and node["is_local"]:
        reasons.append(private_blocked_reason)

    best_gpu = None
    if node["gpus"]:
        # Judge locality on the device the job would actually get: one
        # that fits the VRAM ask, on the preferred NUMA node if any
        # fitting device is, then largest known VRAM.  Picking simply
        # the biggest GPU would penalise a node that has a fitting
        # NUMA-local device beside a larger remote one.
        need = job["vram_mb"] or 0
        fitting = [g for g in node["gpus"]
                   if g["vram_mb"] is not None and g["vram_mb"] >= need]
        pool = fitting or node["gpus"]
        preferred = job["preferred_numa"]
        best_gpu = max(pool, key=lambda g: (
            preferred is not None and g["numa_node"] == preferred,
            g["vram_mb"] is not None, g["vram_mb"] or 0))
    if job["gpu_required"]:
        if best_gpu is None:
            reasons.append("no_gpu")
        elif job["vram_mb"]:
            if best_gpu["vram_mb"] is None:
                reasons.append("unknown_vram")
            elif best_gpu["vram_mb"] < job["vram_mb"]:
                reasons.append("insufficient_vram")
        elif best_gpu["vram_mb"] is None:
            flags.append("unknown_vram")
    if job["ram_mb"]:
        if node["ram_available_mb"] is None:
            reasons.append("unknown_ram")
        elif node["ram_available_mb"] < job["ram_mb"]:
            reasons.append("insufficient_ram")
    if job["cpu_logical"]:
        if node["cpu_logical"] is None:
            reasons.append("unknown_cpu")
        elif node["cpu_logical"] < job["cpu_logical"]:
            reasons.append("insufficient_cpu")

    # --- model co-location ---
    model_resident = None
    if job["model"] is not None:
        if node["models"] is None:
            breakdown["unknown_models_penalty"] = WEIGHTS["unknown_models_penalty"]
            flags.append("unknown_models")
        elif job["model"] in node["models"]:
            model_resident = True
            breakdown["model_colocated"] = WEIGHTS["model_colocated"]
        else:
            model_resident = False
            breakdown["model_cold_load"] = WEIGHTS["model_cold_load"]

    # --- node locality ---
    origin = job["origin_node"]
    if node["is_local"]:
        breakdown["local_node"] = WEIGHTS["local_node"]
    if origin is not None:
        if node["node_id"] == origin:
            breakdown["same_node_as_origin"] = WEIGHTS["same_node_as_origin"]
            locality = "local_node" if node["is_local"] else "origin_node"
        else:
            breakdown["cross_node_penalty"] = WEIGHTS["cross_node_penalty"]
            locality = "cross_node"
    else:
        locality = "local_node" if node["is_local"] else "unspecified"

    # --- NUMA locality ---
    preferred = job["preferred_numa"]
    numa_nodes = node["numa_nodes"]
    gpu_numa = best_gpu["numa_node"] if best_gpu else None
    if gpu_numa is not None and numa_nodes is not None and gpu_numa not in numa_nodes:
        # Affinity pointing outside the declared topology is a lying
        # probe: treat affinity as unknown, never as local.
        gpu_numa = None
        flags.append("gpu_numa_unknown")
    numa_locality = "unknown"
    recommended = None
    if not node["topology_known"]:
        breakdown["unknown_topology_penalty"] = WEIGHTS["unknown_topology_penalty"]
        # numa_locality stays "unknown", recommended stays None: unknown
        # topology is never dressed up as local affinity.
    elif preferred is not None and preferred not in numa_nodes:
        breakdown["preferred_numa_absent_penalty"] = \
            WEIGHTS["preferred_numa_absent_penalty"]
        flags.append("preferred_numa_absent")
        numa_locality = "cross_numa"
        recommended = gpu_numa
    elif len(numa_nodes) == 1:
        # One domain: everything on the node is NUMA-local by construction
        # (unless the GPU affinity contradicts the declared topology).
        sole = numa_nodes[0]
        if job["gpu_required"] and best_gpu is not None \
                and "gpu_numa_unknown" in flags:
            breakdown["gpu_numa_unknown_penalty"] = \
                WEIGHTS["gpu_numa_unknown_penalty"]
            recommended = sole
        else:
            key = "gpu_numa_local" if job["gpu_required"] else "numa_local"
            breakdown[key] = WEIGHTS[key]
            numa_locality = "local"
            recommended = sole
    elif preferred is None:
        flags.append("job_numa_unknown")
        recommended = gpu_numa  # pin the worker to the GPU's domain
    elif job["gpu_required"] and best_gpu is not None:
        if gpu_numa is None:
            breakdown["gpu_numa_unknown_penalty"] = \
                WEIGHTS["gpu_numa_unknown_penalty"]
            if "gpu_numa_unknown" not in flags:
                flags.append("gpu_numa_unknown")
            recommended = preferred
        elif gpu_numa == preferred:
            breakdown["gpu_numa_local"] = WEIGHTS["gpu_numa_local"]
            numa_locality = "local"
            recommended = preferred
        else:
            breakdown["gpu_numa_remote"] = WEIGHTS["gpu_numa_remote"]
            flags.append("cross_numa_gpu")
            numa_locality = "cross_numa"
            recommended = gpu_numa
    else:
        breakdown["numa_local"] = WEIGHTS["numa_local"]
        numa_locality = "local"
        recommended = preferred

    # Resident-model NUMA bonus only on positive evidence.
    if model_resident:
        model_numa = node["models"][job["model"]]
        if model_numa is not None and numa_nodes is not None \
                and model_numa not in numa_nodes:
            model_numa = None
            flags.append("model_numa_unknown")
        if model_numa is not None and preferred is not None \
                and model_numa == preferred and node["topology_known"]:
            breakdown["model_numa_local"] = WEIGHTS["model_numa_local"]
        elif model_numa is None and node["topology_known"] \
                and numa_nodes is not None and len(numa_nodes) > 1 \
                and preferred is not None:
            flags.append("model_numa_unknown")

    score = BASE_SCORE + sum(breakdown.values())
    return {
        "node_id": node["node_id"],
        "index": node["index"],
        "eligible": not reasons,
        "ineligible_reasons": reasons,
        "score": score,
        "score_breakdown": {"base": BASE_SCORE, **breakdown},
        "locality": locality,
        "is_local": node["is_local"],
        "topology_known": node["topology_known"],
        "numa_nodes": numa_nodes,
        "numa_locality": numa_locality,
        "recommended_numa_node": recommended,
        "gpu_numa_node": gpu_numa,
        "best_gpu_vram_mb": best_gpu["vram_mb"] if best_gpu else None,
        "model_resident": model_resident,
        "flags": sorted(set(flags)),
    }


def plan_placement(job, nodes, local_node_id=None):
    """Rank ``nodes`` for ``job``; return a JSON-serialisable advisory plan.

    ``nodes`` are resources-shaped dicts (``cpu``/``memory``/``gpu``)
    plus ``id``, optional ``local``, ``topology: {numa_nodes: [...]}``
    and resident ``models``.  Raises ValueError on untrustworthy job
    figures or malformed top-level shapes; per-node problems are
    flagged and scored, never crashed on and never assumed away.
    """
    job = _normalise_job(job)
    if local_node_id is not None and (
            not isinstance(local_node_id, str) or not local_node_id.strip()):
        raise ValueError(f"local_node_id must be a non-empty string, got {local_node_id!r}")
    if local_node_id is not None:
        local_node_id = local_node_id.strip()
    if nodes is None:
        nodes = []
    if not isinstance(nodes, (list, tuple)):
        raise ValueError("nodes must be a list of node dicts")
    if len(nodes) > MAX_NODES:
        raise ValueError(f"nodes has {len(nodes)} entries, cap is {MAX_NODES}")

    normalised = [_normalise_node(raw, i, local_node_id)
                  for i, raw in enumerate(nodes)]
    seen, duplicates = set(), set()
    for node in normalised:
        if node["node_id"] in seen:
            duplicates.add(node["node_id"])
        seen.add(node["node_id"])
    for node in normalised:
        if node["node_id"] in duplicates:
            node["flags"].append("duplicate_node_id")

    local_ids = {n["node_id"] for n in normalised if n["is_local"]}
    local_entries = sum(1 for n in normalised if n["is_local"])
    warnings = []
    if local_node_id is not None and local_node_id not in seen:
        warnings.append(
            f"local node {local_node_id!r} is not among the candidates")
    private_blocked_reason = None
    if local_entries > 1:
        warnings.append(
            "multiple nodes claim to be the local node: "
            + ", ".join(sorted(local_ids)))
        if job["private"]:
            private_blocked_reason = "private_ambiguous_local_node"

    candidates = [_score_node(job, node,
                              private_blocked_reason=private_blocked_reason)
                  for node in normalised]
    eligible = sorted(
        (c for c in candidates if c["eligible"]),
        key=lambda c: (-c["score"], not c["topology_known"],
                       not c["is_local"], c["node_id"], c["index"]))
    ranking = [c["node_id"] for c in eligible]
    chosen = eligible[0] if eligible else None

    unknown = [c["node_id"] for c in candidates if not c["topology_known"]]
    if unknown:
        warnings.append(
            f"{len(unknown)} node(s) have unknown topology and are "
            "deprioritised, never assumed local: " + ", ".join(unknown))
    if job["origin_node"] is not None and candidates \
            and job["origin_node"] not in seen:
        warnings.append(
            f"origin node {job['origin_node']!r} is not among the "
            "candidates; every placement is cross-node")
    if job["private"] and not local_ids:
        warnings.append("private job but no node is identified as local; "
                        "refusing to place it remotely")

    if chosen is not None:
        verdict = "placed"
    elif job["private"] and private_blocked_reason:
        verdict = "blocked_private_ambiguous_local_node"
    elif job["private"] and not local_ids:
        verdict = "blocked_private_no_local_node"
    else:
        verdict = "no_eligible_node"

    return {
        "advisory_only": True,
        "executes_nothing": True,
        "cost_gbp": 0,
        "job": {k: job[k] for k in ("id", "model", "private", "origin_node",
                                    "preferred_numa", "gpu_required",
                                    "vram_mb", "ram_mb", "cpu_logical")},
        "job_flags": job["flags"],
        "verdict": verdict,
        "chosen_node_id": chosen["node_id"] if chosen else None,
        "recommended_numa_node": chosen["recommended_numa_node"] if chosen else None,
        "ranking": ranking,
        "candidates": candidates,
        "weights": dict(WEIGHTS),
        "warnings": warnings,
    }


def _format(plan) -> str:
    lines = [f"verdict: {plan['verdict']} "
             "(advisory only; nothing executed or moved)"]
    if plan["chosen_node_id"]:
        lines.append(f"chosen: {plan['chosen_node_id']}"
                     + (f" (pin to NUMA node {plan['recommended_numa_node']})"
                        if plan["recommended_numa_node"] is not None else ""))
    for cand in sorted(plan["candidates"],
                       key=lambda c: (not c["eligible"], -c["score"], c["node_id"])):
        state = f"score {cand['score']}" if cand["eligible"] \
            else "ineligible: " + ", ".join(cand["ineligible_reasons"])
        lines.append(
            f"  {cand['node_id']}: {state}, locality {cand['locality']}, "
            f"NUMA {cand['numa_locality']}"
            + (f" [{', '.join(cand['flags'])}]" if cand["flags"] else ""))
    lines.extend(f"warning: {w}" for w in plan["warnings"])
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="megacook.topology_aware_flow",
        description="Offline topology-aware placement planner (advisory).")
    parser.add_argument("--nodes-json", required=True,
                        help="JSON list of resources-shaped node dicts")
    parser.add_argument("--job-json", default="{}",
                        help="JSON job dict (flags below override it)")
    parser.add_argument("--model")
    parser.add_argument("--private", action="store_true", default=None)
    parser.add_argument("--origin-node")
    parser.add_argument("--preferred-numa", type=int)
    parser.add_argument("--gpu-required", action="store_true", default=None)
    parser.add_argument("--vram-mb", type=float)
    parser.add_argument("--ram-mb", type=float)
    parser.add_argument("--cpu-logical", type=float)
    parser.add_argument("--local-node", help="id of the local node")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        nodes = json.loads(args.nodes_json)
        job = json.loads(args.job_json)
        if not isinstance(job, dict):
            raise ValueError("job-json must be a JSON object")
        overrides = {"model": args.model, "private": args.private,
                     "origin_node": args.origin_node,
                     "preferred_numa": args.preferred_numa,
                     "gpu_required": args.gpu_required,
                     "vram_mb": args.vram_mb, "ram_mb": args.ram_mb,
                     "cpu_logical": args.cpu_logical}
        job.update({k: v for k, v in overrides.items() if v is not None})
        plan = plan_placement(job, nodes, local_node_id=args.local_node)
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(plan, indent=2) if args.json else _format(plan))
    return 0 if plan["verdict"] == "placed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
