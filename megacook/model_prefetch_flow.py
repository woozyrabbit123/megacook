"""Offline model prefetch / warmup schedule: preload before demand, £0.

Composes shapes megacook already has -- ``local_models`` model ids,
``resources`` VRAM/RAM figures (flat or the ``detect()`` gpu/memory shape),
``routing`` task classes and ``remote_queue`` job states -- into one
deterministic plan: which local models to evict and which to preload, in
what order, before a forecast demand window, without exceeding the VRAM
(or RAM) budget once headroom is reserved.

Planning only: nothing is downloaded, loaded, evicted or called.  The
operator (or a future executor) applies the steps to their local
llama.cpp/Ollama lane.  Fail closed throughout:

- pinned or in-use models are never evicted; neither are demanded,
  unknown-size or cloud-indicating models (their footprint/trust is not
  established, so the plan leaves them alone and flags them);
- a model whose size is unknown is excluded from preload and flagged,
  never guessed at;
- cloud-backed ids (``local_models.is_cloud_model_id``) are refused: a
  prefetch must never pull a remotely served model onto the schedule;
- unknown capacity means no preloads at all, not an optimistic guess;
- evictions are only committed when the preload they make room for
  actually fits afterwards -- no pointless evictions;
- malformed, boolean, NaN/inf, oversized or ambiguous input raises
  ``ValueError`` (CLI: exit 2) instead of producing a plan.

Input (JSON on stdin)::

    {"resources": {"vram_mb": 24000, "ram_mb": 64000},
     "options": {"headroom_mb": 1000},
     "models": [{"id": "coder-8b", "size_mb": 5000, "load_seconds": 20},
                {"id": "old-14b", "size_mb": 9000, "loaded": true,
                 "last_used_seconds_ago": 86400}],
     "demand": [{"model": "coder-8b", "expected_jobs": 10,
                 "starts_in_seconds": 600, "task_class": "code"}]}

``queue: {"jobs": [{"model": ..., "state": "pending"}]}`` (the
remote_queue shape) may supplement/replace ``demand``; pending and leased
jobs count as expected jobs starting now.

    python3 -m megacook.model_prefetch_flow --json < plan-input.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys

from .local_models import is_cloud_model_id, validate_model_id
from .routing import TASK_CLASSES

MAX_INPUT_CHARS = 1024 * 1024
MAX_MODELS = 256
MAX_DEMAND = 1024
MAX_QUEUE_JOBS = 4096
_MAX_MB = 1 << 24            # 16 TiB: beyond this a figure is lying
_MAX_MODEL_MB = 1 << 20      # 1 TiB, matching resources' VRAM sanity cap
_MAX_SECONDS = 7 * 86400
_JOB_STATES = ("pending", "leased", "done", "failed")

_TOP_KEYS = {"resources", "options", "models", "demand", "queue"}
_MODEL_KEYS = {"id", "size_mb", "vram_mb", "ram_mb", "loaded", "pinned",
               "in_use", "load_seconds", "last_used_seconds_ago"}
_DEMAND_KEYS = {"model", "expected_jobs", "jobs", "starts_in_seconds",
                "window_seconds", "priority", "task_class"}
_OPTION_KEYS = {"headroom_mb", "headroom_fraction", "min_expected_jobs",
                "load_bandwidth_mb_s", "load_overhead_seconds"}
_RESOURCE_KEYS = {"vram_mb", "ram_mb", "gpu", "memory"}
_GPU_KEYS = {"vendor", "name", "count", "vram_mb", "vram_source", "devices"}
_MEMORY_KEYS = {"total_mb", "available_mb", "swap_total_mb", "swap_free_mb",
                "cgroup_limit_mb", "effective_total_mb"}


def _check_keys(obj, allowed, where):
    if not isinstance(obj, dict):
        raise ValueError(f"{where} must be an object")
    unknown = set(obj) - allowed
    if unknown:
        raise ValueError(f"{where}: unknown keys: " + ", ".join(sorted(map(str, unknown))))


def _num(value, field, lo, hi, *, lo_exclusive=False):
    """A finite, non-bool number in range, or ValueError (fail closed)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field} must be finite, got {value!r}")
    if value > hi or (value <= lo if lo_exclusive else value < lo):
        raise ValueError(f"{field} must be {'above' if lo_exclusive else 'at least'} "
                         f"{lo} and at most {hi}, got {value!r}")
    return value


def _opt_num(obj, key, field, lo, hi, **kw):
    value = obj.get(key)
    return None if value is None else _num(value, field, lo, hi, **kw)


def _bool(obj, key, field):
    value = obj.get(key, False)
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be true or false")
    return value


def _capacities(resources):
    """(vram_mb, ram_mb) from flat figures or the resources.detect() shape."""
    if resources is None:
        resources = {}
    _check_keys(resources, _RESOURCE_KEYS, "resources")
    vram = _opt_num(resources, "vram_mb", "resources.vram_mb", 0, _MAX_MB)
    ram = _opt_num(resources, "ram_mb", "resources.ram_mb", 0, _MAX_MB)
    gpu = resources.get("gpu")
    if gpu is not None:
        _check_keys(gpu, _GPU_KEYS, "resources.gpu")
        nested = _opt_num(gpu, "vram_mb", "resources.gpu.vram_mb", 0, _MAX_MB)
        if vram is not None and nested is not None:
            raise ValueError("resources: vram_mb given both flat and under gpu")
        vram = nested if vram is None else vram
    memory = resources.get("memory")
    if memory is not None:
        _check_keys(memory, _MEMORY_KEYS, "resources.memory")
        figures = {k: _opt_num(memory, k, f"resources.memory.{k}", 0, _MAX_MB)
                   for k in _MEMORY_KEYS}
        # Available RAM is what a preload can actually claim; fall back to
        # the effective (cgroup-capped) total, then the host total.
        nested = next((figures[k] for k in
                       ("available_mb", "effective_total_mb", "total_mb")
                       if figures[k] is not None), None)
        if ram is not None and nested is not None:
            raise ValueError("resources: ram_mb given both flat and under memory")
        ram = nested if ram is None else ram
    return (vram or None), (ram or None)


def _options(raw):
    if raw is None:
        raw = {}
    _check_keys(raw, _OPTION_KEYS, "options")
    return {
        "headroom_mb": _opt_num(raw, "headroom_mb", "options.headroom_mb", 0, _MAX_MB),
        "headroom_fraction": _opt_num(raw, "headroom_fraction",
                                      "options.headroom_fraction", 0, 0.9) or 0,
        "min_expected_jobs": _opt_num(raw, "min_expected_jobs",
                                      "options.min_expected_jobs", 0, 1_000_000) or 0,
        "load_bandwidth_mb_s": _opt_num(raw, "load_bandwidth_mb_s",
                                        "options.load_bandwidth_mb_s", 0, 1_000_000,
                                        lo_exclusive=True) or 500,
        "load_overhead_seconds": _opt_num(raw, "load_overhead_seconds",
                                          "options.load_overhead_seconds",
                                          0, 3600),
    }


def _models(raw):
    if raw is None:
        raw = []
    if not isinstance(raw, list) or len(raw) > MAX_MODELS:
        raise ValueError(f"models must be an array of at most {MAX_MODELS} entries")
    models = {}
    for i, entry in enumerate(raw):
        _check_keys(entry, _MODEL_KEYS, f"models[{i}]")
        mid = entry.get("id")
        cloud = isinstance(mid, str) and is_cloud_model_id(mid) \
            and mid == mid.strip() and not any(c.isspace() for c in mid) \
            and "://" not in mid
        if not cloud:
            mid = validate_model_id(mid)  # raises on malformed ids
        if mid in models:
            raise ValueError(f"models: duplicate model id {mid!r}")
        models[mid] = {
            "id": mid,
            "cloud": cloud,
            "size_mb": _opt_num(entry, "size_mb", f"models[{i}].size_mb",
                                0, _MAX_MODEL_MB, lo_exclusive=True),
            "vram_mb": _opt_num(entry, "vram_mb", f"models[{i}].vram_mb",
                                0, _MAX_MODEL_MB, lo_exclusive=True),
            "ram_mb": _opt_num(entry, "ram_mb", f"models[{i}].ram_mb",
                               0, _MAX_MODEL_MB, lo_exclusive=True),
            "loaded": _bool(entry, "loaded", f"models[{i}].loaded"),
            "pinned": _bool(entry, "pinned", f"models[{i}].pinned"),
            "in_use": _bool(entry, "in_use", f"models[{i}].in_use"),
            "load_seconds": _opt_num(entry, "load_seconds",
                                     f"models[{i}].load_seconds",
                                     0, _MAX_SECONDS, lo_exclusive=True),
            "last_used_seconds_ago": _opt_num(
                entry, "last_used_seconds_ago",
                f"models[{i}].last_used_seconds_ago", 0, 365 * 86400),
        }
    return models


def _demand(raw, queue):
    """Aggregate forecast + queue jobs per model id."""
    if raw is None:
        raw = []
    if not isinstance(raw, list) or len(raw) > MAX_DEMAND:
        raise ValueError(f"demand must be an array of at most {MAX_DEMAND} entries")
    agg = {}

    def add(mid, jobs, starts, priority, task_class, window=None):
        slot = agg.setdefault(mid, {"model": mid, "expected_jobs": 0,
                                    "starts_in_seconds": starts,
                                    "window_seconds": window,
                                    "priority": priority, "task_classes": set()})
        slot["expected_jobs"] += jobs
        slot["starts_in_seconds"] = min(slot["starts_in_seconds"], starts)
        if window is not None:
            slot["window_seconds"] = window if slot["window_seconds"] is None \
                else min(slot["window_seconds"], window)
        slot["priority"] = max(slot["priority"], priority)
        if task_class:
            slot["task_classes"].add(task_class)

    for i, entry in enumerate(raw):
        _check_keys(entry, _DEMAND_KEYS, f"demand[{i}]")
        mid = entry.get("model")
        if not isinstance(mid, str) or not mid or mid != mid.strip() \
                or any(c.isspace() for c in mid):
            raise ValueError(f"demand[{i}].model must be a model id string")
        if "expected_jobs" in entry and "jobs" in entry:
            raise ValueError(f"demand[{i}]: give expected_jobs or jobs, not both")
        jobs = entry.get("expected_jobs", entry.get("jobs"))
        if jobs is None:
            raise ValueError(f"demand[{i}].expected_jobs is required")
        jobs = _num(jobs, f"demand[{i}].expected_jobs", 0, 1_000_000)
        starts = _opt_num(entry, "starts_in_seconds",
                          f"demand[{i}].starts_in_seconds", 0, _MAX_SECONDS) or 0
        window = _opt_num(entry, "window_seconds",
                          f"demand[{i}].window_seconds",
                          0, _MAX_SECONDS, lo_exclusive=True)
        priority = _opt_num(entry, "priority", f"demand[{i}].priority",
                            0, 1000, lo_exclusive=True) or 1
        task_class = entry.get("task_class")
        if task_class is not None and task_class not in TASK_CLASSES:
            raise ValueError(f"demand[{i}].task_class must be one of "
                             + ", ".join(TASK_CLASSES))
        add(mid, jobs, starts, priority, task_class, window)

    unmodelled = 0
    if queue is not None:
        _check_keys(queue, {"jobs"}, "queue")
        jobs = queue.get("jobs")
        if not isinstance(jobs, list) or len(jobs) > MAX_QUEUE_JOBS:
            raise ValueError(f"queue.jobs must be an array of at most "
                             f"{MAX_QUEUE_JOBS} entries")
        for i, job in enumerate(jobs):
            if not isinstance(job, dict):
                raise ValueError(f"queue.jobs[{i}] must be an object")
            state = job.get("state")
            if state not in _JOB_STATES:
                raise ValueError(f"queue.jobs[{i}].state must be one of "
                                 + ", ".join(_JOB_STATES))
            if state not in ("pending", "leased"):
                continue
            mid = job.get("model")
            if mid is None:
                unmodelled += 1
                continue
            if not isinstance(mid, str) or not mid or any(c.isspace() for c in mid):
                raise ValueError(f"queue.jobs[{i}].model must be a model id or null")
            add(mid, 1, 0, 1, None)
    return agg, unmodelled


def plan_prefetch(payload) -> dict:
    """Return the preload/evict plan for ``payload`` (see module docstring).

    Raises ValueError on any malformed input; never guesses a size, a
    capacity, or permission to evict a protected model.
    """
    _check_keys(payload, _TOP_KEYS, "input")
    vram_mb, ram_mb = _capacities(payload.get("resources"))
    opts = _options(payload.get("options"))
    models = _models(payload.get("models"))
    demand, unmodelled = _demand(payload.get("demand"), payload.get("queue"))

    flags, deferred = [], []

    def flag(model, code, detail):
        flags.append({"model": model, "code": code, "detail": detail})

    if unmodelled:
        flag(None, "unmodelled_queue_jobs",
             f"{unmodelled} pending/leased queue job(s) name no model; "
             "they cannot drive a prefetch")

    pool = "vram" if vram_mb else ("ram" if ram_mb else None)
    capacity_mb = vram_mb if pool == "vram" else ram_mb
    if pool is None:
        headroom_mb = budget_mb = None
        flag(None, "capacity_unknown",
             "neither VRAM nor RAM capacity is known; no preload is scheduled")
    else:
        headroom_mb = max(opts["headroom_mb"] if opts["headroom_mb"] is not None
                          else 512,
                          opts["headroom_fraction"] * capacity_mb)
        budget_mb = capacity_mb - headroom_mb
    ram_budget_mb = (ram_mb - headroom_mb
                     if ram_mb and headroom_mb is not None else None)
    if pool == "vram" and ram_mb is None:
        flag(None, "ram_capacity_unknown",
             "VRAM fit is checked but RAM capacity is unknown, so the RAM "
             "footprint of preloads is not verified")

    def footprint(model):
        """Primary-pool footprint, or None when the size is unknown."""
        if pool == "vram":
            return model["vram_mb"] or model["size_mb"]
        if pool == "ram":
            return model["ram_mb"] or model["size_mb"]
        return model["size_mb"] or model["vram_mb"] or model["ram_mb"]

    def ram_footprint(model):
        return model["ram_mb"] or model["size_mb"] or model["vram_mb"]

    for model in models.values():
        model["footprint_mb"] = footprint(model)
        model["ram_footprint_mb"] = ram_footprint(model)
        if model["cloud"]:
            flag(model["id"], "cloud_model_refused",
                 "id indicates a cloud-backed model; never prefetched or evicted")
        elif model["footprint_mb"] is None:
            flag(model["id"], "unknown_size",
                 "no size_mb/vram_mb/ram_mb for the capacity pool; "
                 "excluded from preload and eviction")

    demanded = {mid for mid, d in demand.items() if d["expected_jobs"] > 0}
    loaded = {mid for mid, m in models.items() if m["loaded"]}
    kept = sorted(mid for mid in loaded & demanded
                  if not models[mid]["cloud"]
                  and models[mid]["footprint_mb"] is not None)
    unknown_loaded = sorted(mid for mid in loaded
                            if models[mid]["footprint_mb"] is None
                            or models[mid]["cloud"])
    if unknown_loaded:
        flag(None, "unknown_loaded_footprint",
             "loaded model(s) with unknown/refused footprint are left in "
             "place and excluded from used_mb, which is a lower bound: "
             + ", ".join(unknown_loaded))

    def used(ids, key="footprint_mb"):
        return sum(models[mid][key] or 0 for mid in ids
                   if not models[mid]["cloud"])

    used_before = used(loaded)
    if budget_mb is not None and used_before > budget_mb:
        flag(None, "already_over_budget",
             f"loaded models already use {used_before} MB of the "
             f"{budget_mb} MB budget (headroom reserved)")

    # ---- classify demand -------------------------------------------------
    candidates = []
    for mid in sorted(demand):
        d = demand[mid]
        if mid not in models:
            flag(mid, "unknown_model",
                 "demand names a model absent from models; excluded")
            deferred.append({"model": mid, "reason": "unknown_model"})
            continue
        model = models[mid]
        if d["expected_jobs"] <= 0:
            deferred.append({"model": mid, "reason": "zero_demand"})
        elif model["cloud"]:
            deferred.append({"model": mid, "reason": "cloud_model_refused"})
        elif mid in loaded:
            continue  # kept (or flagged unknown-size); nothing to preload
        elif model["footprint_mb"] is None:
            deferred.append({"model": mid, "reason": "unknown_size"})
        elif d["expected_jobs"] < opts["min_expected_jobs"]:
            deferred.append({"model": mid,
                             "reason": "below_min_expected_jobs"})
        elif pool is None:
            deferred.append({"model": mid, "reason": "capacity_unknown"})
        else:
            candidates.append(d)

    # Value density first (jobs served per MB claimed), earliest deadline
    # and id as deterministic tie-breaks.
    candidates.sort(key=lambda d: (
        -(d["expected_jobs"] * d["priority"]) / models[d["model"]]["footprint_mb"],
        d["starts_in_seconds"], d["model"]))

    evicted, preloaded = [], []
    current = set(loaded)

    def evictable():
        rows = [models[mid] for mid in current
                if mid not in demanded and not models[mid]["cloud"]
                and not models[mid]["pinned"] and not models[mid]["in_use"]
                and models[mid]["footprint_mb"] is not None]
        # Longest-idle first (unknown recency last), then largest, then id.
        rows.sort(key=lambda m: (
            -(m["last_used_seconds_ago"]
              if m["last_used_seconds_ago"] is not None else -1),
            -m["footprint_mb"], m["id"]))
        return rows

    for d in candidates:
        mid = d["model"]
        model = models[mid]
        tentative = []
        trial = set(current)

        def fits(ids):
            if used(ids) + model["footprint_mb"] > budget_mb:
                return False
            if pool == "vram" and ram_budget_mb is not None \
                    and model["ram_footprint_mb"] is not None \
                    and used(ids, "ram_footprint_mb") \
                    + model["ram_footprint_mb"] > ram_budget_mb:
                return False
            return True

        while not fits(trial):
            options_left = [m for m in evictable() if m["id"] in trial]
            if not options_left:
                break
            victim = options_left[0]["id"]
            tentative.append(victim)
            trial.discard(victim)
        if fits(trial):
            for victim in tentative:
                evicted.append({"action": "evict", "model": victim,
                                "footprint_mb": models[victim]["footprint_mb"],
                                "reason": f"make_room_for:{mid}"})
            current = trial | {mid}
            preloaded.append(d)
        else:
            # Roll back: tentative evictions are simply never committed.
            reason = "insufficient_capacity"
            if pool == "vram" and ram_budget_mb is not None \
                    and used(trial) + model["footprint_mb"] <= budget_mb:
                reason = "insufficient_ram"
            deferred.append({"model": mid, "reason": reason})

    # ---- schedule preloads earliest-deadline-first, sequentially ---------
    overhead = opts["load_overhead_seconds"]
    overhead = 2 if overhead is None else overhead
    preloaded.sort(key=lambda d: (d["starts_in_seconds"], d["model"]))
    steps, clock, gross = [], 0, 0
    for d in preloaded:
        model = models[d["model"]]
        estimated = model["load_seconds"] is None
        load = model["load_seconds"] if not estimated else \
            model["footprint_mb"] / opts["load_bandwidth_mb_s"] + overhead
        ready = clock + load
        gross += load * min(1, d["expected_jobs"])
        steps.append({
            "action": "preload", "model": d["model"],
            "footprint_mb": model["footprint_mb"],
            "reason": "forecast_demand",
            "expected_jobs": d["expected_jobs"],
            "task_classes": sorted(d["task_classes"]),
            "load_seconds": load, "load_seconds_estimated": estimated,
            "start_offset_seconds": clock, "ready_at_seconds": ready,
            "deadline_seconds": d["starts_in_seconds"],
            "window_seconds": d["window_seconds"],
            "on_time": ready <= d["starts_in_seconds"],
            "lateness_seconds": max(0, ready - d["starts_in_seconds"]),
        })
        clock = ready
    steps = evicted + steps
    for i, step in enumerate(steps, 1):
        step_ordered = {"seq": i}
        step_ordered.update(step)
        steps[i - 1] = step_ordered

    used_after = used(current)
    return {
        "capacity": {
            "pool": pool, "capacity_mb": capacity_mb,
            "headroom_mb": headroom_mb, "budget_mb": budget_mb,
            "used_before_mb": used_before, "used_after_mb": used_after,
            "used_after_is_lower_bound": bool(unknown_loaded),
            "free_after_mb": (budget_mb - used_after
                              if budget_mb is not None else None),
            "ram_capacity_mb": ram_mb, "ram_budget_mb": ram_budget_mb,
            "ram_used_after_mb": used(current, "ram_footprint_mb"),
        },
        "steps": steps,
        "kept": kept,
        "loaded_after": sorted(current),
        "deferred": sorted(deferred, key=lambda r: r["model"]),
        "flags": sorted(flags, key=lambda f: (f["model"] or "", f["code"])),
        "saving": {
            "gross_seconds": gross, "warmup_seconds": clock,
            "models_preloaded": len(preloaded),
        },
        "assumptions": [
            "one cold load avoided per preloaded model per demand window; "
            "later jobs would have reused the loaded model anyway, so the "
            "saving is load_seconds x min(1, expected_jobs), not per job",
            "warmup shifts load latency before the window; it does not "
            "eliminate the load (warmup_seconds is spent up front)",
            "preloads run sequentially from now; evictions are instant",
            "footprint is vram_mb/size_mb in the VRAM pool, ram_mb/size_mb "
            "in the RAM pool; RAM footprint defaults to size_mb/vram_mb",
            "headroom is max(headroom_mb, headroom_fraction x capacity), "
            "defaulting to 512 MB, and is never planned into",
            "estimated load_seconds = footprint / load_bandwidth_mb_s "
            "(default 500) + load_overhead_seconds (default 2)",
        ],
    }


def _strict_loads(text):
    def no_dupes(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    def no_constant(name):
        raise ValueError(f"non-finite JSON constant {name} is refused")

    return json.loads(text, object_pairs_hook=no_dupes,
                      parse_constant=no_constant)


def _summary(plan) -> str:
    cap = plan["capacity"]
    lines = [f"pool={cap['pool']} budget_mb={cap['budget_mb']} "
             f"used_after_mb={cap['used_after_mb']} "
             f"free_after_mb={cap['free_after_mb']}"]
    for step in plan["steps"]:
        if step["action"] == "evict":
            lines.append(f"{step['seq']}. evict {step['model']} "
                         f"({step['footprint_mb']} MB, {step['reason']})")
        else:
            lines.append(f"{step['seq']}. preload {step['model']} "
                         f"({step['footprint_mb']} MB, ready at "
                         f"{step['ready_at_seconds']}s, deadline "
                         f"{step['deadline_seconds']}s, "
                         f"on_time={step['on_time']})")
    for row in plan["deferred"]:
        lines.append(f"deferred {row['model']}: {row['reason']}")
    for row in plan["flags"]:
        lines.append(f"flag {row['model']}: {row['code']} -- {row['detail']}")
    lines.append(f"saving: gross {plan['saving']['gross_seconds']}s of "
                 f"cold-load latency moved before the window "
                 f"(warmup {plan['saving']['warmup_seconds']}s)")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.model_prefetch_flow",
        description="Plan offline model preload/evict steps from JSON on stdin")
    parser.add_argument("--json", action="store_true",
                        help="print the plan as JSON (default: human summary)")
    args = parser.parse_args(argv)
    try:
        text = sys.stdin.read(MAX_INPUT_CHARS + 1)
        if len(text) > MAX_INPUT_CHARS:
            raise ValueError(f"input too large (over {MAX_INPUT_CHARS} chars)")
        if not text.strip():
            raise ValueError("empty input: expected a JSON object on stdin")
        plan = plan_prefetch(_strict_loads(text))
    except (ValueError, RecursionError) as exc:
        print(f"model_prefetch_flow: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True))
    else:
        print(_summary(plan), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
