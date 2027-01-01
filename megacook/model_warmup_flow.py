"""Model warmup/readiness sequence planner (offline plan only).

The local-model lane (:mod:`megacook.local_models`) can route to loopback
models and :mod:`megacook.resources` can size a tier from VRAM, but nothing
decided *which* models to load, in what order, what to evict to make room,
or when a freshly loaded model may receive routed traffic.  This module is
that planner.  It is pure and offline: it never loads a model, sends a
probe, touches the network or spends anything.  It returns a plan an
executor can follow step by step.

Invariants (fail closed):

- Unknown VRAM or an unknown model size never produces a load.  A resident
  model of unknown size that is pinned/in use is retained (it demonstrably
  fits) but blocks new loads, because free VRAM is then unknowable; an
  unprotected one is evicted so VRAM accounting becomes verifiable again.
- Pinned and in-use resident models are never evicted, even when they
  overcommit VRAM; unprotected residents are evicted only when the final
  footprint would not otherwise fit (idle residents that fit the leftover
  are retained), oldest ``last_used_at`` first.
- Load order is by demand (pinned first), backfilling smaller models that
  fit the remaining VRAM; a reserve is never spent on loads.
- Nothing is routable before its warmup probes pass: load/probe steps
  carry deterministic offline probe prompts (fixed public text, no user
  data) and a readiness gate.  A ``ready`` flag on a non-resident model
  is not trusted.
- Failed warmups consume a retry budget with exponential backoff; beyond
  the budget the model is quarantined until an expiry, after which one
  probationary attempt is planned.  Outcomes recorded during quarantine
  neither extend nor clear it.
- Cloud-indicating model ids are refused via ``local_models`` validation:
  this planner is for on-machine models only (£0, nothing leaves the rig).
"""
from __future__ import annotations

import math

from .local_models import validate_model_id
from .routing import TASK_CLASSES

MAX_MODELS = 256
MAX_SIZE_MB = 1 << 20  # 1 TiB, matching resources._MAX_VRAM_MB sanity bound
MAX_PROBES_PER_MODEL = 4
_PROBE_CLASSES = frozenset(TASK_CLASSES) | {"tool_calling"}

# Fixed, public, deterministic probe prompts.  ``expect_contains`` is a
# literal substring an executor checks; no model judges another model.
_PROBE_TEMPLATES = {
    "chat": ("Reply with exactly: OK", "OK", 8),
    "code": ("Write a Python function `def add(a, b):` that returns a + b. "
             "Reply with code only.", "def add", 64),
    "extraction": ('Extract the fields as JSON only: {"name": "Ada", "age": 36}. '
                   "Reply with the JSON object only.", '"name"', 64),
    "reasoning": ("What is 17 + 25? Reply with exactly the number.", "42", 16),
    "summarising": ("Summarise in one short sentence: The cat sat on the mat "
                    "all afternoon in the sun.", "cat", 48),
    "tool_calling": ("Call the get_weather tool for London. "
                     "Reply with the tool call only.", "get_weather", 64),
}
_GENERIC_PROBE = ("Reply with exactly: OK", "OK", 8)

_MODEL_KEYS = frozenset({
    "model_id", "size_mb", "overhead_mb", "demand", "pinned", "in_use",
    "resident", "ready", "failures", "retry_after", "quarantined_until",
    "last_used_at", "task_classes",
    # Tolerated so a record_warmup_outcome result can be fed back in.
    "action", "evict_recommended",
})


def _int(name, value, lo, hi):
    # Integral floats accepted (JSON numbers), bool/fractional refused.
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or (isinstance(value, float)
                and (not math.isfinite(value) or not value.is_integer())) \
            or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer between {lo} and {hi}, got {value!r}")
    return int(value)


def _num(name, value, lo, hi, *, exclusive_lo=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if value < lo or (exclusive_lo and value == lo) or value > hi:
        raise ValueError(f"{name} out of range, got {value!r}")
    return value


def _bool(name, value):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value


def _optional_time(name, value):
    return None if value is None else _num(name, value, 0, 2 ** 53)


def _validate_model(raw) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"model entries must be tables, got {raw!r}")
    unknown = set(raw) - _MODEL_KEYS
    if unknown:
        raise ValueError("model: unknown keys: " + ", ".join(sorted(unknown)))
    if "model_id" not in raw:
        raise ValueError("model entries need a model_id")
    mid = validate_model_id(raw["model_id"])
    if len(mid) > 256:
        raise ValueError(f"model id {mid!r} is too long")
    size = raw.get("size_mb")
    if size is not None:
        size = _int("size_mb", size, 1, MAX_SIZE_MB)
    classes = raw.get("task_classes", [])
    if not isinstance(classes, (list, tuple)) or len(classes) > len(_PROBE_CLASSES) \
            or any(not isinstance(c, str) or c not in _PROBE_CLASSES for c in classes):
        raise ValueError(f"task_classes must be known task classes, got {classes!r}")
    return {
        "model_id": mid,
        "size_mb": size,
        "overhead_mb": _int("overhead_mb", raw.get("overhead_mb", 0), 0, MAX_SIZE_MB),
        "demand": _num("demand", raw.get("demand", 0), 0, 1e9),
        "pinned": _bool("pinned", raw.get("pinned", False)),
        "in_use": _bool("in_use", raw.get("in_use", False)),
        "resident": _bool("resident", raw.get("resident", False)),
        "ready": _bool("ready", raw.get("ready", False)),
        "failures": _int("failures", raw.get("failures", 0), 0, 10000),
        "retry_after": _optional_time("retry_after", raw.get("retry_after")),
        "quarantined_until": _optional_time(
            "quarantined_until", raw.get("quarantined_until")),
        "last_used_at": _optional_time("last_used_at", raw.get("last_used_at")),
        "task_classes": list(classes),
    }


def probe_plan(task_classes=(), *, timeout_seconds=30) -> list:
    """Deterministic offline warmup probes for a model's task classes.

    Chat is always probed first (the cheapest liveness check), then the
    model's own classes in listed order, capped at
    ``MAX_PROBES_PER_MODEL``.  This only *describes* probes; sending them
    is an executor's job, through the existing gated local lane.
    """
    timeout = _num("timeout_seconds", timeout_seconds, 0, 600, exclusive_lo=True)
    if not isinstance(task_classes, (list, tuple)):
        raise ValueError(f"task_classes must be a list, got {task_classes!r}")
    ordered = ["chat"]
    for cls in task_classes:
        if not isinstance(cls, str) or cls not in _PROBE_CLASSES:
            raise ValueError(f"unknown task class {cls!r}")
        if cls not in ordered:
            ordered.append(cls)
    probes = []
    for cls in ordered[:MAX_PROBES_PER_MODEL]:
        prompt, expect, max_tokens = _PROBE_TEMPLATES.get(cls, _GENERIC_PROBE)
        probes.append({
            "id": f"{cls}-probe",
            "task_class": cls,
            "prompt": prompt,
            "expect_contains": expect,
            "max_tokens": max_tokens,
            "timeout_seconds": timeout,
        })
    return probes


def _protected(m) -> bool:
    return m["pinned"] or m["in_use"]


def _footprint(m):
    return None if m["size_mb"] is None else m["size_mb"] + m["overhead_mb"]


def plan_warmup(models, vram_mb, *, reserve_mb=512, now=0, retry_budget=2,
                probe_timeout_seconds=30) -> dict:
    """Plan load/evict/probe steps to warm the demanded models within VRAM.

    ``models`` is a list of dicts: ``model_id``, ``size_mb`` (None =
    unknown, fails closed), ``demand``, and optional ``overhead_mb``,
    ``pinned``, ``in_use``, ``resident``, ``ready``, ``failures``,
    ``retry_after``, ``quarantined_until``, ``last_used_at`` and
    ``task_classes``.  ``vram_mb`` may be None (unknown: no new loads).
    The returned plan is data only; nothing is executed.
    """
    if not isinstance(models, (list, tuple)) or len(models) > MAX_MODELS:
        raise ValueError(f"models must be a list of at most {MAX_MODELS} entries")
    if vram_mb is not None:
        vram_mb = _int("vram_mb", vram_mb, 0, MAX_SIZE_MB)
    reserve_mb = _int("reserve_mb", reserve_mb, 0, MAX_SIZE_MB)
    now = _num("now", now, 0, 2 ** 53)
    retry_budget = _int("retry_budget", retry_budget, 0, 100)
    probe_timeout_seconds = _num(
        "probe_timeout_seconds", probe_timeout_seconds, 0, 600, exclusive_lo=True)

    entries = [_validate_model(m) for m in models]
    ids = [m["model_id"] for m in entries]
    if len(set(ids)) != len(ids):
        raise ValueError("models contains duplicate model_id values")

    usable = None if vram_mb is None else max(0, vram_mb - reserve_mb)
    blocked, deferred, quarantined, evictions = [], [], [], []
    summary = {}

    def note(m, status, reason):
        summary[m["model_id"]] = {
            "status": status, "reasons": [reason],
            "routable_now": False, "routable_after_probe_pass": False,
        }

    candidates = []          # selectable for retention/load, priority-sorted later
    retained_protected = []  # resident pinned/in-use: always retained

    for m in entries:
        mid = m["model_id"]
        if m["in_use"] and not m["resident"]:
            blocked.append({"model_id": mid, "reason": "in_use_not_resident"})
            note(m, "blocked", "in_use_not_resident")
            continue
        q_until = m["quarantined_until"]
        budget_spent = m["failures"] > retry_budget
        if (q_until is not None and q_until > now) or (budget_spent and q_until is None):
            quarantined.append({"model_id": mid, "reason": "quarantined",
                                "retry_after": q_until})
            note(m, "quarantined", "quarantined")
            if m["resident"] and not _protected(m):
                evictions.append((m, "quarantined"))
            elif m["resident"]:
                m["_held"] = True  # retained, never routable/probed
                retained_protected.append(m)
            continue
        m["_probationary"] = budget_spent  # quarantine expired: one retry
        ready_resident = m["resident"] and m["ready"] and not m["_probationary"]
        if m["retry_after"] is not None and m["retry_after"] > now \
                and not ready_resident:
            deferred.append({"model_id": mid, "reason": "retry_backoff",
                             "retry_after": m["retry_after"]})
            note(m, "deferred", "retry_backoff")
            if m["resident"] and not _protected(m):
                evictions.append((m, "retry_backoff"))
            elif m["resident"]:
                m["_held"] = True
                retained_protected.append(m)
            continue
        if m["size_mb"] is None:
            if m["resident"] and _protected(m):
                retained_protected.append(m)
                note(m, "routable_now" if ready_resident else "probe_pending",
                     "unknown_size_retained_protected")
                summary[mid]["routable_now"] = ready_resident
                summary[mid]["routable_after_probe_pass"] = True
            elif m["resident"]:
                evictions.append((m, "unknown_size"))
                note(m, "evict", "unknown_size")
            else:
                blocked.append({"model_id": mid, "reason": "unknown_size"})
                note(m, "blocked", "unknown_size")
            continue
        if not m["resident"] and m["demand"] == 0 and not m["pinned"] \
                and not m["_probationary"]:
            deferred.append({"model_id": mid, "reason": "no_demand"})
            note(m, "deferred", "no_demand")
            continue
        if m["resident"] and _protected(m):
            retained_protected.append(m)
        else:
            candidates.append(m)

    unknown_resident_blocks_loads = any(
        m["resident"] and m["size_mb"] is None for m in retained_protected)

    # Priority: pinned first, then demand, resident before cold (cheaper),
    # smaller footprint, then id for determinism.
    def priority(m):
        return (0 if m["pinned"] else 1, -m["demand"],
                0 if m["resident"] else 1, _footprint(m), m["model_id"])

    planned_mb = sum(_footprint(m) for m in retained_protected
                     if _footprint(m) is not None)
    selected = list(retained_protected)
    for m in sorted(candidates, key=priority):
        mid, foot = m["model_id"], _footprint(m)
        if not m["resident"] and usable is None:
            blocked.append({"model_id": mid, "reason": "unknown_vram"})
            note(m, "blocked", "unknown_vram")
            continue
        if not m["resident"] and unknown_resident_blocks_loads:
            blocked.append({"model_id": mid, "reason": "unknown_resident_size"})
            note(m, "blocked", "unknown_resident_size")
            continue
        if usable is not None and planned_mb + foot > usable:
            if m["resident"]:
                evictions.append((m, "insufficient_vram"))
                note(m, "evict", "insufficient_vram")
            else:
                deferred.append({"model_id": mid, "reason": "insufficient_vram"})
                note(m, "deferred", "insufficient_vram")
            continue
        planned_mb += foot
        selected.append(m)

    # Steps: evictions first (free VRAM, oldest last-used first), then
    # warmup steps in priority order.  Loads are sequential by design:
    # parallel loads thrash disk and transient VRAM.
    steps = []
    evictions.sort(key=lambda pair: (
        pair[0]["last_used_at"] is None, pair[0]["last_used_at"] or 0,
        pair[0]["model_id"]))
    for m, reason in evictions:
        steps.append({"action": "evict", "model_id": m["model_id"],
                      "reason": reason, "size_mb": m["size_mb"]})

    routable_now, routable_after, load_order = [], [], []
    warm = [m for m in selected if not m.get("_held")
            and not (m["resident"] and m["ready"] and not m.get("_probationary"))]
    for m in sorted(warm, key=priority):
        action = "probe" if m["resident"] else "load"
        if action == "load":
            load_order.append(m["model_id"])
        reason = ("probationary_retry" if m.get("_probationary")
                  else "pinned" if m["pinned"]
                  else "resident_not_ready" if m["resident"] else "demand")
        steps.append({
            "action": action, "model_id": m["model_id"], "reason": reason,
            "size_mb": m["size_mb"], "footprint_mb": _footprint(m),
            "demand": m["demand"],
            "probes": probe_plan(m["task_classes"],
                                 timeout_seconds=probe_timeout_seconds),
            "gate": {"routable_before_probe_pass": False,
                     "requires_probe_pass": True},
        })
        note(m, "probe_pending", reason)
        summary[m["model_id"]]["routable_after_probe_pass"] = True
        routable_after.append(m["model_id"])

    for m in selected:
        if m["resident"] and m["ready"] and not m.get("_probationary") \
                and not m.get("_held"):
            routable_now.append(m["model_id"])
            if m["model_id"] not in summary:
                note(m, "routable_now", "resident_ready")
            summary[m["model_id"]].update(
                status="routable_now", routable_now=True,
                routable_after_probe_pass=True)
            if m["model_id"] not in routable_after:
                routable_after.append(m["model_id"])
    # Protected residents held back by quarantine/backoff stay retained but
    # keep their quarantined/deferred status and are never routable.
    retained = [m["model_id"] for m in selected]
    for m in retained_protected:
        if m["model_id"] not in retained:
            retained.append(m["model_id"])

    for i, step in enumerate(steps, 1):
        step["sequence"] = i
        # sequence first for readability of the plan as data
        steps[i - 1] = {"sequence": i,
                        **{k: v for k, v in step.items() if k != "sequence"}}

    free_mb = None if usable is None or unknown_resident_blocks_loads \
        else usable - planned_mb
    return {
        "schema_version": 1,
        "offline_plan_only": True,
        "executes": False,
        "vram_mb": vram_mb,
        "reserve_mb": reserve_mb,
        "usable_mb": usable,
        "planned_mb": planned_mb,
        "free_mb": free_mb,
        "overcommitted": usable is not None and planned_mb > usable,
        "steps": steps,
        "load_order": load_order,
        "evictions": [s["model_id"] for s in steps if s["action"] == "evict"],
        "retained": retained,
        "routable_now": routable_now,
        "routable_after_probe_pass": routable_after,
        "blocked": blocked,
        "deferred": deferred,
        "quarantined": quarantined,
        "models": summary,
    }


def is_routable(plan, model_id) -> bool:
    """Readiness gate: may routed traffic go to ``model_id`` right now?

    Only a retained, resident, probe-passed model qualifies.  Unknown
    model ids raise rather than silently answering either way.
    """
    if not isinstance(plan, dict) or not isinstance(plan.get("models"), dict) \
            or model_id not in plan["models"]:
        raise ValueError(f"model {model_id!r} is not in this plan")
    return bool(plan["models"][model_id].get("routable_now"))


def record_warmup_outcome(model, *, success, now, retry_budget=2,
                          backoff_base_seconds=30, backoff_cap_seconds=600,
                          quarantine_seconds=900) -> dict:
    """Fold one warmup attempt's outcome into the model's planner state.

    Success clears failures and marks the model resident+ready.  Failure
    increments consecutive failures: within ``retry_budget`` the model
    backs off exponentially; beyond it, it is quarantined until
    ``now + quarantine_seconds`` (then ``plan_warmup`` half-opens for one
    probationary attempt).  An outcome recorded while quarantine is still
    active changes nothing.  ``evict_recommended`` is never set for
    pinned/in-use models.
    """
    m = _validate_model(model)
    success = _bool("success", success)
    now = _num("now", now, 0, 2 ** 53)
    retry_budget = _int("retry_budget", retry_budget, 0, 100)
    base = _num("backoff_base_seconds", backoff_base_seconds, 0, 86400,
                exclusive_lo=True)
    cap = _num("backoff_cap_seconds", backoff_cap_seconds, 0, 86400,
               exclusive_lo=True)
    if cap < base:
        raise ValueError("backoff_cap_seconds must be >= backoff_base_seconds")
    quarantine_seconds = _num("quarantine_seconds", quarantine_seconds, 0,
                              30 * 86400, exclusive_lo=True)

    out = {k: m[k] for k in _MODEL_KEYS
           if k in m and k not in ("action", "evict_recommended")}
    if m["quarantined_until"] is not None and m["quarantined_until"] > now:
        out.update(action="remain_quarantined",
                   evict_recommended=not _protected(m))
        return out
    if success:
        out.update(failures=0, ready=True, resident=True, retry_after=None,
                   quarantined_until=None, action="routable",
                   evict_recommended=False)
        return out
    failures = m["failures"] + 1
    out.update(failures=failures, ready=False)
    if failures > retry_budget:
        out.update(quarantined_until=now + quarantine_seconds, retry_after=None,
                   action="quarantine", evict_recommended=not _protected(m))
    else:
        backoff = min(cap, base * 2 ** (failures - 1))
        out.update(quarantined_until=None, retry_after=now + backoff,
                   action="retry_later", evict_recommended=not _protected(m))
    return out
