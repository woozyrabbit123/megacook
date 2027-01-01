"""Optimal checkpoint interval planner (Young/Daly), pure and offline.

megacook checkpoints long worker jobs (:mod:`megacook.worker_checkpoint`)
but nothing chooses *how often*: too often and checkpoint cost eats the
job, too rarely and a dead owner/peer loses everything since the last
checkpoint.  This planner composes the shapes that already exist --
worker-checkpoint records (live = ``claimed``/``running``), heartbeat /
store failure history, and a resources/disk budget -- and recommends a
per-job-class interval:

* Young (1974): ``tau = sqrt(2 * C * M)`` for checkpoint cost ``C`` and
  mean time between failures ``M``.
* Daly (2006) restart-adjusted, when restart cost ``R`` is known:
  ``tau = sqrt(2 * C * (M + R)) - C``.
* Expected lost work per failure is ``tau / 2`` (failure uniformly likely
  inside an interval); total overhead fraction is ``C/tau + tau/(2M)``.
  The overhead curve samples multipliers of the optimum so an operator
  can see how flat/sharp the minimum is, and a supplied current interval
  is judged against it.

Honesty rules, in order:

* Unknown MTBF or checkpoint cost is reported ``unknown`` with a ``None``
  interval -- never guessed.  MTBF is derived from failure history only
  with >= 2 distinct failures (mean inter-failure gap); one failure, or
  several at the same instant, proves nothing about the rate.
* A live job's checkpoint is **never skipped**: ``skip_live_checkpoint``
  is always ``False``.  Unknown inputs mean "checkpoint now and
  measure"; a disk budget that cannot hold even one checkpoint per live
  job is reported ``exceeded`` and the checkpoint still happens.
* Disk caps frequency, not existence: a write budget
  (``write_budget_bytes_per_hour``) floors the interval, and a retained
  -bytes budget (``budget_bytes``, or ``free_bytes`` minus
  ``reserve_bytes``) reduces retained checkpoints per job (floor 1 for
  live jobs) before it touches the interval.

Executes nothing: no subprocess, network, file writes or worker control.
Linux, £0, safety gates untouched.

CLI (JSON object on stdin)::

    python3 -m megacook.checkpoint_interval_flow --json < plan.json

Exit 0 on a computed plan (including ``unknown`` recommendations), 2 on
invalid input.  Stdin is capped, duplicate keys / NaN / Infinity are
rejected, and bool is never accepted as a number.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

from .worker_checkpoint import ACTIVE_STATUSES, KNOWN_STATUSES

MAX_CLASSES = 1000
MAX_CHECKPOINTS = 10000
MAX_FAILURES = 10000
MAX_STDIN_BYTES = 1024 * 1024
_MAX_NAME_CHARS = 128
_MAX_ID_CHARS = 256
_MAX_SECONDS = 10 * 365.25 * 86400  # 10 years: beyond this a figure is lying
_MAX_COST_SECONDS = 7 * 86400
_MAX_BYTES = 10 ** 18
_MAX_LIVE_JOBS = 100000
_CURVE_MULTIPLIERS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0)
_FAILURE_KINDS = ("heartbeat", "store", "worker", "node", "other")
_TOP_KEYS = {"job_classes", "checkpoints", "failure_history", "mtbf_seconds",
             "disk", "resources", "min_interval_seconds", "max_interval_seconds"}
_CLASS_KEYS = {"name", "checkpoint_cost_seconds", "checkpoint_size_bytes",
               "mtbf_seconds", "restart_cost_seconds", "live_jobs",
               "current_interval_seconds", "retained_checkpoints",
               "min_interval_seconds", "max_interval_seconds"}
_DISK_KEYS = {"free_bytes", "budget_bytes", "reserve_bytes",
              "write_budget_bytes_per_hour"}


def _num(name, value, *, minimum, maximum, allow_none=False):
    """Finite non-bool number in range, else ValueError (fail closed).

    NaN is the hostile case: every comparison against it is False, so a
    NaN cost/MTBF would otherwise sail through range checks and produce
    a NaN interval that looks like a plan.
    """
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is out of range: {value!r}") from None
    if not math.isfinite(number) or number < minimum or number > maximum:
        raise ValueError(
            f"{name} must be between {minimum} and {maximum}, got {value!r}")
    return number


def _int(name, value, *, minimum, maximum, allow_none=False):
    number = _num(name, value, minimum=minimum, maximum=maximum,
                  allow_none=allow_none)
    if number is None:
        return None
    if not number.is_integer():
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(number)


def _name(value, what="name"):
    if (not isinstance(value, str) or not value.strip()
            or len(value) > _MAX_NAME_CHARS
            or any(ord(ch) < 32 for ch in value)):
        raise ValueError(f"{what} must be a short non-empty string, got {value!r}")
    return value


def _round(value):
    return None if value is None else round(float(value), 9)


def derive_mtbf(failure_history) -> dict:
    """MTBF from failure timestamps: mean gap, only if >= 2 distinct.

    Entries are epoch-second numbers or ``{"ts": ..., "kind":
    "heartbeat"|"store"|...}``.  Exact duplicate instants are one event.
    Fewer than two distinct failures -> ``mtbf_seconds`` is ``None``
    (unknown, never guessed from a single data point).
    """
    if failure_history is None:
        failure_history = []
    if isinstance(failure_history, (str, bytes)) or \
            not hasattr(failure_history, "__iter__"):
        raise ValueError("failure_history must be a list")
    stamps = []
    kinds = {}
    for entry in failure_history:
        if len(stamps) >= MAX_FAILURES:
            raise ValueError(f"too many failure_history entries (max {MAX_FAILURES})")
        if isinstance(entry, dict):
            unknown = set(entry) - {"ts", "at", "timestamp", "kind", "source"}
            if unknown:
                raise ValueError(f"unknown failure_history keys: {sorted(unknown)}")
            ts = next((entry[k] for k in ("ts", "at", "timestamp") if k in entry), None)
            kind = entry.get("kind", entry.get("source", "other"))
            if kind not in _FAILURE_KINDS:
                raise ValueError(f"failure kind must be one of {_FAILURE_KINDS}, got {kind!r}")
        else:
            ts, kind = entry, "other"
        stamps.append(_num("failure ts", ts, minimum=0, maximum=_MAX_SECONDS * 100))
        kinds[kind] = kinds.get(kind, 0) + 1
    distinct = sorted(set(stamps))
    if len(distinct) < 2:
        return {"mtbf_seconds": None, "source": "unknown",
                "failure_count": len(stamps), "distinct_failures": len(distinct),
                "kinds": kinds,
                "reason": "fewer than two distinct failures: MTBF unknown, not guessed"}
    gaps = [b - a for a, b in zip(distinct, distinct[1:])]
    return {"mtbf_seconds": _round(sum(gaps) / len(gaps)),
            "source": "failure_history", "failure_count": len(stamps),
            "distinct_failures": len(distinct), "kinds": kinds,
            "span_seconds": _round(distinct[-1] - distinct[0]),
            "min_gap_seconds": _round(min(gaps)),
            "max_gap_seconds": _round(max(gaps))}


def overhead_at(interval_seconds, *, checkpoint_cost_seconds, mtbf_seconds) -> dict:
    """Overhead of checkpointing every ``interval_seconds``."""
    interval = _num("interval_seconds", interval_seconds,
                    minimum=1e-9, maximum=_MAX_SECONDS)
    cost = _num("checkpoint_cost_seconds", checkpoint_cost_seconds,
                minimum=1e-9, maximum=_MAX_COST_SECONDS)
    mtbf = _num("mtbf_seconds", mtbf_seconds, minimum=1e-9, maximum=_MAX_SECONDS)
    ckpt = cost / interval
    failure = interval / (2 * mtbf)
    return {"interval_seconds": _round(interval),
            "checkpoint_overhead_fraction": _round(ckpt),
            "failure_overhead_fraction": _round(failure),
            "total_overhead_fraction": _round(ckpt + failure),
            "expected_lost_work_seconds_per_failure": _round(interval / 2)}


def _parse_checkpoints(raw):
    """worker_checkpoint-shaped records -> counts + live jobs per class."""
    if raw is None:
        return {"total": 0, "live": 0, "by_status": {}}, {}
    if not isinstance(raw, list) or len(raw) > MAX_CHECKPOINTS:
        raise ValueError(f"checkpoints must be a list of at most {MAX_CHECKPOINTS}")
    by_status, live_by_class = {}, {}
    for cp in raw:
        if not isinstance(cp, dict):
            raise ValueError(f"checkpoint must be an object, got {cp!r}")
        if type(cp.get("version", 1)) is not int or cp.get("version", 1) != 1:
            raise ValueError(f"unsupported checkpoint version {cp.get('version')!r}")
        job_id = cp.get("job_id")
        if not isinstance(job_id, str) or not job_id or len(job_id) > _MAX_ID_CHARS:
            raise ValueError(f"checkpoint job_id must be a short string, got {job_id!r}")
        status = cp.get("status")
        if status not in KNOWN_STATUSES and status != "corrupt":
            raise ValueError(f"unknown checkpoint status {status!r}")
        for field in ("created_at", "updated_at", "heartbeat_at"):
            if field in cp:
                _num(f"checkpoint {field}", cp[field], minimum=0,
                     maximum=_MAX_SECONDS * 100)
        for field in ("steps", "attempt_index", "resume_count"):
            if field in cp:
                _int(f"checkpoint {field}", cp[field], minimum=0, maximum=10 ** 12)
        by_status[status] = by_status.get(status, 0) + 1
        if status in ACTIVE_STATUSES:
            raw_cls = cp.get("job_class") or cp.get("model") or "default"
            if not isinstance(raw_cls, str):
                raise ValueError(f"checkpoint job_class must be a string, got {raw_cls!r}")
            # Real model names can exceed the class-name cap: derive a
            # bounded label instead of failing the whole plan.
            cls = "".join(ch for ch in raw_cls if ord(ch) >= 32).strip()[:_MAX_NAME_CHARS] or "default"
            live_by_class[cls] = live_by_class.get(cls, 0) + 1
    summary = {"total": len(raw),
               "live": sum(by_status.get(s, 0) for s in ACTIVE_STATUSES),
               "by_status": by_status}
    return summary, live_by_class


def _parse_disk(payload):
    """Disk budget from ``disk`` or a resources-shaped dict's disk fields."""
    if "resources" in payload and not isinstance(payload["resources"], dict):
        raise ValueError("resources must be an object")
    raw = payload.get("disk")
    if raw is None and isinstance(payload.get("resources"), dict):
        res = payload["resources"]
        raw = res.get("disk") if isinstance(res.get("disk"), dict) else {
            k: res[k] for k in _DISK_KEYS if k in res} or None
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - _DISK_KEYS:
        raise ValueError(f"disk must be an object with keys in {sorted(_DISK_KEYS)}")
    disk = {k: _int(f"disk {k}", raw.get(k), minimum=0, maximum=_MAX_BYTES,
                    allow_none=True) for k in _DISK_KEYS}
    usable = disk["budget_bytes"]
    if disk["free_bytes"] is not None:
        free_usable = max(0, disk["free_bytes"] - (disk["reserve_bytes"] or 0))
        usable = free_usable if usable is None else min(usable, free_usable)
    disk["usable_bytes"] = usable
    return disk


def _parse_classes(payload, live_by_class):
    raw = payload.get("job_classes")
    if raw is None:
        # Compose from checkpoints alone: one class per live grouping,
        # cost unknown (reported, not guessed).
        raw = [{"name": name} for name in sorted(live_by_class)]
    if not isinstance(raw, list) or len(raw) > MAX_CLASSES:
        raise ValueError(f"job_classes must be a list of at most {MAX_CLASSES}")
    if not raw:
        raise ValueError("no job_classes and no live checkpoints to plan for")
    classes, seen = [], set()
    for entry in raw:
        if not isinstance(entry, dict) or set(entry) - _CLASS_KEYS:
            raise ValueError(
                f"job class must be an object with keys in {sorted(_CLASS_KEYS)}, "
                f"got {entry!r}")
        name = _name(entry.get("name"), "job class name")
        if name in seen:
            raise ValueError(f"duplicate job class name: {name!r}")
        seen.add(name)
        cls = {
            "name": name,
            "checkpoint_cost_seconds": _num(
                "checkpoint_cost_seconds", entry.get("checkpoint_cost_seconds"),
                minimum=1e-9, maximum=_MAX_COST_SECONDS, allow_none=True),
            "checkpoint_size_bytes": _int(
                "checkpoint_size_bytes", entry.get("checkpoint_size_bytes"),
                minimum=1, maximum=_MAX_BYTES, allow_none=True),
            "mtbf_seconds": _num("mtbf_seconds", entry.get("mtbf_seconds"),
                                 minimum=1e-9, maximum=_MAX_SECONDS, allow_none=True),
            "restart_cost_seconds": _num(
                "restart_cost_seconds", entry.get("restart_cost_seconds"),
                minimum=0, maximum=_MAX_COST_SECONDS, allow_none=True),
            "current_interval_seconds": _num(
                "current_interval_seconds", entry.get("current_interval_seconds"),
                minimum=1e-9, maximum=_MAX_SECONDS, allow_none=True),
            "retained_checkpoints": _int(
                "retained_checkpoints", entry.get("retained_checkpoints", 1),
                minimum=1, maximum=10000),
            "min_interval_seconds": _num(
                "min_interval_seconds", entry.get("min_interval_seconds"),
                minimum=1e-9, maximum=_MAX_SECONDS, allow_none=True),
            "max_interval_seconds": _num(
                "max_interval_seconds", entry.get("max_interval_seconds"),
                minimum=1e-9, maximum=_MAX_SECONDS, allow_none=True),
            "live_jobs_explicit": _int("live_jobs", entry.get("live_jobs"),
                                       minimum=0, maximum=_MAX_LIVE_JOBS,
                                       allow_none=True),
        }
        if cls["min_interval_seconds"] and cls["max_interval_seconds"] and \
                cls["min_interval_seconds"] > cls["max_interval_seconds"]:
            raise ValueError(f"min_interval exceeds max_interval for class {name!r}")
        # Explicit count and live checkpoints describe the same fleet;
        # take the larger rather than double-counting or dropping live jobs.
        cls["live_jobs"] = max(cls["live_jobs_explicit"] or 0,
                               live_by_class.get(name, 0))
        cls["live_checkpoints"] = live_by_class.get(name, 0)
        classes.append(cls)
    return classes


def plan_checkpoint_intervals(payload) -> dict:
    """Recommend a checkpoint interval per job class.  See module docstring."""
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    if set(payload) - _TOP_KEYS:
        raise ValueError(f"unknown top-level keys: {sorted(set(payload) - _TOP_KEYS)}")
    global_min = _num("min_interval_seconds", payload.get("min_interval_seconds"),
                      minimum=1e-9, maximum=_MAX_SECONDS, allow_none=True)
    global_max = _num("max_interval_seconds", payload.get("max_interval_seconds"),
                      minimum=1e-9, maximum=_MAX_SECONDS, allow_none=True)
    if global_min and global_max and global_min > global_max:
        raise ValueError("min_interval_seconds exceeds max_interval_seconds")
    explicit_mtbf = _num("mtbf_seconds", payload.get("mtbf_seconds"),
                         minimum=1e-9, maximum=_MAX_SECONDS, allow_none=True)
    derived = derive_mtbf(payload.get("failure_history"))
    if explicit_mtbf is not None:
        mtbf = {**derived, "mtbf_seconds": _round(explicit_mtbf),
                "source": "explicit",
                "derived_mtbf_seconds": derived["mtbf_seconds"]}
    else:
        mtbf = derived
    checkpoints, live_by_class = _parse_checkpoints(payload.get("checkpoints"))
    classes = _parse_classes(payload, live_by_class)
    disk = _parse_disk(payload)

    recommendations = []
    disk_status = "ok" if disk else "unknown"
    # Disk budgets are shared: one round of checkpoints across all live
    # classes costs sum(size*live); giving every class the full budget
    # would double-spend it.  The write-budget floor is therefore common
    # to all classes, and retained bytes are scaled down together.
    round_bytes = sum(c["checkpoint_size_bytes"] * c["live_jobs"] for c in classes
                      if c["checkpoint_size_bytes"] and c["live_jobs"])
    desired_retained_bytes = sum(
        c["checkpoint_size_bytes"] * c["retained_checkpoints"] * c["live_jobs"]
        for c in classes if c["checkpoint_size_bytes"] and c["live_jobs"])
    write_floor = None
    if disk and disk["write_budget_bytes_per_hour"] is not None and round_bytes:
        if disk["write_budget_bytes_per_hour"] == 0:
            disk_status = "exceeded"  # no write budget, yet live jobs checkpoint
        else:
            write_floor = round_bytes * 3600 / disk["write_budget_bytes_per_hour"]
    for cls in classes:
        unknown, clamped = [], []
        cost = cls["checkpoint_cost_seconds"]
        if cost is None:
            unknown.append("checkpoint_cost_seconds")
        class_mtbf = cls["mtbf_seconds"]
        mtbf_source = "job_class" if class_mtbf is not None else mtbf["source"]
        effective_mtbf = class_mtbf if class_mtbf is not None else mtbf["mtbf_seconds"]
        if effective_mtbf is None:
            unknown.append("mtbf")
        size = cls["checkpoint_size_bytes"]
        if disk and size is None and cls["live_jobs"]:
            unknown.append("checkpoint_size_bytes")

        young = daly = recommended = None
        curve, current, overhead = [], None, None
        if cost is not None and effective_mtbf is not None:
            young = math.sqrt(2 * cost * effective_mtbf)
            if cls["restart_cost_seconds"] is not None:
                daly = max(1e-9, math.sqrt(
                    2 * cost * (effective_mtbf + cls["restart_cost_seconds"])) - cost)
            recommended = daly if daly is not None else young
            overhead = overhead_at(recommended, checkpoint_cost_seconds=cost,
                                   mtbf_seconds=effective_mtbf)
            curve = [{"multiplier": m, **overhead_at(
                recommended * m, checkpoint_cost_seconds=cost,
                mtbf_seconds=effective_mtbf)} for m in _CURVE_MULTIPLIERS]
            if cls["current_interval_seconds"] is not None:
                current = overhead_at(cls["current_interval_seconds"],
                                      checkpoint_cost_seconds=cost,
                                      mtbf_seconds=effective_mtbf)
                ratio = cls["current_interval_seconds"] / recommended
                current["verdict"] = ("near_optimal" if 0.75 <= ratio <= 1.33
                                      else "too_frequent" if ratio < 0.75
                                      else "too_rare")

        # Disk write budget floors frequency; it never cancels a checkpoint.
        disk_floor = write_floor if (size and cls["live_jobs"]) else None
        if disk_floor is not None:
            if recommended is not None and recommended < disk_floor:
                recommended = disk_floor
                clamped.append("disk_write_budget")
                overhead = overhead_at(recommended, checkpoint_cost_seconds=cost,
                                       mtbf_seconds=effective_mtbf)
        # Retained-bytes budget shrinks retention (floor 1/live job) first.
        retained = cls["retained_checkpoints"]
        footprint = size * retained * cls["live_jobs"] if size else None
        if disk and disk["usable_bytes"] is not None and size and cls["live_jobs"]:
            if desired_retained_bytes > disk["usable_bytes"]:
                share = disk["usable_bytes"] * footprint / desired_retained_bytes
                retained = max(1, int(share // (size * cls["live_jobs"])))
                if round_bytes > disk["usable_bytes"]:
                    disk_status = "exceeded"
                elif disk_status == "ok":
                    disk_status = "retention_reduced"
                footprint = size * retained * cls["live_jobs"]

        lo = max([v for v in (global_min, cls["min_interval_seconds"]) if v],
                 default=None)
        hi = min([v for v in (global_max, cls["max_interval_seconds"]) if v],
                 default=None)
        if lo and hi and lo > hi:
            raise ValueError(f"min_interval exceeds max_interval for class {cls['name']!r}")
        if recommended is not None and lo and recommended < lo:
            recommended, clamped = lo, clamped + ["min_interval"]
        if recommended is not None and hi and recommended > hi:
            if "disk_write_budget" in clamped:
                clamped.append("exceeds_max_interval_for_disk")
            else:
                recommended, clamped = hi, clamped + ["max_interval"]
        if recommended is not None and cost is not None and effective_mtbf is not None:
            overhead = overhead_at(recommended, checkpoint_cost_seconds=cost,
                                   mtbf_seconds=effective_mtbf)

        if cls["live_jobs"] == 0:
            action = "no_live_checkpoint"
        elif recommended is None:
            action = "checkpoint_now_and_measure"
        else:
            action = "checkpoint_on_interval"
        recommendations.append({
            "name": cls["name"],
            "status": "ok" if recommended is not None else "unknown",
            "live_jobs": cls["live_jobs"],
            "live_checkpoints": cls["live_checkpoints"],
            "checkpoint_cost_seconds": _round(cost),
            "checkpoint_size_bytes": size,
            "mtbf_seconds": _round(effective_mtbf),
            "mtbf_source": mtbf_source,
            "restart_cost_seconds": _round(cls["restart_cost_seconds"]),
            "young_interval_seconds": _round(young),
            "daly_interval_seconds": _round(daly),
            "recommended_interval_seconds": _round(recommended),
            "expected_lost_work_seconds_per_failure":
                overhead["expected_lost_work_seconds_per_failure"] if overhead else None,
            "checkpoint_overhead_fraction":
                overhead["checkpoint_overhead_fraction"] if overhead else None,
            "failure_overhead_fraction":
                overhead["failure_overhead_fraction"] if overhead else None,
            "total_overhead_fraction":
                overhead["total_overhead_fraction"] if overhead else None,
            "overhead_curve": curve,
            "current": current,
            "disk_interval_floor_seconds": _round(disk_floor),
            "retained_checkpoints": cls["retained_checkpoints"],
            "retained_checkpoints_recommended": retained,
            "retained_footprint_bytes": footprint,
            "clamped_by": clamped,
            "unknown": unknown,
            "checkpoint_action": action,
            "skip_live_checkpoint": False,
        })

    return {
        "mtbf": mtbf,
        "checkpoints": checkpoints,
        "disk": ({**disk, "status": disk_status} if disk
                 else {"status": "unknown"}),
        "recommendations": recommendations,
        "live_jobs_total": sum(r["live_jobs"] for r in recommendations),
        "unknown_classes": [r["name"] for r in recommendations
                            if r["status"] == "unknown"],
    }


def _strict_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_constant(value):
    raise ValueError(f"non-finite JSON constant: {value}")


def main(argv=None, stdin=None, stdout=None, stderr=None) -> int:
    parser = argparse.ArgumentParser(
        prog="megacook.checkpoint_interval_flow",
        description="Optimal checkpoint interval planner (JSON on stdin).")
    parser.add_argument("--json", action="store_true",
                        help="emit the plan as JSON (default human summary)")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse errors -> exit 2, help -> 0
        return int(exc.code or 0)
    stdin = sys.stdin if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    stderr = sys.stderr if stderr is None else stderr
    try:
        raw = stdin.read(MAX_STDIN_BYTES + 1)
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        if len(raw.encode("utf-8", "surrogatepass")) > MAX_STDIN_BYTES:
            raise ValueError(f"stdin exceeds {MAX_STDIN_BYTES} bytes")
        payload = json.loads(raw, object_pairs_hook=_strict_object,
                             parse_constant=_reject_constant)
        plan = plan_checkpoint_intervals(payload)
    except (ValueError, RecursionError, UnicodeDecodeError) as exc:
        print(f"error: {exc}", file=stderr)
        return 2
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False),
              file=stdout)
    else:
        for r in plan["recommendations"]:
            interval = r["recommended_interval_seconds"]
            print(f"{r['name']}: {r['status']} interval="
                  f"{interval if interval is not None else 'unknown'}s "
                  f"live={r['live_jobs']} action={r['checkpoint_action']}",
                  file=stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
