"""Demand-response scheduling into cheap / low-carbon windows (offline, pure).

Why: megacook runs deferrable batch work on free capacity, but nothing decides
*when* that work should run.  Running everything immediately pays peak price
and peak carbon; shifting blindly misses deadlines.  This planner compares
running now (the baseline) against future power windows and shifts a job only
when a window is provably better and the job still finishes by its deadline.

Planner only: plain dicts in (``remote_queue``-shaped job rows plus tariff /
carbon windows), a JSON-serialisable plan out.  It never claims a lease, calls
a provider, touches network/disk, or spends anything.  Executing a plan still
goes through queue leases, sendguard, the kill switch and the spend wall.

Model:

* A job has ``duration_seconds``, ``energy_kwh`` and ``deadline_ts`` (epoch
  seconds); ``earliest_ts`` defaults to ``now``.  Slack is
  ``deadline - max(now, earliest) - duration``.
* A window has ``start_ts``/``end_ts``, ``price_per_kwh``,
  ``carbon_g_per_kwh`` and ``capacity_slots`` (one slot per shifted job).
  A job fits a window iff it can start at ``max(window start, earliest)``
  and finish by both the window end and its deadline.
* Windows are ranked by objective per kWh: ``price + carbon_value_per_kg *
  carbon_g / 1000`` (default carbon value 0.05 currency units/kg), then by
  price, carbon, start and id -- fully deterministic.  A shift must beat the
  run-now ``baseline`` objective by more than ``min_saving`` (per job, in
  currency units, applied to the objective saving).  Money and carbon savings
  versus baseline are reported separately, so a carbon-driven shift that
  costs money is visible rather than hidden.
* Allocation is greedy by least slack first (then deadline, then id), so the
  jobs with the least room to move get first pick of window capacity.  This
  is a heuristic, not a knapsack optimum; it is deterministic and bounded.

Safety rules, all fail-closed:

* Only an explicit ``deferrable is True`` job may shift.  Urgent jobs,
  private jobs (``private is True`` or ``trust == "private"`` -- local only),
  and live-leased jobs are never shifted; live leases are pinned, expired
  leases become pending again, mirroring ``remote_queue``.
* Window capacity is used only when proven free: ``free is True`` and
  ``paid is False`` (the £0 wall).  Paid or unmarked capacity is excluded.
* Unknown price, carbon or capacity excludes the window -- never assumed
  cheap, clean or roomy.  With no baseline, nothing shifts: savings that
  cannot be proven are not claimed.
* ``kill_switch_active=True`` plans no runs and no shifts (pinned leases are
  still reported); the planner can never override the kill switch.
* Malformed input raises :class:`DemandResponseError`: unknown keys,
  duplicate ids, booleans where numbers belong, NaN/Infinity, conflicting
  flags, overlapping eligible windows (which would double-count capacity).
  Nothing is coerced from strings.
"""
from __future__ import annotations

import math

MAX_JOBS = 10000
MAX_WINDOWS = 1000
MAX_SLOTS = 10000
MAX_TEXT = 256
MAX_TS = 1e12
MAX_DURATION = 7 * 24 * 3600.0
MAX_ENERGY_KWH = 1e6
MIN_PRICE = -10.0          # negative wholesale prices are real
MAX_PRICE = 100.0
MAX_CARBON = 10000.0       # g CO2e / kWh
MAX_CARBON_VALUE = 100.0   # currency units per kg CO2e
MAX_MIN_SAVING = 1e6

JOB_STATES = ("pending", "leased", "done", "failed")  # remote_queue.JOB_STATES
TRUSTS = ("public", "private")

_JOB_KEYS = frozenset({"id", "duration_seconds", "energy_kwh", "deadline_ts",
                       "earliest_ts", "deferrable", "urgent", "private",
                       "trust", "state", "lease"})
_LEASE_KEYS = frozenset({"lease_id", "node", "worker_id", "lease_until_ts",
                         "lease_until"})
_WINDOW_KEYS = frozenset({"id", "start_ts", "end_ts", "price_per_kwh",
                          "carbon_g_per_kwh", "capacity_slots", "free",
                          "paid", "local", "available"})
_BASELINE_KEYS = frozenset({"price_per_kwh", "carbon_g_per_kwh"})


class DemandResponseError(ValueError):
    """Input the planner refuses; planning fails closed, never guesses."""


def _fail(message):
    raise DemandResponseError(message)


def _check_keys(row, allowed, what):
    if not isinstance(row, dict):
        _fail(f"{what} must be a dict")
    unknown = set(row) - allowed
    if unknown:
        _fail(f"{what} has unknown keys: {sorted(map(str, unknown))}")


def _text(value, field):
    if not isinstance(value, str) or not value or len(value) > MAX_TEXT \
            or value != value.strip():
        _fail(f"{field} must be a non-empty string of <= {MAX_TEXT} chars")
    return value


def _number(value, field, *, minimum, maximum, exclusive_min=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a number")
    value = float(value)
    if not math.isfinite(value):
        _fail(f"{field} must be finite")
    if value > maximum or (value <= minimum if exclusive_min
                           else value < minimum):
        _fail(f"{field} is out of range")
    return value


def _count(value, field, maximum):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 0 <= value <= maximum:
        _fail(f"{field} must be an integer in [0, {maximum}]")
    return value


def _rows(value, field, maximum):
    if not isinstance(value, (list, tuple)) or len(value) > maximum:
        _fail(f"{field} must be a list of at most {maximum} rows")
    return list(value)


def _flag(row, name, what):
    value = row.get(name, False)
    if not isinstance(value, bool):
        _fail(f"{what}: {name} must be a boolean")
    return value


def _parse_baseline(baseline):
    if baseline is None:
        return None
    _check_keys(baseline, _BASELINE_KEYS, "baseline")
    if set(baseline) != _BASELINE_KEYS:
        _fail("baseline needs both price_per_kwh and carbon_g_per_kwh; "
              "a partial baseline proves no saving")
    return {
        "price_per_kwh": _number(baseline["price_per_kwh"],
                                 "baseline price_per_kwh",
                                 minimum=MIN_PRICE, maximum=MAX_PRICE),
        "carbon_g_per_kwh": _number(baseline["carbon_g_per_kwh"],
                                    "baseline carbon_g_per_kwh",
                                    minimum=0.0, maximum=MAX_CARBON),
    }


def _parse_windows(rows, now):
    windows, excluded, seen = [], [], set()
    for row in _rows(rows, "windows", MAX_WINDOWS):
        _check_keys(row, _WINDOW_KEYS, "window")
        wid = _text(row.get("id"), "window id")
        if wid in seen:
            _fail(f"duplicate window {wid!r}")
        seen.add(wid)
        if "start_ts" not in row or "end_ts" not in row:
            _fail(f"window {wid}: start_ts and end_ts are required")
        start = _number(row["start_ts"], f"window {wid} start_ts",
                        minimum=0.0, maximum=MAX_TS)
        end = _number(row["end_ts"], f"window {wid} end_ts",
                      minimum=0.0, maximum=MAX_TS)
        if end <= start:
            _fail(f"window {wid}: end_ts must be after start_ts")
        for flag in ("free", "paid", "local", "available"):
            if flag in row and not isinstance(row[flag], bool):
                _fail(f"window {wid}: {flag} must be a boolean")
        # Present-but-malformed values raise; absent values exclude the
        # window below (unknown is never assumed cheap/clean/roomy).
        price = carbon = None
        if "price_per_kwh" in row:
            price = _number(row["price_per_kwh"],
                            f"window {wid} price_per_kwh",
                            minimum=MIN_PRICE, maximum=MAX_PRICE)
        if "carbon_g_per_kwh" in row:
            carbon = _number(row["carbon_g_per_kwh"],
                             f"window {wid} carbon_g_per_kwh",
                             minimum=0.0, maximum=MAX_CARBON)
        slots = None
        if "capacity_slots" in row:
            slots = _count(row["capacity_slots"],
                           f"window {wid} capacity_slots", MAX_SLOTS)
        if row.get("paid") is True:
            reason = "paid_capacity"
        elif row.get("free") is not True or row.get("paid") is not False:
            reason = "not_proven_free"
        elif row.get("available", True) is not True:
            reason = "unavailable"
        elif price is None:
            reason = "unknown_price"
        elif carbon is None:
            reason = "unknown_carbon"
        elif slots is None:
            reason = "unknown_capacity"
        elif slots == 0:
            reason = "no_capacity"
        elif end <= now:
            reason = "expired_window"
        elif start <= now:
            # The current window is baseline territory; shifting means
            # starting strictly in the future.
            reason = "not_future_window"
        else:
            reason = None
        if reason:
            excluded.append({"id": wid, "reason": reason})
            continue
        windows.append({"id": wid, "start_ts": start, "end_ts": end,
                        "price_per_kwh": price, "carbon_g_per_kwh": carbon,
                        "capacity_slots": slots,
                        "remaining_slots": slots,
                        "local": row.get("local", False)})
    if sum(w["capacity_slots"] for w in windows) > MAX_SLOTS:
        _fail(f"total window capacity exceeds {MAX_SLOTS} slots")
    # Overlapping eligible windows would double-count the same capacity.
    ordered = sorted(windows, key=lambda w: (w["start_ts"], w["id"]))
    for prev, cur in zip(ordered, ordered[1:]):
        if cur["start_ts"] < prev["end_ts"]:
            _fail(f"windows {prev['id']!r} and {cur['id']!r} overlap; "
                  "capacity would be double-counted")
    return windows, excluded


def _parse_jobs(rows, now):
    jobs, seen = [], set()
    for index, row in enumerate(_rows(rows, "jobs", MAX_JOBS)):
        _check_keys(row, _JOB_KEYS, "job")
        jid = _text(row.get("id"), "job id")
        if jid in seen:
            _fail(f"duplicate job {jid!r}")
        seen.add(jid)
        for field in ("duration_seconds", "energy_kwh", "deadline_ts"):
            if field not in row:
                _fail(f"job {jid}: {field} is required (no assumed value)")
        state = row.get("state", "pending")
        if state not in JOB_STATES:
            _fail(f"job {jid}: unknown state {state!r}")
        trust = row.get("trust", "public")
        if trust not in TRUSTS:
            _fail(f"job {jid}: unknown trust {trust!r}")
        private = _flag(row, "private", f"job {jid}")
        if private and trust == "public" and "trust" in row:
            _fail(f"job {jid}: conflicting private/trust")
        deferrable = _flag(row, "deferrable", f"job {jid}")
        urgent = _flag(row, "urgent", f"job {jid}")
        if deferrable and urgent:
            _fail(f"job {jid}: conflicting deferrable/urgent")
        lease = row.get("lease")
        if lease is not None:
            _check_keys(lease, _LEASE_KEYS, f"job {jid} lease")
            _text(lease.get("lease_id"), f"job {jid} lease_id")
            _text(lease.get("node"), f"job {jid} lease node")
            if "lease_until" in lease:
                _text(lease["lease_until"], f"job {jid} lease_until")
            if "worker_id" in lease:
                _text(lease["worker_id"], f"job {jid} lease worker_id")
            if "lease_until_ts" not in lease:
                _fail(f"job {jid}: lease_until_ts is required to prove "
                      "liveness")
            _number(lease["lease_until_ts"], f"job {jid} lease_until_ts",
                    minimum=0.0, maximum=MAX_TS)
        if state == "leased" and lease is None:
            _fail(f"job {jid}: leased without a lease record")
        if state != "leased" and lease is not None:
            _fail(f"job {jid}: lease record on a {state} job")
        earliest = _number(row.get("earliest_ts", now),
                           f"job {jid} earliest_ts",
                           minimum=0.0, maximum=MAX_TS)
        jobs.append({
            "id": jid, "index": index, "state": state,
            "private": private or trust == "private",
            "deferrable": deferrable, "urgent": urgent,
            "duration_seconds": _number(
                row["duration_seconds"], f"job {jid} duration_seconds",
                minimum=0.0, maximum=MAX_DURATION, exclusive_min=True),
            "energy_kwh": _number(row["energy_kwh"],
                                  f"job {jid} energy_kwh",
                                  minimum=0.0, maximum=MAX_ENERGY_KWH,
                                  exclusive_min=True),
            "deadline_ts": _number(row["deadline_ts"],
                                   f"job {jid} deadline_ts",
                                   minimum=0.0, maximum=MAX_TS),
            "earliest_ts": earliest,
            "lease": lease,
        })
    return jobs


def _objective(price, carbon, carbon_value_per_kg):
    return price + carbon_value_per_kg * carbon / 1000.0


def plan_demand_response(jobs, windows, *, now, baseline=None,
                         kill_switch_active=False,
                         carbon_value_per_kg=0.05, min_saving=0.0):
    """Plan demand-response shifts.  Pure: inputs are never mutated.

    ``now`` (epoch seconds) and, for any shift to be planned, a ``baseline``
    of ``{"price_per_kwh": ..., "carbon_g_per_kwh": ...}`` for running now
    are required.  Returns shifted / run_now / deferred / pinned / skipped
    lists plus window usage, exclusions and savings totals.
    """
    if not isinstance(kill_switch_active, bool):
        _fail("kill_switch_active must be a boolean")
    now = _number(now, "now", minimum=0.0, maximum=MAX_TS)
    carbon_value_per_kg = _number(carbon_value_per_kg,
                                  "carbon_value_per_kg", minimum=0.0,
                                  maximum=MAX_CARBON_VALUE)
    min_saving = _number(min_saving, "min_saving", minimum=0.0,
                         maximum=MAX_MIN_SAVING)
    base = _parse_baseline(baseline)
    parsed_windows, excluded = _parse_windows(windows, now)
    parsed_jobs = _parse_jobs(jobs, now)

    for window in parsed_windows:
        window["objective_per_kwh"] = _objective(
            window["price_per_kwh"], window["carbon_g_per_kwh"],
            carbon_value_per_kg)
    ranked = sorted(parsed_windows,
                    key=lambda w: (w["objective_per_kwh"],
                                   w["price_per_kwh"],
                                   w["carbon_g_per_kwh"],
                                   w["start_ts"], w["id"]))
    base_objective = None if base is None else _objective(
        base["price_per_kwh"], base["carbon_g_per_kwh"],
        carbon_value_per_kg)

    pinned, skipped, pending = [], [], []
    for job in parsed_jobs:
        if job["state"] in ("done", "failed"):
            skipped.append({"job_id": job["id"],
                            "reason": f"terminal_{job['state']}"})
        elif job["state"] == "leased" \
                and float(job["lease"]["lease_until_ts"]) > now:
            pinned.append({"job_id": job["id"],
                           "node": job["lease"]["node"],
                           "lease_id": job["lease"]["lease_id"],
                           "private": job["private"]})
        else:
            # Pending, or an expired lease: pending again (remote_queue).
            job["ready_ts"] = max(now, job["earliest_ts"])
            job["slack_seconds"] = (job["deadline_ts"] - job["ready_ts"]
                                    - job["duration_seconds"])
            pending.append(job)

    def fits(job, window):
        start = max(window["start_ts"], job["earliest_ts"])
        finish = start + job["duration_seconds"]
        if finish <= window["end_ts"] and finish <= job["deadline_ts"]:
            return start, finish
        return None

    def better(job, window):
        saving = job["energy_kwh"] * (base_objective
                                      - window["objective_per_kwh"])
        return saving > min_saving, saving

    # Least slack first: jobs with the least room to move pick first.
    ordered = sorted(pending, key=lambda j: (j["slack_seconds"],
                                             j["deadline_ts"], j["id"]))
    shifted, run_now, deferred = [], [], []
    for job in ordered:
        entry = {"job_id": job["id"], "slack_seconds": job["slack_seconds"],
                 "deadline_ts": job["deadline_ts"],
                 "energy_kwh": job["energy_kwh"]}
        can_run_now = job["earliest_ts"] <= now

        def run(reason):
            run_now.append({**entry, "reason": reason,
                            "local_only": job["private"],
                            "start_ts": now,
                            "finish_ts": now + job["duration_seconds"],
                            "deadline_at_risk": job["slack_seconds"] < 0})

        def defer(reason):
            deferred.append({**entry, "reason": reason,
                             "local_only": job["private"]})

        if kill_switch_active:
            defer("kill_switch_active")
        elif job["private"]:
            # Private work is never shifted and runs local only.
            run("private_local_only") if can_run_now \
                else defer("private_awaiting_local")
        elif job["urgent"]:
            run("urgent") if can_run_now else defer("urgent_not_ready")
        elif not job["deferrable"]:
            run("not_deferrable") if can_run_now \
                else defer("not_deferrable_not_ready")
        elif job["slack_seconds"] < 0:
            # No window can rescue the deadline; run ASAP, flag the risk.
            run("deadline_unmeetable") if can_run_now \
                else defer("deadline_unmeetable")
        elif base is None:
            run("baseline_unknown") if can_run_now \
                else defer("baseline_unknown")
        else:
            feasible = [(w, fits(job, w)) for w in ranked]
            feasible = [(w, span) for w, span in feasible if span]
            improving = [(w, span, better(job, w)[1])
                         for w, span in feasible if better(job, w)[0]]
            chosen = next((item for item in improving
                           if item[0]["remaining_slots"] > 0), None)
            if chosen is None:
                if improving:
                    reason = "window_capacity_full"
                elif feasible:
                    reason = "no_better_window"
                else:
                    reason = "no_feasible_window"
                run(reason) if can_run_now else defer(reason)
                continue
            window, (start, finish), objective_saving = chosen
            window["remaining_slots"] -= 1
            shifted.append({
                **entry,
                "window_id": window["id"], "local": window["local"],
                "start_ts": start, "finish_ts": finish,
                "delay_seconds": start - now,
                "slack_after_seconds": job["deadline_ts"] - finish,
                "price_per_kwh": window["price_per_kwh"],
                "carbon_g_per_kwh": window["carbon_g_per_kwh"],
                "baseline_cost": job["energy_kwh"]
                * base["price_per_kwh"],
                "planned_cost": job["energy_kwh"]
                * window["price_per_kwh"],
                "money_saving": job["energy_kwh"]
                * (base["price_per_kwh"] - window["price_per_kwh"]),
                "baseline_carbon_g": job["energy_kwh"]
                * base["carbon_g_per_kwh"],
                "planned_carbon_g": job["energy_kwh"]
                * window["carbon_g_per_kwh"],
                "carbon_saving_g": job["energy_kwh"]
                * (base["carbon_g_per_kwh"]
                   - window["carbon_g_per_kwh"]),
                "objective_saving": objective_saving,
                "order": len(shifted),
            })

    by_index = {j["id"]: j["index"] for j in parsed_jobs}
    for rows in (run_now, deferred):
        rows.sort(key=lambda r: by_index[r["job_id"]])

    return {
        "shifted": shifted,
        "run_now": run_now,
        "deferred": deferred,
        "pinned": pinned,
        "skipped": skipped,
        "windows": [{
            "id": w["id"], "start_ts": w["start_ts"], "end_ts": w["end_ts"],
            "price_per_kwh": w["price_per_kwh"],
            "carbon_g_per_kwh": w["carbon_g_per_kwh"],
            "objective_per_kwh": w["objective_per_kwh"],
            "local": w["local"],
            "capacity_slots": w["capacity_slots"],
            "used_slots": w["capacity_slots"] - w["remaining_slots"],
            "remaining_slots": w["remaining_slots"],
        } for w in sorted(parsed_windows,
                          key=lambda w: (w["start_ts"], w["id"]))],
        "excluded_windows": excluded,
        "baseline": base,
        "kill_switch_active": kill_switch_active,
        "totals": {
            "shifted_jobs": len(shifted),
            "run_now_jobs": len(run_now),
            "deferred_jobs": len(deferred),
            "money_saving": sum(s["money_saving"] for s in shifted),
            "carbon_saving_g": sum(s["carbon_saving_g"] for s in shifted),
            "objective_saving": sum(s["objective_saving"]
                                    for s in shifted),
            "shifted_energy_kwh": sum(s["energy_kwh"] for s in shifted),
        },
    }
