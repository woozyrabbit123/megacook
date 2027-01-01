"""Offline straggler-mitigation planner: speculative duplicates, safely.

Composes three existing shapes into one pure, offline plan (no I/O, no
network, no spend, nothing is executed):

* ``store.ranking()`` latency rows -- ``provider``/``id`` (or
  ``model="provider/id"``), ``p50_latency_seconds``,
  ``p95_latency_seconds`` and ``requests`` (sample count);
* ``remote_queue`` job/lease rows -- ``state="leased"`` plus
  ``lease={lease_id, lease_until_ts, ...}``, with ``elapsed_seconds``
  (or ``started_ts``) for how long the job has been running;
* routing candidates -- ``provider``/``id`` plus *proven-free* capacity:
  ``idle_slots``, ``available`` and ``quota_remaining``/``quota_cost``
  (a local candidate needs no quota proof: it is £0 by construction).

A job is a tail/straggler only when its timings are known and trusted
(enough samples, sane p50/p95) and it has run past both p95 and
``tail_factor`` x p50.  Unknown or malformed timings are never flagged.
A speculative copy is planned only onto proven-free idle capacity on a
different provider, only when the expected saving beats the minimum,
and only within the copy/quota budgets; idle slots are consumed as
copies are allocated (biggest saving first).  Private/local-only jobs
are only ever copied to a local candidate.

The cancel rule is first-finisher-wins and a live lease is *never*
killed: the loser is cancelled only after the winner has finished.
Output carries ids and counts only -- never prompts or payloads.

CLI: ``python -m megacook.straggler_mitigation_flow --json`` reads one
JSON object from stdin and writes the plan as JSON.  Malformed input
(including NaN/Infinity, duplicate keys, oversize) exits 2.
"""

from __future__ import annotations

import json
import math
import sys

MAX_JOBS = 1000
MAX_LATENCY_ROWS = 1000
MAX_CANDIDATES = 500
MAX_ID_LEN = 128
MAX_SECONDS = 7 * 86400.0
MAX_STDIN_BYTES = 1024 * 1024

_SKIP_REASONS = (
    "malformed", "unknown_timing", "not_tail", "not_live_lease",
    "already_copied", "no_proven_free_capacity", "saving_too_small",
    "capacity_exhausted",
)

_CANCEL_RULE = {
    "winner": "first_finisher",
    "if_original_finishes_first": "cancel_copy",
    "if_copy_finishes_first": "cancel_original",
    "cancel_timing": "only_after_winner_finishes",
    "kill_live_lease": False,
}


def _num(value, lo, hi):
    """Finite non-bool number in [lo, hi], else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    if not math.isfinite(value) or not lo <= value <= hi:
        return None
    return value


def _int(value, lo, hi):
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if lo <= value <= hi else None


def _id(value):
    if not isinstance(value, str) or not 1 <= len(value) <= MAX_ID_LEN:
        return None
    if value != value.strip() or any(ord(c) < 0x20 for c in value):
        return None
    return value


def _provider_model(row, id_is_model=True):
    """(provider, model_id) from provider/id/model fields, else (None, None)."""
    provider = _id(row.get("provider"))
    model = (_id(row.get("id")) if id_is_model else None) \
        or _id(row.get("model_id"))
    raw_model = _id(row.get("model"))
    if raw_model and "/" in raw_model:
        head, _, tail = raw_model.partition("/")
        if provider is None:
            provider = _id(head)
        if model is None and provider == head:
            model = _id(tail)
    elif model is None:
        model = raw_model
    return provider, model


def _timing(row, min_samples):
    """Trusted (p50, p95) from a latency-shaped row, else None.

    Unknown, non-finite, bool, inverted (p95 < p50) or under-sampled
    timings are untrusted and must never flag a job.
    """
    p50 = _num(row.get("p50_latency_seconds"), 0.0, MAX_SECONDS)
    p95 = _num(row.get("p95_latency_seconds"), 0.0, MAX_SECONDS)
    requests = _int(row.get("requests"), 0, 10 ** 9)
    if p50 is None or p95 is None or requests is None:
        return None
    if p50 <= 0 or p95 < p50 or requests < min_samples:
        return None
    return p50, p95


def _policy(raw):
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("policy must be an object")
    policy = {
        "tail_factor": _num(raw.get("tail_factor", 2.0), 1.0, 100.0),
        "min_samples": _int(raw.get("min_samples", 5), 1, 10000),
        "min_saving_seconds": _num(raw.get("min_saving_seconds", 5.0),
                                   0.0, MAX_SECONDS),
        "max_copies": _int(raw.get("max_copies", 32), 0, MAX_JOBS),
        "quota_budget": (None if raw.get("quota_budget") is None
                         else _int(raw.get("quota_budget"), 0, 100000)),
    }
    if any(v is None for k, v in policy.items() if k != "quota_budget"):
        raise ValueError("invalid policy")
    if "quota_budget" in raw and raw["quota_budget"] is not None \
            and policy["quota_budget"] is None:
        raise ValueError("invalid policy")
    return policy


def _is_private(job):
    # Safety gate: any truthy private/local-only marker pins the job local.
    return any(job.get(k) for k in ("private", "local_only",
                                    "private_local_only"))


def _is_local(candidate, provider):
    return provider == "local" or candidate.get("local_only") is True \
        or candidate.get("private") is True


def plan_stragglers(payload):
    """Return the speculative-duplicate plan for one snapshot. Pure/offline.

    Raises ValueError on a malformed top level; malformed entries inside
    otherwise-valid lists are skipped and counted, never fatal.
    """
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    now = _num(payload.get("now_ts"), 0.0, 4102444800.0)
    jobs, latency, candidates = (payload.get("jobs"), payload.get("latency"),
                                 payload.get("candidates"))
    if now is None or not isinstance(jobs, list) \
            or not isinstance(latency, list) \
            or not isinstance(candidates, list):
        raise ValueError("now_ts/jobs/latency/candidates required")
    if len(jobs) > MAX_JOBS or len(latency) > MAX_LATENCY_ROWS \
            or len(candidates) > MAX_CANDIDATES:
        raise ValueError("input over cap")
    policy = _policy(payload.get("policy"))
    skipped = {reason: 0 for reason in _SKIP_REASONS}

    timings = {}
    for row in latency:
        if not isinstance(row, dict):
            skipped["malformed"] += 1
            continue
        provider, model = _provider_model(row)
        timing = _timing(row, policy["min_samples"])
        if provider and model and timing:
            timings.setdefault((provider, model), timing)

    # Normalise candidates once; unproven capacity stays ineligible.
    cands = []
    seen_cands = set()
    for row in candidates:
        if not isinstance(row, dict):
            skipped["malformed"] += 1
            continue
        provider, model = _provider_model(row)
        idle = _int(row.get("idle_slots"), 0, 10000)
        quota_cost = _int(row.get("quota_cost", 1), 0, 100000)
        if not provider or not model or idle is None or quota_cost is None \
                or (provider, model) in seen_cands:
            # Duplicate candidate rows must not double-count idle slots.
            skipped["malformed"] += 1
            continue
        seen_cands.add((provider, model))
        local = _is_local(row, provider)
        quota_remaining = _int(row.get("quota_remaining"), 0, 10 ** 9)
        proven_free = idle >= 1 and row.get("available", True) is True and (
            local or (quota_remaining is not None
                      and quota_remaining >= quota_cost))
        # Present-but-malformed timing never falls back to the table.
        timing = _timing(row, policy["min_samples"]) if any(
            k in row for k in ("p50_latency_seconds", "p95_latency_seconds",
                               "requests")) else timings.get((provider, model))
        cands.append({
            "provider": provider, "model": model, "idle_slots": idle,
            "quota_cost": quota_cost, "local": local,
            "proven_free": proven_free, "timing": timing,
        })

    stragglers = []  # (job info, [(saving, candidate index)], had_capacity)
    seen_ids = set()
    for job in jobs:
        if not isinstance(job, dict) or _id(job.get("id")) is None:
            skipped["malformed"] += 1
            continue
        job_id = job["id"]
        if job_id in seen_ids:
            skipped["malformed"] += 1
            continue
        seen_ids.add(job_id)
        if job.get("speculative_copy_id"):
            skipped["already_copied"] += 1
            continue
        lease = job.get("lease")
        lease_until = _num(lease.get("lease_until_ts"), 0.0, 4102444800.0) \
            if isinstance(lease, dict) else None
        if job.get("state") != "leased" or not isinstance(lease, dict) \
                or _id(lease.get("lease_id")) is None \
                or lease_until is None or lease_until <= now:
            # Not provably running under a live lease: remote_queue's own
            # expiry/requeue owns it; duplicating could double-run it.
            skipped["not_live_lease"] += 1
            continue
        if "elapsed_seconds" in job:
            elapsed = _num(job.get("elapsed_seconds"), 0.0, MAX_SECONDS)
        else:
            started = _num(job.get("started_ts"), 0.0, 4102444800.0)
            elapsed = _num(now - started, 0.0, MAX_SECONDS) \
                if started is not None else None
        provider, model = _provider_model(job, id_is_model=False)
        timing = timings.get((provider, model)) if provider and model else None
        if elapsed is None or timing is None:
            skipped["unknown_timing"] += 1  # unknown timings never flagged
            continue
        p50, p95 = timing
        if not (elapsed > p95 and elapsed >= policy["tail_factor"] * p50):
            skipped["not_tail"] += 1
            continue
        # Expected original remainder for a job already in the tail:
        # at least the p95-p50 spread, and half its elapsed time so far.
        expected_remaining = max(p95 - p50, elapsed / 2.0)
        private = _is_private(job)
        options, had_capacity = [], False
        for idx, cand in enumerate(cands):
            if not cand["proven_free"] or cand["provider"] == provider:
                continue
            if private and not cand["local"]:
                continue
            if cand["timing"] is None:
                continue
            had_capacity = True
            saving = expected_remaining - cand["timing"][0]
            if saving >= policy["min_saving_seconds"]:
                options.append((saving, idx))
        stragglers.append(({
            "job_id": job_id, "elapsed": elapsed, "p50": p50, "p95": p95,
            "expected_remaining": expected_remaining, "private": private,
        }, options, had_capacity))

    # Greedy global allocation, biggest expected saving first; each job
    # gets at most one copy and idle slots / budgets are consumed.
    pairs = sorted(
        ((saving, info["job_id"], idx, info)
         for info, options, _ in stragglers for saving, idx in options),
        key=lambda p: (-p[0], p[1], p[2]))
    plans, planned_jobs = [], set()
    quota_total = 0
    for saving, job_id, idx, info in pairs:
        if job_id in planned_jobs or len(plans) >= policy["max_copies"]:
            continue
        cand = cands[idx]
        if cand["idle_slots"] < 1:
            continue
        if policy["quota_budget"] is not None \
                and quota_total + cand["quota_cost"] > policy["quota_budget"]:
            continue
        cand["idle_slots"] -= 1
        quota_total += cand["quota_cost"]
        planned_jobs.add(job_id)
        plans.append({
            "job_id": job_id,
            "action": "speculative_duplicate",
            "copy_provider": cand["provider"],
            "copy_model": cand["model"],
            "elapsed_seconds": round(info["elapsed"], 4),
            "p50_latency_seconds": round(info["p50"], 4),
            "p95_latency_seconds": round(info["p95"], 4),
            "tail_ratio": round(info["elapsed"] / info["p50"], 4),
            "expected_original_remaining_seconds":
                round(info["expected_remaining"], 4),
            "expected_copy_seconds": round(cand["timing"][0], 4),
            "expected_saving_seconds": round(saving, 4),
            "quota_cost": cand["quota_cost"],
            "private_local_only": info["private"],
            "kill_live_lease": False,
            "cancel_rule": dict(_CANCEL_RULE),
        })
    plans.sort(key=lambda p: (-p["expected_saving_seconds"], p["job_id"]))
    for info, options, had_capacity in stragglers:
        if info["job_id"] in planned_jobs:
            continue
        if options:
            skipped["capacity_exhausted"] += 1
        elif had_capacity:
            skipped["saving_too_small"] += 1
        else:
            skipped["no_proven_free_capacity"] += 1
    return {
        "ok": True,
        "plans": plans,
        "skipped": skipped,
        "counts": {
            "jobs": len(jobs),
            "stragglers": len(stragglers),
            "plans": len(plans),
            "quota_cost_total": quota_total,
        },
    }


def _strict_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate key")
        obj[key] = value
    return obj


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv != ["--json"]:
        print("usage: python -m megacook.straggler_mitigation_flow --json",
              file=sys.stderr)
        return 2
    try:
        stream = getattr(sys.stdin, "buffer", sys.stdin)
        raw = stream.read(MAX_STDIN_BYTES + 1)
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if len(raw) > MAX_STDIN_BYTES:
            raise ValueError("input over cap")
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=lambda name: (_ for _ in ()).throw(
                ValueError("non-JSON constant")))
        result = plan_stragglers(payload)
    except (ValueError, UnicodeDecodeError, RecursionError):
        print("error: malformed input", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
