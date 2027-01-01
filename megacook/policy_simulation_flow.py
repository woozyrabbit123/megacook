"""Offline what-if simulator: replay ledger job shapes vs routing policies.

The store ledger (``Store.provider_ledger`` / ranking rows) says what
*actually* happened: how many jobs ran, at what latency, burning how much
quota, at what measured quality.  This module answers the offline
counterfactual: *had those same jobs been routed by a different policy --
fastest, cheapest-quota, highest-quality, or round-robin -- what would the
latency / quota / quality totals have been?*  It is a pure function over
plain-dict shapes; it makes no calls, reads no clock, spends nothing, and
can never admit a model to real routing.

Input shapes (ids and counts only; unknown row fields such as prompts are
ignored and never echoed):

- jobs: ``{"id", "task"/"task_class", "count"/"requests",
  "latency_seconds"/"mean_latency_seconds", "quota_used", "quality",
  "private"}`` -- one row per job or per ledger aggregate (``count`` is the
  aggregate weight).  ``quota_used`` is quota units per job (default 1).
- candidates: ``{"id" ("provider/model"), "proven_free"/"free",
  "cost_class", "private_safe"/"local_only", "mean_latency_seconds",
  "quota_cost" (units per job, default 1), "quota_remaining",
  "quality", "samples", "task_classes"}``.

Safety invariants (fail closed, mirroring the router's gates):

- A candidate is an alternative only when *proven free*: explicit
  ``proven_free``/``free`` true (or a free ``cost_class``), no paid/unknown
  contradiction, and -- when the id names a provider -- the real
  ``config.check_free`` allowlist must accept it (extra lanes must be
  declared via ``extra_providers``; a paid provider stays refused even
  then).  Unproven candidates receive zero simulated jobs under every
  policy.
- Private jobs stay local-only under every policy: only candidates with
  explicit ``private_safe``/``local_only`` true may take them.
- A candidate's ``task_classes``, when present, restricts it exactly like
  ``routing.provider_allows``; ``quota_remaining``, when present, is a hard
  cap that spills over to the next candidate (or to no-alternative).
- Jobs with no proven-free alternative are counted honestly per policy
  (weighted count plus job ids) and excluded from that policy's deltas:
  deltas compare simulated vs actual over the *same* simulated subset,
  paired per metric, never claiming savings on jobs the policy could not
  have served.
- Claimed quality with zero samples is untrusted: it cannot win
  highest-quality and does not enter quality means.
- Deterministic: ties break by candidate id; round-robin rotates in id
  order.  Input order cannot change the result.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys

from .config import ConfigError, check_free

POLICIES = ("fastest", "cheapest-quota", "highest-quality", "round-robin")

MAX_JOB_ROWS = 10_000
MAX_CANDIDATES = 500
MAX_TOTAL_JOBS = 1_000_000
MAX_COUNT_PER_ROW = 1_000_000
MAX_LATENCY_SECONDS = 86_400.0
MAX_QUOTA = 1e12
MAX_STDIN_BYTES = 2 * 1024 * 1024
MAX_NO_ALTERNATIVE_IDS = 100

_FREE_WORDS = {"free", "proven_free", "proven-free", "zero_cost", "zero-cost"}
_PAID_WORDS = {"paid", "metered", "billed", "payg", "pay_as_you_go",
               "unknown", "unverified", "unproven"}
_ID_RE = re.compile(r"[^\s\x00-\x1f\x7f]{1,200}")
_TASK_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_PROVIDER_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


class PolicySimulationError(ValueError):
    """Raised when simulator input is invalid (never silently repaired)."""


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _num(value, name, *, minimum, maximum):
    if not _is_number(value):
        raise PolicySimulationError(f"{name} must be a finite number")
    try:
        out = float(value)
    except OverflowError:
        raise PolicySimulationError(f"{name} must be a finite number") from None
    if not math.isfinite(out) or out < minimum or out > maximum:
        raise PolicySimulationError(
            f"{name} must be finite and between {minimum} and {maximum}")
    return out


def _int(value, name, *, minimum, maximum):
    try:
        finite = _is_number(value) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or int(value) != value:
        raise PolicySimulationError(f"{name} must be an integer")
    out = int(value)
    if out < minimum or out > maximum:
        raise PolicySimulationError(
            f"{name} must be between {minimum} and {maximum}")
    return out


def _first(row, names):
    for name in names:
        if name in row:
            return True, row[name]
    return False, None


def _bool_field(row, names, where):
    """Explicit bool evidence only; a truthy string is an error, not proof."""
    present, value = _first(row, names)
    if not present:
        return None
    if not isinstance(value, bool):
        raise PolicySimulationError(f"{where}.{names[0]} must be a boolean")
    return value


def _id_field(row, where, *, required=True):
    present, value = _first(row, ("id", "job_id", "model", "model_id"))
    if not present:
        if required:
            raise PolicySimulationError(f"{where}: id is required")
        return None
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise PolicySimulationError(
            f"{where}: id must be 1-200 chars without whitespace/control")
    return value


def _task_field(value, where):
    if value is None:
        return None
    if not isinstance(value, str):
        raise PolicySimulationError(f"{where}: task must be a string")
    task = value.strip().lower().replace("-", "_").replace(" ", "_")
    if not _TASK_RE.fullmatch(task):
        raise PolicySimulationError(f"{where}: invalid task class")
    return task


def _parse_job(row, index):
    where = f"jobs[{index}]"
    if not isinstance(row, dict):
        raise PolicySimulationError(f"{where} must be an object")
    present, count = _first(row, ("count", "requests", "jobs"))
    count = _int(count, f"{where}.count", minimum=1,
                 maximum=MAX_COUNT_PER_ROW) if present else 1
    present, latency = _first(
        row, ("latency_seconds", "mean_latency_seconds", "latency"))
    latency = _num(latency, f"{where}.latency_seconds", minimum=0.0,
                   maximum=MAX_LATENCY_SECONDS) \
        if present and latency is not None else None
    present, quota = _first(row, ("quota_used", "quota_cost", "quota_units"))
    quota = _num(quota, f"{where}.quota_used", minimum=0.0,
                 maximum=MAX_QUOTA) if present else 1.0
    present, quality = _first(row, ("quality", "quality_mean"))
    quality = _num(quality, f"{where}.quality", minimum=0.0, maximum=1.0) \
        if present and quality is not None else None
    _, task = _first(row, ("task", "task_class", "category"))
    return {
        "id": _id_field(row, where),
        "task": _task_field(task, where),
        "count": count,
        "latency": latency,
        "quota": quota,
        "quality": quality,
        "private": bool(_bool_field(
            row, ("private", "local_only", "private_only"), where)),
    }


def _proven_free(row, cand_id, extra_providers, where):
    """Explicit evidence plus the real free allowlist; anything else: no."""
    flag = _bool_field(row, ("proven_free", "free"), where)
    present, word = _first(row, ("cost_class", "cost", "pricing"))
    word_free = word_paid = False
    if present:
        if not isinstance(word, str):
            raise PolicySimulationError(f"{where}.cost_class must be a string")
        normalised = word.strip().lower()
        if normalised in _FREE_WORDS:
            word_free = True
        elif normalised in _PAID_WORDS:
            word_paid = True
        else:
            raise PolicySimulationError(
                f"{where}.cost_class is not a recognised cost class")
    if flag is False or word_paid or not (flag or word_free):
        return False
    provider = row.get("provider")
    if provider is not None and (not isinstance(provider, str)
                                  or not _PROVIDER_RE.fullmatch(provider)):
        raise PolicySimulationError(f"{where}.provider is invalid")
    if "/" in cand_id:
        prefix, model_id = cand_id.split("/", 1)
        if provider is not None and provider != prefix:
            raise PolicySimulationError(
                f"{where}: provider does not match the id prefix")
        provider = prefix
    elif provider is not None:
        model_id = cand_id
    else:
        return True  # bare id: explicit flag is the only evidence available
    if not _PROVIDER_RE.fullmatch(provider) or not model_id:
        return False
    try:
        check_free(provider, {"id": model_id, "free": True},
                   extra=tuple(extra_providers))
    except ConfigError:
        return False
    return True


def _parse_candidate(row, index, extra_providers):
    where = f"candidates[{index}]"
    if not isinstance(row, dict):
        raise PolicySimulationError(f"{where} must be an object")
    cand_id = _id_field(row, where)
    present, latency = _first(
        row, ("mean_latency_seconds", "latency_seconds", "p50_latency_seconds"))
    latency = _num(latency, f"{where}.mean_latency_seconds", minimum=0.0,
                   maximum=MAX_LATENCY_SECONDS) \
        if present and latency is not None else None
    present, quota_cost = _first(row, ("quota_cost", "quota_units_per_job"))
    quota_cost = _num(quota_cost, f"{where}.quota_cost", minimum=0.0,
                      maximum=MAX_QUOTA) if present else 1.0
    present, remaining = _first(row, ("quota_remaining", "remaining"))
    if present and remaining is not None:
        if isinstance(remaining, dict):
            inner_present, remaining = _first(
                remaining, ("remaining", "quota_remaining", "available"))
            if not inner_present:
                raise PolicySimulationError(
                    f"{where}.quota_remaining needs a remaining count")
        remaining = _num(remaining, f"{where}.quota_remaining", minimum=0.0,
                         maximum=MAX_QUOTA)
    else:
        remaining = None
    present, quality = _first(row, ("quality", "quality_mean"))
    quality = _num(quality, f"{where}.quality", minimum=0.0, maximum=1.0) \
        if present and quality is not None else None
    present, samples = _first(row, ("samples", "quality_samples"))
    samples = _int(samples, f"{where}.samples", minimum=0,
                   maximum=MAX_TOTAL_JOBS) if present else None
    if samples == 0:
        quality = None  # claimed but unmeasured: never trusted
    present, tasks = _first(row, ("task_classes", "allowed_classes"))
    task_classes = None
    if present and tasks is not None:
        if not isinstance(tasks, list) or len(tasks) > 64:
            raise PolicySimulationError(
                f"{where}.task_classes must be a list of at most 64 classes")
        task_classes = {_task_field(t, where) for t in tasks}
    return {
        "id": cand_id,
        "proven_free": _proven_free(row, cand_id, extra_providers, where),
        "private_safe": bool(_bool_field(
            row, ("private_safe", "local_only"), where)),
        "latency": latency,
        "quota_cost": quota_cost,
        "quota_remaining": remaining,
        "quality": quality,
        "task_classes": task_classes,
    }


def _eligible(cand, job, policy):
    if not cand["proven_free"]:
        return False
    if job["private"] and not cand["private_safe"]:
        return False
    if job["task"] is not None and cand["task_classes"] is not None \
            and job["task"] not in cand["task_classes"]:
        return False
    if policy == "fastest" and cand["latency"] is None:
        return False
    if policy == "highest-quality" and cand["quality"] is None:
        return False
    return True


def _sort_key(policy):
    if policy == "fastest":
        return lambda c: (c["latency"] is None,
                          c["latency"] if c["latency"] is not None else 0.0,
                          c["id"])
    if policy == "cheapest-quota":
        return lambda c: (c["quota_cost"], c["id"])
    if policy == "highest-quality":
        return lambda c: (c["quality"] is None,
                          -c["quality"] if c["quality"] is not None else 0.0,
                          c["id"])
    return lambda c: c["id"]


class _Accumulator:
    """Paired simulated-vs-actual totals over the jobs a policy served."""

    def __init__(self):
        self.jobs = 0
        self.assignments = {}
        self.latency_sim = self.latency_actual = 0.0
        self.latency_paired = 0
        self.quota_sim = self.quota_actual = 0.0
        self.quality_sim = self.quality_actual = 0.0
        self.quality_paired = 0

    def add(self, job, cand, count):
        self.jobs += count
        self.assignments[cand["id"]] = self.assignments.get(cand["id"], 0) + count
        self.quota_sim += cand["quota_cost"] * count
        self.quota_actual += job["quota"] * count
        if cand["latency"] is not None and job["latency"] is not None:
            self.latency_sim += cand["latency"] * count
            self.latency_actual += job["latency"] * count
            self.latency_paired += count
        if cand["quality"] is not None and job["quality"] is not None:
            self.quality_sim += cand["quality"] * count
            self.quality_actual += job["quality"] * count
            self.quality_paired += count


def _capacity(cand, quota_left):
    """Jobs this candidate can still take under its quota cap (None = uncapped)."""
    left = quota_left[cand["id"]]
    if left is None or cand["quota_cost"] == 0:
        return None
    return int((left + 1e-9) // cand["quota_cost"])


def _simulate_policy(policy, jobs, candidates):
    acc = _Accumulator()
    quota_left = {c["id"]: c["quota_remaining"] for c in candidates}
    no_alt_jobs = 0
    no_alt_ids = []
    ordered = sorted(candidates, key=_sort_key(policy))
    pointer = 0  # round-robin cursor into `ordered`

    def take(job, cand, count):
        acc.add(job, cand, count)
        if quota_left[cand["id"]] is not None:
            quota_left[cand["id"]] -= cand["quota_cost"] * count

    for job in jobs:
        eligible = [c for c in ordered if _eligible(c, job, policy)]
        remaining = job["count"]
        if policy == "round-robin":
            # Rotate in id order, skipping quota-exhausted candidates; the
            # cursor persists across job rows so rotation is global.
            by_id = {c["id"]: c for c in eligible}
            ring = [c for c in ordered if c["id"] in by_id]
            while remaining and ring:
                progressed = False
                for _ in range(len(ring)):
                    if not remaining:
                        break
                    cand = ring[pointer % len(ring)]
                    pointer += 1
                    cap = _capacity(cand, quota_left)
                    if cap == 0:
                        continue
                    take(job, cand, 1)
                    remaining -= 1
                    progressed = True
                if not progressed:
                    break
        else:
            for cand in eligible:
                if not remaining:
                    break
                cap = _capacity(cand, quota_left)
                if cap == 0:
                    continue
                count = remaining if cap is None else min(remaining, cap)
                take(job, cand, count)
                remaining -= count
        if remaining:
            no_alt_jobs += remaining
            if len(no_alt_ids) < MAX_NO_ALTERNATIVE_IDS:
                no_alt_ids.append(job["id"])
    return acc, no_alt_jobs, no_alt_ids


def _round(value):
    return None if value is None else round(value, 6)


def _policy_report(acc, no_alt_jobs, no_alt_ids):
    latency_delta = acc.latency_sim - acc.latency_actual \
        if acc.latency_paired else None
    quality_delta = (acc.quality_sim - acc.quality_actual) / acc.quality_paired \
        if acc.quality_paired else None
    return {
        "simulated_jobs": acc.jobs,
        "no_proven_free_alternative_jobs": no_alt_jobs,
        "no_proven_free_alternative_job_ids": no_alt_ids,
        "assignments": dict(sorted(acc.assignments.items())),
        "simulated": {
            "latency_seconds_total": _round(acc.latency_sim)
            if acc.latency_paired else None,
            "mean_latency_seconds": _round(acc.latency_sim / acc.latency_paired)
            if acc.latency_paired else None,
            "quota_units_total": _round(acc.quota_sim),
            "quality_mean": _round(acc.quality_sim / acc.quality_paired)
            if acc.quality_paired else None,
        },
        "actual_for_simulated": {
            "jobs": acc.jobs,
            "latency_seconds_total": _round(acc.latency_actual)
            if acc.latency_paired else None,
            "mean_latency_seconds": _round(acc.latency_actual / acc.latency_paired)
            if acc.latency_paired else None,
            "quota_units_total": _round(acc.quota_actual),
            "quality_mean": _round(acc.quality_actual / acc.quality_paired)
            if acc.quality_paired else None,
        },
        "paired_jobs": {"latency": acc.latency_paired,
                        "quality": acc.quality_paired},
        "deltas": {
            "latency_seconds": _round(latency_delta),
            "latency_percent": _round(
                latency_delta / acc.latency_actual * 100.0)
            if latency_delta is not None and acc.latency_actual > 0 else None,
            "quota_units": _round(acc.quota_sim - acc.quota_actual),
            "quality_mean": _round(quality_delta),
        },
    }


def simulate_policies(jobs, candidates, *, extra_providers=()):
    """Replay ``jobs`` under every policy; returns the report dict."""
    if not isinstance(jobs, list) or len(jobs) > MAX_JOB_ROWS:
        raise PolicySimulationError(
            f"jobs must be a list of at most {MAX_JOB_ROWS} rows")
    if not isinstance(candidates, list) or len(candidates) > MAX_CANDIDATES:
        raise PolicySimulationError(
            f"candidates must be a list of at most {MAX_CANDIDATES} rows")
    if isinstance(extra_providers, str) \
            or not isinstance(extra_providers, (list, tuple)) \
            or len(extra_providers) > 64 \
            or any(not isinstance(p, str) or not _PROVIDER_RE.fullmatch(p)
                   for p in extra_providers):
        raise PolicySimulationError(
            "extra_providers must be a list of provider names")
    parsed_jobs = [_parse_job(row, i) for i, row in enumerate(jobs)]
    parsed_cands = [_parse_candidate(row, i, extra_providers)
                    for i, row in enumerate(candidates)]
    for rows, label in ((parsed_jobs, "job"), (parsed_cands, "candidate")):
        ids = [r["id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise PolicySimulationError(f"duplicate {label} id")
    total = sum(j["count"] for j in parsed_jobs)
    if total > MAX_TOTAL_JOBS:
        raise PolicySimulationError(
            f"total jobs must be at most {MAX_TOTAL_JOBS}")

    policies = {}
    for policy in POLICIES:
        acc, no_alt, no_alt_ids = _simulate_policy(
            policy, parsed_jobs, parsed_cands)
        policies[policy] = _policy_report(acc, no_alt, no_alt_ids)

    def rank_key(name):
        report = policies[name]
        deltas = report["deltas"]
        latency = deltas["latency_seconds"]
        quality = deltas["quality_mean"]
        return (-report["simulated_jobs"],
                latency is None, latency if latency is not None else 0.0,
                deltas["quota_units"],
                quality is None, -quality if quality is not None else 0.0,
                name)

    ranking = sorted(POLICIES, key=rank_key)
    for rank, name in enumerate(ranking, 1):
        policies[name]["rank"] = rank
    return {
        "ok": True,
        "offline": True,
        "spend_gbp": 0,
        "jobs_total": total,
        "job_rows": len(parsed_jobs),
        "candidates_total": len(parsed_cands),
        "proven_free_candidates": sum(
            1 for c in parsed_cands if c["proven_free"]),
        "policies": policies,
        "ranking": ranking,
    }


def simulate_payload(payload):
    if not isinstance(payload, dict):
        raise PolicySimulationError("input must be an object")
    unknown = set(payload) - {"jobs", "candidates", "models", "extra_providers"}
    if unknown:
        raise PolicySimulationError(
            f"unknown input field(s) {sorted(unknown)}")
    if "jobs" not in payload:
        raise PolicySimulationError("input needs a jobs list")
    candidates = payload.get("candidates", payload.get("models"))
    if candidates is None:
        raise PolicySimulationError("input needs a candidates list")
    return simulate_policies(payload["jobs"], candidates,
                             extra_providers=payload.get("extra_providers", ()))


def _reject_constant(value):
    raise PolicySimulationError(f"non-finite JSON constant {value} refused")


def _no_duplicate_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise PolicySimulationError(f"duplicate JSON key {key!r} refused")
        out[key] = value
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="policy_simulation_flow",
        description="Offline what-if routing policy simulator (ids/counts only).")
    parser.add_argument("--json", action="store_true", required=True,
                        help="read the jobs/candidates object as JSON from stdin")
    args = parser.parse_args(argv)
    try:
        buffer = getattr(sys.stdin, "buffer", None)
        raw = buffer.read(MAX_STDIN_BYTES + 1) if buffer is not None \
            else sys.stdin.read(MAX_STDIN_BYTES + 1).encode("utf-8")
        if len(raw) > MAX_STDIN_BYTES:
            raise PolicySimulationError(
                f"stdin exceeds {MAX_STDIN_BYTES} bytes")
        payload = json.loads(raw.decode("utf-8"),
                             parse_constant=_reject_constant,
                             object_pairs_hook=_no_duplicate_keys)
        report = simulate_payload(payload)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
