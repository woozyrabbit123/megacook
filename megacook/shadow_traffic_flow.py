"""Offline shadow-traffic plan: mirror a capped sample of jobs to a candidate.

Before swapping the fleet to a new free model, an operator wants evidence:
run a small sample of real jobs against the candidate and compare. Doing
that blind burns free quota twice and can leak private work to a remote
provider. This module plans the mirroring *offline* — it selects which jobs
would be shadowed and what quota that would cost, and sends nothing.

Invariants:
- Sends nothing: no network, no provider calls, no prompt text in output.
- Candidate must be explicitly free (``free is True`` and no positive or
  unknown cost field); paid or unknown-cost candidates are refused, £0.
- Private jobs are never shadowed to a remote (or unknown-locality)
  candidate. Unknown privacy is treated as private (fail closed); only an
  explicitly public job, or an explicitly local candidate with an
  explicitly private job, can be selected.
- Sampling is deterministic: SHA-256 of ``salt + job_id`` into 10000
  buckets, so the same job is in/out regardless of input order or run.
- Hard caps: ``max_shadow_jobs`` and, when given, ``quota_budget_tokens``
  are never exceeded; quota cost of shadowing is reported up front.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

BUCKETS = 10000
DEFAULT_SAMPLE_RATE = 0.1
DEFAULT_MAX_SHADOW_JOBS = 20
DEFAULT_ESTIMATED_TOKENS = 1000
_COST_FIELDS = ("cost", "price", "cost_per_1k_tokens", "cost_per_token",
                "price_per_1k_tokens", "gbp", "usd")
_LOCAL_WORDS = {"local", "loopback", "on-device", "on_device", "localhost"}


def sample_bucket(job_id: str, salt: str = "shadow") -> int:
    digest = hashlib.sha256(f"{salt}\0{job_id}".encode()).hexdigest()
    return int(digest[:8], 16) % BUCKETS


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def _candidate(candidate):
    """Return (info, refusal_reason). Fail closed on cost and locality."""
    if not isinstance(candidate, dict):
        return None, "candidate must be an object with model and free=true"
    model = candidate.get("model") or candidate.get("name")
    if not isinstance(model, str) or not model.strip():
        return None, "candidate model is missing"
    if candidate.get("paid") is True or candidate.get("free") is not True:
        return None, "candidate is not explicitly free; paid/unknown refused (£0)"
    for field in _COST_FIELDS:
        if field in candidate:
            v = candidate[field]
            if not _is_number(v) or v != 0:
                return None, f"candidate {field} is not zero; refused (£0)"
    for field in ("pricing", "billing", "subscription"):
        if candidate.get(field):
            return None, f"candidate has {field}; refused (£0)"
    location = candidate.get("location")
    location = location.strip().lower() if isinstance(location, str) else ""
    # Contradictory locality fails closed: any remote signal wins.
    local = (candidate.get("local") is True or location in _LOCAL_WORDS) \
        and location not in ("remote", "cloud", "hosted") \
        and candidate.get("remote") is not True
    provider = candidate.get("provider")
    return {"model": model.strip(), "free": True, "local": local,
            "provider": provider if isinstance(provider, str) else None}, None


def _privacy(job) -> str:
    """'public', 'private', or 'unknown' (treated as private remotely)."""
    seen = set()
    for key in ("private", "privacy", "visibility"):
        if key in job:
            v = job[key]
            if v is True or (isinstance(v, str)
                             and v.strip().lower() in ("private", "true", "yes", "1")):
                seen.add("private")
            elif v is False or (isinstance(v, str)
                                and v.strip().lower() in ("public", "false", "no", "0")):
                seen.add("public")
            else:
                seen.add("unknown")
    # Contradictions fail closed: private > unknown > public.
    for verdict in ("private", "unknown", "public"):
        if verdict in seen:
            return verdict
    return "unknown"


def _validate(jobs, sample_rate, max_shadow_jobs, quota_budget_tokens):
    if not _is_number(sample_rate) or not 0 <= sample_rate <= 1:
        raise ValueError("sample_rate must be a number in [0, 1]")
    if not isinstance(max_shadow_jobs, int) or isinstance(max_shadow_jobs, bool) \
            or max_shadow_jobs < 1:
        raise ValueError("max_shadow_jobs must be a positive integer")
    if quota_budget_tokens is not None and (
            not _is_number(quota_budget_tokens) or quota_budget_tokens < 0):
        raise ValueError("quota_budget_tokens must be a non-negative number")
    if not isinstance(jobs, (list, tuple)):
        raise ValueError("jobs must be a list")
    seen = set()
    for job in jobs:
        if not isinstance(job, dict):
            raise ValueError("each job must be an object")
        jid = job.get("id", job.get("job_id"))
        if not isinstance(jid, str) or not jid.strip():
            raise ValueError("each job needs a non-empty string id")
        if jid in seen:
            raise ValueError(f"duplicate job id: {jid}")
        seen.add(jid)
        tokens = job.get("estimated_tokens", job.get("tokens"))
        if tokens is not None and (not _is_number(tokens) or tokens < 0):
            raise ValueError(f"job {jid}: estimated_tokens must be >= 0")


def plan_shadow_traffic(jobs, candidate, sample_rate=DEFAULT_SAMPLE_RATE,
                        max_shadow_jobs=DEFAULT_MAX_SHADOW_JOBS,
                        quota_budget_tokens=None, salt="shadow") -> dict:
    """Plan (never execute) mirroring a capped sample to ``candidate``."""
    if not isinstance(salt, str):
        raise ValueError("salt must be a string")
    _validate(jobs, sample_rate, max_shadow_jobs, quota_budget_tokens)
    info, refusal = _candidate(candidate)
    counts = {"total": len(jobs), "eligible": 0, "sampled": 0, "selected": 0,
              "private_excluded": 0, "same_model_excluded": 0,
              "not_sampled": 0, "over_cap": 0, "over_quota": 0}
    plan = {"status": "refused" if refusal else "ready",
            "sends_nothing": True, "executed": False,
            "candidate": info, "sample_rate": sample_rate,
            "max_shadow_jobs": max_shadow_jobs, "counts": counts,
            "selected": [], "reasons": [refusal] if refusal else []}
    budget = None if quota_budget_tokens is None else int(quota_budget_tokens)
    if refusal:
        plan["quota"] = {"shadow_requests": 0, "shadow_tokens": 0,
                         "budget_tokens": budget,
                         "remaining_tokens": budget,
                         "pct_of_budget": 0.0 if budget else None,
                         "cost_gbp": 0.0}
        return plan

    threshold = int(sample_rate * BUCKETS)
    sampled = []
    for job in jobs:
        jid = job.get("id", job.get("job_id"))
        privacy = _privacy(job)
        # Private/unknown never goes remote; unknown never goes anywhere,
        # because we cannot prove what mirroring it would disclose.
        if privacy == "unknown" or (privacy == "private" and not info["local"]):
            counts["private_excluded"] += 1
            continue
        primary = job.get("primary_model") or job.get("model")
        if isinstance(primary, str) and primary.strip() == info["model"]:
            counts["same_model_excluded"] += 1
            continue
        counts["eligible"] += 1
        bucket = sample_bucket(jid, salt)
        if bucket >= threshold:
            counts["not_sampled"] += 1
            continue
        tokens = job.get("estimated_tokens", job.get("tokens"))
        sampled.append({"job_id": jid, "bucket": bucket,
                        "estimated_tokens": math.ceil(tokens) if tokens is not None
                        else DEFAULT_ESTIMATED_TOKENS,
                        "tokens_estimated": tokens is None})
    counts["sampled"] = len(sampled)
    # Deterministic cap order: lowest bucket first, id as tie-break.
    sampled.sort(key=lambda x: (x["bucket"], x["job_id"]))

    selected, spent = [], 0
    for entry in sampled:
        if len(selected) >= max_shadow_jobs:
            counts["over_cap"] += 1
        elif budget is not None and spent + entry["estimated_tokens"] > budget:
            counts["over_quota"] += 1
        else:
            selected.append(entry)
            spent += entry["estimated_tokens"]
    counts["selected"] = len(selected)
    plan["selected"] = selected
    plan["quota"] = {
        "shadow_requests": len(selected), "shadow_tokens": spent,
        "budget_tokens": budget,
        "remaining_tokens": None if budget is None else budget - spent,
        "pct_of_budget": None if not budget else round(100 * spent / budget, 2),
        "cost_gbp": 0.0}
    if not selected:
        plan["reasons"].append("no jobs selected under the current caps/sample")
    return plan


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="shadow-traffic-flow",
        description="Offline shadow-traffic plan; sends nothing.")
    ap.add_argument("--jobs", help="JSON file: list of jobs")
    ap.add_argument("--input", help="JSON file: {jobs, candidate, sample_rate, ...}")
    ap.add_argument("--candidate-model")
    ap.add_argument("--candidate-free", action="store_true",
                    help="assert the candidate is free (£0); omit = refused")
    ap.add_argument("--candidate-local", action="store_true")
    ap.add_argument("--sample-rate", type=float, default=None)
    ap.add_argument("--max-shadow-jobs", type=int, default=None)
    ap.add_argument("--quota-budget-tokens", type=int, default=None)
    ap.add_argument("--salt", default="shadow")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        data = {}
        if args.input:
            data = json.loads(Path(args.input).read_text())
            if not isinstance(data, dict):
                raise ValueError("--input must contain a JSON object")
        jobs = data.get("jobs")
        if args.jobs:
            jobs = json.loads(Path(args.jobs).read_text())
        if jobs is None:
            raise ValueError("provide --jobs or --input with jobs")
        candidate = data.get("candidate")
        if args.candidate_model:
            candidate = {"model": args.candidate_model,
                         "free": True if args.candidate_free else None,
                         "local": args.candidate_local}
        plan = plan_shadow_traffic(
            jobs, candidate,
            sample_rate=args.sample_rate if args.sample_rate is not None
            else data.get("sample_rate", DEFAULT_SAMPLE_RATE),
            max_shadow_jobs=args.max_shadow_jobs if args.max_shadow_jobs is not None
            else data.get("max_shadow_jobs", DEFAULT_MAX_SHADOW_JOBS),
            quota_budget_tokens=args.quota_budget_tokens
            if args.quota_budget_tokens is not None
            else data.get("quota_budget_tokens"),
            salt=args.salt)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)})
              if args.json else f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True))
    else:
        q = plan["quota"]
        print(f"shadow plan: {plan['status']} selected={len(plan['selected'])} "
              f"quota_tokens={q['shadow_tokens']} cost=£0.00 sends_nothing=True")
        for r in plan["reasons"]:
            print(f"  {r}")
    return 0 if plan["status"] == "ready" else 3


if __name__ == "__main__":
    raise SystemExit(main())
