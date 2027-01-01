"""Offline ensemble / self-consistency voting planner.

megacook can route one job to one proven-free model (``routing``), knows
measured per-model quality (``quality``) and tracks quota/latency, but
nothing composes those three signals into the operator question: "for
this hard/private job, which odd-sized set of diverse free voters should
vote, what weighted quorum decides, what accuracy gain over the single
best model is expected, and what does it cost in quota and latency?"
This module is that missing read-only planner: candidate records in, a
voting plan (plus an optional tally of recorded votes) out.

Invariants:
- Executes nothing.  No model calls, no subprocess, no network, no file
  writes; the CLI only reads the file (or stdin) it is handed.  Every
  safety gate (kill switch, £0 wall, sendguard, leases, yes-gate) is
  untouched because nothing here can route, admit, or spend.
- £0 fail-closed: only *proven-free* candidates may vote (explicit
  ``free: true``, a zero cost field, or a free tier).  Paid signals and
  unknown/unverifiable cost are both excluded, with the reason listed,
  never silently dropped.
- Private jobs vote local-only: when the job is private, a candidate
  must prove it is local (``local: true`` / ``locality: "local"``);
  remote and unknown-locality candidates are excluded.
- Odd-sized sets only, so an unweighted vote cannot tie; the decision
  rule is a quality-weighted quorum (log-odds weights, winner needs
  more than ``quorum_fraction`` of total weight and at least a majority
  of voters responding).  Tie / no-quorum outcomes escalate, they never
  guess.
- Correlation is priced in, not ignored: repeat voters from the same
  model/family/provider have their effective accuracy discounted toward
  chance and their weight cut, and are flagged in the report.  The
  planner grows the set a pair at a time and only keeps a pair that
  actually raises expected accuracy, so weak or correlated voters do
  not burn quota for a negative gain.
- Expected accuracy is exact subset enumeration under stated
  assumptions (binary correct/incorrect, conditional independence after
  the correlation discount), reported against the single best eligible
  voter so the gain -- or lack of it -- is explicit.

Usage:
    python3 -m megacook.ensemble_voting_flow --json < plan.json
    python3 -m megacook.ensemble_voting_flow candidates.json --voters 5
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

DEFAULT_VOTERS = 5
MAX_VOTERS = 9
MAX_CANDIDATES = 1000
MAX_VOTES = 1000
MAX_POOL = 24
MAX_ID_CHARS = 200
MAX_ANSWER_CHARS = 1000
MAX_INPUT_CHARS = 2_000_000
MAX_LATENCY_SECONDS = 86_400.0
MAX_QUOTA = 1e9
PRIOR_QUALITY = 0.5
PRIOR_WEIGHT = 10.0
# Correlation discounts: the n-th extra voter sharing a model / family /
# provider keeps only this fraction (to the n-th power) of its accuracy
# edge over chance, and the same fraction of its voting weight.
MODEL_DISCOUNT = 0.25
FAMILY_DISCOUNT = 0.7
PROVIDER_DISCOUNT = 0.9

_COST_KEYS = ("cost", "cost_gbp", "cost_usd", "cost_eur",
              "price", "price_gbp", "price_usd", "price_eur")
_PAID_WORDS = {"paid", "premium", "pro", "commercial", "metered"}
_FREE_WORDS = {"free", "local", "community"}
_LOCAL_WORDS = {"local", "on_device", "on-device", "localhost", "loopback"}
_QUALITY_KEYS = ("quality", "accuracy", "score")
_SAMPLE_KEYS = ("samples", "evaluations", "n")
_LATENCY_KEYS = ("latency_seconds", "latency_s", "duration_seconds")
_QUOTA_COST_KEYS = ("quota_cost", "requests_cost", "quota_units")
_QUOTA_LEFT_KEYS = ("quota_remaining", "remaining_quota", "quota_left")


class EnsembleVotingError(ValueError):
    """Raised when the payload or planner parameters are invalid."""


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _clean_str(value, cap=MAX_ID_CHARS):
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > cap or any(
            ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        return None
    return text


def _first(record, keys):
    for key in keys:
        if key in record and record[key] is not None:
            return record[key], True
    return None, False


def _cost_verdict(record):
    """'free', 'paid', or 'unknown_cost' -- proven-free or excluded."""
    if record.get("paid") is True or record.get("free") is False:
        return "paid"
    if "paid" in record and record["paid"] is not None \
            and not isinstance(record["paid"], bool):
        return "unknown_cost"
    if "free" in record and record["free"] is not None \
            and not isinstance(record["free"], bool):
        return "unknown_cost"
    proven_free = record.get("free") is True
    for key in ("tier", "plan", "billing"):
        value = record.get(key)
        if isinstance(value, str):
            word = value.strip().lower()
            if word in _PAID_WORDS:
                return "paid"
            if word in _FREE_WORDS:
                proven_free = True
    for key in _COST_KEYS:
        if key not in record or record[key] is None:
            continue
        value = record[key]
        if not _is_number(value) or value < 0:
            return "unknown_cost"
        if value > 0:
            return "paid"
        proven_free = True
    return "free" if proven_free else "unknown_cost"


def _is_local(record):
    if record.get("local") is True:
        return True
    if record.get("local") is False:
        return False
    for key in ("locality", "location", "hosting"):
        value = record.get(key)
        if isinstance(value, str) and value.strip().lower() in _LOCAL_WORDS:
            return True
    return False


def _candidate(record, *, private, task_class, latency_budget):
    """Normalised candidate dict, or (None, reason) when excluded."""
    cid = _clean_str(record.get("id") or record.get("model_id")
                     or record.get("name"))
    if cid is None:
        return None, "invalid_id"
    verdict = _cost_verdict(record)
    if verdict != "free":
        return None, verdict  # 'paid' or 'unknown_cost'
    if private and not _is_local(record):
        return None, "private_requires_local"
    if record.get("available") is False:
        return None, "unavailable"
    status = record.get("status")
    if isinstance(status, str) and status.strip().lower() in (
            "unavailable", "down", "disabled", "exhausted"):
        return None, "unavailable"
    if "available" in record and record["available"] is not None \
            and not isinstance(record["available"], bool):
        return None, "invalid_availability"

    classes = None
    for key in ("task_classes", "allowed_classes", "classes"):
        if key in record and record[key] is not None:
            classes = record[key]
            break
    if classes is not None:
        if not isinstance(classes, list) or len(classes) > 64 or any(
                _clean_str(c, 64) is None for c in classes):
            return None, "invalid_task_classes"
        if task_class and task_class not in {
                c.strip().lower().replace("-", "_") for c in classes}:
            return None, "task_class_not_allowed"

    quality, present = _first(record, _QUALITY_KEYS)
    if not present or not _is_number(quality) or not 0.0 < quality <= 1.0:
        return None, "unknown_quality"
    samples, has_samples = _first(record, _SAMPLE_KEYS)
    if has_samples:
        if isinstance(samples, bool) or not isinstance(samples, int) \
                or not 1 <= samples <= 10 ** 9:
            return None, "invalid_samples"
        effective = ((quality * samples + PRIOR_QUALITY * PRIOR_WEIGHT)
                     / (samples + PRIOR_WEIGHT))
    else:
        samples = None
        effective = float(quality)
    if effective <= 0.5:
        # A voter no better than chance only dilutes a majority.
        return None, "quality_not_above_chance"

    quota_cost, has_cost = _first(record, _QUOTA_COST_KEYS)
    if has_cost:
        if not _is_number(quota_cost) or not 0.0 <= quota_cost <= MAX_QUOTA:
            return None, "invalid_quota"
        quota_cost = float(quota_cost)
    else:
        quota_cost = 1.0
    quota_left, has_left = _first(record, _QUOTA_LEFT_KEYS)
    if has_left:
        if not _is_number(quota_left) or not 0.0 <= quota_left <= MAX_QUOTA:
            return None, "invalid_quota"
        quota_left = float(quota_left)
        if quota_left < quota_cost:
            return None, "quota_exhausted"
    else:
        quota_left = None

    latency, has_latency = _first(record, _LATENCY_KEYS)
    if has_latency:
        if not _is_number(latency) \
                or not 0.0 <= latency <= MAX_LATENCY_SECONDS:
            return None, "invalid_latency"
        latency = float(latency)
    elif "latency_ms" in record and record["latency_ms"] is not None:
        value = record["latency_ms"]
        if not _is_number(value) \
                or not 0.0 <= value <= MAX_LATENCY_SECONDS * 1000:
            return None, "invalid_latency"
        latency = float(value) / 1000.0
    else:
        latency = None
        if latency_budget is not None:
            return None, "unknown_latency"

    provider = _clean_str(record.get("provider")) \
        or (cid.split("/", 1)[0] if "/" in cid else "unknown")
    model = _clean_str(record.get("model")) \
        or (cid.split("/", 1)[1] if "/" in cid else cid)
    family = _clean_str(record.get("family")) or model
    return {
        "id": cid,
        "provider": provider,
        "model": model,
        "family": family,
        "quality": round(float(quality), 6),
        "samples": samples,
        "effective_quality": effective,
        "quota_cost": quota_cost,
        "quota_remaining": quota_left,
        "latency_seconds": latency,
        "local": _is_local(record),
    }, None


def _decorated(voters):
    """Attach correlation-discounted accuracy/weight to a voter set.

    Within each model/family/provider group the strongest voter keeps its
    full edge; later members are discounted toward chance.  Ordering by
    quality then id keeps the result input-order independent.
    """
    ordered = sorted(voters, key=lambda v: (-v["effective_quality"], v["id"]))
    seen = {"model": {}, "family": {}, "provider": {}}
    out = []
    for voter in ordered:
        factor = 1.0
        flags = []
        for kind, discount in (("model", MODEL_DISCOUNT),
                               ("family", FAMILY_DISCOUNT),
                               ("provider", PROVIDER_DISCOUNT)):
            rank = seen[kind].get(voter[kind].lower(), 0)
            seen[kind][voter[kind].lower()] = rank + 1
            if rank:
                factor *= discount ** rank
                flags.append(f"correlated_{kind}")
        p = 0.5 + (voter["effective_quality"] - 0.5) * factor
        capped = min(max(p, 0.500001), 0.99)
        weight = math.log(capped / (1.0 - capped)) * factor
        out.append({**voter, "correlation_factor": factor,
                    "discounted_quality": p, "weight": weight,
                    "flags": flags})
    return out


def _expected_accuracy(decorated, quorum_fraction):
    """Exact P(weighted quorum is correct) by subset enumeration."""
    total_weight = sum(v["weight"] for v in decorated)
    threshold = quorum_fraction * total_weight
    expected = 0.0
    for mask in range(1 << len(decorated)):
        prob = 1.0
        correct_weight = 0.0
        for i, voter in enumerate(decorated):
            p = voter["discounted_quality"]
            if mask & (1 << i):
                prob *= p
                correct_weight += voter["weight"]
            else:
                prob *= 1.0 - p
        # Strictly more than half at the default; a supermajority
        # fraction is met by reaching it.
        wins = correct_weight > threshold if quorum_fraction == 0.5 \
            else correct_weight >= threshold - 1e-12
        if wins:
            expected += prob
    return expected


def _costs(decorated, parallel):
    latencies = [v["latency_seconds"] for v in decorated]
    known = [x for x in latencies if x is not None]
    return {
        "quota_units": round(sum(v["quota_cost"] for v in decorated), 6),
        "latency_seconds_parallel": round(max(known), 6)
        if len(known) == len(latencies) and known else None,
        "latency_seconds_serial": round(sum(known), 6)
        if len(known) == len(latencies) and known else None,
        "latency_unknown_voters": len(latencies) - len(known),
        "parallel": parallel,
    }


def _feasible(decorated, *, quota_budget, latency_budget, parallel):
    costs = _costs(decorated, parallel)
    if quota_budget is not None and costs["quota_units"] > quota_budget:
        return False
    if latency_budget is not None:
        latency = costs["latency_seconds_parallel" if parallel
                        else "latency_seconds_serial"]
        if latency is None or latency > latency_budget:
            return False
    return True


def _pool(eligible):
    """Top candidates for pair search, seeded one-per-family for diversity."""
    if len(eligible) <= MAX_POOL:
        return list(eligible)
    pool, seen_families = [], set()
    for voter in eligible:
        if voter["family"].lower() not in seen_families:
            pool.append(voter)
            seen_families.add(voter["family"].lower())
        if len(pool) >= MAX_POOL:
            return pool
    for voter in eligible:
        if voter not in pool:
            pool.append(voter)
        if len(pool) >= MAX_POOL:
            break
    return pool


def _tally(votes, decorated, quorum_fraction):
    """Weighted tally of recorded votes from the selected voters."""
    by_id = {v["id"]: v for v in decorated}
    total_weight = sum(v["weight"] for v in decorated)
    quorum_voters = len(decorated) // 2 + 1
    answers: dict[str, dict] = {}
    seen, rejected, abstentions = set(), 0, 0
    for vote in votes:
        if not isinstance(vote, dict):
            rejected += 1
            continue
        voter_id = _clean_str(vote.get("voter") or vote.get("id"))
        if voter_id is None or voter_id not in by_id or voter_id in seen:
            rejected += 1
            continue
        answer = vote.get("answer")
        if answer is None or (isinstance(answer, str)
                              and answer.strip().lower() in ("", "abstain")):
            seen.add(voter_id)
            abstentions += 1
            continue
        if not isinstance(answer, str) or len(answer.strip()) > MAX_ANSWER_CHARS:
            rejected += 1
            continue
        seen.add(voter_id)
        key = answer.strip()
        entry = answers.setdefault(key, {"answer": key, "voters": [],
                                         "weight": 0.0})
        entry["voters"].append(voter_id)
        entry["weight"] += by_id[voter_id]["weight"]
    ranked = sorted(answers.values(),
                    key=lambda e: (-e["weight"], e["answer"]))
    responding = sum(len(e["voters"]) for e in ranked)
    result = {
        "answers": [{"answer": e["answer"], "voters": sorted(e["voters"]),
                     "weight": round(e["weight"], 6),
                     "weight_fraction": round(e["weight"] / total_weight, 6)
                     if total_weight else None} for e in ranked],
        "responding_voters": responding,
        "abstentions": abstentions,
        "rejected_votes": rejected,
        "outcome": "no_quorum",
        "winner": None,
    }
    if ranked and responding >= quorum_voters:
        top = ranked[0]
        tied = len(ranked) > 1 and abs(
            ranked[1]["weight"] - top["weight"]) <= 1e-9
        threshold = quorum_fraction * total_weight
        meets = top["weight"] > threshold if quorum_fraction == 0.5 \
            else top["weight"] >= threshold - 1e-12
        if tied and meets:
            result["outcome"] = "tie"
        elif meets:
            result["outcome"] = "quorum"
            result["winner"] = top["answer"]
        elif tied:
            result["outcome"] = "tie"
    return result


def plan(payload, *, desired_voters=None, private=None, quota_budget=None,
         latency_budget=None, quorum_fraction=None, min_gain=None,
         parallel=None):
    """Plan an ensemble vote; returns a strict-JSON-able report."""
    if isinstance(payload, list):
        payload = {"candidates": payload}
    if not isinstance(payload, dict):
        raise EnsembleVotingError("payload must be an object or candidate list")
    task = payload.get("task") if isinstance(payload.get("task"), dict) else {}

    def pick(name, override, default=None):
        if override is not None:
            return override
        if name in payload and payload[name] is not None:
            return payload[name]
        if name in task and task[name] is not None:
            return task[name]
        return default

    desired = pick("desired_voters", desired_voters, DEFAULT_VOTERS)
    if desired_voters is None and "desired_voters" not in payload \
            and isinstance(payload.get("voters"), int):
        desired = payload["voters"]
    if isinstance(desired, bool) or not isinstance(desired, int) \
            or desired < 1:
        raise EnsembleVotingError("desired_voters must be a positive integer")
    notes = []
    if desired > MAX_VOTERS:
        notes.append(f"desired_voters capped at {MAX_VOTERS}")
        desired = MAX_VOTERS
    target = desired if desired % 2 == 1 else desired - 1
    if target != desired:
        notes.append("desired_voters adjusted down to odd size")
    if target < 1:
        target = 1

    priv = pick("private", private, False)
    privacy = pick("privacy", None)
    if isinstance(privacy, str) and privacy.strip().lower() in (
            "private", "confidential", "local_only", "local-only"):
        priv = True
    if not isinstance(priv, bool):
        raise EnsembleVotingError("private must be a boolean")
    task_class = pick("task_class", None, pick("category", None))
    if task_class is not None:
        if not isinstance(task_class, str) or len(task_class) > 64:
            raise EnsembleVotingError("task_class must be a short string")
        task_class = task_class.strip().lower().replace("-", "_") or None

    quota_budget = pick("quota_budget", quota_budget)
    latency_budget = pick("latency_budget_seconds", latency_budget,
                          pick("latency_budget", None))
    for name, value in (("quota_budget", quota_budget),
                        ("latency_budget_seconds", latency_budget)):
        if value is not None and (not _is_number(value) or value < 0
                                  or value > MAX_QUOTA):
            raise EnsembleVotingError(f"{name} must be a finite number >= 0")
    quorum_fraction = pick("quorum_fraction", quorum_fraction, 0.5)
    if not _is_number(quorum_fraction) \
            or not 0.5 <= quorum_fraction < 1.0:
        raise EnsembleVotingError("quorum_fraction must be in [0.5, 1)")
    min_gain = pick("min_gain", min_gain, 0.0)
    if not _is_number(min_gain) or not 0.0 <= min_gain <= 1.0:
        raise EnsembleVotingError("min_gain must be in [0, 1]")
    parallel = pick("parallel", parallel, True)
    if not isinstance(parallel, bool):
        raise EnsembleVotingError("parallel must be a boolean")

    raw = payload.get("candidates")
    if raw is None:
        raw = payload.get("voters") if isinstance(
            payload.get("voters"), list) else None
    if not isinstance(raw, list):
        raise EnsembleVotingError("payload needs a 'candidates' list")
    if len(raw) > MAX_CANDIDATES:
        raise EnsembleVotingError(
            f"too many candidates: {len(raw)} > {MAX_CANDIDATES}")

    # Duplicate ids poison every copy: one entry must not launder another.
    id_counts: dict[str, int] = {}
    for record in raw:
        if isinstance(record, dict):
            cid = _clean_str(record.get("id") or record.get("model_id")
                             or record.get("name"))
            if cid:
                id_counts[cid] = id_counts.get(cid, 0) + 1

    eligible, excluded, rejected = [], [], 0
    for record in raw:
        if not isinstance(record, dict):
            rejected += 1
            continue
        cid = _clean_str(record.get("id") or record.get("model_id")
                         or record.get("name"))
        if cid is None:
            rejected += 1
            continue
        if id_counts.get(cid, 0) > 1:
            excluded.append({"id": cid, "reason": "duplicate_id"})
            continue
        voter, reason = _candidate(
            record, private=priv, task_class=task_class,
            latency_budget=latency_budget)
        if voter is None:
            excluded.append({"id": cid, "reason": reason})
        else:
            eligible.append(voter)
    eligible.sort(key=lambda v: (-v["effective_quality"], v["id"]))
    excluded.sort(key=lambda e: (e["id"], e["reason"]))

    report = {
        "status": "no_eligible_voters",
        "private": priv,
        "task_class": task_class,
        "target_voters": target,
        "voters": [],
        "quorum": None,
        "expected_accuracy": None,
        "single_best": None,
        "expected_gain_vs_single_best": None,
        "cost": None,
        "diversity": None,
        "tally": None,
        "escalation": {
            "on_tie": "escalate_to_human_or_stronger_free_voter",
            "on_no_quorum": "add_diverse_voters_then_escalate",
            "steps": ["do not guess on tie/no-quorum",
                      "add the next diverse proven-free voter pair if "
                      "quota allows, else escalate to a human"],
        },
        "excluded": excluded,
        "rejected_records": rejected,
        "eligible_candidates": len(eligible),
        "notes": notes,
        "assumptions": [
            "binary correct/incorrect outcome per voter",
            "voters conditionally independent after correlation discount",
            "quality is calibrated accuracy for this task class",
            "samples shrink quality toward 0.5 with prior weight 10",
            "same model/family/provider voters discounted toward chance",
            "expected accuracy by exact subset enumeration",
        ],
        "parameters": {
            "desired_voters": desired, "quorum_fraction": quorum_fraction,
            "min_gain": min_gain, "parallel": parallel,
            "quota_budget": quota_budget,
            "latency_budget_seconds": latency_budget,
        },
    }
    if not eligible:
        return report

    best = eligible[0]
    report["single_best"] = {
        "id": best["id"],
        "expected_accuracy": round(best["effective_quality"], 6)}

    pool = _pool(eligible)
    selected = [best]
    decorated = _decorated(selected)
    if not _feasible(decorated, quota_budget=quota_budget,
                     latency_budget=latency_budget, parallel=parallel):
        report["status"] = "budget_exceeded"
        report["notes"].append("even the single best voter exceeds budget")
        return report
    current = _expected_accuracy(decorated, quorum_fraction)
    stop_reason = None
    while len(selected) + 2 <= target:
        remaining = [v for v in pool if v not in selected]
        best_pair, best_expected, best_key = None, None, None
        for pair in itertools.combinations(remaining, 2):
            trial = _decorated(selected + list(pair))
            if not _feasible(trial, quota_budget=quota_budget,
                             latency_budget=latency_budget,
                             parallel=parallel):
                continue
            expected = _expected_accuracy(trial, quorum_fraction)
            costs = _costs(trial, parallel)
            latency = costs["latency_seconds_parallel" if parallel
                            else "latency_seconds_serial"]
            key = (-expected, costs["quota_units"],
                   latency if latency is not None else float("inf"),
                   tuple(sorted(v["id"] for v in pair)))
            if best_key is None or key < best_key:
                best_pair, best_expected, best_key = pair, expected, key
        if best_pair is None:
            stop_reason = "no_feasible_pair_within_budget"
            break
        if best_expected <= current + min_gain:
            stop_reason = "pair_would_not_improve_expected_accuracy"
            break
        selected = selected + list(best_pair)
        current = best_expected
    if stop_reason:
        report["notes"].append(stop_reason)

    decorated = _decorated(selected)
    total_weight = sum(v["weight"] for v in decorated)
    report["voters"] = [{
        "id": v["id"], "provider": v["provider"], "model": v["model"],
        "family": v["family"], "local": v["local"],
        "quality": v["quality"], "samples": v["samples"],
        "effective_quality": round(v["effective_quality"], 6),
        "discounted_quality": round(v["discounted_quality"], 6),
        "correlation_factor": round(v["correlation_factor"], 6),
        "weight": round(v["weight"], 6),
        "weight_fraction": round(v["weight"] / total_weight, 6)
        if total_weight else None,
        "quota_cost": v["quota_cost"],
        "quota_remaining": v["quota_remaining"],
        "quota_remaining_after": round(
            v["quota_remaining"] - v["quota_cost"], 6)
        if v["quota_remaining"] is not None else None,
        "latency_seconds": v["latency_seconds"],
        "flags": v["flags"],
    } for v in decorated]
    report["quorum"] = {
        "voters": len(decorated),
        "min_responding_voters": len(decorated) // 2 + 1,
        "weight_fraction": quorum_fraction,
        "weight_threshold": round(quorum_fraction * total_weight, 6),
        "total_weight": round(total_weight, 6),
        "rule": "winner weight must exceed fraction of total weight"
        if quorum_fraction == 0.5 else
        "winner weight must reach fraction of total weight",
    }
    report["expected_accuracy"] = round(current, 6)
    report["expected_gain_vs_single_best"] = round(
        current - best["effective_quality"], 6)
    costs = _costs(decorated, parallel)
    costs["quota_budget"] = quota_budget
    costs["quota_budget_fraction"] = round(
        costs["quota_units"] / quota_budget, 6) \
        if quota_budget else None
    costs["latency_budget_seconds"] = latency_budget
    report["cost"] = costs
    groups: dict[str, list] = {}
    for voter in decorated:
        if voter["flags"]:
            groups.setdefault(voter["family"], []).append(voter["id"])
    report["diversity"] = {
        "distinct_providers": len({v["provider"].lower()
                                   for v in decorated}),
        "distinct_models": len({v["model"].lower() for v in decorated}),
        "distinct_families": len({v["family"].lower() for v in decorated}),
        "correlated_groups": {k: sorted(v) for k, v in sorted(groups.items())},
        "correlated_voters": sorted(
            v["id"] for v in decorated if v["flags"]),
    }
    if len(decorated) >= 3:
        report["status"] = "ready"
    elif len(eligible) < 3:
        report["status"] = "insufficient_voters"
        report["escalation"]["on_no_quorum"] = \
            "use_single_best_or_wait_for_more_free_voters"
    else:
        report["status"] = "single_best_recommended"

    votes = payload.get("votes")
    if votes is not None:
        if not isinstance(votes, list) or len(votes) > MAX_VOTES:
            raise EnsembleVotingError(
                f"votes must be a list of at most {MAX_VOTES}")
        report["tally"] = _tally(votes, decorated, quorum_fraction)
        if report["tally"]["outcome"] in ("tie", "no_quorum"):
            report["notes"].append(
                f"tally_{report['tally']['outcome']}_escalate")
    return report


def _reject_constant(value):
    raise EnsembleVotingError(
        f"non-finite JSON constant {value!r} is not allowed")


def _no_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise EnsembleVotingError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def load_payload(text):
    """Parse a planner payload strictly (no NaN/Infinity/duplicate keys)."""
    if not isinstance(text, str):
        raise EnsembleVotingError("input must be text")
    if len(text) > MAX_INPUT_CHARS:
        raise EnsembleVotingError("input too large")
    if not text.strip():
        raise EnsembleVotingError("empty input")
    try:
        return json.loads(text, parse_constant=_reject_constant,
                          object_pairs_hook=_no_duplicate_keys)
    except EnsembleVotingError:
        raise
    except json.JSONDecodeError as exc:
        raise EnsembleVotingError(f"invalid JSON: {exc}") from exc


def _format_text(report):
    lines = [f"status: {report['status']} "
             f"(target {report['target_voters']} voters, "
             f"private={report['private']})"]
    for voter in report["voters"]:
        flags = f" [{','.join(voter['flags'])}]" if voter["flags"] else ""
        lines.append(
            f"voter {voter['id']}: quality={voter['effective_quality']:.3f} "
            f"weight={voter['weight']:.3f} quota={voter['quota_cost']:g} "
            f"latency={voter['latency_seconds']}{flags}")
    if report["expected_accuracy"] is not None:
        lines.append(
            f"expected accuracy {report['expected_accuracy']:.3f} "
            f"(gain vs single best "
            f"{report['expected_gain_vs_single_best']:+.3f})")
    if report["cost"]:
        lines.append(f"quota units {report['cost']['quota_units']:g}, "
                     f"parallel latency "
                     f"{report['cost']['latency_seconds_parallel']}")
    for entry in report["excluded"]:
        lines.append(f"excluded {entry['id']}: {entry['reason']}")
    if report["tally"]:
        lines.append(f"tally: {report['tally']['outcome']} "
                     f"winner={report['tally']['winner']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="ensemble_voting_flow",
        description="Offline ensemble/self-consistency voting planner")
    parser.add_argument("path", nargs="?", default="-",
                        help="JSON payload file, or - for stdin (default)")
    parser.add_argument("--json", action="store_true",
                        help="emit JSON report")
    parser.add_argument("--voters", type=int, default=None)
    parser.add_argument("--private", action="store_true", default=None)
    parser.add_argument("--quota-budget", type=float, default=None)
    parser.add_argument("--latency-budget", type=float, default=None)
    args = parser.parse_args(argv)
    try:
        text = (sys.stdin.read() if args.path == "-"
                else Path(args.path).read_text(encoding="utf-8"))
        report = plan(load_payload(text), desired_voters=args.voters,
                      private=args.private, quota_budget=args.quota_budget,
                      latency_budget=args.latency_budget)
    except (EnsembleVotingError, OSError, UnicodeDecodeError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(_format_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
