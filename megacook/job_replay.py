"""Offline failed-job replay planner.

Given recorded job history -- remote-queue job rows, a batch checkpoint
manifest, or plain history rows -- decide which failed/expired jobs are
eligible to replay and produce a bounded replay batch plan with an
estimated free-call count.  This module executes nothing: no model calls,
no queue writes, no state changes.  A later, separately gated step would
have to re-submit the planned jobs through the normal router/batch paths,
where the kill switch, the £0 free-model wall, privacy and approval
checks still apply.

Safety properties:

- fail closed: succeeded, paid/unverified, private-blocked, already
  planned, attempt-exhausted, not-yet-due and corrupt jobs are excluded,
  and a blocking flag on *any* recorded row for a job blocks the job
  (a later success in the history always wins over an earlier failure);
- prompt bodies, answers, error text and metadata are never copied into
  the plan or into error messages -- planned jobs carry only their id,
  state, attempt counts, a dedupe key and ``prompt_withheld``;
- duplicates are prevented three ways: repeated rows for one job id,
  the same request hash under different ids, and ids/dedupe keys from a
  prior plan passed back as ``already_planned``;
- corrupt rows (bad ids, non-integer attempts, unknown states, corrupt
  cost/privacy flags) are excluded and counted, never echoed;
- the plan is bounded by ``max_jobs``/``max_calls`` (batch defaults) and
  the input by ``batch.MAX_RECORDS``.

Composition: batch checkpoint loading/status and bounds come from
:mod:`megacook.batch`; when a store is supplied, per-task failed-attempt
counts and model-unavailable markers come from :mod:`megacook.store`;
paid/free verification uses :func:`megacook.config.check_free`; task
classes are validated against :mod:`megacook.routing` (never inferred
from prompt text, which this planner does not read for classification).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone

from . import batch
from .config import (OFFICIAL, PAID_PROVIDERS, TRAINING_MODELS, ConfigError,
                     check_free, provider_allowed)
from .privacy import PRIVATE_VALUES
from .routing import TASK_CLASSES
from .store import model_key

_ELIGIBLE = frozenset({
    "failed", "error", "expired", "lease_expired", "timed_out", "timeout",
    "dead_letter", "parked",
})
_SUCCEEDED = frozenset({
    "done", "ok", "success", "succeeded", "complete", "completed",
})
_ACTIVE = frozenset({"leased", "running", "in_flight", "claimed"})
_WAITING = frozenset({
    "pending", "queued", "cancelled", "canceled", "paused", "waiting",
})
_MAX_ATTEMPTS_CAP = 100_000
_MAX_CALLS_PER_JOB = 1_000


class ReplayPlanError(ValueError):
    """History cannot be planned at all; message never contains row data."""


def _bounded(value, name, lo, hi):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReplayPlanError(f"{name} must be an integer between {lo} and {hi}")
    if isinstance(value, float) and (not math.isfinite(value) or value != int(value)):
        raise ReplayPlanError(f"{name} must be an integer between {lo} and {hi}")
    value = int(value)
    if not lo <= value <= hi:
        raise ReplayPlanError(f"{name} must be an integer between {lo} and {hi}")
    return value


def _valid_id(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    if isinstance(value, int):
        return value
    value = value.strip()
    if not value or len(value) > batch.MAX_ID_CHARS:
        return None
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        return None
    return value


def _safe_text(value, limit=128):
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > limit:
        return None
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        return None
    return value


def _count(value, lo, hi):
    """A recorded count: integral and in range, else None (corrupt)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (not math.isfinite(value) or value != int(value)):
        return None
    value = int(value)
    return value if lo <= value <= hi else None


def _timestamp(value):
    """Epoch seconds from a number or ISO-8601 string, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) and value >= 0 else None
    if isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        stamp = parsed.timestamp()
        return stamp if math.isfinite(stamp) and stamp >= 0 else None
    return None


def _sources(row):
    """Dicts a recorded flag may live in: row, meta, result, result meta."""
    out = [row]
    for key in ("meta", "metadata", "result"):
        sub = row.get(key)
        if isinstance(sub, dict):
            out.append(sub)
            nested = sub.get("meta")
            if isinstance(nested, dict):
                out.append(nested)
    history = row.get("history")
    if isinstance(history, list):
        out.extend(e for e in history[:1000] if isinstance(e, dict))
    return out


def _first(sources, names):
    for source in sources:
        for name in names:
            if source.get(name) is not None:
                return source[name]
    return None


def _flag(sources, names):
    """True if any source sets the flag truthily; 'corrupt' on bad types."""
    seen = False
    for source in sources:
        for name in names:
            if name not in source or source[name] is None:
                continue
            value = source[name]
            if value is True:
                return True
            if value is False:
                seen = True
            elif isinstance(value, str):
                if value.strip().lower() in PRIVATE_VALUES:
                    return True
                seen = True
            else:
                return "corrupt"
    return False if seen else None


def _all(sources, names):
    return [source[name] for source in sources for name in names
            if source.get(name) is not None]


def _state(row, sources, now):
    """(kind, state_label): kind in eligible/succeeded/active/waiting/corrupt.

    Every recorded state field is scanned: a success anywhere (e.g. a
    result outcome contradicting a failed state) blocks replay, and an
    unrecognised state anywhere makes the row corrupt.
    """
    if any(v is True for v in _all(sources, ("success",))):
        return "succeeded", "done"
    states = []
    for raw in _all(sources, ("state", "status", "outcome")):
        if not isinstance(raw, str):
            return "corrupt", None
        states.append(raw.strip().lower().replace("-", "_").replace(" ", "_"))
    if not states:
        if any(v is False for v in _all(sources, ("success",))):
            return "eligible", "failed"
        return "corrupt", None
    if any(s in _SUCCEEDED for s in states):
        return "succeeded", "done"
    known = _ELIGIBLE | _ACTIVE | _WAITING
    if any(s not in known for s in states):
        return "corrupt", None
    eligible = [s for s in states if s in _ELIGIBLE]
    if eligible:
        return "eligible", eligible[0]
    if any(s in _ACTIVE for s in states):
        lease = row.get("lease") if isinstance(row.get("lease"), dict) else {}
        until = _timestamp(lease.get("lease_until_ts", lease.get("lease_until")))
        if until is not None and until <= now:
            return "eligible", "lease_expired"
        return "active", "leased"
    deadline = _timestamp(_first(
        sources, ("expires_ts", "expires_at", "deadline_ts", "deadline")))
    if deadline is not None and deadline <= now \
            and any(s in ("pending", "queued") for s in states):
        return "eligible", "expired"
    return "waiting", states[0]


def _paid_or_unverified(sources, cfg):
    """(blocked, verified_model_key_or_auto_or_None, provider, model_id)."""
    if _flag(sources, ("paid",)) is True or _flag(sources, ("free",)) is False:
        return True, None, None, None
    for source in sources:
        for name in ("cost", "cost_usd", "spent", "spent_usd", "price", "price_usd"):
            if source.get(name) is None:
                continue
            value = source[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or value < 0:
                return True, None, None, None  # corrupt cost: fail closed
            if value > 0:
                return True, None, None, None
    providers = set()
    for value in _all(sources, ("provider",)):
        if not isinstance(value, str) or not value.strip():
            return True, None, None, None
        providers.add(value.strip().lower())
    if len(providers) > 1:
        return True, None, None, None  # contradictory lanes: fail closed
    provider = next(iter(providers)) if providers else None
    models = set()
    for value in _all(sources, ("model", "model_id")):
        if isinstance(value, dict):
            if value.get("paid") is True or value.get("free") is False:
                return True, None, None, None
            value = value.get("id")
        if not isinstance(value, str) or not value.strip():
            return True, None, None, None
        models.add(value.strip())
    if len(models) > 1 and provider is not None:
        # Every recorded model must verify free below; check them all by
        # keeping the set and validating each against the provider.
        extra = ()
        if isinstance(cfg, dict) and isinstance(cfg.get("extra_providers"), dict):
            extra = tuple(cfg["extra_providers"])
        if provider in PAID_PROVIDERS or not provider_allowed(provider, extra):
            return True, None, provider, None
        for candidate in models:
            try:
                check_free(provider, {"id": candidate, "free": True}, extra=extra)
            except ConfigError:
                return True, None, provider, candidate
    for candidate in models:
        prefix, _, rest = candidate.partition("/")
        if prefix.lower() in PAID_PROVIDERS:
            return True, None, prefix.lower(), rest
        if rest in TRAINING_MODELS.get(prefix.lower(), ()):
            return False, None, prefix.lower(), rest
    model = next(iter(models)) if len(models) == 1 else None
    if model == "auto" and provider is None:
        return False, "auto", None, None
    if provider is None and model and "/" in model:
        prefix, _, rest = model.partition("/")
        if prefix.lower() in OFFICIAL or prefix.lower() in PAID_PROVIDERS \
                or prefix.lower() in TRAINING_MODELS:
            provider, model = prefix.lower(), rest
        else:
            # Unrecognised "provider/model" label (e.g. a batch fake): the
            # replay would route via auto, so drop the label, keep the job.
            return False, None, None, None
    if provider is None:
        return False, None, None, None
    extra = ()
    if isinstance(cfg, dict) and isinstance(cfg.get("extra_providers"), dict):
        extra = tuple(cfg["extra_providers"])
    if provider in PAID_PROVIDERS or not provider_allowed(provider, extra):
        return True, None, provider, model
    if model:
        try:
            check_free(provider, {"id": model, "free": True}, extra=extra)
        except ConfigError:
            return True, None, provider, model
        return False, model_key(provider, model), provider, model
    return False, None, provider, None


def _private_blocked(sources, provider, model):
    flag = _flag(sources, ("private", "private_blocked", "local_only"))
    if flag is True or flag == "corrupt":
        return True
    for source in sources:
        for name in ("privacy", "classification", "trust"):
            value = source.get(name)
            if isinstance(value, str) and value.strip().lower() in (
                    "private", "blocked", "local_only"):
                return True
        headers = source.get("headers")
        if isinstance(headers, dict):
            for key, value in headers.items():
                if str(key).lower() == "x-megacook-private" and isinstance(value, str) \
                        and value.strip().lower() in PRIVATE_VALUES:
                    return True
    # Training-data lanes may only receive proven-public requests; an
    # offline planner cannot prove that, so do not plan a replay onto one.
    if provider and model and model in TRAINING_MODELS.get(provider, ()):
        return True
    return False


def _normalise(row, index, now, cfg):
    """Internal record for one row, or {'corrupt': True, ...}."""
    if not isinstance(row, dict):
        return {"corrupt": True, "job_id": None, "index": index}
    sources = _sources(row)
    job_id = _valid_id(_first([row], ("id", "job_id", "task_id", "record_id")))
    if job_id is None:
        return {"corrupt": True, "job_id": None, "index": index}
    kind, state = _state(row, sources, now)
    if kind == "corrupt":
        return {"corrupt": True, "job_id": job_id, "index": index}

    # Numeric fields are aggregated across every source (max attempts/calls,
    # min cap, latest not-before): a contradictory nested value must not
    # understate how much a job has already been tried.
    def aggregate(names, lo, hi, default, pick):
        values = [_count(v, lo, hi) for v in _all(sources, names)]
        if any(v is None for v in values):
            return None
        return pick(values) if values else default

    attempts = aggregate(("attempts", "attempt", "retries", "_retries"),
                         0, _MAX_ATTEMPTS_CAP, 0, max)
    row_max = aggregate(("max_attempts",), 1, _MAX_ATTEMPTS_CAP, None, min)
    calls = aggregate(("estimated_calls", "calls_per_job"),
                      1, _MAX_CALLS_PER_JOB, 1, max)
    replay_count = aggregate(("replay_count",), 0, _MAX_ATTEMPTS_CAP, 0, max)
    if attempts is None or calls is None or replay_count is None \
            or (row_max is None and _all(sources, ("max_attempts",))):
        return {"corrupt": True, "job_id": job_id, "index": index}

    hashes = set()
    for value in _all(sources, ("req_hash", "request_hash", "prompt_hash",
                                "dedupe_key", "idempotency_key")):
        cleaned = _safe_text(value, limit=512) if isinstance(value, str) else None
        if cleaned is None:
            return {"corrupt": True, "job_id": job_id, "index": index}
        hashes.add(cleaned)
    if len(hashes) > 1:
        return {"corrupt": True, "job_id": job_id, "index": index}
    req_hash = next(iter(hashes)) if hashes else None

    not_befores = [_timestamp(v) for v in _all(
        sources, ("not_before", "_not_before", "retry_at", "next_retry_ts"))]
    if any(v is None for v in not_befores):
        return {"corrupt": True, "job_id": job_id, "index": index}
    not_before = max(not_befores) if not_befores else None

    stamp = None
    for name in ("finished_ts", "finished_at", "failed_ts", "failed_at",
                 "created_ts", "created_at"):
        value = _first(sources, (name,))
        if value is not None:
            stamp = _timestamp(value)
            if stamp is None:
                return {"corrupt": True, "job_id": job_id, "index": index}
            break

    paid, model_label, provider, model_id = _paid_or_unverified(sources, cfg)
    task_class = _first(sources, ("task_class", "category", "task"))
    return {
        "corrupt": False, "job_id": job_id, "index": index,
        "kind": kind, "state": state, "attempts": attempts,
        "row_max": row_max, "calls": calls, "req_hash": req_hash,
        "not_before": not_before, "stamp": stamp,
        "paid": paid, "model_label": model_label,
        "provider": provider, "model_id": model_id,
        "private": _private_blocked(sources, provider, model_id),
        "already": _flag(sources, ("replay_planned", "replayed", "planned")) is True
                   or replay_count >= 1,
        "task_class": task_class if task_class in TASK_CLASSES else None,
    }


def _manifest_rows(manifest):
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise ReplayPlanError("batch checkpoint has an unknown format")
    order = manifest.get("order")
    results = manifest.get("results")
    if not isinstance(order, list) or not isinstance(results, dict):
        raise ReplayPlanError("batch checkpoint has an unknown format")
    if len(order) > batch.MAX_RECORDS or len(results) > batch.MAX_RECORDS:
        raise ReplayPlanError("batch history is too large; refusing")
    rows = []
    seen_keys = set()
    for key in order:
        if not isinstance(key, (str, int)) or isinstance(key, bool):
            rows.append({"id": None, "state": "failed"})  # counted corrupt
            continue
        seen_keys.add(key)
        job_id = key
        if isinstance(key, str):
            try:
                decoded = json.loads(key)
            except ValueError:
                decoded = key
            if isinstance(decoded, (str, int)) and not isinstance(decoded, bool):
                job_id = decoded
        result = results.get(key)
        if result is None:
            rows.append({"id": job_id, "state": "pending"})
        elif isinstance(result, dict):
            rows.append({"id": job_id, **result})
        else:
            rows.append({"id": job_id, "state": "failed", "attempts": "corrupt"})
    for key, result in results.items():
        if key not in seen_keys:
            rows.append({"id": key, **result} if isinstance(result, dict)
                        else {"id": key, "state": "failed", "attempts": "corrupt"})
    return rows


def _extract_rows(history):
    if isinstance(history, (list, tuple)):
        rows = list(history)
    elif isinstance(history, dict) and isinstance(history.get("jobs"), list):
        rows = list(history["jobs"])
    elif isinstance(history, dict) and ("results" in history or "order" in history):
        rows = _manifest_rows(history)
    else:
        raise ReplayPlanError(
            "history must be a list of job rows, a {'jobs': [...]} state, "
            "or a batch checkpoint manifest")
    if len(rows) > batch.MAX_RECORDS:
        raise ReplayPlanError("job history is too large; refusing")
    return rows


def _already_keys(already_planned):
    keys = set()
    if already_planned is None:
        return keys
    if isinstance(already_planned, dict):
        jobs = already_planned.get("jobs")
        if not isinstance(jobs, list):
            raise ReplayPlanError("already_planned plan has no jobs list")
        for job in jobs:
            if isinstance(job, dict):
                for name in ("job_id", "dedupe_key"):
                    if isinstance(job.get(name), (str, int)):
                        keys.add(str(job[name]))
        return keys
    if isinstance(already_planned, (str, int)) and not isinstance(already_planned, bool):
        return {str(already_planned)}
    try:
        items = list(already_planned)
    except TypeError:
        raise ReplayPlanError("already_planned must be ids or a prior plan") from None
    if len(items) > batch.MAX_RECORDS:
        raise ReplayPlanError("already_planned is too large; refusing")
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (str, int)):
            raise ReplayPlanError("already_planned must contain only job ids")
        keys.add(str(item))
    return keys


def plan_replay(history, *, now=None, max_jobs=batch.DEFAULT_MAX_CALLS,
                max_calls=None, max_attempts=None, already_planned=None,
                store=None, cfg=None):
    """Plan (never execute) a replay of failed/expired jobs in ``history``.

    Returns a JSON-safe dict: planned ``jobs`` (prompt bodies withheld),
    ``excluded`` jobs with reasons, ``counts``, ``estimated_free_calls``
    and a ``batch`` summary shaped like ``batch.dry_run_records`` output.
    """
    if now is None:
        now = time.time()
    if isinstance(now, bool) or not isinstance(now, (int, float)) \
            or not math.isfinite(now) or now < 0:
        raise ReplayPlanError("now must be a finite epoch timestamp")
    now = float(now)
    max_jobs = _bounded(max_jobs, "max_jobs", 1, batch.MAX_RECORDS)
    max_calls = max_jobs if max_calls is None else _bounded(
        max_calls, "max_calls", 0, batch.MAX_CALLS_CAP)
    if max_attempts is not None:
        max_attempts = _bounded(max_attempts, "max_attempts", 1, _MAX_ATTEMPTS_CAP)
    already = _already_keys(already_planned)
    rows = _extract_rows(history)

    excluded = []
    groups = {}
    order = []
    duplicates = 0
    corrupt = 0
    for index, row in enumerate(rows):
        record = _normalise(row, index, now, cfg)
        if record["corrupt"] and record["job_id"] is None:
            corrupt += 1
            excluded.append({"job_id": None, "index": index, "reason": "corrupt"})
            continue
        key = (type(record["job_id"]).__name__, record["job_id"])
        if key not in groups:
            groups[key] = []
            order.append(key)
        else:
            duplicates += 1
        groups[key].append(record)

    candidates = []
    for key in order:
        records = groups[key]
        job_id = records[0]["job_id"]
        hashes = {r["req_hash"] for r in records if not r["corrupt"] and r["req_hash"]}
        reason = None
        if any(r["corrupt"] for r in records) or len(hashes) > 1:
            reason = "corrupt"
            corrupt += sum(1 for r in records if r["corrupt"]) or 1
        elif any(r["kind"] == "succeeded" for r in records):
            reason = "succeeded"
        elif any(r["private"] for r in records):
            reason = "private_blocked"
        elif any(r["paid"] for r in records):
            reason = "paid_or_unverified"
        elif any(r["already"] for r in records) or str(job_id) in already \
                or (hashes and next(iter(hashes)) in already):
            reason = "already_planned"
        elif not any(r["kind"] == "eligible" for r in records):
            reason = "active" if any(r["kind"] == "active" for r in records) \
                else "not_failed"
        if reason:
            excluded.append({"job_id": job_id, "reason": reason})
            continue

        eligible = [r for r in records if r["kind"] == "eligible"]
        rep = eligible[0]
        attempts = max(r["attempts"] for r in records)
        caps = [r["row_max"] for r in records if r["row_max"] is not None]
        if max_attempts is not None:
            caps.append(max_attempts)
        cap = min(caps) if caps else None
        req_hash = next(iter(hashes)) if hashes else None
        dedupe_key = "replay:" + hashlib.sha256(json.dumps(
            [str(job_id), req_hash or ""], sort_keys=True).encode()).hexdigest()[:32]
        if dedupe_key in already:
            excluded.append({"job_id": job_id, "reason": "already_planned"})
            continue
        if cap is not None and attempts >= cap:
            excluded.append({"job_id": job_id, "reason": "attempts_exhausted"})
            continue
        not_before = max((r["not_before"] or 0.0) for r in records)
        if not_before > now:
            excluded.append({"job_id": job_id, "reason": "not_due",
                             "retry_at": not_before})
            continue
        if store is not None:
            try:
                store_attempts = _count(store.task_attempts(str(job_id)),
                                        0, _MAX_ATTEMPTS_CAP)
                model_gone = bool(rep["provider"] and rep["model_id"]) and bool(
                    store.unavailable(
                        f"unavailable_model:{model_key(rep['provider'], rep['model_id'])}"))
            except Exception:
                store_attempts, model_gone = None, False
            if store_attempts is None:
                excluded.append({"job_id": job_id, "reason": "store_unavailable"})
                continue
            attempts = max(attempts, store_attempts)
            if cap is not None and attempts >= cap:
                excluded.append({"job_id": job_id, "reason": "attempts_exhausted"})
                continue
            if model_gone:
                excluded.append({"job_id": job_id, "reason": "model_unavailable"})
                continue
        stamps = [r["stamp"] for r in records if r["stamp"] is not None]
        candidates.append({
            "job_id": job_id,
            "source_state": rep["state"],
            "reason": "expired" if rep["state"] in ("expired", "lease_expired")
                      else "failed",
            "attempts": attempts,
            "max_attempts": cap,
            "estimated_calls": max(r["calls"] for r in records),
            "dedupe_key": dedupe_key,
            "req_hash": req_hash,
            "model": rep["model_label"],
            "task_class": rep["task_class"],
            "prompt_withheld": True,
            "_stamp": min(stamps) if stamps else None,
            "_index": records[0]["index"],
        })

    candidates.sort(key=lambda c: (c["_stamp"] is None, c["_stamp"] or 0.0,
                                   c["_index"]))
    jobs = []
    seen_hashes = set()
    estimated = 0
    eligible_count = 0
    for cand in candidates:
        if cand["req_hash"] and cand["req_hash"] in seen_hashes:
            duplicates += 1
            excluded.append({"job_id": cand["job_id"], "reason": "duplicate"})
            continue
        if cand["req_hash"]:
            seen_hashes.add(cand["req_hash"])
        eligible_count += 1
        if len(jobs) >= max_jobs or estimated + cand["estimated_calls"] > max_calls:
            excluded.append({"job_id": cand["job_id"], "reason": "over_limit"})
            continue
        estimated += cand["estimated_calls"]
        jobs.append({k: v for k, v in cand.items() if not k.startswith("_")})

    return {
        "kind": "job_replay_plan",
        "dry_run": True,
        "executes": False,
        "generated_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "jobs": jobs,
        "excluded": excluded,
        "counts": {
            "seen": len(rows),
            "eligible": eligible_count,
            "planned": len(jobs),
            "excluded": len(excluded),
            "duplicates": duplicates,
            "corrupt": corrupt,
        },
        "estimated_free_calls": estimated,
        "max_jobs": max_jobs,
        "max_calls": max_calls,
        "batch": {
            "kind": "run",
            "dry_run": True,
            "records": len(jobs),
            "estimated_calls": estimated,
            "max_calls": max_calls,
            "exceeds_max_calls": estimated > max_calls,
        },
    }


def plan_from_manifest(manifest, **kwargs):
    """Plan a replay from a batch checkpoint manifest dict."""
    rows = _manifest_rows(manifest)
    plan = plan_replay(rows, **kwargs)
    plan["source"] = {
        "kind": _safe_text(manifest.get("kind")),
        "batch_id": _safe_text(manifest.get("batch_id")),
        "batch_status": _safe_text(manifest.get("status")),
    }
    return plan


def plan_from_batch_state(state_dir, **kwargs):
    """Plan a replay from a batch checkpoint directory (read-only)."""
    try:
        manifest = batch.load_manifest(state_dir)
        status = batch.batch_status(state_dir, manifest=manifest)
    except batch.BatchError:
        raise ReplayPlanError("batch checkpoint is missing or corrupt") from None
    plan = plan_from_manifest(manifest, **kwargs)
    plan["source"]["batch_status"] = _safe_text(status.get("status"))
    return plan
