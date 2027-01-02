"""Worker skill-matrix assignment planning.

Answers "which worker/model is best for this job category, and which jobs
go where?" by combining three things that already exist:

- measured per-model, per-category quality (``quality.QualityStore`` or an
  equivalent mapping of scores),
- the caller's routing order (the worker list order: configured preference
  / ranked free models, exactly as ``routing.order_for_task`` returns), and
- per-worker category restrictions, availability and capacity.

This is pure planning. Nothing is dispatched, leased, claimed or sent, no
gate is consulted or weakened (callers pass only workers that already
passed the free allowlist, privacy, kill-switch and spend walls), and the
plan carries ids, categories, scores and counts only -- never job text,
prompts, tokens or any other field of the inputs.

Ranking rules, per category:

- A worker with enough samples (``min_samples`` effective samples, the
  same gate ``QualityStore.summary`` uses) is *measured* and always beats
  a thin-sample worker, however perfect the thin score looks.
- Within a tier, workers rank by shrinkage-adjusted quality: the measured
  quality pulled toward the neutral prior (0.5) with a prior weight, so
  0.9 on one sample does not outrank 0.6 on two, and an unknown worker
  (adjusted = prior) sits between known-good and known-bad thin records.
- A measured record with repeated catastrophic failures is demoted by the
  same factor ``quality.explain_order`` applies.
- Exact ties break by routing order, deterministically.
- With no measured worker, the best thin/unknown worker is used and the
  assignment is labelled ``thin_sample_fallback`` -- or refused outright
  with ``allow_thin_fallback=False``.

Jobs that cannot be placed get a specific reason (``missing_category``,
``invalid_category``, ``not_pending``, ``no_candidates``,
``no_available_worker``, ``no_worker_for_category``,
``pinned_model_unavailable``, ``thin_sample_only``,
``below_min_quality``, ``capacity_exhausted``) instead of a generic
failure. Malformed shapes (duplicate ids, missing identity, unbounded
inputs, invalid parameters) raise :class:`WorkerSkillError`; malformed
*scores* are ignored as evidence, never clamped into believability.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

from .quality import (
    CATASTROPHIC_FACTOR, CATASTROPHIC_MIN, PRIOR_QUALITY, normalize_category,
)

__all__ = ["WorkerSkillError", "plan_assignments", "skill_matrix"]

MAX_JOBS = 10_000
MAX_WORKERS = 1_000
MAX_CATEGORIES = 64
MAX_ID_CHARS = 256
MAX_SAMPLES = 1_000_000
# Shrinkage prior weight: a thin record needs several samples before its
# adjusted quality moves far from the neutral prior.
PRIOR_WEIGHT = 3.0
DEFAULT_MIN_SAMPLES = 3

_PENDING_STATES = frozenset({"pending", "queued", "ready", "waiting"})
# Reverse of quality.CATEGORY_ALIASES, for looking a category up in a
# score mapping that keyed it by an alias spelling.
_CATEGORY_ALIASES = {
    "code": ("coding",),
    "extraction": ("structured_extraction",),
    "summarising": ("summarisation", "summarization"),
    "tool_calling": ("tool-calling", "tools"),
}


class WorkerSkillError(ValueError):
    """Malformed planning input (shape, duplicates, bounds, parameters)."""


# --- validation helpers ------------------------------------------------------

def _bounded_list(value, what, limit):
    if isinstance(value, (str, bytes, Mapping)) or value is None:
        raise WorkerSkillError(f"{what} must be a list")
    try:
        iterator = iter(value)
    except TypeError:
        raise WorkerSkillError(f"{what} must be a list") from None
    out = []
    for item in iterator:
        out.append(item)
        if len(out) > limit:
            raise WorkerSkillError(f"too many {what} (limit {limit})")
    return out


def _clean_id(value, what):
    if not isinstance(value, str):
        raise WorkerSkillError(f"{what} must be a string")
    text = value.strip()
    if not text or len(text) > MAX_ID_CHARS or \
            any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        raise WorkerSkillError(f"invalid {what}")
    return text


def _check_params(min_samples, min_quality, allow_thin_fallback,
                  max_per_worker):
    if isinstance(min_samples, bool) or \
            not isinstance(min_samples, (int, float)) or \
            not math.isfinite(min_samples) or \
            not 0 <= min_samples <= MAX_SAMPLES:
        raise WorkerSkillError("min_samples must be a finite number >= 0")
    if min_quality is not None and (
            isinstance(min_quality, bool) or
            not isinstance(min_quality, (int, float)) or
            not math.isfinite(min_quality) or
            not 0.0 <= min_quality <= 1.0):
        raise WorkerSkillError("min_quality must be between 0 and 1")
    if not isinstance(allow_thin_fallback, bool):
        raise WorkerSkillError("allow_thin_fallback must be a bool")
    if max_per_worker is not None and (
            isinstance(max_per_worker, bool) or
            not isinstance(max_per_worker, int) or max_per_worker < 0):
        raise WorkerSkillError("max_per_worker must be an int >= 0")


# --- workers -----------------------------------------------------------------

class _Worker:
    __slots__ = ("index", "worker_id", "provider", "model", "bare_model",
                 "categories", "available", "capacity")

    def __init__(self, index, worker_id, provider, model, categories,
                 available, capacity):
        self.index = index
        self.worker_id = worker_id
        self.provider = provider
        self.model = model
        if model and provider and model.startswith(provider + "/"):
            self.bare_model = model[len(provider) + 1:]
        elif model and "/" in model:
            self.bare_model = model.split("/", 1)[1]
        else:
            self.bare_model = model
        self.categories = categories      # frozenset, or None = any
        self.available = available
        self.capacity = capacity          # int, or None = unlimited


def _worker_categories(raw):
    value = None
    for key in ("categories", "allowed_categories", "category",
                "task_classes", "classes"):
        if raw.get(key) is not None:
            value = raw[key]
            break
    if value is None:
        return None
    if isinstance(value, str):
        value = [value]
    cats = set()
    for item in _bounded_list(value, "worker categories", MAX_CATEGORIES):
        category = normalize_category(item)
        if not category:
            raise WorkerSkillError(f"invalid worker category {item!r}")
        cats.add(category)
    return frozenset(cats)


def _parse_worker(raw, index):
    provider = model = worker_id = None
    categories = None
    available = True
    capacity = None
    if isinstance(raw, (tuple, list)):
        if len(raw) != 2:
            raise WorkerSkillError("worker tuple must be (provider, model)")
        provider = _clean_id(raw[0], "provider")
        bare = _clean_id(raw[1], "model")
        model = worker_id = f"{provider}/{bare}"
    elif isinstance(raw, str):
        text = _clean_id(raw, "worker")
        worker_id = model = text
        provider = text.split("/", 1)[0] if "/" in text else None
    elif isinstance(raw, Mapping):
        if raw.get("worker_id") is not None:
            worker_id = _clean_id(raw["worker_id"], "worker_id")
        elif raw.get("id") is not None:
            worker_id = _clean_id(raw["id"], "worker_id")
        elif raw.get("name") is not None:
            worker_id = _clean_id(raw["name"], "worker_id")
        if raw.get("provider") is not None:
            provider = _clean_id(raw["provider"], "provider")
        if raw.get("model") is not None:
            model = _clean_id(raw["model"], "model")
        if model is not None and provider and \
                not model.startswith(provider + "/"):
            model = f"{provider}/{model}"
        elif model is not None and "/" in model and provider is None:
            provider = model.split("/", 1)[0]
        if worker_id is None:
            worker_id = model
        if model is None:
            model = worker_id
            if provider is None and model and "/" in model:
                provider = model.split("/", 1)[0]
        categories = _worker_categories(raw)
        for key in ("available", "healthy", "enabled"):
            if raw.get(key) is False or raw.get(key) == 0 and \
                    not isinstance(raw.get(key), bool) and \
                    isinstance(raw.get(key), (int, float)):
                available = False
        state = raw.get("state") or raw.get("status")
        if isinstance(state, str) and state.strip().lower() in (
                "down", "offline", "unavailable", "disabled", "stopped"):
            available = False
        if raw.get("capacity") is not None:
            capacity = raw["capacity"]
            if isinstance(capacity, bool) or \
                    not isinstance(capacity, int) or capacity < 0:
                raise WorkerSkillError("worker capacity must be an int >= 0")
            capacity = min(capacity, MAX_JOBS)
    else:
        raise WorkerSkillError("worker must be a (provider, model) pair, "
                               "a model string, or a mapping")
    if not worker_id:
        raise WorkerSkillError("worker has no identity "
                               "(worker_id, provider/model, or model)")
    if len(worker_id) > MAX_ID_CHARS or \
            (model and len(model) > MAX_ID_CHARS):
        raise WorkerSkillError("worker identity too long")
    return _Worker(index, worker_id, provider, model, categories,
                   available, capacity)


def _parse_workers(workers, max_per_worker):
    parsed = []
    seen = set()
    for index, raw in enumerate(_bounded_list(workers, "workers",
                                               MAX_WORKERS)):
        worker = _parse_worker(raw, index)
        if worker.worker_id in seen:
            raise WorkerSkillError(
                f"duplicate worker_id {worker.worker_id!r}")
        seen.add(worker.worker_id)
        if max_per_worker is not None:
            cap = min(max_per_worker, MAX_JOBS)
            worker.capacity = cap if worker.capacity is None \
                else min(worker.capacity, cap)
        parsed.append(worker)
    return parsed


# --- jobs --------------------------------------------------------------------

class _Job:
    __slots__ = ("job_id", "category", "category_state", "pending", "pin")

    def __init__(self, job_id, category, category_state, pending, pin):
        self.job_id = job_id
        self.category = category            # normalized, or None
        self.category_state = category_state  # ok / missing / invalid
        self.pending = pending
        self.pin = pin                      # pinned model string, or None


def _job_category(raw):
    """(category, state) from batch / queue / plain job shapes."""
    meta = raw.get("meta") if isinstance(raw.get("meta"), Mapping) else {}
    candidates = [raw.get("category"), raw.get("task"),
                  meta.get("category"), meta.get("task")]
    kind = raw.get("kind")
    if isinstance(kind, str) and kind.strip().lower() != "prompt":
        candidates.append(kind)
    for value in candidates:
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        category = normalize_category(value)
        return (category, "ok") if category else (None, "invalid")
    return None, "missing"


def _parse_job(raw):
    if isinstance(raw, (tuple, list)):
        if len(raw) != 2:
            raise WorkerSkillError("job tuple must be (id, category)")
        raw = {"id": raw[0], "category": raw[1]}
    if not isinstance(raw, Mapping):
        raise WorkerSkillError("job must be a mapping or (id, category)")
    job_id = raw.get("id")
    if job_id is None:
        job_id = raw.get("job_id")
    job_id = _clean_id(job_id, "job id")
    category, state = _job_category(raw)
    status = raw.get("state")
    if status is None:
        status = raw.get("status")
    pending = status is None or (
        isinstance(status, str) and
        status.strip().lower() in _PENDING_STATES)
    meta = raw.get("meta") if isinstance(raw.get("meta"), Mapping) else {}
    pin = raw.get("model")
    if pin is None:
        pin = raw.get("pinned_model")
    if pin is None:
        pin = meta.get("model")
    if isinstance(pin, str):
        pin = pin.strip()
        if not pin or pin.lower() == "auto":
            pin = None
    elif pin is not None:
        pin = ""        # malformed pin: matches no worker, specific reason
    return _Job(job_id, category, state, pending, pin)


def _parse_jobs(jobs):
    parsed = []
    seen = set()
    for raw in _bounded_list(jobs, "jobs", MAX_JOBS):
        job = _parse_job(raw)
        if job.job_id in seen:
            raise WorkerSkillError(f"duplicate job id {job.job_id!r}")
        seen.add(job.job_id)
        parsed.append(job)
    return parsed


# --- quality evidence --------------------------------------------------------

def _valid_score(entry):
    """Normalize one score entry, or None if it is not usable evidence.

    Out-of-range, NaN/inf, bool and malformed scores are ignored outright
    (never clamped): a corrupt record must not become believable quality.
    """
    if isinstance(entry, (tuple, list)):
        if len(entry) != 2:
            return None
        entry = {"quality": entry[0], "samples": entry[1]}
    elif isinstance(entry, (int, float)) and not isinstance(entry, bool):
        entry = {"quality": entry, "samples": 0}
    if not isinstance(entry, Mapping):
        return None
    quality = entry.get("quality")
    if quality is None:
        quality = entry.get("score")
    if isinstance(quality, bool) or \
            not isinstance(quality, (int, float)) or \
            not math.isfinite(quality) or not 0.0 <= quality <= 1.0:
        return None
    samples = entry.get("samples")
    if samples is None:
        samples = entry.get("n")
    if samples is None and isinstance(
            entry.get("effective_samples"), (int, float)) and \
            not isinstance(entry.get("effective_samples"), bool):
        samples = entry["effective_samples"]
    if samples is None:
        samples = 0
    if isinstance(samples, bool) or \
            not isinstance(samples, (int, float)) or \
            not math.isfinite(samples) or samples < 0:
        return None
    effective = entry.get("effective_samples")
    if effective is None:
        effective = samples
    if isinstance(effective, bool) or \
            not isinstance(effective, (int, float)) or \
            not math.isfinite(effective) or effective < 0:
        return None
    catastrophic = entry.get("catastrophic", 0)
    if isinstance(catastrophic, bool) or \
            not isinstance(catastrophic, (int, float)) or \
            not math.isfinite(catastrophic) or catastrophic < 0:
        catastrophic = 0
    return {
        "quality": float(quality),
        "samples": min(int(samples), MAX_SAMPLES),
        # Decayed effective samples can never exceed the raw count; an
        # inflated effective_samples must not fake a measured record.
        "effective_samples": min(float(effective), float(samples),
                                 float(MAX_SAMPLES)),
        "catastrophic": min(int(catastrophic), MAX_SAMPLES),
        "sufficient_flag": entry.get("sufficient"),
    }


class _Evidence:
    """Quality lookup by worker id, then model key, then bare model."""

    def __init__(self, quality, min_samples):
        self.min_samples = min_samples
        self.mapping = None
        self.store = None
        if quality is None:
            pass
        elif isinstance(quality, Mapping):
            self.mapping = quality
        elif callable(getattr(quality, "summary", None)):
            self.store = quality
        else:
            raise WorkerSkillError(
                "quality must be None, a mapping, or a QualityStore")

    def _from_mapping(self, worker, category):
        keys = [worker.worker_id, worker.model, worker.bare_model]
        if worker.provider and worker.bare_model:
            keys.append((worker.provider, worker.bare_model))
        seen = set()
        for key in keys:
            if key is None or key in seen:
                continue
            seen.add(key)
            by_category = self.mapping.get(key)
            if not isinstance(by_category, Mapping):
                continue
            for name in (category,) + _CATEGORY_ALIASES.get(category, ()):
                if name in by_category:
                    score = _valid_score(by_category[name])
                    if score is not None:
                        return score
        return None

    def _from_store(self, worker, category):
        for key in dict.fromkeys(
                k for k in (worker.model, worker.worker_id) if k):
            info = self.store.summary(
                key, category, min_samples=self.min_samples)
            if not isinstance(info, Mapping):
                continue
            score = _valid_score(info)
            # A store summary with no events reports the neutral prior;
            # that is absence of evidence, not a measured 0.5.
            if score is not None and score["samples"] > 0:
                return score
        return None

    def score(self, worker, category):
        if self.mapping is not None:
            return self._from_mapping(worker, category)
        if self.store is not None:
            return self._from_store(worker, category)
        return None


def _rank_row(worker, category, evidence, min_samples):
    score = evidence.score(worker, category)
    if score is None:
        quality = None
        samples = 0
        effective = 0.0
        catastrophic = 0
        sufficient = False
        adjusted = PRIOR_QUALITY
    else:
        quality = score["quality"]
        samples = score["samples"]
        effective = score["effective_samples"]
        catastrophic = score["catastrophic"]
        sufficient = effective > 0 and effective >= min_samples and \
            score["sufficient_flag"] is not False
        adjusted = (quality * effective + PRIOR_QUALITY * PRIOR_WEIGHT) / \
            (effective + PRIOR_WEIGHT)
        if sufficient and catastrophic >= CATASTROPHIC_MIN:
            adjusted *= CATASTROPHIC_FACTOR
    return {
        "worker": worker,
        "category": category,
        "quality": None if quality is None else round(quality, 6),
        "adjusted_quality": round(adjusted, 6),
        "samples": samples,
        "effective_samples": round(effective, 4),
        "catastrophic": catastrophic,
        "sufficient": sufficient,
        "basis": "measured" if sufficient else "thin_sample_fallback",
        "_adjusted": adjusted,
        "_key": (0 if sufficient else 1, -adjusted, worker.index),
    }


def _ranked(workers, category, evidence, min_samples):
    rows = [_rank_row(w, category, evidence, min_samples) for w in workers]
    rows.sort(key=lambda r: r["_key"])
    return rows


def _public_row(row, rank=None):
    worker = row["worker"]
    out = {
        "worker_id": worker.worker_id,
        "provider": worker.provider,
        "model": worker.model,
        "category": row["category"],
        "basis": row["basis"],
        "quality": row["quality"],
        "adjusted_quality": row["adjusted_quality"],
        "samples": row["samples"],
        "effective_samples": row["effective_samples"],
        "catastrophic": row["catastrophic"],
        "sufficient": row["sufficient"],
        "available": worker.available,
    }
    if rank is not None:
        out["rank"] = rank
    return out


# --- planning ----------------------------------------------------------------

def plan_assignments(jobs, workers, quality=None, *,
                     min_samples=DEFAULT_MIN_SAMPLES,
                     allow_thin_fallback=True, min_quality=None,
                     max_per_worker=None):
    """Plan which worker each pending job should go to. Pure; no dispatch.

    ``jobs`` are batch records (``id`` + ``category``/``task``), remote
    queue jobs (``id``, ``kind``, ``state``, ``meta.category``, pinned
    ``model``), plain ``{"id", "category"}`` mappings, or ``(id,
    category)`` pairs. ``workers`` are ``(provider, model)`` pairs in
    routing order, model strings, or mappings with ``worker_id`` /
    ``provider`` / ``model`` plus optional ``categories``, ``available``
    and ``capacity``. ``quality`` is a ``QualityStore``, a
    ``{worker-or-model: {category: {quality, samples, ...}}}`` mapping,
    or None.

    Returns ``assignments`` / ``unassigned`` (input order, specific
    reasons), ``by_category`` best-fit summary, ``by_worker`` load, and
    ``counts``. Ids, categories, scores and counts only.
    """
    _check_params(min_samples, min_quality, allow_thin_fallback,
                  max_per_worker)
    parsed_jobs = _parse_jobs(jobs)
    parsed_workers = _parse_workers(workers, max_per_worker)
    evidence = _Evidence(quality, min_samples)

    remaining = {w.worker_id: w.capacity for w in parsed_workers}
    by_worker = {
        w.worker_id: {
            "worker_id": w.worker_id, "provider": w.provider,
            "model": w.model, "available": w.available,
            "capacity": w.capacity, "assigned": 0, "categories": {},
        } for w in parsed_workers
    }
    # Category-level best fit ignores per-job pins and capacity: it is the
    # answer to "who is best for this category", even once they fill up.
    category_rows = {}

    def best_for_category(category):
        if category not in category_rows:
            pool = [w for w in parsed_workers if w.available and
                    (w.categories is None or category in w.categories)]
            ranked = _ranked(pool, category, evidence, min_samples)
            category_rows[category] = ranked
        return category_rows[category]

    assignments = []
    unassigned = []

    def refuse(job, reason):
        unassigned.append({"job_id": job.job_id,
                           "category": job.category, "reason": reason})

    for job in parsed_jobs:
        if not job.pending:
            refuse(job, "not_pending")
            continue
        if job.category_state == "missing":
            refuse(job, "missing_category")
            continue
        if job.category_state == "invalid":
            refuse(job, "invalid_category")
            continue
        category = job.category
        if not parsed_workers:
            refuse(job, "no_candidates")
            continue
        available = [w for w in parsed_workers if w.available]
        if not available:
            refuse(job, "no_available_worker")
            continue
        pool = available
        if job.pin is not None:
            pool = [w for w in available if job.pin in (
                w.model, w.bare_model, w.worker_id,
                (w.model or "").rsplit("/", 1)[-1])]
            if not pool:
                refuse(job, "pinned_model_unavailable")
                continue
        pool = [w for w in pool
                if w.categories is None or category in w.categories]
        if not pool:
            refuse(job, "pinned_model_unavailable" if job.pin is not None
                   else "no_worker_for_category")
            continue
        ranked = _ranked(pool, category, evidence, min_samples)
        eligible = [r for r in ranked
                    if allow_thin_fallback or r["sufficient"]]
        if min_quality is not None:
            passing = [r for r in eligible
                       if r["_adjusted"] >= min_quality]
        else:
            passing = eligible
        if not passing:
            if eligible:
                refuse(job, "below_min_quality")
            elif any(r["sufficient"] for r in ranked):
                refuse(job, "below_min_quality")
            else:
                refuse(job, "thin_sample_only")
            continue
        chosen = None
        for row in passing:
            left = remaining[row["worker"].worker_id]
            if left is None or left > 0:
                chosen = row
                break
        if chosen is None:
            refuse(job, "capacity_exhausted")
            continue
        worker = chosen["worker"]
        if remaining[worker.worker_id] is not None:
            remaining[worker.worker_id] -= 1
        load = by_worker[worker.worker_id]
        load["assigned"] += 1
        load["categories"][category] = \
            load["categories"].get(category, 0) + 1
        assignments.append({"job_id": job.job_id,
                            **_public_row(chosen)})

    categories = []
    for job in parsed_jobs:
        if job.category and job.category not in categories:
            categories.append(job.category)
    by_category = {}
    for category in categories:
        ranked = best_for_category(category)
        eligible = [r for r in ranked
                    if allow_thin_fallback or r["sufficient"]]
        if min_quality is not None:
            eligible = [r for r in eligible
                        if r["_adjusted"] >= min_quality]
        assigned = sum(1 for a in assignments
                       if a["category"] == category)
        refused = sum(1 for u in unassigned if u["category"] == category)
        if eligible:
            best = eligible[0]
            entry = {"category": category,
                     **{k: _public_row(best)[k] for k in (
                         "worker_id", "provider", "model", "basis",
                         "quality", "adjusted_quality", "samples")},
                     "reason": None}
        else:
            if not parsed_workers:
                reason = "no_candidates"
            elif not any(w.available for w in parsed_workers):
                reason = "no_available_worker"
            elif not ranked:
                reason = "no_worker_for_category"
            elif min_quality is not None and any(
                    allow_thin_fallback or r["sufficient"] for r in ranked):
                reason = "below_min_quality"
            else:
                reason = "thin_sample_only"
            entry = {"category": category, "worker_id": None,
                     "provider": None, "model": None, "basis": None,
                     "quality": None, "adjusted_quality": None,
                     "samples": 0, "reason": reason}
        entry["assigned"] = assigned
        entry["unassigned"] = refused
        by_category[category] = entry

    for load in by_worker.values():
        load["remaining"] = remaining[load["worker_id"]]

    return {
        "assignments": assignments,
        "unassigned": unassigned,
        "by_category": by_category,
        "by_worker": by_worker,
        "counts": {
            "jobs": len(parsed_jobs),
            "assigned": len(assignments),
            "unassigned": len(unassigned),
            "workers": len(parsed_workers),
            "categories": len(categories),
        },
    }


def skill_matrix(workers, categories, quality=None, *,
                 min_samples=DEFAULT_MIN_SAMPLES):
    """Ranked skill rows per category: who is best, on what evidence.

    Workers restricted away from a category are omitted for it;
    unavailable workers are included but ranked behind available ones.
    Rows carry ids, scores and counts only.
    """
    _check_params(min_samples, None, True, None)
    parsed_workers = _parse_workers(workers, None)
    raw_categories = _bounded_list(categories, "categories", MAX_CATEGORIES)
    normalized = []
    for value in raw_categories:
        category = normalize_category(value)
        if not category:
            raise WorkerSkillError(f"invalid category {value!r}")
        if category not in normalized:
            normalized.append(category)
    evidence = _Evidence(quality, min_samples)
    if not parsed_workers or not normalized:
        return []
    rows = []
    for category in normalized:
        pool = [w for w in parsed_workers
                if w.categories is None or category in w.categories]
        ranked = _ranked(pool, category, evidence, min_samples)
        # Availability is primary, as in quality.explain_order: a down
        # worker never outranks one that can actually take the job.
        ranked.sort(key=lambda r: (not r["worker"].available, r["_key"]))
        for rank, row in enumerate(ranked, start=1):
            rows.append(_public_row(row, rank=rank))
    return rows
