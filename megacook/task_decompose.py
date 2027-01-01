"""Offline task-decomposition planning for oversized task descriptions.

When a task is too large for every free model's declared context window,
the router can only skip models (or compact history away).  This module
plans the alternative: split the description into sub-jobs that each fit
a declared per-model context limit, order them by dependency, group them
into parallel waves, and finish with a hierarchical merge tree (the same
map/reduce shape ``megacook.batch`` runs for documents).

It is a *plan only*: nothing is dispatched, no network/file/process is
touched, and the prompt text is never echoed -- the plan carries only
offsets, sizes, token estimates and SHA-256 hashes per chunk, so it is
safe to log or show.  A caller that later executes a plan must still go
through the router/batch path, where the kill switch, the £0 spend wall,
sendguard, leases and the yes-gate are enforced; a plan grants nothing.

Composition with existing APIs: token estimates and message overhead
come from ``megacook.context`` (the router's own estimator), the task
class and provider allowlist from ``megacook.routing``, and the size /
concurrency / reduce-group bounds from ``megacook.batch``.  Reserved
output mirrors the router: ``min(max_output_tokens, requested)``.

Fail-closed rules: empty/whitespace/non-text or over-``MAX_PROMPT_CHARS``
descriptions, malformed model specs (NaN/inf/bool/string/huge context,
duplicate provider/model, unusable identifiers), and malformed numeric
options all raise :class:`DecompositionError` with messages that never
contain prompt text.  A model with no declared ``context_tokens`` cannot
be proven to fit, so it is excluded (reason ``missing_context_tokens``)
rather than assumed infinite; likewise models whose usable input window
(context minus reserved output, overhead and message framing) is below
``MIN_USABLE_INPUT_TOKENS``, or whose provider disallows the task class,
are excluded with a reason instead of being assigned work.
"""
from __future__ import annotations

import hashlib
import math
import re

from .batch import (DEFAULT_CONCURRENCY, MAX_CONCURRENCY, MAX_PROMPT_CHARS,
                    MAX_REDUCE_GROUP)
from .context import (MAX_TOKEN_COUNT, MESSAGE_OVERHEAD_TOKENS,
                      estimate_text_tokens)
from .routing import TASK_CLASSES, classify_task, provider_allows

# A usable window smaller than this cannot hold a meaningful sub-job plus
# its merge summary, so such models are excluded, not assigned slivers.
MIN_USABLE_INPUT_TOKENS = 32
# Plan-size bounds: a plan is an in-memory/loggable artefact, so refuse to
# build an unbounded one (batch.MAX_CHUNKS governs executed batches).
MAX_SUB_JOBS = 10_000
MAX_MODELS = 256
DEFAULT_RESERVED_OUTPUT_TOKENS = 512
DEFAULT_OVERHEAD_TOKENS = 64
DEFAULT_MERGE_INPUT_TOKENS_PER_JOB = 256

_PROVIDER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}$")


class DecompositionError(ValueError):
    """A decomposition cannot be planned; never contains prompt text."""


def _bounded_int(value, name, lo, hi) -> int:
    """Integral option in [lo, hi]; bool/NaN/inf/string/huge fail closed.

    Bounds are compared before any float conversion, so a huge int such
    as ``10**400`` is rejected cleanly instead of overflowing.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DecompositionError(f"{name} must be an integer between {lo} and {hi}")
    if isinstance(value, float) and (not math.isfinite(value)
                                     or value != int(value)):
        raise DecompositionError(f"{name} must be an integer between {lo} and {hi}")
    if not lo <= value <= hi:
        raise DecompositionError(f"{name} must be an integer between {lo} and {hi}")
    return int(value)


def _validate_cfg(cfg):
    if cfg is None:
        return None
    if not isinstance(cfg, dict):
        raise DecompositionError("cfg must be a mapping or None")
    routing = cfg.get("routing")
    if routing is not None:
        if not isinstance(routing, dict):
            raise DecompositionError("cfg routing must be a mapping")
        if "long_context_chars" in routing:
            _bounded_int(routing["long_context_chars"],
                         "routing long_context_chars", 1, MAX_PROMPT_CHARS)
    providers = cfg.get("providers")
    if providers is not None:
        if not isinstance(providers, dict):
            raise DecompositionError("cfg providers must be a mapping")
        for spec in providers.values():
            if spec is not None and not isinstance(spec, dict):
                raise DecompositionError("cfg provider entries must be mappings")
            allowed = (spec or {}).get("allowed_classes")
            if allowed is not None and (
                    not isinstance(allowed, (list, tuple))
                    or any(not isinstance(c, str) for c in allowed)):
                raise DecompositionError(
                    "provider allowed_classes must be a list of strings")
    return cfg


def _task_class(description, task_class, cfg) -> str:
    if task_class is not None:
        if not isinstance(task_class, str) or task_class not in TASK_CLASSES:
            raise DecompositionError("task_class must be a known task class")
        return task_class
    body = {"messages": [{"role": "user", "content": description}]}
    try:
        return classify_task(body, {}, cfg or {})
    except DecompositionError:
        raise
    except Exception:
        raise DecompositionError("task classification failed") from None


def _parse_models(models, *, reserved, overhead, task_class, cfg):
    """Return (eligible, excluded), eligible sorted largest-window first."""
    if isinstance(models, (str, bytes, dict)) or \
            not isinstance(models, (list, tuple)):
        raise DecompositionError("models must be a list of model spec mappings")
    if not models:
        raise DecompositionError("at least one model is required")
    if len(models) > MAX_MODELS:
        raise DecompositionError(f"too many models (over {MAX_MODELS}); refusing")
    eligible, excluded, seen = [], [], set()
    for spec in models:
        if not isinstance(spec, dict):
            raise DecompositionError("each model spec must be a mapping")
        provider = spec.get("provider")
        mid = spec.get("id", spec.get("model"))
        if "id" in spec and "model" in spec and spec["id"] != spec["model"]:
            raise DecompositionError("model spec id/model disagree")
        if not isinstance(provider, str) or not _PROVIDER_RE.match(provider):
            raise DecompositionError("model provider must be a plain identifier")
        if not isinstance(mid, str) or not _MODEL_RE.match(mid):
            raise DecompositionError("model id must be a plain identifier")
        if (provider, mid) in seen:
            raise DecompositionError("duplicate model spec")
        seen.add((provider, mid))
        max_output = spec.get("max_output_tokens")
        if max_output is not None:
            max_output = _bounded_int(max_output, "max_output_tokens",
                                      1, MAX_TOKEN_COUNT)
        context = spec.get("context_tokens")
        if context is None:
            excluded.append({"provider": provider, "model": mid,
                             "reason": "missing_context_tokens"})
            continue
        context = _bounded_int(context, "context_tokens", 1, MAX_TOKEN_COUNT)
        # Router semantics: reserve min(model cap, requested output).
        reserved_eff = min(reserved, max_output) if max_output else reserved
        usable = context - reserved_eff - overhead - MESSAGE_OVERHEAD_TOKENS
        if cfg is not None and cfg.get("providers") is not None and \
                provider not in cfg["providers"]:
            excluded.append({"provider": provider, "model": mid,
                             "reason": "unknown_provider"})
            continue
        if cfg is not None and cfg.get("providers") is not None and \
                not provider_allows(cfg, provider, task_class):
            excluded.append({"provider": provider, "model": mid,
                             "reason": "task_class_not_allowed"})
            continue
        if usable < MIN_USABLE_INPUT_TOKENS:
            excluded.append({"provider": provider, "model": mid,
                             "reason": "context_too_small"})
            continue
        eligible.append({
            "provider": provider, "model": mid, "context_tokens": context,
            "reserved_output_tokens": reserved_eff,
            "usable_input_tokens": usable,
        })
    if not eligible:
        raise DecompositionError(
            "no model can fit a sub-job within its declared context limit")
    eligible.sort(key=lambda m: (-m["usable_input_tokens"],
                                 m["provider"], m["model"]))
    return eligible, excluded


def _chunk_end(text, start, budget_tokens) -> int:
    """Largest end > start whose chunk estimates within ``budget_tokens``.

    ``estimate_text_tokens`` is ceil(utf8_bytes / 3), so the byte budget
    is exact.  Prefer a paragraph/line/sentence/word boundary in the
    second half of the window; otherwise hard-cut (one long word).
    """
    budget_bytes = budget_tokens * 3
    end = min(len(text), start + budget_bytes)
    if len(text[start:end].encode("utf-8", "surrogatepass")) > budget_bytes:
        lo, hi = start + 1, end  # invariant: lo fits, hi does not
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if len(text[start:mid].encode("utf-8", "surrogatepass")) \
                    <= budget_bytes:
                lo = mid
            else:
                hi = mid
        end = lo
    if end >= len(text):
        return len(text)
    segment = text[start:end]
    floor = len(segment) // 2
    best = None
    for sep in ("\n\n", "\n", ". ", " "):
        pos = segment.rfind(sep)
        if pos >= floor:
            cut = pos + len(sep)
            if cut < len(segment) and (best is None or cut > best):
                best = cut
    return start + best if best else end


def _split(description, eligible):
    """Partition ``description`` exactly, cycling eligible models.

    Heterogeneous windows are all used: each chunk is sized for the next
    model in largest-first order, so a big model takes big chunks and a
    small model still contributes instead of dragging every chunk down
    to its window (or being assigned a chunk it cannot hold).
    """
    chunks = []
    start, turn = 0, 0
    while start < len(description):
        if len(chunks) >= MAX_SUB_JOBS:
            raise DecompositionError(
                f"task would need over {MAX_SUB_JOBS} sub-jobs; refusing")
        primary = eligible[turn % len(eligible)]
        turn += 1
        end = _chunk_end(description, start, primary["usable_input_tokens"])
        piece = description[start:end]
        raw = piece.encode("utf-8", "surrogatepass")
        tokens = estimate_text_tokens(piece)
        chunks.append({
            "id": f"job-{len(chunks) + 1:04d}",
            "kind": "chunk",
            "index": len(chunks),
            "start": start,
            "end": end,
            "chars": len(piece),
            "bytes": len(raw),
            "estimated_tokens": tokens,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "depends_on": [],
            "model": {"provider": primary["provider"],
                      "model": primary["model"]},
            "eligible_models": [
                f"{m['provider']}/{m['model']}" for m in eligible
                if tokens <= m["usable_input_tokens"]],
        })
        start = end
    return chunks


def _merge_jobs(chunks, eligible, cap_per_job):
    """Hierarchical merge tree over chunk ids; [] for a single chunk."""
    if len(chunks) <= 1:
        return []
    # If no model can merge even two summaries at the requested cap,
    # shrink the per-job summary cap to fit two into the largest window
    # (recorded on each merge job) rather than planning an impossible
    # merge.  Eligible windows are >= MIN_USABLE, so this stays >= 16.
    merge_models = [m for m in eligible
                    if m["usable_input_tokens"] // cap_per_job >= 2]
    if not merge_models:
        cap_per_job = eligible[0]["usable_input_tokens"] // 2
        merge_models = [m for m in eligible
                        if m["usable_input_tokens"] // cap_per_job >= 2]
    jobs, turn = [], 0
    inputs = [c["id"] for c in chunks]
    while len(inputs) > 1:
        next_inputs, i = [], 0
        while i < len(inputs):
            if len(inputs) - i == 1:
                next_inputs.append(inputs[i])  # carry into the next level
                break
            primary = merge_models[turn % len(merge_models)]
            turn += 1
            group_max = min(MAX_REDUCE_GROUP,
                            primary["usable_input_tokens"] // cap_per_job)
            take = min(len(inputs) - i, group_max)
            if len(inputs) - i - take == 1 and take > 2:
                take -= 1  # leave a pair, not a singleton carry
            deps = inputs[i:i + take]
            estimated = take * cap_per_job
            jobs.append({
                "id": f"merge-{len(jobs) + 1:04d}",
                "kind": "merge",
                "depends_on": deps,
                "input_count": take,
                "estimated_input_tokens": estimated,
                "merge_input_cap_tokens": cap_per_job,
                "model": {"provider": primary["provider"],
                          "model": primary["model"]},
                "eligible_models": [
                    f"{m['provider']}/{m['model']}" for m in eligible
                    if estimated <= m["usable_input_tokens"]],
            })
            next_inputs.append(jobs[-1]["id"])
            i += take
        inputs = next_inputs
    return jobs


def _assign_waves(jobs, max_parallel):
    """Greedy earliest-wave schedule in dependency order.

    A wave holds at most ``max_parallel`` jobs and at most one job per
    model, and every dependency is in a strictly earlier wave.
    """
    waves, wave_of = [], {}
    for job in jobs:
        earliest = max((wave_of[d] + 1 for d in job["depends_on"]), default=0)
        key = f"{job['model']['provider']}/{job['model']['model']}"
        idx = earliest
        while True:
            while idx >= len(waves):
                waves.append([])
            occupants = waves[idx]
            if len(occupants) < max_parallel and all(
                    f"{o['model']['provider']}/{o['model']['model']}" != key
                    for o in occupants):
                occupants.append(job)
                job["wave"] = idx
                wave_of[job["id"]] = idx
                break
            idx += 1
    return [[job["id"] for job in wave] for wave in waves]


def plan_task_decomposition(description, models, *, cfg=None, task_class=None,
                            reserved_output_tokens=DEFAULT_RESERVED_OUTPUT_TOKENS,
                            overhead_tokens=DEFAULT_OVERHEAD_TOKENS,
                            max_parallel=DEFAULT_CONCURRENCY,
                            merge_input_tokens_per_job=
                            DEFAULT_MERGE_INPUT_TOKENS_PER_JOB) -> dict:
    """Plan sub-jobs/waves/merge for ``description`` across ``models``.

    ``models`` is a list of specs ``{"provider", "id" (or "model"),
    "context_tokens", optional "max_output_tokens"}`` -- the declared
    config shape plus its provider.  ``cfg`` (optional) enables routing
    task classification and provider ``allowed_classes`` exclusion.
    Returns a JSON-serialisable plan dict; dispatches nothing and never
    echoes the description.  Raises :class:`DecompositionError` on any
    malformed/empty/huge input or when no model can fit a sub-job.
    """
    if not isinstance(description, str) or not description.strip():
        raise DecompositionError("description must be non-empty text")
    if len(description) > MAX_PROMPT_CHARS:
        raise DecompositionError(
            f"description is too large (over {MAX_PROMPT_CHARS} chars); refusing")
    reserved = _bounded_int(reserved_output_tokens, "reserved_output_tokens",
                            1, MAX_TOKEN_COUNT)
    overhead = _bounded_int(overhead_tokens, "overhead_tokens",
                            0, MAX_TOKEN_COUNT)
    max_parallel = _bounded_int(max_parallel, "max_parallel",
                                1, MAX_CONCURRENCY)
    cap = _bounded_int(merge_input_tokens_per_job,
                       "merge_input_tokens_per_job", 1, MAX_TOKEN_COUNT)
    cfg = _validate_cfg(cfg)
    task_class = _task_class(description, task_class, cfg)
    eligible, excluded = _parse_models(
        models, reserved=reserved, overhead=overhead,
        task_class=task_class, cfg=cfg)
    chunks = _split(description, eligible)
    merges = _merge_jobs(chunks, eligible, cap)
    waves = _assign_waves(chunks + merges, max_parallel)
    raw = description.encode("utf-8", "surrogatepass")
    total = len(chunks) + len(merges)
    return {
        "kind": "task_decomposition_plan",
        "version": 1,
        "dispatched": False,
        "task_class": task_class,
        "description": {
            "chars": len(description),
            "bytes": len(raw),
            "estimated_tokens": estimate_text_tokens(description),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        "fits_single_model": len(chunks) == 1,
        "eligible_models": eligible,
        "excluded_models": excluded,
        "sub_jobs": chunks,
        "merge_jobs": merges,
        "merge_job_id": merges[-1]["id"] if merges else None,
        "waves": waves,
        "totals": {
            "sub_jobs": len(chunks),
            "merge_jobs": len(merges),
            "total_jobs": total,
            "estimated_calls": total,
            "waves": len(waves),
            "max_parallel": max_parallel,
        },
    }
