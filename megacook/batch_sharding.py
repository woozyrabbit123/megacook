"""Offline batch sharding planner: balance jobs across workers by load.

``megacook batch`` runs records at a fixed concurrency, but nothing decided
*which* worker should get *which* jobs: round-robin by count strands one
worker with every long prompt while the rest idle, and one huge record
co-scheduled with small ones blocks a whole shard.  This planner composes
the existing APIs -- :mod:`megacook.batch` (record/template semantics and
queue caps), :mod:`megacook.context` (token estimation) and
:mod:`megacook.resources` (how many workers this rig can run) -- into a
deterministic, dry-run plan:

- jobs are sized by estimated tokens (prompt/template/messages via the
  context estimator; an explicit ``estimated_tokens`` is a floor, never a
  way to under-size a long prompt) and packed longest-first onto the
  least-loaded worker, so worker loads balance by work, not job count;
- oversized jobs (over an explicit threshold/cap, or dominating the fair
  share by default) are isolated in their own shard and normal jobs are
  steered away from their worker;
- an optional per-shard token/job cap produces cap-bounded shards instead
  of one bin per worker;
- the plan contains only ids and sizes: prompt/record text is estimated
  and discarded, never echoed in the plan, the summary or any error;
- it executes nothing: no router call, no file, no subprocess, no spend.
  The kill switch, £0 wall and sendguard stay exactly where they were --
  downstream, in the router, when a caller chooses to run a shard.
"""
from __future__ import annotations

import bisect
import heapq
import math

from . import batch as _batch
from . import context as _context
from . import resources as _resources

# One shard per worker at most in bin mode, so workers share batch's
# concurrency cap; a resources plan already caps itself lower (32).
MAX_WORKERS = _batch.MAX_CONCURRENCY
# Generous per-job token ceiling: a max-size batch prompt estimates under
# a million tokens, so 100M is far above any real job yet keeps totals and
# means finite floats instead of overflowing on a hostile figure.
MAX_JOB_TOKENS = 100_000_000
MAX_BUDGET_TOKENS = 10 ** 12
MAX_JOB_SIZE_BYTES = 10 ** 15
MAX_MESSAGES_PER_JOB = 10_000


class BatchShardingError(_batch.BatchError, ValueError):
    """A sharding plan cannot be made; the message never contains prompts."""


def _count(value, name, lo, hi) -> int:
    """A finite integral count in [lo, hi]; bool/str/NaN/inf/huge refuse.

    The offending value is never echoed: it may be a huge int whose repr
    alone would flood (or crash) the error.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BatchShardingError(f"{name} must be an integer between {lo} and {hi}")
    if isinstance(value, float) and (not math.isfinite(value)
                                     or value != int(value)):
        raise BatchShardingError(f"{name} must be an integer between {lo} and {hi}")
    if not lo <= value <= hi:  # exact for huge ints; no float conversion
        raise BatchShardingError(f"{name} must be an integer between {lo} and {hi}")
    return int(value)


def workers_from_resource_plan(plan) -> int:
    """Worker count from a :func:`megacook.resources.plan` dict."""
    if not isinstance(plan, dict) or "max_workers" not in plan:
        raise BatchShardingError("resource plan must be a dict with 'max_workers'")
    return _count(plan["max_workers"], "max_workers", 1, MAX_WORKERS)


def _workers(value) -> int:
    if isinstance(value, dict):
        return workers_from_resource_plan(value)
    return _count(value, "workers", 1, MAX_WORKERS)


def _job_id(raw, index):
    if raw is None:
        return index
    if isinstance(raw, bool) or not isinstance(raw, (str, int)) or raw == "":
        raise BatchShardingError(
            f"job {index} has no stable string/integer 'id'")
    # bit_length first: str() of a hostile huge int hits the digit limit.
    if isinstance(raw, int) and raw.bit_length() > 1701:
        raise BatchShardingError(f"job {index} has an 'id' that is too long")
    if len(str(raw)) > _batch.MAX_ID_CHARS:
        raise BatchShardingError(
            f"job {index} has an 'id' that is too long "
            f"(over {_batch.MAX_ID_CHARS} chars); refusing")
    return raw


def _text_size(text, index) -> tuple:
    """(estimated_tokens, size_bytes) for prompt text, text discarded."""
    if len(text) > _batch.MAX_PROMPT_CHARS:
        raise BatchShardingError(
            f"job {index} prompt is too large "
            f"(over {_batch.MAX_PROMPT_CHARS} chars); refusing")
    return (_context.estimate_text_tokens(text)
            + _context.MESSAGE_OVERHEAD_TOKENS,
            len(text.encode("utf-8", "surrogatepass")))


def _normalise(job, index, template, reserved_output) -> dict:
    """One job -> {id, index, estimated_tokens, size_bytes}; no text kept."""
    record = None
    if isinstance(job, str):
        job_id, prompt = index, job
        fields = {}
    elif isinstance(job, (tuple, list)) and len(job) == 2:
        job_id, prompt = _job_id(job[0], index), job[1]
        fields = {}
        if not isinstance(prompt, str):
            raise BatchShardingError(f"job {index} prompt must be text")
    elif isinstance(job, dict):
        record = job
        job_id = _job_id(job.get("id"), index)
        fields = job
        prompt = None
    else:
        raise BatchShardingError(
            f"job {index} must be a record dict, prompt text, or (id, prompt)")

    tokens = size_bytes = 0
    if template is not None and record is not None:
        try:
            prompt = _batch.render_template(template, record, job_id)
        except _batch.BatchError as exc:
            # render_template names ids/fields only, never record values.
            raise BatchShardingError(str(exc)) from None
    if prompt is not None:
        tokens, size_bytes = _text_size(prompt, index)
    elif fields.get("messages") is not None:
        if not isinstance(fields["messages"], list):
            raise BatchShardingError(f"job {index} 'messages' must be a list")
        if fields.get("tools") is not None and not isinstance(fields["tools"], list):
            raise BatchShardingError(f"job {index} 'tools' must be a list")
        messages = fields["messages"]
        if len(messages) > MAX_MESSAGES_PER_JOB:
            raise BatchShardingError(
                f"job {index} has too many messages "
                f"(over {MAX_MESSAGES_PER_JOB}); refusing")
        if isinstance(fields.get("tools"), list) \
                and len(fields["tools"]) > MAX_MESSAGES_PER_JOB:
            raise BatchShardingError(f"job {index} has too many tools; refusing")
        tokens = _context.estimate_request_tokens(fields)
    else:
        for key in ("prompt", "text", "content"):
            value = fields.get(key)
            if isinstance(value, str):
                tokens, size_bytes = _text_size(value, index)
                break
            if value is not None and key == "content":
                # Multipart content: count its JSON form like context does.
                tokens = _context.estimate_message_tokens({"content": value})
                break
            if value is not None:
                raise BatchShardingError(f"job {index} '{key}' must be text")

    # Explicit figures are floors: a caller may know a job costs more than
    # its prompt suggests (long output, attachments), never less.
    for key in ("estimated_tokens", "tokens"):
        if fields.get(key) is not None:
            tokens = max(tokens, _count(fields[key], key, 0, MAX_JOB_TOKENS))
            break
    for key in ("size_bytes", "bytes"):
        if fields.get(key) is not None:
            size_bytes = max(size_bytes,
                             _count(fields[key], key, 0, MAX_JOB_SIZE_BYTES))
            break
    tokens += reserved_output
    if tokens > MAX_JOB_TOKENS:
        raise BatchShardingError(
            f"job {index} estimated tokens exceed {MAX_JOB_TOKENS}; refusing")
    return {"id": job_id, "index": index,
            "estimated_tokens": tokens, "size_bytes": size_bytes}


def estimate_job_tokens(job, *, template=None, reserved_output=0) -> int:
    """Estimated tokens for one job, by the planner's sizing rules."""
    reserved = _count(reserved_output, "reserved_output", 0, MAX_JOB_TOKENS)
    _check_template(template)
    return _normalise(job, 0, template, reserved)["estimated_tokens"]


def _check_template(template):
    if template is None:
        return
    if not isinstance(template, str) or len(template) > _batch.MAX_TEMPLATE_BYTES:
        raise BatchShardingError(
            f"template must be text of at most {_batch.MAX_TEMPLATE_BYTES} chars")
    try:
        _batch.template_fields(template)
    except _batch.BatchError as exc:
        raise BatchShardingError(str(exc)) from None


def plan_batch_shards(jobs, workers=_batch.DEFAULT_CONCURRENCY, *,
                      template=None, max_shard_tokens=None,
                      max_jobs_per_shard=None, oversized_tokens=None,
                      reserved_output=0,
                      max_calls=_batch.DEFAULT_MAX_CALLS) -> dict:
    """Plan balanced shards for ``jobs`` across ``workers``; runs nothing.

    ``jobs`` is an iterable of batch record dicts (``id`` plus ``prompt`` /
    ``text`` / ``content`` / ``messages`` / ``estimated_tokens``), prompt
    strings, or ``(id, prompt)`` pairs; with ``template`` dicts are sized
    by their rendered prompt exactly as ``megacook batch`` would send it.
    ``workers`` is a count or a resources plan dict.  Returns ids and
    sizes only -- never prompt text.
    """
    worker_count = _workers(workers)
    _check_template(template)
    reserved = _count(reserved_output, "reserved_output", 0, MAX_JOB_TOKENS)
    max_calls = _count(max_calls, "max_calls", 0, _batch.MAX_CALLS_CAP)
    cap = None if max_shard_tokens is None else _count(
        max_shard_tokens, "max_shard_tokens", 1, MAX_BUDGET_TOKENS)
    job_cap = None if max_jobs_per_shard is None else _count(
        max_jobs_per_shard, "max_jobs_per_shard", 1, _batch.MAX_RECORDS)
    explicit_over = None if oversized_tokens is None else _count(
        oversized_tokens, "oversized_tokens", 0, MAX_BUDGET_TOKENS)
    if jobs is None or isinstance(jobs, (str, bytes, dict)):
        raise BatchShardingError("jobs must be an iterable of jobs")
    try:
        iterator = iter(jobs)
    except TypeError:
        raise BatchShardingError("jobs must be an iterable of jobs") from None

    normalised, seen = [], set()
    for index, job in enumerate(iterator):
        if index >= _batch.MAX_RECORDS:
            raise BatchShardingError(
                f"too many jobs (over {_batch.MAX_RECORDS}); refusing")
        entry = _normalise(job, index, template, reserved)
        key = (type(entry["id"]).__name__, entry["id"])
        if key in seen:
            raise BatchShardingError(f"duplicate job id {entry['id']!r}")
        seen.add(key)
        normalised.append(entry)

    total = sum(j["estimated_tokens"] for j in normalised)
    # Oversized: over the cap/threshold when given; by default a job that
    # alone exceeds twice its fair share, so ordinary skew still balances
    # in bins and a lone/small batch flags nothing.
    fair = -(-total // worker_count) if total else 0
    threshold = explicit_over
    if cap is not None:
        threshold = cap if threshold is None else min(threshold, cap)
    if threshold is None:
        threshold = 2 * fair
    for entry in normalised:
        entry["oversized"] = bool(total) and entry["estimated_tokens"] > threshold
    oversized = sorted((j for j in normalised if j["oversized"]),
                       key=lambda j: (-j["estimated_tokens"], j["index"]))
    normal = sorted((j for j in normalised if not j["oversized"]),
                    key=lambda j: (-j["estimated_tokens"], j["index"]))

    # Worker state: [load, job_count, shard_count].  Oversized shards are
    # placed first so normal work steers away from their workers.
    state = [[0, 0, 0] for _ in range(worker_count)]
    shards = []

    # Heap of (load, job_count, worker): placement stays O(log workers)
    # even when every one of MAX_RECORDS jobs is oversized.
    heap = [(state[w][0], state[w][1], w) for w in range(worker_count)]
    heapq.heapify(heap)

    def place(entries, is_oversized, worker=None):
        if worker is None:
            _load, _count, worker = heapq.heappop(heap)
            defer_push = True
        else:
            defer_push = False
        load = sum(j["estimated_tokens"] for j in entries)
        shards.append({"worker": worker, "wave": state[worker][2],
                       "oversized": is_oversized, "estimated_tokens": load,
                       "size_bytes": sum(j["size_bytes"] for j in entries),
                       "job_count": len(entries),
                       "jobs": [{"id": j["id"],
                                 "estimated_tokens": j["estimated_tokens"],
                                 "size_bytes": j["size_bytes"],
                                 "oversized": j["oversized"]}
                                for j in sorted(entries,
                                                key=lambda j: j["index"])]})
        state[worker][0] += load
        state[worker][1] += len(entries)
        state[worker][2] += 1
        if defer_push:
            heapq.heappush(heap, (state[worker][0], state[worker][1], worker))

    for entry in oversized:
        place([entry], True)

    if cap is None and job_cap is None:
        # Longest-processing-time bins: one shard per worker, each job to
        # the currently least-loaded worker (count breaks zero-size ties).
        bins = [[] for _ in range(worker_count)]
        bin_heap = [(state[w][0], state[w][1], w) for w in range(worker_count)]
        heapq.heapify(bin_heap)
        for entry in normal:
            load, count, worker = heapq.heappop(bin_heap)
            bins[worker].append(entry)
            heapq.heappush(bin_heap, (load + entry["estimated_tokens"],
                                      count + 1, worker))
        for worker, entries in enumerate(bins):
            if entries:
                place(entries, False, worker=worker)
    else:
        # Best-fit decreasing into cap-bounded shards (available shards
        # kept sorted by remaining room, so MAX_RECORDS jobs cannot force
        # a quadratic scan), then each shard to the least-loaded worker;
        # extra shards become later waves.
        room_cap = cap if cap is not None else MAX_BUDGET_TOKENS
        groups = []       # entries per group, creation order
        available = []    # sorted (remaining, group_number)
        for entry in normal:
            need = entry["estimated_tokens"]
            pos = bisect.bisect_left(available, (need, -1))
            if pos < len(available):
                remaining, number = available.pop(pos)
                groups[number].append(entry)
                remaining -= need
                if job_cap is None or len(groups[number]) < job_cap:
                    bisect.insort(available, (remaining, number))
            else:
                groups.append([entry])
                if job_cap is None or job_cap > 1:
                    bisect.insort(available,
                                  (room_cap - need, len(groups) - 1))
        for entries in groups:
            place(entries, False)

    shards.sort(key=lambda s: (s["worker"], s["wave"]))
    for number, shard in enumerate(shards):
        shard_ordered = {"shard": number}
        shard_ordered.update(shard)
        shards[number] = shard_ordered
    worker_loads = [{"worker": w, "estimated_tokens": state[w][0],
                     "jobs": state[w][1], "shards": state[w][2]}
                    for w in range(worker_count)]
    active = [s[0] for s in state if s[1]]
    mean_active = (sum(active) / len(active)) if active else 0.0
    return {
        "kind": "batch_sharding_plan",
        "dry_run": True,
        "executes_nothing": True,
        "workers": worker_count,
        "idle_workers": worker_count - len(active),
        "total_jobs": len(normalised),
        "total_estimated_tokens": total,
        "total_size_bytes": sum(j["size_bytes"] for j in normalised),
        "estimated_calls": len(normalised),
        "max_calls": max_calls,
        "exceeds_max_calls": len(normalised) > max_calls,
        "oversized_threshold_tokens": threshold,
        "oversized_count": len(oversized),
        "oversized_jobs": [j["id"] for j in
                           sorted(oversized, key=lambda j: j["index"])],
        "shard_count": len(shards),
        "shards": shards,
        "worker_loads": worker_loads,
        "max_worker_tokens": max(active) if active else 0,
        "min_active_worker_tokens": min(active) if active else 0,
        "mean_active_worker_tokens": mean_active,
        "imbalance_ratio": (max(active) / mean_active) if mean_active else 1.0,
    }


# Friendly aliases matching the batch vocabulary.
shard_jobs = plan_batch_shards
plan_records = plan_batch_shards


def plan_from_resource_facts(jobs, facts, **kwargs) -> dict:
    """Plan sized by :func:`megacook.resources.plan` for detected ``facts``.

    Pure: ``facts`` is the already-detected dict, so nothing is probed.
    """
    if "workers" in kwargs:
        raise BatchShardingError("workers come from the resource facts here")
    try:
        resource_plan = _resources.plan(facts)
    except Exception:
        raise BatchShardingError(
            "resource facts are not a usable resources.detect() result") from None
    plan = plan_batch_shards(jobs, workers=resource_plan, **kwargs)
    plan["resource_max_workers"] = plan["workers"]
    return plan


def format_summary(plan) -> str:
    """Human summary of a plan: ids and sizes only, never prompt text."""
    if not isinstance(plan, dict) or plan.get("kind") != "batch_sharding_plan" \
            or not isinstance(plan.get("shards"), list):
        raise BatchShardingError("not a batch sharding plan")
    lines = [
        f"batch sharding plan (dry run, executes nothing): "
        f"{plan['total_jobs']} job(s), {plan['total_estimated_tokens']} "
        f"estimated token(s), {plan['shard_count']} shard(s) across "
        f"{plan['workers']} worker(s), {plan['oversized_count']} oversized",
    ]
    for shard in plan["shards"]:
        ids = ", ".join(str(j["id"]) for j in shard["jobs"])
        flag = " oversized" if shard["oversized"] else ""
        lines.append(
            f"  shard {shard['shard']} worker {shard['worker']} "
            f"wave {shard['wave']}{flag}: {shard['estimated_tokens']} "
            f"token(s), jobs [{ids}]")
    return "\n".join(lines)
