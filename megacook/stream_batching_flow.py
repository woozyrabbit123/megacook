"""Offline continuous-batching plan for queued local-inference prompts.

``megacook batch`` executes queued records one call at a time through the
router, and the local-model lane serves one request at a time per endpoint.
Modern local servers (llama.cpp, Ollama, vLLM-style engines) get far more
throughput when several queued prompts for the *same* model are dispatched
together as one continuous batch, sized to the engine's token budget.  This
module is the missing planner for that: given a snapshot of the queue it
produces a deterministic dispatch plan -- ordered batches, each one model,
each within a token budget -- and nothing else.  It executes nothing, opens
no sockets, spawns no processes and spends £0; a caller (router, batch
runner, operator) decides whether to act on the plan, and every safety gate
(kill switch, £0 wall, sendguard, leases, yes-gate) still applies at
execution time exactly as before.

Plan rules:

- **Grouped by model and lane.**  A batch holds one model only, and one
  privacy lane only: ``private-local``, ``public-local`` or
  ``public-remote``.  A private job is therefore never batched with a
  remote-bound job (or with any public job), and a job marked both private
  and remote-bound is refused outright -- fail closed, never silently
  reclassified.
- **Token budget.**  A batch's prompt tokens plus reserved output tokens
  never exceed ``token_budget``, and it never holds more than
  ``max_batch_size`` jobs.  A single job larger than the whole budget is
  *oversized*: it is isolated in its own batch, flagged, and still
  scheduled -- never dropped, split or left to starve.
- **Max-wait bound, no starvation.**  Jobs are ordered by deadline
  (enqueue time + ``max_wait_seconds``).  The earliest-deadline remaining
  job *seeds* each batch, so the oldest job always progresses in the next
  wave no matter how badly it packs; younger compatible jobs only fill
  around it.  A batch whose oldest job has waited at least
  ``max_wait_seconds`` dispatches immediately (``max_wait``); a full batch
  dispatches immediately (``full``); an under-full fresh first batch may
  wait to coalesce, but never past its oldest job's deadline, so no job's
  planned wait exceeds the bound.  With ``tokens_per_second`` the plan
  also estimates each wave's start and flags batches whose deadline the
  estimate would miss (``deadline_at_risk``) instead of hiding it.
- **Hash/size only.**  Prompt text may be supplied so it can be hashed,
  but it is never retained in the plan or echoed in an error: job
  references carry ``prompt_sha256``, ``prompt_bytes`` and token counts
  only.  Pre-hashed jobs (hash + byte size, no text) are equally welcome.

CLI::

    python -m megacook.stream_batching_flow --json queue.json
    cat queue.json | python -m megacook.stream_batching_flow --json

Input is a JSON list of jobs, or ``{"jobs": [...]}``.  Each job: ``id``,
``model``, ``prompt`` or ``prompt_sha256`` + ``prompt_bytes``, optional
``prompt_tokens``, ``max_output_tokens``, ``waited_seconds`` or
``enqueued_at``, ``private``, ``destination`` (``local``/``remote``) or
``remote_bound``.  Linux only, standard library only, no new dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
from collections import deque
import json
import math
import sys
import time
from pathlib import Path

SCHEMA_VERSION = 1
DEFAULT_TOKEN_BUDGET = 8192
DEFAULT_MAX_BATCH_SIZE = 32
DEFAULT_MAX_WAIT_SECONDS = 5.0

MAX_JOBS = 50_000
# Fill candidates examined per batch (deadline order within the seed's
# group): bounds planning at O(jobs x window) instead of O(jobs^2) on a
# queue of singletons, at a negligible packing cost.
FILL_WINDOW = 256
MAX_ID_CHARS = 512
MAX_MODEL_CHARS = 256
MAX_PROMPT_BYTES = 16 * 1024 * 1024
MAX_TOKENS = 10_000_000
MAX_TOKEN_BUDGET = 100_000_000
MAX_BATCH_SIZE_CAP = 4096
MAX_WAIT_CAP_SECONDS = 7 * 24 * 3600.0
MAX_INPUT_BYTES = 64 * 1024 * 1024
# Rough chars-per-token for English/code when the caller has no tokenizer;
# only an estimate for planning, and only used when tokens are not supplied.
_BYTES_PER_TOKEN = 4

_JOB_KEYS = frozenset({
    "id", "model", "prompt", "prompt_sha256", "prompt_bytes",
    "prompt_tokens", "max_output_tokens", "waited_seconds", "enqueued_at",
    "private", "destination", "remote_bound",
})
_HEX = frozenset("0123456789abcdef")


class BatchingError(ValueError):
    """The queue or plan config is invalid; never contains prompt text."""


def _bounded_int(value, name, lo, hi):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BatchingError(f"{name} must be an integer between {lo} and {hi}")
    if isinstance(value, float) and (not math.isfinite(value)
                                     or value != int(value)):
        raise BatchingError(f"{name} must be an integer between {lo} and {hi}")
    value = int(value)
    if not lo <= value <= hi:
        raise BatchingError(f"{name} must be an integer between {lo} and {hi}")
    return value


def _bounded_float(value, name, lo, hi, *, exclusive_lo=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BatchingError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value > hi or (
            value <= lo if exclusive_lo else value < lo):
        raise BatchingError(f"{name} is out of range")
    return value


def _clean_label(value, name, cap):
    if not isinstance(value, str) or not value or value != value.strip() \
            or len(value) > cap \
            or any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        raise BatchingError(f"{name} must be a short printable string")
    return value


def _normalise_job(raw, index, now):
    if not isinstance(raw, dict):
        raise BatchingError(f"job {index} must be an object")
    unknown = set(raw) - _JOB_KEYS
    if unknown:
        raise BatchingError(
            f"job {index} has unknown field(s): {sorted(unknown)}")
    job_id = _clean_label(raw.get("id"), f"job {index} id", MAX_ID_CHARS)
    model = _clean_label(raw.get("model"), f"job {job_id} model",
                         MAX_MODEL_CHARS)

    # Hash/size only: derive the digest, then drop the text for good.
    prompt = raw.get("prompt")
    digest = raw.get("prompt_sha256")
    nbytes = raw.get("prompt_bytes")
    if prompt is not None:
        if not isinstance(prompt, str):
            raise BatchingError(f"job {job_id} prompt must be a string")
        encoded = prompt.encode("utf-8", "surrogatepass")
        if len(encoded) > MAX_PROMPT_BYTES:
            raise BatchingError(f"job {job_id} prompt is too large")
        real_digest = hashlib.sha256(encoded).hexdigest()
        if digest is not None and (
                not isinstance(digest, str)
                or digest.lower() != real_digest):
            raise BatchingError(
                f"job {job_id} prompt_sha256 does not match prompt")
        if nbytes is not None and nbytes != len(encoded):
            raise BatchingError(
                f"job {job_id} prompt_bytes does not match prompt")
        digest, nbytes = real_digest, len(encoded)
    else:
        if not isinstance(digest, str) or len(digest) != 64 \
                or any(c not in _HEX for c in digest.lower()):
            raise BatchingError(
                f"job {job_id} needs a prompt or a prompt_sha256")
        digest = digest.lower()
        nbytes = _bounded_int(nbytes, f"job {job_id} prompt_bytes",
                              0, MAX_PROMPT_BYTES)

    if raw.get("prompt_tokens") is not None:
        prompt_tokens = _bounded_int(
            raw["prompt_tokens"], f"job {job_id} prompt_tokens",
            1, MAX_TOKENS)
    else:
        prompt_tokens = max(1, math.ceil(nbytes / _BYTES_PER_TOKEN))
    output_tokens = _bounded_int(
        raw.get("max_output_tokens", 0),
        f"job {job_id} max_output_tokens", 0, MAX_TOKENS)

    if raw.get("waited_seconds") is not None \
            and raw.get("enqueued_at") is not None:
        raise BatchingError(
            f"job {job_id} gives both waited_seconds and enqueued_at")
    if raw.get("enqueued_at") is not None:
        enqueued = _bounded_float(raw["enqueued_at"],
                                  f"job {job_id} enqueued_at",
                                  0.0, 4102444800.0)  # before year 2100
        waited = now - enqueued
        if waited < 0:
            raise BatchingError(f"job {job_id} enqueued_at is in the future")
    else:
        waited = _bounded_float(raw.get("waited_seconds", 0.0),
                                f"job {job_id} waited_seconds",
                                0.0, MAX_WAIT_CAP_SECONDS)

    private = raw.get("private", False)
    if not isinstance(private, bool):
        raise BatchingError(f"job {job_id} private must be a boolean")
    destination = raw.get("destination")
    remote_bound = raw.get("remote_bound")
    if remote_bound is not None and not isinstance(remote_bound, bool):
        raise BatchingError(f"job {job_id} remote_bound must be a boolean")
    if destination is not None:
        if destination not in ("local", "remote"):
            raise BatchingError(
                f"job {job_id} destination must be 'local' or 'remote'")
        if remote_bound is not None \
                and remote_bound != (destination == "remote"):
            raise BatchingError(
                f"job {job_id} destination and remote_bound disagree")
    elif remote_bound is not None:
        destination = "remote" if remote_bound else "local"
    else:
        destination = "local"
    if private and destination == "remote":
        raise BatchingError(
            f"job {job_id} is private but remote-bound; refusing to plan it")
    lane = ("private-local" if private
            else "public-remote" if destination == "remote"
            else "public-local")

    return {
        "id": job_id,
        "model": model,
        "lane": lane,
        "prompt_sha256": digest,
        "prompt_bytes": nbytes,
        "prompt_tokens": prompt_tokens,
        "max_output_tokens": output_tokens,
        "cost_tokens": prompt_tokens + output_tokens,
        "waited_seconds": waited,
    }


def plan_batches(jobs, *, token_budget=DEFAULT_TOKEN_BUDGET,
                 max_batch_size=DEFAULT_MAX_BATCH_SIZE,
                 max_wait_seconds=DEFAULT_MAX_WAIT_SECONDS,
                 tokens_per_second=None, now=None):
    """Return a deterministic continuous-batching plan for ``jobs``.

    Pure and offline: no execution, no I/O.  Every job is scheduled exactly
    once; see the module docstring for the grouping, budget, oversized and
    max-wait rules.  Raises :class:`BatchingError` on any invalid input.
    """
    token_budget = _bounded_int(token_budget, "token_budget",
                                1, MAX_TOKEN_BUDGET)
    max_batch_size = _bounded_int(max_batch_size, "max_batch_size",
                                  1, MAX_BATCH_SIZE_CAP)
    max_wait_seconds = _bounded_float(max_wait_seconds, "max_wait_seconds",
                                      0.0, MAX_WAIT_CAP_SECONDS,
                                      exclusive_lo=True)
    if tokens_per_second is not None:
        tokens_per_second = _bounded_float(
            tokens_per_second, "tokens_per_second", 0.0, 1e12,
            exclusive_lo=True)
    if now is None:
        now = time.time()
    now = _bounded_float(now, "now", 0.0, 4102444800.0)
    if not isinstance(jobs, (list, tuple)):
        raise BatchingError("jobs must be a list")
    if len(jobs) > MAX_JOBS:
        raise BatchingError(f"queue exceeds {MAX_JOBS} jobs")

    normalised = [_normalise_job(raw, i, now) for i, raw in enumerate(jobs)]
    seen = set()
    for job in normalised:
        if job["id"] in seen:
            raise BatchingError(f"duplicate job id: {job['id']}")
        seen.add(job["id"])
        # Deadline offset from now; negative means already overdue.
        job["deadline_in_seconds"] = max_wait_seconds - job["waited_seconds"]

    # Earliest deadline first; id tie-break keeps the plan deterministic
    # regardless of input order.
    ordered = sorted(normalised,
                     key=lambda j: (j["deadline_in_seconds"], j["id"]))
    groups = {}
    for job in ordered:
        groups.setdefault((job["model"], job["lane"]), deque()).append(job)
    # Heap of group heads: the earliest-deadline head seeds each batch, so
    # the oldest job always progresses in the next wave (no starvation).
    heads = [(q[0]["deadline_in_seconds"], q[0]["id"], key)
             for key, q in groups.items()]
    heapq.heapify(heads)
    batches = []
    elapsed = 0.0  # estimated seconds before this wave starts
    while heads:
        _, seed_id, key = heapq.heappop(heads)
        queue = groups[key]
        if not queue or queue[0]["id"] != seed_id:
            continue  # stale head entry
        seed = queue.popleft()
        batch = [seed]
        total = seed["cost_tokens"]
        oversized = total > token_budget
        if not oversized:
            deferred = []
            examined = 0
            while queue and examined < FILL_WINDOW \
                    and len(batch) < max_batch_size \
                    and total < token_budget:
                job = queue.popleft()
                examined += 1
                if total + job["cost_tokens"] <= token_budget:
                    batch.append(job)
                    total += job["cost_tokens"]
                else:
                    deferred.append(job)
            queue.extendleft(reversed(deferred))
        if queue:
            heapq.heappush(heads, (queue[0]["deadline_in_seconds"],
                                   queue[0]["id"], key))

        index = len(batches)
        oldest_wait = max(j["waited_seconds"] for j in batch)
        earliest_deadline = min(j["deadline_in_seconds"] for j in batch)
        full = len(batch) >= max_batch_size or total >= token_budget
        if oversized:
            reason, dispatch_after = "oversized", 0.0
        elif earliest_deadline <= 0:
            reason, dispatch_after = "max_wait", 0.0
        elif full:
            reason, dispatch_after = "full", 0.0
        elif index == 0:
            # May coalesce, but never past the oldest job's deadline.
            reason = "coalesce"
            dispatch_after = earliest_deadline
        else:
            # Later waves have already waited behind earlier ones.
            reason, dispatch_after = "queued", 0.0

        if tokens_per_second is not None:
            start = elapsed + (dispatch_after if index == 0 else 0.0)
            duration = total / tokens_per_second
            at_risk = any(start > j["deadline_in_seconds"] for j in batch)
            elapsed = start + duration
        else:
            start = duration = None
            at_risk = earliest_deadline < 0

        batches.append({
            "index": index,
            "model": seed["model"],
            "lane": seed["lane"],
            "job_ids": [j["id"] for j in batch],
            "jobs": [{
                "id": j["id"],
                "model": j["model"],
                "lane": j["lane"],
                "prompt_sha256": j["prompt_sha256"],
                "prompt_bytes": j["prompt_bytes"],
                "prompt_tokens": j["prompt_tokens"],
                "max_output_tokens": j["max_output_tokens"],
                "cost_tokens": j["cost_tokens"],
                "waited_seconds": j["waited_seconds"],
                "deadline_in_seconds": j["deadline_in_seconds"],
            } for j in batch],
            "total_tokens": total,
            "token_budget": token_budget,
            "budget_utilisation": round(total / token_budget, 6),
            "oversized": oversized,
            "dispatch_reason": reason,
            "dispatch_after_seconds": dispatch_after,
            "oldest_wait_seconds": oldest_wait,
            "earliest_deadline_in_seconds": earliest_deadline,
            "overdue_jobs": sum(
                1 for j in batch if j["deadline_in_seconds"] < 0),
            "estimated_start_after_seconds": start,
            "estimated_duration_seconds": duration,
            "deadline_at_risk": at_risk,
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "continuous_batching_plan",
        "executes": False,
        "estimated_cost_gbp": 0.0,
        "token_budget": token_budget,
        "max_batch_size": max_batch_size,
        "max_wait_seconds": max_wait_seconds,
        "tokens_per_second": tokens_per_second,
        "batches": batches,
        "totals": {
            "jobs": len(normalised),
            "batches": len(batches),
            "total_tokens": sum(b["total_tokens"] for b in batches),
            "oversized_jobs": sum(1 for b in batches if b["oversized"]),
            "overdue_jobs": sum(b["overdue_jobs"] for b in batches),
            "deadline_at_risk_jobs": sum(
                len(b["job_ids"]) for b in batches if b["deadline_at_risk"]),
            "model_switches": sum(
                1 for a, b in zip(batches, batches[1:])
                if a["model"] != b["model"]),
            "estimated_total_seconds": (
                elapsed if tokens_per_second is not None else None),
        },
    }


def _strict_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise BatchingError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _reject_constant(name):
    raise BatchingError(f"non-finite JSON constant: {name}")


def _load_queue(text):
    try:
        data = json.loads(text, object_pairs_hook=_strict_object,
                          parse_constant=_reject_constant)
    except BatchingError:
        raise
    except (json.JSONDecodeError, RecursionError) as exc:
        raise BatchingError(f"input is not valid JSON: {exc.msg if hasattr(exc, 'msg') else 'too deeply nested'}") from None
    if isinstance(data, dict):
        if set(data) != {"jobs"}:
            raise BatchingError('input object must be exactly {"jobs": [...]}')
        data = data["jobs"]
    if not isinstance(data, list):
        raise BatchingError("input must be a job list or {\"jobs\": [...]}")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="stream_batching_flow",
        description="Offline continuous-batching plan for queued local "
                    "inference prompts. Plans only; executes nothing.")
    parser.add_argument("input", nargs="?", default="-",
                        help="queue JSON file, or - for stdin (default)")
    parser.add_argument("--json", action="store_true",
                        help="emit the plan as JSON")
    parser.add_argument("--token-budget", type=int,
                        default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument("--max-batch-size", type=int,
                        default=DEFAULT_MAX_BATCH_SIZE)
    parser.add_argument("--max-wait-seconds", type=float,
                        default=DEFAULT_MAX_WAIT_SECONDS)
    parser.add_argument("--tokens-per-second", type=float, default=None,
                        help="local engine throughput, for start estimates")
    parser.add_argument("--now", type=float, default=None,
                        help="epoch seconds 'now' for enqueued_at jobs")
    args = parser.parse_args(argv)
    try:
        if args.input == "-":
            text = sys.stdin.read(MAX_INPUT_BYTES + 1)
        else:
            path = Path(args.input)
            if path.stat().st_size > MAX_INPUT_BYTES:
                raise BatchingError("input file is too large")
            text = path.read_text(encoding="utf-8")
        if len(text.encode("utf-8", "surrogatepass")) > MAX_INPUT_BYTES:
            raise BatchingError("input is too large")
        plan = plan_batches(
            _load_queue(text), token_budget=args.token_budget,
            max_batch_size=args.max_batch_size,
            max_wait_seconds=args.max_wait_seconds,
            tokens_per_second=args.tokens_per_second, now=args.now)
    except (BatchingError, OSError, UnicodeDecodeError) as exc:
        print(f"stream_batching_flow: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True))
    else:
        totals = plan["totals"]
        print(f"{totals['jobs']} job(s) -> {totals['batches']} batch(es), "
              f"{totals['total_tokens']} tokens, "
              f"max wait {plan['max_wait_seconds']}s, executes: no")
        for b in plan["batches"]:
            print(f"batch {b['index']}: model={b['model']} lane={b['lane']} "
                  f"jobs={','.join(b['job_ids'])} "
                  f"tokens={b['total_tokens']}/{b['token_budget']} "
                  f"reason={b['dispatch_reason']} "
                  f"dispatch_after={b['dispatch_after_seconds']}s"
                  + (" OVERSIZED" if b["oversized"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
