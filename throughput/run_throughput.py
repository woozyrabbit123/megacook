#!/usr/bin/env python3
"""Worker-count throughput benchmark for the megacook free-model lane.

Question it answers: how many *verified* tasks per hour does the free-model
lane complete at N concurrent workers (N = 8, 12, 16, ...), and what does
each verified outcome cost in quota, latency and human attention?

What one "task" is
------------------
One fixed prompt from ``throughput/tasks.json`` sent to the megacook router
(``POST /v1/chat/completions``, default model ``auto`` = the router's free
ranking/failover) and graded by that task's deterministic grader. A *verified
outcome* is a completion whose answer passes the grader. Nothing is counted
as done because a call returned; only a passing grade counts.

Method
------
* ``--workers W`` runs a thread pool of W workers over the task list for
  ``--reps R`` repetitions (R * len(tasks) dispatches), then reports
  ``verified / wall_hours`` as tasks/hour.
* The suite order is shuffled with a fixed seed per setting so every worker
  count sees the same workload mix.
* One untimed warm-up completion (when ``--warmup 1``) runs before each
  setting so the first setting is not penalised for a cold connection.
* The amount of work is bounded before anything is dispatched: worker
  counts/settings, reps, warm-up, total planned dispatches (warm-up
  included, hard-capped at runtime in window mode), duration, timeout,
  backoff and max-tokens all have finite caps (see MAX_* below), and
  non-finite values are refused with exit 2 -- a typo cannot spawn
  unbounded threads or burn free-tier quota.
* The runner refuses to start (exit 2) unless the router's ``/stats`` reports
  ``free_only: true``; ``--allow-non-free`` overrides that explicitly. Cost is
  reported as 0.0 USD only on a verified free-only router; otherwise it is
  taken from the response's ``cost``/``usage.cost`` field, or reported as null
  when the response carries none.
* Human attention is 0 by construction: the whole sweep is scripted.

Reported per setting (zenith standard: cost + latency + attention per
verified useful outcome):
    verified, verified_rate, verification_failures, error_failures,
    tasks_per_hour (verified/hour), wall_seconds,
    latency p50/p95/mean per attempt, tokens per verified outcome,
    quota_requests_per_verified, cost_usd_per_verified (0.0),
    attention_human_actions (0), observed_max_in_flight.

This is a free-lane measurement: the ruler is fixed, so re-running the same
command after a router/model/provider change compares like with like:
    python3 throughput/run_throughput.py --workers 8,12,16 --reps 2 \
        --out throughput/results/router-sweep.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_TASKS = HERE / "tasks.json"
DEFAULT_BASE_URL = "http://127.0.0.1:8787/v1"
DEFAULT_MODEL = "auto"
DEFAULT_MAX_TOKENS = 512
DEFAULT_TIMEOUT = 150.0
SUITE_VERSION = "1.0.0"

# Dispatch bounds. The free_only gate decides *whether* this runner may
# spend quota; these caps decide *how much*. They are deliberately far
# above every documented sweep (8/12/16 workers, 2 reps or a 60s window,
# 1 warm-up) and far below anything that could spawn unbounded threads,
# materialise an unbounded work list, hang forever, or burn a free-tier
# quota on a typo. Refusal is fail-closed (RunnerError / CLI exit 2)
# before any dispatch, warm-up included.
MAX_WORKERS = 64                 # worker slots in one setting
MAX_WORKER_SETTINGS = 16         # settings in one sweep
MAX_REPS = 100                   # closed-loop suite repetitions per setting
MAX_WARMUP = 16                  # uncounted warm-up completions per setting
MAX_TOTAL_DISPATCHES = 10_000    # planned dispatches per sweep, warm-up incl.
MAX_DURATION_SECONDS = 3600.0    # fixed window per setting
MAX_TIMEOUT_SECONDS = 600.0      # per-request timeout
MAX_BACKOFF_SECONDS = 60.0       # error backoff inside a window
MAX_MAX_TOKENS = 8192            # per-completion token ceiling

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


class SuiteError(ValueError):
    """The task suite file is broken."""


class RunnerError(ValueError):
    """Invalid runner configuration."""


def _check_int(name: str, value, lo: int, hi: int) -> int:
    """Return value if it is a real int in [lo, hi], else refuse.

    bool is rejected explicitly (it is an int subclass, and ``workers=True``
    is a typo, not a sweep), as are floats that would otherwise reach
    ThreadPoolExecutor/range and fail -- or silently truncate -- later.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise RunnerError(f"{name} must be an integer, got {value!r}")
    if not lo <= value <= hi:
        raise RunnerError(f"{name} must be between {lo} and {hi}, got {value}")
    return value


def _check_finite(name: str, value, lo: float, hi: float,
                  lo_exclusive: bool = False) -> float:
    """Return value as float if finite and in range, else refuse.

    NaN/inf are the dangerous cases: ``nan > 0`` is False (so a NaN
    duration silently selected closed-loop mode) and ``inf <= 0`` is
    False (so an infinite window hung forever dispatching).
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RunnerError(f"{name} must be a number, got {value!r}")
    try:
        value = float(value)
    except OverflowError:
        raise RunnerError(f"{name} must be finite and in range") from None
    if not math.isfinite(value):
        raise RunnerError(f"{name} must be finite, got {value}")
    if value < lo or (lo_exclusive and value == lo) or value > hi:
        bound = f"({lo}, {hi}]" if lo_exclusive else f"[{lo}, {hi}]"
        raise RunnerError(f"{name} must be in {bound}, got {value}")
    return value


def _check_tasks(tasks) -> list:
    if not isinstance(tasks, list) or not tasks:
        raise RunnerError("tasks must be a non-empty list")
    return tasks


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- suite

def load_suite(path=DEFAULT_TASKS) -> list[dict]:
    """Load and validate the fixed graded task suite."""
    raw = Path(path).read_bytes()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except ValueError as e:
        raise SuiteError(f"task suite is not valid JSON: {e}") from e
    tasks = doc.get("tasks") if isinstance(doc, dict) else None
    if not isinstance(tasks, list) or not tasks:
        raise SuiteError("task suite has no tasks")
    seen: set[str] = set()
    for task in tasks:
        if not isinstance(task, dict):
            raise SuiteError("every task must be a JSON object")
        for key in ("id", "prompt", "grade"):
            if not task.get(key):
                raise SuiteError(f"task {task.get('id', '?')} is missing {key}")
        if task["id"] in seen:
            raise SuiteError(f"duplicate task id {task['id']}")
        seen.add(task["id"])
        grade = task["grade"]
        if not isinstance(grade, dict) or grade.get("type") not in (
                "exact", "exact_ci", "number", "json_equal", "regex"):
            raise SuiteError(f"task {task['id']} has an unknown grade type: {grade!r}")
        if "expect" not in grade:
            raise SuiteError(f"task {task['id']} grade has no expect")
    return tasks


def suite_sha256(tasks: list[dict]) -> str:
    """Stable digest of the graded suite (ids, prompts, graders)."""
    canon = json.dumps(
        [{k: t.get(k) for k in ("id", "prompt", "grade")} for t in tasks],
        sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def _clean(text: str) -> str:
    """Strip whitespace, matching wrapping quotes/backticks, collapse spaces."""
    out = (text or "").strip()
    for _ in range(2):
        if len(out) >= 2 and out[0] == out[-1] and out[0] in "\"'`":
            out = out[1:-1].strip()
    return re.sub(r"\s+", " ", out)


def grade(task: dict, text: str) -> bool:
    """True only when the reply passes the task's deterministic grader."""
    spec = task["grade"]
    kind, expect = spec["type"], spec["expect"]
    if kind == "exact":
        return _clean(text) == _clean(str(expect))
    if kind == "exact_ci":
        return _clean(text).casefold() == _clean(str(expect)).casefold()
    if kind == "number":
        m = _NUMBER_RE.search(text or "")
        if not m:
            return False
        try:
            return abs(float(m.group(0)) - float(expect)) < 1e-9
        except (TypeError, ValueError):
            return False
    if kind == "json_equal":
        body = (text or "").strip()
        if "{" in body and "}" in body:
            body = body[body.index("{"): body.rindex("}") + 1]
        try:
            return json.loads(body) == expect
        except ValueError:
            return False
    if kind == "regex":
        return re.fullmatch(str(expect), _clean(text), flags=re.DOTALL) is not None
    return False


# --------------------------------------------------------------------------- client

class RouterClient:
    """Minimal client for the megacook router's OpenAI-compatible endpoint."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL,
                 max_tokens: int = DEFAULT_MAX_TOKENS, timeout: float = DEFAULT_TIMEOUT):
        # Refuse before any request can be built: a NaN/negative timeout
        # reaching urlopen, or an unbounded max_tokens, is quota burn
        # the free_only gate was never asked about.
        self.max_tokens = _check_int("max_tokens", max_tokens, 1, MAX_MAX_TOKENS)
        self.timeout = _check_finite("timeout", timeout, 0.0,
                                     MAX_TIMEOUT_SECONDS, lo_exclusive=True)
        self.base_url = base_url.rstrip("/")
        self.model = model

    def complete(self, prompt: str) -> dict:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": 0,
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read(4 * 1024 * 1024).decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read(600).decode("utf-8", "replace")
            except Exception:  # pragma: no cover - defensive
                pass
            raise RunnerError(f"HTTP {e.code}: {detail[:300]}") from e
        choices = body.get("choices") or []
        if not choices:
            raise RunnerError("response has no choices")
        message = choices[0].get("message") or {}
        usage = body.get("usage") or {}
        raw_cost = body.get("cost")
        if raw_cost is None and isinstance(usage, dict):
            raw_cost = usage.get("cost")
        try:
            cost = float(raw_cost) if raw_cost is not None else None
        except (TypeError, ValueError):
            cost = None
        return {
            "text": message.get("content") or "",
            "model": body.get("model"),
            "tokens_in": int(usage.get("prompt_tokens") or 0),
            "tokens_out": int(usage.get("completion_tokens") or 0),
            "cost": cost,
        }


def router_free_only(base_url: str, timeout: float = 10.0):
    """Read the router's own free_only flag from /stats; None when unreachable."""
    try:
        timeout = _check_finite("timeout", timeout, 0.0,
                                MAX_TIMEOUT_SECONDS, lo_exclusive=True)
    except RunnerError:
        return None  # unusable probe timeout: fail closed, as unreachable
    root = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    try:
        with urllib.request.urlopen(root + "/stats", timeout=timeout) as resp:
            doc = json.loads(resp.read(2 * 1024 * 1024).decode("utf-8"))
        value = doc.get("free_only")
        return value if isinstance(value, bool) else None
    except Exception:
        return None


# --------------------------------------------------------------------------- run

def _pct(values: list[float], q: float):
    """Nearest-rank percentile (index = ceil(q*n) - 1)."""
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return round(ordered[index], 3)


def summarize(items: list[dict], workers: int, reps: int, wall_seconds: float,
              observed_max_in_flight: int, free_only: bool = False) -> dict:
    verified = sum(1 for r in items if r.get("verified"))
    errors = [r for r in items if r.get("error")]
    graded_failed = [r for r in items if not r.get("verified") and not r.get("error")]
    durations = [float(r.get("seconds") or 0.0) for r in items]
    wall_seconds = round(wall_seconds, 3)
    wall_hours = wall_seconds / 3600.0 if wall_seconds > 0 else 0.0

    def per_hour(n: int):
        if n == 0:
            return 0.0
        return round(n / wall_hours, 2) if wall_hours > 0 else None
    tok_in = sum(int(r.get("tokens_in") or 0) for r in items)
    tok_out = sum(int(r.get("tokens_out") or 0) for r in items)
    if free_only:
        # 0.0 USD is only claimed for a router /stats-verified free-only lane.
        cost_total: float | None = 0.0
        cost_per_verified: float | None = 0.0 if verified else None
    else:
        raw_costs = [r.get("cost_usd") for r in items]
        if all(isinstance(c, (int, float)) and not isinstance(c, bool)
               for c in raw_costs):
            cost_total = round(sum(float(c) for c in raw_costs if isinstance(c, (int, float))), 6)
            cost_per_verified = round(cost_total / verified, 6) if verified else None
        else:
            cost_total = None
            cost_per_verified = None
    models: dict[str, int] = {}
    for r in items:
        key = r.get("model") or "unknown"
        models[key] = models.get(key, 0) + 1
    error_kinds: dict[str, int] = {}
    for r in errors:
        head = str(r.get("error") or "")[:80]
        error_kinds[head] = error_kinds.get(head, 0) + 1
    return {
        "workers": workers,
        "reps": reps,
        "dispatches": len(items),
        "verified": verified,
        "verified_rate": round(verified / len(items), 4) if items else 0.0,
        "graded_failures": len(graded_failed),
        "error_failures": len(errors),
        "wall_seconds": wall_seconds,
        "tasks_per_hour": per_hour(verified),
        "attempts_per_hour": per_hour(len(items)),
        "mean_latency_seconds": round(sum(durations) / len(durations), 3) if durations else None,
        "p50_latency_seconds": _pct(durations, 0.50),
        "p95_latency_seconds": _pct(durations, 0.95),
        "tokens_in": tok_in,
        "tokens_out": tok_out,
        "tokens_total": tok_in + tok_out,
        "tokens_per_verified": round((tok_in + tok_out) / verified, 1) if verified else None,
        "quota_requests_per_verified": round(len(items) / verified, 3) if verified else None,
        "cost_usd": cost_total,
        "cost_usd_per_verified": cost_per_verified,
        "attention_human_actions": 0,
        "observed_max_in_flight": observed_max_in_flight,
        "models": dict(sorted(models.items(), key=lambda kv: -kv[1])),
        "error_kinds": error_kinds,
    }


def attempt(client, task: dict, rep: int = 0) -> dict:
    """Run one graded task against the client and return its result record."""
    t0 = time.monotonic()
    record = {
        "task_id": task["id"], "rep": rep, "started_utc": iso(time.time()),
        "seconds": 0.0, "verified": False, "error": None,
        "model": None, "tokens_in": 0, "tokens_out": 0, "cost_usd": None,
    }
    try:
        out = client.complete(task["prompt"])
        record["model"] = out.get("model")
        record["tokens_in"] = int(out.get("tokens_in") or 0)
        record["tokens_out"] = int(out.get("tokens_out") or 0)
        record["cost_usd"] = out.get("cost")
        record["verified"] = bool(grade(task, out.get("text") or ""))
        record["text_excerpt"] = (out.get("text") or "")[:160]
    except Exception as e:
        record["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        record["seconds"] = round(time.monotonic() - t0, 3)
        record["finished_utc"] = iso(time.time())
    return record


def _warmup(client, tasks, warmup: int) -> None:
    # Callers validate warmup against MAX_WARMUP before this runs; the
    # range() here is therefore bounded and never silently clamped.
    for i in range(warmup):
        try:
            client.complete(tasks[i % len(tasks)]["prompt"])
        except Exception:  # a failed warm-up is not counted; it only warms the path
            pass


def run_setting(client, tasks: list[dict], workers: int, reps: int, seed: int = 1,
                warmup: int = 1, progress=None, free_only: bool = False) -> dict:
    """Closed-loop setting: run the suite `reps` times through `workers` slots.

    At most `workers` tasks are submitted at a time, so an interrupt cannot
    leave a large queue of pending tasks waiting behind the running ones.
    """
    _check_tasks(tasks)
    workers = _check_int("workers", workers, 1, MAX_WORKERS)
    reps = _check_int("reps", reps, 1, MAX_REPS)
    warmup = _check_int("warmup", warmup, 0, MAX_WARMUP)
    planned = reps * len(tasks) + warmup
    if planned > MAX_TOTAL_DISPATCHES:
        raise RunnerError(
            f"planned dispatches {planned} (reps x tasks + warmup) exceed "
            f"the cap of {MAX_TOTAL_DISPATCHES}")
    _warmup(client, tasks, warmup)
    work: list[tuple[int, dict]] = [(rep, t) for rep in range(reps) for t in tasks]
    random.Random(seed + workers).shuffle(work)
    results: list[dict] = []
    inflight = {"now": 0, "max": 0}
    lock = threading.Lock()

    def one(rep: int, task: dict) -> dict:
        with lock:
            inflight["now"] += 1
            inflight["max"] = max(inflight["max"], inflight["now"])
        try:
            return attempt(client, task, rep)
        finally:
            with lock:
                inflight["now"] -= 1

    wall0 = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=workers)
    pending: set = set()
    next_index = 0
    try:
        while next_index < len(work) or pending:
            while next_index < len(work) and len(pending) < workers:
                rep, task = work[next_index]
                pending.add(pool.submit(one, rep, task))
                next_index += 1
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                record = fut.result()
                results.append(record)
                if progress:
                    progress(record)
    except KeyboardInterrupt:
        for fut in pending:
            fut.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    wall_seconds = time.monotonic() - wall0
    results.sort(key=lambda r: (r["started_utc"], r["task_id"], r["rep"]))
    summary = summarize(results, workers, reps, wall_seconds, inflight["max"],
                        free_only=free_only)
    summary["mode"] = "closed-loop"
    summary["items"] = results
    return summary


def run_setting_window(client, tasks: list[dict], workers: int, duration: float,
                       seed: int = 1, warmup: int = 1, backoff_on_error: float = 2.0,
                       progress=None, free_only: bool = False,
                       max_dispatches: int | None = None) -> dict:
    """Fixed-window setting: `workers` slots pull tasks for `duration` seconds.

    A failed attempt (router 503, timeout, ...) makes that slot sleep
    `backoff_on_error` seconds before it pulls the next task, so a quota-exhausted
    lane cannot spin thousands of instant failures per minute. The window is the
    same wall clock for every worker count, so tasks/hour compares like with like.

    A finite window alone does not bound quota burn (an instantly-answering
    or instantly-failing lane can dispatch arbitrarily often inside it), so
    total dispatches -- warm-up included -- are hard-capped at
    ``max_dispatches`` (default MAX_TOTAL_DISPATCHES; the CLI passes the
    sweep's remaining budget). Hitting the cap stops new dispatches, ends
    the setting early, and is reported as ``dispatch_cap_reached``.
    """
    _check_tasks(tasks)
    workers = _check_int("workers", workers, 1, MAX_WORKERS)
    duration = _check_finite("duration", duration, 0.0,
                             MAX_DURATION_SECONDS, lo_exclusive=True)
    warmup = _check_int("warmup", warmup, 0, MAX_WARMUP)
    backoff_on_error = _check_finite("backoff_on_error", backoff_on_error,
                                     0.0, MAX_BACKOFF_SECONDS)
    if max_dispatches is None:
        max_dispatches = MAX_TOTAL_DISPATCHES
    max_dispatches = _check_int("max_dispatches", max_dispatches, 1,
                                MAX_TOTAL_DISPATCHES)
    if warmup >= max_dispatches:
        raise RunnerError(
            f"warmup {warmup} leaves no dispatch budget under the cap "
            f"of {max_dispatches}")
    _warmup(client, tasks, warmup)
    order = list(range(len(tasks)))
    random.Random(seed + workers).shuffle(order)
    results: list[dict] = []
    inflight = {"now": 0, "max": 0}
    lock = threading.Lock()
    counter = {"n": 0, "cap_reached": False}
    budget = max_dispatches - warmup  # measured dispatches left under the cap

    def take_task():
        """Next (index, task), or None when the window or the cap is done."""
        with lock:
            if time.monotonic() >= deadline:
                return None
            if counter["n"] >= budget:
                counter["cap_reached"] = True
                return None
            i = counter["n"]
            counter["n"] += 1
        return i, tasks[order[i % len(order)]]

    def slot():
        while time.monotonic() < deadline:
            taken = take_task()
            if taken is None:
                break
            i, task = taken
            if time.monotonic() >= deadline:
                break
            with lock:
                inflight["now"] += 1
                inflight["max"] = max(inflight["max"], inflight["now"])
            record = attempt(client, task, i)
            with lock:
                inflight["now"] -= 1
                results.append(record)
            if progress:
                progress(record)
            if record["error"] and backoff_on_error > 0:
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    time.sleep(min(backoff_on_error, remaining))

    wall0 = time.monotonic()
    deadline = wall0 + duration
    threads = [threading.Thread(target=slot, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall_seconds = time.monotonic() - wall0
    results.sort(key=lambda r: (r["started_utc"], r["task_id"], r["rep"]))
    summary = summarize(results, workers, 0, wall_seconds, inflight["max"],
                        free_only=free_only)
    summary["mode"] = "fixed-window"
    summary["window_seconds"] = round(duration, 3)
    summary["dispatch_cap_reached"] = counter["cap_reached"]
    summary["items"] = results
    return summary


def parse_workers(text: str) -> list[int]:
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        raise RunnerError("no worker counts given")
    if len(parts) > MAX_WORKER_SETTINGS:
        raise RunnerError(
            f"at most {MAX_WORKER_SETTINGS} worker settings per sweep, "
            f"got {len(parts)}")
    out = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as e:
            raise RunnerError(f"invalid worker count {part!r}") from e
        out.append(_check_int("worker count", value, 1, MAX_WORKERS))
    return out


def print_table(settings: list[dict]) -> None:
    header = (f"{'workers':>7} {'verified':>10} {'rate':>6} {'tasks/h':>9} {'wall s':>8} "
              f"{'p50 s':>6} {'p95 s':>6} {'tok/verified':>12} {'net max':>7}")
    print(header)
    for s in settings:
        print(f"{s['workers']:>7} {s['verified']:>4}/{s['dispatches']:<4} {s['verified_rate']:>6.2f} "
              f"{s['tasks_per_hour']:>9} {s['wall_seconds']:>8.1f} "
              f"{s['p50_latency_seconds'] or 0:>6.2f} {s['p95_latency_seconds'] or 0:>6.2f} "
              f"{s['tokens_per_verified'] or 0:>12} {s['observed_max_in_flight']:>7}")


def _validate_cli_args(args, worker_counts: list[int], n_tasks: int) -> None:
    """Refuse an unbounded sweep before the /stats probe or any dispatch.

    Every knob is validated even when the selected mode would ignore it
    (e.g. --reps under --duration): a huge ignored value is a typo that
    would burn quota the moment the mode flag is dropped. The free_only
    probe ordering is unchanged -- it still gates every dispatch -- this
    only fails faster, before even that one GET.
    """
    _check_int("reps", args.reps, 1, MAX_REPS)
    _check_int("warmup", args.warmup, 0, MAX_WARMUP)
    _check_int("max_tokens", args.max_tokens, 1, MAX_MAX_TOKENS)
    _check_finite("timeout", args.timeout, 0.0, MAX_TIMEOUT_SECONDS,
                  lo_exclusive=True)
    _check_finite("backoff_on_error", args.backoff_on_error, 0.0,
                  MAX_BACKOFF_SECONDS)
    _check_finite("min_verified_rate", args.min_verified_rate, 0.0, 1.0)
    # duration == 0 is the closed-loop sentinel; anything else must be a
    # finite, bounded window. Negative/NaN used to fall through to
    # closed-loop silently, inf hung forever.
    duration = _check_finite("duration", args.duration, 0.0,
                             MAX_DURATION_SECONDS)
    if duration > 0:
        # Window dispatches are capped at runtime (cumulatively across
        # settings); warm-up alone must leave budget for measured work.
        if len(worker_counts) * args.warmup >= MAX_TOTAL_DISPATCHES:
            raise RunnerError(
                f"warmup alone ({len(worker_counts)} settings x "
                f"{args.warmup}) reaches the dispatch cap of "
                f"{MAX_TOTAL_DISPATCHES}")
    else:
        planned = len(worker_counts) * (args.reps * n_tasks + args.warmup)
        if planned > MAX_TOTAL_DISPATCHES:
            raise RunnerError(
                f"planned dispatches {planned} ({len(worker_counts)} "
                f"settings x (reps x tasks + warmup)) exceed the cap of "
                f"{MAX_TOTAL_DISPATCHES}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Worker-count throughput benchmark (free-model lane)")
    parser.add_argument("--workers", default="8,12,16",
                        help="comma-separated worker counts to compare (default 8,12,16)")
    parser.add_argument("--reps", type=int, default=2,
                        help="closed-loop repetitions of the suite per setting (ignored with --duration)")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="fixed-window seconds per setting (0 = closed-loop over --reps suites)")
    parser.add_argument("--backoff-on-error", type=float, default=2.0,
                        help="seconds a slot sleeps after a failed attempt in --duration mode")
    parser.add_argument("--tasks", default=str(DEFAULT_TASKS), help="task suite JSON")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model id (default auto = router ranking)")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--warmup", type=int, default=1, help="untimed warm-up completions per setting")
    parser.add_argument("--min-verified-rate", type=float, default=0.0,
                        help="exit 1 when any setting scores below this verified rate")
    parser.add_argument("--out", default="", help="write full JSON (summary + items) here")
    parser.add_argument("--allow-non-free", action="store_true",
                        help="run even when the router /stats free_only flag is not true; "
                             "cost is then taken from response usage (null when unknown)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    try:
        tasks = load_suite(args.tasks)
        worker_counts = parse_workers(args.workers)
        _validate_cli_args(args, worker_counts, len(tasks))
    except (SuiteError, RunnerError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    free_only = router_free_only(args.base_url)
    if free_only is not True and not args.allow_non_free:
        print(f"error: refusing to run: router {args.base_url} /stats reports "
              f"free_only={free_only!r}, not true; this benchmark measures the "
              f"free-model lane. Pass --allow-non-free to override.", file=sys.stderr)
        return 2

    try:
        client = RouterClient(args.base_url, model=args.model,
                              max_tokens=args.max_tokens, timeout=args.timeout)
    except RunnerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    started = utc_now()
    settings = []
    spent = 0  # dispatches so far, warm-up included (window-mode budget)
    dispatch_cap_reached = False
    for workers in worker_counts:
        if not args.quiet:
            kind = f"{args.duration:.0f}s window" if args.duration > 0 else f"{args.reps} reps"
            print(f"[throughput] workers={workers} tasks={len(tasks)} {kind} ...",
                  file=sys.stderr)
        try:
            if args.duration > 0:
                remaining = MAX_TOTAL_DISPATCHES - spent
                if remaining <= args.warmup:
                    # Sweep budget exhausted by earlier settings: stop
                    # starting new ones, keep the results already paid for.
                    dispatch_cap_reached = True
                    break
                summary = run_setting_window(
                    client, tasks, workers, args.duration,
                    warmup=args.warmup,
                    backoff_on_error=args.backoff_on_error,
                    free_only=free_only is True, max_dispatches=remaining)
                dispatch_cap_reached = bool(
                    summary.get("dispatch_cap_reached"))
            else:
                summary = run_setting(client, tasks, workers, args.reps,
                                      warmup=args.warmup,
                                      free_only=free_only is True)
        except RunnerError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        spent += int(summary.get("dispatches") or 0) + args.warmup
        settings.append(summary)

    doc = {
        "suite": "throughput-v1",
        "version": SUITE_VERSION,
        "suite_sha256": suite_sha256(tasks),
        "tasks": len(tasks),
        "reps": args.reps,
        "duration": args.duration,
        "mode": "fixed-window" if args.duration > 0 else "closed-loop",
        "backoff_on_error": args.backoff_on_error if args.duration > 0 else None,
        "base_url": args.base_url,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "router_free_only": free_only,
        "dispatch_cap_reached": dispatch_cap_reached,
        "started_utc": started,
        "finished_utc": utc_now(),
        "settings": settings,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        if not args.quiet:
            print(f"[throughput] wrote {out_path}", file=sys.stderr)
    if not args.quiet:
        print_table(settings)
    worst = min((s["verified_rate"] for s in settings), default=0.0)
    if worst < args.min_verified_rate:
        print(f"error: verified rate {worst:.3f} below --min-verified-rate "
              f"{args.min_verified_rate:.3f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
