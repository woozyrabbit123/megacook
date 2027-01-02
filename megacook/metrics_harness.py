"""Fast-reply metrics harness: ack, first token, tokens/sec, queue wait.

Offline and pure: callers (Cookie's fast-path router, workers, probes)
feed per-request timings; this module reports distribution stats and a
budget verdict.  Nothing here probes the network, sends, or writes.

Budgets (Dairy Works lane): ack p95 <= 300 ms, first-token p95 <= 1 s.
Queue wait and tokens/sec are reported, not budgeted yet.

Timeline semantics (durations from request submission, milliseconds):
``queue_wait_ms`` (submit -> dispatch) <= ``ack_ms`` (submit -> ack)
<= ``first_token_ms`` (submit -> first streamed token).
``generation_ms`` is first-token -> last-token; a sample's tokens/sec is
``output_tokens / (generation_ms / 1000)``.

Fail closed: a corrupt sample is refused with ``MetricsError``, never
silently dropped, clamped or counted; an empty harness never passes.
Reports carry numbers only -- no prompt text, ids or timestamps.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Iterable, Optional

ACK_BUDGET_MS = 300.0
FIRST_TOKEN_BUDGET_MS = 1000.0
MAX_DURATION_MS = 7 * 86400 * 1000.0  # a week: beyond is corrupt, not slow
MAX_OUTPUT_TOKENS = 10 ** 9
DEFAULT_MAX_SAMPLES = 100_000

_FIELDS = frozenset({
    "queue_wait_ms", "ack_ms", "first_token_ms",
    "generation_ms", "output_tokens",
})


class MetricsError(ValueError):
    """Refused metrics input: corrupt, unbounded or out of order."""


def _number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetricsError(f"{what} must be a number")
    out = float(value)
    if not math.isfinite(out):
        raise MetricsError(f"{what} must be finite")
    return out


def _duration_ms(value, what: str) -> float:
    out = _number(value, what)
    if out < 0.0 or out > MAX_DURATION_MS:
        raise MetricsError(f"{what} out of range")
    return out


def _tokens(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MetricsError("output_tokens must be an int")
    if value < 0 or value > MAX_OUTPUT_TOKENS:
        raise MetricsError("output_tokens out of range")
    return value


def percentile(values: Iterable[float], q: float) -> float:
    """Linear-interpolation percentile; refuses empty/corrupt input."""
    qv = _number(q, "percentile")
    if qv < 0.0 or qv > 100.0:
        raise MetricsError("percentile out of range")
    if isinstance(values, (str, bytes)) or values is None:
        raise MetricsError("values must be an iterable of numbers")
    try:
        vals = sorted(_number(v, "value") for v in values)
    except TypeError:
        raise MetricsError("values must be an iterable of numbers") from None
    if not vals:
        raise MetricsError("percentile of no values")
    if len(vals) == 1:
        return vals[0]
    rank = (qv / 100.0) * (len(vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return vals[int(rank)]
    return vals[lo] + (vals[hi] - vals[lo]) * (rank - lo)


def _stats(values: list, budget_ms: Optional[float]) -> dict:
    if not values:
        out = {"count": 0, "mean": None, "p50": None, "p95": None,
               "p99": None, "max": None, "budget_ms": budget_ms}
        if budget_ms is not None:
            out["breaches"] = 0
            out["within_budget_fraction"] = None
        return out
    out = {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values),
        "budget_ms": budget_ms,
    }
    if budget_ms is not None:
        breaches = sum(1 for v in values if v > budget_ms)
        out["breaches"] = breaches
        out["within_budget_fraction"] = (len(values) - breaches) / len(values)
    return out


class MetricsHarness:
    """Collect per-request timings, report stats + budget verdict."""

    def __init__(self, *, ack_budget_ms: float = ACK_BUDGET_MS,
                 first_token_budget_ms: float = FIRST_TOKEN_BUDGET_MS,
                 max_samples: int = DEFAULT_MAX_SAMPLES):
        self._ack_budget = _duration_ms(ack_budget_ms, "ack_budget_ms")
        self._first_budget = _duration_ms(
            first_token_budget_ms, "first_token_budget_ms")
        if self._ack_budget <= 0.0 or self._first_budget <= 0.0:
            raise MetricsError("budgets must be positive")
        if (isinstance(max_samples, bool)
                or not isinstance(max_samples, int) or max_samples < 1):
            raise MetricsError("max_samples must be a positive int")
        self._max_samples = max_samples
        self._samples: list = []

    def record(self, **sample) -> None:
        if set(sample) != _FIELDS:
            raise MetricsError(
                f"sample fields must be exactly {sorted(_FIELDS)}")
        queue = _duration_ms(sample["queue_wait_ms"], "queue_wait_ms")
        ack = _duration_ms(sample["ack_ms"], "ack_ms")
        first = _duration_ms(sample["first_token_ms"], "first_token_ms")
        generation = _duration_ms(sample["generation_ms"], "generation_ms")
        tokens = _tokens(sample["output_tokens"])
        if not queue <= ack <= first:
            raise MetricsError("timeline order queue <= ack <= first token")
        if tokens > 0 and generation <= 0.0:
            raise MetricsError("tokens with no generation time")
        if len(self._samples) >= self._max_samples:
            raise MetricsError("sample cap reached; refusing, not dropping")
        self._samples.append((queue, ack, first, generation, tokens))

    def record_timestamps(self, *, submitted_at, dispatched_at, ack_at,
                          first_token_at, finished_at,
                          output_tokens) -> None:
        stamps = [_number(v, name) for v, name in (
            (submitted_at, "submitted_at"), (dispatched_at, "dispatched_at"),
            (ack_at, "ack_at"), (first_token_at, "first_token_at"),
            (finished_at, "finished_at"))]
        if stamps != sorted(stamps):
            raise MetricsError("timestamps must be non-decreasing")
        base = stamps[0]
        self.record(
            queue_wait_ms=(stamps[1] - base) * 1000.0,
            ack_ms=(stamps[2] - base) * 1000.0,
            first_token_ms=(stamps[3] - base) * 1000.0,
            generation_ms=(stamps[4] - stamps[3]) * 1000.0,
            output_tokens=output_tokens,
        )

    def reset(self) -> None:
        self._samples.clear()

    def summary(self) -> dict:
        samples = list(self._samples)
        ack = _stats([s[1] for s in samples], self._ack_budget)
        first = _stats([s[2] for s in samples], self._first_budget)
        rates = [s[4] / (s[3] / 1000.0) for s in samples if s[4] > 0]
        total_tokens = sum(s[4] for s in samples)
        total_generation_s = sum(s[3] for s in samples if s[4] > 0) / 1000.0
        if not samples:
            verdict, ok = "insufficient_data", False
        elif ack["p95"] <= self._ack_budget and \
                first["p95"] <= self._first_budget:
            verdict, ok = "pass", True
        else:
            verdict, ok = "fail", False
        return {
            "ok": ok,
            "verdict": verdict,
            "count": len(samples),
            "queue_wait_ms": _stats([s[0] for s in samples], None),
            "ack_ms": ack,
            "first_token_ms": first,
            "tokens_per_second": _stats(rates, None),
            "aggregate_tokens_per_second": (
                total_tokens / total_generation_s
                if total_generation_s > 0 else None),
            "total_output_tokens": total_tokens,
        }


class RequestTimer:
    """Monotonic per-request timer feeding a MetricsHarness.

    Plug-in point for Cookie's router/workers: construct at submit,
    call dispatched()/ack()/first_token() as events happen, finish()
    with the output token count.  Out-of-order or repeated events
    raise MetricsError rather than recording a corrupt sample.
    """

    _ORDER = ("dispatched", "ack", "first_token", "finished")

    def __init__(self, harness: MetricsHarness,
                 clock: Callable[[], float] = time.monotonic):
        if not isinstance(harness, MetricsHarness):
            raise MetricsError("harness must be a MetricsHarness")
        self._harness = harness
        self._clock = clock
        self._stamps = {"submitted": self._read()}
        self._next = 0

    def _read(self) -> float:
        return _number(self._clock(), "clock")

    def _mark(self, name: str) -> None:
        if self._next >= len(self._ORDER) or self._ORDER[self._next] != name:
            raise MetricsError(f"{name} out of order")
        stamp = self._read()
        if stamp < max(self._stamps.values()):
            raise MetricsError("clock went backwards")
        self._stamps[name] = stamp
        self._next += 1

    def dispatched(self) -> None:
        self._mark("dispatched")

    def ack(self) -> None:
        self._mark("ack")

    def first_token(self) -> None:
        self._mark("first_token")

    def finish(self, output_tokens: int) -> dict:
        self._mark("finished")
        s = self._stamps
        self._harness.record_timestamps(
            submitted_at=s["submitted"], dispatched_at=s["dispatched"],
            ack_at=s["ack"], first_token_at=s["first_token"],
            finished_at=s["finished"], output_tokens=output_tokens)
        return self._harness.summary()
