# Latency metrics harness

Fixed-ruler latency check for the router lane: how fast does a request get
acknowledged, how soon does the first token arrive, how fast do tokens
stream after that, and how long did the request spend waiting in the queue?
It measures responsiveness only — answer quality lives in
[`benchmarks/`](../benchmarks/README.md) and tasks/hour at N workers in
[`throughput/`](../throughput/README.md).

## Budgets

| Metric | Budget | Definition |
| --- | --- | --- |
| Ack | **< 300 ms** | request sent → router acknowledgement (response headers / first stream event) |
| Time to first token (TTFT) | **< 1 s** | request sent → first content token |
| Queue wait | reported, no budget yet | submitted → dispatched to a provider/worker |
| Tokens/sec | reported, no budget yet | `(output_tokens - 1) / (last_token - first_token)` |

Queue wait is reported separately so a slow TTFT can be attributed: TTFT is
the user-visible number and includes any queueing, while
`ttft_after_dispatch_ms` (dispatch → first token) shows the provider's share.
Ack must stay fast even when the request then queues — acknowledging is not
dispatching. Tokens/sec excludes TTFT, and is `null` for a single-token (or
failed) response rather than a made-up rate.

Budgets are judged on the **p95** of a run, with p50 and max reported
alongside; a single fast sample proves nothing. Failed, timed-out and
rate-limited attempts are counted as failures and listed by error kind —
never silently dropped from the denominator.

## Use it

Library first (`megacook/metrics_harness.py`, stdlib only, offline): the
router/worker feeds timings, the harness judges budgets. A probe runner
against the local router is the next step, not in this change.

```python
from megacook.metrics_harness import MetricsHarness, RequestTimer

harness = MetricsHarness()          # ack p95 <= 300ms, TTFT p95 <= 1s
timer = RequestTimer(harness)       # at submit
timer.dispatched(); timer.ack(); timer.first_token()
report = timer.finish(output_tokens=128)   # JSON-serialisable dict
```

Corrupt or out-of-order samples raise `MetricsError` and are never
counted; an empty harness reports `insufficient_data`, never a pass.

## Report format

`summary()` reports, per metric: count, mean, p50/p95/p99, max, budget, breaches and within-budget fraction, plus aggregate tokens/sec. Illustrative shape:

```json
{"ok": true, "verdict": "pass", "count": 20,
 "ack_ms": {"count": 20, "mean": 96.0, "p50": 84.0, "p95": 210.0,
            "p99": 240.0, "max": 260.0, "budget_ms": 300.0,
            "breaches": 0, "within_budget_fraction": 1.0},
 "first_token_ms": {"p95": 890.0, "budget_ms": 1000.0, "...": "..."},
 "queue_wait_ms": {"p95": 140.0, "budget_ms": null, "...": "..."},
 "tokens_per_second": {"mean": 38.2, "...": "..."},
 "aggregate_tokens_per_second": 37.9, "total_output_tokens": 2560}
```

(Numbers illustrative, not a measured run.) Reports carry numbers
only: no prompt text, ids or timestamps. A run is only comparable
with another at the same sample count, model and router configuration.
