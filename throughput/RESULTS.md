# Throughput benchmark — 2026-12-30 (free-model router lane)

Command (exact):

```bash
python3 throughput/run_throughput.py --workers 8,12,16 --duration 60 \
    --warmup 1 --backoff-on-error 2 \
    --out throughput/results/router-sweep-2026-12-30.json
```

Lane: local megacook router `http://127.0.0.1:8787/v1`, `model=auto`,
router `/stats` reported `free_only=true` at run time, cost 0.00 USD.
Suite: `throughput-v1` v1.0.0, 16 graded tasks,
sha256 `decc236f7e4f99c625868dec18ad5de56249db39a0d7c39695ce1d3d040ceb81`.
Run window: 2026-12-30T08:37:48Z – 08:40:52Z, 60 s fixed window per setting,
one warm-up completion per setting, 2 s backoff after a failed attempt,
observed max in-flight = 8 / 12 / 16 (the ceiling was reached in every
setting).

## Measured

| workers | verified | verified rate | tasks/hour | mean latency per verified | wall per verified | attempts per verified | attempts (60 s) | tokens per verified | cost per verified | attention |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8  | 15 | 6.58 % | **891.5** | 3.01 s | 4.04 s | 15.2 | 228 | 77.3  | 0.00 USD | 0 actions |
| 12 | 15 | 4.17 % | **898.4** | 2.55 s | 4.01 s | 24.0 | 360 | 66.8  | 0.00 USD | 0 actions |
| 16 | 14 | 2.92 % | **825.0** | 2.36 s | 4.36 s | 34.2 | 479 | 117.4 | 0.00 USD | 0 actions |

`verified rate` = verified / attempts. `wall per verified` =
`wall_seconds / verified` — the elapsed seconds each verified outcome occupies
at that worker count (the inverse of tasks/hour).

## Reading

* **8 is the smallest count reaching the quota ceiling.** 12 and 16 workers
  produced the same or fewer verified outcomes in the same minute (15, 15,
  14); the 891 → 898 → 825 spread is one 60 s window of noise. 8 and 12 are
  flat, not ordered, and neither is better than the other.
* **The ceiling is the free-quota bucket, not worker count.** Across the
  three 60 s windows the 44 successes were 30 on
  `nvidia/nemotron-3-ultra-550b-a55b` (router bucket 10/min) and 14 on
  `gemini-3.5-flash-lite` (bucket 5/min) — the buckets refill about 15 per
  minute (≈ 900/hour), and the 8- and 12-worker windows got 15 while the
  16-worker window got 14. Every one of the 44 successes passed its grader
  (graded failures = 0). Every other
  attempt (213 / 345 / 465 in 60 s) was the router refusing with `503
  no_free_model_available` after the buckets drained: the free openrouter
  models answered HTTP 429 upstream throughout, and cloudflare/gemini daily
  quota was already at 0 / ran out inside the sweep.
* **Extra workers only buy rejected attempts.** Attempts per verified outcome:
  15.2 at 8 workers, 24.0 at 12, 34.2 at 16. At 16 workers the lane burns 2.2×
  the requests for no additional verified work and its verified rate drops
  from 6.6 % to 2.9 %.
* Verified answers arrive in a burst when a minute bucket refills (9–12 in the
  first two seconds of each minute window, then one or two at the next minute
  boundary), not spread through the window.
* Cost: 0.00 USD per verified outcome (free-only router, `free_only=true`).
  Real resource cost: 15.2 router requests per verified outcome at 8 workers,
  and the sweep consumed free daily quota (gemini 19 → 0, nvidia 75 → 32
  across the smoke + sweep runs).

## What this does NOT measure

* **The graded tasks are synthetic.** `throughput-v1` is 16 short fixed
  prompts with deterministic graders written for this benchmark. They are not
  real user or repository work, and passing one is not a completed agent task.
* **It is not the opencode Zen free worker pool.** That pool (the fleet the
  autoscaler currently scales, `[autoscaler.adapter]
  megacook.opencode_workers:OpenCodeWorkerAdapter`) could not be measured:
  every `opencode/*-free` model has returned `Free usage limit reached` since
  06:36Z (50 log entries, latest 08:30Z), and two timed probes hung with no
  output. `max_workers` for that fleet cannot be chosen from these numbers.
* **The unit of task is a single graded completion**, not a multi-minute agent
  task. The 891/hour figure is the free-lane ceiling for the 16-task suite; a
  full agent task typically costs an order of magnitude more requests, so its
  per-task throughput would be lower by about that factor at the same bucket
  ceiling.
* **Single window per setting, no repeat.** Treat 891 vs 898 vs 825 as
  "flat", not as an ordering between 8 and 12.
* **Quota state moves.** By the end of the sweep gemini's daily quota was 0
  and nvidia had 32 left, so an immediate rerun would be lower; the same
  command after a quota reset, a fixed openrouter key/limit, or a new provider
  is the apples-to-apples comparison.

## Supporting runs

* `throughput/results/router-closed-loop-1w-2026-12-30.json` — closed-loop
  protocol, 1 worker, 16 tasks: 14/16 verified (87.5 %), 45.5 s wall, 1108
  tasks/hour on that protocol. Different protocol (no fixed window) and run
  before the buckets were drained; kept as the single-worker baseline and the
  grader-quality check (2 failures were router 503s, 0 graded failures).
* opencode Zen free pool probe, 08:28–08:30Z: `opencode/deepseek-v4.1-flash-free`
  timed out after 100 s, `opencode/iceman-free` rc=124 after 40 s, both
  0 bytes stdout, `opencode.log` shows `Free usage limit reached` for all
  models from 06:36:27Z to 08:30:26Z.
