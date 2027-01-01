# Throughput benchmark: tasks/hour at N workers

Fixed-ruler benchmark for the free-model worker lane: how many **verified**
tasks per hour does the lane complete at 8, 12 and 16 concurrent workers, and
what does each verified outcome cost in quota, latency and human attention?

## Run it

```bash
# sweep 8, 12 and 16 workers, 60-second fixed window each
python3 throughput/run_throughput.py --workers 8,12,16 --duration 60 \
    --out throughput/results/router-sweep.json

# closed-loop alternative: run the whole suite --reps times per setting
python3 throughput/run_throughput.py --workers 8,12,16 --reps 2 \
    --out throughput/results/closed-loop.json
```

The runner talks to the local megacook router (`http://127.0.0.1:8787/v1`,
`model=auto`) and checks the router's `free_only` flag from `/stats` before
starting. **The runner refuses to run (exit 2) unless `/stats` reports
`free_only: true`.** Pass `--allow-non-free` to override that gate explicitly;
cost is then read from the response's `cost` / `usage.cost` field, or reported
as `null` when the response carries none. With a verified free-only router,
cost is 0.0 USD by construction and is reported as 0.0.

The graded tasks in `throughput/tasks.json` are **synthetic** short prompts
with deterministic graders, not real user or repository work.

Unit tests (no network): `pytest tests/test_throughput_bench.py`.

## What is a "task"

One prompt from `throughput/tasks.json` (suite `throughput-v1`, 16 tasks:
short exact-answer prompts, small arithmetic, extraction, a JSON object, a
few knowledge items) is one task. One task = one graded chat completion.

A **verified outcome** is a completion whose answer passes that task's
deterministic grader. A returned call is not a completed task; a 503, a
timeout or a wrong answer is counted as a failure, never as work done.

`tasks/hour` = `verified / wall_seconds * 3600`. The suite digest
(`suite_sha256`) is stored in every result file so the ruler can be checked
before comparing two runs.

## Modes

* **`--duration S` (fixed window, used for the 2026-12-30 sweep):** `workers`
  slots pull tasks from the shuffled suite for `S` seconds. Same wall clock
  for every worker count, so tasks/hour compares like with like, and quota use
  is bounded by the time window and the lane's rate limits. After a failed
  attempt a slot sleeps `--backoff-on-error` seconds (default 2) so an
  exhausted lane cannot spin thousands of instant failures.
* **`--reps R` (closed loop):** `R * len(tasks)` dispatches through `workers`
  slots; wall time is whatever the lane needs. Bounded quota, but the last
  wave is quantised by `workers`, so it is the weaker of the two for comparing
  worker counts. At most `workers` tasks are submitted at a time, so an
  interrupt cannot leave a long queue of pending tasks behind the running ones.

Everything is seeded per setting (same task mix at every worker count) and
one untimed warm-up completion runs before each setting.

## Reported per setting

`verified`, `verified_rate`, `dispatches`, `tasks_per_hour`,
`attempts_per_hour`, `wall_seconds`, `mean`/`p50`/`p95` attempt latency,
`tokens_per_verified`, `quota_requests_per_verified` (`dispatches/verified`),
`cost_usd_per_verified` (0.0), `attention_human_actions` (0), per-model
counts, error kinds and `observed_max_in_flight` (proves the worker ceiling
was actually reached).

Not measured here: multi-step agent tasks (a full opencode/Hermes worker run).
This suite measures single-shot graded completions on the router's free-model
lane. See `RESULTS.md` for the 2026-12-30 numbers and the limits of the
reading.
