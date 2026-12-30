# megacook benchmark — published results

First published numbers for the fixed megacook benchmark (suite `megacook-fixed`
v1.0.0, 3 demos + 5 standard tasks). Raw JSON: `results/2026-12-30.json`.

## Run

- Date: 2026-12-30 (08:18 UTC)
- Host: `zenith-mint` (Linux 7.0.0-56-generic x86_64, glibc 2.39)
- Python: 3.14.7
- Runner: `offline` (deterministic dry run — offline reference engine, no
  network, no model calls)
- Suite digest (`suite_sha256`): `ff36446749a69bcbedb994939cc33c43116d3cdcd4a1722c7037cc83751bd072`
- Command: `python3 benchmarks/run_bench.py --out benchmarks/results/2026-12-30.json`

## Totals

| measure | value |
|---|---|
| tasks | 8 (3 demo, 5 standard) |
| passed | 8 |
| failed | 0 |
| pass rate | 100.0% (8/8) |
| total wall time | 5.564 ms |
| free tokens | 0 |
| paid tokens | 0 |
| total tokens | 0 |

## Per task

| task | kind | status | wall ms | checks | free tokens | paid tokens |
|---|---|---|---:|---:|---:|---:|
| a01-habit-tracker | demo | PASS | 0.165 | 3/3 | 0 | 0 |
| a02-expense-splitter | demo | PASS | 0.123 | 3/3 | 0 | 0 |
| a03-markdown-notes | demo | PASS | 0.116 | 3/3 | 0 | 0 |
| s01-slugify-titles | standard | PASS | 0.204 | 1/1 | 0 | 0 |
| s02-json-aggregate | standard | PASS | 0.091 | 1/1 | 0 | 0 |
| s03-csv-summary | standard | PASS | 0.113 | 1/1 | 0 | 0 |
| s04-file-transform | standard | PASS | 0.309 | 4/4 | 0 | 0 |
| s05-log-filter | standard | PASS | 0.084 | 1/1 | 0 | 0 |

## What these numbers are — and are not

This is the baseline calibration run of the instrument, not a model score.
The default runner is the offline reference engine (it copies the eval golden
for the 3 demos and computes the 5 standard answers deterministically), so 8/8
passing proves the harness, task specs and checks are coherent and the timing
is the harness overhead on this host. It recorded 0 tokens because it makes no
model calls; a real model run passes `--runner` or `--usage` and the tokens it
reports split free vs paid (see `README.md`).

Before this change the repo had no fixed, offline, time/pass-rate/token
benchmark and no published numbers.

## Reproducing

```bash
python3 benchmarks/run_bench.py
```

Expect the same 8/8 and 0 tokens; wall-clock ms vary by host and load (total
was 5.6 ms on `zenith-mint`). A different suite definition changes
`suite_sha256` and requires a version bump and a new results file.

To publish a model run: run with `--runner module:fn` or `--usage usage.json`,
write the JSON under `results/<date>-<model>.json`, and add its table here with
the model, provider and free/paid token split.
