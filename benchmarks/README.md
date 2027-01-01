# Fixed megacook benchmark

A deterministic, offline benchmark for megacook. It runs one fixed suite of
**8 tasks** — the 3 demo apps plus 5 standard small tasks — and reports, per
task and in total:

- wall-clock time in milliseconds,
- pass/fail from declared assertions (pass rate),
- token usage split **free vs paid**.

The default run makes **no network calls and uses no provider credentials**
and runs the built-in offline reference engine, so it records **0 tokens**.
A real model run plugs in a runner that writes candidate artifacts and returns
a usage record; the harness grades the artifacts and records the injected
tokens.

## Layout

```
benchmarks/
  tasks.json          fixed suite: 3 demos + 5 standard tasks, inputs, checks
  run_bench.py        runner: workdir per task, grading, timing, tokens, CLI
  offline_engine.py   deterministic offline reference engine (0 tokens)
  results/            committed result JSON from published runs
  RESULTS.md          published first numbers (host, Python, per-task ms, pass rate)
```

The 3 demos are the runnable specs already in `eval/tasks/` (Demo 1
`a01-habit-tracker`, Demo 2 `a02-expense-splitter`, Demo 3 `a03-markdown-notes`).
`tasks.json` references each spec via `spec_ref`; the runner reads the prompt
and the reference artifact from `eval/tasks/<id>/` and grades the candidate
`index.html` with the benchmark's static contract checks (page structure,
required `data-testid` hooks, no external resources). Full behavioural grading
(streaks, CSV export, markdown preview, layout at 1280/390, console errors)
lives in `eval/` and needs Node + headless Chromium; this benchmark stays pure
stdlib Python so it can run anywhere and be timed cheaply.

## Task set

| id | kind | what it asserts |
|---|---|---|
| a01-habit-tracker | demo | `index.html` is a real page, has habit hooks (`habit-input`, `habit-add`, `habit-row`, `habit-tick`, `habit-streak`, `done-count`), no external resources |
| a02-expense-splitter | demo | real page, all expense-splitter hooks (people, expenses, balances, CSV export), no external resources |
| a03-markdown-notes | demo | real page, all markdown-notes hooks (editor, notes list, preview, search), no external resources |
| s01-slugify-titles | standard | slugs for 4 titles (accents folded, punctuation dropped, `-` collapsed) in `output.json` |
| s02-json-aggregate | standard | paid total + sorted paid order ids per customer, unpaid-only customers omitted, in `output.json` |
| s03-csv-summary | standard | per-department count/total/average from CSV, in `output.json` |
| s04-file-transform | standard | slugified target `.md` files with collision suffixes, verbatim content, sorted `manifest.json` |
| s05-log-filter | standard | ERROR-only lines, deduplicated, sorted by timestamp, in `output.txt` |

All 8 tasks have at least one asserted check; `s04` has four. The suite digest
(`suite_sha256`, SHA-256 of `tasks.json`) is written into every result row so
numbers from different task definitions can't be mixed.

## Run it

```bash
# dry run: offline reference engine, all tasks pass, 0 tokens
python3 benchmarks/run_bench.py

# save the full JSON result
python3 benchmarks/run_bench.py --out benchmarks/results/2026-12-30.json

# stricter / looser gate on pass rate (default 1.0 = all tasks must pass)
python3 benchmarks/run_bench.py --min-pass-rate 0.75
```

Exit codes: `0` pass rate at or above `--min-pass-rate`, `1` below it, `2`
harness/config/usage error. `--json` prints the full JSON result instead of the
table; `--keep` leaves the per-task workdirs on disk under one `megacook-bench-*`
temp root and prints each path to stderr (without `--keep` the tree is removed on
exit).

Default `--min-pass-rate 1.0` means a single failed assertion fails the run
(non-zero exit), which is what the integrity controls rely on.

## Recording a real model run

The runner is pluggable. Two ways to supply a real model's output and usage:

**1. Runner function (recommended).** Write a module (or a file) with a
callable `run(task, workdir)` (CLI form `module:function` or
`path/to/file.py:function`):

```python
# my_model_runner.py
from pathlib import Path

def run(task, workdir):
    """Produce the task artifacts in workdir; return a usage record or None."""
    # task has: id, kind ('demo'|'standard'), title, prompt.
    # standard tasks also have `input`. The demo golden `reference` path is
    # withheld from custom runners (only the built-in offline engine gets it).
    # 1. call your megacook pipeline / router with task["prompt"] (+ input)
    # 2. write index.html (demo) or output.json/output.txt/files (standard)
    #    into Path(workdir)
    # 3. return the token split by provider class: free providers vs paid
    return {
        "usage": {
            "free_tokens": 0,
            "paid_tokens": 0,
            "model": "your-model",
            "provider": "your-provider",
        }
    }
```

```bash
python3 benchmarks/run_bench.py --runner my_model_runner.py:run --out run.json
```

The harness never runs the model itself and never touches the network: your
runner owns the model call and reports its own usage. `free_tokens` and
`paid_tokens` are required non-negative integers (booleans, negatives and a
mismatched `total_tokens` are rejected loudly); `total_tokens` is derived as
`free_tokens + paid_tokens`.

**2. Usage sidecar.** If the run happens elsewhere (a megacook pipeline run, a
CI job) and you only have its logs, write a JSON file mapping task id to usage
and pass it with `--usage`:

```json
{
  "a01-habit-tracker": {"free_tokens": 1200, "paid_tokens": 300, "model": "m", "provider": "p"},
  "s05-log-filter": {"free_tokens": 50, "paid_tokens": 0}
}
```

```bash
python3 benchmarks/run_bench.py --usage usage.json --out run.json
```

The sidecar overrides any tokens returned by the runner. Unknown task ids and
malformed records exit 2 rather than being silently dropped. Tasks without a
record stay at 0 tokens with `"source": "dry-run"` / `"none"`.

## Result shape

`run_bench.py` returns / writes JSON with:

- top level: `suite`, `suite_version`, `suite_sha256`, `started_at`,
  `finished_at`, `host`, `python`, `platform`, `runner`, `tasks`, `summary`;
- each task row: `id`, `kind`, `title`, `passed`, `wall_ms` (runner plus
grading of that task), `checks`
  (`id`, `ok`, `detail`), `usage` (`free_tokens`, `paid_tokens`,
  `total_tokens`, `source`, optional `model`/`provider`);
- `summary`: `tasks`, `passed`, `failed`, `pass_rate`, `min_pass_rate`, `ok`,
  `wall_ms`, `free_tokens`, `paid_tokens`, `total_tokens`.

Published numbers live in `RESULTS.md`, with the raw JSON under `results/`.

## Changing the task set

Tasks are fixed: changing prompts/inputs/checks after results exist means
bumping `version` in `tasks.json` and re-publishing `RESULTS.md` and
`results/`. The suite digest in each result row pins which definition produced
the numbers. Tests for the harness live in `tests/test_benchmark.py`
(positive control, failing-assertion negative control, demo missing-hooks
control, usage injection and malformed-usage refusal, no-network proof,
`--keep` retention vs default cleanup, and reference-path withholding).
