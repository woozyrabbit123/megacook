# Council scoreboard

Does a council of models beat one strong model on hard tasks? This directory is the
instrument that answers the question **with evidence, not opinion**.

Two arms answer the same task:

| arm | how |
|---|---|
| **SOLO** | one strong model answers once |
| **COUNCIL** | proposer (same strong model) → falsifier (different family, instructed to attack the proposal) → arbiter (third family, decides the final answer) |

Every answer is then scored by `council/verify.py` against real evidence: hidden tests
that are actually executed, a repaired function that is actually run, the live config
validator, the live router ranking code, or anchors re-read from the source document.
A **separate grader model that took part in neither arm** sees the two answers labelled
X/Y in a deterministic blinded order and judges them against agent-independent ground
truth. The grader is recorded and compared with the evidence, but **never sets the
score** — the verdict is always the evidence's.

## Scoreboard row (`council/scoreboard.jsonl`)

One append-only JSON line per scored task, no personal data:

- `task_id`, `task_type` (`bug` / `design` / `research`), `title`, `task_sha256`, `suite_sha256`
- `answers.solo`, `answers.council` — both answers (and the raw replies, clipped)
- `agree` — did the two arms give the same answer
- `verification.proposal`, `verification.solo`, `verification.council` — per claim:
  what was claimed, whether it survived, and the evidence string (test name, executed
  value, validator error, document anchor)
- `grader` — model, blind label map, raw verdict, which arm label won, whether that
  agrees with the evidence
- `score` (`solo`, `council` = survived claims / total claims), `time_s`,
  `calls_used`, `winner` (`council` / `solo` / `tie`)
- `call_meta` — per role (`solo`, `proposer`, `falsifier`, `arbiter`, `grader`):
  configured model, `served_by` (the model the transport reports it actually
  served, when it reports one), transport, `finish_reason`, usage, `ok`/`error`.
  `served_by` is also surfaced as a role map; `served_by_mismatches` lists any
  role whose reported `served_by` differs from the configured model id (a silent
  fallback is visible, not misattributed). `grader.served_by` repeats the
  grader's value.
- `council` — proposer answer, falsifier verdict/issues, whether the arbiter changed
  the proposal
- Rows 1–8 predate the full per-role provenance schema and carry `legacy: true`
  plus a `legacy_reason`: rows 1–5 have no `call_meta`, and rows 6–8 have a
  `call_meta` without `model`/`served_by`/`transport`. They were written by
  earlier working copies and are not reproducible by the committed runner. Rows
  without `legacy` carry complete `call_meta` provenance.

Grading isolation: untrusted answer code runs in a bubblewrap sandbox
(`bwrap --unshare-all --die-with-parent --new-session`). Only `/usr`, `/bin`,
`/lib`, `/lib64` are bind-mounted read-only; the sandbox gets a fresh empty
`/home` (so the host home — including `~/.hermes/.env` and the council repo —
is absent), a throwaway writable workdir with `HOME`/`TMPDIR` inside it, and
unshared network/PID/IPC/UTS/user namespaces. Binaries stored under `$HOME`
(such as `node`) are bind-mounted individually into `/council-bin`, never
their parent directory. If `bwrap` is missing or fails to start, the verifier
raises `VerifyError` and refuses to execute the answer (`ok: false`); there is
no in-process or unsandboxed fallback. Before scoring, `scoreboard.jsonl`,
`rollup.json`, `rollup.md` and the run's `--out` scoreboard path are
snapshotted; if an answer changes any of them (or a verifier crashes / returns
`ok: false`), the files are restored and the row is refused rather than
recorded as a wrong answer.

## The tasks

| id | type | evidence |
|---|---|---|
| `b01-habit-tick-idempotent` | bug | hidden Node grade tests + baseline suite, actually executed on the repaired file |
| `b02-day-window-flipped-guard` | bug | the repaired function is executed against four behavioural checks (UTC windows, DST, exact boundary) |
| `d01-free-provider-config` | design | `megacook.config.validate()` is run on four candidate config edits; accepted/refused plus the keyword from the real `ConfigError` |
| `d02-config-edge-cases` | design | `validate()` run on six candidate config edits: IPv6 loopback, a DNS name resolving to loopback, a paid `[extra_providers]` entry, a `base_url` mismatch, `reasoning_effort = "minimal"`, credentials in the URL |
| `r01-ranking-score` | research | `Store.ranking()` is executed on a temp store with the same event logs; scores within 0.0015 of the live values |
| `r02-providers-doc-facts` | research | eight facts checked against `PROVIDERS.md`; the source anchors are re-read on every verification |

Each task JSON carries the full prompt, the required answer JSON, the ground truth
given to the blind grader, an oracle answer and a wrong control answer (used by the
offline controls).

## Running

```bash
# offline controls (no network): oracle/wrong/empty verifier controls, blind-map and
# grader controls, roll-up arithmetic — must print "all controls passed"
python3 council/selftest.py

# pytest unit tests
.venv/bin/python -m pytest -q tests/test_council.py

# plan only (no model calls)
python3 council/run_council.py --all --dry-run

# real run: both arms + blind grader per task, appends to council/scoreboard.jsonl
python3 council/run_council.py --all --min-or-remaining 10

# weekly roll-up to council/rollup.json + council/rollup.md
python3 council/rollup.py
```

Model roles default to (`council/common.py`):

| role | model id | transport |
|---|---|---|
| solo / proposer | `go/gpt-6-luna` | OpenCode Go Plus |
| falsifier | `go/glm-5.3-flash` | OpenCode Go Plus |
| arbiter | `go/claude-haiku-5-5` | OpenCode Go Plus |
| blind grader | `go/qwen3.8-flash` | OpenCode Go Plus |

Model ids are resolved by prefix (`council/common.transport`):

- `go/<id>` → OpenCode Go Plus API (`https://opencode.ai/zen/go/v1`, key in `~/.hermes/.env`)
- `local/<id>` → local llama-server arbiter (`127.0.0.1:8743`)
- anything else → the local megacook router (`127.0.0.1:8787`): free-only gate, rate
  limits and cooldowns apply, and the runner refuses to start unless the router
  reports `free_only: true` and OpenRouter free-tier remaining is above
  `--min-or-remaining`.

Override any role with `--solo-model`, `--proposer-model`, `--falsifier-model`,
`--arbiter-model`, `--grader-model`. The transports used are recorded per row in
`transports`.

## First scored run (2026-12-30)

Six tasks scored end to end (`council/scoreboard.jsonl`, 8 rows: b01 and b02 were
re-run once after the falsifier's 1500-token cap cut its reply off empty; the roll-up
uses the latest row per task). Rows 1–5 were written before `call_meta` was
recorded and are marked `legacy: true`; rows 6–8 record `call_meta` (without
`served_by`, which was added in the review-fix branch). Result: **6 ties — solo 1.0 and council 1.0 on every
task.** The task set is at ceiling for the solo model: nothing separated the arms, so
the roll-up routes every type to `hold`, marks the arbiter and falsifier as not (yet)
earning their calls, and keeps only the blind grader (it agreed with the evidence on
6/6).

Read that as a property of these six tasks, not a verdict on councils: on tasks a
strong model already solves, three extra calls buy nothing. Discriminating tasks
(where the solo arm actually fails) are what the scoreboard still needs.

Runs: `council-20261230-1` (all five), `-2` (d02), `-3` (b01, b02 re-run). The local
megacook router's free pools were exhausted at run time (OpenRouter free tier had ~2
of 1000 calls left, NVIDIA 100/100, Gemini 20/20, no Groq key), so the rows record
`transports: opencode-go` (OpenCode Go Plus allowance, four distinct model families).
Point `--solo-model` etc. at router model ids (e.g.
`openrouter/nvidia/nemotron-3-ultra-550b-a55b:free`) to run on the free pool instead.

## Roll-up (`council/rollup.json`, `council/rollup.md`)

Weekly answer to the board's questions, computed from `scoreboard.jsonl` (latest row
per task):

- **win rate** — council wins / all tasks and / decisive tasks; mean verified score
- **cost per win** — the router is free-only, so USD is 0; cost is measured in model
  calls and wall seconds per win for each arm
- **roles** — did the arbiter change the answer, and did that improve the verified
  score; did FLAWED falsifier flags lead to a better final answer; did the blind
  grader agree with the evidence. Roles that never changed an outcome are listed
  under `drop`, the ones that earned their place under `keep`
- **routing** — per task type (`bug`, `design`, `research`): council wins vs solo
  wins → `council`, `solo` or `hold`
- **voided rounds** — a round whose latest row carries a non-empty
  `served_by_mismatches` (a role was served by a substituted model, so family
  distinctness is lost) is excluded from every score above and listed under
  `voided` / `tasks_voided`; the markdown roll-up names the voided tasks.

## Evidence classes

The brief asks for tasks graded on evidence — tests passing, a reproduced bug, a
prediction that came true, a verified source. Each task records its class:

- `tests_passing` — hidden grade tests + baseline suite executed against the repaired file (b01)
- `behavioural_checks` — the repaired function executed against stated contract cases (b02)
- `live_code_outcome` — predictions compared with the live validator's outcome (d01)
- `live_code_computation` — numbers compared with the live ranking code (r01)
- `verified_source` — facts compared with a source document whose anchors are re-read (r02)
