# CLI reference: config checks and worker fleets

Configuration discovery checks an explicit `--config` path, then
`MEGACOOK_CONFIG`, `/etc/megacook/config.toml` (the `--system` layout),
`$XDG_CONFIG_HOME/megacook/config.toml`, and
`~/.config/megacook/config.toml`, before falling back to the packaged config.
The explicit and environment override paths are selected as given and bypass
the system layout. Otherwise the system config is probed first, fail-closed:
if `/etc/megacook/` exists but its `config.toml` is missing, discovery raises
instead of downgrading to a user config or the packaged config, and a
candidate that is dangling, non-regular or blocked by a non-directory
component likewise raises rather than falling through. The XDG and home
locations are used when their config files exist and no system layout is
present.

## megacook check-config

`megacook check-config` validates the configuration file locally: no provider is
called and nothing touches the network. Run it with an explicit config path:

```bash
megacook --config /etc/megacook/config.toml check-config
```

For a user-owned config in development, set `MEGACOOK_DEV_CONFIG=1`.
A valid config prints `configuration OK` and exits 0; a config file that is not
owned by root is refused with exit code 2. If `heartbeat.takeover_command` is
set, the split-brain warning is printed as well.

## megacook cache

`megacook cache stats [--json]` shows the persistent response cache's entries,
bytes and limits; `megacook cache clear` deletes all persisted entries. The
cache lives in `[cache] dir` (default `<state_dir>/response-cache`, separate
from quota data) and is only written when `[cache] persistent = true`.

## megacook doctor

`megacook doctor` diagnoses the local setup: the environment, which API keys
are present or absent (the values themselves are never printed), the configured
providers and the GPU. `--json` prints the report as redacted JSON, and the
command exits non-zero when a check fails.

```bash
megacook doctor --json
```

## megacook local discover

`megacook local discover` probes only the configured `[local_models]`
endpoints plus the standard loopback ports (Ollama `:11434`, llama.cpp
`:8080`) with short timeouts, no redirects and no proxy, and prints the
detected models plus a proposed `[local_models]` config snippet. It never
rewrites the read-only config and never downloads models. Cloud-backed
model ids (Ollama `-cloud` models) are reported as refused, never proposed.

```bash
megacook local discover
megacook local discover --json
```

The lane itself is opt-in in config: literal loopback endpoints only
(hostnames, even `localhost`, are refused), an explicit allowed-model list,
and `policy = "fallback"` (local after the cloud free lanes) or `"prefer"`
(local first). Enabled local models appear in `/v1/models` and serve JSON
and SSE chat completions keylessly. A request can ask for local-only
routing with model `local` or header `x-megacook-local-only: 1`; if no
local model is available it fails without contacting a cloud provider.
Private requests use the lane only when `local` is also listed in
`security.private_providers`.

## megacook autoscaler

`megacook autoscaler` runs the worker autoscaler loop. Each cycle reads the job
queue depth and the current worker count from the configured adapter, computes
`desired = clamp(ceil(depth / tasks_per_worker), min_workers, max_workers)`
and `safety = min(max_workers, ram_cap, quota_cap)` from available RAM and
remaining provider quota, then sets the target to `min(desired, safety)`.
`--once` runs a single cycle and exits.

```bash
megacook autoscaler --once
```

## megacook opencode pool

`megacook opencode pool` drains the opencode job queue (`opencode_queue.jsonl`)
with concurrent `opencode run` workers on the free Zen models.

```bash
megacook opencode pool --workers 4 --max-jobs 10
```

Options: `--once` drains the queue once and exits, `--workers N` sets the
concurrency for this run, `--queue PATH` uses another queue file, and
`--max-jobs N` stops after N jobs. The pool rotates across the free models,
backs the whole pool off when the free tier rate-limits, and checkpoints each
job so a killed worker resumes its `opencode run --session` conversation
instead of starting over.

## megacook opencode submit, status and requeue

`megacook opencode submit <prompt>` appends a job to the opencode queue and
takes the optional flags `--id`, `--model`, `--workdir` and `--out`.
`megacook opencode status` shows the state of the worker pool (queue depth,
dead-letter count and checkpoints). `megacook opencode requeue <job_id>` moves
a parked (dead-letter) job back onto the queue; the parked job ids and their
failure reasons are listed under `dead_letter` in the router's
`GET /v1/status` response.

```bash
megacook opencode submit "run the tests" --workdir /tmp/wt
megacook opencode status
megacook opencode requeue w-example
```

## megacook heartbeat

`megacook heartbeat` publishes the local peer heartbeat and checks the peer's
heartbeat — what the peer rig reads to decide on takeover. `--once` runs a
single cycle and exits. When `heartbeat.takeover_command` is set, `check-config`
prints a split-brain warning.

```bash
megacook heartbeat --once
```

## megacook verify

`megacook verify` restores the newest valid backup snapshot into a temporary
directory and checks it, leaving the live quota database and config untouched.
Snapshots are filtered for integrity first (directory layout, SQLite integrity
check, config and manifest), so an invalid newer snapshot is skipped rather than
restored.
`megacook backup` writes the rotated backups it checks. Restoring for real is
explicit: `megacook restore --latest --i-am-owner`.

```bash
megacook verify
```

## megacook secgate

`megacook secgate` runs the free-tier security gate over an artifact before merge
or install: gpt-oss-120b/20b on Groq or Cloudflare Workers AI, with NVIDIA
Nemotron and Qwen fallbacks. `--kind` defaults to `checkpoint` and also accepts
`merge`, `code`, `config`, `secrets`, `install` and `command`. Artifact text goes
in with `--text`; `--file PATH` (repeatable) reads artifact files. If neither is
given, artifact text is read from stdin.

```bash
megacook secgate --kind merge --file artifact.txt
```

## megacook enable-provider

`megacook enable-provider <provider>` clears a hard-disable on a provider after
the owner has checked the account. A disabled provider is skipped by the router
until it is re-enabled this way; the provider name is the only argument. The
name must be a provider key from the config (e.g. `zai`), not a model id;
anything else is refused as an unknown provider.

```bash
megacook enable-provider zai
```

## megacook alert

`megacook alert` raises or clears a deduplicated local alert for a systemd
unit. `--unit` is required, `--reason` defaults to `failed`, and `--clear`
removes the alert instead of raising it. While an alert for a unit is open,
further raises for that unit are suppressed until it is cleared.

```bash
megacook alert --unit my.service --reason "disk full"
megacook alert --unit my.service --clear
```

## megacook stats

`megacook stats` shows the current model ranking, the quota state and the last
autoscaler decision in one view. Related commands: `megacook rank --json`
(measured model rankings), `megacook usage --json` (token usage per model) and
`megacook health` (local router, autoscaler and quota health).

```bash
megacook stats
```

## megacook health

`megacook health` checks the quota state and the autoscaler's state and probes
the local router's `/health` endpoint over HTTP, then prints one JSON report
with a section per check plus an overall `ok`, exiting non-zero when a check
fails. It takes no arguments.

```bash
megacook health
```

## megacook restore

`megacook restore` restores the quota database and config from a backup
snapshot. Choose the snapshot with `--from <dir>`; with `--latest` or no
snapshot it takes the newest valid backup. It is deliberately guarded: it must
be run as root (`sudo`), with `--i-am-owner`, from an interactive terminal,
outside systemd/agent contexts, and the live quota database must be moved out
of the way first (stop services first) — the command refuses otherwise.

```bash
megacook restore --latest --i-am-owner
```

## megacook record-crash

`megacook record-crash --unit <unit>` appends a crash record for a systemd unit
to the persistent crash log: the `SERVICE_RESULT`, `EXIT_CODE` and `EXIT_STATUS`
from the service environment plus the last 30 `journalctl --user` lines for the
unit, so the detail survives after the journal rotates. `--unit` is required.

```bash
megacook record-crash --unit megacook-router.service
```

## megacook rank

`megacook rank` shows the measured model rankings. `--json` prints the ranking
as JSON instead of a table. `--task <class>` (e.g. `code`, `extraction`,
`reasoning`, `tool_calling`, `summarising`) explains the quality-aware order
for that task class, showing quality, sample counts, base score, provider
health and p50 latency per model.

```bash
megacook rank --json
megacook rank --task code
```

## megacook eval run

`megacook eval run` measures which free models are good at each task class.
It runs a fixed, public, deterministic eval set (coding, structured
extraction, reasoning, tool calling and summarisation checks graded by
deterministic oracles) through the loopback router, pinning every call to
the named model; a response served by a different model is skipped rather
than credited. `--max-calls` is required and caps the run; completed
(model, case) pairs are skipped on re-run, so a run stopped by quota
exhaustion resumes where it left off (`--force` re-runs everything).
`--set <file.jsonl>` extends the built-in set with user cases
(`{"id", "prompt", "category", "oracle"}` per line, optional `tools`);
`--set-only` runs only that file. Scores are stored per model and category
with sample counts and timestamps in the state directory; no prompt or
response text is stored. Enable `[ranking] quality_aware` to let `auto`
use the scores, and `[ranking] quality_live_outcomes` to let
`POST /v1/megacook/task` outcomes (with `model` and `task_class` fields)
update them too.

```bash
megacook eval run --models groq/openai/gpt-oss-20b --max-calls 20
megacook eval run --models a/model,b/model --set my-cases.jsonl --max-calls 50 --json
```

## megacook opencode run

`megacook opencode run <prompt>` runs one prompt as an opencode worker.
`--model opencode/<id>` picks the model (default: next Zen free model in
rotation), `--workdir` sets the working directory, `--timeout` is the number of
seconds before the worker is killed, and `--json` prints the JSON result record.

```bash
megacook opencode run "summarise this repo" --workdir ~/project --json
```

## megacook backup

`megacook backup` writes a rotated backup of the quota database and config.
`megacook backup --list` instead lists the valid snapshots newest first —
name, creation time, age, size, manifest presence and path, with the newest
marked `latest` — without writing anything, so you can inspect what a
restore would pick before running one. Only snapshots that pass the same
validity check restore and verify use (intact quota database, private regular
members, manifest verified when present) are listed, each marked valid;
corrupt, partial, tampered or stray entries are counted as skipped and never
listed as valid. Snapshot config contents are never printed. `--json` (only
with `--list`) prints the same listing as JSON, including `count`,
`skipped_count` and per-snapshot `age_seconds`/`size_bytes`. Listing exits 0
even when no valid backup exists yet. Use `megacook verify` to restore the
newest snapshot to a temporary directory and check it, and
`megacook restore` for a real restore.

```bash
megacook backup
megacook backup --list
megacook backup --list --json
```

## megacook router

`megacook router` runs the local OpenAI-compatible router. It takes no
subcommand-specific flags; the global `--config` option selects the
configuration file (default: `/etc/megacook/config.toml` when a system layout
exists, then XDG/home discovery, then the packaged config).

```bash
megacook --config ~/.config/megacook/config.toml router
```

## megacook usage

`megacook usage` shows token usage per model, plus usage by priority
(interactive/normal/background) and remaining priority reserve when configured.
`--json` prints the usage report as JSON instead of a table, including the
`priority` block (fractions, reserve remaining per bucket, usage by priority,
provider rate-limit header view).

```bash
megacook usage --json
```

## megacook opencode models

`megacook opencode models` lists the live `opencode/*` Zen free models the
adapter can use. It takes no arguments and reads the live list rather than a
hardcoded one.

```bash
megacook opencode models
```

## megacook vibe plan

`megacook vibe plan "<request>"` turns a plain request into intake, spec.md and a
task DAG. `--out` sets the run directory (default: state dir `/vibe/<run-id>`)
and `--run-id` sets the run id (default: `vibe-<UTC second>-<random hex>`, claimed
atomically under the state dir; reusing an existing run id is refused rather than
overwriting the earlier run).

```bash
megacook vibe plan "add a retry loop to the fetch worker"
```

## megacook vibe check

`megacook vibe check <dir>` verifies that spec.md acceptance checks map to tests
and that the DAG waves have no file conflicts. The argument is the vibe run
directory to check.

```bash
megacook vibe check ~/.local/state/megacook/vibe/<run-id>
```

## megacook vibe build

`megacook vibe build <plan-dir> --repo <git-repo>` executes a vibe plan. It
revalidates the plan and refuses to run when the plan is invalid, the target
repository has uncommitted changes, bubblewrap is missing, or the kill switch
is active. Each dependency wave runs in parallel (up to `--max-parallel`,
default 4), every task in its own git worktree based on the completed
previous wave, using the sandboxed free-model worker (`--worker-cmd` runs a
scripted command instead, still sandboxed; there is no unsandboxed mode).
Changes outside a task's declared files — including symlink escapes and
`.git` tampering — are rejected, and the task's declared test runs inside
the sandbox. Successful tasks are integrated into a dedicated local branch
(`--branch`, default `vibe-build/<plan>-<hash>`); a merge conflict or failed
test gets a bounded retry (`--retries`, default 1), then dependent tasks are
marked blocked while unrelated tasks continue. State is persisted privately
in `<plan-dir>/build-state.json` after every task, so re-running resumes
without repeating completed tasks and safely rebuilds an interrupted one.
Finally every acceptance check's mapped tests run on the integration branch
and `<plan-dir>/build-report.json` (mode 600) maps each check to its result;
the exit code is non-zero unless everything passes. The current branch and
working tree are never modified, and nothing is pushed or turned into a pull
request. Other options: `--model` (repeatable `opencode/<free-model>`),
`--timeout`, `--test-timeout`, `--work-root` (default
`<plan-dir>/.vibe-build`), `--kill-switch-path`, and `--json`.

```bash
megacook vibe build ./vibe-demo --repo ~/src/my-app --max-parallel 4
```

## megacook vibe status

`megacook vibe status <plan-dir>` shows the persisted build state for a plan
(per-task status and attempts, integration branch); `--json` prints it as
JSON. Before any build it reports every task as pending.

```bash
megacook vibe status ./vibe-demo
```

## megacook node

`megacook node` joins this machine to a router as a worker node and runs
dispatched jobs. Subcommands: `join` (register + heartbeat; `--work` also
claims and runs jobs through this machine's local router, `--llm-url`
overrides the endpoint), `submit` (queue a job for joined nodes), `job`
(state + result) and `leave`. The join token comes from `--token`,
`MEGACOOK_NODE_JOIN_TOKEN` or `[nodes] join_token`.

```bash
megacook node join http://127.0.0.1:8787 --work
megacook node submit http://127.0.0.1:8787 "summarise this" --id job-1
megacook node job http://127.0.0.1:8787 job-1
```

## megacook remote-queue

`megacook remote-queue` is a shared lease-based queue for workers on several
rigs, with the subcommands `serve`, `submit`, `status`, `job` and `work`. Run
`megacook remote-queue --help` for the details of each.

```bash
megacook remote-queue status
```

## megacook consult

`megacook consult` (jarvis-consult) asks 2-3 browser chatbot seats a question
with full context. Its subcommands are `seats`, `run`, `hook`, `log`,
`hitrate`, `limits` and `check`. It needs no router config — only localhost CDP
and logged-in surfaces.

```bash
megacook consult seats
```

## megacook selfbuild

`megacook selfbuild` is the self-build service: it builds megacook from a plain
request. Its subcommands are `run`, `serve`, `submit` and `status`. Run
`megacook selfbuild --help` for the details of each.

```bash
megacook selfbuild status
```

## megacook batch

`megacook batch` runs resumable record and document processing through the
loopback router (literal `127.0.0.1`/`[::1]` only; `--router-url` overrides
the config port). It needs no provider keys of its own: the router enforces
the kill switch, the £0/free-model wall, privacy and approval checks on every
call. Results are written locally only.

```bash
megacook batch run records.jsonl --prompt-file template.txt --out results.jsonl
megacook batch document ./notes --task summarise|extract|translate --out result.json
megacook batch status --out results.jsonl
megacook batch resume --out results.jsonl
megacook batch cancel --out results.jsonl
```

`run` reads JSONL records, each with a stable string/integer `id`; the prompt
template supports `{field}` placeholders (and `{{`/`}}` for literal braces)
with no attribute access, format specs or code evaluation, and a missing
field fails the batch before any model call. `document` takes a plain-text or
Markdown file or directory, splits at headings/paragraphs into
`--chunk-chars` chunks (default 6000), maps each chunk, then hierarchically
reduces groups of `--reduce-group` (default 4) to one result; extracted items
keep `source_file`/`chunk`/`chunk_id` references, and `--language` sets the
translate target (default English). Document output defaults to
`<name>.megacook-batch.json` in the current directory.

Shared options: `--concurrency N` (default 4), `--max-calls N` (default 1000,
counting retries; reaching it pauses the batch), `--max-wait-seconds S`
(default 3600; overall limit for waiting out quota `Retry-After`),
`--model` (default `auto`), `--state-dir`, and `--new-batch` (discard the
checkpoint and start over — required after inputs change, since resume
otherwise refuses changed input/template/document hashes). `run` and
`document` accept `--dry-run`, which prints record/chunk counts and estimated
calls (map + reduce) without contacting a model or writing state.

Progress is persisted after every record in `<out>.megacook-batch/`
(directory 0700, files 0600), output records are written in deterministic
input order with `id`/`status`/`model`/`result`, and a lock file prevents two
processes running the same batch. A kill switch turning on mid-run, quota
exhaustion past the wait limit, the call cap, or `cancel` all pause/cancel
without losing completed records; `resume` (identified by `--out` or
`--state-dir`) skips completed records. Exit code is 0 only when the batch
completes. Symlinks are never followed out of a document input directory,
input files are never overwritten, output must not be inside the document
input directory, and writing through an existing output symlink is refused.
Prompts and upstream error bodies never appear in error messages.

## megacook ask

`megacook ask` asks one question through the loopback router and prints the
answer — the one-shot counterpart to `megacook batch`, with no checkpoint or
output file. It needs no provider keys of its own: the prompt is an ordinary
chat-completions request to the local router, so the kill switch,
£0/free-model wall, privacy and approval checks apply on the call.

```bash
megacook ask "summarise the trade-offs of X in three bullets"
echo "what is 2+2?" | megacook ask            # no words, or '-', reads stdin
megacook ask --model auto --json "ping"       # {answer, model, finish_reason, usage}
megacook ask --timeout 30 "slow question"
python -m megacook.ask "same flags, module entry"
```

Prompt words are joined with spaces; with no prompt words, or a lone `-`,
the prompt is read from stdin (capped at the same size limit as batch
prompts). Options: `--model` (default `auto`, free models only), `--json`
(print `{answer, model, finish_reason, usage}` instead of just the answer),
`--timeout S` (finite seconds, greater than 0 and at most one week; default
the config timeout), `--router-url` (literal loopback `127.0.0.1`/`[::1]`
only; default the config port on `127.0.0.1`), and `--config` (accepted
before or after the subcommand; with `python -m megacook.ask` an explicitly
named config that cannot be read fails closed with exit 2 and no call).

Exit codes: 0 answer printed, 1 router refused/unreachable (including the
kill switch, which is also checked locally before any call when the config
names a kill-switch path), 2 usage error (no prompt, oversized prompt,
non-loopback router URL, invalid `--timeout`). The prompt and upstream
error bodies never appear in error messages; at most an identifier-shaped
error code is shown.
