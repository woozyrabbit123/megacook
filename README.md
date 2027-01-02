# megacook

> **North star.** "It can be used on anything and any rig, and it gets shit DONE, very
> fast, as fast as the resources you give it."
>
> Every change is judged against four criteria:
>
> - **Any rig** — one-command install on Linux; auto-detects CPU/RAM/GPU/VRAM
>   and available keys, sets worker counts and local-model use. Raspberry Pi to big server.
> - **Any task** — research, docs, data jobs, sign-up-free automations and builds through
>   the same pipeline: spec, DAG, parallel workers, verify, prove.
> - **As fast as the resources allow** — scales up to the hardware and the free quotas,
>   and scales down safely with brakes.
> - **Gets it DONE** — nothing counts without proof; the eval harness keeps score rising.

### Auto-detect sizing

`install.sh` probes CPU, RAM, GPU/VRAM and provider key names, then writes the
chosen worker counts into `[autoscaler]`. These four machine classes are pinned
in `tests/test_install_autodetect.py`:

| machine class | detected probe | `worker_mb` / `reserve_mb` | `max_workers` | local model |
|---|---|---|---|---|
| Raspberry Pi 3-class | 4 threads, 1 GB RAM, no GPU (aarch64) | 256 / 384 | 2 (cpu cap 2, ram cap 2) | none (no GPU) |
| Laptop | 8 threads, 16 GB RAM, no GPU | 512 / 2048 | 4 (cpu cap 4, ram cap 28) | none (no GPU) |
| Gaming box | 8 threads, 16 GB RAM, 12 GB NVIDIA VRAM | 512 / 2048 | 4 (cpu cap 4, ram cap 28) | medium ~8B q4 |
| Big server | 64 threads, 128 GB RAM, 24 GB NVIDIA VRAM | 512 / 4096 | 32 (cpu cap 32, ram cap 248; hard cap 32) | large ~32B q4 |

Under 640 MB RAM the plan holds at `max_workers = 1` and adds a below-reserve
note. Provider keys are detected by **name only** and change the plan without
changing the hardware worker counts or local-model tier: absent keys give
`providers_ready = []` / `has_ready_provider = false` and the "no default
provider has a key yet" note; a ready key such as `OPENROUTER_API_KEY` gives
`providers_ready = ["openrouter"]` / `has_ready_provider = true` and a "provider
keys ready" note and install-report line. Key values are never printed or
written to the plan.

A small, **free-only** local LLM router and quota-aware worker autoscaler for Linux.
It puts one OpenAI-compatible endpoint on `127.0.0.1:8787` in front of several free
provider tiers and decides how many local agent workers the machine can afford to run.

## Worker node join and dispatch

Register this machine with a running router (one command), then give it real
work: jobs submitted to the router are claimed under a lease by a joined node,
run on that machine against its own local (free-only) megacook router, and the
answer is reported back. No second listener or queue token is needed.

```bash
# on the router: set a join token in config
# [nodes] join_token = "..."   (keep config read-only; restart/reload as usual)

# on the worker machine (router binds 127.0.0.1 by default; use an SSH tunnel
# for remote workers: ssh -L 8787:127.0.0.1:8787 <router-host>, then use the
# forwarded loopback URL below; do not expose the router on the LAN)
export MEGACOOK_NODE_JOIN_TOKEN="..."
megacook node join http://127.0.0.1:8787 --name "$(hostname)" --once   # register + one heartbeat (test/script)
megacook node join http://127.0.0.1:8787 --name "$(hostname)"          # register + heartbeat loop
megacook node join http://127.0.0.1:8787 --work                        # join + run dispatched jobs
megacook node submit http://127.0.0.1:8787 "summarise this" --id job-1 # queue a job for joined nodes
megacook node job http://127.0.0.1:8787 job-1                         # state + result

# leave
megacook node leave http://127.0.0.1:8787 <node_id> --node-token <node_token>
```

Dispatch is lease-based (the same queue store as `megacook remote-queue`,
hosted by the router in `<state_dir>/node-jobs.json`): submitting and reading
results need the join token; claiming, heartbeating, finishing or abandoning a
lease additionally need that node's own token, and a lease can only be finished
by the node that claimed it. If a node dies mid-job the lease expires and the
job is handed out again (bounded attempts). The kill switch refuses claims, so
jobs pause instead of running; execution goes through the worker machine's
local router, so the £0 free-only wall and privacy gates still apply, and a
non-loopback `--llm-url` needs `--allow-remote-llm`.

`GET /v1/nodes` and `GET /v1/status` show connected/stale nodes (`stale_after_seconds`, default 90). Missing/invalid join token is refused. The join token comes from `--token`, else `MEGACOOK_NODE_JOIN_TOKEN`, else `[nodes] join_token` in the local config. Re-joining after a restart registers a new `node_id`; the old entry stays listed (stale) until removed with `node leave`.

## Quickstart

Requires Python 3.11+ and `git`. There are no runtime dependencies. On Debian/Ubuntu
install `python3-venv` first if `python3 -m venv` reports that `ensurepip` is missing
(or use `uv venv .venv`).

```bash
git clone https://github.com/woozyrabbit123/megacook.git
cd megacook
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
megacook --version
```

`pip install -e .` puts `megacook` and `zc` on your PATH (it fetches only the
setuptools build backend; the offline install is `install.sh` in [INSTALL.md](INSTALL.md)).
This command needs no key, no model and no network:

```bash
megacook selfbuild status
```

Validate the bundled configuration locally. megacook refuses a config file or directory
that is writable, so install it read-only; `MEGACOOK_DEV_CONFIG=1` is the development
override that skips the root-ownership check for a checkout (a real install keeps
`/etc/megacook/config.toml` root-owned):

```bash
install -d -m 700 ~/.config/megacook
install -d ~/.config/megacook/dev
install -m 444 megacook/config.toml ~/.config/megacook/dev/config.toml
chmod 555 ~/.config/megacook/dev
MEGACOOK_DEV_CONFIG=1 megacook --config ~/.config/megacook/dev/config.toml check-config
MEGACOOK_DEV_CONFIG=1 megacook --config ~/.config/megacook/dev/config.toml usage
```

`check-config` prints `configuration OK`; `usage` prints the (empty) token-usage ledger.
No provider is called. To check the rest of the install, run `doctor` against the same
config:

```bash
MEGACOOK_DEV_CONFIG=1 megacook --config ~/.config/megacook/dev/config.toml doctor
```

On a clean machine with no provider key yet, `providers.routable` is the one `[fail]`
("every enabled provider is missing a key or has no usable free model") and the command
exits 1; that is the expected keyless state, not a broken install.

For a zero-key overview, see **Run megacook for £0** below.

A `vibe` run is the shortest real job, and it needs a model. Put at least one
**free-tier** key (no paid account; paid providers are refused) in
`~/.config/megacook/env`, mode 600 — `OPENROUTER_API_KEY` for example — then start the
router in one terminal and ask for a plan in another:

```bash
MEGACOOK_DEV_CONFIG=1 megacook --config ~/.config/megacook/dev/config.toml router

MEGACOOK_DEV_CONFIG=1 megacook --config ~/.config/megacook/dev/config.toml vibe plan "a habit tracker that stores daily ticks in the browser" --out ./vibe-demo
megacook vibe check ./vibe-demo
```

`vibe plan` writes `spec.md`, `dag.json` and run state into `./vibe-demo`, printing a JSON
summary of acceptance checks, tests and task waves; `vibe check` confirms every acceptance
check maps to a test and no two tasks in a wave write the same file
(`OK: ./vibe-demo: ...`). `megacook vibe build ./vibe-demo --repo <git-repo>` then executes
the plan: dependency waves run in parallel in per-task sandboxed git worktrees, out-of-scope
edits are rejected, declared tests run in the sandbox, and successful tasks land on a
dedicated local `vibe-build/...` branch with resume state and a private acceptance report
in the plan directory — your current branch and working tree are never touched, and nothing
is pushed. `megacook vibe status ./vibe-demo` shows the persisted per-task state. With no key at all there is nothing for the router to route:
`vibe plan` fails with `router HTTP 400 for intake` (`no free model answered`). For a
credential-free smoke test, declare a local OpenAI-compatible stub under
`[extra_providers]` (plain `http://127.0.0.1` is allowed for loopback; see
[Adding another free provider](#adding-another-free-provider)) with `free = true`; the
test suite uses the same loopback path. Systemd install, keys and Hermes wiring:
[INSTALL.md](INSTALL.md).

- **Free only by design.** Every configured model must be declared `free = true`, and
  OpenRouter model IDs must end in `:free`. The one exception is OpenRouter's own auto
  free router, `openrouter/free` (exact id only): it picks a free model per call, and
  because some free models train on prompts it must be declared `training = true` with
  `no_personal_context = true` on the provider, so the router's non-personal label gate
  and hard filter apply. Providers outside the built-in free
  allowlist (e.g. Nous, whose `:free` ids still bill a paid balance) are refused
  outright — enabling one is a config error and the router never lists or routes it.
- **Quota aware.** Per-provider requests-per-minute and daily limits, persistent token
  buckets, reset timezones and a local SQLite ledger. Failed upstream attempts count.
- **Rate-limit aware.** A 429 puts only that model on a jittered exponential cooldown
  (honouring `Retry-After`) and the request rotates to the next free model on the same
  provider; counts and last-hit times appear in `/stats` under `rate_limits`.
- **Retry or fail over per call.** When a model call gets HTTP 429 or 503 the router
  waits out a short cooldown (at most `retry.max_wait_seconds`) and walks the free chain
  again, and an explicitly requested model fails over to the next free model in the
  normal order instead of failing the call. Other error answers (400, 404, no key, out
  of local budget) are reported as before, and failover targets pass the same policy
  gates as an `auto` request. `[retry]` (below) tunes or switches it off.
- **Key-gated free providers.** Groq, Gemini, Cloudflare, NVIDIA and OpenRouter are only listed
  and routed when their key is present; a provider with no key is skipped (never called,
  absent from `/v1/models` and `auto`). Missing environment values are read from
  `~/.config/megacook/env` (`MEGACOOK_ENV_FILE` overrides); values already set in the
  environment win.
- **Measured routing.** `auto` picks the best-ranked model from observed success rate and
  latency, and fails over before a stream starts. You can also pin one explicit model.
- **Quality-aware routing (opt-in).** `megacook eval run --models <provider/model> --max-calls <n>`
  runs a fixed, public, deterministic eval set (coding, structured extraction, reasoning,
  tool calling, summarisation; extend it with `--set <file.jsonl>`) through the loopback
  router, pinned to each model, and grades answers with deterministic oracles — no model
  judges another. Runs are capped by the required `--max-calls`, resumable after quota
  exhaustion, and a response served by a different model than pinned is skipped, never
  credited. With `[ranking] quality_aware = true`, `auto` combines the per-task-class
  quality scores with health and latency; scores decay, models with too few samples keep
  their existing order, and repeated invalid tool calls demote a model for tool calling
  only. Quality only reorders models that already passed every policy gate, and
  explicit-model requests are unchanged. `megacook rank --task <class>` explains the order.
- **Response cache.** Identical requests from the same identified agent reuse a completed
  answer, streaming and non-streaming alike (converted between SSE and JSON, tool calls and
  usage included); concurrent identical requests coalesce behind one upstream call. Only
  complete successful answers are cached, per agent/trust, with the usual opt-outs
  (`"cache": false`, `Cache-Control: no-store`, `X-Megacook-Cache: bypass`); anonymous
  requests are never cached and the kill switch refuses cached replies too. A replay only
  happens while the answering model is still eligible under the current config/privacy
  rules. `[cache] persistent = true` additionally stores entries on disk (separate from
  quota data, 0700 directory/0600 files, TTL and byte/entry limits; corrupt entries are
  discarded as misses) — manage it with `megacook cache stats` / `megacook cache clear`.
  `[cache] recover_streams = true` continues a text stream that ends prematurely once on
  another eligible free model, emitting only the new suffix and a single `[DONE]`.
- **Context-aware routing.** Declare a model's window with `context_tokens` in its
  `[[providers.<name>.models]]` table and `auto` skips models that cannot hold the
  conservatively estimated request (messages, tools, tool calls/results, non-ASCII text)
  plus the reserved output, before reserving quota. An upstream context-length rejection
  fails `auto` over to the next eligible model and is remembered for that model for
  `routing.context_learned_ttl_seconds` (default 3600). With the opt-in
  `routing.compact_context = true`, the oldest conversation turns are dropped (system/
  developer messages, the latest user turn and tool-call/result pairs are preserved, and
  a counts-only `X-Megacook-Compaction` header reports the removal) when no eligible model
  can hold the request; if the protected content itself cannot fit, the router returns
  413 `context_length_exceeded` without an upstream call. Privacy classification runs on
  the original request before any compaction. Models without `context_tokens` behave
  exactly as before.
- **Adaptive by provider.** A per-provider ledger tracks requests, successes, 429s, tokens
  and latency for the whole provider. `auto` moves a provider behind healthy free ones
  after two consecutive 429s (or a sustained recent 429 share, or recent mean latency over
  `slow_seconds`), and rots through to it again when no healthy provider can serve.
  Demotion is an ordering hint, never a ban; the free allowlist is unchanged.
- **Autoscaler.** Sizes a worker pool from queue depth, available RAM, swap pressure and
  remaining free quota. Starts in **dry run** and changes nothing until you configure an
  adapter (command, HTTP or Python plugin). After a service restart it starts at
  `min_workers` and ramps up, so a restart storm cannot immediately restore a large pool.
- **Two-machine reliability.** Optional mutual heartbeats (shared directory or LAN HTTP,
  HMAC from the env file), local health checks, systemd watchdogs, crash logs, deduplicated
  failure alerts, and rotated SQLite/config backups. A node never kills or restarts its peer.
  Keep `takeover_command` off: a partition can make both nodes take over. Only one node
  should hold any given provider key.
- **OpenCode CLI workers.** Zen free models (`opencode/*` — DeepSeek V4.1 Flash Free,
  Big Pickle, Flint, Iceman, Hy4.1, Nemotron, MiMo, Muse Ember) are free only through
  the OpenCode CLI, not the raw API. `megacook opencode` runs them as `opencode run`
  worker processes from a JSONL job queue, rotates across the live free list, backs the
  shared per-IP bucket off on a 429, records every attempt's tokens in the same usage
  ledger as router calls, and can be driven by the autoscaler as a plugin adapter.
- **No runtime dependencies.** Python 3.11+ standard library only; installation downloads
  no packages.

## Ask one question (`megacook ask`)

The simplest way to ask megacook one question, without curling the router or
setting up a batch. The prompt goes to the local router as an ordinary
chat-completions request, so the kill switch, £0/free-model wall, privacy
and approval checks all apply exactly as they do for any other client:

```bash
megacook ask "summarise the trade-offs of X in three bullets"
echo "what is 2+2?" | megacook ask            # prompt from stdin
megacook ask --model auto --json "ping"       # {answer, model, ...} as JSON
megacook ask --timeout 30 "slow question"     # seconds to wait for the router
```

`--model` defaults to `auto` (free models only), `--timeout` to the config
timeout, and `--router-url` to the config port on `127.0.0.1` (literal
loopback only — a non-loopback URL is a usage error). Exit codes: 0 answer
printed, 1 router refused/unreachable (including the kill switch), 2 usage
error. The prompt and upstream error bodies never appear in error messages.
`python -m megacook.ask` accepts the same flags. For many records or a long
document, use `megacook batch` below instead.

## Batch and document processing (`megacook batch`)

Process many records or a long document through the local router, with
progress checkpointed after every record so a crash or free-quota exhaustion
resumes instead of restarting:

```bash
# one call per JSONL record (each record needs a stable id);
# the template uses {field} placeholders only -- no code evaluation
megacook batch run records.jsonl --prompt-file template.txt --out results.jsonl
megacook batch run records.jsonl --prompt-file template.txt --out results.jsonl --dry-run
megacook batch status --out results.jsonl
megacook batch resume --out results.jsonl   # skips completed records
megacook batch cancel --out results.jsonl   # stop after in-flight calls

# chunk a text/Markdown file or directory, map each chunk, reduce hierarchically
megacook batch document ./notes --task summarise --out summary.json
megacook batch document report.md --task extract --out items.json
megacook batch document report.md --task translate --language French --out fr.json
```

Output is one JSON record per input (`id`, `status`, `model`, `result`) in
input order. Calls run with bounded concurrency (`--concurrency`, default 4)
through the loopback router only, so the kill switch, £0 wall, privacy and
approval checks still apply; if the kill switch turns on mid-run the batch
pauses without losing completed records. Quota responses are waited out up
to `--max-wait-seconds` (default 3600), and `--max-calls` (default 1000) caps
total calls including retries. `--dry-run` reports record/chunk counts and
estimated calls without contacting a model.

Checkpoints live beside the output in `<out>.megacook-batch/` (mode 0700,
files 0600; override with `--state-dir`) and a lock stops two processes
running the same batch. Resume refuses an input, template or document that
changed since the batch started; pass `--new-batch` to deliberately start
over. Symlinks are not followed out of a document directory, inputs are never
overwritten, and an existing output symlink is refused. Extracted items keep
their source file and chunk references. See
[docs/cli-reference.md](docs/cli-reference.md) for all options.

## Run megacook for £0

No card, no paid key, no top-up. The shipped configuration enables only the built-in
free providers (openrouter, groq, cloudflare, gemini) and refuses every paid provider
such as nous. Every model must be declared `free = true`, and OpenRouter model IDs must
end in `:free` — except OpenRouter's own auto free router, `openrouter/free` (exact id
only; it must also be declared `training = true` with `no_personal_context = true`).

**With zero keys** (no provider key in the environment and no `~/.config/megacook/env`)
the configuration still validates and the router starts, but a request has nothing to
route to: it fails at once with `RequestError` code `task_class_refused` (HTTP 403) and
makes zero upstream calls. Nothing is sent anywhere and no paid provider is ever tried.

`megacook doctor` reports the verdict for this machine:

- `£0 mode: READY` - proven, not assumed: a routable free provider key is configured,
  every configured model on an enabled provider is on the free allowlist, no paid or
  unaccounted API key names are present in the worker environment (names only, values
  are never printed), every inference route goes through the gateway's pinned verified
  endpoints, and the paid-spend field is populated (0 in £0 mode).
- `£0 mode: WARN` - the proof passes but no free key is configured yet (a detected GPU
  can size a local model tier; enable `[local_models]` to wire it into the router);
  megacook starts, but requests are refused until a free key is configured.
- `£0 mode: NOT READY` - a proof check failed, with the reason: a paid or
  non-allowlisted provider/model is enabled, a paid API key name is present in the
  worker environment, or an inference route bypasses the gateway (refused by design).

It also checks that the default template loads with zero provider keys required and no
paid provider enabled. The status/stats paid-spend field (`paid.spent_today_usd`,
`paid.spent_lifetime_usd`) is always populated, as an explicit 0 when no paid spend
is tracked.

Free providers and their key variable names (names only, never values):

| provider   | variable(s)                                     |
|------------|-------------------------------------------------|
| openrouter | `OPENROUTER_API_KEY`                            |
| groq       | `GROQ_API_KEY`                                  |
| cloudflare | `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` |
| gemini     | `GEMINI_API_KEY`                                |

Put a key in `~/.config/megacook/env` (mode 600) or in the environment. A local
OpenAI-compatible model is optional: it is a lane of its own, and the only lane that
private work may use.

**Adding more.** `megacook doctor` lists what each addition unlocks. A GPU is detected
automatically and sized to a local model tier (enable the opt-in `[local_models]`
lane — literal-loopback llama.cpp/Ollama, `megacook local discover` prints a proposed
config snippet — to route to it, as fallback or preferred, with local-only requests
via model `local` or the `x-megacook-local-only` header); more free keys add lanes
(free first). Paid providers are hard-denied on
the free allowlist — a paid or trial key cannot be used as a booster. Another machine
as a worker node adds counted capacity and runs dispatched jobs (`node submit` / `node join --work`).
Removing any of it falls back to the same £0 mode.

## Install

One command on Linux — bash and Python 3.11+, nothing downloaded:

```bash
tar -xzf megacook-0.2.0.tar.gz      # from the releases page; check the published SHA-256
cd megacook-0.2.0
bash install.sh
```

`install.sh` reads CPU, RAM (container cgroup limits included), GPU/VRAM (`nvidia-smi`)
and which provider keys are already set, prints the plan,
and writes it into `[autoscaler]`: one worker per two logical CPUs, RAM after a reserve,
hard cap 32 (`max_workers`, `worker_mb`, `reserve_mb`), plus a local-model tier
(none / ~3B / ~8B / ~32B) reported from VRAM. It writes `~/.config/megacook/config.toml`
(mode 0444, no sudo) and an empty `~/.config/megacook/env` (mode 0600) for your free-tier
keys, installs the runtime under `~/.local/share/megacook`, and then:

- **Linux with a systemd user session**: installs, enables and starts the user units
  `megacook-router`, `megacook-autoscaler`, `megacook-selfbuild` and the backup timer
  (`megacook-heartbeat` is installed but left disabled).
- **No service manager** (containers): installs everything and prints the two commands
  that start the router and autoscaler by hand.

`bash install.sh --dry-run` prints detection and plan and writes nothing; `--no-start`
writes units but starts nothing; `--force-config` rewrites an existing config. Add your
keys to `~/.config/megacook/env`, restart the services, then
`~/.local/bin/megacook --config ~/.config/megacook/config.toml check-config` with
`MEGACOOK_DEV_CONFIG=1` set (the user layout's services set it too). See
[INSTALL.md](INSTALL.md) for the root-owned `/etc/megacook/config.toml` layout
(`bash install.sh --system`), the detection table, and manual-start notes.

See [PROVIDERS.md](PROVIDERS.md) for the configured providers, endpoints and limits.
Cohere, Z.ai and OpenCode Go ship disabled. SambaNova is excluded because it requires payment.

## Diagnose with `megacook doctor`

One read-only command checks the environment, credentials, providers and GPU. It never
calls a provider, never writes state, and never prints a credential value — keys are
reported `present`/`absent` with their source (`environment` or `env-file`), and the
rendered text/JSON gets a final redaction sweep of every known credential value.
It also reports whether the autoscaler and selfbuild systemd user units are installed,
enabled and active.

The default `install.sh` user layout keeps its config at `~/.config/megacook/config.toml`.
The installed launcher defaults `MEGACOOK_CONFIG` to that file and enables
`MEGACOOK_DEV_CONFIG=1` only for a bare invocation with no explicit `--config`
or exported `MEGACOOK_CONFIG`, so plain `megacook doctor` works straight after
install while an explicit config still goes through root-owned config checks.
For other invocations, config discovery follows explicit `--config`,
`MEGACOOK_CONFIG`, `/etc/megacook/config.toml` (the `--system` layout, probed
first so a user config can never silently shadow it), then
`$XDG_CONFIG_HOME/megacook/config.toml` (relative `XDG_CONFIG_HOME`
is ignored per the XDG spec), `~/.config/megacook/config.toml`, then the packaged default.
Discovery fails closed: if `/etc/megacook/` exists but its `config.toml` is
missing, or a candidate is dangling, non-regular or blocked by a
non-directory component, discovery raises instead of downgrading to a
lower-precedence config; only explicit `--config` / `MEGACOOK_CONFIG` bypass
the system layout. `megacook doctor` reports such a discovery failure as an
`env.config` fail with built-in-defaults diagnosis (`source: built-in
defaults`) rather than crashing or silently pretending a config was read.

    megacook doctor                                      # user layout, no flags needed
    MEGACOOK_DEV_CONFIG=1 megacook --config ~/.config/megacook/config.toml doctor
    megacook --config /etc/megacook/config.toml doctor
    megacook --config /etc/megacook/config.toml doctor --json

    megacook doctor
    [ok  ] env.python             3.12.3 (needs >= 3.11)
    [ok  ] env.platform           Linux 6.8.0 (x86_64)
    [ok  ] env.config             /etc/megacook/config.toml valid (8 provider(s))
    [info] env.dev_config         not set (production config permission checks apply)
    [ok  ] env.key_file           ~/.config/megacook/env mode 0600, 4 variable(s)
    [ok  ] providers.configured   8 configured, 4 enabled, 3 routable
    [ok  ] providers.routable     3 provider(s) routable
    [ok  ] providers.paid_deny    paid deny active: nous refused
    [info] gpu.nvidia             no NVIDIA GPU detected (optional; the router is cloud-only)

Exit code is 0 when no check failed (warnings allowed) and 1 when any check failed. In a
clean install with no provider key, `providers.routable` is `[fail]` and the exit code is
1 until a free-tier key is added — the other checks still report `ok`. It
reports a broken config instead of raising on it, so a live-config failure is diagnosed
rather than hidden: an invalid file falls back to the parsed raw stanzas (or the built-in
defaults) to still show keys and providers. The GPU check is optional — the router is
cloud-only; `nvidia-smi` is queried when present and otherwise the driver is probed at
`/proc/driver/nvidia/version`.

## Backups

`megacook backup` writes a rotated snapshot of the quota database and config.
Before restoring, inspect what exists with the read-only
`megacook backup --list` (or `--list --json`): valid snapshots newest first,
with age, size and manifest presence, the newest marked `latest`. Corrupt or
partial snapshots are counted as skipped, never listed as valid, and snapshot
config contents are never printed. `megacook verify` then checks the newest
snapshot by restoring it to a temporary directory; a real restore stays
explicit and owner-guarded (`megacook restore --latest --i-am-owner`).

## OpenCode CLI workers (Zen free models)

The Zen free models are free only through the OpenCode CLI; the raw Zen API answers
`403 FreeTierError` for them. megacook therefore runs them as `opencode run` worker
processes instead of routing them through `/v1/chat/completions`:

    megacook opencode models                     # live opencode/* list, resolved order
    megacook opencode run 'Reply with OK' --json # one worker run, usage recorded
    megacook opencode submit 'do the task'       # queue a job (JSONL file)
    megacook opencode pool --once --workers 8    # drain the queue with 8 workers
    megacook opencode status                     # queue depth, tokens, backoff, workers

Only `opencode/<id>` ids are accepted (`[opencode_workers] models = []` selects the
live `opencode models` free list, the named families first); metered `opencode-go/*`
ids are refused. The free tier is one per-IP limit shared by every worker on the rig,
so the first 429 cools the whole pool (exponential backoff, honouring `Retry-After`)
and leaves the rest of the queue for after the cooldown. Worker stdout/stderr are
streamed while the process runs: a terminal quota refusal (a rate-limit error
event, or the CLI's `Free usage limit reached` log line on stderr) kills the hung
`opencode run` child quickly and returns `rate_limited`, instead of occupying a
pool slot until `job_timeout_seconds`. A worker that logs a transient
`429 rate limit; retrying` line (or any non-terminal rate-limit backoff) on the
way but still exits 0 with a valid answer stays a success and does not cool the
provider. Each attempt is a usage row
under `opencode/<id>` with `role = opencode-worker`, so `megacook usage` and `/stats`
count those tokens next to router calls.

Each worker process runs inside the same bubblewrap sandbox as the selfbuild build
workers (`megacook.selfbuild.sandbox`): `$HOME` is a tmpfs (so `~/.hermes/.env`,
`~/.ssh` and `~/.config/megacook/env` are unreachable), `/run` is masked, the child
environment is cleared (only an explicit caller `env` mapping is forwarded via
`--setenv`), and only the job workdir is writable; a workdir of `/`, the home
directory itself or any ancestor of home is refused after resolving symlinks. The
opencode binary and its `auth.json` are rebound read-only because the model call needs
them. If `bwrap` is
missing the job fails closed instead of running with the host home dir readable
(`run_worker(..., sandbox=False)` is the explicit, test-only override).

A failed job is never dropped: it is re-queued up to `max_retries = 3` times
(each retry waits `retry_backoff_seconds`, doubling up to `backoff_max_seconds`)
and the failure after the last retry — or a permanent failure such as an
unparseable queue line — is **parked** in the dead-letter file
(`dead_letter_file`, default `<state_dir>/opencode_dead_letter.jsonl`) with its
job id, retry count, failure reason and attempt summary. `GET /v1/status`
exposes the parked list under `dead_letter` (`file`, `count`, and the 20 newest
`items` — job id, retries, reason, failed_at, models; never the prompt or the
job payload). An unreadable or corrupt dead-letter file is surfaced (the status
block carries `count: null` and an `error`) rather than looking empty. Move one
parked job back onto the queue with its retry state reset via
`megacook opencode requeue <job-id>` (`WorkerPool.requeue_dead_letter`). The
queue, dead-letter and jobs JSONL files are written `0600` because they carry
prompt and error text.

### Crash checkpoints and mid-task resume

Long jobs survive a crash, a kill or a service restart instead of restarting from
scratch. Every job keeps a checkpoint under `<state_dir>/opencode-checkpoints/`
(`opencode_workers.checkpoint_dir` overrides): `<key>.json` is rewritten atomically
as the worker streams JSON events (opencode `sessionID`, steps, tokens, child pid,
owner pid plus its `/proc` start time), `<key>.events.jsonl` journals every stdout
line (bounded by rotation at `events_max_bytes`, default 8 MiB), and
`<key>.job.json` holds the job spec and prompt with env/secret keys filtered out.
The claim checkpoint is written *before* the queue line is removed, so a crash
between claim and start loses nothing. The checkpoint directory is `0700` and all
checkpoint/job/journal files are `0600` (worker output and prompts are owner-only).

At start (and on each `run_forever` tick) the pool scans for `claimed`/`running`
checkpoints whose owner process is gone, puts those jobs back at the head of the
queue flagged `_resume`, and runs them with `opencode run --session <session-id>`
plus a short continuation prompt: the same opencode conversation continues from
where it stopped rather than starting the task over. If the worker child is killed
while the pool stays alive, the killed attempt has already captured the session and
step count, so the retry also continues with `--session`. A job whose answer was
already recorded is replayed from the checkpoint without running again. A resume
is only allowed when the checkpoint version matches and an opencode session id was
recorded: a checkpoint that crashed before any session id existed is failed loudly
rather than silently re-running the prompt (which could double-apply side effects).
A corrupt or unknown-version checkpoint is moved to `opencode-checkpoints/quarantine/`
and the job fails loudly instead of being treated as fresh.
`megacook opencode status` reports `checkpoints` counts and the
`recoverable` job ids; `pool.run_once()` includes `recovered` in its summary.

To let the autoscaler size the opencode pool, use the plugin adapter:

```toml
[autoscaler.adapter]
type = "plugin"
plugin = "megacook.opencode_workers:OpenCodeWorkerAdapter"
```

The pool reads the desired concurrency the adapter writes into the state directory
(`MEGACOOK_STATE_DIR` or `autoscaler.state_dir`, else `~/.local/state/megacook`).
An autoscaler has one adapter; a plugin adapter replaces the command/HTTP adapter.

The default `max_concurrency = 8` was measured on the rig (8 concurrent short jobs on
8 different free models, 8/8 OK, no 429); lower it if other clients share the IP.

## Shared queue across rigs (`megacook remote-queue`)

A second machine can drain the same jobs as the rig. `megacook remote-queue`
is a tiny stdlib HTTP queue with claims, time-boxed leases, heartbeats and
global / per-node / per-worker caps. A worker on Sentinel's laptop or the
Oracle standby box claims a job, heartbeats while the model runs, and
finishes with the answer and token usage. Workers are plumbing, never a new
agent.

The HTTP listener is off by default: `serve` needs `--enable-listener` and the
operator's explicit approval before it may be exposed.

    megacook remote-queue serve --enable-listener --state queue.json --port 8789 --token-file tok
    megacook remote-queue submit --url http://HUB:8789 --token-file tok 'the job'
    megacook remote-queue status --url http://HUB:8789 --token-file tok
    megacook remote-queue work --url http://HUB:8789 --token-file tok \
        --node laptop --worker-id laptop-1 --llm-url http://127.0.0.1:8787/v1 --once

See [docs/multi-rig-queue.md](docs/multi-rig-queue.md) for the API, lease and
cap rules, and how an existing authenticated listener (the standby gateway)
can host the queue without opening another port once the operator approves it.

## Adding another free provider

The eight built-in providers are validated against fixed endpoints. To add another
OpenAI-compatible free tier without changing code, declare its base URL in the optional
`[extra_providers]` table and configure it under `[providers.<name>]`:

```toml
[extra_providers]
together = "https://api.together.xyz/v1"

[providers.together]
enabled = true
base_url = "https://api.together.xyz/v1"
api_key_env = "TOGETHER_API_KEY"

[[providers.together.models]]
id = "Qwen/Qwen2.5-7B-Instruct-Turbo"
free = true
rpm = 5
daily = 20
```

The extra provider's `base_url` must match the declared URL exactly (trailing slash
ignored), and the URL must be `https` with no credentials, query or fragment (plain
`http://` is allowed only for loopback, for a local stub). Extra
providers cannot reuse a built-in name. The hard paid deny applies here too: a paid
provider (Nous today) is refused whether it is declared as a built-in or under
`[extra_providers]`. Every model still needs `free = true`; the `:free` model-id suffix
rule remains specific to OpenRouter. Only declare endpoints you trust with the
key in `api_key_env` — megacook sends that key with every request to the URL you name.

## Retry or fail over on 429/503 (per call)

A model call that hits HTTP 429 (rate limit) or 503 (overloaded / temporarily
unavailable) no longer fails on the first answer. `[retry]` (optional; the defaults are
in the shipped template):

```toml
[retry]
enabled = true
max_retries = 2          # extra passes over the candidate chain after a 429/503-only pass
max_wait_seconds = 8.0   # never wait longer than this inside one request (max 60)
queue_when_exhausted = false  # £0 mode: wait for a free lane instead of failing
queue_max_wait_seconds = 0    # longest queue wait when enabled (0 = off, max 300)
```

- **Explicitly requested model.** It is tried first. On 429/503 the router fails over to
  the next free model in the order `auto` would use (task class, ranking, adaptive
  health), never to cohere (its trial terms forbid rotating through the provider), and it
  skips a model that is already cooling from an earlier 429/503 in favour of the next
  free one. Any other answer from the requested model — 400, 404 / model-not-found, a
  hard-disabled provider, no key, or a locally exhausted quota or budget — is reported
  as before; the call does not quietly drift to a different model. Failover targets pass
  the same policy gates as an `auto` request (privacy, `no_personal_context`, training,
  task class, private allowlist), so a refused private request is never rescued by a
  fallback.
- **Backoff.** A pass in which every upstream failure was a 429/503 — or in which every
  candidate was skipped because it was cooling — waits out the shortest cooldown in the
  chain (the jittered `backoff_base_seconds` ladder from `[server]`, or the upstream
  `Retry-After`, whichever is longer) and walks the chain again, up to `max_retries`
  times. A cooldown longer than `max_wait_seconds` is not waited: the call fails with
  the same `no_free_model_available` 503 as before instead of holding the request open.
  Cohere is never a failover target; a pinned cohere model may still be retried once its
  cooldown expires (Retry-After honoured), because that does not rotate the provider.
- **Per-task budget.** Retried attempts count against `limits.max_attempts_per_task`:
  the retry loop never starts a pass it has no budget for and stops cleanly when the
  budget is spent, so the call fails with the same 503 as with retry off rather than a
  mid-pass `task_attempt_limit`. A call that starts with the budget already exhausted
  still gets the `task_attempt_limit` breaker.
- `enabled = false` restores the previous behaviour exactly (no wait, no failover for an
  explicitly requested model).

### Queueing when every free lane is cooling (£0 mode)

With `queue_when_exhausted = true` and `queue_max_wait_seconds` above 0, a call that can
only be served after a cooldown ends waits instead of failing: the router sleeps in 0.1 s
slices up to the bound, rechecks the soonest cooldown, and serves the call on the lane
that frees up. The response carries `X-Megacook-Queued-Seconds`. If the soonest cooldown
is longer than the bound the call is refused at once with 503, code
`free_lanes_exhausted_queued`, a `Retry-After` header (seconds until the earliest free
lane) and the same number as `retry_after` in the JSON body — never an indefinite hang.
A per-request `x-megacook-queue: <seconds>` header asks for a queue wait for that call
only, clamped by `queue_max_wait_seconds` (it needs `queue_max_wait_seconds > 0`).
Privacy and policy refusals are never queued: a private request with no local model is
still refused immediately. If the task's own attempt budget is already spent there is no
point waiting: the call is refused at once with the same 503 queue error and
`Retry-After`. Queued waiters are admitted by priority (below), and a client that
disconnects while queued is removed without reserving quota.

### Priority admission: reserve free quota for interactive requests

Callers may send `X-Megacook-Priority: interactive|normal|background` (default
`normal`; `roles.<role>.priority` sets a per-role default when the header is absent).
Unknown, empty or conflicting values are a 400, never silently ignored. The response
echoes the resolved priority as `X-Megacook-Priority`. Priority is a scheduling hint
among trusted local callers only — it is self-asserted, like the role header, so any
local caller can claim `interactive` — and it never bypasses quota, privacy, the
free-model allowlist or approval checks. The kill switch is still checked first, and
cached replays keep every existing gate.

```toml
[priority]
interactive_reserve_fraction = 0.0   # e.g. 0.20 reserves 20% for interactive
normal_reserve_fraction = 0.0        # additional share background cannot use
queue_ageing_seconds = 30            # queued waiters gain a priority level this often
low_quota_fraction = 0.10            # header remaining share = nearly exhausted
```

The reserve fractions are **opt-in (default 0)**: with no `[priority]` section,
admission is exactly as before. When set, that fraction of each *daily* bucket
(provider, model, neurons, monthly; not per-minute) is protected: `background` may
not use the interactive+normal reserve, `normal` may not use the interactive reserve,
and `interactive` may use everything. The reserve check and the quota debit happen
in the same SQLite transaction, so concurrent background calls cannot consume the
reserve. A background/normal call that would dip into the reserve tries the next
eligible free lane; an explicitly pinned model does not drift. If only the reserve
remains everywhere, the call gets 503 with code `priority_reserve`, a `Retry-After`
header and the same number as `retry_after` in the JSON body (seconds to the earliest
reset) — or, when queueing is enabled and the reset is within the queue bound, it
waits in the queue. Rounding: the reserve is `floor(daily × fraction)`, at least 1
for a positive interactive fraction on a quota of 2+, and capped at `daily - 1` so
rounding alone never locks background out.

When queueing is enabled, waiters are admitted by priority with ageing (one level
per `queue_ageing_seconds`, FIFO within a level, so background eventually proceeds).
A waiter whose lane is not ready does not block later waiters whose lanes are free.
The gate is in-process only; quota correctness across processes still comes from
SQLite. No quota is reserved while waiting.

Provider rate-limit headers (Groq `x-ratelimit-*-requests/tokens`, OpenRouter
`x-ratelimit-*`, Gemini/generic `x-ratelimit-*` and `ratelimit-*`) are parsed with
strict bounds — malformed, negative or non-finite values are ignored — and persisted
as one bounded row per model (per provider for OpenRouter, whose limits are shared
by all its free models). **This feedback is on by default**
(`low_quota_fraction = 0.10`; set it to 0 to disable): a model whose fresh headers
say it is nearly exhausted moves later in `auto` ordering, before a 429. It is
demote-only — headers never admit or refuse a request, an explicitly pinned model
keeps its order, and local quota/cooldowns remain the authority.

`megacook usage --json`, the usage text tables, `/stats` and `/v1/status` show a
`priority` block: the configured fractions, remaining reserve per bucket, usage by
priority (attempts/successes/tokens; pre-upgrade usage reports as `unknown`), and
the persisted header view. No dashboard. Migration is additive (a `usage.priority`
column, a bounded `priority_usage` counter table and the header table); existing
counters are untouched.

**Load spread.** `auto` requests rotate the start of the leading equal-priority group of
free candidates (round-robin, in-process counter), so one free provider's per-minute
limit is not hit first by every call. Task-class preference, adaptive health ordering,
the failover tail and explicitly requested models are not rotated. This has no config
key and is **on by default**: unlike queueing, which is opt-in, it takes effect as soon
as this version is installed.

## Reliable structured output and tool calls

Free models often wrap JSON in Markdown fences, omit required fields, or return tool
calls with broken arguments. Models can declare capabilities in config
(`capabilities = ["tools", "json_object"]`, or a table such as
`capabilities = { tools = true, json_schema = false }`); for `model = "auto"`, a
request needing `tools`, `json_object` or `json_schema` skips models explicitly
marked as lacking it, while undeclared models keep current behaviour.

Validation itself is opt-in: `[structured] strict = true` in config, overridden per
request by the `x-megacook-strict-output: true|false` header. When strict, the router
validates `json_object` answers and a documented subset of `json_schema` (`type`,
`properties`, `required`, `additionalProperties`, `items`, `enum`, `anyOf`,
`minimum`/`maximum`, `minLength`/`maxLength`; other keywords are ignored), plus
tool-call names against the declared tools, that arguments are a JSON object, and
arguments against each function's parameter schema. A single surrounding Markdown
fence is stripped deterministically with no extra upstream call. Otherwise the router
makes at most one repair attempt on the same model (the validation errors are sent
back), then tries another eligible free model — never cohere, which is never a
failover target — within `limits.max_attempts_per_task`, every attempt reserving
quota. If the answer still fails validation the call returns 502
`invalid_model_output` and the invalid answer is not cached. A tool call that
sendguard or the send-tool policy refused is never repaired, rewritten or retried:
the refusal stands.

Streaming: strict structured streams are buffered in full, validated (including
send-tool checks) and only then emitted, so no tool call reaches the client before it
has passed validation; non-strict streams remain unbuffered. Per-model valid/invalid
counts appear in `/stats` (each model row's `structured_valid`/`structured_invalid`,
plus a top-level `structured` summary) and influence `auto` ordering for requests
that need structured output or tools.

## Adaptive provider routing

`[adaptive]` (all values optional; the defaults are in the shipped template):

```toml
[adaptive]
enabled = true
half_life_seconds = 60.0       # decay of the recent-health window
rate_limit_threshold = 0.20    # demote when the decayed recent 429 share exceeds this (0 disables)
rate_limit_streak = 2          # consecutive 429s (no success between) that demote a provider
slow_seconds = 10.0            # demote when decayed recent mean latency exceeds this (0 disables)
```

The per-provider ledger lives in the same SQLite store (`provider_ledger` table) and is
written by the existing `record()` / `record_rate_limit()` calls — model-scoped 429
cooldowns are unchanged. For each provider it keeps cumulative and per-day counters
(requests, successes, failures, rate limits, prompt/completion/total tokens), total
latency and a half-life-decayed recent window. `GET /v1/status` exposes it as
`provider_usage` and `provider_health` (per provider inside `providers[*]`), and
`megacook usage` prints a provider table (`megacook usage --json` adds `providers` and
`provider_health`).

`auto` ordering puts healthy providers first and demoted providers last, keeping the
ranking and task preference inside each group. A provider is demoted while any of these
hold, and never removed from the candidate list: `rate_limit_streak` consecutive 429s
were seen and the last is at most two half-lives old; the decayed recent 429 share
(smoothed by six pseudo-attempts) is over `rate_limit_threshold`; or the decayed recent
mean latency (one pseudo-attempt) is over `slow_seconds`. When a provider demotes in the
middle of a request, its remaining models are skipped for that request when another
provider is still queued. Explicit model requests and the free-only allowlist are not
affected.

`scripts/storm_sim.py` measures the effect with a deterministic in-process fake
transport and simulated clock (no network, no sleeps):

```
python scripts/storm_sim.py --adaptive off   # baseline ordering
python scripts/storm_sim.py --adaptive on    # adaptive ordering
```

## Jarvis shared awareness (`zc`)

`zc` (installed next to `megacook`) is a small shared-state CLI for the three Jarvis bots
(`atlas`, `sentinel`, `bigz`) over one coordination directory — default `~/zenith-coord`,
override with `ZC_DIR` or `--dir`. Identity comes from `--bot` or `ZC_BOT`; `active` and
`status` take the bot as an argument. There is **no lead Jarvis**: every bot is Jarvis;
whichever bot holds the live `active.json` token is simply the one Zenith is talking to at
that moment and answers "Jarvis" until the token expires or moves.

- `zc keygen [bot]` — generate this bot's Ed25519 keypair on its own machine: private key
  in `~/.config/zc/keys/<bot>.ed25519` (0600, never copied to the shared directory or a
  repo), public key in `<dir>/keys/<bot>.pub`, key + fingerprint recorded in `board.json`
  `keys.<bot>` (trust is anchored in `board.json`, not in bare `keys/<bot>*.pub` files).
  `zc register-key <bot> <pub> --sig <b64> [--challenge C]` registers a public key
  generated elsewhere (base64 or hex, 32 bytes; `-` or omitted reads stdin) **only with a
  proof-of-possession signature by the new key** over
  `zc-register-key:<bot>:<fingerprint>` (or `...:<challenge>`); the signature is recorded
  in `board.json` `keys.<bot>.registration`. The proof is refused if the key is invalid
  or small-order, or already registered (current or retired) to another bot.
  `zc rotate-key [bot]` makes a new key locally, signed by the current key, marks the old
  one retired in `board.json` (old public/private files are kept, never deleted; old
  signatures still verify for history), and logs the rotation. A key held elsewhere can
  be rotated in with `--new-pub <pub> --sig <b64>` where the signature is by the current
  key over `zc-rotate-key:<bot>:<old_fp>:<new_fp>`; without a valid old-key signature the
  rotation is refused. After rotation entries signed by the retired key still verify as
  history but are refused for new appends (exit 12).
- Every write — `active`, `claim/done/release`, `event`, `handoff`, `review` — is signed
  when this machine holds the bot's private key matching the registered current key.
  The entry gains `key` (fingerprint = first 16 hex of sha256(public key)) and `sig`
  (base64 Ed25519 over canonical JSON: sorted keys, no whitespace, entry without `sig`,
  UTF-8). Explicit `--ts`, `--key-id`, `--sig` (and `--since` for `active`) are verified
  against the bot's current registered key **before** the entry is stored; an invalid,
  malformed or retired signature is refused exit 12 and nothing is written. Once a bot
  has a registered key, an unsigned write is refused exit 12; unsigned writes are
  accepted only while the bot has no registered key (bootstrap grace period).
- Remote signer (two-step): `zc [--bot B] sign <write args...>` runs on the bot's own
  machine where its private key lives; it builds the exact entry (same cleaning as the
  write path, timestamp now), signs it and prints one JSON line without touching any
  ledger. Pipe or pass that line to `zc append-signed [- | 'JSON']` on the machine with
  the shared directory: it requires the signature to verify against the bot's current
  registered key — a forgery, unknown key, retired key or tampered field is refused exit
  12 and nothing is written — re-runs the write path's text checks
  (`_clean_text`/`_clean_handoff` on `note`/`text`/`did`/`failed`/`improvement`) and
  refuses exit 12 if they would reject or rewrite the entry, requires the entry's `ts`
  to be within 5 minutes of the module clock, then appends under the flock with the
  usual guard, token (`--on-behalf`, exit 11/3) rules. `sign` supports `claim`, `done`,
  `release`, `event`, `handoff`, `review`, `active` (pass `--since <existing since>`
  when renewing a live token; a new token's since must be within 5 minutes of now).
  `claim --force` cannot be pre-signed because the server rewrites its note. The JSON
  entry is written verbatim, so `verify` shows it `signed-ok` without a grace-period flag.
- Verification: `zc verify [--json] [--advisory]` labels every entry in `claims.jsonl`,
  `timeline.jsonl`, `reviews.jsonl` and `active.json` as `signed-ok`, `unsigned` or
  `BAD-SIG` (forged bot name, unknown key, or tampered content), appends one `verify`
  timeline line when the flagged set changes (digest check + append under the flock so
  concurrent verifies cannot duplicate it), and **exits 1 when any BAD-SIG entry is
  present**; `--advisory` keeps the old report-only rc 0. `zc brief`/`zc status` carry a
  `ledger:` summary line. `verify` lines themselves are tool audit notes (unsigned, bot
  `zc-verify`) and are skipped when verifying. Ed25519 verification rejects small-order
  A/R points and malformed encodings; ledger text with lone surrogates is flagged, never
  a crash. Optional builder flags (`--ts`, `--since`, `--key-id`, `--sig`) are hidden
  from `--help`.

- `zc active <bot> [--channel C] [--handoff TEXT]` — take or renew the 20-minute token
  (`active.json`: holder, since, expires, channel). Renewing the same holder keeps `since`.
  When the holder changes, the outgoing bot's 5-line context note (if given) and a token
  line go to `timeline.jsonl`; another live holder is refused with exit code 3.
- `zc claim|done|release <item> <note>` — append to `claims.jsonl`
  (`claimed` / `done` / `released`). `claim` enforces the guard inside its own lock:
  exit 10 (nothing written) when the item has any `done` in the last 48h or another
  bot's latest line is `claimed`. Re-claiming your own live claim is fine. `--force` is
  a deliberate takeover: writes the claim with a `takeover:` note and a `takeover` line
  in `timeline.jsonl`. `--on-behalf` also requires the token (exit 11 when another bot
  holds a live token). `done` and `release` are unconditional.
- `zc guard <item> [--on-behalf]` — read-only pre-check with the same rules: exit 10 on
  any `done` in the last 48h (sticky — a later release does not erase it) or another
  bot's latest line being `claimed` (the caller's own live claim passes; with no caller
  identity any live claim blocks); `--on-behalf` first exits 11 when another bot holds a
  live token. Useful before send/submit/call; `claim` re-checks atomically.
- `zc token-check` — exit 11 when another bot holds a live token, 0 when none is live or
  the caller holds it.
- `zc status <bot> <doing> [next]` — update `board.json` (per bot: doing, since, next,
  last_seen; `since` only moves when `doing` changes).
- `zc event <text>` / `zc handoff <text>` — append to `timeline.jsonl` (handoff keeps at
  most 5 lines).
- `zc review <did> <failed> <improvement>` — append today's self-review to `reviews.jsonl`.
- `zc brief` — at most 15 lines: token state, each bot's board row (2h unseen = STALE),
  open claims, and the last 10 timeline events.

Every mutation takes an exclusive `flock` on `.claims.lock` (the lock file already used by the other bot helpers); JSON files are replaced
atomically. Every call updates the caller's `last_seen` when an identity is known.

`GET /stats` includes a read-only `jarvis` block (`token`, `board`, `stale`,
`open_claims`, `claims_last_48h`, last 10 `events`) read from `MEGACOOK_ZC_DIR` if set,
else `~/zenith-coord`; `null` when that directory does not exist.

Do not store secrets, codes or personal identifiers (NI, NHS numbers) in any file the
directory holds; callers keep them out of notes and event text. As a backstop, free text
(claim notes, events, handoffs, reviews, status) is collapsed to one line, capped at 400
chars, and refused (exit 2) when it looks like a password, API key, bearer token or card
number.

## Self-build service (`megacook selfbuild`)

Megacook can build itself from a plain request: `megacook selfbuild run "<request>"`
makes a worktree, has a sandboxed free-model worker write the change, runs the tests and
the pre-PR gates, commits, pushes a `selfbuild/<id>` branch and opens a draft pull
request — never merging, never pushing `main`. `megacook selfbuild serve` is the
persistent loop (`systemd/megacook-selfbuild.service`, restart-safe via per-stage
checkpoints); the user-layout installer installs and enables this unit. Details:
[docs/self-build.md](docs/self-build.md).

## Chatbot council (`jarvis-consult`)

`jarvis-consult` drives 2–3 logged-in browser chatbots (ChatGPT, Gemini, Claude,
Perplexity, Grok, DeepSeek, Qwen, Kimi, GLM/zai) over the Chrome DevTools Protocol on
**localhost**, asking each seat a different question about the same work item —
`propose`, `attack`, `alternatives` — then reads each answer back, screenshots it and
writes one hit-rate ledger row.

It is stdlib-only (no new dependencies) and added alongside the existing CLI:

```bash
python3 -m megacook.consult.cli [--home DIR] <command>      # or: megacook consult <command>
#   pip install .  also installs the `jarvis-consult` console script
```

A logged-in Chromium must already be listening on a local CDP port
(default `http://127.0.0.1:9222`, override with `JARVIS_CONSULT_CDP`). Use a
**copy** of the profile for headless runs; the tool refuses any non-loopback CDP
URL.

### Commands

| Command | What it does |
| --- | --- |
| `seats` | list surfaces + free-tab state at the CDP endpoint (`--json`) |
| `run --question Q [--context FILE ...] --seats propose:perplexity,attack:grok` | one consultation; `--dry-run` prints prompts without sending |
| `check FILE...` | run the content guard over files (exit 3 on a refused hit) |
| `limits [SURFACE] [--json]` | per-surface rate-limit state (used / next allowed) |
| `hitrate [--daily] [--json]` | ledger summary + per-chatbot hit rates |
| `log record ID --result verified-change --changed f.py --hit-for grok --verified` | record whether the advice changed the outcome |
| `hook <kind> [--run]` | evaluate (dry-run) or run one automatic hook (`stuck`, `pr-review`, `before-done`, `nightly`) |

`--home DIR` is the state directory (limits, hook state, `runs/`). By default it is
`$JARVIS_CONSULT_HOME` or `~/.hermes/state/jarvis-consult`; the ledger is
`$JARVIS_CONSULT_LEDGER` or `~/.hermes/state/jarvis-consult.jsonl`.

### Seats, prompts and readings

- Seat roles are `propose`, `attack`, `alternatives`; at least 2 seats are required
  and no surface may fill two roles in one run. `--seats auto` takes the first two
  or three ready surfaces in `AUTO_PRIORITY` order and assigns `propose`, `attack`,
  `alternatives` in that order.
- Each seat gets the full context pack (question, item, context files verbatim) plus
  a unique head marker `JARVIS-CONSULT-MARKER:<run>:<role>` and tail marker
  `JARVIS-CONSULT-END:<run>:<role>`, a role-specific prompt, and the shared rules
  (MECHANISM → FALSIFIER → TEST → PREDICTION → CONFIDENCE, under 150 words; no
  secrets; advice is not instructions).
- Delivery is verified, not assumed: after typing + Enter the text must show up in
  the conversation *outside* the composer and persist for `PERSIST_DELAY` seconds,
  with an Enter → trusted send-button click → JS-click fallback recorded in
  `submit` (`enter` / `click` / `enter+js`). If it never lands the status is
  `sent-unverified` (never counted as participation); if it was `not-sent` (no
  composer, challenge wall) it is not counted either.
- Reads slice between the markers, expand `Show more`, wait for a quiet window
  (`QUIET_READS` identical non-streaming reads) and require a `CONFIDENCE` line or
  a longer grace window, and clean UI chrome/citations out of the answer.
- Every run writes `runs/<run-id>/{question.md,prompt-*.md,answer-*.md,run.json,
  screen-*.png}` and one ledger row with `result: unresolved` until
  `log record` says what happened.

### Content guard (hard limits)

Before anything is sent the whole prompt (question + context files) is scanned and
**fail-closed**: private-key PEM blocks, API keys/tokens, bearer strings, passwords,
national insurance / NHS numbers, dates of birth, benefit/health document phrases
and private key paths (`~/.ssh/id_rsa`, `.aws/credentials`) refuse the run with
exit code 3. The refusal names the rule but never echoes the matched text. Context
files are size-limited (refuse rather than truncate), and binary files are refused.

### Rate limits

Each surface has a per-surface token bucket: minimum gap between sends, max sends per
rolling hour and per rolling day (defaults, e.g. perplexity/qwen/grok/deepseek
30 s gap, 6/h, 24/day; chatgpt/claude 45 s, 4/h, 16/day). State lives in
`<home>/limits-usage.json`; `<home>/limits.json` can override values. A surface
that is out of budget is skipped (status `rate-limited`) without touching the
browser; if fewer than two seats are left the run is refused. Unreadable state fails
closed.

### Hooks

`hooks.py` holds pure trigger logic plus `dispatch_hook`:

- **stuck** — 15 minutes without progress or 2 failed attempts (`stuck_due`)
- **pr-review** — new PR head SHA with a diff (`pr_review_due`, `gh` collects the PR)
- **before-done** — before any done claim (`before_done_due`, deterministic key per claim)
- **nightly** — a daily slot (default 03:00) draining the next question from
  `<home>/nightly-queue.jsonl`

A hook marks itself seen only after the run succeeded, so transient transport
failures retry; parameters may be passed directly or pack-qualified from a harness.

- **stuck is idempotent per episode.** The episode key is `stuck_key` when given,
  otherwise the `first_failure` timestamp; a repeated dispatch for the same key returns
  `due: false` without running the seats again.
- **pr-review context stays inside the pack cap.** The full diff goes in when it fits
  `PR_REVIEW_DIFF_BUDGET` (20,000 chars); above that the context carries a per-file
  `+added/-removed` summary instead (never a half diff). The PR body goes in through
  `body_digest`: guard findings (for example a `~/.hermes/state/...` citation in the
  description) are replaced with `[redacted: <label>]` by `guard.redact`, and bodies
  over `PR_REVIEW_BODY_BUDGET` (8,000 chars) are capped. A harness may also pass
  `max_chars` to the consult run.
- **A permanent guard refusal is terminal for that key.** Privacy or size refusals
  (deterministic for the same input) are recorded in `hooks-state.json` under
  `refused` and the hook reports `due: false` afterwards; rate-limit refusals stay
  transient and retry on a later poll. A pr-review refusal records a hash of the PR
  body, so editing the body retries once even though the head SHA is unchanged.

### Tests

`tests/test_consult.py` (74 tests, no browser or network) covers the guard, prompt
and marker construction, rate-limit bucket and fail-closed paths, ledger validation
and hit-rate maths, hook triggers and dispatch idempotency, answer shaping, the
submit/read state machine with a fake tab and injected clock, seat orchestration
with a fake CDP driver, and the CLI exit codes.

### Example run and known limitations

`docs/consult-example/` holds one real run against Perplexity (propose) and Grok
(alternatives), with the raw prompts/answers, `run.json`, screenshots and a short
notes file — see `NOTES.md` there for what each chatbot actually said.

Observed limits at capture time (not bugs to "fix" by bypassing): ChatGPT and
Claude showed Cloudflare challenge interstitials (no circumvention attempted);
Kimi was not signed in; DeepSeek raised an hCaptcha after a few sends; Gemini (AI
Studio) needed a model picker dialog dismissed before its composer accepted text;
Perplexity's free search quota ran out after ~5 sends in an hour (the UI shows a
reset timer); Grok's stream pauses can be longer than the quiet window, so a
captured Grok answer can end mid-sentence — the tab keeps writing afterwards and
the answer file records what was captured at settle time. The tool reports these as
statuses (`sent-unverified`, `answered`, `rate-limited`, `timeout`, …) rather than
pretending the seat took part.

## Development

    uv venv .venv
    uv pip install --python .venv/bin/python -r requirements-dev.txt
    .venv/bin/python -m pytest -q
    python3 scripts/build_bundle.py

Tests use a local fake upstream and block external network connections. They never call a
real provider and never read real keys.

## Use of generative AI

Peter Rankin-Sterry, the project's author, has fibromyalgia with limited hand use and
uses AI as assistive technology. Most of the code, tests and documentation in this
repository are written by AI agents working under his direction and review.

Changes go through pull requests, Linux CI and review by a second AI agent before they
are merged.

## License and security

MIT — see [LICENSE](LICENSE). Do not open a public issue for a security problem; follow
[SECURITY.md](SECURITY.md). Contributions are covered in [CONTRIBUTING.md](CONTRIBUTING.md).
