# Install megacook

Free-only local LLM router and Hermes worker autoscaler. Use one existing account per provider. Keep provider accounts on free/unbilled plans: megacook limits its own requests, but cannot see usage from other clients or change provider billing.

## 1. One command

Requirements: bash, Python 3.11+ (standard library only). Installation uses no network and downloads no packages — the installer runs from the source checkout.

```bash
tar -xzf megacook-0.2.0.tar.gz    # releases page; check the SHA-256 printed in the release notes
cd megacook-0.2.0
bash install.sh
```

`install.sh` only finds Python and runs `megacook/provision.py`, so the steps are covered by the test suite. It:

1. **Detects the machine** and prints what it found. `python3 -m megacook.resources` prints the same report later, `--json` gives the raw facts and plan.

   | probe | read from | used for |
   |---|---|---|
   | logical CPUs | CPU affinity (`sched_getaffinity`), so a pinned container reports its own count | cpu cap = `logical // 2` |
   | RAM | `/proc/meminfo` (a container's cgroup memory limit wins when smaller) | `reserve_mb` = 12.5% of RAM (rounded to 128 MiB, clamped 384–4096); `worker_mb` 512, or 256 under 4 GB; ram cap = `(RAM - reserve) // worker_mb` |
   | `max_workers` | `max(1, min(cpu cap, ram cap, 32))` | written to `[autoscaler]` together with `min_workers = 1` |
   | GPU / VRAM | `nvidia-smi` | a local-model tier that is printed and saved: ~3B q4 at ≥ 3.5 GB usable VRAM, ~8B at ≥ 7 GB, ~32B at ≥ 20 GB, otherwise none |
   | provider keys | **names only**, from the environment and `~/.config/megacook/env` | shown as ready / waiting; values are never printed, copied or logged |

   The whole result (facts + plan) is saved to `~/.local/state/megacook/resources.json`. Only NVIDIA via `nvidia-smi` is probed; AMD/Intel GPUs are reported as none. The local-model tier is a recommendation recorded in the report and printed — megacook does not start a local model server itself and only routes to the providers you configure.
2. **Installs the runtime** under `~/.local/share/megacook`: a private venv (`--without-pip`, the package copied into site-packages), or — when `python3 -m venv` is unavailable — a plain site directory plus a `#!/bin/sh` launcher. Links `~/.local/bin/megacook` to the launcher (an existing file there is left alone with a note).
3. **Writes the config** from the shipped template with the detected `[autoscaler]` numbers. An existing config is kept; `--force-config` rewrites it.
4. **Wires the service manager it finds** (§4).
5. **Runs `check-config`** against the written config and prints a summary.

| flag | effect |
|---|---|
| `--dry-run` | detect, print the plan, write nothing |
| `--no-start` | install files and unit definitions but enable/start nothing |
| `--system` | classic root-owned `/etc/megacook/config.toml` layout (§2), needs `sudo` |
| `--force-config` | rewrite an existing config instead of keeping it |

## 2. Layouts

**User layout (default).** Config at `~/.config/megacook/config.toml`, mode 0444 in a 0555 directory; no sudo is used anywhere. The router refuses a config its service user can write, so the config directory stays read-only and the user services are started with `MEGACOOK_DEV_CONFIG=1` (a systemd drop-in written by the installer, `megacook-router.service.d/override.conf` etc.). `security.kill_switch_path` is pointed at `~/.config/megacook/kill-switch` in this layout so the switch is reachable without sudo; a file at `/etc/megacook/kill-switch` is also honoured (an administrator's override for every layout). To change anything:

```bash
chmod u+w ~/.config/megacook       # and chmod u+w the file itself if you edit config.toml
# ... edit ~/.config/megacook/env or config.toml ...
chmod u-w ~/.config/megacook
systemctl --user restart megacook-router megacook-autoscaler
```

**System layout (`--system`).** The classic layout: root-owned `/etc/megacook/config.toml`, unmodified units, no drop-ins, no `MEGACOOK_DEV_CONFIG`, kill switch at `/etc/megacook/kill-switch`. The installer runs `sudo install` for the directory and file; edit with `sudoedit /etc/megacook/config.toml`. The router refuses to start if the service user can write the config, its directory or the kill-switch directory — root ownership is what satisfies that check.

Override paths with `--config` or `MEGACOOK_CONFIG` only for tests and development.

## 3. Add keys

The installer writes an empty key file at `~/.config/megacook/env` (mode 0600). Edit it now or any time later and restart the services. Fill only the providers you already have; leave the rest empty.

```ini
OPENROUTER_API_KEY=
# stays blocked: Nous is refused by the router regardless
NOUS_API_KEY=
GROQ_API_KEY=
CLOUDFLARE_API_TOKEN=
CLOUDFLARE_ACCOUNT_ID=
GEMINI_API_KEY=
# ships disabled
NVIDIA_API_KEY=
MEGACOOK_HEARTBEAT_SECRET=
# ships disabled
COHERE_API_KEY=
# ships disabled
ZAI_API_KEY=
# ships disabled
OPENCODE_GO_API_KEY=
```

Never commit or upload this file. megacook reads it at startup for values not already in the environment. A provider whose key is absent is skipped — never listed, never routed. The installer prints which providers are ready and which are still waiting for a key; it never prints a key value.

### Which key goes where — `megacook freekeys`

`megacook freekeys` prints, offline, every free provider megacook supports, the environment-variable name its key belongs in (names only, never a value) and a constant signup link for each. It makes no network call and needs no config:

```bash
megacook freekeys
```

The same guide is shown once at the end of an interactive `bash install.sh`; it is never shown in `--dry-run`, `--no-start` or when stdin is not a terminal. You can stay keyless: megacook installs and starts, but refuses requests with a clear message until a free key is configured for a provider that is **enabled** in `config.toml` (`megacook doctor` reports `zero_cost.mode` WARN and `providers.routable` fail in that state). A key for a provider shipped with `enabled = false` (nvidia, cohere, zai, opencode-go) does not by itself make £0 mode READY — enable that provider first; paid lanes stay refused. Megacook does not start a local model server itself, so a detected GPU alone does not make requests routable.

## 4. Service managers

### systemd — Linux

Installs the seven unit templates into `~/.config/systemd/user` pointed at this layout's config and at the launcher that was actually installed (the venv launcher, or `megacook-runner` in the no-venv fallback), then `daemon-reload`, enables and starts `megacook-router.service`, `megacook-autoscaler.service` and `megacook-selfbuild.service`, starts `megacook-backup.timer`, and asks for `loginctl enable-linger` (if that fails it prints the `sudo loginctl enable-linger $USER` command to run). `megacook-heartbeat.service` is installed but left disabled until you configure it; `megacook-alert@.service` runs on failure.

```bash
systemctl --user status megacook-router megacook-autoscaler
journalctl --user -u megacook-router -u megacook-autoscaler -n 30 --no-pager
```

The autoscaler starts in **dry-run** and does nothing to Hermes until its adapter is configured (§6).

### none — containers without systemd

The installer still installs everything and checks the config, then prints the two commands to start the router and the autoscaler by hand:

```bash
MEGACOOK_DEV_CONFIG=1 ~/.local/bin/megacook --config ~/.config/megacook/config.toml router
MEGACOOK_DEV_CONFIG=1 ~/.local/bin/megacook --config ~/.config/megacook/config.toml autoscaler
```

`/health` is the readiness check: `curl -s http://127.0.0.1:8787/health`.

## 5. Point Hermes at megacook

Record Hermes' current model endpoint, model and worker cap first so you can restore them.
In Hermes, choose its custom/OpenAI-compatible provider setting:

- Base URL: `http://127.0.0.1:8787/v1`
- Model: `auto`
- Client API key: if Hermes requires a non-empty value, use any dummy value such as `local`. The loopback server does not use that client key.

`auto` chooses the highest-ranked available free model and fails over on errors. An explicit model such as `groq/openai/gpt-oss-20b` is tried first and fails over to the next free model on 429/503 (see README). Streaming SSE is supported; failover is possible only before streaming begins.

Groq has token-per-minute limits. megacook skips Groq and Cloudflare for requests larger than the configured `max_request_bytes`; Hermes' large contexts may therefore use other providers. Adjust those limits only after checking your free quotas. Don't send private data to free providers whose data terms you don't accept.

## 6. Configure the built-in Hermes adapter

megacook ships a Hermes autoscaler adapter (`megacook.hermes_adapter:HermesAdapter`). No Hermes command is assumed — the exact Hermes kanban CLI/API differs by version, so you supply the three verified commands for your Hermes and everything around them has a safe default. Edit the config (`chmod u+w ~/.config/megacook` first in the user layout):

```toml
[autoscaler.adapter]
type = "plugin"
plugin = "megacook.hermes_adapter:HermesAdapter"
# Optional: verify_set_workers = true  # re-read the cap after setting it
# Optional: pass_env = ["HERMES_TOKEN"]  # only if your Hermes command needs it
# Optional: hide_env = ["SOME_VAR"]      # strip extra variables from children

[autoscaler.adapter.queue_depth]
# Verified command printing runnable Hermes tasks (waiting + running preferred).
command = ["your-hermes-command", "queue-depth"]
# json_path = "data.count"   # if it prints JSON instead of a plain integer

[autoscaler.adapter.current_workers]
# Verified command printing the current Hermes worker cap.
command = ["your-hermes-command", "workers", "get"]

[autoscaler.adapter.set_workers]
# Verified command setting the worker cap; {n} is replaced with the count,
# which is also exported to the command as $MEGACOOK_WORKERS.
command = ["your-hermes-command", "workers", "set", "{n}"]
```

Replace `your-hermes-command` and its arguments with the commands you have verified against your Hermes version (run each by hand first); the names above are the required shape, not verified Hermes subcommands. The adapter then guarantees:

- **Dry-run is respected by the adapter itself.** `dry_run` defaults to `true`; while it is not exactly `false`, `set_workers` validates and records the desired count but runs no command. Read commands still run so §7's logged decisions are real.
- **No shell, ever.** Commands must be argument arrays; a shell string is refused at startup. `{n}` is substituted only with a validated integer between 0 and `[autoscaler] max_workers`, and every other argument reaches Hermes as one literal argument.
- **Fail closed.** A missing or `TODO` command, a missing binary, a non-zero exit, a timeout (`adapter_timeout_seconds`, default 15, or per-command `timeout_seconds`), oversized output, or a read command that does not print a non-negative integer (or JSON selected by `json_path`) raises an error and changes no workers — a count is never guessed. Unconfigured, the autoscaler logs `adapter_not_configured` in dry-run and exits instead of silently doing nothing in live mode.
- **Secrets stay out of Hermes children.** Provider keys, tokens, the heartbeat secret and loader/interpreter hooks (`LD_PRELOAD`, `PYTHONPATH`, …) are stripped from the commands' environment. Name a variable in `pass_env` only if your Hermes command genuinely needs it; the heartbeat secret and loader hooks can never be passed through.

The generic adapters remain available: `type = "command"` (shell strings or argument arrays, `{n}` / `$MEGACOOK_WORKERS`) and `type = "http"` (each section's `url`, `method`, optional `json_path` and optional `token_env` naming an environment variable containing a bearer token; `set_workers` sends `{"workers": n}`, change `body_field` if needed; no default Hermes URLs are assumed). For a custom Python adapter, set `type = "plugin"` and `plugin = "module:Class"`; the class receives the autoscaler config dictionary and implements `queue_depth()`, `current_workers()` and `set_workers(n)`.

## 7. Check dry-run, then enable scaling

```bash
MEGACOOK_DEV_CONFIG=1 ~/.local/bin/megacook --config ~/.config/megacook/config.toml check-config   # user layout; omit the prefix and --config with --system
systemctl --user restart megacook-router megacook-autoscaler
journalctl --user -u megacook-autoscaler -n 20 --no-pager
```

When the logged decisions are correct, set `dry_run = false` under `[autoscaler]` in the config and restart `megacook-autoscaler`.

The autoscaler checks every 60 seconds. `max_workers` comes from the detected plan (`[autoscaler] max_workers`, default 8, never above 32); normal range is 1 to that number. It scales up after 2 consecutive cycles and down after 3. RAM or quota pressure reduces workers immediately. If daily quota is exhausted or memory is critically low, it can set **0 workers**; the router still enforces its own request limits.

## 8. Verify

```bash
curl -s http://127.0.0.1:8787/health
curl -s http://127.0.0.1:8787/v1/models
curl -s http://127.0.0.1:8787/stats
curl -s http://127.0.0.1:8787/v1/status   # compact read-only dashboard JSON: providers, models, workers, queue, cooldowns, last errors
MEGACOOK_DEV_CONFIG=1 ~/.local/bin/megacook --config ~/.config/megacook/config.toml rank
journalctl --user -u megacook-router -u megacook-autoscaler -f
loginctl show-user "$USER" -p Linger
```

Add `~/.local/bin` to PATH to use `megacook` directly. A manual CLI call reads statistics from the running router when available. If the router is stopped, `?` means the CLI cannot determine whether a provider key is configured.

To send one real completion (consumes one free request):

```bash
curl -s http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"auto","messages":[{"role":"user","content":"Reply with OK"}]}'
```

## 9. Rollback

1. Set `dry_run = true` and stop scaling:
   `systemctl --user stop megacook-autoscaler`
2. Restore Hermes' previous worker cap using the same verified Hermes control.
3. Restore Hermes' previous model endpoint and model.
4. Remove megacook:
   `bash ~/.local/share/megacook/uninstall.sh`

Uninstall preserves `~/.config/megacook/` and `~/.local/state/megacook/`, including daily quota counters and `resources.json`. Do not delete the state database to reset limits. If `megacook.sqlite3` is deleted or emptied after first start, the services refuse to start (exit 2) rather than reset today's counters; restore the database with `megacook restore --latest --i-am-owner`, or delete `~/.local/state/megacook/quota.initialized` only if you intentionally want fresh counters. Linger remains enabled for any other user services; disable it with `loginctl disable-linger "$USER"` if unused.

## Two machines, watchdog, backups

Each machine keeps its own loopback router. Do not point the router at a LAN address.

To watch a peer, set `[heartbeat] enabled = true` on both machines, give each a distinct
`node_id` / `peer_id`, and put the **same** `MEGACOOK_HEARTBEAT_SECRET` in each env file.
Use `transport = "file"` with a shared directory, or `transport = "http"` with `bind` set
to the local LAN address and `peer_url` set to the peer (placeholders: `http://sentinel.local:8788`,
`http://bigz.local:8788`). Then enable the unit:
`systemctl --user enable --now megacook-heartbeat`. Restart it after later edits.

Missed-heartbeat response, in order: mark the peer degraded, then down; write one
deduplicated local alert. Keep `on_peer_down` and `takeover_command` empty (the default).
A node never kills, restarts, or otherwise acts on its peer.

If the owner opts in to `takeover_command`, set `takeover_priority = "primary"` on
exactly one node and `"secondary"` on the other. Only the primary may run takeover,
and only after `down_threshold` consecutive confirmed misses. Heartbeats carry each
node's role. If a node sees the peer also claim primary or also enable takeover, it
disables local takeover and raises one alert. That disablement is persisted and
stays in force until the owner clears it. Takeover is refused until the peer's
role has been verified from an HMAC heartbeat at least once; an unknown role
means no takeover. A pair that has never exchanged heartbeats cannot fail over.
Identical configs leave both nodes secondary, so a partition cannot make both
take over. `check-config` prints a split-brain warning when `takeover_command`
is set.

Only one node should run a router that holds any given provider key. Put each key on
one machine and leave that provider disabled (`enabled = false`) on the other node.
This matters especially for Cohere and Z.ai: two routers sharing one key would each
enforce a separate local quota and could exceed the free tier.

On the gaming rig, set `autoscaler.max_workers = 6` and keep `worker_mb = 512`. After any
autoscaler restart the pool starts at `min_workers` and ramps up. The router does not
store or replay client completions.

```bash
MEGACOOK_DEV_CONFIG=1 ~/.local/bin/megacook --config ~/.config/megacook/config.toml health
MEGACOOK_DEV_CONFIG=1 ~/.local/bin/megacook --config ~/.config/megacook/config.toml backup
MEGACOOK_DEV_CONFIG=1 ~/.local/bin/megacook --config ~/.config/megacook/config.toml verify
sudo env MEGACOOK_DEV_CONFIG=1 ~/.local/bin/megacook --config "$HOME/.config/megacook/config.toml" restore --latest --i-am-owner
```

These use the default user layout, whose config is not root-owned and therefore needs
`MEGACOOK_DEV_CONFIG=1`; in the `--system` layout omit both and discovery finds
`/etc/megacook/config.toml` first, before any XDG/user config. Without
`--config` or `MEGACOOK_CONFIG`, if `/etc/megacook/` exists the CLI looks
there and fails with `config file /etc/megacook/config.toml is missing`
rather than downgrading to a user config; with no system directory it falls
through to XDG/home discovery and then the packaged config.

`verify` is safe for anyone: it restores the latest backup into a temporary directory
and checks SQLite integrity plus row equality. It does not change the live database.

`restore` rolls quota counters back to an earlier snapshot, so it can hide usage that
already happened today. Live restore, in the library and the CLI, requires euid 0
(`sudo` by the owner). Under sudo the process uid is 0, so restore accepts a
backups directory owned by `SUDO_UID` or by root. After a live restore under sudo the
database, marker, state directory and config are chowned back to `SUDO_UID:SUDO_GID`,
so the user units keep write access. `SUDO_UID` and `SUDO_GID` are read from the
environment sudo sets; they prove nothing on their own, but nothing that is not
already root can act on them, and sudo's default `env_reset` also drops
`MEGACOOK_AGENT` and `INVOCATION_ID`, so euid 0 is the boundary on that path. Agents
have no sudo. A TTY check is not a security boundary
because an agent running as the same Unix user can fake a TTY. Restore still refuses
when `MEGACOOK_AGENT` is set or when systemd markers such as `INVOCATION_ID` are
present; those checks run first. This matches a root-owned config model. `verify`
stays unprivileged and restores only to a temporary directory. Stop the services and
move the live database aside first. Backups never include the env file, refuse config
symlinks, and retention never deletes the last verified-good snapshot.
Crash reasons are appended to `~/.local/state/megacook/crash.log`. A unit that hits
the start limit enters the failed state and raises one local alert (`[alert] hook`,
default log only).

## Provider notes

See `PROVIDERS.md` for verified endpoints, limits and assumptions.
