# Sandboxed coding crew (bubblewrap) — `scripts/coding_crew/`

Headless coding agents on the rig, each run inside a **bubblewrap sandbox** with a
**private HOME**, its own **network namespace**, and only **its model endpoint**
reachable through an allowlisted TCP bridge.  No Docker daemon needed (there is
none on the rig and no passwordless sudo; see `PROOF.md`).

Up to **5 workers in parallel** (`crew.py --parallel 5`), each on its own git
worktree + branch; finished branches can be pushed and opened as **draft PRs
for Sentinel review** (never merged here).  Three engines are supported:

| engine | command inside sandbox | model endpoint |
|---|---|---|
| `opencode` | `opencode run --auto --model <m> <prompt>` | OpenCode Go (`opencode.ai:443`), auth copied per run |
| `goose` | `goose run --no-session -t <prompt>` | OpenCode Go via `OPENAI_HOST` + `OPENAI_CUSTOM_HEADERS` |
| `openhands` | `openhands --headless --json --override-with-envs -t <prompt>` | OpenCode Go via `LLM_*` env overrides |

## Files

| file | role |
|---|---|
| `sandbox_run.py` | builds + runs one bubblewrap sandbox: private HOME, read-only tooling, workdir rw, netns, bridge, tool wrappers, cred copy/scrub, meta.json |
| `netbridge.py` | host side of the allowlisted bridge: unix socket, `host:port` allowlist, logs every ALLOW/DENY |
| `netrelay.py` | inside-sandbox loopback listeners that tunnel to the bridge; `--map BINDIP:PORT=HOST:PORT` |
| `crew_worker.py` | eval-harness builder adapter (`run_eval.py --builder ...`): one engine, one workdir, writes builder_meta |
| `crew.py` | parallel crew runner: jobs.json → worktrees/branches → sandboxed engines → sandboxed done_check → validated gitdir + hooks-disabled commit → optional draft PR |
| `patch_openhands.py` | post-install patch for the OpenHands CLI venv (see below) |
| `goal9_scoreboard.py` | turns eval rows into the Goal 9 scoreboard (`goal9-scoreboard.md` + `.jsonl`) |
| `setup.sh` | reproducible install of the user-space parts (goose, openhands venv, patch) — no sudo |

## What the sandbox does and does not allow

Inside a run:
- `--unshare-all`: user, pid, ipc, uts, cgroup and **network** namespaces.  Loopback only.
- **Private HOME** (`/sandbox`, fresh per run). The real `~/.ssh`, `~/.hermes`,
  `~/.config`, browser profiles, Gmail tokens, zc keys do not exist in it.
- **Only the job workdir** is bind-mounted read-write (same absolute path).  Runtime
  tooling is read-only: `/opt/node`, `/opt/opencode`, `/opt/bin/goose`, `/opt/venvs`,
  `/usr`.
- **Letting the engine in to its model endpoint** uses the unix-socket bridge:
  `netrelay.py` listens on loopback `127.0.0.x:443` (or `127.0.0.1:8787` for the
  local router), forwards `{"host","port"}` to `netbridge.py` on the host, which
  refuses anything not in the allowlist and logs every decision.  `/etc/hosts`
  in the sandbox maps allowed hostnames to the relay IPs; DNS points at a dead
  resolver, so unknown names fail.
  Result: `opencode.ai:443` works; `127.0.0.1:9222` (Chrome CDP), sshd, other
  host services and arbitrary internet hosts are **unreachable**.
- The opencode-go `auth.json` is copied into the sandbox HOME for the run only
  (0600) and scrubbed in a `finally` block — also when the bridge or bwrap fails
  to start.  goose/OpenHands get their key via env: env values are **not** on the
  bwrap argv (no secrets in `ps`); they are written to a 0600 `.crew_env` in the
  private HOME, which the wrapper sources and deletes before `exec`, and which is
  scrubbed in the same `finally` block.
- `--uid 0 --gid 0 --cap-add CAP_NET_BIND_SERVICE`: inside maps to the host uid;
  the single capability lets `netrelay` bind 443 in the sandbox's own netns (it
  can bind nothing on the host).

## Quick start

```bash
# 1. one sandboxed smoke command
python3 scripts/coding_crew/sandbox_run.py --workdir /tmp/wd \
    --allow 127.0.0.1:8787 --allow opencode.ai:443 -- bash -c 'node --version; curl -sI https://opencode.ai | head -1'

# 2. one eval task per engine (vibe-eval hidden graders)
python3 eval/run_eval.py \
  --builder "/usr/bin/python3 $PWD/scripts/coding_crew/crew_worker.py --engine opencode --model deepseek-v4.1-flash" \
  --label opencode --task f01-weekly-schedule --out /tmp/oc.jsonl

# 3. the parallel crew (up to 5 sandboxed workers, own worktree/branch, draft PRs)
python3 scripts/coding_crew/crew.py run --jobs jobs.json --parallel 5 --pr
```

## OpenHands CLI notes

`uv venv --python /usr/bin/python3.12 venvs/openhands && uv pip install --python venvs/openhands/bin/python openhands`
then `python3 patch_openhands.py`.  The patch exists because:
1. the CLI sends an OpenAI-only `prompt_cache_key` field that the local megacook
   router rejects (`unsupported request fields: prompt_cache_key`);
2. the SDK's `LLM.extra_headers` field is never passed to litellm, so the
   `x-opencode-session` header the OpenCode Go endpoint requires cannot be set
   from env — the patch forwards `OPENHANDS_EXTRA_HEADERS` (JSON) into
   `litellm_completion`.

Without those two fixes OpenHands fails on its first LLM call against either
endpoint.  Both patches are local to `venvs/openhands/` (re-run after re-install).
`patch_openhands.py` exits non-zero when a target file is missing or an anchor is
not found (version drift), and `setup.sh` aborts instead of printing "done".

## Host-side hardening in `crew.py`

The sandboxed worker has read-write access to its own worktree, so nothing in
that tree is trusted on the host:

- **`done_check` runs inside a fresh sandbox** (`run_sandbox`, no network), never
  on the host as the user — a worker could otherwise edit a test or package
  script that the check executes.
- **The worktree's `.git` pointer is validated** before any host `git` command:
  it must be a regular pointer file resolving to the admin dir git created for
  that worktree under `<common-git-dir>/worktrees/`; a repointed or symlinked
  `.git` is refused and the job fails.
- **Host git runs with `-c core.hooksPath=/dev/null -c core.fsmonitor=false
  -c commit.gpgsign=false`** (and `commit --no-verify`), so repository hooks and
  fsmonitor commands cannot execute.
- **Branches `main`/`master` or equal to the job `base` are refused** before any
  worktree, commit or push.
- `--no-pr` always wins over a job's `"open_pr": true`; a PR needs both `--pr`
  and `open_pr` (default true when `--pr` is given).

## Gotchas (all hit and fixed during bring-up)

- **OpenCode wants a provider-qualified model id.** `opencode run --model deepseek-v4.1-flash`
  fails immediately with `UnknownError: Unexpected server error` (no request ever reaches
  the bridge). `opencode run --model opencode-go/deepseek-v4.1-flash` works. `crew_worker.py`
  prefixes a bare id with `opencode-go/` automatically.
- **AF_UNIX socket paths are capped at ~104 bytes.** `<runs>/<engine>-<task>-<timestamp>/bridge.sock`
  exceeded that for long task ids (`netbridge did not come up`). The bridge socket now lives
  in `scripts/coding_crew/.run-socks/<short>.sock` and is removed after each run.
- **The local megacook router refuses OpenHands prompts.** Its PII scanner classifies the
  OpenHands system prompt (template e-mail / numeric ids) as `private`, and goose's summary
  turn on `f01` was refused the same way; with `free_only`
  and no private providers allowlisted the router answers `403 private request refused: no
  allowlisted provider is available`. That is why
  all three engines talk to the OpenCode Go endpoint (deepseek-v4.1-flash) instead of the
  local router — same model for a fair engine comparison, and one subscription per the
  existing usage rules (x-opencode-session header, ≤3 parallel, back off at 80%).
- **OpenCode Go is shared.** When other workers are also on the subscription, per-task latency
  roughly triples; app-build tasks need a 600s builder timeout (the 300s default produced
  "builder timed out" rows whose code still scored 100% on the hidden grader).
- **OpenHands SDK**: `LLM.extra_headers` is declared but never forwarded; and the CLI sends
  `prompt_cache_key` which the local router rejects. Both fixed by `patch_openhands.py`
  (re-run after any reinstall).

## Related

- `eval/goal9-scoreboard.md` — Goal 9 scoreboard rows produced with this crew
  (12 hidden-grader tasks × 3 engines, same model).
- `eval/core-loop/` — vibe-coding core loop (see `eval/README.md`).
