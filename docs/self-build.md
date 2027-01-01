# Self-build service (`megacook selfbuild`)

Megacook builds itself from a plain request: one sentence in, and the service
makes a git worktree, has a sandboxed free-model worker write the change, runs
the tests, runs the pre-PR gates, commits, pushes the branch and opens a
**draft** pull request. It never merges, never pushes `main` and never needs a
megacook router config to run.

```
megacook selfbuild run "add a --json flag to the status command" \
    --repo . --pr-repo woozyrabbit123/megacook      # build one request now
megacook selfbuild submit "the plain request"       # queue it for the service
megacook selfbuild serve                            # the persistent loop
megacook selfbuild status                           # job checkpoints
```

`--help` on any subcommand lists every flag; all of them have working
defaults (see `BuildConfig` in `megacook/selfbuild/runner.py`).

## What happens to a request

| stage | what the service does | checkpoint written before the next stage |
|---|---|---|
| `queued` | the request is a job (id `sb-<sha1 of the normalised text>`) | `job.json` |
| `prepared` | `git worktree add worktrees/<id> -b selfbuild/<id> <base>` | `worktree`, `base_commit` |
| `built` | worker round in the worktree, then the test command | `rounds`, `attempts`, `changed_files`, `tests` |
| `gated` | `tests`, `gitleaks`, and the gpt-oss security gate on the diff | `gates` |
| `committed` | commit on `selfbuild/<id>` (never on `main`) | `commit` |
| `pushed` | `git push origin HEAD:refs/heads/selfbuild/<id>` | `pushed` |
| `done` | `gh pr create --draft --base <base-branch> --head <owner>:<branch>` | `pr_url` |

The checkpoint lives at `<state>/jobs/<id>.json` (default state:
`~/.local/state/megacook-selfbuild`). It is written atomically (temp file,
fsync, rename) at every transition and is the source of truth —
`megacook selfbuild status` reads it directly and nothing else.

## Why the service is persistent

`systemd/megacook-selfbuild.service` runs `megacook selfbuild serve` with
`Restart=always`, `WantedBy=default.target`, `WatchdogSec=180` and
`NotifyAccess=main`:

- **restart-safe** — a restarted process picks the `active` checkpoint and
  continues at the saved stage. A job killed after the push never re-runs the
  worker; a job whose PR exists re-reads it from `gh pr list` instead of
  opening a second one; the same request text is the same job id, so a
  re-submitted request is never built twice.
- **watchdog** — `READY=1` once, `WATCHDOG=1` from a background thread every
  15 s (so a long model call cannot trip the watchdog), `STOPPING=1` on
  SIGTERM. The same tick rewrites `<state>/service.heartbeat` with the UTC
  time — a cross-process liveness signal for anything that cannot read
  systemd's notify socket.
- **one instance** — `flock` on `<state>/service.lock`; a second service exits 0
  without touching anything.
- **inbox** — `submit` (or dropping a `*.request` file into `<state>/inbox/`)
  queues work; the service moves it `inbox/` → `active/` → `done/` or
  `parked/`.

## When it fails

A job never loops forever. It is **parked** with a readable reason in
`parked_reason` (and its request file moved to `parked/`) when:

- the worker changes nothing twice (`stuck_after`),
- the same failing test signature repeats (`stuck_after`) — the signature
  keys on the failing test ids, not the assertion values,
- the tests are not green after `max_rounds` worker attempts, with the failing
  test output fed back to the worker on each retry,
- a gate refuses the change (`gitleaks` hit, security-gate `block`),
- a gate binary is missing (`allow_missing_gates=False` fails closed),
- the worker cannot start (missing worker binary, missing `bwrap`, bad
  workdir — `WorkerError` is caught and parked, never escapes the loop),
- an OS error or subprocess timeout occurs,
- git or `gh` fails.

## The worker and the sandbox

`OpencodeCodeWorker` runs `opencode run --format json --auto --model
opencode/<id> <prompt>` on the Zen **free** models (`DEFAULT_MODELS` is the
free priority list from `megacook.opencode_workers`; an id that does not
start with `opencode/` or has a second slash is refused at construction, so a
metered `opencode-go/*` route can never be selected — note this check is
prefix-based, not membership in the live `opencode models` list). It fails
over along the list and stops rotating on a rate limit, because the free tier
is one per-IP bucket.

Every worker run is wrapped in `bwrap` (`megacook/selfbuild/sandbox.py`):

- `/` read-only, `$HOME` replaced by an empty tmpfs — `~/.ssh`,
  `~/.config/gh`, `~/.config/megacook/env` and the rest simply do not exist
  inside the sandbox,
- `/run` replaced by an empty tmpfs — the user D-Bus socket
  (`/run/user/<uid>/bus`), the system bus (`/run/dbus`) and systemd's runtime
  control paths do not exist, so `busctl --user` and `systemd-run --user`
  cannot be used to escape the sandbox.  The systemd-resolved directory is
  re-bound read-only when `/etc/resolv.conf` points into `/run` so DNS still
  works,
- only the job worktree bound read-write, plus a private `/tmp`,
- the `opencode` binary and its own `auth.json` re-bound read-only (that
  credential file is readable by the worker by design; keep it minimal),
- a clean environment (`PATH`, `HOME`, `TMPDIR`, `LANG` only),
- `--unshare-pid --unshare-ipc --unshare-uts --die-with-parent --new-session`.

Network stays available (the model API is remote). GitHub access is not
granted to the worker: commit, push and `gh pr create` run outside the
sandbox, after the tests and gates passed. `--no-sandbox` exists for tests and
debugging only.

`--worker-cmd "<command>"` runs any other worker (the prompt is its last
argument), sandboxed the same way. The test suite uses it as a scripted worker.

## Tests

`tests/test_selfbuild.py` drives the real loop against a throwaway git repo
and a bare `origin`: the checkpoint, `bwrap_argv`, a real sandbox probe (HOME
hidden, worktree writable), prompt/feedback, stuck detection, every gate,
resume from each stage, PR idempotence, the service loop, the systemd
notification datagram, the watchdog thread and the CLI.
