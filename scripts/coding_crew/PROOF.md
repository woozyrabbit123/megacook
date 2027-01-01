# PROOF.md — evidence for task t_fc71f3ae (sandboxed coding crew)

All checks below were run on the rig on 2026-12-30 (UTC). Commands and their
actual output are quoted verbatim; raw artefacts live next to this file.

## 1. Container runtime: Docker is not installable here (so bubblewrap)

```
$ which docker podman nerdctl
(none)
$ apt-cache policy docker.io podman
docker.io  Candidate: 29.1.3-0ubuntu3~24.04.2  Installed: (none)
podman     Candidate: 4.9.3+ds1-1ubuntu0.2     Installed: (none)
$ sudo -n true
sudo: a password is required          (rc=1)
```

No daemon, no podman, and `apt install` cannot run without Zenith's sudo password.
The directive for these workers allows "**sandbox (bubblewrap or Docker)**", so the
crew uses **bubblewrap 0.9.0 + an unprivileged userns + a network namespace** with a
user-space allowlisted TCP bridge (`netbridge.py`/`netrelay.py`).  (rootlesskit +
slirp4netns were downloaded first as a possible dockerd substitute, but a rootless
dockerd still needs `newuidmap`/`newgidmap` from the uidmap package, which requires
root — superseded by the simpler, already-present bwrap.  Those binaries were moved
out of the crew tree; see `runs/` history.)

## 2. Sandbox isolation — one command inside the sandbox (`selftest.sh`)

Run A: allowlist = router only (`--allow 127.0.0.1:8787`); Run B adds `opencode.ai:443`.
Full output: `selftest-output.txt`.

```
=== A: allow router only ===
uid=0 gid=0 HOME=/sandbox
home entries:
absent /sandbox/.ssh
absent /sandbox/.hermes
absent /sandbox/.config/google-chrome
absent /sandbox/.local/share/google-chrome
absent /sandbox/.gnupg
absent /sandbox/.aws
absent /sandbox/.config/gh
host home entries: bigz-work
router_health=200
opencode_ai=000
chrome_cdp=000
example_com=000
loopback_ssh=000
loopback_arbiter=000
workdir write: ok ($HOME/bigz-work/openhands-crew/testwd)
outside write: landed in sandbox tmpfs (host sees nothing)
node=v26.8.2 opencode=1.19.6 goose= 1.64.0
=== B: allow router + opencode.ai ===
opencode_ai=200
chrome_cdp=000
example_com=000
loopback_ssh=000
loopback_arbiter=000
```

Host-side check after A: `ls ~/bigz-work/should_fail.txt` → "No such file or
directory" (the outside write only touched the sandbox's tmpfs); after B,
`cat testwd/sandbox_wrote.txt` → `hi` (workdir is shared read-write).

Interpretation: inside the sandbox
- `~/.ssh`, `~/.hermes`, browser profiles, `~/.gnupg`, `~/.aws`, `~/.config/gh`
  do not exist (private HOME per run);
- the real home shows only the bind-mounted workdir; Chrome CDP (127.0.0.1:9222),
  sshd (:22), the local model arbiter (:8743) and example.com are all **unreachable**;
- only the destinations in the allowlist answer: the local router :8787 and, in B,
  opencode.ai:443.

### The bridge is the boundary (cannot be talked around)

Even if a sandboxed process opens `/run/bridge.sock` directly and asks for a
non-allowlisted target, the host bridge refuses it (`testwd/denytest.py`, same
session):

```
127.0.0.1 9222 -> {"ok": false, "error": "not allowed"}
127.0.0.1 22   -> {"ok": false, "error": "not allowed"}
example.com 443 -> {"ok": false, "error": "not allowed"}
127.0.0.1 8787 -> connected/relayed
```

bridge.log from that run:

```
2026-12-30T05:55:52Z bridge up sock=.../bridge.sock allow=[('127.0.0.1', 8787), ('opencode.ai', 443)]
2026-12-30T05:55:52Z DENY 127.0.0.1:9222
2026-12-30T05:55:52Z DENY 127.0.0.1:22
2026-12-30T05:55:52Z DENY example.com:443
2026-12-30T05:55:52Z ALLOW 127.0.0.1:8787
```

## 3. Engines inside the sandbox

Versions: bubblewrap 0.9.0; node v26.8.2; opencode 1.19.6; goose 1.64.0;
OpenHands 1.16.0 CLI (`openhands` from PyPI, in a python 3.12 venv; needs
`authlib`, and `patch_openhands.py` for two CLI bugs — `prompt_cache_key` rejected
by the megacook router, and `extra_headers` never forwarded to litellm so the
`x-opencode-session` header OpenCode Go requires could not be set).

Smoke proofs (each ran inside `sandbox_run.py`, not on the bare host):
- `opencode run --auto --model opencode-go/deepseek-v4.1-flash` edited `note.txt`
  with the sentinel line `sandboxed-by-opencode` and replied `OC_SANDBOX_OK`; the
  bridge log for that run shows only `opencode.ai:443` / router traffic; the
  `auth.json` copy was removed after the run.
- `goose run --no-session` edited `note2.txt` (`sandboxed-by-goose`, `GOOSE_SANDBOX_OK`)
  against the local router; later switched to the OpenCode Go endpoint with
  `OPENAI_HOST=https://opencode.ai/zen/go` + `OPENAI_CUSTOM_HEADERS=x-opencode-session=…`
  (verified `GOOSE_GO_OK` in 2.5s).
- `openhands --headless --json --override-with-envs` wrote `oh.txt`
  (`hello-from-openhands`) and finished with rc=0 (27s outside, then PASS on the first
  eval task inside the sandbox, 66s).
- `crew.py run --parallel 2` on a scratch repo (goose + opencode): each job got its own
  git worktree and branch (`crew/s1`, `crew/s2`), both engines appended their sentinel
  line (`CREW_OK`, `CREW_OC_OK`), `done_check` rc=0, both commits landed — 10.7s and
  23.1s. `crew.py` defaults to `--parallel 5` (capped at 5).

## 4. Scoring on the Goal 9 scoreboard

12 hidden-grader tasks (`eval/tasks`, kinds a/f/x) × 3 engines (opencode, goose,
openhands) on the same model `deepseek-v4.1-flash`, each run sandboxed:
`eval/goal9-scoreboard.md` + `eval/goal9-results.jsonl`.  Every row carries its
`builder_meta` with the sandbox run id, allowed endpoints and log path.
