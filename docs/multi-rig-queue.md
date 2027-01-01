# Shared queue across rigs (`megacook remote-queue`)

A single machine should not be the only place megacook work can run. When
Sentinel's laptop or the Oracle standby box has free capacity, they should
claim the same jobs as the rig — not a copy of the queue.

`megacook.remote_queue` is the smallest thing that does that: one tiny stdlib
HTTP service owns the queue, and workers on any rig claim, heartbeat and
finish jobs over it.

It is plumbing, not an agent: the queue names nodes and workers
(`laptop`, `oracle-micro`, `laptop-1`), never a persona. The roster rule
stands — three agents only (Jarvis Calls, Sentinel, Big Z); the Oracle box is
a failover body for Jarvis, not a fourth agent.

## What is homed where (one working layout)

| machine | what lives there |
|---|---|
| main rig | megacook router (`:8787`), autoscaler, opencode pool, postgres-free quota store; Big Z |
| Sentinel's laptop | a `remote-queue work` worker (one-shot or loop) calling its own `:8787` router; Sentinel |
| Oracle standby box (`bigz-standby-micro`) | **proposed, pending explicit operator approval** — the queue service, either standalone or hosted inside the existing standby gateway behind the already-public `:8080` + bearer token (it is the only node reachable from all three); optionally a `work` worker calling the gateway's free models |

## Listener is off by default (pending operator approval)

The queue's HTTP listener is **not enabled by default**. `serve` refuses to
bind unless `--enable-listener` is passed, and exposing the queue on any
listener — standalone or inside an already-public gateway — requires the
explicit approval of the operator (Zenith) first. Do not enable it silently.

The queue hub has to be reachable from every worker. On the home LAN the
laptop and the rig see each other, but the Oracle box can only be dialled
outbound to, so the Oracle box is the one node that can host the shared
endpoint. Any always-reachable host works — `serve` is standalone.

## Running it

```
megacook remote-queue serve --enable-listener \
    --state ~/.local/state/megacook/remote-queue.json \
    --port 8789 --token-file ~/.config/megacook/queue.token \
    --max-active 4 --per-node laptop=2 --per-node oracle-micro=2 --per-node rig=2 \
    --per-worker 1 --allowed-node rig --allowed-node laptop --allowed-node oracle-micro

megacook remote-queue submit --url http://HUB:8789 --token-file queue.token "the job"
megacook remote-queue status --url http://HUB:8789 --token-file queue.token
megacook remote-queue job  --url http://HUB:8789 --token-file queue.token <job-id>

megacook remote-queue work --url http://HUB:8789 --token-file queue.token \
    --node laptop --worker-id laptop-1 \
    --llm-url http://127.0.0.1:8787/v1 --model auto --once
```

`--enable-listener` is deliberately required: running `serve` without it exits
with status 2 and an explanation, so a listener can never come up by accident.
Give that approval only when the operator has explicitly said yes.

The module is stdlib-only and runs on Python 3.10+, so the same single file
can be copied to a minimal box and run directly:

```
python3 remote_queue.py serve --enable-listener --state queue.json --port 8789 --token-file tok
python3 remote_queue.py work  --url http://HUB:8789 --token-file tok \
    --node oracle-micro --worker-id micro-1 --llm-url http://127.0.0.1:8080/v1 \
    --llm-token-file gateway.token --once
```

`work` sends each job's `prompt` as one `user` message to an
OpenAI-compatible `/chat/completions` endpoint, records the answer, the
model and provider the endpoint reported, prompt/completion tokens, the
duration, and writes `<out-dir>/<job-id>.json` when `--out-dir` is given.
By default `--llm-url` must be loopback (`127.0.0.1`, `localhost`, `::1`);
posting prompt text to a non-loopback endpoint requires `--allow-remote-llm`
and the operator's explicit approval.
`--once` makes one claim attempt; `--drain` exits when the queue is empty;
`--max-jobs N` stops after N finished jobs; no flag loops until killed.
Jobs carry `model` and `max_tokens` hints that override the worker's defaults.
Workers check `MEGACOOK_KILL_SWITCH` and the router's `/health` before claiming.
If either reports the kill switch active, the shared queue pauses durably
without charging attempts; clearing it lets the worker resume. A kill-switch
activated during an in-flight call releases that job and refunds at most one
attempt for its lifetime. Other 429 and 503 model errors use persisted
exponential backoff, honoring `Retry-After` up to five minutes.

## HTTP API

All endpoints speak JSON. The token is `Authorization: Bearer <token>` when
the service is started with a token (recommended; `--token-file` keeps it out
of argv and shell history).

| method | path | body / query | answer |
|---|---|---|---|
| GET | `/queue/status` | — | counts, active leases, caps, pause state and job list (no prompt/answer text) |
| GET | `/queue/job` | `?id=<job>` | full record incl. prompt, answer and history |
| POST | `/queue/enqueue` | `{prompt, id?, kind?, model?, max_tokens?, max_attempts?, meta?}` | `{ok, job, duplicate}` (201) |
| POST | `/queue/claim` | `{node, worker_id, cap?, accept_models?}` | `{job: {...lease_id, lease_seconds, ...}}` or `{job: null, reason: "empty"\|"no_matching_job"\|"at_cap"\|"paused"\|"retry_backoff", scope, retry_after}` |
| POST | `/queue/heartbeat` | `{lease_id}` | `{ok, lease_until, lease_seconds, heartbeats}` |
| POST | `/queue/finish` | `{lease_id, outcome, answer?, model?, provider?, tokens_in?, tokens_out?, duration_s?, error?}` | `{ok, id, state}` |
| POST | `/queue/abandon` | `{lease_id, reason?, retry_after?}` | `{ok, id, requeued, state}` |
| POST | `/queue/pause` | `{reason?, lease_id?}` | Persistently pauses claims; an optional active lease is returned to pending |
| POST | `/queue/resume` | `{}` | Clears the persistent pause |

Errors are `{"ok": false, "error": "<code>", "message": "..."}` with the
matching HTTP status. A lost lease is always HTTP 409 `lease_lost` (unknown
lease, already finished/abandoned, or expired).

## Lease rules

* A claim moves the oldest claimable `pending` job to `leased`, increments
  `attempts` and returns a lease id valid for `--lease-seconds` (default 120 s).
* A job may carry a `model` hint. A worker that passes `accept_models` (CLI
  `--accept-model`, repeatable) only claims jobs whose hint is empty or listed;
  if only non-matching jobs remain the answer is `no_matching_job`, not a
  lease. This keeps a worker on one endpoint from taking a job meant for
  another model.
* The worker heartbeats on its own thread every `lease_seconds / 3`. If the
  lease ran out the heartbeat gets 409 and the worker **discards its answer**
  instead of reporting a result.
* Any request first reaps expired leases: the job goes back to `pending`
  until `attempts >= max_attempts` (default 3), after which it is `failed`
  with `error = "lease_expired"`. A dead worker therefore loses at most one
  attempt, never the job.
* `finish` after the lease expired is refused with 409 — the job is already
  back in the queue and will be (or was) given to someone else.
* `abandon` gives an active lease back immediately (requeue, or `failed` once
  attempts are spent). The worker calls it when the model call fails. A retry
  delay is stored with the job and bounded to five minutes. An
  abandon after the lease expired is refused with 409 too.
* 429 and 503 model errors use exponential backoff, with `Retry-After` as a
  minimum delay. A `kill_switch` 503 pauses the queue and returns the in-flight
  job to pending; its attempt can be refunded only once per job.
* Expiry uses a monotonic timestamp: `now` is clamped to the last time the
  queue saw (`max(now, last_seen)`), so a wall-clock step backwards cannot make
  an expired lease look live again.

## Cap rules

Caps are checked on `claim` and are a normal answer, never an error:

* `max_active` — global active leases across all nodes (default 4)
* `per_node[node]` — active leases per node, e.g. how many jobs a rig may run
  at once (`default_per_node`, default 2)
* `per_worker` — active leases per `(node, worker_id)`, further limited by the
  worker's own `cap` argument (a worker that runs one job at a time claims
  with `cap: 1`)

If a node is not in `allowed_nodes` (when set) the claim is refused with 403
`unknown_node`, so a typo cannot silently create a new rig identity.

## Hosting behind an existing HTTP front door

**Proposed, pending explicit operator approval** — do not wire this into an
existing public listener (e.g. the Oracle standby gateway) until Zenith has
said yes. A machine that already has an authenticated public listener does not
need a second open port once that approval exists. Import the module and route `/queue/*` to it:

```python
import remote_queue

store = remote_queue.QueueStore(
    "/home/bigz-standby/.local/state/bigz/remote-queue/queue.json",
    caps={"max_active": 4, "per_node": {"laptop": 2, "oracle-micro": 2, "rig": 2},
          "per_worker": 1, "allowed_nodes": ["rig", "laptop", "oracle-micro"]},
    lease_seconds=120.0)

# after your own bearer-token check for /queue/*:
code, payload = remote_queue.handle_store_request(store, method, self.path, body)
```

`handle_store_request` accepts the full `/queue/...` path (or the bare
`/status`, `/claim`, ... suffix) and returns `(http_status, json_payload)`.
The queue endpoints there use their own queue token, separate from the
gateway's model token, so a worker on another machine only holds queue rights.
The state file is plain JSON guarded by a sidecar `flock`; both the state file
and its `.lock` sidecar are created 0600 (the temp file is opened 0600 before
`os.replace`, so there is no 0664 window while prompts/answers are stored).
Back it up like any other state file and never commit it or any token.

## Security notes

* Free-only by construction: the queue never talks to a model itself; the
  worker only calls the endpoint it is pointed at (the rig router enforces its
  free-only allowlist, the standby gateway refuses paid ids with 403).
* Prompts and answers are stored in the state file and retrievable by any
  holder of the queue token. Do not put secrets in job prompts.
* The state file and its lock are mode 0600. Corrupt state answers a JSON 500
  (`internal_error`) instead of dropping the connection.
* The answer is capped at 64 KiB and the prompt at 32 KiB; requests over that
  are rejected (prompt) or truncated (answer).
* No paid provider, no spend: the queue carries no credentials, only the
  worker's own model endpoint token.
