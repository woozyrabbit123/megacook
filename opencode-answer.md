Files changed: none (inspected existing slice; already implements requested node registry/join/leave/status/docs/tests in this worktree).

Tests (requested): `cd /home/big-zenith/bigz-work/wt-z0-node && env -u PYTHONPATH ~/bigz-work/megacook-fork/.venv/bin/python -m pytest -q` — not runnable here (requested venv python missing; `pytest` not installed on system). Before/after full-suite count unavailable.
Verification run: `python3 -m py_compile megacook/server.py megacook/store.py megacook/cli.py megacook/config.py megacook/router.py tests/test_nodes.py` (pass). Node-slice smoke script (same scenarios as `tests/test_nodes.py`: register/list/heartbeat/stale/delete, bad/missing token refused, disabled-without-token refused, `/v1/status` nodes summary, `node join --once`, heartbeat loop with injected sleep): 9 scenario groups passed.

Operator commands:
- Router config: set `[nodes] join_token = "<secret>"` (and optional `stale_after_seconds = 90`) in megacook config; reload/restart router.
- Join (one heartbeat): `export MEGACOOK_NODE_JOIN_TOKEN="<secret>" && megacook node join http://<router>:8787 --name "$(hostname)" --once`
- Join (heartbeat loop): `export MEGACOOK_NODE_JOIN_TOKEN="<secret>" && megacook node join http://<router>:8787 --name "$(hostname)" --interval 30`
- Leave: `megacook node leave http://<router>:8787 <node_id> --token "<secret>" --node-token "<node_token>"`
- Inspect: `curl -s http://127.0.0.1:8787/v1/nodes` (or `/v1/status`)

Not built yet: no remote job dispatch/execution to nodes (registry+heartbeat only), no autoscaler scheduling onto nodes, no node-auth mTLS, no automatic node removal policy beyond stale marking. Also could not `git add/commit` here because this worktree’s `.git` metadata is missing/broken (`gitdir` points to absent path).