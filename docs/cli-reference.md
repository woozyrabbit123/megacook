# CLI reference: config checks and worker fleets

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
