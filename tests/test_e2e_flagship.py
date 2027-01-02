"""Flagship end-to-end: router + autoscaler + batch + kill switch, offline.

One deterministic scenario over real loopback HTTP, using the conftest fake
free upstream (no external network, no spend, nothing sent anywhere):

1. The autoscaler sees the queued batch and scales workers up (applied, not
   dry-run), bounded by free quota.
2. A batch of jobs runs through the real router HTTP server to the fake
   free provider.
3. The kill switch is thrown mid-run: the batch pauses with finished work
   checkpointed, the router itself refuses further calls, and no further
   upstream call is made.
4. Paid spend stays exactly £0 throughout, and a paid/unknown model is
   refused by the £0 wall without reaching the upstream.
5. The switch is cleared, the batch resumes without redoing finished jobs,
   completes in order, and the autoscaler scales back down to the floor.
"""
import json
import threading
import urllib.error
import urllib.request

import pytest

from megacook import batch
from megacook.autoscaler import Autoscaler
from megacook.batch import BatchCallError, RouterBatchClient
from megacook.privacy import kill_switch_on
from megacook.router import Router
from megacook.server import make_server

JOBS = 6
KILL_AFTER = 2


class FakeAdapter:
    """In-memory worker pool the autoscaler drives (no subprocesses)."""

    def __init__(self, depth=0, current=1):
        self.depth = depth
        self.current = current
        self.changes = []

    def queue_depth(self):
        return self.depth

    def current_workers(self):
        return self.current

    def set_workers(self, n):
        self.changes.append(n)
        self.current = n


def _memory():
    return {"available_mb": 50000, "total_mb": 64000,
            "swap_total_mb": 1000, "swap_free_mb": 1000}


def _get_json(base, path):
    req = urllib.request.Request(base + path, headers={"Accept": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=5) as resp:
        assert resp.status == 200
        return json.loads(resp.read())


def test_flagship_batch_kill_switch_pause_and_resume(cfg, store, upstream, env, tmp_path):
    # One free provider only, with quota headroom so the scenario is about
    # the kill switch and scaling, not rate limits.
    for name, provider in cfg["providers"].items():
        provider["enabled"] = name == "groq"
        provider["rpm"] = 100000
        provider["daily"] = 100000
        for model in provider.get("models", []):
            assert model.get("free") is True  # the only lane is a free lane
            model["rpm"] = 100000
            model["daily"] = 100000
    cfg["autoscaler"]["dry_run"] = False
    cfg["autoscaler"]["requests_per_task"] = 1
    kill_switch = tmp_path / "kill-switch"
    assert cfg["security"]["kill_switch_path"] == str(kill_switch)
    assert not kill_switch_on(cfg)

    router = Router(cfg, store, transport=upstream.transport, env=env,
                    rand=lambda: 0.5, sleep=lambda s: None)
    server = make_server(router, port=0)
    thread = threading.Thread(target=server.serve_forever,
                              kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        # -- autoscaler scales up for the queued batch ---------------------
        adapter = FakeAdapter(depth=JOBS, current=1)
        scaler = Autoscaler(cfg, store, adapter, _memory, env, loadavg=lambda: 0.1)
        decision = None
        for _ in range(cfg["autoscaler"]["scale_up_cycles"]):
            decision = scaler.tick()
        assert decision["applied"] is True and decision["dry_run"] is False
        assert adapter.current == 3  # ceil(6 jobs / 2 tasks per worker)
        assert adapter.changes == [3]
        assert decision["quota_cap"] >= 3  # free quota affords the scale-up

        # -- batch runs; kill switch thrown after KILL_AFTER jobs ----------
        inp = tmp_path / "in.jsonl"
        inp.write_text("".join(
            json.dumps({"id": i, "text": f"job-{i}"}) + "\n" for i in range(JOBS)))
        prompt = tmp_path / "prompt.txt"
        prompt.write_text("Say {text}")
        out = tmp_path / "out.jsonl"
        client = RouterBatchClient(base, timeout=10)
        done = {"n": 0}

        def kill_mid_run(prompt_text, task_id):
            result = client(prompt_text, task_id)
            done["n"] += 1
            if done["n"] == KILL_AFTER:
                kill_switch.write_text("stop\n")
            return result

        summary = batch.run_records(
            inp, prompt, out, kill_mid_run, concurrency=1,
            kill_switch_check=lambda: kill_switch_on(cfg))
        assert summary["status"] == "paused"
        assert summary["pause_reason"] == "kill_switch"
        assert summary["completed"] == KILL_AFTER
        assert summary["pending"] == JOBS - KILL_AFTER
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        assert [r["status"] for r in rows] == (
            ["ok"] * KILL_AFTER + ["pending"] * (JOBS - KILL_AFTER))
        assert len(upstream.calls) == KILL_AFTER

        # -- while the switch is on, the router itself refuses -------------
        with pytest.raises(BatchCallError) as refused:
            client("Say job-x", "direct-while-killed")
        assert refused.value.is_kill_switch
        assert len(upstream.calls) == KILL_AFTER  # nothing reached upstream

        status = _get_json(base, "/v1/status")
        assert status["paid"]["spent_today_usd"] == 0
        assert status["paid"]["spent_lifetime_usd"] == 0
        # "current" is what the autoscaler observed at its last tick (before
        # applying the scale-up); "target" is where it drove the pool.
        assert status["workers"]["current"] == 1
        assert status["workers"]["target"] == 3
        assert status["workers"]["queue_depth"] == JOBS
        assert status["tokens"]["paid"]["requests"] == 0

        # -- clear the switch; resume finishes without redoing work --------
        kill_switch.unlink()
        assert not kill_switch_on(cfg)
        summary = batch.resume_batch(
            batch.default_state_dir(out), client, concurrency=1,
            kill_switch_check=lambda: kill_switch_on(cfg))
        assert summary["status"] == "complete"
        assert summary["completed"] == JOBS and summary["pending"] == 0
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        assert [r["id"] for r in rows] == list(range(JOBS))
        assert all(r["status"] == "ok" and r["result"] == "hello" for r in rows)
        free_ids = {m["id"] for m in cfg["providers"]["groq"]["models"]}
        assert all(r["model"] in free_ids for r in rows)
        # Exactly one upstream call per job across pause+resume: finished
        # jobs were checkpointed, not redone.
        assert len(upstream.calls) == JOBS
        assert all(c["provider"] == "groq" for c in upstream.calls)
        assert all(c["body"]["model"] in free_ids for c in upstream.calls)

        # -- £0 wall: a paid/unknown model never reaches the upstream ------
        paid_client = RouterBatchClient(base, model="paid-model", timeout=10)
        with pytest.raises(BatchCallError) as refused:
            paid_client("Say job-y", "direct-paid")
        assert refused.value.status == 400
        assert len(upstream.calls) == JOBS

        status = _get_json(base, "/v1/status")
        assert status["paid"]["spent_today_usd"] == 0
        assert status["paid"]["spent_lifetime_usd"] == 0
        assert status["paid"]["daily_usd"] == 0
        assert status["paid"]["lifetime_usd"] == 0

        # -- queue drained: autoscaler scales back to the floor ------------
        adapter.depth = 0
        for _ in range(cfg["autoscaler"]["scale_down_cycles"]):
            decision = scaler.tick()
        assert decision["applied"] is True
        assert adapter.current == cfg["autoscaler"]["min_workers"]
        assert adapter.changes == [3, cfg["autoscaler"]["min_workers"]]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
