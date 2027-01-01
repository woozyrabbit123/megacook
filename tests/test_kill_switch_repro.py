"""A1-A5 reproduction tests for the remote-queue kill-switch / 503 hot-loop defect.

Clean checkout: woozyrabbit123/megacook main 1c87cb6.
Every test uses loopback ephemeral servers only (127.0.0.1, port 0), no external
network, no paid model and no persisted system state.
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook.remote_queue import (
    QueueClient, QueueHTTPServer, QueueStore, RemoteQueueWorker,
)


class Clock:
    def __init__(self, now=1_800_000_000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def make_store(path, clock=None, **caps):
    base = {"max_active": 8, "per_node": {"laptop": 4}, "per_worker": 2}
    base.update(caps)
    return QueueStore(path, caps=base, clock=clock or Clock(), lease_seconds=120.0)


class StubLLM:
    """Loopback /chat/completions stub recording every request timestamp."""

    def __init__(self, status=503, retry_after=None, on_call=None):
        self.status = status
        self.retry_after = retry_after
        self.on_call = on_call
        self.calls = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                if outer.on_call:
                    outer.on_call(body)
                outer.calls.append({"at": time.monotonic(), "body": body,
                                    "path": self.path})
                if outer.status == 200:
                    raw = json.dumps({
                        "id": "chatcmpl-stub", "object": "chat.completion",
                        "model": "openrouter/stub/free-model",
                        "choices": [{"index": 0, "message": {
                            "role": "assistant", "content": "done"}}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                    }).encode()
                else:
                    raw = json.dumps({"error": {"message": "upstream overloaded"}}).encode()
                self.send_response(outer.status)
                if outer.retry_after:
                    self.send_header("Retry-After", str(outer.retry_after))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


class Hub:
    def __init__(self, store):
        self.server = QueueHTTPServer(("127.0.0.1", 0), store, "test-token")
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]
        self.client = QueueClient(self.url, "test-token")

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def make_worker(client, llm_url):
    return RemoteQueueWorker(client, node="laptop", worker_id="w1",
                             llm_url=llm_url, poll_seconds=0.0, llm_timeout=2.0)


def run_bounded(worker, timeout=15.0, **kwargs):
    """Run worker.run() on a daemon thread so a broken hot loop cannot hang pytest."""
    out = {}

    def target():
        try:
            out["records"] = worker.run(**kwargs)
        except BaseException as exc:  # noqa: BLE001 - report any failure in the parent
            out["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), "worker.run did not finish within %.1fs" % timeout
    if "error" in out:
        raise out["error"]
    return out["records"]


@pytest.fixture
def no_switch(monkeypatch):
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)


def enqueue_two(store):
    return [store.enqueue("job %d" % i, job_id="kill-job-%d" % i)["job"]["id"]
            for i in (1, 2)]


def test_A1_switch_on_before_drain_all_pending_zero_attempts(monkeypatch, tmp_path):
    """A1: switch on before drain -> all jobs pending, attempts=0, no LLM calls."""
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    store = make_store(tmp_path / "queue.json")
    ids = enqueue_two(store)
    hub, llm = Hub(store), StubLLM(status=503)
    try:
        worker = make_worker(hub.client, llm.url)
        run_bounded(worker, drain=True, timeout=8.0)
        status = store.status()
        jobs = status["jobs"]
        assert status["counts"]["pending"] == 2, status["counts"]
        assert [j["attempts"] for j in jobs] == [0, 0], jobs
        assert [j["id"] for j in jobs] == ids
        assert len(llm.calls) == 0, "LLM called while kill switch active: %d" % len(llm.calls)
    finally:
        llm.close()
        hub.close()


def test_A2_switch_on_mid_job_pending_attempt_not_charged(monkeypatch, tmp_path):
    """A2: switch activated during in-flight job -> job pending, attempts=0."""
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    store = make_store(tmp_path / "queue.json")
    job_id = store.enqueue("mid-job switch")["job"]["id"]
    llm = StubLLM(status=503, on_call=lambda body: monkeypatch.setenv(
        "MEGACOOK_KILL_SWITCH", "1"))
    hub = Hub(store)
    try:
        worker = make_worker(hub.client, llm.url)
        worker.run_once()
        job = store.job(job_id)["job"]
        assert job["state"] == "pending", job["state"]
        assert job["attempts"] == 0, "in-flight attempt was charged: %s" % job["attempts"]
        assert len(llm.calls) == 1
    finally:
        llm.close()
        hub.close()


def test_A3_reboot_while_paused_no_claims(monkeypatch, tmp_path):
    """A3: pause persists across a reboot (fresh store/hub/worker, same state file)."""
    state_path = tmp_path / "queue.json"
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    store = make_store(state_path)
    enqueue_two(store)
    hub1, llm1 = Hub(store), StubLLM(status=503)
    try:
        run_bounded(make_worker(hub1.client, llm1.url), drain=True, timeout=8.0)
    finally:
        llm1.close()
        hub1.close()
    # Reboot: switch env gone, fresh store from the same state file, fresh worker.
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    store2 = make_store(state_path)
    hub2, llm2 = Hub(store2), StubLLM(status=200)
    try:
        run_bounded(make_worker(hub2.client, llm2.url), drain=True, timeout=8.0)
        status = store2.status()
        assert status["counts"]["pending"] == 2, status["counts"]
        assert [j["attempts"] for j in status["jobs"]] == [0, 0], status["jobs"]
        assert len(llm2.calls) == 0, "claims after reboot: %d" % len(llm2.calls)
    finally:
        llm2.close()
        hub2.close()


def test_A4_switch_cleared_each_job_completes_exactly_once(monkeypatch, tmp_path):
    """A4: after switch is cleared, each job completes exactly once (attempts=1)."""
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "1")
    store = make_store(tmp_path / "queue.json")
    enqueue_two(store)
    llm = StubLLM(status=503)
    hub = Hub(store)
    try:
        worker = make_worker(hub.client, llm.url)
        paused = worker.run_once()
        assert not paused.get("claimed"), "claimed while switch active"
        assert len(llm.calls) == 0
        llm.status = 200
        monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
        run_bounded(worker, drain=True, timeout=8.0)
        status = store.status()
        assert status["counts"]["done"] == 2, status["counts"]
        assert [j["attempts"] for j in status["jobs"]] == [1, 1], status["jobs"]
        assert len(llm.calls) == 2, "expected one LLM call per job, got %d" % len(llm.calls)
    finally:
        llm.close()
        hub.close()


def test_A5_sustained_503_bounded_backoff_no_hot_loop(monkeypatch, tmp_path):
    """A5: sustained 503 with Retry-After -> bounded backoff, no hot loop."""
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    store = make_store(tmp_path / "queue.json", clock=time.time)
    enqueue_two(store)
    llm = StubLLM(status=503, retry_after="1")
    hub = Hub(store)
    try:
        worker = make_worker(hub.client, llm.url)
        run_bounded(worker, drain=True, max_jobs=6, timeout=20.0)
        calls_by_prompt = {}
        for call in llm.calls:
            prompt = call["body"]["messages"][0]["content"]
            calls_by_prompt.setdefault(prompt, []).append(call["at"])
        assert len(llm.calls) == 6, "expected three attempts for each job"
        for times in calls_by_prompt.values():
            gaps = [later - earlier for earlier, later in zip(times, times[1:])]
            assert len(gaps) == 2
            assert min(gaps) >= 0.9, "hot loop on 503: gaps=%s" % [
                round(gap, 4) for gap in gaps
            ]
        status = store.status()
        assert all(j["attempts"] <= 3 for j in status["jobs"]), status["jobs"]
    finally:
        llm.close()
        hub.close()
