"""Coverage-focused behavioural tests for megacook.remote_queue edge paths."""
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from megacook.remote_queue import (
    QueueClient, QueueClientError, QueueError, QueueHTTPServer, QueueStore,
    RemoteQueueWorker, handle_store_request, main as rq_main,
)


class Clock:
    def __init__(self, now=1_800_000_000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(tmp_path, clock):
    return QueueStore(tmp_path / "queue.json",
                      caps={"max_active": 8, "per_node": {"laptop": 4, "rig": 4},
                            "per_worker": 2},
                      clock=clock, lease_seconds=120.0)


@pytest.fixture
def hub(store):
    server = QueueHTTPServer(("127.0.0.1", 0), store, "tok-cov")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d" % server.server_address[1]
    yield url, QueueClient(url, "tok-cov")
    server.shutdown()
    server.server_close()


def llm_server(answer="finish the job", fail=False, delay=0.0,
               model="openrouter/test/model-x"):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            seen.append({"path": self.path, "body": body,
                         "auth": self.headers.get("Authorization")})
            if delay:
                time.sleep(delay)
            if fail:
                raw = b'{"error": {"message": "upstream boom"}}'
                self.send_response(500)
            else:
                raw = json.dumps({
                    "id": "chatcmpl-1", "object": "chat.completion", "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant",
                                                         "content": answer}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7},
                }).encode()
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen, "http://127.0.0.1:%d" % server.server_address[1]


def policy_llm_server(*, kill_switch=False, response_status=200, retry_after=None,
                      on_post=None):
    state = {"kill_switch": kill_switch}
    seen = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, status, body, headers=None):
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path != "/health":
                return self._send(404, {})
            self._send(200, {"status": "ok", "kill_switch": state["kill_switch"]})

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append(self.path)
            if on_post:
                on_post(state)
            if response_status == 200:
                self._send(200, {
                    "model": "openrouter/test/model-x",
                    "choices": [{"message": {"content": "done"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                })
                return
            body = {"error": {"code": "kill_switch" if state["kill_switch"] else "busy",
                              "message": "temporarily unavailable"}}
            headers = {"Retry-After": str(retry_after)} if retry_after is not None else {}
            self._send(response_status, body, headers)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, state, seen, "http://127.0.0.1:%d/v1" % server.server_address[1]


def raw_http(port, payload):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(payload)
        chunks = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
    head, _, body = b"".join(chunks).partition(b"\r\n\r\n")
    return head.decode("latin-1"), json.loads(body)


# -------------------------------------------------------------------- store
def test_store_field_validation_edges(store, tmp_path, clock):
    with pytest.raises(QueueError) as err:
        store.enqueue(123)
    assert "must be a string" in err.value.message

    job_id = store.enqueue("x", max_tokens=32, meta={"k": 1})["job"]["id"]
    full = store.job(job_id)["job"]
    assert full["max_tokens"] == 32 and full["meta"] == {"k": 1}
    for bad in (0, 100001):
        with pytest.raises(QueueError) as err:
            store.enqueue("x", max_tokens=bad)
        assert "max_tokens" in err.value.message
    with pytest.raises(QueueError) as err:
        store.enqueue("x", meta=["not", "a", "map"])
    assert "meta must be an object" in err.value.message

    lease = store.claim("laptop", "laptop-1")["job"]["lease_id"]
    result = store.abandon(lease, reason=None)
    assert result["requeued"] is True and result["state"] == "pending"
    assert store.job(job_id)["job"]["last_error"] == "abandoned"

    for bad_cap in ("oops", {"bad": 1}):
        with pytest.raises(QueueError) as err:
            store.claim("laptop", "laptop-1", cap=bad_cap)
        assert err.value.message == "cap must be an integer"
    with pytest.raises(QueueError) as err:
        store.claim("laptop", "laptop-1", accept_models="laptop")
    assert "accept_models" in err.value.message

    gated = QueueStore(tmp_path / "gated.json", clock=clock,
                       caps={"allowed_nodes": ["laptop"]})
    gated.enqueue("x")
    assert gated.claim("laptop", "laptop-1")["job"] is not None
    with pytest.raises(QueueError) as err:
        gated.claim("rig", "rig-1")
    assert err.value.code == "unknown_node" and err.value.http_status == 403


def test_bad_state_shape_is_an_internal_error(tmp_path, clock):
    path = tmp_path / "queue.json"
    store = QueueStore(path, clock=clock)
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="not a queue state file"):
        store.status()
    code, payload = handle_store_request(store, "GET", "/queue/status")
    assert code == 500 and payload["error"] == "internal_error"


def test_history_is_capped_at_limit(tmp_path, clock):
    store = QueueStore(tmp_path / "queue.json", clock=clock, max_attempts=20)
    job_id = store.enqueue("loop", max_attempts=20)["job"]["id"]
    for _ in range(12):
        lease = store.claim("laptop", "laptop-1")["job"]["lease_id"]
        store.abandon(lease, reason="retry")
    full = store.job(job_id)["job"]
    assert len(full["history"]) == 24
    assert all(e["event"] != "enqueued" for e in full["history"])


def test_stale_lease_operations_report_not_active(store, clock):
    store.enqueue("work")
    lease = store.claim("laptop", "laptop-1")["job"]["lease_id"]
    path = Path(store.path)
    state = json.loads(path.read_text(encoding="utf-8"))
    state["jobs"][0]["state"] = "done"
    path.write_text(json.dumps(state), encoding="utf-8")
    for call in (lambda: store.heartbeat(lease),
                 lambda: store.finish(lease, outcome="done", answer="late"),
                 lambda: store.abandon(lease, reason="late")):
        with pytest.raises(QueueError) as err:
            call()
        assert err.value.code == "lease_lost" and "not active" in err.value.message


def test_finish_validation_and_answer_truncation(store):
    store.enqueue("work")
    lease = store.claim("laptop", "laptop-1")["job"]["lease_id"]
    with pytest.raises(QueueError) as err:
        store.finish(lease, outcome="maybe")
    assert "outcome must be one of" in err.value.message
    big = "a" * (64 * 1024 + 10)
    store.finish(lease, outcome="done", answer=big)
    answer = store.status()["jobs"][0]
    assert answer["state"] == "done"
    full = store.job(answer["id"])["job"]
    assert full["result"]["answer"].endswith("\n[truncated by remote queue]")
    assert len(full["result"]["answer"]) == 64 * 1024 + len("\n[truncated by remote queue]")


def test_handle_store_request_rejects_non_object_body(store):
    code, payload = handle_store_request(store, "POST", "/queue/enqueue", ["x"])
    assert code == 400 and payload["message"] == "body must be a JSON object"


# --------------------------------------------------------------------- HTTP
def test_http_handler_content_length_and_json_errors(hub):
    url, _client = hub
    port = int(url.rsplit(":", 1)[1])
    base = ("POST /queue/enqueue HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Authorization: Bearer tok-cov\r\nConnection: close\r\n")

    head, payload = raw_http(port, (base + "Content-Length: abc\r\n\r\n").encode())
    assert " 400 " in head and payload["message"] == "bad Content-Length"

    head, payload = raw_http(
        port, (base + "Content-Length: %d\r\n\r\n" % (256 * 1024 + 1)).encode())
    assert " 400 " in head and payload["message"] == "bad Content-Length"

    head, payload = raw_http(
        port, (base + "Content-Type: application/json\r\nContent-Length: 5\r\n\r\n{oops").encode())
    assert " 400 " in head and payload["message"] == "body is not JSON"


def test_client_maps_non_json_http_errors_and_unreachable():
    class BadGateway(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            raw = b"plain upstream failure"
            self.send_response(502)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), BadGateway)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = QueueClient("http://127.0.0.1:%d" % server.server_address[1], "tok")
        with pytest.raises(QueueClientError) as err:
            client.status()
        assert err.value.status == 502
        assert str(err.value) == "plain upstream failure"
        assert err.value.payload == {"message": "plain upstream failure"}
    finally:
        server.shutdown()
        server.server_close()

    with pytest.raises(QueueClientError) as err:
        QueueClient("http://127.0.0.1:1", "tok").status()
    assert err.value.status == 0 and "queue unreachable" in str(err.value)


def test_client_claim_passes_accept_models(hub):
    _url, client = hub
    a = client.enqueue("for router", model="router/free")["job"]["id"]
    client.enqueue("for other", model="other/model")
    claim = client.claim("laptop", "laptop-1", accept_models=["router/free"])
    assert claim["job"]["id"] == a
    assert claim["job"]["meta"] == {} and claim["queue"]["leased"] == 1


# ------------------------------------------------------------------- worker
def test_worker_validates_llm_url_scheme():
    client = QueueClient("http://127.0.0.1:1", "tok")
    with pytest.raises(ValueError, match="http\\(s\\)"):
        RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                          llm_url="ftp://127.0.0.1/v1", model="auto")
    with pytest.raises(ValueError, match="http\\(s\\)"):
        RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                          llm_url="not-a-url", model="auto")


def test_worker_logs_events_and_sends_token_and_max_tokens(tmp_path, hub):
    _url, client = hub
    server, seen, llm_url = llm_server(answer="logged answer")
    lines = []
    try:
        client.enqueue("write it", max_tokens=64)
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url, llm_token="dummy-llm-token",
                                   model="auto", log=lines.append)
        records = worker.run(once=True)
        assert records[0]["outcome"] == "done"
        assert seen[0]["body"]["max_tokens"] == 64
        assert seen[0]["auth"] == "Bearer dummy-llm-token"
        events = [json.loads(line) for line in lines]
        assert [e["event"] for e in events] == ["claimed", "finished"]
        assert all("at" in e and e["job_id"] for e in events)
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("payload,expected", [
    ({"model": "m", "choices": []}, "no choices[0].message.content"),
    ({"model": "m", "choices": [{"message": {"content": ["a", "b"]}}]}, '["a", "b"]'),
])
def test_worker_bad_llm_response_shapes(tmp_path, hub, payload, expected):
    _url, client = hub

    class Odd(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            raw = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Odd)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        llm_url = "http://127.0.0.1:%d" % server.server_address[1]
        queued = client.enqueue("work")
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url, model="auto")
        record = worker.run(once=True)[0]
        if "choices[0]" in expected:
            assert record["outcome"] == "failed"
            assert expected in record["error"]
            assert client.job(queued["job"]["id"])["job"]["state"] == "pending"
        else:
            assert record["outcome"] == "done" and record["answer"] == expected
            assert client.job(queued["job"]["id"])["job"]["state"] == "done"
    finally:
        server.shutdown()
        server.server_close()


def test_worker_reports_llm_connection_failure(tmp_path, hub):
    _url, client = hub
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    client.enqueue("work")
    worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                               llm_url="http://127.0.0.1:%d" % port, model="auto",
                               llm_timeout=2.0)
    record = worker.run(once=True)[0]
    assert record["outcome"] == "failed" and "llm call failed" in record["error"]


def test_worker_run_drain_and_max_jobs(tmp_path, hub):
    _url, client = hub
    server, _seen, llm_url = llm_server(answer="ok")
    try:
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url, model="auto")
        empty = worker.run_once()
        assert empty == {"claimed": False, "reason": "empty", "scope": None}

        for i in range(2):
            client.enqueue("job %d" % i)
        first = worker.run(max_jobs=1)
        assert len(first) == 1 and first[0]["claimed"] is True
        assert client.status()["counts"]["pending"] == 1

        records = worker.run(drain=True)
        assert [r.get("claimed") for r in records] == [True, False]
        assert records[1]["reason"] == "empty"
        assert client.status()["counts"]["done"] == 2
    finally:
        server.shutdown()
        server.server_close()


def test_worker_poll_loop_sleeps_then_stops_at_max_jobs(hub):
    _url, client = hub
    server, _seen, llm_url = llm_server(answer="ok")
    try:
        queued = client.enqueue("one")
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url, model="auto",
                                   poll_seconds=0.01)
        real_claim = client.claim
        sequence = [{"job": None, "reason": "empty"}]

        calls = {"n": 0}

        def fake_claim(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return sequence[0]
            return real_claim(*args, **kwargs)

        client.claim = fake_claim
        records = worker.run(max_jobs=1)
        assert [r.get("claimed") for r in records] == [False, True]
        assert records[1]["job_id"] == queued["job"]["id"]
    finally:
        server.shutdown()
        server.server_close()


def test_a1_kill_switch_before_drain_leaves_all_jobs_pending_without_attempts(hub):
    _url, client = hub
    llm, _state, calls, llm_url = policy_llm_server(kill_switch=True)
    try:
        ids = [client.enqueue("job %d" % n)["job"]["id"] for n in range(3)]
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url)
        records = worker.run(drain=True)
        assert records == [{"claimed": False, "reason": "kill_switch", "scope": None}]
        assert calls == []
        for job_id in ids:
            job = client.job(job_id)["job"]
            assert job["state"] == "pending" and job["attempts"] == 0
    finally:
        llm.shutdown()
        llm.server_close()


def test_a2_kill_switch_mid_job_refunds_the_claimed_attempt(hub):
    _url, client = hub

    def enable_switch(state):
        state["kill_switch"] = True

    llm, _state, calls, llm_url = policy_llm_server(on_post=enable_switch,
                                                     response_status=503)
    try:
        job_id = client.enqueue("in flight")["job"]["id"]
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url)
        record = worker.run_once()
        job = client.job(job_id)["job"]
        assert record["outcome"] == "paused"
        assert job["state"] == "pending" and job["attempts"] == 0
        assert client.status()["paused"] is True
        assert calls == ["/v1/chat/completions"]
    finally:
        llm.shutdown()
        llm.server_close()


def test_attempt_refund_is_capped_per_job(store):
    job_id = store.enqueue("refund cap")["job"]["id"]
    first = store.claim("laptop", "laptop-1")["job"]
    store.pause("kill_switch", lease_id=first["lease_id"])
    assert store.job(job_id)["job"]["attempts"] == 0

    store.resume()
    second = store.claim("laptop", "laptop-1")["job"]
    store.pause("kill_switch", lease_id=second["lease_id"])
    job = store.job(job_id)["job"]
    assert job["state"] == "pending" and job["attempts"] == 1
    assert job["attempt_refunds"] == 1


def test_a3_queue_pause_persists_across_worker_restart(hub, store, clock):
    _url, client = hub
    llm, _state, calls, llm_url = policy_llm_server(kill_switch=True)
    try:
        job_id = client.enqueue("survive restart")["job"]["id"]
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url)
        worker.run_once()
        restarted_store = QueueStore(store.path, clock=clock)
        assert restarted_store.status()["paused"] is True
        assert client.job(job_id)["job"]["state"] == "pending"
        assert client.status()["paused"] is True
        restarted = QueueHTTPServer(("127.0.0.1", 0), restarted_store, "tok")
        threading.Thread(target=restarted.serve_forever, daemon=True).start()
        restarted_url = "http://127.0.0.1:%d" % restarted.server_address[1]
        restarted_worker = RemoteQueueWorker(QueueClient(restarted_url, "tok"),
                                             node="laptop", worker_id="laptop-2",
                                             llm_url=llm_url)
        record = restarted_worker.run_once()
        assert record["reason"] == "kill_switch"
        assert restarted_store.status()["counts"]["leased"] == 0
        assert calls == []
        restarted.shutdown()
        restarted.server_close()
    finally:
        llm.shutdown()
        llm.server_close()


def test_a4_clearing_switch_completes_each_job_once(hub):
    _url, client = hub
    llm, state, calls, llm_url = policy_llm_server(kill_switch=True)
    try:
        ids = [client.enqueue("job %d" % n)["job"]["id"] for n in range(3)]
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url)
        worker.run(drain=True)
        state["kill_switch"] = False
        records = worker.run(drain=True)
        assert sum(record.get("outcome") == "done" for record in records) == 3
        assert calls == ["/v1/chat/completions"] * 3
        for job_id in ids:
            job = client.job(job_id)["job"]
            assert job["state"] == "done" and job["attempts"] == 1
    finally:
        llm.shutdown()
        llm.server_close()


def test_a5_sustained_503_uses_bounded_backoff_and_retry_after(hub, clock, monkeypatch):
    _url, client = hub
    llm, _state, calls, llm_url = policy_llm_server(response_status=503, retry_after=1)
    try:
        client.enqueue("retry carefully", max_attempts=20)
        sleeps = []

        def fake_sleep(seconds):
            sleeps.append(seconds)
            clock.advance(seconds)

        started = clock.now
        monkeypatch.setattr("megacook.remote_queue.time.sleep", fake_sleep)
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url, poll_seconds=0.01)
        records = worker.run(max_jobs=5)
        failures = [record for record in records if record.get("claimed")]
        assert len(failures) == 5 and all(record["outcome"] == "failed" for record in failures)
        assert len(calls) == 5
        assert sleeps == [1, 2, 4, 8]
        assert clock.now - started == sum(sleeps)
        assert all(0 < seconds <= 300 for seconds in sleeps)
    finally:
        llm.shutdown()
        llm.server_close()


def test_worker_finish_and_abandon_failures(tmp_path, hub):
    _url, client = hub

    class Wrapper:
        def __init__(self, real, finish_exc=None, abandon_exc=None):
            self._real = real
            self._finish_exc = finish_exc
            self._abandon_exc = abandon_exc

        def __getattr__(self, name):
            return getattr(self._real, name)

        def finish(self, *args, **kwargs):
            if self._finish_exc is not None:
                raise self._finish_exc
            return self._real.finish(*args, **kwargs)

        def abandon(self, *args, **kwargs):
            if self._abandon_exc is not None:
                raise self._abandon_exc
            return self._real.abandon(*args, **kwargs)

    server, _seen, llm_url = llm_server(answer="ok")
    try:
        client.enqueue("work")
        worker = RemoteQueueWorker(Wrapper(client, finish_exc=QueueClientError(500, "boom")),
                                   node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url, model="auto")
        record = worker.run(once=True)[0]
        assert record["outcome"] == "finish_failed"
        assert record["error"] == "finish: boom"

        client.enqueue("work two")
        worker = RemoteQueueWorker(Wrapper(client, finish_exc=QueueClientError(409, "gone")),
                                   node="laptop", worker_id="laptop-2",
                                   llm_url=llm_url, model="auto")
        record = worker.run(once=True)[0]
        assert record["outcome"] == "lease_lost" and "finish: gone" in record["error"]
    finally:
        server.shutdown()
        server.server_close()

    failing, _seen, bad_llm = llm_server(fail=True)
    try:
        client.enqueue("work three")
        worker = RemoteQueueWorker(
            Wrapper(client, abandon_exc=QueueClientError(409, "abandon gone")),
            node="laptop", worker_id="laptop-3", llm_url=bad_llm, model="auto")
        record = worker.run(once=True)[0]
        assert record["outcome"] == "failed"
        assert "abandon: abandon gone" in record["error"]
    finally:
        failing.shutdown()
        failing.server_close()


def test_worker_heartbeat_counts_beats(tmp_path):
    store = QueueStore(tmp_path / "q.json",
                       caps={"max_active": 4, "per_node": {"laptop": 2}},
                       lease_seconds=3.0)
    server = QueueHTTPServer(("127.0.0.1", 0), store, "tok")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    llm, _seen, llm_url = llm_server(answer="slow ok", delay=1.3)
    try:
        url = "http://127.0.0.1:%d" % server.server_address[1]
        client = QueueClient(url, "tok")
        client.enqueue("slow job")
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url, model="auto")
        record = worker.run(once=True)[0]
        assert record["outcome"] == "done"
        assert record["heartbeat_beats"] >= 1
    finally:
        llm.shutdown()
        llm.server_close()
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------- CLI
def test_serve_with_listener_flag_configures_caps_and_token_file(tmp_path, capsys, monkeypatch):
    holder = {}
    original = QueueHTTPServer

    class Capturing(original):
        def serve_forever(self, *args, **kwargs):
            holder["server"] = self
            holder["thread_id"] = threading.get_ident()
            self.server_close()

    monkeypatch.setattr("megacook.remote_queue.QueueHTTPServer", Capturing)
    token_file = tmp_path / "token"
    token_file.write_text("file-token\n", encoding="utf-8")
    state = tmp_path / "queue.json"
    rc = rq_main(["serve", "--state", str(state), "--enable-listener", "--port", "0",
                  "--token-file", str(token_file), "--max-active", "3",
                  "--per-node", "laptop=2", "--default-per-node", "1",
                  "--per-worker", "2", "--allowed-node", "laptop",
                  "--lease-seconds", "30", "--max-attempts", "4"])
    assert rc == 0
    server = holder["server"]
    assert server.token == "file-token"
    assert server.store.caps["max_active"] == 3
    assert server.store.caps["per_node"] == {"laptop": 2}
    assert server.store.caps["default_per_node"] == 1
    assert server.store.caps["per_worker"] == 2
    assert server.store.caps["allowed_nodes"] == ["laptop"]
    assert server.store.lease_seconds == 30.0 and server.store.max_attempts == 4
    assert server.store.status()["counts"]["total"] == 0
    err = capsys.readouterr().err
    assert "megacook remote queue on 127.0.0.1:0" in err and "caps=" in err

    with pytest.raises(SystemExit) as exc:
        rq_main(["serve", "--state", str(tmp_path / "bad.json"), "--enable-listener",
                 "--per-node", "laptop"])
    assert "NODE=COUNT" in str(exc.value)


def test_submit_prompt_file_json_and_missing_prompt(tmp_path, hub, capsys):
    url, client = hub
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("line one\nline two\n", encoding="utf-8")
    rc = rq_main(["submit", "--url", url, "--token", "tok-cov",
                  "--prompt-file", str(prompt), "--id", "j-file", "--kind", "document",
                  "--model", "router/free", "--max-attempts", "2",
                  "--max-tokens", "128", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["duplicate"] is False and out["job"]["id"] == "j-file"
    full = client.job("j-file")["job"]
    assert full["prompt"] == "line one\nline two\n"
    assert full["kind"] == "document" and full["model"] == "router/free"
    assert full["max_attempts"] == 2 and full["max_tokens"] == 128

    with pytest.raises(SystemExit) as exc:
        rq_main(["submit", "--url", url, "--token", "tok-cov"])
    assert "prompt" in str(exc.value)


def test_status_human_and_job_cli(hub, capsys):
    url, client = hub
    first = client.enqueue("one", kind="document")["job"]["id"]
    client.enqueue("two")
    client.claim("laptop", "laptop-1")
    assert rq_main(["status", "--url", url, "--token", "tok-cov"]) == 0
    out = capsys.readouterr().out
    assert "pending=1 leased=1 done=0 failed=0 total=2" in out
    assert "caps global=8" in out and "per_worker=2" in out
    assert "lease_node=laptop" in out
    assert first in out

    assert rq_main(["job", "--url", url, "--token", "tok-cov", first]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is True and data["job"]["id"] == first
    assert data["job"]["prompt"] == "one"


def test_work_cli_done_failed_empty_and_json(tmp_path, hub, capsys):
    url, client = hub
    server, seen, llm_url = llm_server(answer="cli answer")
    try:
        client.enqueue("cli job")
        base = ["work", "--url", url, "--token", "tok-cov", "--node", "laptop",
                "--llm-url", llm_url, "--llm-token", "dummy-llm", "--once"]
        assert rq_main(base) == 0
        captured = capsys.readouterr()
        assert "outcome=done" in captured.out
        assert '"event": "claimed"' in captured.err
        assert '"event": "finished"' in captured.err
        assert seen[0]["auth"] == "Bearer dummy-llm"

        assert rq_main(base) == 0
        assert capsys.readouterr().out.strip() == "no job (empty)"

        client.enqueue("json job")
        assert rq_main(base + ["--json"]) == 0
        records = json.loads(capsys.readouterr().out)
        assert len(records) == 1 and records[0]["outcome"] == "done"
    finally:
        server.shutdown()
        server.server_close()

    failing, _seen, bad_llm = llm_server(fail=True)
    try:
        client.enqueue("will fail")
        rc = rq_main(["work", "--url", url, "--token", "tok-cov", "--node", "laptop",
                      "--llm-url", bad_llm, "--once"])
        assert rc == 1
        assert "outcome=failed" in capsys.readouterr().out
    finally:
        failing.shutdown()
        failing.server_close()


def test_main_reports_unreachable_queue(capsys):
    rc = rq_main(["status", "--url", "http://127.0.0.1:1", "--token", "tok"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "remote-queue: queue unreachable" in err
    assert "HTTP" not in err
