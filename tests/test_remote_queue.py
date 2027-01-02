import json
import os
import stat
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook.remote_queue import (
    LlmWallClockTimeout, QueueClient, QueueClientError, QueueError,
    QueueHTTPServer, QueueStore, RemoteQueueWorker, handle_store_request,
    main as rq_main,
)


class Clock:
    def __init__(self, now=1_800_000_000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def make_store(tmp_path, clock=None, **caps):
    base = {"max_active": 8, "per_node": {"laptop": 4, "rig": 4, "oracle-micro": 2},
            "per_worker": 2}
    base.update(caps)
    return QueueStore(tmp_path / "queue.json", caps=base, clock=clock or Clock())


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(tmp_path, clock):
    return QueueStore(tmp_path / "queue.json",
                      caps={"max_active": 8, "per_node": {"laptop": 4, "rig": 4,
                                                          "oracle-micro": 2},
                            "per_worker": 2},
                      clock=clock, lease_seconds=120.0)


@pytest.fixture
def hub(store):
    server = QueueHTTPServer(("127.0.0.1", 0), store, "s3cret-queue-token")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = "http://127.0.0.1:%d" % server.server_address[1]
    yield url, QueueClient(url, "s3cret-queue-token")
    server.shutdown()
    server.server_close()


def llm_server(answer="finish the job", fail=False, delay=0.0,
               model="openrouter/test/model-x", prompt_tokens=11, completion_tokens=7):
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
                    "usage": {"prompt_tokens": prompt_tokens,
                              "completion_tokens": completion_tokens,
                              "total_tokens": prompt_tokens + completion_tokens},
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


# ------------------------------------------------------------------ store
def test_enqueue_claim_finish_roundtrip(store):
    added = store.enqueue("summarise the outage notes", kind="document")
    job_id = added["job"]["id"]
    assert added["job"]["state"] == "pending"

    claim = store.claim("laptop", "laptop-1")
    job = claim["job"]
    assert job["id"] == job_id and job["prompt"] == "summarise the outage notes"
    assert job["attempts"] == 1 and job["lease_id"] and job["lease_seconds"] == 120.0
    assert claim["queue"]["leased"] == 1 and claim["queue"]["pending"] == 0

    done = store.finish(job["lease_id"], outcome="done", answer="notes ok",
                        model="openrouter/test/model-x", provider="openrouter",
                        tokens_in=11, tokens_out=7, duration_s=4)
    assert done == {"ok": True, "id": job_id, "state": "done"}

    status = store.status()
    assert status["counts"]["done"] == 1 and status["counts"]["leased"] == 0
    full = store.job(job_id)["job"]
    assert full["result"]["answer"] == "notes ok"
    assert full["result"]["tokens_in"] == 11 and full["result"]["tokens_out"] == 7
    assert full["result"]["node"] == "laptop" and full["result"]["worker_id"] == "laptop-1"
    assert [e["event"] for e in full["history"]] == ["enqueued", "claimed", "finished"]


def test_duplicate_job_id_is_idempotent(store):
    first = store.enqueue("one", job_id="j-fixed")
    second = store.enqueue("two", job_id="j-fixed")
    assert first["duplicate"] is False and second["duplicate"] is True
    assert store.status()["counts"]["total"] == 1


def test_claim_empty_queue_reports_reason(store):
    claim = store.claim("laptop", "laptop-1")
    assert claim["job"] is None and claim["reason"] == "empty"


def test_enqueue_validation(store):
    with pytest.raises(QueueError) as err:
        store.enqueue("")
    assert err.value.code == "bad_request"
    with pytest.raises(QueueError):
        store.enqueue("x", max_attempts=0)
    with pytest.raises(QueueError) as err:
        store.enqueue("x" * (40 * 1024))
    assert err.value.code == "bad_request"


def test_heartbeat_extends_lease_and_rejects_unknown(store, clock):
    job_id = store.enqueue("work")["job"]["id"]
    lease = store.claim("laptop", "laptop-1")["job"]["lease_id"]
    before = store.job(job_id)["job"]["lease"]["lease_until_ts"]
    clock.advance(60)
    beat = store.heartbeat(lease)
    assert beat["ok"] is True and beat["heartbeats"] == 1
    after = store.job(job_id)["job"]["lease"]["lease_until_ts"]
    assert after == pytest.approx(before + 60)
    with pytest.raises(QueueError) as err:
        store.heartbeat("l-nope")
    assert err.value.code == "lease_lost" and err.value.http_status == 409


def test_expired_lease_is_requeued_and_claimable_by_another_node(store, clock):
    job_id = store.enqueue("work")["job"]["id"]
    assert store.claim("laptop", "laptop-1")["job"]["id"] == job_id
    clock.advance(121)
    claim = store.claim("oracle-micro", "micro-1")
    assert claim["job"]["id"] == job_id and claim["job"]["attempts"] == 2
    history = store.job(job_id)["job"]["history"]
    assert any(e["event"] == "lease_expired" for e in history)


def test_expired_lease_fails_when_attempts_are_spent(tmp_path, clock):
    store = QueueStore(tmp_path / "q.json", clock=clock, lease_seconds=30.0,
                       max_attempts=2)
    job_id = store.enqueue("fragile")["job"]["id"]
    store.claim("laptop", "laptop-1")
    clock.advance(31)
    store.claim("laptop", "laptop-1")
    clock.advance(31)
    status = store.status()
    assert status["counts"]["failed"] == 1 and status["counts"]["leased"] == 0
    full = store.job(job_id)["job"]
    assert full["state"] == "failed" and full["result"]["error"] == "lease_expired"
    assert store.claim("laptop", "laptop-1")["job"] is None


def test_finish_after_expiry_is_lease_lost(store, clock):
    store.enqueue("slow work")
    lease = store.claim("laptop", "laptop-1")["job"]["lease_id"]
    clock.advance(121)
    with pytest.raises(QueueError) as err:
        store.finish(lease, outcome="done", answer="late")
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    assert store.status()["counts"]["pending"] == 1


def test_abandon_requeues_then_fails(tmp_path, clock):
    store = QueueStore(tmp_path / "q.json", clock=clock, max_attempts=2)
    job_id = store.enqueue("flaky")["job"]["id"]
    lease = store.claim("laptop", "laptop-1")["job"]["lease_id"]
    assert store.abandon(lease, reason="llm boom") == {
        "ok": True, "id": job_id, "requeued": True, "state": "pending"}
    lease = store.claim("rig", "rig-1")["job"]["lease_id"]
    assert store.abandon(lease, reason="llm boom again")["requeued"] is False
    full = store.job(job_id)["job"]
    assert full["state"] == "failed" and full["result"]["error"] == "llm boom again"


def test_global_node_and_worker_caps(store, clock):
    store.caps["max_active"] = 2
    for i in range(3):
        store.enqueue("job %d" % i)
    first = store.claim("laptop", "laptop-1")["job"]
    assert first is not None
    blocked = store.claim("laptop", "laptop-1")
    assert blocked["job"] is None and blocked["reason"] == "at_cap"
    assert blocked["scope"] in ("worker", "node")
    second = store.claim("rig", "rig-1")["job"]
    assert second is not None
    third = store.claim("oracle-micro", "micro-1")
    assert third["job"] is None and third["scope"] == "global"
    store.finish(second["lease_id"], outcome="done", answer="ok")
    third = store.claim("oracle-micro", "micro-1")
    assert third["job"] is not None
    assert store.status()["active"][0]["node"] in ("laptop", "oracle-micro")


def test_node_cap_and_worker_cap_argument(tmp_path, clock):
    store = QueueStore(tmp_path / "q.json", clock=clock,
                       caps={"max_active": 6, "per_node": {"laptop": 1}, "per_worker": 2,
                             "default_per_node": 1})
    for i in range(3):
        store.enqueue("job %d" % i)
    assert store.claim("laptop", "laptop-1")["job"] is not None
    by_node = store.claim("laptop", "laptop-2")
    assert by_node["job"] is None and by_node["scope"] == "node"
    # default_per_node=1 stops the second worker on the micro too, even with cap=2
    assert store.claim("oracle-micro", "micro-1", cap=2)["job"] is not None
    assert store.claim("oracle-micro", "micro-2")["scope"] == "node"


def test_claim_accept_models_filters_jobs(store):
    a = store.enqueue("for auto", model="auto")["job"]["id"]
    b = store.enqueue("for router model", model="router/free")["job"]["id"]
    c = store.enqueue("any model")["job"]["id"]
    pick = store.claim("laptop", "laptop-1", accept_models=["router/free"])
    assert pick["job"]["id"] == b
    # a job without a model hint is claimable by any worker
    pick = store.claim("laptop", "laptop-1", cap=2, accept_models=["other/model"])
    assert pick["job"]["id"] == c
    assert store.claim("laptop", "laptop-2", accept_models=["other/model"])["reason"] == "no_matching_job"
    assert store.claim("laptop", "laptop-2")["job"]["id"] == a


def test_cap_argument_limits_one_worker(tmp_path, clock):
    store = QueueStore(tmp_path / "q.json", clock=clock,
                       caps={"max_active": 6, "per_node": {"laptop": 4}, "per_worker": 3})
    for i in range(3):
        store.enqueue("job %d" % i)
    assert store.claim("laptop", "laptop-1", cap=1)["job"] is not None
    blocked = store.claim("laptop", "laptop-1", cap=1)
    assert blocked["job"] is None and blocked["scope"] == "worker"
    assert store.claim("laptop", "laptop-1", cap=2)["job"] is not None


# ------------------------------------------------------------------- HTTP
def test_http_dispatch_auth_and_errors(hub, clock):
    url, client = hub
    good = client.enqueue("do the thing", kind="document")
    assert good["ok"] is True

    bad = QueueClient(url, "wrong-token")
    with pytest.raises(QueueClientError) as err:
        bad.status()
    assert err.value.status == 401

    claim = client.claim("laptop", "laptop-1")
    job = claim["job"]
    assert job["id"] == good["job"]["id"]
    clock.advance(30)
    assert client.heartbeat(job["lease_id"])["ok"] is True
    done = client.finish(job["lease_id"], outcome="done", answer="answer text",
                         model="test/model", provider="test", tokens_in=3, tokens_out=4,
                         duration_s=2)
    assert done["ok"] is True
    status = client.status()
    assert status["counts"]["done"] == 1
    full = client.job(job["id"])["job"]
    assert full["result"]["answer"] == "answer text"

    with pytest.raises(QueueClientError) as err:
        client.request("GET", "/nope")
    assert err.value.status == 404
    with pytest.raises(QueueClientError) as err:
        client.request("POST", "/enqueue", {})
    assert err.value.status == 400 and err.value.payload["error"] == "bad_request"
    with pytest.raises(QueueClientError) as err:
        client.request("GET", "/job?id=missing")
    assert err.value.status == 404


def test_handle_store_request_accepts_prefix_or_bare_path(store):
    store.enqueue("x")
    for path in ("/queue/status", "/status"):
        code, payload = handle_store_request(store, "GET", path)
        assert code == 200 and payload["counts"]["pending"] == 1
    code, payload = handle_store_request(store, "GET", "/queue/job", {})
    assert code == 400 and payload["error"] == "bad_request"
    code, payload = handle_store_request(store, "POST", "/queue/unknown", {})
    assert code == 404
    code, payload = handle_store_request(store, "PUT", "/queue/status", {})
    assert code == 405


# ------------------------------------------------------------------ worker
def test_worker_end_to_end_against_queue_and_llm(tmp_path, hub):
    url, client = hub
    server, seen, llm_url = llm_server(answer="the answer", delay=0.05)
    try:
        queued = client.enqueue("write the note")
        out_dir = tmp_path / "out"
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url, model="auto", out_dir=str(out_dir))
        records = worker.run(once=True)
        assert len(records) == 1 and records[0]["outcome"] == "done"
        record = records[0]
        assert record["tokens_in"] == 11 and record["tokens_out"] == 7
        assert record["model"] == "openrouter/test/model-x"
        assert record["provider"] == "openrouter"
        assert record["answer"] == "the answer"

        assert seen and seen[0]["path"] == "/chat/completions"
        assert seen[0]["body"]["model"] == "auto"
        assert seen[0]["body"]["messages"] == [{"role": "user", "content": "write the note"}]

        full = client.job(queued["job"]["id"])["job"]
        assert full["state"] == "done" and full["result"]["answer"] == "the answer"
        assert full["result"]["worker_id"] == "laptop-1"
        saved = json.loads((out_dir / (queued["job"]["id"] + ".json")).read_text())
        assert saved["outcome"] == "done" and saved["answer"] == "the answer"
    finally:
        server.shutdown()
        server.server_close()


def test_worker_llm_failure_abandons_job_for_retry(tmp_path, hub):
    url, client = hub
    server, seen, llm_url = llm_server(fail=True)
    try:
        queued = client.enqueue("work")
        worker = RemoteQueueWorker(client, node="oracle-micro", worker_id="micro-1",
                                   llm_url=llm_url, model="auto")
        records = worker.run(once=True)
        assert records[0]["outcome"] == "failed"
        assert "llm HTTP 500" in records[0]["error"]
        status = client.status()
        assert status["counts"]["pending"] == 1 and status["counts"]["failed"] == 0
        full = client.job(queued["job"]["id"])["job"]
        assert full["attempts"] == 1 and full["state"] == "pending"
    finally:
        server.shutdown()
        server.server_close()


def test_worker_discards_result_when_lease_is_lost(tmp_path):
    # A lease shorter than the heartbeat interval, and a model call slower than
    # the lease: the heartbeat gets 409 mid-call and the result is discarded.
    store = QueueStore(tmp_path / "q.json",
                       caps={"max_active": 4, "per_node": {"laptop": 2}, "per_worker": 1},
                       lease_seconds=0.2)
    server = QueueHTTPServer(("127.0.0.1", 0), store, "tok")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    llm, seen, llm_url = llm_server(delay=1.5)
    try:
        url = "http://127.0.0.1:%d" % server.server_address[1]
        client = QueueClient(url, "tok")
        queued = client.enqueue("slow")
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url, model="auto")
        records = worker.run(once=True)
        assert records[0]["outcome"] == "lease_lost"
        full = client.job(queued["job"]["id"])["job"]
        assert full["state"] == "pending" and full["result"] is None
    finally:
        llm.shutdown()
        llm.server_close()
        server.shutdown()
        server.server_close()


def test_cli_status_and_submit(hub, capsys):
    url, client = hub
    assert rq_main(["submit", "--url", url, "--token", "s3cret-queue-token",
                    "--kind", "document", "hello queue"]) == 0
    job_id = capsys.readouterr().out.strip()
    assert job_id.startswith("j-")
    assert rq_main(["status", "--url", url, "--token", "s3cret-queue-token", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["counts"]["pending"] == 1
    assert rq_main(["status", "--url", url, "--token", "bad"]) == 1
    assert "401" in capsys.readouterr().err


# ------------------------------------------------------------------ review fixes
def test_concurrent_claim_grants_exactly_one_lease(hub):
    url, client = hub
    queued = client.enqueue("one job, eight racing workers")
    barrier = threading.Barrier(8)
    results = []

    def worker(index):
        other = QueueClient(url, "s3cret-queue-token")
        barrier.wait(timeout=10)
        try:
            results.append(other.claim("laptop", "laptop-%d" % index, cap=1))
        except Exception as exc:  # pragma: no cover - surfaced by the assert
            results.append({"error": exc})

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    claimed = [r["job"] for r in results if r.get("job")]
    assert len(claimed) == 1
    assert all("error" not in r for r in results)
    assert claimed[0]["id"] == queued["job"]["id"]
    status = client.status()
    assert status["counts"]["leased"] == 1 and status["counts"]["pending"] == 0
    full = client.job(queued["job"]["id"])["job"]
    assert full["attempts"] == 1
    assert full["lease"]["lease_id"] == claimed[0]["lease_id"]


def test_concurrent_claim_across_two_store_instances(tmp_path, clock):
    path = tmp_path / "queue.json"
    first = QueueStore(path, caps={"max_active": 8}, clock=clock)
    second = QueueStore(path, caps={"max_active": 8}, clock=clock)
    first.enqueue("one job")
    barrier = threading.Barrier(2)
    picks = {}

    def grab(name, store):
        barrier.wait(timeout=10)
        picks[name] = store.claim("node-" + name, "worker-" + name)

    threads = [threading.Thread(target=grab, args=(name, store))
               for name, store in (("a", first), ("b", second))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    won = [p["job"] for p in picks.values() if p.get("job")]
    assert len(won) == 1
    assert first.status()["counts"]["leased"] == 1


def test_race_a_expires_b_claims_then_a_is_fenced_and_b_intact(hub, clock):
    url, client = hub
    queued = client.enqueue("contended job")
    job_id = queued["job"]["id"]
    lease_a = client.claim("laptop", "laptop-1")["job"]
    clock.advance(121)

    lease_b = client.claim("rig", "rig-1")["job"]
    assert lease_b["id"] == job_id and lease_b["attempts"] == 2
    assert lease_b["lease_id"] != lease_a["lease_id"]

    with pytest.raises(QueueClientError) as err:
        client.heartbeat(lease_a["lease_id"])
    assert err.value.status == 409 and err.value.payload["error"] == "lease_lost"
    with pytest.raises(QueueClientError) as err:
        client.finish(lease_a["lease_id"], outcome="done", answer="stale from A")
    assert err.value.status == 409 and err.value.payload["error"] == "lease_lost"
    with pytest.raises(QueueClientError) as err:
        client.abandon(lease_a["lease_id"], reason="stale")
    assert err.value.status == 409 and err.value.payload["error"] == "lease_lost"

    active = client.status()["active"]
    assert len(active) == 1
    assert active[0]["lease_until"] == lease_b["lease_until"]
    assert client.finish(lease_b["lease_id"], outcome="done",
                         answer="fresh from B")["state"] == "done"
    full = client.job(job_id)["job"]
    assert full["result"]["answer"] == "fresh from B"
    assert full["attempts"] == 2 and full["lease"] is None


def test_abandon_after_expiry_is_refused(store, clock):
    job_id = store.enqueue("late abandon")["job"]["id"]
    lease = store.claim("laptop", "laptop-1")["job"]["lease_id"]
    clock.advance(121)
    with pytest.raises(QueueError) as err:
        store.abandon(lease, reason="too late")
    assert err.value.code == "lease_lost" and err.value.http_status == 409
    full = store.job(job_id)["job"]
    assert full["state"] == "pending" and full["lease"] is None
    assert full["last_error"] == "lease_expired"


def test_clock_steps_back_are_clamped_to_last_seen(store, clock):
    store.enqueue("clock test")
    clock.advance(100)
    store.status()
    last_seen = clock.now
    clock.now -= 50
    claimed = store.claim("laptop", "laptop-1")["job"]
    full = store.job(claimed["id"])["job"]
    assert full["lease"]["acquired_ts"] == pytest.approx(last_seen)
    assert full["lease"]["lease_until_ts"] == pytest.approx(last_seen + 120)


def test_state_and_lock_are_0600_and_tightened_on_save(tmp_path, clock):
    store = QueueStore(tmp_path / "queue.json", clock=clock)
    store.enqueue("secret prompt text", job_id="j-priv")
    lease = store.claim("laptop", "laptop-1")["job"]["lease_id"]
    store.finish(lease, outcome="done", answer="secret answer text")
    assert stat.S_IMODE(os.stat(store.path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(store.path + ".lock").st_mode) == 0o600
    os.chmod(store.path, 0o664)
    os.chmod(store.path + ".lock", 0o664)
    store.status()
    assert stat.S_IMODE(os.stat(store.path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(store.path + ".lock").st_mode) == 0o600


def test_corrupt_state_answers_json_500(hub, store):
    url, client = hub
    with open(store.path, "w", encoding="utf-8") as handle:
        handle.write("{not valid json")
    with pytest.raises(QueueClientError) as err:
        client.status()
    assert err.value.status == 500
    assert err.value.payload["ok"] is False
    assert err.value.payload["error"] == "internal_error"
    code, payload = handle_store_request(store, "GET", "/queue/status")
    assert code == 500 and payload["error"] == "internal_error"


def test_serve_listener_is_off_by_default(tmp_path, capsys):
    state = tmp_path / "queue.json"
    assert rq_main(["serve", "--state", str(state), "--port", "0"]) == 2
    err = capsys.readouterr().err
    assert "off by default" in err.lower()
    assert "--enable-listener" in err
    assert "zenith" in err.lower()
    assert not state.exists()
    from megacook.remote_queue import build_parser
    parsed = build_parser().parse_args(
        ["serve", "--state", str(state), "--enable-listener"])
    assert parsed.enable_listener is True


def test_worker_refuses_non_loopback_llm_url_without_opt_in():
    client = QueueClient("http://127.0.0.1:1", "tok")
    with pytest.raises(ValueError) as err:
        RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                          llm_url="http://example.com/v1", model="auto")
    assert "allow-remote-llm" in str(err.value)
    worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                               llm_url="http://example.com/v1", model="auto",
                               allow_remote_llm=True)
    assert worker.allow_remote_llm is True
    rc = rq_main(["work", "--url", "http://127.0.0.1:1", "--token", "tok",
                  "--node", "laptop", "--worker-id", "laptop-1",
                  "--llm-url", "http://example.com/v1", "--once"])
    assert rc == 2


def test_serve_refuses_non_loopback_without_token(tmp_path, capsys):
    state = tmp_path / "queue.json"
    rc = rq_main(["serve", "--state", str(state), "--enable-listener",
                  "--host", "0.0.0.0", "--port", "0"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "non-loopback" in err


def test_queue_server_refuses_non_loopback_without_token(tmp_path):
    store = QueueStore(tmp_path / "q.json")
    with pytest.raises(ValueError, match="non-loopback"):
        QueueHTTPServer(("0.0.0.0", 0), store, "")


def test_bearer_auth_uses_hmac_compare_digest(tmp_path, monkeypatch):
    import megacook.remote_queue as rq

    store = make_store(tmp_path)
    server = QueueHTTPServer(("127.0.0.1", 0), store, "correct-horse")
    seen = []
    real = rq.hmac.compare_digest

    def spy(left, right):
        seen.append((left, right))
        return real(left, right)

    monkeypatch.setattr(rq.hmac, "compare_digest", spy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = "http://127.0.0.1:%d" % server.server_address[1]
        with pytest.raises(QueueClientError) as err:
            QueueClient(url, "wrong-token").status()
        assert err.value.status == 401
        assert QueueClient(url, "correct-horse").status()["counts"]["total"] == 0
    finally:
        server.shutdown()
        server.server_close()
    assert len(seen) >= 2
    assert any(b == b"correct-horse" for _, b in seen)


# ------------------------------------------------- G2 wall-clock llm_timeout
def trickle_llm_server(answer="trickled answer", chunks=20, gap=0.02,
                       header_delay=0.0):
    """Serve a valid LLM reply in small dribbles with short inter-chunk gaps.

    Each gap is much shorter than the worker's llm_timeout, so urllib's
    per-socket idle timeout never fires; only a monotonic wall-clock deadline
    can stop a slow or trickling response.
    """
    raw = json.dumps({
        "id": "chatcmpl-trickle", "object": "chat.completion",
        "model": "openrouter/test/model-x",
        "choices": [{"index": 0, "message": {"role": "assistant",
                                            "content": answer}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }).encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
            if header_delay:
                time.sleep(header_delay)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            step = max(1, len(raw) // chunks)
            try:
                for start in range(0, len(raw), step):
                    self.wfile.write(raw[start:start + step])
                    self.wfile.flush()
                    time.sleep(gap)
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, "http://127.0.0.1:%d" % server.server_address[1]


def test_worker_llm_timeout_bounds_trickling_response(hub):
    # 20 dribbles * 0.025s ~= 0.5s total, but no single socket read stalls
    # more than 0.025s. A 0.12s wall-clock budget must abort mid-stream.
    _url, client = hub
    server, llm_url = trickle_llm_server(chunks=20, gap=0.025)
    try:
        queued = client.enqueue("trickle past the budget")
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url, model="auto",
                                   llm_timeout=0.12)
        started = time.monotonic()
        record = worker.run(once=True)[0]
        elapsed = time.monotonic() - started
        assert record["outcome"] == "failed"
        assert "LlmWallClockTimeout" in record["error"]
        assert "wall-clock timeout" in record["error"]
        assert elapsed < 0.40, "trickle ran past the wall-clock budget: %.2fs" % elapsed
        status = client.status()
        assert status["counts"]["pending"] == 1 and status["counts"]["failed"] == 0
        full = client.job(queued["job"]["id"])["job"]
        assert full["attempts"] == 1 and full["state"] == "pending"
    finally:
        server.shutdown()
        server.server_close()


def test_worker_allows_trickle_completed_within_budget(hub):
    # Positive control: the same dribbling response inside the budget still
    # succeeds and returns the full answer.
    _url, client = hub
    server, llm_url = trickle_llm_server(answer="within budget",
                                         chunks=5, gap=0.01)
    try:
        client.enqueue("trickle under the budget")
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url, model="auto",
                                   llm_timeout=0.5)
        record = worker.run(once=True)[0]
        assert record["outcome"] == "done"
        assert record["answer"] == "within budget"
    finally:
        server.shutdown()
        server.server_close()


def test_worker_llm_timeout_bounds_stalled_headers(hub):
    # A server that sends nothing before the headers must also obey the same
    # total budget (the deadline watchdog interrupts the blocked read).
    _url, client = hub
    server, llm_url = trickle_llm_server(header_delay=0.35, chunks=2, gap=0.01)
    try:
        client.enqueue("stalled headers")
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url=llm_url, model="auto",
                                   llm_timeout=0.10)
        started = time.monotonic()
        record = worker.run(once=True)[0]
        elapsed = time.monotonic() - started
        assert record["outcome"] == "failed"
        assert "wall-clock timeout" in record["error"]
        assert elapsed < 0.30, "header stall outlived the budget: %.2fs" % elapsed
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("bad", [float("inf"), 1e20, True, "1"])
def test_worker_rejects_non_finite_or_huge_llm_timeout(bad):
    client = QueueClient("http://127.0.0.1:1", "tok")
    with pytest.raises(ValueError, match="llm_timeout"):
        RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                          llm_url="http://127.0.0.1:1/v1", llm_timeout=bad)


def test_worker_llm_timeout_bounds_trickling_headers(hub):
    # A trickling X-Pad header every 0.03s never lets urllib's per-socket
    # idle timeout fire; the absolute deadline must still abort it.
    _url, client = hub
    raw = json.dumps({"choices": [{"message": {"content": "late"}}]}).encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n")
                for _ in range(30):
                    self.wfile.write(b"X-Pad: x\r\n")
                    self.wfile.flush()
                    time.sleep(0.03)
                self.wfile.write(("Content-Length: %d\r\n\r\n" % len(raw)).encode() + raw)
                self.wfile.flush()
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client.enqueue("trickling headers")
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url="http://127.0.0.1:%d" % server.server_address[1],
                                   model="auto", llm_timeout=0.15)
        started = time.monotonic()
        record = worker.run(once=True)[0]
        elapsed = time.monotonic() - started
        assert record["outcome"] == "failed"
        assert "wall-clock timeout" in record["error"]
        assert elapsed < 0.45, "trickling headers outlived budget: %.2fs" % elapsed
    finally:
        server.shutdown()
        server.server_close()


def test_worker_llm_timeout_covers_redirect_hops(hub):
    # Each 302 hop must share the same absolute deadline, not a fresh budget.
    _url, client = hub
    raw = json.dumps({"choices": [{"message": {"content": "redirected"}}]}).encode()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(302)
            self.send_header("Location", "/next")
            self.send_header("Content-Length", "0")
            self.end_headers()

        # urllib converts a POST 302 into GET /next; keep the slow chain going
        # across hops so a per-hop timeout would outlive the shared deadline.
        def do_GET(self):
            time.sleep(0.08)
            self.send_response(302)
            self.send_header("Location", "/next")
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client.enqueue("redirect budget")
        worker = RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                                   llm_url="http://127.0.0.1:%d" % server.server_address[1],
                                   model="auto", llm_timeout=0.12)
        started = time.monotonic()
        record = worker.run(once=True)[0]
        elapsed = time.monotonic() - started
        assert record["outcome"] == "failed"
        # Redirects are refused: the bearer token must not follow a 30x.
        # The refusal is fast and does not wait out the budget.
        assert "HTTP 302" in record["error"]
        assert elapsed < 0.45, "redirect refusal outlived budget: %.2fs" % elapsed
    finally:
        server.shutdown()
        server.server_close()


def test_worker_rejects_non_positive_llm_timeout():
    client = QueueClient("http://127.0.0.1:1", "tok")
    for bad in (0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="llm_timeout"):
            RemoteQueueWorker(client, node="laptop", worker_id="laptop-1",
                              llm_url="http://127.0.0.1:1/v1", llm_timeout=bad)
    assert issubclass(LlmWallClockTimeout, QueueError)


def test_llm_wall_clock_timeout_wins_on_clean_eof_after_deadline(monkeypatch):
    # On Python 3.11, shutting down the socket on deadline expiry surfaces as
    # clean EOF from read1(); with a declared Content-Length this used to be
    # reported as "llm response truncated" instead of the wall-clock timeout.
    import megacook.remote_queue as rq

    state = {}

    class _Timer:
        def __init__(self, _delay, fn):
            state["expire"] = fn
        def daemon(self, _v):
            pass
        def start(self):
            pass
        def cancel(self):
            pass

    class _Headers:
        def get_all(self, name):
            return ["1000"] if name.lower() == "content-length" else None

    class _Resp:
        headers = _Headers()
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False
        def read1(self, _n):
            return b""

    class _Sock:
        def settimeout(self, _left):
            state["expire"]()
        def shutdown(self, _how):
            pass

    class _Opener:
        def open(self, _req, timeout=None):
            live_ref[0].append(_Sock())
            return _Resp()

    sockets = []
    live_ref = []
    monkeypatch.setattr(rq.threading, "Timer", _Timer)
    worker = object.__new__(rq.RemoteQueueWorker)
    worker.llm_timeout = 0.12
    worker.llm_token = ""
    worker.llm_url = "http://127.0.0.1:1"
    def _fake_opener(live, deadline):
                live_ref.append(live)
                live.extend(sockets)
                return _Opener()
    monkeypatch.setattr(worker, "_deadline_opener", _fake_opener)
    with pytest.raises(rq.LlmWallClockTimeout):
        worker._chat({"prompt": "hello", "model": "auto"})
