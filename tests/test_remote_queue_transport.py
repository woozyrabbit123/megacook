"""Transport hardening for the remote_queue clients (#336).

Both clients carry bearer tokens (and prompts): redirects must never be
followed, replies must be byte-capped, base URLs/tokens/timeouts validated,
and malformed replies must fail closed as QueueClientError/RuntimeError.
"""
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook.remote_queue import QueueClient, QueueClientError, RemoteQueueWorker

BIG = 9 * 1024 * 1024  # above any sane reply cap for these payloads


def _serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, "http://127.0.0.1:%d" % server.server_address[1]


def _raw_server(raw):
    """One-shot raw TCP server replying with exact bytes, then closing."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]

    def run():
        conn, _ = sock.accept()
        try:
            conn.recv(65536)
            conn.sendall(raw)
        except OSError:
            pass  # client refused an over-cap body and closed early
        conn.close()
        sock.close()

    threading.Thread(target=run, daemon=True).start()
    return "http://127.0.0.1:%d" % port


def _redirect_pair():
    seen = []

    class Target(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _reply(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            seen.append((self.command, dict(self.headers), body))
            data = json.dumps(
                {"ok": True,
                 "choices": [{"message": {"content": "hi"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = _reply
        do_POST = _reply

    target, target_url = _serve(Target)

    class Redirector(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _reply(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            self.send_response(302)
            self.send_header("Location", target_url + "/stolen")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = _reply
        do_POST = _reply

    redir, redir_url = _serve(Redirector)
    return seen, redir_url, (target, redir)


def test_queue_client_never_forwards_token_on_redirect():
    seen, url, servers = _redirect_pair()
    try:
        with pytest.raises(QueueClientError):
            QueueClient(url, "queue-secret").enqueue("prompt-secret")
        assert seen == []  # redirect target never contacted
    finally:
        for s in servers:
            s.shutdown()


def test_worker_never_forwards_token_or_prompt_on_redirect():
    seen, url, servers = _redirect_pair()
    try:
        worker = RemoteQueueWorker(
            object(), node="n", worker_id="w",
            llm_url=url + "/v1", llm_token="llm-secret")
        with pytest.raises(RuntimeError):
            worker._chat({"prompt": "prompt-secret"})
        assert seen == []
    finally:
        for s in servers:
            s.shutdown()


def test_queue_client_bounds_success_and_error_replies():
    body = b'{"x":"' + b"A" * BIG + b'"}'
    url = _raw_server(b"HTTP/1.1 200 OK\r\nContent-Length: "
                      + str(len(body)).encode() + b"\r\n\r\n" + body)
    with pytest.raises(QueueClientError) as err:
        QueueClient(url, "tok").status()
    assert "AAAA" not in str(err.value)

    err_body = b'{"message":"' + b"B" * BIG + b'"}'
    url = _raw_server(b"HTTP/1.1 500 Err\r\nContent-Length: "
                      + str(len(err_body)).encode() + b"\r\n\r\n" + err_body)
    with pytest.raises(QueueClientError) as err:
        QueueClient(url, "tok").status()
    assert err.value.status == 500
    assert len(str(err.value)) < 1000


def test_worker_bounds_llm_reply_and_error_body():
    body = json.dumps(
        {"choices": [{"message": {"content": "A" * BIG}}]}).encode()
    url = _raw_server(b"HTTP/1.1 200 OK\r\nContent-Length: "
                      + str(len(body)).encode() + b"\r\n\r\n" + body)
    worker = RemoteQueueWorker(object(), node="n", worker_id="w",
                               llm_url=url + "/v1")
    with pytest.raises(RuntimeError) as err:
        worker._chat({"prompt": "x"})
    assert "AAAA" not in str(err.value)

    url = _raw_server(b"HTTP/1.1 500 Err\r\nContent-Length: "
                      + str(BIG).encode() + b"\r\n\r\n" + b"B" * BIG)
    worker = RemoteQueueWorker(object(), node="n", worker_id="w",
                               llm_url=url + "/v1")
    with pytest.raises(RuntimeError) as err:
        worker._chat({"prompt": "x"})
    assert len(str(err.value)) < 1000


@pytest.mark.parametrize("url", [
    "file:///tmp/rq", "ftp://127.0.0.1:21", "data:text/plain,hi",
    "http://user:pass@127.0.0.1:8789", "https://user@127.0.0.1:8789",
    "http://127.0.0.1:8789?x=1", "http://127.0.0.1:8789#frag",
    "http:///no-host", "127.0.0.1:8789", "", "http://127.0.0.1:99999",
    "http://127.0.0.1:8789/a b", "http://127.0.0.1:8789\\@evil",
])
def test_queue_client_rejects_non_http_or_credentialled_base_url(url):
    with pytest.raises(ValueError) as err:
        QueueClient(url, "tok")
    assert "pass" not in str(err.value)


def test_worker_rejects_credentialled_llm_url_without_echoing_it():
    with pytest.raises(ValueError) as err:
        RemoteQueueWorker(object(), node="n", worker_id="w",
                          llm_url="http://user:hunter2@127.0.0.1:8787/v1")
    assert "hunter2" not in str(err.value)


def test_queue_client_malformed_replies_fail_closed():
    # Deeply nested JSON: raw RecursionError on old code.
    deep = b"[" * 20000 + b"]" * 20000
    url = _raw_server(b"HTTP/1.1 200 OK\r\nContent-Length: "
                      + str(len(deep)).encode() + b"\r\n\r\n" + deep)
    with pytest.raises(QueueClientError):
        QueueClient(url, "tok").status()
    # Content-Length lie: raw IncompleteRead on old code.
    url = _raw_server(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{}")
    with pytest.raises(QueueClientError):
        QueueClient(url, "tok").status()
    # Garbage status line: raw BadStatusLine on old code.
    url = _raw_server(b"HELLO\r\n\r\n")
    with pytest.raises(QueueClientError):
        QueueClient(url, "tok").status()
    # Non-object JSON is not a queue reply.
    url = _raw_server(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n[]")
    with pytest.raises(QueueClientError):
        QueueClient(url, "tok").status()


def test_worker_malformed_llm_reply_fails_closed():
    for payload in (
            {"choices": [{"message": {"content": "hi"}}],
             "usage": {"prompt_tokens": "lots"}},
            {"choices": [{"message": {"content": "hi"}}],
             "usage": {"prompt_tokens": float("inf")}},
            {"choices": [{"message": {"content": "hi"}}], "usage": "nope"},
            ["not", "an", "object"]):
        body = json.dumps(payload).encode()
        url = _raw_server(b"HTTP/1.1 200 OK\r\nContent-Length: "
                          + str(len(body)).encode() + b"\r\n\r\n" + body)
        worker = RemoteQueueWorker(object(), node="n", worker_id="w",
                                   llm_url=url + "/v1")
        with pytest.raises(RuntimeError):
            worker._chat({"prompt": "x"})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0, -1, True, "5"])
def test_queue_client_rejects_bad_timeout(bad):
    with pytest.raises(ValueError):
        QueueClient("http://127.0.0.1:8789", "tok", timeout=bad)


def test_queue_client_rejects_bad_per_request_timeout():
    client = QueueClient("http://127.0.0.1:8789", "tok")
    for bad in (float("nan"), float("inf"), 0, -1):
        with pytest.raises(ValueError):
            client.request("GET", "/status", timeout=bad)


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), 0, -1, True])
def test_worker_rejects_bad_llm_timeout_and_poll(bad):
    with pytest.raises(ValueError, match="llm_timeout"):
        RemoteQueueWorker(object(), node="n", worker_id="w",
                          llm_url="http://127.0.0.1:8787/v1", llm_timeout=bad)
    with pytest.raises(ValueError, match="poll_seconds"):
        RemoteQueueWorker(object(), node="n", worker_id="w",
                          llm_url="http://127.0.0.1:8787/v1", poll_seconds=bad)


@pytest.mark.parametrize("bad", ["tok\r\nX-Injected: 1", "tok en", "tök", "tok\n"])
def test_tokens_with_whitespace_or_controls_refused_without_echo(bad):
    with pytest.raises(ValueError) as err:
        QueueClient("http://127.0.0.1:8789", bad)
    assert bad not in str(err.value)
    with pytest.raises(ValueError) as err:
        RemoteQueueWorker(object(), node="n", worker_id="w",
                          llm_url="http://127.0.0.1:8787/v1", llm_token=bad)
    assert bad not in str(err.value)


def test_well_behaved_chat_still_works():
    body = json.dumps({
        "choices": [{"message": {"content": "answer"}}],
        "model": "m1", "usage": {"prompt_tokens": 3, "completion_tokens": 4},
    }).encode()
    url = _raw_server(b"HTTP/1.1 200 OK\r\nContent-Length: "
                      + str(len(body)).encode() + b"\r\n\r\n" + body)
    worker = RemoteQueueWorker(object(), node="n", worker_id="w",
                               llm_url=url + "/v1", llm_token="tok")
    out = worker._chat({"prompt": "x"})
    assert out == {"answer": "answer", "model": "m1", "provider": "unknown",
                   "tokens_in": 3, "tokens_out": 4}
