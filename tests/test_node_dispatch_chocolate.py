"""Worker-node dispatch: a joined node actually runs queued jobs.

README/doctor said node join was registry/heartbeat only and dispatch was
"not yet wired" -- another machine added capacity on paper but could never
be given work through the router it joined. These tests pin the wired path:
submit (join token) -> claim (join + node token) -> finish -> result, with
lease ownership, kill-switch refusal and the `node join --work` CLI loop
executing through the node's local (free-only) LLM endpoint.
"""
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from megacook.server import make_server

JOIN = {"Authorization": "Bearer secret-join"}


@pytest.fixture
def local_server(cfg, router):
    cfg["nodes"]["join_token"] = "secret-join"
    server = make_server(router, port=0)
    t = threading.Thread(target=server.serve_forever,
                         kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    t.join()


def call(base, path, body=None, headers=None, method=None):
    data = None if body is None else json.dumps(body).encode()
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(base + path, data=data, headers=h, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def register(base, name="laptop-1"):
    status, body = call(base, "/v1/nodes/register",
                        {"name": name, "capabilities": {"cpu_logical": 8}},
                        headers=JOIN)
    assert status == 200, body
    return body["node"]["node_id"], body["node"]["token"]


def submit(base, prompt="summarise this", **kw):
    return call(base, "/v1/nodes/jobs", {"prompt": prompt, **kw}, headers=JOIN)


def test_submit_claim_finish_result_end_to_end(local_server):
    node_id, node_token = register(local_server)
    status, body = submit(local_server, id="job-1")
    assert status == 201, body
    assert body["job"]["id"] == "job-1" and body["job"]["state"] == "pending"

    status, body = call(local_server, f"/v1/nodes/{node_id}/claim",
                        {"node_token": node_token}, headers=JOIN)
    assert status == 200, body
    job = body["job"]
    assert job["id"] == "job-1" and job["prompt"] == "summarise this"
    lease = job["lease_id"]

    # A second claim finds nothing pending (lease held, not duplicated).
    status, body = call(local_server, f"/v1/nodes/{node_id}/claim",
                        {"node_token": node_token}, headers=JOIN)
    assert status == 200 and body["job"] is None

    status, body = call(
        local_server, f"/v1/nodes/{node_id}/jobs/{lease}/finish",
        {"node_token": node_token, "outcome": "done", "answer": "done it",
         "model": "free/model", "tokens_in": 3, "tokens_out": 2}, headers=JOIN)
    assert status == 200 and body["state"] == "done", body

    status, body = call(local_server, "/v1/nodes/jobs/job-1", headers=JOIN)
    assert status == 200, body
    assert body["job"]["state"] == "done"
    assert body["job"]["result"]["answer"] == "done it"
    assert body["job"]["result"]["node"] == node_id


def test_dispatch_requires_join_and_node_tokens(local_server):
    node_id, node_token = register(local_server)
    # No join token: cannot submit, read results, or claim.
    assert call(local_server, "/v1/nodes/jobs", {"prompt": "x"})[0] == 403
    assert call(local_server, "/v1/nodes/jobs/whatever")[0] == 403
    assert call(local_server, f"/v1/nodes/{node_id}/claim",
                {"node_token": node_token})[0] == 403
    # Wrong node token: cannot claim work meant for registered nodes.
    submit(local_server)
    status, _ = call(local_server, f"/v1/nodes/{node_id}/claim",
                     {"node_token": "bad"}, headers=JOIN)
    assert status == 403
    # Unknown node id: 404, no work handed out.
    status, _ = call(local_server, "/v1/nodes/nope/claim",
                     {"node_token": node_token}, headers=JOIN)
    assert status == 404


def test_lease_belongs_to_claiming_node_only(local_server):
    a_id, a_tok = register(local_server, "node-a")
    b_id, b_tok = register(local_server, "node-b")
    submit(local_server, id="job-own")
    _, body = call(local_server, f"/v1/nodes/{a_id}/claim",
                   {"node_token": a_tok}, headers=JOIN)
    lease = body["job"]["lease_id"]
    # Node B cannot finish or heartbeat node A's lease.
    for action in ("finish", "heartbeat", "abandon"):
        status, _ = call(local_server,
                         f"/v1/nodes/{b_id}/jobs/{lease}/{action}",
                         {"node_token": b_tok, "outcome": "done",
                          "answer": "stolen"}, headers=JOIN)
        assert status == 403, action
    # Owner still can.
    status, body = call(local_server,
                        f"/v1/nodes/{a_id}/jobs/{lease}/heartbeat",
                        {"node_token": a_tok}, headers=JOIN)
    assert status == 200 and body["ok"] is True


def test_kill_switch_refuses_dispatch(cfg, local_server, tmp_path):
    node_id, node_token = register(local_server)
    submit(local_server, id="job-kill")
    kill = tmp_path / "kill-switch"
    kill.write_text("stop")
    cfg["security"]["kill_switch_path"] = str(kill)
    status, body = call(local_server, f"/v1/nodes/{node_id}/claim",
                        {"node_token": node_token}, headers=JOIN)
    assert status == 503
    assert body["error"]["code"] == "kill_switch"
    # Job is still pending once the switch clears: paused, not lost.
    kill.unlink()
    status, body = call(local_server, f"/v1/nodes/{node_id}/claim",
                        {"node_token": node_token}, headers=JOIN)
    assert status == 200 and body["job"]["id"] == "job-kill"


def test_abandon_requeues_for_another_node(local_server):
    a_id, a_tok = register(local_server, "node-a")
    b_id, b_tok = register(local_server, "node-b")
    submit(local_server, id="job-retry")
    _, body = call(local_server, f"/v1/nodes/{a_id}/claim",
                   {"node_token": a_tok}, headers=JOIN)
    lease = body["job"]["lease_id"]
    status, body = call(local_server, f"/v1/nodes/{a_id}/jobs/{lease}/abandon",
                        {"node_token": a_tok, "reason": "llm down"}, headers=JOIN)
    assert status == 200 and body["requeued"] is True
    _, body = call(local_server, f"/v1/nodes/{b_id}/claim",
                   {"node_token": b_tok}, headers=JOIN)
    assert body["job"]["id"] == "job-retry" and body["job"]["attempts"] == 2


class _FakeLlm(BaseHTTPRequestHandler):
    prompts = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeLlm.prompts.append(body["messages"][0]["content"])
        data = json.dumps({
            "model": "free/model",
            "choices": [{"message": {"role": "assistant",
                                     "content": "node answer"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_node_join_work_cli_runs_job_end_to_end(local_server, capsys):
    from megacook import cli

    llm = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLlm)
    t = threading.Thread(target=llm.serve_forever, daemon=True)
    t.start()
    try:
        submit(local_server, "write a haiku", id="job-cli")
        rc = cli.main(["node", "join", local_server, "--name", "worker-1",
                       "--token", "secret-join", "--work",
                       "--llm-url", f"http://127.0.0.1:{llm.server_address[1]}/v1",
                       "--once"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "job-cli" in out and "done" in out
        assert _FakeLlm.prompts == ["write a haiku"]
        status, body = call(local_server, "/v1/nodes/jobs/job-cli", headers=JOIN)
        assert body["job"]["state"] == "done"
        assert body["job"]["result"]["answer"] == "node answer"
    finally:
        llm.shutdown()
        llm.server_close()
        t.join()


def test_node_submit_and_status_cli(local_server, capsys):
    from megacook import cli

    rc = cli.main(["node", "submit", local_server, "do the thing",
                   "--token", "secret-join", "--id", "job-sub"])
    assert rc == 0
    assert "job-sub" in capsys.readouterr().out
    rc = cli.main(["node", "job", local_server, "job-sub",
                   "--token", "secret-join"])
    assert rc == 0
    assert "pending" in capsys.readouterr().out


def test_hostile_finish_fields_fail_closed(local_server):
    node_id, node_token = register(local_server)
    submit(local_server, id="job-hostile")
    _, body = call(local_server, f"/v1/nodes/{node_id}/claim",
                   {"node_token": node_token}, headers=JOIN)
    lease = body["job"]["lease_id"]
    status, _ = call(local_server, f"/v1/nodes/{node_id}/jobs/{lease}/finish",
                     {"node_token": node_token, "outcome": "done",
                      "answer": "x", "tokens_in": "not-a-number"}, headers=JOIN)
    assert status == 400
    # Lease survives the refused finish; owner can still complete it.
    status, body = call(local_server, f"/v1/nodes/{node_id}/jobs/{lease}/finish",
                        {"node_token": node_token, "outcome": "done",
                         "answer": "ok"}, headers=JOIN)
    assert status == 200 and body["state"] == "done"
