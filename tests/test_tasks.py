import json
import threading
import urllib.error
import urllib.request

import pytest

from megacook.server import make_server

OR = "recursive/flint-v1.1:free"


def request(model="auto", **kw):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **kw}


def completion(usage):
    return {"id": "fake", "object": "chat.completion", "model": "x",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                         "finish_reason": "stop"}], "usage": usage}


@pytest.fixture
def local_server(router):
    server = make_server(router, port=0)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    t.join()


def call(base, path, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(base + path, data=data, headers=h)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=5) as r:
            return r.status, r.read(), r.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def test_task_headers_and_report(local_server, upstream, router):
    upstream.responses["openrouter"] = [{"body": completion(
        {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120})}]
    headers = {"X-Megacook-Task-Id": "task-abc-1", "X-Megacook-Task": "research"}
    status, _, _ = call(local_server, "/v1/chat/completions", request("openrouter/" + OR), headers)
    assert status == 200
    status, data, _ = call(local_server, "/v1/megacook/task",
                           {"task_id": "task-abc-1", "success": True, "role": "research"})
    assert status == 200 and json.loads(data)["ok"] is True
    tasks = router.stats()["tasks"]
    assert tasks["tasks"] == 1 and tasks["successful"] == 1
    assert tasks["requests"] == 1 and tasks["total_tokens"] == 120
    assert tasks["requests_per_successful_task"] == 1.0
    assert tasks["retries_per_successful_task"] == 0.0
    assert tasks["by_role"]["research"]["tasks"] == 1
    assert tasks["by_role"]["research"]["total_tokens"] == 120


def test_auto_failover_counts_as_retry(local_server, upstream, router):
    # Routing reorders candidates for the task class; fail the candidate the
    # router will actually try first.
    from megacook.routing import order_for_task
    ordered = order_for_task(router.cfg, router.store, router.models(),
                             router.resolve("auto"), "code")
    first = ordered[0][0]
    upstream.responses[first] = [{"status": 500}]
    headers = {"X-Megacook-Task-Id": "task-retry-1", "X-Megacook-Task": "code"}
    status, _, _ = call(local_server, "/v1/chat/completions", request(), headers)
    assert status == 200
    status, _, _ = call(local_server, "/v1/megacook/task",
                        {"task_id": "task-retry-1", "success": True, "role": "code"})
    assert status == 200
    tasks = router.stats()["tasks"]
    assert tasks["requests"] == 2
    assert tasks["successful"] == 1
    assert tasks["retries_per_successful_task"] == 1.0
    assert tasks["by_role"]["code"]["requests"] == 2


def test_task_endpoint_validation(local_server, router):
    bad = ({"task_id": "bad id!", "success": True},
           {"task_id": "ok-1", "success": "yes"},
           {"task_id": "ok-1", "success": True, "role": "bad role!"},
           {"task_id": 7, "success": True})
    for body in bad:
        status, data, _ = call(local_server, "/v1/megacook/task", body)
        assert status == 400
    status, _, _ = call(local_server, "/v1/megacook/task", {"task_id": "ok-1", "success": True})
    assert status == 200
    assert router.stats()["tasks"]["tasks"] == 1


def test_task_report_upserts_and_keeps_role(local_server, router):
    status, _, _ = call(local_server, "/v1/megacook/task",
                        {"task_id": "task-up-1", "success": False, "role": "review"})
    assert status == 200
    status, _, _ = call(local_server, "/v1/megacook/task", {"task_id": "task-up-1", "success": True})
    assert status == 200
    tasks = router.stats()["tasks"]
    assert tasks["tasks"] == 1 and tasks["successful"] == 1
    assert tasks["by_role"]["review"]["successful"] == 1


def test_invalid_task_header_is_ignored(local_server, upstream, router):
    upstream.responses["openrouter"] = [{"body": completion(
        {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10})}]
    status, _, _ = call(local_server, "/v1/chat/completions", request("openrouter/" + OR),
                        {"X-Megacook-Task-Id": "bad id!!", "X-Megacook-Task": "bad role!"})
    assert status == 200
    assert router.stats()["tasks"]["requests"] == 0


def test_task_summary_without_tasks_is_empty(router):
    tasks = router.stats()["tasks"]
    assert tasks["tasks"] == 0 and tasks["successful"] == 0
    assert tasks["requests"] == 0
    assert tasks["requests_per_successful_task"] is None
    assert tasks["retries_per_successful_task"] is None
    assert tasks["by_role"] == {}


def test_cli_usage_prints_usage_and_tasks(monkeypatch, capsys, cfg, router):
    import megacook.router as router_mod
    from megacook import cli

    cfg["server"]["port"] = 1  # nothing listens there; forces the local report
    monkeypatch.setattr(cli, "load", lambda path: cfg)
    monkeypatch.setattr(router_mod, "Router", lambda c, s: router)
    assert cli.main(["--config", "/nonexistent", "usage"]) == 0
    out = capsys.readouterr().out
    assert "TOTAL" in out and "TASKS" in out
    assert cli.main(["--config", "/nonexistent", "usage", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    # The per-provider ledger and adaptive health ride along with the usage report.
    assert set(payload) == {"usage", "tasks", "providers", "provider_health", "priority"}
