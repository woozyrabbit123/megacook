"""Live quality feedback (#250) must not break the task-outcome endpoint.

Quality recording is opt-in, optional feedback layered on top of the
primary task outcome. A damaged/planted quality store (which the
fail-closed store work makes raise on write) must degrade to
``quality_recorded: false``, not a 500 after the task was recorded --
a client retrying on 500 would re-report the same outcome. And a
successful outcome is not a catastrophic tool-call failure, whatever
flag combination the caller sends.
"""
import json
import threading
import urllib.error
import urllib.request

from megacook.config import state_dir
from megacook.quality import QualityStore
from megacook.server import make_server

A = "openrouter/recursive/flint-v1.1:free"


def _post(router, body):
    server = make_server(router, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/megacook/task",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"{}")
    finally:
        server.shutdown()
        server.server_close()


def _enable(cfg):
    for name, provider in cfg["providers"].items():
        provider["enabled"] = name == "openrouter"
    cfg["ranking"]["quality_live_outcomes"] = True


def test_damaged_quality_store_does_not_fail_task_outcome(cfg, router, clock):
    _enable(cfg)
    # Planted directory where quality.json belongs: the store write fails.
    (state_dir(cfg) / "quality.json").mkdir(parents=True)
    status, payload = _post(router, {
        "task_id": "t-damaged", "success": True, "model": A,
        "task_class": "code"})
    assert status == 200
    assert payload["ok"] is True
    assert payload["quality_recorded"] is False


def test_successful_outcome_is_not_catastrophic(cfg, router, clock):
    _enable(cfg)
    status, payload = _post(router, {
        "task_id": "t-ok", "success": True, "model": A,
        "task_class": "tool_calling", "invalid_tool_call": True})
    assert status == 200 and payload["quality_recorded"] is True
    summary = QualityStore(state_dir(cfg) / "quality.json",
                           clock=clock).summary(A, "tool_calling")
    assert summary["samples"] == 1
    assert summary["catastrophic"] == 0


def test_failed_invalid_tool_call_still_catastrophic(cfg, router, clock):
    _enable(cfg)
    status, payload = _post(router, {
        "task_id": "t-bad", "success": False, "model": A,
        "task_class": "tool_calling", "invalid_tool_call": True})
    assert status == 200 and payload["quality_recorded"] is True
    summary = QualityStore(state_dir(cfg) / "quality.json",
                           clock=clock).summary(A, "tool_calling")
    assert summary["samples"] == 1
    assert summary["catastrophic"] == 1
