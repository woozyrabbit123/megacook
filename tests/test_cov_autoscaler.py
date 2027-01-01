"""Behavioural coverage for megacook.autoscaler error paths and lifecycle."""
import copy
import json
import os
import logging
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from megacook import autoscaler as mod
from megacook.autoscaler import (
    AdapterNotConfigured,
    Autoscaler,
    GenericAdapter,
    _parse_size_mb,
    make_adapter,
    parse_count,
    read_memory,
    read_memory_darwin,
)


class FakeAdapter:
    def __init__(self, depth=0, current=1):
        self.depth = depth
        self.current = current
        self.changes = []

    def queue_depth(self):
        if isinstance(self.depth, Exception):
            raise self.depth
        return self.depth

    def current_workers(self):
        return self.current

    def set_workers(self, n):
        self.changes.append(n)
        self.current = n


def memory(available=50000, total=64000, swap_free=1000):
    return {"available_mb": available, "total_mb": total, "swap_total_mb": 1000,
            "swap_free_mb": swap_free}


def cmd_cfg(cfg, queue="1", current="1", set_cmd="true", timeout=5):
    c = copy.deepcopy(cfg)
    ad = c["autoscaler"]["adapter"]
    ad["type"] = "command"
    ad["queue_depth"]["command"] = ["printf", queue]
    ad["current_workers"]["command"] = ["printf", current]
    ad["set_workers"]["command"] = set_cmd
    c["autoscaler"]["adapter_timeout_seconds"] = timeout
    return c


# --------------------------------------------------------------------- parse_count

@pytest.mark.parametrize("raw", ["true", "false", "-1", "1.5", '"3"', "null"])
def test_parse_count_rejects_non_integer_or_negative(raw):
    with pytest.raises(ValueError, match="non-negative integer"):
        parse_count(raw)


def test_parse_count_walks_json_path_and_lists():
    assert parse_count('{"a": {"b": 4}}', "a.b") == 4
    assert parse_count('[{"n": 7}]', "0.n") == 7


# --------------------------------------------------------------------- validate

def test_validate_reports_todo_commands_as_unconfigured(cfg):
    c = cmd_cfg(cfg)
    c["autoscaler"]["adapter"]["queue_depth"]["command"] = "echo TODO later"
    with pytest.raises(AdapterNotConfigured, match="queue_depth"):
        GenericAdapter(c["autoscaler"]).validate()


def test_validate_reports_todo_urls_as_unconfigured(cfg):
    c = copy.deepcopy(cfg)
    ad = c["autoscaler"]["adapter"]
    ad["type"] = "http"
    ad["queue_depth"]["url"] = "https://example.invalid/TODO"
    with pytest.raises(AdapterNotConfigured, match="queue_depth"):
        GenericAdapter(c["autoscaler"]).validate()


# --------------------------------------------------------------------- command adapter

def test_command_adapter_rejects_malformed_command_types(cfg):
    for bad in (123, [], ["echo", 2]):
        c = cmd_cfg(cfg)
        c["autoscaler"]["adapter"]["queue_depth"]["command"] = bad
        with pytest.raises(ValueError, match="shell string or an argument array"):
            GenericAdapter(c["autoscaler"]).queue_depth()


def test_command_adapter_kills_process_group_on_timeout(cfg, monkeypatch):
    # Bounded capture reads a real pipe: the fake leader never writes and
    # never exits, so the adapter deadline must kill its process group.
    read_fd, write_fd = os.pipe()

    class FakeProc:
        pid = 4242
        returncode = None
        stdout = os.fdopen(read_fd, "rb")

        def poll(self):
            return None

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 0

    killed = []
    c = cmd_cfg(cfg, timeout=0.2)
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **k: FakeProc())
    monkeypatch.setattr(mod.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    try:
        with pytest.raises(RuntimeError, match="timed out"):
            GenericAdapter(c["autoscaler"]).queue_depth()
    finally:
        os.close(write_fd)
    assert killed == [(4242, signal.SIGKILL)]


def test_command_adapter_nonzero_exit_raises(cfg, monkeypatch):
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"out")
    os.close(write_fd)

    class FakeProc:
        pid = 1
        returncode = 3
        stdout = os.fdopen(read_fd, "rb")

        def poll(self):
            return 3

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 3

    killed = []
    monkeypatch.setattr(mod.subprocess, "Popen", lambda *a, **k: FakeProc())
    monkeypatch.setattr(mod.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    with pytest.raises(RuntimeError, match="exited with status 3"):
        GenericAdapter(cfg["autoscaler"]).current_workers()


# --------------------------------------------------------------------- http adapter

def test_http_adapter_rejects_non_loopback_http_and_embedded_credentials(cfg):
    for url in ("http://example.com/depth", "https://user:pass@example.com/depth"):
        c = copy.deepcopy(cfg)
        ad = c["autoscaler"]["adapter"]
        ad["type"] = "http"
        ad["queue_depth"]["url"] = url
        with pytest.raises(ValueError, match="HTTPS or loopback HTTP"):
            GenericAdapter(c["autoscaler"]).queue_depth()


def test_http_adapter_missing_token_env_raises(cfg, monkeypatch):
    monkeypatch.delenv("MEGACOOK_TEST_TOKEN", raising=False)
    c = copy.deepcopy(cfg)
    ad = c["autoscaler"]["adapter"]
    ad["type"] = "http"
    ad["queue_depth"]["url"] = "http://127.0.0.1:9/depth"
    ad["queue_depth"]["token_env"] = "MEGACOOK_TEST_TOKEN"
    with pytest.raises(RuntimeError, match="MEGACOOK_TEST_TOKEN is missing"):
        GenericAdapter(c["autoscaler"]).queue_depth()


def test_http_adapter_unknown_kind_raises(cfg):
    c = copy.deepcopy(cfg)
    ad = c["autoscaler"]["adapter"]
    ad["type"] = "ftp"
    ad["queue_depth"]["url"] = "https://example.invalid/depth"
    with pytest.raises(ValueError, match="unsupported adapter type ftp"):
        GenericAdapter(c["autoscaler"]).queue_depth()


def test_http_adapter_sends_bearer_token_and_worker_body(cfg, monkeypatch):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _record(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode() if length else ""
            calls.append({"method": self.command, "path": self.path,
                          "auth": self.headers.get("Authorization"),
                          "body": body})
            return body

        def do_GET(self):
            self._record()
            payload = (b'{"q": {"depth": 3}}' if self.path == "/depth"
                       else b'{"workers": 2}')
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            self._record()
            payload = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    monkeypatch.setenv("MEGACOOK_TEST_TOKEN", "dummy-token")
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        c = copy.deepcopy(cfg)
        ad = c["autoscaler"]["adapter"]
        ad["type"] = "http"
        ad["queue_depth"].update(url=f"{base}/depth", json_path="q.depth",
                                 token_env="MEGACOOK_TEST_TOKEN")
        ad["current_workers"].update(url=f"{base}/current", json_path="workers",
                                     token_env="MEGACOOK_TEST_TOKEN")
        ad["set_workers"].update(url=f"{base}/set", token_env="MEGACOOK_TEST_TOKEN")
        adapter = make_adapter(c)
        assert adapter.queue_depth() == 3
        assert adapter.current_workers() == 2
        adapter.set_workers(4)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert [call["path"] for call in calls] == ["/depth", "/current", "/set"]
    assert all(call["auth"] == "Bearer dummy-token" for call in calls)
    assert calls[0]["method"] == "GET" and calls[2]["method"] == "POST"
    assert json.loads(calls[2]["body"]) == {"workers": 4}


# --------------------------------------------------------------------- make_adapter

def test_make_adapter_rejects_plugin_without_module_and_name(cfg):
    c = copy.deepcopy(cfg)
    c["autoscaler"]["adapter"] = {"type": "plugin", "plugin": "no_colon"}
    with pytest.raises(AdapterNotConfigured, match="module:Class"):
        make_adapter(c)


# --------------------------------------------------------------------- memory helpers

def test_macos_run_delegates_to_subprocess(monkeypatch):
    seen = []

    def fake_run(args, **kwargs):
        seen.append((args, kwargs))
        return "sentinel"

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    assert mod._macos_run(["sysctl", "-n", "hw.memsize"]) == "sentinel"
    assert seen[0][0] == ["sysctl", "-n", "hw.memsize"]
    assert seen[0][1]["capture_output"] is True and seen[0][1]["text"] is True


def test_parse_size_mb_units_and_bad_values():
    assert _parse_size_mb("2048.00M") == 2048.0
    assert _parse_size_mb("1024K") == 1.0
    assert _parse_size_mb("2G") == 2048.0
    assert _parse_size_mb("1048576") == 1.0
    assert _parse_size_mb("abcM") is None
    assert _parse_size_mb("12X") is None


def test_read_memory_darwin_falls_back_when_swap_and_vm_stat_fail():
    responses = [
        SimpleNamespace(returncode=0, stdout="4294967296\n"),
        OSError("swap unavailable"),
        OSError("vm_stat unavailable"),
    ]
    calls = []

    def run(args):
        calls.append(args)
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    result = read_memory_darwin(run=run)
    assert result == {"available_mb": 2048.0, "total_mb": 4096.0,
                      "swap_total_mb": 0.0, "swap_free_mb": 0.0}
    assert calls == [["sysctl", "-n", "hw.memsize"],
                     ["sysctl", "-n", "vm.swapusage"], ["vm_stat"]]


def test_read_memory_darwin_total_failure_raises_runtime_error():
    calls = []

    def run(args):
        calls.append(args)
        raise OSError("sysctl not available")

    with pytest.raises(RuntimeError, match="cannot read macOS memory"):
        read_memory_darwin(run=run)
    assert calls == [["sysctl", "-n", "hw.memsize"]]


def test_read_memory_darwin_total_nonzero_status_raises():
    with pytest.raises(RuntimeError, match="sysctl hw.memsize failed"):
        read_memory_darwin(run=lambda args: SimpleNamespace(returncode=1, stdout=""))


def test_read_memory_uses_darwin_reader_when_proc_meminfo_absent(monkeypatch):
    sentinel = {"available_mb": 123.0, "total_mb": 456.0,
                "swap_total_mb": 0.0, "swap_free_mb": 0.0}
    monkeypatch.setattr(mod.sys, "platform", "darwin")
    monkeypatch.setattr(mod.Path, "exists", lambda self: False)
    monkeypatch.setattr(mod, "read_memory_darwin", lambda: sentinel)
    assert read_memory() == sentinel


def test_read_memory_requires_mem_available(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal:       1024 kB\nSwapTotal:       0 kB\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="MemAvailable missing"):
        read_memory(str(p))


# --------------------------------------------------------------------- tick paths

def test_tick_builds_adapter_lazily_when_none(cfg, store, env, monkeypatch):
    fake = FakeAdapter(depth=0, current=1)
    built = []
    monkeypatch.setattr(mod, "make_adapter", lambda c: built.append(c) or fake)
    a = Autoscaler(cfg, store, None, lambda: memory(), env, loadavg=lambda: 0.1)
    decision = a.tick()
    assert built == [cfg]
    assert a.adapter is fake
    assert decision["queue_depth"] == 0 and decision["current_workers"] == 1


@pytest.mark.parametrize("depth", [True, -1, "3"])
def test_tick_rejects_invalid_adapter_counts_and_resets_pending(cfg, store, env, depth):
    a = Autoscaler(cfg, store, FakeAdapter(depth=depth, current=1),
                   lambda: memory(), env, loadavg=lambda: 0.1)
    a.pending_direction, a.pending_count = 1, 2
    with pytest.raises(ValueError, match="invalid count"):
        a.tick()
    assert a.pending_direction == 0 and a.pending_count == 0


def test_tick_resets_pending_when_adapter_raises(cfg, store, env):
    a = Autoscaler(cfg, store, FakeAdapter(depth=RuntimeError("adapter down"), current=1),
                   lambda: memory(), env, loadavg=lambda: 0.1)
    a.pending_direction, a.pending_count = -1, 1
    with pytest.raises(RuntimeError, match="adapter down"):
        a.tick()
    assert a.pending_direction == 0 and a.pending_count == 0


def test_tick_allows_one_worker_when_a_full_task_is_affordable(cfg, store, env, monkeypatch):
    c = copy.deepcopy(cfg)
    c["autoscaler"]["requests_per_task"] = 100
    c["autoscaler"]["quota_safety_fraction"] = 0.001
    monkeypatch.setattr(mod, "remaining_capacity",
                        lambda cfg, store, env: [{"remaining": 100, "pacing_factor": 1.0}])
    a = Autoscaler(c, store, FakeAdapter(depth=0, current=0),
                   lambda: memory(), env, loadavg=lambda: 0.1)
    decision = a.tick()
    assert decision["quota_cap"] == 1
    assert decision["remaining_daily_requests"] == 100


# --------------------------------------------------------------------- run loop

def _run_setup(cfg, store, adapter=None, **over):
    c = copy.deepcopy(cfg)
    c["autoscaler"]["interval_seconds"] = 0
    for key, value in over.items():
        c["autoscaler"][key] = value
    return Autoscaler(c, store, adapter or FakeAdapter(), lambda: memory(), {},
                      loadavg=lambda: 0.1)


def test_run_records_adapter_not_configured_in_dry_run_and_stops(cfg, store, monkeypatch, caplog):
    handlers = {}
    monkeypatch.setattr(mod.signal, "signal", lambda sig, fn: handlers.setdefault(sig, fn))
    a = _run_setup(cfg, store, dry_run=True)
    calls = []

    def tick():
        calls.append(1)
        if len(calls) == 1:
            raise AdapterNotConfigured("TODO: configure adapter")
        handlers[signal.SIGTERM](signal.SIGTERM, None)
        return {"ok": True}

    monkeypatch.setattr(a, "tick", tick)
    with caplog.at_level(logging.WARNING, logger="megacook"):
        a.run()
    state = json.loads(store.get_state("autoscaler"))
    assert state["status"] == "adapter_not_configured"
    assert "TODO: configure adapter" in state["message"]
    assert state["dry_run"] is True
    assert len(calls) == 2


def test_run_live_mode_exits_when_adapter_not_configured(cfg, store, monkeypatch):
    monkeypatch.setattr(mod.signal, "signal", lambda sig, fn: None)
    a = _run_setup(cfg, store, dry_run=False)
    monkeypatch.setattr(a, "tick", lambda: (_ for _ in ()).throw(
        AdapterNotConfigured("no adapter")))
    with pytest.raises(SystemExit) as exc:
        a.run()
    assert exc.value.code == 2
    state = json.loads(store.get_state("autoscaler"))
    assert state["status"] == "adapter_not_configured" and state["dry_run"] is False


def test_run_logs_generic_failures_and_continues_until_signal(cfg, store, monkeypatch, caplog):
    handlers = {}
    monkeypatch.setattr(mod.signal, "signal", lambda sig, fn: handlers.setdefault(sig, fn))
    a = _run_setup(cfg, store)
    errors = [RuntimeError("boom"), KeyError("unexpected"), None]
    calls = []

    def tick():
        calls.append(1)
        err = errors.pop(0)
        if err is not None:
            raise err
        handlers[signal.SIGTERM](signal.SIGTERM, None)
        return {"ok": True}

    monkeypatch.setattr(a, "tick", tick)
    with caplog.at_level(logging.ERROR, logger="megacook"):
        a.run()
    assert len(calls) == 3
    text = caplog.text
    assert "autoscaler cycle failed (RuntimeError)" in text and "boom" in text
    assert "autoscaler cycle failed (KeyError)" in text
