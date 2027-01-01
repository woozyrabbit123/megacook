import copy
import json
import os
import threading
import tomllib
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pathlib import Path

import pytest

from megacook.config import DEFAULT_TEMPLATE, validate


def lock_config(path):
    path = str(path)
    os.chmod(path, 0o444)
    os.chmod(os.path.dirname(path) or ".", 0o555)
    return path
from megacook.router import Router, http_transport
from megacook.store import Store


class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc).timestamp()

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeUpstream:
    def __init__(self):
        self.calls = []
        self.responses = {}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                provider = self.path.strip("/").split("/")[0]
                fake.calls.append({
                    "provider": provider, "path": self.path, "body": body,
                    "authorization": self.headers.get("Authorization"),
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                })
                queue = fake.responses.get(provider, [])
                spec = queue.pop(0) if queue else {}
                status = spec.get("status", 200)
                self.send_response(status)
                for k, v in spec.get("headers", {}).items():
                    self.send_header(k, v)
                if status == 200 and body.get("stream"):
                    if "events" in spec:
                        events = spec["events"]
                    else:
                        events = [
                            {"id": "fake", "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]},
                            {"id": "fake", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                            "[DONE]",
                        ]
                    data = b"".join(
                        b"data: " + (e if isinstance(e, str) else json.dumps(e)).encode() + b"\n\n"
                        for e in events
                    )
                    self.send_header("Content-Type", "text/event-stream")
                elif status == 200:
                    data = json.dumps(spec.get("body", {
                        "id": "fake", "object": "chat.completion", "model": body["model"],
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                                     "finish_reason": "stop"}],
                    })).encode()
                    self.send_header("Content-Type", "application/json")
                else:
                    data = json.dumps(spec.get("body", {
                        "error": {"message": "fake upstream failure; do not store this body",
                                  "code": spec.get("code")},
                    })).encode()
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()

    def transport(self, provider, url, payload, headers, timeout):
        path = urllib.parse.urlsplit(url).path
        local = f"http://127.0.0.1:{self.server.server_address[1]}/{provider}{path}"
        return http_transport(provider, local, payload, headers, timeout)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


@pytest.fixture(scope="session", autouse=True)
def lock_default_template():
    """load(DEFAULT_TEMPLATE) requires a non-writable config file and directory.

    Tests that validate the shipped defaults load the repo's template directly;
    a git checkout is user-writable, so lock it for the session and restore.
    """
    saved = []
    for item, mode in ((DEFAULT_TEMPLATE, 0o444), (DEFAULT_TEMPLATE.parent, 0o555)):
        saved.append((item, item.stat().st_mode))
        os.chmod(item, mode)
    try:
        yield
    finally:
        for item, mode in reversed(saved):
            try:
                os.chmod(item, mode)
            except OSError:
                pass


@pytest.fixture(autouse=True)
def no_system_config(monkeypatch):
    """Discovery probes /etc/megacook first; tests must not depend on (or be
    broken by) a system layout on the machine running them. Tests for the
    system layout itself override SYSTEM_CONFIG_PATH with a tmp path.
    raising=False keeps this fixture harmless against older code."""
    monkeypatch.setattr(
        "megacook.config.SYSTEM_CONFIG_PATH",
        Path("/etc/megacook-absent-in-tests/config.toml"),
        raising=False,
    )


@pytest.fixture(autouse=True)
def clear_systemd_markers(monkeypatch):
    """Restore refuses systemd contexts; unit-test runs must not inherit them."""
    for name in ("INVOCATION_ID", "JOURNAL_STREAM", "NOTIFY_SOCKET", "MEGACOOK_AGENT"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    """Fail any test that attempts to connect outside loopback."""
    import socket
    original = socket.socket.connect

    def guarded(sock, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"external network forbidden in tests: {address}")
        return original(sock, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)


_STRICT_CONFIG_TESTS = {
    "test_non_root_owned_config_is_refused",
    "test_missing_kill_switch_directory_fails_closed",
}


@pytest.fixture(autouse=True)
def dev_config_for_unlocked_tests(request, monkeypatch):
    # Production load() requires root-owned files and an installed kill-switch directory.
    # Tests that assert those refusals run without the override.
    if request.node.name in _STRICT_CONFIG_TESTS:
        return
    monkeypatch.setenv("MEGACOOK_DEV_CONFIG", "1")
    # PR #2 CLI tests write a normal user config and then call the CLI. Lock that
    # file only for the duration of load(), then restore modes so the test can rewrite it.
    import megacook.cli as cli_mod
    real_load = cli_mod.load

    def load_locked(path=None):
        target = Path(path) if path else None
        saved = []
        if target is not None and target.exists():
            for item, mode in ((target, 0o444), (target.parent, 0o555)):
                saved.append((item, item.stat().st_mode))
                os.chmod(item, mode)
        try:
            return real_load(path)
        finally:
            for item, mode in saved:
                try:
                    os.chmod(item, mode)
                except OSError:
                    pass

    monkeypatch.setattr(cli_mod, "load", load_locked)


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    with DEFAULT_TEMPLATE.open("rb") as fh:
        c = validate(tomllib.load(fh))
    c["server"]["state_dir"] = str(tmp_path / "state")
    c["autoscaler"]["pacing_minutes"] = 0
    # Existing quota and failover tests repeat identical bodies; cache tests re-enable this.
    c.setdefault("cache", {})["enabled"] = False
    c.setdefault("security", {})["kill_switch_path"] = str(tmp_path / "kill-switch")
    return c


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(cfg, clock):
    return Store(cfg, clock)


@pytest.fixture
def upstream():
    f = FakeUpstream()
    yield f
    f.close()


@pytest.fixture
def env():
    return {
        "OPENROUTER_API_KEY": "test-openrouter",
        "NOUS_API_KEY": "test-nous",
        "GROQ_API_KEY": "test-groq",
        "CLOUDFLARE_API_TOKEN": "test-cloudflare",
        "CLOUDFLARE_ACCOUNT_ID": "test-account",
        "GEMINI_API_KEY": "test-gemini",
        "COHERE_API_KEY": "test-cohere",
        "ZAI_API_KEY": "test-zai",
        "MEGACOOK_OWNER_EMAIL": "owner@example.invalid",
    }


@pytest.fixture
def sleeps():
    return []


@pytest.fixture
def router(cfg, store, upstream, env, clock, sleeps):
    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock.advance(seconds)

    return Router(cfg, store, transport=upstream.transport, env=env, rand=lambda: 0.5,
                  sleep=fake_sleep)
