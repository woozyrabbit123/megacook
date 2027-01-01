
"""Breaker regression tests for megacook (falsification pass, 29 Dec 2026)."""
import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from megacook.config import DEFAULT_TEMPLATE, load
from megacook.server import make_server
from megacook.store import Store

ROOT = Path(__file__).resolve().parents[1]
OR = "recursive/flint-v1.1:free"


def used(store):
    return store.quota_snapshot()["openrouter"]["buckets"]["provider:openrouter"]["daily_used"]


def run_cli(cfg_path, *args, timeout=10):
    return subprocess.run(
        [sys.executable, "-m", "megacook", "--config", str(cfg_path), *args],
        cwd=ROOT, capture_output=True, text=True, timeout=timeout,
    )


@pytest.fixture
def cfg_file(cfg, tmp_path):
    import tomllib  # noqa: F401
    text = DEFAULT_TEMPLATE.read_text().replace(
        'state_dir = "~/.local/state/megacook"', f'state_dir = "{cfg["server"]["state_dir"]}"')
    conf = tmp_path / "conf"
    conf.mkdir()
    p = conf / "config.toml"
    p.write_text(text.replace("port = 8787", "port = 1"))
    p.chmod(0o444)
    conf.chmod(0o555)
    yield p
    conf.chmod(0o755)
    p.chmod(0o644)


# --- quota state loss -------------------------------------------------------

def test_deleted_quota_db_is_not_silently_reset(cfg, store):
    for _ in range(20):
        assert store.consume("openrouter", OR)
    assert used(store) == 20
    os.remove(store.path)
    with pytest.raises(Exception) as e:
        Store(cfg, store.clock)
    assert "quota" in str(e.value).lower()


def test_empty_quota_db_is_not_silently_reset(cfg, store):
    for _ in range(20):
        assert store.consume("openrouter", OR)
    store.path.write_bytes(b"")
    with pytest.raises(Exception) as e:
        Store(cfg, store.clock)
    assert "quota" in str(e.value).lower()


def test_first_start_creates_quota_db_and_marker(cfg):
    s = Store(cfg)
    assert s.path.exists() and s.path.stat().st_size > 0
    assert used(s) == 0
    # Normal restart keeps working.
    assert Store(cfg).path == s.path


def test_quota_survives_killed_writer_with_hot_journal(cfg, store):
    for _ in range(20):
        assert store.consume("openrouter", OR)
    code = f'''
import sqlite3, os, signal
db = sqlite3.connect({str(store.path)!r}, isolation_level=None)
db.execute("PRAGMA cache_size=1")
db.execute("BEGIN IMMEDIATE")
for i in range(5000):
    db.execute("INSERT INTO events(model,ts,success,latency,error) VALUES('x',1,1,1,printf('%.*c', 500, 'a'))")
db.execute("UPDATE buckets SET daily_used=0")
os.kill(os.getpid(), signal.SIGKILL)
'''
    subprocess.run([sys.executable, "-c", code], check=False)
    assert Path(str(store.path) + "-journal").exists()
    assert used(Store(cfg, store.clock)) == 20


# --- crash loop -------------------------------------------------------------

def test_corrupt_quota_db_exits_2_without_traceback(cfg, cfg_file, store):
    store.path.write_bytes(b"garbage" * 200)
    for cmd in (["router"], ["autoscaler", "--once"]):
        r = run_cli(cfg_file, *cmd)
        assert r.returncode == 2, (cmd, r.returncode, r.stderr)
        assert "Traceback" not in r.stderr
        assert "quota" in r.stderr.lower()


def test_lost_quota_db_exits_2(cfg, cfg_file, store):
    store.consume("openrouter", OR)
    os.remove(store.path)
    r = run_cli(cfg_file, "router")
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert not store.path.exists() or store.path.stat().st_size == 0


def _section(text, name):
    out, cur = [], None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            cur = s.strip("[]")
            continue
        if cur == name and s and not s.startswith("#"):
            out.append(s)
    return out


@pytest.mark.parametrize("unit", ["megacook-router.service", "megacook-autoscaler.service"])
def test_units_stop_restart_loops(unit):
    text = (ROOT / "systemd" / unit).read_text()
    u = dict(l.split("=", 1) for l in _section(text, "Unit"))
    s = dict(l.split("=", 1) for l in _section(text, "Service"))
    assert s.get("RestartPreventExitStatus") == "2"
    # Defaults are 5 starts / 10 s; with RestartSec=5 that never trips.
    interval = u.get("StartLimitIntervalSec")
    burst = u.get("StartLimitBurst")
    assert interval is not None and burst is not None, "no explicit StartLimit"
    secs = int(interval.rstrip("s")) if interval.endswith("s") or interval.isdigit() else None
    assert secs is not None and secs >= 60
    assert int(burst) <= 10
    assert "MemoryMax" in s


# --- unbounded concurrency --------------------------------------------------

class SlowUpstream:
    def __init__(self):
        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()
        self.release = threading.Event()
        up = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                with up.lock:
                    up.active += 1
                    up.peak = max(up.peak, up.active)
                up.release.wait(15)
                with up.lock:
                    up.active -= 1
                data = json.dumps({"choices": [{"message": {"role": "assistant", "content": "x"},
                                                "finish_reason": "stop"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


def test_concurrent_requests_are_bounded(cfg, store, env):
    from megacook import server as server_mod
    from megacook.router import Router, http_transport
    import urllib.parse

    up = SlowUpstream()
    port = up.server.server_address[1]

    def transport(provider, url, payload, headers, timeout):
        path = urllib.parse.urlsplit(url).path
        return http_transport(provider, f"http://127.0.0.1:{port}/{provider}{path}", payload, headers, timeout)

    for p in cfg["providers"].values():
        p["rpm"] = 100000
        p["daily"] = 100000
        for m in p["models"]:
            m["rpm"] = 100000
            m["daily"] = 100000
    router = Router(cfg, store, transport=transport, env=env)
    srv = make_server(router, port=0)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    limit = server_mod.MAX_CONNECTIONS
    results = []
    rlock = threading.Lock()

    def one():
        req = urllib.request.Request(base + "/v1/chat/completions",
                                     data=json.dumps({"model": "auto", "messages": [{"role": "user", "content": "hi"}]}).encode(),
                                     headers={"Content-Type": "application/json"})
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with op.open(req, timeout=30) as r:
                code = r.status
        except urllib.error.HTTPError as e:
            code = e.code
        except OSError:
            code = -1
        with rlock:
            results.append(code)

    n = limit + 24
    threads = [threading.Thread(target=one) for _ in range(n)]
    try:
        for t in threads:
            t.start()
        deadline = time.time() + 10
        while time.time() < deadline:
            with rlock:
                rejected = results.count(503)
            if rejected >= n - limit and up.peak >= 1:
                break
            time.sleep(0.05)
        time.sleep(0.5)
        assert up.peak <= limit, f"{up.peak} concurrent upstream calls, limit {limit}"
        with rlock:
            assert results.count(503) >= n - limit, results
    finally:
        up.release.set()
        for t in threads:
            t.join(timeout=30)
        srv.shutdown()
        srv.server_close()
    # Slots are released afterwards: a fresh request succeeds.
    assert results.count(200) == limit, results


def test_preexisting_state_dir_is_tightened_to_0700(cfg):
    import stat
    d = Path(cfg["server"]["state_dir"])
    d.mkdir(parents=True)
    os.chmod(d, 0o755)
    s = Store(cfg)
    assert stat.S_IMODE(d.stat().st_mode) == 0o700
    assert stat.S_IMODE(s.path.stat().st_mode) == 0o600
    assert stat.S_IMODE((d / "quota.initialized").stat().st_mode) == 0o600
