"""netrelay must enforce its loopback-only contract and bound connections.

The relay runs inside the sandbox netns, but its docstring promises
loopback-only listeners: a non-loopback --map must be refused before
anything binds, malformed maps / empty commands must fail cleanly with
no listener left up, and concurrent/idle connections must be capped.
"""
import importlib.util
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

RELAY = Path(__file__).resolve().parent.parent / "scripts" / "coding_crew" / "netrelay.py"


def load_relay():
    spec = importlib.util.spec_from_file_location("netrelay_under_test", RELAY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def relay():
    return load_relay()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def port_is_free(port):
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


# --- map validation -------------------------------------------------------

def test_parse_map_accepts_loopback_aliases(relay):
    assert relay.parse_map("127.0.0.20:443=opencode.ai:443") == (
        "127.0.0.20", 443, "opencode.ai", 443)
    assert relay.parse_map("127.0.0.1:8787=127.0.0.1:8787")[0] == "127.0.0.1"
    assert relay.parse_map("[::1]:8443=example.com:443") == (
        "::1", 8443, "example.com", 443)


@pytest.mark.parametrize("bad", [
    "0.0.0.0:18080=127.0.0.1:8787",        # wildcard bind
    "192.168.1.5:18080=example.com:443",   # LAN bind
    "10.0.0.1:18080=example.com:443",
    "[::]:18080=example.com:443",
    "localhost:18080=example.com:443",     # hostname bind, not an IP literal
    "127.0.0.1:0=example.com:443",         # port 0
    "127.0.0.1:65536=example.com:443",
    "127.0.0.1:-1=example.com:443",
    "127.0.0.1:abc=example.com:443",
    "127.0.0.1:443=example.com:0",
    "127.0.0.1:443=example.com:99999",
    "127.0.0.1:443=exa mple.com:443",      # host charset
    "127.0.0.1:443=example.com\n.evil:443",
    "127.0.0.1:443=-example.com:443",
    "127.0.0.1:443=exa_mple.com:443",
    "127.0.0.1:443=:443",                  # empty host
    "127.0.0.1:443",                       # no =
    "=example.com:443",
    "127.0.0.1:443=example.com:443=extra",
    "",
])
def test_parse_map_rejects_unsafe_or_malformed(relay, bad):
    with pytest.raises(ValueError):
        relay.parse_map(bad)


# --- main(): refuse before binding, no tracebacks -------------------------

def run_main(relay, monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["netrelay.py", *argv])
    return relay.main()


def test_main_refuses_non_loopback_bind(relay, monkeypatch, capsys):
    port = free_port()
    rc = run_main(relay, monkeypatch,
                  ["--map", f"0.0.0.0:{port}=127.0.0.1:8787", "--", "true"])
    assert rc != 0
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert port_is_free(port)


def test_main_refuses_empty_command_without_binding(relay, monkeypatch, capsys):
    port = free_port()
    rc = run_main(relay, monkeypatch,
                  ["--map", f"127.0.0.1:{port}=example.com:443", "--"])
    assert rc != 0
    assert "Traceback" not in capsys.readouterr().err
    assert port_is_free(port)


def test_main_malformed_second_map_leaves_no_listener(relay, monkeypatch, capsys):
    port = free_port()
    rc = run_main(relay, monkeypatch, [
        "--map", f"127.0.0.1:{port}=example.com:443",
        "--map", "0.0.0.0:1=example.com:443",
        "--", "true",
    ])
    assert rc != 0
    assert "Traceback" not in capsys.readouterr().err
    assert port_is_free(port)


def test_main_duplicate_bind_refused(relay, monkeypatch, capsys):
    port = free_port()
    rc = run_main(relay, monkeypatch, [
        "--map", f"127.0.0.1:{port}=example.com:443",
        "--map", f"127.0.0.1:{port}=other.example.com:443",
        "--", "true",
    ])
    assert rc != 0
    assert "Traceback" not in capsys.readouterr().err
    assert port_is_free(port)


def test_main_bind_conflict_closes_earlier_listeners(relay, monkeypatch, capsys):
    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen(1)
    first, conflict = free_port(), taken.getsockname()[1]
    try:
        rc = run_main(relay, monkeypatch, [
            "--map", f"127.0.0.1:{first}=example.com:443",
            "--map", f"127.0.0.1:{conflict}=example.com:443",
            "--", "true",
        ])
    finally:
        taken.close()
    assert rc != 0
    assert "Traceback" not in capsys.readouterr().err
    assert port_is_free(first)


def test_main_loopback_alias_map_still_works(relay, monkeypatch):
    port = free_port()
    rc = run_main(relay, monkeypatch,
                  ["--map", f"127.0.0.20:{port}=opencode.ai:443", "--", "true"])
    assert rc == 0


# --- end-to-end relay, connection cap, idle reaping -----------------------

class FakeBridge:
    """Unix-socket stand-in for netbridge: reads the JSON header, echoes."""

    def __init__(self, path):
        self.path = str(path)
        self.requests = []
        self.conns = []
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(self.path)
        self.srv.listen(16)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.srv.accept()
            except OSError:
                return
            self.conns.append(conn)
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        try:
            buf = b""
            while b"\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf += chunk
            line, _, rest = buf.partition(b"\n")
            self.requests.append(json.loads(line))
            if rest:
                conn.sendall(b"echo:" + rest)
            while True:
                data = conn.recv(4096)
                if not data:
                    return
                conn.sendall(b"echo:" + data)
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self):
        self.srv.close()
        for c in self.conns:
            try:
                c.close()
            except OSError:
                pass


def start_relay(tmp_path, maps, extra=()):
    sockdir = Path(tempfile.mkdtemp(prefix="nr-"))
    bridge = FakeBridge(sockdir / "b.sock")
    argv = [sys.executable, str(RELAY), "--sock", bridge.path, *extra]
    for m in maps:
        argv += ["--map", m]
    argv += ["--", sys.executable, "-c", "import time; time.sleep(30)"]
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return bridge, proc


def wait_listening(port, proc, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise AssertionError(
                f"netrelay exited early rc={proc.returncode}: "
                f"{proc.stderr.read().decode(errors='replace')}")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.05)
    raise AssertionError("netrelay listener never came up")


def stop(bridge, proc):
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    bridge.close()


def test_relayed_request_passes_end_to_end(tmp_path):
    port = free_port()
    bridge, proc = start_relay(tmp_path, [f"127.0.0.1:{port}=example.com:443"])
    try:
        wait_listening(port, proc)
        with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
            c.sendall(b"ping")
            assert c.recv(64) == b"echo:ping"
        assert bridge.requests[-1] == {"host": "example.com", "port": 443}
    finally:
        stop(bridge, proc)


def test_excess_connections_are_refused_not_queued(tmp_path):
    port = free_port()
    bridge, proc = start_relay(
        tmp_path, [f"127.0.0.1:{port}=example.com:443"],
        extra=["--max-connections", "1", "--idle-timeout", "10"])
    held = None
    try:
        wait_listening(port, proc)  # probe conn closes, freeing the slot
        time.sleep(0.3)
        held = socket.create_connection(("127.0.0.1", port), timeout=5)
        held.sendall(b"first")
        assert held.recv(64) == b"echo:first"
        with socket.create_connection(("127.0.0.1", port), timeout=5) as second:
            second.settimeout(5)
            second.sendall(b"second")
            try:
                got = second.recv(64)
            except ConnectionResetError:
                got = b""
            assert got == b""  # refused/closed, not served
    finally:
        if held is not None:
            held.close()
        stop(bridge, proc)


def test_idle_connection_is_reaped(tmp_path):
    port = free_port()
    bridge, proc = start_relay(
        tmp_path, [f"127.0.0.1:{port}=example.com:443"],
        extra=["--idle-timeout", "0.3"])
    try:
        wait_listening(port, proc)
        with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
            c.settimeout(5)
            started = time.monotonic()
            assert c.recv(64) == b""  # closed by idle timeout, not held open
            assert time.monotonic() - started < 4
    finally:
        stop(bridge, proc)


def test_pump_idle_timeout_unit(relay):
    a, b = socket.socketpair()
    c, d = socket.socketpair()
    errors = []
    def run():
        try:
            relay.pump(a, c, idle_timeout=0.2)
        except Exception as exc:  # noqa: BLE001 - surfaced below
            errors.append(exc)
    done = threading.Thread(target=run, daemon=True)
    done.start()
    done.join(timeout=3)
    assert not done.is_alive()
    assert errors == []
    for s in (b, d):
        s.close()
