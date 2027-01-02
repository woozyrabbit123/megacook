"""Chocolate: opt-in local model server lifecycle (detect/start/stop/status).

Fake ollama / llama-server binaries serve /v1/models on loopback; nothing
here downloads a model, binds a non-loopback address, or spends anything.
"""
import json
import os
import socket
import stat
import subprocess
import sys
import time

import pytest

from megacook.local_models import (
    LocalServerError,
    detect_binaries,
    server_status,
    start_server,
    stop_server,
)

FAKE_SERVER = r'''
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

record = os.environ.get("FAKE_RECORD")
if record:
    with open(record, "w") as fh:
        json.dump({"argv": sys.argv[1:],
                   "ollama_host": os.environ.get("OLLAMA_HOST")}, fh)
mode = os.environ.get("FAKE_MODE", "serve")
if mode == "exit":
    sys.exit(3)
if mode == "sleep":
    import time; time.sleep(60); sys.exit(0)
args = sys.argv[1:]
if "--port" in args:
    host = args[args.index("--host") + 1]
    port = int(args[args.index("--port") + 1])
else:  # ollama serve: OLLAMA_HOST=host:port
    host, _, port = os.environ["OLLAMA_HOST"].rpartition(":")
    port = int(port)
models = os.environ.get("FAKE_MODELS", "llama3.1:8b").split(",")

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        data = json.dumps({"object": "list", "data": [
            {"id": m, "object": "model"} for m in models if m]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

ThreadingHTTPServer((host, port), Handler).serve_forever()
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake_bin(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name in ("ollama", "llama-server"):
        p = bindir / name
        p.write_text(f"#!{sys.executable}\n" + FAKE_SERVER)
        p.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.setenv("FAKE_RECORD", str(tmp_path / "record.json"))
    return bindir


@pytest.fixture
def state_dir(tmp_path):
    return tmp_path / "state"


def recorded(tmp_path):
    return json.loads((tmp_path / "record.json").read_text())


def test_detect_binaries_finds_both_and_none(fake_bin, tmp_path):
    found = detect_binaries()
    assert found["ollama"] == str(fake_bin / "ollama")
    assert found["llama.cpp"] == str(fake_bin / "llama-server")
    empty = tmp_path / "empty"
    empty.mkdir()
    assert detect_binaries(path=str(empty)) == {"ollama": None, "llama.cpp": None}


def test_ollama_start_status_stop(fake_bin, state_dir, tmp_path):
    port = free_port()
    try:
        st = start_server("ollama", state_dir=state_dir, port=port,
                          model="llama3.1:8b", health_timeout=10)
        assert st["running"] is True and st["healthy"] is True
        assert st["endpoint"] == f"http://127.0.0.1:{port}/v1"
        assert st["models"] == ["llama3.1:8b"]
        # serve only: never pull/run (which could download), loopback pinned
        rec = recorded(tmp_path)
        assert rec["argv"] == ["serve"]
        assert rec["ollama_host"] == f"127.0.0.1:{port}"
        pidfile = state_dir / "local-model-ollama.pid"
        statefile = state_dir / "local-model-ollama.json"
        assert int(pidfile.read_text()) == st["pid"]
        assert stat.S_IMODE(statefile.stat().st_mode) == 0o600
        again = server_status("ollama", state_dir=state_dir)
        assert again["running"] is True and again["pid"] == st["pid"]
        with pytest.raises(LocalServerError, match="already running"):
            start_server("ollama", state_dir=state_dir, port=free_port(),
                         health_timeout=5)
    finally:
        out = stop_server("ollama", state_dir=state_dir)
    assert out["stopped"] is True
    assert not (state_dir / "local-model-ollama.pid").exists()
    assert not (state_dir / "local-model-ollama.json").exists()
    assert server_status("ollama", state_dir=state_dir)["running"] is False
    assert stop_server("ollama", state_dir=state_dir)["stopped"] is False
    with pytest.raises(ProcessLookupError):
        os.kill(st["pid"], 0)


def test_llama_cpp_start_status_stop(fake_bin, state_dir, tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF-fake")
    port = free_port()
    try:
        st = start_server("llama.cpp", state_dir=state_dir, port=port,
                          model_path=str(model), health_timeout=10)
        assert st["running"] is True and st["healthy"] is True
        assert st["endpoint"] == f"http://127.0.0.1:{port}/v1"
        argv = recorded(tmp_path)["argv"]
        assert argv[argv.index("-m") + 1] == str(model)
        assert argv[argv.index("--host") + 1] == "127.0.0.1"
        assert argv[argv.index("--port") + 1] == str(port)
    finally:
        assert stop_server("llama.cpp", state_dir=state_dir)["stopped"] is True


@pytest.mark.parametrize("host", ["0.0.0.0", "localhost", "192.168.1.10", "example.com"])
def test_non_loopback_host_refused_before_spawn(fake_bin, state_dir, host):
    with pytest.raises(LocalServerError):
        start_server("ollama", state_dir=state_dir, host=host, port=free_port())
    assert not list(state_dir.glob("local-model-*")) if state_dir.exists() else True


def test_missing_binary_and_bad_model_inputs_fail_closed(tmp_path, state_dir, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    with pytest.raises(LocalServerError, match="not found"):
        start_server("ollama", state_dir=state_dir, port=free_port())
    with pytest.raises(LocalServerError):
        start_server("llama.cpp", state_dir=state_dir, port=free_port(),
                     binary="/bin/true", model_path=str(tmp_path / "nope.gguf"))
    with pytest.raises(LocalServerError):
        start_server("llama.cpp", state_dir=state_dir, port=free_port(),
                     binary="/bin/true",
                     model_path="https://example.com/model.gguf")  # never download
    with pytest.raises(LocalServerError):
        start_server("ollama", state_dir=state_dir, port=free_port(),
                     binary="/bin/true", model="gpt-oss:120b-cloud")
    assert server_status("ollama", state_dir=state_dir)["running"] is False


def test_server_exiting_immediately_cleans_state(fake_bin, state_dir, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "exit")
    with pytest.raises(LocalServerError):
        start_server("ollama", state_dir=state_dir, port=free_port(),
                     health_timeout=10)
    assert not (state_dir / "local-model-ollama.json").exists()
    assert not (state_dir / "local-model-ollama.pid").exists()


def test_health_timeout_kills_process_and_cleans_state(fake_bin, state_dir, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "sleep")
    started = time.monotonic()
    with pytest.raises(LocalServerError, match="healthy"):
        start_server("ollama", state_dir=state_dir, port=free_port(),
                     health_timeout=1.0)
    assert time.monotonic() - started < 20
    assert not (state_dir / "local-model-ollama.json").exists()
    assert server_status("ollama", state_dir=state_dir)["running"] is False


def test_ollama_model_not_present_locally_never_downloads(fake_bin, state_dir, tmp_path):
    with pytest.raises(LocalServerError, match="never downloads"):
        start_server("ollama", state_dir=state_dir, port=free_port(),
                     model="qwen2.5:7b", health_timeout=10)
    assert recorded(tmp_path)["argv"] == ["serve"]  # no pull was attempted
    assert server_status("ollama", state_dir=state_dir)["running"] is False


def test_stale_state_from_dead_pid_is_replaced(fake_bin, state_dir):
    state_dir.mkdir(parents=True)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (state_dir / "local-model-ollama.json").write_text(json.dumps({
        "engine": "ollama", "pid": dead.pid, "proc_starttime": "1",
        "endpoint": "http://127.0.0.1:11434/v1", "host": "127.0.0.1",
        "port": 11434, "binary": "/bin/true", "model": None}))
    assert server_status("ollama", state_dir=state_dir)["running"] is False
    port = free_port()
    try:
        st = start_server("ollama", state_dir=state_dir, port=port, health_timeout=10)
        assert st["running"] is True and st["pid"] != dead.pid
    finally:
        stop_server("ollama", state_dir=state_dir)


def test_stop_never_kills_a_reused_pid(state_dir):
    state_dir.mkdir(parents=True)
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        (state_dir / "local-model-ollama.json").write_text(json.dumps({
            "engine": "ollama", "pid": foreign.pid, "proc_starttime": "1",
            "endpoint": "http://127.0.0.1:11434/v1", "host": "127.0.0.1",
            "port": 11434, "binary": "/bin/true", "model": None}))
        assert server_status("ollama", state_dir=state_dir)["running"] is False
        out = stop_server("ollama", state_dir=state_dir)
        assert out["stopped"] is False
        assert foreign.poll() is None  # untouched
        assert not (state_dir / "local-model-ollama.json").exists()
    finally:
        foreign.terminate()
        foreign.wait(timeout=10)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, 0, 10 ** 400,
                                 3601, "30", True])
def test_absurd_health_timeout_refused_before_spawn(fake_bin, state_dir, bad):
    # NaN in particular must not turn the health deadline into a loop
    # that never times out.
    with pytest.raises(LocalServerError):
        start_server("ollama", state_dir=state_dir, port=free_port(),
                     health_timeout=bad)
    assert server_status("ollama", state_dir=state_dir)["running"] is False


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, 301])
def test_absurd_stop_timeout_refused(state_dir, bad):
    with pytest.raises(LocalServerError):
        stop_server("ollama", state_dir=state_dir, timeout=bad)


def test_non_string_engine_and_binary_fail_closed(state_dir):
    with pytest.raises(LocalServerError):
        server_status(["ollama"], state_dir=state_dir)
    with pytest.raises(LocalServerError):
        start_server("ollama", state_dir=state_dir, port=free_port(),
                     binary=123)


def test_foreign_server_on_port_is_never_adopted(fake_bin, state_dir, tmp_path):
    port = free_port()
    try:
        st = start_server("ollama", state_dir=state_dir, port=port,
                          health_timeout=10)
        model = tmp_path / "model.gguf"
        model.write_bytes(b"GGUF-fake")
        with pytest.raises(LocalServerError, match="already answers"):
            start_server("llama.cpp", state_dir=state_dir, port=port,
                         model_path=str(model), health_timeout=5)
        # the original server is untouched and still the recorded one
        again = server_status("ollama", state_dir=state_dir)
        assert again["running"] is True and again["pid"] == st["pid"]
    finally:
        stop_server("ollama", state_dir=state_dir)


def test_planted_symlink_log_and_lock_refused(fake_bin, state_dir, tmp_path):
    state_dir.mkdir(parents=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n")
    (state_dir / "local-model-ollama.log").symlink_to(victim)
    with pytest.raises(LocalServerError):
        start_server("ollama", state_dir=state_dir, port=free_port(),
                     health_timeout=5)
    assert victim.read_text() == "keep me\n"
    (state_dir / "local-model-ollama.log").unlink()
    (state_dir / "local-model-ollama.lock").unlink()
    (state_dir / "local-model-ollama.lock").symlink_to(victim)
    with pytest.raises(LocalServerError):
        start_server("ollama", state_dir=state_dir, port=free_port(),
                     health_timeout=5)
    assert victim.read_text() == "keep me\n"
