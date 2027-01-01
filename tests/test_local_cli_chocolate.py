"""Module CLI for the local-model lifecycle: start|stop|status.

``python3 -m megacook.local_models`` was a silent no-op on main: the lane
could be configured and discovered, but an operator had no supported way to
start, stop or inspect the loopback server megacook itself manages.
"""
import json
import os
import socket
import subprocess
import sys
import time

import pytest

from megacook.local_models import main


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


FAKE_OLLAMA = '''#!{python}
import json, os
from http.server import BaseHTTPRequestHandler, HTTPServer
host, _, port = os.environ["OLLAMA_HOST"].rpartition(":")
assert host == "127.0.0.1", host
assert "OPENROUTER_API_KEY" not in os.environ, "provider keys must be scrubbed"
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        body = json.dumps({{"data": [{{"id": "fake-7b"}}, {{"id": "x:cloud"}}]}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
HTTPServer(("127.0.0.1", int(port)), H).serve_forever()
'''

FAKE_LLAMA = '''#!{python}
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
assert "--host=127.0.0.1" in args, args
port = int([a for a in args if a.startswith("--port=")][0].split("=")[1])
assert any(a.startswith("--model=") and a.endswith(".gguf") for a in args), args
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        body = json.dumps({{"data": [{{"id": "fake-gguf"}}]}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@pytest.fixture
def fake_bin(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, src in (("ollama", FAKE_OLLAMA), ("llama-server", FAKE_LLAMA)):
        p = bindir / name
        p.write_text(src.format(python=sys.executable))
        p.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.setenv("OPENROUTER_API_KEY", "must-not-leak")
    return bindir


@pytest.fixture
def state_dir(tmp_path):
    return tmp_path / "state"


def cli(state_dir, *args):
    return main([*args, "--state-dir", str(state_dir)])


def test_status_stopped_exit3_and_json(state_dir, capsys):
    assert cli(state_dir, "status", "--engine", "ollama", "--no-probe") == 3
    out = capsys.readouterr().out
    assert "ollama: stopped" in out
    assert cli(state_dir, "status", "--json", "--no-probe") == 3
    rows = json.loads(capsys.readouterr().out)
    assert [r["engine"] for r in rows] == ["ollama", "llama"]
    assert all(r["state"] == "stopped" and r["pid"] is None for r in rows)
    assert not state_dir.exists()  # status creates nothing


def test_start_status_stop_ollama_roundtrip(fake_bin, state_dir, capsys):
    port = free_port()
    assert cli(state_dir, "start", "--engine", "ollama",
               "--port", str(port), "--json") == 0
    started = json.loads(capsys.readouterr().out)
    assert started["state"] == "running" and started["answering"] is True
    assert started["endpoint"] == f"http://127.0.0.1:{port}/v1"
    assert started["models"] == ["fake-7b"]  # cloud id never offered
    pid = started["pid"]
    assert pid and pid != os.getpid()
    try:
        # Idempotent: a second start must not spawn a rival server.
        assert cli(state_dir, "start", "--engine", "ollama",
                   "--port", str(port), "--json") == 0
        again = json.loads(capsys.readouterr().out)
        assert again["pid"] == pid and again["already_running"] is True

        assert cli(state_dir, "status", "--engine", "ollama", "--json") == 0
        status = json.loads(capsys.readouterr().out)[0]
        assert status["state"] == "running" and status["answering"] is True
    finally:
        assert cli(state_dir, "stop", "--engine", "ollama") == 0
    capsys.readouterr()
    assert cli(state_dir, "status", "--engine", "ollama", "--no-probe") == 3
    # Idempotent stop.
    assert cli(state_dir, "stop", "--engine", "ollama") == 0


def test_start_llama_requires_existing_gguf(fake_bin, state_dir, tmp_path, capsys):
    port = free_port()
    assert cli(state_dir, "start", "--engine", "llama",
               "--port", str(port)) == 1
    assert "--model" in capsys.readouterr().err
    assert cli(state_dir, "start", "--engine", "llama", "--port", str(port),
               "--model", str(tmp_path / "nope.gguf")) == 1
    capsys.readouterr()
    model = tmp_path / "fake.gguf"
    model.write_bytes(b"GGUF")
    try:
        assert cli(state_dir, "start", "--engine", "llama", "--port", str(port),
                   "--model", str(model), "--json") == 0
        started = json.loads(capsys.readouterr().out)
        assert started["answering"] is True and started["models"] == ["fake-gguf"]
    finally:
        assert cli(state_dir, "stop", "--engine", "llama") == 0


def test_missing_binary_fails_without_downloading(state_dir, tmp_path,
                                                   monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert cli(state_dir, "start", "--engine", "ollama") == 1
    err = capsys.readouterr().err
    assert "ollama" in err and "not found" in err
    assert not (state_dir / "ollama.json").exists()


def test_planted_state_for_foreign_pid_is_never_signalled(state_dir, capsys):
    # A state file naming some other live process (here: us) must not let
    # stop kill it, however plausible the file looks.
    state_dir.mkdir()
    (state_dir / "ollama.json").write_text(json.dumps({
        "engine": "ollama", "pid": os.getpid(), "port": 11434,
        "endpoint": "http://127.0.0.1:11434/v1", "binary": "ollama",
        "starttime": 1,
    }))
    assert cli(state_dir, "status", "--engine", "ollama", "--no-probe") == 3
    assert "unverified" in capsys.readouterr().out
    assert cli(state_dir, "stop", "--engine", "ollama") == 1
    assert "refusing" in capsys.readouterr().err
    assert cli(state_dir, "start", "--engine", "ollama") == 1
    capsys.readouterr()
    os.kill(os.getpid(), 0)  # still alive, obviously


def test_stale_state_is_cleaned_and_start_proceeds(fake_bin, state_dir, capsys):
    # Dead pid (spawn+reap a child to get one) = stale, not unverified.
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    state_dir.mkdir()
    (state_dir / "ollama.json").write_text(json.dumps({
        "engine": "ollama", "pid": proc.pid, "port": 11434,
        "endpoint": "http://127.0.0.1:11434/v1", "binary": "ollama",
        "starttime": 1,
    }))
    assert cli(state_dir, "status", "--engine", "ollama", "--no-probe") == 3
    assert "stale" in capsys.readouterr().out
    port = free_port()
    try:
        assert cli(state_dir, "start", "--engine", "ollama",
                   "--port", str(port)) == 0
    finally:
        assert cli(state_dir, "stop", "--engine", "ollama") == 0


def test_symlinked_state_file_refused(fake_bin, state_dir, tmp_path, capsys):
    state_dir.mkdir()
    target = tmp_path / "elsewhere.json"
    target.write_text("{}")
    (state_dir / "ollama.json").symlink_to(target)
    assert cli(state_dir, "start", "--engine", "ollama") == 1
    assert "symlink" in capsys.readouterr().err


def test_bad_port_and_unknown_engine_rejected(state_dir):
    with pytest.raises(SystemExit) as e:
        cli(state_dir, "start", "--port", "70000")
    assert e.value.code == 2
    with pytest.raises(SystemExit):
        cli(state_dir, "start", "--engine", "vllm")


def test_module_cli_detaches_and_survives_parent(fake_bin, state_dir):
    """The real entry point: start in one process, status/stop in others."""
    port = free_port()
    env = {**os.environ, "PATH": os.environ["PATH"]}
    base = [sys.executable, "-m", "megacook.local_models"]
    sd = ["--state-dir", str(state_dir)]
    try:
        r = subprocess.run([*base, "start", "--engine", "ollama",
                            "--port", str(port), *sd],
                           capture_output=True, text=True, env=env, timeout=30)
        assert r.returncode == 0, r.stderr
        assert "running" in r.stdout
        r = subprocess.run([*base, "status", "--engine", "ollama", *sd],
                           capture_output=True, text=True, env=env, timeout=30)
        assert r.returncode == 0, r.stderr
        assert "running" in r.stdout and "fake-7b" in r.stdout
    finally:
        r = subprocess.run([*base, "stop", "--engine", "ollama", *sd],
                           capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0, r.stderr
    # Port is released once stop returns.
    deadline = time.time() + 5
    while True:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                pass
        except OSError:
            break
        assert time.time() < deadline, "server still listening after stop"
        time.sleep(0.05)


def test_start_refuses_port_foreign_server_answers(fake_bin, state_dir,
                                                   tmp_path, capsys):
    port = free_port()
    model = tmp_path / "fake.gguf"
    model.write_bytes(b"GGUF")
    try:
        assert cli(state_dir, "start", "--engine", "ollama",
                   "--port", str(port)) == 0
        capsys.readouterr()
        assert cli(state_dir, "start", "--engine", "llama",
                   "--port", str(port), "--model", str(model)) == 1
        assert "already answers" in capsys.readouterr().err
        assert not (state_dir / "llama.json").exists()
        # The original server is untouched.
        assert cli(state_dir, "status", "--engine", "ollama") == 0
    finally:
        assert cli(state_dir, "stop", "--engine", "ollama") == 0


def test_fifo_state_file_does_not_hang_status(state_dir, capsys):
    state_dir.mkdir(parents=True)
    os.mkfifo(state_dir / "ollama.json")
    # A planted FIFO reads as malformed/unverified, never blocks.
    assert cli(state_dir, "status", "--engine", "ollama") == 3
    assert "unverified" in capsys.readouterr().out


def test_group_writable_state_dir_tightened_on_stop(state_dir, capsys):
    state_dir.mkdir(parents=True)
    state_dir.chmod(0o770)  # group could plant state naming a foreign pid
    assert cli(state_dir, "status", "--engine", "ollama",
               "--no-probe") == 3  # read path changes nothing
    assert state_dir.stat().st_mode & 0o777 == 0o770
    assert cli(state_dir, "stop", "--engine", "ollama") == 0
    assert state_dir.stat().st_mode & 0o777 == 0o700


def test_hardlinked_log_refused_on_start(fake_bin, state_dir, tmp_path,
                                         capsys):
    state_dir.mkdir(parents=True)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me\n")
    os.link(victim, state_dir / "ollama.log")
    assert cli(state_dir, "start", "--engine", "ollama",
               "--port", str(free_port())) == 1
    assert victim.read_text() == "keep me\n"
