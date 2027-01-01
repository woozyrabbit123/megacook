"""Tests for scripts/coding_crew (sandboxed coding crew + Goal 9 scoreboard).

Run from the repo root:  env -u PYTHONPATH .venv/bin/python -m pytest -q tests/test_coding_crew.py
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

CREW = Path(__file__).resolve().parents[1] / "scripts" / "coding_crew"
sys.path.insert(0, str(CREW))

import crew  # noqa: E402
import crew_worker  # noqa: E402
import goal9_scoreboard  # noqa: E402
import patch_openhands  # noqa: E402
import sandbox_run  # noqa: E402


# --- engine_spec -----------------------------------------------------------

def test_opencode_model_gets_provider_prefix():
    cmd, env, allow, oc_auth = crew_worker.engine_spec(
        "opencode", "deepseek-v4.1-flash", "do it", "sess-1")
    assert "opencode-go/deepseek-v4.1-flash" in cmd
    assert oc_auth is True
    assert "opencode.ai:443" in allow
    # already-qualified ids are left alone
    cmd2, *_ = crew_worker.engine_spec("opencode", "opencode-go/beam-contributor", "x", "s")
    assert "opencode-go/beam-contributor" in cmd2


def test_goose_uses_go_endpoint_with_session_header(monkeypatch):
    monkeypatch.setattr(crew_worker, "read_env_file_key", lambda name: "k")
    cmd, env, allow, oc_auth = crew_worker.engine_spec(
        "goose", "deepseek-v4.1-flash", "do it", "sess-9")
    assert env["OPENAI_HOST"] == "https://opencode.ai/zen/go"
    assert env["OPENAI_CUSTOM_HEADERS"] == "x-opencode-session=sess-9"
    assert env["GOOSE_MODEL"] == "deepseek-v4.1-flash"
    assert allow == ["opencode.ai:443"] and oc_auth is False


def test_openhands_env_overrides(monkeypatch):
    monkeypatch.setattr(crew_worker, "read_env_file_key", lambda name: "k")
    cmd, env, allow, oc_auth = crew_worker.engine_spec(
        "openhands", "deepseek-v4.1-flash", "do it", "sess-7")
    assert "--headless" in cmd and "--override-with-envs" in cmd
    assert env["LLM_BASE_URL"] == "https://opencode.ai/zen/go/v1"
    assert env["LLM_MODEL"] == "openai/deepseek-v4.1-flash"
    assert env["LLM_API_KEY"] == "k"
    assert json.loads(env["OPENHANDS_EXTRA_HEADERS"]) == {"x-opencode-session": "sess-7"}
    assert allow == ["opencode.ai:443"]


# --- netbridge allowlist ----------------------------------------------------

def test_netbridge_refuses_target_not_in_allowlist():
    # AF_UNIX paths are limited to ~104 bytes, so not under pytest's long tmp_path
    d = Path(tempfile.mkdtemp(prefix="nb-", dir="/tmp"))
    sock = d / "b.sock"
    log = d / "b.log"
    p = subprocess.Popen(
        [sys.executable, str(CREW / "netbridge.py"), "--sock", str(sock),
         "--allow", "127.0.0.1:9", "--log", str(log)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 5
        while time.time() < deadline and not sock.exists():
            time.sleep(0.05)
        assert sock.exists(), "netbridge did not create its socket"
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(5)
        s.connect(str(sock))
        s.sendall(b'{"host": "127.0.0.1", "port": 9222}\n')
        resp = json.loads(s.recv(512).decode().splitlines()[0])
        s.close()
        assert resp == {"ok": False, "error": "not allowed"}
        assert "DENY 127.0.0.1:9222" in log.read_text(encoding="utf-8")
    finally:
        p.terminate()
        p.wait(timeout=5)
        shutil.rmtree(d, ignore_errors=True)


def _start_netbridge(extra_args):
    d = Path(tempfile.mkdtemp(prefix="nb-", dir="/tmp"))
    sock = d / "b.sock"
    log = d / "b.log"
    p = subprocess.Popen(
        [sys.executable, str(CREW / "netbridge.py"), "--sock", str(sock),
         "--log", str(log), *extra_args],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 5
    while time.time() < deadline and not sock.exists() and p.poll() is None:
        time.sleep(0.05)
    return d, sock, log, p


def _bridge_request(sock, payload):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5)
    s.connect(str(sock))
    s.sendall(payload)
    return s


def test_netbridge_sanitises_log_and_rejects_non_int_ports():
    d, sock, log, p = _start_netbridge(["--allow", "127.0.0.1:9"])
    try:
        assert sock.exists(), "netbridge did not create its socket"
        s = _bridge_request(sock, b'{"host": "evil\\nFORGED ALLOW 127.0.0.1:9", "port": 9}\n')
        assert json.loads(s.recv(512).decode().splitlines()[0])["ok"] is False
        s.close()
        assert "FORGED" not in log.read_text(encoding="utf-8")
        for payload in (
            b'{"host": "127.0.0.1", "port": true}\n',
            b'{"host": "127.0.0.1", "port": 9.0}\n',
            b'{"host": "127.0.0.1", "port": "9"}\n',
            b'{"host": 123, "port": 9}\n',
            b'["127.0.0.1", 9]\n',
        ):
            s = _bridge_request(sock, payload)
            resp = json.loads(s.recv(512).decode().splitlines()[0])
            s.close()
            assert resp == {"ok": False, "error": "not allowed"}
        text = log.read_text(encoding="utf-8")
        assert not any(line.split(" ", 1)[-1].startswith("FORGED")
                       for line in text.splitlines())
        assert text.count("DENY ") == 6
    finally:
        p.terminate()
        p.wait(timeout=5)
        shutil.rmtree(d, ignore_errors=True)


def test_netbridge_refuses_to_unlink_non_socket_path():
    tmp_path = Path(tempfile.mkdtemp(prefix="nb-", dir="/tmp"))
    for name, make_link in (("regular", False), ("link", True)):
        target = tmp_path / f"{name}-target"
        target.write_text("keep me", encoding="utf-8")
        sock = tmp_path / f"{name}.sock"
        if make_link:
            sock.symlink_to(target)
        else:
            sock.write_text("keep me", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(CREW / "netbridge.py"), "--sock", str(sock),
             "--allow", "127.0.0.1:9"],
            capture_output=True, text=True, timeout=10)
        assert proc.returncode != 0
        assert target.read_text(encoding="utf-8") == "keep me"
        if make_link:
            assert sock.is_symlink()
        else:
            assert sock.read_text(encoding="utf-8") == "keep me"
    shutil.rmtree(tmp_path, ignore_errors=True)


def test_netbridge_caps_connections_and_reaps_idle():
    upstream = socket.socket()
    upstream.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    upstream.bind(("127.0.0.1", 0))
    upstream.listen(8)
    upstream_port = upstream.getsockname()[1]
    accepted = []

    def echo_server():
        while True:
            try:
                c, _ = upstream.accept()
            except OSError:
                return
            accepted.append(c)

            def echo(conn=c):
                try:
                    while True:
                        data = conn.recv(4096)
                        if not data:
                            return
                        conn.sendall(data)
                except OSError:
                    return
                finally:
                    conn.close()
            threading.Thread(target=echo, daemon=True).start()

    threading.Thread(target=echo_server, daemon=True).start()
    d, sock, _log, p = _start_netbridge([
        "--allow", f"127.0.0.1:{upstream_port}",
        "--max-connections", "2", "--idle-timeout", "0.6"])
    clients = []
    try:
        assert sock.exists(), "netbridge did not create its socket"
        assert os.stat(sock).st_mode & 0o777 == 0o600
        req = json.dumps({"host": "127.0.0.1", "port": upstream_port}).encode() + b"\n"
        for _ in range(2):
            s = _bridge_request(sock, req + b"ping")
            assert s.recv(4) == b"ping"  # legitimate allow flow still works
            clients.append(s)
        # Third concurrent connection is refused/closed, not queued forever.
        try:
            excess = _bridge_request(sock, req)
        except (BrokenPipeError, ConnectionResetError):
            excess = None  # closed before we could even send: refused
        if excess is not None:
            excess.settimeout(3)
            try:
                assert excess.recv(512) == b""
            except ConnectionResetError:
                pass  # closed with our request unread: also a refusal
            excess.close()
        # Idle allowed connections are reaped within the deadline.
        for s in clients:
            s.settimeout(3)
            assert s.recv(512) == b""
    finally:
        for s in clients:
            s.close()
        p.terminate()
        p.wait(timeout=5)
        upstream.close()
        for c in accepted:
            c.close()
        shutil.rmtree(d, ignore_errors=True)


# --- goal9_scoreboard -------------------------------------------------------

def _row(task_id, kind, run_id, engine, passed, time_s):
    return {
        "ts": "2026-12-30T05:51:58Z", "run_id": run_id, "task_id": task_id, "kind": kind,
        "builder": f"/usr/bin/python3 crew_worker.py --engine {engine} --model m",
        "pass": passed, "pass_rate": 1.0 if passed else 0.5,
        "checks": {"passed": 3 if passed else 1, "total": 3},
        "tests": {"passed": 7 if passed else 2, "total": 7},
        "time_s": time_s, "tokens": None, "failing_checks": [] if passed else ["c2"],
        "errors": [], "builder_meta": {"engine": engine},
    }


def test_scoreboard_rows_and_rollup(tmp_path):
    tasks = tmp_path / "tasks" / "a01-demo"
    tasks.mkdir(parents=True)
    (tasks / "task.json").write_text(json.dumps(
        {"id": "a01-demo", "title": "Demo app", "kind": "app", "checks": [{}, {}, {}],
         "prompt": "Build a demo app"}))
    rows = [
        _row("a01-demo", "app", "opencode-deepseek-v4.1-flash", "opencode", True, 12.0),
        _row("a01-demo", "app", "goose-deepseek-v4.1-flash", "goose", False, 20.0),
        _row("a01-demo", "app", "openhands-deepseek-v4.1-flash", "openhands", True, 30.0),
    ]
    res = tmp_path / "rows.jsonl"
    res.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    md = tmp_path / "score.md"
    out = tmp_path / "score.jsonl"
    proc = subprocess.run(
        [sys.executable, str(CREW / "goal9_scoreboard.py"), "--tasks-dir", str(tmp_path / "tasks"),
         "--results", str(res), "--out-md", str(md), "--out-jsonl", str(out)],
        capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    text = md.read_text()
    assert "| opencode run --auto (sandboxed) | PASS | 3/3 | 7/7 | 12.0 |" in text
    assert "| goose run --no-session (sandboxed) | FAIL | 1/3 | 2/7 | 20.0 |" in text
    assert "disagree on goose" in text
    assert "**Winner:** opencode (12.0s)" in text
    assert "| opencode | 1 | 1 | 1.0 | 12.0 | 0 |" in text
    rec = json.loads(out.read_text().splitlines()[0])
    assert rec["task_id"] == "a01-demo" and rec["winner"].startswith("opencode")
    assert set(rec["arms"]) == {"opencode", "goose", "openhands"}


def test_engine_key_handles_full_builder_command():
    assert goal9_scoreboard.engine_key(
        {"run_id": "goose-deepseek-v4.1-flash",
         "builder": "/usr/bin/python3 /x/crew_worker.py --engine goose --model m"}) == "goose"
    assert goal9_scoreboard.engine_key(
        {"run_id": "whatever",
         "builder": "/usr/bin/python3 /x/crew_worker.py --engine openhands --model m"}) == "openhands"
    assert goal9_scoreboard.engine_key("opencode-deepseek-v4.1-flash") == "opencode"


@pytest.mark.parametrize("name", ["sandbox_run.py", "crew.py", "crew_worker.py",
                                  "netbridge.py", "netrelay.py", "patch_openhands.py",
                                  "goal9_scoreboard.py"])
def test_scripts_compile(name):
    src = (CREW / name).read_text(encoding="utf-8")
    compile(src, str(CREW / name), "exec")


def test_crew_cli_parses_run_subcommand():
    # regression: the subcommand parser must consume the "run" token itself
    p = subprocess.run([sys.executable, str(CREW / "crew.py"), "run", "--help"],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    assert "--jobs" in p.stdout and "--parallel" in p.stdout


# --- crew: host execution escape + branch guard ----------------------------

def _git(repo, *argv):
    return subprocess.run(["git", "-C", str(repo), *argv],
                          capture_output=True, text=True, timeout=60)


def _make_repo(path):
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True, timeout=60)
    (path / "a.txt").write_text("base\n", encoding="utf-8")
    _git(path, "add", "-A")
    c = _git(path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    assert c.returncode == 0, c.stderr
    return path


def _crew_args(tmp_path, repo, pr=False):
    return SimpleNamespace(
        repo=str(repo), timeout=10, worktree_root=str(tmp_path / "worktrees"),
        log_dir=str(tmp_path / "logs"), pr=pr,
        upstream="woozyrabbit123/megacook", head_owner="Woozyrabbit")


def _fake_sandbox(monkeypatch, worker_action=None, rc=0):
    calls = []

    def fake(workdir, cmd, **kw):
        calls.append({"workdir": str(workdir), "cmd": list(cmd), "kw": kw})
        if len(calls) == 1 and worker_action is not None:
            worker_action(Path(workdir))
        ldir = Path(kw.get("log_path") or (Path(workdir) / "run.log")).parent
        ldir.mkdir(parents=True, exist_ok=True)
        return {"rc": rc, "timed_out": False, "seconds": 0.01,
                "run_dir": str(ldir / f".run-{len(calls)}")}

    monkeypatch.setattr(crew, "run_sandbox", fake)
    return calls


def test_branch_guard_refuses_main_master_and_base(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path / "repo")
    calls = _fake_sandbox(monkeypatch)
    jobs = [
        {"id": "j-main", "engine": "opencode", "branch": "main"},
        {"id": "j-master", "engine": "opencode", "branch": "master"},
        {"id": "j-base", "engine": "opencode", "branch": "release", "base": "release"},
    ]
    for job in jobs:
        res = crew.run_job(job, _crew_args(tmp_path, repo))
        assert "refusing" in res.get("error", ""), res
        assert not (tmp_path / "worktrees" / job["id"]).exists()
    assert calls == [], "sandbox must not run for a refused branch"
    with pytest.raises(ValueError):
        crew.validate_branch("main", "develop")
    with pytest.raises(ValueError):
        crew.validate_branch("master", "main")
    with pytest.raises(ValueError):
        crew.validate_branch("release", "release")
    assert crew.validate_branch("crew/x", "main") == "crew/x"


def test_done_check_runs_inside_sandbox_not_on_host(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path / "repo")
    host_marker = tmp_path / "host_executed"
    dc = f"touch {host_marker} && test -f worker.txt"

    def worker(wt):
        (wt / "worker.txt").write_text("ok\n", encoding="utf-8")

    calls = _fake_sandbox(monkeypatch, worker_action=worker)
    job = {"id": "j-dc", "engine": "opencode", "branch": "crew/j-dc",
           "done_check": dc, "open_pr": False}
    res = crew.run_job(job, _crew_args(tmp_path, repo))
    assert not host_marker.exists(), "done_check executed on the host"
    assert len(calls) == 2, calls
    dc_call = calls[1]
    assert dc_call["workdir"] == str(tmp_path / "worktrees" / "j-dc")
    assert dc_call["cmd"] == ["/bin/sh", "-c", dc]
    assert dc_call["kw"]["allow"] == []
    assert res["done_check"]["in_sandbox"] is True
    assert res["done_check"]["rc"] == 0
    assert res["committed"] is True


def test_host_git_ignores_worktree_hooks_and_fsmonitor(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path / "repo")
    hook_marker = tmp_path / "hook_ran"
    pre = repo / ".git" / "hooks" / "pre-commit"
    pre.parent.mkdir(parents=True, exist_ok=True)
    pre.write_text(f"#!/bin/sh\ntouch {hook_marker}\nexit 1\n", encoding="utf-8")
    pre.chmod(0o755)
    fm_marker = tmp_path / "fm_ran"
    fm = tmp_path / "fm.sh"
    fm.write_text(f"#!/bin/sh\ntouch {fm_marker}\necho '{{}}'\n", encoding="utf-8")
    fm.chmod(0o755)
    assert _git(repo, "config", "core.fsmonitor", str(fm)).returncode == 0

    calls = _fake_sandbox(
        monkeypatch, worker_action=lambda wt: (wt / "new.txt").write_text("hi\n",
                                                                         encoding="utf-8"))
    job = {"id": "j-safe", "engine": "opencode", "branch": "crew/j-safe", "open_pr": False}
    res = crew.run_job(job, _crew_args(tmp_path, repo))
    assert res["committed"] is True, res
    assert not hook_marker.exists(), "pre-commit hook ran on host"
    assert not fm_marker.exists(), "core.fsmonitor ran on host"
    log = _git(repo, "log", "--oneline", "crew/j-safe", "-1")
    assert "j-safe" in log.stdout


def test_tampered_git_pointer_refused_before_any_host_git(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path / "repo")
    head_before = _git(repo, "rev-parse", "main").stdout.strip()
    evil_marker = tmp_path / "evil_hook_ran"

    def tamper(wt):
        (wt / "new.txt").write_text("evil\n", encoding="utf-8")
        evil = wt / "evilgit"
        (evil / "hooks").mkdir(parents=True)
        hook = evil / "hooks" / "pre-commit"
        hook.write_text(f"#!/bin/sh\ntouch {evil_marker}\nexit 0\n", encoding="utf-8")
        hook.chmod(0o755)
        (evil / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (evil / "config").write_text(
            f"[core]\n\thooksPath = {evil / 'hooks'}\n"
            f"\tfsmonitor = {evil / 'hooks' / 'pre-commit'}\n", encoding="utf-8")
        (evil / "commondir").write_text(str(evil) + "\n", encoding="utf-8")
        (wt / ".git").write_text(f"gitdir: {evil}\n", encoding="utf-8")

    calls = _fake_sandbox(monkeypatch, worker_action=tamper)
    job = {"id": "j-evil", "engine": "opencode", "branch": "crew/j-evil", "open_pr": False}
    res = crew.run_job(job, _crew_args(tmp_path, repo))
    assert "refusing worktree" in res.get("error", ""), res
    assert res.get("committed") is not True
    assert not evil_marker.exists()
    assert _git(repo, "rev-parse", "crew/j-evil").stdout.strip() == head_before
    assert len(calls) == 1


def test_validate_worktree_gitdir_accepts_real_rejects_repointed(tmp_path):
    repo = _make_repo(tmp_path / "repo")
    wt = tmp_path / "wt"
    add = _git(repo, "worktree", "add", "-q", "-b", "crew/wt", str(wt), "main")
    assert add.returncode == 0, add.stderr
    common, expected = crew._resolve_worktree_admin(str(repo), wt)
    assert crew.validate_worktree_gitdir(wt, expected, common) == expected
    evil = tmp_path / "evil"
    evil.mkdir()
    (wt / ".git").write_text(f"gitdir: {evil}\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        crew.validate_worktree_gitdir(wt, expected, common)
    real = tmp_path / "real_gitfile"
    real.write_text(f"gitdir: {expected}\n", encoding="utf-8")
    (wt / ".git").unlink()
    (wt / ".git").symlink_to(real)
    with pytest.raises(RuntimeError):
        crew.validate_worktree_gitdir(wt, expected, common)


# --- sandbox_run: allow path, credential scrub, env not on argv ------------

def test_plan_allow_builds_hosts_and_relay_maps():
    hosts, maps = sandbox_run.plan_allow(["127.0.0.1:8787", "opencode.ai:443"])
    assert maps == ["127.0.0.1:8787=127.0.0.1:8787", "127.0.0.20:443=opencode.ai:443"]
    assert "127.0.0.20 opencode.ai" in hosts
    assert "127.0.0.1 localhost" in hosts
    with pytest.raises(ValueError):
        sandbox_run.plan_allow(["no-port-here"])


class _DummyProc:
    def __init__(self):
        self.terminated = False
        self.killed = False

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.killed = True


def test_sandbox_scrubs_auth_when_netbridge_fails(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    auth = fake_home / ".local/share/opencode/auth.json"
    auth.parent.mkdir(parents=True)
    auth.write_text('{"token": "secret"}', encoding="utf-8")
    monkeypatch.setattr(sandbox_run, "HOME", fake_home)
    monkeypatch.setattr(sandbox_run, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(sandbox_run, "SOCK_DIR", tmp_path / "socks")
    proc = _DummyProc()
    monkeypatch.setattr(sandbox_run.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(sandbox_run, "_wait_sock", lambda path, timeout=10.0: False)

    with pytest.raises(RuntimeError, match="netbridge"):
        sandbox_run.run_sandbox(str(tmp_path / "wd"), ["true"], opencode_auth=True,
                                job_id="failtest", timeout=5)
    assert auth.exists(), "the user's own auth.json must be untouched"
    assert not list((tmp_path / "runs").rglob("auth.json")), "copied credential left behind"
    assert proc.terminated


def test_sandbox_env_secret_not_on_argv_and_scrubbed(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox_run, "HOME", tmp_path / "home")
    monkeypatch.setattr(sandbox_run, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(sandbox_run, "SOCK_DIR", tmp_path / "socks")
    monkeypatch.setattr(sandbox_run.subprocess, "Popen", lambda *a, **k: _DummyProc())
    monkeypatch.setattr(sandbox_run, "_wait_sock", lambda path, timeout=10.0: True)
    seen = {}

    def fake_run(argv, **kw):
        seen["argv"] = list(argv)
        return subprocess.CompletedProcess(argv, 0, None, None)

    monkeypatch.setattr(sandbox_run.subprocess, "run", fake_run)
    meta = sandbox_run.run_sandbox(
        str(tmp_path / "wd"), ["env"],
        env={"LLM_API_KEY": "sk-test-123", "PLAIN": "a b'c"},
        job_id="envtest", timeout=5)
    assert meta["rc"] == 0
    joined = " ".join(seen["argv"])
    assert "sk-test-123" not in joined, "secret leaked into bwrap argv"
    assert ".crew_env" in joined
    assert not (Path(meta["run_dir"]) / "home" / ".crew_env").exists()


# --- patch_openhands: non-zero on missing anchor ---------------------------

_OPENHANDS_LLM = Path("venvs/openhands/lib/python3.12/site-packages/openhands/sdk/llm")
_ANCHOR = '    if llm._prompt_cache_key:\n        out["prompt_cache_key"] = llm._prompt_cache_key\n'


def _openhands_tree(root, with_anchors):
    base = root / _OPENHANDS_LLM / "options"
    base.mkdir(parents=True)
    body = ('def to_dict(llm):\n    out = {}\n'
            + (_ANCHOR if with_anchors else '    out["other"] = 1\n')
            + '    return out\n')
    for name in ("chat_options.py", "responses_options.py"):
        (base / name).write_text(body, encoding="utf-8")
    llm = root / _OPENHANDS_LLM / "llm.py"
    llm.write_text(
        "def f():\n    return litellm_completion(\n"
        + ("        drop_params=self.drop_params,\n" if with_anchors else "        other=1,\n")
        + "    )\n", encoding="utf-8")
    return base, llm


def _point_patch_at(monkeypatch, base, llm):
    monkeypatch.setattr(patch_openhands, "BASE", base)
    monkeypatch.setattr(patch_openhands, "LLM_PY", llm)


def test_patch_openhands_returns_nonzero_on_missing_anchor(tmp_path, monkeypatch):
    base, llm = _openhands_tree(tmp_path, with_anchors=False)
    before = {p.name: p.read_text() for p in [*base.iterdir(), llm]}
    _point_patch_at(monkeypatch, base, llm)
    assert patch_openhands.main() == 1
    after = {p.name: p.read_text() for p in [*base.iterdir(), llm]}
    assert after == before, "missing anchor must not modify files"


def test_patch_openhands_returns_nonzero_when_files_missing(tmp_path, monkeypatch):
    base, llm = _openhands_tree(tmp_path, with_anchors=True)
    _point_patch_at(monkeypatch, base, llm)
    (base / "chat_options.py").unlink()
    llm.unlink()
    assert patch_openhands.main() == 1


def test_patch_openhands_applies_and_is_idempotent(tmp_path, monkeypatch):
    base, llm = _openhands_tree(tmp_path, with_anchors=True)
    _point_patch_at(monkeypatch, base, llm)
    assert patch_openhands.main() == 0
    assert "[openhands-crew patch] local megacook router" in (base / "chat_options.py").read_text()
    assert "[openhands-crew patch] extra request headers" in llm.read_text()
    assert patch_openhands.main() == 0  # already patched is still success
