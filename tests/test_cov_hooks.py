"""Behavioural coverage for megacook.hooks run_command and secret_names."""

import os
import time
from pathlib import Path

import pytest

from megacook.hooks import run_command, secret_names


def _process_alive(pid):
    stat = Path(f"/proc/{pid}/stat")
    if stat.parent.exists():
        try:
            text = stat.read_text()
        except OSError:
            return False
        return text.rsplit(")", 1)[1].split()[0] != "Z"
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_secret_names_collects_heartbeat_and_provider_envs(cfg):
    cfg["heartbeat"] = {"secret_env": "MEGACOOK_HEARTBEAT_SECRET"}
    cfg["providers"] = {
        "openrouter": {"api_key_env": "OPENROUTER_API_KEY"},
        "cloudflare": {"api_key_env": "CLOUDFLARE_API_TOKEN",
                       "account_id_env": "CLOUDFLARE_ACCOUNT_ID"},
        "local": {"base_url": "http://127.0.0.1"},
    }
    assert secret_names(cfg) == [
        "CLOUDFLARE_ACCOUNT_ID",
        "CLOUDFLARE_API_TOKEN",
        "MEGACOOK_HEARTBEAT_SECRET",
        "OPENROUTER_API_KEY",
    ]
    assert secret_names({}) == []


@pytest.mark.parametrize("command", ["", None, []])
def test_run_command_empty_returns_none(command):
    assert run_command(command, 5) is None


def test_run_command_rejects_invalid_command_types():
    with pytest.raises(ValueError, match="shell string or an argument array"):
        run_command(123, 5)
    with pytest.raises(ValueError, match="shell string or an argument array"):
        run_command(["echo", 1], 5)


def test_run_command_string_shell_with_env_extra_and_hide(tmp_path):
    out = tmp_path / "out.txt"
    result = run_command(
        'printf "%s:%s:%s" "$FOO" "${SECRET-missing}" "$COUNT" > "$OUT"',
        5,
        env={"FOO": "bar", "SECRET": "hidden"},
        extra={"OUT": str(out), "COUNT": 5},
        hide=["SECRET"],
    )
    assert result == 0
    assert out.read_text() == "bar:missing:5"


def test_run_command_array_success_and_nonzero_exit(tmp_path):
    out = tmp_path / "out.txt"
    assert run_command(["/bin/sh", "-c", 'printf ok > "$1"', "sh", str(out)], 5) == 0
    assert out.read_text() == "ok"

    with pytest.raises(RuntimeError, match="hook exited with status 3"):
        run_command(["/bin/sh", "-c", "exit 3"], 5)


def test_run_command_timeout_kills_process_group(tmp_path):
    pidfile = tmp_path / "child.pid"
    env = {"PIDFILE": str(pidfile), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    with pytest.raises(RuntimeError, match="hook timed out"):
        run_command(["/bin/sh", "-c", 'sleep 30 & echo $! > "$PIDFILE"; wait'], 0.2, env=env)

    child = int(pidfile.read_text().strip())
    deadline = time.monotonic() + 2.0
    while _process_alive(child) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _process_alive(child) is False
