"""Fail-closed bounds for megacook.hooks hook execution (issue #319).

Hooks are the alert/heartbeat external-send scripts. Their output is
discarded, secrets in ``hide`` must never reach them, and a bad timeout
must never spawn an unsupervised hook.
"""

import math
import os

import pytest

from megacook.hooks import kill_and_reap, run_command, secret_names

BAD_TIMEOUTS = [
    float("nan"), float("inf"), float("-inf"), 1e308, 10**400,
    "5", True, False, None, 0, -1, 3600.001, 10**9,
]


@pytest.mark.parametrize("timeout", BAD_TIMEOUTS)
def test_bad_timeout_rejected_before_spawn(tmp_path, timeout):
    marker = tmp_path / "spawned"
    with pytest.raises(ValueError, match="timeout"):
        run_command(["/bin/sh", "-c", f"touch {marker}"], timeout)
    assert not marker.exists()


def test_flooding_hook_output_is_discarded_not_buffered():
    # 32MiB per stream: with PIPE+communicate this is buffered and decoded
    # in the parent; with DEVNULL it is discarded by the kernel.  Completion
    # with status 0 (and no pipe deadlock) is the observable contract.
    script = ("head -c 33554432 /dev/zero; "
              "head -c 33554432 /dev/zero >&2")
    assert run_command(["/bin/sh", "-c", script], 30) == 0


def test_hook_stdin_is_devnull_eof(tmp_path):
    out = tmp_path / "stdin.txt"
    assert run_command(
        ["/bin/sh", "-c", f'cat > {out}; printf done >> {out}'], 5) == 0
    assert out.read_text() == "done"


def test_hook_streams_are_devnull(tmp_path):
    # Deterministic proof output is discarded by the kernel, not buffered
    # in the parent: all three standard streams point at /dev/null.
    out = tmp_path / "fds.txt"
    script = (f'exec 3>{out}; for fd in 0 1 2; do '
              'if [ /proc/self/fd/$fd -ef /dev/null ]; then '
              'echo /dev/null >&3; else echo other >&3; fi; done')
    assert run_command(["/bin/sh", "-c", script], 5) == 0
    assert out.read_text().splitlines() == ["/dev/null"] * 3


@pytest.mark.parametrize("hide", ["SECRET", b"SECRET", 123, [123], [""], [None]])
def test_malformed_hide_rejected_before_spawn(tmp_path, hide):
    marker = tmp_path / "spawned"
    with pytest.raises(ValueError, match="hide"):
        run_command(["/bin/sh", "-c", f"touch {marker}"], 5,
                    env={"SECRET": "value"}, hide=hide)
    assert not marker.exists()


def test_hide_list_still_strips_secret(tmp_path):
    out = tmp_path / "out.txt"
    run_command(f'printf "%s" "${{SECRET-missing}}" > {out}', 5,
                env={"SECRET": "value"}, hide=["SECRET"])
    assert out.read_text() == "missing"


@pytest.mark.parametrize("kwargs", [
    {"env": {"A": 1}},
    {"env": {"A=B": "x"}},
    {"env": {"": "x"}},
    {"env": "not-a-dict"},
    {"extra": {"A=B": "x"}},
    {"extra": {"": "x"}},
    {"extra": [("A", "x")]},
])
def test_malformed_env_extra_rejected_before_spawn(tmp_path, kwargs):
    marker = tmp_path / "spawned"
    with pytest.raises(ValueError):
        run_command(["/bin/sh", "-c", f"touch {marker}"], 5, **kwargs)
    assert not marker.exists()


@pytest.mark.parametrize("cfg", [
    "not-a-dict",
    {"heartbeat": "x"},
    {"heartbeat": {"secret_env": ["X"]}},
    {"heartbeat": {"secret_env": 123}},
    {"providers": []},
    {"providers": {"a": "x"}},
    {"providers": {"a": {"api_key_env": ["X"]}}},
    {"providers": {"a": {"account_id_env": ""}}},
])
def test_secret_names_malformed_cfg_fails_closed(cfg):
    with pytest.raises(ValueError, match="secret"):
        secret_names(cfg)


def test_secret_names_valid_cfg_unchanged():
    cfg = {"heartbeat": {"secret_env": "HB_SECRET"},
           "providers": {"a": {"api_key_env": "A_KEY"},
                         "b": {"base_url": "http://127.0.0.1"}}}
    assert secret_names(cfg) == ["A_KEY", "HB_SECRET"]
    assert secret_names({}) == []
    assert secret_names({"heartbeat": {}, "providers": {}}) == []


def test_kill_and_reap_invalid_reap_timeout_still_kills():
    import subprocess
    proc = subprocess.Popen(["/bin/sh", "-c", "sleep 30"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            start_new_session=True)
    kill_and_reap(proc, reap_timeout=float("nan"))
    assert proc.returncode is not None


def test_valid_timeout_bounds_accepted():
    assert run_command(["/bin/sh", "-c", "true"], 3600) == 0
    assert run_command(["/bin/sh", "-c", "true"], 0.5) == 0
    assert math.isfinite(3600)
    assert os.path.exists("/bin/sh")
