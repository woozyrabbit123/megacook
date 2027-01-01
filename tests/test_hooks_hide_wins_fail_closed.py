"""Hide-wins and pre-spawn fail-closed bounds for megacook.hooks.

Residual gaps after the bounded-hooks work: ``extra`` was applied after
``hide`` stripping (a colliding extra key re-added a hidden secret name),
command argv / env / extra payloads reached ``Popen``/``str()`` raw, and
an interrupt during ``proc.wait`` orphaned the hook unsupervised.
"""

import subprocess

import pytest

from megacook import hooks as hooks_mod
from megacook.hooks import run_command


def test_hide_wins_over_extra_and_env(tmp_path):
    out = tmp_path / "out.txt"
    run_command(
        f'printf "%s" "${{SECRET-missing}}" > {out}', 5,
        env={"SECRET": "from-env"},
        extra={"SECRET": "from-extra"},
        hide=["SECRET"],
    )
    assert out.read_text() == "missing"


def test_hide_wins_even_when_extra_is_only_source(tmp_path):
    out = tmp_path / "out.txt"
    run_command(
        f'printf "%s:%s" "${{SECRET-missing}}" "$KEEP" > {out}', 5,
        env={},
        extra={"SECRET": "from-extra", "KEEP": "kept"},
        hide=["SECRET"],
    )
    assert out.read_text() == "missing:kept"


@pytest.mark.parametrize("command", [
    "true\x00touch marker",
    ["/bin/sh", "-c", "true\x00"],
    ["", "-c", "true"],
    ["/bin/sh", "x" * 200_000],
])
def test_malformed_command_rejected_pre_spawn(tmp_path, command):
    marker = tmp_path / "spawned"
    if isinstance(command, list) and command and command[0] == "":
        command = ["", "-c", f"touch {marker}"]
    with pytest.raises(ValueError, match="hook command"):
        run_command(command, 5)
    assert not marker.exists()


def test_too_many_argv_items_rejected_pre_spawn(tmp_path):
    marker = tmp_path / "spawned"
    command = ["/bin/sh", "-c", f"touch {marker}", "sh"] + ["x"] * 5000
    with pytest.raises(ValueError, match="hook command"):
        run_command(command, 5)
    assert not marker.exists()


def test_oversized_env_value_rejected_pre_spawn(tmp_path):
    marker = tmp_path / "spawned"
    with pytest.raises(ValueError, match="env"):
        run_command(["/bin/sh", "-c", f"touch {marker}"], 5,
                    env={"BIG": "x" * 200_000})
    assert not marker.exists()


class _HostileStr:
    def __str__(self):
        raise RuntimeError("hostile __str__")


@pytest.mark.parametrize("value", [
    None,
    10**5000,
    _HostileStr(),
    float("nan"),
    float("inf"),
    True,
    b"bytes",
    "x" * 200_000,
    "bad\x00value",
    "lone\ud800surrogate",
], ids=["none", "huge-int", "hostile-str", "nan", "inf", "bool",
        "bytes", "oversized", "nul", "surrogate"])
def test_hostile_extra_value_rejected_pre_spawn(tmp_path, value):
    marker = tmp_path / "spawned"
    with pytest.raises(ValueError, match="extra"):
        run_command(["/bin/sh", "-c", f"touch {marker}"], 5,
                    extra={"VALUE": value})
    assert not marker.exists()


def test_extra_int_still_accepted(tmp_path):
    out = tmp_path / "out.txt"
    run_command(f'printf "%s" "$COUNT" > {out}', 5,
                env={}, extra={"COUNT": 5})
    assert out.read_text() == "5"


def test_interrupt_during_wait_kills_and_reaps_hook(monkeypatch):
    real_popen = subprocess.Popen
    spawned = []

    class InterruptingProc:
        """Real sleeper whose first wait() raises KeyboardInterrupt."""

        def __init__(self, *args, **kwargs):
            self._proc = real_popen(*args, **kwargs)
            spawned.append(self._proc)

        @property
        def pid(self):
            return self._proc.pid

        @property
        def stdout(self):
            return self._proc.stdout

        @property
        def stderr(self):
            return self._proc.stderr

        @property
        def returncode(self):
            return self._proc.returncode

        def wait(self, timeout=None):
            raise KeyboardInterrupt

        def communicate(self, timeout=None):
            return self._proc.communicate(timeout=timeout)

        def kill(self):
            return self._proc.kill()

    monkeypatch.setattr(hooks_mod.subprocess, "Popen", InterruptingProc)
    try:
        with pytest.raises(KeyboardInterrupt):
            run_command(["/bin/sh", "-c", "sleep 30"], 30)
        assert spawned and spawned[0].poll() is not None
    finally:
        for proc in spawned:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
