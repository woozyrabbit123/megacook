"""MEGACOOK_KILL_SWITCH env values must fail closed (issue #305).

Only an explicit OFF spelling (0/false/no/off, empty, or unset, after
strip/lowercase) reads OFF. Every other non-empty value -- on, enabled, 2,
stop, a typo -- reads ON, matching SECURITY.md ("is set ... refuses") and
the fail-closed trust parsing in privacy.tagged_private.
"""
import pytest

from megacook import privacy
from megacook.router import RequestError
from megacook.sendguard import SendGuard, SendGuardError, reserve_external_send

OWNER = "owner@example.invalid"


@pytest.fixture
def no_switch_files(cfg, tmp_path, monkeypatch):
    """Configured and system kill-switch paths both absent."""
    cfg["security"]["kill_switch_path"] = str(tmp_path / "absent-configured")
    monkeypatch.setattr(privacy, "SYSTEM_KILL_SWITCH", str(tmp_path / "absent-system"))
    monkeypatch.delenv("MEGACOOK_KILL_SWITCH", raising=False)
    return cfg


@pytest.mark.parametrize("value", [
    "1", "true", "yes", "private",           # previously recognised
    "on", "enabled", "2", "stop",            # natural spellings (#305)
    "TRUE", " on ", "On", " enabled ",       # case / whitespace
    "ture", "disabled", "public", "none", "-1", "00",  # unknown -> ON
])
def test_kill_switch_env_on_values(no_switch_files, monkeypatch, value):
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", value)
    assert privacy.kill_switch_on(no_switch_files) is True


@pytest.mark.parametrize("value", [
    "", "   ", "0", "false", "no", "off", "FALSE", " off ", "No",
])
def test_kill_switch_env_off_values(no_switch_files, monkeypatch, value):
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", value)
    assert privacy.kill_switch_on(no_switch_files) is False


def test_kill_switch_env_unset_is_off(no_switch_files):
    assert privacy.kill_switch_on(no_switch_files) is False


def test_env_off_does_not_shadow_configured_file(no_switch_files, tmp_path, monkeypatch):
    switch = tmp_path / "configured-switch"
    switch.write_text("stop\n")
    no_switch_files["security"]["kill_switch_path"] = str(switch)
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "off")
    assert privacy.kill_switch_on(no_switch_files) is True


def test_env_off_does_not_shadow_system_file(no_switch_files, tmp_path, monkeypatch):
    system_switch = tmp_path / "system-switch"
    system_switch.write_text("stop\n")
    monkeypatch.setattr(privacy, "SYSTEM_KILL_SWITCH", str(system_switch))
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "0")
    assert privacy.kill_switch_on(no_switch_files) is True


def test_router_refuses_when_env_is_on(no_switch_files, router, upstream, monkeypatch):
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "on")
    with pytest.raises(RequestError) as e:
        router.complete({"model": "groq/openai/gpt-oss-20b",
                         "messages": [{"role": "user", "content": "hi"}]})
    assert e.value.code == "kill_switch"
    assert upstream.calls == []


def test_sendguard_refuses_when_env_is_on(no_switch_files, tmp_path, monkeypatch):
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "on")
    guard = SendGuard(OWNER, tmp_path / "keys.sqlite3",
                      kill_switch_path=str(tmp_path / "absent-configured"))
    with pytest.raises(SendGuardError, match="kill switch"):
        guard.vet({"to": OWNER, "subject": "s", "body": "b"}, "env-on-1")
    with pytest.raises(SendGuardError, match="kill switch"):
        reserve_external_send(tmp_path / "keys2.sqlite3", "env-on-2",
                              kill_switch_path=str(tmp_path / "absent-configured"))


def test_sendguard_allows_when_env_explicitly_off(no_switch_files, tmp_path, monkeypatch):
    monkeypatch.setenv("MEGACOOK_KILL_SWITCH", "off")
    guard = SendGuard(OWNER, tmp_path / "keys.sqlite3",
                      kill_switch_path=str(tmp_path / "absent-configured"))
    vetted = guard.vet({"to": OWNER, "subject": "s", "body": "b"}, "env-off-1")
    assert vetted.to == (OWNER,)
