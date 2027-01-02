"""System-layout (/etc) config discovery and doctor discovery failures (#340).

Every test here fails on post-#331 main: there is no /etc candidate, an
ENOTDIR-blocked candidate silently falls through, doctor crashes on a
discovery error, and collect_secrets reads the process env's config instead
of the inspected env's.
"""
from __future__ import annotations

import os

import pytest

import megacook.config as config_mod
from megacook import doctor
from megacook.config import DEFAULT_TEMPLATE, ConfigError, config_path


@pytest.fixture
def system_config(tmp_path, monkeypatch):
    """Point the system candidate at a tmp /etc layout (not created yet)."""
    path = tmp_path / "etc" / "megacook" / "config.toml"
    # raising=False so these tests also run (and fail) against main, which
    # has no SYSTEM_CONFIG_PATH yet.
    monkeypatch.setattr(config_mod, "SYSTEM_CONFIG_PATH", path, raising=False)
    return path


def _user_config(tmp_path, kind="xdg"):
    if kind == "xdg":
        path = tmp_path / "xdg" / "megacook" / "config.toml"
        env = {"XDG_CONFIG_HOME": str(tmp_path / "xdg"),
               "HOME": str(tmp_path / "empty-home")}
    else:
        path = tmp_path / "home" / ".config" / "megacook" / "config.toml"
        env = {"HOME": str(tmp_path / "home")}
    path.parent.mkdir(parents=True)
    path.touch()
    return path, env


def test_system_config_wins_over_xdg_and_home(system_config, tmp_path):
    system_config.parent.mkdir(parents=True)
    system_config.touch()
    _user_config(tmp_path, "xdg")
    home_config, _ = _user_config(tmp_path, "home")
    assert home_config.exists()
    env = {"XDG_CONFIG_HOME": str(tmp_path / "xdg"),
           "HOME": str(tmp_path / "home")}
    assert config_path(env=env) == system_config


def test_system_dir_without_config_raises_instead_of_downgrading(
        system_config, tmp_path):
    system_config.parent.mkdir(parents=True)  # dir exists, config missing
    _user_config(tmp_path, "xdg")
    env = {"XDG_CONFIG_HOME": str(tmp_path / "xdg"),
           "HOME": str(tmp_path / "empty-home")}
    with pytest.raises(ConfigError, match="is missing"):
        config_path(env=env)


def test_no_system_dir_falls_through_to_xdg_then_template(
        system_config, tmp_path):
    # With a system config present it wins; once the whole system dir is
    # gone, discovery falls through exactly as before.
    system_config.parent.mkdir(parents=True)
    system_config.touch()
    xdg_config, env = _user_config(tmp_path, "xdg")
    assert config_path(env=env) == system_config
    system_config.unlink()
    system_config.parent.rmdir()
    assert config_path(env=env) == xdg_config
    empty_env = {"XDG_CONFIG_HOME": str(tmp_path / "no-xdg"),
                 "HOME": str(tmp_path / "no-home")}
    assert config_path(env=empty_env) == DEFAULT_TEMPLATE


def test_explicit_and_env_override_ignore_broken_system_config(
        system_config, tmp_path):
    system_config.parent.mkdir(parents=True)  # broken: dir but no config
    env = {"HOME": str(tmp_path / "empty-home")}
    with pytest.raises(ConfigError, match="is missing"):
        config_path(env=env)
    explicit = tmp_path / "explicit.toml"
    assert config_path(explicit, env=env) == explicit
    override = tmp_path / "override.toml"
    assert config_path(env={**env, "MEGACOOK_CONFIG": str(override)}) == override


@pytest.mark.parametrize("shape", ["dangling-symlink", "directory", "fifo"])
def test_broken_system_config_fails_closed(system_config, tmp_path, shape):
    system_config.parent.mkdir(parents=True)
    if shape == "dangling-symlink":
        system_config.symlink_to(tmp_path / "does-not-exist.toml")
        match = "config symlink"
    elif shape == "directory":
        system_config.mkdir()
        match = "not a regular file"
    else:
        os.mkfifo(system_config)
        match = "not a regular file"
    _user_config(tmp_path, "xdg")
    env = {"XDG_CONFIG_HOME": str(tmp_path / "xdg"),
           "HOME": str(tmp_path / "empty-home")}
    with pytest.raises(ConfigError, match=match):
        config_path(env=env)


@pytest.mark.parametrize("shape", ["regular-file", "dangling-symlink",
                                   "symlink-to-file"])
def test_broken_system_dir_fails_closed(system_config, tmp_path, shape):
    system_config.parent.parent.mkdir(parents=True)
    if shape == "regular-file":
        system_config.parent.touch()
    elif shape == "dangling-symlink":
        system_config.parent.symlink_to(tmp_path / "missing-dir")
    else:
        target = tmp_path / "a-file"
        target.touch()
        system_config.parent.symlink_to(target)
    _user_config(tmp_path, "xdg")
    env = {"XDG_CONFIG_HOME": str(tmp_path / "xdg"),
           "HOME": str(tmp_path / "empty-home")}
    with pytest.raises(ConfigError):
        config_path(env=env)


def test_system_dir_symlink_to_real_dir_is_followed(system_config, tmp_path):
    real = tmp_path / "real-etc-megacook"
    real.mkdir()
    (real / "config.toml").touch()
    system_config.parent.parent.mkdir(parents=True)
    system_config.parent.symlink_to(real, target_is_directory=True)
    assert config_path(env={"HOME": str(tmp_path / "empty-home")}) == system_config
    # Same link, config removed: the system dir exists, so missing raises.
    (real / "config.toml").unlink()
    with pytest.raises(ConfigError, match="is missing"):
        config_path(env={"HOME": str(tmp_path / "empty-home")})


def test_enotdir_xdg_candidate_raises_instead_of_falling_through(
        system_config, tmp_path):
    # $XDG_CONFIG_HOME/megacook is a regular file; a home config exists and
    # must not silently shadow the blocked XDG candidate.
    xdg = tmp_path / "xdg"
    xdg.mkdir()
    (xdg / "megacook").touch()
    _user_config(tmp_path, "home")
    env = {"XDG_CONFIG_HOME": str(xdg), "HOME": str(tmp_path / "home")}
    with pytest.raises(ConfigError, match="non-directory"):
        config_path(env=env)


def test_enotdir_xdg_root_raises(system_config, tmp_path):
    xdg = tmp_path / "xdg-file"
    xdg.touch()
    _user_config(tmp_path, "home")
    env = {"XDG_CONFIG_HOME": str(xdg), "HOME": str(tmp_path / "home")}
    with pytest.raises(ConfigError, match="non-directory"):
        config_path(env=env)


def test_enotdir_home_candidate_raises(system_config, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".config").touch()  # blocks ~/.config/megacook/config.toml
    with pytest.raises(ConfigError, match="non-directory"):
        config_path(env={"HOME": str(home)})


def _fake_gpu():
    return {"available": False, "error": "no gpu in test"}


def _env_config_row(report):
    return next(c for c in report["checks"] if c["name"] == "env.config")


def test_doctor_reports_missing_system_config_instead_of_crashing(
        system_config, tmp_path):
    system_config.parent.mkdir(parents=True)  # dir exists, config missing
    report = doctor.run_doctor(
        env={"HOME": str(tmp_path / "empty-home")},
        env_file=str(tmp_path / "env-missing"),
        gpu_probe=_fake_gpu,
    )
    row = _env_config_row(report)
    assert row["status"] == "fail"
    assert "is missing" in row["detail"]
    assert "built-in defaults" in row["detail"]
    assert report["config"]["source"] == "built-in defaults"
    assert report["config"]["error"] is not None
    assert report["ok"] is False


def test_doctor_reports_dangling_xdg_symlink_instead_of_crashing(
        system_config, tmp_path):
    xdg = tmp_path / "xdg" / "megacook"
    xdg.mkdir(parents=True)
    (xdg / "config.toml").symlink_to(tmp_path / "does-not-exist.toml")
    report = doctor.run_doctor(
        env={"XDG_CONFIG_HOME": str(tmp_path / "xdg"),
             "HOME": str(tmp_path / "empty-home")},
        env_file=str(tmp_path / "env-missing"),
        gpu_probe=_fake_gpu,
    )
    row = _env_config_row(report)
    assert row["status"] == "fail"
    assert "built-in defaults" in row["detail"]
    assert report["config"]["source"] == "built-in defaults"
    assert report["ok"] is False


def test_collect_secrets_uses_inspected_env_config(system_config, tmp_path,
                                                    monkeypatch):
    # The inspected env's config references a credential name that does not
    # match doctor's secret-name pattern, so its value is only collected if
    # collect_secrets reads that config. The process env points at a decoy.
    inspected = tmp_path / "inspected.toml"
    inspected.write_text(
        '[providers.custom]\napi_key_env = "CUSTOM_CREDENTIAL"\n',
        encoding="utf-8")
    decoy = tmp_path / "decoy.toml"
    decoy.write_text("[providers.other]\napi_key_env = \"OTHER_CREDENTIAL\"\n",
                     encoding="utf-8")
    monkeypatch.setenv("MEGACOOK_CONFIG", str(decoy))
    secret = "inspected-secret-value"
    env = {"MEGACOOK_CONFIG": str(inspected), "CUSTOM_CREDENTIAL": secret,
           "HOME": str(tmp_path / "empty-home")}
    secrets = doctor.collect_secrets(
        env=env, env_file=str(tmp_path / "env-missing"))
    assert secret in secrets
