import os
import stat
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from megacook.config import (
    ConfigError,
    check_config_permissions,
    check_not_writable,
    config_path,
    DEFAULT_TEMPLATE,
    dev_config_override,
    env_file_path,
    provider_allowed,
)


class TestProviderAllowed:
    def test_official_provider_allowed(self):
        assert provider_allowed("openrouter") is True
        assert provider_allowed("groq") is True

    def test_unlisted_provider_denied(self):
        # Not in OFFICIAL and not in extra -> refused.
        assert provider_allowed("anthropic") is False
        assert provider_allowed("openai") is False

    def test_paid_provider_denied_even_when_declared_extra(self):
        # PAID_PROVIDERS = {"nous"}: refused even when listed in extra.
        assert provider_allowed("nous") is False
        assert provider_allowed("nous", extra=("nous",)) is False

    def test_extra_provider_allowed(self):
        assert provider_allowed("my-custom", extra=("my-custom",)) is True

    def test_unknown_provider_denied(self):
        assert provider_allowed("unknown") is False


class TestDevConfigOverride:
    def test_default_false(self):
        with patch.dict(os.environ, {}, clear=False):
            # Ensure it's not set
            if "MEGACOOK_DEV_CONFIG" in os.environ:
                del os.environ["MEGACOOK_DEV_CONFIG"]
            assert dev_config_override() is False

    def test_true_values(self):
        for val in ["1", "true", "yes", "TRUE", " True "]:
            with patch.dict(os.environ, {"MEGACOOK_DEV_CONFIG": val}):
                assert dev_config_override() is True

    def test_false_values(self):
        for val in ["0", "false", "no", ""]:
            with patch.dict(os.environ, {"MEGACOOK_DEV_CONFIG": val}):
                assert dev_config_override() is False


class TestCheckNotWritable:
    def test_missing_raises(self, tmp_path):
        p = tmp_path / "missing.toml"
        with pytest.raises(Exception, match="missing"):
            check_not_writable(p, "config")

    def test_writable_raises(self, tmp_path):
        p = tmp_path / "writable.toml"
        p.touch()
        with pytest.raises(Exception, match="writable"):
            check_not_writable(p, "config")

    def test_not_writable_passes(self, tmp_path):
        p = tmp_path / "readonly.toml"
        p.touch()
        p.chmod(0o444)
        # Should not raise
        check_not_writable(p, "config")


class TestCheckConfigPermissions:
    def test_non_root_owned_raises_unless_root(self, tmp_path):
        p = tmp_path / "config.toml"
        p.touch()
        p.chmod(0o444)
        tmp_path.chmod(0o555)
        try:
            with patch.dict(os.environ, {"MEGACOOK_DEV_CONFIG": "0"}):
                if os.geteuid() == 0:
                    assert check_config_permissions(p) == p
                else:
                    with pytest.raises(ConfigError, match="must be owned by root"):
                        check_config_permissions(p)
        finally:
            tmp_path.chmod(0o755)

    def test_dev_mode_returns_path(self, tmp_path):
        p = tmp_path / "config.toml"
        p.touch()
        p.chmod(0o444)
        tmp_path.chmod(0o555)
        try:
            with patch.dict(os.environ, {"MEGACOOK_DEV_CONFIG": "1"}):
                assert check_config_permissions(p) == p
        finally:
            tmp_path.chmod(0o755)

    def test_kill_switch_missing_dev_mode_ok(self, tmp_path):
        p = tmp_path / "config.toml"
        p.touch()
        p.chmod(0o444)
        tmp_path.chmod(0o555)
        switch = tmp_path / "kill"
        try:
            with patch.dict(os.environ, {"MEGACOOK_DEV_CONFIG": "1"}):
                assert check_config_permissions(p, kill_switch_path=str(switch)) == p
        finally:
            tmp_path.chmod(0o755)

    def test_kill_switch_missing_prod_mode_raises(self, tmp_path):
        p = tmp_path / "config.toml"
        p.touch()
        p.chmod(0o444)
        tmp_path.chmod(0o555)
        switch = tmp_path / "kill"
        try:
            with patch.dict(os.environ, {"MEGACOOK_DEV_CONFIG": "0"}):
                with pytest.raises(ConfigError, match="missing"):
                    check_config_permissions(p, kill_switch_path=str(switch))
        finally:
            tmp_path.chmod(0o755)


class TestConfigPath:
    def test_explicit_path_precedes_environment_and_xdg(self, tmp_path):
        explicit = tmp_path / "explicit.toml"
        path = config_path(
            explicit,
            env={"MEGACOOK_CONFIG": str(tmp_path / "env.toml"),
                 "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
                 "HOME": str(tmp_path / "home")},
        )
        assert path == explicit

    def test_environment_override_precedes_xdg_and_home(self, tmp_path):
        override = tmp_path / "override.toml"
        path = config_path(
            env={"MEGACOOK_CONFIG": str(override),
                 "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
                 "HOME": str(tmp_path / "home")},
        )
        assert path == override

    def test_xdg_config_home_precedes_user_config(self, tmp_path):
        xdg = tmp_path / "xdg" / "megacook" / "config.toml"
        user = tmp_path / "home" / ".config" / "megacook" / "config.toml"
        xdg.parent.mkdir(parents=True)
        user.parent.mkdir(parents=True)
        xdg.touch()
        user.touch()
        assert config_path(env={"XDG_CONFIG_HOME": str(xdg.parents[1]),
                                "HOME": str(tmp_path / "home")}) == xdg

    def test_user_config_is_used_when_xdg_config_is_absent(self, tmp_path):
        user = tmp_path / "home" / ".config" / "megacook" / "config.toml"
        user.parent.mkdir(parents=True)
        user.touch()
        assert config_path(env={"XDG_CONFIG_HOME": str(tmp_path / "empty-xdg"),
                                "HOME": str(tmp_path / "home")}) == user

    def test_repo_template_is_fallback(self, tmp_path):
        assert config_path(env={"XDG_CONFIG_HOME": str(tmp_path / "empty-xdg"),
                                "HOME": str(tmp_path / "empty-home")}) == DEFAULT_TEMPLATE

    def test_relative_xdg_config_home_is_ignored(self, tmp_path, monkeypatch):
        # XDG spec: a relative XDG_CONFIG_HOME must be ignored, never CWD-relative.
        monkeypatch.chdir(tmp_path)
        rel = Path("relative-xdg") / "megacook" / "config.toml"
        rel.parent.mkdir(parents=True, exist_ok=True)
        rel.touch()
        try:
            assert config_path(env={"XDG_CONFIG_HOME": "relative-xdg",
                                    "HOME": str(tmp_path / "empty-home")}) == DEFAULT_TEMPLATE
        finally:
            rel.unlink()

    def test_dangling_config_symlink_fails_closed(self, tmp_path):
        xdg = tmp_path / "xdg" / "megacook"
        xdg.mkdir(parents=True)
        (xdg / "config.toml").symlink_to(tmp_path / "does-not-exist.toml")
        with pytest.raises(ConfigError, match="config symlink"):
            config_path(env={"XDG_CONFIG_HOME": str(tmp_path / "xdg"),
                             "HOME": str(tmp_path / "empty-home")})

    def test_non_regular_config_candidate_fails_closed(self, tmp_path):
        xdg = tmp_path / "xdg" / "megacook"
        xdg.mkdir(parents=True)
        (xdg / "config.toml").mkdir()
        with pytest.raises(ConfigError, match="not a regular file"):
            config_path(env={"XDG_CONFIG_HOME": str(tmp_path / "xdg"),
                             "HOME": str(tmp_path / "empty-home")})

    def test_unreadable_config_candidate_fails_closed(self, tmp_path, monkeypatch):
        xdg = tmp_path / "xdg" / "megacook"
        xdg.mkdir(parents=True)
        target = xdg / "config.toml"
        target.touch()
        real_lstat = Path.lstat

        def fake_lstat(self):
            if self == target:
                raise PermissionError(13, "Permission denied", str(self))
            return real_lstat(self)

        monkeypatch.setattr(Path, "lstat", fake_lstat)
        with pytest.raises(ConfigError, match="cannot stat config candidate"):
            config_path(env={"XDG_CONFIG_HOME": str(tmp_path / "xdg"),
                             "HOME": str(tmp_path / "empty-home")})

    @pytest.mark.parametrize("xdg", ["~/myxdg", "~no_such_user_xyz/xdg", "relative-xdg"])
    def test_tilde_and_relative_xdg_are_ignored(self, xdg, tmp_path):
        # XDG spec requires an absolute path; never expand against process HOME.
        assert config_path(env={"XDG_CONFIG_HOME": xdg,
                                "HOME": str(tmp_path / "empty-home")}) == DEFAULT_TEMPLATE

    @pytest.mark.parametrize("env", [
        {}, {"HOME": ""}, {"HOME": "relhome"}, {"HOME": "~no_such_user_xyz"},
    ])
    def test_missing_or_non_absolute_home_never_leaks_process_home(self, env, tmp_path):
        assert config_path(env=env) == DEFAULT_TEMPLATE

    def test_dangling_parent_symlink_fails_closed(self, tmp_path):
        xdg = tmp_path / "xdg"
        xdg.mkdir()
        (xdg / "megacook").symlink_to(tmp_path / "missing-target")
        with pytest.raises(ConfigError, match="cannot resolve config symlink"):
            config_path(env={"XDG_CONFIG_HOME": str(xdg),
                             "HOME": str(tmp_path / "empty-home")})

    def test_missing_plain_parent_dir_is_a_normal_miss(self, tmp_path):
        assert config_path(env={"XDG_CONFIG_HOME": str(tmp_path / "no-such-xdg"),
                                "HOME": str(tmp_path / "no-such-home")}) == DEFAULT_TEMPLATE


class TestEnvFilePath:
    def test_default_path(self):
        with patch.dict(os.environ, {}, clear=False):
            if "MEGACOOK_ENV_FILE" in os.environ:
                del os.environ["MEGACOOK_ENV_FILE"]
            p = env_file_path()
            assert ".config/megacook/env" in str(p)

    def test_custom_path(self):
        with patch.dict(os.environ, {}, clear=False):
            if "MEGACOOK_ENV_FILE" in os.environ:
                del os.environ["MEGACOOK_ENV_FILE"]
            p = env_file_path("/custom/path")
            assert p == Path("/custom/path")

    def test_env_var_path(self, tmp_path):
        env_file = tmp_path / "env"
        with patch.dict(os.environ, {"MEGACOOK_ENV_FILE": str(env_file)}):
            p = env_file_path()
            assert p == env_file
