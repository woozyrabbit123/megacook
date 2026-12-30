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
