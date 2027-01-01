"""provision.ENV_TEMPLATE must have a slot for every shipped provider key.

Expected variables are derived from megacook/config.toml (each provider's
api_key_env / account_id_env and the heartbeat secret_env) so a new provider
stanza cannot ship without its line in the provisioned env file. INSTALL.md's
"Add keys" block is checked against the same template so the two stay in sync.
"""
import re
import tomllib
from pathlib import Path

from megacook import config, provision

REPO = Path(__file__).resolve().parents[1]
CONFIG_TOML = REPO / "megacook" / "config.toml"
INSTALL_MD = REPO / "INSTALL.md"


def _load_config():
    return tomllib.loads(CONFIG_TOML.read_text(encoding="utf-8"))


def _env_lines(text):
    """Map env var name -> full line from an env-file block (comments skipped)."""
    lines = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name = stripped.split("=", 1)[0].strip()
        assert name not in lines, f"duplicate env var {name} in env block"
        lines[name] = line
    return lines


def _template_lines():
    return _env_lines(provision.ENV_TEMPLATE)


def _install_md_raw_lines():
    text = INSTALL_MD.read_text(encoding="utf-8")
    match = re.search(r"```ini\n(.*?)```", text, re.S)
    assert match, "INSTALL.md has no ```ini env block"
    return [line.strip() for line in match.group(1).splitlines()]


def _install_md_block_lines():
    """Map env var name -> full line from the ```ini block in INSTALL.md."""
    return _env_lines("\n".join(_install_md_raw_lines()))


def _expected_vars(cfg):
    expected = set()
    for provider in cfg.get("providers", {}).values():
        for field in ("api_key_env", "account_id_env"):
            if provider.get(field):
                expected.add(provider[field])
    secret = cfg.get("heartbeat", {}).get("secret_env")
    if secret:
        expected.add(secret)
    return expected


def test_env_template_mentions_every_shipped_provider_key():
    cfg = _load_config()
    expected = _expected_vars(cfg)
    # Sanity: the derived set must not be empty, or the check proves nothing.
    assert "OPENROUTER_API_KEY" in expected
    missing = sorted(expected - set(_template_lines()))
    assert not missing, f"ENV_TEMPLATE missing env var(s): {missing}"


def test_env_template_disabled_providers_marked_ships_disabled():
    cfg = _load_config()
    raw_lines = [line.strip() for line in provision.ENV_TEMPLATE.splitlines()]
    for name, provider in cfg.get("providers", {}).items():
        if provider.get("enabled", True):
            continue
        var = provider.get("api_key_env")
        assert var, f"disabled provider {name} has no api_key_env"
        idx = next((i for i, line in enumerate(raw_lines)
                    if line.startswith(f"{var}=")), None)
        assert idx is not None, f"ENV_TEMPLATE missing {var} ({name})"
        assert idx > 0 and raw_lines[idx - 1] == "# ships disabled", (
            f"ENV_TEMPLATE should mark {var} ({name}) with a "
            "'# ships disabled' comment line above it"
        )


def test_env_template_placeholders_are_empty():
    for name, line in _template_lines().items():
        # Match config.load_env_file: anything after '=' is the value, so an
        # inline comment would be read as a (bogus) key.
        value = line.split("=", 1)[1].strip()
        assert value == "", f"{name} must be an empty placeholder, not a value"


def test_parsed_env_template_yields_empty_values(tmp_path):
    env_path = tmp_path / "env"
    env_path.write_text(provision.ENV_TEMPLATE, encoding="utf-8")
    loaded = config.load_env_file(env_path)
    assert set(loaded) == set(_template_lines())
    assert all(v == "" for v in loaded.values()), loaded


def test_install_md_env_block_matches_env_template():
    template_lines = _template_lines()
    install_lines = _install_md_block_lines()
    assert set(install_lines) == set(template_lines), (
        f"INSTALL.md env block drift: "
        f"only in template={sorted(set(template_lines) - set(install_lines))}, "
        f"only in INSTALL.md={sorted(set(install_lines) - set(template_lines))}"
    )
    for name, line in install_lines.items():
        value = line.split("=", 1)[1].strip()
        assert value == "", f"INSTALL.md {name} must be an empty placeholder"


def test_install_md_disabled_providers_marked_ships_disabled():
    cfg = _load_config()
    raw_lines = _install_md_raw_lines()
    for name, provider in cfg.get("providers", {}).items():
        if provider.get("enabled", True):
            continue
        var = provider.get("api_key_env")
        assert var, f"disabled provider {name} has no api_key_env"
        idx = next((i for i, line in enumerate(raw_lines)
                    if line.startswith(f"{var}=")), None)
        assert idx is not None, f"INSTALL.md block missing {var} ({name})"
        assert idx > 0 and raw_lines[idx - 1] == "# ships disabled", (
            f"INSTALL.md should mark {var} ({name}) with a "
            "'# ships disabled' comment line above it"
        )
