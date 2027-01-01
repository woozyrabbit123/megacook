"""Regression tests for the fuzz-proven config/env validation defects.

Four defects:

1. ``server.state_dir`` was never validated: missing -> raw KeyError, non-str ->
   TypeError, empty string -> writes state into the current working directory.
2. A non-UTF-8 ``~/.config/megacook/env`` raised UnicodeDecodeError out of
   ``load_env_file``/``env_with_file`` and crashed Router startup, though the
   docstring promises an unreadable file yields ``{}``.
3. ``secgate.load_env`` had the same non-UTF-8 crash, so ``check``/``run_cli``
   raised instead of failing closed with a ``block`` verdict (exit 20).
4. Huge ints (``10**400``) passed ``_num``'s finiteness check and later raised
   OverflowError when converted to float in Store arithmetic.

Each test has a positive control proving valid config/env still works.
"""
from __future__ import annotations

import copy
import tomllib

import pytest

from megacook import config as config_mod
from megacook import secgate
from megacook import store as store_mod
from megacook.config import ConfigError, DEFAULT_TEMPLATE, load_env_file, validate

BASE = tomllib.loads(DEFAULT_TEMPLATE.read_text())


def _cfg(tmp_path):
    cfg = copy.deepcopy(BASE)
    cfg["server"]["state_dir"] = str(tmp_path / "state")
    cfg["security"]["kill_switch_path"] = str(tmp_path / "kill")
    cfg["backup"]["dir"] = str(tmp_path / "backups")
    return cfg


# ---------------------------------------------------------------------------
# 1. server.state_dir
# ---------------------------------------------------------------------------

STATE_DIR_MUTATIONS = [
    ("missing", lambda c: c["server"].pop("state_dir")),
    ("int", lambda c: c["server"].__setitem__("state_dir", 123)),
    ("list", lambda c: c["server"].__setitem__("state_dir", ["x"])),
    ("bool", lambda c: c["server"].__setitem__("state_dir", True)),
    ("none", lambda c: c["server"].__setitem__("state_dir", None)),
    ("empty", lambda c: c["server"].__setitem__("state_dir", "")),
    ("blank", lambda c: c["server"].__setitem__("state_dir", "   ")),
]


@pytest.mark.parametrize("case,mutate", STATE_DIR_MUTATIONS, ids=[m[0] for m in STATE_DIR_MUTATIONS])
def test_validate_rejects_invalid_state_dir_with_config_error(tmp_path, case, mutate):
    cfg = _cfg(tmp_path)
    mutate(cfg)
    with pytest.raises(ConfigError, match="state_dir"):
        validate(cfg)


def test_state_dir_and_store_reject_invalid_state_dir_with_config_error(tmp_path):
    for _case, mutate in STATE_DIR_MUTATIONS:
        cfg = _cfg(tmp_path)
        mutate(cfg)
        with pytest.raises(ConfigError, match="state_dir"):
            config_mod.state_dir(cfg)
        with pytest.raises(ConfigError, match="state_dir"):
            store_mod.Store(cfg)


def test_valid_state_dir_still_works(tmp_path, monkeypatch):
    # Positive control: a valid state_dir validates, resolves and stores in
    # that directory (never in the process cwd).
    cfg = validate(_cfg(tmp_path))
    resolved = config_mod.state_dir(cfg)
    assert resolved == (tmp_path / "state").expanduser()
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    store = store_mod.Store(cfg)
    assert store.path == resolved / "megacook.sqlite3"
    assert store.path.exists()
    assert list(work.iterdir()) == []


# ---------------------------------------------------------------------------
# 2. non-UTF-8 env file
# ---------------------------------------------------------------------------

def test_load_env_file_non_utf8_returns_empty(tmp_path):
    p = tmp_path / "env"
    p.write_bytes(b"# caf\xe9\nGROQ_API_KEY=abc\n")
    assert load_env_file(p) == {}
    # env_with_file must not crash either.
    assert config_mod.env_with_file({}, p) == {}


def test_load_env_file_valid_utf8_positive_control(tmp_path):
    p = tmp_path / "env"
    p.write_bytes(b"# comment\nGROQ_API_KEY=abc\nNVIDIA_API_KEY='n-key'\n")
    assert load_env_file(p) == {"GROQ_API_KEY": "abc", "NVIDIA_API_KEY": "n-key"}
    assert config_mod.env_with_file({}, p)["GROQ_API_KEY"] == "abc"


def test_router_starts_with_non_utf8_env_file(tmp_path, monkeypatch):
    bad = tmp_path / "env"
    bad.write_bytes(b"# caf\xe9\nGROQ_API_KEY=abc\n")
    monkeypatch.setenv("MEGACOOK_ENV_FILE", str(bad))
    cfg = validate(_cfg(tmp_path))
    store = store_mod.Store(cfg)
    from megacook.router import Router

    router = Router(cfg, store)
    assert isinstance(router.env, dict)


def test_router_env_file_positive_control(tmp_path, monkeypatch):
    good = tmp_path / "env"
    good.write_bytes(b"GROQ_API_KEY=good-key\n")
    monkeypatch.setenv("MEGACOOK_ENV_FILE", str(good))
    cfg = validate(_cfg(tmp_path))
    store = store_mod.Store(cfg)
    from megacook.router import Router

    router = Router(cfg, store)
    assert router.env.get("GROQ_API_KEY") == "good-key"


# ---------------------------------------------------------------------------
# 3. secgate fails closed on a non-UTF-8 env file
# ---------------------------------------------------------------------------

def test_secgate_load_env_non_utf8_returns_empty(tmp_path):
    p = tmp_path / "env"
    p.write_bytes(b"GROQ_API_KEY=\xff\xfe\n")
    assert secgate.load_env(p) == {}


def test_secgate_check_fails_closed_on_non_utf8_env_file(tmp_path, monkeypatch):
    bad = tmp_path / "env"
    bad.write_bytes(b"GROQ_API_KEY=\xff\xfe\n")
    for key in ("GROQ_API_KEY", "NVIDIA_API_KEY", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"):
        monkeypatch.delenv(key, raising=False)
    real_load_env = secgate.load_env
    monkeypatch.setattr(secgate, "load_env", lambda *a, **k: real_load_env(bad))

    out = secgate.check("diff", "x")
    assert out["verdict"] == "block"
    assert "no free gpt-oss route" in out["reason"]
    assert out["model"] is None


def test_secgate_run_cli_returns_block_exit_code_on_non_utf8_env_file(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "env"
    bad.write_bytes(b"GROQ_API_KEY=\xff\xfe\n")
    for key in ("GROQ_API_KEY", "NVIDIA_API_KEY", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"):
        monkeypatch.delenv(key, raising=False)
    real_load_env = secgate.load_env
    monkeypatch.setattr(secgate, "load_env", lambda *a, **k: real_load_env(bad))

    assert secgate.run_cli("diff", "x") == secgate.EXIT_CODES["block"] == 20
    assert "SECGATE BLOCK" in capsys.readouterr().out


def test_secgate_env_none_still_honours_process_env_positive_control(tmp_path, monkeypatch):
    # #179: env=None must still let an exported key win over a (corrupt) file.
    bad = tmp_path / "env"
    bad.write_bytes(b"GROQ_API_KEY=\xff\xfe\n")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "g-exported")
    real_load_env = secgate.load_env
    monkeypatch.setattr(secgate, "load_env", lambda *a, **k: real_load_env(bad))
    assert secgate.attempts() == [("groq", "openai/gpt-oss-120b"), ("groq", "openai/gpt-oss-20b")]


# ---------------------------------------------------------------------------
# 4. huge ints overflow float conversion
# ---------------------------------------------------------------------------

HUGE_INT_PATHS = [
    ("ranking.half_life_seconds", ("ranking", "half_life_seconds")),
    ("server.backoff_base_seconds", ("server", "backoff_base_seconds")),
    ("server.backoff_max_seconds", ("server", "backoff_max_seconds")),
    ("adaptive.half_life_seconds", ("adaptive", "half_life_seconds")),
    ("cache.ttl_seconds", ("cache", "ttl_seconds")),
]


@pytest.mark.parametrize("path,keys", HUGE_INT_PATHS, ids=[p[0] for p in HUGE_INT_PATHS])
def test_validate_rejects_out_of_float_range_numbers(tmp_path, path, keys):
    cfg = _cfg(tmp_path)
    section, key = keys
    cfg.setdefault(section, {})[key] = 10 ** 400
    with pytest.raises(ConfigError, match="finite number"):
        validate(cfg)


def test_huge_int_overflow_paths_are_rejected_before_store(tmp_path):
    # These were the concrete OverflowError crashes: ranking/provider health
    # float() the half-life, and cool() multiplies backoff by a float.
    cfg = _cfg(tmp_path)
    cfg["ranking"]["half_life_seconds"] = 10 ** 400
    with pytest.raises(ConfigError):
        validate(cfg)

    cfg = _cfg(tmp_path)
    cfg["adaptive"]["half_life_seconds"] = 10 ** 400
    with pytest.raises(ConfigError):
        validate(cfg)

    cfg = _cfg(tmp_path)
    cfg["server"]["backoff_base_seconds"] = 10 ** 400
    cfg["server"]["backoff_max_seconds"] = 10 ** 400
    with pytest.raises(ConfigError):
        validate(cfg)


def test_float_range_positive_control(tmp_path):
    # A large but float-representable value still validates and works.
    cfg = _cfg(tmp_path)
    cfg["ranking"]["half_life_seconds"] = 10 ** 300
    v = validate(cfg)
    st = store_mod.Store(v)
    st.record("openrouter", "x:free", True, 0.5)
    ranking = st.ranking([("openrouter", "x:free")])
    assert len(ranking) == 1
    assert validate(_cfg(tmp_path))["server"]["host"] == "127.0.0.1"
