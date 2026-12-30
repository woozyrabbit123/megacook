"""Deterministic property/fuzz tests for the router config loader and task routing.

Pinned seeds, bounded iteration counts, stdlib ``random`` only (no Hypothesis).
Every failure message carries the seed, case index and repr of the input.

Oracles:

* ``config.validate`` accepts a dict or raises ``ConfigError`` — never
  AttributeError/IndexError/TypeError/KeyError — and never mutates its input;
* ``config.load`` on malformed TOML fails closed with ``TOMLDecodeError`` or
  ``ConfigError`` only, and a valid locked config still loads;
* ``Router.reload_config`` on malformed/refused configs returns False, keeps the
  old config object and refuses requests with 503 ``config_error`` until fixed;
* ``routing.classify_task`` / ``task_hint`` return typed values for arbitrary
  bodies (dict or non-dict) and headers; ``order_for_task`` never drops,
  duplicates or re-orders past the documented preference/availability rules.

One xfail(strict) test remains for the validate() non-dict finding; the
classify_task non-dict-body finding is fixed and covered by a passing test.
"""
from __future__ import annotations

import copy
import random
import re
import tomllib

import pytest

from megacook.config import ConfigError, DEFAULT_TEMPLATE, load_env_file, validate
from megacook.config import load as load_config
from megacook.router import RequestError
from megacook.routing import (
    DECISION_CLASSES,
    TASK_CLASSES,
    classify_task,
    order_for_task,
    provider_allows,
    task_hint,
)

SEED = 20261230
ITERATIONS = 250

BASE_TEXT = DEFAULT_TEMPLATE.read_text()
STATE_LINE = 'state_dir = "~/.local/state/megacook"'
assert STATE_LINE in BASE_TEXT


def _case(i, value):
    return f"fuzz seed={SEED} case={i} input={value!r}"


def _template():
    return tomllib.loads(BASE_TEXT)


def _atoms():
    return [None, True, False, 0, 1, -1, 6, 2**31, 1.5, float("nan"), float("inf"),
            "", "x", "127.0.0.1", "0.0.0.0", "http://example.com/v1", "|", "\\",
            "\x00", "\u2028", "code", [], ["x"], {}, {"x": 1},
            {"enabled": True, "host": "127.0.0.1"}]


_CONFIG_KEYS = [
    "host", "port", "state_dir", "timeout_seconds", "max_body_bytes", "backoff_base_seconds",
    "backoff_max_seconds", "enabled", "base_url", "api_key_env", "models", "id", "free",
    "rpm", "daily", "allowed_classes", "long_context_chars", "prefer", "private_providers",
    "send_tool_policy", "kill_switch_path", "redact_denylist", "command", "max_concurrency",
]


def _rand_config_value(rng, depth=0):
    atoms = _atoms()
    if depth >= 3 or rng.random() < 0.55:
        return copy.deepcopy(rng.choice(atoms))
    if rng.random() < 0.35:
        return [_rand_config_value(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return {rng.choice(_CONFIG_KEYS): _rand_config_value(rng, depth + 1)
            for _ in range(rng.randint(0, 4))}


def _rand_config(rng):
    keys = ["server", "ranking", "providers", "limits", "security", "routing",
            "tool_results", "prefix_guard", "roles", "extra_providers", "unknown_section"]
    return {rng.choice(keys): _rand_config_value(rng, 1) for _ in range(rng.randint(0, 4))}


def _collect_leaf_paths(obj, prefix=()):
    paths = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            paths.append((prefix, k))
            paths.extend(_collect_leaf_paths(v, prefix + (k,)))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            paths.extend(_collect_leaf_paths(v, prefix + (idx,)))
    return paths


def _set_path(obj, prefix, key, value):
    cur = obj
    for part in prefix:
        cur = cur[part]
    cur[key] = value


def _mutate_template(rng, rounds=2):
    cfg = _template()
    atoms = _atoms()
    for _ in range(rng.randint(1, rounds)):
        paths = _collect_leaf_paths(cfg)
        prefix, key = rng.choice(paths)
        _set_path(cfg, prefix, key, copy.deepcopy(rng.choice(atoms)))
    return cfg


def lock(p):
    """Make the config file and its directory read-only, as load() requires."""
    p.chmod(0o444)
    p.parent.chmod(0o555)


def unlock(p):
    p.parent.chmod(0o755)
    if p.exists():
        p.chmod(0o644)


def _write_locked(path, text):
    if path.exists():
        unlock(path)
    path.write_text(text)
    lock(path)


# ---------------------------------------------------------------------------
# validate(): dict inputs fail closed; non-dict inputs (xfail finding)
# ---------------------------------------------------------------------------

def test_validate_fuzz_random_config_dicts_fail_closed_and_do_not_mutate():
    rng = random.Random(SEED)
    for i in range(ITERATIONS):
        cfg = _rand_config(rng)
        before = repr(cfg)
        try:
            out = validate(cfg)
        except ConfigError:
            assert repr(cfg) == before, f"{_case(i, cfg)}: input mutated on ConfigError"
            continue
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"{_case(i, cfg)}: validate raised {type(e).__name__}: {e}")
        assert isinstance(out, dict) and out is not cfg, _case(i, cfg)
        assert isinstance(out.get("server"), dict) and isinstance(out.get("providers"), dict), \
            _case(i, cfg)
        assert repr(cfg) == before, f"{_case(i, cfg)}: input mutated on success"


def test_validate_fuzz_mutated_template_configs_fail_closed_and_do_not_mutate():
    rng = random.Random(SEED + 1)
    accepted = 0
    for i in range(ITERATIONS):
        original = _template()
        cfg = _mutate_template(rng)
        before = repr(cfg)
        try:
            out = validate(cfg)
        except ConfigError:
            assert repr(cfg) == before, f"{_case(i, cfg)}: input mutated on ConfigError"
            continue
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"{_case(i, cfg)}: validate raised {type(e).__name__}: {e}")
        accepted += 1
        assert out is not cfg and isinstance(out["providers"], dict), _case(i, cfg)
        assert repr(cfg) == before, f"{_case(i, cfg)}: input mutated on success"
        # The input was never touched, so re-validating the original template
        # context is still possible (proves validate() works on a deep copy).
        assert validate(original)["server"]["host"] == "127.0.0.1"
    assert accepted > 0, "mutation generator produced no valid configs at all"


def test_validate_positive_and_negative_controls():
    # Positive control: the shipped template validates with defaults applied.
    out = validate(_template())
    assert out["server"]["host"] == "127.0.0.1"
    assert "limits" in out and isinstance(out["providers"], dict)

    def bad(mutate):
        cfg = _template()
        mutate(cfg)
        with pytest.raises(ConfigError):
            validate(cfg)

    bad(lambda c: c.clear())  # missing required sections
    bad(lambda c: c["server"].__setitem__("host", "0.0.0.0"))
    bad(lambda c: c["server"].__setitem__("port", 0))
    bad(lambda c: c.__setitem__("server", "not a table"))
    bad(lambda c: c.__setitem__("providers", []))
    bad(lambda c: c["providers"].__setitem__("unknown_provider", {"enabled": True}))
    bad(lambda c: c["providers"].__setitem__("nous", {
        "enabled": True, "base_url": "https://api.nousresearch.com/v1",
        "api_key_env": "NOUS_API_KEY",
        "models": [{"id": "x", "free": True, "rpm": 1, "daily": 1}],
    }))
    bad(lambda c: c["providers"]["openrouter"]["models"][0].__setitem__("id", "paid/model"))
    bad(lambda c: c.__setitem__("extra_providers", {"evil": "http://evil.example/v1"}))
    bad(lambda c: c["routing"].__setitem__("long_context_chars", 0))
    bad(lambda c: c["routing"]["prefer"].__setitem__("code", "not-a-list"))


@pytest.mark.xfail(
    strict=True,
    reason="FINDING: validate() runs apply_defaults(copy.deepcopy(cfg)) before its try/except, "
           "so a non-dict top-level config raises AttributeError instead of ConfigError",
)
def test_validate_non_dict_top_level_raises_documented_config_error():
    for bad in (None, [], "x", 42, True):
        with pytest.raises(ConfigError):
            validate(bad)


# ---------------------------------------------------------------------------
# config.load(): malformed TOML/text fails closed with documented errors
# ---------------------------------------------------------------------------

_BAD_TOML = [
    "not = [toml",
    "",
    "\x00",
    "[[[",
    "server = 1",
    "[server]\nhost = \"0.0.0.0\"\n",
    "[server]\nhost = \"127.0.0.1\"\nport = 0\n",
    "port = \"x\"",
]


def test_load_valid_locked_config_positive_and_negative_controls(tmp_path):
    p = tmp_path / "config.toml"
    valid = BASE_TEXT.replace(STATE_LINE, f'state_dir = "{tmp_path / "state"}"')
    _write_locked(p, valid)
    try:
        cfg = load_config(str(p))
        assert cfg["server"]["host"] == "127.0.0.1"
    finally:
        unlock(p)

    # Missing file fails closed with ConfigError, not FileNotFoundError.
    missing = tmp_path / "missing.toml"
    with pytest.raises(ConfigError, match="missing"):
        load_config(str(missing))

    # A writable config file is refused.
    p.write_text(valid)
    try:
        with pytest.raises(ConfigError, match="must not be writable"):
            load_config(str(p))
    finally:
        p.unlink()

    # TOML syntax errors raise TOMLDecodeError; semantic errors raise ConfigError.
    _write_locked(p, "not = [toml")
    try:
        with pytest.raises(tomllib.TOMLDecodeError):
            load_config(str(p))
    finally:
        unlock(p)
    _write_locked(p, "server = 1\n")
    try:
        with pytest.raises(ConfigError):
            load_config(str(p))
    finally:
        unlock(p)


def test_load_fuzz_malformed_toml_fails_closed_with_documented_errors(tmp_path):
    rng = random.Random(SEED + 2)
    p = tmp_path / "config.toml"
    garbage = "[]=\"'{}#\n\t\x00\\ ab12.-_|"
    samples = list(_BAD_TOML)
    for _ in range(40):
        base = BASE_TEXT
        cut = rng.randint(0, max(1, len(base) * 3 // 5))
        sample = base[:cut]
        for _ in range(rng.randint(0, 4)):
            pos = rng.randint(0, len(sample))
            sample = sample[:pos] + rng.choice(garbage) + sample[pos:]
        samples.append(sample)
    samples += ["".join(rng.choice(garbage) for _ in range(rng.randint(0, 60)))
                for _ in range(25)]

    seen = {"dict": 0, "toml": 0, "config": 0}
    for i, text in enumerate(samples):
        _write_locked(p, text)
        try:
            try:
                cfg = load_config(str(p))
            except tomllib.TOMLDecodeError:
                seen["toml"] += 1
                continue
            except ConfigError:
                seen["config"] += 1
                continue
            except Exception as e:  # noqa: BLE001
                pytest.fail(f"{_case(i, text[:200])}: load raised {type(e).__name__}: {e}")
            assert isinstance(cfg, dict), _case(i, text[:200])
            seen["dict"] += 1
        finally:
            unlock(p)
    # Both documented failure modes were actually exercised, and a valid parse
    # can only ever produce a dict.
    assert seen["toml"] > 0 and seen["config"] > 0, seen


def test_load_env_file_fuzz_never_raises_and_only_valid_keys(tmp_path):
    rng = random.Random(SEED + 3)
    alphabet = "ABCxyz_019= '\"#\\\n\t-.!|export\x00\u2028"
    p = tmp_path / "env"
    for i in range(ITERATIONS):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 100)))
        p.write_text(text, encoding="utf-8")
        try:
            env = load_env_file(str(p))
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"{_case(i, text)}: load_env_file raised {type(e).__name__}: {e}")
        assert isinstance(env, dict), _case(i, text)
        for key, val in env.items():
            assert isinstance(key, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key), \
                _case(i, text)
            assert isinstance(val, str), _case(i, text)

    p.write_text("# comment\nFOO=bar\nexport BAZ=\"quoted value\"\nnot a pair\n=oops\nQUX='s'\n")
    assert load_env_file(str(p)) == {"FOO": "bar", "BAZ": "quoted value", "QUX": "s"}
    assert load_env_file(str(tmp_path / "absent")) == {}


# ---------------------------------------------------------------------------
# Router.reload_config(): bad config never serves, old config kept, requests refused
# ---------------------------------------------------------------------------

def _request(model="auto"):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}]}


def test_router_reload_config_fuzz_malformed_toml_fails_closed(tmp_path, router, cfg):
    rng = random.Random(SEED + 4)
    p = tmp_path / "config.toml"
    valid = BASE_TEXT.replace(STATE_LINE, f'state_dir = "{cfg["server"]["state_dir"]}"')
    old_cfg = router.cfg
    old_limits = router.cfg["limits"]["max_attempts_per_task"]
    garbage = "[]=\"'{}#\n\t\x00\\ ab12.-_|"

    bad_texts = list(_BAD_TOML)
    for _ in range(12):
        # Truncating within the first 60% removes required sections/tables, so the
        # document is either invalid TOML or fails validation — never loadable.
        sample = BASE_TEXT[:rng.randint(1, len(BASE_TEXT) * 3 // 5)]
        bad_texts.append(sample)
    for _ in range(8):
        bad_texts.append("".join(rng.choice(garbage) for _ in range(rng.randint(0, 50))))

    try:
        for i, text in enumerate(bad_texts):
            _write_locked(p, text)
            ok = router.reload_config(str(p))
            assert ok is False, f"{_case(i, text[:160])}: malformed config was accepted"
            assert isinstance(router.cfg_error, str) and (
                "TOMLDecodeError" in router.cfg_error or "ConfigError" in router.cfg_error), \
                f"{_case(i, text[:160])}: cfg_error={router.cfg_error!r}"
            assert router.cfg is old_cfg, f"{_case(i, text[:160])}: config swapped on failure"
            assert router.cfg["limits"]["max_attempts_per_task"] == old_limits
            with pytest.raises(RequestError) as exc:
                router.complete(_request())
            assert exc.value.status == 503 and exc.value.code == "config_error", \
                f"{_case(i, text[:160])}: {exc.value.status} {exc.value.code}"
            assert router.config_reloads == 0

        # Positive control: a valid config clears the error and is served.
        _write_locked(p, valid.replace("max_attempts_per_task = 6",
                                       "max_attempts_per_task = 2", 1))
        assert router.reload_config(str(p)) is True, router.cfg_error
        assert router.cfg_error is None
        assert router.cfg["limits"]["max_attempts_per_task"] == 2
        assert router.store.cfg is router.cfg
        assert router.config_reloads == 1
    finally:
        unlock(p)


# ---------------------------------------------------------------------------
# routing.py: classify_task / task_hint / order_for_task
# ---------------------------------------------------------------------------

def _rand_body(rng):
    atoms = _atoms()
    keys = ["messages", "tools", "reasoning_effort", "metadata", "model", "task",
            "x-extra", "unknown"]
    body = {}
    for _ in range(rng.randint(0, 4)):
        k = rng.choice(keys)
        if k == "messages":
            msgs = []
            for _ in range(rng.randint(0, 3)):
                msgs.append(rng.choice([
                    {"role": "user", "content": rng.choice(atoms)},
                    {"role": "user", "content": [{"type": "text", "text": rng.choice(atoms)},
                                                 rng.choice(atoms)]},
                    {"role": "assistant", "tool_calls": rng.choice(atoms)},
                    rng.choice(atoms),
                ]))
            body[k] = msgs if rng.random() < 0.8 else rng.choice(atoms)
        elif k == "metadata":
            body[k] = rng.choice([
                {"task": rng.choice(atoms)}, {"megacook_task": rng.choice(atoms)},
                {"task": "review"}, rng.choice(atoms),
            ])
        else:
            body[k] = copy.deepcopy(rng.choice(atoms))
    return body


def test_classify_task_fuzz_dict_bodies_and_headers_return_known_classes():
    rng = random.Random(SEED + 5)
    hdr_values = [None, "", "code", "bogus", 5, ["code"], {"x": 1}, "Long-Context", "|"]
    for i in range(ITERATIONS):
        body = _rand_body(rng)
        headers = rng.choice([
            None, [], "not-a-mapping",
            {"X-Megacook-Task": rng.choice(hdr_values)},
            {rng.choice(["x-megacook-task", "X-Other", "x-megacook-task-id"]):
             copy.deepcopy(rng.choice(_atoms()))},
        ])
        cfg = {"routing": {"long_context_chars": rng.choice([1, 12, 12000, 10**6]),
                           "prefer": {}}}
        try:
            cls = classify_task(body, headers, cfg)
            hint = task_hint(body, headers)
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"{_case(i, (body, headers, cfg))}: raised {type(e).__name__}: {e}")
        assert cls in TASK_CLASSES, _case(i, (body, headers, cfg))
        assert isinstance(hint, str), _case(i, (body, headers, cfg))


def test_classify_task_positive_and_negative_controls():
    cfg = {"routing": {"long_context_chars": 50, "prefer": {}}}
    # Positive controls: explicit hint wins, metadata hint, content/feature fallbacks.
    assert classify_task({"messages": [{"role": "user", "content": "def f(): pass"}]},
                         {"X-Megacook-Task": "review"}, cfg) == "review"
    assert classify_task({"metadata": {"task": "summarising"},
                          "messages": [{"role": "user", "content": "def f(): pass"}]},
                         {}, cfg) == "summarising"
    assert classify_task({"messages": [{"role": "user", "content": "please explain\n```x\n```"}]},
                         None, cfg) == "code"
    assert classify_task({"tools": [{"name": "t"}],
                          "messages": [{"role": "user", "content": "plain"}]}, {}, cfg) == "code"
    assert classify_task({"reasoning_effort": "high",
                          "messages": [{"role": "user", "content": "why"}]}, {}, cfg) == "reasoning"
    assert classify_task({"messages": [{"role": "user", "content": "x" * 60}]}, {}, cfg) \
        == "long_context"
    assert classify_task({"messages": [{"role": "user", "content": "hello there"}]}, {}, cfg) \
        == "chat"
    assert classify_task({"messages": [{"role": "user", "content": "give a second opinion"}]},
                         {}, cfg) == "second_opinion"
    assert classify_task({"messages": [{"role": "user", "content": "summarise this"}]},
                         {}, cfg) == "summarising"
    assert classify_task({"messages": [{"role": "user", "content": "draft a note"}]},
                         {}, cfg) == "drafting"
    assert classify_task({"messages": [{"role": "user", "content": "extract the fields"}]},
                         {}, cfg) == "extraction"

    # Negative controls: unknown/empty hints do not become classes; malformed
    # headers and non-string values are ignored, not trusted.
    assert task_hint({"messages": []}, {"X-Megacook-Task": "not-a-class"}) == "not_a_class"
    assert task_hint({"messages": []}, {"X-Megacook-Task": 5}) == ""
    assert task_hint({"messages": []}, "garbage") == ""
    assert classify_task({"messages": [{"role": "user", "content": "hi"}]},
                         {"X-Megacook-Task": "bogus"}, cfg) == "chat"
    assert classify_task({"messages": [{"role": "user", "content": "hi"}]},
                         {"X-Megacook-Task": ""}, cfg) == "chat"
    assert set(DECISION_CLASSES) <= set(TASK_CLASSES)


def test_classify_task_non_dict_body_is_total():
    for bad in (None, [], "x", 42):
        assert task_hint(bad, {}) == ""
        assert classify_task(bad, {}, {}) in TASK_CLASSES
    # Control: dict bodies keep feature detection and the chat fallback.
    assert classify_task({"reasoning_effort": "high"}, {}, {}) == "reasoning"
    assert classify_task({"tools": [{"name": "t"}]}, {}, {}) == "code"
    assert classify_task({"messages": [{"role": "user", "content": "hello"}]},
                         {}, {}) == "chat"


class _FakeStore:
    def __init__(self, statuses):
        self.statuses = statuses
        self.calls = []

    def status(self, provider, mid):
        self.calls.append((provider, mid))
        return {"available": self.statuses.get((provider, mid), True)}

    def provider_health(self, providers):
        # No recorded 429s or slow calls: every provider is healthy.
        return {}


def test_order_for_task_fuzz_preserves_preference_availability_and_allowed_classes():
    rng = random.Random(SEED + 6)
    providers = ["p1", "p2", "p3"]
    for i in range(ITERATIONS):
        models = []
        for pi, prov in enumerate(providers):
            for mi in range(rng.randint(1, 2)):
                models.append((prov, f"m{mi}"))
        ranked = list(models)
        rng.shuffle(ranked)
        task = rng.choice(["code", "chat", "review"])
        allowed_classes = {}
        cfg = {"providers": {}, "routing": {"prefer": {}}}
        for prov in providers:
            if rng.random() < 0.5:
                allowed_classes[prov] = rng.sample(
                    ["code", "chat", "review", "drafting"], rng.randint(1, 3))
                cfg["providers"][prov] = {"allowed_classes": allowed_classes[prov]}
            else:
                cfg["providers"][prov] = {}
        keys = [f"{p}/{m}" for p, m in models] + ["unknown/nope"]
        rng.shuffle(keys)
        cfg["routing"]["prefer"][task] = keys[:rng.randint(0, len(keys))]
        statuses = {(p, m): rng.random() < 0.7 for p, m in models}
        store = _FakeStore(statuses)

        try:
            out = order_for_task(cfg, store, models, ranked, task)
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"{_case(i, (cfg, models, ranked, task, statuses))}: "
                        f"order_for_task raised {type(e).__name__}: {e}")

        # Independent expected order from the docstring contract.
        allowed = [(p, m) for p, m in models if provider_allows(cfg, p, task)]
        by_key = {f"{p}/{m}": (p, m) for p, m in models}
        preferred = []
        for key in cfg["routing"]["prefer"][task]:
            pair = by_key.get(key)
            if pair and pair in allowed and pair not in preferred:
                preferred.append(pair)
        remainder = [pair for pair in ranked if pair in allowed and pair not in preferred]
        pre = preferred + remainder
        available = [pair for pair in pre if statuses.get(pair, True)]
        delayed = [pair for pair in pre if not statuses.get(pair, True)]
        expected = available + delayed

        assert isinstance(out, list) and all(isinstance(x, tuple) for x in out), _case(i, models)
        assert out == expected, _case(i, (cfg, models, ranked, task, statuses))
        assert len(out) == len(set(out)), _case(i, models)
        assert all(provider_allows(cfg, p, task) for p, _ in out), _case(i, cfg)
        for pair in out:
            assert store.status(*pair)["available"] in (True, False)
        # Availability partition: once a delayed model appears, none available follow.
        flags = [statuses.get(pair, True) for pair in out]
        if False in flags:
            assert all(f is False for f in flags[flags.index(False):]), \
                _case(i, (cfg, models, ranked, task, statuses))


def test_order_for_task_positive_and_negative_controls():
    models = [("p1", "a"), ("p2", "b"), ("p3", "c")]
    cfg = {
        "providers": {"p1": {}, "p2": {"allowed_classes": ["chat"]}, "p3": {}},
        "routing": {"prefer": {"code": ["p3/c", "unknown/x", "p1/a"]}},
    }
    store = _FakeStore({("p1", "a"): False})
    out = order_for_task(cfg, store, models, list(models), "code")
    # p2/b is excluded for a code task; p3/c is preferred; p1/a is delayed (store says no).
    assert out == [("p3", "c"), ("p1", "a")], out
    # Positive: chat allows all three, and availability partition holds.
    assert order_for_task(cfg, _FakeStore({}), models, list(models), "chat") == models
    # Negative: an explicit allowlist that excludes the task returns nothing.
    cfg["providers"] = {p: {"allowed_classes": ["review"]} for p in ("p1", "p2", "p3")}
    assert order_for_task(cfg, _FakeStore({}), models, list(models), "code") == []
    # An empty allowlist means unrestricted (documented provider_allows contract).
    cfg["providers"] = {p: {"allowed_classes": []} for p in ("p1", "p2", "p3")}
    cfg["routing"]["prefer"]["code"] = []
    assert order_for_task(cfg, _FakeStore({}), models, list(models), "code") == models
