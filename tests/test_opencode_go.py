"""OpenCode Go Plus provider: config allowlist, training gate, session headers, fallback.

Facts (verified 2026-12-30): base https://opencode.ai/zen/go/v1; Go Plus is a flat
subscription; the two "contributor" models (beam-contributor, iceman-contributor-free)
train on request data and are limited-time; every Go call needs an
x-opencode-session header and the client's own User-Agent. The retired
muse-ember-1.1 id and paid Zen-only ids are refused.
"""
import copy
import json
import tomllib

import pytest

from megacook import __version__
from megacook.config import (
    DEFAULT_TEMPLATE, FREE_IDS, OFFICIAL, TRAINING_MODELS, ConfigError, validate,
)
from megacook.privacy import TRAINING_BLOCK_PATTERNS, training_data_ok
from megacook.router import MODEL_UNAVAILABLE_TTL_SECONDS, RequestError, Router, opencode_session_id
from megacook.store import Store

GO = "opencode-go"
BASE = "https://opencode.ai/zen/go/v1"
LABEL = {"X-Megacook-Content-Source": "code"}
CLEAN = "def add(a, b):\n    return a + b\n"
GO_MODELS = ("hy4-flash", "deepseek-v4.1-flash",
             "beam-contributor", "iceman-contributor-free")
CONTRIBUTOR_MODELS = ("beam-contributor", "iceman-contributor-free")


def go_models():
    return [
        {"id": "hy4-flash", "free": True, "rpm": 4, "daily": 100},
        {"id": "deepseek-v4.1-flash", "free": True, "rpm": 4, "daily": 100},
        {"id": "beam-contributor", "free": True, "rpm": 4, "daily": 100, "training": True},
        {"id": "iceman-contributor-free", "free": True, "rpm": 4, "daily": 100, "training": True},
    ]


def go_provider(**over):
    p = {
        "enabled": True, "base_url": BASE, "api_key_env": "OPENCODE_GO_API_KEY",
        "rpm": 20, "daily": 500, "max_concurrency": 3, "no_personal_context": True,
        "reset_timezone": "UTC", "reset_time": "00:00", "models": go_models(),
    }
    p.update(over)
    return p


def with_go(cfg, only_go=True, **over):
    c = copy.deepcopy(cfg)
    if only_go:
        for name, p in c["providers"].items():
            p["enabled"] = False
    c["providers"][GO] = go_provider(**over)
    return validate(c)


@pytest.fixture
def go(cfg, clock, upstream):
    c = with_go(cfg)
    st = Store(c, clock)
    r = Router(c, st, transport=upstream.transport,
               env={"OPENCODE_GO_API_KEY": "test-opencode-go"}, rand=lambda: 0.5)
    return c, st, r


def req(model, content=CLEAN, **kw):
    body = {"model": model, "messages": [{"role": "user", "content": content}]}
    body.update(kw)
    return body


# ---------------------------------------------------------------- config allowlist

def test_opencode_go_is_a_builtin_provider():
    assert OFFICIAL[GO] == BASE
    assert set(FREE_IDS[GO]) == set(GO_MODELS)
    assert TRAINING_MODELS[GO] == frozenset(CONTRIBUTOR_MODELS)


def test_opencode_go_config_validates(cfg):
    c = with_go(cfg)
    p = c["providers"][GO]
    assert p["base_url"] == BASE
    assert p["no_personal_context"] is True
    assert p["max_concurrency"] == 3
    flags = {m["id"]: m.get("training", False) for m in p["models"]}
    assert flags["beam-contributor"] is True and flags["iceman-contributor-free"] is True
    assert flags["hy4-flash"] is False and flags["deepseek-v4.1-flash"] is False
    assert [m["id"] for m in p["models"]] == list(GO_MODELS)


@pytest.mark.parametrize("mid", ["muse-ember-1.1", "opencode-go/some-paid-zen-model"])
def test_removed_go_model_ids_are_refused(cfg, mid):
    c = copy.deepcopy(cfg)
    models = go_models() + [{"id": mid, "free": True, "rpm": 4, "daily": 100}]
    c["providers"][GO] = go_provider(models=models)
    with pytest.raises(ConfigError, match="not an allowlisted free model id"):
        validate(c)


def test_opencode_go_refuses_unlisted_model_id(cfg):
    c = copy.deepcopy(cfg)
    models = go_models() + [{"id": "some-paid-zen-model", "free": True, "rpm": 1, "daily": 1}]
    c["providers"][GO] = go_provider(models=models)
    with pytest.raises(ConfigError, match="not an allowlisted free model id"):
        validate(c)


def test_opencode_go_refuses_wrong_base_url(cfg):
    c = copy.deepcopy(cfg)
    c["providers"][GO] = go_provider(base_url="https://opencode.ai/zen/v1")
    with pytest.raises(ConfigError, match="verified endpoint"):
        validate(c)


@pytest.mark.parametrize("mid", CONTRIBUTOR_MODELS)
def test_contributor_model_must_declare_training(cfg, mid):
    c = copy.deepcopy(cfg)
    models = go_models()
    for m in models:
        if m["id"] == mid:
            m.pop("training")
    c["providers"][GO] = go_provider(models=models)
    with pytest.raises(ConfigError, match="must be declared training = true"):
        validate(c)


def test_template_keeps_contributors_training_on_and_drops_retired_ids():
    with DEFAULT_TEMPLATE.open("rb") as fh:
        c = validate(tomllib.load(fh))
    p = c["providers"][GO]
    ids = [m["id"] for m in p["models"]]
    assert set(ids) == set(GO_MODELS)
    flags = {m["id"]: m.get("training", False) for m in p["models"]}
    assert all(flags[mid] is True for mid in CONTRIBUTOR_MODELS)
    assert flags["hy4-flash"] is False and flags["deepseek-v4.1-flash"] is False
    assert "muse-ember-1.1" not in ids
    assert p["no_personal_context"] is True


def test_non_training_model_cannot_claim_training(cfg):
    c = copy.deepcopy(cfg)
    models = go_models()
    for m in models:
        if m["id"] == "hy4-flash":
            m["training"] = True
    c["providers"][GO] = go_provider(models=models)
    with pytest.raises(ConfigError, match="not verified"):
        validate(c)


def test_training_model_requires_no_personal_context_provider(cfg):
    c = copy.deepcopy(cfg)
    kilo_base = "https://ai-gateway.kilo.ai/api/v1"
    c["extra_providers"] = {"kilo": kilo_base}
    c["providers"]["kilo"] = {
        "enabled": True, "anonymous": True, "no_personal_context": False,
        "base_url": kilo_base,
        "models": [{"id": "kilo-auto/free", "free": True, "rpm": 5, "daily": 20,
                    "training": True}],
    }
    with pytest.raises(ConfigError, match="no_personal_context"):
        validate(c)


def test_opencode_go_cannot_be_a_private_provider(cfg):
    c = copy.deepcopy(cfg)
    c["providers"][GO] = go_provider()
    c["security"]["private_providers"] = [GO]
    with pytest.raises(ConfigError, match="cannot receive private requests"):
        validate(c)


def test_min_output_tokens_must_not_exceed_cap(cfg):
    c = copy.deepcopy(cfg)
    models = go_models()
    models[0]["min_output_tokens"] = 512
    models[0]["max_output_tokens"] = 256
    c["providers"][GO] = go_provider(models=models)
    with pytest.raises(ConfigError, match="min_output_tokens"):
        validate(c)


# -------------------------------------------------------------- training hard filter

# Credential shapes are assembled at runtime so no token-shaped literal sits in the repo.
SK = "sk" + "-" + "proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
GHP = "ghp" + "_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
BEARER = "abcdefghij" + "klmnopqrst" + "uvwx1234"
JWT = ("eyJ" + "hbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
       + "dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk")

BLOCKED = [
    "OPENAI_API_KEY=" + SK,
    "token " + GHP,
    "Authorization: Bearer " + BEARER,
    'api_key = "s3cr3tvalue123"',
    "password: hunter2secret",
    "my NHS number is 943 476 5919",
    # NI number, compact and spaced (review follow-up)
    "my NI is AB123456C",
    "NI no AB 12 34 56 C",
    # bare JWT with no Bearer prefix (assembled so no token-shaped literal sits in the repo)
    "here is the token " + JWT,
    "sort code 12-34-56 account 12345678",
    "acct: 00123456789",
    "GB29 NWBK 6016 1331 9268 19",
    "card 4111 1111 1111 1111",
    "I live at 14 Oak Street now",
    "please read my fit note",
    "send the benefits award letter",
    "patient record attached",
]


@pytest.mark.parametrize("text", BLOCKED)
def test_training_filter_blocks_zeniths_forbidden_categories(cfg, text):
    body = req("auto", content=text)
    assert training_data_ok(body, LABEL, cfg, "public") is False


def test_training_filter_allows_ordinary_public_code(cfg):
    code = "\n".join([
        "import os",
        "API_KEY = os.environ['OPENAI_API_KEY']",
        "api_key = os.environ.get('OPENCODE_GO_API_KEY')",
        "password: str = ''",
        "max_tokens = 512",
        "# 2026-12-30T05:30:00Z retry after 2s",
        "def handler(request):",
        "    return {'ok': True}",
        "# hunk 2026-12-30 05:33:26 +0000",
        "sha = 'e3b0c44298fc1c149afbf4c8996fb924'",
    ])
    assert training_data_ok(req("auto", content=code), LABEL, cfg, "public") is True


def test_training_filter_requires_a_public_label(cfg):
    body = req("auto")
    assert training_data_ok(body, {}, cfg, "public") is False
    assert training_data_ok(body, {"X-Megacook-Content-Source": "email"}, cfg, "public") is False
    assert training_data_ok(body, {"X-Megacook-Trust": "private"}, cfg, "private") is False
    assert training_data_ok(body, LABEL, cfg, "public") is True


def test_training_filter_scans_tool_call_arguments(cfg):
    body = req("auto", messages=[{
        "role": "assistant",
        "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "note", "arguments": json.dumps({"text": SK})}}],
    }])
    assert training_data_ok(body, LABEL, cfg, "public") is False


def test_training_filter_scans_tool_schemas(cfg):
    body = req("auto", tools=[{"type": "function", "function": {
        "name": "lookup", "description": "reads a patient record field",
        "parameters": {"type": "object"}}}])
    assert training_data_ok(body, LABEL, cfg, "public") is False


def test_training_filter_scans_dict_content_and_dict_arguments(cfg):
    """Non-string shapes are serialised, not skipped (review probe 1)."""
    dict_content = req("auto", messages=[{"role": "user", "content": {"text": "key " + SK}}])
    assert training_data_ok(dict_content, LABEL, cfg, "public") is False
    dict_args = req("auto", messages=[{
        "role": "assistant",
        "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "note", "arguments": {"text": SK}}}],
    }])
    assert training_data_ok(dict_args, LABEL, cfg, "public") is False


def test_training_filter_scans_other_outbound_fields(cfg):
    """response_format / stop / message name are outbound too (review probe 2)."""
    fmt = req("auto", response_format={"type": "json_schema", "json_schema": {
        "name": "out", "schema": {"type": "object", "description": "api_key=" + "A1b2C3d4E5f6"}}})
    assert training_data_ok(fmt, LABEL, cfg, "public") is False
    stop = req("auto", stop=["password=hunter2secret"])
    assert training_data_ok(stop, LABEL, cfg, "public") is False
    named = req("auto", messages=[{"role": "user", "name": "Bearer " + BEARER, "content": CLEAN}])
    assert training_data_ok(named, LABEL, cfg, "public") is False


def test_training_filter_fails_closed_on_unscannable_messages(cfg):
    body = req("auto", messages=[{"role": "user", "content": None}])
    assert training_data_ok(body, LABEL, cfg, "public") is False
    body = req("auto", messages=[{"role": "user", "content": ""}])
    assert training_data_ok(body, LABEL, cfg, "public") is False


def test_training_filter_allows_prose_that_mentions_way(cfg):
    """Ordinary prose with a number and 'way' must not read as an address."""
    for text in ("the round trip is 5 ms each way",
                 "it is 2 miles each way",
                 "2 minutes each way on foot",
                 "3 minutes down the road and back",
                 "we retry 2 times per drive"):
        assert training_data_ok(req("auto", content=text), LABEL, cfg, "public") is True
    for text in ("I live at 14 Oak Street", "221B Baker Road", "Flat 2, 9 Elm Court"):
        assert training_data_ok(req("auto", content=text), LABEL, cfg, "public") is False


def test_training_filter_patterns_are_anchored_on_real_shapes():
    assert len(TRAINING_BLOCK_PATTERNS) >= 10


# ------------------------------------------------------------------ router behaviour

def test_go_requests_send_ua_and_stable_session(go, upstream):
    c, st, r = go
    h = dict(LABEL, **{"X-Megacook-Session": "sess-abc"})
    r.complete(req(f"{GO}/deepseek-v4.1-flash"), headers=h)
    hdr = upstream.calls[-1]["headers"]
    assert hdr["user-agent"] == f"megacook/{__version__} (+opencode-go)"
    assert hdr["x-opencode-session"] == "sess-abc"
    assert upstream.calls[-1]["authorization"] == "Bearer test-opencode-go"

    # Task id is the next fallback, then a stable conversation hash.
    r.complete(req(f"{GO}/hy4-flash"), headers=LABEL, task_id="task-77")
    assert upstream.calls[-1]["headers"]["x-opencode-session"] == "task-77"
    r.complete(req(f"{GO}/hy4-flash"), headers=LABEL)
    first = upstream.calls[-1]["headers"]["x-opencode-session"]
    r.complete(req(f"{GO}/hy4-flash"), headers=LABEL)
    assert upstream.calls[-1]["headers"]["x-opencode-session"] == first
    assert first.startswith("megacook-")


def test_other_providers_keep_the_plain_user_agent(cfg, router, upstream, env):
    cfg["cache"]["enabled"] = False
    router.complete({"model": "groq/openai/gpt-oss-20b",
                     "messages": [{"role": "user", "content": "hi"}]})
    assert upstream.calls[-1]["headers"]["user-agent"] == f"megacook/{__version__}"
    assert "x-opencode-session" not in upstream.calls[-1]["headers"]


def test_opencode_session_id_fallbacks():
    body = req("auto", content="hello")
    assert opencode_session_id(body, "s", "t") == "s"
    assert opencode_session_id(body, None, "t") == "t"
    assert opencode_session_id(body) == opencode_session_id(req("auto", content="hello"))
    assert opencode_session_id(body) != opencode_session_id(req("auto", content="other"))


@pytest.mark.parametrize("mid", CONTRIBUTOR_MODELS)
def test_go_contributor_model_accepts_clean_labelled_request(go, upstream, mid):
    c, st, r = go
    selected, _ = r.complete(req(f"{GO}/{mid}"), headers=LABEL,
                             task_id="t-ok")
    assert selected == f"{GO}/{mid}"
    assert upstream.calls[-1]["body"]["model"] == mid
    assert upstream.calls[-1]["headers"]["x-opencode-session"] == "t-ok"


@pytest.mark.parametrize("mid", CONTRIBUTOR_MODELS)
def test_go_contributor_model_refuses_credentials_and_unlabelled(go, upstream, mid):
    c, st, r = go
    with pytest.raises(RequestError) as err:
        r.complete(req(f"{GO}/{mid}", content="key " + SK), headers=LABEL)
    assert err.value.status == 403
    assert err.value.code == "training_data_refused"
    assert upstream.calls == []

    with pytest.raises(RequestError) as err:
        r.complete(req(f"{GO}/{mid}"))
    assert err.value.status == 403
    assert err.value.code in ("personal_context_refused", "training_data_refused")
    assert upstream.calls == []


def test_go_removed_models_refused(go, upstream):
    c, st, r = go
    with pytest.raises(RequestError) as err:
        r.complete(req(f"{GO}/muse-ember-1.1"), headers=LABEL)
    assert err.value.status == 400
    assert err.value.code == "model_not_allowed"
    with pytest.raises(RequestError) as err:
        r.complete(req(f"{GO}/deepseek-v4.1-flash"))
    assert err.value.status == 403
    assert err.value.code in ("personal_context_refused", "training_data_refused")
    assert upstream.calls == []


def test_go_metered_model_also_needs_the_public_label(go, upstream):
    c, st, r = go
    with pytest.raises(RequestError) as err:
        r.complete(req(f"{GO}/hy4-flash"))
    assert err.value.status == 403
    assert err.value.code == "personal_context_refused"
    assert upstream.calls == []


def test_model_unavailable_mark_expires(go, clock):
    c, st, r = go
    key = f"unavailable_model:{GO}/hy4-flash"
    st.mark_unavailable(key, MODEL_UNAVAILABLE_TTL_SECONDS)
    assert st.unavailable(key) is True
    clock.advance(MODEL_UNAVAILABLE_TTL_SECONDS + 1)
    assert st.unavailable(key) is False


@pytest.mark.parametrize("failure", [
    {"status": 404, "body": {"error": {"message": "model not found", "code": "not_found"}}},
    {"status": 400, "body": {"error": {"message": "hy4-flash: model not found"}}},
])
def test_go_model_not_found_cools_only_that_model(go, upstream, failure):
    c, st, r = go
    upstream.responses[GO] = [failure]
    with pytest.raises(RequestError) as err:
        r.complete(req(f"{GO}/hy4-flash"), headers=LABEL)
    assert err.value.status == 503
    assert st.get_state(f"unavailable_model:{GO}/hy4-flash")
    # The provider and its other models stay usable: no provider-wide cooldown.
    assert st.status(GO, "deepseek-v4.1-flash")["available"] is True

    calls = len(upstream.calls)
    with pytest.raises(RequestError) as err:
        r.complete(req(f"{GO}/hy4-flash"), headers=LABEL)
    assert err.value.status == 503
    assert len(upstream.calls) == calls  # marked unavailable: no upstream attempt


def test_go_model_list_and_status(go):
    c, st, r = go
    ids = [m["id"] for m in r.list_models()["data"]]
    for mid in GO_MODELS:
        assert f"{GO}/{mid}" in ids
    assert st.status(GO, "hy4-flash")["available"] is True
