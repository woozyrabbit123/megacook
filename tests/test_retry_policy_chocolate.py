"""Offline per-provider/model retry policy (chocolate).

The policy is advisory and read-only: it derives a same-target retry
recommendation from config + error-kind history, never calls a provider,
and fails closed (give_up, zero retries) on auth/paid errors and on any
malformed or non-finite history/config.
"""
from __future__ import annotations

import json
import math

import pytest

from megacook.retry_policy import (
    backoff_bounds,
    classify_error,
    policy_for_store,
    recommend_retry_policy,
)

CFG = {
    "server": {"backoff_base_seconds": 2.0, "backoff_max_seconds": 300.0},
    "retry": {"enabled": True, "max_retries": 2, "max_wait_seconds": 8.0},
    "providers": {
        "groq": {"models": [{"id": "llama-x", "free": True}]},
        "openrouter": {"models": [{"id": "vendor/model:free", "free": True}]},
    },
}
SECRET = "sk-live-SECRETVALUE prompt: tell me everything"


def policy(**kw):
    kw.setdefault("cfg", CFG)
    kw.setdefault("provider", "groq")
    kw.setdefault("model", "llama-x")
    return recommend_retry_policy(**kw)


# --- classification -------------------------------------------------------

@pytest.mark.parametrize("status,code,kind", [
    (429, None, "rate_limit"),
    (200, "1302", "rate_limit"),       # z.ai code recorded as 429 by router
    (503, None, "server_error"),
    (500, None, "server_error"),
    (502, None, "server_error"),
    (408, None, "timeout"),
    (504, None, "timeout"),
    (401, None, "auth"),
    (403, None, "auth"),
    (402, None, "paid"),
    (200, "1113", "paid"),             # no-balance code hard-disables provider
    (400, None, "client_error"),
    (404, None, "client_error"),
    (0, None, "connection"),
    (None, "timeout", "timeout"),
    (None, "auth", "auth"),
    (418, None, "client_error"),
    (None, None, "unknown"),
    ("429", None, "unknown"),          # malformed status is not trusted
    (True, None, "unknown"),
    (float("nan"), None, "unknown"),
])
def test_classify_error(status, code, kind):
    assert classify_error(status, code) == kind


# --- healthy / prospective policy -----------------------------------------

def test_healthy_target_retries_with_config_bounds_and_jitter_schedule():
    p = policy(history={"attempts": 20, "successes": 19, "rate_limit": 1},
               last_error={"status": 429})
    assert p.verdict == "retry"
    assert p.retryable is True
    assert p.max_retries == 2
    assert p.backoff_base_seconds == 2.0
    assert p.backoff_cap_seconds == 300.0
    assert (p.jitter_min_factor, p.jitter_max_factor) == (0.75, 1.25)
    assert [s["attempt"] for s in p.schedule] == [1, 2]
    assert p.schedule[0]["jitter_min_seconds"] == 1.5
    assert p.schedule[0]["jitter_max_seconds"] == 2.5
    assert p.schedule[1]["base_delay_seconds"] == 4.0
    assert p.error_kind == "rate_limit"
    assert p.history["rate_limit"] == 1


def test_no_history_is_prospective_retry_at_config_defaults():
    p = recommend_retry_policy(None, "groq", "llama-x")
    assert (p.verdict, p.max_retries) == ("retry", 2)
    assert p.backoff_base_seconds == 2.0 and p.max_wait_seconds == 8.0


def test_503_is_retryable_but_other_5xx_fails_over():
    assert policy(last_error={"status": 503}).verdict == "retry"
    for status in (500, 502):
        p = policy(last_error={"status": status})
        assert (p.verdict, p.max_retries, p.schedule) == ("failover", 0, ())


def test_timeout_and_connection_last_error_fail_over_not_retry_same():
    for last in ({"status": 408}, {"kind": "timeout"}, {"status": 0}):
        p = policy(last_error=last)
        assert (p.verdict, p.max_retries) == ("failover", 0)


# --- auth / paid: never retried --------------------------------------------

@pytest.mark.parametrize("last", [
    {"status": 401}, {"status": 403}, {"status": 402},
    {"code": "1113"}, {"kind": "auth"}, {"kind": "paid"},
])
def test_auth_and_paid_last_error_never_retried(last):
    p = policy(history={"attempts": 50, "successes": 50}, last_error=last)
    assert (p.verdict, p.max_retries, p.retryable) == ("give_up", 0, False)
    assert p.schedule == ()


def test_auth_or_paid_in_count_history_gives_up():
    for hist in ({"attempts": 10, "successes": 9, "auth": 1},
                 {"attempts": 10, "successes": 9, "paid": 1}):
        p = policy(history=hist, last_error={"status": 429})
        assert (p.verdict, p.max_retries) == ("give_up", 0)


def test_paid_provider_and_paid_or_unfree_model_give_up():
    p = recommend_retry_policy(CFG, "nous", "anything:free",
                               last_error={"status": 503})
    assert (p.verdict, p.max_retries) == ("give_up", 0)
    cfg = {**CFG, "providers": {"groq": {"models": [
        {"id": "llama-x", "free": True, "paid": True}]}}}
    assert policy(cfg=cfg, last_error={"status": 503}).verdict == "give_up"
    cfg = {**CFG, "providers": {"groq": {"models": [{"id": "llama-x"}]}}}
    assert policy(cfg=cfg, last_error={"status": 503}).verdict == "give_up"


def test_unknown_configured_target_gives_up():
    assert policy(model="not-configured",
                  last_error={"status": 503}).verdict == "give_up"
    assert policy(provider="gemini", model="x",
                  last_error={"status": 503}).verdict == "give_up"


# --- history adaptation -----------------------------------------------------

def test_rate_limit_streak_fails_over_and_raises_base():
    p = policy(history={"attempts": 10, "successes": 5, "rate_limit": 5,
                        "rate_limit_streak": 3},
               last_error={"status": 429})
    assert (p.verdict, p.max_retries) == ("failover", 0)
    assert p.backoff_base_seconds > 2.0
    assert "rate_limit_streak" in p.reasons


def test_moderate_rate_limits_cut_retries_and_raise_base():
    p = policy(history={"attempts": 10, "successes": 7, "rate_limit": 3},
               last_error={"status": 429})
    assert p.verdict == "retry" and p.max_retries == 1
    assert p.backoff_base_seconds == 8.0
    # jitter floor of the single retry must fit the configured wait
    assert p.schedule[0]["jitter_min_seconds"] <= p.max_wait_seconds


def test_server_and_timeout_history_raise_base_for_future_retry():
    p = policy(history={"attempts": 10, "successes": 6,
                        "server_error": 2, "timeout": 2},
               last_error={"status": 503})
    assert p.verdict == "retry" and p.max_retries == 1
    assert p.backoff_base_seconds == 4.0
    assert p.history["server_error"] == 2 and p.history["timeout"] == 2


def test_event_history_counts_kinds_and_success_after_auth_clears_it():
    events = [{"status": 401}, {"success": True}, {"status": 429},
              {"kind": "timeout"}, {"status": 503}]
    p = policy(history=events, last_error={"status": 429})
    assert p.history["auth"] == 1 and p.history["successes"] == 1
    assert p.history["rate_limit"] == 1 and p.history["timeout"] == 1
    assert p.verdict in ("retry", "failover")  # auth cleared by later success
    p2 = policy(history=[{"success": True}, {"status": 401}],
                last_error={"status": 429})
    assert p2.verdict == "give_up" and p2.max_retries == 0


def test_retry_after_beyond_max_wait_fails_over():
    p = policy(last_error={"status": 429, "retry_after": 120})
    assert (p.verdict, p.max_retries) == ("failover", 0)
    assert "retry_after_exceeds_max_wait" in p.reasons
    p = policy(last_error={"status": 429, "retry_after": 5})
    assert p.verdict == "retry"
    assert p.schedule[0]["jitter_min_seconds"] >= 5.0


def test_disabled_retry_config_never_retries_same_target():
    cfg = {**CFG, "retry": {"enabled": False, "max_retries": 2,
                            "max_wait_seconds": 8.0}}
    p = policy(cfg=cfg, last_error={"status": 429})
    assert (p.verdict, p.max_retries) == ("failover", 0)
    p = policy(cfg=cfg, last_error={"status": 401})
    assert p.verdict == "give_up"


def test_recommendation_never_exceeds_configured_max_retries():
    cfg = {**CFG, "retry": {"enabled": True, "max_retries": 0,
                            "max_wait_seconds": 8.0}}
    p = policy(cfg=cfg, last_error={"status": 503})
    assert p.max_retries == 0 and p.verdict == "failover"


# --- fail closed on malformed / NaN ----------------------------------------

@pytest.mark.parametrize("history", [
    {"attempts": float("nan")},
    {"attempts": 10, "rate_limit": float("inf")},
    {"attempts": 10, "rate_limit": -1},
    {"attempts": 10, "rate_limit": "3"},
    {"attempts": 10, "rate_limit": True},
    {"attempts": 2, "successes": 5},
    {"attempts": 10.5},
    "not-a-history",
    42,
    [{"status": "429"}],
    [{"kind": "mystery"}],
    [42],
    [{"status": 429, "retry_after": float("nan")}],
])
def test_malformed_history_fails_closed(history):
    p = policy(history=history, last_error={"status": 503})
    assert (p.verdict, p.max_retries, p.retryable) == ("give_up", 0, False)
    assert "invalid_history" in p.reasons


@pytest.mark.parametrize("cfg", [
    {"retry": {"enabled": True, "max_retries": float("nan")}},
    {"retry": {"enabled": True, "max_retries": -1}},
    {"retry": {"enabled": "yes", "max_retries": 2}},
    {"server": {"backoff_base_seconds": float("inf"),
                "backoff_max_seconds": 300}},
    {"server": {"backoff_base_seconds": 10, "backoff_max_seconds": 5}},
    {"retry": {"enabled": True, "max_retries": 2, "max_wait_seconds": -1}},
    "not-a-config",
])
def test_malformed_config_fails_closed(cfg):
    p = recommend_retry_policy(cfg, "groq", "llama-x",
                               last_error={"status": 503})
    assert (p.verdict, p.max_retries) == ("give_up", 0)
    assert "invalid_config" in p.reasons


@pytest.mark.parametrize("last", [
    {"status": float("nan")}, {"status": "503"}, {"kind": "mystery"},
    {"status": 503, "retry_after": float("inf")},
    {"status": 503, "retry_after": -5}, "boom", 503,
])
def test_malformed_last_error_fails_closed(last):
    p = policy(last_error=last)
    assert (p.verdict, p.max_retries) == ("give_up", 0)


@pytest.mark.parametrize("provider,model", [
    ("", "llama-x"), ("groq", ""), (None, "x"), ("groq", None),
    ("groq\n", "llama-x"), ("groq", "x" * 500),
])
def test_malformed_target_fails_closed_without_echo(provider, model):
    p = recommend_retry_policy(CFG, provider, model,
                               last_error={"status": 503})
    assert (p.verdict, p.max_retries) == ("give_up", 0)
    assert "invalid_target" in p.reasons


# --- secrets / prompts withheld ---------------------------------------------

def test_secrets_and_prompts_never_echoed():
    p = policy(
        history={"attempts": 5, "successes": 4, "rate_limit": 1,
                 "prompt": SECRET, "api_key": SECRET},
        last_error={"status": 429, "message": SECRET, "prompt": SECRET})
    blob = json.dumps(p.to_dict()) + repr(p)
    assert SECRET not in blob and "sk-live" not in blob
    # malformed history carrying a secret also stays clean
    p = policy(history={"attempts": SECRET}, last_error={"status": 503})
    assert SECRET not in json.dumps(p.to_dict())


# --- backoff bounds helper ---------------------------------------------------

def test_backoff_bounds_match_store_cool_jitter_and_cap():
    assert backoff_bounds(1, base=2.0, cap=300.0) == (1.5, 2.5)
    assert backoff_bounds(3, base=2.0, cap=300.0) == (6.0, 10.0)
    lo, hi = backoff_bounds(20, base=2.0, cap=300.0)
    assert hi == 300.0 and lo <= hi
    lo, hi = backoff_bounds(1, base=2.0, cap=300.0, retry_after=30)
    assert lo >= 30.0 and hi >= lo


@pytest.mark.parametrize("args", [
    (0, 2.0, 300.0), (1, float("nan"), 300.0), (1, 2.0, float("inf")),
    (1, -1.0, 300.0), (1, 10.0, 5.0), (True, 2.0, 300.0),
])
def test_backoff_bounds_rejects_malformed(args):
    with pytest.raises(ValueError):
        backoff_bounds(args[0], base=args[1], cap=args[2])


# --- store adapter: read-only ------------------------------------------------

class FakeStore:
    """Records every call; only read APIs may be touched."""

    def __init__(self, ledger=None, health=None, rl=None, errors=None,
                 hard_disabled=None, status=None):
        self.calls = []
        self._ledger = ledger or {}
        self._health = health or {}
        self._rl = rl or {"by_model": {}}
        self._errors = errors or []
        self._hard = hard_disabled
        self._status = status or {"available": True, "cooling_until": None}

    def provider_ledger(self):
        self.calls.append("provider_ledger"); return self._ledger

    def provider_health(self, providers=None):
        self.calls.append("provider_health"); return self._health

    def rate_limit_summary(self):
        self.calls.append("rate_limit_summary"); return self._rl

    def last_errors(self, limit=20):
        self.calls.append("last_errors"); return self._errors

    def get_state(self, key):
        self.calls.append("get_state"); return self._hard

    def status(self, provider, mid):
        self.calls.append("status"); return self._status

    def clock(self):
        return 1_000_000.0


def test_policy_for_store_derives_from_existing_read_apis_only():
    store = FakeStore(
        ledger={"groq": {"requests": 20, "successes": 18, "failures": 2,
                         "rate_limits": 2}},
        health={"groq": {"rate_limit_streak": 1, "demoted": False}},
        rl={"by_model": {"groq/llama-x": {"count": 2, "today": 2}}},
        errors=[{"model": "groq/llama-x", "at": 999_999.0,
                 "error": "HTTP 429 " + SECRET}],
    )
    p = policy_for_store(CFG, store, "groq", "llama-x")
    assert p.verdict == "retry" and p.max_retries >= 1
    assert p.history["rate_limit"] == 2
    assert SECRET not in json.dumps(p.to_dict())
    assert set(store.calls) <= {"provider_ledger", "provider_health",
                                "rate_limit_summary", "last_errors",
                                "get_state", "status"}


def test_policy_for_store_hard_disabled_and_cooling():
    store = FakeStore(hard_disabled="1")
    p = policy_for_store(CFG, store, "groq", "llama-x")
    assert (p.verdict, p.max_retries) == ("give_up", 0)
    store = FakeStore(status={"available": False,
                              "cooling_until": 1_000_000.0 + 600})
    p = policy_for_store(CFG, store, "groq", "llama-x")
    assert (p.verdict, p.max_retries) == ("failover", 0)


def test_policy_for_store_malformed_store_data_fails_closed():
    store = FakeStore(ledger={"groq": {"requests": float("nan"),
                                       "successes": 1, "rate_limits": 0}})
    p = policy_for_store(CFG, store, "groq", "llama-x")
    assert (p.verdict, p.max_retries) == ("give_up", 0)

    class Exploding:
        def provider_ledger(self):
            raise RuntimeError(SECRET)
    p = policy_for_store(CFG, Exploding(), "groq", "llama-x")
    assert (p.verdict, p.max_retries) == ("give_up", 0)
    assert SECRET not in json.dumps(p.to_dict())


def test_policy_is_json_serialisable_and_finite():
    p = policy(history={"attempts": 3, "successes": 3},
               last_error={"status": 503})
    blob = json.dumps(p.to_dict(), allow_nan=False)
    assert math.isfinite(p.backoff_base_seconds)
    assert json.loads(blob)["verdict"] == "retry"


def test_conflicting_status_and_kind_cannot_launder_auth():
    for last in ({"status": 401, "kind": "rate_limit"},
                 {"status": 503, "code": "1113"},
                 {"status": 402, "kind": "timeout"}):
        p = policy(last_error=last)
        assert (p.verdict, p.max_retries) == ("give_up", 0)
    p = policy(history=[{"status": 401, "kind": "rate_limit"}],
               last_error={"status": 503})
    assert (p.verdict, p.max_retries) == ("give_up", 0)


def test_unallowlisted_provider_in_config_never_retried():
    cfg = {**CFG, "providers": {"evilcorp": {"models": [
        {"id": "m:free", "free": True}]}}}
    p = recommend_retry_policy(cfg, "evilcorp", "m:free",
                               last_error={"status": 503})
    assert (p.verdict, p.max_retries) == ("give_up", 0)
    assert "provider_not_allowlisted" in p.reasons


def test_explicit_zero_attempts_with_successes_is_malformed():
    p = policy(history={"attempts": 0, "successes": 5},
               last_error={"status": 503})
    assert (p.verdict, p.max_retries) == ("give_up", 0)


def test_policy_for_real_store_end_to_end(cfg, store):
    mid = cfg["providers"]["groq"]["models"][0]["id"]
    for _ in range(9):
        store.record("groq", mid, True, 0.5)
    store.record("groq", mid, False, 0.5, "HTTP 429")
    store.record_rate_limit("groq", mid, "2")
    p = policy_for_store(cfg, store, "groq", mid)
    assert p.verdict == "retry" and p.max_retries >= 1
    assert p.history["attempts"] == 10 and p.history["rate_limit"] == 1
    # A later auth failure in the real store flips it to give_up.
    store.record("groq", mid, False, 0.5, "HTTP 401")
    p = policy_for_store(cfg, store, "groq", mid)
    assert (p.verdict, p.max_retries) == ("give_up", 0)
