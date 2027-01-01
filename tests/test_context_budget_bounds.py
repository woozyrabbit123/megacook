"""Huge-int token budgets must fail as documented ValueError, never raw
OverflowError, and the router feeders must never hand the context validator
an out-of-range value (issue #370)."""
import threading

import pytest

from megacook.context import compact_messages, estimate_request_tokens
from megacook.router import Router, _reset_at

MAX_TOKEN_COUNT = 2 ** 63 - 1
MSGS = [{"role": "user", "content": "hi"}]
HUGE = [10 ** 400, 10 ** 5000, -(10 ** 5000), 1e308, MAX_TOKEN_COUNT + 1]


@pytest.mark.parametrize("bad", HUGE,
                         ids=["10**400", "10**5000", "-(10**5000)",
                              "1e308", "MAX+1"])
def test_huge_token_budgets_raise_value_error_naming_field(bad):
    with pytest.raises(ValueError, match="reserved_output"):
        estimate_request_tokens({"messages": MSGS}, reserved_output=bad)
    with pytest.raises(ValueError, match="budget_tokens"):
        compact_messages(MSGS, budget_tokens=bad)
    with pytest.raises(ValueError, match="reserved_output"):
        compact_messages(MSGS, budget_tokens=100, reserved_output=bad)
    with pytest.raises(ValueError, match="overhead_tokens"):
        compact_messages(MSGS, budget_tokens=100, overhead_tokens=bad)


def test_token_budget_cap_boundary_and_large_sane_values_unchanged():
    base = estimate_request_tokens({"messages": MSGS}, reserved_output=0)
    assert estimate_request_tokens(
        {"messages": MSGS}, reserved_output=MAX_TOKEN_COUNT) == \
        base + MAX_TOKEN_COUNT
    assert estimate_request_tokens(
        {"messages": MSGS}, reserved_output=10 ** 12) == base + 10 ** 12
    out, removed, _ = compact_messages(MSGS, budget_tokens=MAX_TOKEN_COUNT)
    assert removed == 0 and out == MSGS
    # Just past the cap is refused, not silently accepted or OverflowError.
    with pytest.raises(ValueError, match="budget_tokens"):
        compact_messages(MSGS, budget_tokens=MAX_TOKEN_COUNT + 1)


def _router(spec, cfg=None):
    router = object.__new__(Router)
    router.cfg = cfg or {}
    router._learned_context = {}
    router._learned_context_lock = threading.Lock()
    router.model_spec = lambda provider, mid: spec
    router.store = type("S", (), {"clock": lambda self: 1000.0})()
    return router


def test_router_huge_int_context_feeders_clamp_instead_of_crashing():
    spec = {"max_output_tokens": 10 ** 400,
            "min_output_tokens": 10 ** 400,
            "context_tokens": 10 ** 400}
    router = _router(spec, {"routing": {
        "context_learned_ttl_seconds": 10 ** 400}})
    assert router._reserved_output(
        "p", "m", {"max_tokens": 10 ** 400}) == MAX_TOKEN_COUNT
    assert router._effective_context("p", "m") == MAX_TOKEN_COUNT
    # Fits under the clamped limit: no compaction, and no OverflowError.
    assert router._compact_to({"messages": MSGS}, "p", "m") is None
    router._learn_context_limit("p", "m", {"messages": MSGS})
    learned_limit, expires = router._learned_context[("p", "m")]
    assert 0 <= learned_limit <= MAX_TOKEN_COUNT
    assert 1000.0 < expires <= 1000.0 + 30 * 86400


def test_router_bool_role_cap_and_floor_are_ignored():
    router = _router({"max_output_tokens": 2048, "min_output_tokens": True},
                     {"roles": {"x": {"max_output_tokens": True}}})
    # True must not act as a 1-token role cap.
    assert router._reserved_output("p", "m", {}, role="x") == 2048
    assert router._reserved_output(
        "p", "m", {"max_tokens": 10 ** 400}, role="x") == 2048


def test_reset_at_huge_int_returns_none_never_raises():
    assert _reset_at(10 ** 5000, 1000.0) is None
    assert _reset_at(10 ** 400, 1000.0) is None
    assert _reset_at("9" * 5000 + "s", 1000.0) is None
    assert _reset_at("30s", 1000.0) == 1030.0


def test_prepare_never_emits_unbounded_or_bool_derived_max_tokens():
    mid = "openai/gpt-oss-20b"
    router = _router({})
    router.cfg = {
        "providers": {"groq": {"models": [{
            "id": mid, "free": True,
            "max_output_tokens": 10 ** 5000,
            "min_output_tokens": "lots",
        }]}},
        "roles": {"x": {"max_output_tokens": True}},
    }
    router.models = lambda: [("groq", mid)]
    payload, _ = router.prepare(
        {"model": mid, "max_tokens": 10 ** 5000, "messages": MSGS},
        "groq", mid, role="x")
    assert payload["max_tokens"] == MAX_TOKEN_COUNT
