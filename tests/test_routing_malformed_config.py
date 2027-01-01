"""Malformed routing config must fail closed, never crash or widen access.

Regression tests for #325: ``megacook/routing.py`` trusted config shapes
blindly, so a bad ``long_context_chars`` crashed classification, a bare-string
``allowed_classes`` substring-matched (``review`` allowed by ``review_gate``),
and malformed ``routing``/``prefer``/``adaptive`` sections raised instead of
degrading to the ranked order. Well-formed config is unchanged.
"""
import math

import pytest

from megacook.routing import (
    adaptive_order,
    classify_task,
    order_for_task,
    provider_allows,
)

SHORT = {"messages": [{"role": "user", "content": "hello"}]}
AT_DEFAULT = {"messages": [{"role": "user", "content": "x" * 12000}]}


class _Store:
    def __init__(self, demoted=(), unavailable=()):
        self.demoted = set(demoted)
        self.unavailable = set(unavailable)

    def provider_health(self, providers):
        return {p: {"demoted": p in self.demoted} for p in providers}

    def status(self, provider, mid):
        return {"available": (provider, mid) not in self.unavailable}


# --- classify_task: long_context_chars -------------------------------------

@pytest.mark.parametrize("bad", [
    "abc", "", "12.5", None, True, False, 0, -1, -12000, 0.5, -0.5,
    math.nan, math.inf, -math.inf, -1e30, [], {}, b"100", object(), "²", "-5",
])
def test_bad_long_context_chars_falls_back_to_default(bad):
    cfg = {"routing": {"long_context_chars": bad}}
    # Default 12000 applies: short stays chat, exactly-at-default is long.
    assert classify_task(SHORT, {}, cfg) == "chat"
    assert classify_task(AT_DEFAULT, {}, cfg) == "long_context"


@pytest.mark.parametrize("cfg", [
    None, [], "cfg", 5, True,
    {"routing": []}, {"routing": "routing"}, {"routing": 5},
    {"routing": True}, {"routing": None}, {},
])
def test_non_dict_cfg_or_routing_uses_default_threshold(cfg):
    assert classify_task(SHORT, {}, cfg) == "chat"
    assert classify_task(AT_DEFAULT, {}, cfg) == "long_context"


def test_valid_long_context_chars_unchanged_and_huge_capped():
    assert classify_task(SHORT, {}, {"routing": {"long_context_chars": 5}}) \
        == "long_context"
    assert classify_task(SHORT, {}, {"routing": {"long_context_chars": 6}}) == "chat"
    assert classify_task(SHORT, {}, {"routing": {"long_context_chars": 1}}) \
        == "long_context"
    # Shapes int() always accepted keep working.
    assert classify_task(SHORT, {}, {"routing": {"long_context_chars": "5"}}) \
        == "long_context"
    assert classify_task(SHORT, {}, {"routing": {"long_context_chars": 5.9}}) \
        == "long_context"
    # Huge thresholds are capped, not overflowed: nothing real is long_context.
    for huge in (10**30, 10**400, 1e30, "9" * 5000):
        cfg = {"routing": {"long_context_chars": huge}}
        assert classify_task(AT_DEFAULT, {}, cfg) == "chat"


# --- provider_allows: allowed_classes is a safety boundary ------------------

def _cfg(allowed_marker):
    provider = {} if allowed_marker is ... else {"allowed_classes": allowed_marker}
    return {"providers": {"p1": provider}}


@pytest.mark.parametrize("bad", [
    "review_gate", "review", "", 5, 0, True, False, None,
    {"review": True}, b"review", ["review", 5], ["review", None],
    [""], [" review"], [["review"]], (x for x in ["review"]),
])
def test_malformed_allowed_classes_fails_closed(bad):
    cfg = _cfg(bad)
    # Nothing is allowed — in particular no substring widening.
    assert provider_allows(cfg, "p1", "review") is False
    assert provider_allows(cfg, "p1", "review_gate") is False
    assert provider_allows(cfg, "p1", "chat") is False


def test_bare_string_allowed_classes_does_not_substring_match():
    cfg = _cfg("review_gate")
    assert provider_allows(cfg, "p1", "review") is False
    assert provider_allows(cfg, "p1", "gate") is False
    assert provider_allows(cfg, "p1", "eview_gat") is False


@pytest.mark.parametrize("allowed", [
    ["review"], ("review",), {"review"}, frozenset({"review"}),
    ["code", "review"],
])
def test_well_formed_allowed_classes_unchanged(allowed):
    cfg = _cfg(allowed)
    assert provider_allows(cfg, "p1", "review") is True
    assert provider_allows(cfg, "p1", "chat") is False


@pytest.mark.parametrize("allowed", [..., [], (), set(), frozenset()])
def test_absent_or_empty_allowed_classes_is_unrestricted(allowed):
    assert provider_allows(_cfg(allowed), "p1", "anything") is True


def test_provider_allows_malformed_containers_fail_closed():
    # Unknown provider / no providers section: no restriction exists.
    assert provider_allows({"providers": {}}, "nope", "chat") is True
    assert provider_allows({}, "p1", "chat") is True
    # Malformed containers could be hiding a restriction: fail closed.
    for cfg in (None, [], "cfg", 5,
                {"providers": []}, {"providers": "p1"}, {"providers": None},
                {"providers": {"p1": "review"}}, {"providers": {"p1": 5}},
                {"providers": {"p1": None}}, {"providers": {"p1": []}}):
        assert provider_allows(cfg, "p1", "chat") is False, cfg


# --- order_for_task / adaptive_order: malformed sections degrade ------------

MODELS = [("p1", "a"), ("p2", "b"), ("p3", "c")]


def _order_cfg(**extra):
    cfg = {"providers": {"p1": {}, "p2": {}, "p3": {}}}
    cfg.update(extra)
    return cfg


@pytest.mark.parametrize("extra", [
    {"routing": "x"}, {"routing": []}, {"routing": 5}, {"routing": None},
    {"routing": {"prefer": "p2/b"}}, {"routing": {"prefer": []}},
    {"routing": {"prefer": 5}}, {"routing": {"prefer": None}},
    {"routing": {"prefer": {"code": "p2/b"}}},
    {"routing": {"prefer": {"code": 5}}},
    {"routing": {"prefer": {"code": [["p2/b"]]}}},
    {"routing": {"prefer": {"code": ["p2/b", 5]}}},
    {"routing": {"prefer": {"code": [" p2/b"]}}},
])
def test_malformed_routing_or_prefer_degrades_to_ranked(extra):
    cfg = _order_cfg(**extra)
    assert order_for_task(cfg, _Store(), MODELS, list(MODELS), "code") == MODELS


def test_order_for_task_non_dict_cfg_degrades_to_ranked():
    for cfg in (None, [], "cfg", 5):
        assert order_for_task(cfg, _Store(), MODELS, list(MODELS), "code") == MODELS


def test_order_for_task_valid_prefer_and_restriction_unchanged():
    cfg = _order_cfg(routing={"prefer": {"code": ["p3/c", "p1/a"]}})
    assert order_for_task(cfg, _Store(), MODELS, list(MODELS), "code") == \
        [("p3", "c"), ("p1", "a"), ("p2", "b")]
    # A bare-string restriction excludes the provider entirely, no widening.
    cfg = _order_cfg(routing={"prefer": {"code": ["p2/b"]}})
    cfg["providers"]["p2"] = {"allowed_classes": "review_gate"}
    assert order_for_task(cfg, _Store(), MODELS, list(MODELS), "review") == \
        [("p1", "a"), ("p3", "c")]


@pytest.mark.parametrize("adaptive", [
    "yes", 5, [], None, True,
    {"enabled": "false"}, {"enabled": "true"}, {"enabled": 0},
    {"enabled": 1}, {"enabled": None},
])
def test_malformed_adaptive_degrades_to_ranked_order(adaptive):
    cfg = _order_cfg(adaptive=adaptive)
    store = _Store(demoted={"p1"}, unavailable={("p2", "b")})
    assert adaptive_order(cfg, store, list(MODELS)) == MODELS
    assert order_for_task(cfg, store, MODELS, list(MODELS), "code") == MODELS


def test_adaptive_order_well_formed_unchanged():
    store = _Store(demoted={"p1"})
    demoted_last = [("p2", "b"), ("p3", "c"), ("p1", "a")]
    # Absent section and explicit true both keep the default adaptive order.
    assert adaptive_order(_order_cfg(), store, list(MODELS)) == demoted_last
    assert adaptive_order(_order_cfg(adaptive={}), store, list(MODELS)) == demoted_last
    assert adaptive_order(_order_cfg(adaptive={"enabled": True}), store,
                          list(MODELS)) == demoted_last
    assert adaptive_order(_order_cfg(adaptive={"enabled": False}), store,
                          list(MODELS)) == MODELS
    # Non-dict cfg degrades to defaults (adaptive on), never raises.
    assert adaptive_order(None, store, list(MODELS)) == demoted_last
    assert adaptive_order(None, _Store(), []) == []
