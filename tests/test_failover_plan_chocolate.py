"""Offline failover planner: ordering, exclusions, verdicts, fail-closed."""
import copy
import math

from megacook.failover_plan import plan_failover

SECRET = "sk-planted-secret-value-1234567890"


def cfg():
    return {
        "providers": {
            "groq": {"enabled": True, "models": [
                {"id": "llama-free", "free": True},
                {"id": "paid-model", "free": True, "paid": True},
            ]},
            "gemini": {"enabled": True, "models": [
                {"id": "gemini-free", "free": True},
                {"id": "gemini-off", "free": True, "enabled": False},
            ]},
            "openrouter": {"enabled": True, "models": [
                {"id": "vendor/model:free", "free": True},
                {"id": "vendor/model", "free": True},
            ]},
            "cohere": {"enabled": False, "models": [
                {"id": "command-a-03-2025", "free": True},
            ]},
        },
        "routing": {"prefer": {"chat": ["gemini/gemini-free"]}},
    }


def healthy_components():
    return {
        "quota": {"ok": True, "status": "ok"},
        "router": {"ok": True, "status": "ok"},
        "autoscaler": {"ok": True, "status": "ok"},
    }


def keys(plan):
    return [row["key"] for row in plan["chain"]]


def reasons(plan):
    return {(row["provider"], row["model"]): row["reason"]
            for row in plan["excluded"]}


def test_ready_chain_prefer_first_and_exclusions_explained():
    plan = plan_failover(
        cfg(), component_health=healthy_components(),
        provider_health={"groq": {"score": 0.9, "demoted": False},
                         "gemini": {"score": 0.9, "demoted": False},
                         "openrouter": {"score": 0.9, "demoted": False}},
        task="chat")
    assert plan["verdict"] == "ready"
    assert plan["next_action"] == "use_chain"
    assert keys(plan)[0] == "gemini/gemini-free"  # routing.prefer honoured
    assert set(keys(plan)) == {"groq/llama-free", "gemini/gemini-free",
                               "openrouter/vendor/model:free"}
    assert [r["rank"] for r in plan["chain"]] == [1, 2, 3]
    r = reasons(plan)
    assert r[("groq", "paid-model")] == "paid"
    assert r[("openrouter", "vendor/model")] == "paid"  # not :free
    assert r[("gemini", "gemini-off")] == "disabled"
    assert r[("cohere", "command-a-03-2025")] == "disabled"
    assert plan["counts"]["healthy_providers"] == 3


def test_degraded_provider_is_last_resort_and_verdict_degraded():
    plan = plan_failover(
        cfg(), component_health=healthy_components(),
        provider_health={"groq": {"score": 0.3, "demoted": True},
                         "gemini": "ok", "openrouter": "ok"})
    assert plan["verdict"] == "degraded"
    assert keys(plan)[-1] == "groq/llama-free"
    assert plan["chain"][-1]["tier"] == "degraded"


def test_degraded_excluded_when_not_allowed():
    plan = plan_failover(
        cfg(), component_health=healthy_components(), allow_degraded=False,
        provider_health={"groq": "degraded", "gemini": "down",
                         "openrouter": "down"})
    assert plan["chain"] == []
    assert plan["verdict"] == "blocked"
    assert reasons(plan)[("groq", "llama-free")] == "degraded"
    assert reasons(plan)[("gemini", "gemini-free")] == "down"
    assert plan["next_action"] == "wait_for_provider_recovery"


def test_down_provider_excluded_but_chain_survives_degraded():
    plan = plan_failover(
        cfg(), component_health=healthy_components(),
        provider_health={"groq": {"ok": False, "status": "down"},
                         "gemini": "ok", "openrouter": "ok"})
    assert "groq/llama-free" not in keys(plan)
    assert plan["verdict"] == "degraded"
    assert reasons(plan)[("groq", "llama-free")] == "down"


def test_router_down_blocks_and_autoscaler_stale_degrades():
    comps = healthy_components()
    comps["router"] = {"ok": False, "status": "down", "error": SECRET}
    plan = plan_failover(cfg(), component_health=comps)
    assert plan["verdict"] == "blocked"
    assert plan["next_action"] == "restore_router"
    assert SECRET not in repr(plan)

    comps = healthy_components()
    comps["autoscaler"] = {"ok": False, "status": "stale", "age_seconds": 999}
    plan = plan_failover(cfg(), component_health=comps)
    assert plan["verdict"] == "degraded"
    assert plan["next_action"] == "restore_autoscaler"
    assert plan["components"]["autoscaler"] == "degraded"


def test_kill_switch_engaged_blocks_without_suggesting_override():
    comps = healthy_components()
    comps["kill_switch"] = {"ok": False, "status": "engaged"}
    plan = plan_failover(cfg(), component_health=comps)
    assert plan["verdict"] == "blocked"
    assert plan["next_action"] == "respect_kill_switch"


def test_single_provider_chain_is_degraded_no_redundancy():
    one = {"providers": {"groq": {"models": [
        {"id": "a-free", "free": True}, {"id": "b-free", "free": True}]}}}
    plan = plan_failover(one, component_health=healthy_components())
    assert len(plan["chain"]) == 2
    assert plan["verdict"] == "degraded"
    assert plan["next_action"] == "add_second_provider"


def test_paid_never_admitted_variants():
    bad = {"providers": {
        "nous": {"models": [{"id": "x/y:free", "free": True}]},
        "unknownlane": {"models": [{"id": "m", "free": True}]},
        "groq": {"models": [{"id": "no-free-flag"},
                            {"id": "free-false", "free": False},
                            {"id": "ok-free", "free": True}]},
        "gemini": {"models": [{"id": "g-free", "free": True}]},
    }}
    plan = plan_failover(bad, component_health=healthy_components())
    assert set(keys(plan)) == {"groq/ok-free", "gemini/g-free"}
    r = reasons(plan)
    assert r[("nous", "x/y:free")] == "paid"
    assert r[("unknownlane", "m")] == "paid"
    assert r[("groq", "no-free-flag")] == "paid"
    assert r[("groq", "free-false")] == "paid"


def test_extra_provider_lane_admitted_only_when_declared():
    base = {"providers": {
        "mylane": {"models": [{"id": "m-free", "free": True}]},
        "groq": {"models": [{"id": "g-free", "free": True}]}}}
    plan = plan_failover(copy.deepcopy(base),
                         component_health=healthy_components())
    assert "mylane/m-free" not in keys(plan)
    base["extra_providers"] = {"mylane": "https://example.invalid/v1"}
    plan = plan_failover(base, component_health=healthy_components())
    assert "mylane/m-free" in keys(plan)


def test_task_class_restriction_and_string_trap():
    c = cfg()
    c["providers"]["groq"]["allowed_classes"] = ["code"]
    plan = plan_failover(c, component_health=healthy_components(), task="chat")
    assert reasons(plan)[("groq", "llama-free")] == "task_class"
    # A bare string must not pass provider_allows' substring check.
    c["providers"]["groq"]["allowed_classes"] = "chat"
    plan = plan_failover(c, component_health=healthy_components(), task="chat")
    assert "groq/llama-free" not in keys(plan)
    assert reasons(plan)[("groq", "llama-free")] == "malformed"


def test_quality_reorders_within_healthy_tier_only():
    summaries = {
        "groq/llama-free": {"quality": 0.95, "samples": 20,
                            "effective_samples": 20.0},
        "gemini/gemini-free": {"quality": 0.1, "samples": 20,
                               "effective_samples": 20.0},
        "openrouter/vendor/model:free": {"quality": 0.99, "samples": 1,
                                         "effective_samples": 1.0},
    }
    c = cfg()
    c["routing"] = {}
    plan = plan_failover(c, component_health=healthy_components(),
                         quality_summaries=summaries, task="chat", now=1000.0)
    assert keys(plan).index("groq/llama-free") < \
        keys(plan).index("gemini/gemini-free")
    by_key = {r["key"]: r for r in plan["chain"]}
    assert by_key["groq/llama-free"]["quality"] == 0.95
    assert by_key["groq/llama-free"]["quality_sufficient"] is True
    # Thin evidence: neutral, not promoted on a 0.99 from one sample.
    assert by_key["openrouter/vendor/model:free"]["quality"] is None
    assert by_key["openrouter/vendor/model:free"]["quality_sufficient"] is False


def test_malformed_quality_store_never_breaks_or_admits():
    class BadStore:
        def summary(self, model, category, **kw):
            if "groq" in model:
                raise RuntimeError(SECRET)
            return {"quality": math.nan, "samples": "lots",
                    "effective_samples": math.inf, "catastrophic": -5,
                    "sufficient": True, "category": category,
                    "last_at": SECRET}

    plan = plan_failover(cfg(), component_health=healthy_components(),
                         quality_store=BadStore(), now=1000.0)
    assert len(plan["chain"]) == 3
    assert SECRET not in repr(plan)
    assert all(math.isfinite(r["combined"]) for r in plan["chain"])


def test_malformed_state_fails_closed_without_echoing_secrets():
    for bad_cfg, comps, task in [
        (None, healthy_components(), "chat"),
        ({"providers": []}, healthy_components(), "chat"),
        (cfg(), {"router": {"ok": "yes", "status": SECRET}}, "chat"),
        (cfg(), healthy_components(), SECRET),
        (cfg(), "not-a-dict", "chat"),
    ]:
        plan = plan_failover(bad_cfg, component_health=comps, task=task)
        assert plan["verdict"] == "blocked"
        assert plan["chain"] == []
        assert plan["next_action"] == "fix_malformed_state"
        assert SECRET not in repr(plan)


def test_nan_huge_and_bool_health_scores_exclude_provider():
    for score in (math.nan, math.inf, 10 ** 400, True, "0.9", -1, 2):
        plan = plan_failover(
            cfg(), component_health=healthy_components(),
            provider_health={"groq": {"score": score, "demoted": False},
                             "gemini": "ok", "openrouter": "ok"})
        assert "groq/llama-free" not in keys(plan), score
        assert reasons(plan)[("groq", "llama-free")] == "malformed"
        assert plan["verdict"] == "degraded"


def test_secret_bearing_fields_never_echoed():
    c = cfg()
    c["providers"]["groq"]["api_key"] = SECRET
    c["providers"]["groq"]["models"].append(
        {"id": f"bad id {SECRET}", "free": True})
    c["routing"]["prefer"]["chat"].append(SECRET)
    plan = plan_failover(
        c, component_health=healthy_components(),
        provider_health={"groq": {"score": 0.9, "demoted": False,
                                  "reasons": [SECRET], "error": SECRET},
                         "gemini": "ok", "openrouter": "ok"},
        base_scores={SECRET: 1.0, "groq/llama-free": math.nan})
    assert SECRET not in repr(plan)
    assert "groq/llama-free" in keys(plan)


def test_unavailable_and_duplicate_candidates():
    c = cfg()
    c["providers"]["groq"]["models"].append(
        {"id": "llama-free", "free": True})
    plan = plan_failover(
        c, component_health=healthy_components(),
        availability={"gemini/gemini-free": False,
                      "openrouter/vendor/model:free": "yes"})
    r = reasons(plan)
    assert r[("gemini", "gemini-free")] == "unavailable"
    assert r[("openrouter", "vendor/model:free")] == "malformed"
    assert "duplicate" in [row["reason"] for row in plan["excluded"]]
    assert keys(plan) == ["groq/llama-free"]


def test_huge_candidate_set_fails_closed():
    many = {"providers": {"groq": {"models": [
        {"id": f"m{i}-free", "free": True} for i in range(600)]}}}
    plan = plan_failover(many, component_health=healthy_components())
    assert plan["verdict"] == "blocked"
    assert plan["chain"] == []
    assert "too_many_candidates" in plan["errors"]


def test_max_chain_truncates_with_reason_and_validates():
    plan = plan_failover(cfg(), component_health=healthy_components(),
                         max_chain=2)
    assert len(plan["chain"]) == 2
    assert "chain_limit" in [r["reason"] for r in plan["excluded"]]
    for bad in (0, -1, True, 10 ** 9, "2"):
        plan = plan_failover(cfg(), component_health=healthy_components(),
                             max_chain=bad)
        assert plan["verdict"] == "blocked" and plan["chain"] == []


def test_inputs_not_mutated_and_deterministic():
    c, comps = cfg(), healthy_components()
    health = {"groq": {"score": 0.9, "demoted": False}}
    snapshot = copy.deepcopy((c, comps, health))
    first = plan_failover(c, component_health=comps, provider_health=health)
    second = plan_failover(c, component_health=comps, provider_health=health)
    assert first == second
    assert (c, comps, health) == snapshot


def test_no_providers_blocked_with_free_next_action():
    plan = plan_failover({"providers": {}},
                         component_health=healthy_components())
    assert plan["verdict"] == "blocked"
    assert plan["next_action"] == "add_free_provider"
