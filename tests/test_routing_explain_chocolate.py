"""Routing explain capability: ordered candidates with reasons, offline.

The order explained must be exactly the order routing would use
(``order_for_task`` when routing is enabled); the explanation adds why:
task preference, measured ranking position, allowed classes, declared-free
status, adaptive health demotion, availability, low-quota demotion and any
caller-supplied quality inputs. No provider calls, no secrets in output.
"""
import copy
import json
import random

import pytest

from megacook.routing import (
    adaptive_order,
    explain_routing,
    format_explanation,
    main,
    order_for_task,
)

MODELS = [("p1", "a"), ("p2", "b"), ("p3", "c"), ("p4", "d")]


class FakeStore:
    def __init__(self, health=None, available=None, low=()):
        self.health = health or {}
        self.available = available or {}
        self.low = set(low)
        self.calls = []

    def provider_health(self, providers):
        self.calls.append("provider_health")
        return {p: self.health[p] for p in providers if p in self.health}

    def status(self, provider, mid):
        self.calls.append("status")
        return {"available": self.available.get((provider, mid), True)}

    def low_quota_models(self, models):
        self.calls.append("low_quota_models")
        return set(self.low)


def cfg(**over):
    base = {
        "providers": {
            "p1": {"models": [{"id": "a", "free": True}]},
            "p2": {"models": [{"id": "b", "free": True}]},
            "p3": {"models": [{"id": "c", "free": True}]},
            "p4": {"models": [{"id": "d", "free": True}]},
        },
        "routing": {"enabled": True, "prefer": {"code": ["p3/c", "p1/a"]}},
        "adaptive": {"enabled": True},
    }
    base.update(over)
    return base


def keys(report):
    return [row["model"] for row in report["candidates"]]


def test_explain_order_matches_order_for_task_with_reasons():
    store = FakeStore()
    report = explain_routing(cfg(), store, MODELS, list(MODELS), "code")
    expected = order_for_task(cfg(), FakeStore(), MODELS, list(MODELS), "code")
    assert keys(report) == [f"{p}/{m}" for p, m in expected]
    assert keys(report) == ["p3/c", "p1/a", "p2/b", "p4/d"]
    assert report["task"] == "code"
    assert [r["rank"] for r in report["candidates"]] == [1, 2, 3, 4]
    first, _, third, _ = report["candidates"]
    assert first["preferred"] is True and first["prefer_position"] == 1
    assert "preferred_for_task" in first["reasons"]
    assert third["preferred"] is False and third["ranked_position"] == 2
    assert "ranked_candidate" in third["reasons"]
    assert all(r["free"] is True for r in report["candidates"])
    assert all("declared_free" in r["reasons"] for r in report["candidates"])
    assert report["excluded"] == []


def test_explain_reports_excluded_and_ignored_preferences():
    c = cfg()
    c["providers"]["p2"]["allowed_classes"] = ["chat"]
    c["providers"]["p1"]["models"].append({"id": "off", "free": True,
                                           "enabled": False})
    c["routing"]["prefer"]["code"] = ["unknown/x", "p1/off", "p2/b", "p3/c"]
    ranked = [("p1", "a"), ("p2", "b"), ("p3", "c")]  # p4/d never ranked
    report = explain_routing(c, FakeStore(), MODELS, ranked, "code")
    assert keys(report) == ["p3/c", "p1/a"]
    excluded = {r["model"]: r["reasons"] for r in report["excluded"]}
    assert "provider_not_allowed_for_task" in excluded["p2/b"]
    assert "not_ranked_and_not_preferred" in excluded["p4/d"]
    ignored = {r["model"]: r["reasons"] for r in report["ignored_preferences"]}
    assert "unknown_model" in ignored["unknown/x"]
    assert "not_in_candidate_set" in ignored["p1/off"]
    assert "provider_not_allowed_for_task" in ignored["p2/b"]
    row = report["excluded"][0]
    assert row["allowed_classes"] == ["chat"]


def test_explain_adaptive_tiers_health_availability_low_quota():
    c = cfg()
    c["routing"]["prefer"] = {}
    store = FakeStore(
        health={"p1": {"score": 0.31, "demoted": True,
                       "reasons": ["rate_limits", "planted-secret-reason"],
                       "success_rate": 0.5, "rate_limit_rate": 0.4,
                       "mean_latency_seconds": 2.5, "rate_limit_streak": 3,
                       "recent_attempts": 9.0, "api_key": "sk-planted"}},
        available={("p2", "b"): False},
        low={"p3/c"},
    )
    report = explain_routing(c, store, MODELS, list(MODELS), "code")
    expected = order_for_task(c, FakeStore(
        health=store.health, available=store.available, low=store.low),
        MODELS, list(MODELS), "code")
    assert keys(report) == [f"{p}/{m}" for p, m in expected]
    # healthy+available first, then low-quota, then demoted, then unavailable
    assert keys(report) == ["p4/d", "p3/c", "p1/a", "p2/b"]
    by_key = {r["model"]: r for r in report["candidates"]}
    assert by_key["p1/a"]["demoted"] is True
    assert "provider_demoted" in by_key["p1/a"]["reasons"]
    assert by_key["p1/a"]["health"]["reasons"] == ["rate_limits"]
    assert by_key["p1/a"]["health"]["score"] == 0.31
    assert by_key["p2/b"]["available"] is False
    assert "unavailable" in by_key["p2/b"]["reasons"]
    assert by_key["p3/c"]["low_quota"] is True
    assert "low_quota_demoted" in by_key["p3/c"]["reasons"]
    assert by_key["p4/d"]["tier"] == {"available": True, "demoted": False,
                                      "low_quota": False}
    assert "sk-planted" not in json.dumps(report)
    assert "planted-secret-reason" not in json.dumps(report)


def test_explain_routing_disabled_ignores_preference_but_keeps_gates():
    c = cfg()
    c["routing"]["enabled"] = False
    c["providers"]["p2"]["allowed_classes"] = ["chat"]
    report = explain_routing(c, FakeStore(), MODELS, list(MODELS), "code")
    expected = [(p, m) for p, m in adaptive_order(c, FakeStore(), list(MODELS))
                if p != "p2"]
    assert keys(report) == [f"{p}/{m}" for p, m in expected]
    assert keys(report) == ["p1/a", "p3/c", "p4/d"]
    assert report["routing_enabled"] is False
    assert any("routing_disabled" in n for n in report["notes"])
    assert all(r["preferred"] is False for r in report["candidates"])


def test_explain_adaptive_disabled_does_not_consult_health():
    c = cfg()
    c["adaptive"] = {"enabled": False}

    class Exploding(FakeStore):
        def provider_health(self, providers):
            raise AssertionError("health must not be consulted")

        def status(self, provider, mid):
            raise AssertionError("status must not be consulted")

    report = explain_routing(c, Exploding(), MODELS, list(MODELS), "code")
    assert keys(report) == ["p3/c", "p1/a", "p2/b", "p4/d"]
    assert report["adaptive_enabled"] is False
    assert all(r["available"] is None and r["demoted"] is None
               for r in report["candidates"])
    assert all("health_not_consulted" in r["reasons"]
               for r in report["candidates"])


def test_explain_without_store_is_offline_base_order():
    report = explain_routing(cfg(), None, MODELS, list(MODELS), "code")
    assert keys(report) == ["p3/c", "p1/a", "p2/b", "p4/d"]
    assert any("no_store" in n for n in report["notes"])
    assert all(r["available"] is None for r in report["candidates"])


def test_explain_free_declaration_and_no_secrets():
    c = cfg()
    c["providers"]["p1"]["api_key"] = "sk-planted-config"
    c["providers"]["p1"]["base_url"] = "https://planted.example/?key=sk-x"
    c["providers"]["p2"]["models"] = [{"id": "b", "free": True, "paid": True}]
    c["providers"]["p3"]["models"] = [{"id": "c"}]  # not declared free
    models = MODELS + [("ghost", "g")]
    c["providers"]["ghost"] = {"allowed_classes": ["code", "sk-planted-class"]}
    report = explain_routing(c, FakeStore(), models, models, "code",
                             quality={"p1/a": {"quality": 0.9, "samples": 5,
                                               "sufficient": True,
                                               "prompt": "sk-planted-quality"}})
    by_key = {r["model"]: r for r in report["candidates"]}
    assert by_key["p1/a"]["free"] is True
    assert by_key["p2/b"]["free"] is False
    assert "declared_paid" in by_key["p2/b"]["reasons"]
    assert by_key["p3/c"]["free"] is False
    assert "not_declared_free" in by_key["p3/c"]["reasons"]
    assert by_key["ghost/g"]["free"] is None
    assert "free_status_unknown" in by_key["ghost/g"]["reasons"]
    assert by_key["ghost/g"]["allowed_classes"] == ["code"]
    dumped = json.dumps(report, sort_keys=True)
    for secret in ("sk-planted-config", "planted.example", "sk-planted-class",
                   "sk-planted-quality"):
        assert secret not in dumped


def test_explain_quality_inputs_shown_but_do_not_reorder():
    quality = {
        "p4/d": {"quality": 0.99, "samples": 20, "effective_samples": 18.5,
                 "sufficient": True, "combined": 0.9, "base_score": 0.8},
        "p3/c": {"quality": 0.4, "samples": 1, "sufficient": False},
        "p1/a": 0.7,
    }
    report = explain_routing(cfg(), FakeStore(), MODELS, list(MODELS), "code",
                             quality=quality)
    assert keys(report) == ["p3/c", "p1/a", "p2/b", "p4/d"]  # routing order
    by_key = {r["model"]: r for r in report["candidates"]}
    assert by_key["p4/d"]["quality"]["quality"] == 0.99
    assert "quality_sufficient" in by_key["p4/d"]["reasons"]
    assert "quality_insufficient_samples" in by_key["p3/c"]["reasons"]
    assert by_key["p1/a"]["quality"] == {"quality": 0.7}
    assert by_key["p2/b"]["quality"] is None
    assert report["quality_applied"] is False


def test_explain_deterministic_and_does_not_mutate_inputs():
    c = cfg()
    models, ranked = list(MODELS), list(reversed(MODELS))
    snapshot = copy.deepcopy((c, models, ranked))
    store = FakeStore(health={"p1": {"score": 0.5, "demoted": True,
                                     "reasons": ["slow"]}}, low={"p2/b"})
    first = explain_routing(c, store, models, ranked, "code")
    second = explain_routing(c, FakeStore(health=store.health, low=store.low),
                             models, ranked, "code")
    assert first == second
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert (c, models, ranked) == snapshot


def test_explain_duplicates_deduped_and_noted():
    ranked = [("p1", "a"), ("p1", "a"), ("p2", "b")]
    report = explain_routing(cfg(), FakeStore(), MODELS, ranked, "chat")
    assert keys(report) == ["p1/a", "p2/b"]
    dup = [r for r in report["excluded"] if "duplicate_candidate" in r["reasons"]]
    assert [r["model"] for r in dup] == ["p1/a"]


def test_explain_order_equivalence_fuzz():
    rng = random.Random(20270101)
    for _ in range(200):
        providers = ["p1", "p2", "p3"]
        models = [(p, f"m{i}") for p in providers for i in range(rng.randint(1, 2))]
        ranked = list(models)
        rng.shuffle(ranked)
        c = {"providers": {}, "routing": {"prefer": {}}, "adaptive": {"enabled": True}}
        for p in providers:
            c["providers"][p] = ({"allowed_classes": rng.sample(
                ["code", "chat", "review"], rng.randint(1, 3))}
                if rng.random() < 0.5 else {})
        task = rng.choice(["code", "chat", "review"])
        pref = [f"{p}/{m}" for p, m in models] + ["unknown/x"]
        rng.shuffle(pref)
        c["routing"]["prefer"][task] = pref[:rng.randint(0, len(pref))]
        health = {p: {"demoted": rng.random() < 0.4, "score": 0.5,
                      "reasons": ["slow"]} for p in providers}
        available = {pair: rng.random() < 0.7 for pair in models}
        low = {f"{p}/{m}" for p, m in models if rng.random() < 0.3}
        report = explain_routing(c, FakeStore(health, available, low),
                                 models, ranked, task)
        expected = order_for_task(c, FakeStore(health, available, low),
                                  models, ranked, task)
        assert keys(report) == [f"{p}/{m}" for p, m in expected]


def test_format_explanation_text():
    c = cfg()
    c["providers"]["p2"]["allowed_classes"] = ["chat"]
    report = explain_routing(c, FakeStore(), MODELS, list(MODELS), "code")
    text = format_explanation(report)
    assert "task: code" in text
    assert "1. p3/c" in text and "preferred_for_task" in text
    assert "excluded:" in text and "p2/b" in text
    assert "provider_not_allowed_for_task" in text


def test_cli_json_with_candidates_prefer_and_inputs(tmp_path, capsys):
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps({
        "health": {"p1": {"score": 0.2, "demoted": True,
                          "reasons": ["rate_limits"], "api_key": "sk-planted"}},
        "available": {"p2/b": False},
        "low_quota": ["p3/c"],
        "quality": {"p4/d": {"quality": 0.9, "samples": 9, "sufficient": True}},
    }))
    rc = main(["explain", "--task", "code", "--json",
               "--candidate", "p1/a", "--candidate", "p2/b",
               "--candidate", "p3/c", "--candidate", "p4/d",
               "--inputs-json", str(inputs)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "sk-planted" not in out
    report = json.loads(out)
    assert [r["model"] for r in report["candidates"]] == \
        ["p4/d", "p3/c", "p1/a", "p2/b"]
    assert report["candidates"][0]["quality"]["quality"] == 0.9


def test_cli_text_and_invalid_task(capsys):
    rc = main(["explain", "--task", "code",
               "--candidate", "p1/a", "--candidate", "p2/b",
               "--prefer", "p2/b"])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.index("p2/b") < out.index("p1/a")
    assert main(["explain", "--task", "nonsense",
                 "--candidate", "p1/a"]) == 2
    assert "invalid task" in capsys.readouterr().err


def test_cli_missing_config_is_clean_error(capsys, tmp_path):
    rc = main(["explain", "--task", "code",
               "--config", str(tmp_path / "nope.toml")])
    assert rc == 2
    assert "Traceback" not in capsys.readouterr().err


def test_cli_no_candidates_is_clean_error(capsys):
    assert main(["explain", "--task", "code"]) == 2
    assert "candidate" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["noslash", "/model", "provider/", ""])
def test_cli_bad_candidate_is_clean_error(bad, capsys):
    assert main(["explain", "--task", "code", "--candidate", bad]) == 2
    capsys.readouterr()
