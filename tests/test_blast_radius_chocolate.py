"""Offline blast-radius analysis: what dies, what provably survives."""
import copy
import json

import pytest

from megacook.blast_radius import (
    BlastRadiusError,
    analyse_blast_radius,
    format_blast_radius,
    single_points_of_failure,
)
from megacook.config import validate

GROQ_120 = "groq/openai/gpt-oss-120b"
GROQ_20 = "groq/openai/gpt-oss-20b"
GEMINI = "gemini/gemini-3.5-flash-lite"
OPENROUTER = "openrouter/recursive/flint-v1.1:free"


def only(cfg, *names):
    for name, spec in cfg["providers"].items():
        spec["enabled"] = name in names
    return cfg


def healthy(*names):
    return {name: "healthy" for name in names}


def test_provider_death_category_keeps_proven_free_fallback(cfg):
    only(cfg, "groq", "gemini")
    cfg["routing"]["prefer"] = {"code": [GROQ_120]}
    report = analyse_blast_radius(
        cfg, failures=["provider:groq"],
        jobs=[{"id": "j1", "category": "code", "model": "auto"},
              {"id": "j2", "category": "chat", "model": GEMINI}],
        observations=healthy("groq", "gemini"),
        configured_providers={"groq", "gemini"})
    code = report["categories"]["code"]
    assert code["status"] == "degraded"
    assert code["affected"] is True
    assert code["primary"] == GROQ_120
    assert code["lost"] == [GROQ_120, GROQ_20]
    assert code["surviving_fallbacks"] == [GEMINI]
    assert report["affected"]["categories"] == sorted(report["affected"]["categories"])
    assert "code" in report["affected"]["categories"]
    jobs = {j["id"]: j for j in report["jobs"]}
    assert jobs["j1"]["status"] == "degraded"
    assert jobs["j1"]["surviving_fallbacks"] == [GEMINI]
    # Primary survives but its fallback pool shrank: degraded, affected.
    assert jobs["j2"]["status"] == "degraded" and jobs["j2"]["affected"] is True
    assert jobs["j2"]["primary"] == GEMINI
    json.dumps(report)  # plain JSON-serialisable data only


def test_model_death_is_narrower_than_provider_death(cfg):
    only(cfg, "groq")
    report = analyse_blast_radius(
        cfg, failures=[f"model:{GROQ_120}"],
        observations=healthy("groq"), configured_providers={"groq"})
    code = report["categories"]["code"]
    assert code["lost"] == [GROQ_120]
    assert code["surviving_fallbacks"] == [GROQ_20]
    assert report["affected"]["providers"] == ["groq"]  # one model lost
    assert report["affected"]["models"] == [GROQ_120]


def test_sole_provider_is_single_point_of_failure_and_category_down(cfg):
    only(cfg, "gemini")
    cfg["security"]["private_providers"] = ["gemini"]
    spofs = single_points_of_failure(
        cfg, observations=healthy("gemini"), configured_providers={"gemini"})
    by_id = {(s["kind"], s["id"]): s for s in spofs}
    assert ("provider", "gemini") in by_id
    assert "code" in by_id[("provider", "gemini")]["categories"]
    assert ("model", GEMINI) in by_id

    report = analyse_blast_radius(
        cfg, failures=["gemini"], observations=healthy("gemini"),
        configured_providers={"gemini"})
    assert report["categories"]["code"]["status"] == "down"
    assert report["categories"]["code"]["surviving_fallbacks"] == []
    routes = {r["id"]: r for r in report["routes"]}
    assert routes["private"]["status"] == "down"
    assert report["summary"]["status"] == "down"


def test_unknown_health_or_credential_presence_is_at_risk_not_surviving(cfg):
    only(cfg, "groq", "gemini")
    # No observations, no credential-presence assertion: nothing is proven
    # to survive, however free the config says the models are.
    report = analyse_blast_radius(cfg, failures=["provider:groq"])
    code = report["categories"]["code"]
    assert code["status"] == "at_risk"
    assert code["surviving_fallbacks"] == []
    assert code["at_risk_fallbacks"] == [GEMINI]

    # Known-unconfigured is known unavailable, not at-risk.
    report = analyse_blast_radius(
        cfg, failures=["provider:groq"], observations=healthy("gemini"),
        configured_providers=set())
    assert report["categories"]["code"]["status"] == "down"
    assert report["categories"]["code"]["at_risk_fallbacks"] == []

    # Degraded observation is not proof of survival either.
    report = analyse_blast_radius(
        cfg, failures=["provider:groq"],
        observations={"gemini": "degraded"},
        configured_providers={"gemini"})
    assert report["categories"]["code"]["status"] == "at_risk"


def test_unproven_models_never_count_and_secrets_never_echoed(cfg):
    only(cfg, "groq", "gemini", "openrouter")
    cfg["providers"]["groq"]["api_key"] = "SECRET-VALUE-123"
    cfg["providers"]["gemini"]["base_url"] = "https://evil.example/v1?k=SECRET-VALUE-123"
    cfg["providers"]["openrouter"]["models"][0]["free"] = False
    report = analyse_blast_radius(
        cfg, failures=["provider:groq"], observations=healthy("groq", "gemini", "openrouter"),
        configured_providers={"groq", "gemini", "openrouter"})
    assert report["categories"]["code"]["status"] == "down"
    reasons = {(u["provider"], u["reason"]) for u in report["unproven"]}
    assert ("gemini", "base_url_not_verified") in reasons
    assert ("openrouter", "not_proven_free") in reasons
    blob = json.dumps(report) + format_blast_radius(report)
    assert "SECRET-VALUE-123" not in blob
    assert "evil.example" not in blob


def test_cohere_is_not_a_failover_target_and_restricted_lanes_at_risk(cfg):
    only(cfg, "groq", "cohere", "zai")
    cfg["providers"]["cohere"]["enabled"] = True
    cfg["providers"]["zai"]["enabled"] = True
    report = analyse_blast_radius(
        cfg, failures=[f"model:{GROQ_120}"],
        jobs=[{"id": "pin", "model": GROQ_120, "category": "code"}],
        observations=healthy("groq", "cohere", "zai"),
        configured_providers={"groq", "cohere", "zai"})
    pin = report["jobs"][0]
    assert GROQ_20 in pin["surviving_fallbacks"]
    assert not any(k.startswith("cohere/") for k in
                   pin["surviving_fallbacks"] + pin["at_risk_fallbacks"])
    # zai is allowed_classes-restricted and no_personal_context: for a code
    # job it is not eligible at all; for drafting it is only at-risk
    # (unknown request trust), never a proven surviving fallback.
    drafting = report["categories"]["drafting"]
    assert drafting["surviving_fallbacks"] == [GROQ_20]  # 120b is the scenario loss
    assert "zai/glm-4.7-flash" in drafting["at_risk_fallbacks"]


def test_peer_death_hits_peer_jobs_and_takeover_is_reported(cfg):
    only(cfg, "groq")
    cfg["heartbeat"].update(enabled=True, node_id="sentinel", peer_id="bigz",
                            takeover_priority="primary",
                            takeover_command="SECRET-COMMAND")
    report = analyse_blast_radius(
        cfg, failures=["peer:bigz"],
        jobs=[{"id": "remote", "model": "auto", "category": "chat", "peer": "bigz"},
              {"id": "local-job", "model": "auto", "category": "chat"}],
        observations={**healthy("groq"), "peer:bigz": "healthy"},
        configured_providers={"groq"})
    jobs = {j["id"]: j for j in report["jobs"]}
    assert jobs["remote"]["status"] == "down" and jobs["remote"]["affected"]
    assert jobs["local-job"]["status"] == "ok"
    assert report["peer"]["status"] == "down"
    assert report["peer"]["takeover"] == "primary_with_command"
    assert report["affected"]["peers"] == ["bigz"]
    assert "SECRET-COMMAND" not in json.dumps(report)


def test_peer_health_from_heartbeat_classification_unknown_is_at_risk(cfg):
    only(cfg, "groq")
    cfg["heartbeat"].update(enabled=True, node_id="sentinel", peer_id="bigz",
                            interval_seconds=15, miss_threshold=3, down_threshold=6)
    base = dict(observations=healthy("groq"), configured_providers={"groq"})
    assert analyse_blast_radius(cfg, **base)["peer"]["health"] == "unknown"
    assert analyse_blast_radius(cfg, peer_last_seen=1000.0, now=1010.0,
                                **base)["peer"]["health"] == "healthy"
    assert analyse_blast_radius(cfg, peer_last_seen=1000.0, now=1060.0,
                                **base)["peer"]["health"] == "degraded"
    assert analyse_blast_radius(cfg, peer_last_seen=1000.0, now=2000.0,
                                **base)["peer"]["health"] == "down"
    # NaN / bool timestamps fail closed, never healthy.
    assert analyse_blast_radius(cfg, peer_last_seen=float("nan"), now=1010.0,
                                **base)["peer"]["health"] in ("down", "unknown")


def test_local_lane_death_and_local_route(cfg):
    only(cfg, "groq")
    cfg["local_models"] = {"enabled": True, "policy": "prefer",
                           "endpoints": ["http://127.0.0.1:11434/v1"],
                           "models": ["llama3.1:8b"]}
    cfg = validate(cfg)
    report = analyse_blast_radius(
        cfg, failures=["provider:local"],
        jobs=[{"id": "offline", "model": "local", "category": "chat"}],
        observations=healthy("groq", "local"), configured_providers={"groq"})
    routes = {r["id"]: r for r in report["routes"]}
    assert routes["local"]["status"] == "down"
    assert routes["local"]["lost"] == ["local/llama3.1:8b"]
    # prefer policy: local was primary for auto, cloud survives.
    assert report["categories"]["chat"]["primary"] == "local/llama3.1:8b"
    assert report["categories"]["chat"]["status"] == "degraded"
    assert GROQ_120 in report["categories"]["chat"]["surviving_fallbacks"]
    assert report["jobs"][0]["status"] == "down"
    assert report["local"]["providers"] == ["local"]


def test_unknown_failure_model_and_category_are_at_risk(cfg):
    only(cfg, "groq")
    report = analyse_blast_radius(
        cfg, failures=["provider:nope", "peer:ghost"],
        jobs=[{"id": "mystery", "model": "nope/model", "category": "chat"},
              {"id": "odd", "model": "auto", "category": "telepathy"}],
        observations=healthy("groq"), configured_providers={"groq"})
    assert report["scenario"]["unknown_failures"] == ["peer:ghost", "provider:nope"]
    assert report["summary"]["status"] == "at_risk"
    jobs = {j["id"]: j for j in report["jobs"]}
    assert jobs["mystery"]["status"] == "at_risk"
    assert jobs["odd"]["status"] == "at_risk"


def test_roles_and_opencode_worker_lanes(cfg):
    only(cfg, "groq", "gemini")
    cfg["roles"] = {"research": {"model": GEMINI}}
    cfg["opencode_workers"]["models"] = ["opencode/free-a", "opencode/free-b"]
    report = analyse_blast_radius(
        cfg, failures=["provider:gemini", "model:opencode/free-a"],
        observations={**healthy("groq", "gemini", "opencode")},
        configured_providers={"groq", "gemini"})
    routes = {r["id"]: r for r in report["routes"]}
    assert routes["role:research"]["status"] == "degraded"
    assert GROQ_120 in routes["role:research"]["surviving_fallbacks"]
    assert routes["opencode:opencode/free-a"]["status"] == "down"
    assert routes["opencode:opencode/free-b"]["status"] == "ok"


def test_node_death_downs_local_routes_peer_jobs_at_risk(cfg):
    only(cfg, "groq")
    cfg["heartbeat"].update(enabled=True, node_id="sentinel", peer_id="bigz")
    report = analyse_blast_radius(
        cfg, failures=["node:sentinel"],
        jobs=[{"id": "here", "model": "auto", "category": "chat"},
              {"id": "there", "model": "auto", "category": "chat", "peer": "bigz"}],
        observations={**healthy("groq"), "peer:bigz": "healthy"},
        configured_providers={"groq"})
    jobs = {j["id"]: j for j in report["jobs"]}
    assert jobs["here"]["status"] == "down"
    assert jobs["there"]["status"] == "at_risk"  # peer config unknown offline
    assert report["categories"]["chat"]["status"] == "down"


def test_disabled_provider_failure_has_no_blast(cfg):
    only(cfg, "groq")
    report = analyse_blast_radius(
        cfg, failures=["provider:gemini"], observations=healthy("groq"),
        configured_providers={"groq"})
    assert report["scenario"]["unknown_failures"] == []
    assert report["categories"]["chat"]["status"] == "ok"
    assert report["affected"]["providers"] == []


def test_inputs_not_mutated_and_malformed_inputs_fail_closed(cfg):
    only(cfg, "groq")
    jobs = [{"id": "j", "model": "auto", "category": "chat", "prompt": "SECRET"}]
    before_cfg, before_jobs = copy.deepcopy(cfg), copy.deepcopy(jobs)
    report = analyse_blast_radius(cfg, failures="provider:groq", jobs=jobs,
                                  observations=healthy("groq"),
                                  configured_providers={"groq"})
    assert cfg == before_cfg and jobs == before_jobs
    assert "SECRET" not in json.dumps(report)
    with pytest.raises(BlastRadiusError):
        analyse_blast_radius("not-a-config")
    with pytest.raises(BlastRadiusError):
        analyse_blast_radius(cfg, jobs="not-jobs")
    # Malformed entries inside otherwise usable inputs: at-risk, no crash.
    report = analyse_blast_radius(
        cfg, failures=[None, 42, "provider:groq\nrm -rf", ""],
        jobs=[None, {"id": 7}, {"id": "x" * 5000, "model": "auto"}],
        observations={"groq": "healthy", "bad": object()},
        configured_providers={"groq", 42})
    assert report["scenario"]["invalid_failures"] == 4
    assert report["summary"]["status"] == "at_risk"
    assert all(len(j["id"]) <= 128 for j in report["jobs"])


def test_format_report_is_plain_and_deterministic(cfg):
    only(cfg, "groq", "gemini")
    report = analyse_blast_radius(
        cfg, failures=["provider:groq"], observations=healthy("groq", "gemini"),
        configured_providers={"groq", "gemini"})
    text = format_blast_radius(report)
    assert text == format_blast_radius(report)
    assert "groq" in text and GEMINI in text and "degraded" in text


def test_public_job_can_use_restricted_lane_private_job_cannot(cfg):
    only(cfg, "zai")
    cfg["providers"]["zai"]["enabled"] = True
    report = analyse_blast_radius(
        cfg, jobs=[{"id": "pub", "model": "auto", "category": "drafting",
                    "public": True},
                   {"id": "priv", "model": "auto", "category": "drafting",
                    "private": True}],
        observations=healthy("zai"), configured_providers={"zai"})
    jobs = {j["id"]: j for j in report["jobs"]}
    assert jobs["pub"]["status"] == "ok"
    assert jobs["pub"]["surviving_fallbacks"] == ["zai/glm-4.7-flash",
                                                  "zai/glm-4.6v-flash"]
    assert jobs["priv"]["status"] == "down"  # zai never private-eligible


def test_model_observation_cannot_override_provider_down(cfg):
    only(cfg, "groq", "gemini")
    report = analyse_blast_radius(
        cfg, observations={"groq": "down", f"model:{GROQ_120}": "healthy",
                           "gemini": "healthy"},
        configured_providers={"groq", "gemini"})
    code = report["categories"]["code"]
    assert GROQ_120 in code["unavailable"]
    assert code["surviving_fallbacks"] == [GEMINI]


def test_ambiguous_bare_model_and_unbounded_iterables_are_bounded(cfg):
    import itertools
    only(cfg, "groq")
    cfg["extra_providers"] = {"lane2": "https://lane2.example/v1"}
    cfg["providers"]["lane2"] = {
        "enabled": True, "anonymous": True,
        "base_url": "https://lane2.example/v1",
        "models": [{"id": "openai/gpt-oss-20b", "free": True,
                    "rpm": 1, "daily": 1}]}
    report = analyse_blast_radius(
        cfg, failures=itertools.repeat(None),
        jobs=itertools.chain(
            [{"id": "amb", "model": "openai/gpt-oss-20b", "category": "chat"}],
            itertools.repeat({"id": "x", "model": "auto", "category": "chat"})),
        observations=healthy("groq", "lane2"), configured_providers={"groq"})
    assert report["jobs"][0]["status"] == "at_risk"
    assert "ambiguous_model" in report["jobs"][0]["reasons"]
    assert len(report["jobs"]) == 1000
    assert report["scenario"]["invalid_failures"] >= 256
