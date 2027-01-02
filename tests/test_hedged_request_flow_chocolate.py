"""Hedged-request planner: offline, proven-free only, fail closed."""
import io
import json
import math

import pytest

from megacook.hedged_request_flow import main, plan, plan_hedged_request

PUBLIC = {"task_class": "code", "privacy": "public"}


def cand(model, p50=1000, p95=4000, err=0.02, quota=50, **kw):
    base = {"model": model, "proven_free": True, "p50_ms": p50,
            "p95_ms": p95, "error_rate": err, "quota_remaining": quota}
    base.update(kw)
    return base


def test_hedge_after_delay_for_tail_risky_primary():
    out = plan_hedged_request(PUBLIC, [cand("a/m1"), cand("b/m2", 600, 900)])
    assert out["mode"] == "hedge_after_delay"
    assert out["primary"] == "a/m1" and out["hedge"] == "b/m2"
    assert out["hedge_delay_ms"] == 2500.0  # p50 + half the p50->p95 spread
    assert out["cancel_loser_rule"] == "first_success_wins_cancel_loser_immediately"
    assert out["expected_latency_saving_ms"] > 100
    assert 1.0 < out["quota_cost_requests"] < 2.0
    assert out["max_quota_cost_requests"] == 2


def test_race_two_when_primary_error_prone_and_quota_ample():
    out = plan_hedged_request(
        PUBLIC, [cand("a/m1", 1000, 1500, err=0.4), cand("b/m2", 900, 1200)])
    assert out["mode"] == "race_two"
    assert out["hedge_delay_ms"] == 0.0
    assert out["quota_cost_requests"] == 2.0


def test_single_when_primary_fast_and_reliable():
    out = plan_hedged_request(
        PUBLIC, [cand("a/m1", 500, 700), cand("b/m2", 600, 900)])
    assert out["mode"] == "single" and out["hedge"] is None
    assert out["quota_cost_requests"] == 1.0
    assert out["expected_latency_saving_ms"] == 0.0


def test_routing_order_primary_not_fastest():
    # Faster second model becomes the hedge leg, never steals primary.
    out = plan_hedged_request(PUBLIC, [cand("slow/first"), cand("fast/second", 100, 200)])
    assert out["primary"] == "slow/first"
    assert out["mode"] in ("hedge_after_delay", "race_two")


def test_paid_and_unproven_candidates_excluded():
    out = plan_hedged_request(PUBLIC, [
        cand("paid/m", 100, 200, proven_free=False),
        cand("unknown/m", 100, 200, proven_free=None),
        cand("free/m", 500, 700),
    ])
    assert out["primary"] == "free/m" and out["mode"] == "single"
    reasons = {e["model"]: e["reason"] for e in out["excluded"]}
    assert reasons == {"paid/m": "not_proven_free",
                       "unknown/m": "not_proven_free"}


def test_private_task_local_only_and_unknown_privacy_fails_closed():
    cands = [cand("remote/m", 100, 200),
             cand("local/m", 800, 3000, local=True),
             cand("local/m2", 500, 800, location="local")]
    for privacy in ("private", "local_only", "???", None):
        out = plan_hedged_request({"privacy": privacy}, cands)
        assert out["primary"] == "local/m", privacy
        assert out["hedge"] in (None, "local/m2")
        assert {"model": "remote/m",
                "reason": "private_task_remote_model"} in out["excluded"]


def test_no_eligible_candidate_is_none_mode():
    out = plan_hedged_request({"privacy": "private"}, [cand("remote/m")])
    assert out["mode"] == "none" and out["primary"] is None
    assert out["quota_cost_requests"] == 0.0
    assert plan_hedged_request(PUBLIC, [])["mode"] == "none"
    assert plan_hedged_request(PUBLIC, None)["mode"] == "none"
    assert plan_hedged_request(None, "junk")["mode"] == "none"


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"),
                                 float("-inf"), -5, "fast", True, 0])
def test_unknown_or_invalid_primary_latency_no_hedge(bad):
    out = plan_hedged_request(PUBLIC, [cand("a/m1", p50=bad),
                                       cand("b/m2", 100, 200)])
    assert out["mode"] == "single" and out["primary"] == "a/m1"
    assert out["expected_latency_ms"] is None


@pytest.mark.parametrize("field,bad", [
    ("p95_ms", None), ("p95_ms", float("nan")), ("error_rate", None),
    ("error_rate", 1.5), ("error_rate", -0.1), ("quota_remaining", None),
    ("quota_remaining", float("inf")), ("quota_remaining", -1),
    ("quota_remaining", 2.5), ("quota_remaining", True),
])
def test_unknown_hedge_stats_no_hedge(field, bad):
    hedge = cand("b/m2", 100, 200)
    hedge[field] = bad
    out = plan_hedged_request(PUBLIC, [cand("a/m1"), hedge])
    assert out["mode"] == "single", (field, bad)


def test_contradictory_quantiles_are_unknown():
    out = plan_hedged_request(PUBLIC, [cand("a/m1", 4000, 1000),
                                       cand("b/m2", 100, 200)])
    assert out["mode"] == "single"


def test_hedge_never_spends_last_quota_request():
    out = plan_hedged_request(PUBLIC, [cand("a/m1"), cand("b/m2", 100, 200, quota=1)])
    assert out["mode"] == "single"
    out = plan_hedged_request(PUBLIC, [cand("a/m1"), cand("b/m2", 100, 200, quota=0)])
    assert out["mode"] == "single"
    assert {"model": "b/m2", "reason": "quota_exhausted"} in out["excluded"]


def test_duplicate_models_and_junk_candidates():
    out = plan_hedged_request(PUBLIC, [
        cand("a/m1"), cand("a/m1", 100, 200), "junk", 42,
        {"model": "has space", "proven_free": True},
        {"proven_free": True},
        cand("b/m2", 600, 900),
    ])
    assert out["primary"] == "a/m1" and out["hedge"] == "b/m2"
    reasons = [e["reason"] for e in out["excluded"]]
    assert reasons.count("duplicate_model") == 1
    assert reasons.count("not_an_object") == 2
    assert reasons.count("invalid_model_id") == 2


def test_low_priority_preserves_quota_and_deadline_can_trigger_hedge():
    cands = [cand("a/m1"), cand("b/m2", 600, 900)]
    assert plan_hedged_request({**PUBLIC, "priority": "low"}, cands)["mode"] == "single"
    # Modest spread, but primary p95 busts the deadline and hedge meets it.
    cands = [cand("a/m1", 1000, 1600), cand("b/m2", 300, 500)]
    out = plan_hedged_request({**PUBLIC, "deadline_ms": 1500}, cands)
    assert out["mode"] in ("hedge_after_delay", "race_two")


def test_local_unlimited_quota_is_known_headroom():
    cands = [cand("local/m1", 1000, 4000, local=True, quota=None,
                  quota_unlimited=True),
             cand("local/m2", 500, 800, local=True, quota=None,
                  quota_unlimited=True)]
    out = plan_hedged_request({"privacy": "private"}, cands)
    assert out["mode"] == "hedge_after_delay"
    # Remote "unlimited" claims are not trusted.
    cands[1] = cand("remote/m2", 500, 800, quota=None, quota_unlimited=True)
    out = plan_hedged_request(PUBLIC, [cand("a/m1"), cands[1]])
    assert out["mode"] == "single"


def test_output_is_ids_and_counts_only():
    out = plan_hedged_request(
        {**PUBLIC, "prompt": "secret text"},
        [cand("a/m1", note="secret"), cand("b/m2", 600, 900)])
    assert "secret" not in json.dumps(out)
    assert set(out) == {"mode", "primary", "hedge", "hedge_delay_ms",
                        "cancel_loser_rule", "both_fail_rule",
                        "expected_latency_ms", "expected_latency_saving_ms",
                        "quota_cost_requests", "max_quota_cost_requests",
                        "eligible_count", "excluded", "reasons"}


def test_plan_payload_and_cli_json_round_trip(monkeypatch, capsys):
    payload = {"task": PUBLIC,
               "candidates": [cand("a/m1"), cand("b/m2", 600, 900)]}
    assert plan(payload)["mode"] == "hedge_after_delay"
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main([]) == 0
    assert json.loads(capsys.readouterr().out)["hedge"] == "b/m2"


@pytest.mark.parametrize("raw", ["not json", "[1,2]", '{"a":1,"a":2}',
                                 '{"task":{},"candidates":[],"x":NaN}',
                                 '{"task":{},"candidates":[],"x":Infinity}'])
def test_cli_rejects_malformed_input(monkeypatch, capsys, raw):
    monkeypatch.setattr("sys.stdin", io.StringIO(raw))
    assert main([]) == 2
    assert "error" in json.loads(capsys.readouterr().err)


def test_cli_help_and_bad_args(capsys):
    assert main(["--help"]) == 0
    assert main(["--nope"]) == 2


def test_candidate_cap_and_finite_outputs():
    many = [cand(f"m/{i}", 1000, 4000) for i in range(300)]
    out = plan_hedged_request(PUBLIC, many)
    assert out["eligible_count"] <= 256
    assert math.isfinite(out["expected_latency_saving_ms"])
