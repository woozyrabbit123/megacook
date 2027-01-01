import copy
import math

import pytest

from megacook.result_verification_flow import (
    build_verifier_request,
    decide_verification,
    plan_verification,
)

SCHEMA = {"type": "object", "properties": {"answer": {"type": "integer"}},
          "required": ["answer"], "additionalProperties": False}


def cfg():
    return {
        "security": {"private_markers": ["project-secret"]},
        "extra_providers": {"local": "http://127.0.0.1:11434/v1"},
        "providers": {
            "groq": {"enabled": True, "models": [
                {"id": "producer-1", "free": True},
                {"id": "verifier-1", "free": True}]},
            "gemini": {"enabled": True, "models": [
                {"id": "verifier-2", "free": True},
                {"id": "paid-lookalike", "free": False}]},
            "local": {"enabled": True, "local_models": True, "models": [
                {"id": "local-1", "free": True}]},
        },
    }


def body(content="hello", **kw):
    b = {"messages": [{"role": "user", "content": "do the thing"}]}
    b.update(kw)
    return b


def completion(content='{"answer": 42}', **msg):
    m = {"role": "assistant", "content": content}
    m.update(msg)
    return {"choices": [{"message": m, "finish_reason": "stop"}]}


def structured_body():
    return body(response_format={"type": "json_schema",
                                 "json_schema": {"name": "r", "schema": SCHEMA}})


GOOD_Q = {"quality": 0.9, "sufficient": True, "samples": 10, "catastrophic": 0}


# --- deterministic structured/schema path ---------------------------------

def test_low_risk_structured_ok_accepts_without_spending_verifier_quota():
    p = plan_verification(structured_body(), completion(), cfg(), risk="low")
    assert p["action"] == "accept" and p["verified"] is True
    assert p["verification_level"] == "structured"
    assert p["verifier"] is None


def test_schema_param_validates_parsed_content():
    p = plan_verification(body(), completion('{"answer": "x"}'), cfg(),
                          risk="low", schema=SCHEMA)
    assert p["action"] == "retry" and p["structured"]["ok"] is False


def test_structured_failure_retries_then_escalates_at_budget():
    bad = completion('{"answer": "x"}')
    assert plan_verification(structured_body(), bad, cfg(), risk="high",
                             attempt=1, max_attempts=2)["action"] == "retry"
    p = plan_verification(structured_body(), bad, cfg(), risk="high",
                          attempt=2, max_attempts=2)
    assert p["action"] == "escalate" and p["verifier"] is None  # no quota on known-bad


def test_nan_and_duplicate_keys_in_content_fail_closed():
    for content in ('{"answer": NaN}', '{"answer": 1, "answer": 2}'):
        p = plan_verification(body(), completion(content), cfg(),
                              risk="low", schema=SCHEMA)
        assert p["action"] in ("retry", "escalate") and not p["verified"]


def test_truncated_and_empty_results_never_accept():
    c = completion("partial")
    c["choices"][0]["finish_reason"] = "length"
    assert plan_verification(body(), c, cfg(), risk="low")["action"] == "retry"
    assert plan_verification(body(), completion("  "), cfg(),
                             risk="low")["action"] == "retry"


def test_error_details_do_not_echo_private_values():
    p = plan_verification(structured_body(), completion('{"answer": "s3cr3t-value"}'),
                          cfg(), headers={"x-megacook-private": "yes"}, risk="low")
    assert "s3cr3t-value" not in repr(p)


# --- unverifiable is never silently accepted -------------------------------

def test_unstructured_low_risk_without_evidence_escalates_by_default():
    p = plan_verification(body(), completion("some prose"), cfg(), risk="low",
                          quota_remaining=2)  # scarce: verifier not worth it
    assert p["action"] == "escalate" and p["verified"] is False
    assert "unverifiable" in " ".join(p["reasons"])


def test_unverified_acceptance_requires_explicit_opt_in_and_is_flagged():
    p = plan_verification(body(), completion("some prose"), cfg(), risk="low",
                          quota_remaining=2, allow_unverified=True)
    assert p["action"] == "accept" and p["verified"] is False
    assert p["unverified_explicit"] is True


def test_allow_unverified_never_overrides_high_risk():
    p = plan_verification(body(), completion("prose"), cfg(), risk="high",
                          candidates=[], allow_unverified=True)
    assert p["action"] == "escalate"


def test_abundant_quota_makes_low_risk_verifier_worth_it():
    p = plan_verification(body(), completion("prose"), cfg(), risk="low",
                          producer=("groq", "producer-1"), quota_remaining=100)
    assert p["action"] == "verify"
    assert p["verifier"]["quota"]["worth_it"] is True
    assert p["verifier"]["task"] == "second_opinion"


# --- verifier selection: proven-free, independent, routing -----------------

def test_high_risk_always_verifies_with_independent_proven_free_model():
    p = plan_verification(structured_body(), completion(), cfg(), risk="high",
                          producer=("groq", "producer-1"),
                          quality_summary=GOOD_Q, quota_remaining=5)
    assert p["action"] == "verify"
    v = p["verifier"]
    assert v["proven_free"] is True and v["model"] != "producer-1"
    assert v["provider"] != "groq"  # different provider preferred
    assert v["task"] == "review"


def test_self_declared_free_without_cfg_proof_is_not_proven():
    p = plan_verification(body(), completion("prose"), None, risk="high",
                          candidates=[{"provider": "groq", "model": "verifier-1",
                                       "free": True, "local": True}])
    assert p["action"] == "escalate" and p["verifier"] is None


def test_candidate_not_in_cfg_or_not_free_is_ineligible():
    p = plan_verification(body(), completion("prose"), cfg(), risk="high",
                          candidates=[
                              {"provider": "gemini", "model": "paid-lookalike"},
                              {"provider": "gemini", "model": "ghost"},
                              {"provider": "nous", "model": "x:free"}])
    assert p["action"] == "escalate"


def test_producer_cannot_verify_itself():
    p = plan_verification(body(), completion("prose"), cfg(), risk="high",
                          producer="groq/producer-1",
                          candidates=[{"provider": "groq", "model": "producer-1"}])
    assert p["action"] == "escalate"


def test_routing_allowed_classes_gate_verifier_task():
    c = cfg()
    for spec in c["providers"].values():
        spec["allowed_classes"] = ["chat"]  # no second_opinion/review
    p = plan_verification(body(), completion("prose"), c, risk="high")
    assert p["action"] == "escalate"


def test_disabled_provider_and_training_model_are_ineligible():
    c = cfg()
    c["providers"]["gemini"]["enabled"] = False
    c["providers"]["groq"]["models"][1]["training"] = True
    c["providers"]["local"]["enabled"] = False
    p = plan_verification(body(), completion("prose"), c, risk="high",
                          producer=("groq", "producer-1"))
    assert p["action"] == "escalate"


# --- privacy: local-only ----------------------------------------------------

def test_tagged_private_only_local_verifier():
    p = plan_verification(body(), completion("prose"), cfg(),
                          headers={"x-megacook-private": "yes"}, risk="high",
                          producer=("groq", "producer-1"))
    assert p["private"] is True and p["action"] == "verify"
    assert p["verifier"]["provider"] == "local" and p["verifier"]["local"] is True


def test_private_marker_content_is_local_only_and_escalates_without_local():
    c = cfg()
    c["providers"]["local"]["enabled"] = False
    b = body(messages=[{"role": "user", "content": "about project-secret plans"}])
    p = plan_verification(b, completion("prose"), c, risk="high")
    assert p["private"] is True and p["action"] == "escalate"
    assert p["verifier"] is None


def test_candidate_claiming_local_does_not_override_cfg():
    p = plan_verification(body(), completion("prose"), cfg(),
                          headers={"x-megacook-private": "yes"}, risk="high",
                          candidates=[{"provider": "gemini", "model": "verifier-2",
                                       "local": True}])
    assert p["action"] == "escalate"  # gemini is not local in cfg


# --- quality integration -----------------------------------------------------

def test_medium_risk_structured_plus_good_quality_accepts():
    p = plan_verification(structured_body(), completion(), cfg(), risk="medium",
                          quality_summary=GOOD_Q)
    assert p["action"] == "accept"
    assert p["verification_level"] == "structured+quality"


def test_medium_risk_unknown_quality_needs_verifier():
    p = plan_verification(structured_body(), completion(), cfg(), risk="medium",
                          producer=("groq", "producer-1"), quota_remaining=10)
    assert p["action"] == "verify" and p["quality"]["state"] == "unknown"


def test_low_quality_and_catastrophic_force_verification():
    for q in ({"quality": 0.2, "sufficient": True, "samples": 9, "catastrophic": 0},
              {"quality": 0.95, "sufficient": True, "samples": 9, "catastrophic": 1}):
        p = plan_verification(structured_body(), completion(), cfg(), risk="low",
                              producer=("groq", "producer-1"),
                              quality_summary=q, quota_remaining=10)
        assert p["action"] == "verify"


def test_quality_store_summary_is_used():
    class Store:
        def summary(self, model, category):
            assert model == "producer-1"
            return dict(GOOD_Q)
    p = plan_verification(structured_body(), completion(), cfg(), risk="medium",
                          producer=("groq", "producer-1"),
                          quality_store=Store(), category="extraction")
    assert p["action"] == "accept" and p["quality"]["state"] == "good"


def test_malformed_quality_is_unknown_not_good():
    for q in ({"quality": math.nan, "sufficient": True},
              {"quality": 2.0, "sufficient": True},
              {"quality": 0.9, "sufficient": "yes"},
              "great"):
        p = plan_verification(structured_body(), completion(), cfg(),
                              risk="medium", producer=("groq", "producer-1"),
                              quality_summary=q, quota_remaining=10)
        assert p["action"] == "verify" and p["quality"]["state"] == "unknown"


# --- quota cost vs risk -------------------------------------------------------

def test_medium_risk_does_not_spend_scarce_quota():
    p = plan_verification(structured_body(), completion(), cfg(), risk="medium",
                          producer=("groq", "producer-1"), quota_remaining=1)
    assert p["action"] == "escalate"  # unverifiable within quota policy
    assert "quota" in " ".join(p["reasons"])


def test_critical_risk_may_spend_last_quota_unit():
    p = plan_verification(body(), completion("prose"), cfg(), risk="critical",
                          producer=("groq", "producer-1"), quota_remaining=1)
    assert p["action"] == "verify"
    assert p["verifier"]["quota"]["cost_fraction"] == 1.0


def test_quota_cost_above_remaining_never_verifies():
    p = plan_verification(body(), completion("prose"), cfg(), risk="critical",
                          quota_remaining=1, quota_cost=2)
    assert p["action"] == "escalate"


def test_nan_quota_candidate_ineligible_not_crash():
    p = plan_verification(body(), completion("prose"), cfg(), risk="high",
                          candidates=[{"provider": "gemini", "model": "verifier-2",
                                       "quota_remaining": math.nan}])
    assert p["action"] == "escalate"


# --- verdict decision ----------------------------------------------------------

def _decide(verdict, **kw):
    kw.setdefault("risk", "high")
    kw.setdefault("producer", ("groq", "producer-1"))
    kw.setdefault("quota_remaining", 10)
    return decide_verification(body(), completion("prose"), cfg(),
                               verifier_verdict=verdict, **kw)


def test_confident_pass_accepts_fail_retries_then_escalates():
    assert _decide({"verdict": "pass", "confidence": 0.95})["action"] == "accept"
    assert _decide({"verdict": "fail", "confidence": 0.9},
                   attempt=1, max_attempts=2)["action"] == "retry"
    assert _decide({"verdict": "fail", "confidence": 0.9},
                   attempt=2, max_attempts=2)["action"] == "escalate"


def test_low_confidence_pass_and_uncertain_do_not_accept():
    assert _decide({"verdict": "pass", "confidence": 0.5})["action"] == "escalate"
    assert _decide({"verdict": "uncertain", "confidence": 0.5})["action"] == "escalate"
    assert _decide({"verdict": "uncertain", "confidence": 0.5}, risk="medium",
                   attempt=1, max_attempts=3)["action"] == "retry"


def test_malformed_verdicts_fail_closed():
    for v in (None, "pass", {"verdict": "pass"},
              {"verdict": "pass", "confidence": math.nan},
              {"verdict": "pass", "confidence": True},
              {"verdict": "maybe", "confidence": 0.99},
              {"verdict": "pass", "confidence": 1.5}):
        p = _decide(v)
        assert p["action"] == "escalate" and p["verified"] is False


def test_verdict_cannot_override_structured_failure():
    p = decide_verification(structured_body(), completion('{"answer": "x"}'),
                            cfg(), risk="high",
                            verifier_verdict={"verdict": "pass", "confidence": 1.0})
    assert p["action"] == "retry"


# --- malformed inputs ------------------------------------------------------------

@pytest.mark.parametrize("kw", [
    {"risk": math.nan}, {"risk": "extreme"}, {"risk": True},
    {"attempt": 0}, {"attempt": 2, "max_attempts": 1},
    {"attempt": True}, {"min_quality": math.inf},
    {"quota_cost": 0}, {"quota_cost": math.nan},
])
def test_malformed_parameters_escalate(kw):
    p = plan_verification(body(), completion("prose"), cfg(), **kw)
    assert p["action"] == "escalate" and p["verified"] is False


def test_malformed_body_completion_and_schema_escalate():
    assert plan_verification(None, completion(), cfg())["action"] == "escalate"
    assert plan_verification(body(), None, cfg())["action"] == "escalate"
    assert plan_verification(body(), completion(), cfg(),
                             schema="nope")["action"] == "escalate"
    assert plan_verification(body(), {"choices": []}, cfg())["action"] in (
        "retry", "escalate")


def test_numeric_risk_maps_to_band():
    p = plan_verification(structured_body(), completion(), cfg(), risk=0.1)
    assert p["risk"] == "low" and p["action"] == "accept"
    p = plan_verification(body(), completion("prose"), cfg(), risk=0.95,
                          producer=("groq", "producer-1"), quota_remaining=3)
    assert p["risk"] == "critical" and p["action"] == "verify"


# --- verifier request -------------------------------------------------------------

def test_verifier_request_is_structured_second_opinion_without_tools():
    b = body(tools=[{"type": "function", "function": {"name": "f"}}])
    req = build_verifier_request(b, completion("the answer"), task="review",
                                 private=True)
    assert req["metadata"]["task"] == "review"
    assert req["metadata"]["private"] is True
    assert "tools" not in req and req["temperature"] == 0
    assert req["response_format"]["type"] == "json_schema"
    assert "the answer" in req["messages"][-1]["content"]
    assert copy.deepcopy(b) == b  # original untouched


def test_plan_includes_verifier_request_only_when_verifying():
    p = plan_verification(body(), completion("prose"), cfg(), risk="high",
                          producer=("groq", "producer-1"), quota_remaining=5)
    assert p["verifier_request"]["metadata"]["task"] == "review"
    p2 = plan_verification(structured_body(), completion(), cfg(), risk="low")
    assert "verifier_request" not in p2


# --- hostile review regressions ----------------------------------------------

def test_declared_tools_without_tool_calls_is_not_structured_evidence():
    b = body(tools=[{"type": "function", "function": {
        "name": "f", "parameters": {"type": "object"}}}])
    p = plan_verification(b, completion("prose, no call"), cfg(), risk="low",
                          quota_remaining=2)
    assert p["structured"]["applicable"] is False
    assert p["action"] == "escalate"


def test_valid_tool_call_is_structured_evidence():
    b = body(tools=[{"type": "function", "function": {
        "name": "f", "parameters": {"type": "object",
                                    "properties": {"x": {"type": "integer"}},
                                    "required": ["x"]}}}])
    c = completion("", tool_calls=[{"function": {"name": "f",
                                                 "arguments": '{"x": 1}'}}])
    p = plan_verification(b, c, cfg(), risk="low")
    assert p["action"] == "accept" and p["structured"]["applicable"] is True


def test_nan_inside_schema_bounds_is_malformed_not_ignored():
    bad_schema = {"type": "object",
                  "properties": {"answer": {"type": "number",
                                            "minimum": math.nan}}}
    assert plan_verification(body(), completion(), cfg(), risk="low",
                             schema=bad_schema)["action"] == "escalate"
    b = body(response_format={"type": "json_schema", "json_schema": {
        "name": "r", "schema": bad_schema}})
    assert plan_verification(b, completion(), cfg(),
                             risk="low")["action"] == "escalate"


def test_fenced_json_satisfies_explicit_schema():
    p = plan_verification(body(), completion('```json\n{"answer": 1}\n```'),
                          cfg(), risk="low", schema=SCHEMA)
    assert p["action"] == "accept"


def test_private_unverified_opt_in_still_escalates():
    p = plan_verification(body(), completion("prose"), cfg(),
                          headers={"x-megacook-private": "yes"}, risk="low",
                          candidates=[], allow_unverified=True)
    assert p["action"] == "escalate" and p["unverified_explicit"] is False


def test_malformed_cfg_and_circular_calls_do_not_crash():
    import json as _json
    p = plan_verification(body(), completion("prose"), "not-a-cfg", risk="high")
    assert p["action"] == "escalate"
    call = {"function": {"name": "f", "arguments": "{}"}}
    call["self"] = call
    req = build_verifier_request(body(), completion("", tool_calls=[call]))
    assert "unrenderable" in req["messages"][0]["content"]
    p = plan_verification(body(), completion("prose"), cfg(), risk="high",
                          attempt=object())
    _json.dumps(p)  # plan stays JSON-serialisable even when malformed
