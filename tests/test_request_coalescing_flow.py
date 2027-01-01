"""Offline in-flight request coalescing planner (no dispatch, no network)."""
import copy
import math

import pytest

from megacook.request_coalescing_flow import (
    coalescing_fingerprint,
    plan_request_coalescing,
)


def req(rid, *, tenant="tenant-a", trust="public", destination="remote",
        model="groq/llama", content="hello", arrived=100.0, **kw):
    body = kw.pop("body", None)
    if body is None:
        body = {"model": model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.2}
    out = {"id": rid, "tenant": tenant, "trust": trust,
           "destination": destination, "arrived_at": arrived, "body": body}
    out.update(kw)
    return out


def decisions(plan):
    return {d["request_id"]: d for d in plan["decisions"]}


def test_identical_public_requests_elect_earliest_leader_and_save_quota():
    plan = plan_request_coalescing([
        req("b", tenant="tenant-b", arrived=101.0, quota_cost=2.0,
            estimated_latency_seconds=10.0),
        req("a", arrived=100.0, estimated_latency_seconds=4.0),
        req("c", tenant="tenant-c", arrived=102.0, quota_cost=3.0,
            estimated_latency_seconds=6.0),
    ], now=102.0, wait_timeout_seconds=30.0)
    d = decisions(plan)
    assert d["a"]["action"] == "leader"
    assert d["b"]["action"] == d["c"]["action"] == "wait"
    assert d["b"]["leader_id"] == d["c"]["leader_id"] == "a"
    assert d["b"]["fallback_at"] == 132.0
    (group,) = plan["groups"]
    assert group["leader_id"] == "a"
    assert group["waiter_ids"] == ["b", "c"]
    assert group["saved_dispatches"] == 2
    assert group["saved_quota_units"] == 5.0
    # Leader expected to finish at 104; waiters avoid 10s/6s own runs for a 2s wait.
    assert group["gross_avoided_latency_seconds"] == 16.0
    assert group["net_saved_latency_seconds"] == 12.0
    assert plan["summary"] == {
        "requests": 3, "groups": 1, "dispatches": 1, "waiters": 2,
        "saved_dispatches": 2, "saved_quota_units": 5.0,
        "net_saved_latency_seconds": 12.0,
    }
    # Raw prompt text never leaks into the plan.
    assert "hello" not in repr(plan)


def test_hash_scopes_model_params_trust_destination_and_gate():
    base = req("a")
    same = req("b", tenant="other")
    assert coalescing_fingerprint(base) == coalescing_fingerprint(same)
    variants = [
        req("x", model="groq/other"),
        req("x", content="different"),
        req("x", destination="local"),
        req("x", gate={"task": "code"}),
        req("x", body={"model": "groq/llama",
                       "messages": [{"role": "user", "content": "hello"}],
                       "temperature": 0.3}),
        req("x", body={"model": "groq/llama",
                       "messages": [{"role": "user", "content": "hello"}],
                       "temperature": 0.2, "seed": 7}),
    ]
    for variant in variants:
        assert coalescing_fingerprint(variant) != coalescing_fingerprint(base)
    # Dict key order in messages/params does not change identity.
    reordered = req("y", body={"temperature": 0.2,
                               "messages": [{"content": "hello", "role": "user"}],
                               "model": "groq/llama"})
    assert coalescing_fingerprint(reordered) == coalescing_fingerprint(base)


def test_private_only_same_tenant_and_local_never_remote_or_cross_tenant():
    plan = plan_request_coalescing([
        req("p1", trust="private", destination="local", arrived=100.0),
        req("p2", trust="private", destination="local", arrived=101.0),
        req("p3", tenant="tenant-b", trust="private", destination="local",
            arrived=101.0),
        req("p4", trust="private", destination="remote", arrived=101.0),
        req("p5", trust="private", destination="remote", arrived=102.0),
        req("pub", trust="public", destination="local", arrived=101.0),
    ], now=102.0)
    d = decisions(plan)
    assert d["p1"]["action"] == "leader" and d["p2"]["action"] == "wait"
    assert d["p3"]["action"] == "solo_dispatch"  # own tenant group of one
    assert d["p4"]["reason"] == d["p5"]["reason"] == "private_remote"
    assert d["p4"]["action"] == d["p5"]["action"] == "solo_dispatch"
    assert d["pub"]["action"] == "solo_dispatch"
    assert coalescing_fingerprint(req("z", trust="private", destination="remote")) is None
    assert coalescing_fingerprint(
        req("z", trust="private", destination="local")) != coalescing_fingerprint(
        req("z", tenant="tenant-b", trust="private", destination="local"))


def test_tagged_private_overrides_public_label():
    tagged = req("t", destination="local",
                 headers={"X-Megacook-Trust": "private"})
    plain = req("u", destination="local")
    assert coalescing_fingerprint(tagged) != coalescing_fingerprint(plain)
    plan = plan_request_coalescing([plain, tagged], now=101.0)
    assert all(d["action"] == "solo_dispatch" for d in plan["decisions"])


@pytest.mark.parametrize("mutate,reason", [
    (lambda r: r["body"].update(stream=True), "streaming"),
    (lambda r: r["body"].update(stream_options={"include_usage": True}), "streaming"),
    (lambda r: r["body"].update(mystery_param=1), "unknown_params"),
    (lambda r: r["body"].update(metadata={"surprise": 1}), "unknown_params"),
    (lambda r: r["body"].update(tools=[{"type": "function"}]), "tools"),
    (lambda r: r["body"].update(n=2), "multiple_choices"),
    (lambda r: r["body"].update(model="auto"), "unpinned_model"),
    (lambda r: r["body"].pop("model"), "unpinned_model"),
    (lambda r: r["body"].update(messages=[]), "invalid_messages"),
    (lambda r: r["body"].update(temperature=math.nan), "invalid_params"),
    (lambda r: r.update(trust="secret-ish"), "unknown_trust"),
    (lambda r: r.update(destination="moon"), "unknown_destination"),
    (lambda r: r.update(tenant=""), "missing_tenant"),
    (lambda r: r.update(tenant="anonymous"), "missing_tenant"),
    (lambda r: r["body"].update(cache=False), "cache_opt_out"),
    (lambda r: r.update(headers={"Cache-Control": "no-store"}), "cache_opt_out"),
    (lambda r: r.update(quota_cost=-1), "invalid_estimate"),
    (lambda r: r.update(estimated_latency_seconds=math.inf), "invalid_estimate"),
])
def test_ineligible_requests_dispatch_solo_fail_closed(mutate, reason):
    bad = req("bad")
    mutate(bad)
    good = req("good", arrived=101.0)
    plan = plan_request_coalescing([bad, good], now=101.0)
    d = decisions(plan)
    assert d["bad"]["action"] == "solo_dispatch"
    assert d["bad"]["reason"] == reason
    assert d["bad"]["group_key"] is None
    assert d["good"]["action"] == "solo_dispatch"
    assert plan["groups"] == []
    assert coalescing_fingerprint(bad) is None


def test_waiter_times_out_to_own_fallback_subgroup():
    # Leader will not finish inside the wait budget; the two waiters instead
    # coalesce behind the earliest fallback rather than both dispatching.
    plan = plan_request_coalescing([
        req("leader", arrived=90.0, estimated_latency_seconds=100.0),
        req("w1", arrived=100.0, estimated_latency_seconds=5.0, quota_cost=2.0),
        req("w2", arrived=101.0, estimated_latency_seconds=5.0, quota_cost=4.0),
    ], now=102.0, wait_timeout_seconds=10.0)
    d = decisions(plan)
    assert d["leader"]["action"] == "leader"
    assert d["w1"]["action"] == "fallback_leader"
    assert d["w1"]["reason"] == "leader_timeout"
    assert d["w2"]["action"] == "wait" and d["w2"]["leader_id"] == "w1"
    assert plan["summary"]["dispatches"] == 2
    assert plan["summary"]["saved_dispatches"] == 1
    assert plan["summary"]["saved_quota_units"] == 4.0


def test_deadline_before_leader_finish_forces_fallback():
    plan = plan_request_coalescing([
        req("leader", arrived=100.0, estimated_latency_seconds=20.0),
        req("urgent", arrived=101.0, deadline=105.0),
        req("patient", arrived=101.0, deadline=200.0),
    ], now=102.0, wait_timeout_seconds=60.0)
    d = decisions(plan)
    assert d["urgent"]["action"] == "fallback_leader"
    assert d["urgent"]["reason"] == "deadline_before_leader"
    assert d["patient"]["action"] == "wait"
    assert d["patient"]["fallback_at"] == 162.0  # now + wait timeout, before deadline


def test_overdue_leader_and_expired_deadline():
    plan = plan_request_coalescing([
        req("stale", arrived=80.0, estimated_latency_seconds=5.0),
        req("w", arrived=100.0, estimated_latency_seconds=5.0),
        req("late", content="other", arrived=100.0, deadline=99.0),
    ], now=102.0)
    d = decisions(plan)
    assert d["w"]["action"] == "fallback_leader"
    assert d["w"]["reason"] == "leader_overdue"
    assert d["late"]["action"] == "solo_dispatch"
    assert d["late"]["reason"] == "deadline_passed"


def test_max_waiters_overflow_coalesces_behind_fallback():
    reqs = [req(f"r{i}", arrived=100.0 + i) for i in range(5)]
    plan = plan_request_coalescing(reqs, now=105.0, max_waiters_per_group=2)
    d = decisions(plan)
    assert d["r0"]["action"] == "leader"
    assert d["r1"]["action"] == d["r2"]["action"] == "wait"
    assert d["r3"]["action"] == "fallback_leader"
    assert d["r3"]["reason"] == "group_full"
    assert d["r4"]["action"] == "wait" and d["r4"]["leader_id"] == "r3"
    assert plan["summary"]["dispatches"] == 2


def test_unknown_latency_reports_none_not_invented_savings():
    plan = plan_request_coalescing([req("a"), req("b", arrived=101.0)], now=101.0)
    (group,) = plan["groups"]
    assert group["gross_avoided_latency_seconds"] is None
    assert group["net_saved_latency_seconds"] is None
    assert group["saved_quota_units"] == 1.0  # default one unit per dispatch
    assert plan["summary"]["net_saved_latency_seconds"] is None


def test_top_level_model_messages_params_shape():
    a = {"id": "a", "tenant": "t", "trust": "public", "destination": "remote",
         "arrived_at": 1.0, "model": "m1",
         "messages": [{"role": "user", "content": "hi"}],
         "params": {"temperature": 0}}
    b = dict(a, id="b", arrived_at=2.0)
    plan = plan_request_coalescing([a, b], now=2.0)
    assert decisions(plan)["b"]["action"] == "wait"
    unknown = dict(a, id="c", params={"temperature": 0, "warp": 9})
    assert coalescing_fingerprint(unknown) is None


def test_malformed_inputs_raise_and_future_arrivals_solo():
    with pytest.raises(ValueError):
        plan_request_coalescing("nope", now=1.0)
    with pytest.raises(ValueError):
        plan_request_coalescing([{"tenant": "t"}], now=1.0)
    with pytest.raises(ValueError):
        plan_request_coalescing([req("a"), req("a")], now=101.0)
    with pytest.raises(ValueError):
        plan_request_coalescing([], now=math.nan)
    with pytest.raises(ValueError):
        plan_request_coalescing([], now=1.0, wait_timeout_seconds=0)
    with pytest.raises(ValueError):
        plan_request_coalescing([], now=1.0, max_waiters_per_group=0)
    plan = plan_request_coalescing([req("future", arrived=200.0)], now=102.0)
    assert plan["decisions"][0]["reason"] == "future_arrival"
    assert plan_request_coalescing([], now=1.0)["summary"]["requests"] == 0


def test_input_not_mutated_and_plan_is_deterministic():
    reqs = [req("b", arrived=101.0), req("a"), req("solo", content="x")]
    snapshot = copy.deepcopy(reqs)
    first = plan_request_coalescing(reqs, now=102.0)
    second = plan_request_coalescing(list(reversed(reqs)), now=102.0)
    assert reqs == snapshot
    assert first["groups"] == second["groups"]
    assert decisions(first) == decisions(second)


def test_private_content_overrides_public_label_and_remote():
    sneaky = req("s", content="mail me at person@example.com")
    plan = plan_request_coalescing([sneaky], now=101.0)
    assert plan["decisions"][0]["reason"] == "private_remote"
    local_a = req("a", destination="local",
                  content="mail me at person@example.com")
    local_b = req("b", tenant="tenant-b", destination="local", arrived=101.0,
                  content="mail me at person@example.com")
    plan = plan_request_coalescing([local_a, local_b], now=101.0)
    assert all(d["action"] == "solo_dispatch" for d in plan["decisions"])


@pytest.mark.parametrize("bad,reason", [
    (req("x", model="local"), "unpinned_model"),
    (req("x", headers={"Authorization": "Bearer secret"}), "unknown_params"),
    (req("x", headers={"X-Megacook-Agent": "someone-else"}), "tenant_mismatch"),
    (req("x", provider="other"), "invalid_params"),
    (req("x", arrived="soon"), "invalid_arrival"),
])
def test_more_fail_closed_shapes(bad, reason):
    plan = plan_request_coalescing([bad], now=101.0)
    assert plan["decisions"][0]["action"] == "solo_dispatch"
    assert plan["decisions"][0]["reason"] == reason
    assert "secret" not in repr(plan)


def test_deadline_passed_leader_does_not_block_waiters():
    plan = plan_request_coalescing([
        req("dead", arrived=90.0, deadline=95.0),
        req("next", arrived=100.0),
        req("waiter", arrived=101.0),
    ], now=102.0)
    d = decisions(plan)
    assert d["dead"]["reason"] == "deadline_passed"
    assert d["next"]["action"] == "leader"
    assert d["waiter"]["action"] == "wait" and d["waiter"]["leader_id"] == "next"


def test_fallback_chain_when_fallback_leader_too_slow_for_next():
    plan = plan_request_coalescing([
        req("leader", arrived=90.0, estimated_latency_seconds=100.0),
        req("f1", arrived=100.0, estimated_latency_seconds=50.0),
        req("f2", arrived=101.0, deadline=110.0),
    ], now=102.0, wait_timeout_seconds=10.0)
    d = decisions(plan)
    assert d["f1"]["action"] == "fallback_leader"
    assert d["f2"]["action"] == "fallback_leader"
    assert plan["summary"]["dispatches"] == 3
