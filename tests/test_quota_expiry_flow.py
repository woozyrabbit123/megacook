"""Use-it-or-lose-it free-quota expiry planner (quota_expiry_flow).

Pure/offline: no network, no store writes, no prompt content.  The planner
only ever *proposes* pulling deferrable jobs forward into headroom that is
about to reset; the store's atomic consume() remains the admission proof.
"""
import math

import pytest

from megacook.quota_expiry_flow import (
    DeferrableJob,
    ProviderQuota,
    expiring_headroom,
    plan_pull_forward,
    providers_from_quota_snapshot,
    providers_from_rate_limit_headers,
)

NOW = 1_000_000.0


def prov(name="groq", remaining=10, reset_in=3600, **kw):
    kw.setdefault("free", True)
    return ProviderQuota(provider=name, daily_remaining=remaining,
                         reset_at=NOW + reset_in, **kw)


def job(jid="j1", cost=1, duration=60, **kw):
    return DeferrableJob(job_id=jid, cost_units=cost,
                         duration_seconds=duration, **kw)


def reasons(plan):
    return {d.job_id: d.reason for d in plan.deferred}


# --------------------------------------------------------------- headroom

def test_headroom_reports_expiring_units_and_seconds_to_reset():
    (h,) = expiring_headroom([prov(remaining=42)], now=NOW)
    assert h.provider == "groq"
    assert h.eligible is True
    assert h.remaining_units == 42
    assert h.usable_units == 42
    assert h.seconds_to_reset == 3600
    assert h.reason == "ok"


def test_unknown_reset_time_fails_closed():
    p = ProviderQuota(provider="groq", free=True, daily_remaining=99,
                      reset_at=None)
    (h,) = expiring_headroom([p], now=NOW)
    assert h.eligible is False
    assert h.usable_units == 0
    assert h.reason == "unknown_reset_time"
    plan = plan_pull_forward([p], [job()], now=NOW)
    assert plan.assignments == ()
    assert reasons(plan) == {"j1": "no_eligible_provider"}


@pytest.mark.parametrize("reset_at", [NOW, NOW - 1, float("nan"),
                                      float("inf"), "soon", True])
def test_past_or_malformed_reset_fails_closed(reset_at):
    p = ProviderQuota(provider="groq", free=True, daily_remaining=5,
                      reset_at=reset_at)
    (h,) = expiring_headroom([p], now=NOW)
    assert h.eligible is False and h.usable_units == 0


@pytest.mark.parametrize("free", [False, None, "yes", 1])
def test_paid_or_unknown_free_status_excluded(free):
    (h,) = expiring_headroom([prov(free=free)], now=NOW)
    assert h.eligible is False
    assert h.reason == "paid_or_unknown_free_status"
    assert h.usable_units == 0


def test_hard_paid_provider_excluded_even_if_claimed_free():
    # config.PAID_PROVIDERS: a ":free" name billed a paid balance before.
    (h,) = expiring_headroom([prov(name="nous")], now=NOW)
    assert h.eligible is False and h.usable_units == 0


def test_subscription_provider_is_not_zero_cost():
    (h,) = expiring_headroom([prov(name="opencode-go")], now=NOW)
    assert h.eligible is False and h.reason == "not_zero_cost"


def test_reset_beyond_horizon_is_not_pulled_forward():
    (h,) = expiring_headroom([prov(reset_in=10 * 3600)], now=NOW,
                             horizon_seconds=3600)
    assert h.eligible is False and h.reason == "reset_beyond_horizon"
    assert h.remaining_units == 10 and h.usable_units == 0
    plan = plan_pull_forward([prov(reset_in=10 * 3600)], [job()], now=NOW,
                             horizon_seconds=3600)
    assert plan.assignments == ()


def test_reserve_for_priority_arrivals_is_held_back():
    # Store-style reserves plus an explicit floor: the larger wins, and
    # pull-forward may only spend what is left above it.
    p = prov(remaining=10, reserve_interactive=3, reserve_normal=2)
    (h,) = expiring_headroom([p], now=NOW, priority_reserve_units=4)
    assert h.reserve_units == 5  # store reserve 3+2 beats explicit 4
    assert h.usable_units == 5
    jobs = [job(f"j{i}") for i in range(8)]
    plan = plan_pull_forward([p], jobs, now=NOW, priority_reserve_units=4)
    assert len(plan.assignments) == 5
    assert plan.total_cost_units == 5  # never eats the reserve


def test_reserve_fraction_and_expected_arrivals():
    p = prov(remaining=100, daily_limit=200, reset_in=3600)
    (h,) = expiring_headroom([p], now=NOW, priority_reserve_fraction=0.1)
    assert h.reserve_units == 20  # 10% of the daily limit
    # Expected priority arrivals shrink as expiry nears (use-it-or-lose-it):
    (near,) = expiring_headroom(
        [prov(remaining=100, reset_in=600)], now=NOW,
        expected_priority_units_per_hour=60)
    assert near.reserve_units == 10  # 60/h for the last 10 minutes
    (far,) = expiring_headroom(
        [prov(remaining=100, reset_in=3600)], now=NOW,
        expected_priority_units_per_hour=60)
    assert far.reserve_units == 60


def test_reserve_can_cover_everything():
    (h,) = expiring_headroom([prov(remaining=3)], now=NOW,
                             priority_reserve_units=99)
    assert h.reserve_units == 3 and h.usable_units == 0


@pytest.mark.parametrize("remaining", [-1, float("nan"), float("inf"),
                                       "10", True, None])
def test_malformed_remaining_fails_closed(remaining):
    p = ProviderQuota(provider="groq", free=True,
                      daily_remaining=remaining, reset_at=NOW + 60)
    (h,) = expiring_headroom([p], now=NOW)
    assert h.eligible is False and h.usable_units == 0


def test_duplicate_provider_second_entry_excluded():
    hs = expiring_headroom([prov(), prov()], now=NOW)
    assert hs[0].eligible is True
    assert hs[1].eligible is False and hs[1].reason == "duplicate_provider"


# -------------------------------------------------------------- scheduling

def test_pulls_forward_jobs_that_fit_before_expiry():
    plan = plan_pull_forward([prov(remaining=10, reset_in=600)],
                             [job("a", duration=300), job("b", duration=300),
                              job("c", duration=300)], now=NOW)
    # Sequential lane: a and b finish by reset, c would finish after it.
    assert [a.job_id for a in plan.assignments] == ["a", "b"]
    assert plan.assignments[0].start_at == NOW
    assert plan.assignments[1].finish_at == NOW + 600
    assert reasons(plan)["c"] == "does_not_fit_before_expiry"


def test_safety_margin_keeps_jobs_clear_of_reset():
    plan = plan_pull_forward([prov(reset_in=600)], [job(duration=590)],
                             now=NOW, safety_margin_seconds=30)
    assert plan.assignments == ()
    assert reasons(plan)["j1"] == "does_not_fit_before_expiry"


def test_never_exceeds_quota_across_providers():
    providers = [prov("groq", remaining=3), prov("gemini", remaining=2)]
    jobs = [job(f"j{i}", cost=2, duration=10) for i in range(5)]
    plan = plan_pull_forward(providers, jobs, now=NOW)
    per = {}
    for a in plan.assignments:
        per[a.provider] = per.get(a.provider, 0) + a.cost_units
    assert per.get("groq", 0) <= 3 and per.get("gemini", 0) <= 2
    assert len(plan.assignments) == 2  # one 2-unit job per provider


def test_soonest_expiring_provider_is_spent_first():
    providers = [prov("gemini", remaining=10, reset_in=7200),
                 prov("groq", remaining=10, reset_in=600)]
    plan = plan_pull_forward(providers, [job()], now=NOW,
                             horizon_seconds=4 * 3600)
    assert plan.assignments[0].provider == "groq"


def test_fractional_costs_do_not_over_admit():
    # 0.1-style float dust must not let three 0.1 jobs into 0.3 minus eps.
    plan = plan_pull_forward(
        [prov(remaining=0.3)],
        [job(f"j{i}", cost=0.1, duration=1) for i in range(4)], now=NOW)
    assert len(plan.assignments) == 3
    assert plan.total_cost_units == pytest.approx(0.3)


def test_minute_remaining_caps_starts_without_rpm_knowledge():
    p = prov(remaining=100, minute_remaining=2)
    jobs = [job(f"j{i}", duration=1) for i in range(4)]
    plan = plan_pull_forward([p], jobs, now=NOW)
    assert len(plan.assignments) == 2


def test_rpm_refill_allows_later_starts_before_expiry():
    p = prov(remaining=100, reset_in=3600, minute_remaining=1,
             requests_per_minute=60)
    jobs = [job(f"j{i}", duration=1) for i in range(3)]
    plan = plan_pull_forward([p], jobs, now=NOW)
    assert len(plan.assignments) == 3
    starts = [a.start_at for a in plan.assignments]
    assert starts[0] == NOW
    assert starts[1] >= NOW + 1  # token bucket refills at 1/s


def test_concurrency_lanes():
    p = prov(remaining=10, reset_in=600, max_concurrent=2)
    jobs = [job(f"j{i}", duration=600) for i in range(3)]
    plan = plan_pull_forward([p], jobs, now=NOW)
    assert len(plan.assignments) == 2


def test_cooldown_delays_start_and_can_block():
    p = prov(reset_in=600, available_at=NOW + 300)
    plan = plan_pull_forward([p], [job(duration=300)], now=NOW)
    assert plan.assignments[0].start_at == NOW + 300
    p2 = prov(reset_in=600, available_at=NOW + 600)
    plan2 = plan_pull_forward([p2], [job(duration=1)], now=NOW)
    assert plan2.assignments == ()


def test_not_before_and_deadline_respected():
    plan = plan_pull_forward(
        [prov(reset_in=3600)],
        [job("early", duration=60, not_before=NOW + 1800),
         job("late", duration=60, deadline=NOW + 30),
         job("gone", duration=60, deadline=NOW - 1)], now=NOW)
    assert [a.job_id for a in plan.assignments] == ["early"]
    assert plan.assignments[0].start_at == NOW + 1800
    assert reasons(plan)["late"] == "misses_deadline"
    assert reasons(plan)["gone"] == "deadline_passed"


def test_earliest_deadline_first():
    jobs = [job("later", duration=600, deadline=NOW + 3600),
            job("sooner", duration=600, deadline=NOW + 600)]
    plan = plan_pull_forward([prov(reset_in=600)], jobs, now=NOW)
    assert [a.job_id for a in plan.assignments] == ["sooner"]


def test_provider_allowlist_on_job():
    providers = [prov("groq"), prov("gemini")]
    plan = plan_pull_forward(providers, [job(providers=("gemini",))],
                             now=NOW)
    assert plan.assignments[0].provider == "gemini"
    plan2 = plan_pull_forward(providers, [job(providers=("cohere",))],
                              now=NOW)
    assert plan2.assignments == ()
    assert reasons(plan2)["j1"] == "no_eligible_provider"


# ------------------------------------------------------------ job gating

@pytest.mark.parametrize("kw,reason", [
    ({"deferrable": False}, "not_deferrable"),
    ({"deferrable": None}, "not_deferrable"),
    ({"priority": "interactive"}, "priority_not_deferrable"),
    ({"priority": "urgent"}, "invalid_job"),
    ({"cost": 0}, "invalid_job"),
    ({"cost": -1}, "invalid_job"),
    ({"cost": float("nan")}, "invalid_job"),
    ({"duration": 0}, "invalid_job"),
    ({"duration": float("inf")}, "invalid_job"),
])
def test_ineligible_jobs_deferred_with_reason(kw, reason):
    cost = kw.pop("cost", 1)
    duration = kw.pop("duration", 60)
    plan = plan_pull_forward([prov()], [job(cost=cost, duration=duration,
                                            **kw)], now=NOW)
    assert plan.assignments == ()
    assert reasons(plan)["j1"] == reason


def test_private_job_only_goes_to_local_provider():
    remote = prov("groq", locality="remote")
    unknown = prov("gemini")  # locality unknown by default
    local = prov("local-llama", locality="local")
    plan = plan_pull_forward([remote, unknown], [job(private=True)],
                             now=NOW)
    assert plan.assignments == ()
    assert reasons(plan)["j1"] == "private_requires_local"
    plan2 = plan_pull_forward([remote, local], [job(private=True)],
                              now=NOW)
    assert plan2.assignments[0].provider == "local-llama"
    # Non-private jobs may use remote free providers.
    plan3 = plan_pull_forward([remote], [job(private=False)], now=NOW)
    assert len(plan3.assignments) == 1


def test_duplicate_job_ids_second_deferred():
    plan = plan_pull_forward([prov()], [job("dup"), job("dup")], now=NOW)
    assert len(plan.assignments) == 1
    assert reasons(plan) == {"dup": "duplicate_job"}


def test_bad_job_id_deferred_not_crashing():
    plan = plan_pull_forward(
        [prov()], [job("bad id\nwith controls"), job("ok")], now=NOW)
    assert [a.job_id for a in plan.assignments] == ["ok"]
    assert len(plan.deferred) == 1
    assert plan.deferred[0].reason == "invalid_job"


def test_plan_is_deterministic_and_json_safe():
    providers = [prov("gemini", remaining=5), prov("groq", remaining=5)]
    jobs = [job(f"j{i}", duration=30) for i in range(6)]
    a = plan_pull_forward(providers, jobs, now=NOW)
    b = plan_pull_forward(list(reversed(providers)),
                          list(reversed(jobs)), now=NOW)
    assert a.to_dict() == b.to_dict()
    import json
    json.dumps(a.to_dict())
    assert a.to_dict()["total_cost_units"] == 6
    assert {h["provider"] for h in a.to_dict()["headroom"]} == {
        "groq", "gemini"}


@pytest.mark.parametrize("kw", [
    {"now": float("nan")}, {"now": "now"}, {"now": True},
    {"horizon_seconds": 0}, {"horizon_seconds": -5},
    {"priority_reserve_fraction": 1.5},
    {"priority_reserve_fraction": float("nan")},
    {"priority_reserve_units": -1},
    {"safety_margin_seconds": -1},
    {"expected_priority_units_per_hour": -1},
])
def test_invalid_top_level_params_raise(kw):
    kw.setdefault("now", NOW)
    with pytest.raises(ValueError):
        plan_pull_forward([prov()], [job()], **kw)


def test_string_inputs_are_not_iterated_as_collections():
    with pytest.raises(ValueError):
        plan_pull_forward("groq", [job()], now=NOW)
    with pytest.raises(ValueError):
        plan_pull_forward([prov()], "j1", now=NOW)


def test_dict_inputs_accepted():
    plan = plan_pull_forward(
        [{"provider": "groq", "free": True, "daily_remaining": 5,
          "reset_at": NOW + 600}],
        [{"job_id": "j1", "cost_units": 1, "duration_seconds": 60}],
        now=NOW)
    assert len(plan.assignments) == 1
    # Unknown keys (e.g. prompt content) are refused, never carried.
    plan2 = plan_pull_forward(
        [prov()], [{"job_id": "j1", "cost_units": 1,
                    "duration_seconds": 60, "prompt": "secret"}], now=NOW)
    assert plan2.assignments == ()
    assert reasons(plan2)["j1"] == "invalid_job"


# ---------------------------------------------------------------- adapters

def test_adapter_from_store_quota_snapshot():
    snapshot = {
        "groq": {"buckets": {
            "provider:groq": {"daily_remaining": 50, "remaining_background": 40,
                              "next_daily_reset": NOW + 3600,
                              "minute_remaining": 10, "rpm": 30,
                              "reserve_interactive": 5,
                              "reserve_normal": 5},
            "model:groq/m": {"daily_remaining": 12,
                             "remaining_background": 12,
                             "next_daily_reset": NOW + 3600,
                             "minute_remaining": 10, "rpm": 30,
                             "reserve_interactive": 0, "reserve_normal": 0},
        }, "cooldowns": {}},
        "mystery": {"buckets": {
            "provider:mystery": {"daily_remaining": 99,
                                 "remaining_background": 99,
                                 "next_daily_reset": NOW + 3600,
                                 "minute_remaining": 9, "rpm": 9,
                                 "reserve_interactive": 0,
                                 "reserve_normal": 0},
        }, "cooldowns": {}},
    }
    providers = providers_from_quota_snapshot(
        snapshot, free_providers={"groq"})
    plan = plan_pull_forward(providers, [job(cost=13)], now=NOW)
    # Binding bucket is the model bucket: 12 background units, and the
    # unproven "mystery" provider is excluded as unknown-free-status.
    assert plan.assignments == ()
    plan2 = plan_pull_forward(providers, [job(cost=12)], now=NOW)
    assert plan2.assignments[0].provider == "groq"
    head = {h.provider: h for h in plan2.headroom}
    assert head["mystery"].eligible is False


def test_adapter_snapshot_cooldown_blocks_until_it_lifts():
    snapshot = {"groq": {"buckets": {
        "provider:groq": {"daily_remaining": 50, "remaining_background": 50,
                          "next_daily_reset": NOW + 3600,
                          "minute_remaining": 10, "rpm": 30,
                          "reserve_interactive": 0, "reserve_normal": 0}},
        "cooldowns": {"groq": {"until": NOW + 7200, "failures": 2}}}}
    providers = providers_from_quota_snapshot(snapshot,
                                              free_providers={"groq"})
    plan = plan_pull_forward(providers, [job()], now=NOW)
    assert plan.assignments == ()


def test_adapter_from_rate_limit_headers_unknown_reset_fails_closed():
    summary = {
        "groq": {"provider": "groq", "remaining_requests": 20,
                 "limit_requests": 100, "reset_at": NOW + 1800,
                 "updated_at": NOW},
        "gemini": {"provider": "gemini", "remaining_requests": 20,
                   "limit_requests": 100, "reset_at": None,
                   "updated_at": NOW},
    }
    providers = providers_from_rate_limit_headers(
        summary, free_providers={"groq", "gemini"})
    head = {h.provider: h
            for h in expiring_headroom(providers, now=NOW)}
    assert head["groq"].usable_units == 20
    assert head["gemini"].eligible is False
    assert head["gemini"].reason == "unknown_reset_time"


def test_empty_inputs_plan_empty():
    plan = plan_pull_forward([], [], now=NOW)
    assert plan.assignments == () and plan.deferred == ()
    assert plan.total_cost_units == 0
    assert math.isfinite(plan.generated_at)


def test_remaining_above_limit_is_inconsistent_and_excluded():
    (h,) = expiring_headroom([prov(remaining=50, daily_limit=10)], now=NOW)
    assert h.eligible is False and h.usable_units == 0
    (h2,) = expiring_headroom(
        [prov(remaining=50, minute_remaining=99, requests_per_minute=10)],
        now=NOW)
    assert h2.eligible is False


def test_adapter_neurons_bucket_not_mixed_into_request_units():
    snapshot = {"cloudflare": {"buckets": {
        "provider:cloudflare": {"daily_remaining": 100,
                                "remaining_background": 100,
                                "next_daily_reset": NOW + 3600,
                                "minute_remaining": 5, "rpm": 5,
                                "reserve_interactive": 0,
                                "reserve_normal": 0},
        "neurons:cloudflare": {"daily_remaining": 3,
                               "remaining_background": 3,
                               "next_daily_reset": NOW + 3600,
                               "minute_remaining": None, "rpm": None,
                               "reserve_interactive": 0,
                               "reserve_normal": 0},
    }, "cooldowns": {}}}
    providers = providers_from_quota_snapshot(
        snapshot, free_providers={"cloudflare"})
    (h,) = expiring_headroom(providers, now=NOW)
    assert h.eligible is True and h.usable_units == 100
    assert providers[0].requests_per_minute == 5


def test_real_store_snapshot_flows_through_planner(cfg, store, clock):
    # End-to-end shape proof against the actual Store, not a hand copy:
    # near the daily reset, unused background headroom pulls a job in.
    clock.advance(23 * 3600)  # one hour before the UTC daily reset
    snapshot = store.quota_snapshot()
    providers = providers_from_quota_snapshot(
        snapshot, free_providers=set(cfg["providers"]))
    plan = plan_pull_forward(providers, [job(duration=600)],
                             now=clock(), horizon_seconds=2 * 3600)
    assert len(plan.assignments) == 1
    assert plan.assignments[0].finish_at <= plan.assignments[0].reset_at
    head = {h.provider: h for h in plan.headroom}
    assert head["openrouter"].eligible is True
    assert head["openrouter"].seconds_to_reset == pytest.approx(3600)
    if "opencode-go" in head:
        assert head["opencode-go"].eligible is False  # not zero-cost
