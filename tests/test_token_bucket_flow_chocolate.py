"""Token-bucket flow: offline rate smoothing, proven-free only, fail closed."""
import io
import json
import math

import pytest

from megacook.token_bucket_flow import main, plan, plan_token_bucket


def prov(name, rate=1.0, burst=2, tokens=2, quota=100, **kw):
    base = {"provider": name, "proven_free": True,
            "refill_rate_per_sec": rate, "burst_capacity": burst,
            "tokens_available": tokens, "quota_remaining": quota}
    base.update(kw)
    return base


def jobs(*ids, **kw):
    return [{"job": j, **kw} for j in ids]


def test_burst_then_refill_wait_times():
    out = plan_token_bucket([prov("a", rate=0.5, burst=2, tokens=2)],
                            jobs("j1", "j2", "j3", "j4"))
    assert [s["job"] for s in out["schedule"]] == ["j1", "j2", "j3", "j4"]
    assert [s["start_offset_seconds"] for s in out["schedule"]] == [0.0, 0.0, 2.0, 4.0]
    assert out["makespan_seconds"] == 4.0
    assert out["scheduled_count"] == 4 and out["unscheduled_count"] == 0
    (p,) = out["providers"]
    assert p["assigned_jobs"] == 4 and p["assigned_tokens"] == 4.0
    assert p["quota_remaining_after"] == 96.0


def test_fair_interleaving_across_providers_earliest_first():
    # Fast provider bursts 1 then refills slowly; slow-but-full provider
    # takes the next jobs instead of everything queueing behind "fast".
    out = plan_token_bucket(
        [prov("fast", rate=0.1, burst=1, tokens=1),
         prov("steady", rate=1.0, burst=3, tokens=3)],
        jobs("j1", "j2", "j3", "j4", "j5"))
    order = [(s["job"], s["provider"], s["start_offset_seconds"])
             for s in out["schedule"]]
    assert order == [("j1", "fast", 0.0), ("j2", "steady", 0.0),
                     ("j3", "steady", 0.0), ("j4", "steady", 0.0),
                     ("j5", "steady", 1.0)]


def test_group_round_robin_fair_order():
    queued = [{"job": "a1", "group": "a"}, {"job": "a2", "group": "a"},
              {"job": "a3", "group": "a"}, {"job": "b1", "group": "b"},
              {"job": "b2", "group": "b"}]
    out = plan_token_bucket([prov("p", rate=10, burst=10, tokens=10)], queued)
    assert out["fair_order"] == ["a1", "b1", "a2", "b2", "a3"]


def test_no_groups_preserves_queue_order():
    out = plan_token_bucket([prov("p", rate=10, burst=10, tokens=10)],
                            jobs("x", "y", "z"))
    assert out["fair_order"] == ["x", "y", "z"]


def test_paid_and_unknown_excluded_never_assigned():
    out = plan_token_bucket(
        [prov("paid", rate=100, burst=100, tokens=100, proven_free=False),
         prov("unknown", rate=100, burst=100, tokens=100, proven_free=None),
         prov("missing", rate=100, burst=100, tokens=100, proven_free="yes"),
         prov("free", rate=1, burst=1, tokens=1)],
        jobs("j1", "j2"))
    assert {s["provider"] for s in out["schedule"]} == {"free"}
    reasons = {e["provider"]: e["reason"] for e in out["excluded"]}
    assert reasons == {"paid": "not_proven_free", "unknown": "not_proven_free",
                       "missing": "not_proven_free"}


def test_quota_exhausted_provider_gets_zero_tokens():
    out = plan_token_bucket(
        [prov("dry", rate=100, burst=50, tokens=50, quota=0),
         prov("wet", rate=1, burst=1, tokens=0)],
        jobs("j1"))
    assert out["schedule"][0]["provider"] == "wet"
    assert out["schedule"][0]["start_offset_seconds"] == 1.0
    dry = next(p for p in out["providers"] if p["provider"] == "dry")
    assert dry["tokens_available"] == 0.0
    assert dry["assigned_jobs"] == 0
    assert dry["wait_for_token_seconds"] is None
    assert dry["quota_exhausted"] is True


def test_quota_caps_total_tokens_dispensed():
    out = plan_token_bucket([prov("a", rate=100, burst=100, tokens=100, quota=2)],
                            jobs("j1", "j2", "j3"))
    assert out["scheduled_count"] == 2
    assert out["unscheduled"] == [{"job": "j3", "reason": "no_provider_can_serve"}]


def test_zero_rate_spends_only_current_tokens():
    out = plan_token_bucket([prov("a", rate=0, burst=2, tokens=2)],
                            jobs("j1", "j2", "j3"))
    assert [s["start_offset_seconds"] for s in out["schedule"]] == [0.0, 0.0]
    assert out["unscheduled_count"] == 1
    (p,) = out["providers"]
    assert p["time_to_full_seconds"] == 0.0  # starts full
    drained = plan_token_bucket([prov("a", rate=0, burst=2, tokens=1)], [])
    assert drained["providers"][0]["time_to_full_seconds"] is None  # no refill
    assert drained["providers"][0]["wait_for_token_seconds"] == 0.0


def test_cost_above_burst_capacity_cannot_use_provider():
    out = plan_token_bucket(
        [prov("small", rate=100, burst=2, tokens=2),
         prov("big", rate=1, burst=5, tokens=0)],
        [{"job": "heavy", "cost": 5}])
    assert out["schedule"][0]["provider"] == "big"
    assert out["schedule"][0]["start_offset_seconds"] == 5.0


def test_tokens_clamped_to_burst_capacity():
    out = plan_token_bucket([prov("a", rate=1, burst=2, tokens=999)], jobs("j1"))
    assert out["providers"][0]["tokens_available"] == 2.0
    assert out["providers"][0]["tokens_clamped"] is True


def test_per_provider_wait_and_time_to_full():
    out = plan_token_bucket([prov("a", rate=0.25, burst=4, tokens=0)], [])
    (p,) = out["providers"]
    assert p["wait_for_token_seconds"] == 4.0
    assert p["time_to_full_seconds"] == 16.0
    out2 = plan_token_bucket([prov("a", rate=0.25, burst=4, tokens=4)], [])
    assert out2["providers"][0]["wait_for_token_seconds"] == 0.0
    assert out2["providers"][0]["time_to_full_seconds"] == 0.0


def test_unknown_quota_excluded_unless_local_unlimited():
    remote = prov("remote")
    del remote["quota_remaining"]
    local = prov("local", local=True, quota_unlimited=True)
    del local["quota_remaining"]
    out = plan_token_bucket([remote, local], jobs("j1"))
    assert out["schedule"][0]["provider"] == "local"
    assert out["excluded"] == [{"provider": "remote", "reason": "unknown_quota"}]
    assert out["providers"][0]["quota_remaining_after"] is None


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, -1, "fast",
                                 True, None])
def test_invalid_rate_excluded(bad):
    out = plan_token_bucket([prov("a", rate=bad), prov("b")], jobs("j1"))
    assert out["schedule"][0]["provider"] == "b"
    assert {"provider": "a", "reason": "invalid_bucket"} in out["excluded"]


@pytest.mark.parametrize("field,bad", [
    ("burst_capacity", 0), ("burst_capacity", -3), ("burst_capacity", math.nan),
    ("tokens_available", -1), ("tokens_available", math.inf),
    ("quota_remaining", -1), ("quota_remaining", math.nan),
    ("quota_remaining", "lots"),
])
def test_invalid_bucket_fields_excluded(field, bad):
    out = plan_token_bucket([prov("a", **{field: bad}), prov("b")], jobs("j1"))
    assert out["schedule"][0]["provider"] == "b"
    assert out["excluded"][0]["provider"] == "a"


@pytest.mark.parametrize("bad_cost", [0, -1, math.nan, math.inf, "1", True, None])
def test_invalid_job_cost_unscheduled_not_fatal(bad_cost):
    out = plan_token_bucket([prov("a")],
                            [{"job": "bad", "cost": bad_cost}, {"job": "ok"}])
    assert [s["job"] for s in out["schedule"]] == ["ok"]
    assert out["unscheduled"] == [{"job": "bad", "reason": "invalid_cost"}]


def test_duplicate_providers_and_jobs_first_wins():
    out = plan_token_bucket(
        [prov("a", rate=1, burst=1, tokens=1),
         prov("a", rate=100, burst=100, tokens=100)],
        jobs("j1", "j1", "j2"))
    assert {"provider": "a", "reason": "duplicate_provider"} in out["excluded"]
    assert [s["job"] for s in out["schedule"]] == ["j1", "j2"]
    assert out["schedule"][1]["start_offset_seconds"] == 1.0  # slow first "a"
    assert {"job": "j1", "reason": "duplicate_job"} in out["unscheduled"]


def test_horizon_defers_beyond_wait_without_consuming():
    out = plan_token_bucket([prov("a", rate=0.1, burst=1, tokens=1)],
                            jobs("j1", "j2"),
                            {"max_wait_seconds": 5})
    assert out["scheduled_count"] == 1
    assert out["unscheduled"] == [{"job": "j2", "reason": "beyond_horizon"}]
    assert out["providers"][0]["assigned_tokens"] == 1.0


@pytest.mark.parametrize("bad", [math.nan, math.inf, -1, "5", True])
def test_invalid_horizon_ignored_fail_safe(bad):
    # Invalid option must not crash nor silently widen/narrow: no horizon.
    out = plan_token_bucket([prov("a", rate=1, burst=1, tokens=1)],
                            jobs("j1", "j2"), {"max_wait_seconds": bad})
    assert out["scheduled_count"] == 2


def test_huge_queue_capped_and_reported():
    many = [{"job": f"j{i}"} for i in range(10_050)]
    out = plan_token_bucket([prov("a", rate=1e6, burst=1e6, tokens=1e6,
                                  quota=10**9)], many)
    assert out["scheduled_count"] == 10_000
    assert out["unscheduled_count"] == 50
    assert all(u["reason"] == "queue_too_large" for u in out["unscheduled"])


def test_many_providers_capped():
    providers = [prov(f"p{i}") for i in range(300)]
    out = plan_token_bucket(providers, jobs("j1"))
    assert len(out["providers"]) == 256
    assert sum(1 for e in out["excluded"]
               if e["reason"] == "too_many_providers") == 44


def test_garbage_inputs_do_not_crash():
    for providers, queued in [(None, None), ("x", "y"), ([None, 42, "z"], [None, 7]),
                              ([{"provider": ""}], [{"job": ""}]),
                              ([{"provider": "a b"}], [{"job": "j 1"}])]:
        out = plan_token_bucket(providers, queued)
        assert out["scheduled_count"] == 0
        json.dumps(out)  # always JSON-serialisable


def test_deterministic_and_input_not_mutated():
    providers = [prov("b", rate=2, burst=2, tokens=1), prov("a", rate=1, burst=3, tokens=3)]
    queued = jobs("j1", "j2", "j3", "j4", "j5")
    snapshot = json.dumps([providers, queued], sort_keys=True)
    first = plan_token_bucket(providers, queued)
    assert first == plan_token_bucket(providers, queued) == plan(providers, queued)
    assert json.dumps([providers, queued], sort_keys=True) == snapshot


def test_tie_break_is_provider_input_order():
    out = plan_token_bucket([prov("first"), prov("second")], jobs("j1"))
    assert out["schedule"][0]["provider"] == "first"


def test_fractional_cost_and_refill():
    out = plan_token_bucket([prov("a", rate=2, burst=1, tokens=0.5)],
                            [{"job": "j1", "cost": 0.5}, {"job": "j2", "cost": 0.5}])
    assert [s["start_offset_seconds"] for s in out["schedule"]] == [0.0, 0.25]


def test_denormal_tiny_rate_does_not_overflow_to_inf():
    out = plan_token_bucket([prov("a", rate=1e-300, burst=2, tokens=0)],
                            jobs("j1"))
    assert out["scheduled_count"] == 0
    assert out["providers"][0]["wait_for_token_seconds"] is None
    assert "Infinity" not in json.dumps(out)


def test_cli_json_round_trip(capsys, monkeypatch):
    payload = {"providers": [prov("a", rate=0.5, burst=1, tokens=1)],
               "jobs": jobs("j1", "j2")}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main(["--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [s["start_offset_seconds"] for s in out["schedule"]] == [0.0, 2.0]


def test_cli_human_summary(capsys, monkeypatch):
    payload = {"providers": [prov("a")], "jobs": jobs("j1")}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main([]) == 0
    text = capsys.readouterr().out
    assert "j1" in text and "a" in text


@pytest.mark.parametrize("raw", ["", "not json", "[]", '{"providers": {}}',
                                 '{"providers": [], "jobs": [], "x": NaN}',
                                 '{"providers": [], "providers": [], "jobs": []}'])
def test_cli_malformed_input_exit_2(capsys, monkeypatch, raw):
    monkeypatch.setattr("sys.stdin", io.StringIO(raw))
    assert main(["--json"]) == 2
    assert capsys.readouterr().out == ""
