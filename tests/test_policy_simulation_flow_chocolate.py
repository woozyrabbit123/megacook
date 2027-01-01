"""Offline policy what-if simulator: ledger job shapes vs routing policies."""
import json
import subprocess
import sys

import pytest

from megacook.policy_simulation_flow import (
    POLICIES,
    PolicySimulationError,
    main,
    simulate_payload,
    simulate_policies,
)


def candidates():
    return [
        {"id": "groq/fast", "proven_free": True, "private_safe": True,
         "mean_latency_seconds": 1.0, "quota_cost": 2, "quality": 0.7},
        {"id": "openrouter/vendor/cheap:free", "proven_free": True,
         "private_safe": False, "mean_latency_seconds": 5.0,
         "quota_cost": 1, "quality": 0.6},
        {"id": "nvidia/nvidia/nemotron-3.5-lightning-30b-a3b",
         "proven_free": True, "private_safe": True,
         "mean_latency_seconds": 3.0, "quota_cost": 3, "quality": 0.95},
        # Paid provider claiming free: never an alternative, however fast.
        {"id": "nous/evil:free", "proven_free": True, "private_safe": True,
         "mean_latency_seconds": 0.1, "quota_cost": 1, "quality": 1.0},
        # No proven-free evidence: never an alternative.
        {"id": "groq/mystery", "private_safe": True,
         "mean_latency_seconds": 0.1, "quota_cost": 1, "quality": 1.0},
    ]


def jobs():
    return [
        {"id": "j1", "task": "code", "count": 10, "latency_seconds": 4.0,
         "quota_used": 2, "quality": 0.8, "private": False},
        {"id": "j2", "task": "chat", "count": 5, "latency_seconds": 4.0,
         "quota_used": 2, "quality": 0.8, "private": True},
    ]


def test_fastest_and_cheapest_and_quality_picks():
    out = simulate_policies(jobs(), candidates())
    p = out["policies"]
    assert set(p) == set(POLICIES) == {
        "fastest", "cheapest-quota", "highest-quality", "round-robin"}
    # Public job -> groq/fast; private job -> groq/fast (private-safe).
    assert p["fastest"]["assignments"] == {"groq/fast": 15}
    # Public -> cheapest openrouter; private stays local-only (groq, quota 2 < 3).
    assert p["cheapest-quota"]["assignments"] == {
        "groq/fast": 5, "openrouter/vendor/cheap:free": 10}
    # Highest quality is the private-safe nvidia model for both.
    assert p["highest-quality"]["assignments"] == {
        "nvidia/nvidia/nemotron-3.5-lightning-30b-a3b": 15}
    for policy in p.values():
        assert policy["simulated_jobs"] == 15
        assert policy["no_proven_free_alternative_jobs"] == 0


def test_deltas_vs_actual_are_paired_and_signed():
    out = simulate_policies(jobs(), candidates())
    fast = out["policies"]["fastest"]
    assert fast["actual_for_simulated"]["latency_seconds_total"] == 60.0
    assert fast["simulated"]["latency_seconds_total"] == 15.0
    assert fast["deltas"]["latency_seconds"] == -45.0
    assert fast["deltas"]["latency_percent"] == -75.0
    assert fast["deltas"]["quota_units"] == 0.0  # 15*2 vs 15*2
    assert fast["deltas"]["quality_mean"] == pytest.approx(-0.1)
    cheap = out["policies"]["cheapest-quota"]
    assert cheap["deltas"]["quota_units"] == -10.0  # 10*1+5*2 vs 30
    assert cheap["deltas"]["latency_seconds"] == -5.0  # 10*5+5*1-60
    quality = out["policies"]["highest-quality"]
    assert quality["deltas"]["quality_mean"] == pytest.approx(0.15)


def test_round_robin_rotates_and_private_stays_local_only():
    out = simulate_policies(
        [{"id": "a", "count": 6, "latency_seconds": 2.0},
         {"id": "b", "count": 4, "latency_seconds": 2.0, "private": True}],
        candidates())
    rr = out["policies"]["round-robin"]
    # Public rotation over 3 proven-free; private only over the 2 safe ones,
    # and the openrouter lane must receive none of the private jobs.
    assert rr["assignments"]["openrouter/vendor/cheap:free"] == 2
    assert sum(rr["assignments"].values()) == 10
    assert "nous/evil:free" not in rr["assignments"]
    assert "groq/mystery" not in rr["assignments"]


def test_no_proven_free_alternative_counted_honestly():
    out = simulate_policies(
        [{"id": "priv", "count": 3, "latency_seconds": 1.0, "private": True},
         {"id": "pub", "count": 2, "latency_seconds": 1.0}],
        [{"id": "openrouter/vendor/cheap:free", "proven_free": True,
          "private_safe": False, "mean_latency_seconds": 1.0,
          "quota_cost": 1, "quality": 0.5}])
    for policy in out["policies"].values():
        assert policy["simulated_jobs"] == 2
        assert policy["no_proven_free_alternative_jobs"] == 3
        assert policy["no_proven_free_alternative_job_ids"] == ["priv"]
        # Deltas only over the simulated subset, never claiming the rest.
        assert policy["actual_for_simulated"]["jobs"] == 2
    assert out["jobs_total"] == 5


def test_task_class_restriction_and_quota_cap_spillover():
    cands = [
        {"id": "groq/codey", "proven_free": True, "private_safe": True,
         "mean_latency_seconds": 1.0, "quota_cost": 1, "quality": 0.9,
         "task_classes": ["code"], "quota_remaining": 4},
        {"id": "groq/general", "proven_free": True, "private_safe": True,
         "mean_latency_seconds": 2.0, "quota_cost": 1, "quality": 0.8},
    ]
    out = simulate_policies(
        [{"id": "c", "task": "code", "count": 6, "latency_seconds": 3.0},
         {"id": "h", "task": "chat", "count": 2, "latency_seconds": 3.0}],
        cands)
    # codey capped at 4 quota units; spill to general; chat never to codey.
    assert out["policies"]["fastest"]["assignments"] == {
        "groq/codey": 4, "groq/general": 4}


def test_unmeasured_quality_never_wins_highest_quality():
    cands = [
        {"id": "groq/claimed", "proven_free": True, "private_safe": True,
         "mean_latency_seconds": 1.0, "quota_cost": 1, "quality": 1.0,
         "samples": 0},
        {"id": "groq/measured", "proven_free": True, "private_safe": True,
         "mean_latency_seconds": 2.0, "quota_cost": 1, "quality": 0.5,
         "samples": 9},
    ]
    out = simulate_policies([{"id": "j", "count": 1, "latency_seconds": 1.0}],
                            cands)
    assert out["policies"]["highest-quality"]["assignments"] == {
        "groq/measured": 1}
    # Claimed quality with zero samples is not trusted in metrics either.
    assert out["policies"]["fastest"]["simulated"]["quality_mean"] is None


def test_ranking_prefers_coverage_then_latency():
    out = simulate_policies(jobs(), candidates())
    assert out["ranking"][0] == "fastest"
    assert [out["policies"][name]["rank"] for name in out["ranking"]] == [1, 2, 3, 4]
    assert out["offline"] is True and out["spend_gbp"] == 0


def test_ledger_aggregate_shape_and_ids_counts_only():
    payload = {
        "jobs": [{"id": "agg", "requests": 4, "mean_latency_seconds": 2.5,
                  "quota_used": 1, "prompt": "SECRET PROMPT"}],
        "candidates": candidates(),
    }
    out = simulate_payload(payload)
    assert out["jobs_total"] == 4
    assert "SECRET" not in json.dumps(out)


def test_extra_provider_must_be_declared_to_be_proven_free():
    cands = [{"id": "local/llama", "proven_free": True, "private_safe": True,
              "mean_latency_seconds": 1.0, "quota_cost": 1, "quality": 0.5}]
    job = [{"id": "j", "count": 1, "latency_seconds": 2.0, "private": True}]
    out = simulate_policies(job, cands)
    assert out["policies"]["fastest"]["no_proven_free_alternative_jobs"] == 1
    out = simulate_policies(job, cands, extra_providers=["local"])
    assert out["policies"]["fastest"]["assignments"] == {"local/llama": 1}
    # Declaring a paid provider as extra still cannot admit it.
    evil = [{"id": "nous/evil:free", "proven_free": True, "private_safe": True,
             "mean_latency_seconds": 1.0, "quota_cost": 1, "quality": 0.5}]
    out = simulate_policies(job, evil, extra_providers=["nous"])
    assert out["policies"]["fastest"]["no_proven_free_alternative_jobs"] == 1


@pytest.mark.parametrize("mutate", [
    lambda j, c: j[0].update(count=True),
    lambda j, c: j[0].update(count=0),
    lambda j, c: j[0].update(latency_seconds=float("nan")),
    lambda j, c: j[0].update(latency_seconds=float("inf")),
    lambda j, c: j[0].update(quality=1.5),
    lambda j, c: j[0].update(private="yes"),
    lambda j, c: j.append(dict(j[0])),
    lambda j, c: c[0].update(proven_free="true"),
    lambda j, c: c[0].update(quota_cost=-1),
    lambda j, c: c.append(dict(c[0])),
    lambda j, c: c[0].update(id="groq/has space"),
    lambda j, c: j[0].update(count=10 ** 9),
])
def test_invalid_input_fails_closed(mutate):
    j, c = jobs(), candidates()
    mutate(j, c)
    with pytest.raises(PolicySimulationError):
        simulate_policies(j, c)


def test_caps_and_payload_shape():
    with pytest.raises(PolicySimulationError):
        simulate_payload({"jobs": jobs()})
    with pytest.raises(PolicySimulationError):
        simulate_payload({"jobs": jobs(), "candidates": candidates(),
                          "surprise": 1})
    with pytest.raises(PolicySimulationError):
        simulate_policies(jobs() * 6000, candidates())


def _run_cli(text, args=("--json",)):
    return subprocess.run(
        [sys.executable, "-m", "megacook.policy_simulation_flow", *args],
        input=text, capture_output=True, text=True, timeout=60)


def test_cli_json_stdin():
    payload = json.dumps({"jobs": jobs(), "candidates": candidates()})
    proc = _run_cli(payload)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["ranking"][0] == "fastest"


@pytest.mark.parametrize("text", [
    "not json",
    '{"jobs": [], "candidates": [], "jobs": []}',  # duplicate key
    '{"jobs": [{"id": "j", "count": NaN}], "candidates": []}',
    '{"jobs": [{"id": "j", "count": Infinity}], "candidates": []}',
    '{"jobs": [{"id": "j", "count": true}], "candidates": []}',
    "[]",
    "",
])
def test_cli_bad_input_exit_2(text):
    proc = _run_cli(text)
    assert proc.returncode == 2
    assert proc.stdout == ""


def test_cli_requires_json_flag_and_caps_stdin(monkeypatch, capsys):
    proc = _run_cli("{}", args=())
    assert proc.returncode == 2
    big = '{"jobs": [], "candidates": [], "pad": "' + "x" * (3 * 1024 * 1024) + '"}'
    proc = _run_cli(big)
    assert proc.returncode == 2
    assert proc.stdout == ""


def test_main_returns_2_on_bad_stdin(monkeypatch):
    import io
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"nope")))
    assert main(["--json"]) == 2


def test_huge_int_and_float_quota_drift():
    with pytest.raises(PolicySimulationError):
        simulate_policies([{"id": "j", "count": 10 ** 400}], candidates())
    cands = [{"id": "groq/tenth", "proven_free": True, "private_safe": True,
              "mean_latency_seconds": 1.0, "quota_cost": 0.1, "quality": 0.5,
              "quota_remaining": 1.0}]
    out = simulate_policies([{"id": "j", "count": 10, "latency_seconds": 2.0}],
                            cands)
    assert out["policies"]["fastest"]["assignments"] == {"groq/tenth": 10}
