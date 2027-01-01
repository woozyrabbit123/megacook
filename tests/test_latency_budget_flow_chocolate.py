import json
import math
import subprocess
import sys

import pytest

from megacook.latency_budget_flow import allocate_latency_budget, main


def base(**over):
    payload = {
        "slo_seconds": 10.0,
        "reserve_fraction": 0.1,
        "queue": {"wait_seconds": 2.0, "min_wait_seconds": 0.5,
                  "shed_cost": 3.0},
        "provider": {"id": "prov/slow", "p50_latency_seconds": 3.0,
                     "p95_latency_seconds": 5.0, "samples": 50,
                     "proven_free": True, "paid": False},
        "context": {"tokens": 8000, "seconds_per_1000_tokens": 0.1,
                    "min_tokens": 2000, "shrink_cost": 2.0},
        "structured": {"attempts": 2, "seconds_per_attempt": 0.25},
    }
    payload.update(over)
    return payload


def stage(result, name):
    return next(s for s in result["stages"] if s["id"] == name)


def test_fits_splits_slo_and_reports_headroom():
    r = allocate_latency_budget(base(
        queue={"wait_seconds": 1.0},
        provider={"id": "prov/fast", "p50_latency_seconds": 2.0,
                  "p95_latency_seconds": 3.0, "samples": 50,
                  "proven_free": True}))
    # total = 1 + 3 (p95) + 0.8 + 0.5 = 5.3; usable = 9
    assert r["verdict"] == "fits"
    assert r["total_seconds"] == pytest.approx(5.3)
    assert r["usable_seconds"] == pytest.approx(9.0)
    assert r["reserve_seconds"] == pytest.approx(1.0)
    assert r["headroom_seconds"] == pytest.approx(4.7)
    assert sum(s["budget_seconds"] for s in r["stages"]) == pytest.approx(9.0)
    for s in r["stages"]:
        assert s["budget_seconds"] >= s["expected_seconds"]
        assert s["headroom_seconds"] == pytest.approx(
            s["budget_seconds"] - s["expected_seconds"])
        assert s["risk"] in {"low", "medium", "high"}
    assert r["reallocation"] == {"actions": [], "cost": 0.0,
                                  "saving_seconds": 0.0,
                                  "resulting_total_seconds": pytest.approx(5.3),
                                  "fits": True}


def test_breach_cheapest_reallocation_prefers_cheap_context_shrink():
    # total = 2 + 5 + 0.8 + 0.5 = 8.3 fits usable 9; tighten SLO to 8 (usable 7.2)
    r = allocate_latency_budget(base(slo_seconds=8.0, alternatives=[
        {"id": "prov/paid-fast", "p95_latency_seconds": 0.5, "samples": 99,
         "proven_free": True, "paid": True, "switch_cost": 0.0},
        {"id": "prov/unproven", "p95_latency_seconds": 0.5, "samples": 99,
         "switch_cost": 0.0},
        {"id": "prov/free-fast", "p95_latency_seconds": 4.0, "samples": 99,
         "proven_free": True, "paid": False, "switch_cost": 5.0},
    ]))
    assert r["verdict"] == "breach"
    assert r["excluded_alternatives"] == 2
    plan = r["reallocation"]
    assert plan["fits"] is True
    # Need 1.1s. Context max saving 0.6 cost2 (3.33/s), queue max 1.5 cost3
    # (2/s), model saves 1.0 cost5. Cheapest: shed queue 1.1s cost 2.2.
    assert [a["action"] for a in plan["actions"]] == ["shed_queue"]
    assert plan["actions"][0]["target_wait_seconds"] == pytest.approx(0.9)
    assert plan["cost"] == pytest.approx(2.2)
    assert plan["resulting_total_seconds"] == pytest.approx(7.2)
    assert "paid-fast" not in json.dumps(r)
    assert "unproven" not in json.dumps(r)


def test_model_switch_when_cheapest_and_partial_context():
    payload = base(slo_seconds=7.0, alternatives=[
        {"id": "prov/free-fast", "p50_latency_seconds": 3.5,
         "p95_latency_seconds": 4.0, "samples": 20,
         "proven_free": True, "switch_cost": 0.5}])
    payload["queue"] = {"wait_seconds": 2.0}  # no shed lever
    payload["context"]["shrink_cost"] = 100.0
    r = allocate_latency_budget(payload)
    # usable 6.3, need 2.0; model saves 1.0 cheap, context max 0.6 -> cannot fit
    assert r["reallocation"]["fits"] is False
    assert r["reallocation"]["shortfall_seconds"] == pytest.approx(0.4)
    actions = {a["action"]: a for a in r["reallocation"]["actions"]}
    assert actions["switch_model"]["model_id"] == "prov/free-fast"
    assert actions["shrink_context"]["target_tokens"] == 2000


def test_tight_when_inside_slo_but_eats_reserve():
    r = allocate_latency_budget(base(slo_seconds=9.0))
    assert r["total_seconds"] == pytest.approx(8.3)
    assert r["verdict"] == "tight"  # usable 8.1
    assert r["reallocation"]["fits"] is True


def test_unknown_stage_never_assumed_zero():
    payload = base()
    del payload["structured"]
    r = allocate_latency_budget(payload)
    assert r["verdict"] == "unknown"
    assert r["total_seconds"] is None
    assert r["known_total_seconds"] == pytest.approx(7.8)
    assert r["unknown_stages"] == ["structured"]
    s = stage(r, "structured")
    assert s["expected_seconds"] is None
    assert s["headroom_seconds"] is None
    assert s["risk"] == "unknown"
    # leftover usable is its budget, not a zero-cost assumption
    assert s["budget_seconds"] == pytest.approx(9.0 - 7.8)
    assert r["reallocation"] is None


def test_unknown_plus_known_breach_is_breach_but_no_fit_claim():
    payload = base(slo_seconds=5.0)
    payload["context"] = {"tokens": 8000}  # no rate -> unknown
    r = allocate_latency_budget(payload)
    assert r["verdict"] == "breach"
    assert r["unknown_stages"] == ["context"]
    assert r["reallocation"] is None


def test_explicit_zero_stages_are_known():
    r = allocate_latency_budget(base(
        context={"tokens": 0},
        structured={"required": False},
        queue={"wait_seconds": 0}))
    assert r["verdict"] == "fits"
    assert stage(r, "context")["expected_seconds"] == 0.0
    assert stage(r, "structured")["expected_seconds"] == 0.0


def test_provider_p50_only_and_thin_samples_raise_risk():
    r = allocate_latency_budget(base(provider={
        "id": "prov/x", "p50_latency_seconds": 5.0, "samples": 2,
        "proven_free": True}))
    s = stage(r, "provider")
    assert s["expected_seconds"] == 5.0
    assert s["basis"] == "p50"
    assert s["risk"] in {"medium", "high"}


def test_extra_stages_and_duplicate_ids():
    r = allocate_latency_budget(base(extra_stages=[
        {"id": "cache_lookup", "seconds": 0.2},
        {"id": "audit", "seconds": None}]))
    assert r["verdict"] == "unknown"
    assert r["unknown_stages"] == ["audit"]
    with pytest.raises(ValueError):
        allocate_latency_budget(base(extra_stages=[
            {"id": "queue", "seconds": 1.0}]))


@pytest.mark.parametrize("mutate", [
    lambda p: p.update(slo_seconds=True),
    lambda p: p.update(slo_seconds=float("nan")),
    lambda p: p.update(slo_seconds=float("inf")),
    lambda p: p.update(slo_seconds=0),
    lambda p: p.update(slo_seconds=10 ** 30),
    lambda p: p.update(reserve_fraction=1.0),
    lambda p: p.update(unknown_key=1),
    lambda p: p["queue"].update(wait_seconds=-1),
    lambda p: p["queue"].update(wait_seconds="2"),
    lambda p: p["queue"].update(min_wait_seconds=99),
    lambda p: p["context"].update(tokens=True),
    lambda p: p["context"].update(tokens=1.5),
    lambda p: p["context"].update(min_tokens=99999),
    lambda p: p["structured"].update(attempts=99),
    lambda p: p["provider"].update(p95_latency_seconds=1.0),  # < p50
    lambda p: p["provider"].update(samples=-1),
    lambda p: p["provider"].update(proven_free="yes"),
    lambda p: p.update(alternatives=[{"id": "bad id!", "proven_free": True,
                                      "p95_latency_seconds": 1.0}]),
    lambda p: p.update(alternatives=[{"id": "prov/a", "proven_free": True,
                                      "p95_latency_seconds": 1.0}] * 33),
    lambda p: p.update(extra_stages=[{"id": f"s{i}", "seconds": 0}
                                     for i in range(17)]),
])
def test_fail_closed(mutate):
    payload = base()
    mutate(payload)
    with pytest.raises(ValueError):
        allocate_latency_budget(payload)


def test_non_dict_and_secret_text_not_echoed():
    with pytest.raises(ValueError):
        allocate_latency_budget([1, 2])
    payload = base()
    payload["provider"]["id"] = "SECRET-PROMPT-TEXT with spaces"
    with pytest.raises(ValueError) as exc:
        allocate_latency_budget(payload)
    assert "SECRET" not in str(exc.value)


def test_cli_json_stdin_and_exit2(capsys, monkeypatch):
    import io
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(base())))
    assert main(["--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "fits"

    for bad in ["", "not json", '{"slo_seconds": NaN}',
                '{"slo_seconds": 1, "slo_seconds": 2}', "[1]"]:
        monkeypatch.setattr(sys, "stdin", io.StringIO(bad))
        assert main(["--json"]) == 2
        assert "Traceback" not in capsys.readouterr().err
    assert main([]) == 2
    assert main(["--nope"]) == 2


def test_cli_module_subprocess():
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.latency_budget_flow", "--json"],
        input=json.dumps(base()), capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["verdict"] == "fits"
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.latency_budget_flow", "--json"],
        input="x" * 300_000, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 2
