import json
import math
import subprocess
import sys

import pytest

from megacook.cascade_routing_flow import CascadeError, main, plan_cascade


def cand(cid, **kw):
    base = {
        "id": cid, "provider": "p", "model": cid, "cost_class": "proven_free",
        "local": False, "quality": 0.8, "quality_samples": 100,
        "confidence_samples": [0.9] * 80 + [0.4] * 20,
        "latency_ms": 200, "quota_units": 1,
    }
    base.update(kw)
    return base


def payload(**kw):
    base = {
        "confidence_threshold": 0.7, "min_quality_samples": 20,
        "candidates": [
            cand("small", quality=0.75, latency_ms=100, quota_units=1, size_b=3),
            cand("strong", quality=0.95, latency_ms=900, quota_units=10, size_b=70,
                 confidence_samples=[0.95] * 100),
        ],
    }
    base.update(kw)
    return base


def test_cheap_first_escalates_only_below_threshold_and_beats_direct_quota():
    plan = plan_cascade(payload())
    assert plan["status"] == "ok"
    assert [s["id"] for s in plan["stages"]] == ["small", "strong"]
    # small accepts 80/100 at t=0.7 (shrunk toward .5 by min_samples=20:
    # (80+10)/120 = .75), so 25% reach strong.
    assert plan["stages"][0]["accept_probability"] == pytest.approx(0.75)
    assert plan["stages"][1]["reach_probability"] == pytest.approx(0.25)
    exp = plan["expected"]
    assert exp["quota_units"] == pytest.approx(1 + 0.25 * 10)
    assert exp["latency_ms"] == pytest.approx(100 + 0.25 * 900)
    # shrunk qualities: small (75+10)/120, strong (95+10)/120
    assert exp["quality"] == pytest.approx(0.75 * 85 / 120 + 0.25 * 105 / 120)
    assert plan["direct_strong"]["id"] == "strong"
    assert plan["comparison"]["quota_saved"] == pytest.approx(10 - 3.5)
    assert plan["comparison"]["latency_saved_ms"] == pytest.approx(900 - 325)
    assert plan["comparison"]["quality_delta"] < 0
    assert plan["recommendation"] in {"use_cascade", "direct_strong"}


def test_threshold_sweep_is_monotonic():
    plan = plan_cascade(payload(sweep_thresholds=[0.0, 0.5, 0.7, 0.95, 1.0]))
    rows = plan["sweep"]
    assert [r["threshold"] for r in rows] == [0.0, 0.5, 0.7, 0.95, 1.0]
    for key in ("quota_units", "latency_ms", "quality", "escalation_probability"):
        vals = [r[key] for r in rows]
        assert vals == sorted(vals), key
    # t=0: small (almost) always accepted; t=1: (almost) always escalates.
    assert rows[0]["escalation_probability"] < rows[-1]["escalation_probability"]


def test_paid_and_unknown_excluded_even_if_strongest_and_cheapest():
    p = payload()
    p["candidates"] += [
        cand("paid-best", cost_class="paid", quality=1.0, quota_units=0, latency_ms=1),
        cand("mystery", cost_class="unknown", quality=1.0, quota_units=0, latency_ms=1),
        cand("typo-free", cost_class="free", quality=1.0, quota_units=0, latency_ms=1),
        {k: v for k, v in cand("no-cost").items() if k != "cost_class"},
    ]
    plan = plan_cascade(p)
    assert [s["id"] for s in plan["stages"]] == ["small", "strong"]
    excluded = {e["id"]: e["reasons"] for e in plan["excluded"]}
    assert "paid" in excluded["paid-best"]
    assert "unknown_cost" in excluded["mystery"]
    assert "unknown_cost" in excluded["typo-free"]
    assert "unknown_cost" in excluded["no-cost"]


def test_private_stays_local_at_every_stage_including_direct():
    p = payload(private=True)
    p["candidates"] += [
        cand("local-small", local=True, quality=0.7, quota_units=0, latency_ms=50),
        cand("local-strong", local=True, quality=0.9, quota_units=0, latency_ms=500),
    ]
    plan = plan_cascade(p)
    assert plan["stages"] and all(s["local"] for s in plan["stages"])
    assert plan["direct_strong"]["local"] is True
    excluded = {e["id"]: e["reasons"] for e in plan["excluded"]}
    assert "private_requires_local" in excluded["small"]
    assert "private_requires_local" in excluded["strong"]


def test_private_with_no_local_is_blocked_not_remote():
    plan = plan_cascade(payload(private=True))
    assert plan["status"] == "blocked"
    assert plan["stages"] == [] and plan["direct_strong"] is None
    assert plan["recommendation"] == "none"


def test_thin_quality_data_flagged_and_shrunk():
    p = payload()
    p["candidates"][0].update(quality=1.0, quality_samples=1,
                              confidence_samples=[0.99])
    plan = plan_cascade(p)
    small = plan["stages"][0]
    assert small["thin_quality_data"] is True
    assert small["effective_quality"] < 0.6  # 1 sample cannot claim perfection
    assert any("thin" in w for w in plan["warnings"])


def test_missing_measurements_and_exhausted_quota_excluded():
    p = payload()
    no_q = cand("no-quality"); del no_q["quality"]
    no_lat = cand("no-latency"); del no_lat["latency_ms"]
    broke = cand("broke", quota_units=5, quota_remaining=2)
    p["candidates"] += [no_q, no_lat, broke]
    plan = plan_cascade(p)
    excluded = {e["id"]: e["reasons"] for e in plan["excluded"]}
    assert "missing_quality" in excluded["no-quality"]
    assert "missing_latency" in excluded["no-latency"]
    assert "quota_exhausted" in excluded["broke"]


def test_dominated_and_max_stages():
    p = payload(max_stages=2)
    p["candidates"] += [
        cand("mid", quality=0.85, quota_units=5, latency_ms=400),
        cand("dominated", quality=0.7, quota_units=8, latency_ms=800),
    ]
    plan = plan_cascade(p)
    ids = [s["id"] for s in plan["stages"]]
    assert len(ids) == 2 and ids[0] == "small" and ids[-1] == "strong"
    assert "dominated" not in ids


def test_max_stages_one_is_direct_strong_and_huge_int_fails_closed():
    plan = plan_cascade(payload(max_stages=1))
    assert [s["id"] for s in plan["stages"]] == ["strong"]
    p = payload()
    p["candidates"][0]["latency_ms"] = 10 ** 400
    with pytest.raises(CascadeError):
        plan_cascade(p)


def test_confidence_mean_sd_and_estimated_flag():
    p = payload()
    del p["candidates"][0]["confidence_samples"]
    p["candidates"][0].update(confidence_mean=0.9, confidence_sd=0.1)
    del p["candidates"][1]["confidence_samples"]
    plan = plan_cascade(p)
    assert 0.85 < plan["stages"][0]["accept_probability"] <= 1.0  # shrunk from ~0.977
    assert plan["stages"][0]["confidence_estimated"] is False
    assert plan["stages"][1]["confidence_estimated"] is True


def test_single_eligible_is_single_stage():
    plan = plan_cascade({"candidates": [cand("only")]})
    assert [s["id"] for s in plan["stages"]] == ["only"]
    assert plan["expected"]["quota_units"] == pytest.approx(1)
    assert plan["recommendation"] == "single_stage"


@pytest.mark.parametrize("mutate", [
    lambda p: p.update(private="yes"),
    lambda p: p.update(privat=True),                      # typo must not leak
    lambda p: p.update(confidence_threshold=True),
    lambda p: p.update(confidence_threshold=float("nan")),
    lambda p: p.update(confidence_threshold=1.5),
    lambda p: p.update(min_quality_samples=-1),
    lambda p: p.update(sweep_thresholds=[0.5] * 22),
    lambda p: p.update(candidates=[cand("x")] * 65),
    lambda p: p["candidates"][0].update(quality=float("inf")),
    lambda p: p["candidates"][0].update(quality=True),
    lambda p: p["candidates"][0].update(latency_ms=-1),
    lambda p: p["candidates"][0].update(quota_units=float("nan")),
    lambda p: p["candidates"][0].update(local=1),
    lambda p: p["candidates"][0].update(locl=True),
    lambda p: p["candidates"][0].update(confidence_samples=[0.5] * 1001),
    lambda p: p["candidates"][0].update(confidence_samples=[1.2]),
    lambda p: p["candidates"][0].update(id="x" * 129),
    lambda p: p["candidates"].append(cand("small")),      # duplicate id
    lambda p: p.update(candidates="nope"),
])
def test_malformed_fails_closed(mutate):
    p = payload()
    mutate(p)
    with pytest.raises(CascadeError):
        plan_cascade(p)


def run_cli(stdin_text, *args):
    return subprocess.run(
        [sys.executable, "-m", "megacook.cascade_routing_flow", *args],
        input=stdin_text, capture_output=True, text=True, timeout=30)


def test_cli_json_round_trip():
    r = run_cli(json.dumps(payload()), "--json")
    assert r.returncode == 0, r.stderr
    plan = json.loads(r.stdout)
    assert plan["status"] == "ok" and plan["stages"][0]["id"] == "small"


@pytest.mark.parametrize("bad", [
    "", "not json", "[]", '{"candidates": [], "candidates": []}',
    '{"candidates": [{"id": "x", "quality": NaN}]}',
    '{"candidates": [{"id": "x", "quality": 1e999}]}',
    '{"candidates": [], "private": true, "privat": true}',
    "x" * 1_000_001,
])
def test_cli_bad_input_exit2_no_traceback(bad):
    r = run_cli(bad, "--json")
    assert r.returncode == 2
    assert "Traceback" not in r.stderr
    assert r.stdout == ""


def test_cli_human_and_main_api(capsys, monkeypatch):
    import io
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(
        io.BytesIO(json.dumps(payload()).encode())))
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "small" in out and "strong" in out
    assert math.isfinite(json.loads(json.dumps(plan_cascade(payload())))["expected"]["quality"])
