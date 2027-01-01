import json
import subprocess
import sys

import pytest

from megacook.shadow_traffic_flow import main, plan_shadow_traffic, sample_bucket

FREE_REMOTE = {"model": "candidate-free", "provider": "example", "free": True, "local": False}
FREE_LOCAL = {"model": "candidate-local", "free": True, "local": True}


def jobs(n=20, **kw):
    return [{"id": f"job-{i}", "private": False, "estimated_tokens": 100,
             "primary_model": "primary-free", **kw} for i in range(n)]


def test_deterministic_sampling_order_independent_and_capped():
    a = plan_shadow_traffic(jobs(50), FREE_REMOTE, sample_rate=1.0, max_shadow_jobs=5)
    b = plan_shadow_traffic(list(reversed(jobs(50))), FREE_REMOTE,
                            sample_rate=1.0, max_shadow_jobs=5)
    assert a["status"] == "ready" and a["sends_nothing"] is True
    assert [x["job_id"] for x in a["selected"]] == [x["job_id"] for x in b["selected"]]
    assert len(a["selected"]) == 5
    assert a["counts"]["over_cap"] == 45
    assert a["quota"] == {"shadow_requests": 5, "shadow_tokens": 500,
                          "budget_tokens": None, "remaining_tokens": None,
                          "pct_of_budget": None, "cost_gbp": 0.0}
    assert sample_bucket("job-1") == sample_bucket("job-1")
    assert 0 <= sample_bucket("job-1") < 10000


def test_sample_rate_zero_and_partial():
    assert plan_shadow_traffic(jobs(), FREE_REMOTE, sample_rate=0)["selected"] == []
    p = plan_shadow_traffic(jobs(200), FREE_REMOTE, sample_rate=0.1, max_shadow_jobs=100)
    assert 0 < len(p["selected"]) < 60
    assert all(x["bucket"] < 1000 for x in p["selected"])


def test_private_and_unknown_privacy_never_shadowed_remote():
    js = [{"id": "pub", "private": False, "estimated_tokens": 10},
          {"id": "priv", "private": True, "estimated_tokens": 10},
          {"id": "priv2", "privacy": "private", "estimated_tokens": 10},
          {"id": "unknown", "estimated_tokens": 10},
          {"id": "weird", "private": "maybe", "estimated_tokens": 10}]
    p = plan_shadow_traffic(js, FREE_REMOTE, sample_rate=1.0)
    assert [x["job_id"] for x in p["selected"]] == ["pub"]
    assert p["counts"]["private_excluded"] == 4
    # Explicitly local candidate may shadow private jobs (still sends nothing).
    p2 = plan_shadow_traffic(js, FREE_LOCAL, sample_rate=1.0)
    assert {x["job_id"] for x in p2["selected"]} == {"pub", "priv", "priv2"}
    assert p2["counts"]["private_excluded"] == 2  # unknown privacy still excluded


@pytest.mark.parametrize("cand", [
    {"model": "x"},                                            # unknown cost
    {"model": "x", "free": False},
    {"model": "x", "free": "yes"},                             # not explicit True
    {"model": "x", "free": True, "cost_per_1k_tokens": 0.01},  # contradictory paid
    {"model": "x", "free": True, "paid": True},
    {"model": "x", "free": True, "price": "unknown"},
    {"free": True},                                            # no model
    "candidate-free",
    None,
])
def test_paid_or_unknown_candidate_refused(cand):
    p = plan_shadow_traffic(jobs(), cand, sample_rate=1.0)
    assert p["status"] == "refused" and p["selected"] == []
    assert p["quota"]["shadow_tokens"] == 0 and p["quota"]["cost_gbp"] == 0.0
    assert p["reasons"]


def test_quota_budget_never_exceeded():
    js = [{"id": f"j{i}", "private": False, "estimated_tokens": t}
          for i, t in enumerate([600, 600, 100, 100])]
    p = plan_shadow_traffic(js, FREE_REMOTE, sample_rate=1.0,
                            max_shadow_jobs=10, quota_budget_tokens=1000)
    assert p["quota"]["shadow_tokens"] <= 1000
    assert p["quota"]["remaining_tokens"] == 1000 - p["quota"]["shadow_tokens"]
    assert p["quota"]["pct_of_budget"] == round(
        100 * p["quota"]["shadow_tokens"] / 1000, 2)
    assert p["counts"]["over_quota"] == 4 - len(p["selected"])


def test_same_model_and_no_prompt_leak():
    js = [{"id": "a", "private": False, "estimated_tokens": 5,
           "primary_model": "candidate-free", "prompt": "SECRET-TEXT"},
          {"id": "b", "private": False, "estimated_tokens": 5,
           "primary_model": "other", "prompt": "SECRET-TEXT"}]
    p = plan_shadow_traffic(js, FREE_REMOTE, sample_rate=1.0)
    assert [x["job_id"] for x in p["selected"]] == ["b"]
    assert p["counts"]["same_model_excluded"] == 1
    assert "SECRET-TEXT" not in json.dumps(p)


@pytest.mark.parametrize("kw", [
    {"sample_rate": -0.1}, {"sample_rate": 1.1}, {"sample_rate": float("nan")},
    {"sample_rate": True}, {"max_shadow_jobs": 0}, {"max_shadow_jobs": 1.5},
    {"quota_budget_tokens": -1}, {"quota_budget_tokens": float("inf")},
])
def test_invalid_params_rejected(kw):
    with pytest.raises(ValueError):
        plan_shadow_traffic(jobs(), FREE_REMOTE, **kw)


@pytest.mark.parametrize("js", [
    [{"private": False}],
    [{"id": "", "private": False}],
    [{"id": "a", "private": False}, {"id": "a", "private": False}],
    [{"id": "a", "private": False, "estimated_tokens": -1}],
    [{"id": "a", "private": False, "estimated_tokens": float("nan")}],
    ["not-a-dict"],
])
def test_invalid_jobs_rejected(js):
    with pytest.raises(ValueError):
        plan_shadow_traffic(js, FREE_REMOTE, sample_rate=1.0)


def test_cli_json_and_refusal_exit_codes(tmp_path, capsys):
    f = tmp_path / "jobs.json"
    f.write_text(json.dumps(jobs(10)))
    rc = main(["--jobs", str(f), "--candidate-model", "candidate-free",
               "--candidate-free", "--sample-rate", "1", "--max-shadow-jobs", "3",
               "--quota-budget-tokens", "1000", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["status"] == "ready" and len(out["selected"]) == 3
    assert out["quota"]["shadow_tokens"] == 300
    # Without --candidate-free the candidate is unknown-cost: refused, exit 3.
    rc = main(["--jobs", str(f), "--candidate-model", "mystery", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 3 and out["status"] == "refused" and out["selected"] == []
    # Missing file: clean error, exit 2, no traceback.
    assert main(["--jobs", str(tmp_path / "nope.json"),
                 "--candidate-model", "x", "--candidate-free", "--json"]) == 2


def test_cli_module_entrypoint(tmp_path):
    f = tmp_path / "in.json"
    f.write_text(json.dumps({"jobs": jobs(5), "candidate": FREE_REMOTE,
                             "sample_rate": 1.0, "max_shadow_jobs": 2}))
    r = subprocess.run([sys.executable, "-m", "megacook.shadow_traffic_flow",
                        "--input", str(f), "--json"],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert len(json.loads(r.stdout)["selected"]) == 2


def test_contradictory_signals_fail_closed():
    # private=False but privacy=private: private wins.
    js = [{"id": "a", "private": False, "privacy": "private", "estimated_tokens": 1}]
    assert plan_shadow_traffic(js, FREE_REMOTE, sample_rate=1.0)["selected"] == []
    # local=True but location=remote: remote wins, private excluded.
    cand = {"model": "c", "free": True, "local": True, "location": "remote"}
    js = [{"id": "a", "private": True, "estimated_tokens": 1}]
    assert plan_shadow_traffic(js, cand, sample_rate=1.0)["selected"] == []
    # Nested pricing / billing present: refused even with free=True.
    for cand in ({"model": "c", "free": True, "pricing": {"per_1k": 0.1}},
                 {"model": "c", "free": True, "billing": "metered"}):
        assert plan_shadow_traffic(jobs(), cand, sample_rate=1.0)["status"] == "refused"
    # Fractional token estimates round up, never undercount quota.
    js = [{"id": "a", "private": False, "estimated_tokens": 100.1}]
    p = plan_shadow_traffic(js, FREE_REMOTE, sample_rate=1.0, quota_budget_tokens=100)
    assert p["selected"] == [] and p["counts"]["over_quota"] == 1
