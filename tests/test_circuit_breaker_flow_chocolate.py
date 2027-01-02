"""Circuit-breaker planner: verdicts, probes, shed targets, hostile input."""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from megacook.circuit_breaker_flow import main, plan_circuit_breakers

NOW = 1_700_000_000.0
ROOT = Path(__file__).resolve().parents[1]


def entry(ident="groq/llama", **kw):
    base = {"provider": ident.split("/")[0], "model": ident.split("/", 1)[1],
            "proven_free": True}
    base.update(kw)
    return base


def healthy(ident="openrouter/free", **kw):
    return entry(ident, ledger={"requests": 100, "successes": 99, "failures": 1,
                                "last_success_at": NOW - 10,
                                "last_failure_at": NOW - 5000}, **kw)


def by_id(plan):
    return {row["id"]: row for row in plan["providers"]}


def test_healthy_closed_and_failing_open_sheds_to_fallback():
    bad = entry(ledger={"recent": {"attempts": 20, "successes": 4},
                        "last_success_at": NOW - 2000,
                        "last_failure_at": NOW - 10},
                consecutive_failures=6, fallbacks=["openrouter/free"])
    plan = plan_circuit_breakers({"providers": [bad, healthy()]}, now=NOW)
    rows = by_id(plan)
    assert rows["openrouter/free"]["state"] == "closed"
    assert rows["groq/llama"]["state"] == "open"
    assert rows["groq/llama"]["error_rate"] == pytest.approx(0.8)
    assert "error_rate" in rows["groq/llama"]["reasons"]
    assert rows["groq/llama"]["shed_to"] == ["openrouter/free"]
    assert rows["groq/llama"]["reopen_at"] == NOW - 10 + 300
    assert rows["groq/llama"]["retry_after_seconds"] == 290
    assert plan["verdict"] == "degraded"
    assert plan["probe_order"] == []


def test_thin_sample_never_opens_on_statistics():
    thin = entry(ledger={"recent": {"attempts": 3, "successes": 0},
                         "last_failure_at": NOW - 1},
                 consecutive_failures=3)
    plan = plan_circuit_breakers([thin], now=NOW)
    row = plan["providers"][0]
    assert row["state"] == "closed"
    assert "thin_sample" in row["flags"]
    assert plan["verdict"] == "ok"


def test_unknown_state_open_for_safety_but_flagged():
    plan = plan_circuit_breakers([entry(), healthy()], now=NOW)
    row = by_id(plan)["groq/llama"]
    assert row["state"] == "open" and row["unknown"] is True
    assert "unknown_state" in row["reasons"]
    assert row["shed_to"] == ["openrouter/free"]


def test_cooldown_open_then_half_open_one_probe_proven_free_only():
    cooling = entry(cooldown={"until": NOW + 120, "failures": 2},
                    ledger={"requests": 50, "successes": 50, "failures": 0})
    expired = entry("mistral/small", cooldown={"until": NOW - 5, "failures": 1},
                    ledger={"requests": 50, "successes": 40, "failures": 10,
                            "last_success_at": NOW - 1000,
                            "last_failure_at": NOW - 400})
    unproven = entry("paid/model", proven_free=False,
                     cooldown={"until": NOW - 5, "failures": 1},
                     ledger={"requests": 50, "successes": 40, "failures": 10})
    plan = plan_circuit_breakers([cooling, expired, unproven, healthy()], now=NOW)
    rows = by_id(plan)
    assert rows["groq/llama"]["state"] == "open"
    assert rows["groq/llama"]["reopen_at"] == NOW + 120
    assert rows["mistral/small"]["state"] == "half_open"
    assert rows["mistral/small"]["probe_count"] == 1
    assert rows["paid/model"]["state"] == "half_open"
    assert rows["paid/model"]["probe_allowed"] is False
    assert rows["paid/model"]["probe_count"] == 0
    assert "probe_blocked_not_proven_free" in rows["paid/model"]["flags"]
    assert plan["probe_order"] == ["mistral/small"]


def test_probe_order_earliest_reopen_then_error_rate():
    def tripped(ident, failures, last_failure):
        return entry(ident, ledger={
            "recent": {"attempts": 20, "failures": failures},
            "last_success_at": NOW - 5000, "last_failure_at": last_failure})
    plan = plan_circuit_breakers([
        tripped("b/model", 12, NOW - 1000),   # reopened earlier, worse rate
        tripped("a/model", 18, NOW - 2000),   # reopened earliest
        tripped("c/model", 11, NOW - 1000),
    ], now=NOW)
    assert all(r["state"] == "half_open" for r in plan["providers"])
    assert plan["probe_order"] == ["a/model", "c/model", "b/model"]
    assert plan["verdict"] == "all_open"


def test_all_open_and_empty_verdicts():
    bad = entry(ledger={"recent": {"attempts": 20, "successes": 0},
                        "last_failure_at": NOW})
    plan = plan_circuit_breakers([bad, entry("x/y")], now=NOW)
    assert plan["verdict"] == "all_open"
    assert plan["shed_targets"] == []
    assert all(r["shed_to"] == [] for r in plan["providers"])
    empty = plan_circuit_breakers({"providers": []}, now=NOW)
    assert empty["verdict"] == "empty" and empty["counts"]["total"] == 0
    assert plan_circuit_breakers(None, now=NOW)["verdict"] == "empty"
    assert plan_circuit_breakers("junk", now=NOW)["verdict"] == "empty"


def test_shed_never_to_open_half_open_or_unproven():
    bad = entry(fallbacks=["paid/model", "mistral/small", "openrouter/free"],
                ledger={"recent": {"attempts": 20, "successes": 0},
                        "last_failure_at": NOW})
    paid = entry("paid/model", proven_free=False,
                 ledger={"requests": 10, "successes": 10, "failures": 0})
    half = entry("mistral/small", cooldown={"until": NOW - 1, "failures": 1},
                 ledger={"requests": 10, "successes": 9, "failures": 1})
    plan = plan_circuit_breakers([bad, paid, half, healthy()], now=NOW)
    assert by_id(plan)["groq/llama"]["shed_to"] == ["openrouter/free"]


def test_heartbeat_down_opens_degraded_only_flags():
    down = entry(heartbeat={"status": "down", "ts": NOW - 5},
                 ledger={"requests": 100, "successes": 100, "failures": 0,
                         "last_success_at": NOW - 60})
    degraded = entry("mistral/small", heartbeat={"status": "degraded"},
                     ledger={"requests": 100, "successes": 100, "failures": 0,
                             "last_success_at": NOW - 60})
    plan = plan_circuit_breakers([down, degraded, healthy()], now=NOW)
    rows = by_id(plan)
    assert rows["groq/llama"]["state"] == "open"
    assert "heartbeat_down" in rows["groq/llama"]["reasons"]
    assert rows["mistral/small"]["state"] == "closed"
    assert "heartbeat_degraded" in rows["mistral/small"]["flags"]


def test_stale_success_trips_only_with_failures_and_samples():
    stale = entry(ledger={"requests": 100, "successes": 90, "failures": 10,
                          "recent": {"attempts": 20, "successes": 18},
                          "last_success_at": NOW - 5000,
                          "last_failure_at": NOW - 10})
    idle = entry("mistral/small",
                 ledger={"requests": 100, "successes": 100, "failures": 0,
                         "last_success_at": NOW - 99999})
    plan = plan_circuit_breakers([stale, idle], now=NOW)
    rows = by_id(plan)
    assert rows["groq/llama"]["state"] == "open"
    assert rows["groq/llama"]["reasons"] == ["stale_success"]
    assert rows["mistral/small"]["state"] == "closed"


def test_hostile_nan_inf_bool_negative_counts_are_unknown_not_healthy():
    for bad_value in (math.nan, math.inf, True, -5, "20", None):
        row = plan_circuit_breakers([entry(ledger={
            "recent": {"attempts": bad_value, "successes": 0}})], now=NOW
        )["providers"][0]
        assert row["state"] == "open" and row["unknown"] is True, bad_value
        assert row["error_rate"] is None


def test_future_timestamps_clamped_and_flagged_huge_cooldown_capped():
    future = entry(ledger={"requests": 100, "successes": 100, "failures": 0,
                           "last_success_at": NOW + 10**9},
                   cooldown={"until": NOW + 10**12, "failures": 1})
    row = plan_circuit_breakers([future], now=NOW)["providers"][0]
    assert row["last_success_age_seconds"] == 0
    assert "future_timestamp" in row["flags"]
    assert "cooldown_capped" in row["flags"]
    assert row["reopen_at"] == NOW + 3600


def test_huge_and_inconsistent_counts_capped():
    huge = entry(ledger={"recent": {"attempts": 10**30, "successes": 10**30}})
    row = plan_circuit_breakers([huge], now=NOW)["providers"][0]
    assert row["attempts"] == 1e12 and row["state"] == "closed"
    inconsistent = entry(ledger={"recent": {"attempts": 10, "successes": 99}})
    row = plan_circuit_breakers([inconsistent], now=NOW)["providers"][0]
    assert row["failures"] == 0
    assert "inconsistent_counts" in row["flags"]


def test_ids_and_counts_only_no_error_text_echoed():
    secret = entry(ledger={"recent": {"attempts": 20, "successes": 0},
                           "last_failure_at": NOW},
                   last_error="Bearer hunter2 exploded", api_key="hunter2")
    plan = plan_circuit_breakers([secret], now=NOW)
    assert "hunter2" not in json.dumps(plan)


def test_duplicates_ignored_and_mapping_snapshot():
    plan = plan_circuit_breakers(
        {"groq/llama": healthy("groq/llama"), "openrouter/free": healthy()},
        now=NOW)
    assert plan["counts"]["total"] == 2
    dup = plan_circuit_breakers([healthy(), healthy()], now=NOW)
    assert dup["counts"]["total"] == 1 and dup["duplicates_ignored"] == 1


def test_invalid_now_and_config_raise():
    with pytest.raises(ValueError):
        plan_circuit_breakers([], now=math.nan)
    with pytest.raises(ValueError):
        plan_circuit_breakers([], now=NOW, config={"error_rate_threshold": 2})
    with pytest.raises(ValueError):
        plan_circuit_breakers([], now=NOW, config={"nope": 1})


def test_cli_stdin_and_rejects_nan_constant(capsys, monkeypatch):
    import io
    payload = json.dumps({"providers": [healthy()]})
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    assert main(["--now", str(NOW)]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "ok"
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"providers": NaN}'))
    assert main(["--now", str(NOW)]) == 2


def test_cli_module_invocation(tmp_path):
    snap = tmp_path / "snap.json"
    snap.write_text(json.dumps([healthy()]))
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.circuit_breaker_flow",
         str(snap), "--now", str(NOW)],
        cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["counts"]["closed"] == 1
