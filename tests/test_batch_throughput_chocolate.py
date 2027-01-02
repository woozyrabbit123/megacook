"""Offline batch throughput / ETA / bottleneck / stall accounting.

Composes batch manifests (megacook.batch) with store provider-ledger
history (megacook.store.Store.provider_ledger shape).  Read-only: nothing
executes, prompts/answers/errors are never echoed.
"""
import json
import math

import pytest

from megacook import batch
from megacook.batch_throughput import (
    batch_throughput_report,
    format_throughput_report,
)

NOW = 1_800_000_000.0
SECRET = "PROMPT-SECRET-XYZ"


def manifest(**over):
    m = {
        "version": 1,
        "kind": "run",
        "status": "running",
        "created_at": NOW - 3600,
        "order": [f"job-{i}" for i in range(10)],
        "results": {
            **{f"job-{i}": {"status": "ok", "model": "fast/free-1",
                             "result": SECRET} for i in range(4)},
            **{f"job-{i}": {"status": "ok", "model": "slow/free-2",
                             "result": SECRET} for i in range(4, 6)},
            **{f"job-{i}": {"status": "error", "model": "slow/free-2",
                             "result": None, "error": SECRET}
               for i in range(6, 8)},
        },
        "calls_made": 8,
        "max_calls": 100,
    }
    m.update(over)
    return m


LEDGER = {
    "fast": {"requests": 100, "successes": 95, "success_rate": 0.95,
             "rate_limit_rate": 0.0, "mean_latency_seconds": 2.0,
             "last_request_at": NOW - 10, "last_success_at": NOW - 10},
    "slow": {"requests": 50, "successes": 25, "success_rate": 0.5,
             "rate_limit_rate": 0.2, "mean_latency_seconds": 10.0,
             "last_request_at": NOW - 20, "last_success_at": NOW - 30},
}


def test_throughput_eta_and_progress_from_manifest_history():
    r = batch_throughput_report(manifest(), provider_ledger=LEDGER,
                                now=NOW, concurrency=2)
    assert r["ok"] is True and r["executes_nothing"] is True
    assert (r["total_jobs"], r["completed"], r["errors"], r["pending"]) == (10, 6, 2, 2)
    assert r["progress_fraction"] == pytest.approx(0.8)
    assert r["elapsed_seconds"] == pytest.approx(3600)
    assert r["completed_per_hour"] == pytest.approx(6.0)
    assert r["attempted_per_hour"] == pytest.approx(8.0)
    assert r["calls_per_hour"] == pytest.approx(8.0)
    # Observed rate: 2 pending at 8 jobs/hour -> 900s.
    assert r["eta_seconds"] == pytest.approx(900)
    assert r["eta_at"] == pytest.approx(NOW + 900)
    assert r["eta_basis"] == "observed_throughput"
    # Latency model: request-weighted mean (100*2+50*10)/150, /concurrency.
    assert r["eta_seconds_latency_model"] == pytest.approx(2 * (700 / 150) / 2)
    assert r["pending_positions"] == [8, 9]
    assert r["stalled"] is False and r["verdict"] == "on_track"


def test_bottleneck_provider_and_model():
    r = batch_throughput_report(manifest(), provider_ledger=LEDGER, now=NOW)
    b = r["bottleneck_provider"]
    assert b["provider"] == "slow"
    # expected seconds per success: 10 / 0.5 * (1 + 0.2) = 24
    assert b["expected_seconds_per_success"] == pytest.approx(24.0)
    assert [p["provider"] for p in r["providers"]] == ["slow", "fast"]
    bm = r["bottleneck_model"]
    assert bm["model"] == "slow/free-2" and bm["errors"] == 2
    assert bm["error_rate"] == pytest.approx(0.5)
    models = {m["model"]: m for m in r["models"]}
    assert models["fast/free-1"]["completed"] == 4
    assert models["slow/free-2"]["attempted"] == 4


def test_prompts_answers_and_errors_never_echoed():
    r = batch_throughput_report(manifest(), provider_ledger=LEDGER, now=NOW)
    assert SECRET not in json.dumps(r)
    assert SECRET not in format_throughput_report(r)
    assert "job-8" not in json.dumps(r)  # positions, not raw job ids


def test_stalled_when_pending_and_no_recent_activity():
    ledger = {"fast": dict(LEDGER["fast"], last_request_at=NOW - 10000,
                           last_success_at=NOW - 10000)}
    r = batch_throughput_report(manifest(), provider_ledger=ledger, now=NOW,
                                stall_after_seconds=900)
    assert r["stalled"] is True and r["verdict"] == "stalled"
    assert "no_recent_activity" in r["flags"]
    assert r["seconds_since_activity"] == pytest.approx(10000)


def test_stalled_no_progress_without_any_ledger():
    r = batch_throughput_report(manifest(results={}, calls_made=0), now=NOW,
                                stall_after_seconds=900)
    assert r["stalled"] is True and "no_progress" in r["flags"]
    assert r["eta_seconds"] is None  # no rate evidence: fail closed


def test_paused_batch_is_blocked_not_stalled_and_budget_shortfall():
    r = batch_throughput_report(
        manifest(status="paused", pause_reason="quota_exhausted",
                 max_calls=9, calls_made=8),
        provider_ledger=LEDGER, now=NOW)
    assert r["stalled"] is False and r["verdict"] == "blocked"
    assert r["pause_reason"] == "quota_exhausted"
    assert r["calls_remaining"] == 1
    assert r["call_budget_shortfall"] == 1  # 2 pending, 1 call left
    assert "call_budget_shortfall" in r["flags"]


def test_complete_and_empty_batches():
    done = manifest(status="complete",
                    results={f"job-{i}": {"status": "ok", "model": "fast/free-1",
                                           "result": "x"} for i in range(10)})
    r = batch_throughput_report(done, now=NOW)
    assert r["verdict"] == "complete" and r["pending"] == 0
    assert r["eta_seconds"] == 0
    empty = batch_throughput_report(
        {"version": 1, "status": "running", "order": [], "results": {}},
        now=NOW)
    assert empty["verdict"] == "empty" and empty["total_jobs"] == 0
    assert empty["eta_seconds"] is None and empty["stalled"] is False
    # Corrupt-blocked jobs never finish: no fake ETA 0 / on_track.
    blocked = manifest(results={
        f"job-{i}": {"status": "ok", "model": "fast/free-1"}
        for i in range(9)} | {"job-9": {"status": "weird"}})
    r = batch_throughput_report(blocked, now=NOW)
    assert r["pending"] == 0 and r["corrupt_blocked"] == 1
    assert r["verdict"] == "blocked" and r["eta_seconds"] is None


def test_iso_created_at_and_latency_eta_fallback():
    m = manifest(created_at="2027-01-15T08:00:00+00:00", results={},
                 calls_made=0)
    # now == created_at: zero elapsed, so observed rate is unusable.
    import datetime
    now = datetime.datetime(2027, 1, 15, 8, 0,
                            tzinfo=datetime.timezone.utc).timestamp()
    r = batch_throughput_report(m, provider_ledger=LEDGER, now=now,
                                concurrency=5)
    assert r["elapsed_seconds"] == pytest.approx(0)
    assert r["attempted_per_hour"] is None
    assert r["eta_basis"] == "latency_model"
    assert r["eta_seconds"] == pytest.approx(10 * (700 / 150) / 5)


def test_corrupt_rows_counted_not_crashing():
    m = manifest(
        order=["a", "a", "b", "c", 42, None, "d"],
        results={
            "a": {"status": "ok", "model": "fast/free-1", "result": SECRET},
            "b": {"status": "weird", "model": "x y\nz", "result": SECRET},
            "c": "not-a-dict",
            "orphan": {"status": "ok", "model": "fast/free-1"},
            7: {"status": "ok"},
        },
        calls_made=float("nan"), max_calls=-5)
    ledger = {
        "fast": {"requests": float("inf"), "successes": -3,
                 "success_rate": 7.5, "rate_limit_rate": float("nan"),
                 "mean_latency_seconds": -1, "last_request_at": "junk"},
        "bad provider!": {"requests": 10, "mean_latency_seconds": 1},
        "slow": "not-a-dict",
    }
    r = batch_throughput_report(m, provider_ledger=ledger, now=NOW)
    assert r["total_jobs"] == 4  # a, b, c, d unique valid ids
    assert r["completed"] == 1 and r["pending"] == 1  # d
    assert r["corrupt_blocked"] == 2  # b (bad status), c (non-dict)
    assert r["duplicate_order_entries"] == 1
    assert r["corrupt_rows"] >= 6
    assert r["calls_made"] is None and r["max_calls"] is None
    assert SECRET not in json.dumps(r)
    assert all(math.isfinite(v) for v in
               [r["progress_fraction"]] if v is not None)
    # Corrupt ledger yields no trustworthy bottleneck.
    assert r["bottleneck_provider"] is None


def test_huge_inputs_capped():
    m = manifest(order=[f"j{i}" for i in range(300_000)], results={},
                 calls_made=10 ** 30)
    r = batch_throughput_report(m, now=NOW)
    assert r["total_jobs"] == 300_000
    assert r["truncated"] is True
    assert len(r["pending_positions"]) <= 50
    assert r["calls_made"] is None  # absurd count rejected, not trusted


def test_future_created_at_is_clock_anomaly_not_negative_rate():
    r = batch_throughput_report(manifest(created_at=NOW + 9999),
                                provider_ledger=LEDGER, now=NOW)
    assert r["elapsed_seconds"] is None
    assert "clock_anomaly" in r["flags"]
    assert r["attempted_per_hour"] is None


def test_invalid_operator_params_fail_closed():
    for kwargs in ({"stall_after_seconds": -1},
                   {"stall_after_seconds": float("nan")},
                   {"concurrency": 0}, {"concurrency": True},
                   {"concurrency": 10 ** 9}, {"now": "not-a-time"},
                   {"now": float("inf")}):
        with pytest.raises(ValueError):
            batch_throughput_report(manifest(), **kwargs)
    with pytest.raises(ValueError):
        batch_throughput_report()  # no source at all
    with pytest.raises(ValueError):
        batch_throughput_report(manifest(), state_dir="/tmp/x")  # ambiguous


def test_store_object_composition_and_source_errors_counted():
    class FakeStore:
        def provider_ledger(self):
            return LEDGER

        def usage_summary(self):
            return {"requests": 150, "successful": 120,
                    "total_tokens": 9999, "tokens_per_success": 83.3,
                    "by_model": {"fast/free-1": {"requests": 100}}}

        def rate_limit_summary(self):
            raise RuntimeError(SECRET)

    r = batch_throughput_report(manifest(), store=FakeStore(), now=NOW)
    assert r["bottleneck_provider"]["provider"] == "slow"
    assert r["store"]["total_tokens"] == 9999
    assert r["store"]["tokens_per_success"] == pytest.approx(83.3)
    assert r["source_errors"] == ["rate_limit_summary"]
    assert SECRET not in json.dumps(r)


def test_state_dir_roundtrip_is_read_only(tmp_path):
    inp = tmp_path / "in.jsonl"
    inp.write_text("".join(json.dumps({"id": i, "text": SECRET}) + "\n"
                           for i in range(4)))
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Say {text}")
    out = tmp_path / "out.jsonl"
    calls = []

    def client(text, task_id):
        calls.append(task_id)
        if len(calls) > 2:
            raise batch.BatchCallError(status=429, code="rate_limited",
                                       retry_after=10 ** 9)
        return "answer", "fast/free-1"

    summary = batch.run_records(inp, prompt, out, client, concurrency=1,
                                max_wait_seconds=0)
    assert summary["completed"] == 2
    state_dir = batch.default_state_dir(out)
    before = (state_dir / "manifest.json").read_bytes()
    r = batch_throughput_report(state_dir=state_dir,
                                provider_ledger=LEDGER, now=NOW)
    assert r["total_jobs"] == 4 and r["completed"] == 2 and r["pending"] == 2
    assert (state_dir / "manifest.json").read_bytes() == before
    assert SECRET not in json.dumps(r)
    text = format_throughput_report(r)
    assert "pending" in text and SECRET not in text
