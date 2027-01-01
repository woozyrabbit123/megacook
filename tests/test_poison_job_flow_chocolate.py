"""Poison-job flow: cross-worker failures quarantine, single-worker blame."""
import copy
import json
import subprocess
import sys

import pytest

from megacook.poison_job_flow import main, poison_report

NOW = 1_800_000_000.0


def fail(job, worker, model="m1", **kw):
    return {"job_id": job, "worker_id": worker, "model_id": model,
            "outcome": "failed", **kw}


def ok(job, worker, model="m1", **kw):
    return {"job_id": job, "worker_id": worker, "model_id": model,
            "outcome": "succeeded", **kw}


def poison_attempts(job="j1"):
    return [fail(job, "w1", "m1"), fail(job, "w2", "m2"),
            fail(job, "w3", "m1"), fail(job, "w2", "m2")]


def ids(entries):
    return [e["job_id"] for e in entries]


# ------------------------------------------------------------- quarantine
def test_cross_worker_cross_model_failures_quarantined():
    r = poison_report(poison_attempts(), now=NOW)
    assert ids(r["quarantine_order"]) == ["j1"]
    e = r["quarantine_order"][0]
    assert e["rank"] == 1 and e["failures"] == 4
    assert e["distinct_workers"] == 3 and e["distinct_models"] == 2
    assert e["worker_ids"] == ["w1", "w2", "w3"]
    assert e["model_ids"] == ["m1", "m2"]
    assert r["summary"]["quarantine"] == 1


def test_single_worker_failures_blame_worker_not_job():
    attempts = [fail("j1", "w1", "m1"), fail("j1", "w1", "m2"),
                fail("j1", "w1", "m1"), fail("j1", "w1", "m2"),
                fail("j1", "w1", "m1")]
    r = poison_report(attempts, now=NOW)
    assert r["quarantine_order"] == []
    assert ids(r["worker_blamed_jobs"]) == ["j1"]
    assert r["worker_blamed_jobs"][0]["blamed_worker_id"] == "w1"
    assert [w["worker_id"] for w in r["suspect_workers"]] == ["w1"]
    assert r["suspect_workers"][0]["blamed_job_ids"] == ["j1"]
    assert r["suspect_workers"][0]["blamed_failures"] == 5


def test_two_workers_below_threshold_is_watch_not_quarantine():
    attempts = [fail("j1", "w1", "m1"), fail("j1", "w2", "m2"),
                fail("j1", "w1", "m2"), fail("j1", "w2", "m1")]
    r = poison_report(attempts, now=NOW)
    assert r["quarantine_order"] == []
    assert ids(r["watch"]) == ["j1"]


def test_single_model_across_workers_not_quarantined_by_default():
    attempts = [fail("j1", w, "m1") for w in ("w1", "w2", "w3", "w4")]
    r = poison_report(attempts, now=NOW)
    assert r["quarantine_order"] == []
    assert ids(r["watch"]) == ["j1"]
    # operator may relax the model dimension explicitly
    r2 = poison_report(attempts, now=NOW, min_distinct_models=1)
    assert ids(r2["quarantine_order"]) == ["j1"]


def test_missing_model_ids_do_not_count_as_distinct_models():
    attempts = [{"job_id": "j1", "worker_id": w, "outcome": "failed"}
                for w in ("w1", "w2", "w3")]
    r = poison_report(attempts, now=NOW)
    assert r["quarantine_order"] == []
    assert r["watch"][0]["distinct_models"] == 0


def test_min_failures_gate():
    attempts = [fail("j1", "w1", "m1"), fail("j1", "w2", "m2"),
                fail("j1", "w3", "m1")]
    assert ids(poison_report(attempts, now=NOW)["quarantine_order"]) == ["j1"]
    r = poison_report(attempts, now=NOW, min_failures=4)
    assert r["quarantine_order"] == [] and ids(r["watch"]) == ["j1"]


def test_quarantine_order_most_distinct_workers_first_then_id():
    attempts = (poison_attempts("jb") + poison_attempts("ja") +
                [fail("jc", w, "m%d" % (i % 2)) for i, w in
                 enumerate(("w1", "w2", "w3", "w4", "w5"))])
    r = poison_report(attempts, now=NOW)
    assert ids(r["quarantine_order"]) == ["jc", "ja", "jb"]
    assert [e["rank"] for e in r["quarantine_order"]] == [1, 2, 3]


def test_success_after_failures_recovers_job():
    r = poison_report(poison_attempts() + [ok("j1", "w9", "m1")], now=NOW)
    assert r["quarantine_order"] == []
    assert ids(r["recovered"]) == ["j1"]


def test_success_before_later_cross_worker_failures_still_poison():
    r = poison_report([ok("j1", "w9")] + poison_attempts(), now=NOW)
    assert ids(r["quarantine_order"]) == ["j1"]
    assert r["quarantine_order"][0]["successes"] == 1


def test_outcome_synonyms_and_case():
    attempts = [{"job_id": "j1", "worker_id": w, "model_id": m,
                 "outcome": o} for w, m, o in
                (("w1", "m1", "ERROR"), ("w2", "m2", "timeout"),
                 ("w3", "m1", "crashed"))]
    assert ids(poison_report(attempts, now=NOW)["quarantine_order"]) == ["j1"]


# ------------------------------------------------------------- live leases
def test_live_leased_poison_job_deferred_never_quarantined():
    jobs = [{"job_id": "j1", "state": "leased",
             "lease_until_ts": NOW + 600}]
    r = poison_report(poison_attempts(), jobs, now=NOW)
    assert r["quarantine_order"] == []
    assert ids(r["deferred_live_lease"]) == ["j1"]
    assert r["deferred_live_lease"][0]["would_quarantine"] is True


def test_expired_lease_is_quarantine_eligible():
    jobs = [{"job_id": "j1", "state": "leased",
             "lease_until_ts": NOW - 1}]
    r = poison_report(poison_attempts(), jobs, now=NOW)
    assert ids(r["quarantine_order"]) == ["j1"]
    assert r["deferred_live_lease"] == []


def test_leased_without_lease_time_fails_closed():
    jobs = [{"job_id": "j1", "state": "leased"}]
    r = poison_report(poison_attempts(), jobs, now=NOW)
    assert r["quarantine_order"] == []
    assert ids(r["deferred_live_lease"]) == ["j1"]


def test_nested_lease_and_iso_lease_until():
    jobs = [{"job_id": "j1", "state": "leased",
             "lease": {"lease_until": "2027-01-01T00:00:00+00:00"}}]
    # NOW is 2027-01-15ish, so that lease is expired
    assert NOW > 1798761600
    r = poison_report(poison_attempts(), jobs, now=NOW)
    assert ids(r["quarantine_order"]) == ["j1"]
    jobs[0]["lease"]["lease_until"] = "2028-01-01T00:00:00Z"
    r = poison_report(poison_attempts(), jobs, now=NOW)
    assert ids(r["deferred_live_lease"]) == ["j1"]


def test_done_job_never_quarantined():
    jobs = [{"job_id": "j1", "state": "done"}]
    r = poison_report(poison_attempts(), jobs, now=NOW)
    assert r["quarantine_order"] == []
    assert ids(r["recovered"]) == ["j1"]


# ------------------------------------------------------------- release
def test_release_order_recovered_then_worker_blamed_then_no_evidence():
    attempts = (poison_attempts("keep") +
                poison_attempts("rec") + [ok("rec", "w9")] +
                [fail("blamed", "w1", "m1")] * 4)
    jobs = [{"job_id": j, "state": "pending", "quarantined": True}
            for j in ("keep", "rec", "blamed", "ghost")]
    r = poison_report(attempts, jobs, now=NOW)
    assert ids(r["quarantine_order"]) == []  # keep already quarantined
    assert ids(r["already_quarantined"]) == ["keep"]
    assert ids(r["release_order"]) == ["rec", "blamed", "ghost"]
    assert [e["rank"] for e in r["release_order"]] == [1, 2, 3]
    reasons = {e["job_id"]: e["reason"] for e in r["release_order"]}
    assert reasons == {"rec": "succeeded_after_failures",
                       "blamed": "single_worker_failures",
                       "ghost": "no_failure_evidence"}


def test_quarantined_live_leased_release_deferred():
    attempts = poison_attempts("j1") + [ok("j1", "w9")]
    jobs = [{"job_id": "j1", "state": "leased", "quarantined": True,
             "lease_until_ts": NOW + 60}]
    r = poison_report(attempts, jobs, now=NOW)
    assert r["release_order"] == []
    assert ids(r["deferred_live_lease"]) == ["j1"]
    assert r["deferred_live_lease"][0]["would_release"] is True


def test_unquarantined_healthy_job_in_no_action_list():
    r = poison_report([ok("j1", "w1")], now=NOW)
    for key in ("quarantine_order", "release_order", "watch",
                "worker_blamed_jobs", "recovered", "deferred_live_lease"):
        assert r[key] == [], key
    assert r["summary"]["healthy"] == 1


# ------------------------------------------------------------- workers
def test_suspect_worker_across_multiple_blamed_jobs():
    attempts = []
    for job in ("j1", "j2"):
        attempts += [fail(job, "bad", "m1")] * 3
    attempts += poison_attempts("j3")
    r = poison_report(attempts, now=NOW)
    assert [w["worker_id"] for w in r["suspect_workers"]] == ["bad"]
    w = r["suspect_workers"][0]
    assert w["blamed_job_ids"] == ["j1", "j2"]
    assert w["blamed_failures"] == 6
    assert ids(r["quarantine_order"]) == ["j3"]


def test_worker_failing_jobs_that_succeed_elsewhere_is_suspect():
    attempts = []
    for job in ("j1", "j2", "j3"):
        attempts += [fail(job, "bad", "m1"), ok(job, "good", "m1")]
    r = poison_report(attempts, now=NOW)
    assert [w["worker_id"] for w in r["suspect_workers"]] == ["bad"]
    assert r["suspect_workers"][0]["exonerated_job_ids"] == ["j1", "j2", "j3"]
    assert r["quarantine_order"] == []


# ------------------------------------------------------------- corrupt / safety
def test_corrupt_rows_counted_not_crashed_and_accounting_holds():
    attempts = poison_attempts() + [
        "nope", {"job_id": "", "worker_id": "w1", "outcome": "failed"},
        {"job_id": "jx", "outcome": "failed"},                      # no worker
        {"job_id": "jx", "worker_id": "w1", "outcome": "pending"},  # not outcome
        {"job_id": "jx", "worker_id": "w1", "outcome": "failed",
         "ts": "2027-01-01T00:00:00"},                              # naive ts
        {"job_id": "jx", "worker_id": "w\x01", "outcome": "failed"},
        fail("jx", "w1", "m1", attempt_id="a1"),
        fail("jx", "w2", "m2", attempt_id="a1"),                     # dup attempt
    ]
    jobs = [{"job_id": "j1", "state": "pending"},
            {"job_id": "j1", "state": "pending"},                    # dup job
            {"job_id": "jy", "state": "weird"},
            42]
    r = poison_report(attempts, jobs, now=NOW)
    s = r["summary"]
    assert s["attempt_rows"] == len(attempts)
    assert s["valid_attempts"] + s["corrupt_attempt_rows"] == len(attempts)
    assert s["corrupt_attempt_rows"] == 7
    assert s["job_rows"] == 4 and s["corrupt_job_rows"] == 3
    assert ids(r["quarantine_order"]) == ["j1"]


def test_ids_and_counts_only_no_payload_leak():
    attempts = [dict(a, prompt="SECRET PROMPT", error="SECRET ERROR",
                     result="SECRET RESULT") for a in poison_attempts()]
    jobs = [{"job_id": "j1", "state": "pending", "prompt": "SECRET PROMPT"}]
    blob = json.dumps(poison_report(attempts, jobs, now=NOW))
    assert "SECRET" not in blob


def test_inputs_not_mutated():
    attempts, jobs = poison_attempts(), [{"job_id": "j1", "state": "pending"}]
    snapshot = copy.deepcopy((attempts, jobs))
    poison_report(attempts, jobs, now=NOW)
    assert (attempts, jobs) == snapshot


def test_future_attempt_beyond_skew_is_corrupt():
    attempts = poison_attempts() + [ok("j1", "w9", ts=NOW + 10_000)]
    r = poison_report(attempts, now=NOW)
    assert r["summary"]["corrupt_attempt_rows"] == 1
    assert ids(r["quarantine_order"]) == ["j1"]  # future success ignored


def test_window_excludes_stale_evidence():
    old = [dict(a, ts=NOW - 100_000) for a in poison_attempts()]
    r = poison_report(old, now=NOW, window_seconds=3600)
    assert r["quarantine_order"] == []
    assert r["summary"]["stale_attempts"] == 4
    r2 = poison_report(old, now=NOW)  # no window: evidence stands
    assert ids(r2["quarantine_order"]) == ["j1"]


def test_config_validation():
    for kw in ({"min_distinct_workers": 1}, {"min_distinct_workers": 0},
               {"min_failures": 1}, {"min_distinct_models": 0},
               {"min_failures": True}, {"window_seconds": -5},
               {"now": float("nan")}):
        with pytest.raises(ValueError):
            poison_report([], now=kw.pop("now", NOW), **kw)
    with pytest.raises(ValueError):
        poison_report("not-a-list", now=NOW)
    with pytest.raises(ValueError):
        poison_report([], jobs="nope", now=NOW)


def test_empty_input():
    r = poison_report([], now=NOW)
    assert r["summary"]["jobs_considered"] == 0
    assert r["quarantine_order"] == [] and r["release_order"] == []


def test_deterministic_regardless_of_job_row_order():
    attempts = poison_attempts("jb") + poison_attempts("ja")
    jobs = [{"job_id": j, "state": "pending"} for j in ("ja", "jb")]
    a = poison_report(attempts, jobs, now=NOW)
    b = poison_report(attempts, list(reversed(jobs)), now=NOW)
    assert a == b


# ------------------------------------------------------------- CLI
def test_cli_json_stdin(capsys, monkeypatch):
    payload = {"attempts": poison_attempts(),
               "jobs": [{"job_id": "j1", "state": "pending"}]}
    monkeypatch.setattr(sys, "stdin",
                        type("S", (), {"read": lambda self, n=-1: json.dumps(payload)})())
    assert main(["--json", "--now", str(NOW)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert ids(out["quarantine_order"]) == ["j1"]


def test_cli_bare_list_and_text_mode(tmp_path, capsys):
    path = tmp_path / "attempts.json"
    path.write_text(json.dumps(poison_attempts()))
    assert main([str(path), "--now", str(NOW)]) == 0
    text = capsys.readouterr().out
    assert "quarantine" in text and "j1" in text


def test_cli_invalid_input_exit_2_no_echo(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text("{SECRET not json")
    assert main(["--json", str(path)]) == 2
    captured = capsys.readouterr()
    assert "SECRET" not in captured.out + captured.err


def test_cli_module_entrypoint(tmp_path):
    path = tmp_path / "in.json"
    path.write_text(json.dumps({"attempts": poison_attempts()}))
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.poison_job_flow", "--json",
         "--now", str(NOW), str(path)],
        capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert ids(json.loads(proc.stdout)["quarantine_order"]) == ["j1"]


def test_whitespace_alias_ids_and_contradictory_quarantine_are_corrupt():
    attempts = poison_attempts() + [fail(" j1", "w9", "m1"),
                                    fail("j1", "w9 ", "m1")]
    jobs = [{"job_id": "j2", "state": "quarantined", "quarantined": False}]
    r = poison_report(attempts, jobs, now=NOW)
    assert r["summary"]["corrupt_attempt_rows"] == 2
    assert r["summary"]["corrupt_job_rows"] == 1
    assert ids(r["quarantine_order"]) == ["j1"]
