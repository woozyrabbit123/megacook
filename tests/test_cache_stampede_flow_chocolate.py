"""Offline cache-stampede / coalescing planner (chocolate).

Plain-dict shapes only: cache entries ({key, expires}), queue jobs
({id, cache_key, submitter, state, created_ts}) and heartbeat peers
({node_id, peer_status, ts, seq}).  The planner executes nothing and
must only ever emit hashes and counts -- never prompt text, raw cache
keys, submitter names or job ids.
"""
import io
import json
import math

from megacook.cache_stampede_flow import main, plan_cache_stampede

NOW = 1_700_000_000.0
KEY = "a" * 64
KEY2 = "b" * 64


def job(jid, key=KEY, submitter="alice", created=NOW - 10, **kw):
    return {"id": jid, "cache_key": key, "submitter": submitter,
            "state": "pending", "created_ts": created, **kw}


def only_group(plan):
    assert len(plan["groups"]) == 1
    return plan["groups"][0]


# -- coalescing -----------------------------------------------------------

def test_duplicate_public_jobs_coalesce_onto_oldest_leader():
    plan = plan_cache_stampede(
        jobs=[job("j-new", submitter="bob", created=NOW - 1),
              job("j-old", submitter="alice", created=NOW - 100),
              job("j-mid", submitter="carol", created=NOW - 50)],
        now=NOW)
    g = only_group(plan)
    assert g["verdict"] == "elect_leader"
    assert g["job_count"] == 3 and g["waiter_count"] == 2
    assert g["computations_planned"] == 1
    assert g["computations_saved"] == 2
    assert plan["summary"]["leaders_elected"] == 1
    assert plan["summary"]["waiters_coalesced"] == 2
    assert plan["executes"] is False
    # leader is the oldest job, deterministically, whatever the input order
    again = plan_cache_stampede(
        jobs=[job("j-mid", created=NOW - 50), job("j-new", created=NOW - 1),
              job("j-old", created=NOW - 100)], now=NOW)
    assert again["groups"][0]["leader_job_hash"] == g["leader_job_hash"]


def test_fresh_entry_serves_everyone_no_leader():
    plan = plan_cache_stampede(
        jobs=[job("j1"), job("j2", submitter="bob")],
        entries=[{"key": KEY, "expires": NOW + 600}], now=NOW)
    g = only_group(plan)
    assert g["verdict"] == "serve_fresh" and g["entry_state"] == "fresh"
    assert g["leader_job_hash"] is None and g["serve_count"] == 2
    assert g["computations_planned"] == 0 and g["computations_saved"] == 2
    assert plan["refresh_schedule"] == []


def test_entries_may_be_a_mapping_like_the_persisted_cache():
    plan = plan_cache_stampede(
        jobs=[job("j1")], entries={KEY: {"expires": NOW + 600}}, now=NOW)
    assert only_group(plan)["verdict"] == "serve_fresh"


# -- stale-while-revalidate ----------------------------------------------

def test_stale_within_window_serves_stale_and_revalidates_once():
    plan = plan_cache_stampede(
        jobs=[job("j1"), job("j2", submitter="bob"), job("j3", submitter="c")],
        entries=[{"key": KEY, "expires": NOW - 30}],
        now=NOW, stale_window_seconds=300)
    g = only_group(plan)
    assert g["verdict"] == "stale_while_revalidate"
    assert g["entry_state"] == "stale" and g["serve_count"] == 3
    assert g["waiter_count"] == 0 and g["computations_planned"] == 1
    assert g["stale_age_seconds"] == 30.0
    assert len(plan["refresh_schedule"]) == 1


def test_stale_beyond_window_is_expired_and_elects_leader():
    plan = plan_cache_stampede(
        jobs=[job("j1"), job("j2")],
        entries=[{"key": KEY, "expires": NOW - 10_000}],
        now=NOW, stale_window_seconds=300)
    g = only_group(plan)
    assert g["verdict"] == "elect_leader" and g["entry_state"] == "expired"
    assert g["serve_count"] == 0 and g["waiter_count"] == 1


def test_fresh_but_near_expiry_refreshes_ahead():
    plan = plan_cache_stampede(
        jobs=[job("j1"), job("j2")],
        entries=[{"key": KEY, "expires": NOW + 10}],
        now=NOW, refresh_ahead_seconds=30, jitter_window_seconds=60)
    g = only_group(plan)
    assert g["verdict"] == "serve_fresh_refresh_ahead"
    assert g["serve_count"] == 2 and g["computations_planned"] == 1
    assert len(plan["refresh_schedule"]) == 1


# -- in-flight ------------------------------------------------------------

def test_expired_plus_inflight_waits_instead_of_duplicating():
    plan = plan_cache_stampede(
        jobs=[job("j1"), job("j2", submitter="bob")],
        entries=[{"key": KEY, "expires": NOW - 10_000}],
        inflight=[{"cache_key": KEY, "job_id": "running-1",
                   "started_ts": NOW - 5}],
        now=NOW)
    g = only_group(plan)
    assert g["verdict"] == "wait_inflight"
    assert g["leader_job_hash"] is None and g["waiter_count"] == 2
    assert g["computations_planned"] == 0 and g["computations_saved"] == 2
    assert plan["summary"]["inflight_waits"] == 2


def test_inflight_on_down_peer_is_abandoned_and_new_leader_elected():
    plan = plan_cache_stampede(
        jobs=[job("j1"), job("j2")],
        inflight=[{"cache_key": KEY, "job_id": "running-1",
                   "node_id": "node-dead", "started_ts": NOW - 5}],
        peers=[{"node_id": "node-dead", "peer_status": "down", "ts": NOW - 999},
               {"node_id": "node-live", "peer_status": "healthy", "ts": NOW}],
        now=NOW)
    g = only_group(plan)
    assert g["verdict"] == "elect_leader"
    assert "inflight_peer_down" in g["reasons"]
    # the new computation is suggested for the healthy peer only
    assert g["assigned_peer_hash"] is not None
    assert plan["peers"] == {"healthy": 1, "degraded": 0, "down": 1,
                             "unknown": 0, "invalid": 0}


def test_ancient_inflight_is_abandoned():
    plan = plan_cache_stampede(
        jobs=[job("j1")],
        inflight=[{"cache_key": KEY, "job_id": "r", "age_seconds": 99_999}],
        now=NOW, max_inflight_age_seconds=1800)
    g = only_group(plan)
    assert g["verdict"] == "elect_leader"
    assert "inflight_abandoned" in g["reasons"]


def test_no_healthy_peer_means_no_assignment_not_a_down_peer():
    plan = plan_cache_stampede(
        jobs=[job("j1")],
        peers=[{"node_id": "n1", "peer_status": "down", "ts": NOW - 999}],
        now=NOW)
    g = only_group(plan)
    assert g["assigned_peer_hash"] is None
    assert plan["summary"]["groups_without_available_peer"] == 1


# -- private isolation ------------------------------------------------------

def test_private_duplicates_across_submitters_never_coalesce():
    plan = plan_cache_stampede(
        jobs=[job("j1", submitter="alice", private=True),
              job("j2", submitter="bob", private=True),
              job("j3", submitter="alice", trust="private")],
        now=NOW)
    assert len(plan["groups"]) == 2
    by_count = sorted(plan["groups"], key=lambda g: g["job_count"])
    assert by_count[0]["job_count"] == 1 and by_count[0]["waiter_count"] == 0
    # alice's own two private duplicates may coalesce with each other
    assert by_count[1]["job_count"] == 2 and by_count[1]["waiter_count"] == 1
    assert all(g["scope"] == "private" for g in plan["groups"])
    assert plan["summary"]["leaders_elected"] == 2
    assert plan["summary"]["private_groups"] == 2


def test_private_entry_and_inflight_of_another_submitter_not_shared():
    plan = plan_cache_stampede(
        jobs=[job("j1", submitter="alice", private=True)],
        entries=[{"key": KEY, "expires": NOW + 600, "private": True,
                  "submitter": "bob"}],
        inflight=[{"cache_key": KEY, "job_id": "r", "private": True,
                   "submitter": "bob", "started_ts": NOW - 5}],
        now=NOW)
    g = only_group(plan)
    assert g["verdict"] == "elect_leader" and g["serve_count"] == 0
    assert g["entry_state"] == "missing"


def test_private_job_does_not_serve_public_entry_or_vice_versa():
    plan = plan_cache_stampede(
        jobs=[job("j1", submitter="alice", private=True), job("j2", key=KEY2)],
        entries=[{"key": KEY, "expires": NOW + 600},
                 {"key": KEY2, "expires": NOW + 600, "private": True,
                  "submitter": "alice"}],
        now=NOW)
    assert all(g["verdict"] == "elect_leader" for g in plan["groups"])


def test_private_job_without_submitter_is_isolated_singleton():
    plan = plan_cache_stampede(
        jobs=[{"id": "j1", "cache_key": KEY, "private": True,
               "state": "pending"},
              {"id": "j2", "cache_key": KEY, "private": True,
               "state": "pending"}],
        now=NOW)
    assert len(plan["groups"]) == 2
    assert all(g["waiter_count"] == 0 for g in plan["groups"])


# -- jittered refresh order -------------------------------------------------

def test_same_expiry_refreshes_are_jitter_spread_and_deterministic():
    keys = [f"{i:064x}" for i in range(40)]
    kwargs = dict(
        jobs=[job(f"j{i}", key=k) for i, k in enumerate(keys)],
        entries=[{"key": k, "expires": NOW + 20} for k in keys],
        now=NOW, refresh_ahead_seconds=30, jitter_window_seconds=60)
    plan = plan_cache_stampede(**kwargs)
    sched = plan["refresh_schedule"]
    assert len(sched) == 40
    delays = [s["delay_seconds"] for s in sched]
    assert delays == sorted(delays)
    assert len(set(delays)) >= 35  # expiries must not re-align into a stampede
    assert all(0 <= s["jitter_seconds"] <= 60 for s in sched)
    assert [s["rank"] for s in sched] == list(range(1, 41))
    assert plan_cache_stampede(**kwargs)["refresh_schedule"] == sched


# -- hostile input ----------------------------------------------------------

def test_empty_and_none_inputs_plan_to_nothing():
    for plan in (plan_cache_stampede(now=NOW),
                 plan_cache_stampede(jobs=[], entries=[], inflight=[],
                                     peers=[], now=NOW),
                 plan_cache_stampede({}, now=NOW),
                 plan_cache_stampede(None, now=NOW)):
        assert plan["groups"] == [] and plan["refresh_schedule"] == []
        assert plan["summary"]["jobs_planned"] == 0
        assert plan["summary"]["computations_saved"] == 0


def test_nan_and_inf_ages_never_count_as_fresh():
    plan = plan_cache_stampede(
        jobs=[job("j1", created=math.nan), job("j2", created=math.inf)],
        entries=[{"key": KEY, "expires": math.nan}],
        inflight=[{"cache_key": KEY, "job_id": "r", "age_seconds": math.nan}],
        now=NOW)
    g = only_group(plan)
    # NaN expiry is not fresh/stale; NaN-age inflight is not proof of death,
    # so wait rather than duplicate the computation (fail closed on spend).
    assert g["verdict"] == "wait_inflight" and g["serve_count"] == 0
    assert g["entry_state"] in ("expired", "invalid")
    assert plan["summary"]["invalid_ages"] >= 3
    json.dumps(plan, allow_nan=False)  # output is strict JSON


def test_nan_now_and_nan_config_fall_back_safely():
    plan = plan_cache_stampede(
        jobs=[job("j1")], entries=[{"key": KEY, "expires": NOW + 600}],
        now=math.nan, stale_window_seconds=math.nan,
        jitter_window_seconds=math.inf)
    g = only_group(plan)
    assert g["verdict"] == "elect_leader" and g["serve_count"] == 0
    assert plan["summary"]["invalid_config"] >= 2
    json.dumps(plan, allow_nan=False)


def test_entry_age_plus_ttl_and_bool_numbers():
    fresh = plan_cache_stampede(
        jobs=[job("j1")],
        entries=[{"key": KEY, "age_seconds": 10, "ttl_seconds": 300}], now=NOW)
    assert only_group(fresh)["verdict"] == "serve_fresh"
    booly = plan_cache_stampede(
        jobs=[job("j1", created=True)],
        entries=[{"key": KEY, "expires": True}], now=NOW)
    assert only_group(booly)["serve_count"] == 0


def test_skips_nonpending_keyless_and_duplicate_jobs():
    plan = plan_cache_stampede(
        jobs=[job("j1"), job("j1"), job("j2", state="leased"),
              {"id": "j3", "state": "pending"}, "junk", None,
              job("j4", key=KEY2)],
        now=NOW)
    s = plan["summary"]
    assert s["jobs_planned"] == 2 and s["duplicate_jobs"] == 1
    assert s["skipped_nonpending"] == 1 and s["invalid_jobs"] >= 3


def test_peer_status_derived_from_heartbeat_age_nan_is_down():
    plan = plan_cache_stampede(
        jobs=[job("j1")],
        peers=[{"node_id": "n1", "ts": NOW - 5, "seq": 3},
               {"node_id": "n2", "ts": math.nan, "seq": 1},
               {"node_id": "n3", "last_peer_ts": NOW - 10_000}],
        now=NOW)
    assert plan["peers"]["healthy"] == 1
    assert plan["peers"]["down"] == 2


# -- privacy of output / CLI ------------------------------------------------

def test_output_is_hashes_and_counts_only_no_prompt_or_names():
    plan = plan_cache_stampede(
        jobs=[job("job-secret-id", submitter="alice-secret",
                  prompt="TOP SECRET PROMPT TEXT"),
              job("job-2", submitter="bob-secret", prompt="more secret")],
        entries=[{"key": KEY, "expires": NOW - 5,
                  "value": {"body": {"choices": [{"message":
                                                   {"content": "cached!"}}]}}}],
        peers=[{"node_id": "node-secret", "peer_status": "healthy", "ts": NOW}],
        now=NOW)
    blob = json.dumps(plan)
    for secret in ("TOP SECRET", "more secret", "cached!", "alice-secret",
                   "bob-secret", "job-secret-id", "node-secret", KEY):
        assert secret not in blob


def test_cli_reads_stdin_json_and_prints_plan():
    payload = {"now": NOW,
               "jobs": [job("j1", prompt="secret"), job("j2")],
               "entries": [{"key": KEY, "expires": NOW - 10_000}]}
    out = io.StringIO()
    rc = main([], stdin=io.StringIO(json.dumps(payload)), stdout=out)
    assert rc == 0
    plan = json.loads(out.getvalue())
    assert plan["summary"]["waiters_coalesced"] == 1
    assert "secret" not in out.getvalue()


def test_cli_rejects_malformed_json_without_echoing_it():
    out, err = io.StringIO(), io.StringIO()
    rc = main([], stdin=io.StringIO("{not json SECRET"), stdout=out, stderr=err)
    assert rc == 2 and out.getvalue() == ""
    assert "SECRET" not in err.getvalue()


def test_cli_input_file_and_module_entrypoint(tmp_path):
    import subprocess
    import sys
    payload = {"now": NOW, "jobs": [job("j1")],
               "entries": [{"key": KEY, "expires": NOW + 600}]}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(payload))
    out = io.StringIO()
    assert main(["--input", str(path), "--pretty"], stdout=out) == 0
    assert json.loads(out.getvalue())["groups"][0]["verdict"] == "serve_fresh"
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.cache_stampede_flow"],
        input=json.dumps(payload), capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["summary"]["cache_hits"] == 1
