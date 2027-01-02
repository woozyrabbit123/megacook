"""Offline job SLA flow: batch manifest + store timings + queue state.

Ids only: prompt/result/answer/error text planted in inputs must never
appear in any output.  Live leases are respected (never in rescue order).
"""
import json
import sqlite3
import subprocess
import sys

import pytest

from megacook import job_sla
from megacook.job_sla import SlaError, assess

NOW = 1_700_000_000.0
SECRET = "SECRET-PROMPT-AND-ANSWER-TEXT"


def manifest(order, results=None, created=NOW - 100, **kw):
    m = {"version": 1, "kind": "run", "batch_id": "b1", "status": "running",
         "order": order, "results": results or {},
         "created_at": "2023-11-14T22:13:20+00:00", "calls_made": 0}
    # 2023-11-14T22:13:20Z == NOW; shift via kw created_at when needed
    m.update(kw)
    if created is not None and "created_at" not in kw:
        from datetime import datetime, timezone
        m["created_at"] = datetime.fromtimestamp(created, timezone.utc).isoformat()
    return m


def queue_job(jid, state="pending", created=NOW - 100, **kw):
    job = {"id": jid, "state": state, "created_ts": created, "attempts": 0,
           "max_attempts": 3, "lease": None, "result": None,
           "prompt": SECRET, "history": []}
    job.update(kw)
    return job


def by_id(report):
    return {str(j["id"]): j for j in report["jobs"]}


# ---------------------------------------------------------------- verdicts

def test_breached_at_risk_on_track_and_met():
    m = manifest(['"old"', '"warn"', '"fresh"', '"done"'],
                 results={'"done"': {"status": "ok", "result": SECRET}},
                 created=NOW - 10)
    # merged start is the earliest known: queue created_ts ages old/warn
    q = {"jobs": [queue_job("old", created=NOW - 5000),
                  queue_job("warn", created=NOW - 850),
                  queue_job("fresh", created=NOW - 10),
                  queue_job("done", state="done", created=NOW - 5000,
                            finished_at="2023-11-14T21:00:00Z",
                            result={"outcome": "done", "answer": SECRET,
                                    "duration_s": 60})]}
    r = assess(manifest=m, queue=q, now=NOW, sla_seconds=1000)
    jobs = by_id(r)
    assert jobs["old"]["verdict"] == "breached"
    assert jobs["old"]["elapsed_seconds"] == 5000
    assert jobs["warn"]["verdict"] == "at_risk"      # >= 80% of SLA
    assert jobs["fresh"]["verdict"] == "on_track"
    assert jobs["done"]["verdict"] == "met"          # 600s start->finish
    assert r["ok"] is False
    assert SECRET not in json.dumps(r)


def test_done_late_is_breached_and_done_without_end_is_unknown():
    q = {"jobs": [
        queue_job("late", state="done", created=NOW - 5000,
                  result={"outcome": "done", "duration_s": 2000,
                          "finished_at": "2023-11-14T22:13:20Z"}),
        queue_job("noend", state="done", created=NOW - 5000,
                  result={"outcome": "done", "answer": SECRET}),
    ]}
    r = assess(queue=q, now=NOW, sla_seconds=1000)
    jobs = by_id(r)
    assert jobs["late"]["verdict"] == "breached"
    assert jobs["late"]["elapsed_seconds"] == 5000
    # No finish time known: never fabricate elapsed from `now`.
    assert jobs["noend"]["verdict"] == "unknown"
    assert jobs["noend"]["elapsed_seconds"] is None
    assert SECRET not in json.dumps(r)


def test_failed_terminal_is_breached_but_not_rescuable():
    q = {"jobs": [queue_job("f", state="failed", created=NOW - 10,
                            result={"outcome": "failed", "error": SECRET})]}
    r = assess(queue=q, now=NOW, sla_seconds=1000)
    assert r["jobs"][0]["verdict"] == "breached"
    assert r["rescue_order"] == [] and r["run_order"] == []
    assert SECRET not in json.dumps(r)


def test_projected_breach_is_at_risk_before_deadline():
    # Half the SLA gone, but queue position ETA pushes finish past deadline.
    q = {"jobs": [queue_job(f"j{i}", created=NOW - 500) for i in range(4)]}
    timings = {"per_job": {}, "mean_latency_seconds": 200.0, "samples": 9}
    r = assess(queue=q, timings=timings, now=NOW, sla_seconds=1000,
               concurrency=1)
    jobs = by_id(r)
    assert jobs["j0"]["eta_seconds"] == 200
    assert jobs["j0"]["verdict"] == "on_track"       # 500+200 < 1000, <80%
    assert jobs["j3"]["eta_seconds"] == 800
    assert jobs["j3"]["verdict"] == "at_risk"        # 500+800 > 1000
    assert jobs["j3"]["slack_seconds"] == -300
    assert r["projected_finish_ts"] == NOW + 800
    assert r["mean_job_seconds"] == 200
    assert r["mean_source"] == "store_latency"


def test_concurrency_shrinks_eta():
    q = {"jobs": [queue_job(f"j{i}", created=NOW) for i in range(4)]}
    timings = {"per_job": {}, "mean_latency_seconds": 100.0, "samples": 1}
    r = assess(queue=q, timings=timings, now=NOW, sla_seconds=10000,
               concurrency=2)
    assert [j["eta_seconds"] for j in r["jobs"]] == [100, 100, 200, 200]


def test_no_timings_means_no_fabricated_eta():
    q = {"jobs": [queue_job("a", created=NOW - 10)]}
    r = assess(queue=q, now=NOW, sla_seconds=1000)
    assert r["jobs"][0]["eta_seconds"] is None
    assert r["jobs"][0]["verdict"] == "on_track"
    assert r["mean_job_seconds"] is None and r["mean_source"] == "none"
    assert r["projected_finish_ts"] is None


# ------------------------------------------------------------------- leases

def test_live_lease_respected_expired_lease_rescuable():
    live = queue_job("live", state="leased", created=NOW - 5000, attempts=1,
                     lease={"lease_id": "l-1", "node": "laptop",
                            "worker_id": "w1", "acquired_ts": NOW - 30,
                            "lease_until_ts": NOW + 90})
    dead = queue_job("dead", state="leased", created=NOW - 5000, attempts=1,
                     lease={"lease_id": "l-2", "node": "laptop",
                            "worker_id": "w2", "acquired_ts": NOW - 500,
                            "lease_until_ts": NOW - 1})
    pend = queue_job("pend", created=NOW - 5000)
    r = assess(queue={"jobs": [live, dead, pend]}, now=NOW, sla_seconds=1000)
    jobs = by_id(r)
    assert jobs["live"]["lease_live"] is True
    assert jobs["live"]["action"] == "wait_for_lease"
    assert jobs["live"]["verdict"] == "breached"     # verdict still honest
    assert "live" not in r["rescue_order"]
    assert "live" not in r["run_order"]
    assert r["held_by_live_lease"] == ["live"]
    assert jobs["dead"]["lease_live"] is False
    assert jobs["dead"]["state"] == "leased_expired"
    assert set(r["rescue_order"]) == {"dead", "pend"}


def test_rescue_order_most_urgent_first():
    q = {"jobs": [queue_job("mild", created=NOW - 900),
                  queue_job("worst", created=NOW - 9000),
                  queue_job("fine", created=NOW - 1)]}
    r = assess(queue=q, now=NOW, sla_seconds=1000)
    assert r["rescue_order"] == ["worst", "mild"]
    assert r["run_order"] == ["worst", "mild", "fine"]


def test_leased_with_unknown_expiry_is_held_not_rescued():
    job = queue_job("mystery", state="leased", created=NOW - 5000,
                    lease={"node": "laptop", "worker_id": "w1"})
    r = assess(queue={"jobs": [job]}, now=NOW, sla_seconds=1000)
    assert r["jobs"][0]["lease_live"] is True
    assert r["held_by_live_lease"] == ["mystery"]
    assert r["rescue_order"] == [] and r["run_order"] == []


def test_status_shape_queue_input():
    # remote_queue.QueueStore.status() shape: ISO strings, lease_node fields.
    q = {"ok": True, "counts": {"total": 1}, "active": [
             {"job_id": "a", "node": "laptop", "worker_id": "w1",
              "lease_until": "2023-11-14T22:15:20Z", "attempt": 1}],
         "jobs": [{"id": "a", "state": "leased", "attempts": 1,
                   "created_at": "2023-11-14T22:00:00Z",
                   "lease_node": "laptop",
                   "lease_until": "2023-11-14T22:15:20Z",
                   "last_error": SECRET}]}
    r = assess(queue=q, now=NOW, sla_seconds=3600)
    assert r["jobs"][0]["lease_live"] is True
    assert r["held_by_live_lease"] == ["a"]
    assert SECRET not in json.dumps(r)


# ------------------------------------------------------------------- merging

def test_manifest_only_ids_decoded_and_document_keys_kept():
    m = manifest(['"a"', "1", "doc.md#2"],
                 results={'"a"': {"status": "ok", "result": SECRET},
                          "1": {"status": "error", "error": SECRET}},
                 created=NOW - 100)
    timings = {"per_job": {'"a"': {"first_ts": NOW - 90, "last_ts": NOW - 30,
                                   "attempts": 1, "successes": 1}},
               "mean_latency_seconds": None, "samples": 0}
    r = assess(manifest=m, timings=timings, now=NOW, sla_seconds=1000)
    jobs = by_id(r)
    assert jobs["a"]["verdict"] == "met"
    assert jobs["a"]["elapsed_seconds"] == 70        # created -> last attempt
    assert jobs["1"]["id"] == 1 and jobs["1"]["verdict"] == "breached"
    assert jobs["doc.md#2"]["state"] == "pending"
    assert jobs["doc.md#2"]["source"] == "batch"
    assert SECRET not in json.dumps(r)


def test_batch_and_queue_same_job_merged_once():
    m = manifest(['"a"'], created=NOW - 100)
    q = {"jobs": [queue_job("a", created=NOW - 50),
                  queue_job("queue-only", created=NOW - 50)]}
    r = assess(manifest=m, queue=q, now=NOW, sla_seconds=1000)
    assert [j["id"] for j in r["jobs"]] == ["a", "queue-only"]
    assert r["jobs"][0]["source"] == "batch+queue"
    assert r["jobs"][0]["elapsed_seconds"] == 100    # earliest start wins
    assert r["counts"]["total"] == 2


def test_completed_durations_drive_mean():
    q = {"jobs": [
        queue_job("d1", state="done", created=NOW - 1000,
                  result={"outcome": "done", "duration_s": 100,
                          "finished_at": "2023-11-14T22:13:20Z"}),
        queue_job("d2", state="done", created=NOW - 1000,
                  result={"outcome": "done", "duration_s": 300,
                          "finished_at": "2023-11-14T22:13:20Z"}),
        queue_job("p", created=NOW)]}
    r = assess(queue=q, now=NOW, sla_seconds=10000)
    assert r["mean_job_seconds"] == 200              # median of 100, 300
    assert r["mean_source"] == "completed_jobs"
    assert by_id(r)["p"]["eta_seconds"] == 200


def test_clock_skew_clamped_and_flagged():
    q = {"jobs": [queue_job("future", created=NOW + 500)]}
    r = assess(queue=q, now=NOW, sla_seconds=1000)
    assert r["jobs"][0]["elapsed_seconds"] == 0
    assert r["jobs"][0]["clock_skew"] is True
    assert r["jobs"][0]["verdict"] == "on_track"


def test_unknown_start_pending_is_unknown_not_on_track():
    m = manifest(['"a"'], created=None, created_at=None)
    r = assess(manifest=m, now=NOW, sla_seconds=1000)
    assert r["jobs"][0]["verdict"] == "unknown"
    assert r["jobs"][0]["elapsed_seconds"] is None
    assert r["run_order"] == ["a"]                   # still runnable


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize("kw", [
    {"sla_seconds": 0}, {"sla_seconds": -1}, {"sla_seconds": float("nan")},
    {"sla_seconds": float("inf")}, {"sla_seconds": True},
    {"sla_seconds": 31 * 86400}, {"warn_fraction": 0},
    {"warn_fraction": 1.5}, {"concurrency": 0}, {"concurrency": 65},
    {"concurrency": True}, {"now": float("nan")}, {"now": "soon"},
])
def test_bad_parameters_fail_closed(kw):
    q = {"jobs": [queue_job("a")]}
    args = {"now": NOW, "sla_seconds": 1000}
    args.update(kw)
    with pytest.raises(SlaError):
        assess(queue=q, **args)


def test_no_input_and_malformed_inputs_fail_closed():
    with pytest.raises(SlaError):
        assess(now=NOW, sla_seconds=1000)
    with pytest.raises(SlaError):
        assess(manifest={"version": 2, "order": []}, now=NOW, sla_seconds=1)
    with pytest.raises(SlaError):
        assess(manifest=manifest(['"a"', '"a"']), now=NOW, sla_seconds=1)
    with pytest.raises(SlaError):
        assess(queue={"jobs": [queue_job("a"), queue_job("a")]},
               now=NOW, sla_seconds=1)
    with pytest.raises(SlaError):
        assess(queue={"jobs": [queue_job("a", state="weird")]},
               now=NOW, sla_seconds=1)
    with pytest.raises(SlaError):
        assess(queue={"jobs": [{"state": "pending", "prompt": SECRET}]},
               now=NOW, sla_seconds=1)
    with pytest.raises(SlaError):
        assess(manifest=manifest(['"a"'],
                                 results={'"a"': {"status": "maybe"}}),
               now=NOW, sla_seconds=1)
    with pytest.raises(SlaError):
        assess(queue={"jobs": [queue_job("a", created=float("nan"))]},
               now=NOW, sla_seconds=1)
    with pytest.raises(SlaError):
        assess(queue={"jobs": "nope"}, now=NOW, sla_seconds=1)


def test_planted_text_in_id_fields_is_bounded():
    job = queue_job("a", state="leased",
                    lease={"lease_until_ts": NOW + 10, "node": SECRET * 20,
                           "worker_id": "w\ninjected"})
    r = assess(queue={"jobs": [job]}, now=NOW, sla_seconds=1000)
    assert SECRET not in json.dumps(r)
    assert r["jobs"][0]["lease_node"] is None
    assert r["jobs"][0]["lease_worker_id"] is None


# -------------------------------------------------------------------- loaders

def write_json(path, obj):
    path.write_text(json.dumps(obj))
    return path


def test_loaders_and_store_timings(tmp_path):
    state = tmp_path / "batch-state"
    state.mkdir()
    write_json(state / "manifest.json",
               manifest(['"a"', '"b"'],
                        results={'"a"': {"status": "ok", "result": SECRET}},
                        created=NOW - 100))
    m = job_sla.load_manifest_input(state)
    assert m["batch_id"] == "b1"
    assert job_sla.load_manifest_input(state / "manifest.json")["order"]

    db = tmp_path / "megacook.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE usage (task_id TEXT, ts REAL, success INTEGER)")
    conn.execute("CREATE TABLE events (model TEXT, ts REAL, success INTEGER,"
                 " latency REAL, error TEXT)")
    conn.executemany("INSERT INTO usage VALUES (?,?,?)", [
        ('batch:b1:"a"', NOW - 90, 1), ('batch:b1:"b"', NOW - 10, 0),
        ('batch:other:"z"', NOW - 5, 1), (None, NOW, 1)])
    conn.executemany("INSERT INTO events VALUES (?,?,?,?,?)", [
        ("m", NOW, 1, 10.0, None), ("m", NOW, 1, 30.0, None),
        ("m", NOW, 1, -5.0, None), ("m", NOW, 1, 1e12, None)])
    conn.commit(); conn.close()
    t = job_sla.load_store_timings(db, batch_id="b1")
    assert t["per_job"]['"a"']["attempts"] == 1
    assert '"z"' not in t["per_job"]                 # other batch excluded
    assert t["mean_latency_seconds"] == 20.0         # poison latencies dropped
    assert t["samples"] == 2

    qpath = write_json(tmp_path / "queue.json",
                       {"jobs": [queue_job("b", created=NOW - 100)]})
    q = job_sla.load_queue_input(qpath)
    r = assess(manifest=m, queue=q, timings=t, now=NOW, sla_seconds=1000)
    assert by_id(r)["a"]["verdict"] == "met"
    assert SECRET not in json.dumps(r)


def test_loader_refuses_symlinks_and_bad_json(tmp_path):
    real = write_json(tmp_path / "q.json", {"jobs": []})
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(SlaError):
        job_sla.load_queue_input(link)
    bad = tmp_path / "bad.json"
    bad.write_text('{"jobs": [], "jobs": []}')       # duplicate keys
    with pytest.raises(SlaError):
        job_sla.load_queue_input(bad)
    bad.write_text('{"jobs": NaN}')
    with pytest.raises(SlaError):
        job_sla.load_queue_input(bad)
    with pytest.raises(SlaError):
        job_sla.load_queue_input(tmp_path / "missing.json")
    notdb = tmp_path / "x.sqlite3"
    notdb.write_text("not a database")
    with pytest.raises(SlaError):
        job_sla.load_store_timings(notdb)


def test_empty_store_db_is_empty_timings_not_crash(tmp_path):
    db = tmp_path / "empty.sqlite3"
    sqlite3.connect(db).close()
    t = job_sla.load_store_timings(db)
    assert t == {"per_job": {}, "mean_latency_seconds": None, "samples": 0}


def test_composes_real_batch_queue_and_store(tmp_path, store):
    """Real artifacts: batch.run_records checkpoint + QueueStore claim +
    Store usage timings, assessed together."""
    import time as _time

    from megacook import batch, remote_queue

    inp = tmp_path / "in.jsonl"
    inp.write_text('{"id": "a", "text": "x"}\n{"id": "b", "text": "y"}\n')
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Say {text}")
    out = tmp_path / "out.jsonl"
    summary = batch.run_records(
        inp, prompt, out, lambda p, tid: ("done", "fake/free-1"))
    assert summary["status"] == "complete"
    manifest = job_sla.load_manifest_input(
        batch.default_state_dir(out))
    # Store timings under the exact task ids the batch runner used.
    for key in manifest["order"]:
        store.record("fake", "free-1", True, 5.0,
                     usage={"total_tokens": 3},
                     task_id=f"batch:{manifest['batch_id']}:{key}")
    timings = job_sla.load_store_timings(store.path,
                                         batch_id=manifest["batch_id"])
    assert set(timings["per_job"]) == set(manifest["order"])
    assert timings["mean_latency_seconds"] == 5.0

    queue_store = remote_queue.QueueStore(tmp_path / "queue.json")
    queue_store.enqueue(SECRET, job_id="b")
    queue_store.enqueue(SECRET, job_id="a")
    claimed = queue_store.claim("laptop", "w1")
    assert claimed["job"]["id"] == "b"               # live lease on b
    queue = job_sla.load_queue_input(tmp_path / "queue.json")

    r = assess(manifest=manifest, queue=queue, timings=timings,
               now=_time.time(), sla_seconds=3600)
    jobs = by_id(r)
    assert jobs["a"]["verdict"] == "met"
    assert jobs["a"]["source"] == "batch+queue"
    # b finished in the batch view; terminal state wins over the lease.
    assert jobs["b"]["state"] == "done"
    assert r["ok"] is True
    assert SECRET not in json.dumps(r)


# ------------------------------------------------------------------------ CLI

def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "megacook.job_sla", *args],
                          capture_output=True, text=True, timeout=60)


def test_cli_json_exit_codes_and_ids_only(tmp_path):
    qpath = write_json(tmp_path / "queue.json", {"jobs": [
        queue_job("old", created=NOW - 5000),
        queue_job("fresh", created=NOW - 1)]})
    proc = run_cli("--queue", str(qpath), "--sla-seconds", "1000",
                   "--now", str(NOW), "--json")
    assert proc.returncode == 1                      # breached present
    report = json.loads(proc.stdout)
    assert report["rescue_order"] == ["old"]
    assert SECRET not in proc.stdout + proc.stderr

    ok_path = write_json(tmp_path / "ok.json",
                         {"jobs": [queue_job("fresh", created=NOW - 1)]})
    proc = run_cli("--queue", str(ok_path), "--sla-seconds", "1000",
                   "--now", str(NOW), "--json")
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["ok"] is True

    proc = run_cli("--queue", str(ok_path), "--sla-seconds", "1000",
                   "--now", str(NOW))
    assert proc.returncode == 0 and "fresh" in proc.stdout
    assert SECRET not in proc.stdout

    proc = run_cli("--json")                         # no input
    assert proc.returncode == 2 and proc.stdout == ""
    proc = run_cli("--queue", str(tmp_path / "missing.json"), "--json")
    assert proc.returncode == 2 and SECRET not in proc.stderr


def test_cli_manifest_dir_and_db(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    write_json(state / "manifest.json",
               manifest(['"a"'], created=NOW - 10))
    db = tmp_path / "megacook.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE events (model TEXT, ts REAL, success INTEGER,"
                 " latency REAL, error TEXT)")
    conn.execute("INSERT INTO events VALUES ('m', ?, 1, 42.0, NULL)", (NOW,))
    conn.commit(); conn.close()
    proc = run_cli("--manifest", str(state), "--db", str(db),
                   "--sla-seconds", "1000", "--now", str(NOW), "--json")
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["jobs"][0]["eta_seconds"] == 42.0
    assert report["mean_source"] == "store_latency"
