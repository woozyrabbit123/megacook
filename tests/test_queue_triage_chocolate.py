"""Offline queue triage: ordering, reclaim flags, routing, no body leakage."""
import copy
import hashlib
import json
import math

import pytest

from megacook import queue_triage as qt
from megacook.queue_triage import format_triage, main, triage_queue_file, triage_queue_state

NOW = 10_000.0
SECRET = "SECRET-PROMPT-BODY-9f3"
ANSWER_SECRET = "SECRET-ANSWER-BODY-7a1"


def job(job_id, *, state="pending", created=9_000.0, prompt="hello there",
        priority=None, meta=None, lease=None, attempts=0, max_attempts=3,
        model=None, kind="prompt", result=None):
    row = {
        "id": job_id, "kind": kind, "prompt": prompt, "model": model,
        "state": state, "attempts": attempts, "max_attempts": max_attempts,
        "created_ts": created, "created_at": "1970-01-01T02:30:00Z",
        "lease": lease, "result": result, "meta": dict(meta or {}),
        "history": [],
    }
    if priority is not None:
        row["meta"]["priority"] = priority
    return row


def lease(until, node="laptop", worker="laptop-1"):
    return {"lease_id": "l-secretlease", "node": node, "worker_id": worker,
            "acquired_ts": until - 120.0, "lease_until_ts": until,
            "lease_until": "1970-01-01T02:33:20Z", "heartbeats": 1}


def state(*rows, **extra):
    return {"jobs": list(rows), **extra}


def ids(report, key="ordered"):
    return [entry["job_id"] for entry in report[key]]


# ------------------------------------------------------------------ ordering
def test_orders_by_priority_then_age():
    report = triage_queue_state(state(
        job("bg-old", created=1_000.0, priority="background"),
        job("normal-mid", created=5_000.0, priority="normal"),
        job("normal-old", created=4_000.0, priority="normal"),
        job("interactive-new", created=9_900.0, priority="interactive"),
        job("plain-default", created=3_000.0),  # no priority -> normal
    ), now=NOW, ageing_seconds=1_000_000.0)
    assert ids(report) == ["interactive-new", "plain-default", "normal-old",
                           "normal-mid", "bg-old"]
    assert [e["position"] for e in report["ordered"]] == [1, 2, 3, 4, 5]
    assert report["counts"]["by_priority"] == {
        "interactive": 1, "normal": 3, "background": 1}


def test_ageing_promotes_starved_background_job():
    report = triage_queue_state(state(
        job("interactive", created=9_900.0, priority="interactive"),
        job("background", created=9_700.0, priority="background"),
        job("normal", created=9_950.0, priority="normal"),
    ), now=NOW, ageing_seconds=100.0)
    # background waited 300s = 3 ageing steps: rank 2 -> 0, then oldest first.
    assert ids(report) == ["background", "interactive", "normal"]
    first = report["ordered"][0]
    assert first["priority"] == "background"
    assert first["effective_priority"] == "interactive"
    assert first["age_seconds"] == 300.0


def test_order_is_deterministic_on_ties_and_future_rows_clamp_age():
    report = triage_queue_state(state(
        job("b-job", created=9_000.0), job("a-job", created=9_000.0),
        job("future", created=NOW + 500.0, priority="background"),
    ), now=NOW, ageing_seconds=100.0)
    assert ids(report) == ["a-job", "b-job", "future"]
    future = report["ordered"][-1]
    assert future["age_seconds"] == 0.0
    assert future["effective_priority"] == "background"
    assert report["anomalies"]["future_created"] == 1


# -------------------------------------------------------------------- leases
def test_expired_leases_flagged_for_reclaim_and_interleaved():
    report = triage_queue_state(state(
        job("pending-normal", created=9_500.0),
        job("expired", state="leased", created=9_000.0, attempts=1,
            priority="interactive", lease=lease(NOW)),  # boundary: expired
        job("live", state="leased", created=8_000.0, attempts=1,
            lease=lease(NOW + 60.0)),
        job("exhausted", state="leased", created=7_000.0, attempts=3,
            max_attempts=3, lease=lease(NOW - 5.0)),
        job("done-job", state="done", created=6_000.0,
            result={"outcome": "done", "answer": ANSWER_SECRET}),
        job("failed-job", state="failed", created=6_500.0,
            result={"outcome": "failed", "answer": ""}),
    ), now=NOW)
    assert ids(report) == ["expired", "pending-normal"]
    reclaim = report["ordered"][0]
    assert reclaim["action"] == "reclaim_then_run"
    assert reclaim["state"] == "leased"
    assert reclaim["attempts_left"] == 2
    assert ids(report, "active_leases") == ["live"]
    assert report["active_leases"][0]["seconds_left"] == 60.0
    assert report["active_leases"][0]["node"] == "laptop"
    assert ids(report, "expired_exhausted") == ["exhausted"]
    assert report["counts"]["by_state"] == {
        "pending": 1, "leased": 3, "done": 1, "failed": 1}
    assert report["counts"]["reclaimable"] == 1
    assert report["counts"]["expired_exhausted"] == 1
    assert report["counts"]["active_leases"] == 1
    actions = [a["action"] for a in report["next_actions"]]
    assert actions[:3] == ["reclaim_expired_leases", "run_next",
                           "fail_exhausted_expired_leases"]
    assert report["next_actions"][1]["job_id"] == "expired"


def test_invalid_lease_expiry_is_reclaimable_not_corrupt():
    for bad_until in (math.nan, math.inf, "soon", None, True):
        bad = lease(NOW + 60.0)
        bad["lease_until_ts"] = bad_until
        report = triage_queue_state(state(
            job("stuck", state="leased", attempts=1, lease=bad)), now=NOW)
        assert report["counts"]["corrupt_rows"] == 0, bad_until
        assert ids(report) == ["stuck"], bad_until
        assert report["anomalies"]["invalid_lease_expiry"] == 1
    missing = triage_queue_state(state(
        job("no-lease", state="leased", attempts=1, lease=None)), now=NOW)
    assert ids(missing) == ["no-lease"]
    assert missing["anomalies"]["invalid_lease_expiry"] == 1


def test_last_seen_ts_clamps_clock_like_queue_store():
    report = triage_queue_state(state(
        job("leased", state="leased", attempts=1, lease=lease(9_500.0)),
        last_seen_ts=9_600.0), now=9_000.0)
    assert report["now"] == 9_600.0
    assert report["clock_clamped"] is True
    assert ids(report) == ["leased"]  # expired vs last_seen, not live vs now
    nan_seen = triage_queue_state(state(job("p"), last_seen_ts=math.nan), now=NOW)
    assert nan_seen["now"] == NOW
    assert nan_seen["clock_clamped"] is False


# ------------------------------------------------------------------- routing
def test_routes_each_job_to_a_model_class():
    report = triage_queue_state(state(
        job("code", prompt="```python\ndef f():\n    pass\n```"),
        job("summary", prompt="Please summarise this report in brief"),
        job("hinted", prompt="hello", meta={"task": "review"}),
        job("kinded", prompt="hello", kind="extraction"),
        job("plain", prompt="hello there friend"),
        job("pinned", prompt="hello", model="some/free-model"),
        job("decision", prompt="hello", meta={"task": "security"}),
    ), now=NOW)
    by_id = {e["job_id"]: e for e in report["ordered"]}
    assert by_id["code"]["model_class"] == "code"
    assert by_id["summary"]["model_class"] == "summarising"
    assert by_id["hinted"]["model_class"] == "review"
    assert by_id["kinded"]["model_class"] == "extraction"
    assert by_id["plain"]["model_class"] == "chat"
    assert by_id["pinned"]["pinned_model"] == "some/free-model"
    assert by_id["decision"]["model_class"] == "security"
    assert by_id["decision"]["decision_class"] is True
    assert by_id["plain"]["decision_class"] is False
    assert report["counts"]["by_model_class"]["chat"] == 2


def test_long_context_threshold_comes_from_cfg_safely():
    rows = state(job("long", prompt="x" * 200))
    report = triage_queue_state(
        rows, now=NOW, cfg={"routing": {"long_context_chars": 100}})
    assert report["ordered"][0]["model_class"] == "long_context"
    for bad_cfg in (None, "nope", {"routing": {"long_context_chars": "abc"}},
                    {"routing": {"long_context_chars": math.nan}},
                    {"routing": "nope"}):
        report = triage_queue_state(rows, now=NOW, cfg=bad_cfg)
        assert report["ordered"][0]["model_class"] == "chat", bad_cfg


# ------------------------------------------------------------------- leakage
def test_prompt_answer_and_meta_bodies_never_leak():
    report = triage_queue_state(state(
        job("pending-secret", prompt=SECRET + " summarise",
            meta={"priority": "normal", "note": SECRET, "token": SECRET}),
        job("done-secret", state="done", prompt=SECRET,
            result={"outcome": "done", "answer": ANSWER_SECRET}),
        job("leased-secret", state="leased", attempts=1, prompt=SECRET,
            lease=lease(NOW + 30.0, node=SECRET + " node",
                        worker=SECRET + "\nworker"),
            model=SECRET + " with spaces"),
    ), now=NOW)
    blob = json.dumps(report) + format_triage(report)
    assert SECRET not in blob
    assert ANSWER_SECRET not in blob
    assert "l-secretlease" not in blob
    entry = report["ordered"][0]
    prompt = SECRET + " summarise"
    assert entry["prompt_bytes"] == len(prompt.encode("utf-8"))
    assert entry["prompt_sha256"] == hashlib.sha256(
        prompt.encode("utf-8")).hexdigest()[:16]
    # Unsafe node/worker/model strings are dropped, not echoed.
    assert report["active_leases"][0]["node"] is None
    assert report["active_leases"][0]["worker_id"] is None


# ------------------------------------------------------------------- corrupt
def test_corrupt_rows_are_counted_not_crashed_on():
    rows = [
        job("good"),
        "not-a-dict",
        None,
        job("bad id with spaces"),
        job("../traversal"),
        job("good"),  # duplicate id
        job("bad-state", state="running"),
        job("nan-created", created=math.nan),
        job("inf-created", created=math.inf),
        job("str-created", created="yesterday"),
        job("bool-created", created=True),
        job("neg-created", created=-5.0),
        job("bool-attempts", attempts=True),
        job("neg-attempts", attempts=-1),
        job("float-attempts", attempts=1.5),
        job("bad-max", max_attempts=0),
        job("non-str-prompt", prompt=123),
        job("empty-prompt", prompt=""),
        job("huge-prompt", prompt="x" * (qt.MAX_PROMPT_CHARS + 1)),
        {**job("bad-meta"), "meta": "nope"},
        {**job("bad-answer"), "state": "done",
         "result": {"outcome": "done", "answer": 42}},
    ]
    report = triage_queue_state(state(*rows), now=NOW)
    assert ids(report) == ["good"]
    assert report["counts"]["total_rows"] == len(rows)
    assert report["counts"]["valid_rows"] == 1
    assert report["counts"]["corrupt_rows"] == len(rows) - 1
    assert "inspect_corrupt_rows" in [a["action"] for a in report["next_actions"]]


def test_invalid_priority_defaults_to_normal_with_anomaly():
    report = triage_queue_state(state(
        job("odd", priority="urgent!!!"), job("num", priority=5)), now=NOW)
    assert sorted(ids(report)) == ["num", "odd"]
    assert all(e["priority"] == "normal" for e in report["ordered"])
    assert report["anomalies"]["invalid_priority"] == 2
    assert report["counts"]["corrupt_rows"] == 0


def test_malformed_top_level_state_is_a_corrupt_report():
    for bad in (None, [], "jobs", {}, {"jobs": "nope"}, {"jobs": None}):
        report = triage_queue_state(bad, now=NOW)
        assert report["ok"] is False, bad
        assert report["counts"]["corrupt_rows"] == 1
        assert report["ordered"] == []
        assert report["next_actions"][0]["action"] == "inspect_corrupt_rows"


def test_empty_queue_is_idle():
    report = triage_queue_state(state(), now=NOW)
    assert report["ok"] is True
    assert report["counts"]["total_rows"] == 0
    assert report["next_actions"] == [
        {"action": "idle", "reason": "no pending or reclaimable jobs"}]


# ------------------------------------------------------------- bounded output
def test_huge_queue_output_is_bounded_but_counts_exact():
    rows = [job("j-%05d" % i, created=1_000.0 + i) for i in range(5_000)]
    report = triage_queue_state(state(*rows), now=NOW, limit=10)
    assert len(report["ordered"]) == 10
    assert report["ordered_total"] == 5_000
    assert report["ordered_truncated"] == 4_990
    assert report["counts"]["pending"] == 5_000
    assert report["ordered"][0]["job_id"] == "j-00000"  # oldest first
    text = format_triage(report)
    assert len(text.splitlines()) <= 30
    assert "4990 more" in text


def test_limit_is_clamped_and_bad_arguments_raise():
    rows = state(*[job("j-%d" % i) for i in range(5)])
    assert len(triage_queue_state(rows, now=NOW, limit=10 ** 9)["ordered"]) == 5
    assert len(triage_queue_state(rows, now=NOW, limit=0)["ordered"]) == 1
    for kwargs in ({"limit": "10"}, {"limit": True}, {"now": math.nan},
                   {"now": -1.0}, {"now": "now"}, {"ageing_seconds": 0},
                   {"ageing_seconds": math.inf}, {"ageing_seconds": "x"}):
        with pytest.raises(ValueError):
            triage_queue_state(rows, **{"now": NOW, **kwargs})


# ------------------------------------------------------------------ read-only
def test_triage_never_mutates_the_state():
    rows = state(
        job("p", prompt=SECRET, meta={"priority": "interactive"}),
        job("l", state="leased", attempts=1, lease=lease(NOW - 1.0)),
        job("d", state="done", result={"outcome": "done", "answer": ANSWER_SECRET}),
        last_seen_ts=NOW)
    snapshot = copy.deepcopy(rows)
    triage_queue_state(rows, now=NOW)
    assert rows == snapshot


def test_file_triage_is_read_only_and_creates_no_lock(tmp_path):
    path = tmp_path / "queue.json"
    payload = json.dumps(state(job("p", prompt=SECRET), last_seen_ts=NOW))
    path.write_text(payload, encoding="utf-8")
    before = path.stat()
    report = triage_queue_file(path, now=NOW)
    assert ids(report) == ["p"]
    assert SECRET not in json.dumps(report)
    assert path.read_text(encoding="utf-8") == payload
    assert path.stat().st_mtime_ns == before.st_mtime_ns
    assert not (tmp_path / "queue.json.lock").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["queue.json"]


def test_file_triage_corrupt_json_and_missing_and_oversized(tmp_path, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json " + SECRET, encoding="utf-8")
    report = triage_queue_file(bad, now=NOW)
    assert report["ok"] is False
    assert report["counts"]["corrupt_rows"] == 1
    assert SECRET not in json.dumps(report)
    with pytest.raises(OSError):
        triage_queue_file(tmp_path / "missing.json", now=NOW)
    big = tmp_path / "big.json"
    big.write_text(json.dumps(state(job("p", prompt="x" * 500))), encoding="utf-8")
    monkeypatch.setattr(qt, "MAX_STATE_BYTES", 64)
    with pytest.raises(ValueError, match="too large"):
        triage_queue_file(big, now=NOW)


def test_nan_timestamps_in_saved_json_are_counted(tmp_path):
    path = tmp_path / "queue.json"
    path.write_text(
        '{"jobs": [{"id": "nan-job", "state": "pending", "prompt": "hi",'
        ' "created_ts": NaN, "attempts": 0, "max_attempts": 3, "meta": {}},'
        ' {"id": "ok-job", "state": "pending", "prompt": "hi",'
        ' "created_ts": 9000, "attempts": 0, "max_attempts": 3, "meta": {}}]}',
        encoding="utf-8")
    report = triage_queue_file(path, now=NOW)
    assert ids(report) == ["ok-job"]
    assert report["counts"]["corrupt_rows"] == 1


# ------------------------------------------------------------------------ CLI
def test_cli_text_and_json_exit_codes(tmp_path, capsys):
    path = tmp_path / "queue.json"
    path.write_text(json.dumps(state(
        job("p", prompt=SECRET + " summarise"), last_seen_ts=NOW)),
        encoding="utf-8")
    assert main([str(path), "--now", str(NOW)]) == 0
    out = capsys.readouterr().out
    assert "p" in out and "summarising" in out and SECRET not in out
    assert main([str(path), "--now", str(NOW), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["ordered"][0]["job_id"] == "p"
    bad = tmp_path / "bad.json"
    bad.write_text("{broken", encoding="utf-8")
    assert main([str(bad), "--now", str(NOW)]) == 1
    assert SECRET not in capsys.readouterr().out
    assert main([str(tmp_path / "missing.json")]) == 1
    capsys.readouterr()


def test_extreme_timestamps_and_ageing_do_not_crash():
    report = triage_queue_state(state(
        job("huge-created", created=1e308),
        job("huge-lease", state="leased", attempts=1, lease=lease(1e308)),
        job("huge-attempts", attempts=10 ** 6),
        job("ok", created=9_000.0),
    ), now=NOW, ageing_seconds=1e-300)
    assert report["counts"]["corrupt_rows"] == 2  # huge-created, huge-attempts
    assert sorted(ids(report)) == ["huge-lease", "ok"]
    assert report["anomalies"]["invalid_lease_expiry"] == 1
    json.dumps(report)  # fully serialisable
    with pytest.raises(ValueError):
        triage_queue_state(state(job("p")), now=1e308)
    clamped = triage_queue_state(
        state(job("p"), last_seen_ts=1e308), now=NOW)
    assert clamped["now"] == NOW and clamped["clock_clamped"] is False
