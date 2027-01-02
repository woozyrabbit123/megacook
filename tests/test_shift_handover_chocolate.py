"""Shift-handover packet: offline, read-only composition of heartbeat peer
liveness, worker checkpoints and remote-queue state.

The packet carries ids/counts only (never prompts, answers or secrets),
flags live leases do-not-touch, counts corrupt rows instead of crashing or
silently dropping them, and never mutates its inputs or the files it reads
(unlike QueueStore.status(), which expires leases and saves, and
CheckpointStore.summary(), which quarantines corrupt files).
"""
from __future__ import annotations

import copy
import json
import math
import os

import pytest

from megacook.shift_handover import (
    HandoverError,
    build_handover,
    handover_from_disk,
    render_handover,
)
from megacook.worker_checkpoint import checkpoint_key

NOW = 1_700_000_000.0
SECRET = "sk-live-SECRETVALUE"
PROMPT = "PROMPT-TEXT-DO-NOT-LEAK"
ANSWER = "ANSWER-TEXT-DO-NOT-LEAK"


def peer(node="bigz", age=5.0):
    return {"node_id": node, "last_ts": NOW - age}


def cp(job="job-1", status="running", age=30.0, **extra):
    row = {"job_id": job, "status": status, "updated_at": NOW - age,
           "answer": ANSWER, "error": SECRET, "session_id": SECRET}
    row.update(extra)
    return row


def qjob(job="q-1", state="pending", **extra):
    row = {"id": job, "state": state, "prompt": PROMPT,
           "result": {"answer": ANSWER}, "attempts": 1, "max_attempts": 3,
           "created_ts": NOW - 600}
    row.update(extra)
    return row


def leased(job="q-2", until=NOW + 90, **extra):
    return qjob(job, "leased", lease={
        "lease_id": "l-secretlease", "node": "node-a", "worker_id": "w-1",
        "lease_until_ts": until}, **extra)


def blob(packet):
    return json.dumps(packet, sort_keys=True, allow_nan=False)


# ------------------------------------------------------------------ peers

def test_healthy_peer_clear_packet():
    p = build_handover(NOW, peers=[peer()])
    assert p["version"] == 1 and p["read_only"] is True
    assert p["generated_at"] == NOW
    assert p["peers"]["counts"] == {"healthy": 1, "degraded": 0, "down": 0,
                                    "unknown": 0, "corrupt": 0, "total": 1}
    assert p["peers"]["items"][0]["node_id"] == "bigz"
    assert p["peers"]["items"][0]["liveness"] == "healthy"
    assert p["peers"]["items"][0]["age_seconds"] == 5.0
    assert p["verdict"] == "clear"
    assert p["watch_first"] == []


@pytest.mark.parametrize("age,liveness", [(44, "healthy"), (45, "degraded"),
                                          (89, "degraded"), (90, "down"),
                                          (10_000, "down")])
def test_peer_liveness_thresholds_match_heartbeat_defaults(age, liveness):
    p = build_handover(NOW, peers=[peer(age=age)])
    assert p["peers"]["items"][0]["liveness"] == liveness


def test_peer_unknown_when_never_seen_and_watched_first():
    p = build_handover(NOW, peers=[{"node_id": "bigz", "last_ts": None}])
    assert p["peers"]["counts"]["unknown"] == 1
    assert p["peers"]["items"][0]["age_seconds"] is None
    assert p["verdict"] == "attention"
    assert p["watch_first"][0]["kind"] == "peer_unknown"
    assert p["watch_first"][0]["id"] == "bigz"


@pytest.mark.parametrize("bad_ts", [math.nan, math.inf, -math.inf, "123",
                                    True, NOW + 3600, 10 ** 400])
def test_peer_corrupt_or_future_ts_fails_closed(bad_ts):
    p = build_handover(NOW, peers=[{"node_id": "bigz", "last_ts": bad_ts}])
    assert p["peers"]["counts"]["corrupt"] == 1
    assert p["peers"]["items"][0]["liveness"] == "corrupt"
    assert p["verdict"] == "attention"


def test_peer_duplicate_keeps_oldest_so_fresh_row_cannot_mask_down_peer():
    p = build_handover(NOW, peers=[peer(age=5), peer(age=5000)])
    assert p["peers"]["counts"]["total"] == 1
    assert p["peers"]["counts"]["down"] == 1
    assert p["peers"]["counts"]["corrupt"] == 1  # duplicate counted
    assert p["peers"]["items"][0]["age_seconds"] == 5000.0


def test_peers_sorted_worst_first():
    p = build_handover(NOW, peers=[peer("a-healthy", 1), peer("b-down", 999),
                                   peer("c-degraded", 60)])
    assert [i["node_id"] for i in p["peers"]["items"]] == [
        "b-down", "c-degraded", "a-healthy"]


# ------------------------------------------------------------ checkpoints

def test_checkpoint_counts_and_open_only_listed():
    rows = [cp("a", "claimed"), cp("b", "running"), cp("c", "resumable"),
            cp("d", "done"), cp("e", "failed")]
    p = build_handover(NOW, checkpoints=rows, check_owner_alive=False)
    assert p["checkpoints"]["counts"] == {
        "claimed": 1, "running": 1, "resumable": 1, "done": 1, "failed": 1,
        "corrupt": 0, "total": 5}
    assert {i["job_id"] for i in p["checkpoints"]["open"]} == {"a", "b", "c"}


def test_active_checkpoint_with_live_owner_is_do_not_touch():
    owner = {"pid": os.getpid(), "start": None, "instance": "inst-1"}
    p = build_handover(NOW, checkpoints=[cp(owner=owner)])
    item = p["checkpoints"]["open"][0]
    assert item["owner_alive"] is True
    assert item["do_not_touch"] is True
    assert not any(w["kind"] == "checkpoint_orphan" for w in p["watch_first"])


def test_active_checkpoint_dead_owner_is_orphan_watch_not_kill_order():
    owner = {"pid": 2 ** 22 + 12345, "start": 1, "instance": "inst-1"}
    p = build_handover(NOW, checkpoints=[cp(owner=owner)])
    item = p["checkpoints"]["open"][0]
    assert item["owner_alive"] is False
    assert item["do_not_touch"] is False
    watch = [w for w in p["watch_first"] if w["kind"] == "checkpoint_orphan"]
    assert watch and "kill" not in watch[0]["reason"].lower()


def test_resumable_checkpoint_watched():
    p = build_handover(NOW, checkpoints=[cp(status="resumable")],
                       check_owner_alive=False)
    assert p["watch_first"][0]["kind"] == "checkpoint_resumable"
    assert p["checkpoints"]["open"][0]["do_not_touch"] is False


@pytest.mark.parametrize("row", [
    {"status": "running"},                       # missing id
    {"job_id": "", "status": "running"},
    {"job_id": "x" * 129, "status": "running"},  # oversized id
    {"job_id": "bad\nid", "status": "running"},  # log injection
    {"job_id": "ok", "status": "exploded"},      # unknown status
    {"job_id": 42, "status": "running"},
    "not-a-dict", None, 7, ["job_id"],
])
def test_corrupt_checkpoint_rows_counted_never_crash(row):
    p = build_handover(NOW, checkpoints=[row], check_owner_alive=False)
    assert p["checkpoints"]["counts"]["corrupt"] == 1
    assert p["checkpoints"]["counts"]["total"] == 1
    assert p["verdict"] == "attention"


def test_corrupt_checkpoint_with_valid_id_listed_do_not_touch():
    p = build_handover(NOW, checkpoints=[cp(status="corrupt")],
                       check_owner_alive=False)
    assert p["checkpoints"]["counts"]["corrupt"] == 1
    item = p["checkpoints"]["open"][0]
    assert item["status"] == "corrupt" and item["do_not_touch"] is True


def test_checkpoint_duplicate_merges_worst_status():
    p = build_handover(NOW, checkpoints=[cp("a", "done"), cp("a", "running")],
                       check_owner_alive=False)
    assert p["checkpoints"]["counts"]["total"] == 1
    assert p["checkpoints"]["counts"]["running"] == 1
    assert p["checkpoints"]["counts"]["corrupt"] == 1


@pytest.mark.parametrize("age_value", [math.nan, math.inf, "soon", True,
                                       NOW + 99999])
def test_checkpoint_bad_timestamp_age_unknown_not_fresh(age_value):
    row = cp()
    row["updated_at"] = age_value
    p = build_handover(NOW, checkpoints=[row], check_owner_alive=False)
    item = p["checkpoints"]["open"][0]
    assert item["age_seconds"] is None and item["age_unknown"] is True


# ------------------------------------------------------------------ queue

def test_queue_counts_by_state():
    rows = [qjob("a", "pending"), qjob("b", "pending"), leased("c"),
            qjob("d", "done"), qjob("e", "failed")]
    p = build_handover(NOW, queue_jobs=rows)
    assert p["queue"]["counts"] == {"pending": 2, "leased": 1, "done": 1,
                                    "failed": 1, "corrupt": 0, "total": 5}
    assert p["queue"]["oldest_pending_age_seconds"] == 600.0


def test_live_lease_do_not_touch_with_remaining():
    p = build_handover(NOW, queue_jobs=[leased(until=NOW + 90)])
    assert p["queue"]["leases"] == {"live": 1, "expired": 0, "unknown": 0}
    item = p["queue"]["leased"][0]
    assert item["lease_state"] == "live"
    assert item["seconds_remaining"] == 90.0
    assert item["do_not_touch"] is True
    assert item["node"] == "node-a" and item["worker_id"] == "w-1"
    assert "l-secretlease" not in blob(p)  # lease ids are credentials-ish


def test_expired_lease_watched_first_not_do_not_touch():
    p = build_handover(NOW, queue_jobs=[leased(until=NOW - 1)])
    assert p["queue"]["leases"]["expired"] == 1
    item = p["queue"]["leased"][0]
    assert item["do_not_touch"] is False
    assert item["seconds_remaining"] == -1.0
    assert p["watch_first"][0]["kind"] == "lease_expired"
    assert p["watch_first"][0]["id"] == "q-2"


@pytest.mark.parametrize("until", [None, math.nan, math.inf, "soon", True])
def test_lease_unknown_expiry_fails_closed_do_not_touch(until):
    row = leased()
    row["lease"]["lease_until_ts"] = until
    p = build_handover(NOW, queue_jobs=[row])
    assert p["queue"]["leases"]["unknown"] == 1
    assert p["queue"]["leased"][0]["do_not_touch"] is True
    assert p["queue"]["leased"][0]["seconds_remaining"] is None
    assert p["verdict"] == "attention"


def test_queue_status_shape_rows_accepted():
    # QueueStore.status()["jobs"] shape: lease_node / lease_until ISO string.
    row = {"id": "q-9", "state": "leased", "attempts": 2,
           "lease_node": "node-b", "lease_until": "2023-11-14T22:15:20Z",
           "created_at": "2023-11-14T22:03:20Z", "last_error": SECRET}
    p = build_handover(NOW, queue_jobs=[row])  # NOW = 22:13:20Z
    item = p["queue"]["leased"][0]
    assert item["lease_state"] == "live"
    assert item["seconds_remaining"] == 120.0
    assert item["node"] == "node-b"
    assert SECRET not in blob(p)


@pytest.mark.parametrize("row", [
    {"state": "pending"}, {"id": "a", "state": "exploded"},
    {"id": "bad id!", "state": "pending"}, {"id": "../etc", "state": "pending"},
    "nope", None, 3.5,
])
def test_corrupt_queue_rows_counted(row):
    p = build_handover(NOW, queue_jobs=[row])
    assert p["queue"]["counts"]["corrupt"] == 1
    assert p["queue"]["counts"]["total"] == 1


def test_queue_duplicate_merges_leased_over_done():
    p = build_handover(NOW, queue_jobs=[qjob("a", "done"), leased("a")])
    assert p["queue"]["counts"]["total"] == 1
    assert p["queue"]["counts"]["leased"] == 1
    assert p["queue"]["counts"]["corrupt"] == 1
    assert p["queue"]["leased"][0]["do_not_touch"] is True


def test_pending_jobs_watched_with_oldest_age():
    p = build_handover(NOW, queue_jobs=[qjob("a"), qjob("b")])
    watch = [w for w in p["watch_first"] if w["kind"] == "queue_pending"]
    assert watch and "2" in watch[0]["reason"]


# ------------------------------------------------------- packet behaviour

def test_no_prompts_answers_or_secrets_anywhere():
    p = build_handover(
        NOW, peers=[peer()], checkpoints=[cp(owner={"pid": os.getpid()})],
        queue_jobs=[qjob(), leased()],
        check_owner_alive=False)
    text = blob(p) + render_handover(p)
    for leak in (SECRET, PROMPT, ANSWER, "l-secretlease"):
        assert leak not in text


def test_inputs_not_mutated_and_generators_accepted():
    peers, cps, jobs = [peer()], [cp()], [leased()]
    snapshot = copy.deepcopy((peers, cps, jobs))
    build_handover(NOW, peers=iter(peers), checkpoints=iter(cps),
                   queue_jobs=iter(jobs), check_owner_alive=False)
    assert (peers, cps, jobs) == snapshot


def test_empty_inputs_clear_with_checklist():
    p = build_handover(NOW)
    assert p["verdict"] == "clear"
    assert p["peers"]["counts"]["total"] == 0
    assert p["checkpoints"]["counts"]["total"] == 0
    assert p["queue"]["counts"]["total"] == 0
    assert len(p["checklist"]) >= 3
    assert all(isinstance(s, str) and s for s in p["checklist"])


def test_watch_order_peer_down_before_expired_lease_before_resumable():
    p = build_handover(
        NOW, peers=[peer(age=9999)],
        checkpoints=[cp(status="resumable")],
        queue_jobs=[leased(until=NOW - 5)],
        check_owner_alive=False)
    kinds = [w["kind"] for w in p["watch_first"]]
    assert kinds.index("peer_down") < kinds.index("lease_expired")
    assert kinds.index("lease_expired") < kinds.index("checkpoint_resumable")
    priorities = [w["priority"] for w in p["watch_first"]]
    assert priorities == sorted(priorities)


def test_checklist_mentions_live_leases_and_corrupt_handling():
    p = build_handover(NOW, checkpoints=[cp(status="corrupt")],
                       queue_jobs=[leased()], check_owner_alive=False)
    joined = " ".join(p["checklist"]).lower()
    assert "live lease" in joined
    assert "corrupt" in joined
    assert "do not" in joined


def test_huge_input_capped_and_truncation_reported():
    rows = [qjob(f"q-{i}") for i in range(500)]
    p = build_handover(NOW, queue_jobs=rows, max_listed=5)
    assert p["queue"]["counts"]["pending"] == 500  # counts stay exact
    assert len(p["watch_first"]) <= 5
    assert p["watch_truncated"] >= 0
    cps = [cp(f"c-{i}", "resumable") for i in range(50)]
    p2 = build_handover(NOW, checkpoints=cps, max_listed=5,
                        check_owner_alive=False)
    assert len(p2["checkpoints"]["open"]) == 5
    assert p2["checkpoints"]["open_truncated"] == 45
    assert p2["checkpoints"]["counts"]["resumable"] == 50


def test_scan_cap_bounds_work_and_reports_overflow():
    rows = [qjob(f"q-{i}") for i in range(50)]
    p = build_handover(NOW, queue_jobs=rows, max_scanned=10)
    assert p["queue"]["counts"]["total"] == 10
    assert p["queue"]["overflow"] == 40
    assert p["verdict"] == "attention"


@pytest.mark.parametrize("bad_now", [math.nan, math.inf, "now", True, -1,
                                     None])
def test_invalid_now_fails_closed(bad_now):
    with pytest.raises(HandoverError):
        build_handover(bad_now)


@pytest.mark.parametrize("kwargs", [
    {"interval_seconds": 0}, {"interval_seconds": math.nan},
    {"miss_threshold": -1}, {"down_threshold": 1, "miss_threshold": 3},
    {"max_listed": 0}, {"max_listed": True}, {"max_scanned": -5},
    {"peers": {"node_id": "x"}}, {"checkpoints": "abc"},
    {"queue_jobs": b"abc"}, {"interval_seconds": 10 ** 300},
    {"down_threshold": 10 ** 300}, {"max_future_skew_seconds": -1},
    {"max_scanned": 10 ** 9},
])
def test_invalid_arguments_fail_closed(kwargs):
    with pytest.raises(HandoverError):
        build_handover(NOW, **kwargs)


def test_render_is_deterministic_text_with_counts():
    p = build_handover(NOW, peers=[peer(age=9999)], queue_jobs=[leased()],
                       check_owner_alive=False)
    text = render_handover(p)
    assert text == render_handover(p)
    assert "bigz" in text and "down" in text
    assert "q-2" in text and "do-not-touch" in text
    assert text.endswith("\n")


def test_render_rejects_garbage_packet():
    with pytest.raises(HandoverError):
        render_handover({"verdict": SECRET})
    with pytest.raises(HandoverError):
        render_handover("packet")


# ------------------------------------------------------------- from disk

def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_from_disk_reads_all_three_sources_read_only(tmp_path):
    cp_dir = tmp_path / "opencode-checkpoints"
    cp_dir.mkdir()
    write_json(cp_dir / (checkpoint_key("job-1") + ".json"), cp())
    write_json(cp_dir / (checkpoint_key("job-1") + ".job.json"),
               {"job_id": "job-1", "prompt": PROMPT})  # spec never read
    write_json(cp_dir / (checkpoint_key("job-2") + ".json"), cp("job-2", "done"))
    queue_path = tmp_path / "queue.json"
    write_json(queue_path, {"jobs": [qjob(), leased()], "last_seen_ts": NOW})
    hb_path = tmp_path / "heartbeat-state-sentinel.json"
    write_json(hb_path, {"peer_ts": NOW - 5, "peer_seq": 9,
                         "takeover_disabled": False})
    before = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    p = handover_from_disk(NOW, checkpoint_dir=cp_dir,
                           queue_state_path=queue_path,
                           heartbeat_state_path=hb_path, peer_id="bigz",
                           check_owner_alive=False)
    after = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after  # nothing expired, quarantined or rewritten
    assert p["peers"]["counts"]["healthy"] == 1
    assert p["checkpoints"]["counts"]["running"] == 1
    assert p["checkpoints"]["counts"]["done"] == 1
    assert p["queue"]["counts"]["pending"] == 1
    assert p["queue"]["leases"]["live"] == 1
    assert PROMPT not in blob(p)
    assert p["sources"]["queue"]["state"] == "ok"
    assert str(tmp_path) not in blob(p)  # no filesystem paths leak


def test_from_disk_missing_explicit_sources_are_attention_not_clear(tmp_path):
    p = handover_from_disk(NOW, checkpoint_dir=tmp_path / "nope",
                           queue_state_path=tmp_path / "nope.json",
                           heartbeat_state_path=tmp_path / "nope-hb.json")
    assert p["verdict"] == "attention"
    assert p["sources"]["checkpoints"]["state"] == "missing"
    assert p["sources"]["queue"]["state"] == "missing"
    assert p["sources"]["heartbeat"]["state"] == "missing"
    assert p["peers"]["counts"]["unknown"] == 1


def test_from_disk_no_sources_is_clear_and_not_requested():
    p = handover_from_disk(NOW)
    assert p["verdict"] == "clear"
    assert p["sources"]["queue"]["state"] == "not_requested"


def test_from_disk_corrupt_files_counted_not_quarantined(tmp_path):
    cp_dir = tmp_path / "cps"
    cp_dir.mkdir()
    (cp_dir / "broken-aaa.json").write_text("{not json", encoding="utf-8")
    (cp_dir / (checkpoint_key("nan-job") + ".json")).write_text(
        '{"job_id": "nan-job", "status": "running", "updated_at": NaN}',
        encoding="utf-8")
    (cp_dir / "dup-ccc.json").write_text(
        '{"job_id": "a", "job_id": "b", "status": "running"}',
        encoding="utf-8")
    queue_path = tmp_path / "queue.json"
    queue_path.write_text('{"jobs": "not-a-list"}', encoding="utf-8")
    hb_path = tmp_path / "hb.json"
    hb_path.write_text("[1,2]", encoding="utf-8")
    p = handover_from_disk(NOW, checkpoint_dir=cp_dir,
                           queue_state_path=queue_path,
                           heartbeat_state_path=hb_path,
                           check_owner_alive=False)
    assert p["checkpoints"]["counts"]["corrupt"] == 2  # broken + dup keys
    assert p["checkpoints"]["counts"]["running"] == 1  # NaN age, still open
    assert p["sources"]["queue"]["state"] == "corrupt"
    assert p["sources"]["heartbeat"]["state"] == "corrupt"
    assert p["verdict"] == "attention"
    assert (cp_dir / "broken-aaa.json").exists()  # left exactly where it was
    assert not (cp_dir / "quarantine").exists()


def test_from_disk_symlinks_never_followed(tmp_path):
    outside = tmp_path / "outside.json"
    write_json(outside, {"jobs": [leased()]})
    queue_link = tmp_path / "queue.json"
    queue_link.symlink_to(outside)
    cp_dir = tmp_path / "cps"
    cp_dir.mkdir()
    secret_cp = tmp_path / "secret-cp.json"
    write_json(secret_cp, cp("outside-job"))
    (cp_dir / "linked-aaa.json").symlink_to(secret_cp)
    real_dir = tmp_path / "real-cps"
    real_dir.mkdir()
    write_json(real_dir / (checkpoint_key("job-1") + ".json"), cp())
    dir_link = tmp_path / "dir-link"
    dir_link.symlink_to(real_dir, target_is_directory=True)
    p = handover_from_disk(NOW, checkpoint_dir=cp_dir,
                           queue_state_path=queue_link,
                           check_owner_alive=False)
    assert p["sources"]["queue"]["state"] == "corrupt"
    assert p["queue"]["counts"]["total"] == 0
    assert p["checkpoints"]["counts"]["corrupt"] == 1
    assert "outside-job" not in blob(p)
    p2 = handover_from_disk(NOW, checkpoint_dir=dir_link,
                            check_owner_alive=False)
    assert p2["sources"]["checkpoints"]["state"] == "corrupt"
    assert p2["checkpoints"]["counts"]["total"] == 0


def test_from_disk_oversized_and_fifo_rejected_without_blocking(tmp_path):
    cp_dir = tmp_path / "cps"
    cp_dir.mkdir()
    (cp_dir / "big-aaa.json").write_bytes(b" " * (300 * 1024))
    os.mkfifo(cp_dir / "fifo-bbb.json")
    p = handover_from_disk(NOW, checkpoint_dir=cp_dir,
                           check_owner_alive=False)
    assert p["checkpoints"]["counts"]["corrupt"] == 2
    assert p["checkpoints"]["counts"]["total"] == 2


def test_from_disk_heartbeat_future_peer_ts_corrupt(tmp_path):
    hb_path = tmp_path / "hb.json"
    write_json(hb_path, {"peer_ts": NOW + 99999})
    p = handover_from_disk(NOW, heartbeat_state_path=hb_path, peer_id="bigz")
    assert p["peers"]["counts"]["corrupt"] == 1


def test_bidi_format_char_id_is_corrupt():
    p = build_handover(NOW, checkpoints=[cp("job\u202eevil")],
                       check_owner_alive=False)
    assert p["checkpoints"]["counts"]["corrupt"] == 1


def test_invalid_lease_identity_counted_corrupt_field():
    row = leased()
    row["lease"]["node"] = "bad\nnode"
    p = build_handover(NOW, queue_jobs=[row])
    assert p["queue"]["leased"][0]["node"] is None
    assert p["queue"]["corrupt_fields"] == 1
    assert p["verdict"] == "attention"


def test_from_disk_checkpoint_scan_overflow_reported(tmp_path):
    cp_dir = tmp_path / "cps"
    cp_dir.mkdir()
    for i in range(5):
        write_json(cp_dir / (checkpoint_key(f"job-{i}") + ".json"),
                   cp(f"job-{i}", "done"))
    p = handover_from_disk(NOW, checkpoint_dir=cp_dir, max_scanned=2,
                           check_owner_alive=False)
    assert p["checkpoints"]["counts"]["total"] == 2
    assert p["checkpoints"]["overflow"] == 3
    assert p["verdict"] == "attention"
