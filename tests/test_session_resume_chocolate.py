"""Offline session-resume packet: compose zc claims + worker checkpoints +
context budget into a read-only, hash/size-only resume plan.  It must never
claim, resume, quarantine, or take another bot's live lease."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

import pytest

from megacook.session_resume import build_resume_packet, render_resume_packet
from megacook.worker_checkpoint import CheckpointStore, current_owner

NOW = datetime(2027, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
EPOCH = NOW.timestamp()
SECRET = "do-not-leak-this-note-or-prompt"


def claim(item, bot="bigz", status="claimed", ts="2027-01-01T11:00:00Z",
          note=SECRET):
    return {"ts": ts, "bot": bot, "item": item, "status": status, "note": note}


def checkpoint(job_id, status="resumable", updated=None, owner=None, **kw):
    cp = {"version": 1, "job_id": job_id, "status": status,
          "created_at": EPOCH - 7200, "updated_at": updated or EPOCH - 600,
          "heartbeat_at": updated or EPOCH - 600, "steps": 3,
          "attempt_index": 1, "resume_count": 2, "session_id": SECRET,
          "answer": SECRET, "error": None, "owner": owner,
          "tokens": {"total": 42, "input": 40, "output": 2}}
    cp.update(kw)
    return cp


def packet(**kw):
    kw.setdefault("bot", "bigz")
    kw.setdefault("budget_tokens", 100000)
    kw.setdefault("now", NOW)
    return build_resume_packet(**kw)


def codes(p):
    return [f["code"] for f in p["flags"]]


def test_own_claim_latest_good_checkpoint_and_no_content_leak():
    older = checkpoint("job-a", updated=EPOCH - 3600, steps=1)
    newer = checkpoint("job-a", updated=EPOCH - 60, steps=9)
    corrupt = checkpoint("job-a", updated=EPOCH - 10, status="bogus")
    p = packet(claims=[claim("job-a")], checkpoints=[older, corrupt, newer],
               messages=[{"role": "user", "content": SECRET}])
    assert p["read_only"] is True and p["kind"] == "session_resume_packet"
    (held,) = p["claims_held"]
    assert held["item"] == "job-a" and held["resume_ready"] is True
    assert held["checkpoint"]["steps"] == 9  # latest *good*, not corrupt newer
    assert held["checkpoint"]["session_sha256"] == \
        hashlib.sha256(SECRET.encode()).hexdigest()
    assert held["note_sha256"] == hashlib.sha256(SECRET.encode()).hexdigest()
    assert "corrupt_checkpoint" in codes(p)
    blob = json.dumps(p) + render_resume_packet(p)
    assert SECRET not in blob
    assert p["packet_sha256"] and len(p["packet_sha256"]) == 64
    # Deterministic for identical inputs.
    again = packet(claims=[claim("job-a")],
                   checkpoints=[older, corrupt, newer],
                   messages=[{"role": "user", "content": SECRET}])
    assert again == p


def test_released_done_and_old_claims_are_not_held():
    p = packet(claims=[
        claim("job-a"), claim("job-a", status="released",
                              ts="2027-01-01T11:30:00Z"),
        claim("job-b", status="done"),
        claim("job-c", ts="2026-12-20T11:00:00Z"),  # outside 48h window
    ])
    assert p["claims_held"] == [] and p["summary"]["claims_held"] == 0


def test_other_bots_live_claim_and_live_owner_never_taken():
    live = checkpoint("job-a", status="running",
                      owner=current_owner("other-instance"))
    p = packet(claims=[claim("job-a"), claim("job-b", bot="atlas")],
               checkpoints=[live], owner_instance="my-instance")
    (held,) = p["claims_held"]
    assert held["resume_ready"] is False
    assert "live_owner_other" in held["blockers"]
    (blocked,) = p["claims_blocked_by_others"]
    assert blocked["item"] == "job-b" and blocked["bot"] == "atlas"
    assert blocked["resume_ready"] is False
    actions = [(s["action"], s["item"], s["blocked"]) for s in p["checklist"]]
    assert not any(a == "resume_from_checkpoint" and not b
                   for a, _i, b in actions)
    assert any(a == "wait_for_live_lease" and i == "job-b" and b
               for a, i, b in actions)
    # Same owner instance is not "another" live lease.
    p2 = packet(claims=[claim("job-a")], checkpoints=[live],
                owner_instance="other-instance")
    assert p2["claims_held"][0]["resume_ready"] is True


def test_missing_terminal_stale_and_future_pieces_flagged():
    p = packet(
        claims=[claim("job-missing"),
                claim("job-done", ts="2027-01-01T11:59:00Z"),
                claim("job-stale", ts="2027-01-01T08:00:00Z")],
        checkpoints=[checkpoint("job-done", status="done"),
                     checkpoint("job-stale", updated=EPOCH - 5 * 3600),
                     checkpoint("job-orphan")],
        stale_after_seconds=3600)
    by_item = {c["item"]: c for c in p["claims_held"]}
    assert by_item["job-missing"]["checkpoint"] is None
    assert by_item["job-missing"]["resume_ready"] is False
    assert "missing_checkpoint" in codes(p)
    assert "terminal_checkpoint" in by_item["job-done"]["blockers"]
    assert by_item["job-stale"]["stale"] is True
    assert by_item["job-stale"]["checkpoint"]["stale"] is True
    assert "stale_claim" in codes(p) and "stale_checkpoint" in codes(p)
    assert p["summary"]["orphan_checkpoints"] == 1
    future = packet(claims=[claim("job-f", ts="2027-01-01T13:00:00Z")],
                    checkpoints=[checkpoint("job-f", updated=EPOCH + 3600)])
    assert "future_timestamp" in codes(future)


def test_context_budget_fit_compact_and_cannot_fit():
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "old " * 200},
            {"role": "assistant", "content": "reply " * 200},
            {"role": "user", "content": "latest"}]
    roomy = packet(messages=msgs, budget_tokens=100000, reserved_output=10)
    ctx = roomy["context"]
    assert ctx["fits"] is True and ctx["headroom_tokens"] > 0
    assert ctx["reserved_output"] == 10 and ctx["message_count"] == 4
    assert all(set(m) == {"role", "sha256", "bytes", "estimated_tokens"}
               for m in ctx["messages"])
    tight = packet(claims=[claim("job-a")],
                   checkpoints=[checkpoint("job-a")],
                   messages=msgs, budget_tokens=60)
    assert tight["context"]["fits"] is False
    assert tight["context"]["compacted"]["possible"] is True
    assert tight["context"]["compacted"]["removed_turns"] >= 1
    assert "context_over_budget" in codes(tight)
    # Compactable context does not block resume; uncompactable does.
    assert tight["claims_held"][0]["resume_ready"] is True
    impossible = packet(claims=[claim("job-a")],
                        checkpoints=[checkpoint("job-a")],
                        messages=[{"role": "system", "content": "x" * 9000},
                                  {"role": "user", "content": "y" * 9000}],
                        budget_tokens=10)
    assert impossible["context"]["compacted"]["possible"] is False
    assert "context_cannot_compact" in codes(impossible)
    assert impossible["claims_held"][0]["resume_ready"] is False
    assert "context_cannot_compact" in \
        impossible["claims_held"][0]["blockers"]


def test_checklist_is_ordered_and_ends_with_recheck_not_claim():
    p = packet(claims=[claim("job-a")], checkpoints=[checkpoint("job-a")])
    orders = [s["order"] for s in p["checklist"]]
    assert orders == list(range(1, len(orders) + 1))
    actions = [s["action"] for s in p["checklist"]]
    assert actions[0] == "verify_live_leases"
    assert "resume_from_checkpoint" in actions
    assert actions[-1] == "recheck_guard_before_any_claim"
    assert not any("claim_now" in a or a == "take_over" for a in actions)


def test_dirs_read_only_corrupt_flagged_not_quarantined(tmp_path):
    zc_dir = tmp_path / "zc"
    zc_dir.mkdir()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (zc_dir / "claims.jsonl").write_text(json.dumps(
        claim("job-a", ts=now_iso)) + "\n")
    (zc_dir / "active.json").write_text(json.dumps(
        {"holder": "atlas", "expires": "2999-01-01T00:00:00Z"}))
    cp_dir = tmp_path / "cps"
    store = CheckpointStore(cp_dir)
    store.save_job("job-a", {"id": "job-a", "api_key": SECRET},
                   prompt=SECRET)
    store.save(checkpoint("job-a", updated=None), touch=False)
    # Corrupt the checkpoint file in place; packet must flag, not move it.
    path = store.checkpoint_path("job-a")
    path.write_text("{not json")
    before = {str(q): q.read_bytes() for q in tmp_path.rglob("*") if q.is_file()}
    p = build_resume_packet(bot="bigz", budget_tokens=1000,
                            zc_dir=str(zc_dir), checkpoint_dir=str(cp_dir))
    after = {str(q): q.read_bytes() for q in tmp_path.rglob("*") if q.is_file()}
    assert before == after  # nothing created, moved, quarantined or rewritten
    assert "token_held_by_other" in codes(p)
    assert "corrupt_checkpoint" in codes(p)
    (held,) = p["claims_held"]
    assert held["checkpoint"] is None and held["resume_ready"] is False
    assert "token_held_by_other" in held["blockers"]
    assert SECRET not in json.dumps(p)


def test_dir_checkpoint_and_job_spec_hash_size_only(tmp_path):
    cp_dir = tmp_path / "cps"
    store = CheckpointStore(cp_dir)
    store.save_job("job-a", {"id": "job-a"}, prompt=SECRET)
    store.save(checkpoint("job-a", updated=None), touch=False)
    p = build_resume_packet(bot="bigz", budget_tokens=1000,
                            claims=[claim("job-a",
                                          ts=datetime.now(timezone.utc)
                                          .strftime("%Y-%m-%dT%H:%M:%SZ"))],
                            checkpoint_dir=str(cp_dir))
    (held,) = p["claims_held"]
    spec = held["checkpoint"]["job_spec"]
    assert spec["present"] is True and spec["corrupt"] is False
    assert spec["prompt_sha256"] == hashlib.sha256(SECRET.encode()).hexdigest()
    assert spec["prompt_bytes"] == len(SECRET.encode())
    assert held["checkpoint"]["content_sha256"]
    assert SECRET not in json.dumps(p) + render_resume_packet(p)


def test_missing_dirs_and_bad_inputs():
    p = packet(zc_dir="/nonexistent-zc-dir-xyz",
               checkpoint_dir="/nonexistent-cp-dir-xyz")
    assert "zc_dir_missing" in codes(p)
    assert "checkpoint_dir_missing" in codes(p)
    for bad in ({"bot": ""}, {"bot": "a b"}, {"bot": 3},
                {"budget_tokens": -1}, {"budget_tokens": True},
                {"budget_tokens": float("nan")}, {"now": "tomorrow"},
                {"now": float("inf")}, {"stale_after_seconds": 0},
                {"claims": {}}, {"checkpoints": "x"}, {"messages": {}}):
        kw = {"bot": "bigz", "budget_tokens": 100, "now": NOW}
        kw.update(bad)
        with pytest.raises((ValueError, TypeError)):
            build_resume_packet(**kw)


def test_invalid_claim_and_message_flagged_not_crashing():
    p = packet(claims=[{"bogus": 1}, "nope", claim("job-a")],
               checkpoints=[checkpoint("job-a"), {"bogus": 1}, 42],
               messages=["raw", {"role": 7, "content": SECRET}])
    assert "invalid_claim" in codes(p)
    assert "invalid_message" in codes(p)
    assert "corrupt_checkpoint" in codes(p)
    assert p["claims_held"][0]["item"] == "job-a"
    assert SECRET not in json.dumps(p)
    assert os.environ.get("ZC_BOT") is None or True  # no env dependence
