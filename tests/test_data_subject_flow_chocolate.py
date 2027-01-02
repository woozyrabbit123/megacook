"""Offline data-subject export/erasure planner (advisory only, no content)."""
import hashlib
import json

import pytest

from megacook.data_subject_flow import main, plan_data_subject_request

NOW = 1_800_000_000.0
SECRET = "PLANTED-PROMPT-SECRET-9f3a do not echo me"


def records():
    return [
        # remote_queue shape (megacook/remote_queue.py job dict)
        {"kind": "remote_queue", "id": "job-1", "state": "done",
         "meta": {"submitter_id": "alice"}, "prompt": SECRET,
         "result": {"outcome": "done", "answer": SECRET},
         "created_at": "2027-01-01T00:00:00Z", "size_bytes": 100},
        {"kind": "queue", "id": "job-2", "state": "leased",
         "submitter_id": "alice", "prompt": SECRET,
         "lease": {"lease_id": "lease-xyz", "node": "rig1",
                   "lease_until_ts": NOW + 600}},
        {"kind": "remote_queue", "id": "job-3", "state": "leased",
         "submitter_id": "alice", "prompt": SECRET,
         "lease": {"lease_until_ts": NOW - 5}},  # expired lease: erasable
        # cache shape (megacook/cache.py persisted record)
        {"kind": "cache", "key": "cachekey1", "submitter_id": "alice",
         "value": {"choices": [{"message": {"content": SECRET}}]},
         "expires": NOW + 300, "bytes": 50},
        # store shape (megacook/store.py row)
        {"kind": "store", "id": "row-1", "table": "task_ledger",
         "submitter_id": "alice", "content": SECRET, "size_bytes": 25},
        # checkpoint shape (megacook/worker_checkpoint.py)
        {"kind": "checkpoint", "job_id": "job-1", "status": "done",
         "submitter_id": "alice", "answer": SECRET,
         "prompt_sha256": "a" * 64},
        {"kind": "checkpoint", "job_id": "job-9", "status": "running",
         "submitter_id": "alice", "answer": SECRET, "owner_alive": True},
        # backup: expire-only, never selectively erased
        {"kind": "backup", "id": "snap-1", "submitter_id": "alice",
         "location": "backups/2027-01-01", "expires_at": NOW + 86400,
         "size_bytes": 1000},
        # another submitter: untouched, never listed
        {"kind": "remote_queue", "id": "job-bob", "state": "pending",
         "submitter_id": "bob", "prompt": SECRET},
        {"kind": "cache", "key": "bobkey", "submitter_id": "bob",
         "value": SECRET},
    ]


def test_export_manifest_counts_hashes_sizes_locations_by_kind():
    plan = plan_data_subject_request("alice", records(), now=NOW)
    m = plan["export_manifest"]
    assert plan["advisory_only"] is True
    assert plan["full_erasure_claimed"] is False
    assert m["total_records"] == 8
    assert m["by_kind"]["remote_queue"]["count"] == 3
    assert m["by_kind"]["cache"]["count"] == 1
    assert m["by_kind"]["store"]["count"] == 1
    assert m["by_kind"]["checkpoint"]["count"] == 2
    assert m["by_kind"]["backup"]["count"] == 1
    assert m["total_bytes"] >= 100 + 50 + 25 + 1000
    for entry in m["records"]:
        assert len(entry["sha256"]) == 64
        int(entry["sha256"], 16)
        assert entry["location"]
        assert entry["kind"] in m["by_kind"]
    ckpt = [e for e in m["records"] if e["kind"] == "checkpoint"
            and e["record_id"] == "job-1"][0]
    assert ckpt["sha256"] == "a" * 64 and ckpt["hash_source"] == "provided"
    store = [e for e in m["records"] if e["kind"] == "store"][0]
    assert store["location"] == "task_ledger"


def test_erasure_order_queue_first_then_cache_store_checkpoint_backup():
    plan = plan_data_subject_request("alice", records(), now=NOW)
    steps = plan["erasure_plan"]["steps"]
    kinds = [s["kind"] for s in steps]
    assert kinds == sorted(
        kinds,
        key=["remote_queue", "cache", "store", "checkpoint",
              "backup"].index)
    assert [s["seq"] for s in steps] == list(range(1, len(steps) + 1))
    backup = [s for s in steps if s["kind"] == "backup"]
    assert backup and all(s["action"] == "expire_only" for s in backup)
    assert all(s["action"] == "erase" for s in steps
               if s["kind"] != "backup")


def test_live_leased_records_held_not_erased():
    plan = plan_data_subject_request("alice", records(), now=NOW)
    held = {(h["kind"], h["record_id"]) for h in plan["erasure_plan"]["held"]}
    assert ("remote_queue", "job-2") in held
    assert ("checkpoint", "job-9") in held
    stepped = {(s["kind"], s["record_id"])
               for s in plan["erasure_plan"]["steps"]}
    assert ("remote_queue", "job-2") not in stepped
    assert ("checkpoint", "job-9") not in stepped
    # expired lease is erasable
    assert ("remote_queue", "job-3") in stepped
    held_job = [h for h in plan["erasure_plan"]["held"]
                if h["record_id"] == "job-2"][0]
    assert held_job["reason"] == "live_lease"
    assert held_job["retry_after_ts"] == NOW + 600
    assert plan["completeness"]["verdict"] == "incomplete"
    assert "live_lease_held" in plan["completeness"]["reasons"]


def test_other_submitters_untouched_and_unlisted():
    plan = plan_data_subject_request("alice", records(), now=NOW)
    blob = json.dumps(plan)
    assert "job-bob" not in blob and "bobkey" not in blob
    assert "bob" not in blob
    assert plan["other_submitter_records_untouched"] == 2


def test_content_never_echoed_anywhere():
    plan = plan_data_subject_request("alice", records(), now=NOW)
    blob = json.dumps(plan)
    assert SECRET not in blob
    assert "PLANTED" not in blob
    assert "lease-xyz" not in blob  # lease ids are not needed either


def test_unknown_store_is_incomplete_and_never_erasure_planned():
    recs = records() + [{"kind": "mystery_vault", "id": "x-1",
                         "submitter_id": "alice", "content": SECRET}]
    plan = plan_data_subject_request("alice", recs, now=NOW)
    assert plan["completeness"]["verdict"] == "incomplete"
    assert "unknown_store" in plan["completeness"]["reasons"]
    assert plan["completeness"]["unknown_stores"] == ["mystery_vault"]
    assert plan["full_erasure_claimed"] is False
    assert all(s["record_id"] != "x-1"
               for s in plan["erasure_plan"]["steps"])
    assert any(h["record_id"] == "x-1"
               for h in plan["erasure_plan"]["held"])
    assert SECRET not in json.dumps(plan)


def test_unattributed_records_make_verdict_incomplete():
    recs = [{"kind": "cache", "key": "k1", "value": SECRET}]
    plan = plan_data_subject_request("alice", recs, now=NOW)
    assert plan["export_manifest"]["total_records"] == 0
    assert plan["completeness"]["verdict"] == "incomplete"
    assert "unattributed_records" in plan["completeness"]["reasons"]
    assert plan["unattributed_records"] == 1


def test_empty_is_complete_for_known_stores_but_never_full_erasure():
    plan = plan_data_subject_request("alice", [], now=NOW)
    assert plan["export_manifest"]["total_records"] == 0
    assert plan["erasure_plan"]["steps"] == []
    assert plan["completeness"]["verdict"] == \
        "complete_for_known_stores_advisory_only"
    assert plan["full_erasure_claimed"] is False


def test_clean_set_without_holds_or_backups_is_plannable():
    recs = [r for r in records()
            if r.get("id") not in ("job-2", "snap-1")
            and r.get("job_id") != "job-9"
            and r.get("submitter_id") != "bob"
            and (r.get("meta") or {}).get("submitter_id") != "bob"]
    plan = plan_data_subject_request("alice", recs, now=NOW)
    assert plan["completeness"]["verdict"] == \
        "complete_for_known_stores_advisory_only"
    assert plan["full_erasure_claimed"] is False


def test_backup_alone_blocks_complete_verdict_pending_expiry():
    recs = [{"kind": "backup", "id": "snap-1", "submitter_id": "alice",
             "expires_at": NOW + 10}]
    plan = plan_data_subject_request("alice", recs, now=NOW)
    assert plan["completeness"]["verdict"] == "incomplete"
    assert "backup_expire_only" in plan["completeness"]["reasons"]
    assert plan["erasure_plan"]["steps"][0]["action"] == "expire_only"


def test_mapping_input_by_store_and_duplicate_records_deduped():
    recs = {"remote_queue": [
                {"id": "job-1", "state": "done",
                 "meta": {"submitter_id": "alice"}, "prompt": SECRET},
                {"id": "job-1", "state": "done",
                 "meta": {"submitter_id": "alice"}, "prompt": SECRET}],
            "cache": [{"key": "k1", "submitter_id": "alice",
                       "value": SECRET}]}
    plan = plan_data_subject_request("alice", recs, now=NOW)
    assert plan["export_manifest"]["total_records"] == 2
    assert plan["duplicate_records"] == 1
    assert SECRET not in json.dumps(plan)


def test_same_id_claimed_by_two_submitters_is_held_ambiguous():
    recs = [{"kind": "store", "id": "row-1", "submitter_id": "alice"},
            {"kind": "store", "id": "row-1", "submitter_id": "bob"}]
    plan = plan_data_subject_request("alice", recs, now=NOW)
    assert plan["completeness"]["verdict"] == "incomplete"
    assert "ambiguous_attribution" in plan["completeness"]["reasons"]
    assert plan["erasure_plan"]["steps"] == []
    assert plan["erasure_plan"]["held"][0]["reason"] == \
        "ambiguous_attribution"


def test_hostile_ids_locations_and_states_are_not_echoed_raw():
    recs = [{"kind": "store", "id": SECRET, "submitter_id": "alice",
             "location": SECRET, "state": SECRET, "content": SECRET,
             "sha256": SECRET}]
    plan = plan_data_subject_request("alice", recs, now=NOW)
    blob = json.dumps(plan)
    assert SECRET not in blob and "PLANTED" not in blob
    entry = plan["export_manifest"]["records"][0]
    assert entry["record_id"].startswith("rec-")
    assert entry["state"] == "unknown"
    assert len(entry["sha256"]) == 64


def test_computed_hash_is_deterministic_and_content_sensitive():
    def one(text):
        return plan_data_subject_request(
            "alice",
            [{"kind": "cache", "key": "k", "submitter_id": "alice",
              "value": text}], now=NOW)["export_manifest"]["records"][0]
    assert one("hello")["sha256"] == one("hello")["sha256"]
    assert one("hello")["sha256"] != one("bye")["sha256"]
    assert one("hello")["hash_source"] == "computed"
    assert one("hello")["size_bytes"] == len(b"hello")


def test_leased_without_expiry_is_held_fail_closed():
    recs = [{"kind": "remote_queue", "id": "j1", "state": "leased",
             "submitter_id": "alice", "prompt": SECRET}]
    plan = plan_data_subject_request("alice", recs, now=NOW)
    assert plan["erasure_plan"]["steps"] == []
    assert plan["erasure_plan"]["held"][0]["reason"] == "live_lease"


def test_bad_inputs_raise_without_echoing():
    with pytest.raises(ValueError):
        plan_data_subject_request("", [], now=NOW)
    with pytest.raises(ValueError):
        plan_data_subject_request("alice", [{"kind": "cache"}, "nope"],
                                  now=NOW)
    with pytest.raises(ValueError):
        plan_data_subject_request("alice", [], now=float("nan"))


def test_cli_reads_json_file_and_prints_plan(tmp_path, capsys):
    path = tmp_path / "in.json"
    path.write_text(json.dumps(
        {"submitter_id": "alice", "now": NOW, "records": records()}))
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    plan = json.loads(out)
    assert plan["export_manifest"]["total_records"] == 8
    assert SECRET not in out
    # --strict surfaces incompleteness (live leases held) as exit 3
    assert main(["--strict", str(path)]) == 3
    capsys.readouterr()


def test_cli_submitter_flag_with_bare_list(tmp_path, capsys):
    path = tmp_path / "in.json"
    path.write_text(json.dumps([]))
    assert main(["--submitter", "alice", "--now", str(NOW),
                 str(path)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["submitter_id"] == "alice"
    assert plan["completeness"]["verdict"].startswith("complete_for_known")


def test_cli_bad_json_is_exit_2_without_echo(tmp_path, capsys):
    path = tmp_path / "in.json"
    path.write_text("{not json " + SECRET)
    assert main([str(path)]) == 2
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err


def test_missing_kind_is_unknown_store_not_a_crash():
    recs = [{"id": "x-1", "submitter_id": "alice", "content": SECRET},
            {"kind": "mystery_vault", "id": "x-2",
             "submitter_id": "alice", "content": SECRET}]
    plan = plan_data_subject_request("alice", recs, now=NOW)
    assert plan["completeness"]["verdict"] == "incomplete"
    assert "unknown_store" in plan["completeness"]["unknown_stores"]
    assert plan["erasure_plan"]["steps"] == []
    json.dumps(plan)  # must stay JSON-serialisable (no None keys)
    assert SECRET not in json.dumps(plan)
