"""Backup integrity scrub planner: coverage, ordering, budget, quarantine."""
import copy
import json
import math

import pytest

from megacook.backup_scrub_flow import (
    apply_scrub_results,
    classify_observation,
    plan_scrub,
)

NOW = 1_800_000_000.0
DAY = 86400.0
SUM_A = "a" * 64
SUM_B = "b" * 64
SUM_C = "c" * 64
SUM_D = "d" * 64


def rec(rid, created_days_ago, size=1_000_000, checksum=SUM_A,
        verified_days_ago=None, result=None):
    return {
        "id": rid,
        "created_at": NOW - created_days_ago * DAY,
        "size_bytes": size,
        "checksum": checksum,
        "last_verified_at": (None if verified_days_ago is None
                             else NOW - verified_days_ago * DAY),
        "last_result": result,
    }


def plan(backups, **kw):
    kw.setdefault("now", NOW)
    kw.setdefault("budget_bytes", 10_000_000)
    return plan_scrub(backups, **kw)


# --- ordering: newest first, then oldest-unverified -----------------------

def test_newest_always_first_even_if_recently_verified():
    backups = [rec("old", 30), rec("new", 1, verified_days_ago=0.1, result="ok"),
               rec("mid", 10)]
    out = plan(backups)
    assert [s["id"] for s in out["schedule"]] == ["new", "old", "mid"]
    assert out["schedule"][0]["reason"] == "newest"
    assert out["newest_id"] == "new"


def test_oldest_unverified_first_then_stale():
    backups = [
        rec("new", 0.5, verified_days_ago=0.1, result="ok"),
        rec("stale", 40, verified_days_ago=20, result="ok"),
        rec("unv-young", 5),
        rec("unv-old", 50),
        rec("fresh", 3, verified_days_ago=1, result="ok"),
    ]
    out = plan(backups)
    assert [s["id"] for s in out["schedule"]] == [
        "new", "unv-old", "unv-young", "stale"]
    assert [s["reason"] for s in out["schedule"][1:]] == [
        "unverified", "unverified", "stale"]


def test_tie_break_deterministic_by_id():
    backups = [rec("b", 5), rec("a", 5), rec("c", 1)]
    out = plan(backups)
    assert [s["id"] for s in out["schedule"]] == ["c", "a", "b"]


# --- corrupt quarantine / unknown checksum --------------------------------

def test_corrupt_quarantined_never_deleted_or_scheduled():
    backups = [rec("bad", 2, verified_days_ago=1, result="corrupt"),
               rec("good", 1)]
    out = plan(backups)
    assert [s["id"] for s in out["schedule"]] == ["good"]
    assert out["quarantine"] == [{
        "id": "bad", "action": "quarantine", "delete": False,
        "reason": "corrupt"}]
    assert out["ok"] is False
    assert out["coverage"]["corrupt"] == 1


def test_corrupt_newest_quarantined_next_newest_verified_first():
    backups = [rec("bad-new", 0.1, verified_days_ago=0.05, result="corrupt"),
               rec("older", 5), rec("oldest", 9)]
    out = plan(backups)
    assert out["schedule"][0]["id"] == "older"
    assert out["schedule"][0]["reason"] == "newest"
    assert out["quarantine"][0]["id"] == "bad-new"


def test_unknown_checksum_flagged_unverifiable():
    for checksum in (None, "", "not-a-hash", "a" * 63, 12345):
        backups = [rec("legacy", 2, checksum=checksum), rec("good", 1)]
        out = plan(backups)
        assert [u["id"] for u in out["unverifiable"]] == ["legacy"], checksum
        assert out["unverifiable"][0]["delete"] is False
        assert out["unverifiable"][0]["reason"] == "unknown_checksum"
        assert [s["id"] for s in out["schedule"]] == ["good"]
        assert out["ok"] is False


def test_empty_backup_quarantined():
    out = plan([rec("empty", 1, size=0), rec("good", 2)])
    assert out["quarantine"][0]["id"] == "empty"
    assert out["quarantine"][0]["delete"] is False


def test_uppercase_checksum_accepted_and_normalised():
    out = plan([rec("x", 1, checksum="A" * 64)])
    assert out["schedule"][0]["checksum_prefix"] == "a" * 12


# --- I/O budget vs live load ----------------------------------------------

def test_live_load_shrinks_effective_budget():
    backups = [rec("new", 1, size=1_000_000),
               rec("old", 10, size=1_000_000)]
    out = plan(backups, budget_bytes=4_000_000, live_load=0.75)
    assert out["effective_budget_bytes"] == 1_000_000
    assert [s["id"] for s in out["schedule"]] == ["new"]
    assert [d["id"] for d in out["deferred"]] == ["old"]


def test_high_load_pauses_all_but_newest():
    backups = [rec("new", 1), rec("old", 10)]
    out = plan(backups, live_load=0.95)
    assert out["load_paused"] is True
    assert [s["id"] for s in out["schedule"]] == ["new"]
    assert out["schedule"][0]["mode"] == "full"


def test_newest_may_exceed_effective_but_not_hard_budget():
    backups = [rec("new", 1, size=3_000_000), rec("old", 10)]
    out = plan(backups, budget_bytes=4_000_000, live_load=0.75)
    first = out["schedule"][0]
    assert first["mode"] == "full" and first["bytes_to_read"] == 3_000_000
    assert out["over_effective_budget"] is True
    assert [d["id"] for d in out["deferred"]] == ["old"]


def test_oversized_backup_sampled_not_claimed_verified():
    backups = [rec("new", 1, size=100_000_000)]
    out = plan(backups, budget_bytes=10_000_000)
    first = out["schedule"][0]
    assert first["mode"] == "sample"
    assert first["bytes_to_read"] == 10_000_000
    assert first["completes_verification"] is False
    assert 0 <= first["sample_offset"] <= 90_000_000


def test_sample_offset_rotates_over_time_deterministically():
    backups = [rec("new", 30, size=100_000_000)]
    a = plan(backups, budget_bytes=10_000_000, window_seconds=3600)
    b = plan(backups, budget_bytes=10_000_000, window_seconds=3600)
    later = plan_scrub(backups, now=NOW + 3600, budget_bytes=10_000_000,
                       window_seconds=3600)
    assert a["schedule"][0]["sample_offset"] == b["schedule"][0]["sample_offset"]
    assert later["schedule"][0]["sample_offset"] != a["schedule"][0]["sample_offset"]


def test_sample_cap_lets_later_smaller_backups_run():
    backups = [rec("new", 1, size=1_000_000),
               rec("huge-old", 50, size=100_000_000),
               rec("small", 40, size=1_000_000)]
    out = plan(backups, budget_bytes=10_000_000, sample_fraction=0.05)
    by_id = {s["id"]: s for s in out["schedule"]}
    assert by_id["huge-old"]["mode"] == "sample"
    assert by_id["huge-old"]["bytes_to_read"] == 5_000_000
    assert by_id["small"]["mode"] == "full"
    assert out["planned_bytes"] <= 10_000_000


def test_max_items_caps_schedule():
    backups = [rec("a", 1), rec("b", 2), rec("c", 3)]
    out = plan(backups, max_items=2)
    assert len(out["schedule"]) == 2
    assert len(out["deferred"]) == 1


# --- coverage over time ----------------------------------------------------

def test_coverage_counts_and_projection():
    backups = [
        rec("new", 1, size=2_000_000, verified_days_ago=0.5, result="ok"),
        rec("done", 10, size=2_000_000, verified_days_ago=1, result="ok"),
        rec("todo", 20, size=6_000_000),
        rec("bad", 30, verified_days_ago=1, result="corrupt"),
        rec("legacy", 40, checksum=None),
    ]
    out = plan(backups, budget_bytes=3_000_000, window_seconds=3600)
    cov = out["coverage"]
    assert cov["total"] == 5 and cov["verifiable"] == 4
    assert cov["verified_ok"] == 2 and cov["unverified"] == 1
    assert cov["corrupt"] == 1 and cov["unverifiable"] == 1
    assert cov["coverage_pct"] == pytest.approx(50.0, abs=0.01)
    assert cov["remaining_bytes"] == 6_000_000
    assert cov["projected_windows"] == 2
    assert cov["projected_seconds"] == 7200
    assert cov["stalled"] is False


def test_projection_stalled_under_full_load():
    backups = [rec("new", 1, verified_days_ago=0.1, result="ok"),
               rec("todo", 20)]
    out = plan(backups, live_load=1.0)
    assert out["coverage"]["projected_windows"] is None
    assert out["coverage"]["stalled"] is True


def test_verified_before_creation_does_not_count():
    b = rec("x", 5, verified_days_ago=10, result="ok")
    out = plan([b, rec("new", 1)])
    assert out["coverage"]["verified_ok"] == 0
    assert "x" in [s["id"] for s in out["schedule"]]


def test_empty_input():
    out = plan([])
    assert out["schedule"] == [] and out["newest_id"] is None
    assert out["coverage"]["total"] == 0
    assert out["coverage"]["coverage_pct"] is None
    assert out["ok"] is True


# --- classify / apply results ---------------------------------------------

def test_classify_observation():
    assert classify_observation(SUM_A, SUM_A) == "ok"
    assert classify_observation(SUM_A, "A" * 64) == "ok"
    assert classify_observation(SUM_A, SUM_B) == "corrupt"
    assert classify_observation(None, SUM_A) == "unverifiable"
    assert classify_observation(SUM_A, None) == "unverifiable"
    assert classify_observation(SUM_A, "junk") == "unverifiable"
    assert classify_observation("junk", SUM_A) == "unverifiable"


def test_apply_results_quarantines_corrupt_keeps_everything():
    backups = [rec("a", 1, checksum=SUM_A), rec("b", 2, checksum=SUM_B),
               rec("c", 3, checksum=None), rec("d", 4, checksum=SUM_D)]
    out = apply_scrub_results(
        backups, {"a": SUM_A, "b": SUM_C, "c": SUM_C, "d": None}, now=NOW)
    assert out["verified"] == ["a"]
    assert out["corrupt"] == ["b"]
    assert [u["id"] for u in out["unverifiable"]] == ["c", "d"]
    assert out["quarantine"][0]["delete"] is False
    by_id = {r["id"]: r for r in out["records"]}
    assert set(by_id) == {"a", "b", "c", "d"}  # never delete
    assert by_id["a"]["last_result"] == "ok"
    assert by_id["a"]["last_verified_at"] == NOW
    assert by_id["b"]["last_result"] == "corrupt"
    assert by_id["d"]["last_result"] is None  # read failure != corrupt


def test_apply_results_unknown_id_rejected_without_echo():
    with pytest.raises(ValueError) as exc:
        apply_scrub_results([rec("a", 1)], {"secret-id-xyz": SUM_A}, now=NOW)
    assert "secret-id-xyz" not in str(exc.value)


# --- validation / no secret echo / purity ---------------------------------

@pytest.mark.parametrize("kw", [
    {"budget_bytes": 0}, {"budget_bytes": -1}, {"budget_bytes": True},
    {"budget_bytes": 1.5}, {"live_load": -0.1}, {"live_load": 1.1},
    {"live_load": math.nan}, {"live_load": True},
    {"window_seconds": 0}, {"reverify_after_seconds": -1},
    {"sample_fraction": 0}, {"sample_fraction": 1.5},
    {"max_items": 0}, {"now": math.inf}, {"now": -1},
])
def test_invalid_plan_params_rejected(kw):
    args = {"now": NOW, "budget_bytes": 10_000_000}
    args.update(kw)
    with pytest.raises(ValueError):
        plan_scrub([rec("a", 1)], **args)


@pytest.mark.parametrize("bad", [
    {"id": "", "created_at": NOW, "size_bytes": 1},
    {"id": "x", "created_at": NOW, "size_bytes": -1},
    {"id": "x", "created_at": NOW, "size_bytes": True},
    {"id": "x", "created_at": math.nan, "size_bytes": 1},
    {"id": "x", "created_at": NOW + 10 * DAY, "size_bytes": 1},
    {"id": "x", "size_bytes": 1},
    {"created_at": NOW, "size_bytes": 1},
    {"id": "x", "created_at": NOW, "size_bytes": 1, "last_result": "fine"},
    "not-a-dict",
])
def test_invalid_records_rejected(bad):
    with pytest.raises(ValueError):
        plan([bad])


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError):
        plan([rec("a", 1), rec("a", 2)])


def test_error_messages_do_not_echo_values():
    bad = rec("x", 1)
    bad["size_bytes"] = "hunter2-secret"
    with pytest.raises(ValueError) as exc:
        plan([bad])
    assert "hunter2" not in str(exc.value)


def test_extra_secret_fields_never_echoed_and_input_not_mutated():
    backups = [rec("a", 1), rec("b", 2)]
    backups[0]["api_key"] = "sk-live-secret"
    backups[0]["config"] = "password=hunter2"
    snapshot = copy.deepcopy(backups)
    out = plan(backups)
    assert backups == snapshot
    blob = json.dumps(out)
    assert "sk-live-secret" not in blob and "hunter2" not in blob
    applied = apply_scrub_results(backups, {"a": SUM_A}, now=NOW)
    assert "sk-live-secret" not in json.dumps(applied)


def test_output_json_serialisable():
    out = plan([rec("a", 1), rec("b", 2, checksum=None),
                rec("c", 3, result="corrupt", verified_days_ago=1)])
    json.dumps(out)


def test_coverage_never_100_with_corrupt_present():
    out = plan([rec("good", 1, verified_days_ago=0.1, result="ok"),
                rec("bad", 2, verified_days_ago=1, result="corrupt")])
    assert out["coverage"]["coverage_pct"] == 50.0


def test_apply_empty_backup_never_verified():
    out = apply_scrub_results([rec("e", 1, size=0)], {"e": SUM_A}, now=NOW)
    assert out["verified"] == [] and out["quarantine"][0]["delete"] is False


def test_absurd_sizes_rejected():
    with pytest.raises(ValueError):
        plan([rec("x", 1, size=10 ** 30)])
    with pytest.raises(ValueError):
        plan([rec("x", 1)], budget_bytes=10 ** 30)
