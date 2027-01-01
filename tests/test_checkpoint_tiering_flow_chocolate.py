"""Checkpoint storage-tiering planner: advisory only, fail-safe tiers."""
import json
import math

import pytest

from megacook.checkpoint_tiering_flow import main, plan_tiering

DAY = 86400


def cp(cid, job="j1", age_days=0, size=100, state="done", likelihood=0.0):
    return {"id": cid, "job": job, "age_seconds": age_days * DAY,
            "size_bytes": size, "state": state,
            "restore_likelihood": likelihood}


def tiers(plan):
    return {e["id"]: e["tier"] for e in plan["entries"]}


def test_single_checkpoint_always_hot():
    plan = plan_tiering([cp("only", age_days=365, size=10**12)])
    assert tiers(plan) == {"only": "hot"}
    assert plan["tiers"]["hot"]["bytes"] == 10**12
    assert plan["advisory_only"] is True


def test_newest_per_job_hot_others_tier_by_age_and_likelihood():
    plan = plan_tiering([
        cp("new", age_days=0), cp("mid", age_days=3),
        cp("old", age_days=10), cp("ancient", age_days=60),
        cp("other-job-newest", job="j2", age_days=90),
    ])
    # j2's only checkpoint is hot despite being 90d old (newest per job).
    assert tiers(plan) == {"new": "hot", "mid": "warm", "old": "cold",
                           "ancient": "delete-candidate",
                           "other-job-newest": "hot"}
    assert plan["tiers"]["delete-candidate"]["bytes_reclaimed"] == 100
    assert plan["tiers"]["warm"]["bytes_reclaimed"] == 100
    assert plan["tiers"]["hot"]["bytes_reclaimed"] == 0
    assert plan["total_bytes"] == 500
    assert plan["bytes_freed_if_deleted"] == 100
    assert plan["bytes_reclaimed_from_hot"] == 300


def test_live_and_unknown_states_always_hot():
    plan = plan_tiering([
        cp("anchor", age_days=0),
        cp("run", age_days=90, state="running"),
        cp("claim", age_days=90, state="claimed"),
        cp("resume", age_days=90, state="resumable"),
        cp("weird", age_days=90, state="half-migrated-secret-state"),
        cp("nostate", age_days=90, state=None),
    ])
    assert set(tiers(plan).values()) == {"hot"}
    # Unknown state strings are never echoed back.
    assert "half-migrated" not in json.dumps(plan)
    assert {e["state"] for e in plan["entries"]} <= {
        "done", "running", "claimed", "resumable", "unknown"}


def test_corrupt_quarantined_never_deleted_and_next_newest_hot():
    plan = plan_tiering([
        cp("bad", age_days=0, state="corrupt"),
        cp("good", age_days=90),
        cp("older", age_days=91),
    ])
    assert tiers(plan)["bad"] == "quarantined"
    assert tiers(plan)["good"] == "hot"  # newest usable per job
    assert plan["tiers"]["quarantined"]["bytes_reclaimed"] == 0
    assert "bad" not in plan["reclaim_order"]


def test_high_restore_likelihood_never_cold_or_deleted():
    plan = plan_tiering([
        cp("anchor", age_days=0),
        cp("likely", age_days=365, likelihood=0.9),
        cp("maybe", age_days=365, likelihood=0.2),
        cp("unlikely", age_days=365, likelihood=0.01),
    ])
    assert tiers(plan)["likely"] == "warm"
    assert tiers(plan)["maybe"] == "cold"
    assert tiers(plan)["unlikely"] == "delete-candidate"


@pytest.mark.parametrize("bad_size", [math.nan, math.inf, -1, True, "100",
                                      10**30, None])
def test_hostile_size_is_hot_and_excluded_from_bytes(bad_size):
    plan = plan_tiering([cp("anchor", age_days=0),
                         cp("bad", age_days=365, size=bad_size)])
    assert tiers(plan)["bad"] == "hot"
    entry = next(e for e in plan["entries"] if e["id"] == "bad")
    assert entry["size_bytes"] is None
    assert plan["unknown_size_count"] == 1
    assert plan["total_bytes"] == 100
    json.dumps(plan, allow_nan=False)


@pytest.mark.parametrize("bad_age", [math.nan, math.inf, -5, "old", None])
def test_hostile_age_is_hot(bad_age):
    row = cp("bad", age_days=365)
    row["age_seconds"] = bad_age
    plan = plan_tiering([cp("anchor", age_days=0), row])
    assert tiers(plan)["bad"] == "hot"


@pytest.mark.parametrize("bad_like", [math.nan, math.inf, -0.1, 1.5, "high", None])
def test_hostile_likelihood_never_deleted(bad_like):
    plan = plan_tiering([cp("anchor", age_days=0),
                         cp("bad", age_days=365, likelihood=bad_like)])
    assert tiers(plan)["bad"] == "cold"  # aged, but likelihood unproven


def test_huge_valid_sizes_sum_exactly():
    big = 2**62
    plan = plan_tiering([cp("anchor", age_days=0, size=big),
                         cp("old", age_days=365, size=big)])
    assert plan["total_bytes"] == 2 * big
    assert plan["bytes_freed_if_deleted"] == big


def test_inventory_aliases_and_timestamps():
    now = 1_000_000_000
    plan = plan_tiering([
        {"checkpoint_id": "a", "job_id": "j", "status": "done",
         "created_at": now - 3600, "size": 5, "likelihood": 0},
        {"checkpoint_id": "b", "job_id": "j", "status": "failed",
         "updated_at": now - 60 * DAY, "size": 7, "likelihood": 0},
    ], now=now)
    assert tiers(plan) == {"a": "hot", "b": "delete-candidate"}


def test_duplicate_ids_quarantined_not_deleted():
    plan = plan_tiering([cp("dup", age_days=0), cp("dup", age_days=365)])
    assert [e["tier"] for e in plan["entries"]] == ["hot", "quarantined"]


def test_missing_id_or_job_never_deleted():
    plan = plan_tiering([cp("anchor", age_days=0),
                         {"age_seconds": 365 * DAY, "size_bytes": 5,
                          "state": "done", "restore_likelihood": 0}])
    assert plan["entries"][1]["tier"] == "hot"
    assert plan["entries"][1]["id"] is None


def test_disk_and_backup_shapes_project_free_space():
    plan = plan_tiering(
        [cp("anchor", age_days=0, size=100),
         cp("old", age_days=365, size=400)],
        disk={"total_bytes": 1000, "free_bytes": 100},
        backup=[{"size_bytes": 50}, {"size_bytes": 25}],
        target_free_bytes=600)
    assert plan["disk"]["free_bytes"] == 100
    assert plan["disk"]["projected_free_bytes"] == 500
    assert plan["disk"]["shortfall_bytes"] == 100  # pressure never escalates
    assert plan["backup"]["bytes"] == 75
    assert plan["backup"]["snapshots"] == 2
    assert tiers(plan)["anchor"] == "hot"


def test_invalid_disk_shape_reported_unknown_not_crash():
    plan = plan_tiering([cp("a")], disk={"free_bytes": math.nan},
                        backup={"bytes": -1})
    assert plan["disk"]["free_bytes"] is None
    assert plan["disk"]["projected_free_bytes"] is None
    assert plan["backup"]["bytes"] is None


def test_reclaim_order_oldest_largest_first():
    plan = plan_tiering([
        cp("anchor", age_days=0),
        cp("small-older", age_days=100, size=10),
        cp("big-old", age_days=90, size=999),
        cp("big-older", age_days=100, size=999),
    ])
    assert plan["reclaim_order"] == ["big-older", "small-older", "big-old"]


def test_no_sensitive_fields_echoed():
    row = cp("a", age_days=365)
    row.update({"prompt": "SECRET", "path": "/home/x", "error": "boom"})
    plan = plan_tiering([cp("anchor", age_days=0), row])
    assert "SECRET" not in json.dumps(plan)
    assert "/home/x" not in json.dumps(plan)


def test_empty_and_bad_params():
    plan = plan_tiering([])
    assert plan["total_bytes"] == 0 and plan["entries"] == []
    with pytest.raises(ValueError):
        plan_tiering([], warm_after_seconds=10, cold_after_seconds=5)
    with pytest.raises(ValueError):
        plan_tiering([], delete_likelihood_below=2)
    with pytest.raises(ValueError):
        plan_tiering("not-a-list")


def test_cli_json_round_trip(tmp_path, capsys):
    src = tmp_path / "in.json"
    src.write_text(json.dumps({"checkpoints": [
        cp("anchor", age_days=0), cp("old", age_days=365)],
        "disk": {"total": 1000, "free": 10}}))
    assert main(["--input", str(src), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert tiers(out)["old"] == "delete-candidate"
    assert out["disk"]["projected_free_bytes"] == 110


def test_cli_rejects_nan_constant(tmp_path, capsys):
    src = tmp_path / "in.json"
    src.write_text('[{"id": "a", "size_bytes": NaN}]')
    assert main(["--input", str(src), "--json"]) == 2
    assert "error" in capsys.readouterr().err
