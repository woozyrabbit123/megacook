"""Worker skill-matrix assignment: quality x job category x routing order.

Pure planning only: nothing is dispatched, leased, or sent anywhere, and
the plan carries ids, categories, scores and counts -- never job text.
"""
import math

import pytest

from megacook.quality import QualityStore
from megacook.worker_skill import (
    WorkerSkillError, plan_assignments, skill_matrix,
)

A = ("prov-a", "model-a")
B = ("prov-b", "model-b")
C = ("prov-c", "model-c")


def scores(**by_model):
    """{'prov-a/model-a': {'code': (quality, samples)}} -> quality mapping."""
    return {model: {cat: {"quality": q, "samples": n,
                          "effective_samples": float(n)}
                    for cat, (q, n) in cats.items()}
            for model, cats in by_model.items()}


def job(jid, category="code", **extra):
    return {"id": jid, "category": category, **extra}


# --- best fit per category ---------------------------------------------------

def test_best_measured_worker_wins_per_category():
    quality = scores(**{
        "prov-a/model-a": {"code": (0.9, 10), "extraction": (0.4, 10)},
        "prov-b/model-b": {"code": (0.6, 10), "extraction": (0.95, 10)},
    })
    plan = plan_assignments(
        [job("j1", "code"), job("j2", "extraction"), job("j3", "code")],
        [A, B], quality)
    got = {a["job_id"]: a["worker_id"] for a in plan["assignments"]}
    assert got == {"j1": "prov-a/model-a", "j2": "prov-b/model-b",
                   "j3": "prov-a/model-a"}
    assert all(a["basis"] == "measured" for a in plan["assignments"])
    assert plan["by_category"]["code"]["worker_id"] == "prov-a/model-a"
    assert plan["by_category"]["code"]["assigned"] == 2
    assert plan["by_category"]["extraction"]["worker_id"] == "prov-b/model-b"
    assert plan["counts"] == {"jobs": 3, "assigned": 3, "unassigned": 0,
                              "workers": 2, "categories": 2}
    assert plan["by_worker"]["prov-a/model-a"]["assigned"] == 2
    assert plan["unassigned"] == []


def test_category_aliases_and_job_shapes_compose():
    # Batch records carry id+category/task; queue jobs carry kind/meta/state.
    quality = scores(**{"prov-a/model-a": {"code": (0.9, 5)}})
    plan = plan_assignments([
        {"id": "batch-1", "task": "coding"},
        {"id": "queue-1", "kind": "prompt", "state": "pending",
         "meta": {"category": "code"}, "prompt": "secret prompt text"},
        ("tuple-1", "code"),
    ], [A], quality)
    assert [a["job_id"] for a in plan["assignments"]] == [
        "batch-1", "queue-1", "tuple-1"]
    assert all(a["category"] == "code" for a in plan["assignments"])
    assert "secret prompt text" not in repr(plan)


def test_quality_store_composes_directly(tmp_path):
    store = QualityStore(tmp_path / "quality.json")
    for _ in range(5):
        store.record("prov-a/model-a", "code", 1.0)
        store.record("prov-b/model-b", "code", 0.0)
    plan = plan_assignments([job("j1")], [B, A], store)
    assert plan["assignments"][0]["worker_id"] == "prov-a/model-a"
    assert plan["assignments"][0]["samples"] == 5


def test_worker_keyed_scores_and_worker_dicts():
    workers = [
        {"worker_id": "rig-1", "provider": "prov-a", "model": "model-a"},
        {"worker_id": "rig-2", "provider": "prov-b", "model": "model-b"},
    ]
    quality = scores(**{"rig-2": {"code": (0.9, 8)},
                        "rig-1": {"code": (0.5, 8)}})
    plan = plan_assignments([job("j1")], workers, quality)
    row = plan["assignments"][0]
    assert row["worker_id"] == "rig-2"
    assert row["provider"] == "prov-b" and row["model"] == "prov-b/model-b"


# --- thin samples ------------------------------------------------------------

def test_thin_perfect_score_does_not_beat_measured_good_score():
    quality = scores(**{
        "prov-a/model-a": {"code": (1.0, 1)},    # thin
        "prov-b/model-b": {"code": (0.8, 20)},   # measured
    })
    plan = plan_assignments([job("j1")], [A, B], quality)
    assert plan["assignments"][0]["worker_id"] == "prov-b/model-b"
    assert plan["assignments"][0]["basis"] == "measured"


def test_thin_sample_fallback_when_nothing_measured():
    quality = scores(**{
        "prov-a/model-a": {"code": (0.9, 1)},
        "prov-b/model-b": {"code": (0.6, 2)},
    })
    plan = plan_assignments([job("j1")], [A, B], quality)
    row = plan["assignments"][0]
    # Shrinkage: 0.9 on 1 sample and 0.6 on 2 both pull toward the prior;
    # the stronger thin signal still wins, labelled as a fallback.
    assert row["worker_id"] == "prov-a/model-a"
    assert row["basis"] == "thin_sample_fallback"


def test_no_quality_data_falls_back_to_routing_order():
    plan = plan_assignments([job("j1"), job("j2", "chat")], [B, A, C])
    assert [a["worker_id"] for a in plan["assignments"]] == [
        "prov-b/model-b", "prov-b/model-b"]
    assert all(a["basis"] == "thin_sample_fallback"
               for a in plan["assignments"])
    assert all(a["quality"] is None and a["samples"] == 0
               for a in plan["assignments"])


def test_thin_fallback_can_be_refused():
    quality = scores(**{"prov-a/model-a": {"code": (1.0, 1)}})
    plan = plan_assignments([job("j1")], [A], quality,
                            allow_thin_fallback=False)
    assert plan["assignments"] == []
    assert plan["unassigned"] == [{"job_id": "j1", "category": "code",
                                   "reason": "thin_sample_only"}]
    assert plan["by_category"]["code"]["worker_id"] is None
    assert plan["by_category"]["code"]["reason"] == "thin_sample_only"


def test_min_samples_gate_is_configurable():
    quality = scores(**{"prov-a/model-a": {"code": (0.9, 2)}})
    plan = plan_assignments([job("j1")], [A], quality, min_samples=2)
    assert plan["assignments"][0]["basis"] == "measured"


# --- unassigned reasons ------------------------------------------------------

def test_unassigned_reasons_are_specific():
    workers = [
        {"worker_id": "w-code", "provider": "p", "model": "m1",
         "categories": ["code"]},
        {"worker_id": "w-down", "provider": "p", "model": "m2",
         "available": False},
    ]
    plan = plan_assignments([
        job("j-nocat", None),
        job("j-badcat", "!!!"),
        job("j-nofit", "extraction"),
        {"id": "j-done", "category": "code", "state": "leased"},
        {"id": "j-pin", "category": "code", "model": "p/missing"},
    ], workers)
    reasons = {u["job_id"]: u["reason"] for u in plan["unassigned"]}
    assert reasons == {
        "j-nocat": "missing_category",
        "j-badcat": "invalid_category",
        "j-nofit": "no_worker_for_category",
        "j-done": "not_pending",
        "j-pin": "pinned_model_unavailable",
    }
    assert plan["counts"]["assigned"] == 0


def test_no_candidates_and_all_unavailable():
    assert plan_assignments([job("j1")], [])["unassigned"][0]["reason"] \
        == "no_candidates"
    down = [{"worker_id": "w1", "model": "m1", "available": False}]
    plan = plan_assignments([job("j1")], down)
    assert plan["unassigned"][0]["reason"] == "no_available_worker"


def test_pinned_model_restricts_choice():
    quality = scores(**{"prov-a/model-a": {"code": (0.99, 10)},
                        "prov-b/model-b": {"code": (0.5, 10)}})
    plan = plan_assignments(
        [{"id": "j1", "category": "code", "model": "model-b"}],
        [A, B], quality)
    assert plan["assignments"][0]["worker_id"] == "prov-b/model-b"


def test_min_quality_gate():
    quality = scores(**{"prov-a/model-a": {"code": (0.3, 20)}})
    plan = plan_assignments([job("j1")], [A], quality, min_quality=0.5)
    assert plan["unassigned"][0]["reason"] == "below_min_quality"
    ok = plan_assignments([job("j1")], [A], quality, min_quality=0.2)
    assert ok["counts"]["assigned"] == 1


# --- capacity ----------------------------------------------------------------

def test_capacity_spills_to_next_best_then_exhausts():
    quality = scores(**{"prov-a/model-a": {"code": (0.9, 10)},
                        "prov-b/model-b": {"code": (0.8, 10)}})
    workers = [
        {"worker_id": "w-a", "provider": "prov-a", "model": "model-a",
         "capacity": 1},
        {"worker_id": "w-b", "provider": "prov-b", "model": "model-b",
         "capacity": 1},
    ]
    # Worker-keyed lookup misses; model-keyed scores still apply.
    plan = plan_assignments([job("j1"), job("j2"), job("j3")],
                            workers, quality)
    assert [a["worker_id"] for a in plan["assignments"]] == ["w-a", "w-b"]
    assert plan["unassigned"] == [{"job_id": "j3", "category": "code",
                                   "reason": "capacity_exhausted"}]
    # Best-fit for the category is still w-a even though it filled up.
    assert plan["by_category"]["code"]["worker_id"] == "w-a"
    assert plan["by_worker"]["w-a"]["capacity"] == 1


def test_max_per_worker_caps_everyone():
    plan = plan_assignments([job("j1"), job("j2"), job("j3")], [A, B],
                            max_per_worker=1)
    assert plan["counts"]["assigned"] == 2
    assert plan["unassigned"][0]["reason"] == "capacity_exhausted"


# --- hostile inputs ----------------------------------------------------------

def test_nan_inf_and_bool_scores_never_win():
    quality = {
        "prov-a/model-a": {"code": {"quality": float("nan"), "samples": 99}},
        "prov-b/model-b": {"code": {"quality": float("inf"), "samples": 99}},
        "prov-c/model-c": {"code": {"quality": 0.7, "samples": 10}},
    }
    plan = plan_assignments([job("j1")], [A, B, C], quality)
    row = plan["assignments"][0]
    assert row["worker_id"] == "prov-c/model-c"
    assert math.isfinite(row["adjusted_quality"])
    booly = {"prov-a/model-a": {"code": {"quality": True, "samples": True}}}
    plan = plan_assignments([job("j1")], [A], booly)
    assert plan["assignments"][0]["quality"] is None
    assert plan["assignments"][0]["basis"] == "thin_sample_fallback"


def test_out_of_range_and_malformed_scores_are_ignored_not_clamped():
    quality = {
        "prov-a/model-a": {"code": {"quality": 7.5, "samples": 50}},
        "prov-b/model-b": {"code": "great"},
        "prov-c/model-c": {"code": {"quality": 0.6, "samples": -3}},
    }
    plan = plan_assignments([job("j1")], [A, B, C], quality)
    # None of these is measured evidence; routing order decides the fallback.
    assert plan["assignments"][0]["worker_id"] == "prov-a/model-a"
    assert plan["assignments"][0]["basis"] == "thin_sample_fallback"


def test_ties_break_by_routing_order_deterministically():
    quality = scores(**{"prov-a/model-a": {"code": (0.8, 10)},
                        "prov-b/model-b": {"code": (0.8, 10)}})
    for _ in range(3):
        plan = plan_assignments([job("j1")], [B, A], quality)
        assert plan["assignments"][0]["worker_id"] == "prov-b/model-b"


def test_catastrophic_record_demotes_measured_worker():
    quality = scores(**{"prov-a/model-a": {"code": (0.95, 10)},
                        "prov-b/model-b": {"code": (0.8, 10)}})
    quality["prov-a/model-a"]["code"]["catastrophic"] = 3
    plan = plan_assignments([job("j1")], [A, B], quality)
    assert plan["assignments"][0]["worker_id"] == "prov-b/model-b"


def test_empty_inputs():
    plan = plan_assignments([], [A])
    assert plan["counts"] == {"jobs": 0, "assigned": 0, "unassigned": 0,
                              "workers": 1, "categories": 0}
    assert plan_assignments([], [])["assignments"] == []
    assert skill_matrix([], ["code"]) == []
    assert skill_matrix([A], []) == []


def test_duplicates_and_malformed_shapes_raise():
    with pytest.raises(WorkerSkillError):
        plan_assignments([job("j1"), job("j1")], [A])
    with pytest.raises(WorkerSkillError):
        plan_assignments([job("j1")], [A, A])
    with pytest.raises(WorkerSkillError):
        plan_assignments([{"category": "code"}], [A])          # no id
    with pytest.raises(WorkerSkillError):
        plan_assignments([job("j1")], [{"capacity": 2}])       # no identity
    with pytest.raises(WorkerSkillError):
        plan_assignments("j1", [A])                            # not job list
    with pytest.raises(WorkerSkillError):
        plan_assignments([job("j1")], [A], min_quality=float("nan"))
    with pytest.raises(WorkerSkillError):
        plan_assignments([job("j1")], [A], min_samples=-1)
    with pytest.raises(WorkerSkillError):
        plan_assignments([job("j1")],
                         [{"worker_id": "w", "model": "m", "capacity": -1}])


def test_huge_inputs_are_bounded():
    with pytest.raises(WorkerSkillError):
        plan_assignments((job(f"j{i}") for i in range(100_000)), [A])
    with pytest.raises(WorkerSkillError):
        plan_assignments([job("j1")],
                         [(f"p{i}", f"m{i}") for i in range(5_000)])
    with pytest.raises(WorkerSkillError):
        plan_assignments([job("x" * 5_000)], [A])


def test_huge_sample_counts_do_not_overflow_ranking():
    quality = scores(**{"prov-a/model-a": {"code": (0.9, 10**18)},
                        "prov-b/model-b": {"code": (0.8, 10)}})
    plan = plan_assignments([job("j1")], [A, B], quality)
    row = plan["assignments"][0]
    assert row["worker_id"] == "prov-a/model-a"
    assert row["samples"] <= 1_000_000
    assert math.isfinite(row["adjusted_quality"])


def test_inputs_are_not_mutated_and_nothing_dispatches():
    jobs = [job("j1", prompt="do the thing")]
    workers = [{"worker_id": "w1", "provider": "p", "model": "m",
                "token": "should-not-leak"}]
    plan = plan_assignments(jobs, workers)
    assert jobs == [{"id": "j1", "category": "code",
                     "prompt": "do the thing"}]
    assert "should-not-leak" not in repr(plan)
    assert "do the thing" not in repr(plan)


# --- skill matrix ------------------------------------------------------------

def test_skill_matrix_ranks_each_category():
    quality = scores(**{
        "prov-a/model-a": {"code": (0.9, 10), "extraction": (0.4, 10)},
        "prov-b/model-b": {"code": (0.6, 10), "extraction": (0.95, 10)},
    })
    rows = skill_matrix([A, B], ["coding", "extraction"], quality)
    by = {(r["category"], r["worker_id"]): r for r in rows}
    assert by[("code", "prov-a/model-a")]["rank"] == 1
    assert by[("code", "prov-b/model-b")]["rank"] == 2
    assert by[("extraction", "prov-b/model-b")]["rank"] == 1
    assert by[("code", "prov-a/model-a")]["sufficient"] is True
    assert by[("code", "prov-a/model-a")]["samples"] == 10
    with pytest.raises(WorkerSkillError):
        skill_matrix([A], ["!!!"])
