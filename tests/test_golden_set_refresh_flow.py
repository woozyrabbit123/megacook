"""Tests for megacook.golden_set_refresh_flow (offline planner, £0)."""
import copy
import json
import math

import pytest

from megacook.golden_set_refresh_flow import (
    GoldenSetRefreshError,
    case_ref,
    plan_golden_set_refresh,
    plan_to_json,
)

NOW = 1_700_000_000.0
DAY = 86400.0


def case(cid, *, category="shell", difficulty="easy", age_days=1,
         provenance="builtin", prompt=None, **extra):
    row = {
        "id": cid,
        "prompt": prompt if prompt is not None
        else f"unique task wording for {cid} alpha beta gamma",
        "category": category,
        "difficulty": difficulty,
        "oracle": {"type": "equals", "expected": "ok"},
        "provenance": provenance,
        "added_at_ts": NOW - age_days * DAY,
    }
    row.update(extra)
    return row


def plan(existing, candidates=(), **kw):
    kw.setdefault("now", NOW)
    kw.setdefault("size_budget", 10)
    return plan_golden_set_refresh(existing, candidates, **kw)


def ids(rows):
    return [r["id"] for r in rows if "id" in r]


# --- staleness: age + drift + failure history ------------------------------

def test_fresh_case_kept_and_exportable():
    out = plan([case("shell-one")])
    assert ids(out["keep"]) == ["shell-one"]
    assert out["exportable_ids"] == ["shell-one"]
    assert out["spend"] == 0
    assert out["size"] == {"before": 1, "after": 1, "budget": 10,
                           "over_budget": False}


def test_stale_by_age_drift_and_failures_retired_with_reasons():
    old = case("shell-old", age_days=400, drift_score=0.9,
               history={"runs": 20, "failures": 18, "catastrophic": 2})
    out = plan([case("shell-one"), old])
    assert ids(out["keep"]) == ["shell-one"]
    (retired,) = out["retire"]
    assert retired["id"] == "shell-old" and retired["reason"] == "stale"
    assert {"stale_age", "drifted", "failing",
            "catastrophic_history"} <= set(retired["reasons"])
    assert retired["failure_rate"] == 0.9
    assert retired["staleness"] >= 0.65


def test_age_unknown_and_never_run_flagged_not_retired_alone():
    row = case("shell-one")
    del row["added_at_ts"]
    out = plan([row])
    (kept,) = out["keep"]
    assert kept["age_days"] is None
    assert {"age_unknown", "never_run"} <= set(kept["reasons"])


def test_last_verified_refreshes_age():
    row = case("shell-one", age_days=400,
               last_verified_ts=NOW - DAY)
    out = plan([row])
    assert ids(out["keep"]) == ["shell-one"]
    assert out["keep"][0]["age_days"] == 1.0


def test_thin_failure_history_does_not_condemn():
    row = case("shell-one", history={"runs": 2, "failures": 2})
    out = plan([row])
    assert ids(out["keep"]) == ["shell-one"]
    assert "failing" not in out["keep"][0]["reasons"]


# --- coverage floors --------------------------------------------------------

def test_coverage_gaps_per_category_difficulty_and_cell():
    out = plan([case("shell-one")],
               coverage_floors={"category": {"shell": 1, "code": 2},
                                "difficulty": {"hard": 1},
                                "cells": {"code:hard": 1}})
    gaps = {(g["group"], g["key"]): g["gap_after"]
            for g in out["coverage_gaps"]}
    assert gaps == {("category", "code"): 2, ("difficulty", "hard"): 1,
                    ("cells", "code:hard"): 1}
    assert out["coverage"]["category"]["shell"]["after"] == 1


def test_flat_floors_are_category_floors():
    out = plan([case("shell-one")], coverage_floors={"code": 1})
    assert out["coverage"]["category"]["code"]["gap_after"] == 1


def test_stale_kept_for_coverage_until_candidate_replaces_it():
    stale = case("code-old", category="code", age_days=400,
                 drift_score=0.9)
    floors = {"category": {"code": 1}}
    out = plan([stale], coverage_floors=floors)
    (kept,) = out["keep"]
    assert kept["reason"] == "kept_for_coverage"
    assert kept["needs_replacement"] is True

    fresh = case("code-new", category="code")
    out = plan([stale], [fresh], coverage_floors=floors, size_budget=1)
    assert ids(out["add"]) == ["code-new"]
    assert ids(out["retire"]) == ["code-old"]
    assert out["coverage_gaps"] == []
    assert out["size"]["after"] == 1


def test_gap_filling_candidate_beats_fresher_surplus_candidate():
    existing = [case("shell-one")]
    surplus = case("shell-two", age_days=0)
    gap = case("code-one", category="code", age_days=30)
    out = plan(existing, [surplus, gap], size_budget=2,
               coverage_floors={"category": {"code": 1}})
    assert ids(out["add"]) == ["code-one"]
    assert ids(out["rejected_candidates"]) == ["shell-two"]


# --- size budget ------------------------------------------------------------

def test_budget_trims_surplus_stalest_first_preserving_floors():
    rows = [case("shell-fresh", age_days=1),
            case("shell-mid", age_days=90),
            case("code-only", category="code", age_days=170)]
    out = plan(rows, size_budget=2,
               coverage_floors={"category": {"code": 1, "shell": 1}})
    assert out["size"]["after"] == 2
    assert "code-only" in out["exportable_ids"]
    assert ids(out["retire"]) == ["shell-mid"]
    assert out["retire"][0]["reason"] == "over_budget"
    assert out["coverage_gaps"] == []


def test_budget_is_hard_cap_and_unmet_floor_reported_not_hidden():
    rows = [case("shell-one"), case("code-one", category="code")]
    out = plan(rows, size_budget=1,
               coverage_floors={"category": {"shell": 1, "code": 1}})
    assert out["size"]["after"] == 1
    assert len(out["coverage_gaps"]) == 1


def test_stale_candidate_rejected_not_used_to_pad_budget():
    stale = case("code-stale", category="code", age_days=400,
                 drift_score=0.9)
    out = plan([case("shell-one")], [stale], size_budget=10)
    assert out["add"] == []
    assert out["rejected_candidates"][0]["reason"] == "stale_candidate"


# --- duplicates -------------------------------------------------------------

def test_exact_hash_duplicate_retired_existing_representative():
    a = case("shell-one", content_hash="a" * 32)
    b = case("shell-two", content_hash="a" * 32,
             prompt="completely different words here entirely")
    out = plan([a, b])
    assert ids(out["keep"]) == ["shell-one"]
    assert ids(out["retire"]) == ["shell-two"]
    assert out["retire"][0]["duplicate_of"] == {"id": "shell-one"}
    assert out["duplicate_groups"][0]["exact"] is True


def test_near_duplicate_by_prompt_signature():
    a = case("shell-one",
             prompt=("print the basename of the given file path inside the "
                    "current working directory on the terminal please today"))
    b = case("shell-two",
             prompt=("print the basename of the given file path inside the "
                    "current working directory on the terminal now today"))
    out = plan([a, b])
    assert len(out["keep"]) == 1 and len(out["retire"]) == 1
    assert out["duplicate_groups"][0]["exact"] is False


def test_near_duplicate_candidate_rejected_not_added():
    a = case("shell-one",
             prompt=("print the basename of the given file path inside the "
                    "current working directory on the terminal please today"))
    b = case("shell-two",
             prompt=("print the basename of the given file path inside the "
                    "current working directory on the terminal now today"))
    out = plan([a], [b])
    assert out["add"] == []
    assert out["rejected_candidates"][0]["reason"] == "duplicate"


def test_same_prompt_different_category_not_silently_deduped():
    prompt = ("print the basename of the given file path inside the "
              "current working directory on the terminal please today")
    a = case("shell-one", prompt=prompt)
    b = case("code-one", category="code", prompt=prompt,
             oracle={"type": "contains", "all": ["x"]})
    out = plan([a, b])
    assert sorted(out["exportable_ids"]) == ["code-one", "shell-one"]


def test_explicit_signature_tokens_drive_near_duplicate():
    sig = [f"tok{i}" for i in range(10)]
    a = case("shell-one", signature=sig)
    b = case("shell-two", signature=sig[:9] + ["other"],
             prompt="nothing alike in this wording at all whatsoever")
    out = plan([a, b], duplicate_threshold=0.8)
    assert len(out["retire"]) == 1


# --- provenance / privacy / £0 ----------------------------------------------

@pytest.mark.parametrize("provenance", ["unknown", "imported"])
def test_unknown_provenance_quarantined_never_kept_or_added(provenance):
    out = plan([case("shell-one", provenance=provenance)],
               [case("code-one", category="code", provenance=provenance)])
    assert out["keep"] == [] and out["add"] == []
    assert out["exportable_ids"] == []
    assert {r["reason"] for r in out["quarantine"]} == {"unknown_provenance"}
    assert {r["origin"] for r in out["quarantine"]} == {"existing",
                                                        "candidate"}


def test_missing_provenance_quarantined():
    row = case("shell-one")
    del row["provenance"]
    out = plan([row])
    assert out["quarantine"][0]["reason"] == "unknown_provenance"


@pytest.mark.parametrize("provenance", ["builtin", "owner", "verified"])
def test_trusted_provenance_kept(provenance):
    out = plan([case("shell-one", provenance=provenance)])
    assert ids(out["keep"]) == ["shell-one"]


def test_private_case_pinned_never_exported_or_identified():
    secret = case("shell-secret", private=True, age_days=400,
                  drift_score=1.0,
                  prompt="private prompt text that must not leak")
    out = plan([case("shell-one"), secret], size_budget=1)
    blob = plan_to_json(out)
    assert "shell-secret" not in blob
    assert "private prompt" not in blob
    assert out["exportable_ids"] == ["shell-one"] or \
        out["exportable_ids"] == []
    assert out["private_refs"] == [case_ref("shell-secret")]
    (private_row,) = [r for r in out["keep"] if r["private"]]
    assert private_row["ref"] == case_ref("shell-secret")
    assert "id" not in private_row
    assert private_row["reason"] == "private_pinned"


def test_private_candidate_added_locally_only():
    cand = case("code-secret", category="code", trust="private")
    out = plan([case("shell-one")], [cand])
    assert out["exportable_ids"] == ["shell-one"]
    assert out["private_refs"] == [case_ref("code-secret")]
    assert "code-secret" not in plan_to_json(out)


def test_no_prompt_or_oracle_text_anywhere_in_plan():
    row = case("shell-one", prompt="sensitive prompt wording xyzzy",
               oracle={"type": "equals", "expected": "secret-answer"},
               notes="operator note plugh")
    out = plan([row])
    blob = plan_to_json(out)
    for leak in ("xyzzy", "secret-answer", "plugh"):
        assert leak not in blob


def test_paid_labelling_candidate_refused_existing_flagged():
    cand = case("code-paid", category="code", labelling_cost=5)
    old = case("shell-paid", paid=True)
    out = plan([old], [cand])
    assert out["add"] == []
    assert out["rejected_candidates"][0]["reason"] == \
        "paid_labelling_refused"
    assert out["violations"][0]["reason"] == \
        "paid_labelling_in_existing_set"
    assert out["spend"] == 0


def test_missing_identity_quarantined():
    row = {"id": "shell-one", "category": "shell", "difficulty": "easy",
           "provenance": "builtin", "added_at_ts": NOW - DAY}
    out = plan([row])
    assert out["quarantine"][0]["reason"] == "missing_identity"
    assert out["keep"] == []


def test_hash_only_case_without_prompt_is_plannable():
    row = {"id": "shell-one", "category": "shell", "difficulty": "hard",
           "provenance": "owner", "added_at_ts": NOW - DAY,
           "content_hash": "b" * 64, "signature": ["alpha", "beta"]}
    out = plan([row])
    assert ids(out["keep"]) == ["shell-one"]


def test_quality_builtin_shape_accepted():
    # quality.BUILTIN_CASES rows: no difficulty, categories like tool_calling.
    row = {"id": "tool-weather-call", "category": "tool_calling",
           "prompt": "What is the weather in Paris?",
           "oracle": {"type": "tool_call", "name": "get_weather",
                      "arguments": {"city": "Paris"}},
           "provenance": "builtin", "added_at_ts": NOW - DAY}
    out = plan([row])
    assert ids(out["keep"]) == ["tool-weather-call"]
    assert out["keep"][0]["difficulty"] == "medium"


# --- strict validation --------------------------------------------------------

@pytest.mark.parametrize("mutate", [
    lambda r: r.update(extra_key=1),
    lambda r: r.update(id="Bad ID!"),
    lambda r: r.update(category="!!!"),
    lambda r: r.update(difficulty="extreme"),
    lambda r: r.update(provenance="someone-said-so"),
    lambda r: r.update(private="yes"),
    lambda r: r.update(private=True, trust="public"),
    lambda r: r.update(drift_score=math.nan),
    lambda r: r.update(drift_score=1.5),
    lambda r: r.update(drift_score=True),
    lambda r: r.update(added_at_ts=NOW + DAY),
    lambda r: r.update(last_verified_ts=NOW - 10 * DAY),
    lambda r: r.update(history={"runs": 1, "failures": 2}),
    lambda r: r.update(history={"runs": 5, "failures": 1,
                                "catastrophic": 2}),
    lambda r: r.update(history={"runs": True}),
    lambda r: r.update(content_hash="not-hex!"),
    lambda r: r.update(signature=[]),
    lambda r: r.update(oracle={"type": "equals"}),
    lambda r: r.update(prompt=""),
    lambda r: r.update(labelling_cost=-1),
])
def test_malformed_rows_raise_dedicated_error(mutate):
    row = case("shell-one")
    mutate(row)
    with pytest.raises(GoldenSetRefreshError):
        plan([row])
    with pytest.raises(ValueError):  # dedicated error is a ValueError
        plan([row])


def test_duplicate_ids_raise_including_candidate_shadowing():
    with pytest.raises(GoldenSetRefreshError):
        plan([case("shell-one"), case("shell-one", category="code")])
    with pytest.raises(GoldenSetRefreshError):
        plan([case("shell-one")], [case("shell-one", category="code")])


@pytest.mark.parametrize("kw", [
    {"now": math.inf}, {"now": "soon"}, {"size_budget": -1},
    {"size_budget": True}, {"size_budget": 1.5},
    {"duplicate_threshold": 0}, {"duplicate_threshold": 2},
    {"coverage_floors": {"category": {"code": -1}}},
    {"coverage_floors": {"difficulty": {"extreme": 1}}},
    {"coverage_floors": {"cells": {"code": 1}}},
    {"coverage_floors": ["code"]},
])
def test_malformed_plan_arguments_raise(kw):
    args = {"now": NOW, "size_budget": 10}
    args.update(kw)
    with pytest.raises(GoldenSetRefreshError):
        plan_golden_set_refresh([case("shell-one")], [], **args)


def test_bounds_enforced():
    with pytest.raises(GoldenSetRefreshError):
        plan([case(f"shell-{i:04d}") for i in range(2001)])
    with pytest.raises(GoldenSetRefreshError):
        plan([case("shell-one", prompt="x " * 20000)])


# --- determinism / purity -----------------------------------------------------

def test_deterministic_json_and_input_not_mutated():
    existing = [case("shell-one"),
                case("code-old", category="code", age_days=400,
                     drift_score=0.9)]
    candidates = [case("code-new", category="code"),
                  case("plan-one", category="planning")]
    snapshot = copy.deepcopy((existing, candidates))
    first = plan(existing, candidates, size_budget=3,
                 coverage_floors={"category": {"code": 1}})
    second = plan(list(reversed(existing)), list(reversed(candidates)),
                  size_budget=3, coverage_floors={"category": {"code": 1}})
    assert plan_to_json(first) == plan_to_json(second)
    assert json.loads(plan_to_json(first)) == first
    assert (existing, candidates) == snapshot


def test_private_duplicate_relationships_never_leak_id():
    # Public candidate duplicating a private existing case: rejected, and
    # duplicate_of is the opaque ref, not the private id.
    secret = case("shell-secret", private=True, content_hash="c" * 32)
    twin = case("shell-twin", content_hash="c" * 32,
                prompt="unrelated wording for the twin case entirely")
    out = plan([secret], [twin])
    assert out["add"] == []
    assert out["rejected_candidates"][0]["duplicate_of"] == \
        {"ref": case_ref("shell-secret")}
    assert "shell-secret" not in plan_to_json(out)
    # Private candidate duplicating a public existing case must not
    # displace it and shrink the exportable set.
    public = case("shell-one", content_hash="d" * 32)
    sneak = case("shell-sneak", private=True, content_hash="d" * 32,
                 prompt="other unrelated wording for this candidate case")
    out = plan([public], [sneak])
    assert out["exportable_ids"] == ["shell-one"]
    assert out["add"] == []
    assert "shell-sneak" not in plan_to_json(out)


def test_private_unknown_provenance_quarantined_by_ref_only():
    row = case("shell-secret", private=True, provenance="unknown")
    out = plan([row])
    assert out["quarantine"][0]["ref"] == case_ref("shell-secret")
    assert "shell-secret" not in plan_to_json(out)


def test_private_counts_toward_floor_but_not_exportable_coverage():
    secret = case("code-secret", category="code", private=True)
    out = plan([secret], coverage_floors={"category": {"code": 1}})
    row = out["coverage"]["category"]["code"]
    assert row["after"] == 1 and row["exportable_after"] == 0
    assert row["gap_after"] == 0
