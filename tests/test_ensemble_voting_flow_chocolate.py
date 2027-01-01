"""Offline ensemble/self-consistency voting planner.

Plain candidate records in, voting plan out: nothing here may call a
model, spend, or touch a safety gate.
"""
import json
import math
import subprocess
import sys

import pytest

from megacook.ensemble_voting_flow import (
    EnsembleVotingError,
    load_payload,
    main,
    plan,
)


def cand(cid, quality=0.8, **extra):
    row = {"id": cid, "quality": quality, "free": True,
           "latency_seconds": 2.0, "quota_remaining": 100}
    row.update(extra)
    return row


def diverse(n=7, quality=0.8):
    return [cand(f"prov{i}/model{i}", quality - i * 0.01,
                 family=f"fam{i}", provider=f"prov{i}")
            for i in range(n)]


def excluded_reason(report, cid):
    return next(e["reason"] for e in report["excluded"] if e["id"] == cid)


# --- core planning -------------------------------------------------------

def test_odd_diverse_set_with_weighted_quorum_and_gain():
    report = plan({"candidates": diverse(), "desired_voters": 5})
    assert report["status"] == "ready"
    assert len(report["voters"]) == 5
    assert report["quorum"]["min_responding_voters"] == 3
    assert report["quorum"]["weight_fraction"] == 0.5
    assert report["diversity"]["distinct_families"] == 5
    assert report["diversity"]["correlated_voters"] == []
    # Five ~0.8 voters beat the single best under independence.
    assert report["single_best"]["expected_accuracy"] == pytest.approx(0.8)
    assert report["expected_accuracy"] > 0.9
    assert report["expected_gain_vs_single_best"] > 0.1
    assert report["assumptions"]
    json.dumps(report, allow_nan=False)


def test_even_desired_is_adjusted_down_to_odd():
    report = plan({"candidates": diverse(), "desired_voters": 6})
    assert report["target_voters"] == 5
    assert len(report["voters"]) % 2 == 1
    assert any("odd" in note for note in report["notes"])


def test_desired_capped_at_nine():
    report = plan({"candidates": diverse(15), "desired_voters": 99})
    assert report["target_voters"] == 9
    assert len(report["voters"]) <= 9


def test_only_available_odd_subset_is_chosen():
    report = plan({"candidates": diverse(4), "desired_voters": 5})
    assert report["status"] == "ready"
    assert len(report["voters"]) == 3


def test_weak_voters_do_not_burn_quota_for_negative_gain():
    rows = [cand("a/best", 0.95, family="fa", provider="pa"),
            cand("b/weak", 0.51, family="fb", provider="pb"),
            cand("c/weak", 0.51, family="fc", provider="pc")]
    report = plan({"candidates": rows, "desired_voters": 3})
    assert report["status"] == "single_best_recommended"
    assert [v["id"] for v in report["voters"]] == ["a/best"]
    assert report["expected_gain_vs_single_best"] == pytest.approx(0.0)


def test_insufficient_and_no_eligible_voters():
    report = plan({"candidates": diverse(2)})
    assert report["status"] == "insufficient_voters"
    assert len(report["voters"]) == 1
    report = plan({"candidates": []})
    assert report["status"] == "no_eligible_voters"
    assert report["voters"] == [] and report["quorum"] is None


def test_samples_shrink_quality_toward_chance():
    rows = diverse(5)
    rows[0] = cand("prov0/model0", 1.0, samples=2, family="fam0")
    report = plan({"candidates": rows, "desired_voters": 3})
    # 2 perfect samples must not crown it single best over proven 0.79.
    assert report["single_best"]["id"] != "prov0/model0"


def test_quality_at_or_below_chance_excluded():
    rows = diverse(3) + [cand("x/coin", 0.5), cand("y/bad", 0.4)]
    report = plan({"candidates": rows})
    assert excluded_reason(report, "x/coin") == "quality_not_above_chance"
    assert excluded_reason(report, "y/bad") == "quality_not_above_chance"


# --- £0 wall and privacy -------------------------------------------------

@pytest.mark.parametrize("extra", [
    {"paid": True}, {"free": False}, {"cost": 0.01},
    {"price_usd": 1}, {"tier": "premium"}, {"plan": "paid"},
])
def test_paid_candidates_excluded(extra):
    rows = diverse(3) + [cand("paid/model", 0.99, **extra)]
    report = plan({"candidates": rows})
    assert excluded_reason(report, "paid/model") == "paid"
    assert "paid/model" not in [v["id"] for v in report["voters"]]


@pytest.mark.parametrize("extra", [
    {}, {"cost": "0"}, {"cost": math.nan}, {"cost": True},
    {"cost": -1}, {"free": "yes"},
])
def test_unknown_cost_excluded_fail_closed(extra):
    row = cand("mystery/model", 0.99)
    row.pop("free")
    row.update(extra)
    report = plan({"candidates": diverse(3) + [row]})
    assert excluded_reason(report, "mystery/model") == "unknown_cost"


def test_zero_cost_is_proven_free():
    row = cand("zero/model", 0.9, cost=0)
    row.pop("free")
    report = plan({"candidates": diverse(2) + [row], "desired_voters": 3})
    assert report["excluded"] == []
    assert "zero/model" in [v["id"] for v in report["voters"]]


def test_private_job_is_local_only():
    rows = [cand(f"local/m{i}", 0.8 - i * 0.01, family=f"f{i}",
                 provider=f"p{i}", local=True) for i in range(3)]
    rows.append(cand("cloud/best", 0.99, family="cloud"))
    rows.append(cand("cloud/maybe", 0.98, family="cloud2", local=False))
    report = plan({"candidates": rows, "private": True,
                   "desired_voters": 3})
    assert report["status"] == "ready"
    assert all(v["local"] for v in report["voters"])
    assert excluded_reason(report, "cloud/best") == "private_requires_local"
    assert excluded_reason(report, "cloud/maybe") == "private_requires_local"
    # Same pool, public job: the cloud model may vote.
    public = plan({"candidates": rows, "desired_voters": 3})
    assert "cloud/best" in [v["id"] for v in public["voters"]]


def test_privacy_word_and_task_class_routing():
    rows = diverse(3)
    rows[0]["task_classes"] = ["chat"]
    report = plan({"task": {"privacy": "private", "task_class": "reasoning"},
                   "candidates": rows})
    assert report["private"] is True
    assert report["status"] == "no_eligible_voters"  # none proven local
    rows = [cand(f"l/m{i}", 0.8, local=True, family=f"f{i}",
                 provider=f"p{i}", task_classes=["reasoning"])
            for i in range(3)]
    rows.append(cand("l/chatonly", 0.99, local=True,
                     task_classes=["chat"]))
    report = plan({"private": True, "task_class": "reasoning",
                   "candidates": rows, "desired_voters": 3})
    assert excluded_reason(report, "l/chatonly") == "task_class_not_allowed"


# --- correlation ---------------------------------------------------------

def test_same_model_voters_discounted_and_flagged():
    rows = [cand(f"p{i}/same", 0.85, family="samefam", provider=f"p{i}",
                 model="same") for i in range(3)]
    report = plan({"candidates": rows, "desired_voters": 3})
    assert report["status"] == "ready"
    discounted = [v for v in report["voters"] if v["flags"]]
    assert len(discounted) == 2
    assert all("correlated_model" in v["flags"] for v in discounted)
    assert all(v["discounted_quality"] < v["effective_quality"]
               for v in discounted)
    assert report["diversity"]["distinct_models"] == 1
    assert report["diversity"]["correlated_voters"]
    # Correlated gain is far below the independent-voter gain.
    independent = plan({"candidates": diverse(3, 0.85),
                        "desired_voters": 3})
    assert report["expected_accuracy"] < independent["expected_accuracy"]


def test_diverse_voters_preferred_over_same_family_clones():
    rows = [cand("a/best", 0.85, family="fam", provider="pa", model="m1"),
            cand("b/clone", 0.84, family="fam", provider="pb", model="m2"),
            cand("c/clone", 0.84, family="fam", provider="pc", model="m3"),
            cand("d/other", 0.80, family="other", provider="pd", model="m4"),
            cand("e/third", 0.80, family="third", provider="pe", model="m5")]
    report = plan({"candidates": rows, "desired_voters": 3})
    families = [v["family"] for v in report["voters"]]
    assert len(set(families)) == 3


# --- quota / latency -----------------------------------------------------

def test_quota_and_latency_cost_reported():
    rows = diverse(5)
    for i, row in enumerate(rows):
        row["quota_cost"] = 2
        row["latency_seconds"] = 1.0 + i
    report = plan({"candidates": rows, "desired_voters": 3,
                   "quota_budget": 10})
    assert report["cost"]["quota_units"] == pytest.approx(6.0)
    assert report["cost"]["quota_budget_fraction"] == pytest.approx(0.6)
    assert report["cost"]["latency_seconds_parallel"] == pytest.approx(3.0)
    assert report["cost"]["latency_seconds_serial"] == pytest.approx(6.0)
    assert all(v["quota_remaining_after"] == pytest.approx(98.0)
               for v in report["voters"])


def test_quota_budget_shrinks_set_by_pairs():
    report = plan({"candidates": diverse(7), "desired_voters": 5,
                   "quota_budget": 3})
    assert len(report["voters"]) == 3
    assert report["cost"]["quota_units"] <= 3


def test_latency_budget_and_serial_mode():
    rows = diverse(5)
    for row in rows:
        row["latency_seconds"] = 4.0
    parallel = plan({"candidates": rows, "desired_voters": 5,
                     "latency_budget_seconds": 5})
    assert len(parallel["voters"]) == 5  # makespan is max, not sum
    serial = plan({"candidates": rows, "desired_voters": 5,
                   "parallel": False, "latency_budget_seconds": 9})
    assert len(serial["voters"]) == 1  # 3 voters would take 12s serial


def test_quota_exhausted_and_unknown_latency_under_budget():
    rows = diverse(3) + [
        cand("x/empty", 0.99, quota_remaining=0),
        cand("y/slow", 0.98, latency_seconds=None),
    ]
    rows[-1].pop("latency_seconds")
    report = plan({"candidates": rows, "latency_budget_seconds": 10})
    assert excluded_reason(report, "x/empty") == "quota_exhausted"
    assert excluded_reason(report, "y/slow") == "unknown_latency"


def test_budget_below_single_best():
    report = plan({"candidates": diverse(3), "quota_budget": 0})
    assert report["status"] == "budget_exceeded"
    assert report["voters"] == []


# --- tally / escalation --------------------------------------------------

def test_tally_quorum_winner():
    rows = diverse(5)
    base = plan({"candidates": rows, "desired_voters": 3})
    ids = [v["id"] for v in base["voters"]]
    votes = [{"voter": ids[0], "answer": "A"},
             {"voter": ids[1], "answer": "A"},
             {"voter": ids[2], "answer": "B"}]
    report = plan({"candidates": rows, "desired_voters": 3, "votes": votes})
    assert report["tally"]["outcome"] == "quorum"
    assert report["tally"]["winner"] == "A"


def test_tally_no_quorum_escalates_not_guesses():
    rows = diverse(5)
    base = plan({"candidates": rows, "desired_voters": 3})
    ids = [v["id"] for v in base["voters"]]
    votes = [{"voter": ids[0], "answer": "A"},
             {"voter": ids[1], "answer": "B"},
             {"voter": ids[2], "answer": "C"}]
    report = plan({"candidates": rows, "desired_voters": 3, "votes": votes})
    assert report["tally"]["outcome"] in ("tie", "no_quorum")
    assert report["tally"]["winner"] is None
    assert "escalate" in report["escalation"]["on_no_quorum"]


def test_tally_rejects_unknown_duplicate_and_abstain():
    rows = diverse(5)
    base = plan({"candidates": rows, "desired_voters": 3})
    ids = [v["id"] for v in base["voters"]]
    votes = [{"voter": ids[0], "answer": "A"},
             {"voter": ids[0], "answer": "B"},          # duplicate
             {"voter": "ghost/model", "answer": "B"},   # not selected
             {"voter": ids[1], "answer": "abstain"}]
    report = plan({"candidates": rows, "desired_voters": 3, "votes": votes})
    tally = report["tally"]
    assert tally["rejected_votes"] == 2
    assert tally["abstentions"] == 1
    assert tally["outcome"] == "no_quorum"  # 1 responder < quorum of 2
    assert tally["winner"] is None


def test_supermajority_quorum_fraction():
    report = plan({"candidates": diverse(5), "desired_voters": 3,
                   "quorum_fraction": 0.9})
    assert report["quorum"]["weight_fraction"] == pytest.approx(0.9)
    plain = plan({"candidates": diverse(5), "desired_voters": 3})
    assert report["expected_accuracy"] < plain["expected_accuracy"]


# --- hostile input -------------------------------------------------------

@pytest.mark.parametrize("bad", [math.nan, math.inf, True, "0.9", 1.5, 0])
def test_bad_quality_excluded(bad):
    rows = diverse(3) + [cand("x/bad", bad)]
    report = plan({"candidates": rows})
    assert excluded_reason(report, "x/bad") in (
        "unknown_quality", "quality_not_above_chance")
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("field,bad", [
    ("latency_seconds", math.nan), ("latency_seconds", True),
    ("latency_seconds", -1), ("quota_cost", "1"),
    ("quota_remaining", math.inf), ("samples", True),
    ("samples", 1.5), ("available", "yes"),
])
def test_bad_numeric_fields_excluded(field, bad):
    rows = diverse(3) + [cand("x/bad", 0.99, **{field: bad})]
    report = plan({"candidates": rows})
    assert "x/bad" not in [v["id"] for v in report["voters"]]
    assert any(e["id"] == "x/bad" for e in report["excluded"])


def test_duplicate_ids_poison_both_copies():
    rows = diverse(3) + [cand("dup/model", 0.99),
                         cand("dup/model", 0.99, paid=True)]
    report = plan({"candidates": rows})
    assert "dup/model" not in [v["id"] for v in report["voters"]]
    assert [e["reason"] for e in report["excluded"]
            if e["id"] == "dup/model"] == ["duplicate_id"] * 2


def test_malformed_records_rejected_not_fatal():
    rows = diverse(3) + ["junk", 42, {"quality": 0.9}, {"id": "x\ny"}]
    report = plan({"candidates": rows, "desired_voters": 3})
    assert report["status"] == "ready"
    assert report["rejected_records"] == 4


@pytest.mark.parametrize("payload", [
    {"candidates": diverse(3), "desired_voters": True},
    {"candidates": diverse(3), "desired_voters": 0},
    {"candidates": diverse(3), "private": "yes"},
    {"candidates": diverse(3), "quota_budget": math.nan},
    {"candidates": diverse(3), "quorum_fraction": 0.4},
    {"candidates": diverse(3), "parallel": 1},
    {"candidates": "nope"},
    {"candidates": diverse(3), "votes": "nope"},
    42,
])
def test_invalid_payloads_raise(payload):
    with pytest.raises(EnsembleVotingError):
        plan(payload)


def test_candidate_cap():
    with pytest.raises(EnsembleVotingError):
        plan({"candidates": diverse(3) * 400})


def test_input_order_does_not_change_plan():
    rows = diverse(9)
    forward = plan({"candidates": rows, "desired_voters": 5})
    backward = plan({"candidates": list(reversed(rows)),
                     "desired_voters": 5})
    assert [v["id"] for v in forward["voters"]] == \
        [v["id"] for v in backward["voters"]]
    assert forward["expected_accuracy"] == backward["expected_accuracy"]


def test_bare_candidate_list_payload():
    report = plan(diverse(3))
    assert report["status"] == "ready"


# --- CLI -----------------------------------------------------------------

def test_cli_json_stdin(capsys, monkeypatch):
    payload = json.dumps({"candidates": diverse(5), "desired_voters": 3})
    monkeypatch.setattr(sys, "stdin", _Stdin(payload))
    assert main(["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "ready"
    assert len(report["voters"]) == 3


def test_cli_text_and_flags(capsys, monkeypatch):
    payload = json.dumps({"candidates": diverse(5)})
    monkeypatch.setattr(sys, "stdin", _Stdin(payload))
    assert main(["-", "--voters", "3"]) == 0
    assert "status: ready" in capsys.readouterr().out


@pytest.mark.parametrize("text", [
    "", "not json", '{"candidates": NaN}',
    '{"candidates": [], "candidates": []}',
    '{"candidates": [{"id": "a/b", "quality": Infinity}]}',
])
def test_cli_invalid_input_exit_2(capsys, monkeypatch, text):
    monkeypatch.setattr(sys, "stdin", _Stdin(text))
    assert main(["--json"]) == 2
    assert "INVALID" in capsys.readouterr().err


def test_cli_missing_file_exit_2(capsys):
    assert main(["/nonexistent/plan.json", "--json"]) == 2
    assert "INVALID" in capsys.readouterr().err


def test_load_payload_strict():
    with pytest.raises(EnsembleVotingError):
        load_payload('{"a": 1, "a": 2}')
    with pytest.raises(EnsembleVotingError):
        load_payload("x" * 2_000_001)


def test_module_cli_subprocess():
    payload = json.dumps({"candidates": diverse(5), "desired_voters": 3})
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.ensemble_voting_flow", "--json"],
        input=payload, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["status"] == "ready"
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.ensemble_voting_flow", "--json"],
        input='{"candidates": NaN}', capture_output=True, text=True,
        timeout=60)
    assert proc.returncode == 2


class _Stdin:
    def __init__(self, text):
        self._text = text

    def read(self):
        return self._text
