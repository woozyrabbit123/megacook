"""Behavioural tests for megacook.model_calibration_flow (offline planner)."""
import copy
import json
import math

import pytest

from megacook.model_calibration_flow import (
    CalibrationError, calibrate_confidence, plan_model_calibration,
)

FREE = {"free": True, "paid": False}


def rows(model="freeprov/m1", specs=((0.8, 40, 10),), prefix="o", **kw):
    """specs: (confidence, n_correct, n_wrong) groups."""
    out, i = [], 0
    for conf, good, bad in specs:
        for correct, n in ((True, good), (False, bad)):
            for _ in range(n):
                out.append({"id": f"{prefix}{i}", "model": model,
                            "confidence": conf, "correct": correct, **kw})
                i += 1
    return out


def model_of(plan, name="freeprov/m1"):
    return plan["models"][name]


def test_well_calibrated_ece_brier_accuracy():
    plan = plan_model_calibration(
        rows(specs=((0.8, 40, 10), (0.6, 30, 20)), **FREE))
    m = model_of(plan)
    assert m["samples"] == 100 and m["correct"] == 70
    assert m["accuracy"] == 0.7 and m["mean_confidence"] == 0.7
    assert m["ece"] == 0.0 and m["mce"] == 0.0
    assert m["overconfidence"] == 0.0
    # Brier: .5*(.8*(.2^2)+.2*(.8^2)) + .5*(.6*(.4^2)+.4*(.6^2))
    assert m["brier"] == pytest.approx(0.5 * 0.16 + 0.5 * 0.24)
    # conclusive, but max confidence 0.8 cannot prove a 0.9 target
    assert m["status"] == "conclusive" and m["trusted"] is False
    assert m["advice"] == "escalate_all"
    json.dumps(plan, sort_keys=True)


def test_overconfident_ece_mce_and_recalibration_shrinks():
    plan = plan_model_calibration(rows(specs=((0.95, 50, 50),), **FREE))
    m = model_of(plan)
    assert m["ece"] == pytest.approx(0.45)
    assert m["mce"] == pytest.approx(0.45)
    assert m["overconfidence"] == pytest.approx(0.45)
    mapping = m["recalibration"]["mapping"]
    at_95 = [p for p in mapping if p["confidence"] == 0.95][0]
    assert 0.4 < at_95["calibrated"] < 0.65  # pulled toward observed 0.5
    assert m["recalibration"]["calibrated_brier"] < m["brier"]
    assert m["recalibration"]["calibrated_ece"] < m["ece"]


def test_underconfident_detected():
    plan = plan_model_calibration(rows(specs=((0.55, 90, 10),), **FREE))
    m = model_of(plan)
    assert m["overconfidence"] == pytest.approx(-0.35)
    assert m["ece"] == pytest.approx(0.35)


def test_bins_edges_empty_and_last_bin_inclusive():
    data = rows(specs=((0.0, 0, 5), (1.0, 5, 0), (0.05, 5, 5)), **FREE)
    m = model_of(plan_model_calibration(data, bins=10, min_samples=10,
                                        min_class_samples=2))
    bins = m["bins"]
    assert len(bins) == 10
    assert bins[0]["count"] == 15  # 0.0 and 0.05 both in [0, 0.1)
    assert bins[-1]["count"] == 5 and bins[-1]["upper"] == 1.0
    assert bins[5]["count"] == 0
    assert bins[5]["mean_confidence"] is None
    assert bins[5]["observed_accuracy"] is None
    assert bins[5]["gap"] is None
    assert bins[-1]["observed_accuracy"] == 1.0


def test_brier_and_log_loss_exact_small():
    data = rows(specs=((0.8, 1, 1),), **FREE)
    m = model_of(plan_model_calibration(data, min_samples=2,
                                        min_class_samples=1))
    assert m["brier"] == pytest.approx(0.34)
    assert m["log_loss"] == pytest.approx(
        -(math.log(0.8) + math.log(0.2)) / 2, abs=1e-6)


def test_mapping_monotonic_and_params_finite():
    plan = plan_model_calibration(
        rows(specs=((0.99, 60, 40), (0.51, 55, 45)), **FREE))
    rec = model_of(plan)["recalibration"]
    vals = [p["calibrated"] for p in rec["mapping"]]
    assert vals == sorted(vals)
    assert rec["platt_a"] >= 0
    assert math.isfinite(rec["platt_a"]) and math.isfinite(rec["platt_b"])
    assert len(rec["mapping"]) == 21


def test_anticorrelated_model_mapping_never_decreasing():
    # Higher confidence = *less* accurate: slope must clamp at >= 0.
    plan = plan_model_calibration(
        rows(specs=((0.95, 10, 90), (0.55, 90, 10)), **FREE))
    rec = model_of(plan)["recalibration"]
    assert rec["platt_a"] >= 0
    vals = [p["calibrated"] for p in rec["mapping"]]
    assert vals == sorted(vals)


def test_perfect_separation_params_stay_finite():
    plan = plan_model_calibration(
        rows(specs=((0.99, 50, 0), (0.01, 0, 50)), **FREE))
    rec = model_of(plan)["recalibration"]
    assert math.isfinite(rec["platt_a"]) and rec["platt_a"] <= 20
    assert model_of(plan)["ece"] == pytest.approx(0.01)


def test_accept_threshold_approved_with_wilson_evidence():
    data = rows(specs=((0.98, 194, 6), (0.6, 60, 40)), **FREE)
    plan = plan_model_calibration(data, target_accuracy=0.9)
    m = model_of(plan)
    assert m["advice"] == "auto_accept_above_threshold"
    assert 0.6 < m["accept_threshold"] <= 0.98
    assert m["escalate_below"] == m["accept_threshold"]
    ev = m["threshold_evidence"]
    assert ev["samples_above"] == 200
    assert ev["accuracy_above"] == pytest.approx(0.97)
    assert ev["wilson_lower"] >= 0.9
    assert ev["coverage"] == pytest.approx(200 / 300)
    assert plan["routing_advice"][0]["model"] == "freeprov/m1"
    assert plan["routing_advice"][0]["action"] == \
        "auto_accept_above_threshold"


def test_no_threshold_when_accuracy_cannot_reach_target():
    plan = plan_model_calibration(rows(specs=((0.9, 70, 30),), **FREE),
                                  target_accuracy=0.9)
    m = model_of(plan)
    assert m["status"] == "conclusive"
    assert m["accept_threshold"] is None
    assert m["advice"] == "escalate_all"


def test_thin_sample_inconclusive_never_trusted():
    plan = plan_model_calibration(rows(specs=((0.99, 10, 0),), **FREE))
    m = model_of(plan)
    assert m["status"] == "inconclusive"
    assert m["trusted"] is False
    assert m["accept_threshold"] is None
    assert m["advice"] == "inconclusive_escalate"
    assert "thin_sample" in m["reasons"]


def test_single_class_inconclusive_even_when_large():
    plan = plan_model_calibration(rows(specs=((0.9, 200, 0),), **FREE))
    m = model_of(plan)
    assert m["status"] == "inconclusive" and m["trusted"] is False
    assert m["accept_threshold"] is None
    assert "single_class" in m["reasons"]


@pytest.mark.parametrize("flags,reason", [
    ({"free": True, "paid": True}, "paid_provider"),
    ({"free": False, "paid": True}, "paid_provider"),
    ({}, "not_proven_free"),
    ({"free": True}, "not_proven_free"),
    ({"paid": False}, "not_proven_free"),
    ({"free": False, "paid": False}, "not_proven_free"),
])
def test_paid_and_unknown_excluded_from_advice(flags, reason):
    data = rows(specs=((0.98, 194, 6), (0.6, 60, 40)), **flags)
    m = model_of(plan_model_calibration(data))
    assert m["proven_free"] is False
    assert m["trusted"] is False
    assert m["accept_threshold"] is None
    assert m["advice"] == "excluded_from_routing"
    assert reason in m["reasons"]
    # Descriptive stats are still reported; only advice is withheld.
    assert m["samples"] == 300 and m["ece"] is not None


def test_private_remote_excluded_private_local_eligible():
    specs = ((0.98, 194, 6), (0.6, 60, 40))
    remote = model_of(plan_model_calibration(
        rows(specs=specs, private=True, **FREE)))
    assert remote["private_data"] is True
    assert remote["advice"] == "excluded_from_routing"
    assert "private_requires_local" in remote["reasons"]
    assert remote["accept_threshold"] is None

    local = model_of(plan_model_calibration(
        rows(specs=specs, private=True, local=True, **FREE)))
    assert local["advice"] == "auto_accept_above_threshold"


def test_private_note_and_no_prompt_text_accepted():
    plan = plan_model_calibration(rows(specs=((0.8, 40, 10),), **FREE))
    assert any("local" in n and "private" in n for n in plan["notes"])
    bad = rows(specs=((0.8, 1, 1),), **FREE)
    bad[0]["prompt"] = "secret text"
    with pytest.raises(CalibrationError):
        plan_model_calibration(bad)


def test_registry_model_without_outcomes_and_unknown_model():
    registry = [{"model": "freeprov/m1", **FREE},
                {"model": "freeprov/idle", **FREE}]
    plan = plan_model_calibration(rows(specs=((0.8, 40, 10),)), registry)
    idle = model_of(plan, "freeprov/idle")
    assert idle["samples"] == 0 and idle["status"] == "inconclusive"
    assert idle["ece"] is None and idle["brier"] is None
    assert idle["accept_threshold"] is None
    with pytest.raises(CalibrationError):
        plan_model_calibration(rows(model="other/x",
                                    specs=((0.8, 1, 1),)), registry)


def test_registry_flags_authoritative_and_conflicts_raise():
    registry = [{"model": "freeprov/m1", **FREE}]
    plan = plan_model_calibration(rows(specs=((0.8, 40, 10),)), registry)
    assert model_of(plan)["proven_free"] is True
    with pytest.raises(CalibrationError):
        plan_model_calibration(
            rows(specs=((0.8, 1, 1),), paid=True, free=False), registry)
    with pytest.raises(CalibrationError):  # inconsistent within outcomes
        plan_model_calibration(
            rows(specs=((0.8, 1, 0),), **FREE)
            + rows(specs=((0.8, 0, 1),), prefix="x",
                   free=False, paid=True))


def test_provider_field_and_category_shapes():
    data = [{"id": f"o{i}", "provider": "freeprov", "model": "m1",
             "category": "code", "confidence": 0.8,
             "correct": i < 40, **FREE} for i in range(50)]
    m = model_of(plan_model_calibration(data))
    assert m["provider"] == "freeprov" and m["id"] == "m1"
    assert m["categories"] == {"code": 50}
    bad = copy.deepcopy(data)
    bad[0]["provider"] = "someoneelse"
    bad[0]["model"] = "freeprov/m1"
    with pytest.raises(CalibrationError):
        plan_model_calibration(bad)
    bad2 = copy.deepcopy(data)
    bad2[0]["category"] = "not a class"
    with pytest.raises(CalibrationError):
        plan_model_calibration(bad2)


def test_aliases_and_conflicting_aliases():
    data = [{"id": f"o{i}", "model": "freeprov/m1",
             "predicted_confidence": 0.8, "passed": i < 40, **FREE}
            for i in range(50)]
    assert model_of(plan_model_calibration(data))["accuracy"] == 0.8
    data[0]["confidence"] = 0.7
    with pytest.raises(CalibrationError):
        plan_model_calibration(data)


def test_per_model_separation_and_advice_ranking():
    good = rows(model="freeprov/good", specs=((0.9, 180, 20),), prefix="g",
                **FREE)
    bad = rows(model="freeprov/bad", specs=((0.9, 100, 100),), prefix="b",
               **FREE)
    plan = plan_model_calibration(bad + good)
    assert model_of(plan, "freeprov/good")["accuracy"] == 0.9
    assert model_of(plan, "freeprov/bad")["accuracy"] == 0.5
    assert [r["model"] for r in plan["routing_advice"]] == [
        "freeprov/good", "freeprov/bad"]
    assert plan["summary"]["models"] == 2
    assert plan["summary"]["outcomes"] == 400


def test_deterministic_shuffled_input_and_no_mutation():
    data = rows(specs=((0.98, 194, 6), (0.6, 60, 40), (0.3, 10, 40)),
                **FREE)
    snapshot = copy.deepcopy(data)
    a = plan_model_calibration(data)
    b = plan_model_calibration(list(reversed(data)))
    assert a == b
    assert data == snapshot
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_empty_outcomes_is_empty_plan():
    plan = plan_model_calibration([])
    assert plan["models"] == {} and plan["routing_advice"] == []
    assert plan["summary"]["outcomes"] == 0


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(unknown=1),
    lambda r: r.update(confidence=True),
    lambda r: r.update(confidence=float("nan")),
    lambda r: r.update(confidence=float("inf")),
    lambda r: r.update(confidence=-0.1),
    lambda r: r.update(confidence=1.1),
    lambda r: r.update(confidence="0.8"),
    lambda r: r.update(correct=1),
    lambda r: r.update(correct="yes"),
    lambda r: r.pop("confidence"),
    lambda r: r.pop("correct"),
    lambda r: r.pop("id"),
    lambda r: r.update(id=""),
    lambda r: r.update(id=" padded "),
    lambda r: r.update(model=""),
    lambda r: r.update(free="yes"),
    lambda r: r.update(private=1),
    lambda r: r.update(trust="secret"),
])
def test_strict_outcome_validation(mutate):
    data = rows(specs=((0.8, 20, 20),), **FREE)
    mutate(data[0])
    with pytest.raises(CalibrationError):
        plan_model_calibration(data)


def test_duplicate_outcome_ids_raise():
    data = rows(specs=((0.8, 20, 20),), **FREE)
    data[1]["id"] = data[0]["id"]
    with pytest.raises(CalibrationError):
        plan_model_calibration(data)


@pytest.mark.parametrize("kwargs", [
    {"bins": True}, {"bins": 1}, {"bins": 21}, {"bins": 2.5},
    {"min_samples": 0}, {"min_samples": True}, {"min_samples": 10001},
    {"min_class_samples": 0}, {"min_class_samples": False},
    {"target_accuracy": 0.4}, {"target_accuracy": 1.0},
    {"target_accuracy": float("nan")}, {"target_accuracy": True},
    {"target_accuracy": float("inf")},
])
def test_strict_parameter_validation(kwargs):
    with pytest.raises(CalibrationError):
        plan_model_calibration(rows(specs=((0.8, 20, 20),), **FREE),
                               **kwargs)


def test_bounds_enforced():
    with pytest.raises(CalibrationError):
        plan_model_calibration([{"id": str(i)} for i in range(50001)])
    with pytest.raises(CalibrationError):
        plan_model_calibration([], [{"model": f"p/m{i}", **FREE}
                                    for i in range(1001)])


def test_calibrate_confidence_helper():
    assert calibrate_confidence(1.0, 0.0, 0.8) == pytest.approx(0.8)
    vals = [calibrate_confidence(0.5, -0.2, p / 20) for p in range(21)]
    assert vals == sorted(vals)
    for args in [(-1, 0, 0.5), (1, 0, 1.5), (True, 0, 0.5),
                 (1, float("nan"), 0.5), (1, 0, float("inf"))]:
        with pytest.raises(CalibrationError):
            calibrate_confidence(*args)


def test_error_is_value_error():
    assert issubclass(CalibrationError, ValueError)


def test_bin_edge_float_and_category_alias_and_unhashable():
    data = rows(specs=((0.3, 20, 20),), category="coding", **FREE)
    m = model_of(plan_model_calibration(data))
    assert m["bins"][3]["count"] == 40 and m["bins"][2]["count"] == 0
    assert m["categories"] == {"code": 40}
    bad = rows(specs=((0.8, 1, 1),), **FREE)
    bad[0]["confidence"] = [0.8]
    bad[0]["predicted_confidence"] = [0.8]
    with pytest.raises(CalibrationError):
        plan_model_calibration(bad)
