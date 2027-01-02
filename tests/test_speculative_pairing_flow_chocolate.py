"""Offline speculative-decoding pairing planner (advisory only)."""
import json
import math

import pytest

from megacook.speculative_pairing_flow import (
    estimate_speedup,
    main,
    plan_pairings,
)


def model(mid, family="llama", vocab="llama3-128k", params=8.0, quant="q4",
          tok_s=40.0, **kw):
    return {"id": mid, "family": family, "vocab_id": vocab,
            "params_b": params, "quant": quant, "tok_s": tok_s, **kw}


INVENTORY = [
    model("llama-8b-q4", params=8.0, tok_s=40.0, vram_mb=5000),
    model("llama-1b-q4", params=1.0, tok_s=200.0, vram_mb=800),
    model("llama-3b-q4", params=3.0, tok_s=110.0, vram_mb=2100),
    model("qwen-7b-q4", family="qwen", vocab="qwen2-151k",
          params=7.0, tok_s=45.0, vram_mb=4500),
]


def test_best_pair_per_target_and_speedup_math():
    plan = plan_pairings(INVENTORY, vram_mb=8192)
    assert plan["advisory_only"] is True
    best = plan["best_per_target"]["llama-8b-q4"]
    assert best["draft"] in {"llama-1b-q4", "llama-3b-q4"}
    assert best["vram_fit"] == "fits"
    assert best["combined_vram_mb"] == 5000 + best["draft_vram_mb"]
    assert best["speedup"] > 1.0
    # Pairs are sorted by speedup descending, best is first for its target.
    speeds = [p["speedup"] for p in plan["pairs"]]
    assert speeds == sorted(speeds, reverse=True)
    # Acceptance assumption is stated, not hidden.
    assert plan["assumptions"]["acceptance_rate"] == 0.7
    assert any("acceptance" in note for note in plan["assumptions"]["notes"])
    # qwen target has no same-vocab draft -> unpaired with a reason.
    unpaired = {u["model"]: u["reasons"] for u in plan["unpaired"]}
    assert "qwen-7b-q4" in unpaired
    assert any("family/vocab" in r for r in unpaired["qwen-7b-q4"])


def test_estimate_speedup_formula_and_bounds():
    # alpha=0: only the bonus token per round; gamma=4 draft tokens wasted.
    slow = estimate_speedup(draft_tok_s=200, target_tok_s=40,
                            acceptance_rate=0.0, draft_tokens=4)
    assert slow["expected_tokens_per_round"] == pytest.approx(1.0)
    assert slow["speedup"] < 1.0
    # alpha=1: gamma+1 tokens per round.
    perfect = estimate_speedup(draft_tok_s=200, target_tok_s=40,
                               acceptance_rate=1.0, draft_tokens=4)
    assert perfect["expected_tokens_per_round"] == pytest.approx(5.0)
    assert perfect["effective_tok_s"] > 40
    with pytest.raises(ValueError):
        estimate_speedup(draft_tok_s=float("nan"), target_tok_s=40)
    with pytest.raises(ValueError):
        estimate_speedup(draft_tok_s=200, target_tok_s=40, acceptance_rate=1.5)


def test_cross_vocab_and_cross_family_never_paired():
    inv = [
        model("a-8b", family="llama", vocab="v1", params=8, tok_s=40),
        model("b-1b", family="llama", vocab="v2", params=1, tok_s=300),
        model("c-1b", family="mistral", vocab="v1", params=1, tok_s=300),
    ]
    plan = plan_pairings(inv, vram_mb=16384)
    assert plan["pairs"] == []
    assert plan["best_per_target"] == {}


def test_unknown_vocab_or_family_never_paired():
    for missing in ("vocab_id", "family"):
        draft = model("draft-1b", params=1, tok_s=300)
        draft[missing] = None
        target = model("target-8b", params=8, tok_s=40)
        plan = plan_pairings([target, draft], vram_mb=16384)
        assert plan["pairs"] == [], missing
        reasons = " ".join(
            r for u in plan["unpaired"] for r in u["reasons"])
        assert "unknown" in reasons
    # Two unknowns do not match each other either.
    a = model("a", params=8, tok_s=40, vocab_id="", family="")
    b = model("b", params=1, tok_s=300, vocab_id="", family="")
    assert plan_pairings([a, b])["pairs"] == []


def test_draft_bigger_or_not_much_smaller_or_slower_rejected():
    inv = [
        model("target-8b", params=8, tok_s=40),
        model("bigger-13b", params=13, tok_s=300),
        model("similar-7b", params=7, tok_s=300),   # not much smaller
        model("slow-1b", params=1, tok_s=50),        # not much faster
        model("good-1b", params=1, tok_s=200),
    ]
    plan = plan_pairings(inv, vram_mb=65536)
    drafts = {p["draft"] for p in plan["pairs"] if p["target"] == "target-8b"}
    assert drafts == {"good-1b"}


def test_nan_inf_bool_and_cloud_models_are_invalid_not_paired():
    inv = [
        model("target-8b", params=8, tok_s=40),
        model("nan-1b", params=1, tok_s=float("nan")),
        model("inf-1b", params=1, tok_s=float("inf")),
        model("bool-1b", params=True, tok_s=300),
        model("neg-1b", params=-1, tok_s=300),
        model("llama-1b-cloud", params=1, tok_s=300),
        "not-a-dict",
        model("target-8b", params=1, tok_s=300),  # duplicate id
    ]
    plan = plan_pairings(inv, vram_mb=16384)
    assert plan["pairs"] == []
    invalid = {i["model"] for i in plan["invalid"]}
    assert {"nan-1b", "inf-1b", "bool-1b", "neg-1b",
            "llama-1b-cloud", "target-8b"} <= invalid


def test_empty_and_garbage_inventory():
    for inv in ([], None, "nope", 42):
        plan = plan_pairings(inv)
        assert plan["pairs"] == [] and plan["best_per_target"] == {}
        assert plan["unpaired"] == []


def test_vram_fit_blocks_best_and_is_reported():
    inv = [
        model("target-8b", params=8, tok_s=40, vram_mb=7000),
        model("draft-1b", params=1, tok_s=200, vram_mb=2000),
    ]
    plan = plan_pairings(inv, vram_mb=8192)
    assert plan["pairs"][0]["vram_fit"] == "exceeds"
    assert plan["best_per_target"] == {}
    reasons = " ".join(r for u in plan["unpaired"] for r in u["reasons"])
    assert "VRAM" in reasons
    # resources-dict shape (megacook.resources probe_gpu) also works.
    plan2 = plan_pairings(inv, resources={"gpu": {"vram_mb": 16384}})
    assert plan2["best_per_target"]["target-8b"]["vram_fit"] == "fits"
    # No budget known: fit is honestly unknown, pair still advisory-best.
    plan3 = plan_pairings(inv)
    assert plan3["pairs"][0]["vram_fit"] == "unknown"
    assert "target-8b" in plan3["best_per_target"]


def test_footprint_estimated_from_params_and_quant():
    inv = [
        model("target-8b", params=8, quant="q4", tok_s=40),
        model("draft-1b", params=1, quant="q4", tok_s=200),
        model("mystery-1b", params=1, quant="q9-ultra", tok_s=250),
    ]
    plan = plan_pairings(inv, vram_mb=8192)
    by_draft = {p["draft"]: p for p in plan["pairs"]}
    assert by_draft["draft-1b"]["draft_vram_source"] == "estimated"
    assert 0 < by_draft["draft-1b"]["combined_vram_mb"] < 8192
    assert by_draft["mystery-1b"]["vram_fit"] == "unknown"


def test_low_acceptance_pair_not_recommended():
    inv = [model("target-8b", params=8, tok_s=40),
           model("draft-1b", params=1, tok_s=90)]
    plan = plan_pairings(inv, vram_mb=16384, acceptance_rate=0.05)
    assert plan["pairs"] and plan["pairs"][0]["recommended"] is False
    assert plan["best_per_target"] == {}


def test_quality_reported_as_tiebreak_context_not_output_change():
    plan = plan_pairings(
        INVENTORY, vram_mb=8192,
        quality={"llama-8b-q4": 0.91, "llama-1b-q4": {"quality": 0.6},
                 "llama-3b-q4": float("nan")})
    best = plan["best_per_target"]["llama-8b-q4"]
    assert best["target_quality"] == 0.91
    assert any("lossless" in n for n in plan["assumptions"]["notes"])


def test_cli_json_file_and_text(tmp_path, capsys):
    path = tmp_path / "inventory.json"
    path.write_text(json.dumps(
        {"models": INVENTORY, "vram_mb": 8192}), encoding="utf-8")
    assert main([str(path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "llama-8b-q4" in out["best_per_target"]
    assert main([str(path)]) == 0
    text = capsys.readouterr().out
    assert "llama-8b-q4" in text and "acceptance" in text
    assert main([str(tmp_path / "missing.json")]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    assert main([str(bad)]) == 2


def test_no_nan_anywhere_in_output():
    plan = plan_pairings(INVENTORY, vram_mb=8192)
    blob = json.dumps(plan, allow_nan=False)  # raises if NaN/inf leaked
    assert math.isfinite(json.loads(blob)["pairs"][0]["speedup"])
