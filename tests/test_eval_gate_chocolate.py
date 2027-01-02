"""Offline model-promotion gate: evalset + quality store + check_free."""
import json

import pytest

from megacook.eval_gate import EvalGateError, evaluate_promotion, main
from megacook.quality import QualityStore

CAND = ("openrouter", {"id": "example/candidate:free", "free": True})
BASE = ("openrouter", {"id": "example/baseline:free", "free": True})
SECRET = "sk-live-SECRETVALUE"


def tasks():
    return [
        {"id": f"case-{i}", "prompt": f"PROMPT-{i}-{SECRET}",
         "category": "planning" if i < 3 else "shell",
         "difficulty": "easy",
         "oracle": {"type": "equals", "expected": f"answer-{i}"}}
        for i in range(4)
    ]


def rows(*passed):
    return [{"id": f"case-{i}",
             "output": f"answer-{i}" if i in passed else f"wrong-{SECRET}"}
            for i in range(4)]


def gate(cand_rows=None, base_rows=None, **kw):
    kw.setdefault("candidate_provider", CAND[0])
    kw.setdefault("candidate_model", dict(CAND[1]))
    kw.setdefault("baseline_provider", BASE[0])
    kw.setdefault("baseline_model", dict(BASE[1]))
    return evaluate_promotion(
        tasks(), rows(0, 1, 2, 3) if cand_rows is None else cand_rows,
        rows(0, 1, 2) if base_rows is None else base_rows, **kw)


def test_promote_happy_and_no_text_leaks():
    out = gate()
    assert out["decision"] == "promote" and out["reasons"] == []
    assert out["candidate"]["pass_rate"] == 1.0
    assert out["baseline"]["passed"] == 3
    assert out["delta_pass_rate"] == 0.25
    assert out["improvements"] == ["case-3"] and out["regressions"] == []
    assert out["by_category"]["shell"]["delta_pass_rate"] == 1.0
    blob = json.dumps(out)
    assert SECRET not in blob and "PROMPT" not in blob and "answer-" not in blob


def test_hold_on_regression_by_case_id_only():
    out = gate(cand_rows=rows(0, 1, 3), base_rows=rows(0, 1, 2, 3),
               min_pass_rate=0.5)
    assert out["decision"] == "hold"
    assert out["regressions"] == ["case-2"]
    codes = [r["code"] for r in out["reasons"]]
    assert "regressions_exceeded" in codes and "delta_below_min" in codes
    assert SECRET not in json.dumps(out)


def test_hold_below_min_pass_rate_even_when_beating_baseline():
    out = gate(cand_rows=rows(0, 1), base_rows=rows(0))
    assert out["decision"] == "hold"
    assert [r["code"] for r in out["reasons"]] == ["pass_rate_below_min"]


def test_allowed_drop_and_regression_budget_can_promote():
    out = gate(cand_rows=rows(0, 1, 3), base_rows=rows(0, 1, 2, 3),
               min_pass_rate=0.7, min_delta=-0.25, max_regressions=1)
    assert out["decision"] == "promote"


@pytest.mark.parametrize("provider,model", [
    ("openrouter", {"id": "example/paid", "free": True}),       # not :free
    ("openrouter", {"id": "example/candidate:free"}),           # free unmarked
    ("openrouter", {"id": "example/candidate:free", "free": 1}),
    ("nous", {"id": "upstage/solar:free", "free": True}),       # hard paid deny
    ("unknown-xyz", {"id": "m", "free": True}),                 # unknown
    ("nvidia", {"id": "not/allowlisted", "free": True}),        # exact-id list
])
def test_paid_or_unknown_candidate_blocked(provider, model):
    out = gate(candidate_provider=provider, candidate_model=model)
    assert out["decision"] == "blocked"
    assert out["reasons"][0]["code"] == "candidate_not_free"


def test_baseline_not_free_blocked_and_extra_provider_opt_in():
    out = gate(baseline_provider="unknown-xyz",
               baseline_model={"id": "m", "free": True})
    assert out["decision"] == "blocked"
    assert out["reasons"][0]["code"] == "baseline_not_free"
    ok = gate(candidate_provider="my-lane",
              candidate_model={"id": "m1", "free": True},
              extra_providers=("my-lane",))
    assert ok["decision"] == "promote"


def test_malformed_model_blocked_without_echo():
    out = gate(candidate_provider="openrouter",
               candidate_model={"id": f"bad\n{SECRET}", "free": True})
    assert out["decision"] == "blocked" and out["candidate_model"] is None
    assert SECRET not in json.dumps(out)


def test_same_model_holds():
    out = gate(baseline_provider=CAND[0], baseline_model=dict(CAND[1]))
    assert out["decision"] == "hold"
    assert "same_model" in [r["code"] for r in out["reasons"]]


def test_invalid_evidence_blocked_no_leak():
    dup = rows(0, 1, 2, 3) + [{"id": "case-0", "output": SECRET}]
    out = gate(cand_rows=dup)
    assert out["decision"] == "blocked" and out["candidate"] is None
    assert out["reasons"] == [{"code": "invalid_candidate_results"}]
    assert SECRET not in json.dumps(out)
    out = evaluate_promotion([], rows(), rows(),
                             candidate_provider=CAND[0],
                             candidate_model=dict(CAND[1]),
                             baseline_provider=BASE[0],
                             baseline_model=dict(BASE[1]))
    assert out["decision"] == "blocked"
    assert out["reasons"] == [{"code": "invalid_eval_set"}]


def _seeded(tmp_path, scores, catastrophic=0):
    store = QualityStore(tmp_path / "quality.json")
    model = f"{CAND[0]}/{CAND[1]['id']}"
    for cat in ("planning", "shell"):
        for i, s in enumerate(scores):
            store.record(model, cat, s, catastrophic=i < catastrophic)
    return store


def test_quality_store_sufficient_good_promotes(tmp_path):
    out = gate(quality_store=_seeded(tmp_path, [1.0] * 4))
    assert out["decision"] == "promote"
    assert {q["category"] for q in out["quality"]} == {"planning", "shell"}
    assert all(q["sufficient"] for q in out["quality"])


def test_quality_store_insufficient_low_and_catastrophic_hold(tmp_path):
    out = gate(quality_store=_seeded(tmp_path / "a", [1.0]))
    assert out["decision"] == "hold"
    assert "quality_insufficient" in [r["code"] for r in out["reasons"]]
    out = gate(quality_store=_seeded(tmp_path / "b", [0.0, 0.0, 0.0, 0.0]))
    assert "quality_below_min" in [r["code"] for r in out["reasons"]]
    out = gate(quality_store=_seeded(tmp_path / "c", [1.0] * 5, catastrophic=2))
    assert out["decision"] == "hold"
    assert "quality_catastrophic" in [r["code"] for r in out["reasons"]]


def test_quality_store_failure_holds_closed_without_leak():
    class Boom:
        def summary(self, *a, **k):
            raise RuntimeError(SECRET)
    out = gate(quality_store=Boom())
    assert out["decision"] == "hold"
    assert "quality_unavailable" in [r["code"] for r in out["reasons"]]
    assert SECRET not in json.dumps(out)


@pytest.mark.parametrize("kw", [
    {"min_pass_rate": 1.5}, {"min_pass_rate": float("nan")},
    {"min_pass_rate": True}, {"min_delta": -2}, {"min_quality": "x"},
    {"max_regressions": -1}, {"max_regressions": True},
    {"max_regressions": 1.5}, {"extra_providers": "my-lane"},
    {"quality_category": "!!!"}, {"extra_providers": 5},
])
def test_bad_thresholds_raise(kw):
    with pytest.raises(EvalGateError):
        gate(**kw)


def _write(tmp_path, name, data):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")
    return str(p)


def test_cli_exit_codes_and_free_flag_required(tmp_path, capsys):
    s = _write(tmp_path, "set.jsonl", tasks())
    c = _write(tmp_path, "cand.jsonl", rows(0, 1, 2, 3))
    b = _write(tmp_path, "base.jsonl", rows(0, 1, 2))
    argv = ["--set", s, "--candidate-results", c, "--baseline-results", b,
            "--candidate-provider", "openrouter",
            "--candidate-model-id", "example/candidate:free",
            "--baseline-provider", "openrouter",
            "--baseline-model-id", "example/baseline:free"]
    assert main(argv) == 20  # blocked: free not asserted
    assert json.loads(capsys.readouterr().out)["decision"] == "blocked"
    assert main(argv + ["--candidate-free", "--baseline-free"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "promote" and SECRET not in json.dumps(out)
    weak = _write(tmp_path, "weak.jsonl", rows(0))
    argv[3] = weak
    assert main(argv + ["--candidate-free", "--baseline-free"]) == 10
    assert json.loads(capsys.readouterr().out)["decision"] == "hold"
    argv[1] = str(tmp_path / "missing.jsonl")
    assert main(argv + ["--candidate-free", "--baseline-free"]) == 20
    assert json.loads(capsys.readouterr().out)["decision"] == "blocked"
