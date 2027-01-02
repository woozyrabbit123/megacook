"""Offline eval coverage flow: gaps, weakest areas, next-case suggestions."""
import json

import pytest

from megacook.eval_coverage import (
    EvalCoverageError,
    coverage_report,
    format_report,
    main,
)
from megacook.evalset import CATEGORIES, DIFFICULTIES
from megacook.quality import BUILTIN_CASES
from megacook.routing import TASK_CLASSES

SECRET = "SECRET-PROMPT-ORACLE-NOTE-XYZ"


def case(cid, category="shell", difficulty="easy", oracle="equals", **extra):
    row = {"id": cid, "prompt": SECRET, "category": category,
           "difficulty": difficulty,
           "oracle": {"type": oracle, "expected": SECRET},
           "notes": SECRET}
    row.update(extra)
    return row


def test_empty_set_reports_everything_uncovered():
    r = coverage_report([])
    assert r["total"] == 0
    assert r["uncovered"]["categories"] == list(CATEGORIES)
    assert r["uncovered"]["difficulties"] == list(DIFFICULTIES)
    assert set(TASK_CLASSES) <= set(r["uncovered"]["task_classes"])
    assert "tool_calling" in r["uncovered"]["task_classes"]
    assert len(r["uncovered"]["cells"]) == len(CATEGORIES) * len(DIFFICULTIES)
    assert r["suggested_next"]
    assert all(s["reason"] == "uncovered_cell" for s in r["suggested_next"])


def test_counts_matrix_shares_and_uncovered():
    r = coverage_report([
        case("aaa-one"), case("aaa-two"),
        case("bbb-one", "planning", "hard", "regex"),
    ])
    assert r["total"] == 3
    assert r["by_category"]["shell"] == {"count": 2, "share": round(2 / 3, 6)}
    assert r["by_category"]["refusal"]["count"] == 0
    assert r["by_difficulty"]["easy"]["count"] == 2
    assert r["cells"]["shell"]["easy"] == 2
    assert r["cells"]["shell"]["hard"] == 0
    assert {"category": "shell", "difficulty": "hard"} in r["uncovered"]["cells"]
    assert "file_edit" in r["uncovered"]["categories"]
    assert r["by_oracle_type"]["equals"]["count"] == 2
    assert "command" in r["uncovered"]["oracle_types"]


def test_task_class_derivation_and_explicit_override():
    r = coverage_report([
        case("aaa-one", "shell"),                 # -> code
        case("bbb-one", "json_transform"),        # -> extraction
        case("ccc-one", "refusal"),               # -> security
        case("ddd-one", "planning", task_class="drafting"),
        case("eee-one", "code"),                  # quality-style category
    ])
    assert r["by_task_class"]["code"]["count"] == 2
    assert r["by_task_class"]["extraction"]["count"] == 1
    assert r["by_task_class"]["security"]["count"] == 1
    assert r["by_task_class"]["drafting"]["count"] == 1
    assert "chat" in r["uncovered"]["task_classes"]
    # extra (quality-style) categories are accounted, not dropped
    assert r["by_category"]["code"]["count"] == 1


def test_quality_builtin_cases_compose():
    r = coverage_report(BUILTIN_CASES)
    assert r["total"] == len(BUILTIN_CASES)
    assert r["by_task_class"]["tool_calling"]["count"] == 1
    assert r["by_task_class"]["code"]["count"] == 2
    assert r["by_difficulty"]["unspecified"]["count"] == len(BUILTIN_CASES)
    assert "approval" in r["uncovered"]["task_classes"]


def test_thin_cells_and_weakest_areas_ordered():
    r = coverage_report([case("aaa-one")], min_per_cell=2)
    assert {"category": "shell", "difficulty": "easy", "count": 1} in r["thin"]["cells"]
    counts = [w["count"] for w in r["weakest_areas"]]
    assert counts == sorted(counts)
    assert r["weakest_areas"][0]["count"] == 0


def test_suggestions_unique_non_colliding_and_capped():
    existing = [case("cov-shell-easy-1", "file_edit", "hard")]
    r = coverage_report(existing, limit=5)
    sugg = r["suggested_next"]
    assert len(sugg) == 5
    ids = [s["suggested_id"] for s in sugg]
    assert len(set(ids)) == 5
    assert "cov-shell-easy-1" not in ids
    assert sugg[0]["category"] == "shell" and sugg[0]["difficulty"] == "easy"
    assert set(sugg[0]) == {"suggested_id", "category", "difficulty",
                            "task_class", "oracle_type", "reason"}
    assert coverage_report([], limit=0)["suggested_next"] == []
    # tool_call oracle is never suggested for a plain eval-set cell
    assert all(s["oracle_type"] != "tool_call"
               for s in coverage_report([], limit=50)["suggested_next"]
               if s["reason"] in ("uncovered_cell", "thin_cell"))


def test_suggestions_reach_uncovered_task_classes_when_cells_full():
    rows = []
    n = 0
    for cat in CATEGORIES:
        for diff in DIFFICULTIES:
            for _ in range(2):
                n += 1
                rows.append(case(f"case-{n:03d}", cat, diff))
    r = coverage_report(rows, min_per_cell=2, limit=50)
    reasons = [s["reason"] for s in r["suggested_next"]]
    assert "uncovered_cell" not in reasons and "thin_cell" not in reasons
    assert "uncovered_task_class" in reasons
    tc = [s for s in r["suggested_next"] if s["reason"] == "uncovered_task_class"]
    assert {s["task_class"] for s in tc} == set(r["uncovered"]["task_classes"])


def test_outcomes_pass_rates_and_weakest_scored():
    rows = [case("aaa-one"), case("aaa-two"),
            case("bbb-one", "planning", "hard")]
    r = coverage_report(rows, outcomes={"aaa-one": True, "aaa-two": False})
    assert r["scored"] == {"scored": 2, "unscored": 1, "passed": 1,
                           "pass_rate": 0.5}
    assert r["by_category"]["shell"]["pass_rate"] == 0.5
    assert r["by_category"]["planning"]["pass_rate"] is None
    assert r["weakest_scored"][0]["name"] == "shell"
    assert r["weakest_scored"][0]["pass_rate"] == 0.5


def test_no_outcomes_no_scored_section():
    r = coverage_report([case("aaa-one")])
    assert r["scored"] is None and r["weakest_scored"] == []
    assert "pass_rate" not in r["by_category"]["shell"]


@pytest.mark.parametrize("rows", [
    "not-a-list",
    [42],
    [{"category": "shell"}],                                   # missing id
    [case("Bad ID!")],
    [case("aaa-one"), case("aaa-one")],                        # duplicate
    [case("aaa-one", difficulty="impossible")],
    [case("aaa-one", oracle="telepathy")],
    [case("aaa-one", oracle=None)],
    [case("aaa-one", task_class="nonsense")],
    [case("aaa-one", category=SECRET)],
    [case("aaa-one", category="")],
])
def test_corrupt_rows_raise_without_leaking(rows):
    with pytest.raises(EvalCoverageError) as exc:
        coverage_report(rows)
    assert SECRET not in str(exc.value)


@pytest.mark.parametrize("kwargs", [
    {"min_per_cell": 0}, {"min_per_cell": True}, {"min_per_cell": 1.5},
    {"limit": -1}, {"limit": "3"},
    {"outcomes": {"ghost-case": True}},
    {"outcomes": {"aaa-one": 1}},
    {"outcomes": [("aaa-one", True)]},
])
def test_bad_arguments_raise(kwargs):
    with pytest.raises(EvalCoverageError):
        coverage_report([case("aaa-one")], **kwargs)


def test_prompts_oracles_notes_never_echoed():
    r = coverage_report([case("aaa-one"), case("bbb-one", "planning", "hard")],
                        outcomes={"aaa-one": False})
    blob = json.dumps(r) + format_report(r)
    assert SECRET not in blob
    assert "prompt" not in blob and "notes" not in blob


def test_format_report_is_deterministic_text():
    r = coverage_report([case("aaa-one")])
    text = format_report(r)
    assert text == format_report(coverage_report([case("aaa-one")]))
    assert "total: 1" in text
    assert "uncovered categories:" in text
    assert "suggested next:" in text


def test_cli_evalset_and_quality_sources(tmp_path, capsys):
    p = tmp_path / "set.jsonl"
    p.write_text(json.dumps(case("aaa-one")) + "\n", encoding="utf-8")
    assert main([str(p)]) == 0
    out = capsys.readouterr().out
    assert json.loads(out)["total"] == 1
    assert SECRET not in out
    assert main(["--source", "quality", "--format", "text"]) == 0
    out = capsys.readouterr().out
    assert f"total: {len(BUILTIN_CASES)}" in out
    assert main([str(tmp_path / "missing.jsonl")]) == 1
    assert SECRET not in capsys.readouterr().err
