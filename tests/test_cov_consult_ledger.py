"""Behavioural coverage of megacook.consult.ledger: validation, loading, rewrite safety."""
import json
from unittest import mock

import pytest

from megacook.consult import ledger
from megacook.consult.errors import UsageError


def _row(**kw):
    base = {"id": "c1", "question": "Should we ship it?",
            "surfaces": [{"name": "perplexity", "role": "attack"},
                         {"name": "grok", "role": "propose"}],
            "rounds": 1, "result": "unresolved", "changed": [], "hit_for": [],
            "verified": False}
    base.update(kw)
    return base


def test_validate_row_rejects_a_non_object_and_a_missing_question():
    with pytest.raises(UsageError, match="must be an object"):
        ledger.validate_row(["not", "a", "row"])
    with pytest.raises(UsageError, match="needs a question"):
        ledger.validate_row(_row(question=""))
    with pytest.raises(UsageError, match="needs a question"):
        ledger.validate_row(_row(question=None))


@pytest.mark.parametrize("bad", [[], None, "grok", {"name": "grok", "role": "propose"}])
def test_surfaces_must_be_a_non_empty_list(bad):
    with pytest.raises(UsageError, match="non-empty list"):
        ledger.validate_row(_row(surfaces=bad))


def test_surface_items_accept_pairs_and_dicts_and_reject_junk():
    clean = ledger.validate_row(_row(surfaces=[("gemini", "propose"),
                                               {"name": "claude", "role": "attack"}]))
    assert clean["surfaces"] == [{"name": "gemini", "role": "propose"},
                                 {"name": "claude", "role": "attack"}]
    with pytest.raises(UsageError, match="each surface must be"):
        ledger.validate_row(_row(surfaces=[42]))       # not iterable
    with pytest.raises(UsageError, match="each surface must be"):
        ledger.validate_row(_row(surfaces=["abc"]))    # wrong unpack length
    for missing in ({"name": "grok"}, ("grok", ""), (None, "attack")):
        with pytest.raises(UsageError, match="needs a name and a role"):
            ledger.validate_row(_row(surfaces=[missing]))


def test_validate_row_defaults_missing_rounds_and_rejects_coercion():
    # #274: a present rounds value is never coerced -- only missing/None defaults.
    assert ledger.validate_row(_row(rounds=None))["rounds"] == 1
    assert ledger.validate_row(_row(rounds=2))["rounds"] == 2
    for bad in (0, -1, "3", 1.9, True, float("nan")):
        with pytest.raises(UsageError, match="rounds must be an int"):
            ledger.validate_row(_row(rounds=bad))


def test_append_row_refuses_an_invalid_row_and_writes_nothing(tmp_path):
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(UsageError, match="result must be one of"):
        ledger.append_row(_row(id="c1", result="maybe"), path=path)
    with pytest.raises(UsageError, match="requires verified=true"):
        ledger.append_row(_row(id="c1", result="verified-change", verified=False), path=path)
    with pytest.raises(UsageError, match="verified=true only fits"):
        ledger.append_row(_row(id="c1", result="unresolved", verified=True), path=path)
    assert not path.exists()


def test_record_outcome_updates_the_last_matching_row_when_ids_repeat(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append_row(_row(id="c1", question="first ask"), path=path)
    ledger.append_row(_row(id="c1", question="second ask"), path=path)
    ledger.append_row(_row(id="c2", question="other"), path=path)
    updated = ledger.record_outcome("c1", result="rejected", note="no effect", path=path)
    assert updated["question"] == "second ask" and updated["note"] == "no effect"
    rows = ledger.load_rows(path)
    assert [r["result"] for r in rows] == ["unresolved", "rejected", "unresolved"]
    assert rows[0]["note"] == "" and rows[1]["note"] == "no effect"


def test_validate_row_defaults_changed_and_hit_for_and_rejects_a_bare_hit():
    clean = ledger.validate_row(_row(changed=None, hit_for=None))
    assert clean["changed"] == [] and clean["hit_for"] == []
    # #274: a bare-string hit_for is corrupt on disk, not a one-hit shorthand
    # (record_outcome keeps the convenience wrap for its own argument).
    with pytest.raises(UsageError, match="hit_for must be a list"):
        ledger.validate_row(_row(result="verified-change", verified=True,
                                 changed=["a.py"], hit_for="grok"))


def test_load_rows_skips_blank_lines_and_reports_bad_lines(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(
        json.dumps(_row(id="a")) + "\n\n   \n" + json.dumps(_row(id="b")) + "\n",
        encoding="utf-8")
    assert [r["id"] for r in ledger.load_rows(path)] == ["a", "b"]

    path.write_text(json.dumps(_row(id="a")) + "\n{not json\n", encoding="utf-8")
    with pytest.raises(UsageError) as exc:
        ledger.load_rows(path)
    assert f"{path}:2: invalid JSON" in str(exc.value)

    path.write_text('"just a string"\n', encoding="utf-8")
    with pytest.raises(UsageError) as exc:
        ledger.load_rows(path)
    assert f"{path}:1: row is not a JSON object" in str(exc.value)


def test_record_outcome_rewrite_failure_leaves_the_ledger_intact(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append_row(_row(id="c1"), path=path)
    original = path.read_text(encoding="utf-8")
    with mock.patch.object(ledger.os, "replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            ledger.record_outcome("c1", result="verified-change", changed=["x.py"],
                                  hit_for="grok", verified=True, path=path)
    assert path.read_text(encoding="utf-8") == original
    assert [p.name for p in tmp_path.iterdir()] == ["ledger.jsonl"]


def test_record_outcome_survives_an_unlink_error_and_reraises(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append_row(_row(id="c1"), path=path)
    original = path.read_text(encoding="utf-8")
    with mock.patch.object(ledger.os, "replace", side_effect=OSError("rename failed")), \
            mock.patch.object(ledger.os, "unlink", side_effect=OSError("busy")):
        with pytest.raises(OSError, match="rename failed"):
            ledger.record_outcome("c1", result="verified-change", changed=["x.py"],
                                  hit_for="grok", verified=True, path=path)
    assert path.read_text(encoding="utf-8") == original
    leftovers = [p for p in tmp_path.iterdir() if p.name != "ledger.jsonl"]
    assert len(leftovers) == 1  # the temp rewrite could not be unlinked
    leftovers[0].unlink()


def test_daily_line_filters_to_the_requested_day():
    rows = [
        _row(id="old", ts="2026-12-30T21:00:00Z", result="rejected"),
        _row(id="new", ts="2026-12-31T08:00:00Z", result="verified-change",
             verified=True, changed=["cli.py"], hit_for=["grok"]),
    ]
    day_line = ledger.daily_line(rows, day="2026-12-30")
    assert "1 consults" in day_line and "0 verified hits" in day_line
    assert "best win: none" in day_line
    assert "grok 0/1 (0%)" in day_line

    full = ledger.daily_line(rows)
    assert "2 consults, 1 verified hits" in full
    assert "best win: cli.py" in full
    assert "grok 1/2 (50%)" in full
    assert "perplexity 0/2 (0%)" in full
