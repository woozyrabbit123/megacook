"""Behavioural coverage for megacook.vibe.intake: validation, normalisation and repair."""
import json

import pytest

from megacook.vibe import VibeError
from megacook.vibe.intake import (
    INTAKE_SCHEMA,
    INTAKE_SYSTEM,
    build_intake_messages,
    normalise_intake,
    run_intake,
    validate_intake,
)

INTAKE_OK = {
    "summary": "A habit tracker that stores daily ticks in the browser.",
    "assumptions": [
        {"text": "Where habits are stored", "default": "browser localStorage",
         "why": "no backend requested"},
    ],
    "questions": [],
}


class StubClient:
    """Deterministic single-role client; returns the queued replies in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, role, model, messages, task_id):
        self.calls.append({"stage": role, "model": model, "task_id": task_id,
                           "system": messages[0]["content"], "user": messages[1]["content"]})
        value = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        if isinstance(value, str):
            return value, model
        return json.dumps(value), model


def test_build_intake_messages_carries_request_and_optional_repair():
    plain = build_intake_messages("  Build a habit tracker  ")
    assert plain[0] == {"role": "system", "content": INTAKE_SYSTEM}
    assert "REQUEST:\n  Build a habit tracker  \n" in plain[1]["content"]
    assert INTAKE_SCHEMA in plain[1]["content"]
    assert "REJECTED" not in plain[1]["content"]

    base = build_intake_messages("Build a habit tracker")
    repaired = build_intake_messages("Build a habit tracker", "REJECTED: fix summary")
    assert repaired[1]["content"].startswith(base[1]["content"])
    assert repaired[1]["content"].endswith("\n\nREJECTED: fix summary")


def test_validate_intake_rejects_non_object():
    assert validate_intake(["not", "a", "dict"]) == ["top-level JSON must be an object"]
    assert validate_intake(None) == ["top-level JSON must be an object"]


def test_validate_intake_requires_both_lists():
    errs = validate_intake({"summary": "ok"})
    assert "assumptions must be a list (use [] when empty)" in errs
    assert "questions must be a list (use [] when empty)" in errs


def test_validate_intake_rejects_non_list_assumptions():
    errs = validate_intake({"summary": "ok", "assumptions": {"text": "x"}, "questions": []})
    assert "assumptions must be a list" in errs
    assert not any("assumptions[" in e for e in errs)


def test_validate_intake_checks_assumption_items():
    errs = validate_intake({
        "summary": "ok",
        "assumptions": [
            "not an object",
            {"text": "", "default": "x"},
            {"text": "x", "default": "y", "why": 42},
        ],
        "questions": [],
    })
    assert "assumptions[0] must be an object" in errs
    assert "assumptions[1].text must be a non-empty string" in errs
    assert "assumptions[2].why must be a string" in errs
    # a None "why" is treated as absent, not a type error
    ok = validate_intake({"summary": "ok", "assumptions": [
        {"text": "x", "default": "y", "why": None}], "questions": []})
    assert ok == []


def test_validate_intake_rejects_non_list_questions():
    errs = validate_intake({"summary": "ok", "assumptions": [], "questions": "q?"})
    assert "questions must be a list" in errs


def test_validate_intake_checks_question_items():
    errs = validate_intake({
        "summary": "ok",
        "assumptions": [],
        "questions": [
            "not an object",
            {"question": "", "changes_build": False},
            {"question": "Which DB?", "changes_build": False, "why": 7},
        ],
    })
    assert "questions[0] must be an object" in errs
    assert "questions[1].question must be a non-empty string" in errs
    assert "questions[2].why must be a string" in errs
    # non-build-changing questions do not need a "why", and None is fine
    ok = validate_intake({"summary": "ok", "assumptions": [], "questions": [
        {"question": "Dark mode?", "changes_build": False, "why": None}]})
    assert ok == []


def test_normalise_intake_strips_fields_and_drops_non_build_questions():
    raw = {
        "summary": "  A habit tracker.  ",
        "assumptions": [
            {"text": "  Where stored  ", "default": "  localStorage  ",
             "why": "  no backend  "},
            {"text": "Shape", "default": "single page", "why": 5},
            {"text": "Plain", "default": "HTML"},
        ],
        "questions": [
            {"question": "  Should it sync?  ", "changes_build": True, "why": "  adds backend  "},
            {"question": "Dark mode?", "changes_build": False, "why": "preference"},
            {"question": "Colour?", "changes_build": 0},
        ],
    }
    out = normalise_intake(raw)
    assert out["summary"] == "A habit tracker."
    assert out["status"] == "needs_input"
    assert [a["id"] for a in out["assumptions"]] == ["A-1", "A-2", "A-3"]
    assert out["assumptions"][0] == {
        "id": "A-1", "text": "Where stored", "default": "localStorage", "why": "no backend"}
    assert out["assumptions"][1]["why"] == ""
    assert out["assumptions"][2]["why"] == ""
    assert out["questions"] == [{
        "question": "Should it sync?", "changes_build": True,
        "why": "adds backend", "id": "Q-1"}]
    assert [q["question"] for q in out["dropped_questions"]] == ["Dark mode?", "Colour?"]
    assert all("id" not in q for q in out["dropped_questions"])
    assert out["dropped_questions"][1]["changes_build"] is False
    assert out["dropped_questions"][1]["why"] == ""


def test_normalise_intake_is_ready_when_only_dropped_questions_remain():
    out = normalise_intake({
        "summary": " An app. ", "assumptions": [],
        "questions": [{"question": "Colour?", "changes_build": False}],
    })
    assert out["status"] == "ready"
    assert out["questions"] == []
    assert len(out["dropped_questions"]) == 1


@pytest.mark.parametrize("text", ["", "   ", "\n\t", None])
def test_run_intake_rejects_empty_request(text, cfg):
    with pytest.raises(VibeError) as exc:
        run_intake(text, StubClient([INTAKE_OK]), cfg, calls=[], task_id="t-1")
    assert "request is empty" in str(exc.value)


def test_run_intake_repairs_invalid_reply_and_normalises(cfg):
    bad = {"summary": "", "assumptions": [{"text": "Store", "default": "localStorage"}],
           "questions": []}
    good = {
        "summary": " A habit tracker. ",
        "assumptions": [{"text": " Store ", "default": " localStorage ", "why": " tiny "}],
        "questions": [{"question": " Sync? ", "changes_build": True, "why": " backend "}],
    }
    client = StubClient([bad, good])
    calls = []
    out = run_intake("  Build a tracker  ", client, cfg, calls=calls, task_id="task-9")
    assert len(client.calls) == 2
    assert client.calls[0]["stage"] == "intake"
    assert client.calls[0]["task_id"] == "task-9:intake:r1"
    assert "REJECTED" not in client.calls[0]["user"]
    assert client.calls[1]["task_id"] == "task-9:intake:r2"
    assert "REJECTED" in client.calls[1]["user"]
    assert "summary must be a non-empty string" in client.calls[1]["user"]
    assert out["request"] == "Build a tracker"
    assert out["summary"] == "A habit tracker."
    assert out["status"] == "needs_input"
    assert out["assumptions"] == [{
        "id": "A-1", "text": "Store", "default": "localStorage", "why": "tiny"}]
    assert out["questions"] == [{
        "question": "Sync?", "changes_build": True, "why": "backend", "id": "Q-1"}]
    assert out["model"] == client.calls[0]["model"]
    # ask_json records each attempt on the caller's ledger list
    assert len(calls) == 2
    assert [c.get("stage") for c in calls] == ["intake", "intake"]
