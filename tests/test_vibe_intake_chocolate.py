"""Offline INTAKE preview: what would be accepted/rejected, sending/writing nothing."""
import copy
import json

import pytest

from megacook.vibe.intake import (
    MAX_PREVIEW_REPLY_CHARS,
    MAX_PREVIEW_REQUEST_CHARS,
    format_intake_preview,
    preview_intake,
    run_intake,
)

SECRET = "sk-live-DO-NOT-ECHO-12345"
OK_REPLY = {
    "summary": "A habit tracker storing ticks in the browser.",
    "assumptions": [{"text": "Storage", "default": "localStorage", "why": "no backend"}],
    "questions": [
        {"question": "Must it sync?", "changes_build": True, "why": "adds a backend"},
        {"question": "Dark mode?", "changes_build": False, "why": "preference"},
    ],
}


def test_preview_accepts_request_without_echoing_it_or_sending():
    out = preview_intake(f"  Build a tracker, key is {SECRET}  ")
    assert out["stage"] == "intake"
    assert out["preview"] is True and out["sends"] is False and out["writes"] is False
    assert out["accepted"] is True
    assert out["status"] == "ready_to_send"
    assert out["errors"] == []
    assert out["request"]["stripped_chars"] == len(f"Build a tracker, key is {SECRET}")
    assert out["prompt"]["messages"] == 2
    assert out["prompt"]["total_chars"] == (
        out["prompt"]["system_chars"] + out["prompt"]["user_chars"])
    assert out["worst_case_model_calls"] == 3
    # Neither the request nor the prompt text is echoed back (log-safe).
    assert SECRET not in json.dumps(out)
    assert SECRET not in format_intake_preview(out)


@pytest.mark.parametrize("bad", ["", "   ", "\n\t", None, 42, ["x"]])
def test_preview_rejects_empty_or_non_string_request(bad):
    out = preview_intake(bad)
    assert out["accepted"] is False
    assert out["status"] == "rejected"
    assert out["prompt"] is None
    assert any("request is empty" in e or "request must be a string" in e
               for e in out["errors"])


def test_preview_fails_closed_on_oversized_inputs():
    out = preview_intake("x" * (MAX_PREVIEW_REQUEST_CHARS + 1))
    assert out["accepted"] is False and out["prompt"] is None
    assert any("preview cap" in e for e in out["errors"])
    out = preview_intake("Build it", reply="{" + "x" * MAX_PREVIEW_REPLY_CHARS)
    assert out["accepted"] is False
    assert any("preview cap" in e for e in out["reply"]["errors"])


@pytest.mark.parametrize("rounds", [0, -1, True, "3", 2.5, None])
def test_preview_rejects_bad_max_rounds(rounds):
    out = preview_intake("Build it", max_rounds=rounds)
    assert out["accepted"] is False
    assert any("max_rounds" in e for e in out["errors"])


def test_preview_valid_reply_shows_normalised_outcome_and_drops():
    out = preview_intake("Build a tracker", reply=copy.deepcopy(OK_REPLY))
    assert out["accepted"] is True
    assert out["status"] == "needs_input"  # one build-changing question survives
    reply = out["reply"]
    assert reply["valid"] is True and reply["errors"] == []
    assert reply["counts"] == {"assumptions": 1, "questions": 1, "dropped_questions": 1}
    assert reply["intake"]["questions"][0]["id"] == "Q-1"
    assert reply["intake"]["dropped_questions"][0]["question"] == "Dark mode?"
    assert any("dropped" in w for w in out["warnings"])


def test_preview_ready_reply_and_json_string_reply_match():
    ready = {"summary": "An app.", "assumptions": [], "questions": []}
    as_dict = preview_intake("Build it", reply=ready)
    as_text = preview_intake("Build it", reply="```json\n" + json.dumps(ready) + "\n```")
    assert as_dict["status"] == as_text["status"] == "ready"
    assert as_dict["reply"]["intake"] == as_text["reply"]["intake"]


def test_preview_invalid_reply_reports_why_and_normalises_nothing():
    bad = {"summary": "", "assumptions": "nope",
           "questions": [{"question": "Sync?", "changes_build": True}]}
    out = preview_intake("Build it", reply=bad)
    assert out["accepted"] is False and out["status"] == "rejected"
    assert out["reply"]["valid"] is False
    assert out["reply"]["intake"] is None
    joined = " ".join(out["reply"]["errors"])
    assert "summary must be a non-empty string" in joined
    assert "assumptions must be a list" in joined
    assert "questions[0].why" in joined


@pytest.mark.parametrize("reply", ["not json at all", "{ truncated", "", 42, ["x"]])
def test_preview_corrupt_reply_fails_closed(reply):
    out = preview_intake("Build it", reply=reply)
    assert out["accepted"] is False
    assert out["reply"]["valid"] is False
    assert out["reply"]["intake"] is None
    assert out["reply"]["errors"]


def test_preview_deeply_nested_reply_fails_closed_not_crashes():
    out = preview_intake("Build it", reply="[" * 5000 + "]" * 5000)
    assert out["accepted"] is False
    assert out["reply"]["intake"] is None


def test_preview_bounds_reply_lists_and_fields():
    many = {"summary": "An app.", "questions": [],
            "assumptions": [{"text": "t", "default": "d"}] * 501}
    out = preview_intake("Build it", reply=many)
    assert out["accepted"] is False
    assert any("preview cap" in e for e in out["reply"]["errors"])
    huge_field = {"summary": "x" * 10001, "assumptions": [], "questions": []}
    out = preview_intake("Build it", reply=huge_field)
    assert out["accepted"] is False
    assert any("preview cap" in e for e in out["reply"]["errors"])


def test_preview_reports_ignored_extra_keys_bounded():
    reply = dict(OK_REPLY, **{f"extra_{i}": i for i in range(30)})
    out = preview_intake("Build it", reply=reply)
    assert out["accepted"] is True  # run_intake ignores extras too
    assert len(out["reply"]["ignored_keys"]) <= 20
    assert any("ignored" in w for w in out["warnings"])


def test_preview_does_not_mutate_reply_and_matches_run_intake(cfg):
    reply = copy.deepcopy(OK_REPLY)
    snapshot = copy.deepcopy(reply)
    out = preview_intake("Build a tracker", reply=reply)
    assert reply == snapshot

    class Client:
        def complete(self, role, model, messages, task_id):
            return json.dumps(OK_REPLY), model

    live = run_intake("Build a tracker", Client(), cfg, calls=[], task_id="t-1")
    for key in ("summary", "assumptions", "questions", "dropped_questions", "status"):
        assert out["reply"]["intake"][key] == live[key]


def test_format_preview_is_bounded_and_readable():
    text = format_intake_preview(preview_intake("Build it", reply=copy.deepcopy(OK_REPLY)))
    assert "sends nothing" in text and "needs_input" in text
    assert "Must it sync?" in text
    rejected = format_intake_preview(preview_intake(""))
    assert "rejected" in rejected and "request is empty" in rejected
    # Formatter itself fails closed on junk instead of crashing.
    assert "rejected" in format_intake_preview(None)
    assert "rejected" in format_intake_preview({"errors": ["e"] * 100})
