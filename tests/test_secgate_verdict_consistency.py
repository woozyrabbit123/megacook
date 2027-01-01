"""secgate must fail closed on a self-contradictory or malformed model verdict.

The gate reply is untrusted model output.  ``parse_verdict`` used to accept
``pass``/``warn`` alongside a high-severity finding (exit 0/10 for a leaked
key), silently drop a non-list ``findings`` value, and accept findings with
unknown severities or no issue text -- so the one checkpoint whose whole job
is to block could wave a serious finding through because the model's verdict
word disagreed with its own findings.
"""
import json

import pytest

from megacook import secgate


def _reply(**over):
    obj = {"verdict": "pass", "reason": "clean", "findings": []}
    obj.update(over)
    return json.dumps(obj)


@pytest.mark.parametrize("verdict,severity", [
    ("pass", "high"),
    ("warn", "high"),
    ("pass", "medium"),
    ("pass", "HIGH"),
    ("warn", " High "),
])
def test_verdict_contradicting_finding_severity_is_rejected(verdict, severity):
    with pytest.raises(ValueError, match="contradicts"):
        secgate.parse_verdict(_reply(
            verdict=verdict, reason="looks fine",
            findings=[{"severity": severity, "issue": "leaked API key"}]))


@pytest.mark.parametrize("findings", [
    "high: leaked API key",                       # not a list: was dropped to []
    {"severity": "high", "issue": "leaked key"},  # not a list
    ["leaked API key"],                           # finding not an object
    [{"severity": "critical", "issue": "x"}],     # unknown severity
    [{"severity": "high"}],                       # no issue text
    [{"severity": "high", "issue": "  "}],        # blank issue text
    [{"issue": "leaked key"}],                    # no severity
    [{"severity": 3, "issue": "leaked key"}],     # non-string severity
])
def test_malformed_findings_are_rejected_not_dropped(findings):
    with pytest.raises(ValueError, match="findings"):
        secgate.parse_verdict(_reply(verdict="block", reason="bad",
                                     findings=findings))


@pytest.mark.parametrize("reason", ["", "   ", None, 42, ["clean"]])
def test_missing_or_non_string_reason_is_rejected(reason):
    with pytest.raises(ValueError, match="reason"):
        secgate.parse_verdict(_reply(reason=reason))


def test_too_many_findings_is_rejected():
    findings = [{"severity": "low", "issue": f"note {i}"} for i in range(51)]
    with pytest.raises(ValueError, match="findings"):
        secgate.parse_verdict(_reply(verdict="warn", reason="many",
                                     findings=findings))


@pytest.mark.parametrize("verdict,findings", [
    ("pass", []),
    ("pass", [{"severity": "low", "issue": "style nit"}]),
    ("warn", [{"severity": "medium", "issue": "chmod 777 in a comment"}]),
    ("warn", [{"severity": "low", "issue": "style nit"}]),
    ("block", [{"severity": "high", "issue": "leaked API key"}]),
    ("block", []),
])
def test_consistent_verdicts_still_parse(verdict, findings):
    out = secgate.parse_verdict(_reply(verdict=verdict, reason="because",
                                       findings=findings))
    assert out["verdict"] == verdict
    assert out["reason"] == "because"
    assert out["findings"] == findings


def test_severity_is_normalised_and_issue_trimmed():
    out = secgate.parse_verdict(_reply(
        verdict="block", reason="bad",
        findings=[{"severity": " High ", "issue": "  leaked key  "}]))
    assert out["findings"] == [{"severity": "high", "issue": "leaked key"}]


def test_check_falls_through_contradictory_reply_to_next_route(monkeypatch):
    replies = [
        {"verdict": "pass", "reason": "clean",
         "findings": [{"severity": "high", "issue": "leaked API key"}]},
        {"verdict": "block", "reason": "leaked key",
         "findings": [{"severity": "high", "issue": "API key in diff"}]},
    ]

    def fake_post(url, key, payload, timeout=120):
        return {"choices": [{"message": {"content": json.dumps(replies.pop(0))}}]}

    monkeypatch.setattr(secgate, "post_json", fake_post)
    out = secgate.check("secrets", "diff", env={"GROQ_API_KEY": "g"})
    assert out["verdict"] == "block"
    assert out["model"] == "groq:openai/gpt-oss-20b"


def test_check_blocks_when_every_route_contradicts_itself(monkeypatch):
    def fake_post(url, key, payload, timeout=120):
        content = _reply(findings=[{"severity": "high", "issue": "leaked key"}])
        return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(secgate, "post_json", fake_post)
    out = secgate.check("secrets", "diff", env={"GROQ_API_KEY": "g"})
    assert out["verdict"] == "block"
    assert out["model"] is None
    assert "gate error" in out["reason"]
