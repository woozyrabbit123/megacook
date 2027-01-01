"""Offline guard explain: verdict for a sample, sends nothing, never weakens the guard."""
import json

import pytest

from megacook.consult import guard
from megacook.consult.errors import PolicyRefusal, UsageError

FAKE_KEY = "sk-" + "b" * 24
SECRET_VALUE = "hunter2supersecret"


def test_clean_sample_is_allowed_and_sends_nothing():
    exp = guard.explain("please review this parser\nit handles retries\n", source="question")
    assert exp.allowed is True
    assert exp.verdict == "allowed"
    assert exp.finding_count == 0
    assert exp.rules == ()
    assert exp.over_by == 0
    assert exp.sends_nothing is True
    assert exp.scan_complete is True
    assert "allowed" in exp.render()
    assert "nothing was sent" in exp.render()


def test_refused_sample_groups_rules_with_lines_and_remediation():
    text = f"line one\napi_key = {SECRET_VALUE}\nkey {FAKE_KEY}\napi_key = {SECRET_VALUE}\n"
    exp = guard.explain(text, source="context pack")
    assert exp.allowed is False
    assert exp.verdict == "refused"
    by_rule = {r.rule: r for r in exp.rules}
    assert by_rule["credential-assignment"].count == 2
    assert by_rule["credential-assignment"].lines == (2, 4)
    assert by_rule["api-key"].count == 1
    assert by_rule["api-key"].lines == (3,)
    assert all(r.remediation for r in exp.rules)
    assert exp.finding_count == 3


def test_explain_never_echoes_matched_text_or_prompt():
    text = f"my private prompt words\napi_key = {SECRET_VALUE}\ntoken {FAKE_KEY}\n"
    exp = guard.explain(text, source=f"file {FAKE_KEY}")
    blob = exp.render() + json.dumps(exp.to_dict())
    assert SECRET_VALUE not in blob
    assert FAKE_KEY not in blob
    assert "my private prompt words" not in blob
    # A source label carrying a finding is withheld, not echoed.
    assert exp.source == "[source withheld]"


def test_source_label_is_bounded_and_control_chars_stripped():
    exp = guard.explain("clean", source="a\nb\r\t" + "x" * 500)
    assert "\n" not in exp.source and "\r" not in exp.source
    assert len(exp.source) <= 80


def test_oversize_and_findings_are_both_reported():
    # cmd_check / check_pack surface only one of these; explain shows both.
    text = f"api_key = {SECRET_VALUE}\n" + "x" * 100
    exp = guard.explain(text, limit=50)
    assert exp.allowed is False
    assert exp.over_by == len(text) - 50
    assert exp.finding_count == 1
    assert any("over" in reason for reason in exp.reasons)
    assert any("credential-assignment" in reason for reason in exp.reasons)


def test_explain_agrees_with_check_pack():
    samples = [
        ("clean text", 100),
        (f"token {FAKE_KEY}", 100),
        ("x" * 101, 100),
        ("", 100),
        ("password = os.environ['DB_PASS']", 100),
    ]
    for text, limit in samples:
        exp = guard.explain(text, limit=limit)
        try:
            guard.check_pack(text, limit=limit)
        except PolicyRefusal:
            assert exp.allowed is False, text[:30]
        else:
            assert exp.allowed is True, text[:30]


def test_line_list_is_bounded_but_count_is_exact():
    text = "\n".join(f"api_key = {SECRET_VALUE}" for _ in range(50))
    exp = guard.explain(text, limit=100_000)
    (rule,) = exp.rules
    assert rule.count == 50
    assert len(rule.lines) == guard.EXPLAIN_MAX_LINES_PER_RULE
    assert rule.lines_truncated is True


def test_huge_input_fails_closed_without_claiming_a_complete_scan():
    text = "x" * (guard.EXPLAIN_SCAN_CAP + 1)
    exp = guard.explain(text, limit=guard.EXPLAIN_SCAN_CAP + 100_000)
    assert exp.allowed is False
    assert exp.scan_complete is False
    assert exp.scanned_chars == guard.EXPLAIN_SCAN_CAP
    assert any("too large to explain" in reason for reason in exp.reasons)


def test_bad_inputs_raise_usage_error_not_a_verdict():
    for bad_text in (None, b"bytes", 42, ["x"]):
        with pytest.raises(UsageError):
            guard.explain(bad_text)
    for bad_limit in (0, -1, True, "100", 1.5, None, 10 ** 30):
        with pytest.raises(UsageError):
            guard.explain("clean", limit=bad_limit)


def test_path_like_text_is_scanned_never_opened(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exp = guard.explain("see ~/.ssh/id_rsa for details")
    assert exp.allowed is False
    assert {r.rule for r in exp.rules} == {"private-store-path"}
    assert list(tmp_path.iterdir()) == []  # explain writes nothing


def test_to_dict_is_json_serialisable_and_complete():
    exp = guard.explain(f"token {FAKE_KEY}\n", limit=10, source="q")
    data = json.loads(json.dumps(exp.to_dict()))
    assert data["verdict"] == "refused"
    assert data["allowed"] is False
    assert data["sends_nothing"] is True
    assert data["rules"][0]["rule"] == "api-key"
    assert data["rules"][0]["lines"] == [1]
    assert data["chars"] == len(f"token {FAKE_KEY}\n")
    assert data["limit"] == 10


def test_allowed_means_guard_only_not_send_approval():
    rendered = guard.explain("clean").render()
    assert "rate limits" in rendered  # other gates still apply; explain approves nothing

def test_huge_source_label_is_bounded_and_still_withheld_on_finding():
    exp = guard.explain("clean", source="x" * 1_000_000)
    assert len(exp.source) <= 80
    exp = guard.explain("clean", source="y" * 70 + " " + FAKE_KEY + "z" * 100_000)
    assert exp.source == "[source withheld]"
