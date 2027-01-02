"""Offline due/overdue report over HookState (chocolate).

The report must claim/send/write nothing and echo no claim/body/diff/key/reason
text: only kinds, statuses, counts and validated times.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone

import pytest

from megacook.consult import hooks
from megacook.consult.errors import UsageError

SECRET = "sk-live-SECRET-do-not-echo"


def _utc(*args) -> float:
    return datetime(*args, tzinfo=timezone.utc).timestamp()


NOW = _utc(2026, 12, 30, 4, 0)  # after the 03:00Z nightly slot


def _write_state(home, data) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "hooks-state.json").write_text(json.dumps(data), encoding="utf-8")


def _base_state(**over):
    data = {"pr_seen": {}, "done_seen": {}, "reset_seen": {}, "refused": {},
            "nightly_last": None, "nightly_seen": {}}
    data.update(over)
    return data


# --------------------------------------------------------------- nightly / counts

def test_missing_home_reports_nightly_due_and_creates_nothing(tmp_path):
    home = tmp_path / "missing"
    report = hooks.hooks_due_report(home=home, now=NOW)
    assert report["read_only"] is True and report["state_present"] is False
    assert report["due"] == ["nightly"]
    assert report["due_unknown"] == ["stuck", "pr-review", "before-done"]
    nightly = report["hooks"]["nightly"]
    assert nightly["due"] is True and nightly["status"] == "due"
    assert nightly["slot_at"] == "2026-12-30T03:00:00Z"
    assert nightly["due_since"] == "2026-12-30T03:00:00Z"
    assert nightly["overdue_seconds"] == 3600
    assert nightly["next_due_at"] == "2026-12-30T03:00:00Z"
    assert nightly["upcoming_slot_at"] == "2026-12-31T03:00:00Z"
    assert nightly["last_run_at"] is None and nightly["answered_count"] == 0
    for kind in ("stuck", "pr-review", "before-done"):
        assert report["hooks"][kind]["due"] is None
        assert report["hooks"][kind]["status"] == "input-required"
        assert report["hooks"][kind]["seen_count"] == 0
    assert not home.exists()  # read-only: nothing created
    json.dumps(report, allow_nan=False)


def test_nightly_already_ran_next_due_is_next_slot(tmp_path):
    home = tmp_path / "state"
    _write_state(home, _base_state(nightly_last="2026-12-30T03:00:00Z",
                                   nightly_seen={"q1": "2026-12-30T03:00:00Z",
                                                 "q2": "2026-12-29T03:00:00Z"}))
    report = hooks.hooks_due_report(home=home, now=NOW)
    nightly = report["hooks"]["nightly"]
    assert report["due"] == [] and nightly["due"] is False
    assert nightly["status"] == "not-due"
    assert nightly["next_due_at"] == "2026-12-31T03:00:00Z"
    assert nightly["overdue_seconds"] is None and nightly["due_since"] is None
    assert nightly["last_run_at"] == "2026-12-30T03:00:00Z"
    assert nightly["answered_count"] == 2
    assert nightly["last_seen_at"] == "2026-12-30T03:00:00Z"


def test_nightly_overdue_by_days_and_before_slot(tmp_path):
    home = tmp_path / "state"
    _write_state(home, _base_state(nightly_last="2026-12-27T03:00:00Z"))
    nightly = hooks.hooks_due_report(home=home, now=NOW)["hooks"]["nightly"]
    assert nightly["due"] is True and nightly["overdue_seconds"] == 3600
    assert nightly["last_run_at"] == "2026-12-27T03:00:00Z"
    # Before today's slot, the pending slot is yesterday's.
    early = hooks.hooks_due_report(home=tmp_path / "none", now=_utc(2026, 12, 30, 2, 0))
    assert early["hooks"]["nightly"]["slot_at"] == "2026-12-29T03:00:00Z"
    assert early["hooks"]["nightly"]["overdue_seconds"] == 23 * 3600
    assert early["hooks"]["nightly"]["upcoming_slot_at"] == "2026-12-30T03:00:00Z"


def test_nightly_future_last_run_is_not_due_and_pushes_next_due(tmp_path):
    home = tmp_path / "state"
    _write_state(home, _base_state(nightly_last="2027-01-02T03:00:00Z"))
    nightly = hooks.hooks_due_report(home=home, now=NOW)["hooks"]["nightly"]
    assert nightly["due"] is False and nightly["last_run_in_future"] is True
    assert nightly["next_due_at"] == "2027-01-03T03:00:00Z"


def test_counts_last_seen_invalid_future_and_no_secret_echo(tmp_path):
    home = tmp_path / "state"
    _write_state(home, _base_state(
        pr_seen={f"o/r#1@abc{SECRET}": "2026-12-29T00:00:00Z",
                 "o/r#2@def": "2026-12-30T01:00:00Z",
                 "o/r#3@ghi": "not-a-time",
                 "o/r#4@jkl": "2027-06-01T00:00:00Z"},
        done_seen={"a" * 16: "2026-12-28T00:00:00Z"},
        reset_seen={SECRET: "2026-12-27T00:00:00Z"},
        refused={"nightly:qhash": {"ts": "2026-12-26T00:00:00Z",
                                   "reason": f"privacy {SECRET}"},
                 "b" * 16: {"ts": "garbage", "reason": SECRET}},
        nightly_seen={"q": "2026-12-29T03:00:00Z"},
        surprise_top_level=SECRET,
    ))
    report = hooks.hooks_due_report(home=home, now=NOW)
    assert SECRET not in json.dumps(report)
    assert report["hooks"]["pr-review"]["seen_count"] == 4
    assert report["hooks"]["pr-review"]["last_seen_at"] == "2027-06-01T00:00:00Z"
    assert report["hooks"]["before-done"]["seen_count"] == 1
    assert report["hooks"]["stuck"]["seen_count"] == 1
    assert report["hooks"]["stuck"]["last_seen_at"] == "2026-12-27T00:00:00Z"
    assert report["refused_count"] == 2
    assert report["refused_nightly_count"] == 1
    assert report["refused_other_count"] == 1
    assert report["invalid_timestamp_count"] == 2  # pr garbage + refused garbage
    assert report["future_timestamp_count"] == 1
    assert report["unknown_state_keys"] == 1


# --------------------------------------------------------------- optional inputs

def test_stuck_input_due_not_due_seen_and_refused(tmp_path):
    home = tmp_path / "state"
    _write_state(home, _base_state(
        reset_seen={"ep-seen": "2026-12-30T00:00:00Z"},
        refused={"ep-refused": {"ts": "2026-12-30T00:00:00Z", "reason": SECRET}}))
    due = hooks.hooks_due_report(home=home, now=NOW, params={
        "stuck": {"first_failure": NOW - 3600, "attempts": 1,
                  "stuck_key": "ep-new"}})["hooks"]["stuck"]
    assert due["due"] is True and due["status"] == "due"
    assert due["due_since"] == "2026-12-30T03:15:00Z"
    assert due["overdue_seconds"] == 2700
    assert due["next_due_at"] == "2026-12-30T03:15:00Z"

    waiting = hooks.hooks_due_report(home=home, now=NOW, params={
        "stuck": {"first_failure": NOW - 300, "attempts": 1}})["hooks"]["stuck"]
    assert waiting["due"] is False and waiting["status"] == "not-due"
    assert waiting["next_due_at"] == "2026-12-30T04:10:00Z"
    assert waiting["overdue_seconds"] is None

    by_attempts = hooks.hooks_due_report(home=home, now=NOW, params={
        "stuck": {"attempts": 2}})["hooks"]["stuck"]
    assert by_attempts["due"] is True and by_attempts["due_since"] is None

    for key, status in (("ep-seen", "already-consulted"), ("ep-refused", "refused")):
        row = hooks.hooks_due_report(home=home, now=NOW, params={
            "stuck": {"attempts": 5, "stuck_key": key}})["hooks"]["stuck"]
        assert row["due"] is False and row["status"] == status
    assert SECRET not in json.dumps(hooks.hooks_due_report(home=home, now=NOW))


def test_pr_input_due_seen_refused_body_and_draft(tmp_path):
    home = tmp_path / "state"
    key = hooks.pr_key("o/r", 7, "abc123def456")
    _write_state(home, _base_state(
        pr_seen={key: "2026-12-30T00:00:00Z"},
        refused={hooks.pr_key("o/r", 8, "abc123def456"):
                 {"ts": "2026-12-30T00:00:00Z", "reason": SECRET,
                  "body_sha": hooks._sha("body v1")}}))
    base = {"repo": "o/r", "pr_number": 9, "head_sha": "abc123def456789"}
    report = hooks.hooks_due_report(home=home, now=NOW, params={"pr-review": base})
    assert report["hooks"]["pr-review"]["due"] is True
    assert "pr-review" in report["due"] and "o/r" not in json.dumps(report)

    seen = hooks.hooks_due_report(home=home, now=NOW, params={
        "pr-review": {**base, "pr_number": 7}})["hooks"]["pr-review"]
    assert seen["due"] is False and seen["status"] == "already-consulted"

    refused = hooks.hooks_due_report(home=home, now=NOW, params={
        "pr-review": {**base, "pr_number": 8, "body": "body v1"}})["hooks"]["pr-review"]
    assert refused["due"] is False and refused["status"] == "refused"
    edited = hooks.hooks_due_report(home=home, now=NOW, params={
        "pr-review": {**base, "pr_number": 8, "body": "body v2 " + SECRET}})
    assert edited["hooks"]["pr-review"]["due"] is True
    assert SECRET not in json.dumps(edited) and "body v2" not in json.dumps(edited)

    for extra, status in (({"draft": True}, "draft"), ({"state": "MERGED"}, "not-open")):
        row = hooks.hooks_due_report(home=home, now=NOW, params={
            "pr-review": {**base, **extra}})["hooks"]["pr-review"]
        assert row["due"] is False and row["status"] == status

    # Refused with a body hash but no body supplied: an edited body would retry,
    # so this is honestly undecidable rather than due or refused.
    unknown = hooks.hooks_due_report(home=home, now=NOW, params={
        "pr-review": {**base, "pr_number": 8}})
    assert unknown["hooks"]["pr-review"]["due"] is None
    assert unknown["hooks"]["pr-review"]["status"] == "refused-body-unknown"
    assert "pr-review" in unknown["due_unknown"]


def test_claim_input_due_seen_refused_without_echo(tmp_path):
    home = tmp_path / "state"
    claim = f"all done {SECRET}"
    _write_state(home, _base_state(
        done_seen={hooks.claim_key("seen claim"): "2026-12-30T00:00:00Z"},
        refused={hooks.claim_key("refused claim"):
                 {"ts": "2026-12-30T00:00:00Z", "reason": SECRET}}))
    report = hooks.hooks_due_report(home=home, now=NOW,
                                    params={"before-done": {"claim": claim}})
    assert report["hooks"]["before-done"]["due"] is True
    assert SECRET not in json.dumps(report) and claim not in json.dumps(report)
    for text, status in (("seen claim", "already-consulted"),
                         ("refused claim", "refused")):
        row = hooks.hooks_due_report(home=home, now=NOW, params={
            "before-done": {"claim": text}})["hooks"]["before-done"]
        assert row["due"] is False and row["status"] == status


# --------------------------------------------------------------- hostile state

def test_report_is_read_only_on_existing_state(tmp_path):
    home = tmp_path / "state"
    _write_state(home, _base_state(nightly_last="2026-12-30T03:00:00Z"))
    path = home / "hooks-state.json"
    before = (path.read_bytes(), path.stat().st_mtime_ns, sorted(os.listdir(home)))
    first = hooks.hooks_due_report(home=home, now=NOW)
    second = hooks.hooks_due_report(state=hooks.HookState(home), now=NOW)
    assert first == second
    assert (path.read_bytes(), path.stat().st_mtime_ns,
            sorted(os.listdir(home))) == before


@pytest.mark.parametrize("raw", [
    "{broken " + SECRET,
    "[]",
    '{"pr_seen": []}',
    '{"pr_seen": {}, "pr_seen": {}}',
    '{"nightly_last": NaN}',
    '{"nightly_last": Infinity}',
    '{"nightly_last": 1e999}',
    '{"nightly_last": "garbage' + SECRET + '"}',
    '{"nightly_last": {"ts": 1}}',
    '{"nightly_last": ' + "[" * 5000 + "]" * 5000 + "}",
    "",
])
def test_corrupt_state_fails_closed_without_echo(tmp_path, raw):
    home = tmp_path / "state"
    home.mkdir()
    (home / "hooks-state.json").write_text(raw, encoding="utf-8")
    with pytest.raises(UsageError) as exc:
        hooks.hooks_due_report(home=home, now=NOW)
    assert SECRET not in str(exc.value)


def test_symlink_fifo_and_dir_state_refused(tmp_path):
    target = tmp_path / "target.json"
    target.write_text(json.dumps(_base_state()), encoding="utf-8")
    home = tmp_path / "link-home"
    home.mkdir()
    (home / "hooks-state.json").symlink_to(target)
    with pytest.raises(UsageError):
        hooks.hooks_due_report(home=home, now=NOW)

    fifo_home = tmp_path / "fifo-home"
    fifo_home.mkdir()
    os.mkfifo(fifo_home / "hooks-state.json")
    with pytest.raises(UsageError):  # must not block opening the FIFO
        hooks.hooks_due_report(home=fifo_home, now=NOW)

    dir_home = tmp_path / "dir-home"
    (dir_home / "hooks-state.json").mkdir(parents=True)
    with pytest.raises(UsageError):
        hooks.hooks_due_report(home=dir_home, now=NOW)


def test_oversized_state_refused(tmp_path, monkeypatch):
    home = tmp_path / "state"
    _write_state(home, _base_state(pr_seen={f"k{i}": "2026-12-30T00:00:00Z"
                                           for i in range(50)}))
    monkeypatch.setattr(hooks, "_DUE_REPORT_MAX_STATE_BYTES", 128)
    with pytest.raises(UsageError, match="too large"):
        hooks.hooks_due_report(home=home, now=NOW)


def test_invalid_now_hour_and_params_rejected(tmp_path):
    home = tmp_path / "state"
    for bad_now in (math.inf, -math.inf, math.nan, True, "now", -1, 1e20):
        with pytest.raises(UsageError):
            hooks.hooks_due_report(home=home, now=bad_now)
    for bad_hour in (math.inf, math.nan, 3.5, True, "3"):
        with pytest.raises(UsageError):
            hooks.hooks_due_report(home=home, now=NOW, hour_utc=bad_hour)
    # Hour wraps like nightly_due.
    wrapped = hooks.hooks_due_report(home=home, now=NOW, hour_utc=27)
    assert wrapped["hooks"]["nightly"]["slot_at"] == "2026-12-30T03:00:00Z"

    bad_params = [
        {"nope": {}},
        {"stuck": {"attempts": -1}},
        {"stuck": {"attempts": 1.5}},
        {"stuck": {"attempts": True}},
        {"stuck": {"first_failure": math.inf}},
        {"stuck": {"first_failure": "inf"}},
        {"stuck": {"question": SECRET}},          # text inputs are not accepted
        {"pr-review": {"repo": "o/r", "pr_number": 1, "head_sha": "abc",
                       "diff": SECRET}},           # diff is never taken or echoed
        {"pr-review": {"repo": "", "pr_number": 1, "head_sha": "abc"}},
        {"before-done": {"claim": ""}},
        {"before-done": {"claim": 42}},
        {"before-done": {"claim": "x" * 1_000_001}},
        "not-a-dict",
    ]
    for params in bad_params:
        with pytest.raises(UsageError) as exc:
            hooks.hooks_due_report(home=home, now=NOW, params=params)
        assert SECRET not in str(exc.value)
    assert not home.exists()
