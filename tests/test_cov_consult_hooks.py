"""Behavioural coverage tests for megacook.consult.hooks edge and dispatch paths.

No browser, no network: gh subprocess calls and the seats runner are stubbed;
hook state and context files live under ``tmp_path``.  The tests pin the real
refusal/retry semantics, timestamp parsing, queue validation and the nightly
pick/refuse flow.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from megacook.consult import hooks, seats
from megacook.consult.errors import PolicyRefusal, UsageError


NOW_STUCK = 1_700_000_000.0


def _utc(*args) -> float:
    return datetime(*args, tzinfo=timezone.utc).timestamp()


# --------------------------------------------------------------- timestamp helpers

def test_parse_ts_rejects_unparseable_values_and_accepts_naive_iso():
    assert hooks._parse_ts(None) is None
    assert hooks._parse_ts("") is None
    assert hooks._parse_ts("1700000000") == 1_700_000_000.0
    assert hooks._parse_ts("2026-12-30T20:00:00Z") == hooks._parse_ts("2026-12-30T20:00:00")
    with pytest.raises(UsageError, match="first-failure: cannot parse timestamp"):
        hooks._parse_ts("not-a-timestamp", name="first-failure")
    with pytest.raises(UsageError, match="cannot parse timestamp"):
        hooks._parse_ts(True, name="first-failure")


def test_iso_formats_epoch_and_handles_none():
    assert hooks._iso(None) is None
    assert hooks._iso(0) == "1970-01-01T00:00:00Z"
    assert hooks._iso(1_700_000_000) == "2023-11-14T22:13:20Z"


# --------------------------------------------------------------- pure trigger rules

def test_stuck_due_refuses_negative_attempts_and_explains_not_due():
    with pytest.raises(UsageError, match="attempts cannot be negative"):
        hooks.stuck_due(None, -1, NOW_STUCK)

    no_time = hooks.stuck_due(None, 1, NOW_STUCK)
    assert no_time["due"] is False and no_time["elapsed_minutes"] is None
    assert "1 attempt(s) and no first-failure time" in no_time["reason"]

    waiting = hooks.stuck_due(NOW_STUCK - 60, 0, NOW_STUCK)
    assert waiting["due"] is False and waiting["elapsed_minutes"] == 1.0
    assert "not stuck yet" in waiting["reason"] and "min left" in waiting["reason"]

    by_attempts = hooks.stuck_due(None, 2, NOW_STUCK)
    assert by_attempts["due"] is True and by_attempts["elapsed_minutes"] is None
    assert "2 failed attempts" in by_attempts["reason"]


def test_pr_review_due_validates_inputs_and_reports_refusal_reasons():
    with pytest.raises(UsageError, match="needs repo and head_sha"):
        hooks.pr_review_due("", 1, "abc123")
    with pytest.raises(UsageError, match="needs repo and head_sha"):
        hooks.pr_review_due("o/r", 1, "")

    merged = hooks.pr_review_due("o/r", 1, "abc123def456", state="merged")
    assert merged == {"due": False, "reason": "PR state is MERGED", "key": None}
    draft = hooks.pr_review_due("o/r", 1, "abc123def456", draft=True)
    assert draft == {"due": False, "reason": "PR is a draft", "key": None}
    seen = hooks.pr_review_due("o/r", 1, "abc123def456",
                               seen={"o/r#1@abc123def456": "x"})
    assert seen["due"] is False and seen["reason"] == "already consulted for this head"
    assert seen["key"] == "o/r#1@abc123def456"


def test_diff_digest_empty_and_summary_over_200_files():
    assert hooks.diff_digest("") == "(no diff supplied)"

    chunks = []
    for i in range(205):
        chunks.append(f"diff --git a/f{i}.py b/f{i}.py\n"
                      f"--- a/f{i}.py\n+++ b/f{i}.py\n@@\n+add\n-del\n")
    diff = "\n".join(chunks)
    summary = hooks.diff_digest(diff, budget=10)
    lines = summary.splitlines()
    assert "205 files, +205/-205" in lines[0]
    assert "per-file summary only" in lines[0]
    assert lines[1] == "  f0.py (+1/-1)"
    assert lines[200].startswith("  f199.py (+1/-1)")
    assert lines[201] == "  ... and 5 more files"
    assert len(lines) == 202


def test_nightly_due_before_slot_uses_yesterdays_slot():
    # 02:00Z is before the 03:00Z slot, so the latest available slot was yesterday.
    now = _utc(2026, 12, 30, 2, 0)
    due = hooks.nightly_due(now, hour_utc=3)
    assert due["due"] is True
    assert due["slot"] == "2026-12-29T03:00:00Z"
    assert "2026-12-29T03:00:00Z" in due["reason"]
    # Hour wraps modulo 24: 27 means 03:00Z.
    assert hooks.nightly_due(now, hour_utc=27)["slot"] == "2026-12-29T03:00:00Z"
    # The same slot is already-run once it has run.
    assert hooks.nightly_due(now, last_run="2026-12-29T03:00:00Z")["due"] is False


# --------------------------------------------------------------- HookState

def test_hook_state_defaults_and_corrupt_file_errors(tmp_path):
    missing = hooks.HookState(tmp_path / "missing-home")
    assert missing.load() == {"pr_seen": {}, "done_seen": {}, "reset_seen": {},
                              "refused": {}, "nightly_last": None, "nightly_seen": {}}

    bad_json_home = tmp_path / "bad-json"
    bad_json_home.mkdir()
    (bad_json_home / "hooks-state.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(UsageError, match="cannot parse"):
        hooks.HookState(bad_json_home).load()

    list_home = tmp_path / "list-home"
    list_home.mkdir()
    (list_home / "hooks-state.json").write_text("[]", encoding="utf-8")
    with pytest.raises(UsageError, match="expected a JSON object"):
        hooks.HookState(list_home).load()

    dir_home = tmp_path / "dir-home"
    dir_home.mkdir()
    (dir_home / "hooks-state.json").mkdir()
    with pytest.raises(UsageError, match="cannot parse"):
        hooks.HookState(dir_home).load()


def test_hook_state_mark_helpers_persist_all_buckets(tmp_path):
    state = hooks.HookState(tmp_path / "state")
    state.mark_pr_seen("o/r#1@abc", "2026-12-30T00:00:00Z")
    state.mark_claim_seen("claim1", "2026-12-30T00:01:00Z")
    state.mark_reset_seen("ep-1", "2026-12-30T00:02:00Z")
    state.mark_refused("pr-1", "2026-12-30T00:03:00Z", "x" * 250, body_sha="sha1")
    state.mark_refused("plain", "2026-12-30T00:04:00Z", "no body hash")
    state.mark_nightly("2026-12-30T03:00:00Z", "qhash")

    data = state.load()
    assert data["pr_seen"] == {"o/r#1@abc": "2026-12-30T00:00:00Z"}
    assert data["done_seen"] == {"claim1": "2026-12-30T00:01:00Z"}
    assert data["reset_seen"] == {"ep-1": "2026-12-30T00:02:00Z"}
    refused = data["refused"]["pr-1"]
    assert refused["body_sha"] == "sha1" and len(refused["reason"]) == 200
    assert "body_sha" not in data["refused"]["plain"]
    assert data["nightly_last"] == "2026-12-30T03:00:00Z"
    assert data["nightly_seen"] == {"qhash": "2026-12-30T03:00:00Z"}


def test_hook_state_update_cleans_temp_file_when_replace_fails(tmp_path, monkeypatch):
    home = tmp_path / "state"
    state = hooks.HookState(home)
    state.mark_pr_seen("existing", "2026-12-30T00:00:00Z")

    def failing_replace(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(hooks.os, "replace", failing_replace)
    with pytest.raises(OSError, match="replace failed"):
        state.mark_pr_seen("new", "2026-12-30T00:01:00Z")
    assert sorted(p.name for p in home.iterdir()) == ["hooks-state.json"]
    assert state.load()["pr_seen"] == {"existing": "2026-12-30T00:00:00Z"}


def test_hook_state_update_reraises_even_if_temp_unlink_fails(tmp_path, monkeypatch):
    home = tmp_path / "state"
    state = hooks.HookState(home)
    state.mark_pr_seen("existing", "2026-12-30T00:00:00Z")

    def failing_replace(src, dst):
        raise OSError("replace failed again")

    def failing_unlink(path):
        raise OSError("unlink blocked")

    monkeypatch.setattr(hooks.os, "replace", failing_replace)
    monkeypatch.setattr(hooks.os, "unlink", failing_unlink)
    with pytest.raises(OSError, match="replace failed again"):
        state.mark_pr_seen("new", "2026-12-30T00:01:00Z")
    assert state.load()["pr_seen"] == {"existing": "2026-12-30T00:00:00Z"}


# --------------------------------------------------------------- default runner / gh

def test_default_runner_delegates_to_seats_run_consult(monkeypatch):
    seen = {}

    def fake_run_consult(**kwargs):
        seen.update(kwargs)
        return {"id": "run-1", "results": []}

    monkeypatch.setattr(seats, "run_consult", fake_run_consult)
    result = hooks._default_runner(question="Q", item="I", context_files=["a"],
                                   seats="auto")
    assert result == {"id": "run-1", "results": []}
    assert seen == {"question": "Q", "item": "I", "context_files": ["a"],
                    "seats": "auto"}


class _Proc:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_collect_pr_reads_metadata_and_diff_via_gh(monkeypatch):
    calls = []
    meta = json.dumps({"title": "Fix thing", "body": "Body text",
                       "headRefOid": "abc123def456", "state": "OPEN",
                       "isDraft": False, "url": "https://example.invalid/pr/5"})

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), kwargs))
        if cmd[1:3] == ["pr", "view"]:
            return _Proc(0, meta, "")
        return _Proc(0, "diff --git a/x.py b/x.py\n+1\n", "")

    monkeypatch.setattr(hooks.subprocess, "run", fake_run)
    info = hooks.collect_pr("o/r", 5)
    assert info == {
        "repo": "o/r", "pr_number": 5, "title": "Fix thing", "body": "Body text",
        "head_sha": "abc123def456", "state": "OPEN", "draft": False,
        "url": "https://example.invalid/pr/5",
        "diff": "diff --git a/x.py b/x.py\n+1\n",
    }
    assert calls[0][0] == ["gh", "pr", "view", "5", "--repo", "o/r", "--json",
                           "title,body,headRefOid,state,isDraft,url"]
    assert calls[0][1]["capture_output"] is True and calls[0][1]["timeout"] == 60
    assert calls[1][0] == ["gh", "pr", "diff", "5", "--repo", "o/r"]
    assert calls[1][1]["timeout"] == 120


def test_collect_pr_reports_gh_failures_as_usage_errors(monkeypatch):
    def set_run(fn):
        monkeypatch.setattr(hooks.subprocess, "run", fn)

    set_run(lambda cmd, **kw: _Proc(2, "", "  no such pull request  ")
            if cmd[1:3] == ["pr", "view"] else _Proc(0, "", ""))
    with pytest.raises(UsageError, match="gh pr view failed: no such pull request"):
        hooks.collect_pr("o/r", 5)

    set_run(lambda cmd, **kw: _Proc(0, json.dumps({"title": "T"}), "")
            if cmd[1:3] == ["pr", "view"] else _Proc(1, "", "  diff failed badly  "))
    with pytest.raises(UsageError, match="gh pr diff failed: diff failed badly"):
        hooks.collect_pr("o/r", 5)

    set_run(lambda cmd, **kw: _Proc(0, "not-json", "")
            if cmd[1:3] == ["pr", "view"] else _Proc(0, "", ""))
    with pytest.raises(UsageError, match="gh pr view returned invalid JSON"):
        hooks.collect_pr("o/r", 5)

    def missing_gh(cmd, **kw):
        raise OSError("gh is not installed")

    set_run(missing_gh)
    with pytest.raises(UsageError, match="cannot run gh: gh is not installed"):
        hooks.collect_pr("o/r", 5)


# --------------------------------------------------------------- nightly queue reader

def test_read_queue_missing_file_version_empty(tmp_path):
    assert hooks._read_queue(tmp_path / "missing.jsonl") == []


def test_read_queue_skips_blank_and_comment_lines(tmp_path):
    queue = tmp_path / "queue.jsonl"
    queue.write_text("# comment line\n\n  \n" + json.dumps({"question": "q1"}) + "\n",
                     encoding="utf-8")
    assert hooks._read_queue(queue) == [{"question": "q1"}]


def test_read_queue_rejects_invalid_json_and_missing_question(tmp_path):
    bad_json = tmp_path / "bad-json.jsonl"
    bad_json.write_text('{"question": "q1"}\n\nnot json\n', encoding="utf-8")
    with pytest.raises(UsageError, match="invalid JSON") as exc:
        hooks._read_queue(bad_json)
    assert ":3:" in str(exc.value)

    non_dict = tmp_path / "non-dict.jsonl"
    non_dict.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(UsageError, match="needs a question"):
        hooks._read_queue(non_dict)

    no_question = tmp_path / "no-question.jsonl"
    no_question.write_text(json.dumps({"item": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(UsageError, match="needs a question"):
        hooks._read_queue(no_question)


# --------------------------------------------------------------- dispatch_hook

def test_dispatch_hook_rejects_unknown_kind(tmp_path):
    with pytest.raises(UsageError, match="unknown hook 'nope'"):
        hooks.dispatch_hook("nope", home=tmp_path / "state")


def test_dispatch_hook_stuck_not_due_and_dry_run_do_not_call_runner(tmp_path):
    home = tmp_path / "state"
    calls = []

    def runner(**kwargs):
        calls.append(kwargs)
        return {"id": "never"}

    no_time = hooks.dispatch_hook("stuck", params={"attempts": 0}, home=home,
                                  now=NOW_STUCK, runner=runner)
    assert no_time["due"] is False and no_time["ran"] is False
    assert "no first-failure time" in no_time["reason"]

    not_yet = hooks.dispatch_hook("stuck", params={"attempts": 1,
                                                   "first_failure": NOW_STUCK - 60},
                                  home=home, now=NOW_STUCK, runner=runner)
    assert not_yet["due"] is False and not_yet["ran"] is False
    assert "not stuck yet" in not_yet["reason"]

    dry = hooks.dispatch_hook("stuck", params={"attempts": 2}, home=home,
                              now=NOW_STUCK, dry_run=True, runner=runner)
    assert dry["due"] is True and dry["ran"] is False
    assert calls == []


def test_dispatch_hook_stuck_permanent_refusal_is_terminal(tmp_path):
    home = tmp_path / "state"
    params = {"stuck_key": "ep-123", "attempts": 2, "item": "build"}
    calls = []

    def refusing(**kwargs):
        calls.append(kwargs)
        raise PolicyRefusal("refused by the privacy guard, nothing was sent: secret-like")

    out = hooks.dispatch_hook("stuck", params=params, home=home, now=NOW_STUCK,
                              runner=refusing)
    assert out["due"] is True and out["ran"] is False
    assert "privacy guard" in out["refused"]
    data = hooks.HookState(home).load()
    assert "ep-123" in data["refused"] and data["reset_seen"] == {}

    again = hooks.dispatch_hook("stuck", params=params, home=home, now=NOW_STUCK + 30,
                                runner=lambda **kw: {"id": "never"})
    assert again["due"] is False and again["ran"] is False
    assert "already consulted for stuck episode ep-123" in again["reason"]
    assert len(calls) == 1


def test_dispatch_hook_stuck_rate_limit_refusal_stays_retryable(tmp_path):
    home = tmp_path / "state"

    def limited(**kwargs):
        raise PolicyRefusal("refused by per-chatbot rate limits, nothing was sent")

    with pytest.raises(PolicyRefusal):
        hooks.dispatch_hook("stuck", params={"stuck_key": "ep-1", "attempts": 2},
                            home=home, now=NOW_STUCK, runner=limited)
    assert hooks.HookState(home).load()["refused"] == {}
    ok = hooks.dispatch_hook("stuck", params={"stuck_key": "ep-1", "attempts": 2},
                             home=home, now=NOW_STUCK,
                             runner=lambda **kw: {"id": "c1"})
    assert ok["ran"] is True and ok["run"] == {"id": "c1"}


def test_dispatch_hook_stuck_refusal_without_episode_key_is_not_recorded(tmp_path):
    home = tmp_path / "state"

    def refusing(**kwargs):
        raise PolicyRefusal("refused by the privacy guard, nothing was sent: private path")

    out = hooks.dispatch_hook("stuck", params={"attempts": 2}, home=home,
                              now=NOW_STUCK, runner=refusing)
    assert out["ran"] is False and "refused" in out
    assert hooks.HookState(home).load()["refused"] == {}


def test_dispatch_hook_before_done_permanent_refusal_blocks_retry(tmp_path):
    home = tmp_path / "state"
    claim = "tests pass: 3 passed"

    def refusing(**kwargs):
        raise PolicyRefusal("refused by the privacy guard, nothing was sent: secret-like")

    out = hooks.dispatch_hook("before-done", params={"claim": claim}, home=home,
                              now=NOW_STUCK, runner=refusing)
    assert out["due"] is True and out["ran"] is False
    assert "privacy guard" in out["refused"]
    key = hooks.claim_key(claim)
    data = hooks.HookState(home).load()
    assert key in data["refused"] and key not in data["done_seen"]

    again = hooks.dispatch_hook("before-done", params={"claim": claim}, home=home,
                                now=NOW_STUCK, runner=lambda **kw: {"id": "no"})
    assert again["due"] is False and again["ran"] is False
    assert "already consulted for this claim" in again["reason"]


def test_dispatch_hook_before_done_rate_limit_refusal_stays_retryable(tmp_path):
    home = tmp_path / "state"

    def limited(**kwargs):
        raise PolicyRefusal("refused by per-chatbot rate limits, nothing was sent")

    with pytest.raises(PolicyRefusal):
        hooks.dispatch_hook("before-done", params={"claim": "another claim"},
                            home=home, now=NOW_STUCK, runner=limited)
    assert hooks.HookState(home).load()["refused"] == {}
    ok = hooks.dispatch_hook("before-done", params={"claim": "another claim"},
                             home=home, now=NOW_STUCK,
                             runner=lambda **kw: {"id": "c2"})
    assert ok["ran"] is True and ok["run"] == {"id": "c2"}


def test_dispatch_hook_pr_review_passes_max_chars_only_when_given(tmp_path):
    home = tmp_path / "state"
    base = {"repo": "o/r", "pr_number": 21, "head_sha": "abc123def456",
            "body": "b", "diff": "diff --git a/x.py b/x.py\n+1\n"}
    seen = {}

    def runner(**kwargs):
        seen.clear()
        seen.update(kwargs)
        return {"id": "c1"}

    out = hooks.dispatch_hook("pr-review", params={**base, "max_chars": "5000"},
                              home=home, runner=runner)
    assert out["ran"] is True and seen["max_chars"] == 5000
    assert seen["item"] == "o/r#21"

    out2 = hooks.dispatch_hook("pr-review",
                               params={**base, "pr_number": 22, "head_sha": "def789abc123"},
                               home=home, runner=runner)
    assert out2["ran"] is True and "max_chars" not in seen


def test_dispatch_hook_nightly_empty_or_fully_answered_queue(tmp_path):
    now = _utc(2026, 12, 30, 4, 0)

    empty_home = tmp_path / "empty-home"
    out = hooks.dispatch_hook("nightly", params={}, home=empty_home, now=now,
                              runner=lambda **kw: {"id": "never"})
    assert out["hook"] == "nightly" and out["due"] is True and out["ran"] is False
    assert "nightly queue is empty or fully answered" in out["reason"]

    home = tmp_path / "state"
    home.mkdir()
    question = "What did we leave unresolved?"
    custom_queue = home / "custom-queue.jsonl"
    custom_queue.write_text(json.dumps({"question": question}) + "\n", encoding="utf-8")
    state = hooks.HookState(home)
    state.mark_nightly("2026-12-29T03:00:00Z", hooks._sha(question))
    answered = hooks.dispatch_hook("nightly", params={"queue": str(custom_queue)},
                                   home=home, now=now, runner=lambda **kw: {"id": "no"})
    assert answered["due"] is True and answered["ran"] is False
    assert "fully answered" in answered["reason"]


def test_dispatch_hook_nightly_permanent_refusal_skips_to_next_question(tmp_path):
    home = tmp_path / "state"
    home.mkdir()
    now = _utc(2026, 12, 30, 4, 0)
    first_q, second_q = "First unanswered question", "Second unanswered question"
    (home / "nightly-queue.jsonl").write_text(
        "\n".join(json.dumps({"question": q}) for q in (first_q, second_q)) + "\n",
        encoding="utf-8")

    def refusing(**kwargs):
        raise PolicyRefusal("refused by the privacy guard, nothing was sent: secret-like")

    out = hooks.dispatch_hook("nightly", params={}, home=home, now=now, runner=refusing)
    assert out["due"] is True and out["ran"] is False
    assert "privacy guard" in out["refused"]
    data = hooks.HookState(home).load()
    assert data["nightly_seen"] == {} and data["nightly_last"] is None
    assert "nightly:" + hooks._sha(first_q) in data["refused"]
    assert "nightly:" + hooks._sha(second_q) not in data["refused"]

    calls = []

    def runner(**kwargs):
        calls.append(kwargs["question"])
        return {"id": "c2"}

    out2 = hooks.dispatch_hook("nightly", params={}, home=home, now=now + 60,
                               runner=runner)
    assert out2["ran"] is True and calls == [second_q]
    assert out2["question"] == second_q
    data2 = hooks.HookState(home).load()
    assert data2["nightly_seen"] == {hooks._sha(second_q): out2["slot"]}
    assert data2["nightly_last"] == out2["slot"]


def test_dispatch_hook_nightly_rate_limit_refusal_is_retryable(tmp_path):
    home = tmp_path / "state"
    home.mkdir()
    now = _utc(2026, 12, 30, 4, 0)
    (home / "nightly-queue.jsonl").write_text(
        json.dumps({"question": "Retry me later"}) + "\n", encoding="utf-8")

    def limited(**kwargs):
        raise PolicyRefusal("refused by per-chatbot rate limits, nothing was sent")

    with pytest.raises(PolicyRefusal):
        hooks.dispatch_hook("nightly", params={}, home=home, now=now, runner=limited)
    assert hooks.HookState(home).load()["refused"] == {}
    ok = hooks.dispatch_hook("nightly", params={}, home=home, now=now + 60,
                             runner=lambda **kw: {"id": "c3"})
    assert ok["ran"] is True and ok["question"] == "Retry me later"
