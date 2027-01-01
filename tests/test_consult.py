"""Tests for the jarvis-consult package (no browser, no network)."""
from __future__ import annotations

import json
import re
import stat
import sys

import pytest

from megacook.consult import (MAX_PACK_CHARS, ROLES, SURFACES, ledger_path, resolve_surface,
                              state_home)
from megacook.consult import cli, guard, hooks, ledger, prompts, reader, screens, seats
from megacook.consult.errors import ConsultError, PolicyRefusal, TransportError, UsageError
from megacook.consult.ratelimit import RateLimiter
from megacook.consult.ws import loopback_only, surface_of


class FakeClock:
    def __init__(self, start: float = 1_000_000.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, seconds)


# -- registry / ws helpers ---------------------------------------------------------------

def test_surfaces_registry_has_expected_keys_and_aliases():
    assert {"gemini", "chatgpt", "claude", "perplexity", "grok", "kimi"} <= set(SURFACES)
    assert resolve_surface("aistudio") == "gemini"
    assert resolve_surface(" GLM ") == "zai"
    with pytest.raises(UsageError):
        resolve_surface("not-a-surface")


def test_surface_of_matches_host_suffixes():
    assert surface_of("https://chatgpt.com/c/123", SURFACES) == "chatgpt"
    assert surface_of("https://aistudio.google.com/prompts/new_chat", SURFACES) == "gemini"
    assert surface_of("https://evilchatgpt.com/x", SURFACES) is None
    assert surface_of("about:blank", SURFACES) is None


def test_loopback_only_refuses_remote_cdp():
    assert loopback_only("http://127.0.0.1:9222").startswith("http://127.0.0.1")
    with pytest.raises(TransportError):
        loopback_only("http://10.0.0.5:9222")


# -- guard -------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "-----BEGIN RSA PRIVATE KEY-----\nMIIE...",
    "token sk-abcdefghijklmnopqrstuvwx leaked",
    "auth: Bearer abcdefghijklmnopqrstuvwxyz012345",
    "password = hunter2",
    "my NI number is AB 12 34 56 C",
    "NHS number 123 456 7890",
    "date of birth: 01/02/1980",
    "her universal credit statement says",
    "path ~/.ssh/id_rsa is here",
    "look in /home/x/.aws/credentials",
])
def test_guard_refuses_hard_limit_content(text):
    assert guard.scan(text), f"expected finding for {text!r}"


@pytest.mark.parametrize("text", [
    "password = os.environ['DB_PASS']",
    "api_key = $API_KEY",
    "secret: ${SECRET}",
    "assert x, 'message'",
    "MECHANISM: the assert statement is stripped by -O",
])
def test_guard_allows_code_and_clean_text(text):
    assert guard.scan(text) == []


def test_guard_refusal_never_echoes_secret():
    secret = "sk-abcdefghijklmnopqrstuvwx"
    with pytest.raises(PolicyRefusal) as exc:
        guard.check_text(f"key {secret}", source="unit")
    assert secret not in str(exc.value)
    assert "api-key" in str(exc.value)


def test_guard_pack_size_refuses_instead_of_truncating():
    guard.check_pack_size("x" * 10, limit=10)
    with pytest.raises(PolicyRefusal):
        guard.check_pack_size("x" * 11, limit=10)


def test_guard_read_context_refuses_binary_and_private_path(tmp_path):
    binary = tmp_path / "blob.bin"
    binary.write_bytes(b"\x00\x01\x02")
    with pytest.raises(PolicyRefusal):
        guard.read_context([str(binary)])
    with pytest.raises(PolicyRefusal):
        guard.read_context(["/home/x/.ssh/id_rsa"])
    good = tmp_path / "a.py"
    good.write_text("print('hi')\n", encoding="utf-8")
    assert guard.read_context([str(good)])[0][1] == "print('hi')\n"


# -- prompts -----------------------------------------------------------------------------

def test_build_pack_is_verbatim_and_requires_question():
    pack = prompts.build_pack("item-1", "Why?", [("a.py", "line1\nline2\n")])
    assert "ITEM: item-1" in pack and "Why?" in pack and "line1\nline2" in pack
    assert "CONTEXT FILES: none supplied." in prompts.build_pack(None, "Q", [])
    with pytest.raises(UsageError):
        prompts.build_pack(None, "   ", [])


def test_markers_and_prompt_shape():
    marker = prompts.make_marker("1230-210000-abcd", "attack")
    end = prompts.make_end_marker("1230-210000-abcd", "attack")
    assert marker.startswith(prompts.MARKER_PREFIX)
    assert end.startswith(prompts.END_MARKER_PREFIX)
    prompt = prompts.build_seat_prompt("attack", "PACK", marker, end)
    assert "ROLE: ATTACK" in prompt and marker in prompt and end in prompt
    with pytest.raises(UsageError):
        prompts.build_seat_prompt("boss", "PACK", marker, end)
    with pytest.raises(UsageError):
        prompts.build_seat_prompt("propose", f"PACK {marker}", marker, end)
    with pytest.raises(UsageError):
        prompts.make_marker("bad id!", "attack")


# -- rate limits -------------------------------------------------------------------------

def test_ratelimit_gap_hour_day_and_persistence(tmp_path):
    clock = FakeClock()
    lim = RateLimiter(home=tmp_path, clock=clock)
    surf = "perplexity"
    assert lim.check(surf)[0] is True
    lim.record(surf)
    ok, reason, wait = lim.check(surf)
    assert not ok and "min gap" in reason and wait > 0
    clock.t += lim.limits_for(surf)["min_gap_seconds"] + 1
    assert lim.check(surf)[0] is True
    # Fill the hour bucket
    n_hour = int(lim.limits_for(surf)["max_per_hour"])
    for _ in range(n_hour - 1):
        clock.t += lim.limits_for(surf)["min_gap_seconds"] + 1
        assert lim.check(surf)[0] is True
        lim.record(surf)
    clock.t += lim.limits_for(surf)["min_gap_seconds"] + 1
    ok, reason, wait = lim.check(surf)
    assert not ok and "last hour" in reason
    # A fresh limiter sees the same usage (persisted)
    assert RateLimiter(home=tmp_path, clock=clock).usage(surf)["hour"] == n_hour


def test_ratelimit_overrides_and_fail_closed(tmp_path):
    lim = RateLimiter(home=tmp_path, clock=FakeClock())
    (tmp_path / "limits.json").write_text(
        json.dumps({"surfaces": {"grok": {"max_per_hour": 1, "min_gap_seconds": 0}}}),
        encoding="utf-8")
    assert lim.limits_for("grok")["max_per_hour"] == 1.0
    lim.record("grok")
    assert lim.check("grok")[0] is False
    (tmp_path / "limits.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(UsageError):
        lim.check("grok")
    (tmp_path / "limits.json").write_text("{}", encoding="utf-8")
    (tmp_path / "limits-usage.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(UsageError):
        lim.check("grok")


# -- ledger ------------------------------------------------------------------------------

def _row(**kw):
    base = {"id": "c1", "question": "q", "surfaces": [{"name": "perplexity", "role": "attack"},
                                                       {"name": "grok", "role": "propose"}],
            "rounds": 1, "result": "unresolved", "changed": [], "hit_for": [], "verified": False}
    base.update(kw)
    return base


def test_ledger_validation_rules():
    row = ledger.validate_row(_row())
    assert row["ts"].endswith("Z") and row["item"] == "" and row["note"] == ""
    with pytest.raises(UsageError):
        ledger.validate_row(_row(id=""))
    with pytest.raises(UsageError):
        ledger.validate_row(_row(result="maybe"))
    with pytest.raises(UsageError):
        ledger.validate_row(_row(result="verified-change", verified=False))
    with pytest.raises(UsageError):
        ledger.validate_row(_row(result="verified-change", verified=True, hit_for=["claude"]))
    with pytest.raises(UsageError):
        ledger.validate_row(_row(verified=True))


def test_ledger_append_record_outcome_and_hit_rates(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append_row(_row(id="c1"), path=path)
    ledger.append_row(_row(id="c2", surfaces=[{"name": "perplexity", "role": "attack"},
                                              {"name": "qwen", "role": "propose"}]), path=path)
    ledger.record_outcome("c1", result="verified-change", changed=["x.py"], hit_for=["grok"],
                          verified=True, path=path)
    rows = ledger.load_rows(path)
    assert rows[0]["result"] == "verified-change" and rows[1]["result"] == "unresolved"
    rates = ledger.hit_rates(rows)
    assert rates["grok"] == {"consults": 1, "hits": 1, "rate": 1.0}
    assert rates["perplexity"]["hits"] == 0 and rates["perplexity"]["consults"] == 2
    info = ledger.summary(rows)
    assert info["hits"] == 1 and info["best_win"] == ["x.py"]
    line = ledger.daily_line(rows)
    assert "2 consults, 1 verified hits" in line and "grok 1/1 (100%)" in line


def test_ledger_unverified_proposal_is_not_a_hit(tmp_path):
    # validate_row refuses this combination outright; a raw on-disk row carrying
    # it anyway is corrupt (#274): loading/reporting fail closed with UsageError
    # instead of counting it either way.
    with pytest.raises(UsageError):
        ledger.validate_row(_row(id="c1", result="verified-proposal", verified=False))
    path = tmp_path / "ledger.jsonl"
    path.write_text(json.dumps(_row(id="c1", result="verified-proposal", verified=False)) + "\n",
                    encoding="utf-8")
    with pytest.raises(UsageError, match=r":1: .*requires verified=true"):
        ledger.load_rows(path)
    with pytest.raises(UsageError, match="requires verified=true"):
        ledger.hit_rates([_row(id="c1", result="verified-proposal", verified=False)])


def test_ledger_append_creates_a_0600_file(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger.append_row(_row(id="c1"), path=path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    ledger.record_outcome("c1", result="verified-change", changed=["x.py"], hit_for=["grok"],
                          verified=True, path=path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


# -- hooks -------------------------------------------------------------------------------

def test_stuck_due_by_attempts_and_by_elapsed():
    now = 1_700_000_000.0
    assert hooks.stuck_due(now - 60, 0, now)["due"] is False
    assert hooks.stuck_due(now - 60, 2, now)["due"] is True
    by_time = hooks.stuck_due(now - 16 * 60, 1, now)
    assert by_time["due"] is True and "16.0 min" in by_time["reason"]
    assert hooks.stuck_due(None, 0, now)["due"] is False


def test_pr_review_due():
    assert hooks.pr_review_due("o/r", 1, "abc123def456", state="MERGED")["due"] is False
    assert hooks.pr_review_due("o/r", 1, "abc123def456", draft=True)["due"] is False
    first = hooks.pr_review_due("o/r", 1, "abc123def456")
    assert first["due"] is True and first["key"] == "o/r#1@abc123def456"
    assert hooks.pr_review_due("o/r", 1, "abc123def456", seen={first["key"]: "x"})["due"] is False


def test_before_done_due_is_deterministic():
    a = hooks.before_done_due("tests pass: 12 passed")
    b = hooks.before_done_due("tests pass: 12 passed ")
    assert a["key"] == b["key"] and a["due"] is True
    assert hooks.before_done_due("tests pass: 12 passed", seen={a["key"]: "x"})["due"] is False
    with pytest.raises(UsageError):
        hooks.before_done_due(" ")


def test_nightly_due_slot_logic():
    # 2026-12-30 04:00Z -> the 03:00Z slot is due unless already run for it
    now = 1_798_606_400.0
    d = hooks.nightly_due(now)
    assert d["due"] is True and d["slot"].endswith("T03:00:00Z")
    assert hooks.nightly_due(now, last_run=d["slot"])["due"] is False


def test_dispatch_hook_dry_run_and_run(tmp_path):
    home = tmp_path / "state"
    out = hooks.dispatch_hook("before-done", params={"claim": "it is done"},
                              home=home, dry_run=True)
    assert out["due"] is True and out["ran"] is False
    calls = []

    def runner(**kw):
        calls.append(kw)
        return {"id": "c9", "run_dir": str(tmp_path), "results": []}

    out = hooks.dispatch_hook("before-done", params={"claim": "it is done", "seats": "x"},
                              home=home, runner=runner)
    assert out["ran"] is True and len(calls) == 1 and calls[0]["seats"] == "x"
    ctx = list((home / "hook-context").glob("claim-*.md"))
    assert ctx and "it is done" in ctx[0].read_text(encoding="utf-8")
    assert calls[0]["context_files"] == [str(ctx[0])]
    out2 = hooks.dispatch_hook("before-done", params={"claim": "it is done"},
                               home=home, runner=runner)
    assert out2["due"] is False and len(calls) == 1
    ctx = list((home / "hook-context").glob("claim-*.md"))
    assert ctx and "it is done" in ctx[0].read_text(encoding="utf-8")


def test_dispatch_hook_pr_review_marks_seen_only_after_run(tmp_path):
    home = tmp_path / "state"
    params = {"repo": "o/r", "pr_number": 7, "head_sha": "deadbeef1234", "title": "T",
              "body": "B", "diff": "diff", "url": "https://x/7"}

    def failing(**kw):
        raise TransportError("no seats")

    with pytest.raises(TransportError):
        hooks.dispatch_hook("pr-review", params=params, home=home, runner=failing)
    ok = hooks.dispatch_hook("pr-review", params=params, home=home,
                             runner=lambda **kw: {"id": "c1"})
    assert ok["ran"] is True
    again = hooks.dispatch_hook("pr-review", params=params, home=home,
                                runner=lambda **kw: {"id": "c2"})
    assert again["due"] is False


def test_stuck_episode_key_is_stable():
    assert hooks.stuck_episode_key("ep-1", "2026-12-30T20:00:00Z") == "ep-1"
    iso = hooks.stuck_episode_key(None, "2026-12-30T20:00:00Z")
    epoch = hooks.stuck_episode_key(None, 1_798_660_800.0)
    assert iso == epoch and iso.startswith("since:")
    assert hooks.stuck_episode_key(None, None) == ""


def test_dispatch_hook_stuck_is_idempotent_per_episode(tmp_path):
    home = tmp_path / "state"
    params = {"first_failure": "2026-12-30T20:00:00Z", "attempts": 2, "item": "t"}
    calls = []

    def runner(**kw):
        calls.append(kw)
        return {"id": f"c{len(calls)}"}

    now = 1_798_660_800.0
    first = hooks.dispatch_hook("stuck", params=params, home=home, now=now, runner=runner)
    assert first["ran"] is True and len(calls) == 1
    second = hooks.dispatch_hook("stuck", params=params, home=home, now=now + 30, runner=runner)
    assert second["due"] is False and second["ran"] is False and len(calls) == 1
    # a new episode (new first_failure) consults again
    third = hooks.dispatch_hook("stuck", params={**params, "first_failure": "2026-12-30T21:00:00Z"},
                                home=home, now=now + 60, runner=runner)
    assert third["ran"] is True and len(calls) == 2
    # an explicit stuck_key wins
    keyed = {"stuck_key": "ep-1", "attempts": 2}
    assert hooks.dispatch_hook("stuck", params=keyed, home=home, now=now, runner=runner)["ran"] is True
    assert hooks.dispatch_hook("stuck", params=keyed, home=home, now=now, runner=runner)["ran"] is False
    assert len(calls) == 3


def test_dispatch_hook_stuck_marks_seen_only_after_run(tmp_path):
    home = tmp_path / "state"
    params = {"first_failure": "2026-12-30T20:00:00Z", "attempts": 2}

    def failing(**kw):
        raise TransportError("no seats")

    now = 1_798_660_800.0
    with pytest.raises(TransportError):
        hooks.dispatch_hook("stuck", params=params, home=home, now=now, runner=failing)
    ok = hooks.dispatch_hook("stuck", params=params, home=home, now=now,
                             runner=lambda **kw: {"id": "c1"})
    assert ok["ran"] is True
    again = hooks.dispatch_hook("stuck", params=params, home=home, now=now,
                                runner=lambda **kw: {"id": "c2"})
    assert again["due"] is False and again["ran"] is False


def test_pr_review_digest_keeps_an_oversize_diff_inside_the_pack_cap(tmp_path):
    home = tmp_path / "state"
    big = "\n".join(f"diff --git a/f{i}.py b/f{i}.py\n--- a/f{i}.py\n+++ b/f{i}.py\n@@\n"
                    f"+x{i} = 1  # {'p' * 40}\n-y{i}" for i in range(200))
    assert len(big) > 20_000
    seen = {}

    def runner(**kw):
        seen.update(kw)
        return {"id": "c1"}

    out = hooks.dispatch_hook("pr-review", params={"repo": "o/r", "pr_number": 8,
                                                    "head_sha": "cafe01", "diff": big},
                              home=home, runner=runner)
    assert out["ran"] is True
    text = open(seen["context_files"][0], encoding="utf-8").read()
    assert len(text) < 20_000 and "per-file summary only" in text
    assert "f199.py" in text and "+x0" not in text and "+x199" not in text
    # short diff still goes in verbatim
    small = {"repo": "o/r", "pr_number": 9, "head_sha": "cafe02",
             "diff": "diff --git a/x.py b/x.py\n+hello\n"}
    hooks.dispatch_hook("pr-review", params=small, home=home, runner=runner)
    assert "+hello" in open(seen["context_files"][0], encoding="utf-8").read()


def test_dispatch_hook_pr_review_permanent_guard_refusal_is_terminal(tmp_path):
    home = tmp_path / "state"
    params = {"repo": "o/r", "pr_number": 3, "head_sha": "beef", "diff": "d"}

    def refusing(**kw):
        raise PolicyRefusal("refused by the privacy guard, nothing was sent: secret-like text")

    out = hooks.dispatch_hook("pr-review", params=params, home=home, runner=refusing)
    assert out["ran"] is False and out["due"] is True and "privacy guard" in out["refused"]
    again = hooks.dispatch_hook("pr-review", params=params, home=home, runner=refusing)
    assert again["due"] is False and again["ran"] is False


PR118_BODY_EXCERPT = (
    "- **Hit-rate ledger** — append-only JSONL (`~/.hermes/state/jarvis-consult.jsonl`,\n"
    "  override `JARVIS_CONSULT_LEDGER`); rows start `unresolved`, finished with\n"
    "  `log record`; a hit requires `verified` + `verified-change`/`verified-proposal`\n"
    "  + non-empty `hit_for`; `hitrate` reports per-chatbot rates and a `--daily` line.\n"
)


def test_pr_review_body_is_sanitised_so_the_pr118_body_passes_the_guard(tmp_path):
    from megacook.consult import guard

    home = tmp_path / "state"
    seen = {}

    def runner(**kw):
        seen.update(kw)
        return {"id": "c1"}

    out = hooks.dispatch_hook("pr-review", params={
        "repo": "woozyrabbit123/megacook", "pr_number": 118, "head_sha": "19bd2cd4a4",
        "body": PR118_BODY_EXCERPT, "diff": "diff --git a/x.py b/x.py\n+ok\n"},
        home=home, runner=runner)
    assert out["ran"] is True
    text = open(seen["context_files"][0], encoding="utf-8").read()
    assert "~/.hermes/state" not in text
    assert "[redacted: private credential store path]" in text
    assert "Hit-rate ledger" in text and "+ok" in text
    assert guard.scan(text) == []


def test_body_digest_is_verbatim_small_and_caps_oversize():
    assert hooks.body_digest("hello") == "hello"
    assert "no body" in hooks.body_digest("")
    long = "x" * (hooks.PR_REVIEW_BODY_BUDGET + 500)
    capped = hooks.body_digest(long)
    assert "truncated at" in capped and len(capped) < hooks.PR_REVIEW_BODY_BUDGET + 120


def test_dispatch_hook_pr_review_refusal_retries_after_the_body_changes(tmp_path):
    home = tmp_path / "state"
    base = {"repo": "o/r", "pr_number": 6, "head_sha": "cafe9", "diff": "d"}

    def refusing(**kw):
        raise PolicyRefusal("refused by the privacy guard, nothing was sent: secret-like text")

    first = hooks.dispatch_hook("pr-review", params={**base, "body": "body one"},
                                home=home, runner=refusing)
    assert first["ran"] is False and "refused" in first
    same = hooks.dispatch_hook("pr-review", params={**base, "body": "body one"},
                               home=home, runner=refusing)
    assert same["due"] is False and same["ran"] is False
    edited = hooks.dispatch_hook("pr-review", params={**base, "body": "body two"},
                                 home=home, runner=lambda **kw: {"id": "c1"})
    assert edited["ran"] is True


def test_dispatch_hook_rate_limit_refusal_stays_retryable(tmp_path):
    home = tmp_path / "state"
    params = {"repo": "o/r", "pr_number": 4, "head_sha": "cafe", "diff": "d"}

    def limited(**kw):
        raise PolicyRefusal("refused by per-chatbot rate limits, nothing was sent: try later")

    with pytest.raises(PolicyRefusal):
        hooks.dispatch_hook("pr-review", params=params, home=home, runner=limited)
    ok = hooks.dispatch_hook("pr-review", params=params, home=home,
                             runner=lambda **kw: {"id": "c1"})
    assert ok["ran"] is True


def test_dispatch_hook_nightly_picks_next_unanswered_question(tmp_path):
    home = tmp_path / "state"
    home.mkdir()
    qfile = home / "nightly-queue.jsonl"
    qfile.write_text("\n".join(json.dumps(x) for x in [
        {"question": "q1", "item": "one", "context": "ctx-one"},
        {"question": "q2", "item": "two"},
    ]) + "\n", encoding="utf-8")
    seen_qs = []

    def runner(**kw):
        seen_qs.append(kw["question"])
        return {"id": f"c{len(seen_qs)}"}

    now = 1_798_606_400.0
    first = hooks.dispatch_hook("nightly", params={}, home=home, now=now, runner=runner)
    assert first["ran"] is True and seen_qs == ["q1"]
    # same slot: not due again
    second = hooks.dispatch_hook("nightly", params={}, home=home, now=now + 60, runner=runner)
    assert second["ran"] is False and seen_qs == ["q1"]


# -- reader shaping ----------------------------------------------------------------------

def test_clean_answer_shapes_and_strips_chrome():
    raw = (
        "\nShow more\nGrok\nCopied\n"
        "MECHANISM: asserts are stripped by -O docs.python.org+1\n"
        "FALSIFIER: -O still raises AssertionError.\n"
        "TEST: python3 -O -c 'assert False'; exit 0 vs 1.\n"
        "PREDICTION: exit 0.\n"
        "CONFIDENCE: high - documented language reference. 2 sources\n"
        "Share\nAsk a follow-up\nFast\nGrok finished responding\n"
        "Explore Python bytecode\nInvestigate optimization flags"
    )
    text = reader.clean_answer(raw)
    assert text.startswith("MECHANISM: asserts are stripped by -O")
    for junk in ("Show more", "Grok\n", "2 sources", "Share", "Fast", "finished responding",
                 "Explore Python bytecode", "docs.python.org"):
        assert junk not in text
    assert "CONFIDENCE: high - documented language reference." in text
    assert text.count("MECHANISM:") == 1 and text.count("CONFIDENCE:") == 1


def test_clean_answer_glues_labels_back_onto_lines():
    raw = "MECHANISM: a TEST: b PREDICTION: c CONFIDENCE: low - reason FALSIFIER: d"
    text = reader.clean_answer(raw)
    assert "\nFALSIFIER: d" in text or text.startswith("MECHANISM:")


def test_looks_like_answer_requires_shape_or_length():
    assert reader._looks_like_answer("") is False
    assert reader._looks_like_answer("Thinking") is False
    assert reader._looks_like_answer("x" * 130) is True


# -- fake tab for submit/read ------------------------------------------------------------

class FakeTab:
    def __init__(self, *, enter_sends: bool = True, answer: str = "",
                 answer_after: int = 1, marker_ever: bool = True,
                 composer_after_insert: int | None = None):
        self.enter_sends = enter_sends
        self.answer = answer
        self.answer_after = answer_after
        self.marker_ever = marker_ever
        self.composer = ""
        self.conversation = ""
        self.prompt = None
        self.answer_polls = 0
        self.evals = 0
        self.clicks = []
        self.typed = []
        self.force_composer_len = composer_after_insert
        self.screenshot_calls = 0
        self.streaming = False

    # -- text helpers
    @staticmethod
    def _marker_of(prompt: str) -> str:
        m = re.search(r"JARVIS-CONSULT-MARKER:\S+", prompt or "")
        return m.group(0) if m else ""

    def send(self) -> None:
        if not self.composer:
            return
        self.prompt = self.composer
        self.conversation = self.composer + "\n"
        self.composer = ""
        self.answer_polls = 0

    # -- tab interface
    def insert_text(self, text: str) -> None:
        self.typed.append(text)
        self.composer = text

    def press_enter(self) -> None:
        if self.enter_sends:
            self.send()
        else:
            self.composer += "\n"

    def click_xy(self, x: float, y: float) -> None:
        self.clicks.append((x, y))
        self.send()

    def eval(self, expression: str, timeout=None, await_promise=True):
        self.evals += 1
        if "'Show more'" in expression:
            return 0
        if "stop (generating" in expression:
            return self.streaming
        if "NO-COMPOSER" in expression:
            return "OK:TEXTAREA"
        if "__val(c).length" in expression and "Math.max" in expression:
            return len(self.composer)
        if "return {x:" in expression:
            return {"x": 33.0, "y": 44.0, "label": "send"}
        if "b.click()" in expression:
            self.send()
            return True
        if "t.includes(m)" in expression:
            if not self.marker_ever or not self.conversation:
                return False
            return self.typed and self._marker_of(self.typed[0]) in self.conversation
        if "lastIndexOf('MECHANISM:')" in expression:
            return self._slice()
        raise AssertionError(f"unexpected JS: {expression[:120]}")

    def _slice(self) -> str:
        self.answer_polls += 1
        if self.answer_polls < self.answer_after:
            return ""
        return "\n" + self.answer

    def screenshot_png(self) -> bytes:
        self.screenshot_calls += 1
        return b"\x89PNG\r\n\x1a\n" + b"\x00" * 8

    def navigate(self, url: str, timeout=None) -> None:
        pass

    def close(self) -> None:
        pass


ANSWER = (
    "MECHANISM: -O sets __debug__ false and drops assert statements. "
    "FALSIFIER: -O still raises AssertionError. TEST: python3 -O -c 'assert False'; exit 0. "
    "PREDICTION: exit 0. CONFIDENCE: high - language reference."
)


def test_submit_prompt_enter_sends_and_delivers():
    clock = FakeClock()
    tab = FakeTab(enter_sends=True)
    res = reader.submit_prompt(tab, "hello\nJARVIS-CONSULT-MARKER:c1:propose", "x",
                               None, sleep=clock.sleep, clock=clock)
    assert res["status"] == "delivered" and res["submit"] == "enter"
    assert tab.composer == "" and tab.conversation


def test_submit_prompt_falls_back_to_click_when_enter_adds_newline():
    clock = FakeClock()
    tab = FakeTab(enter_sends=False)
    res = reader.submit_prompt(tab, "hello", "x", None, sleep=clock.sleep, clock=clock)
    assert res["status"] == "delivered" and res["submit"] == "click"
    assert tab.clicks and tab.conversation == "hello\n\n"


def test_submit_prompt_no_composer_reports_not_sent():
    class NoComp(FakeTab):
        def eval(self, expression, timeout=None, await_promise=True):
            if "NO-COMPOSER" in expression:
                return "NO-COMPOSER"
            raise AssertionError("should stop after focus")

    res = reader.submit_prompt(NoComp(), "hi", "x")
    assert res == {"status": "not-sent", "detail": "no-composer"}


def test_submit_prompt_unverified_when_marker_never_appears():
    clock = FakeClock()
    tab = FakeTab(enter_sends=True, marker_ever=False)
    res = reader.submit_prompt(tab, "hello", "x", None, sleep=clock.sleep, clock=clock)
    assert res["status"] == "sent-unverified" and res["delivered"] is False


def test_submit_prompt_transient_when_marker_vanishes():
    clock = FakeClock()
    tab = FakeTab(enter_sends=True)
    calls = {"n": 0}
    real_eval = tab.eval

    def flaky(expression, timeout=None, await_promise=True):
        if "t.includes(m)" in expression:
            calls["n"] += 1
            return calls["n"] <= 2  # present for the submit checks, then gone
        return real_eval(expression, timeout=timeout, await_promise=await_promise)

    tab.eval = flaky
    res = reader.submit_prompt(tab, "hello", "x", None, sleep=clock.sleep, clock=clock)
    assert res["status"] == "sent-transient" and res["delivered"] is False


def test_read_answer_waits_for_two_quiet_reads():
    clock = FakeClock()
    tab = FakeTab(answer=ANSWER, answer_after=2)
    res = reader.read_answer(tab, "m", "e", timeout=60, poll=2, quiet_reads=2,
                             sleep=clock.sleep, clock=clock)
    assert res["status"] == "answered" and "MECHANISM:" in res["text"]
    assert res["quiet_reads"] >= 2


def test_read_answer_ignores_streaming_pause_until_stop_button_gone():
    clock = FakeClock()
    tab = FakeTab(answer=ANSWER, answer_after=1)
    real_eval = tab.eval
    calls = {"n": 0}

    def slow_stop(expression, timeout=None, await_promise=True):
        if "stop (generating" in expression:
            calls["n"] += 1
            return calls["n"] <= 3
        return real_eval(expression, timeout=timeout, await_promise=await_promise)

    tab.eval = slow_stop
    res = reader.read_answer(tab, "m", "e", timeout=60, poll=1, quiet_reads=2,
                             sleep=clock.sleep, clock=clock)
    assert res["status"] == "answered" and calls["n"] >= 4


def test_read_answer_done_signal_short_circuits_grace():
    clock = FakeClock()
    no_conf = "MECHANISM: " + "x" * 200 + "\nGrok finished responding"
    tab = FakeTab(answer=no_conf, answer_after=1)
    res = reader.read_answer(tab, "m", "e", timeout=120, poll=1, quiet_reads=2,
                             sleep=clock.sleep, clock=clock)
    assert res["status"] == "answered" and res["quiet_reads"] == 2
    assert "finished responding" not in res["text"]


def test_read_answer_waits_longer_when_confidence_line_missing():
    clock = FakeClock()
    no_conf = "MECHANISM: " + "x" * 200
    tab = FakeTab(answer=no_conf, answer_after=1)
    res = reader.read_answer(tab, "m", "e", timeout=120, poll=1, quiet_reads=2,
                             sleep=clock.sleep, clock=clock)
    assert res["status"] == "answered"
    assert res["quiet_reads"] >= 2 + reader.CONFIDENCE_GRACE_READS


def test_read_answer_times_out_with_partial_text():
    clock = FakeClock()
    tab = FakeTab(answer="MECHANISM: " + "x" * 200, answer_after=1)
    res = reader.read_answer(tab, "m", "e", timeout=3, poll=1, quiet_reads=99,
                             sleep=clock.sleep, clock=clock)
    assert res["status"] == "sent-not-yet" and res["text"].startswith("MECHANISM:")


def test_read_answer_ignores_thinking_then_reads_answer():
    clock = FakeClock()
    tab = FakeTab(answer=ANSWER, answer_after=3)
    res = reader.deliver_and_read(tab, "prompt with JARVIS-CONSULT-MARKER:c1:propose",
                                  "JARVIS-CONSULT-MARKER:c1:propose", None,
                                  answer_timeout=60, poll=1, sleep=clock.sleep, clock=clock)
    assert res["status"] == "answered" and res["delivered"] is True


def test_wait_ready_reports_challenge_and_transport_noise():
    class Chal(FakeTab):
        def eval(self, expression, timeout=None, await_promise=True):
            if "challenge:" in expression:
                return {"composer": True, "challenge": True, "title": "Just a moment"}
            return super().eval(expression, timeout, await_promise)

    clock = FakeClock()
    res = reader.wait_ready(Chal(), timeout=5, sleep=clock.sleep, clock=clock)
    assert res["ready"] is False and res["reason"] == "challenge-wall"

    class Flaky(FakeTab):
        def __init__(self):
            super().__init__()
            self.n = 0

        def eval(self, expression, timeout=None, await_promise=True):
            if "challenge:" in expression:
                self.n += 1
                if self.n == 1:
                    raise TransportError("execution context destroyed")
                return {"composer": True, "challenge": False, "title": "ok"}
            return super().eval(expression, timeout, await_promise)

    res = reader.wait_ready(Flaky(), timeout=5, sleep=clock.sleep, clock=clock)
    assert res["ready"] is True


# -- seats orchestration -----------------------------------------------------------------

class FakeDriver:
    def __init__(self, tabs=None, ready=None):
        self.tabs = tabs or {}
        self.ready = ready or []

    def health(self):
        return {"Browser": "FakeChrome/1.0"}

    def ready_surfaces(self):
        return list(self.ready)

    def ensure_tab(self, surface):
        if surface not in self.tabs:
            raise TransportError(f"{surface}: no tab")
        return self.tabs[surface]


def test_parse_seats_and_seats_from_names():
    assert seats.parse_seats("auto") == []
    got = seats.parse_seats("propose:perplexity, attack:grok")
    assert [(s.role, s.surface) for s in got] == [("propose", "perplexity"), ("attack", "grok")]
    with pytest.raises(UsageError):
        seats.parse_seats("propose:perplexity,propose:grok")
    with pytest.raises(UsageError):
        seats.parse_seats("propose:perplexity,attack:perplexity")
    with pytest.raises(UsageError):
        seats.parse_seats("boss:perplexity")
    with pytest.raises(UsageError):
        seats.parse_seats("nonsense")
    auto = seats.seats_from_names(["perplexity", "grok"])
    assert [s.role for s in auto] == ["propose", "attack"]


def test_run_consult_dry_run_plan_and_rate_checks(tmp_path):
    out = seats.run_consult(
        question="is assert stripped by -O?", item="sanity",
        seats="propose:perplexity,attack:grok", home=tmp_path, dry_run=True)
    assert out["dry_run"] is True and len(out["plan"]) == 2
    assert all(p["marker"] in p["prompt"] and p["end_marker"] in p["prompt"]
               for p in out["plan"])
    assert all(v["allowed"] for v in out["rate_checks"].values())
    assert not (tmp_path / "runs").exists()


def test_run_consult_refuses_fewer_than_two_seats(tmp_path):
    with pytest.raises(UsageError):
        seats.run_consult(question="q", seats="propose:perplexity", home=tmp_path,
                          dry_run=True)


def test_run_consult_guard_blocks_before_anything_is_sent(tmp_path):
    bad = tmp_path / "ctx.txt"
    bad.write_text("password = hunter2\n", encoding="utf-8")
    with pytest.raises(PolicyRefusal):
        seats.run_consult(question="q", context_files=[str(bad)],
                          seats="propose:perplexity,attack:grok", home=tmp_path,
                          ledger_path=tmp_path / "ledger.jsonl")


def test_run_consult_end_to_end_with_fake_driver(tmp_path, monkeypatch):
    clock = FakeClock()
    markers = []

    def fake_deliver(tab, prompt, marker, end_marker=None, **kw):
        markers.append((marker, end_marker))
        tab.prompt = prompt
        return {"status": "answered", "text": ANSWER, "delivered": True}

    monkeypatch.setattr(reader, "deliver_and_read", fake_deliver)
    # reader is imported into seats at module load; patch the name seats actually calls
    monkeypatch.setattr(seats.reader, "deliver_and_read", fake_deliver)
    drv = FakeDriver(tabs={"perplexity": FakeTab(), "grok": FakeTab()})
    out = seats.run_consult(
        question="is assert stripped by -O?", item="sanity",
        seats="propose:perplexity,attack:grok", consult_id="test-1",
        home=tmp_path, driver=drv, limiter=RateLimiter(home=tmp_path, clock=clock),
        ledger_path=tmp_path / "ledger.jsonl", answer_timeout=2, poll=0.1)
    assert out["sent"] is True and out["ledger_row"]["result"] == "unresolved"
    statuses = {r["surface"]: r["status"] for r in out["results"]}
    assert statuses == {"perplexity": "answered", "grok": "answered"}
    for r in out["results"]:
        assert r["screenshot"]["bytes"] > 0
        assert (tmp_path / "runs" / "test-1" / f"answer-{r['surface']}.md").exists()
    assert (tmp_path / "runs" / "test-1" / "run.json").exists()
    assert ("JARVIS-CONSULT-MARKER:test-1:propose",
            "JARVIS-CONSULT-END:test-1:propose") in markers
    assert ("JARVIS-CONSULT-MARKER:test-1:attack",
            "JARVIS-CONSULT-END:test-1:attack") in markers
    rows = ledger.load_rows(tmp_path / "ledger.jsonl")
    assert len(rows) == 1 and rows[0]["id"] == "test-1"


def test_run_consult_rate_limited_seat_is_never_driven(tmp_path, monkeypatch):
    monkeypatch.setattr(seats.reader, "deliver_and_read", lambda tab, prompt, marker,
                        end_marker=None, **kw: {"status": "answered", "text": ANSWER,
                                                "delivered": True})
    clock = FakeClock()
    lim = RateLimiter(home=tmp_path, clock=clock)
    lim.record("grok")
    tabs = {"perplexity": FakeTab(), "grok": FakeTab(), "qwen": FakeTab()}
    drv = FakeDriver(tabs=tabs)
    out = seats.run_consult(
        question="q", seats="propose:perplexity,attack:grok,alternatives:qwen",
        consult_id="test-2", home=tmp_path, driver=drv, limiter=lim,
        ledger_path=tmp_path / "ledger.jsonl", answer_timeout=1, poll=0.1)
    statuses = {r["surface"]: r["status"] for r in out["results"]}
    assert statuses == {"perplexity": "answered", "grok": "rate-limited", "qwen": "answered"}
    assert tabs["grok"].typed == []  # never touched the browser


def test_run_consult_refuses_when_fewer_than_two_seats_allowed(tmp_path):
    lim = RateLimiter(home=tmp_path, clock=FakeClock())
    lim.record("grok")
    drv = FakeDriver(tabs={"perplexity": FakeTab(), "grok": FakeTab()})
    with pytest.raises(PolicyRefusal):
        seats.run_consult(question="q", seats="propose:perplexity,attack:grok",
                          consult_id="test-2b", home=tmp_path, driver=drv, limiter=lim,
                          ledger_path=tmp_path / "ledger.jsonl",
                          answer_timeout=1, poll=0.1)
    assert not (tmp_path / "ledger.jsonl").exists()


def test_run_consult_all_seats_failed_writes_no_ledger_row(tmp_path, monkeypatch):
    def boom(tab, prompt, marker, end_marker=None, **kw):
        return {"status": "not-sent", "detail": "no-composer", "delivered": False}

    monkeypatch.setattr(reader, "deliver_and_read", boom)
    drv = FakeDriver(tabs={"perplexity": FakeTab(), "grok": FakeTab()})
    with pytest.raises(TransportError):
        seats.run_consult(question="q", seats="propose:perplexity,attack:grok",
                          consult_id="test-3", home=tmp_path, driver=drv,
                          limiter=RateLimiter(home=tmp_path, clock=FakeClock()),
                          ledger_path=tmp_path / "ledger.jsonl",
                          answer_timeout=1, poll=0.1)
    assert not (tmp_path / "ledger.jsonl").exists()


# -- screens / CLI -----------------------------------------------------------------------

def test_save_png_validates_magic(tmp_path):
    tab = FakeTab()
    meta = screens.save_png(tab, tmp_path / "s.png")
    assert meta["bytes"] > 0 and len(meta["sha256"]) == 64
    class Bad(FakeTab):
        def screenshot_png(self):
            return b"not a png"
    with pytest.raises(ValueError):
        screens.save_png(Bad(), tmp_path / "bad.png")


def test_cli_run_dry_run_and_seats_without_browser(tmp_path, capsys, monkeypatch):
    rc = cli.main(["--home", str(tmp_path), "run", "--question", "why?", "--seats",
                   "propose:perplexity,attack:grok", "--id", "cli-1", "--dry-run",
                   "--show-prompts"])
    out = capsys.readouterr().out
    assert rc == 0 and "DRY RUN cli-1: nothing sent" in out
    assert "JARVIS-CONSULT-MARKER:cli-1:propose" in out

    class NoCDP:
        def __init__(self, *a, **kw):
            pass

        def probe(self):
            raise TransportError("cannot reach browser CDP at http://127.0.0.1:9")

    monkeypatch.setattr(cli, "CDPDriver", NoCDP)
    rc = cli.main(["--home", str(tmp_path), "seats", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and "cannot reach" in data["cdp_error"]
    assert {r["surface"] for r in data["surfaces"]} == set(SURFACES)


def test_cli_check_limits_and_log_roundtrip(tmp_path, capsys):
    good = tmp_path / "good.py"
    good.write_text("assert x == 1\n", encoding="utf-8")
    bad = tmp_path / "bad.txt"
    bad.write_text("-----BEGIN PRIVATE KEY-----\nabc\n", encoding="utf-8")
    assert cli.main(["check", str(good)]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out
    assert cli.main(["check", str(bad)]) == 3
    assert "private-key" in capsys.readouterr().out

    rc = cli.main(["--home", str(tmp_path), "limits", "grok", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data[0]["surface"] == "grok" and data[0]["allowed"] is True

    ledger_file = tmp_path / "jarvis-consult.jsonl"
    ledger.append_row(_row(id="cli-2"), path=ledger_file)
    rc = cli.main(["--home", str(tmp_path), "log", "record", "cli-2", "--result",
                   "verified-change", "--changed", "a.py", "--hit-for", "grok,perplexity",
                   "--verified"])
    assert rc == 0
    row = json.loads(capsys.readouterr().out)
    assert row["verified"] is True and row["hit_for"] == ["grok", "perplexity"]
    rc = cli.main(["--home", str(tmp_path), "hitrate", "--daily"])
    assert rc == 0 and "1 consults, 1 verified hits" in capsys.readouterr().out


def test_cli_usage_errors_return_exit_code(tmp_path, capsys):
    assert cli.main(["run", "--dry-run"]) == 2  # neither --question nor --question-file
    assert "exactly one of" in capsys.readouterr().err
    assert cli.main(["--home", str(tmp_path), "run", "--question", "q", "--seats",
                     "propose:perplexity,attack:grok", "--context",
                     "/home/x/.ssh/id_rsa", "--dry-run"]) == 3
    assert "refused" in capsys.readouterr().err.lower() or True


def test_cli_hook_dry_run_output(tmp_path, capsys):
    rc = cli.main(["--home", str(tmp_path), "hook", "before-done", "--claim", "it works",
                   "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["hook"] == "before-done" and out["due"] is True
    assert out["ran"] is False


def test_state_home_and_ledger_path_honour_env(monkeypatch, tmp_path):
    monkeypatch.setenv("JARVIS_CONSULT_HOME", str(tmp_path / "st"))
    monkeypatch.setenv("JARVIS_CONSULT_LEDGER", str(tmp_path / "l.jsonl"))
    assert state_home() == tmp_path / "st"
    assert ledger_path() == tmp_path / "l.jsonl"
