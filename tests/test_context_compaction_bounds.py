"""Compaction complexity + estimator completeness bounds.

Regression tests for two estimator defects: compact_messages re-estimated
the whole remaining history after every dropped turn (quadratic on the
request path), and estimate_* ignored forwarded fields outside a fixed
key list, so fit/compaction decisions were made against a fiction.
"""
import time

import megacook.context as context
from megacook.context import (
    compact_messages, estimate_message_tokens, estimate_request_tokens)


def history(turns=6, size=90):
    msgs = [{"role": "system", "content": "be terse"}]
    for i in range(turns):
        msgs.append({"role": "user", "content": f"q{i} " + "a" * size})
        msgs.append({"role": "assistant", "content": f"a{i} " + "b" * size})
    msgs.append({"role": "user", "content": "latest"})
    return msgs


# --- decision equivalence on well-formed histories (main behaviour) ---------

def test_compaction_decisions_unchanged_well_formed():
    msgs = history()
    cases = [
        (10000, 0, 0, ["q0", "q1", "q2", "q3", "q4", "q5"]),
        (200, 4, 8, ["q4", "q5"]),
        (120, 5, 10, ["q5"]),
        (80, 6, 12, []),
    ]
    for budget, removed_turns, removed_messages, kept in cases:
        out, rt, rm = compact_messages(msgs, budget_tokens=budget)
        assert (rt, rm) == (removed_turns, removed_messages)
        assert out[0] == {"role": "system", "content": "be terse"}
        assert out[-1] == {"role": "user", "content": "latest"}
        assert [m["content"][:2] for m in out
                if m["content"].startswith("q")] == kept
        if removed_turns:
            assert "earlier turn(s) removed" in out[1]["content"]
    assert compact_messages(msgs, budget_tokens=40) is None


def test_compaction_decisions_unchanged_no_user_and_marker():
    msgs = [{"role": "assistant", "content": "x " * 200},
            {"role": "developer", "content": "dev"},
            {"role": "assistant", "content": "y " * 200}]
    out, removed_turns, removed_messages = compact_messages(
        msgs, budget_tokens=40)
    assert (removed_turns, removed_messages) == (1, 2)
    assert out[0] == {"role": "developer", "content": "dev"}
    assert out[1]["content"] == (
        "[megacook: 1 earlier turn(s) removed to fit the model's context]")


# --- linear compaction: deterministic estimator-call bound ------------------

def test_compaction_estimates_each_message_once(monkeypatch):
    msgs = history(turns=120, size=60)
    calls = []
    real = context.estimate_message_tokens

    def counting(message):
        calls.append(1)
        return real(message)

    monkeypatch.setattr(context, "estimate_message_tokens", counting)
    out, removed_turns, _ = compact_messages(msgs, budget_tokens=120)
    assert removed_turns > 100  # most turns really were dropped
    assert out[-1]["content"] == "latest"
    # One estimate per input message (head + middle + tail); the marker is
    # O(1). Quadratic re-estimation would be ~turns**2/2 calls.
    assert len(calls) <= len(msgs)


def test_compaction_large_history_completes_fast():
    msgs = history(turns=600, size=200)
    start = time.monotonic()
    out, removed_turns, _ = compact_messages(msgs, budget_tokens=200)
    elapsed = time.monotonic() - start
    assert removed_turns > 500
    assert out[-1]["content"] == "latest"
    assert elapsed < 2.0


# --- estimator counts forwarded extra fields --------------------------------

def test_estimator_counts_extra_message_keys():
    plain = {"role": "assistant", "content": "hi"}
    extra = dict(plain, reasoning_content="r" * 3000)
    assert estimate_message_tokens(extra) >= 3000 // 3
    assert estimate_message_tokens(extra) > estimate_message_tokens(plain) + 900
    # Non-string values in counted keys are not free either.
    weird = {"role": ["r" * 3000], "content": "hi"}
    assert estimate_message_tokens(weird) >= 3000 // 3


def test_estimator_counts_extra_top_level_fields():
    body = {
        "messages": [{"role": "assistant", "content": "hi",
                      "reasoning_content": "r" * 3000}],
        "logit_bias": {str(i): 1 for i in range(1000)},
        "functions": [{"name": "f", "description": "d" * 3000}],
    }
    # 6000 chars of forwarded text alone are ~2000 tokens at 3 bytes/token.
    assert estimate_request_tokens(body) >= 2000


def test_estimator_non_list_messages_and_non_dict_body_not_free():
    assert estimate_request_tokens({"messages": "x" * 3000}) >= 1000
    assert estimate_request_tokens("x" * 3000) >= 1000
    assert estimate_request_tokens({"messages": "x" * 3000},
                                   reserved_output=7) >= 1007


def test_estimator_still_ignores_provably_not_forwarded_fields():
    plain = {"messages": [{"role": "user", "content": "hello"}]}
    # Router drops IGNORED fields and replaces model/max_tokens before
    # forwarding (output is reserved separately), so they must not inflate
    # the prompt estimate.
    decorated = dict(plain, model="m" * 3000, user="u" * 3000,
                     metadata={"blob": "x" * 3000}, store=True,
                     cache={"blob": "x" * 3000},
                     max_tokens=10, max_completion_tokens=10)
    assert estimate_request_tokens(decorated) == estimate_request_tokens(plain)


def test_extra_fields_make_compaction_drop_turns_it_kept():
    msgs = history(turns=4, size=30)
    msgs[1] = dict(msgs[1], reasoning_content="r" * 3000)
    budget = 400
    # Without the extra field this history fits comfortably.
    plain = [dict(m) for m in msgs]
    del plain[1]["reasoning_content"]
    _, removed_plain, _ = compact_messages(plain, budget_tokens=budget)
    assert removed_plain == 0
    out, removed_turns, _ = compact_messages(msgs, budget_tokens=budget)
    assert removed_turns >= 1
    assert not any("reasoning_content" in m for m in out)
    assert estimate_request_tokens({"messages": out}) <= budget


def test_estimator_counts_allowed_scalar_generation_fields():
    plain = {"messages": [{"role": "user", "content": "hello"}]}
    decorated = dict(plain, reasoning_effort="x" * 300,
                     stream_options={"blob": "y" * 300}, seed=7,
                     temperature=0.7)
    assert estimate_request_tokens(decorated) > \
        estimate_request_tokens(plain) + 150


def test_estimator_extra_fields_survive_cycles_and_depth():
    msg = {"role": "assistant", "content": "hi"}
    msg["self_ref"] = msg
    deep = cur = {}
    for _ in range(200):
        cur["n"] = {}
        cur = cur["n"]
    cur["blob"] = "z" * 300
    body = {"messages": [msg], "extra": deep}
    assert 0 < estimate_request_tokens(body) < 10000


def test_compaction_budget_sweep_matches_reference_decisions():
    # Reference: original algorithm (rebuild + re-estimate per drop),
    # reimplemented here so any running-total drift shows up across the
    # whole budget range, including marker digit-count boundaries.
    msgs = history(turns=15, size=40)
    head, tail = msgs[:1], msgs[-1:]
    middle = msgs[1:-1]
    turns = [middle[i:i + 2] for i in range(0, len(middle), 2)]

    def reference(budget):
        kept, removed = list(turns), 0
        while True:
            out = list(head)
            if removed:
                out.append({"role": "system", "content": (
                    f"[megacook: {removed} earlier turn(s) removed "
                    "to fit the model's context]")})
            for turn in kept:
                out.extend(turn)
            out.extend(tail)
            if sum(estimate_message_tokens(m) for m in out) <= budget:
                return out, removed
            if not kept:
                return None, removed
            kept.pop(0)
            removed += 1

    for budget in range(0, 700, 7):
        expected_out, expected_removed = reference(budget)
        result = compact_messages(msgs, budget_tokens=budget)
        if expected_out is None:
            assert result is None, budget
        else:
            out, removed_turns, _ = result
            assert removed_turns == expected_removed, budget
            assert out == expected_out, budget
