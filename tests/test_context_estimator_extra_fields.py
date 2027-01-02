"""Estimator must count message fields it forwards upstream (issue #243).

The router forwards message dicts verbatim (only request-level fields are
allowlisted), so extra history fields such as ``reasoning_content`` reach
the upstream and consume its context window.  If the estimator ignores
them, context-aware routing can send a request to a model it cannot fit
and compaction can report a fit that is not real.
"""
from megacook.context import (
    compact_messages, estimate_message_tokens, estimate_request_tokens,
    estimate_text_tokens,
)

BIG = "x" * 30_000


def test_reasoning_content_in_history_is_counted():
    plain = {"role": "assistant", "content": "ok"}
    with_reasoning = {**plain, "reasoning_content": BIG}
    gained = (estimate_message_tokens(with_reasoning)
              - estimate_message_tokens(plain))
    # At least the field's own text cost; never free.
    assert gained >= estimate_text_tokens(BIG)


def test_nested_extra_message_fields_are_counted():
    plain = {"role": "assistant", "content": "ok"}
    for extra in ({"audio": {"data": BIG}},
                  {"annotations": [{"text": BIG}]},
                  {"refusal": BIG}):
        assert (estimate_message_tokens({**plain, **extra})
                > estimate_message_tokens(plain) + estimate_text_tokens(BIG) // 2)


def test_standard_message_estimate_unchanged():
    # Well-formed messages without extra fields estimate exactly as before.
    assert estimate_message_tokens({"role": "user", "content": "hi"}) == 7
    assert estimate_request_tokens(
        {"messages": [{"role": "user", "content": "hi"}]}) == 7


def test_request_estimate_includes_extra_message_fields():
    body = {"messages": [
        {"role": "assistant", "content": "ok", "reasoning_content": BIG},
        {"role": "user", "content": "next"},
    ]}
    assert estimate_request_tokens(body) >= estimate_text_tokens(BIG)


def test_compaction_drops_turn_whose_extra_fields_blow_the_budget():
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer",
         "reasoning_content": BIG},
        {"role": "user", "content": "new question"},
    ]
    result = compact_messages(messages, budget_tokens=200)
    assert result is not None
    kept, removed_turns, _ = result
    assert removed_turns == 1
    assert all("reasoning_content" not in m for m in kept)
    assert kept[-1]["content"] == "new question"


def test_cyclic_extra_field_is_bounded():
    extra = {}
    extra["self"] = extra
    message = {"role": "assistant", "content": "ok", "meta": extra}
    assert 0 < estimate_message_tokens(message) < 1000
