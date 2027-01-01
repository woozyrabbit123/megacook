"""Context-size estimation, context-length error recognition, and opt-in
conversation compaction for context-aware routing.

The estimator is deliberately conservative and provider-neutral: it is used
only to decide whether a request *can* fit a model's declared
``context_tokens``, never for billing. ASCII text is counted at roughly one
token per three UTF-8 bytes (real tokenisers average closer to one per four
characters); non-ASCII text costs more bytes per character, so it is counted
more heavily still. Every message carries a fixed framing overhead, and tool
definitions, tool calls and tool results are counted from their JSON form.
"""
from __future__ import annotations

import json
import math
import re

# Per-message framing (role markers, separators) in real chat templates.
MESSAGE_OVERHEAD_TOKENS = 4
# Fixed cost of presenting a tool list at all.
TOOLS_OVERHEAD_TOKENS = 8

_CONTEXT_CODES = frozenset({
    "context_length_exceeded", "context_length", "max_context_length",
    "input_too_long", "prompt_too_long", "request_too_large",
    "token_limit_exceeded", "max_tokens_exceeded",
})
_CONTEXT_TEXT = re.compile(
    r"context[_ ]length|maximum context|context window|"
    r"too many (?:input )?tokens|input token count|"
    r"prompt is too long|input is too long|request (?:is )?too large|"
    r"exceeds? (?:the )?(?:maximum )?(?:context|token)|"
    r"reduce the length of (?:the )?(?:messages|prompt)",
    re.I,
)


def estimate_text_tokens(text) -> int:
    if not isinstance(text, str) or not text:
        return 0
    return max(1, math.ceil(len(text.encode("utf-8")) / 3))


def _estimate_value(value) -> int:
    """Conservative token estimate for an arbitrary JSON-ish value."""
    if value is None:
        return 0
    if isinstance(value, str):
        return estimate_text_tokens(value)
    if isinstance(value, bool):
        return 1
    if isinstance(value, (int, float)):
        return estimate_text_tokens(repr(value))
    if isinstance(value, dict):
        return sum(estimate_text_tokens(str(k)) + _estimate_value(v)
                   for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return sum(_estimate_value(v) for v in value)
    return estimate_text_tokens(str(value))


def estimate_message_tokens(message) -> int:
    if not isinstance(message, dict):
        return MESSAGE_OVERHEAD_TOKENS + _estimate_value(message)
    total = MESSAGE_OVERHEAD_TOKENS
    for key in ("role", "name", "tool_call_id"):
        total += estimate_text_tokens(message.get(key))
    content = message.get("content")
    if isinstance(content, str):
        total += estimate_text_tokens(content)
    elif content is not None:
        # Multipart content (text/image parts): count the JSON form.
        total += _estimate_value(content)
    if message.get("tool_calls"):
        total += _estimate_value(message["tool_calls"])
    if message.get("function_call"):
        total += _estimate_value(message["function_call"])
    return total


def estimate_request_tokens(body, reserved_output=0) -> int:
    """Estimated prompt tokens plus the reserved output tokens.

    Counts messages (including tool calls and tool results), tool
    definitions, and the other generation fields that reach the upstream.
    """
    if not isinstance(body, dict):
        return int(reserved_output or 0)
    total = int(reserved_output or 0)
    messages = body.get("messages")
    if isinstance(messages, list):
        total += sum(estimate_message_tokens(m) for m in messages)
    if body.get("tools"):
        total += TOOLS_OVERHEAD_TOKENS + _estimate_value(body["tools"])
    for key in ("tool_choice", "response_format", "stop"):
        if body.get(key) is not None:
            total += _estimate_value(body[key])
    return total


def is_context_length_error(status, provider_code=None, provider_message=None) -> bool:
    """True when an upstream rejection means "the prompt does not fit".

    Only 400/413/422 answers qualify, and only with a recognised provider
    code or message; every other rejection keeps its existing behaviour.
    """
    if status not in (400, 413, 422):
        return False
    code = str(provider_code or "").strip().lower()
    if code in _CONTEXT_CODES:
        return True
    return bool(_CONTEXT_TEXT.search(str(provider_message or "")))


def _role(message):
    return message.get("role") if isinstance(message, dict) else None


def _turns(messages):
    """Group messages into turns.

    A turn starts at a user message and runs until the next user message, so
    an assistant tool call and its tool results always stay in the same turn
    as each other. Leading non-user messages form one turn of their own.
    """
    turns = []
    for message in messages:
        if _role(message) == "user" or not turns:
            turns.append([message])
        else:
            turns[-1].append(message)
    return turns


def compact_messages(messages, budget_tokens, reserved_output=0, overhead_tokens=0):
    """Drop the oldest eligible turns until the request fits ``budget_tokens``.

    System/developer messages and the latest user turn (the last user
    message and everything after it) are always preserved. A turn containing
    a system/developer message is never removed. A counts-only marker is
    inserted where turns were removed.

    Returns ``(messages, removed_turns, removed_messages)``, or ``None``
    when even the protected content cannot fit the budget.
    """
    if not isinstance(messages, list) or not messages:
        return None
    last_user = max((i for i, m in enumerate(messages) if _role(m) == "user"),
                    default=None)
    if last_user is None:
        head, middle, tail = [], list(messages), []
    else:
        head = [m for m in messages[:last_user]
                if _role(m) in ("system", "developer")]
        middle = [m for m in messages[:last_user]
                  if _role(m) not in ("system", "developer")]
        tail = list(messages[last_user:])
    # Turns that contain a protected role cannot occur in `middle` (those
    # messages were lifted into `head`), so every middle turn is eligible.
    turns = _turns(middle)

    def build(kept_turns, removed_turns):
        out = list(head)
        if removed_turns:
            out.append({
                "role": "system",
                "content": (f"[megacook: {removed_turns} earlier turn(s) removed "
                            "to fit the model's context]"),
            })
        for turn in kept_turns:
            out.extend(turn)
        out.extend(tail)
        return out

    def fits(kept_turns, removed_turns):
        estimate = (overhead_tokens + reserved_output
                    + sum(estimate_message_tokens(m)
                          for m in build(kept_turns, removed_turns)))
        return estimate <= budget_tokens

    kept = list(turns)
    removed_turns = 0
    removed_messages = 0
    while kept and not fits(kept, removed_turns):
        dropped = kept.pop(0)
        removed_turns += 1
        removed_messages += len(dropped)
    if not fits(kept, removed_turns):
        return None
    return build(kept, removed_turns), removed_turns, removed_messages
