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
    # surrogatepass: a lone surrogate (what json.loads yields for a client
    # body's "\ud800" escape) encodes as its 3-byte CESU form instead of
    # raising UnicodeEncodeError, so it is counted, conservatively, like any
    # other 3-byte character.  Well-formed text encodes identically.
    return max(1, math.ceil(len(text.encode("utf-8", "surrogatepass")) / 3))


# Nesting deeper than this is charged per extra level (see _estimate_value);
# real chat/tool payloads nest a handful of levels, so well-formed estimates
# are unchanged.
_DEPTH_CAP = 64
_DEEP_LEVEL_TOKENS = 1
# A container that (transitively) contains itself is charged this flat amount
# for the cyclic reference instead of being descended into forever.
_CYCLE_TOKENS = 8


def _estimate_scalar(value) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return estimate_text_tokens(value)
    if isinstance(value, bool):
        return 1
    if isinstance(value, (int, float)):
        try:
            return estimate_text_tokens(repr(value))
        except ValueError:
            # An int with more digits than the int<->str limit: charge by
            # magnitude (~0.30103 digits per bit, 3 bytes per token).
            return max(1, math.ceil(value.bit_length() * 0.30103 / 3))
    try:
        return estimate_text_tokens(str(value))
    except Exception:
        return _CYCLE_TOKENS


def _estimate_value(value) -> int:
    """Conservative token estimate for an arbitrary JSON-ish value.

    Iterative (explicit stack), so deeply nested client content cannot raise
    RecursionError.  Containers nested beyond ``_DEPTH_CAP`` levels are
    charged ``_DEEP_LEVEL_TOKENS`` per extra level on top of their contents,
    so a deeply nested value never estimates below its shallow equivalent.
    A container already on the current path (a cycle, only constructible by
    a Python caller, not by JSON) is charged a flat ``_CYCLE_TOKENS`` and
    not descended into again; shared but acyclic substructures are counted
    in full at each occurrence, exactly as the recursive version counted
    them.  Shallow, acyclic values estimate byte-identically to before.
    """
    total = 0
    # Stack items are (value, depth, is_exit_marker).  Exit markers remove a
    # container from the current path once its children are done.
    stack = [(value, 0, False)]
    on_path = set()
    while stack:
        item, depth, is_exit = stack.pop()
        if is_exit:
            on_path.discard(id(item))
            continue
        if isinstance(item, dict):
            if id(item) in on_path:
                total += _CYCLE_TOKENS
                continue
            if depth > _DEPTH_CAP:
                total += _DEEP_LEVEL_TOKENS
            on_path.add(id(item))
            stack.append((item, depth, True))
            for k, v in item.items():
                total += estimate_text_tokens(k if isinstance(k, str)
                                              else _safe_str(k))
                stack.append((v, depth + 1, False))
        elif isinstance(item, (list, tuple)):
            if id(item) in on_path:
                total += _CYCLE_TOKENS
                continue
            if depth > _DEPTH_CAP:
                total += _DEEP_LEVEL_TOKENS
            on_path.add(id(item))
            stack.append((item, depth, True))
            for v in item:
                stack.append((v, depth + 1, False))
        else:
            total += _estimate_scalar(item)
    return total


def _safe_str(value) -> str:
    try:
        return str(value)
    except Exception:
        return ""


def _validate_token_count(name, value):
    """A token budget/reserve must be a finite, non-bool, non-negative number.

    Anything else (NaN, inf, bool, string, negative, None) raises a clear
    ValueError naming the field, instead of a raw TypeError/ValueError from
    int()/comparisons or silent coercion that could mis-decide fit.  Valid
    values are returned unchanged (int or float), preserving existing
    arithmetic for well-formed callers.
    """
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise ValueError(
            f"{name} must be a finite, non-negative number, got {value!r}")
    return value


# Message keys counted explicitly below; every other key is forwarded to
# the upstream verbatim (the router passes message dicts through, only
# wrapping tool content), so it is counted too instead of ignored.
_MESSAGE_COUNTED_KEYS = frozenset({
    "role", "name", "tool_call_id", "content", "tool_calls", "function_call",
})


def _estimate_field(key, value) -> int:
    """Estimate for one forwarded ``key: value`` pair, key name included."""
    return (estimate_text_tokens(key if isinstance(key, str)
                                 else _safe_str(key))
            + _estimate_value(value))


def estimate_message_tokens(message) -> int:
    if not isinstance(message, dict):
        return MESSAGE_OVERHEAD_TOKENS + _estimate_value(message)
    total = MESSAGE_OVERHEAD_TOKENS
    for key in ("role", "name", "tool_call_id"):
        value = message.get(key)
        # A non-string role/name/id is still forwarded; count its JSON
        # form instead of treating it as free.
        total += (estimate_text_tokens(value) if isinstance(value, str)
                  else _estimate_value(value))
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
    for key, value in message.items():
        if key not in _MESSAGE_COUNTED_KEYS:
            # e.g. reasoning_content, audio, refusal, annotations: whatever
            # a client put on the message reaches the upstream, so fit and
            # compaction decisions must charge for it.
            total += _estimate_field(key, value)
    return total


# Top-level fields counted explicitly in estimate_request_tokens.
_REQUEST_COUNTED_FIELDS = frozenset({
    "messages", "tools", "tool_choice", "response_format", "stop",
})
# Top-level fields provably not charged to the prompt, enumerated so the
# exclusion is auditable (keep in sync with router.IGNORED / prepare()):
# the router drops model/user/metadata/store/cache before forwarding and
# replaces model with the routed model; max_tokens/max_completion_tokens
# are replaced by the computed output cap, which callers already reserve
# via reserved_output.  Every other field -- temperature, seed,
# stream_options, reasoning_effort, legacy functions, logit_bias, or
# anything a future allowlist admits -- is counted, so an unrecognised
# forwarded field can never make an oversized request look like it fits.
_REQUEST_NOT_FORWARDED_FIELDS = frozenset({
    "model", "user", "metadata", "store", "cache",
    "max_tokens", "max_completion_tokens",
})


def estimate_request_tokens(body, reserved_output=0) -> int:
    """Estimated prompt tokens plus the reserved output tokens.

    Counts messages (including tool calls and tool results), tool
    definitions, and the other generation fields that reach the upstream.
    ``reserved_output`` must be a finite, non-bool, non-negative number;
    anything else raises ValueError.
    """
    reserved_output = _validate_token_count("reserved_output", reserved_output)
    if not isinstance(body, dict):
        # A malformed body is not a free request: charge for whatever was
        # actually supplied instead of reserved-output only.
        return int(reserved_output) + _estimate_value(body)
    total = int(reserved_output)
    messages = body.get("messages")
    if isinstance(messages, list):
        total += sum(estimate_message_tokens(m) for m in messages)
    elif messages is not None:
        total += _estimate_value(messages)
    if body.get("tools"):
        total += TOOLS_OVERHEAD_TOKENS + _estimate_value(body["tools"])
    for key in ("tool_choice", "response_format", "stop"):
        if body.get(key) is not None:
            total += _estimate_value(body[key])
    for key, value in body.items():
        if (key not in _REQUEST_COUNTED_FIELDS
                and key not in _REQUEST_NOT_FORWARDED_FIELDS):
            total += _estimate_field(key, value)
    return total


def is_context_length_error(status, provider_code=None, provider_message=None) -> bool:
    """True when an upstream rejection means "the prompt does not fit".

    Only 400/413/422 answers qualify, and only with a recognised provider
    code or message; every other rejection keeps its existing behaviour.
    Shapes are explicit: ``status`` must be an int (not bool/float/str) and
    the code/message must be strings; anything else simply does not match
    instead of being coerced via str().
    """
    if isinstance(status, bool) or not isinstance(status, int):
        return False
    if status not in (400, 413, 422):
        return False
    code = provider_code.strip().lower() if isinstance(provider_code, str) else ""
    if code in _CONTEXT_CODES:
        return True
    message = provider_message if isinstance(provider_message, str) else ""
    return bool(_CONTEXT_TEXT.search(message))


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
    ``budget_tokens``, ``reserved_output`` and ``overhead_tokens`` must be
    finite, non-bool, non-negative numbers; anything else raises ValueError.
    """
    budget_tokens = _validate_token_count("budget_tokens", budget_tokens)
    reserved_output = _validate_token_count("reserved_output", reserved_output)
    overhead_tokens = _validate_token_count("overhead_tokens", overhead_tokens)
    if not isinstance(messages, list) or not messages:
        return None
    last_user = max((i for i, m in enumerate(messages) if _role(m) == "user"),
                    default=None)
    # Protected roles are lifted into `head` whether or not a user turn
    # exists: with no user message (continuation / tool-result retry) the
    # whole history is "before the latest turn", so system/developer
    # messages must still never land in a droppable middle turn.
    if last_user is None:
        before, tail = list(messages), []
    else:
        before, tail = messages[:last_user], list(messages[last_user:])
    head = [m for m in before if _role(m) in ("system", "developer")]
    middle = [m for m in before if _role(m) not in ("system", "developer")]
    # Turns that contain a protected role cannot occur in `middle` (those
    # messages were lifted into `head`), so every middle turn is eligible.
    turns = _turns(middle)

    def marker(removed_turns):
        return {
            "role": "system",
            "content": (f"[megacook: {removed_turns} earlier turn(s) removed "
                        "to fit the model's context]"),
        }

    def build(kept_turns, removed_turns):
        out = list(head)
        if removed_turns:
            out.append(marker(removed_turns))
        for turn in kept_turns:
            out.extend(turn)
        out.extend(tail)
        return out

    # Estimate every message exactly once and maintain a running total.
    # Re-estimating the whole remaining history after each dropped turn
    # made compaction quadratic in the history size -- a long client
    # history pinned a router worker on the request path.  The marker's
    # cost is computed directly (it is exactly what
    # estimate_message_tokens(marker(n)) returns: framing + role + content)
    # so the loop stays O(turns) with identical keep/drop decisions.
    protected_tokens = (sum(estimate_message_tokens(m) for m in head)
                        + sum(estimate_message_tokens(m) for m in tail))
    turn_tokens = [sum(estimate_message_tokens(m) for m in turn)
                   for turn in turns]
    kept_tokens = sum(turn_tokens)

    def fits(removed_turns):
        marker_tokens = 0
        if removed_turns:
            marker_tokens = (MESSAGE_OVERHEAD_TOKENS
                             + estimate_text_tokens("system")
                             + estimate_text_tokens(
                                 marker(removed_turns)["content"]))
        estimate = (overhead_tokens + reserved_output
                    + protected_tokens + kept_tokens + marker_tokens)
        return estimate <= budget_tokens

    first_kept = 0
    removed_turns = 0
    removed_messages = 0
    while first_kept < len(turns) and not fits(removed_turns):
        kept_tokens -= turn_tokens[first_kept]
        removed_messages += len(turns[first_kept])
        first_kept += 1
        removed_turns += 1
    if not fits(removed_turns):
        return None
    return build(turns[first_kept:], removed_turns), removed_turns, removed_messages
