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
# Largest token count a budget/reserve/overhead may declare: int64 max,
# matching router.MAX_TOKENS for usage counts.  Anything larger is a config
# or client error, not a context window, and is refused (see
# _validate_token_count) instead of overflowing float conversion downstream.
MAX_TOKEN_COUNT = 2 ** 63 - 1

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
    """A token budget/reserve must be a finite, non-bool, non-negative number
    no larger than ``MAX_TOKEN_COUNT``.

    Anything else (NaN, inf, bool, string, negative, None, or a huge int /
    float past the cap) raises a clear ValueError naming the field, instead
    of a raw TypeError/OverflowError from int()/float conversion or silent
    coercion that could mis-decide fit.  Valid values are returned unchanged
    (int or float), preserving existing arithmetic for well-formed callers.
    """
    # Bound before any float conversion: math.isfinite(10**400) raises
    # OverflowError, while int/float comparison against the cap is exact and
    # rejects huge ints cleanly.  Only floats need the isfinite check.
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or (isinstance(value, float) and not math.isfinite(value))
            or value < 0 or value > MAX_TOKEN_COUNT):
        raise ValueError(
            f"{name} must be a finite, non-negative number no larger than "
            f"{MAX_TOKEN_COUNT}, got {_safe_repr(value)}")
    return value


def _safe_repr(value) -> str:
    """repr() that cannot itself raise or flood the message.

    An int past the int<->str digit limit makes repr() raise ValueError;
    describe it by magnitude instead, so the validator's own error is the
    one the caller sees.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        digits = value.bit_length()
        if digits > 200:
            return f"<int with {digits} bits>"
    try:
        shown = repr(value)
    except Exception:
        return f"<{type(value).__name__}>"
    return shown if len(shown) <= 80 else shown[:77] + "..."


# Message keys already counted explicitly in estimate_message_tokens.
_COUNTED_MESSAGE_KEYS = frozenset({
    "role", "name", "tool_call_id", "content", "tool_calls", "function_call",
})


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
    # Message dicts are forwarded upstream verbatim (only request-level
    # fields are allowlisted), so any other field a client resends in its
    # history -- reasoning_content, audio, annotations, ... -- also
    # consumes the model's context window.  Count it (key and value, via
    # the same bounded/cycle-safe estimator) instead of treating it as
    # free, or fit and compaction decisions are made on a fiction.
    # Messages without extra fields estimate exactly as before.
    for key, value in message.items():
        if key in _COUNTED_MESSAGE_KEYS:
            continue
        total += estimate_text_tokens(key if isinstance(key, str)
                                      else _safe_str(key))
        total += _estimate_value(value)
    return total


def estimate_request_tokens(body, reserved_output=0) -> int:
    """Estimated prompt tokens plus the reserved output tokens.

    Counts messages (including tool calls and tool results), tool
    definitions, and the other generation fields that reach the upstream.
    ``reserved_output`` must be a finite, non-bool, non-negative number
    no larger than ``MAX_TOKEN_COUNT``; anything else raises ValueError.
    """
    reserved_output = _validate_token_count("reserved_output", reserved_output)
    if not isinstance(body, dict):
        return int(reserved_output)
    total = int(reserved_output)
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
    finite, non-bool, non-negative numbers no larger than
    ``MAX_TOKEN_COUNT``; anything else raises ValueError.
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


# ---------------------------------------------------------------------------
# Offline planning CLI: `python3 -m megacook.context plan [FILE|-]`
#
# The estimator and compactor above were internal-only: an operator could
# not ask "will this prompt/request fit a model's declared context_tokens
# window, and how much must go?" without sending it and learning from a
# 413.  `plan` answers locally -- no network, no spend, nothing sent --
# using exactly the router's estimator, so the verdict matches routing.
# Exit codes: 0 fits (or no --limit given), 1 overflow, 2 bad input/usage.
# ---------------------------------------------------------------------------

# Bounded like the router's upstream-body cap; a plan never needs more.
MAX_PLAN_INPUT_BYTES = 16 * 1024 * 1024

_REQUEST_KEYS = ("messages", "tools", "tool_choice", "response_format", "stop")


def _classify_input(text, input_format):
    """Return (kind, body_or_messages_or_None) for decoded input text.

    ``auto``: a JSON object carrying request fields is a request body, a
    JSON list is a message list, anything else (including other JSON) is
    literal prompt text.  Explicit formats fail closed on a bad shape
    instead of silently estimating the wrong thing.
    """
    if input_format == "text":
        return "text", None
    stripped = text.strip()
    parsed = None
    if stripped[:1] in ("{", "["):
        try:
            parsed = json.loads(stripped)
        except (ValueError, RecursionError):
            # Malformed or absurdly nested JSON: auto mode falls back to
            # literal text; explicit formats fail closed below.
            parsed = None
    if input_format == "request":
        if not isinstance(parsed, dict):
            raise ValueError("input is not a JSON request object")
        return "request", parsed
    if input_format == "messages":
        if not isinstance(parsed, list):
            raise ValueError("input is not a JSON message list")
        return "messages", parsed
    if isinstance(parsed, dict) and any(k in parsed for k in _REQUEST_KEYS):
        return "request", parsed
    if isinstance(parsed, list):
        return "messages", parsed
    return "text", None


def plan_context(raw, limit=None, model=None, reserved_output=0,
                 input_format="auto"):
    """Plan one prompt/request against a context window.  Pure, offline.

    ``raw`` is bytes (strict UTF-8; anything else raises ValueError --
    fail closed, never estimate mojibake) or str.  ``limit`` is the
    model's declared ``context_tokens`` (positive int) or None for an
    estimate with no verdict.  ``model`` is an operator label echoed in
    the report (this module stays config-free; the router owns specs).
    Returns a JSON-serialisable dict; see the CLI for the field meanings.
    """
    if isinstance(raw, str):
        raw_bytes = raw.encode("utf-8", "surrogatepass")
        text = raw
    elif isinstance(raw, (bytes, bytearray)):
        raw_bytes = bytes(raw)
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"input is not valid UTF-8: {exc}") from exc
    else:
        raise ValueError(f"input must be bytes or str, got {type(raw).__name__}")
    if len(raw_bytes) > MAX_PLAN_INPUT_BYTES:
        raise ValueError(
            f"input exceeds {MAX_PLAN_INPUT_BYTES} bytes; refusing to plan")
    if input_format not in ("auto", "text", "request", "messages"):
        raise ValueError(f"unknown input format {input_format!r}")
    if limit is not None and (isinstance(limit, bool)
                              or not isinstance(limit, int) or limit <= 0):
        raise ValueError(f"limit must be a positive integer, got {limit!r}")
    reserved_output = _validate_token_count("reserved_output", reserved_output)
    if model is not None and (not isinstance(model, str) or not model
                              or len(model) > 200
                              or any(ord(c) < 32 or ord(c) == 127
                                     for c in model)):
        raise ValueError("model must be a short printable label")

    kind, parsed = _classify_input(text, input_format)
    messages = None
    overhead = 0
    if kind == "text":
        estimated = estimate_text_tokens(text)
    elif kind == "messages":
        messages = parsed
        estimated = sum(estimate_message_tokens(m) for m in messages)
    else:
        estimated = estimate_request_tokens(parsed)
        if isinstance(parsed.get("messages"), list):
            messages = parsed["messages"]
            overhead = max(0, estimated - sum(
                estimate_message_tokens(m) for m in messages))
    reserved = int(reserved_output)
    total = estimated + reserved

    plan = {
        "model": model,
        "input_kind": kind,
        "input_bytes": len(raw_bytes),
        "estimated_tokens": estimated,
        "reserved_output_tokens": reserved,
        "total_tokens": total,
        "limit_tokens": limit,
        "fits": None,
        "headroom_tokens": None,
        "overflow_tokens": None,
        "trim_tokens": None,
        "approx_trim_bytes": None,
        "compaction": None,
    }
    if limit is None:
        return plan
    overflow = max(0, total - limit)
    plan.update({
        "fits": overflow == 0,
        "headroom_tokens": limit - total,
        "overflow_tokens": overflow,
        "trim_tokens": overflow,
        # Estimator inverse (~1 token per 3 UTF-8 bytes): roughly how
        # much literal text to cut.  Only meaningful for plain text.
        "approx_trim_bytes": overflow * 3 if kind == "text" else None,
    })
    if messages is not None:
        result = compact_messages(messages, budget_tokens=limit,
                                  reserved_output=reserved,
                                  overhead_tokens=overhead)
        if result is None:
            plan["compaction"] = {"possible": False, "removed_turns": None,
                                  "removed_messages": None,
                                  "compacted_total_tokens": None}
        else:
            kept, removed_turns, removed_messages = result
            plan["compaction"] = {
                "possible": True,
                "removed_turns": removed_turns,
                "removed_messages": removed_messages,
                "compacted_total_tokens": (
                    overhead + reserved
                    + sum(estimate_message_tokens(m) for m in kept)),
            }
    return plan


def _format_plan_text(plan):
    lines = []
    if plan["model"]:
        lines.append(f"model: {plan['model']}")
    lines.append(f"input: {plan['input_kind']}, {plan['input_bytes']} bytes")
    lines.append(f"estimated prompt tokens: {plan['estimated_tokens']}")
    if plan["reserved_output_tokens"]:
        lines.append(
            f"reserved output tokens: {plan['reserved_output_tokens']}")
    lines.append(f"total tokens: {plan['total_tokens']}")
    if plan["limit_tokens"] is None:
        lines.append("no --limit given: no fit verdict")
        return "\n".join(lines)
    lines.append(f"context limit: {plan['limit_tokens']}")
    if plan["fits"]:
        lines.append(f"fits: yes ({plan['headroom_tokens']} tokens to spare)")
    else:
        lines.append(f"fits: no, overflow by {plan['overflow_tokens']} tokens")
        trim = f"trim at least {plan['trim_tokens']} tokens"
        if plan["approx_trim_bytes"] is not None:
            trim += f" (~{plan['approx_trim_bytes']} bytes of text)"
        lines.append(trim)
        comp = plan["compaction"]
        if comp is not None:
            if comp["possible"]:
                lines.append(
                    "compaction: dropping "
                    f"{comp['removed_turns']} oldest turn(s) "
                    f"({comp['removed_messages']} message(s)) fits at "
                    f"{comp['compacted_total_tokens']} tokens")
            else:
                lines.append(
                    "compaction: cannot fit; protected system/latest "
                    "content alone exceeds the limit")
    return "\n".join(lines)


def main(argv=None, stdin_bytes=None):
    """`plan` subcommand; returns the process exit code (see header)."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="megacook.context",
        description="Offline context-window planning (no network, no spend).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser(
        "plan", help="estimate tokens and check fit against a context limit")
    p.add_argument("file", nargs="?", default="-",
                   help="prompt/request file, or - for stdin (default)")
    p.add_argument("--model", help="model label, e.g. provider/model-id")
    p.add_argument("--limit", type=int, metavar="TOKENS",
                   help="declared context_tokens window to check against")
    p.add_argument("--reserved-output", type=int, default=0, metavar="TOKENS",
                   help="output tokens to reserve inside the window")
    p.add_argument("--input-format", default="auto",
                   choices=("auto", "text", "request", "messages"),
                   help="auto-detect (default), or force an interpretation")
    p.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)

    try:
        if args.file == "-":
            if stdin_bytes is not None:
                raw = stdin_bytes
            else:
                # Bounded read: one byte past the cap proves oversize
                # without buffering an unbounded stdin.
                raw = sys.stdin.buffer.read(MAX_PLAN_INPUT_BYTES + 1)
        else:
            with open(args.file, "rb") as fh:
                raw = fh.read(MAX_PLAN_INPUT_BYTES + 1)
        plan = plan_context(raw, limit=args.limit, model=args.model,
                            reserved_output=args.reserved_output,
                            input_format=args.input_format)
    except (OSError, ValueError) as exc:
        print(f"context plan: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True))
    else:
        print(_format_plan_text(plan))
    return 0 if plan["fits"] is not False else 1


if __name__ == "__main__":
    raise SystemExit(main())
