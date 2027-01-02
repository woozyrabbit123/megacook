"""Offline context + cache planner.

Composes :mod:`megacook.context` (token estimation / compaction) and
:mod:`megacook.cache` (cache-key derivation / opt-out) into one read-only
plan for a request, or a batch of requests, *before* anything is sent:

* does the request fit a model's ``context_tokens`` (with output reserved)?
* if not, could compaction make it fit, and what would it drop?
* what is the stable-prefix cache key (model + tools + leading
  system/developer messages, or an explicit prefix length)?
* across a batch, which requests would be exact response-cache hits,
  which would hit the shared stable prefix, and how many prompt tokens
  would that save?

The planner writes nothing, sends nothing, and never echoes prompt text:
plans contain only counts, ratios, classifications and SHA-256 keys.
Malformed input raises ``ValueError`` with a generic message that names
the field, never its contents.
"""
from __future__ import annotations

import math

from .cache import KEY_FIELDS, cache_key, cache_opt_out
from .context import (
    MAX_TOKEN_COUNT,
    compact_messages,
    estimate_message_tokens,
    estimate_request_tokens,
)

__all__ = ["plan_context_cache", "plan_context_cache_batch"]

# Bounds that keep planning itself cheap however hostile the input is.
# A legitimate request is far below all of them (16M chars is ~5M tokens).
MAX_MESSAGES = 100_000
MAX_BATCH_REQUESTS = 10_000
MAX_TOTAL_CHARS = 16_777_216
MAX_NODES = 1_000_000
MAX_DEPTH = 64
MAX_LABEL_CHARS = 256


def _token_count(name, value, *, minimum):
    """A whole, finite, non-bool token count in [minimum, MAX_TOKEN_COUNT]."""
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or (isinstance(value, float)
                and (not math.isfinite(value) or not value.is_integer()))
            or value < minimum or value > MAX_TOKEN_COUNT):
        raise ValueError(f"{name} must be a whole number of tokens "
                         f"between {minimum} and {MAX_TOKEN_COUNT}")
    return int(value)


def _label(name, value):
    if not isinstance(value, str) or len(value) > MAX_LABEL_CHARS:
        raise ValueError(f"{name} must be a string of at most "
                         f"{MAX_LABEL_CHARS} characters")
    _check_text(value)
    return value


def _check_text(text):
    # Lone surrogates (from a client's "\ud800" JSON escape) cannot be
    # UTF-8 encoded for hashing; reject instead of crashing in cache_key.
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("request text must be valid Unicode") from None


def _validate_jsonish(value, state=None):
    """Reject anything cache_key could not hash faithfully.

    Iterative, so deep nesting cannot raise RecursionError.  Only the
    shapes JSON itself produces are allowed (plus tuples, which JSON
    renders as arrays); floats must be finite, ints bounded, dict keys
    strings, and cycles, total size and depth are all capped.
    """
    # Cumulative across fields, so splitting a huge payload over many
    # KEY_FIELDS cannot multiply the bound.
    if state is None:
        state = {"nodes": 0, "chars": 0}
    nodes = state["nodes"]
    chars = state["chars"]
    on_path = set()
    stack = [(value, 0, False)]
    while stack:
        item, depth, is_exit = stack.pop()
        if is_exit:
            on_path.discard(id(item))
            continue
        nodes += 1
        if nodes > MAX_NODES or depth > MAX_DEPTH:
            raise ValueError("request is too large or nested too deeply")
        if item is None or isinstance(item, bool):
            continue
        if isinstance(item, str):
            chars += len(item)
            if chars > MAX_TOTAL_CHARS:
                raise ValueError("request text is too large")
            _check_text(item)
        elif isinstance(item, int):
            if item.bit_length() > 4096:
                raise ValueError("request contains an out-of-range number")
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("request contains a non-finite number")
        elif isinstance(item, dict):
            if id(item) in on_path:
                raise ValueError("request contains a cyclic structure")
            on_path.add(id(item))
            stack.append((item, depth, True))
            for key, sub in item.items():
                if not isinstance(key, str):
                    raise ValueError("request object keys must be strings")
                chars += len(key)
                if chars > MAX_TOTAL_CHARS:
                    raise ValueError("request text is too large")
                _check_text(key)
                stack.append((sub, depth + 1, False))
        elif isinstance(item, (list, tuple)):
            if id(item) in on_path:
                raise ValueError("request contains a cyclic structure")
            on_path.add(id(item))
            stack.append((item, depth, True))
            for sub in item:
                stack.append((sub, depth + 1, False))
        else:
            raise ValueError("request contains a value that is not JSON data")
    state["nodes"] = nodes
    state["chars"] = chars


def _normalise_request(request):
    """Return (body, messages) without mutating the caller's data."""
    if isinstance(request, (list, tuple)):
        body = {"messages": list(request)}
    elif isinstance(request, dict):
        body = dict(request)
        messages = body.get("messages")
        if not isinstance(messages, (list, tuple)):
            raise ValueError("request must contain a messages list")
        body["messages"] = list(messages)
    else:
        raise ValueError("request must be a dict or a list of messages")
    messages = body["messages"]
    if len(messages) > MAX_MESSAGES:
        raise ValueError(f"request has more than {MAX_MESSAGES} messages")
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role = message.get("role")
        if not isinstance(role, str) or not role or len(role) > MAX_LABEL_CHARS:
            raise ValueError("each message must have a role string")
    # Validate exactly the fields that reach the cache key / estimator;
    # unrelated extra fields are ignored and never echoed.
    state = {"nodes": 0, "chars": 0}
    for key in KEY_FIELDS:
        if key in body:
            _validate_jsonish(body[key], state)
    return body, messages


def _prefix_length(messages, prefix_message_count):
    if prefix_message_count is not None:
        if (isinstance(prefix_message_count, bool)
                or not isinstance(prefix_message_count, int)
                or not 0 <= prefix_message_count <= len(messages)):
            raise ValueError("prefix_message_count must be an integer "
                             "between 0 and the number of messages")
        return prefix_message_count
    count = 0
    for message in messages:
        if message.get("role") in ("system", "developer"):
            count += 1
        else:
            break
    return count


def plan_context_cache(request, *, context_tokens, reserved_output=0,
                       agent="", trust="public", gate="", headers=None,
                       prefix_message_count=None, min_prefix_tokens=1):
    """Plan one request against a model's context limit.  Read-only.

    ``request`` is a chat-completion body dict (or a bare messages list).
    Returns a JSON-serialisable dict of counts, fit/compaction verdicts
    and cache keys -- never prompt text.
    """
    context_tokens = _token_count("context_tokens", context_tokens, minimum=1)
    reserved_output = _token_count("reserved_output", reserved_output, minimum=0)
    min_prefix_tokens = _token_count("min_prefix_tokens", min_prefix_tokens,
                                     minimum=0)
    agent = _label("agent", agent)
    trust = _label("trust", trust)
    gate = _label("gate", gate)
    if headers is not None:
        if not hasattr(headers, "items"):
            raise ValueError("headers must be a mapping or None")
        for count, (key, value) in enumerate(headers.items()):
            if count >= 64:
                raise ValueError("too many headers")
            if not isinstance(key, str) or not isinstance(value, str) \
                    or len(key) > MAX_LABEL_CHARS or len(value) > 8192:
                raise ValueError("headers must map strings to strings")

    body, messages = _normalise_request(request)
    prefix_len = _prefix_length(messages, prefix_message_count)
    prefix_messages = messages[:prefix_len]

    prompt_tokens = estimate_request_tokens(body)
    message_tokens = sum(estimate_message_tokens(m) for m in messages)
    overhead_tokens = max(0, prompt_tokens - message_tokens)
    total_tokens = prompt_tokens + reserved_output
    fits = total_tokens <= context_tokens

    # Stable prefix: model + tools/tool_choice + prefix messages, hashed
    # through the same cache_key (agent/trust/gate isolation included).
    prefix_body = {"messages": prefix_messages}
    for key in ("model", "tools", "tool_choice"):
        if key in body:
            prefix_body[key] = body[key]
    prefix_tokens = min(prompt_tokens, estimate_request_tokens(prefix_body))
    prefix_key = cache_key(prefix_body, agent, trust, gate)
    full_cache_key = cache_key(body, agent, trust, gate)

    compaction_needed = not fits
    compaction_possible = True
    removed_turns = 0
    removed_messages = 0
    compacted_prompt_tokens = prompt_tokens
    prefix_preserved = True
    if compaction_needed:
        result = compact_messages(messages, context_tokens,
                                  reserved_output=reserved_output,
                                  overhead_tokens=overhead_tokens)
        if result is None:
            compaction_possible = False
            removed_turns = None
            removed_messages = None
            compacted_prompt_tokens = None
            prefix_preserved = False
        else:
            compacted, removed_turns, removed_messages = result
            compacted_prompt_tokens = overhead_tokens + sum(
                estimate_message_tokens(m) for m in compacted)
            # compact_messages reuses the original dict objects, so
            # identity proves the prefix survived untouched (and cannot
            # be fooled by a hostile __eq__).
            prefix_preserved = (
                len(compacted) >= prefix_len
                and all(compacted[i] is prefix_messages[i]
                        for i in range(prefix_len)))
    effective_prompt_tokens = (
        compacted_prompt_tokens if compaction_needed and compaction_possible
        else prompt_tokens)

    opted_out = cache_opt_out(body, headers)
    cache_eligible = not opted_out and (fits or compaction_possible)
    prefix_cacheable = bool(
        cache_eligible and prefix_preserved and prefix_tokens > 0
        and prefix_tokens >= min_prefix_tokens)

    return {
        "message_count": len(messages),
        "prefix_message_count": prefix_len,
        "context_tokens": context_tokens,
        "reserved_output_tokens": reserved_output,
        "prompt_tokens": prompt_tokens,
        "total_tokens": total_tokens,
        "fits": fits,
        "headroom_tokens": context_tokens - total_tokens,
        "utilization": round(total_tokens / context_tokens, 6),
        "compaction_needed": compaction_needed,
        "compaction_possible": compaction_possible,
        "compaction_removed_turns": removed_turns,
        "compaction_removed_messages": removed_messages,
        "compacted_prompt_tokens": compacted_prompt_tokens,
        "effective_prompt_tokens": effective_prompt_tokens,
        "prefix_tokens": prefix_tokens,
        "prefix_fraction": (round(prefix_tokens / prompt_tokens, 6)
                            if prompt_tokens else 0.0),
        "prefix_key": prefix_key,
        "full_cache_key": full_cache_key,
        "cache_opt_out": opted_out,
        "cache_eligible": cache_eligible,
        "prefix_cacheable": prefix_cacheable,
        "prefix_preserved_by_compaction": prefix_preserved,
        "min_prefix_tokens": min_prefix_tokens,
        "potential_saving_if_prefix_hit_tokens": (
            min(prefix_tokens, effective_prompt_tokens)
            if prefix_cacheable else 0),
        "potential_saving_if_exact_hit_tokens": (
            effective_prompt_tokens if cache_eligible and fits else 0),
    }


def plan_context_cache_batch(requests, *, context_tokens, reserved_output=0,
                             agent="", trust="public", gate="", headers=None,
                             prefix_message_count=None, min_prefix_tokens=1):
    """Plan a batch and estimate cache-hit grouping and token savings.

    Requests are considered in order: the first eligible request warms
    its exact key and (if cacheable) its stable prefix; a later identical
    request is an ``exact_hit`` saving its whole prompt, a later request
    sharing only the prefix is a ``prefix_hit`` saving the prefix tokens.
    Opted-out and unfit requests neither hit nor warm the cache, so the
    estimate never double-counts or credits a request that cannot run.
    """
    if not isinstance(requests, (list, tuple)):
        raise ValueError("requests must be a list of requests")
    if len(requests) > MAX_BATCH_REQUESTS:
        raise ValueError(f"batch has more than {MAX_BATCH_REQUESTS} requests")

    plans = []
    for index, request in enumerate(requests):
        try:
            plan = plan_context_cache(
                request, context_tokens=context_tokens,
                reserved_output=reserved_output, agent=agent, trust=trust,
                gate=gate, headers=headers,
                prefix_message_count=prefix_message_count,
                min_prefix_tokens=min_prefix_tokens)
        except ValueError as exc:
            raise ValueError(f"requests[{index}] is invalid: {exc}") from None
        plan = {"index": index, **plan}
        plans.append(plan)

    seen_full = set()
    seen_prefix = set()
    groups = {}
    counts = {"miss": 0, "exact_hit": 0, "prefix_hit": 0,
              "opt_out": 0, "unfit": 0}
    for plan in plans:
        if plan["cache_opt_out"]:
            classification, saved = "opt_out", 0
        elif not plan["cache_eligible"]:
            classification, saved = "unfit", 0
        elif plan["fits"] and plan["full_cache_key"] in seen_full:
            classification = "exact_hit"
            saved = plan["effective_prompt_tokens"]
        elif plan["prefix_cacheable"] and plan["prefix_key"] in seen_prefix:
            classification = "prefix_hit"
            saved = min(plan["prefix_tokens"], plan["effective_prompt_tokens"])
        else:
            classification, saved = "miss", 0
        plan["classification"] = classification
        plan["expected_cache_hit"] = classification in ("exact_hit", "prefix_hit")
        plan["saved_tokens"] = saved
        counts[classification] += 1

        if classification in ("opt_out", "unfit"):
            continue
        if plan["fits"]:
            seen_full.add(plan["full_cache_key"])
        if plan["prefix_cacheable"]:
            seen_prefix.add(plan["prefix_key"])
            group = groups.setdefault(plan["prefix_key"], {
                "prefix_key": plan["prefix_key"],
                "prefix_tokens": plan["prefix_tokens"],
                "request_indexes": [],
                "expected_hits": 0,
                "saved_tokens": 0,
            })
            group["request_indexes"].append(plan["index"])
            if plan["expected_cache_hit"]:
                group["expected_hits"] += 1
            group["saved_tokens"] += saved

    effective_total = sum(p["effective_prompt_tokens"] for p in plans)
    saved_total = sum(p["saved_tokens"] for p in plans)
    prefix_groups = sorted(groups.values(),
                           key=lambda g: g["request_indexes"][0])
    return {
        "request_count": len(plans),
        "requests": plans,
        "prompt_tokens": sum(p["prompt_tokens"] for p in plans),
        "effective_prompt_tokens": effective_total,
        "saved_tokens": saved_total,
        "saved_fraction": (round(saved_total / effective_total, 6)
                           if effective_total else 0.0),
        "misses": counts["miss"],
        "expected_exact_hits": counts["exact_hit"],
        "expected_prefix_hits": counts["prefix_hit"],
        "opt_outs": counts["opt_out"],
        "unfit": counts["unfit"],
        "unique_prefixes": len(prefix_groups),
        "prefix_groups": prefix_groups,
    }
