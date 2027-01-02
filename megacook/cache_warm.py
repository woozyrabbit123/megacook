"""Offline cache-warm plan from request history.  Writes nothing.

megacook can replay an identical request from its response cache
(:mod:`megacook.cache`), but nothing tells the operator *which* repeated
prompts are worth warming, or how many upstream calls warming would save.
This module composes the existing pieces -- ``cache_key`` /
``cache_opt_out`` / ``normalize_request`` from cache.py, prompt history in
the shape batch.py sends (one user message per prompt), and hash-only
history in the shape store.py keeps (``task_requests.req_hash`` rows) --
into a ranked, read-only plan:

- most-repeated prompts first, identified by hash and size only;
  prompt text (and anything else from the body) is never echoed;
- each entry is ``already_cached`` or ``to_warm``;
- ``estimated_saved_calls`` is occurrences for an already-cached entry
  (every repeat would hit) and occurrences - 1 for a to-warm entry
  (the first call warms the cache, the rest are saved).  Estimates
  assume repeats land inside the cache TTL and stay eligible.

Opt-outs are respected exactly as the router respects them: a request
with ``cache: false`` or a no-store/no-cache/bypass header is never
planned and its occurrences never inflate a repeat count.  Anonymous
requests are likewise excluded -- the router never caches them, so
warming them would save nothing.  (Note batch.py's client sends no
agent header today, so batch prompts only become cacheable once they
run under a named agent lane; the plan's ``agent`` is that lane, and
``already_cached`` is only meaningful when agent/trust/gate match the
lane the router actually used.)

The planner is pure: no files, no network, no mutation of the history
or of a live ``ResponseCache`` (it peeks at live keys without counting
a hit/miss or disturbing LRU order).  Malformed or oversized history
entries are skipped and counted, never fatal; bad planner parameters
fail closed with ``ValueError``.
"""
from __future__ import annotations

import json
import math
import re

from .cache import cache_key, cache_opt_out, normalize_request

__all__ = ["plan_cache_warm", "format_plan", "batch_history",
           "store_hash_history", "MAX_HISTORY", "MAX_COUNT",
           "MAX_PROMPT_BYTES"]

MAX_HISTORY = 100_000        # entries scanned per plan (batch MAX_RECORDS)
MAX_COUNT = 1_000_000        # aggregated occurrences per history entry
MAX_PROMPT_BYTES = 2_000_000  # normalised request size (batch MAX_PROMPT_CHARS)
MAX_LIMIT = 1_000
_MAX_DEPTH = 100             # batch MAX_RECORD_DEPTH
_MAX_NODES = 100_000
_MAX_LABEL_CHARS = 512
_HASH_RE = re.compile(r"[0-9a-fA-F]{8,128}")
_HASH_FIELDS = ("cache_key", "req_hash", "prompt_hash", "hash")


def _bounded_param(name, value, lo, hi):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer between {lo} and {hi}")
    return value


def _label(name, value, *, allow_empty=False, max_chars=_MAX_LABEL_CHARS):
    if not isinstance(value, str) or len(value) > max_chars \
            or (not allow_empty and not value.strip()):
        raise ValueError(f"{name} must be a short string")
    return value


def _valid_count(value):
    return not isinstance(value, bool) and isinstance(value, int) \
        and 1 <= value <= MAX_COUNT


def _approx_chars(root):
    """Rough size of a JSON-shaped value, or None if malformed/oversized.

    Iterative with depth/node caps so cyclic or deeply nested hostile
    bodies are rejected before any serialisation duplicates them.
    """
    total, nodes = 0, 0
    stack = [(root, 0)]
    while stack:
        value, depth = stack.pop()
        nodes += 1
        if nodes > _MAX_NODES or depth > _MAX_DEPTH:
            return None
        if isinstance(value, str):
            total += len(value)
        elif isinstance(value, dict):
            if len(value) > _MAX_NODES:
                return None
            for key, item in value.items():
                if not isinstance(key, str):
                    return None
                total += len(key)
                stack.append((item, depth + 1))
        elif isinstance(value, (list, tuple)):
            if len(value) > _MAX_NODES or len(stack) + len(value) > _MAX_NODES:
                return None
            stack.extend((item, depth + 1) for item in value)
        elif value is None or isinstance(value, (bool, int, float)):
            total += 8
        else:
            return None
        if total > MAX_PROMPT_BYTES:
            return None
    return total


def _body_identity(body, agent, trust, gate):
    """(cache_key, normalised_bytes) for a request body, or None."""
    if not isinstance(body, dict):
        return None
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    model = body.get("model", "auto")
    if not isinstance(model, str) or not model.strip() \
            or len(model) > _MAX_LABEL_CHARS:
        return None
    normalised = normalize_request(body)
    if _approx_chars(normalised) is None:
        return None
    try:
        blob = json.dumps(normalised, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError):
        return None
    if len(blob) > MAX_PROMPT_BYTES:
        return None
    return cache_key(body, agent, trust, gate), len(blob)


def _live_cache_keys(cache):
    """Unexpired keys of a ResponseCache, without mutating it.

    ``ResponseCache.get`` would count hits/misses, reorder the LRU and
    delete expired entries; a plan must do none of that, so peek at the
    item table under its lock instead.
    """
    items = getattr(cache, "_items", None)
    lock = getattr(cache, "_lock", None)
    clock = getattr(cache, "clock", None)
    if not isinstance(items, dict) or lock is None or not callable(clock):
        raise TypeError("cache must be a megacook ResponseCache")
    try:
        now = clock()
    except Exception:  # noqa: BLE001 - a broken clock means nothing is live
        return set()
    if isinstance(now, bool) or not isinstance(now, (int, float)) \
            or not math.isfinite(now):
        return set()
    with lock:
        snapshot = list(items.items())
    live = set()
    for key, item in snapshot:
        if not isinstance(key, str) or not isinstance(item, tuple) \
                or not item:
            continue
        expires = item[0]
        if isinstance(expires, bool) \
                or not isinstance(expires, (int, float)) \
                or not math.isfinite(expires):
            continue
        if expires > now:
            live.add(key.lower())
    return live


def _supplied_cached_keys(cached_keys):
    if cached_keys is None:
        return set(), 0, False
    if isinstance(cached_keys, (str, bytes, dict)):
        raise ValueError("cached_keys must be an iterable of hash strings")
    keys, invalid, truncated = set(), 0, False
    for index, key in enumerate(cached_keys):
        if index >= MAX_HISTORY:
            truncated = True
            break
        if isinstance(key, str) and _HASH_RE.fullmatch(key.strip()):
            keys.add(key.strip().lower())
        else:
            invalid += 1
    return keys, invalid, truncated


def _entry_parts(entry, defaults):
    """Normalise one history entry.

    Returns ("body", body, count, agent, trust, gate, headers),
    ("hash", kind, hash, count, size_bytes_or_None, headers, opted_out),
    or None when malformed.  Opt-out/anonymous handling is the caller's.
    """
    agent, trust, gate, model = defaults
    if isinstance(entry, str):
        body = {"model": model,
                "messages": [{"role": "user", "content": entry}]}
        return ("body", body, 1, agent, trust, gate, None)
    if isinstance(entry, (list, tuple)):
        if len(entry) != 2 or not isinstance(entry[0], str) \
                or not _HASH_RE.fullmatch(entry[0].strip()) \
                or not _valid_count(entry[1]):
            return None
        return ("hash", "req_hash", entry[0].strip().lower(), entry[1],
                None, None, False)
    if not isinstance(entry, dict):
        return None
    count = entry.get("count", entry.get("repeats", 1))
    if not _valid_count(count):
        return None
    headers = entry.get("headers")
    if headers is not None and not isinstance(headers, dict):
        return None
    if isinstance(headers, dict) and (len(headers) > 100 or any(
            not isinstance(k, str) or not isinstance(v, str)
            for k, v in headers.items()) or sum(
            len(k) + len(v) for k, v in headers.items()) > 8192):
        return None
    for name in ("agent", "trust", "gate"):
        value = entry.get(name)
        if value is not None and (not isinstance(value, str)
                                  or len(value) > 8192):
            return None
    agent = entry.get("agent", agent)
    trust = entry.get("trust", trust)
    gate = entry.get("gate", gate)
    if "body" in entry:
        return ("body", entry["body"], count, agent, trust, gate, headers)
    if "prompt" in entry:
        prompt = entry["prompt"]
        entry_model = entry.get("model", model)
        if not isinstance(prompt, str) or not isinstance(entry_model, str) \
                or not entry_model.strip() \
                or len(entry_model) > _MAX_LABEL_CHARS:
            return None
        body = {"model": entry_model,
                "messages": [{"role": "user", "content": prompt}]}
        return ("body", body, count, agent, trust, gate, headers)
    hash_field = next((f for f in _HASH_FIELDS if f in entry), None)
    if hash_field is not None:
        value = entry[hash_field]
        if not isinstance(value, str) or not _HASH_RE.fullmatch(value.strip()):
            return None
        size = entry.get("prompt_bytes", entry.get("size_bytes"))
        if size is not None and (isinstance(size, bool)
                                 or not isinstance(size, int)
                                 or not 0 <= size <= MAX_PROMPT_BYTES):
            return None
        kind = "cache_key" if hash_field == "cache_key" else "req_hash"
        opted_out = entry.get("cache") is False \
            or cache_opt_out({}, headers)
        return ("hash", kind, value.strip().lower(), count, size,
                headers, opted_out)
    if "messages" in entry:
        return ("body", entry, count, agent, trust, gate, headers)
    return None


def plan_cache_warm(history, *, cached_keys=None, cache=None,
                    agent="batch", trust="public", gate="", model="auto",
                    limit=20, min_repeats=2, max_history=MAX_HISTORY):
    """Rank repeated prompts from ``history`` into a cache-warm plan.

    ``history`` is an iterable of: prompt strings (batch shape), request
    body dicts, ``{"body"|"prompt": ..., "count": n, "headers": {...},
    "agent"/"trust"/"gate": ...}`` wrappers, or hash-only records
    ``{"req_hash"|"cache_key": hex, "count": n}`` / ``(hash, count)``
    (store shape).  ``cached_keys`` and/or a live ``cache``
    (ResponseCache) mark entries already cached.  Returns a plain dict;
    see the module docstring for the estimate semantics.  Writes nothing.
    """
    if isinstance(history, (str, bytes, dict)) or history is None:
        raise ValueError("history must be an iterable of history entries")
    agent = _label("agent", agent, allow_empty=True, max_chars=8192).strip()
    trust = _label("trust", trust, allow_empty=True, max_chars=8192)
    gate = _label("gate", gate, allow_empty=True, max_chars=8192)
    model = _label("model", model)
    limit = _bounded_param("limit", limit, 1, MAX_LIMIT)
    min_repeats = _bounded_param("min_repeats", min_repeats, 1, MAX_COUNT)
    max_history = _bounded_param("max_history", max_history, 0, MAX_HISTORY)
    supplied, invalid_cached, cached_truncated = \
        _supplied_cached_keys(cached_keys)
    live = _live_cache_keys(cache) if cache is not None else set()

    totals = {"entries_seen": 0, "entries_skipped": 0, "occurrences": 0,
              "opted_out_occurrences": 0, "uncacheable_occurrences": 0,
              "invalid_cached_keys": invalid_cached, "truncated": False,
              "cached_keys_truncated": cached_truncated}
    groups = {}  # (kind, hash) -> [occurrences, prompt_bytes_or_None]
    defaults = (agent, trust, gate, model)
    for entry in history:
        if totals["entries_seen"] >= max_history:
            totals["truncated"] = True
            break
        totals["entries_seen"] += 1
        parts = _entry_parts(entry, defaults)
        if parts is None:
            totals["entries_skipped"] += 1
            continue
        if parts[0] == "hash":
            _, kind, digest, count, size, _headers, opted_out = parts
            if opted_out:
                totals["opted_out_occurrences"] += count
                continue
        else:
            _, body, count, entry_agent, entry_trust, entry_gate, \
                headers = parts
            if isinstance(body, dict) and cache_opt_out(body, headers):
                totals["opted_out_occurrences"] += count
                continue
            entry_agent = entry_agent.strip()
            if not entry_agent or entry_agent == "anonymous":
                totals["uncacheable_occurrences"] += count
                continue
            identity = _body_identity(body, entry_agent, entry_trust,
                                      entry_gate)
            if identity is None:
                totals["entries_skipped"] += 1
                continue
            kind, (digest, size) = "cache_key", identity
        totals["occurrences"] += count
        slot = groups.setdefault((kind, digest), [0, None])
        slot[0] += count
        if size is not None:
            slot[1] = size if slot[1] is None else max(slot[1], size)

    ranked = []
    below_distinct = below_occurrences = 0
    for (kind, digest), (occurrences, size) in groups.items():
        if occurrences < min_repeats:
            below_distinct += 1
            below_occurrences += occurrences
            continue
        # A live cache's keys are cache_keys; they must never mark a
        # store req_hash already-cached by coincidence.
        already = digest in supplied or (kind == "cache_key"
                                         and digest in live)
        ranked.append({
            "hash": digest, "hash_kind": kind, "occurrences": occurrences,
            "status": "already_cached" if already else "to_warm",
            "estimated_saved_calls": occurrences if already
            else occurrences - 1,
            "prompt_bytes": size,
        })
    ranked.sort(key=lambda e: (-e["occurrences"],
                               -e["estimated_saved_calls"], e["hash"],
                               e["hash_kind"]))
    totals.update({
        "distinct": len(groups), "qualifying": len(ranked),
        "already_cached": sum(e["status"] == "already_cached"
                              for e in ranked),
        "to_warm": sum(e["status"] == "to_warm" for e in ranked),
        "warm_calls": sum(e["status"] == "to_warm" for e in ranked),
        "estimated_saved_calls": sum(e["estimated_saved_calls"]
                                     for e in ranked),
        "distinct_below_threshold": below_distinct,
        "occurrences_below_threshold": below_occurrences,
    })
    entries = [{"rank": rank, **entry}
               for rank, entry in enumerate(ranked[:limit], 1)]
    return {"agent": agent, "trust": trust, "gate_set": bool(gate),
            "min_repeats": min_repeats, "entries": entries,
            "totals": totals,
            "note": "estimates assume repeats land inside the cache TTL "
                    "under this agent/trust/gate lane; anonymous and "
                    "opted-out requests are never cached"}


def format_plan(plan) -> str:
    """Render a plan as hash/size/count lines only -- never prompt text."""
    if not isinstance(plan, dict) or not isinstance(plan.get("entries"), list) \
            or not isinstance(plan.get("totals"), dict):
        raise ValueError("plan must be a plan_cache_warm result")
    totals = plan["totals"]
    lines = [f"cache-warm plan: {totals.get('qualifying', 0)} qualifying, "
             f"{totals.get('already_cached', 0)} already cached, "
             f"{totals.get('to_warm', 0)} to warm, "
             f"estimated saved calls "
             f"{totals.get('estimated_saved_calls', 0)}"]
    for entry in plan["entries"]:
        if not isinstance(entry, dict) \
                or not isinstance(entry.get("hash"), str) \
                or entry.get("status") not in ("already_cached", "to_warm") \
                or any(isinstance(entry.get(f), bool)
                       or not isinstance(entry.get(f), int)
                       for f in ("rank", "occurrences",
                                 "estimated_saved_calls")) \
                or not (entry.get("prompt_bytes") is None
                        or (isinstance(entry.get("prompt_bytes"), int)
                            and not isinstance(entry.get("prompt_bytes"),
                                               bool))):
            raise ValueError("plan entries must be plan_cache_warm entries")
        size = entry.get("prompt_bytes")
        lines.append(
            f"#{entry.get('rank')} {entry['hash'][:16]} "
            f"{entry.get('status')} occurrences={entry.get('occurrences')} "
            f"saved={entry.get('estimated_saved_calls')} "
            f"prompt_bytes={size if size is not None else 'unknown'}")
    return "\n".join(lines) + "\n"


def batch_history(prompts, model="auto") -> list:
    """Shape batch.py prompts (one user message each) as plan history."""
    if isinstance(prompts, (str, bytes, dict)) or prompts is None:
        raise ValueError("prompts must be an iterable of prompt strings")
    model = _label("model", model)
    out = []
    for prompt in prompts:
        if len(out) >= MAX_HISTORY:
            raise ValueError(f"over {MAX_HISTORY} prompts; refusing")
        if not isinstance(prompt, str):
            raise ValueError("prompts must be strings")
        out.append({"prompt": prompt, "model": model})
    return out


def store_hash_history(rows) -> list:
    """Shape store.py task_requests rows as hash-only plan history.

    Accepts ``{"req_hash": hex, "count": n}`` dicts and ``(hash, count)``
    pairs -- the aggregated form of the rows ``record_task_request``
    writes and ``task_identical`` counts.
    """
    if isinstance(rows, (str, bytes, dict)) or rows is None:
        raise ValueError("rows must be an iterable of hash rows")
    out = []
    for row in rows:
        if len(out) >= MAX_HISTORY:
            raise ValueError(f"over {MAX_HISTORY} rows; refusing")
        if isinstance(row, (list, tuple)) and len(row) == 2:
            digest, count, field = row[0], row[1], "req_hash"
        elif isinstance(row, dict):
            field = next((f for f in _HASH_FIELDS if f in row), None)
            if field is None:
                raise ValueError("hash row needs a req_hash/cache_key field")
            digest, count = row[field], row.get("count", row.get("repeats", 1))
        else:
            raise ValueError("hash rows must be dicts or (hash, count) pairs")
        if not isinstance(digest, str) \
                or not _HASH_RE.fullmatch(digest.strip()) \
                or not _valid_count(count):
            raise ValueError("hash row has a malformed hash or count")
        out.append({field: digest.strip().lower(), "count": count})
    return out
