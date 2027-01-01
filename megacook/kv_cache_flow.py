"""Offline KV-cache prefix-reuse and eviction planner.

Local models (``local_models.py``) keep a KV cache in VRAM: when queued
prompts share a long prefix (system prompt, shared context), computing
that prefix once and reusing its KV entries saves both prefill time and
VRAM -- but only if the resident copy is not evicted before the reusers
run, and only if a private prefix is never reused across tenants.  The
response cache in ``cache.py`` keys whole answers; nothing planned the
prefix-level picture.  This module does, before anything runs.

It is pure and offline: plain dicts in, plain dicts out, nothing
executed, no network, no model loaded (the CLI only reads the JSON it
is handed).  Inputs are metadata only -- hashes and sizes, never
prompt text (any ``prompt``/``text`` field is ignored unread):

* prompts: ``{"id", "prefix_hash", "prefix_tokens", "size_bytes",
  "model", "tenant"/"submitter", "private"/"trust", "state",
  "created_ts"}`` -- the queued work.
* entries: ``{"prefix_hash", "size_bytes", "prefix_tokens", "model",
  "tenant"/"owner", "private"/"trust", "pinned", "live_session",
  "refcount", "session_id", "last_used_ts"/"age_seconds"}`` -- what is
  resident in VRAM now; a ``{prefix_hash: record}`` mapping also works.
* ``vram_budget_bytes``: the KV-cache VRAM budget to fit inside.
* ``live_sessions``: session ids currently live; matching entries are
  protected even without a flag on the entry itself.
* ``bytes_per_token``: optional, derives a missing ``size_bytes`` from
  ``prefix_tokens``.

The plan groups queued prompts by prefix hash, marks who reuses a
resident entry, who computes the prefix once for the group, and who
reuses that queued computation; reserves VRAM for the new prefixes;
ranks eviction candidates (duplicates first, then least-recently-used)
and names the minimal ``evict_now`` set that fits the budget; defers
leaders that cannot fit rather than evicting protected entries; and
suggests an order clustering reusers behind their leader so the prefix
is still resident when they run.  Prompts with no usable prefix hash
are ``compute_full``: their transient KV is not retained, so nothing
is reserved for them.

Safety rules, fail-closed throughout:

* Private prefixes are scoped to their tenant: never shared across
  tenants, never mixed with public entries in either direction (a
  private prompt does not reuse a public entry and vice versa), and a
  private record with no usable tenant is isolated -- it shares with
  nobody.  Ambiguous privacy flags count as private.  Tenant/model
  strings are never truncated for grouping (truncation could collide
  two tenants into one); overlong values simply do not match.
* Pinned, live-session, in-use (``refcount`` > 0) and queued-reuse
  entries are never evicted, even when they alone exceed the budget;
  the plan then reports the shortfall and defers new prefixes.
* Same hash+model+scope but disagreeing size/token metadata is a
  conflict: no reuse at all for that group, rather than guessing which
  record is right.  A leader of unknown size is deferred under a
  budget (its reservation cannot be proven to fit).  Malformed
  resident entries make ``fits`` false: their VRAM occupancy is
  unknown, so a fit cannot be proven.
* NaN/inf/bool sizes, budgets and timestamps are rejected or treated
  as unknown, never as zero/fresh.  Unknown-age entries are evicted
  only after known-old ones; future timestamps clamp to age zero.
* Output is hashes and sizes only: prompt ids, tenants, sessions,
  models and prefix hashes are emitted as truncated SHA-256
  fingerprints, and prompt text is never read, let alone echoed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time

__all__ = ["plan_kv_cache", "main"]

_MAX_ITEMS = 20_000
_MAX_INPUT_BYTES = 5_000_000
_MAX_BYTES = 10 ** 15
_MAX_TOKENS = 10 ** 9
_QUEUED_STATES = {"pending", "queued", "waiting", "ready", ""}
_PRIVATE_WORDS = {"private", "owner-only", "owner_only", "tenant", "tenant-only"}
_PUBLIC_WORDS = {"public", "shared", "open"}
_LIVE_STATES = {"live", "running", "active", "in_use", "in-use"}


def _finite(value):
    """Finite float for a real int/float, else None (bool is not a number)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _int_value(value, maximum):
    """Non-negative int <= maximum from an int/integral float, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 0 <= value <= maximum else None
    number = _finite(value)
    if number is None or number != int(number) or not 0 <= number <= maximum:
        return None
    return int(number)


def _text(value, limit=256):
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if value and len(value) <= limit else None


def _fingerprint(*parts):
    raw = "\x00".join("" if p is None else str(p) for p in parts)
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _prefix_hash(record):
    """Normalised hex prefix hash, or None.  Raw text is never a hash."""
    for field in ("prefix_hash", "hash", "prefix_id"):
        if field in record:
            value = record[field]
            break
    else:
        return None
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    if value.startswith("sha256:"):
        value = value[len("sha256:"):]
    if not 8 <= len(value) <= 128:
        return None
    if any(c not in "0123456789abcdef" for c in value):
        return None
    return value


def _first_present(record, fields):
    for field in fields:
        if field in record and record[field] is not None:
            return record[field], True
    return None, False


def _size_bytes(record, tokens, bytes_per_token):
    """Known KV size in bytes (>0), or None when unknown/invalid."""
    value, present = _first_present(
        record, ("size_bytes", "kv_bytes", "prefix_bytes", "bytes"))
    if present:
        size = _int_value(value, _MAX_BYTES)
        return size if size else None
    if tokens and bytes_per_token:
        derived = int(round(tokens * bytes_per_token))
        return derived if 0 < derived <= _MAX_BYTES else None
    return None


def _tokens(record):
    value, present = _first_present(
        record, ("prefix_tokens", "tokens", "token_count"))
    if not present:
        return None
    return _int_value(value, _MAX_TOKENS)


def _tenant(record):
    for field in ("tenant", "submitter", "agent", "owner", "user",
                  "submitted_by"):
        if field in record and record[field] is not None:
            return _text(record[field])
    return None


def _is_private(record):
    """Fail-closed: anything ambiguous counts as private."""
    for field in ("private", "cache_private"):
        if field in record:
            value = record[field]
            if value is True:
                return True
            if value is False or value is None or value == 0 or value == "":
                continue
            return True
    for field in ("trust", "visibility", "scope"):
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            word = value.strip().lower()
            if word in _PUBLIC_WORDS:
                continue
            return True  # private word or unknown: fail closed
        if value is not None and not isinstance(value, str):
            return True
    return False


def _model(record):
    """(model, usable): a present-but-unusable model blocks grouping."""
    if "model" not in record or record["model"] is None:
        return None, True
    model = _text(record["model"])
    return model, model is not None


def _scope_key(record, warnings):
    """Sharing scope: public, per-tenant private, or isolated private."""
    if not _is_private(record):
        return ("public", None)
    tenant = _tenant(record)
    if tenant is None:
        warnings.add("private_without_tenant")
        return ("isolated", None)
    return ("private", tenant)


def _protected_reason(record, live_sessions):
    """Why an entry must never be evicted, or None.  Ambiguous = protected."""
    for field in ("pinned", "pin"):
        if field in record:
            value = record[field]
            if value is True or (value not in (False, None, 0, "")):
                return "pinned"
    for field in ("live_session", "session_live", "live", "in_use"):
        if field in record:
            value = record[field]
            if value is True or (value not in (False, None, 0, "")):
                return "live_session"
    if _text(record.get("live_session_id")):
        return "live_session"
    session = _text(record.get("session_id"))
    if session is not None and session in live_sessions:
        return "live_session"
    state = record.get("state")
    if isinstance(state, str) and state.strip().lower() in _LIVE_STATES:
        return "live_session"
    if "refcount" in record and record["refcount"] is not None:
        refcount = _finite(record["refcount"])
        if refcount is None or refcount != 0:
            return "in_use"
    return None


def _age_seconds(record, now):
    ts, present = _first_present(record, ("last_used_ts", "last_used"))
    if present:
        stamp = _finite(ts)
        if stamp is not None:
            return max(0.0, now - stamp)
    age, present = _first_present(record, ("age_seconds",))
    if present:
        value = _finite(age)
        if value is not None and value >= 0:
            return value
    return None


def _queue_key(record, index):
    ts, present = _first_present(
        record, ("created_ts", "queued_ts", "submitted_ts"))
    stamp = _finite(ts) if present else None
    if stamp is None:
        return (1, 0.0, index)
    return (0, stamp, index)


def _validate_budget(value):
    if value is None:
        return None
    budget = _int_value(value, _MAX_BYTES)
    if budget is None:
        raise ValueError("vram_budget_bytes must be a finite integer >= 0")
    return budget


def _validate_bytes_per_token(value):
    if value is None:
        return None
    number = _finite(value)
    if number is None or not 0 < number <= 10 ** 9:
        raise ValueError("bytes_per_token must be a finite number > 0")
    return number


def plan_kv_cache(prompts=None, entries=None, *, vram_budget_bytes=None,
                  now=None, live_sessions=None, bytes_per_token=None):
    """Plan prefix reuse and eviction.  Pure: dicts in, dict out."""
    budget = _validate_budget(vram_budget_bytes)
    bpt = _validate_bytes_per_token(bytes_per_token)
    if now is None:
        now = time.time()
    now = _finite(now)
    if now is None:
        raise ValueError("now must be a finite number")
    if prompts is None:
        prompts = []
    if entries is None:
        entries = []
    if isinstance(entries, dict):
        entries = [dict(rec, prefix_hash=key) if isinstance(rec, dict) else rec
                   for key, rec in entries.items()]
    if not isinstance(prompts, (list, tuple)):
        raise ValueError("prompts must be a list")
    if not isinstance(entries, (list, tuple)):
        raise ValueError("entries must be a list or mapping")
    if len(prompts) > _MAX_ITEMS or len(entries) > _MAX_ITEMS:
        raise ValueError("too many prompts/entries")
    live = set()
    if live_sessions is not None:
        if not isinstance(live_sessions, (list, tuple, set)):
            raise ValueError("live_sessions must be a list")
        for item in live_sessions:
            text = _text(item)
            if text:
                live.add(text)

    warnings = set()

    # ---- parse resident entries -------------------------------------------
    parsed_entries = []
    for index, record in enumerate(entries):
        item = {"index": index, "record": record, "valid": False,
                "duplicate": False, "protected_reason": None,
                "age_seconds": None, "size_bytes": None,
                "prefix_tokens": None, "key": None, "action": "invalid"}
        if isinstance(record, dict):
            prefix = _prefix_hash(record)
            tokens = _tokens(record)
            size = _size_bytes(record, tokens, bpt)
            model, model_ok = _model(record)
            if prefix and size and model_ok:
                scope = _scope_key(record, warnings)
                item.update(
                    valid=True, size_bytes=size, prefix_tokens=tokens,
                    age_seconds=_age_seconds(record, now),
                    protected_reason=_protected_reason(record, live),
                    key=(model, prefix, scope))
        if not item["valid"]:
            warnings.add("invalid_entry")
        scope = item["key"][2] if item["key"] else (None, None)
        item["entry"] = _fingerprint(
            item["key"][0] if item["key"] else None,
            item["key"][1] if item["key"] else None,
            scope[0], scope[1], item["size_bytes"])
        item["prefix"] = (_fingerprint(item["key"][1])
                          if item["key"] else None)
        parsed_entries.append(item)

    # ---- parse queued prompts ---------------------------------------------
    parsed_prompts = []
    seen_ids = set()
    for index, record in enumerate(prompts):
        item = {"index": index, "record": record, "action": "skipped",
                "prefix": None, "size_bytes": None, "prefix_tokens": None,
                "scope": None, "key": None, "queue_key": (1, 0.0, index)}
        if not isinstance(record, dict):
            warnings.add("invalid_prompt")
            item["prompt"] = _fingerprint("invalid", index)
            parsed_prompts.append(item)
            continue
        pid = None
        for field in ("id", "job_id"):
            if field in record and record[field] is not None:
                pid = _text(record[field]) or (
                    str(record[field])
                    if isinstance(record[field], int)
                    and not isinstance(record[field], bool) else None)
                break
        item["prompt"] = _fingerprint(pid if pid else ("invalid", index))
        if pid is None:
            warnings.add("invalid_prompt")
            parsed_prompts.append(item)
            continue
        if pid in seen_ids:
            warnings.add("duplicate_prompt_id")
            parsed_prompts.append(item)
            continue
        seen_ids.add(pid)
        state = record.get("state", "")
        if not isinstance(state, str) or \
                state.strip().lower() not in _QUEUED_STATES:
            parsed_prompts.append(item)  # not queued: skipped
            continue
        item["queue_key"] = _queue_key(record, index)
        tokens = _tokens(record)
        size = _size_bytes(record, tokens, bpt)
        model, model_ok = _model(record)
        prefix = _prefix_hash(record)
        item["prefix_tokens"] = tokens
        item["size_bytes"] = size
        if not prefix or not model_ok or tokens == 0:
            item["action"] = "compute_full"
            parsed_prompts.append(item)
            continue
        scope = _scope_key(record, warnings)
        item["scope"] = scope[0]
        item["prefix"] = _fingerprint(prefix)
        # Isolated private prompts get a per-prompt key: share with nobody.
        key_scope = scope if scope[0] != "isolated" else ("isolated", pid)
        item["key"] = (model, prefix, key_scope)
        item["action"] = "grouped"
        parsed_prompts.append(item)

    # ---- group prompts by sharing key --------------------------------------
    groups = {}
    for item in parsed_prompts:
        if item["action"] == "grouped":
            groups.setdefault(item["key"], []).append(item)

    group_plans = []  # each: members, leader, resident entry, conflict, size
    for key, members in groups.items():
        members.sort(key=lambda m: m["queue_key"])
        sizes = {m["size_bytes"] for m in members if m["size_bytes"]}
        token_counts = {m["prefix_tokens"] for m in members
                        if m["prefix_tokens"]}
        conflict = len(sizes) > 1 or len(token_counts) > 1
        if conflict:
            warnings.add("metadata_conflict")
            for member in members:  # each computes alone, no resident reuse
                group_plans.append({
                    "key": key, "members": [member], "leader": member,
                    "resident": None, "conflict": True,
                    "size_bytes": member["size_bytes"],
                    "prefix_tokens": member["prefix_tokens"],
                    "admitted": False})
            continue
        size = sizes.pop() if sizes else None
        tokens = token_counts.pop() if token_counts else None
        resident = None
        candidates = [e for e in parsed_entries
                      if e["valid"] and e["key"] == key
                      and (size is None or e["size_bytes"] == size)
                      and (tokens is None or not e["prefix_tokens"]
                           or e["prefix_tokens"] == tokens)]
        if candidates:
            # Prefer an already-protected copy, then the freshest.
            candidates.sort(key=lambda e: (
                e["protected_reason"] is None,
                e["age_seconds"] is None,
                e["age_seconds"] if e["age_seconds"] is not None else 0.0,
                e["entry"]))
            resident = candidates[0]
            if resident["protected_reason"] is None:
                resident["protected_reason"] = "queued_reuse"
            if size is None:
                size = resident["size_bytes"]
            if tokens is None:
                tokens = resident["prefix_tokens"]
        if size is None:
            warnings.add("unknown_size")
        group_plans.append({
            "key": key, "members": members, "leader": members[0],
            "resident": resident, "conflict": False, "size_bytes": size,
            "prefix_tokens": tokens, "admitted": resident is not None})

    # ---- duplicates among resident entries ---------------------------------
    by_key = {}
    for item in parsed_entries:
        if item["valid"]:
            by_key.setdefault(item["key"], []).append(item)
    for same in by_key.values():
        if len(same) < 2:
            continue
        warnings.add("duplicate_entry")
        keeper = min(same, key=lambda e: (
            e["protected_reason"] is None,
            e["age_seconds"] is None,
            e["age_seconds"] if e["age_seconds"] is not None else 0.0,
            e["entry"]))
        for item in same:
            if item is not keeper:
                item["duplicate"] = True

    # ---- admission of new prefixes under the budget ------------------------
    resident_bytes = sum(e["size_bytes"] for e in parsed_entries if e["valid"])
    protected_bytes = sum(e["size_bytes"] for e in parsed_entries
                          if e["valid"] and e["protected_reason"])
    invalid_entries = sum(1 for e in parsed_entries if not e["valid"])
    leaders = [g for g in group_plans if g["resident"] is None]
    leaders.sort(key=lambda g: g["leader"]["queue_key"])
    if budget is None:
        for group in leaders:
            group["admitted"] = True
    else:
        remaining = budget - protected_bytes
        for group in leaders:
            size = group["size_bytes"]
            if size is not None and size <= remaining:
                group["admitted"] = True
                remaining -= size
            else:
                warnings.add("deferred_leader")
    admitted_new = sum(g["size_bytes"] or 0 for g in leaders if g["admitted"])

    # ---- eviction ranking ---------------------------------------------------
    candidates = [e for e in parsed_entries
                  if e["valid"] and not e["protected_reason"]]
    if any(e["age_seconds"] is None for e in candidates):
        warnings.add("unknown_age")
    candidates.sort(key=lambda e: (
        not e["duplicate"],
        e["age_seconds"] is None,
        -(e["age_seconds"] or 0.0),
        -e["size_bytes"],
        e["entry"]))
    evict_now = []
    if budget is not None:
        over = resident_bytes + admitted_new - budget
        for item in candidates:
            if over <= 0:
                break
            evict_now.append(item)
            over -= item["size_bytes"]
    evict_ids = {id(e) for e in evict_now}
    for item in parsed_entries:
        if not item["valid"]:
            item["action"] = "invalid"
        elif item["protected_reason"]:
            item["action"] = "protected"
        elif id(item) in evict_ids:
            item["action"] = "evict_now"
        else:
            item["action"] = "candidate"

    # ---- prompt actions, savings, suggested order ---------------------------
    tokens_saved = 0
    bytes_avoided = 0
    deferred = 0
    for group in group_plans:
        tokens = group["prefix_tokens"] or 0
        size = group["size_bytes"] or 0
        for member in group["members"]:
            member["size_bytes"] = group["size_bytes"]
            member["prefix_tokens"] = group["prefix_tokens"]
            if group["resident"] is not None:
                member["action"] = "reuse_resident"
                tokens_saved += tokens
                bytes_avoided += size
            elif not group["admitted"]:
                member["action"] = "deferred"
                deferred += 1
            elif member is group["leader"]:
                member["action"] = "compute_prefix"
            else:
                member["action"] = "reuse_queued"
                tokens_saved += tokens
                bytes_avoided += size

    order_groups = [(g["leader"]["queue_key"], g["admitted"], g)
                    for g in group_plans]
    order_groups += [(p["queue_key"], True, {"members": [p], "leader": p})
                     for p in parsed_prompts if p["action"] == "compute_full"]
    # Admitted work first (clustered behind leaders), deferred last.
    order_groups.sort(key=lambda t: (not t[1], t[0]))
    suggested_order = []
    for _key, _admitted, group in order_groups:
        members = sorted(group["members"], key=lambda m: m["queue_key"])
        leader = group["leader"]
        ordered = [leader] + [m for m in members if m is not leader]
        suggested_order.extend(m["prompt"] for m in ordered)

    evicted_bytes = sum(e["size_bytes"] for e in evict_now)
    projected = resident_bytes - evicted_bytes + admitted_new
    if budget is None:
        fits = None
        shortfall = None
        headroom = None
    else:
        fits = projected <= budget and deferred == 0 and invalid_entries == 0
        shortfall = max(0, projected - budget)
        headroom = max(0, budget - projected)
        if shortfall:
            warnings.add("over_budget")

    def entry_out(item):
        return {"index": item["index"], "entry": item["entry"],
                "prefix": item["prefix"], "action": item["action"],
                "protected_reason": item["protected_reason"],
                "duplicate": item["duplicate"],
                "size_bytes": item["size_bytes"],
                "prefix_tokens": item["prefix_tokens"],
                "age_seconds": (round(item["age_seconds"], 3)
                                if item["age_seconds"] is not None else None)}

    counts = {}
    for item in parsed_prompts:
        counts[item["action"]] = counts.get(item["action"], 0) + 1

    return {
        "summary": {
            "prompts": len(parsed_prompts),
            "groups": len(groups),
            "compute_prefix": counts.get("compute_prefix", 0),
            "reuse_queued": counts.get("reuse_queued", 0),
            "reuse_resident": counts.get("reuse_resident", 0),
            "compute_full": counts.get("compute_full", 0),
            "deferred": deferred,
            "skipped": counts.get("skipped", 0),
            "tokens_saved": tokens_saved,
            "kv_bytes_avoided": bytes_avoided,
            "new_prefix_bytes": admitted_new,
            "resident_bytes": resident_bytes,
            "protected_bytes": protected_bytes,
            "evictable_bytes": resident_bytes - protected_bytes,
            "evict_now_bytes": evicted_bytes,
            "projected_bytes": projected,
            "vram_budget_bytes": budget,
            "fits": fits,
            "shortfall_bytes": shortfall,
            "headroom_bytes": headroom,
            "invalid_entries": invalid_entries,
        },
        "prompts": [{
            "index": p["index"], "prompt": p["prompt"],
            "action": p["action"], "prefix": p["prefix"],
            "scope": p["scope"], "size_bytes": p["size_bytes"],
            "prefix_tokens": p["prefix_tokens"],
        } for p in parsed_prompts],
        "groups": [{
            "group": _fingerprint(g["key"][0], g["key"][1],
                                  g["key"][2][0],
                                  g["key"][2][1]
                                  if g["key"][2][0] == "private" else None),
            "prefix": _fingerprint(g["key"][1]),
            "model": _fingerprint(g["key"][0]),
            "scope": g["key"][2][0],
            "prompts": len(g["members"]),
            "conflict": g["conflict"],
            "resident": g["resident"] is not None,
            "admitted": g["admitted"],
            "size_bytes": g["size_bytes"],
            "prefix_tokens": g["prefix_tokens"],
        } for g in group_plans],
        "entries": [entry_out(e) for e in parsed_entries],
        "eviction_candidates": [entry_out(e) for e in candidates],
        "evict_now": [entry_out(e) for e in evict_now],
        "suggested_order": suggested_order,
        "warnings": sorted(warnings),
        "executed": False,
    }


def _read_input(path):
    if path and path != "-":
        with open(path, "rb") as handle:
            raw = handle.read(_MAX_INPUT_BYTES + 1)
    else:
        buffer = getattr(sys.stdin, "buffer", None)
        if buffer is not None:
            raw = buffer.read(_MAX_INPUT_BYTES + 1)
        else:
            raw = sys.stdin.read(_MAX_INPUT_BYTES + 1)
            if isinstance(raw, str):
                raw = raw.encode("utf-8")
    if len(raw) > _MAX_INPUT_BYTES:
        raise ValueError("input too large")
    return raw.decode("utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="megacook.kv_cache_flow",
        description="Offline KV-cache prefix-reuse/eviction planner "
                    "(hashes and sizes only; executes nothing).")
    parser.add_argument("input", nargs="?", default="-",
                        help="JSON file to read (default: stdin)")
    parser.add_argument("--json", action="store_true",
                        help="emit the full plan as JSON")
    parser.add_argument("--budget-bytes", type=int, default=None,
                        help="override vram_budget_bytes")
    parser.add_argument("--bytes-per-token", type=float, default=None,
                        help="override bytes_per_token")
    parser.add_argument("--now", type=float, default=None,
                        help="override now (epoch seconds)")
    args = parser.parse_args(argv)
    try:
        payload = json.loads(_read_input(args.input))
        if not isinstance(payload, dict):
            raise ValueError("input must be a JSON object")
        plan = plan_kv_cache(
            payload.get("prompts", payload.get("jobs")),
            payload.get("entries", payload.get(
                "cache_entries", payload.get("resident"))),
            vram_budget_bytes=(args.budget_bytes if args.budget_bytes
                               is not None else payload.get(
                                   "vram_budget_bytes",
                                   payload.get("budget_bytes"))),
            now=args.now if args.now is not None else payload.get("now"),
            live_sessions=payload.get("live_sessions"),
            bytes_per_token=(args.bytes_per_token
                             if args.bytes_per_token is not None
                             else payload.get("bytes_per_token")))
    except (ValueError, OSError, UnicodeDecodeError) as exc:
        # Never echo input content back: it may carry prompt text.
        print(f"kv_cache_flow: invalid input ({type(exc).__name__})",
              file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True))
    else:
        s = plan["summary"]
        print("kv-cache plan (offline, nothing executed): "
              f"compute_prefix={s['compute_prefix']} "
              f"reuse_queued={s['reuse_queued']} "
              f"reuse_resident={s['reuse_resident']} "
              f"compute_full={s['compute_full']} "
              f"deferred={s['deferred']} skipped={s['skipped']}")
        print(f"tokens_saved={s['tokens_saved']} "
              f"kv_bytes_avoided={s['kv_bytes_avoided']} "
              f"new_prefix_bytes={s['new_prefix_bytes']} "
              f"resident_bytes={s['resident_bytes']} "
              f"protected_bytes={s['protected_bytes']} "
              f"evict_now_bytes={s['evict_now_bytes']} "
              f"projected_bytes={s['projected_bytes']} "
              f"budget={s['vram_budget_bytes']} fits={s['fits']}")
        if plan["warnings"]:
            print("warnings=" + ",".join(plan["warnings"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
