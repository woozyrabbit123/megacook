"""Offline plan for coalescing identical in-flight requests.

The router already coalesces live traffic through ``cache.Inflight``, but it
decides one arrival at a time and cannot answer, before dispatch, which of a
queued batch would share an upstream call, who should lead, what quota and
latency that saves, or when a waiter should give up and dispatch itself.
This module is that planner: pure, offline, no dispatch, no network, and it
never emits prompt text (groups are identified by a SHA-256 fingerprint).

Fail-closed rules, mirroring the cache/privacy shapes in ``cache.py`` and
``privacy.py``:

* Identity is the exact model plus every completion-changing parameter in
  ``cache.KEY_FIELDS``, the privacy trust, the local/remote destination and
  any caller gate (task/strict/...).  ``auto``/missing models never coalesce:
  they could route to different providers per caller.
* Private requests coalesce only with the same tenant on a local
  destination -- never across tenants and never to a remote provider.
  A private tag in headers/metadata overrides a public label.
* Streaming, tool calls, ``n > 1``, cache opt-outs and any parameter this
  planner does not understand are never coalesced; the request dispatches
  solo rather than risk sharing an answer it did not ask for.
* A waiter whose deadline, or the wait timeout, expires before the leader
  is expected to finish falls back to its own dispatch; fallbacks among
  themselves re-elect a leader so one extra call still serves the rest.
"""
from __future__ import annotations

import hashlib
import json
import math

from .cache import KEY_FIELDS, cache_opt_out
from .privacy import content_private, header_map, tagged_private

__all__ = ["coalescing_fingerprint", "plan_request_coalescing"]

MAX_REQUESTS = 10_000
MAX_CANONICAL_BYTES = 262_144
MAX_DEPTH = 32
MAX_NODES = 10_000
_ROLES = frozenset({"system", "user", "assistant", "tool", "developer", "function"})
_METADATA_KEYS = frozenset({
    "task", "megacook_task", "trust", "classification", "private",
    "agent", "agent_id",
})
_HEADER_KEYS = frozenset({
    "x-megacook-trust", "x-megacook-private", "x-megacook-agent",
    "x-megacook-task", "cache-control", "content-type",
})
_BODY_KEYS = frozenset(KEY_FIELDS) | {"stream", "stream_options", "metadata", "cache"}


def _number(value):
    """Finite non-bool number as float, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        out = float(value)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def _canonical(value, depth=0, budget=None):
    """JSON-canonical copy of ``value`` or None if it is not safely hashable.

    Only plain JSON shapes survive; non-finite floats, non-string dict keys,
    tuples/sets/objects, excessive depth/size all fail closed.  Integral
    floats normalise to ints so ``temperature: 0`` and ``0.0`` are identical.
    """
    if budget is None:
        budget = [MAX_NODES]
    budget[0] -= 1
    if budget[0] < 0 or depth > MAX_DEPTH:
        return None
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return int(value) if value.is_integer() else value
    if isinstance(value, list):
        out = []
        for item in value:
            canon = _canonical(item, depth + 1, budget)
            if canon is None and item is not None:
                return None
            out.append(canon)
        return out
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                return None
            canon = _canonical(item, depth + 1, budget)
            if canon is None and item is not None:
                return None
            out[key] = canon
        return out
    return None


def _body_of(request):
    """(body, reason): the request body from ``body`` or top-level fields."""
    body = request.get("body")
    if body is None:
        body = {}
        if "model" in request:
            body["model"] = request["model"]
        if "messages" in request:
            body["messages"] = request["messages"]
        params = request.get("params")
        if params is not None:
            if not isinstance(params, dict):
                return None, "invalid_params"
            body.update(params)
        return body, None
    if not isinstance(body, dict):
        return None, "invalid_params"
    # Top-level duplicates must agree with the body, never silently override.
    for key in ("model", "messages"):
        if key in request and request[key] != body.get(key):
            return None, "invalid_params"
    params = request.get("params")
    if params is not None:
        if not isinstance(params, dict):
            return None, "invalid_params"
        for key, value in params.items():
            if key in body and body[key] != value:
                return None, "invalid_params"
            if key not in body:
                return None, "invalid_params"
    return body, None


def _assess(request):
    """Eligibility record for one request; ``reason`` set means solo dispatch."""
    rec = {"id": request.get("id"), "reason": None, "fingerprint": None}
    body, reason = _body_of(request)
    if reason:
        rec["reason"] = reason
        return rec
    headers = request.get("headers")
    if headers is not None and not hasattr(headers, "items"):
        rec["reason"] = "invalid_params"
        return rec
    hmap = header_map(headers)
    if set(hmap) - _HEADER_KEYS:
        rec["reason"] = "unknown_params"
        return rec
    if cache_opt_out(body, headers):
        rec["reason"] = "cache_opt_out"
        return rec
    if "cache" in body and body["cache"] is not True:
        rec["reason"] = "unknown_params"
        return rec
    stream = body.get("stream", False)
    if stream is True or body.get("stream_options") is not None:
        rec["reason"] = "streaming"
        return rec
    if stream is not False:
        rec["reason"] = "invalid_params"
        return rec
    unknown = set(body) - _BODY_KEYS
    if unknown:
        rec["reason"] = "unknown_params"
        return rec
    metadata = body.get("metadata")
    if metadata is not None:
        if not isinstance(metadata, dict) or set(metadata) - _METADATA_KEYS:
            rec["reason"] = "unknown_params"
            return rec
    if body.get("tools") or body.get("tool_choice") not in (None, "none"):
        rec["reason"] = "tools"
        return rec
    n = body.get("n", 1)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        rec["reason"] = "invalid_params"
        return rec
    if n > 1:
        rec["reason"] = "multiple_choices"
        return rec
    model = body.get("model")
    if not isinstance(model, str) or not model.strip() \
            or model.strip().lower() in ("auto", "local"):
        rec["reason"] = "unpinned_model"
        return rec
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages or any(
            not isinstance(m, dict) or m.get("role") not in _ROLES
            or "content" not in m for m in messages):
        rec["reason"] = "invalid_messages"
        return rec

    tenant = request.get("tenant", request.get("agent"))
    if not isinstance(tenant, str) or not tenant.strip() \
            or tenant.strip().lower() == "anonymous":
        rec["reason"] = "missing_tenant"
        return rec
    tenant = tenant.strip()
    meta = metadata or {}
    for claimed in (hmap.get("x-megacook-agent"),
                    meta.get("agent"), meta.get("agent_id")):
        if claimed is not None and (not isinstance(claimed, str)
                                    or claimed.strip() != tenant):
            rec["reason"] = "tenant_mismatch"
            return rec

    trust = request.get("trust")
    if trust is None and isinstance(request.get("private"), bool):
        trust = "private" if request["private"] else "public"
    if not isinstance(trust, str) or trust.strip().lower() not in ("public", "private"):
        rec["reason"] = "unknown_trust"
        return rec
    trust = trust.strip().lower()
    try:
        content_is_private = content_private(body, {})
    except Exception:  # a scanner failure must never downgrade privacy
        content_is_private = True
    if tagged_private(body, headers) or content_is_private:
        trust = "private"  # tags/content override a public label, never reverse
    destination = request.get("destination", request.get("lane"))
    if not isinstance(destination, str) \
            or destination.strip().lower() not in ("local", "remote"):
        rec["reason"] = "unknown_destination"
        return rec
    destination = destination.strip().lower()
    if trust == "private" and destination != "local":
        rec["reason"] = "private_remote"
        return rec

    quota = _number(request.get("quota_cost", 1.0))
    latency = request.get("estimated_latency_seconds")
    latency = None if latency is None else _number(latency)
    if quota is None or quota < 0 or (
            request.get("estimated_latency_seconds") is not None
            and (latency is None or latency < 0)):
        rec["reason"] = "invalid_estimate"
        return rec
    arrived = None
    for key in ("arrived_at", "enqueued_at", "started_at"):
        if key in request:
            arrived = _number(request[key])
            break
    deadline = request.get("deadline")
    deadline = None if deadline is None else _number(deadline)
    if arrived is None or (request.get("deadline") is not None and deadline is None):
        rec["reason"] = "invalid_arrival"
        return rec
    strict = request.get("strict", False)
    if not isinstance(strict, bool):
        rec["reason"] = "invalid_params"
        return rec
    provider = request.get("provider")
    if provider is not None and (not isinstance(provider, str) or not provider.strip()):
        rec["reason"] = "invalid_params"
        return rec
    if provider and "/" in model and model.split("/", 1)[0] != provider.strip():
        rec["reason"] = "invalid_params"
        return rec
    header_task = hmap.get("x-megacook-task")
    meta_task = meta.get("task") or meta.get("megacook_task")
    if header_task and meta_task and header_task != meta_task:
        rec["reason"] = "invalid_params"
        return rec

    gate = {"caller": request.get("gate"), "strict": strict,
            "task": hmap.get("x-megacook-task") or meta.get("task")
                    or meta.get("megacook_task") or ""}
    params = {key: body[key] for key in KEY_FIELDS if key in body}
    payload = {
        "model": model,
        "params": params,
        "trust": trust,
        "destination": destination,
        "provider": provider.strip() if provider else "",
        "gate": gate,
        # Private identity is tenant-scoped; public identical work may share
        # across tenants (that is where the quota saving comes from).
        "tenant": tenant if trust == "private" else "",
    }
    canon = _canonical(payload)
    if canon is None:
        rec["reason"] = "invalid_params"
        return rec
    try:
        raw = json.dumps(canon, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError):
        rec["reason"] = "invalid_params"
        return rec
    if len(raw) > MAX_CANONICAL_BYTES:
        rec["reason"] = "invalid_params"
        return rec
    rec.update(
        fingerprint=hashlib.sha256(raw).hexdigest(),
        model=model, trust=trust, destination=destination,
        tenant=tenant, quota=quota, latency=latency,
        arrived=arrived, deadline=deadline,
    )
    return rec


def coalescing_fingerprint(request):
    """SHA-256 identity of a coalescable request, or None if it must go solo."""
    if not isinstance(request, dict):
        return None
    return _assess(request)["fingerprint"]


def plan_request_coalescing(requests, *, now, wait_timeout_seconds=30.0,
                            max_waiters_per_group=32):
    """Plan leaders/waiters/fallbacks for a batch of in-flight requests.

    Each request is a dict: ``id``, ``tenant``, ``trust``
    (``public``/``private``), ``destination`` (``local``/``remote``),
    ``arrived_at``, and either ``body`` (OpenAI-shaped) or
    ``model``/``messages``/``params``.  Optional: ``quota_cost`` (default 1),
    ``estimated_latency_seconds``, ``deadline``, ``gate``, ``strict``,
    ``provider``, ``headers``.  Returns a JSON-serialisable dict with
    per-request ``decisions`` (input order), coalesced ``groups`` and a
    ``summary``.  Nothing is dispatched; a ``wait`` decision carries
    ``fallback_at``, when the waiter must dispatch itself if the leader has
    not finished.
    """
    now = _number(now)
    timeout = _number(wait_timeout_seconds)
    if now is None:
        raise ValueError("now must be a finite number")
    if timeout is None or timeout <= 0:
        raise ValueError("wait_timeout_seconds must be a finite number > 0")
    if isinstance(max_waiters_per_group, bool) \
            or not isinstance(max_waiters_per_group, int) \
            or max_waiters_per_group < 1:
        raise ValueError("max_waiters_per_group must be an integer >= 1")
    if not isinstance(requests, (list, tuple)) or len(requests) > MAX_REQUESTS:
        raise ValueError(f"requests must be a list of at most {MAX_REQUESTS} dicts")
    seen = set()
    for request in requests:
        rid = request.get("id") if isinstance(request, dict) else None
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError("every request needs a non-empty string id")
        if rid in seen:
            raise ValueError(f"duplicate request id {rid!r}")
        seen.add(rid)

    records = [_assess(r) for r in requests]
    decisions = {}

    def decide(rec, action, reason, leader=None, fallback_at=None, saved=0.0):
        decisions[rec["id"]] = {
            "request_id": rec["id"], "action": action, "reason": reason,
            "leader_id": (leader or rec)["id"],
            "group_key": rec["fingerprint"],
            "fallback_at": fallback_at,
            "saved_quota_units": saved,
        }

    def fallback_at(rec):
        at = now + timeout
        return min(at, rec["deadline"]) if rec["deadline"] is not None else at

    eligible = []
    for rec in records:
        if rec["reason"] is not None:
            decide(rec, "solo_dispatch", rec["reason"])
        elif rec["arrived"] > now:
            decide(rec, "solo_dispatch", "future_arrival")
        elif rec["deadline"] is not None and rec["deadline"] <= now:
            decide(rec, "solo_dispatch", "deadline_passed")
        else:
            eligible.append(rec)

    by_key = {}
    for rec in eligible:
        by_key.setdefault(rec["fingerprint"], []).append(rec)

    groups = []

    def emit_group(leader, waiters, kind, expected_finish):
        if not waiters:
            return
        if expected_finish is not None and all(
                w["latency"] is not None for w in waiters):
            wait = max(0.0, expected_finish - now)
            gross = sum(w["latency"] for w in waiters)
            net = sum(max(0.0, w["latency"] - wait) for w in waiters)
        else:
            gross = net = None
        groups.append({
            "group_key": leader["fingerprint"], "kind": kind,
            "model": leader["model"], "trust": leader["trust"],
            "destination": leader["destination"],
            "leader_id": leader["id"],
            "waiter_ids": [w["id"] for w in waiters],
            "member_ids": [leader["id"]] + [w["id"] for w in waiters],
            "expected_finish_at": expected_finish,
            "saved_dispatches": len(waiters),
            "saved_quota_units": sum(w["quota"] for w in waiters),
            "gross_avoided_latency_seconds": gross,
            "net_saved_latency_seconds": net,
            "_sort": (leader["arrived"], leader["id"]),
        })

    for members in by_key.values():
        members.sort(key=lambda r: (r["arrived"], r["id"]))
        leader, rest = members[0], members[1:]
        if not rest:
            decide(leader, "solo_dispatch", "no_match")
            continue
        expected = None if leader["latency"] is None \
            else leader["arrived"] + leader["latency"]
        decide(leader, "leader", "earliest_arrival")
        waiters, fallbacks = [], []
        for rec in rest:
            limit = fallback_at(rec)
            if expected is not None and expected <= now:
                fallbacks.append((rec, "leader_overdue"))
            elif expected is not None and expected > limit:
                reason = "deadline_before_leader" if (
                    rec["deadline"] is not None
                    and rec["deadline"] < now + timeout) else "leader_timeout"
                fallbacks.append((rec, reason))
            elif len(waiters) >= max_waiters_per_group:
                fallbacks.append((rec, "group_full"))
            else:
                waiters.append(rec)
                decide(rec, "wait", "coalesced", leader=leader,
                       fallback_at=limit, saved=rec["quota"])
        emit_group(leader, waiters, "primary", expected)
        # Fallbacks re-elect among themselves: the earliest dispatches now,
        # later ones wait on it while their own budget allows, else chain.
        current, current_waiters, current_expected = None, [], None
        for rec, reason in fallbacks:
            if current is not None and len(current_waiters) < max_waiters_per_group \
                    and (current_expected is None
                         or current_expected <= fallback_at(rec)):
                current_waiters.append(rec)
                decide(rec, "wait", "coalesced_fallback", leader=current,
                       fallback_at=fallback_at(rec), saved=rec["quota"])
                continue
            if current is not None:
                emit_group(current, current_waiters, "fallback", current_expected)
            current, current_waiters = rec, []
            current_expected = None if rec["latency"] is None \
                else now + rec["latency"]
            decide(rec, "fallback_leader", reason)
        if current is not None:
            emit_group(current, current_waiters, "fallback", current_expected)

    groups.sort(key=lambda g: g.pop("_sort"))
    ordered = [decisions[r["id"]] for r in requests]
    dispatches = sum(1 for d in ordered if d["action"] != "wait")
    waiter_count = sum(1 for d in ordered if d["action"] == "wait")
    if not groups:
        net_total = 0.0
    elif any(g["net_saved_latency_seconds"] is None for g in groups):
        net_total = None
    else:
        net_total = sum(g["net_saved_latency_seconds"] for g in groups)
    return {
        "decisions": ordered,
        "groups": groups,
        "summary": {
            "requests": len(requests),
            "groups": len(groups),
            "dispatches": dispatches,
            "waiters": waiter_count,
            "saved_dispatches": waiter_count,
            "saved_quota_units": sum(g["saved_quota_units"] for g in groups),
            "net_saved_latency_seconds": net_total,
        },
    }
