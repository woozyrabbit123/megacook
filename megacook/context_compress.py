"""Offline context-compression planning: keep / summarise / drop per segment.

``compact_messages`` (context.py) can only drop whole turns when a request
does not fit a model's window.  This module plans the gentler alternative
*before* anything is sent: given a message history and a target model's
declared limits (``context_tokens`` / ``max_output_tokens`` /
``min_output_tokens``, as in config), it decides per segment whether to keep
it verbatim, replace it with a summary of a budgeted size, or drop it, so the
planned total fits ``context_tokens - reserved_output - overhead``.

The plan is offline and content-free:

* Nothing is summarised here and nothing touches the network; the caller
  executes the plan with whatever summariser it trusts.
* Each segment is classified with the privacy module (public / private /
  local_only).  A non-public segment is *never* marked sendable to a remote
  summariser: its summarise lane is ``local_only``, and when no local
  summariser is available it is dropped rather than sent anywhere.
* The report carries hashes and sizes only -- no segment text, ids, or
  free-form roles -- so a plan can be logged or shown safely.

Protected segments (system/developer, ``pinned: true``, and the latest user
turn) are always kept verbatim.  If they alone exceed the budget the plan
says so (``fits``/``feasible`` false, ``over_by_tokens`` set) instead of
silently dropping them.  Otherwise the oldest unprotected segments are
compressed first -- summarised when that saves enough to be worthwhile,
dropped when too small to summarise -- so recent context survives verbatim.

CLI::

    python -m megacook.context_compress --json --context-tokens 8192 [FILE|-]

Input JSON is a message list, or ``{"messages": [...], "model": {...}}``
(``segments`` is accepted as an alias for ``messages``).  Exit status is 0
when the plan fits, 3 when it cannot (the plan is still printed), and 1 for
unreadable/invalid input (whose content is never echoed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys

from .context import MAX_TOKEN_COUNT, estimate_message_tokens
from .privacy import (
    content_private,
    local_only_private,
    message_texts,
    tagged_private,
)

__all__ = ["plan_compression", "main"]

MAX_SEGMENTS = 100_000
MAX_INPUT_BYTES = 16 * 1024 * 1024
_KNOWN_ROLES = frozenset(
    {"system", "developer", "user", "assistant", "tool", "function"})
_CLASS_RANK = {"public": 0, "private": 1, "local_only": 2}


def _count(name, value, *, minimum):
    if (isinstance(value, bool) or not isinstance(value, int)
            or value < minimum or value > MAX_TOKEN_COUNT):
        raise ValueError(
            f"{name} must be an int between {minimum} and "
            f"{MAX_TOKEN_COUNT}")
    return value


def _resolve_limits(context_tokens, model, reserved_output):
    """(context_tokens, reserved_output) from an int or a model spec.

    Mirrors router._reserved_output: the model's max_output_tokens caps the
    reservation (and is the default reservation), min_output_tokens floors
    it without exceeding the cap.
    """
    if context_tokens is not None and model is not None:
        raise ValueError("pass context_tokens or model, not both")
    if model is not None:
        if not isinstance(model, dict):
            raise ValueError("model must be a dict of declared limits")
        if "context_tokens" not in model:
            raise ValueError("model.context_tokens is required")
        context = _count("model.context_tokens",
                         model["context_tokens"], minimum=1)
        cap = floor = None
        if model.get("max_output_tokens") is not None:
            cap = _count("model.max_output_tokens",
                         model["max_output_tokens"], minimum=1)
        if model.get("min_output_tokens") is not None:
            floor = _count("model.min_output_tokens",
                           model["min_output_tokens"], minimum=1)
        if cap is not None and floor is not None and floor > cap:
            raise ValueError(
                "model.min_output_tokens must be <= max_output_tokens")
        if reserved_output is not None:
            reserved = _count("reserved_output", reserved_output, minimum=0)
        else:
            reserved = cap or 0
        if cap is not None:
            reserved = min(reserved, cap)
        if floor is not None:
            reserved = max(reserved, min(floor, cap) if cap else floor)
        return context, reserved
    if context_tokens is None:
        raise ValueError("context_tokens or model is required")
    context = _count("context_tokens", context_tokens, minimum=1)
    reserved = (_count("reserved_output", reserved_output, minimum=0)
                if reserved_output is not None else 0)
    return context, reserved


def _explicit_class(segment):
    """Caller-declared classification; unknown non-public values fail closed."""
    if not isinstance(segment, dict):
        return "private"  # unjudged shape: never assumed public
    declared = None
    sources = [segment]
    if isinstance(segment.get("metadata"), dict):
        sources.append(segment["metadata"])
    for source in sources:
        if source.get("private") is True:
            return "private"
        for key in ("classification", "trust"):
            if isinstance(source.get(key), str) and source[key].strip():
                declared = source[key].strip().lower().replace("-", "_")
                break
        if declared is not None:
            break
    if declared is None or declared in ("public", "0", "false", "no"):
        return "public"
    if declared in ("local_only", "local", "localonly"):
        return "local_only"
    return "private"


def _classify(segment, cfg):
    """public / private / local_only; detection can only upgrade a label."""
    best = _explicit_class(segment)
    body = {"messages": [segment]}
    try:
        if local_only_private(body, cfg):
            return "local_only"
        if tagged_private(body, {}) or content_private(body, cfg):
            best = max(best, "private", key=_CLASS_RANK.__getitem__)
    except Exception:
        # A broken privacy config (bad pattern, unreadable denylist, ...)
        # must fail closed, never wave a segment through as public.
        return "local_only"
    return best


def _role(segment):
    role = segment.get("role") if isinstance(segment, dict) else None
    return role if role in _KNOWN_ROLES else "other"


def _digest_and_bytes(segment):
    try:
        texts = message_texts([segment])
    except Exception:
        texts = []
    blob = (_role(segment) + "\0" + "\0".join(texts)).encode(
        "utf-8", "surrogatepass")
    return hashlib.sha256(blob).hexdigest()[:16], len(blob)


def plan_compression(messages, *, context_tokens=None, model=None,
                     reserved_output=None, overhead_tokens=0, cfg=None,
                     summary_ratio=0.25, summary_cap_tokens=256,
                     min_summarise_tokens=64,
                     local_summariser_available=True):
    """Plan keep/summarise/drop per message so the total fits the model.

    ``messages`` is a chat message list.  Give the target either as
    ``context_tokens`` (plus optional ``reserved_output``) or as a ``model``
    spec dict with ``context_tokens`` and optional ``max_output_tokens`` /
    ``min_output_tokens``.  ``cfg`` is the megacook config used for privacy
    classification (private markers/patterns/denylist).  Returns a
    JSON-serialisable, content-free plan dict; raises ValueError on invalid
    limits or message shapes.
    """
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    if len(messages) > MAX_SEGMENTS:
        raise ValueError(f"at most {MAX_SEGMENTS} segments per plan")
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise ValueError("cfg must be a dict")
    security = cfg.get("security")
    if security is not None and not isinstance(security, dict):
        raise ValueError("cfg.security must be a dict")
    context, reserved = _resolve_limits(context_tokens, model, reserved_output)
    overhead = _count("overhead_tokens", overhead_tokens, minimum=0)
    cap = _count("summary_cap_tokens", summary_cap_tokens, minimum=1)
    min_summarise = _count("min_summarise_tokens", min_summarise_tokens,
                           minimum=0)
    if (isinstance(summary_ratio, bool)
            or not isinstance(summary_ratio, (int, float))
            or not math.isfinite(summary_ratio)
            or not 0 < summary_ratio < 1):
        raise ValueError("summary_ratio must be a number in (0, 1)")
    if not isinstance(local_summariser_available, bool):
        raise ValueError("local_summariser_available must be bool")

    budget = context - reserved - overhead
    last_user = max(
        (i for i, m in enumerate(messages)
         if isinstance(m, dict) and m.get("role") == "user"),
        default=None)

    segments = []
    for index, message in enumerate(messages):
        classification = _classify(message, cfg)
        role = _role(message)
        protected = (
            role in ("system", "developer")
            or (isinstance(message, dict) and message.get("pinned") is True)
            or (last_user is not None and index >= last_user))
        estimated = estimate_message_tokens(message)
        digest, size = _digest_and_bytes(message)
        segments.append({
            "index": index,
            "role": role,
            "sha256": digest,
            "bytes": size,
            "estimated_tokens": estimated,
            "planned_tokens": estimated,
            "action": "keep",
            "reason": "protected" if protected else "fits",
            "classification": classification,
            "protected": protected,
            "summarise_lane": "none",
            "remote_summarise_allowed": classification == "public",
        })

    planned = sum(s["planned_tokens"] for s in segments)

    def summarise_size(seg):
        return min(cap, max(1, math.ceil(seg["estimated_tokens"]
                                         * summary_ratio)))

    # Pass 1, oldest first: summarise what is worth summarising; drop what
    # is too small to shrink, or private with no local summariser to use.
    for seg in segments:
        if planned <= budget:
            break
        if seg["protected"]:
            continue
        if seg["classification"] != "public" and not local_summariser_available:
            planned -= seg["planned_tokens"]
            seg.update(action="drop", planned_tokens=0,
                       reason="private_no_local_summariser")
            continue
        size = summarise_size(seg)
        if seg["estimated_tokens"] <= min_summarise or size >= seg["estimated_tokens"]:
            planned -= seg["planned_tokens"]
            seg.update(action="drop", planned_tokens=0,
                       reason="too_small_to_summarise")
            continue
        planned -= seg["planned_tokens"] - size
        seg.update(
            action="summarise", planned_tokens=size,
            reason="summarised_to_fit",
            summarise_lane=("any" if seg["classification"] == "public"
                            else "local_only"))

    # Pass 2, oldest first: summarising was not enough, drop what remains.
    for seg in segments:
        if planned <= budget:
            break
        if seg["protected"] or seg["action"] == "drop":
            continue
        planned -= seg["planned_tokens"]
        seg.update(action="drop", planned_tokens=0,
                   reason="dropped_to_fit", summarise_lane="none")

    original = sum(s["estimated_tokens"] for s in segments)
    counts = {action: sum(1 for s in segments if s["action"] == action)
              for action in ("keep", "summarise", "drop")}
    classifications = {
        name: sum(1 for s in segments if s["classification"] == name)
        for name in ("public", "private", "local_only")}
    return {
        "fits": planned <= budget,
        "feasible": planned <= budget,
        "context_tokens": context,
        "reserved_output_tokens": reserved,
        "overhead_tokens": overhead,
        "budget_tokens": budget,
        "original_tokens": original,
        "planned_tokens": planned,
        "saved_tokens": original - planned,
        "over_by_tokens": max(0, planned - budget),
        "counts": counts,
        "classifications": classifications,
        "remote_summarise_tokens": sum(
            s["estimated_tokens"] for s in segments
            if s["action"] == "summarise" and s["remote_summarise_allowed"]),
        "local_summarise_tokens": sum(
            s["estimated_tokens"] for s in segments
            if s["action"] == "summarise"
            and not s["remote_summarise_allowed"]),
        "segments": segments,
    }


def _strict_json(raw: bytes):
    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj

    def no_constants(_value):
        raise ValueError("non-finite number")

    return json.loads(raw.decode("utf-8"),
                      object_pairs_hook=no_duplicates,
                      parse_constant=no_constants)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="megacook.context_compress",
        description="Offline keep/summarise/drop plan to fit a model window "
                    "(hashes and sizes only; nothing is sent anywhere).")
    parser.add_argument("path", nargs="?", default="-",
                        help="JSON input file, or - for stdin (default)")
    parser.add_argument("--json", action="store_true",
                        help="print the plan as JSON")
    parser.add_argument("--context-tokens", type=int)
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--reserved-output", type=int)
    parser.add_argument("--overhead-tokens", type=int, default=0)
    parser.add_argument("--summary-ratio", type=float, default=0.25)
    parser.add_argument("--summary-cap-tokens", type=int, default=256)
    parser.add_argument("--no-local-summariser", action="store_true",
                        help="private segments drop instead of summarising "
                             "locally (they are never sent remotely)")
    parser.add_argument("--private-marker", action="append", default=[],
                        metavar="TEXT",
                        help="extra private marker (repeatable)")
    args = parser.parse_args(argv)

    try:
        if args.path == "-":
            raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
        else:
            with open(args.path, "rb") as handle:
                raw = handle.read(MAX_INPUT_BYTES + 1)
        if len(raw) > MAX_INPUT_BYTES:
            raise ValueError("input too large")
        payload = _strict_json(raw)
        if isinstance(payload, list):
            messages, spec, reserved = payload, {}, None
        elif isinstance(payload, dict):
            messages = payload.get("messages", payload.get("segments"))
            spec = payload.get("model") or {}
            if not isinstance(spec, dict):
                raise ValueError("model must be an object")
            spec = dict(spec)
            if payload.get("context_tokens") is not None:
                spec.setdefault("context_tokens", payload["context_tokens"])
            reserved = payload.get("reserved_output")
        else:
            raise ValueError("input must be a list or an object")
        if args.context_tokens is not None:
            spec["context_tokens"] = args.context_tokens
        if args.max_output_tokens is not None:
            spec["max_output_tokens"] = args.max_output_tokens
        if args.reserved_output is not None:
            reserved = args.reserved_output
        cfg = ({"security": {"private_markers": args.private_marker}}
               if args.private_marker else None)
        plan = plan_compression(
            messages, model=spec or None,
            context_tokens=None if spec else args.context_tokens,
            reserved_output=reserved, overhead_tokens=args.overhead_tokens,
            cfg=cfg, summary_ratio=args.summary_ratio,
            summary_cap_tokens=args.summary_cap_tokens,
            local_summariser_available=not args.no_local_summariser)
    except (OSError, ValueError, RecursionError):
        print("context_compress: invalid input or limits", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True))
    else:
        print(f"fits={plan['fits']} budget={plan['budget_tokens']} "
              f"original={plan['original_tokens']} "
              f"planned={plan['planned_tokens']} "
              f"keep={plan['counts']['keep']} "
              f"summarise={plan['counts']['summarise']} "
              f"drop={plan['counts']['drop']}")
        for seg in plan["segments"]:
            print(f"{seg['index']} {seg['action']} {seg['classification']} "
                  f"{seg['estimated_tokens']}->{seg['planned_tokens']} "
                  f"{seg['sha256']}")
    return 0 if plan["fits"] else 3


if __name__ == "__main__":
    sys.exit(main())
