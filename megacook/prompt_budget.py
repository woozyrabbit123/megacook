"""Offline prompt budget / split planning against free-model context limits.

Composes what already exists -- ``context.estimate_text_tokens`` /
``estimate_request_tokens`` for sizing and the config model shape
(``context_tokens`` / ``max_output_tokens`` / ``min_output_tokens``, with the
router's reserved-output semantics) -- into the planning step none of them
provides: given a prompt or a batch and a set of models, say per model
whether each prompt fits in one request once reserved output, fixed
overhead and a shared prefix are accounted for, how to split the ones that
do not (balanced chunk token counts), and how whole prompts pack into
batch requests.  ``context.compact_messages`` drops history and
``batch.chunk_document`` slices document text by characters; this module
plans token budgets across models and never touches content.

Offline and content-free by construction: nothing is sent anywhere, and
the plan carries only hashes and sizes -- prompt text, message bodies and
the shared prefix are never echoed, including in error messages.  Chunk
entries are token counts, not slices; a caller that needs actual text
pieces splits at its own boundaries (e.g. ``batch.chunk_document``) using
these counts as the budget.

Fail closed: NaN/inf/bool/string/float/negative/oversize limits, non-UTF-8
bytes, oversize prompts, duplicate ids and unknown shapes all raise
``PromptBudgetError`` rather than being clamped or coerced into a fit
decision.  A model with no declared ``context_tokens`` is reported
infeasible (``unknown_context``): unlike the router, which must not block
live traffic on a missing declaration, a planner must not promise a fit it
cannot verify.
"""
from __future__ import annotations

import hashlib
import json
import math

from .context import (
    MAX_TOKEN_COUNT,
    estimate_request_tokens,
    estimate_text_tokens,
)

MAX_PROMPTS = 10_000
MAX_MODELS = 1_000
MAX_PROMPT_BYTES = 16 * 1024 * 1024
# Chunk token counts are enumerated only up to this many chunks per prompt;
# beyond it the plan carries the count and min/max chunk size instead of a
# giant list.
MAX_ENUMERATED_CHUNKS = 1_000
# Router default when a model declares no max_output_tokens.
_DEFAULT_MAX_OUTPUT = 2048
_BODY_KEYS = frozenset(
    {"messages", "tools", "tool_choice", "response_format", "stop"})
_ITEM_KEYS = _BODY_KEYS | {"id", "text", "prompt", "tokens", "bytes"}


class PromptBudgetError(ValueError):
    """A budget input that cannot be planned safely (fail closed)."""


def _count(name, value, *, allow_zero=False):
    """A strict token count: int (never bool/float/str), in range.

    Floats are refused even when integral -- NaN and inf are floats, and a
    planner that accepts 100.0 today accepts NaN tomorrow.
    """
    lo = 0 if allow_zero else 1
    if (isinstance(value, bool) or not isinstance(value, int)
            or value < lo or value > MAX_TOKEN_COUNT):
        raise PromptBudgetError(
            f"{name} must be an int between {lo} and {MAX_TOKEN_COUNT}")
    return value


def _name(value, what):
    if (not isinstance(value, str) or not value.strip()
            or len(value) > 200
            or any(ord(c) < 32 or ord(c) == 127 for c in value)):
        raise PromptBudgetError(f"{what} must be a short printable string")
    return value


def _text_bytes(value, what):
    """UTF-8 bytes for str/bytes input; non-UTF-8 fails closed, un-echoed."""
    if isinstance(value, str):
        try:
            data = value.encode("utf-8")
        except UnicodeEncodeError:  # lone surrogates
            raise PromptBudgetError(f"{what} is not valid UTF-8 text") from None
    elif isinstance(value, (bytes, bytearray)):
        data = bytes(value)
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            raise PromptBudgetError(f"{what} is not valid UTF-8 text") from None
    else:
        raise PromptBudgetError(f"{what} must be str or UTF-8 bytes")
    if len(data) > MAX_PROMPT_BYTES:
        raise PromptBudgetError(
            f"{what} exceeds {MAX_PROMPT_BYTES} bytes; refusing to plan it")
    return data


def _size_item(item, index):
    """(id, estimated_tokens, byte_count_or_None, sha256_or_None)."""
    auto_id = f"prompt-{index + 1}"
    if isinstance(item, (str, bytes, bytearray)):
        data = _text_bytes(item, "prompt")
        return auto_id, estimate_text_tokens(data.decode("utf-8")), len(data), \
            hashlib.sha256(data).hexdigest()
    if isinstance(item, int) and not isinstance(item, bool):
        return auto_id, _count("prompt tokens", item, allow_zero=True), None, None
    if not isinstance(item, dict):
        raise PromptBudgetError(
            "each prompt must be str, UTF-8 bytes, an int token count, "
            "or a mapping")
    unknown = set(item) - _ITEM_KEYS
    if unknown:
        raise PromptBudgetError(
            f"prompt mapping has unknown keys: {sorted(map(str, unknown))}")
    pid = _name(item["id"], "prompt id") if "id" in item else auto_id
    kinds = [k for k in ("text", "prompt", "tokens", "bytes", "messages")
             if k in item]
    if len(kinds) != 1:
        raise PromptBudgetError(
            "prompt mapping needs exactly one of text/prompt/tokens/bytes/"
            "messages")
    kind = kinds[0]
    if kind in ("text", "prompt"):
        data = _text_bytes(item[kind], "prompt")
        return pid, estimate_text_tokens(data.decode("utf-8")), len(data), \
            hashlib.sha256(data).hexdigest()
    if kind == "tokens":
        return pid, _count("prompt tokens", item["tokens"],
                           allow_zero=True), None, None
    if kind == "bytes":
        nbytes = _count("prompt bytes", item["bytes"], allow_zero=True)
        # Same conservative rate as estimate_text_tokens: ~1 token / 3 bytes.
        return pid, (math.ceil(nbytes / 3) if nbytes else 0), nbytes, None
    body = {k: item[k] for k in _BODY_KEYS if k in item}
    if not isinstance(body["messages"], list):
        raise PromptBudgetError("prompt messages must be a list")
    try:
        canonical = json.dumps(body, sort_keys=True, ensure_ascii=False,
                               default=str).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError):
        raise PromptBudgetError("prompt messages are not serialisable") from None
    if len(canonical) > MAX_PROMPT_BYTES:
        raise PromptBudgetError(
            f"prompt exceeds {MAX_PROMPT_BYTES} bytes; refusing to plan it")
    return pid, estimate_request_tokens(body), len(canonical), \
        hashlib.sha256(canonical).hexdigest()


def models_from_config(cfg):
    """Model limit dicts from a megacook config mapping.

    Enabled models only, in config order; a model without a declared
    ``context_tokens`` is kept with ``context_tokens=None`` so the planner
    can report it as unverifiable instead of silently dropping it.
    """
    if not isinstance(cfg, dict) or not isinstance(cfg.get("providers"), dict):
        raise PromptBudgetError("config must be a mapping with providers")
    models = []
    for provider, spec in cfg["providers"].items():
        if not isinstance(spec, dict):
            raise PromptBudgetError("provider spec must be a mapping")
        for m in spec.get("models") or []:
            if not isinstance(m, dict) or "id" not in m:
                raise PromptBudgetError("each config model needs an id")
            if m.get("enabled", True) is False:
                continue
            entry = {"provider": provider, "id": m["id"],
                     "context_tokens": m.get("context_tokens")}
            for key in ("max_output_tokens", "min_output_tokens"):
                if key in m:
                    entry[key] = m[key]
            models.append(entry)
    return models


def _normalise_models(models):
    if isinstance(models, dict):
        models = models_from_config(models)
    if not isinstance(models, (list, tuple)) or not models:
        raise PromptBudgetError("at least one model is required")
    if len(models) > MAX_MODELS:
        raise PromptBudgetError(f"at most {MAX_MODELS} models per plan")
    out, seen = [], set()
    for entry in models:
        if isinstance(entry, (list, tuple)):
            if len(entry) == 2:
                entry = {"id": entry[0], "context_tokens": entry[1]}
            elif len(entry) == 3:
                entry = {"provider": entry[0], "id": entry[1],
                         "context_tokens": entry[2]}
            else:
                raise PromptBudgetError(
                    "model tuple must be (id, context_tokens) or "
                    "(provider, id, context_tokens)")
        if not isinstance(entry, dict):
            raise PromptBudgetError("each model must be a mapping or tuple")
        mid = _name(entry.get("id", entry.get("model")), "model id")
        provider = entry.get("provider")
        if provider is not None:
            provider = _name(provider, "provider name")
        key = f"{provider}/{mid}" if provider else mid
        if key in seen:
            raise PromptBudgetError(f"duplicate model {key}")
        seen.add(key)
        context = entry.get("context_tokens")
        if context is not None:
            context = _count(f"context_tokens for {key}", context)
        max_out = entry.get("max_output_tokens")
        if max_out is not None:
            max_out = _count(f"max_output_tokens for {key}", max_out)
        min_out = entry.get("min_output_tokens")
        if min_out is not None:
            min_out = _count(f"min_output_tokens for {key}", min_out)
            if max_out is not None and min_out > max_out:
                raise PromptBudgetError(
                    f"min_output_tokens exceeds max_output_tokens for {key}")
        out.append({"provider": provider, "id": mid, "key": key,
                    "context_tokens": context,
                    "max_output_tokens": max_out,
                    "min_output_tokens": min_out})
    return out


def _reserved(model, requested):
    """(effective_reserved, capped) with the router's semantics: the model's
    max_output_tokens caps the request (default 2048), its
    min_output_tokens floors it."""
    cap = model["max_output_tokens"] or _DEFAULT_MAX_OUTPUT
    if requested is None:
        effective, capped = cap, False
    else:
        effective, capped = min(cap, requested), requested > cap
    if model["min_output_tokens"] is not None:
        effective = max(effective, min(model["min_output_tokens"], cap))
    return effective, capped


def _split(tokens, usable):
    """Balanced chunk token counts: sizes differ by at most one."""
    if tokens == 0:
        return 1, [0], 0, 0
    chunks = math.ceil(tokens / usable)
    base, extra = divmod(tokens, chunks)
    hi, lo = base + (1 if extra else 0), base
    enumerated = None
    if chunks <= MAX_ENUMERATED_CHUNKS:
        enumerated = [hi] * extra + [lo] * (chunks - extra)
    return chunks, enumerated, lo, hi


def plan_prompt_budget(prompts, models, *, reserved_output_tokens=None,
                       overhead_tokens=0, shared_prefix=None):
    """Plan prompts against model context limits.  Sends nothing.

    ``prompts``: list of str / UTF-8 bytes / int token count / mapping
    (``id`` plus exactly one of ``text``, ``prompt``, ``tokens``,
    ``bytes``, or a ``messages`` body as in ``estimate_request_tokens``).
    ``models``: list of mappings/tuples with ``context_tokens`` (and
    optional ``provider``, ``max_output_tokens``, ``min_output_tokens``),
    or a whole megacook config mapping.  ``reserved_output_tokens`` is the
    output reserve wanted per request (default: each model's cap);
    ``overhead_tokens`` and ``shared_prefix`` (str/bytes/int tokens, e.g. a
    system prompt) are charged to *every* request, including every split
    chunk and every packed batch request.

    Returns a content-free dict: prompt hashes/sizes, per-model fit,
    headroom/overflow, balanced split plan, next-fit batch packing of
    whole prompts, and a recommended model (fits everything unsplit
    first, then fewest chunks, then smallest window, leaving big models
    free).  Invalid input raises ``PromptBudgetError``.
    """
    if not isinstance(prompts, (list, tuple)):
        raise PromptBudgetError("prompts must be a list")
    if len(prompts) > MAX_PROMPTS:
        raise PromptBudgetError(f"at most {MAX_PROMPTS} prompts per plan")
    if reserved_output_tokens is not None:
        reserved_output_tokens = _count(
            "reserved_output_tokens", reserved_output_tokens, allow_zero=True)
    overhead_tokens = _count("overhead_tokens", overhead_tokens,
                             allow_zero=True)
    if shared_prefix is None:
        shared = {"estimated_tokens": 0, "bytes": 0, "sha256": None}
    elif isinstance(shared_prefix, int) and not isinstance(shared_prefix, bool):
        shared = {"estimated_tokens": _count(
            "shared_prefix tokens", shared_prefix, allow_zero=True),
            "bytes": None, "sha256": None}
    else:
        data = _text_bytes(shared_prefix, "shared_prefix")
        shared = {"estimated_tokens": estimate_text_tokens(
            data.decode("utf-8")), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()}

    sized, seen_ids = [], set()
    for i, item in enumerate(prompts):
        pid, tokens, nbytes, digest = _size_item(item, i)
        if pid in seen_ids:
            raise PromptBudgetError(f"duplicate prompt id {pid}")
        seen_ids.add(pid)
        sized.append({"index": i, "id": pid, "estimated_tokens": tokens,
                      "bytes": nbytes, "sha256": digest})

    model_rows = []
    for model in _normalise_models(models):
        reserved, capped = _reserved(model, reserved_output_tokens)
        row = {"provider": model["provider"], "id": model["id"],
               "key": model["key"], "context_tokens": model["context_tokens"],
               "max_output_tokens": model["max_output_tokens"],
               "reserved_output_tokens": reserved,
               "reserved_capped": capped,
               "overhead_tokens": overhead_tokens,
               "shared_prefix_tokens": shared["estimated_tokens"],
               "usable_prompt_tokens": None, "feasible": False,
               "fits_all_single": False, "reason": None,
               "chunks_total": None, "prompts": [], "batch_packing": None}
        if not sized:
            row["reason"] = "empty_batch"
            model_rows.append(row)
            continue
        if model["context_tokens"] is None:
            row["reason"] = "unknown_context"
            model_rows.append(row)
            continue
        usable = (model["context_tokens"] - reserved - overhead_tokens
                  - shared["estimated_tokens"])
        row["usable_prompt_tokens"] = usable
        if usable <= 0:
            row["reason"] = "no_usable_tokens"
            row["prompts"] = [{
                "id": p["id"], "estimated_tokens": p["estimated_tokens"],
                "fits_single": False, "headroom_tokens": usable
                - p["estimated_tokens"],
                "overflow_tokens": p["estimated_tokens"] - usable,
                "chunks": None, "chunk_tokens": None,
                "chunk_tokens_min": None, "chunk_tokens_max": None}
                for p in sized]
            model_rows.append(row)
            continue
        chunks_total, fits_all = 0, True
        for p in sized:
            chunks, enumerated, lo, hi = _split(p["estimated_tokens"], usable)
            chunks_total += chunks
            fits = p["estimated_tokens"] <= usable
            fits_all = fits_all and fits
            row["prompts"].append({
                "id": p["id"], "estimated_tokens": p["estimated_tokens"],
                "fits_single": fits,
                "headroom_tokens": usable - p["estimated_tokens"],
                "overflow_tokens": max(0, p["estimated_tokens"] - usable),
                "chunks": chunks, "chunk_tokens": enumerated,
                "chunk_tokens_min": lo, "chunk_tokens_max": hi})
        # Next-fit packing of whole prompts, order preserved; oversize
        # prompts are listed for splitting instead of being packed.
        bins, oversize, current, current_tokens = [], [], [], 0
        for p in sized:
            if p["estimated_tokens"] > usable:
                oversize.append(p["id"])
                continue
            if current and current_tokens + p["estimated_tokens"] > usable:
                bins.append({"prompt_ids": current, "tokens": current_tokens,
                             "headroom_tokens": usable - current_tokens})
                current, current_tokens = [], 0
            current.append(p["id"])
            current_tokens += p["estimated_tokens"]
        if current:
            bins.append({"prompt_ids": current, "tokens": current_tokens,
                         "headroom_tokens": usable - current_tokens})
        row.update(feasible=True, fits_all_single=fits_all,
                   chunks_total=chunks_total,
                   batch_packing={"requests": len(bins), "bins": bins,
                                  "oversize_ids": oversize})
        model_rows.append(row)

    feasible = [r for r in model_rows if r["feasible"]]
    feasible.sort(key=lambda r: (not r["fits_all_single"], r["chunks_total"],
                                 r["context_tokens"], r["key"]))
    return {
        "kind": "prompt_budget_plan",
        "sends_nothing": True,
        "shared_prefix": shared,
        "overhead_tokens": overhead_tokens,
        "requested_reserved_output_tokens": reserved_output_tokens,
        "prompts": sized,
        "totals": {
            "prompts": len(sized),
            "estimated_tokens": sum(p["estimated_tokens"] for p in sized),
            "bytes": sum(p["bytes"] or 0 for p in sized),
            "max_prompt_tokens": max(
                (p["estimated_tokens"] for p in sized), default=0),
        },
        "models": model_rows,
        "ranking": [r["key"] for r in feasible],
        "recommended_model": feasible[0]["key"] if feasible else None,
    }


def format_plan(plan):
    """Counts-only text rendering of a plan (hashes truncated, no content)."""
    totals = plan["totals"]
    lines = [f"prompt budget plan: {totals['prompts']} prompt(s), "
             f"~{totals['estimated_tokens']} tokens, sends nothing"]
    for p in plan["prompts"]:
        digest = (p["sha256"] or "-")[:12]
        lines.append(f"  {p['id']}: ~{p['estimated_tokens']} tokens "
                     f"sha256={digest}")
    for m in plan["models"]:
        if m["feasible"]:
            lines.append(
                f"  {m['key']}: context={m['context_tokens']} "
                f"reserved={m['reserved_output_tokens']} "
                f"usable={m['usable_prompt_tokens']} "
                f"fits_all_single={m['fits_all_single']} "
                f"chunks_total={m['chunks_total']} "
                f"packed_requests={m['batch_packing']['requests']}")
        else:
            lines.append(f"  {m['key']}: infeasible ({m['reason']})")
    lines.append(f"recommended: {plan['recommended_model'] or 'none'}")
    return "\n".join(lines)
