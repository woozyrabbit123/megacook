"""Offline batch dedupe planner: how many model calls would a batch
*actually* need if identical requests were only sent once?

This wires together two existing pieces that previously never met before
a batch ran:

- :mod:`megacook.batch` template rendering / JSONL record parsing
  (``{field}`` placeholders only, stable record ids, strict JSON), and
- :mod:`megacook.cache` request normalisation / keying
  (``normalize_request`` + ``cache_key``), so "identical" here means
  exactly what the response cache would treat as identical -- same
  model, messages and completion-affecting options, under the same
  agent/trust/gate isolation.

It is a planner only: no network, no router call, no file writes, no
spend.  Run it before a batch to see total records vs unique calls and
how many duplicate calls dedupe (or a warm cache) would save.

Safety properties:

- prompt bodies are never echoed by default -- a plan carries cache
  keys (hashes), record ids, counts and prompt *lengths* only.
  ``include_prompts=True`` is an explicit opt-in for local inspection;
- malformed records, duplicate ids, missing template fields,
  unsupported placeholders, non-JSON values and unknown request
  options all fail closed with :class:`~megacook.batch.BatchError`
  before any plan is returned (a partial plan would understate the
  call count);
- input size, record count, nesting depth and total rendered size are
  bounded by the same caps :mod:`megacook.batch` enforces, so a huge
  or hostile input refuses instead of exhausting memory.
"""
from __future__ import annotations

import math

from .batch import (
    MAX_ID_CHARS,
    MAX_INPUT_BYTES,
    MAX_RECORD_DEPTH,
    MAX_RECORDS,
    MAX_TEMPLATE_BYTES,
    BatchError,
    parse_records,
    render_template,
    template_fields,
)
from .cache import KEY_FIELDS, cache_key, normalize_request

__all__ = ["plan_batch_dedupe", "plan_batch_dedupe_jsonl", "format_dedupe_plan",
           "MAX_TOTAL_RENDERED_CHARS", "MAX_OPTIONS_CHARS"]

# A template may repeat a large field, so per-prompt caps alone do not
# bound total work: cap the sum of rendered prompts for one plan.
MAX_TOTAL_RENDERED_CHARS = 64 * 1024 * 1024
MAX_OPTIONS_CHARS = 64 * 1024
_MAX_LABEL_CHARS = 512
# Options that would fight the planner's own model/messages construction.
_RESERVED_OPTIONS = ("model", "messages")


def _validate_label(value, name, *, allow_empty=False):
    if not isinstance(value, str) or len(value) > _MAX_LABEL_CHARS \
            or (not allow_empty and not value.strip()) \
            or any(ord(ch) < 0x20 or ord(ch) == 0x7f for ch in value):
        raise BatchError(f"{name} must be a plain string of at most "
                         f"{_MAX_LABEL_CHARS} chars")
    return value


def _plain_json_size(value, label):
    """Validate plain JSON data iteratively; return its string-char total.

    Iterative (with an ancestor set for cycles) so deeply nested or
    self-referential records fail closed instead of depending on the
    recursion behaviour of json.dumps / render_template.
    """
    total = 0
    nodes = 0
    # Stack entries: (value, depth, is_exit_marker).
    stack = [(value, 0, False)]
    ancestors = set()
    while stack:
        item, depth, is_exit = stack.pop()
        nodes += 1
        # A JSONL record line is capped at 1M chars, so no legitimate
        # record/options value approaches this many nodes.
        if nodes > 1_000_000:
            raise BatchError(f"{label} is too large; refusing")
        if is_exit:
            ancestors.discard(id(item))
            continue
        if depth > MAX_RECORD_DEPTH:
            raise BatchError(f"{label} is nested too deeply "
                             f"(over {MAX_RECORD_DEPTH} levels); refusing")
        if isinstance(item, dict):
            if id(item) in ancestors:
                raise BatchError(f"{label} is not plain JSON data; refusing")
            ancestors.add(id(item))
            stack.append((item, depth, True))
            for key, sub in item.items():
                if not isinstance(key, str):
                    raise BatchError(f"{label} is not plain JSON data; refusing")
                total += len(key)
                stack.append((sub, depth + 1, False))
        elif isinstance(item, list):
            if id(item) in ancestors:
                raise BatchError(f"{label} is not plain JSON data; refusing")
            ancestors.add(id(item))
            stack.append((item, depth, True))
            for sub in item:
                stack.append((sub, depth + 1, False))
        elif isinstance(item, str):
            total += len(item)
        elif isinstance(item, bool) or item is None or isinstance(item, int):
            pass
        elif isinstance(item, float):
            if not math.isfinite(item):
                raise BatchError(f"{label} is not plain JSON data; refusing")
        else:
            raise BatchError(f"{label} is not plain JSON data; refusing")
        if total > MAX_INPUT_BYTES:
            raise BatchError(f"{label} is too large "
                             f"(over {MAX_INPUT_BYTES} chars); refusing")
    return total


def _validated_records(records):
    """Normalise list/JSONL input to a validated list of record dicts."""
    if isinstance(records, str):
        records = parse_records(records)
    if not isinstance(records, (list, tuple)):
        raise BatchError("records must be a list of record objects or JSONL text")
    if not records:
        raise BatchError("input contains no records")
    if len(records) > MAX_RECORDS:
        raise BatchError(f"input has too many records "
                         f"(over {MAX_RECORDS}); refusing")
    seen = set()
    total_chars = 0
    out = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise BatchError(f"record {index} is not a JSON object")
        rid = record.get("id")
        if isinstance(rid, bool) or not isinstance(rid, (str, int)) or rid == "":
            raise BatchError(f"record {index} has no stable string/integer 'id'")
        if len(str(rid)) > MAX_ID_CHARS:
            raise BatchError(f"record {index} has an 'id' that is too long "
                             f"(over {MAX_ID_CHARS} chars); refusing")
        # Type-sensitive: id 1 and id "1" are distinct records, as in batch.
        key = (type(rid).__name__, rid)
        if key in seen:
            raise BatchError(f"duplicate record id {rid!r}")
        seen.add(key)
        total_chars += _plain_json_size(record, f"record {rid!r}")
        if total_chars > MAX_INPUT_BYTES:
            raise BatchError(f"input is too large "
                             f"(over {MAX_INPUT_BYTES} chars); refusing")
        out.append(record)
    return out


def _validated_options(request_options):
    if request_options is None:
        return {}
    if not isinstance(request_options, dict):
        raise BatchError("request_options must be an object or None")
    for name in request_options:
        if name in _RESERVED_OPTIONS:
            raise BatchError(f"request_options must not set {name!r}; "
                             "pass model= / the template instead")
        # An unknown option might change the completion; silently dropping
        # it (as normalize_request would) could merge distinct requests.
        if name not in KEY_FIELDS:
            raise BatchError(f"unknown request option {name!r}; refusing")
    if _plain_json_size(request_options, "request_options") > MAX_OPTIONS_CHARS:
        raise BatchError(f"request_options is too large "
                         f"(over {MAX_OPTIONS_CHARS} chars); refusing")
    return dict(request_options)


def plan_batch_dedupe(template, records, *, model="auto", agent="",
                      trust="public", gate="", request_options=None,
                      include_prompts=False) -> dict:
    """Plan dedupe for one batch template + records, entirely offline.

    ``records`` is a list of record dicts (each with a stable ``id``) or
    JSONL text parsed by :func:`megacook.batch.parse_records`.  Every
    record is rendered through ``template`` and keyed exactly as the
    response cache would key the resulting chat request.

    Returns a JSON-serialisable plan: totals (``total_records``,
    ``unique_calls``, ``duplicates_saved``, ``duplicate_groups``,
    ``savings_ratio``), the ``template_fields`` used, and ``groups`` in
    first-appearance order, each with its ``cache_key``,
    ``representative_record_id``, all ``record_ids``, ``count``,
    ``duplicates_saved`` and ``prompt_chars``.  Prompt bodies appear
    only with ``include_prompts=True``.
    """
    if not isinstance(template, str) or not template:
        raise BatchError("template must be non-empty text")
    if len(template) > MAX_TEMPLATE_BYTES:
        raise BatchError(f"template is too large "
                         f"(over {MAX_TEMPLATE_BYTES} chars); refusing")
    if not isinstance(include_prompts, bool):
        raise BatchError("include_prompts must be True or False")
    model = _validate_label(model, "model")
    agent = _validate_label(agent, "agent", allow_empty=True)
    trust = _validate_label(trust, "trust")
    gate = _validate_label(gate, "gate", allow_empty=True)
    options = _validated_options(request_options)
    fields = template_fields(template)  # unsupported placeholders fail closed
    validated = _validated_records(records)

    groups = []
    by_key = {}
    total_rendered = 0
    for record in validated:
        rid = record["id"]
        prompt = render_template(template, record, rid)
        total_rendered += len(prompt)
        if total_rendered > MAX_TOTAL_RENDERED_CHARS:
            raise BatchError(
                f"rendered prompts are too large in total "
                f"(over {MAX_TOTAL_RENDERED_CHARS} chars); refusing")
        body = {"model": model,
                "messages": [{"role": "user", "content": prompt}],
                **options}
        # normalize_request is the cache's own view of what matters;
        # keying the normalised body keeps planner and cache in lockstep.
        key = cache_key(normalize_request(body), agent, trust, gate)
        group = by_key.get(key)
        if group is None:
            group = {"cache_key": key,
                     "representative_record_id": rid,
                     "record_ids": [],
                     "count": 0,
                     "duplicates_saved": 0,
                     "prompt_chars": len(prompt)}
            if include_prompts:
                group["prompt"] = prompt
            by_key[key] = group
            groups.append(group)
        group["record_ids"].append(rid)
        group["count"] += 1
        group["duplicates_saved"] = group["count"] - 1

    total = len(validated)
    unique = len(groups)
    return {
        "kind": "batch_dedupe_plan",
        "model": model,
        "template_fields": fields,
        "total_records": total,
        "unique_calls": unique,
        "duplicates_saved": total - unique,
        "duplicate_groups": sum(1 for g in groups if g["count"] > 1),
        "savings_ratio": (total - unique) / total,
        "groups": groups,
    }


def plan_batch_dedupe_jsonl(template, text, **kwargs) -> dict:
    """``plan_batch_dedupe`` for JSONL text (parsed strictly, as batch does)."""
    if not isinstance(text, str):
        raise BatchError("input must be UTF-8 JSONL text")
    return plan_batch_dedupe(template, text, **kwargs)


def format_dedupe_plan(plan) -> str:
    """One-screen, prompt-free summary of a plan from ``plan_batch_dedupe``."""
    if not isinstance(plan, dict) or plan.get("kind") != "batch_dedupe_plan" \
            or not isinstance(plan.get("groups"), list):
        raise BatchError("not a batch dedupe plan")
    try:
        lines = [
            f"records: {plan['total_records']}  "
            f"unique calls: {plan['unique_calls']}  "
            f"duplicates saved: {plan['duplicates_saved']} "
            f"({plan['savings_ratio']:.1%})",
        ]
        for group in plan["groups"]:
            if group["count"] > 1:
                ids = ", ".join(str(rid) for rid in group["record_ids"])
                lines.append(
                    f"  x{group['count']}  {group['cache_key'][:12]}  ids: {ids}")
    except (KeyError, TypeError, ValueError):
        raise BatchError("not a batch dedupe plan") from None
    return "\n".join(lines)
