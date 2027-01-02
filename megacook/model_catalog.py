"""Offline merged free-model catalogue from saved/injected payloads.

``freewatch`` knows how to extract free ids from each provider catalogue
shape and ``quality`` knows how to reorder already-gated candidates, but
nothing combined them: an operator holding saved catalogue payloads (or a
test injecting them) had to diff each source by hand.  This module is that
wiring, and nothing more:

- Input is *only* caller-supplied payloads.  Nothing here fetches, opens a
  socket, reads config files, or writes anywhere.
- Each payload goes through the matching ``freewatch.EXTRACTORS`` extractor,
  so "free" means exactly what freewatch means per source (openrouter/zen:
  zero price in the catalogue; nvidia: free-trial endpoint policy; gemini:
  unverified, no pricing in its catalogue).  Entries carry that
  ``verification`` label and ``proven_zero`` so unverified ids are never
  presented as price-proven.
- Fail closed, per source: a malformed payload, an unknown source name, an
  oversized entry list, or a catalogue yielding zero free ids marks only
  that source unavailable (mirroring freewatch's empty-catalogue refusal).
  Other sources still merge, and an unavailable/absent source never causes
  its current models to be reported as removed -- absence of evidence is
  not evidence of removal.
- Paid evidence wins over free evidence for the same provider/id.  If a
  duplicate entry for an admitted id is skipped by the extractor, or carries
  any non-zero/malformed price field anywhere in its ``pricing``/``cost``
  subtree (including sources whose extractor ignores pricing), the id is
  dropped and reported under ``dropped_conflicts``.  A ``:free`` name or one
  zero-priced duplicate never overrides a paid duplicate (£0 wall).
- Duplicate ids (within a payload, or the same source supplied twice)
  dedupe to one entry recording every contributing source.
- When a ``quality.QualityStore`` (or anything with its ``summary`` API) is
  supplied, entries are ranked with ``quality.explain_order`` for the given
  task category; models below its minimum-sample gate keep neutral quality
  and their deterministic merge order.  Ranking only reorders the merged
  free list -- it can never admit a model.  A broken quality store degrades
  to unranked order with a warning, never to a crashed merge.
- ``added`` / ``removed`` / ``unchanged`` diff the merged catalogue against
  the current config models (a parsed config dict, a provider -> ids
  mapping, ``(provider, id)`` pairs, or ``"provider/id"`` strings).
  ``removed`` only covers providers whose source merged successfully.

The result is a plain JSON-serialisable dict; applying it (editing config,
allowlisting) remains a human decision elsewhere.
"""
from __future__ import annotations

import math
import unicodedata

from . import freewatch
from .quality import explain_order, normalize_category

SCHEMA = "megacook.model_catalog/1"

# Injected payloads bypass freewatch's fetch byte cap, so bound the work a
# hostile/broken payload can cause here instead.  Real catalogues are far
# smaller; exceeding the cap fails that source closed.
MAX_ENTRIES_PER_SOURCE = 20_000
MAX_PAYLOADS = 256
_MAX_PRICE_NODES = 10_000


class CatalogError(ValueError):
    """Caller error (e.g. an invalid quality category), not bad payload data."""


def _valid_id(mid):
    return (isinstance(mid, str) and bool(mid) and not any(
        ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf", "Cs")
        for ch in mid))


def _is_zero_price(value, *, allow_string):
    """Mirror freewatch's price evidence rule: finite, non-bool zero only."""
    if isinstance(value, bool):
        return False
    if isinstance(value, str):
        if not allow_string:
            return False
    elif not isinstance(value, (int, float)):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return math.isfinite(number) and number == 0


def _price_evidence_bad(entry):
    """True if an entry carries any non-zero/malformed price evidence.

    Scans ``pricing``/``cost`` subtrees iteratively (bounded) for price
    values: every leaf under ``pricing``, and every ``price`` value under
    ``cost``.  String prices count as evidence only in the openrouter
    ``pricing`` shape (freewatch's rule); a string price under ``cost`` is
    malformed evidence, hence bad.  Overflow of the node bound is bad too:
    when in doubt, not free.
    """
    if not isinstance(entry, dict):
        return False
    stack = []
    if "pricing" in entry:
        stack.append((entry["pricing"], True, True))   # value, allow_string, leaf-is-price
    if "cost" in entry:
        stack.append((entry["cost"], False, False))
    nodes = 0
    while stack:
        value, allow_string, leaf_is_price = stack.pop()
        nodes += 1
        if nodes > _MAX_PRICE_NODES:
            return True
        if isinstance(value, dict):
            for key, sub in value.items():
                stack.append((sub, allow_string, leaf_is_price or key == "price"))
        elif isinstance(value, list):
            stack.extend((sub, allow_string, leaf_is_price) for sub in value)
        elif leaf_is_price and not _is_zero_price(value, allow_string=allow_string):
            return True
    return False


def _raw_entries(payload):
    """Entry dicts from either catalogue shape, or [] if shape is wrong.

    Only used for the paid-duplicate scan; the extractor itself is the
    authority on whether the payload shape is acceptable.
    """
    if not isinstance(payload, dict):
        return []
    for key in ("data", "models"):
        entries = payload.get(key)
        if isinstance(entries, list):
            return [e for e in entries if isinstance(e, dict)]
    return []


def _entry_id(source, entry):
    if source == "gemini":
        name = entry.get("name")
        if not isinstance(name, str):
            return None
        return name[len("models/"):] if name.startswith("models/") else name
    mid = entry.get("id")
    return mid if isinstance(mid, str) else None


def _payload_items(payloads):
    """Normalise payloads to [(source, payload)] preserving caller order.

    Accepts a mapping source -> payload, or an iterable of (source, payload)
    pairs (the latter allows the same source twice, e.g. two saved
    snapshots that must dedupe/conflict-check against each other).
    """
    if payloads is None:
        return []
    if isinstance(payloads, dict):
        return list(payloads.items())
    items = []
    for item in payloads:
        if len(items) >= MAX_PAYLOADS:
            raise CatalogError(f"too many payloads (>{MAX_PAYLOADS})")
        if not (isinstance(item, (tuple, list)) and len(item) == 2):
            raise CatalogError(
                "payloads must be a mapping or (source, payload) pairs")
        items.append((item[0], item[1]))
    return items


def current_from_config(cfg):
    """provider -> [ids] from a parsed config dict's providers table.

    Disabled models still count as current: they are in the config, so a
    catalogue listing them is not an addition.  Malformed fragments are
    ignored rather than crashing the diff.
    """
    out = {}
    providers = cfg.get("providers") if isinstance(cfg, dict) else None
    if not isinstance(providers, dict):
        return out
    for provider, spec in providers.items():
        if not _valid_id(provider) or not isinstance(spec, dict):
            continue
        models = spec.get("models")
        if not isinstance(models, list):
            continue
        ids = [m["id"] for m in models
               if isinstance(m, dict) and _valid_id(m.get("id"))]
        if ids:
            out[provider] = ids
    return out


def _normalise_current(current, cfg):
    """Set of (provider, id) from any accepted current-models shape."""
    pairs = set()
    if cfg is not None:
        for provider, ids in current_from_config(cfg).items():
            pairs.update((provider, mid) for mid in ids)
    if current is None:
        return pairs
    if isinstance(current, str):
        current = [current]
    if isinstance(current, dict):
        # Either a parsed config dict or a provider -> ids/dicts mapping.
        if isinstance(current.get("providers"), dict):
            for provider, ids in current_from_config(current).items():
                pairs.update((provider, mid) for mid in ids)
            return pairs
        for provider, ids in current.items():
            if not _valid_id(provider):
                continue
            if isinstance(ids, (str, dict)):
                ids = [ids]
            try:
                iterator = iter(ids)
            except TypeError:
                continue
            for item in iterator:
                mid = item.get("id") if isinstance(item, dict) else item
                if _valid_id(mid):
                    pairs.add((provider, mid))
        return pairs
    for item in current:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            provider, mid = item
        elif isinstance(item, str) and "/" in item:
            provider, mid = item.split("/", 1)
        else:
            continue
        if _valid_id(provider) and _valid_id(mid):
            pairs.add((provider, mid))
    return pairs


def merge_catalog(payloads, *, current=None, cfg=None, quality_store=None,
                  category="code", now=None):
    """Merge injected free-catalogue payloads into one ranked catalogue.

    ``payloads``: mapping source -> payload, or (source, payload) pairs;
    source names are freewatch's (``openrouter``, ``nvidia``, ``gemini``,
    ``zen``).  ``current``/``cfg``: current config models to diff against
    (see module docstring).  ``quality_store`` + ``category``: optional
    quality ranking via ``quality.explain_order`` (``cfg`` doubles as its
    ranking config when it carries a ``[ranking]`` table).
    """
    if quality_store is not None and not normalize_category(category):
        raise CatalogError(f"invalid quality category {category!r}")

    entries = {}          # (provider, id) -> entry dict, first-seen order
    conflicts = set()     # (provider, id) with paid/skipped duplicate evidence
    source_state = {}     # source -> accumulator, rendered at the end
    ok_providers = set()

    def fail(source, message):
        state = source_state.setdefault(source, {
            "ok": False, "admitted": set(), "skipped": {}, "errors": []})
        state["errors"].append(message)

    for source, payload in _payload_items(payloads):
        if not isinstance(source, str) or source not in freewatch.EXTRACTORS:
            label = source if _valid_id(source) else type(source).__name__
            fail(str(label), f"unknown source {label!r} (refused)")
            continue
        provider = freewatch.SOURCES[source]["provider"]
        raw = _raw_entries(payload)
        raw_count = max(
            (len(payload[key]) for key in ("data", "models")
             if isinstance(payload, dict)
             and isinstance(payload.get(key), list)),
            default=0)
        if raw_count > MAX_ENTRIES_PER_SOURCE:
            fail(source, f"{source}: catalogue exceeds "
                         f"{MAX_ENTRIES_PER_SOURCE} entries (refused)")
            continue
        try:
            ids, skipped = freewatch.EXTRACTORS[source](payload)
        except freewatch.WatchError as exc:
            fail(source, str(exc))
            continue
        except Exception as exc:  # malformed shape: fail this source closed
            fail(source, f"{source}: catalogue could not be processed "
                         f"({type(exc).__name__})")
            continue

        admitted = []
        seen_here = set()
        for mid in ids:
            if _valid_id(mid) and mid not in seen_here:
                seen_here.add(mid)
                admitted.append(mid)
        # Paid evidence wins, in any order and across payloads: record
        # every skipped id and every id any entry prices non-zero or
        # malformed; if that provider/id is admitted by this or any other
        # payload it is dropped at the end.  (A price that later drops to
        # zero therefore needs a fresh merge without the stale payload --
        # conservative, per the £0 wall.)
        for mid in skipped:
            if _valid_id(mid):
                conflicts.add((provider, mid))
        for entry in raw:
            mid = _entry_id(source, entry)
            if _valid_id(mid) and _price_evidence_bad(entry):
                conflicts.add((provider, mid))

        state = source_state.setdefault(source, {
            "ok": False, "admitted": set(), "skipped": {}, "errors": []})
        state["skipped"].update(skipped)
        if not admitted:
            # freewatch refuses an empty catalogue rather than treating
            # every current model as gone; same here.  An earlier good
            # payload for this source still stands.
            state["errors"].append(
                f"{source}: catalogue returned no free ids "
                "(refused; removals unknown)")
            continue

        state["ok"] = True
        state["admitted"].update(admitted)
        ok_providers.add(provider)
        verification = freewatch.SOURCES[source]["free"]
        for mid in admitted:
            key = (provider, mid)
            entry = entries.get(key)
            if entry is None:
                entry = entries[key] = {
                    "provider": provider,
                    "id": mid,
                    "model": f"{provider}/{mid}",
                    "sources": [],
                    "verification": verification,
                    "proven_zero": verification == "price_zero",
                }
            if source not in entry["sources"]:
                entry["sources"].append(source)
            # Strongest evidence wins for the label: a price-proven listing
            # of the same provider/id outranks an unverified one.
            if verification == "price_zero":
                entry["verification"] = verification
                entry["proven_zero"] = True

    sources = {}
    for source, state in source_state.items():
        if state["ok"]:
            row = {
                "ok": True,
                "provider": freewatch.SOURCES[source]["provider"],
                "verification": freewatch.SOURCES[source]["free"],
                "catalogue": len(state["admitted"]),
                "skipped": state["skipped"],
            }
            if state["errors"]:
                row["errors"] = state["errors"]
        else:
            row = {"ok": False,
                   "error": state["errors"][0] if state["errors"] else "unavailable"}
            if len(state["errors"]) > 1:
                row["errors"] = state["errors"]
            if state["skipped"]:
                row["skipped"] = state["skipped"]
        sources[source] = row

    models = [entry for key, entry in entries.items() if key not in conflicts]
    dropped = sorted(f"{p}/{m}" for p, m in conflicts if (p, m) in entries)

    current_pairs = _normalise_current(current, cfg)
    merged_pairs = {(e["provider"], e["id"]) for e in models}
    for entry in models:
        entry["in_current"] = (entry["provider"], entry["id"]) in current_pairs
    added = [e["model"] for e in models if not e["in_current"]]
    unchanged = sorted(f"{p}/{m}" for p, m in merged_pairs & current_pairs)
    removed = sorted(
        f"{p}/{m}" for p, m in current_pairs - merged_pairs
        if p in ok_providers)

    warnings = []
    ranked = False
    if quality_store is not None and models:
        candidates = [(e["provider"], e["id"]) for e in models]
        try:
            rows = explain_order(candidates, category=category,
                                 quality_store=quality_store, cfg=cfg, now=now)
        except Exception as exc:  # ranking is advisory; never lose the merge
            warnings.append(
                f"quality ranking unavailable ({type(exc).__name__}); "
                "merge order kept")
            rows = None
        if rows is not None:
            by_pair = {(e["provider"], e["id"]): e for e in models}
            ordered = []
            for row in rows:
                entry = by_pair.pop((row["provider"], row["id"]), None)
                if entry is None:
                    continue
                entry["quality"] = row["quality"]
                entry["quality_sufficient"] = row["sufficient"]
                entry["quality_samples"] = row["samples"]
                entry["quality_combined"] = row["combined"]
                ordered.append(entry)
            ordered.extend(by_pair.values())  # defensive; should be empty
            models = ordered
            added = [e["model"] for e in models if not e["in_current"]]
            ranked = True

    return {
        "schema": SCHEMA,
        "models": models,
        "added": added,
        "removed": removed,
        "unchanged": unchanged,
        "dropped_conflicts": dropped,
        "sources": sources,
        "ranked_by_quality": ranked,
        "category": normalize_category(category) if quality_store else None,
        "warnings": warnings,
        "counts": {
            "models": len(models),
            "added": len(added),
            "removed": len(removed),
            "unchanged": len(unchanged),
            "dropped_conflicts": len(dropped),
            "sources_ok": sum(1 for s in sources.values() if s.get("ok")),
            "sources_unavailable": sum(
                1 for s in sources.values() if not s.get("ok")),
        },
    }
