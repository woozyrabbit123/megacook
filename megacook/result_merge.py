"""Offline result-merge plan for batch outputs.

Several ``megacook batch`` runs (reruns, different models, a resumed run
next to the original) each leave a JSONL file of
``{"id", "status", "model", "result"}`` rows.  Before anything is merged
for real, this module answers, entirely offline: for each record id, which
result would win, where do sources agree (duplicates), where do they
disagree (conflicts), and which rows are unusable (invalid)?

Composition, not reinvention:

- row shape/status come from ``megacook.batch`` output;
- an optional JSON Schema is checked with ``megacook.structured``
  (``validate_schema`` plus single-fence normalisation), parsing result
  JSON strictly (duplicate keys / NaN / Infinity are invalid);
- model quality comes from an explicit ``{model: score}`` mapping or a
  ``megacook.quality.QualityStore``-shaped object (``summary(model,
  category)``), with the quality module's neutral prior for unknown models.

Winner order per id, deterministic: (1) consensus -- the result hash
present in the most *distinct* sources wins, so repeating a row inside one
source cannot inflate it; (2) higher model quality (unknown = prior);
(3) quality known over unknown; (4) earlier source; (5) earlier row.
Winners are listed in first-seen id order (batch order), with the reason
the winner beat the best different-hash candidate.

Safety: the plan reports only ids, source labels, models, SHA-256 hashes
and sizes.  Result text, error text, raw unknown statuses and schema error
messages (which can quote values) are never echoed -- only counts/reasons.
Nothing is written, no network, no model calls: this is a plan, and
applying it is a separate, explicit step.  Linux, standard library only.

CLI: ``python -m megacook.result_merge [--json] [--schema FILE]
[--quality FILE] [--expected FILE] SOURCE.jsonl...`` where ``--quality``
is a JSON ``{model: score}`` object and ``--expected`` is the batch input
JSONL whose ids must all have winners.  Exit 0 = clean plan, 1 = plan
needs review (conflicts, exclusions, unresolved/missing ids), 2 = usage
or caller-file error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from .quality import PRIOR_QUALITY, normalize_category
from .structured import strip_single_fence, validate_schema

MAX_SOURCES = 64
MAX_TOTAL_ROWS = 100_000          # matches batch.MAX_RECORDS scale
MAX_ID_CHARS = 512                # matches batch.MAX_ID_CHARS
MAX_LABEL_CHARS = 512
MAX_MODEL_CHARS = 256
MAX_RESULT_CHARS = 4 * 1024 * 1024   # matches batch.MAX_REPLY_BYTES scale
MAX_QUALITY_MODELS = 10_000
MAX_SOURCE_BYTES = 64 * 1024 * 1024  # matches batch.MAX_INPUT_BYTES
MAX_AUX_BYTES = 1024 * 1024
_KNOWN_STATUSES = frozenset({"ok", "error", "pending", "cancelled"})


class ResultMergeError(ValueError):
    """Caller error (bad sources/schema/quality); never quotes result text."""


def _has_control(text: str) -> bool:
    return any(ord(c) < 32 or ord(c) == 127 for c in text)


def _valid_id(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return False
    if isinstance(value, str) and (not value or _has_control(value)):
        return False
    return len(str(value)) <= MAX_ID_CHARS


def _id_key(value) -> str:
    # 1 and "1" are distinct ids, as in batch._record_key.
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _strict_loads(text: str):
    """json.loads with duplicate keys / NaN / Infinity rejected."""
    def obj(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError("duplicate object key")
            out[key] = value
        return out

    def constant(_name):
        raise ValueError("non-JSON constant")

    def finite_float(raw):
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return value

    return json.loads(text, object_pairs_hook=obj,
                      parse_constant=constant, parse_float=finite_float)


def _unit_score(score):
    """Float in [0, 1] or None; huge ints / NaN / inf fail closed."""
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    if not 0 <= score <= 1:  # also rejects NaN, inf and huge ints
        return None
    return float(score)


def _check_quality_scores(scores) -> dict:
    if not isinstance(scores, dict):
        raise ResultMergeError("quality_scores must be an object")
    if len(scores) > MAX_QUALITY_MODELS:
        raise ResultMergeError("quality_scores has too many models")
    out = {}
    for model, score in scores.items():
        if not isinstance(model, str) or not model \
                or len(model) > MAX_MODEL_CHARS or _has_control(model):
            raise ResultMergeError("quality_scores has an invalid model name")
        unit = _unit_score(score)
        if unit is None:
            raise ResultMergeError(
                "quality scores must be finite numbers in [0, 1]")
        out[model] = unit
    return out


class _Quality:
    """(score, known) per model from a mapping or a QualityStore shape."""

    def __init__(self, scores, store, category):
        if scores is not None and store is not None:
            raise ResultMergeError(
                "pass quality_scores or quality_store, not both")
        self._scores = _check_quality_scores(scores) \
            if scores is not None else None
        self._store = store
        self._category = None
        self._cache = {}
        if store is not None:
            if not callable(getattr(store, "summary", None)):
                raise ResultMergeError(
                    "quality_store must provide summary(model, category)")
            self._category = normalize_category(category)
            if not self._category:
                raise ResultMergeError(
                    "quality_store needs a valid category")
        elif category is not None:
            raise ResultMergeError("category only applies to quality_store")

    def lookup(self, model):
        if model is None:
            return PRIOR_QUALITY, False
        if model not in self._cache:
            self._cache[model] = self._lookup(model)
        return self._cache[model]

    def _lookup(self, model):
        if self._scores is not None:
            if model in self._scores:
                return self._scores[model], True
            return PRIOR_QUALITY, False
        if self._store is not None:
            try:
                summary = self._store.summary(model, self._category)
            except Exception:
                raise ResultMergeError(
                    "quality_store summary failed") from None
            if not isinstance(summary, dict):
                raise ResultMergeError("quality_store summary is not an object")
            unit = _unit_score(summary.get("quality"))
            if unit is None:
                raise ResultMergeError(
                    "quality_store quality is not in [0, 1]")
            return unit, bool(summary.get("sufficient"))
        return PRIOR_QUALITY, False


def _normalise_sources(sources):
    """[(label, [(index, row)], [pre-excluded])] with caller errors raised."""
    if isinstance(sources, (str, bytes, dict)) or sources is None:
        raise ResultMergeError("sources must be a sequence of (label, rows)")
    try:
        items = list(sources)
    except TypeError:
        raise ResultMergeError(
            "sources must be a sequence of (label, rows)") from None
    if not items:
        raise ResultMergeError("at least one source is required")
    if len(items) > MAX_SOURCES:
        raise ResultMergeError(f"too many sources (over {MAX_SOURCES})")
    out, labels, total = [], set(), 0
    for item in items:
        pre_excluded = []
        if isinstance(item, dict):
            label, rows = item.get("label"), item.get("rows")
            pre_excluded = item.get("_pre_excluded") or []
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            label, rows = item
        else:
            raise ResultMergeError("each source must be (label, rows)")
        if not isinstance(label, str) or not label \
                or len(label) > MAX_LABEL_CHARS or _has_control(label):
            raise ResultMergeError("source label is invalid")
        if label in labels:
            raise ResultMergeError("duplicate source label")
        labels.add(label)
        if isinstance(rows, (str, bytes, dict)) or rows is None:
            raise ResultMergeError("source rows must be a sequence of objects")
        try:
            row_list = list(rows)
        except TypeError:
            raise ResultMergeError(
                "source rows must be a sequence of objects") from None
        total += len(row_list) + len(pre_excluded)
        if total > MAX_TOTAL_ROWS:
            raise ResultMergeError(
                f"too many rows in total (over {MAX_TOTAL_ROWS})")
        if isinstance(item, dict) and item.get("_indexed"):
            # CLI rows carry their original line index.
            indexed = []
            for entry in row_list:
                if not (isinstance(entry, tuple) and len(entry) == 2
                        and isinstance(entry[0], int)
                        and not isinstance(entry[0], bool)
                        and entry[0] >= 0):
                    raise ResultMergeError("indexed rows are malformed")
                indexed.append(entry)
            for entry in pre_excluded:
                if not (isinstance(entry, dict)
                        and entry.get("source") == label
                        and isinstance(entry.get("index"), int)
                        and entry.get("reason") == "invalid_json"
                        and entry.get("id") is None):
                    raise ResultMergeError("pre-excluded rows are malformed")
        elif pre_excluded:
            raise ResultMergeError("pre-excluded rows are malformed")
        else:
            indexed = [(i, r) for i, r in enumerate(row_list)]
        out.append((label, indexed, list(pre_excluded)))
    return out


def _schema_error_count(result: str, schema) -> int:
    text = strip_single_fence(result)
    try:
        value = _strict_loads(text if text is not None else result.strip())
    except (ValueError, RecursionError):
        return 1
    # Error strings can quote the value (enum); only the count is reported.
    return len(validate_schema(value, schema))


def _candidate(row, label, source_order, index, schema, quality):
    """(candidate, excluded-entry); exactly one is not None."""
    def excluded(reason, rid=None, **extra):
        return None, {"source": label, "index": index, "id": rid,
                      "reason": reason, **extra}

    if not isinstance(row, dict):
        return excluded("not_object")
    rid = row.get("id")
    if not _valid_id(rid):
        return excluded("invalid_id")
    status = row.get("status")
    if status != "ok":
        return excluded("status_not_ok", rid,
                        status=status if isinstance(status, str)
                        and status in _KNOWN_STATUSES else "unknown")
    result = row.get("result")
    if not isinstance(result, str):
        return excluded("result_not_text", rid)
    if len(result) > MAX_RESULT_CHARS:
        return excluded("result_too_large", rid)
    if not result.strip():
        return excluded("empty_result", rid)
    model = row.get("model")
    if model is not None and (not isinstance(model, str) or not model
                              or len(model) > MAX_MODEL_CHARS
                              or _has_control(model)):
        return excluded("invalid_model", rid)
    if schema is not None:
        errors = _schema_error_count(result, schema)
        if errors:
            return excluded("schema_invalid", rid,
                            schema_error_count=errors)
    encoded = result.encode("utf-8", "surrogatepass")
    score, known = quality.lookup(model)
    return {
        "id": rid, "key": _id_key(rid), "source": label,
        "source_order": source_order, "index": index, "model": model,
        "result_sha256": hashlib.sha256(encoded).hexdigest(),
        "result_chars": len(result), "result_bytes": len(encoded),
        "quality": round(score, 6), "quality_known": known,
    }, None


def plan_result_merge(sources, *, schema=None, quality_scores=None,
                      quality_store=None, category=None,
                      expected_ids=None) -> dict:
    """Build the merge plan described in the module docstring.  Pure."""
    if schema is not None and not isinstance(schema, dict):
        raise ResultMergeError("schema must be a JSON Schema object")
    if schema == {}:
        schema = None  # empty schema constrains nothing, not even JSON-ness
    quality = _Quality(quality_scores, quality_store, category)
    normalised = _normalise_sources(sources)

    expected, expected_keys = [], set()
    if expected_ids is not None:
        if isinstance(expected_ids, (str, bytes, dict)):
            raise ResultMergeError("expected_ids must be a sequence of ids")
        try:
            expected = list(expected_ids)
        except TypeError:
            raise ResultMergeError(
                "expected_ids must be a sequence of ids") from None
        if len(expected) > MAX_TOTAL_ROWS:
            raise ResultMergeError("too many expected ids")
        for rid in expected:
            if not _valid_id(rid):
                raise ResultMergeError("expected_ids contains an invalid id")
            if _id_key(rid) in expected_keys:
                raise ResultMergeError("expected_ids contains a duplicate id")
            expected_keys.add(_id_key(rid))

    excluded, by_id, id_order, seen_ids = [], {}, [], {}
    source_rows = []
    for order, (label, indexed, pre_excluded) in enumerate(normalised):
        valid = 0
        pending = list(pre_excluded)
        for index, row in indexed:
            cand, bad = _candidate(row, label, order, index, schema, quality)
            if bad is not None:
                pending.append(bad)
                if bad["id"] is not None and _id_key(bad["id"]) not in seen_ids:
                    seen_ids[_id_key(bad["id"])] = bad["id"]
                    id_order.append(_id_key(bad["id"]))
                continue
            valid += 1
            if cand["key"] not in seen_ids:
                seen_ids[cand["key"]] = cand["id"]
                id_order.append(cand["key"])
            by_id.setdefault(cand["key"], []).append(cand)
        pending.sort(key=lambda e: e["index"])
        excluded.extend(pending)
        source_rows.append({
            "label": label, "rows": len(indexed) + len(pre_excluded),
            "valid": valid, "excluded": len(pending)})

    winners, conflicts, duplicates, unresolved = [], [], [], []
    for key in id_order:
        cands = by_id.get(key)
        if not cands:
            unresolved.append(seen_ids[key])
            continue
        # Consensus = distinct sources per hash; duplicates = rows per hash.
        hash_sources, hash_rows = {}, {}
        for cand in cands:
            hash_sources.setdefault(cand["result_sha256"], set()).add(
                cand["source"])
            hash_rows[cand["result_sha256"]] = \
                hash_rows.get(cand["result_sha256"], 0) + 1
        for cand in cands:
            cand["consensus_sources"] = len(hash_sources[cand["result_sha256"]])
        ranked = sorted(cands, key=lambda c: (
            -c["consensus_sources"], -c["quality"],
            not c["quality_known"], c["source_order"], c["index"]))
        winner = ranked[0]
        rivals = [c for c in ranked[1:]
                  if c["result_sha256"] != winner["result_sha256"]]
        if not rivals:
            reason = "consensus" if winner["consensus_sources"] > 1 \
                else "only_candidate"
        elif winner["consensus_sources"] > rivals[0]["consensus_sources"]:
            reason = "consensus"
        elif winner["quality"] != rivals[0]["quality"] \
                or winner["quality_known"] != rivals[0]["quality_known"]:
            reason = "quality"
        else:
            reason = "source_order"
        hashes_by_source = {}
        for cand in cands:
            hashes_by_source.setdefault(cand["source"], set()).add(
                cand["result_sha256"])
        intra = any(len(h) > 1 for h in hashes_by_source.values())
        winners.append({
            "id": winner["id"], "source": winner["source"],
            "model": winner["model"],
            "result_sha256": winner["result_sha256"],
            "result_chars": winner["result_chars"],
            "result_bytes": winner["result_bytes"],
            "quality": winner["quality"],
            "quality_known": winner["quality_known"],
            "consensus_sources": winner["consensus_sources"],
            "candidates": len(cands),
            "distinct_hashes": len(hash_rows),
            "duplicate_rows": hash_rows[winner["result_sha256"]] - 1,
            "conflict": bool(rivals),
            "intra_source_conflict": intra,
            "reason": reason,
        })
        first_seen_hash = {}
        for pos, cand in enumerate(cands):
            first_seen_hash.setdefault(cand["result_sha256"], pos)
        for digest in sorted(hash_rows, key=first_seen_hash.get):
            if hash_rows[digest] > 1:
                duplicates.append({
                    "id": winner["id"], "result_sha256": digest,
                    "rows": hash_rows[digest],
                    "sources": [s["label"] for s in source_rows
                                if s["label"] in hash_sources[digest]]})
        if rivals:
            conflicts.append({
                "id": winner["id"], "distinct_hashes": len(hash_rows),
                "candidates": [{
                    "source": c["source"], "model": c["model"],
                    "result_sha256": c["result_sha256"],
                    "result_chars": c["result_chars"],
                    "result_bytes": c["result_bytes"],
                    "quality": c["quality"],
                    "quality_known": c["quality_known"],
                    "consensus_sources": c["consensus_sources"],
                    "selected": c is winner,
                } for c in ranked]})

    winner_keys = {_id_key(w["id"]) for w in winners}
    missing = [rid for rid in expected if _id_key(rid) not in winner_keys]
    empty_sources = [s["label"] for s in source_rows if s["rows"] == 0]
    complete = not unresolved and not missing and not empty_sources
    return {
        "kind": "result_merge_plan", "version": 1,
        "dry_run": True, "writes_nothing": True,
        "sources": source_rows,
        "totals": {
            "sources": len(source_rows),
            "rows": sum(s["rows"] for s in source_rows),
            "valid": sum(s["valid"] for s in source_rows),
            "excluded": len(excluded),
            "ids": len(id_order), "winners": len(winners),
            "duplicates": len(duplicates), "conflicts": len(conflicts),
            "unresolved": len(unresolved), "missing": len(missing),
        },
        "winners": winners, "conflicts": conflicts,
        "duplicates": duplicates, "excluded": excluded,
        "unresolved": unresolved, "missing": missing,
        "empty_sources": empty_sources,
        "complete": complete,
        "needs_review": bool(conflicts or excluded or not complete),
    }


# ---------------------------------------------------------------------------
# CLI (read-only)
# ---------------------------------------------------------------------------

def _read_bounded(path, cap, label) -> str:
    try:
        with open(path, "rb") as handle:
            data = handle.read(cap + 1)
    except OSError:
        raise ResultMergeError(f"cannot read {label} file") from None
    if len(data) > cap:
        raise ResultMergeError(f"{label} file is too large (over {cap} bytes)")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise ResultMergeError(f"{label} file must be UTF-8 text") from None


def _load_source(path):
    """Source dict; malformed JSONL lines become invalid_json exclusions."""
    text = _read_bounded(path, MAX_SOURCE_BYTES, "source")
    rows, pre_excluded = [], []
    for index, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        try:
            rows.append((index, _strict_loads(line)))
        except (ValueError, RecursionError):
            pre_excluded.append({"source": path, "index": index, "id": None,
                                 "reason": "invalid_json"})
    return {"label": path, "rows": rows, "_indexed": True,
            "_pre_excluded": pre_excluded}


def _load_json_object(path, label):
    text = _read_bounded(path, MAX_AUX_BYTES, label)
    try:
        value = _strict_loads(text)
    except (ValueError, RecursionError):
        raise ResultMergeError(f"{label} file is not valid JSON") from None
    if not isinstance(value, dict):
        raise ResultMergeError(f"{label} file must contain a JSON object")
    return value


def _load_expected(path):
    text = _read_bounded(path, MAX_SOURCE_BYTES, "expected")
    ids = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = _strict_loads(line)
        except (ValueError, RecursionError):
            raise ResultMergeError(
                "expected file is not valid JSONL") from None
        if not isinstance(record, dict) or not _valid_id(record.get("id")):
            raise ResultMergeError(
                "expected file rows must be objects with a valid id")
        ids.append(record["id"])
    if not ids:
        raise ResultMergeError("expected file contains no records")
    return ids


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m megacook.result_merge",
        description="Offline merge plan for batch result JSONL files. "
                    "Reports hashes/sizes only; writes nothing.")
    parser.add_argument("--json", action="store_true",
                        help="print the plan as JSON")
    parser.add_argument("--schema", metavar="FILE",
                        help="JSON Schema results must satisfy")
    parser.add_argument("--quality", metavar="FILE",
                        help='JSON object mapping model to score in [0, 1]')
    parser.add_argument("--expected", metavar="FILE",
                        help="batch input JSONL; every id needs a winner")
    parser.add_argument("sources", nargs="+", metavar="SOURCE.jsonl")
    args = parser.parse_args(argv)
    try:
        plan = plan_result_merge(
            [_load_source(p) for p in args.sources],
            schema=_load_json_object(args.schema, "schema")
            if args.schema else None,
            quality_scores=_load_json_object(args.quality, "quality")
            if args.quality else None,
            expected_ids=_load_expected(args.expected)
            if args.expected else None)
    except ResultMergeError as exc:
        print(f"result_merge: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(plan, ensure_ascii=False, sort_keys=True))
    else:
        totals = plan["totals"]
        print(f"result merge plan: {totals['winners']} winners, "
              f"{totals['conflicts']} conflicts, "
              f"{totals['duplicates']} duplicate groups, "
              f"{totals['excluded']} excluded, "
              f"{totals['missing']} missing "
              f"({'complete' if plan['complete'] else 'incomplete'})")
        for winner in plan["winners"]:
            print(f"  {winner['id']!r}: {winner['source']} "
                  f"sha256:{winner['result_sha256'][:12]} "
                  f"{winner['result_chars']} chars "
                  f"({winner['reason']})")
    return 1 if plan["needs_review"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
