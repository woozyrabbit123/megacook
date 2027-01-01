"""Golden/eval-set refresh planning (offline, pure, £0).

Why: megacook grades models against fixed eval cases (``evalset`` tasks and
``quality`` cases), but nothing decides when that golden set itself has gone
stale: cases age, the world drifts away from their oracles, some fail for
every model (broken oracle, not bad models), near-duplicates creep in, and
whole category/difficulty cells end up uncovered.  Refreshing by hand either
never happens or churns the set so scores stop being comparable.

This module is a *planner only*: it reads plain dicts shaped like the rest of
megacook (evalset tasks / quality cases, plus refresh metadata) and returns a
JSON-serialisable keep / retire / add-candidate plan.  It never calls a
model, labels anything (paid labelling is refused outright -- the £0 wall),
touches the network or disk, or mutates the set.  Applying a plan still goes
through the existing loaders and gates.

Row shape (existing cases and candidates alike)::

    {"id": "shell-basename",            # evalset id slug
     "prompt": "...", "oracle": {...},  # evalset/quality shape, optional
     "category": "shell",               # quality.normalize_category rules
     "difficulty": "easy",              # easy|medium|hard (default medium)
     "provenance": "builtin",           # builtin|owner|verified = trusted
     "private": False,                  # or "trust": "public"|"private"
     "added_at_ts": 1700000000,         # aliases: created_at_ts
     "last_verified_ts": 1700000000,    # aliases: updated_at_ts
     "drift_score": 0.0,                # 0..1, alias: drift
     "history": {"runs": 40, "failures": 2, "catastrophic": 0},
     "content_hash": "<hex>",           # else derived from prompt+oracle
     "signature": ["token", ...]}       # else derived from prompt tokens

Safety rules, all fail-closed:

* Unknown provenance is quarantined, never trusted: only ``builtin``,
  ``owner`` and ``verified`` cases can be kept or added.  ``imported``,
  ``unknown`` and missing provenance are quarantined for a human to vouch
  for; the planner never promotes them on its own.
* Private cases are never exported or shared: they are pinned locally
  (never retired by this planner), appear in the plan only as an opaque
  ``ref`` (see :func:`case_ref`), and are excluded from ``exportable_ids``.
  No prompt, oracle or notes text ever appears anywhere in the plan.
* A case with no identity (no prompt, content hash or signature) cannot be
  deduplicated, so it is quarantined rather than trusted blind.
* Coverage floors per category, difficulty and category:difficulty cell are
  preserved: a stale case is retired only when removal does not deepen a
  floor deficit (a selected candidate may replace it), and the size budget
  is a hard cap -- over-budget trimming takes surplus, stalest cases first
  and reports any floor it could not preserve instead of hiding it.
* Malformed input raises :class:`GoldenSetRefreshError`: unknown keys,
  duplicate ids (a candidate may not shadow an existing id), booleans where
  numbers belong, NaN/Infinity, future timestamps, inconsistent history.
  Nothing is coerced from strings.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict

from .evalset import DIFFICULTIES, ID_RE, EvalSetError, validate_oracle
from .quality import QualityError, normalize_category, validate_case

MAX_EXISTING = 2000
MAX_CANDIDATES = 2000
MAX_BUDGET = MAX_EXISTING + MAX_CANDIDATES
MAX_FLOOR_ENTRIES = 128
MAX_PROMPT_CHARS = 20000
MAX_NOTES_CHARS = 2000
MAX_SIGNATURE_TOKENS = 256
MAX_TOKEN_CHARS = 64
MAX_RUNS = 10_000_000
MAX_TS = 4102444800.0  # 2100-01-01 UTC; beyond this is a data error
SECONDS_PER_DAY = 86400.0

TRUSTED_PROVENANCE = ("builtin", "owner", "verified")
PROVENANCES = TRUSTED_PROVENANCE + ("imported", "unknown")
TRUSTS = ("public", "private")

_ROW_KEYS = frozenset({
    "id", "prompt", "category", "difficulty", "oracle", "notes", "tools",
    "provenance", "private", "trust",
    "added_at_ts", "created_at_ts", "last_verified_ts", "updated_at_ts",
    "drift_score", "drift", "history", "runs", "failures", "passes",
    "catastrophic", "content_hash", "signature",
    "paid", "labelling_cost",
})
_HISTORY_KEYS = frozenset({"runs", "failures", "passes", "catastrophic",
                           "last_run_ts"})
_HASH_RE = re.compile(r"^[0-9a-f]{16,64}$")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class GoldenSetRefreshError(ValueError):
    """Input the planner refuses; planning fails closed, never guesses."""


def _fail(message):
    raise GoldenSetRefreshError(message)


def case_ref(case_id):
    """Opaque plan reference for a private case (never its id or text)."""
    if not isinstance(case_id, str) or not ID_RE.match(case_id):
        _fail("case_id must be an evalset id slug")
    return hashlib.sha256(f"golden-private:{case_id}".encode()).hexdigest()[:16]


def _check_keys(row, allowed, what):
    if not isinstance(row, dict):
        _fail(f"{what} must be a dict")
    unknown = set(row) - allowed
    if unknown:
        _fail(f"{what} has unknown keys: {sorted(map(str, unknown))}")


def _number(value, field, *, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"{field} must be a number")
    value = float(value)
    if not math.isfinite(value) or not minimum <= value <= maximum:
        _fail(f"{field} must be finite and in [{minimum}, {maximum}]")
    return value


def _count(value, field, maximum):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 0 <= value <= maximum:
        _fail(f"{field} must be an integer in [0, {maximum}]")
    return value


def _rows(value, field, maximum):
    if not isinstance(value, (list, tuple)) or len(value) > maximum:
        _fail(f"{field} must be a list of at most {maximum} rows")
    return list(value)


def _alias(row, names, cid):
    present = [n for n in names if n in row]
    if len({json.dumps(row[n], sort_keys=True, default=str)
            for n in present}) > 1:
        _fail(f"case {cid}: conflicting {'/'.join(names)}")
    return row[present[0]] if present else None


def _tokens(text):
    # First MAX_SIGNATURE_TOKENS distinct tokens in prompt order: bounded,
    # deterministic, and representative of how the case opens.
    seen = []
    for token in _TOKEN_RE.findall(text.lower()):
        if token not in seen:
            seen.append(token)
            if len(seen) == MAX_SIGNATURE_TOKENS:
                break
    return frozenset(seen)


def _parse_row(row, *, origin, now):
    _check_keys(row, _ROW_KEYS, f"{origin} case")
    cid = row.get("id")
    if not isinstance(cid, str) or not ID_RE.match(cid):
        _fail(f"{origin} case: id must match {ID_RE.pattern}")
    category = normalize_category(row.get("category"))
    if not category:
        _fail(f"case {cid}: invalid category {row.get('category')!r}")
    difficulty = row.get("difficulty", "medium")
    if difficulty not in DIFFICULTIES:
        _fail(f"case {cid}: invalid difficulty {difficulty!r}")
    provenance = row.get("provenance", "unknown")
    if provenance not in PROVENANCES:
        _fail(f"case {cid}: unknown provenance {provenance!r}")
    trust = row.get("trust", "public")
    if trust not in TRUSTS:
        _fail(f"case {cid}: unknown trust {trust!r}")
    private = row.get("private", False)
    if not isinstance(private, bool):
        _fail(f"case {cid}: private must be a boolean")
    if private and trust == "public" and "trust" in row:
        _fail(f"case {cid}: conflicting private/trust")
    private = private or trust == "private"

    prompt = row.get("prompt")
    if prompt is not None:
        if not isinstance(prompt, str) or not prompt.strip() \
                or len(prompt) > MAX_PROMPT_CHARS:
            _fail(f"case {cid}: prompt must be a non-empty string of "
                  f"<= {MAX_PROMPT_CHARS} chars")
        # Full evalset/quality validation of the case body (oracle, tools).
        body = {k: row[k] for k in
                ("id", "prompt", "category", "difficulty", "oracle",
                 "notes", "tools") if k in row}
        body.setdefault("difficulty", difficulty)
        if "notes" in body and (not isinstance(body["notes"], str)
                                or len(body["notes"]) > MAX_NOTES_CHARS):
            _fail(f"case {cid}: notes must be a string of "
                  f"<= {MAX_NOTES_CHARS} chars")
        try:
            validate_case(body, where=f"case {cid}")
        except QualityError as exc:
            _fail(str(exc))
    elif "oracle" in row:
        oracle = row["oracle"]
        if isinstance(oracle, dict) and oracle.get("type") == "tool_call":
            if set(oracle) - {"type", "name", "arguments"} \
                    or not isinstance(oracle.get("name"), str) \
                    or not oracle.get("name") \
                    or not isinstance(oracle.get("arguments", {}), dict):
                _fail(f"case {cid}: invalid tool_call oracle")
        else:
            try:
                validate_oracle(oracle, cid)
            except EvalSetError as exc:
                _fail(str(exc))
    if "notes" in row and prompt is None and (
            not isinstance(row["notes"], str)
            or len(row["notes"]) > MAX_NOTES_CHARS):
        _fail(f"case {cid}: notes must be a string of "
              f"<= {MAX_NOTES_CHARS} chars")

    added = _alias(row, ("added_at_ts", "created_at_ts"), cid)
    verified = _alias(row, ("last_verified_ts", "updated_at_ts"), cid)
    for name, ts in (("added_at_ts", added), ("last_verified_ts", verified)):
        if ts is not None:
            ts = _number(ts, f"case {cid} {name}", minimum=0.0,
                         maximum=MAX_TS)
            if ts > now:
                _fail(f"case {cid}: {name} is in the future")
    if added is not None and verified is not None \
            and float(verified) < float(added):
        _fail(f"case {cid}: last_verified_ts precedes added_at_ts")
    # Freshness is proven by last verification, else by when it was added.
    fresh_ts = verified if verified is not None else added

    drift = _alias(row, ("drift_score", "drift"), cid)
    drift = 0.0 if drift is None else _number(
        drift, f"case {cid} drift_score", minimum=0.0, maximum=1.0)

    history = row.get("history", {})
    _check_keys(history, _HISTORY_KEYS, f"case {cid} history")
    hist = {}
    for field in ("runs", "failures", "passes", "catastrophic"):
        flat, nested = row.get(field), history.get(field)
        if flat is not None and nested is not None and flat != nested:
            _fail(f"case {cid}: conflicting {field}/history.{field}")
        value = flat if flat is not None else nested
        hist[field] = 0 if value is None else _count(
            value, f"case {cid} {field}", MAX_RUNS)
    if hist["failures"] > hist["runs"] or hist["passes"] > hist["runs"] \
            or hist["passes"] + hist["failures"] > hist["runs"]:
        _fail(f"case {cid}: history counts exceed runs")
    if hist["catastrophic"] > hist["failures"]:
        _fail(f"case {cid}: catastrophic exceeds failures")
    if "last_run_ts" in history:
        ts = _number(history["last_run_ts"], f"case {cid} last_run_ts",
                     minimum=0.0, maximum=MAX_TS)
        if ts > now:
            _fail(f"case {cid}: last_run_ts is in the future")

    content_hash = row.get("content_hash")
    if content_hash is not None and (
            not isinstance(content_hash, str)
            or not _HASH_RE.match(content_hash)):
        _fail(f"case {cid}: content_hash must be 16-64 lowercase hex chars")
    signature = row.get("signature")
    tokens = None
    if signature is not None:
        if isinstance(signature, str):
            if len(signature) > 8192:
                _fail(f"case {cid}: signature string too long")
            tokens = _tokens(signature)
        elif isinstance(signature, (list, tuple)):
            if len(signature) > MAX_SIGNATURE_TOKENS or any(
                    not isinstance(t, str) or not t
                    or len(t) > MAX_TOKEN_CHARS for t in signature):
                _fail(f"case {cid}: signature tokens must be non-empty "
                      f"strings of <= {MAX_TOKEN_CHARS} chars, "
                      f"at most {MAX_SIGNATURE_TOKENS}")
            tokens = frozenset(t.lower() for t in signature)
        else:
            _fail(f"case {cid}: signature must be a string or token list")
        if not tokens or len(tokens) > MAX_SIGNATURE_TOKENS:
            _fail(f"case {cid}: signature must yield 1-"
                  f"{MAX_SIGNATURE_TOKENS} tokens")
    if content_hash is None and prompt is not None:
        # Same idea as quality.set_fingerprint / cache.cache_key: identity
        # is a hash of the canonical case body, never the text itself.
        payload = json.dumps(
            {"prompt": prompt, "oracle": row.get("oracle"),
             "category": category, "difficulty": difficulty},
            sort_keys=True, ensure_ascii=False)
        content_hash = hashlib.sha256(payload.encode()).hexdigest()
    if tokens is None and prompt is not None:
        tokens = _tokens(prompt)

    paid = row.get("paid", False)
    if not isinstance(paid, bool):
        _fail(f"case {cid}: paid must be a boolean")
    cost = row.get("labelling_cost", 0)
    cost = _number(cost, f"case {cid} labelling_cost", minimum=0.0,
                   maximum=1e6)

    return {
        "id": cid, "origin": origin, "category": category,
        "difficulty": difficulty, "provenance": provenance,
        "trusted": provenance in TRUSTED_PROVENANCE, "private": private,
        "fresh_ts": None if fresh_ts is None else float(fresh_ts),
        "drift": drift, "history": hist, "content_hash": content_hash,
        "tokens": tokens, "paid_labelling": paid or cost > 0,
    }


def _parse_floors(floors):
    """Accept {category: n} or {category:{...}, difficulty:{...}, cells:{...}}."""
    parsed = {"category": {}, "difficulty": {}, "cells": {}}
    if floors is None:
        return parsed
    if not isinstance(floors, dict) or len(floors) > MAX_FLOOR_ENTRIES:
        _fail(f"coverage_floors must be a dict of at most "
              f"{MAX_FLOOR_ENTRIES} entries")
    nested = set(floors) <= {"category", "difficulty", "cells"} and any(
        isinstance(v, dict) for v in floors.values())
    groups = floors if nested else {"category": floors}
    total = 0
    for group, entries in groups.items():
        if not isinstance(entries, dict) \
                or len(entries) > MAX_FLOOR_ENTRIES:
            _fail(f"coverage_floors.{group} must be a dict of at most "
                  f"{MAX_FLOOR_ENTRIES} entries")
        for key, value in entries.items():
            total += 1
            if total > MAX_FLOOR_ENTRIES:
                _fail(f"coverage_floors exceeds {MAX_FLOOR_ENTRIES} entries")
            count = _count(value, f"coverage floor {group}.{key}", MAX_BUDGET)
            if group == "category":
                name = normalize_category(key)
                if not name:
                    _fail(f"coverage floor: invalid category {key!r}")
                if name in parsed["category"]:
                    _fail(f"coverage floor: duplicate category {name!r}")
                parsed["category"][name] = count
            elif group == "difficulty":
                if key not in DIFFICULTIES:
                    _fail(f"coverage floor: invalid difficulty {key!r}")
                parsed["difficulty"][key] = count
            else:
                parts = key.split(":") if isinstance(key, str) else []
                if len(parts) != 2:
                    _fail(f"coverage floor: cell must be "
                          f"'category:difficulty', got {key!r}")
                name = normalize_category(parts[0])
                if not name or parts[1] not in DIFFICULTIES:
                    _fail(f"coverage floor: invalid cell {key!r}")
                cell = f"{name}:{parts[1]}"
                if cell in parsed["cells"]:
                    _fail(f"coverage floor: duplicate cell {cell!r}")
                parsed["cells"][cell] = count
    return parsed


def _staleness(case, *, now, max_age_days, drift_threshold,
               failure_threshold, min_runs):
    age_days = None if case["fresh_ts"] is None else \
        (now - case["fresh_ts"]) / SECONDS_PER_DAY
    runs, failures = case["history"]["runs"], case["history"]["failures"]
    failure_rate = failures / runs if runs else None
    age_part = 0.5 if age_days is None else min(1.0, age_days / max_age_days)
    fail_part = failure_rate if (failure_rate is not None
                                 and runs >= min_runs) else 0.0
    score = 0.4 * age_part + 0.35 * case["drift"] + 0.25 * fail_part
    reasons = []
    if age_days is None:
        reasons.append("age_unknown")
    elif age_days > max_age_days:
        reasons.append("stale_age")
    if case["drift"] >= drift_threshold:
        reasons.append("drifted")
    if failure_rate is not None and runs >= min_runs \
            and failure_rate >= failure_threshold:
        reasons.append("failing")
    if runs == 0:
        reasons.append("never_run")
    if case["history"]["catastrophic"]:
        reasons.append("catastrophic_history")
    return {
        "age_days": None if age_days is None else round(age_days, 6),
        "drift_score": round(case["drift"], 6),
        "runs": runs, "failures": failures,
        "failure_rate": None if failure_rate is None
        else round(failure_rate, 6),
        "staleness": round(score, 6), "reasons": reasons,
    }


def _retire_worthy(case, info, *, max_age_days, retire_threshold):
    if info["staleness"] >= retire_threshold:
        return True
    if case["drift"] >= 0.8:
        return True
    if info["failure_rate"] is not None and info["runs"] >= 5 \
            and info["failure_rate"] >= 0.8:
        return True
    return info["age_days"] is not None \
        and info["age_days"] > 2 * max_age_days


def _coverage(cases):
    return {
        "category": Counter(c["category"] for c in cases),
        "difficulty": Counter(c["difficulty"] for c in cases),
        "cells": Counter(f"{c['category']}:{c['difficulty']}" for c in cases),
    }


def _deficit(cases, floors):
    """Total floor shortfall across category/difficulty/cell floors."""
    cov = _coverage(cases)
    return sum(max(0, floor - cov[group].get(key, 0))
               for group, entries in floors.items()
               for key, floor in entries.items())


def _case_keys(case):
    return {"category": case["category"], "difficulty": case["difficulty"],
            "cells": f"{case['category']}:{case['difficulty']}"}


def _gap_value(case, cov, floors):
    """How many floor deficits adding this case would reduce."""
    return sum(1 for group, key in _case_keys(case).items()
               if cov[group].get(key, 0) < floors[group].get(key, 0))


def _removal_deficit_delta(case, cov, floors):
    """Floor-deficit increase from removing this case from coverage cov."""
    return sum(1 for group, key in _case_keys(case).items()
               if 0 < floors[group].get(key, 0)
               and cov[group].get(key, 0) <= floors[group][key])


def _public(case, info, **extra):
    row = {"category": case["category"], "difficulty": case["difficulty"],
           "provenance": case["provenance"], "private": case["private"],
           **info, **extra}
    if case["private"]:
        # Private cases are never exported/shared: opaque ref only.
        return {"ref": case_ref(case["id"]), **row}
    return {"id": case["id"], **row}


def plan_golden_set_refresh(existing, candidates=(), *, now, size_budget,
                            coverage_floors=None, max_age_days=180.0,
                            drift_threshold=0.5, failure_threshold=0.5,
                            min_runs=5, retire_threshold=0.65,
                            duplicate_threshold=0.85):
    """Plan a golden-set refresh.  Pure: inputs are never mutated.

    ``now`` (epoch seconds) and ``size_budget`` (hard cap on final set size)
    are required so freshness and size are proven, not assumed.  Returns
    keep / retire / add / quarantine / rejected rows, coverage before/after
    with floor gaps, duplicate groups, and ``exportable_ids`` (final set
    minus private cases).  See the module docstring for row shape and rules.
    """
    now = _number(now, "now", minimum=0.0, maximum=MAX_TS)
    size_budget = _count(size_budget, "size_budget", MAX_BUDGET)
    max_age_days = _number(max_age_days, "max_age_days", minimum=1e-6,
                           maximum=36500.0)
    for name, value in (("drift_threshold", drift_threshold),
                        ("failure_threshold", failure_threshold),
                        ("retire_threshold", retire_threshold),
                        ("duplicate_threshold", duplicate_threshold)):
        _number(value, name, minimum=0.0, maximum=1.0)
    if duplicate_threshold == 0:
        _fail("duplicate_threshold must be > 0")
    min_runs = _count(min_runs, "min_runs", MAX_RUNS)
    floors = _parse_floors(coverage_floors)

    parsed, seen = [], set()
    for origin, rows, cap in (("existing", existing, MAX_EXISTING),
                              ("candidate", candidates, MAX_CANDIDATES)):
        for row in _rows(rows, origin, cap):
            case = _parse_row(row, origin=origin, now=now)
            if case["id"] in seen:
                _fail(f"duplicate case id {case['id']!r} "
                      f"(a candidate may not shadow an existing case)")
            seen.add(case["id"])
            case["info"] = _staleness(
                case, now=now, max_age_days=max_age_days,
                drift_threshold=drift_threshold,
                failure_threshold=failure_threshold, min_runs=min_runs)
            parsed.append(case)

    quarantine, rejected, violations, pool = [], [], [], []
    for case in parsed:
        if not case["trusted"]:
            quarantine.append(_public(
                case, case["info"], origin=case["origin"],
                reason="unknown_provenance"))
        elif case["content_hash"] is None and not case["tokens"]:
            quarantine.append(_public(
                case, case["info"], origin=case["origin"],
                reason="missing_identity"))
        elif case["paid_labelling"] and case["origin"] == "candidate":
            rejected.append(_public(case, case["info"],
                                    reason="paid_labelling_refused"))
        else:
            if case["paid_labelling"]:
                violations.append(_public(
                    case, {}, reason="paid_labelling_in_existing_set"))
            pool.append(case)

    # --- near-duplicate detection: exact hash, then token Jaccard --------
    # Representative: existing before candidate (a private candidate must
    # not displace a public existing case and shrink the exportable set);
    # among existing duplicates a private case wins because it is pinned
    # and retiring its public twin is the privacy-protective outcome.
    def rank(case):
        return (0 if case["origin"] == "existing" else 1,
                0 if case["private"] else 1,
                case["info"]["staleness"], case["id"])

    parent = {c["id"]: c["id"] for c in pool}

    def find(cid):
        while parent[cid] != cid:
            parent[cid] = parent[parent[cid]]
            cid = parent[cid]
        return cid

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_hash = defaultdict(list)
    for case in pool:
        if case["content_hash"]:
            by_hash[case["content_hash"]].append(case)
    for group in by_hash.values():
        for other in group[1:]:
            union(group[0]["id"], other["id"])
    # Inverted index so Jaccard is only computed for token-sharing pairs in
    # the same category (same prompt, different category is a coverage
    # question, not silently a duplicate).
    by_token = defaultdict(list)
    for case in pool:
        for token in case["tokens"] or ():
            by_token[(case["category"], token)].append(case)
    compared = set()
    for sharing in by_token.values():
        for i, a in enumerate(sharing):
            for b in sharing[i + 1:]:
                pair = frozenset((a["id"], b["id"]))
                if pair in compared or find(a["id"]) == find(b["id"]):
                    continue
                compared.add(pair)
                ta, tb = a["tokens"], b["tokens"]
                jaccard = len(ta & tb) / len(ta | tb)
                if jaccard >= duplicate_threshold:
                    union(a["id"], b["id"])

    groups = defaultdict(list)
    for case in pool:
        groups[find(case["id"])].append(case)
    duplicate_groups, survivors, retire = [], [], []
    for members in groups.values():
        members.sort(key=rank)
        keep_case, dupes = members[0], members[1:]
        survivors.append(keep_case)
        if dupes:
            duplicate_groups.append({
                "representative": ({"ref": case_ref(keep_case["id"])}
                                   if keep_case["private"]
                                   else {"id": keep_case["id"]}),
                "duplicates": [
                    {"ref": case_ref(d["id"])} if d["private"]
                    else {"id": d["id"]} for d in dupes],
                "exact": len({c["content_hash"] for c in members
                              if c["content_hash"]}) < len(
                                  [c for c in members if c["content_hash"]]),
            })
            for dupe in dupes:
                extra = {"reason": "duplicate",
                         "duplicate_of": ({"ref": case_ref(keep_case["id"])}
                                          if keep_case["private"]
                                          else {"id": keep_case["id"]})}
                if dupe["origin"] == "existing":
                    retire.append(_public(dupe, dupe["info"], **extra))
                else:
                    rejected.append(_public(dupe, dupe["info"], **extra))
    duplicate_groups.sort(key=lambda g: json.dumps(g, sort_keys=True))

    existing_ok = [c for c in survivors if c["origin"] == "existing"]
    candidate_ok = [c for c in survivors if c["origin"] == "candidate"]

    # --- staleness / coverage / budget selection --------------------------
    stale, keep_cases = [], []
    for case in existing_ok:
        if not case["private"] and _retire_worthy(
                case, case["info"], max_age_days=max_age_days,
                retire_threshold=retire_threshold):
            stale.append(case)
        else:
            keep_cases.append(case)
    stale.sort(key=lambda c: (-c["info"]["staleness"], c["id"]))

    eligible, ineligible = [], []
    for case in candidate_ok:
        if _retire_worthy(case, case["info"], max_age_days=max_age_days,
                          retire_threshold=retire_threshold):
            ineligible.append(case)
        else:
            eligible.append(case)
    for case in ineligible:
        rejected.append(_public(case, case["info"],
                                reason="stale_candidate"))

    def sort_candidates(cases, base):
        cov = _coverage(base)
        cases.sort(key=lambda c: (-_gap_value(c, cov, floors),
                                  c["info"]["staleness"], c["id"]))
        return cov

    # Select gap-filling candidates first, assuming stale cases retire; a
    # candidate that fills a floor cell can thus replace a stale case.
    selected, remaining = [], list(eligible)
    while remaining and len(keep_cases) + len(selected) < size_budget:
        cov = sort_candidates(remaining, keep_cases + selected)
        if _gap_value(remaining[0], cov, floors) == 0:
            break
        selected.append(remaining.pop(0))

    # Retire stale cases only where removal does not deepen a floor
    # deficit, worst first, counting not-yet-decided stale cases as present.
    kept_stale, retired_stale_ids = [], set()
    for case in stale:
        base = keep_cases + selected + kept_stale + [
            c for c in stale
            if c is not case and c["id"] not in retired_stale_ids
            and all(c is not k for k in kept_stale)]
        if _deficit(base, floors) == _deficit(base + [case], floors):
            retired_stale_ids.add(case["id"])
            retire.append(_public(case, case["info"],
                                  reason="stale",
                                  reasons=case["info"]["reasons"]))
        else:
            kept_stale.append(case)
    keep_cases = keep_cases + kept_stale

    # Hard size budget: trim surplus/stalest non-private cases first
    # (selected candidates included -- no bias toward newcomers),
    # minimising floor damage at each step.  Private cases are pinned.
    while len(keep_cases) + len(selected) > size_budget:
        trimmable = [c for c in keep_cases + selected if not c["private"]]
        if not trimmable:
            break  # pinned private cases alone exceed budget: reported below
        cov = _coverage(keep_cases + selected)
        victim = min(trimmable, key=lambda c: (
            _removal_deficit_delta(c, cov, floors),
            0 if any(c is k for k in kept_stale) else 1,
            -c["info"]["staleness"], c["id"]))
        if any(victim is c for c in selected):
            selected = [c for c in selected if c is not victim]
            rejected.append(_public(victim, victim["info"],
                                    reason="over_budget"))
        else:
            keep_cases = [c for c in keep_cases if c is not victim]
            kept_stale = [c for c in kept_stale if c is not victim]
            retire.append(_public(victim, victim["info"],
                                  reason="over_budget",
                                  reasons=victim["info"]["reasons"]))

    # Fill remaining budget with the best remaining eligible candidates
    # (gap-filling first, then freshest); budget is a cap, not a quota to
    # pad with stale candidates -- those were rejected above.
    while remaining and len(keep_cases) + len(selected) < size_budget:
        sort_candidates(remaining, keep_cases + selected)
        selected.append(remaining.pop(0))
    for case in remaining:
        rejected.append(_public(case, case["info"], reason="over_budget"))

    final = keep_cases + selected
    before = [c for c in parsed if c["origin"] == "existing" and c["trusted"]
              and not (c["content_hash"] is None and not c["tokens"])]
    cov_before, cov_after = _coverage(before), _coverage(final)
    cov_exportable = _coverage([c for c in final if not c["private"]])
    coverage = {}
    for group in ("category", "difficulty", "cells"):
        keys = sorted(set(floors[group]) | set(cov_before[group])
                      | set(cov_after[group]))
        coverage[group] = {
            key: {"floor": floors[group].get(key, 0),
                  "before": cov_before[group].get(key, 0),
                  "after": cov_after[group].get(key, 0),
                  "exportable_after": cov_exportable[group].get(key, 0),
                  "gap_after": max(0, floors[group].get(key, 0)
                                   - cov_after[group].get(key, 0))}
            for key in keys}
    gaps = [{"group": group, "key": key, **row}
            for group, entries in coverage.items()
            for key, row in entries.items() if row["gap_after"]]

    keep_rows = [_public(c, c["info"],
                         reason=("kept_for_coverage" if c in kept_stale
                                 else "private_pinned" if c["private"]
                                 else "keep"),
                         needs_replacement=c in kept_stale)
                 for c in sorted(keep_cases, key=lambda c: c["id"])]
    add_rows = [_public(c, c["info"], reason="add")
                for c in sorted(selected, key=lambda c: c["id"])]
    for rows in (retire, quarantine, rejected):
        rows.sort(key=lambda r: (r.get("id") or r.get("ref") or "",
                                 r.get("reason", "")))

    return {
        "keep": keep_rows,
        "retire": retire,
        "add": add_rows,
        "quarantine": quarantine,
        "rejected_candidates": rejected,
        "duplicate_groups": duplicate_groups,
        "violations": violations,
        "coverage": coverage,
        "coverage_gaps": gaps,
        "exportable_ids": sorted(c["id"] for c in final
                                 if not c["private"]),
        "private_refs": sorted(case_ref(c["id"]) for c in final
                               if c["private"]),
        "size": {"before": len(before), "after": len(final),
                 "budget": size_budget,
                 "over_budget": len(final) > size_budget},
        "counts": {"keep": len(keep_rows), "retire": len(retire),
                   "add": len(add_rows), "quarantine": len(quarantine),
                   "rejected_candidates": len(rejected)},
        "spend": 0,
    }


def plan_to_json(plan):
    """Deterministic JSON for a plan (sorted keys, stable separators)."""
    if not isinstance(plan, dict):
        _fail("plan must be a dict")
    return json.dumps(plan, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)
