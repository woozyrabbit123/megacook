"""End-to-end latency budget allocator (advisory, £0, Linux, offline).

Composes the stage shapes megacook already produces -- queue wait
(router ``queue_max_wait_seconds`` / queued seconds), provider latency
(store/quality ``p50_latency_seconds`` / ``p95_latency_seconds`` plus a
sample count), context size (``context.estimate_request_tokens`` token
counts priced by a caller-supplied seconds-per-1k-tokens rate) and
structured-output attempts (``structured`` validation/repair rounds) --
into one SLO split:

* the total SLO is split across stages (minus a reserve fraction),
  with per-stage budget, headroom and breach risk;
* a stage whose cost is not supplied is *unknown*: the verdict is
  ``unknown`` (never ``fits``), its expected/headroom stay ``None``
  and it is budgeted the leftover usable SLO -- never assumed zero.
  Only when the known stages alone already exceed the SLO is the
  verdict ``breach`` despite an unknown stage;
* when the plan is tight/breaching, the cheapest reallocation that
  reaches the usable budget is searched over exactly three £0 levers:
  switching to a faster *proven-free* model (paid or unproven
  alternatives are excluded and only counted, never named/suggested),
  shrinking the context towards a caller-declared minimum, and
  shedding queue wait towards a caller-declared floor.  Context/queue
  levers are continuous (partial application, cost pro-rata); the
  model switch is discrete, so every eligible model is enumerated
  against the greedy continuous fill, which is optimal for that shape.
  Costs are abstract disruption units supplied by the caller.

Advisory only: nothing here routes, admits a model, spends, or touches
the kill switch / sendguard / lease / yes-gate machinery.  Output is
ids and counts/figures only; free text is never echoed.  Malformed
input fails closed with a field-naming ``ValueError``.

CLI::

    python3 -m megacook.latency_budget_flow --json < plan.json

Exit 0 with the allocation as JSON on stdout; exit 2 on any invalid
input or usage.  Stdin is capped and parsed strictly (duplicate keys,
``NaN``/``Infinity`` and non-finite numbers are rejected).
"""
from __future__ import annotations

import json
import math
import re
import sys

MAX_STDIN_BYTES = 256 * 1024
MAX_JSON_DEPTH = 32
MAX_SLO_SECONDS = 86400.0
MAX_STAGE_SECONDS = 7 * 86400.0
MAX_TOKENS = 100_000_000
MAX_SAMPLES = 10_000_000
MAX_ATTEMPTS = 10
MAX_ALTERNATIVES = 32
MAX_EXTRA_STAGES = 16
MAX_COST = 10000.0
MAX_RATE_PER_1K = 3600.0
DEFAULT_RESERVE_FRACTION = 0.1
DEFAULT_SWITCH_COST = 1.0
DEFAULT_SHRINK_COST = 2.0
DEFAULT_SHED_COST = 3.0

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_CANONICAL = ("queue", "provider", "context", "structured")
_TOP_KEYS = frozenset({"slo_seconds", "reserve_fraction", "queue",
                       "provider", "context", "structured",
                       "alternatives", "extra_stages"})
_RISK = ("low", "medium", "high")


def _fail(field):
    raise ValueError(f"invalid {field}")


def _keys(obj, allowed, field):
    if not isinstance(obj, dict):
        _fail(field)
    if set(obj) - allowed:
        _fail(field)


def _num(value, field, lo, hi, *, exclusive_lo=False):
    """Finite non-bool number in range, or None when value is None."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(field)
    if isinstance(value, float) and not math.isfinite(value):
        _fail(field)
    if value > hi or value < lo or (exclusive_lo and value == lo):
        _fail(field)
    return float(value)


def _int(value, field, lo, hi):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(field)
    if value < lo or value > hi:
        _fail(field)
    return value


def _bool(value, field):
    if value is None:
        return None
    if not isinstance(value, bool):
        _fail(field)
    return value


def _id(value, field, *, required=False):
    if value is None:
        if required:
            _fail(field)
        return None
    if not isinstance(value, str) or not _ID_RE.match(value):
        _fail(field)
    return value


def _r(value):
    if value is None:
        return None
    rounded = round(float(value), 6)
    return 0.0 if rounded == 0 else rounded


def _provider_latency(obj, field):
    """(expected_seconds, basis, p50, p95) from a provider-shaped dict."""
    p50 = _num(obj.get("p50_latency_seconds"), f"{field}.p50_latency_seconds",
               0, MAX_STAGE_SECONDS)
    alias = _num(obj.get("latency_seconds"), f"{field}.latency_seconds",
                 0, MAX_STAGE_SECONDS)
    if alias is not None:
        if p50 is not None and alias != p50:
            _fail(f"{field}.latency_seconds")
        p50 = alias
    p95 = _num(obj.get("p95_latency_seconds"), f"{field}.p95_latency_seconds",
               0, MAX_STAGE_SECONDS)
    if p50 is not None and p95 is not None and p95 < p50:
        _fail(f"{field}.p95_latency_seconds")
    if p95 is not None:
        return p95, "p95", p50, p95
    if p50 is not None:
        return p50, "p50", p50, None
    return None, None, None, None


def _parse_stages(payload):
    """Return (stage dicts, lever inputs).  Missing section = unknown."""
    stages = []
    levers = {}

    queue = payload.get("queue")
    if queue is None:
        stages.append({"id": "queue", "expected": None, "basis": None})
    else:
        _keys(queue, {"wait_seconds", "min_wait_seconds",
                      "shed_wait_seconds", "shed_cost", "depth"}, "queue")
        wait = _num(queue.get("wait_seconds"), "queue.wait_seconds",
                    0, MAX_STAGE_SECONDS)
        floor = _num(queue.get("min_wait_seconds"), "queue.min_wait_seconds",
                     0, MAX_STAGE_SECONDS)
        shed_to = _num(queue.get("shed_wait_seconds"),
                       "queue.shed_wait_seconds", 0, MAX_STAGE_SECONDS)
        if floor is not None and shed_to is not None and floor != shed_to:
            _fail("queue.shed_wait_seconds")
        floor = shed_to if floor is None else floor
        if wait is not None and floor is not None and floor > wait:
            _fail("queue.min_wait_seconds")
        cost = _num(queue.get("shed_cost"), "queue.shed_cost", 0, MAX_COST)
        depth = _int(queue.get("depth"), "queue.depth", 0, MAX_SAMPLES)
        stages.append({"id": "queue", "expected": wait, "basis": "wait",
                       "_depth": depth})
        levers["queue"] = {"wait": wait, "floor": floor,
                           "cost": DEFAULT_SHED_COST if cost is None else cost}

    provider = payload.get("provider")
    if provider is None:
        stages.append({"id": "provider", "expected": None, "basis": None})
        levers["provider_expected"] = None
        levers["provider_id"] = None
    else:
        _keys(provider, {"id", "p50_latency_seconds", "p95_latency_seconds",
                         "latency_seconds", "samples", "proven_free",
                         "paid"}, "provider")
        expected, basis, p50, p95 = _provider_latency(provider, "provider")
        stages.append({
            "id": "provider", "expected": expected, "basis": basis,
            "_model_id": _id(provider.get("id"), "provider.id"),
            "_samples": _int(provider.get("samples"), "provider.samples",
                             0, MAX_SAMPLES),
            "_p50": p50, "_p95": p95,
            "_proven_free": _bool(provider.get("proven_free"),
                                  "provider.proven_free"),
            "_paid": _bool(provider.get("paid"), "provider.paid"),
        })
        levers["provider_expected"] = expected
        levers["provider_id"] = stages[-1]["_model_id"]

    context = payload.get("context")
    if context is None:
        stages.append({"id": "context", "expected": None, "basis": None})
    else:
        _keys(context, {"tokens", "seconds_per_1000_tokens", "min_tokens",
                        "shrink_cost"}, "context")
        tokens = _int(context.get("tokens"), "context.tokens", 0, MAX_TOKENS)
        rate = _num(context.get("seconds_per_1000_tokens"),
                    "context.seconds_per_1000_tokens", 0, MAX_RATE_PER_1K)
        minimum = _int(context.get("min_tokens"), "context.min_tokens",
                       0, MAX_TOKENS)
        if tokens is not None and minimum is not None and minimum > tokens:
            _fail("context.min_tokens")
        cost = _num(context.get("shrink_cost"), "context.shrink_cost",
                    0, MAX_COST)
        if tokens == 0:
            expected = 0.0
        elif tokens is None or rate is None:
            expected = None
        else:
            expected = tokens * rate / 1000.0
        stages.append({"id": "context", "expected": expected,
                       "basis": "tokens" if expected is not None else None})
        levers["context"] = {
            "tokens": tokens, "rate": rate, "min_tokens": minimum,
            "cost": DEFAULT_SHRINK_COST if cost is None else cost}

    structured = payload.get("structured")
    if structured is None:
        stages.append({"id": "structured", "expected": None, "basis": None})
    else:
        _keys(structured, {"required", "attempts", "seconds_per_attempt",
                           "total_seconds"}, "structured")
        required = _bool(structured.get("required"), "structured.required")
        attempts = _int(structured.get("attempts"), "structured.attempts",
                        0, MAX_ATTEMPTS)
        per = _num(structured.get("seconds_per_attempt"),
                   "structured.seconds_per_attempt", 0, MAX_STAGE_SECONDS)
        total = _num(structured.get("total_seconds"),
                     "structured.total_seconds", 0, MAX_STAGE_SECONDS)
        if required is False:
            if attempts not in (None, 0) or total not in (None, 0.0):
                _fail("structured.required")
            expected = 0.0
        elif attempts == 0:
            if total not in (None, 0.0):
                _fail("structured.total_seconds")
            expected = 0.0
        elif total is not None:
            if (attempts is not None and per is not None
                    and abs(attempts * per - total) > 1e-9):
                _fail("structured.total_seconds")
            expected = total
        elif attempts is not None and per is not None:
            expected = attempts * per
        else:
            expected = None
        stages.append({"id": "structured", "expected": expected,
                       "basis": "attempts" if expected is not None else None,
                       "_attempts": attempts})

    extra = payload.get("extra_stages")
    if extra is not None:
        if not isinstance(extra, list) or len(extra) > MAX_EXTRA_STAGES:
            _fail("extra_stages")
        seen = set(_CANONICAL)
        for i, item in enumerate(extra):
            _keys(item, {"id", "seconds"}, f"extra_stages[{i}]")
            sid = _id(item.get("id"), f"extra_stages[{i}].id", required=True)
            if sid in seen:
                _fail(f"extra_stages[{i}].id")
            seen.add(sid)
            seconds = _num(item.get("seconds"), f"extra_stages[{i}].seconds",
                           0, MAX_STAGE_SECONDS)
            stages.append({"id": sid, "expected": seconds,
                           "basis": "declared" if seconds is not None else None})
    return stages, levers


def _parse_alternatives(payload, current_id, current_expected):
    """Eligible faster proven-free models; everything else only counted."""
    raw = payload.get("alternatives")
    if raw is None:
        return [], 0
    if not isinstance(raw, list) or len(raw) > MAX_ALTERNATIVES:
        _fail("alternatives")
    eligible, excluded, seen = [], 0, set()
    for i, item in enumerate(raw):
        field = f"alternatives[{i}]"
        _keys(item, {"id", "p50_latency_seconds", "p95_latency_seconds",
                     "latency_seconds", "samples", "proven_free", "paid",
                     "switch_cost", "cost"}, field)
        mid = _id(item.get("id"), f"{field}.id", required=True)
        if mid in seen or mid == current_id:
            _fail(f"{field}.id")
        seen.add(mid)
        expected, _basis, _p50, _p95 = _provider_latency(item, field)
        _int(item.get("samples"), f"{field}.samples", 0, MAX_SAMPLES)
        proven = _bool(item.get("proven_free"), f"{field}.proven_free")
        paid = _bool(item.get("paid"), f"{field}.paid")
        cost = _num(item.get("switch_cost"), f"{field}.switch_cost",
                    0, MAX_COST)
        money = _num(item.get("cost"), f"{field}.cost", 0, MAX_COST)
        # £0 wall: paid, unproven-free, money-costing, unknown-latency or
        # not-actually-faster alternatives are never suggested.
        if (paid is True or proven is not True
                or (money is not None and money > 0)
                or expected is None or current_expected is None
                or expected >= current_expected):
            excluded += 1
            continue
        eligible.append({
            "model_id": mid, "saving": current_expected - expected,
            "cost": DEFAULT_SWITCH_COST if cost is None else cost})
    return eligible, excluded


def _continuous_levers(levers):
    """Partially-applicable levers: (sort key fields, max saving, apply)."""
    out = []
    ctx = levers.get("context") or {}
    if (ctx.get("tokens") is not None and ctx.get("min_tokens") is not None
            and ctx.get("rate") and ctx["tokens"] > ctx["min_tokens"]):
        max_saving = (ctx["tokens"] - ctx["min_tokens"]) * ctx["rate"] / 1000.0

        def apply_context(saving, ctx=ctx, max_saving=max_saving):
            cut = math.ceil(saving * 1000.0 / ctx["rate"] - 1e-9)
            target = max(ctx["min_tokens"], ctx["tokens"] - cut)
            actual = (ctx["tokens"] - target) * ctx["rate"] / 1000.0
            return {"action": "shrink_context", "from_tokens": ctx["tokens"],
                    "target_tokens": target, "saving_seconds": _r(actual),
                    "cost": _r(ctx["cost"] * actual / max_saving)}, actual

        out.append({"max_saving": max_saving, "full_cost": ctx["cost"],
                    "apply": apply_context})
    queue = levers.get("queue") or {}
    if (queue.get("wait") is not None and queue.get("floor") is not None
            and queue["wait"] > queue["floor"]):
        max_saving = queue["wait"] - queue["floor"]

        def apply_queue(saving, queue=queue, max_saving=max_saving):
            actual = min(saving, max_saving)
            return {"action": "shed_queue",
                    "from_wait_seconds": _r(queue["wait"]),
                    "target_wait_seconds": _r(queue["wait"] - actual),
                    "saving_seconds": _r(actual),
                    "cost": _r(queue["cost"] * actual / max_saving)}, actual

        out.append({"max_saving": max_saving, "full_cost": queue["cost"],
                    "apply": apply_queue})
    out.sort(key=lambda lever: lever["full_cost"] / lever["max_saving"])
    return out


def _reallocation(need, total, models, continuous):
    if need <= 0:
        return {"actions": [], "cost": 0.0, "saving_seconds": 0.0,
                "resulting_total_seconds": _r(total), "fits": True}
    best = None
    for model in [None, *models]:
        actions, saving, cost = [], 0.0, 0.0
        if model is not None:
            actions.append({"action": "switch_model",
                            "model_id": model["model_id"],
                            "saving_seconds": _r(model["saving"]),
                            "cost": _r(model["cost"])})
            saving += model["saving"]
            cost += model["cost"]
        for lever in continuous:
            if saving >= need - 1e-12:
                break
            action, actual = lever["apply"](min(lever["max_saving"],
                                                need - saving))
            if actual <= 0:
                continue
            actions.append(action)
            saving += actual
            cost += action["cost"]
        if saving >= need - 1e-9:
            candidate = (round(cost, 9), len(actions),
                         model["model_id"] if model else "", actions,
                         saving, cost)
            if best is None or candidate[:3] < best[:3]:
                best = candidate
    if best is not None:
        _key, _n, _mid, actions, saving, cost = best
        return {"actions": actions, "cost": _r(cost),
                "saving_seconds": _r(saving),
                "resulting_total_seconds": _r(total - saving), "fits": True}
    # Cannot fit: maximal-saving plan (fastest model, all levers full),
    # explicitly not a fit, with the remaining shortfall.
    actions, saving, cost = [], 0.0, 0.0
    if models:
        model = max(models, key=lambda m: (m["saving"], -m["cost"]))
        actions.append({"action": "switch_model",
                        "model_id": model["model_id"],
                        "saving_seconds": _r(model["saving"]),
                        "cost": _r(model["cost"])})
        saving += model["saving"]
        cost += model["cost"]
    for lever in continuous:
        action, actual = lever["apply"](lever["max_saving"])
        actions.append(action)
        saving += actual
        cost += action["cost"]
    return {"actions": actions, "cost": _r(cost),
            "saving_seconds": _r(saving),
            "resulting_total_seconds": _r(total - saving), "fits": False,
            "shortfall_seconds": _r(need - saving)}


def _risk(stage, budget):
    expected = stage["expected"]
    if expected is None:
        return "unknown"
    if expected == 0:
        level = 0
    else:
        ratio = (budget - expected) / expected
        level = 2 if ratio < 0.1 else 1 if ratio < 0.25 else 0
    if stage["id"] == "provider":
        if stage.get("_basis_p50_only"):
            level = max(level, 1)
        samples = stage.get("_samples")
        if samples is None or samples < 5:
            level = max(level, 1)
        p50, p95 = stage.get("_p50"), stage.get("_p95")
        if p50 and p95 and p95 / p50 > 2.0:
            level = min(2, level + 1)
    if stage["id"] == "queue" and (stage.get("_depth") or 0) > 100:
        level = min(2, level + 1)
    if stage["id"] == "structured" and (stage.get("_attempts") or 0) >= 3:
        level = min(2, level + 1)
    return _RISK[level]


def allocate_latency_budget(payload):
    """Split an SLO across stages; see module docstring for the shape."""
    _keys(payload, _TOP_KEYS, "payload")
    slo = _num(payload.get("slo_seconds"), "slo_seconds", 0,
               MAX_SLO_SECONDS, exclusive_lo=True)
    if slo is None:
        _fail("slo_seconds")
    reserve_fraction = payload.get("reserve_fraction",
                                   DEFAULT_RESERVE_FRACTION)
    reserve_fraction = _num(reserve_fraction, "reserve_fraction", 0, 0.9)
    if reserve_fraction is None:
        _fail("reserve_fraction")
    usable = slo * (1.0 - reserve_fraction)

    stages, levers = _parse_stages(payload)
    for stage in stages:
        stage["_basis_p50_only"] = stage.get("basis") == "p50"
    models, excluded = _parse_alternatives(
        payload, levers.get("provider_id"), levers.get("provider_expected"))

    known = [s for s in stages if s["expected"] is not None]
    unknown = [s for s in stages if s["expected"] is None]
    known_total = sum(s["expected"] for s in known)

    budgets = {}
    if not unknown:
        if known_total <= usable:
            slack = usable - known_total
            for s in stages:
                share = (s["expected"] / known_total if known_total > 0
                         else 1.0 / len(stages))
                budgets[s["id"]] = s["expected"] + slack * share
        else:
            for s in stages:
                budgets[s["id"]] = s["expected"] * usable / known_total
    else:
        remaining = usable - known_total
        if remaining >= 0:
            for s in known:
                budgets[s["id"]] = s["expected"]
            for s in unknown:
                budgets[s["id"]] = remaining / len(unknown)
        else:
            for s in known:
                budgets[s["id"]] = (s["expected"] * usable / known_total
                                    if known_total > 0 else 0.0)
            for s in unknown:
                budgets[s["id"]] = 0.0

    if unknown:
        verdict = "breach" if known_total > slo else "unknown"
        total = None
        reallocation = None
    else:
        total = known_total
        verdict = ("fits" if total <= usable
                   else "tight" if total <= slo else "breach")
        reallocation = _reallocation(total - usable, total, models,
                                     _continuous_levers(levers))

    rows = []
    for s in stages:
        budget = budgets[s["id"]]
        row = {"id": s["id"], "expected_seconds": _r(s["expected"]),
               "budget_seconds": _r(budget),
               "headroom_seconds": (_r(budget - s["expected"])
                                    if s["expected"] is not None else None),
               "risk": _risk(s, budget), "basis": s["basis"]}
        if s["id"] == "provider":
            row["model_id"] = s.get("_model_id")
            row["samples"] = s.get("_samples")
        rows.append(row)

    return {
        "verdict": verdict,
        "slo_seconds": _r(slo),
        "reserve_fraction": _r(reserve_fraction),
        "reserve_seconds": _r(slo - usable),
        "usable_seconds": _r(usable),
        "known_total_seconds": _r(known_total),
        "total_seconds": _r(total),
        "headroom_seconds": _r(slo - total) if total is not None else None,
        "usable_headroom_seconds": (_r(usable - total)
                                    if total is not None else None),
        "unknown_stages": [s["id"] for s in unknown],
        "stages": rows,
        "reallocation": reallocation,
        "excluded_alternatives": excluded,
    }


def _strict_loads(text):
    depth = 0
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise ValueError("invalid json")
        elif char in "]}":
            depth -= 1

    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("invalid json")
            obj[key] = value
        return obj

    def finite(text_value):
        value = float(text_value)
        if not math.isfinite(value):
            raise ValueError("invalid json")
        return value

    def reject(_name):
        raise ValueError("invalid json")

    return json.loads(text, object_pairs_hook=no_duplicates,
                      parse_constant=reject, parse_float=finite)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args != ["--json"]:
        print(json.dumps({"error": "usage"}), file=sys.stderr)
        return 2
    try:
        stream = getattr(sys.stdin, "buffer", None)
        if stream is not None:
            raw = stream.read(MAX_STDIN_BYTES + 1)
            if len(raw) > MAX_STDIN_BYTES:
                raise ValueError("invalid stdin")
            text = raw.decode("utf-8")
        else:
            text = sys.stdin.read(MAX_STDIN_BYTES + 1)
            if len(text) > MAX_STDIN_BYTES:
                raise ValueError("invalid stdin")
        result = allocate_latency_budget(_strict_loads(text))
    except (ValueError, UnicodeDecodeError, RecursionError):
        print(json.dumps({"error": "invalid_input"}), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
