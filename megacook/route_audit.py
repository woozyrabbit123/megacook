"""Offline audit of past routes against the £0 wall and allowed classes.

Routing decides where the *next* request may go; nothing re-checked where
past requests actually went. This module replays recorded history (the
store's ``events``/``usage`` tables, or any iterable of row mappings)
against the current config, offline and read-only:

* every route's model must pass :func:`megacook.config.check_free`
  (free allowlist, ``:free`` ids, pinned free ids) and be a configured,
  enabled model — otherwise ``paid`` / ``unknown_model``;
* a recorded task class must be a real routing class
  (:data:`megacook.routing.TASK_CLASSES`) the provider allows
  (``allowed_classes``) — otherwise ``unknown_class`` / ``wrong_class``;
* recorded spend (``cost`` > 0 or ``paid``) is a ``paid`` violation even
  on a free model;
* malformed history rows fail closed as ``malformed`` violations rather
  than being skipped, so corrupt history cannot launder a paid route.

Prompts are withheld: only provider/model/class/counts are reported.
Prompt, message, error, task-id and free-form role fields in the input
are never copied to the output, and unsafe model strings are replaced
with ``<withheld>``. A route with no recorded class is counted as
``unchecked_class`` (the events table records none), not a violation.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping

from .config import check_free
from .routing import TASK_CLASSES

MAX_ROWS = 50_000
MAX_LISTED_VIOLATIONS = 1_000
_SAFE_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}\Z")
_COST_FIELDS = ("cost", "cost_usd", "spend", "amount")


class RouteAuditError(ValueError):
    pass


def _label(value):
    """A model/provider label safe to echo, else ``<withheld>``."""
    if isinstance(value, str) and _SAFE_LABEL.fullmatch(value):
        return value
    return "<withheld>"


def _configured(cfg):
    """Index configured models: {(provider, mid): spec}, providers, extra."""
    if not isinstance(cfg, Mapping) or not isinstance(cfg.get("providers"), Mapping):
        raise RouteAuditError("config must be a table with a providers table")
    providers = cfg["providers"]
    extra = cfg.get("extra_providers")
    extra_names = set(extra) if isinstance(extra, Mapping) else set()
    models = {}
    for name, spec in providers.items():
        if not isinstance(name, str) or not isinstance(spec, Mapping):
            continue
        if spec.get("local_models") is True:
            extra_names.add(name)
        if spec.get("enabled", True) is not True:
            continue
        listed = spec.get("models")
        if not isinstance(listed, (list, tuple)):
            continue
        for model in listed:
            if isinstance(model, Mapping) and isinstance(model.get("id"), str):
                if model.get("enabled", True) is True:
                    models[(name, model["id"])] = model
    return providers, models, extra_names


def _allowed_classes(providers, provider):
    """(allowed set or None for all, malformed flag); mirrors provider_allows."""
    spec = providers.get(provider)
    allowed = spec.get("allowed_classes") if isinstance(spec, Mapping) else None
    if not allowed:
        return None, False
    if isinstance(allowed, (list, tuple, set, frozenset)) and all(
            isinstance(c, str) for c in allowed):
        return set(allowed), False
    return set(), True  # fail closed: a malformed allowlist allows nothing


def _finite_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # huge int: finite, but no float ts/cost is that big
        return False


def _parse_row(row):
    """Normalise one history row, or return None if it is malformed.

    Only provider/mid/class/ts/success/cost survive; everything else in
    the row (prompt, messages, error, task id, ...) is dropped here.
    """
    if not isinstance(row, Mapping):
        return None
    provider, mid = row.get("provider"), row.get("model_id", row.get("id"))
    if not (isinstance(provider, str) and isinstance(mid, str)):
        model = row.get("model")
        if not isinstance(model, str) or "/" not in model:
            return None
        provider, mid = model.split("/", 1)
    if (not provider or not mid or provider != provider.strip()
            or mid != mid.strip()
            or any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F
                   for c in provider + mid)):
        return None
    ts = row.get("ts")
    if ts is not None and not (_finite_number(ts) and ts >= 0):
        return None
    success = row.get("success")
    if success is not None:
        if isinstance(success, bool):
            success = int(success)
        elif not (isinstance(success, int) and success in (0, 1)):
            return None
    cost = 0.0
    for field in _COST_FIELDS:
        if field in row and row[field] is not None:
            if not _finite_number(row[field]) or row[field] < 0:
                return None
            cost = max(cost, float(row[field]))
    paid_flag = row.get("paid")
    if paid_flag is not None and not isinstance(paid_flag, bool):
        return None
    task_class = row.get("task_class", row.get("task"))
    explicit_class = task_class is not None
    if not explicit_class:
        role = row.get("role")
        # Roles are free-form; only a role that names a routing class is one.
        task_class = role if isinstance(role, str) else None
    if task_class is not None:
        if not isinstance(task_class, str) or not task_class.strip():
            return None
        task_class = task_class.strip().lower().replace("-", "_")
        if not explicit_class and task_class not in TASK_CLASSES:
            task_class = None
    source = row.get("source")
    return {
        "provider": provider, "mid": mid, "task_class": task_class,
        "ts": float(ts) if ts is not None else None, "success": success,
        "cost": cost, "paid": paid_flag is True,
        "source": source if source in ("events", "usage") else None,
    }


def audit_routes(cfg, rows, *, max_rows=MAX_ROWS):
    """Audit an iterable of past-route rows against ``cfg``. Offline."""
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) \
            or not 1 <= max_rows <= MAX_ROWS:
        raise RouteAuditError(f"max_rows must be an integer in 1..{MAX_ROWS}")
    providers, models, extra = _configured(cfg)
    report = {
        "verdict": "clean", "routes": 0, "class_checked": 0,
        "unchecked_class": 0, "malformed": 0, "violation_count": 0,
        "by_kind": {}, "by_model": {}, "violations": [],
        "violations_truncated": False, "truncated": False,
        "prompts_withheld": True,
    }

    def flag(kind, parsed, detail):
        report["violation_count"] += 1
        report["by_kind"][kind] = report["by_kind"].get(kind, 0) + 1
        if parsed is not None:
            key = _label(f"{parsed['provider']}/{parsed['mid']}")
            if key in report["by_model"]:
                report["by_model"][key]["violations"] += 1
        if len(report["violations"]) < MAX_LISTED_VIOLATIONS:
            report["violations"].append({
                "kind": kind,
                "model": _label(f"{parsed['provider']}/{parsed['mid']}")
                if parsed else "<withheld>",
                "task_class": parsed["task_class"] if parsed
                and parsed["task_class"] in TASK_CLASSES else None,
                "ts": parsed["ts"] if parsed else None,
                "source": parsed["source"] if parsed else None,
                "detail": detail,
            })
        else:
            report["violations_truncated"] = True

    for row in rows:
        if report["routes"] >= max_rows:
            report["truncated"] = True
            break
        report["routes"] += 1
        try:
            parsed = _parse_row(row)
        except Exception:  # hostile mapping: fail closed, never crash the audit
            parsed = None
        if parsed is None:
            report["malformed"] += 1
            flag("malformed", None, "history row is malformed; route not trusted")
            continue
        key = _label(f"{parsed['provider']}/{parsed['mid']}")
        counts = report["by_model"].setdefault(
            key, {"routes": 0, "successes": 0, "failures": 0, "violations": 0})
        counts["routes"] += 1
        if parsed["success"] == 1:
            counts["successes"] += 1
        elif parsed["success"] == 0:
            counts["failures"] += 1

        spec = models.get((parsed["provider"], parsed["mid"]))
        if spec is None:
            flag("unknown_model", parsed,
                 "model is not a configured enabled model")
            spec = {"id": parsed["mid"], "free": True}
        paid_reasons = []
        try:
            check_free(parsed["provider"], spec, extra=extra)
        except Exception:  # ConfigError, or a hostile spec: fail closed
            paid_reasons.append("model does not pass the free-model check")
        if parsed["paid"] or parsed["cost"] > 0:
            paid_reasons.append("route recorded spend")
        if paid_reasons:
            flag("paid", parsed, "; ".join(paid_reasons))

        task_class = parsed["task_class"]
        if task_class is None:
            report["unchecked_class"] += 1
        elif task_class not in TASK_CLASSES:
            report["class_checked"] += 1
            flag("unknown_class", parsed, "recorded task class is not a routing class")
        else:
            report["class_checked"] += 1
            allowed, malformed = _allowed_classes(providers, parsed["provider"])
            if malformed:
                flag("wrong_class", parsed,
                     "provider allowed_classes is malformed; failing closed")
            elif allowed is not None and task_class not in allowed:
                flag("wrong_class", parsed,
                     "provider does not allow this task class")

    report["by_model"] = dict(sorted(report["by_model"].items()))
    if report["violation_count"]:
        report["verdict"] = "violations"
    return report


def audit_store(cfg, store, *, limit=MAX_ROWS // 2):
    """Audit the store's recorded history (events + usage), newest bounded.

    ``limit`` bounds each source, so at most ``2 * limit`` rows audit.

    ``events`` holds every attempt but no class; ``usage`` holds the
    usage-bearing rows and a role. Both are audited (tagged by source),
    so a route can appear once in each; counts are per history row.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) \
            or not 1 <= limit <= MAX_ROWS // 2:
        raise RouteAuditError(f"limit must be an integer in 1..{MAX_ROWS // 2}")
    rows = []
    truncated = False
    with store.tx() as db:
        for source, query in (
            ("events", "SELECT model, ts, success FROM events ORDER BY id DESC"),
            ("usage", "SELECT model, ts, success, role FROM usage ORDER BY id DESC"),
        ):
            fetched = db.execute(f"{query} LIMIT ?", (limit + 1,)).fetchall()
            truncated = truncated or len(fetched) > limit
            for record in reversed(fetched[:limit]):
                row = dict(record)
                row["source"] = source
                rows.append(row)
    report = audit_routes(cfg, rows, max_rows=MAX_ROWS)
    report["truncated"] = report["truncated"] or truncated
    return report


def format_report(report):
    """One-screen text summary; prompts are never included."""
    lines = [
        f"route audit: {report['verdict']} "
        f"({report['routes']} routes, {report['violation_count']} violations, "
        f"{report['class_checked']} class-checked, "
        f"{report['unchecked_class']} without a recorded class; "
        "prompts withheld)"
    ]
    for key, counts in report["by_model"].items():
        lines.append(
            f"  {key}: {counts['routes']} routes, "
            f"{counts['successes']} ok, {counts['failures']} failed, "
            f"{counts['violations']} violations")
    for violation in report["violations"]:
        lines.append(
            f"  {violation['kind']}: {violation['model']} "
            f"class={violation['task_class']} — {violation['detail']}")
    if report["violations_truncated"]:
        lines.append("  … further violations counted but not listed")
    if report["truncated"]:
        lines.append("  … history truncated at the audit limit")
    return "\n".join(lines)
