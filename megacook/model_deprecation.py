"""Model-deprecation migration plan: what is dying, what free model replaces it.

Free tiers retire models without much notice (NVIDIA's old gpt-oss ids went
HTTP 410; OpenRouter ``:free`` ids rotate).  ``freewatch`` already diffs the
catalogues and reports allowlisted ids as *gone*, and ``quality`` already
measures which free models are actually good per task class — but nothing
composed those signals with the configured models into an answer to "this
model I route to is deprecated/unknown; what do I move to, in what order?".

``plan_migration`` is that composition, and it is **plan only**: a pure
function of its inputs.  It edits nothing, writes nothing, fetches nothing
and routes nothing.  A human reads the plan (``render_plan``) and edits the
config by hand, exactly like a freewatch proposal.

Signals composed:

- **config** — models in use: ``providers.*.models``, ``routing.prefer``
  references (including references to models that are not configured at
  all), and ``opencode_workers.models``;
- **catalogue** — caller-supplied catalogue entries (list of dicts, or a
  provider -> entries mapping): deprecation flag/status, deprecation /
  sunset / shutdown date, provider successor hint, context window, and
  free/paid price evidence;
- **freewatch report** — a ``megacook.freewatch/1`` report dict: ``gone``
  ids are deprecated, ``new`` ids are replacement candidates only when the
  source verification proves them free (``price_zero`` /
  ``provider_policy``; gemini's ``unverified`` ids are never suggested),
  and a source that was unavailable makes its models *unknown*, never
  gone (the same fail-closed rule freewatch itself uses);
- **quality** — a ``quality.QualityStore`` or a plain
  ``{"provider/id": score}`` mapping, per task category.  Insufficient /
  missing / non-finite scores are the neutral prior, never a promotion.

£0 wall: a replacement is suggested only with positive free evidence —
configured ``free = true`` passing ``config.check_free`` (the hard
allowlist, paid providers refused), or catalogue zero-price / explicit
free evidence that also passes ``check_free``.  A provider successor hint
is honoured only if the successor itself passes that gate: a paid
successor is never suggested.  When in doubt, not free, not suggested.

Hostile inputs fail soft per entry, never crash the plan: unparseable or
missing deprecation dates are ``date_unknown`` (never invented), duplicate
catalogue/config entries merge conservatively (deprecated wins, earliest
valid date wins, any paid evidence bars the model as a replacement,
smallest known context wins for candidates), and NaN/inf/bool quality or
context values are treated as unknown.
"""
from __future__ import annotations

import math
import re
import unicodedata
from datetime import date, datetime, timezone

from . import config as _config
from .quality import PRIOR_QUALITY, normalize_category

SCHEMA = "megacook.model-deprecation/1"

# Bound the work one call will do; beyond this, extra entries are counted
# in warnings and ignored rather than sorted into an unbounded plan.
MAX_CATALOGUE_ENTRIES = 20000
MAX_IN_USE = 5000

_PROVIDER_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
# Catalogue source name -> canonical provider name used in the plan.
# Zen free ids are routed as opencode/<id> worker models.
_PROVIDER_ALIAS = {"zen": "opencode"}
# Lanes that are free by construction but are not config providers:
# opencode (Zen zero-price worker ids) and local (loopback, £0).
_SPECIAL_FREE = frozenset({"opencode", "local"})

_DEPRECATED_STATUSES = frozenset({
    "deprecated", "deprecation", "sunset", "sunsetting", "shutdown",
    "shutting_down", "eol", "end_of_life", "end-of-life", "retired",
    "retiring", "removed", "discontinued", "legacy",
})
_DATE_FIELDS = ("deprecation_date", "deprecated_at", "sunset_date",
                "shutdown_date", "retirement_date", "expires_at",
                "end_of_life", "eol_date", "removal_date")
_CONTEXT_FIELDS = ("context_tokens", "context_length", "context_window",
                   "max_context_tokens")
_SUCCESSOR_FIELDS = ("replacement", "successor", "replaced_by", "migrate_to")


class DeprecationError(ValueError):
    """Raised for invalid plan arguments (never for hostile catalogue data)."""


# ------------------------------------------------------------------ helpers


def _valid_id(mid):
    return (isinstance(mid, str) and bool(mid) and len(mid) <= 256
            and not any(ch.isspace()
                        or unicodedata.category(ch) in ("Cc", "Cf", "Cs")
                        for ch in mid))


def _provider(name):
    if not isinstance(name, str):
        return None
    name = name.strip().lower()
    if not _PROVIDER_RE.fullmatch(name):
        return None
    return _PROVIDER_ALIAS.get(name, name)


def _finite_number(value):
    """float(value) for a finite non-bool number / numeric string, else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    elif not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _context(value):
    number = _finite_number(value)
    if number is None or number < 1 or number > 100_000_000:
        return None
    return int(number)


def _parse_date(value):
    """Aware UTC datetime for a date/datetime/epoch/ISO string, else None.

    Unknown spellings ("TBD", "soon", NaN, bools, huge ints) return None:
    an unknown date is reported as unknown, never guessed.
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day,
                        tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        number = _finite_number(value)
        if number is None or number <= 0:
            return None
        if number > 1e11:  # epoch milliseconds
            number /= 1000.0
        try:
            return datetime.fromtimestamp(number, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00")
                                            .replace("z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return None


def _now(value):
    if value is None:
        return datetime.now(timezone.utc)
    parsed = _parse_date(value)
    if parsed is None:
        raise DeprecationError("now must be a valid date/datetime/epoch")
    return parsed


def _is_zero_price(value):
    number = _finite_number(value)
    return number is not None and number == 0


def _price_evidence(entry):
    """'free', 'paid' or None from a catalogue entry's price fields."""
    if entry.get("free") is False:
        return "paid"
    pricing = entry.get("pricing")
    if isinstance(pricing, dict) and pricing:
        if "prompt" in pricing and "completion" in pricing and all(
                _is_zero_price(v) for v in pricing.values()):
            return "free"
        return "paid"  # any non-zero / unprovable price field: not free
    cost = entry.get("cost")
    if isinstance(cost, dict):
        text = cost.get("text") if isinstance(cost.get("text"), dict) else {}
        prices = []
        for side in ("input", "output"):
            node = text.get(side) if isinstance(text.get(side), dict) else {}
            prices.append(node.get("price"))
        if all(_is_zero_price(p) for p in prices):
            return "free"
        if any(p is not None for p in prices):
            return "paid"
    verification = entry.get("verification")
    if verification in ("price_zero", "provider_policy"):
        return "free"
    if verification == "unverified":
        return "paid"  # unproven free is treated as not free (never suggest)
    if entry.get("free") is True:
        return "free"
    return None


def _entry_context(entry):
    for field in _CONTEXT_FIELDS:
        ctx = _context(entry.get(field))
        if ctx is not None:
            return ctx
    top = entry.get("top_provider")
    if isinstance(top, dict):
        return _context(top.get("context_length"))
    return None


def _successor(entry, provider):
    for field in _SUCCESSOR_FIELDS:
        value = entry.get(field)
        if isinstance(value, dict):
            prov = _provider(value.get("provider")) or provider
            mid = value.get("id") or value.get("model")
            if _valid_id(mid):
                return (prov, mid)
        elif _valid_id(value):
            return (provider, value)
    return None


# --------------------------------------------------------------- catalogue


def _catalogue_rows(catalogue, warnings):
    """Normalise catalogue input to {(provider, id): merged signal}."""
    rows = {}
    if catalogue is None:
        return rows
    raw = []
    if isinstance(catalogue, dict):
        for provider, entries in catalogue.items():
            if isinstance(entries, (list, tuple)):
                raw.extend((provider, e) for e in entries)
            else:
                warnings.append("catalogue provider entry ignored (not a list)")
    elif isinstance(catalogue, (list, tuple)):
        raw = [(None, e) for e in catalogue]
    else:
        raise DeprecationError("catalogue must be a list or provider mapping")
    if len(raw) > MAX_CATALOGUE_ENTRIES:
        warnings.append(
            f"catalogue truncated to {MAX_CATALOGUE_ENTRIES} entries")
        raw = raw[:MAX_CATALOGUE_ENTRIES]
    skipped = 0
    for provider_hint, entry in raw:
        if isinstance(entry, str):
            entry = {"id": entry}
        if not isinstance(entry, dict):
            skipped += 1
            continue
        provider = _provider(entry.get("provider") or provider_hint)
        mid = entry.get("id") or entry.get("model") or entry.get("name")
        if provider == "gemini" and isinstance(mid, str) \
                and mid.startswith("models/"):
            mid = mid[len("models/"):]
        if provider is None or not _valid_id(mid):
            skipped += 1
            continue
        key = (provider, mid)
        row = rows.setdefault(key, {
            "provider": provider, "id": mid, "deprecated": False,
            "date": None, "date_present": False, "context_tokens": None,
            "price": None, "successor": None, "present": True,
        })
        status = entry.get("status") or entry.get("state") \
            or entry.get("lifecycle")
        if entry.get("deprecated") is True or (
                isinstance(status, str)
                and status.strip().lower() in _DEPRECATED_STATUSES):
            row["deprecated"] = True
        for field in _DATE_FIELDS:
            if field in entry and entry[field] not in (None, ""):
                row["date_present"] = True
                parsed = _parse_date(entry[field])
                if parsed is not None and (
                        row["date"] is None or parsed < row["date"]):
                    row["date"] = parsed
        ctx = _entry_context(entry)
        if ctx is not None:
            # Conservative merge: smallest known window.
            row["context_tokens"] = ctx if row["context_tokens"] is None \
                else min(row["context_tokens"], ctx)
        price = _price_evidence(entry)
        if price == "paid":
            row["price"] = "paid"  # any paid evidence wins over free
        elif price == "free" and row["price"] != "paid":
            row["price"] = "free"
        if row["successor"] is None:
            row["successor"] = _successor(entry, provider)
    if skipped:
        warnings.append(f"{skipped} malformed catalogue entr"
                        f"{'y' if skipped == 1 else 'ies'} ignored")
    return rows


def _freewatch_signals(report, warnings):
    """(gone, skipped, unavailable_providers, ok_providers, candidates)."""
    gone, skipped, unavailable, ok, candidates = set(), set(), set(), set(), {}
    if report is None:
        return gone, skipped, unavailable, ok, candidates
    sources = report.get("sources") if isinstance(report, dict) else None
    if not isinstance(sources, dict):
        warnings.append("freewatch report ignored (no sources object)")
        return gone, skipped, unavailable, ok, candidates
    for name, row in sources.items():
        provider = _provider(name)
        if provider is None or not isinstance(row, dict):
            continue
        if row.get("ok") is not True:
            unavailable.add(provider)
            continue  # stale gone/new from a failed source is never used
        ok.add(provider)
        for mid in row.get("gone") or []:
            if _valid_id(mid):
                gone.add((provider, mid))
        skipped_map = row.get("skipped")
        if isinstance(skipped_map, dict):
            for mid in skipped_map:
                if _valid_id(mid):
                    skipped.add((provider, mid))
        verification = row.get("verification")
        for mid in row.get("new") or []:
            if not _valid_id(mid):
                continue
            if verification in ("price_zero", "provider_policy"):
                candidates[(provider, mid)] = "freewatch"
            else:
                warnings.append(
                    f"{provider}/{mid}: freewatch candidate not suggested "
                    "(free status unverified)")
    return gone, skipped, unavailable, ok, candidates


# ------------------------------------------------------------------ config


def _in_use(cfg, warnings):
    """{(provider, id): row} for every model the config routes to."""
    rows = {}

    def add(provider, mid, *, configured, active, free, context, reference):
        provider = _provider(provider)
        if provider is None or not _valid_id(mid):
            warnings.append("config model reference ignored (invalid id)")
            return
        key = (provider, mid)
        row = rows.setdefault(key, {
            "provider": provider, "id": mid, "configured": False,
            "active": False, "free": None, "context_tokens": None,
            "references": [], "duplicates": 0, "local": provider == "local",
        })
        if configured and row["configured"]:
            row["duplicates"] += 1
        row["configured"] = row["configured"] or configured
        row["active"] = row["active"] or active
        if free is not None:
            # Any not-free declaration wins over a free one.
            row["free"] = False if (free is False or row["free"] is False) \
                else True
        if context is not None:
            row["context_tokens"] = context if row["context_tokens"] is None \
                else max(row["context_tokens"], context)
        if reference and reference not in row["references"]:
            row["references"].append(reference)

    providers = cfg.get("providers")
    if isinstance(providers, dict):
        for name, spec in providers.items():
            if not isinstance(spec, dict):
                continue
            provider_active = spec.get("enabled", True) is not False
            models = spec.get("models")
            if not isinstance(models, list):
                continue
            for m in models:
                if not isinstance(m, dict):
                    continue
                add(name, m.get("id"), configured=True,
                    active=provider_active and m.get("enabled", True) is not False,
                    free=m.get("free") if isinstance(m.get("free"), bool) else None,
                    context=_context(m.get("context_tokens")),
                    reference="config")
                if spec.get("local_models") is True:
                    row = rows.get((_provider(name), m.get("id")))
                    if row is not None:
                        row["local"] = True
    routing = cfg.get("routing")
    prefer = routing.get("prefer") if isinstance(routing, dict) else None
    if isinstance(prefer, dict):
        for category, refs in prefer.items():
            if not isinstance(refs, list):
                continue
            for ref in refs:
                if isinstance(ref, str) and "/" in ref:
                    provider, mid = ref.split("/", 1)
                    add(provider, mid, configured=False, active=True,
                        free=None, context=None,
                        reference=f"routing.prefer.{category}")
    workers = cfg.get("opencode_workers")
    models = workers.get("models") if isinstance(workers, dict) else None
    if isinstance(models, list):
        for ref in models:
            if isinstance(ref, str) and ref.startswith("opencode/"):
                add("opencode", ref[len("opencode/"):], configured=True,
                    active=True, free=True, context=None,
                    reference="opencode_workers")
    local = cfg.get("local_models")
    if isinstance(local, dict) and isinstance(local.get("models"), list):
        for mid in local["models"]:
            add("local", mid, configured=True, active=True, free=True,
                context=None, reference="local_models")
    if len(rows) > MAX_IN_USE:
        warnings.append(f"in-use models truncated to {MAX_IN_USE}")
        rows = dict(list(rows.items())[:MAX_IN_USE])
    return rows


def _extra_providers(cfg):
    extra = cfg.get("extra_providers")
    if isinstance(extra, dict):
        return tuple(k for k in extra if _provider(k))
    return ()


def _passes_free_gate(provider, mid, extra):
    """The £0 gate for suggesting a model: hard allowlist, paid refused."""
    if provider in _config.PAID_PROVIDERS:
        return False
    if provider in _SPECIAL_FREE:
        return True
    try:
        _config.check_free(provider, {"id": mid, "free": True}, extra=extra)
    except Exception:
        return False
    return True


# ----------------------------------------------------------------- quality


def _quality_lookup(quality, quality_store, category, now):
    def lookup(provider, mid):
        """(effective_quality, measured) — neutral prior when unproven."""
        value = None
        if quality_store is not None:
            try:
                info = quality_store.summary(
                    f"{provider}/{mid}", category, now=now.timestamp())
            except Exception:
                info = None
            if isinstance(info, dict):
                if info.get("sufficient") is True:
                    value = _finite_number(info.get("quality"))
                if value is not None and 0.0 <= value <= 1.0:
                    return round(value, 6), True
                return PRIOR_QUALITY, False
        if isinstance(quality, dict):
            raw = quality.get(f"{provider}/{mid}")
            if isinstance(raw, dict):
                if raw.get("sufficient") is False:
                    return PRIOR_QUALITY, False
                samples = _finite_number(
                    raw.get("effective_samples", raw.get("samples")))
                if samples is not None and samples < 3 \
                        and raw.get("sufficient") is not True:
                    return PRIOR_QUALITY, False
                raw = raw.get("quality", raw.get("score"))
            value = _finite_number(raw)
            if value is not None and 0.0 <= value <= 1.0:
                return round(value, 6), True
        return PRIOR_QUALITY, False
    return lookup


# -------------------------------------------------------------------- plan


def plan_migration(cfg, *, catalogue=None, freewatch_report=None,
                   quality=None, quality_store=None, category="code",
                   now=None, horizon_days=90, limit=5):
    """Build a deprecation migration plan.  Pure: edits/writes/fetches nothing.

    Returns a JSON-serialisable dict (schema ``megacook.model-deprecation/1``)
    listing every in-use model that is deprecated, retiring within
    ``horizon_days``, or unknown (missing from its catalogue, not proven
    free, referenced but not configured, catalogue unavailable, or no
    catalogue signal at all), each with up to ``limit`` free replacements
    ordered by context fit, provider-successor hint, quality for
    ``category``, same-provider, then context size.  Paid or unverified
    models are never suggested.
    """
    if not isinstance(cfg, dict):
        raise DeprecationError("cfg must be a config dict")
    category = normalize_category(category)
    if not category:
        raise DeprecationError("category must be a valid task category")
    if isinstance(horizon_days, bool) \
            or _finite_number(horizon_days) is None or horizon_days < 0:
        raise DeprecationError("horizon_days must be a finite number >= 0")
    if isinstance(limit, bool) or not isinstance(limit, int) \
            or not 1 <= limit <= 50:
        raise DeprecationError("limit must be an integer in [1, 50]")
    moment = _now(now)
    warnings = []
    cat = _catalogue_rows(catalogue, warnings)
    gone, fw_skipped, unavailable, fw_ok, fw_candidates = \
        _freewatch_signals(freewatch_report, warnings)
    in_use = _in_use(cfg, warnings)
    extra = _extra_providers(cfg)
    lookup = _quality_lookup(quality, quality_store, category, moment)
    catalogue_providers = {p for p, _ in cat}

    def signal(key):
        """(status, reasons, date, date_unknown) for one in-use model."""
        provider, mid = key
        row = in_use[key]
        entry = cat.get(key)
        reasons = []
        dep_date = entry["date"] if entry else None
        date_unknown = bool(entry and entry["date_present"]
                            and entry["date"] is None)
        if row["local"]:
            return "ok", ["local_model"], dep_date, date_unknown
        deprecated = bool(entry and entry["deprecated"]) or key in gone
        if entry and entry["deprecated"]:
            reasons.append("catalogue_deprecated")
        if key in gone:
            reasons.append("gone_from_catalogue")
        if dep_date is not None and dep_date <= moment:
            deprecated = True
            reasons.append("deprecation_date_passed")
        if deprecated:
            return "deprecated", reasons, dep_date, date_unknown
        if dep_date is not None:
            days = (dep_date - moment).total_seconds() / 86400.0
            if days <= horizon_days:
                return "retiring", ["deprecation_date_within_horizon"], \
                    dep_date, date_unknown
            return "ok", ["deprecation_date_beyond_horizon"], \
                dep_date, date_unknown
        # Unknown family: no positive evidence the model is alive and free.
        if provider in _config.PAID_PROVIDERS:
            reasons.append("paid_provider_not_free")
        if row["configured"] and row["free"] is not True \
                and provider not in _SPECIAL_FREE:
            reasons.append("not_marked_free_in_config")
        if row["configured"] and not _passes_free_gate(provider, mid, extra):
            reasons.append("not_on_free_allowlist")
        if entry is not None and entry["price"] == "paid":
            reasons.append("catalogue_not_proven_free")
        if key in fw_skipped:
            reasons.append("catalogue_not_proven_free")
        if not row["configured"]:
            reasons.append("referenced_not_configured")
        if reasons:
            return "unknown", sorted(set(reasons)), dep_date, date_unknown
        if entry is not None or provider in fw_ok:
            return "ok", ["present_in_catalogue"], dep_date, date_unknown
        if provider in catalogue_providers:
            return "unknown", ["missing_from_catalogue"], dep_date, date_unknown
        if provider in unavailable:
            return "unknown", ["catalogue_unavailable"], dep_date, date_unknown
        return "unknown", ["no_catalogue_signal"], dep_date, date_unknown

    statuses = {key: signal(key) for key in in_use}

    # Replacement pool: proven-free, not known deprecated/gone/retiring/
    # missing/not-free.  A configured model with merely no catalogue signal
    # stays eligible (megacook already trusts its allowlist entry); a model
    # missing from a supplied catalogue does not.
    pool = {}

    def offer(provider, mid, source, context):
        key = (provider, mid)
        if key in pool:
            pool[key]["sources"] = sorted(set(pool[key]["sources"]) | {source})
            if context is not None:
                pool[key]["context_tokens"] = context \
                    if pool[key]["context_tokens"] is None \
                    else min(pool[key]["context_tokens"], context)
            return
        pool[key] = {"provider": provider, "id": mid, "sources": [source],
                     "context_tokens": context}

    def candidate_blocked(key):
        entry = cat.get(key)
        if key in gone or key in fw_skipped:
            return True
        if entry is not None:
            if entry["deprecated"] or entry["price"] == "paid":
                return True
            if entry["date"] is not None and (
                    entry["date"] - moment).total_seconds() / 86400.0 \
                    <= horizon_days:
                return True  # never migrate onto a model about to retire
        status, reasons, _, _ = statuses.get(key, ("ok", [], None, False))
        if status in ("deprecated", "retiring"):
            return True
        return any(r in reasons for r in (
            "missing_from_catalogue", "catalogue_not_proven_free",
            "not_on_free_allowlist", "not_marked_free_in_config",
            "paid_provider_not_free", "referenced_not_configured"))

    for key, row in in_use.items():
        if not row["configured"] or candidate_blocked(key):
            continue
        if row["free"] is True and _passes_free_gate(*key, extra):
            ctx = row["context_tokens"]
            entry = cat.get(key)
            if entry is not None and entry["context_tokens"] is not None:
                ctx = entry["context_tokens"] if ctx is None \
                    else min(ctx, entry["context_tokens"])
            offer(key[0], key[1], "config", ctx)
    for key, entry in cat.items():
        if entry["price"] != "free" or candidate_blocked(key):
            continue
        if _passes_free_gate(*key, extra):
            offer(key[0], key[1], "catalogue", entry["context_tokens"])
    for key, source in fw_candidates.items():
        if candidate_blocked(key):
            continue
        if _passes_free_gate(*key, extra):
            entry = cat.get(key)
            offer(key[0], key[1], source,
                  entry["context_tokens"] if entry else None)

    entries = []
    counts = {"in_use": len(in_use), "ok": 0, "deprecated": 0,
              "retiring": 0, "unknown": 0, "with_replacement": 0,
              "without_replacement": 0}
    for key in sorted(in_use):
        status, reasons, dep_date, date_unknown = statuses[key]
        counts[status] += 1
        if status == "ok":
            continue
        row = in_use[key]
        entry = cat.get(key)
        need = row["context_tokens"]
        if need is None and entry is not None:
            need = entry["context_tokens"]
        successor = entry["successor"] if entry else None
        replacements = []
        for cand_key, cand in pool.items():
            if cand_key == key:
                continue
            ctx = cand["context_tokens"]
            if need is None or ctx is None:
                fit = "unknown"
            elif ctx >= need:
                fit = "fits"
            else:
                fit = "undersized"
            score, measured = lookup(*cand_key)
            replacements.append({
                "provider": cand["provider"], "id": cand["id"],
                "model": f"{cand['provider']}/{cand['id']}",
                "quality": score, "quality_measured": measured,
                "context_tokens": ctx, "context_fit": fit,
                "same_provider": cand["provider"] == key[0],
                "successor": successor == cand_key,
                "sources": cand["sources"],
                "already_configured": cand_key in in_use
                and in_use[cand_key]["configured"],
                "active": bool(cand_key in in_use
                               and in_use[cand_key]["active"]),
                "_fit_rank": {"fits": 0, "unknown": 1, "undersized": 2}[fit],
            })
        replacements.sort(key=lambda r: (
            r["_fit_rank"], not r["successor"], -r["quality"],
            not r["same_provider"], -(r["context_tokens"] or 0),
            r["provider"], r["id"]))
        replacements = replacements[:limit]
        for repl in replacements:
            del repl["_fit_rank"]
        if replacements:
            counts["with_replacement"] += 1
        else:
            counts["without_replacement"] += 1
        action = {"deprecated": "migrate", "retiring": "plan_migration"}.get(
            status, "verify_first")
        entries.append({
            "provider": key[0], "id": key[1],
            "model": f"{key[0]}/{key[1]}",
            "status": status, "action": action, "reasons": reasons,
            "configured": row["configured"], "active": row["active"],
            "references": row["references"],
            "duplicate_config_entries": row["duplicates"],
            "context_tokens": need,
            "deprecation_date": dep_date.date().isoformat()
            if dep_date else None,
            "date_unknown": date_unknown,
            "days_until": math.floor(
                (dep_date - moment).total_seconds() / 86400.0)
            if dep_date else None,
            "replacements": replacements,
            "no_free_replacement": not replacements,
        })
    rank = {"deprecated": 0, "retiring": 1, "unknown": 2}
    entries.sort(key=lambda e: (
        rank[e["status"]], not e["active"],
        e["days_until"] if e["days_until"] is not None else 10 ** 9,
        e["provider"], e["id"]))
    return {
        "schema": SCHEMA, "action": "plan_only", "edits_nothing": True,
        "generated_at": moment.astimezone(timezone.utc).isoformat(),
        "category": category, "horizon_days": horizon_days,
        "summary": counts, "entries": entries,
        "warnings": sorted(set(warnings)),
    }


def render_plan(plan):
    """Human-readable plan text.  Rendering edits nothing either."""
    summary = plan.get("summary") or {}
    lines = [
        "model deprecation migration plan (plan only — edits nothing; "
        "apply by hand)",
        f"in_use={summary.get('in_use', 0)} ok={summary.get('ok', 0)} "
        f"deprecated={summary.get('deprecated', 0)} "
        f"retiring={summary.get('retiring', 0)} "
        f"unknown={summary.get('unknown', 0)} "
        f"category={plan.get('category', 'code')}",
    ]
    if not plan.get("entries"):
        lines.append("no deprecated, retiring or unknown models in use")
    for entry in plan.get("entries") or []:
        when = entry.get("deprecation_date") or (
            "date unknown" if entry.get("date_unknown") else "no date")
        lines.append(
            f"{entry['model']}  {entry['status']}  action={entry['action']}  "
            f"when={when}  reasons={','.join(entry['reasons'])}")
        if entry.get("no_free_replacement"):
            lines.append("  replacements: none proven free (£0 wall held)")
        for i, repl in enumerate(entry.get("replacements") or [], 1):
            lines.append(
                f"  {i}. {repl['model']}  quality={repl['quality']}"
                f"{'' if repl['quality_measured'] else ' (unmeasured)'}  "
                f"context={repl['context_tokens'] or 'unknown'} "
                f"({repl['context_fit']})"
                f"{'  provider successor' if repl['successor'] else ''}")
    for warning in plan.get("warnings") or []:
        lines.append(f"warning: {warning}")
    return "\n".join(lines)
