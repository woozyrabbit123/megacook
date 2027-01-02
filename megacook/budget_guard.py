"""Offline £0 budget audit: recorded usage evidence vs the free allowlist.

doctor proves the *configured* setup is £0 (every enabled model passes
``config.check_free``). Nothing audited the *recorded* evidence already in
the store, so a paid or unknown-model row written by an older config, a
planted/corrupt database, or a provider since removed from the config was
invisible. This module composes the existing read APIs --
``Store.usage_summary()`` (per-model usage), ``Store.provider_ledger()``
(per-provider usage) and ``config.check_free`` (the £0 wall) -- plus the
kill-switch state, into one verdict:

- ``ok`` only when every evidenced provider/model is a currently configured
  model that passes ``check_free``, the config's enabled models all pass,
  counts are sane, and the store/kill-switch state was readable.
- ``blocked`` (fail closed) on paid-provider, paid/unallowlisted-model,
  unknown-provider, unknown-model (evidenced but not in the current config,
  so its freeness cannot be proved from the config), malformed, truncated
  or inconsistent evidence, or an unreadable store/kill switch.

It executes and sends nothing: no provider calls, no subprocess, no writes.
The only I/O is whatever the caller's store read methods and the existing
``privacy.kill_switch_on`` file check already do. Only whitelisted fields
are copied into the report -- prompt/answer/error/secret fields in the
evidence are never echoed, provider/model names are echoed only when they
match a strict identifier shape and are not secret-shaped, and error text
from a corrupt store is never propagated. The report is JSON-safe
(``json.dumps(..., allow_nan=False)``) and deterministically ordered.
"""
from __future__ import annotations

import math
import re
from itertools import islice

from .config import PAID_PROVIDERS, ConfigError, _extra_providers, check_free, provider_allowed
from .store import MAX_COUNTER

__all__ = ["audit_budget", "format_report"]

MAX_ROWS = 512        # evidenced models / ledger providers / configured models
MAX_REASONS = 128     # report stays bounded even under a row flood
MAX_COUNT = MAX_COUNTER

_COUNT_FIELDS = ("requests", "successful", "prompt_tokens",
                 "completion_tokens", "total_tokens")
_PROVIDER_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_MODEL_ID = re.compile(r"[A-Za-z0-9@][A-Za-z0-9._:/@-]{0,127}")
# A planted "model id" that is really a credential must never be echoed back.
_SECRET_SHAPED = re.compile(
    r"(?i)(?:^|[/_-])(?:sk|ghp|gho|github_pat|xox[baprs]|akia|bearer)[-_]"
    r"|secret|password|passwd|api[_-]?key|access[_-]?token"
    r"|(?:^|/)[0-9a-f]{32,}(?:$|/)|(?:^|/)[A-Za-z0-9+_=-]{40,}(?:$|/)")
_INVALID = "<invalid>"
_UNSET = object()  # distinguishes "fetch from store" from explicit None evidence


def _safe_provider(name):
    return name if isinstance(name, str) and _PROVIDER_NAME.fullmatch(name) \
        and not _SECRET_SHAPED.search(name) else None


def _safe_model(mid):
    return mid if isinstance(mid, str) and _MODEL_ID.fullmatch(mid) \
        and not _SECRET_SHAPED.search(mid) else None


class _Report:
    def __init__(self):
        self.reasons = []
        self._seen = set()

    def block(self, code, detail, provider=None, model=None):
        key = (code, provider, model, detail)
        if key in self._seen or len(self.reasons) >= MAX_REASONS:
            return
        self._seen.add(key)
        self.reasons.append({"code": code, "provider": provider,
                             "model": model, "detail": detail})


def _count(report, row, field, provider, model):
    """One evidenced count: missing -> 0, present-but-invalid -> blocked 0.

    Bool/text/NaN/inf/negative/fractional/over-cap values are malformed
    evidence (the real store sanitises on write and clamps on read, so any
    of these means the row did not come through it intact); fail closed
    rather than guess a number.
    """
    if field not in row:
        return 0, True
    value = row[field]
    ok = not isinstance(value, bool) and isinstance(value, (int, float))
    if ok and isinstance(value, float):
        ok = math.isfinite(value) and value.is_integer()
    if ok:
        ok = 0 <= value <= MAX_COUNT
    if not ok:
        report.block("malformed_count",
                     f"{field} is not a finite count in [0, {MAX_COUNT}]",
                     provider, model)
        return 0, False
    return int(value), True


def _counts(report, row, provider, model):
    out, clean = {}, True
    for field in _COUNT_FIELDS:
        out[field], ok = _count(report, row, field, provider, model)
        clean = clean and ok
    if clean and out["successful"] > out["requests"]:
        report.block("inconsistent_totals",
                     "successful exceeds requests", provider, model)
        clean = False
    return out, clean


def _configured(report, cfg):
    """Configured (provider, model) -> entry, auditing enabled models.

    Disabled stanzas are recorded (history from when they were enabled can
    still be proved free) but a disabled paid/unknown stanza with no usage
    evidence is not a block, matching doctor/validate. Returns
    (configured, extra_names, providers) with names already sanitised.
    """
    configured, providers = {}, {}
    if not isinstance(cfg, dict):
        report.block("malformed_config", "config is not a table")
        return configured, {}, providers
    try:
        extra = _extra_providers(cfg)
    except Exception:  # noqa: BLE001 - detail may echo a credentialed URL
        report.block("malformed_config", "extra_providers is not valid")
        extra = {}
    raw = cfg.get("providers")
    if not isinstance(raw, dict):
        report.block("malformed_config", "providers is not a table")
        return configured, extra, providers
    if len(raw) > MAX_ROWS:
        report.block("truncated", f"more than {MAX_ROWS} configured providers")
    for name, spec in islice(raw.items(), MAX_ROWS):
        provider = _safe_provider(name)
        if provider is None:
            report.block("malformed_config", "provider name is not a safe identifier")
            continue
        if not isinstance(spec, dict):
            report.block("malformed_config", "provider stanza is not a table", provider)
            continue
        enabled = spec.get("enabled", True)
        if not isinstance(enabled, bool):
            report.block("malformed_config", "enabled is not a boolean", provider)
            enabled = True  # fail closed: audit it as enabled
        providers[provider] = {"enabled": enabled}
        models = spec.get("models", [])
        if not isinstance(models, list):
            report.block("malformed_config", "models is not a list", provider)
            continue
        if len(models) > MAX_ROWS:
            report.block("truncated", f"more than {MAX_ROWS} configured models", provider)
        if enabled and not models:
            _provider_block(report, provider, extra)
        for m in models[:MAX_ROWS]:
            if not isinstance(m, dict) or _safe_model(m.get("id")) is None:
                if enabled:
                    report.block("malformed_config",
                                 "model entry has no safe id", provider)
                continue
            mid = m["id"]
            if (provider, mid) in configured:
                if enabled or provider not in PAID_PROVIDERS:
                    report.block("malformed_config", "duplicate configured model",
                                 provider, mid)
                continue
            configured[(provider, mid)] = {
                "enabled": enabled,
                "free": m.get("free") is True,
                "paid": m.get("paid") is True,
            }
            if enabled:
                _check_model(report, provider, mid, configured[(provider, mid)], extra)
    return configured, extra, providers


def _provider_block(report, provider, extra):
    """Block code for a provider with no provable free lane, else None."""
    if provider in PAID_PROVIDERS:
        report.block("paid_provider", "provider is on the paid deny list", provider)
        return "paid_provider"
    if not provider_allowed(provider, extra):
        report.block("unknown_provider",
                     "provider is not on the free allowlist", provider)
        return "unknown_provider"
    return None


def _check_model(report, provider, mid, entry, extra):
    """True iff this configured model is provably £0 under check_free."""
    if _provider_block(report, provider, extra):
        return False
    if entry["paid"] or not entry["free"]:
        report.block("paid_or_unallowlisted_model",
                     "model is marked paid or not explicitly free = true",
                     provider, mid)
        return False
    try:
        check_free(provider, {"id": mid, "free": True}, extra=extra)
    except ConfigError:
        # Never propagate the message: it embeds the raw provider/model.
        report.block("paid_or_unallowlisted_model",
                     "model refused by the free allowlist (check_free)",
                     provider, mid)
        return False
    return True


def _classify(report, provider, mid, configured, extra):
    """Status of one evidenced model: "free" only if provably £0."""
    if _provider_block(report, provider, extra):
        return "blocked"
    entry = configured.get((provider, mid))
    if entry is not None:
        return "free" if _check_model(report, provider, mid, entry, extra) else "blocked"
    # Evidenced but not in the current config: its freeness cannot be proved
    # from the config (for most providers check_free has no pinned id list,
    # so the free = true we would have to synthesise proves nothing).
    try:
        check_free(provider, {"id": mid, "free": True}, extra=extra)
    except ConfigError:
        report.block("paid_or_unallowlisted_model",
                     "evidenced model refused by the free allowlist (check_free)",
                     provider, mid)
    else:
        report.block("unknown_model",
                     "evidenced model is not in the current config; "
                     "cannot prove it was free", provider, mid)
    return "blocked"


def _fetch(report, store, method):
    try:
        return getattr(store, method)()
    except Exception as e:  # noqa: BLE001 - corrupt store: fail closed, no echo
        report.block("store_unreadable",
                     f"{method} failed ({type(e).__name__}); evidence unavailable")
        return None


def _kill_switch(report, cfg, kill_switch):
    if kill_switch is None:
        from .privacy import kill_switch_on
        kill_switch = kill_switch_on
    if callable(kill_switch):
        try:
            kill_switch = kill_switch(cfg if isinstance(cfg, dict) else {})
        except Exception as e:  # noqa: BLE001 - state unprovable: fail closed
            report.block("kill_switch_unreadable",
                         f"kill-switch state unavailable ({type(e).__name__})")
            return "unknown"
    if kill_switch is True:
        return "on"
    if kill_switch is False:
        return "off"
    report.block("kill_switch_unreadable", "kill-switch state is not a boolean")
    return "unknown"


def audit_budget(cfg, store=None, *, usage=_UNSET, ledger=_UNSET, kill_switch=None):
    """Audit recorded usage evidence against the £0 wall. See module docstring.

    ``store`` is any object with ``usage_summary()`` / ``provider_ledger()``
    (the real ``Store``); ``usage`` / ``ledger`` inject those dicts directly
    (offline snapshots, tests) and override the store per-field; omitting
    one side audits the other alone, explicit ``None`` is malformed evidence,
    and with no evidence at all the verdict is blocked: £0 cannot be proved
    from nothing.
    ``kill_switch`` is a bool, a ``cfg -> bool`` callable, or None to read
    the real state via ``privacy.kill_switch_on``. Inputs are not mutated.
    """
    report = _Report()
    configured, extra, providers = _configured(report, cfg)
    absent = usage is _UNSET and ledger is _UNSET and store is None
    if usage is _UNSET:
        usage = _fetch(report, store, "usage_summary") if store is not None else {}
    if ledger is _UNSET:
        ledger = _fetch(report, store, "provider_ledger") if store is not None else {}
    if absent:
        report.block("malformed_evidence", "no usage evidence supplied")

    models, rollup = [], {}
    totals = {f: 0 for f in _COUNT_FIELDS}
    truncated = False

    def provider_row(provider):
        return rollup.setdefault(provider, {
            "provider": provider, "status": "free", "models": 0,
            "requests": 0, "successful": 0, "total_tokens": 0,
            "ledger_requests": 0, "ledger_total_tokens": 0,
            "ledger_today_requests": 0, "ledger_today_total_tokens": 0})

    # --- per-model usage evidence
    by_model = usage.get("by_model") if isinstance(usage, dict) else None
    if not isinstance(by_model, dict):
        report.block("malformed_evidence", "usage summary has no by_model table")
        by_model = {}
    by_model = by_model or {}
    if len(by_model) > MAX_ROWS:
        truncated = True
        report.block("truncated", f"more than {MAX_ROWS} evidenced models")
    sums_clean = not truncated
    for key, row in islice(by_model.items(), MAX_ROWS):
        if not isinstance(key, str) or "/" not in key or not isinstance(row, dict):
            report.block("malformed_evidence",
                         "usage row key is not 'provider/model' or row is not a table")
            sums_clean = False
            continue
        raw_provider, _, raw_mid = key.partition("/")
        provider, mid = _safe_provider(raw_provider), _safe_model(raw_mid)
        if provider is None or mid is None:
            report.block("malformed_evidence",
                         "evidenced provider/model is not a safe identifier",
                         provider, mid)
            sums_clean = False
            provider, mid = provider or _INVALID, mid or _INVALID
            counts, _ = _counts(report, row, provider, mid)
            models.append({"key": f"{provider}/{mid}", "provider": provider,
                           "model": mid, "status": "blocked", "configured": False,
                           **counts})
            provider_row(provider)["status"] = "blocked"
            continue
        status = _classify(report, provider, mid, configured, extra)
        counts, clean = _counts(report, row, provider, mid)
        if not clean:
            status = "blocked"
        sums_clean = sums_clean and clean
        models.append({"key": key, "provider": provider, "model": mid,
                       "status": status,
                       "configured": (provider, mid) in configured, **counts})
        prow = provider_row(provider)
        prow["models"] += 1
        if status != "free":
            prow["status"] = "blocked"
        for f in ("requests", "successful", "total_tokens"):
            prow[f] += counts[f]
        for f in _COUNT_FIELDS:
            totals[f] += counts[f]

    # Declared totals must agree with the per-model rows they summarise.
    if isinstance(usage, dict) and sums_clean:
        for f in _COUNT_FIELDS:
            if f in usage:
                declared, ok = _count(report, usage, f, None, None)
                if ok and declared != totals[f]:
                    report.block("inconsistent_totals",
                                 f"declared {f} does not match per-model sum")
    for f in _COUNT_FIELDS:
        if totals[f] > MAX_COUNT:
            report.block("malformed_count", f"total {f} exceeds the count cap")
            totals[f] = MAX_COUNT

    # --- per-provider ledger evidence (catches providers with no usage rows)
    if not isinstance(ledger, dict):
        report.block("malformed_evidence", "provider ledger is not a table")
        ledger = {}
    ledger = ledger or {}
    if len(ledger) > MAX_ROWS:
        truncated = True
        report.block("truncated", f"more than {MAX_ROWS} ledger providers")
    for name, row in islice(ledger.items(), MAX_ROWS):
        provider = _safe_provider(name)
        if provider is None or not isinstance(row, dict):
            report.block("malformed_evidence",
                         "ledger row provider is not a safe identifier or row "
                         "is not a table", provider)
            if provider is not None:
                provider_row(provider)["status"] = "blocked"
            continue
        prow = provider_row(provider)
        if _provider_block(report, provider, extra):
            prow["status"] = "blocked"
        elif provider not in providers:
            report.block("unknown_model",
                         "ledger provider is not in the current config; "
                         "cannot prove its models were free", provider)
            prow["status"] = "blocked"
        today = row.get("today") if isinstance(row.get("today"), dict) else {}
        if "today" in row and not isinstance(row["today"], dict):
            report.block("malformed_evidence", "ledger today is not a table", provider)
            prow["status"] = "blocked"
        clean = True
        for dest, src, field in (
                ("ledger_requests", row, "requests"),
                ("ledger_total_tokens", row, "total_tokens"),
                ("ledger_today_requests", today, "requests"),
                ("ledger_today_total_tokens", today, "total_tokens")):
            prow[dest], ok = _count(report, src, field, provider, None)
            clean = clean and ok
        if not clean:
            prow["status"] = "blocked"

    for prow in rollup.values():
        for f in ("requests", "successful", "total_tokens"):
            prow[f] = min(prow[f], MAX_COUNT)
    switch = _kill_switch(report, cfg, kill_switch)
    models.sort(key=lambda m: m["key"])
    ok = not report.reasons
    return {
        "verdict": "ok" if ok else "blocked",
        "ok": ok,
        "kill_switch": switch,
        "totals": totals,
        "providers": [rollup[p] for p in sorted(rollup)],
        "models": models,
        "reasons": report.reasons,
        "evidence": {
            "usage_rows": min(len(by_model), MAX_ROWS),
            "ledger_providers": min(len(ledger), MAX_ROWS),
            "configured_models": len(configured),
            "truncated": truncated,
        },
    }


def format_report(report: dict) -> str:
    """Plain-text rendering; every name in it was sanitised by audit_budget."""
    lines = [f"£0 budget audit: verdict: {report['verdict']} "
             f"(kill switch: {report['kill_switch']})"]
    t = report["totals"]
    lines.append(f"usage: {t['requests']} request(s), {t['successful']} successful, "
                 f"{t['total_tokens']} total token(s) across "
                 f"{len(report['models'])} evidenced model(s)")
    for m in report["models"]:
        lines.append(f"  [{m['status']}] {m['key']}: {m['requests']} request(s), "
                     f"{m['total_tokens']} total token(s)")
    for r in report["reasons"]:
        where = "/".join(x for x in (r["provider"], r["model"]) if x)
        lines.append(f"  blocked: {r['code']}" + (f" {where}" if where else "")
                     + f" - {r['detail']}")
    return "\n".join(lines) + "\n"
