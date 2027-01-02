"""Offline £0 cost audit of every recorded provider call.

Run it on its own::

    python3 -m megacook.cost_audit [--config PATH] [--json]

Doctor proves the *configuration* is £0; this proves the *history* is.
It composes two existing sources, offline and without calling any
provider:

- the store's per-provider ledger (``Store.provider_ledger``) --
  cumulative recorded attempts per provider, and
- the store's per-model usage rows (``Store.usage_summary``) -- the
  recorded calls that carry a model id,

and classifies every recorded call against the config free allowlist
(``config.check_free``) into exactly one of:

- ``free`` -- the model is in the current config and passes
  ``check_free`` (and is not marked ``paid = true``), or the call is an
  unmodelled ledger remainder for a provider whose every configured
  model is allowlisted free;
- ``paid-evidence`` -- spend evidence: a hard-denied paid provider
  (e.g. nous, whose ``:free`` ids billed a paid balance), a configured
  model marked paid or failing ``check_free``, an unconfigured model
  whose id shape ``check_free`` refuses (e.g. an OpenRouter id without
  ``:free``), or an unmodelled remainder for a provider whose every
  configured model is paid/non-free;
- ``unknown`` -- recorded, but not provable either way from the current
  config: an unconfigured free-shaped model, a provider no longer (or
  never) configured, or an unmodelled remainder for a provider with a
  mix of free and paid models.

Usage rows are a subset of ledger attempts (a call without a usage
block or task id leaves no usage row, and old rows are pruned), so the
ledger remainder per provider -- ledger requests minus model-recorded
requests -- is classified at provider level, conservatively as above.
Model rows beyond the ledger total (ledger accounting is best-effort
in the store) are still classified: recorded calls never vanish.
429-only ledger rows and priority counters beyond the classified
total are likewise counted (unknown unless the provider itself is
paid-evidence), and a configured provider route pointing away from
the pinned gateway endpoint is spend evidence however free the model
id looks -- ``check_free`` proves the id, not where it was sent.

Verdict: ``pass`` only when every recorded call is ``free`` and no
record was malformed.  Any paid-evidence call fails (``spend_evidence``
is set), and unknown calls fail too -- an audit that cannot prove £0
must not report £0.  Exit codes: 0 pass, 1 fail, 2 config/store error.

Reports carry provider/model ids and counts only: never API key names
or values, base URLs, error text, or prompt/content.  Malformed ids
(planted rows) are replaced with ``<invalid>`` rather than echoed, and
malformed counts fail closed instead of offsetting real calls.  The
CLI never initialises state: a missing, empty, unmarked or corrupt
ledger database is an inconclusive fail, not a fresh zero.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import stat
import sys
import urllib.parse
from pathlib import Path

from .config import (OFFICIAL, PAID_PROVIDERS, ConfigError, _extra_providers,
                     check_free, load, state_dir)
from .store import MARKER, MAX_COUNTER, Store

FREE = "free"
PAID_EVIDENCE = "paid-evidence"
UNKNOWN = "unknown"

# Display cap only: totals always cover every recorded call, however
# many distinct (possibly planted) model ids the store holds.
MAX_ENTRIES = 500
_INVALID = "<invalid>"
_PROVIDER_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
# Model ids in the wild: vendor/model:free, @cf/vendor/model, plain ids.
_MODEL_ID = re.compile(r"[A-Za-z0-9@][A-Za-z0-9@._/:-]{0,199}")
_CLASS_ORDER = {PAID_EVIDENCE: 0, UNKNOWN: 1, FREE: 2}


def _safe_provider(value):
    return value if isinstance(value, str) and _PROVIDER_ID.fullmatch(value) \
        else _INVALID


def _safe_model(value):
    return value if isinstance(value, str) and _MODEL_ID.fullmatch(value) \
        else _INVALID


def _count(value):
    """A recorded-call count, strictly: int in [0, MAX_COUNTER] or None.

    Bool/text/float/negative counts are malformed records, never a
    fabricated zero and never an offset against real calls.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0 or value > MAX_COUNTER:
        return None
    return value


class _ConfigView:
    """The audit's read of the config: model specs and allowlist inputs.

    Defensive throughout -- ``audit_costs`` accepts an unvalidated cfg
    (the CLI passes ``config.load`` output), so malformed sections
    degrade classifications to unknown/paid-evidence, never crash and
    never upgrade a call to free.
    """

    def __init__(self, cfg):
        cfg = cfg if isinstance(cfg, dict) else {}
        providers = cfg.get("providers")
        self.providers = providers if isinstance(providers, dict) else {}
        try:
            self.extra = _extra_providers(cfg)
            self.extra_error = False
        except ConfigError:
            # Extra endpoints unverifiable: their models become unknown,
            # not paid-evidence and never free.
            self.extra, self.extra_error = {}, True
        # (provider, model id) -> [spec, ...]; duplicates keep every spec
        # so the worst one wins.  provider -> [spec, ...] plus a flag
        # for malformed model entries with no usable id.
        self.specs = {}
        self.provider_specs = {}
        self.provider_malformed = set()
        for name, spec in self.providers.items():
            if not isinstance(name, str) or not isinstance(spec, dict):
                if isinstance(name, str):
                    self.provider_malformed.add(name)
                continue
            models = spec.get("models")
            if not isinstance(models, list):
                if models is not None:
                    self.provider_malformed.add(name)
                models = []
            self.provider_specs[name] = []
            for model in models:
                if not isinstance(model, dict) \
                        or not isinstance(model.get("id"), str):
                    self.provider_malformed.add(name)
                    continue
                self.provider_specs[name].append(model)
                self.specs.setdefault((name, model["id"]), []).append(model)
        # OpenCode worker calls are recorded under provider "opencode"
        # with the bare model id; the config lists them as
        # "opencode/<id>" Zen-free ids (validate() refuses metered
        # opencode-go ids there).
        ow = cfg.get("opencode_workers")
        models = ow.get("models") if isinstance(ow, dict) else None
        self.opencode_models = set()
        self.opencode_malformed = False
        if isinstance(models, list):
            for model in models:
                if isinstance(model, str) and model.startswith("opencode/") \
                        and len(model) > len("opencode/") \
                        and "/" not in model[len("opencode/"):]:
                    self.opencode_models.add(model[len("opencode/"):])
                else:
                    self.opencode_malformed = True
        elif models is not None:
            self.opencode_malformed = True

    def _route_paid(self, provider):
        """Configured route bypasses the pinned gateway endpoint.

        check_free proves the model id, not where it was sent; a
        provider stanza pointing anywhere but the verified OFFICIAL /
        extra endpoint is spend evidence however free the id looks.
        (The CLI's validated config already pins this; direct
        audit_costs callers may pass an unvalidated cfg.)
        """
        spec = self.providers.get(provider)
        if not isinstance(spec, dict):
            return False
        expected = OFFICIAL.get(provider) or self.extra.get(provider)
        if expected is None:
            return False
        base = spec.get("base_url")
        return not isinstance(base, str) or base.rstrip("/") != expected

    def _spec_state(self, provider, spec):
        """'free' | 'paid' | 'unknown' for one configured model spec."""
        if spec.get("paid") is True or self._route_paid(provider):
            return "paid"
        try:
            check_free(provider, spec, extra=self.extra)
        except ConfigError:
            if self.extra_error and provider not in OFFICIAL \
                    and provider in self.providers:
                return "unknown"
            return "paid"
        return "free"

    def classify_model(self, provider, mid):
        if provider in PAID_PROVIDERS:
            return PAID_EVIDENCE
        if provider == "opencode":
            return FREE if mid in self.opencode_models else UNKNOWN
        if self._route_paid(provider):
            return PAID_EVIDENCE
        specs = self.specs.get((provider, mid))
        if specs:
            states = [self._spec_state(provider, s) for s in specs]
            if "paid" in states:
                return PAID_EVIDENCE
            return UNKNOWN if "unknown" in states else FREE
        if provider in OFFICIAL or provider in self.extra:
            # Unconfigured model on a known provider: an id shape
            # check_free refuses is spend evidence; a free shape is
            # only unknown -- it is not in the current config, so the
            # audit cannot prove it was free-configured when called.
            try:
                check_free(provider, {"id": mid, "free": True},
                           extra=self.extra)
            except ConfigError:
                return PAID_EVIDENCE
            return UNKNOWN
        return UNKNOWN

    def classify_remainder(self, provider):
        """Classify unmodelled ledger calls for one provider."""
        if provider in PAID_PROVIDERS:
            return PAID_EVIDENCE
        if provider == "opencode":
            if self.opencode_models and not self.opencode_malformed:
                return FREE
            return UNKNOWN
        specs = self.provider_specs.get(provider)
        if not specs or provider in self.provider_malformed:
            return UNKNOWN
        states = [self._spec_state(provider, s) for s in specs]
        if all(s == "free" for s in states):
            return FREE
        if all(s == "paid" for s in states):
            return PAID_EVIDENCE
        # Mixed free/paid (or unverifiable extra) models: the remainder
        # could be either, so it is unknown, not proven spend.
        return UNKNOWN


def audit_costs(cfg, store) -> dict:
    """Classify every recorded call in ``store`` against ``cfg``.

    ``store`` is duck-typed: anything with ``provider_ledger()`` and
    ``usage_summary()`` (a real ``Store`` in the CLI).  Returns the
    report dict described in the module docstring; ids/counts only.
    """
    view = _ConfigView(cfg)
    invalid = 0
    entries = {}  # (provider, model, classification, source) -> calls

    def add(provider, model, classification, source, calls):
        if calls <= 0:
            return
        key = (_safe_provider(provider),
               None if model is None else _safe_model(model),
               classification, source)
        entries[key] = entries.get(key, 0) + calls

    # -- per-model recorded calls -------------------------------------
    usage = store.usage_summary()
    by_model = usage.get("by_model") if isinstance(usage, dict) else None
    model_by_provider = {}
    model_recorded = 0
    if not isinstance(by_model, dict):
        invalid += 1
        by_model = {}
    for key, row in by_model.items():
        calls = _count(row.get("requests")) if isinstance(row, dict) else None
        if calls is None:
            invalid += 1
            continue
        model_recorded += calls
        if not isinstance(key, str) or "/" not in key:
            invalid += 1
            add(_INVALID, _INVALID, UNKNOWN, "model", calls)
            continue
        provider, mid = key.split("/", 1)
        model_by_provider[provider] = \
            model_by_provider.get(provider, 0) + calls
        add(provider, mid, view.classify_model(provider, mid),
            "model", calls)
    # A usage total beyond the per-model rows is recorded calls with no
    # model id attached: unknown, never dropped.
    total = _count(usage.get("requests")) if isinstance(usage, dict) else None
    if total is None:
        invalid += 1
    elif total > model_recorded:
        add(_INVALID, _INVALID, UNKNOWN, "model", total - model_recorded)
        model_recorded = total
    elif total < model_recorded:
        invalid += 1

    # -- per-provider ledger remainder --------------------------------
    ledger = store.provider_ledger()
    ledger_requests = 0
    unmodelled = 0
    if not isinstance(ledger, dict):
        invalid += 1
        ledger = {}
    for provider, row in ledger.items():
        calls = _count(row.get("requests")) if isinstance(row, dict) else None
        if calls is None or not isinstance(provider, str):
            invalid += 1
            continue
        successes = _count(row.get("successes"))
        failures = _count(row.get("failures"))
        if successes is None or failures is None \
                or successes + failures != calls:
            invalid += 1
        # record_rate_limit does not increment requests, so 429s beyond
        # the request count are recorded attempts the ledger total
        # alone would hide.
        rate_limits = _count(row.get("rate_limits", 0))
        if rate_limits is None:
            invalid += 1
            rate_limits = 0
        if rate_limits > calls:
            invalid += 1
            calls = rate_limits
        ledger_requests += calls
        remainder = calls - model_by_provider.pop(provider, 0)
        if remainder > 0:
            unmodelled += remainder
            add(provider, None, view.classify_remainder(provider),
                "ledger-remainder", remainder)
        # remainder < 0: model rows beyond the ledger, already
        # classified above; recorded calls never vanish or double-count.

    # Priority counters count every attempt that carried a priority,
    # independently of the (best-effort) ledger touch.  Any excess over
    # the calls classified so far is recorded attempts with no model
    # or provider attached: unknown, never dropped.
    by_priority = usage.get("by_priority") if isinstance(usage, dict) else None
    if by_priority is not None:
        if not isinstance(by_priority, dict):
            invalid += 1
        else:
            priority_total = 0
            for row in by_priority.values():
                calls = _count(row.get("requests")) \
                    if isinstance(row, dict) else None
                if calls is None:
                    invalid += 1
                else:
                    priority_total += calls
            classified = sum(entries.values())
            if priority_total > classified:
                add(_INVALID, _INVALID, UNKNOWN, "priority-counter",
                    priority_total - classified)

    totals = {"calls": 0, "free": 0, "paid_evidence": 0, "unknown": 0}
    for (_provider, _model, classification, _source), calls in entries.items():
        totals["calls"] += calls
        totals[classification.replace("-", "_")] += calls

    ordered = sorted(
        entries.items(),
        key=lambda item: (_CLASS_ORDER[item[0][2]], -item[1],
                          item[0][0], item[0][1] or "", item[0][3]))
    shown = ordered[:MAX_ENTRIES]
    ok = totals["paid_evidence"] == 0 and totals["unknown"] == 0 \
        and invalid == 0
    return {
        "ok": ok,
        "verdict": "pass" if ok else "fail",
        "spend_evidence": totals["paid_evidence"] > 0,
        "totals": totals,
        "ledger_requests": ledger_requests,
        "model_recorded_requests": model_recorded,
        "unmodelled_requests": unmodelled,
        "invalid_records": invalid,
        "entries": [
            {"provider": provider, "model": model,
             "classification": classification, "calls": calls,
             "source": source}
            for (provider, model, classification, source), calls in shown
        ],
        "entries_truncated": len(ordered) - len(shown),
    }


def _inconclusive() -> dict:
    """No ledger database to audit: fail closed, zero invented calls."""
    return {
        "ok": False, "verdict": "fail", "spend_evidence": False,
        "totals": {"calls": 0, "free": 0, "paid_evidence": 0, "unknown": 0},
        "ledger_requests": 0, "model_recorded_requests": 0,
        "unmodelled_requests": 0, "invalid_records": 1,
        "entries": [], "entries_truncated": 0,
    }


def render(report: dict) -> str:
    totals = report["totals"]
    lines = [
        f"cost audit: {report['verdict']} "
        f"(calls={totals['calls']} free={totals['free']} "
        f"paid-evidence={totals['paid_evidence']} "
        f"unknown={totals['unknown']} "
        f"invalid_records={report['invalid_records']})",
        f"ledger_requests={report['ledger_requests']} "
        f"model_recorded_requests={report['model_recorded_requests']} "
        f"unmodelled_requests={report['unmodelled_requests']}",
    ]
    for entry in report["entries"]:
        model = entry["model"] if entry["model"] is not None else "-"
        lines.append(
            f"  {entry['classification']:13} {entry['provider']}/{model} "
            f"calls={entry['calls']} source={entry['source']}")
    if report["entries_truncated"]:
        lines.append(
            f"  ... {report['entries_truncated']} more entr"
            f"{'y' if report['entries_truncated'] == 1 else 'ies'} truncated")
    return "\n".join(lines) + "\n"


def _ledger_ready(cfg) -> bool:
    """An existing, initialised ledger database is there to audit.

    Store() would otherwise create/adopt one (fresh tables, marker)
    and a corrupt or deleted history would audit as zero calls.
    Probe read-only: regular non-empty DB file, quota marker present,
    and the ledger/usage tables actually in the database.
    """
    directory = Path(state_dir(cfg))
    try:
        db_info = (directory / "megacook.sqlite3").lstat()
        marker_info = (directory / MARKER).lstat()
    except OSError:
        return False
    if not stat.S_ISREG(db_info.st_mode) or db_info.st_nlink != 1 \
            or db_info.st_size == 0 \
            or not stat.S_ISREG(marker_info.st_mode):
        return False
    uri = "file:" + urllib.parse.quote(
        str(directory / "megacook.sqlite3")) + "?mode=ro"
    try:
        db = sqlite3.connect(uri, uri=True, timeout=2)
        try:
            tables = {row[0] for row in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            db.close()
    except sqlite3.Error:
        return False
    return {"provider_ledger", "usage"} <= tables


def main(argv=None, *, cfg=None, store=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.cost_audit",
        description="Offline £0 audit of recorded provider calls "
                    "(ids and counts only)")
    parser.add_argument("--config",
                        help="configuration file (default: megacook "
                             "config discovery)")
    parser.add_argument("--json", action="store_true",
                        help="print the report as JSON")
    args = parser.parse_args(argv)
    try:
        if cfg is None:
            cfg = load(args.config)
        if store is None:
            # Never initialise state to audit it: a missing, empty or
            # non-regular ledger database is inconclusive, not zero.
            # (Store itself would create/adopt one; an audit must not.)
            if not _ledger_ready(cfg):
                report = _inconclusive()
                if args.json:
                    print(json.dumps(report, indent=2, sort_keys=True))
                else:
                    print(render(report), end="")
                return 1
            store = Store(cfg)
        report = audit_costs(cfg, store)
    except Exception:  # noqa: BLE001 - ids/counts only, even on error
        # Exception text can carry paths, ids or config contents; the
        # audit contract is ids/counts only, so errors stay generic.
        print("megacook: cost audit could not read config or ledger",
              file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render(report), end="")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
