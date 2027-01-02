"""Offline model licence / free-use audit: is "free" actually free to use?

megacook's £0 gates prove a model is *allowlisted* (``config.check_free``,
``config.FREE_IDS``) and freewatch proves some catalogues price it at zero,
but neither records the licence or terms the model may be used under: a
trial key that forbids commercial use, a flat subscription, a model that
trains on prompts and a permissively licensed model all look identical in
config.  This module composes those existing APIs into one read-only audit
of the models actually in use:

- ``licence-known-free`` -- an operator declaration names a permissive
  licence for this provider/model, the config free gate passes, no
  documented restriction applies, and a supplied freewatch catalogue does
  not contradict it.  Only these rows are £0-safe.
- ``restricted`` -- a known restriction applies: documented provider terms
  (Cohere trial, NVIDIA prototype trial, Z.ai decision-making ban,
  OpenCode Go subscription -- see PROVIDERS.md), training on request data,
  a class/data-limited lane, a paid provider, a paid-looking or
  unallowlisted id, or a declared restricted licence.  A permissive
  declaration never overrides a documented restriction.
- ``unknown`` -- no declaration, an unrecognised licence, unverified free
  evidence (Gemini's catalogue carries no pricing), a model gone from a
  supplied catalogue, or a malformed config shape.  Unknown is flagged
  not £0-safe, exactly like restricted: absence of evidence is not proof.

Declarations are operator-supplied (``--licences licences.json`` mapping
``"provider/model-id"`` to a licence string or ``{"licence": ...}``) and
assert the operator verified both the licence and the free-use terms for
that lane; this module never invents a licence for a model.  Proven-free
replacements (in-use known-free models plus declared, gate-passing
candidates) are ordered with ``quality.explain_order`` when a quality
store is supplied, deterministically otherwise.

The audit is offline and edits nothing: it reads config/declaration/
catalogue data, writes no files, runs no git, and never echoes secret
values -- only validated provider/model ids, licence ids and fixed reason
codes appear in the report.  It weakens no gate; it only reports.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import tomllib
import unicodedata
from pathlib import Path

from . import config as _config
from . import freewatch as _freewatch
from . import local_models as _local
from . import quality as _quality
from .opencode_workers import DEFAULT_MODEL_PRIORITY

SCHEMA = "megacook.model_licence/1"

KNOWN_FREE = "licence-known-free"
RESTRICTED = "restricted"
UNKNOWN = "unknown"

MAX_ROWS = 2000
MAX_DECLARATIONS = 1000
MAX_CATALOGUE_IDS = 10000
MAX_LICENCES_BYTES = 1024 * 1024
MAX_CATALOGUE_BYTES = 4 * 1024 * 1024
MAX_CONFIG_BYTES = 4 * 1024 * 1024
MAX_ID_LENGTH = 200
MAX_LICENCE_LENGTH = 200

_PROVIDER_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")

# Permissive licences (normalised lower-case SPDX ids).  Anything not listed
# here or in the restricted set is unknown, never assumed free.
PERMISSIVE_LICENCES = frozenset({
    "apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "isc",
    "cc0-1.0", "cc-by-4.0", "unlicense", "mpl-2.0",
})
_RESTRICTED_LICENCES = frozenset({
    "proprietary", "trial", "subscription", "non-commercial",
    "noncommercial", "research-only", "evaluation-only", "commercial",
    "paid", "custom-terms",
})
_RESTRICTED_PREFIXES = ("cc-by-nc", "cc-by-nd")
_LICENCE_ALIASES = {
    "apache license 2.0": "apache-2.0",
    "apache licence 2.0": "apache-2.0",
    "apache 2.0": "apache-2.0",
    "mit license": "mit",
    "mit licence": "mit",
    "bsd 2-clause": "bsd-2-clause",
    "bsd 3-clause": "bsd-3-clause",
    "cc by 4.0": "cc-by-4.0",
    "cc by-nc 4.0": "cc-by-nc-4.0",
    "cc by-nc-sa 4.0": "cc-by-nc-sa-4.0",
    "cc by-nd 4.0": "cc-by-nd-4.0",
    "non commercial": "non-commercial",
    "research only": "research-only",
    "evaluation only": "evaluation-only",
}
_LICENCE_DISPLAY = {
    "apache-2.0": "Apache-2.0", "mit": "MIT",
    "bsd-2-clause": "BSD-2-Clause", "bsd-3-clause": "BSD-3-Clause",
    "isc": "ISC", "cc0-1.0": "CC0-1.0", "cc-by-4.0": "CC-BY-4.0",
    "unlicense": "Unlicense", "mpl-2.0": "MPL-2.0",
}

# Documented provider terms that restrict use regardless of the model's own
# licence (PROVIDERS.md).  Free of charge is not free to use.
PROVIDER_TERMS = {
    "cohere": "Cohere trial terms: no production or commercial use "
              "(PROVIDERS.md)",
    "nvidia": "NVIDIA free-trial tier: prototype use only (PROVIDERS.md)",
    "zai": "Z.ai terms forbid decision-making activities; class-limited "
           "lane (PROVIDERS.md)",
    "opencode-go": "OpenCode Go is a flat subscription, not £0, and is "
                   "for coding-agent traffic only (PROVIDERS.md)",
}


class LicenceError(ValueError):
    """A declaration/catalogue input is malformed (message carries no values)."""


# ------------------------------------------------------------------ helpers

def _valid_id(mid):
    return (isinstance(mid, str) and 0 < len(mid) <= MAX_ID_LENGTH
            and not any(ch.isspace() or unicodedata.category(ch)
                        in ("Cc", "Cf", "Cs", "Zl", "Zp") for ch in mid))


def _valid_provider(name):
    return isinstance(name, str) and bool(_PROVIDER_RE.match(name))


def _normalise_licence_token(token):
    token = " ".join(token.strip().lower().split())
    return _LICENCE_ALIASES.get(token, token.replace(" ", "-"))


def _licence_verdict(declared):
    """(verdict, display) for a declared licence string.

    verdict is KNOWN_FREE / RESTRICTED / UNKNOWN.  Simple SPDX AND/OR
    expressions are evaluated: AND needs every part permissive (any
    restricted part restricts), OR needs one permissive branch the operator
    may choose.  Parentheses/complex expressions are unknown, not guessed.
    """
    if not isinstance(declared, str) or not declared.strip() \
            or len(declared) > MAX_LICENCE_LENGTH \
            or any(unicodedata.category(ch) in ("Cc", "Cf", "Cs")
                   for ch in declared):
        return UNKNOWN, None
    if "(" in declared or ")" in declared or "+" in declared:
        return UNKNOWN, None
    branches = re.split(r"\s+OR\s+", declared.strip(), flags=re.IGNORECASE)
    branch_verdicts = []
    displays = []
    for branch in branches:
        parts = re.split(r"\s+AND\s+", branch, flags=re.IGNORECASE)
        verdicts = []
        shown = []
        for part in parts:
            token = _normalise_licence_token(part)
            if token in PERMISSIVE_LICENCES:
                verdicts.append(KNOWN_FREE)
                shown.append(_LICENCE_DISPLAY[token])
            elif token in _RESTRICTED_LICENCES or token.startswith(
                    _RESTRICTED_PREFIXES):
                verdicts.append(RESTRICTED)
                shown.append(token.upper() if token.startswith("cc-")
                             else token)
            else:
                verdicts.append(UNKNOWN)
                shown.append(None)
        if RESTRICTED in verdicts:
            branch_verdicts.append(RESTRICTED)
        elif all(v == KNOWN_FREE for v in verdicts):
            branch_verdicts.append(KNOWN_FREE)
        else:
            branch_verdicts.append(UNKNOWN)
        displays.append(" AND ".join(s for s in shown if s)
                        if all(shown) else None)
    if KNOWN_FREE in branch_verdicts:
        verdict = KNOWN_FREE
    elif all(v == RESTRICTED for v in branch_verdicts):
        verdict = RESTRICTED
    elif RESTRICTED in branch_verdicts and UNKNOWN not in branch_verdicts:
        verdict = RESTRICTED
    else:
        verdict = UNKNOWN
    display = " OR ".join(displays) if all(displays) else None
    return verdict, display


def _declarations(licences, warnings):
    """Normalise operator declarations to {(provider, id): licence str}.

    Only the licence string is kept; any other field (notes, sources, or a
    secret pasted by mistake) is dropped and never reported.
    """
    out = {}
    if licences is None:
        return out
    if not isinstance(licences, dict):
        warnings.append("licences-malformed")
        return out
    items = list(licences.items())
    if len(items) > MAX_DECLARATIONS:
        warnings.append("licences-truncated")
        items = items[:MAX_DECLARATIONS]
    for key, value in items:
        licence = value.get("licence") if isinstance(value, dict) else value
        if not isinstance(key, str) or "/" not in key \
                or not isinstance(licence, str):
            warnings.append("declaration-invalid")
            continue
        provider, mid = key.split("/", 1)
        if not _valid_provider(provider) or not _valid_id(mid):
            warnings.append("declaration-invalid")
            continue
        out[(provider, mid)] = licence
    return out


def _catalogue(catalogue, warnings):
    """Normalise a freewatch catalogue mapping to {source: set(ids)}|None."""
    if catalogue is None:
        return None
    if not isinstance(catalogue, dict):
        warnings.append("catalogue-malformed")
        return {}
    out = {}
    for source, ids in catalogue.items():
        if source not in _freewatch.SOURCES:
            continue
        if not isinstance(ids, (list, tuple, set, frozenset)):
            warnings.append("catalogue-malformed")
            out[source] = None  # malformed: fail closed for this source
            continue
        clean = {mid for mid in itertools.islice(ids, MAX_CATALOGUE_IDS)
                 if _valid_id(mid)}
        out[source] = clean
    return out


# ------------------------------------------------------------- classification

def _classify(provider, mid, *, model, provider_spec, source, in_use,
              declarations, catalogue, allowlist, extra_providers,
              local_providers, malformed=False):
    """One audit row.  Fixed reason codes only; no input text is echoed."""
    reasons = []
    restrictions = []
    declared = declarations.get((provider, mid))
    licence_verdict, licence_display = (
        _licence_verdict(declared) if declared is not None
        else (UNKNOWN, None))
    if declared is None:
        reasons.append("no-licence-declaration")
    elif licence_verdict == UNKNOWN:
        reasons.append("licence-unrecognised")
    elif licence_verdict == RESTRICTED:
        reasons.append("licence-restricted")
        restrictions.append("declared licence restricts use")

    is_local = provider in local_providers or source == "local_models"
    is_zen = provider == "zen"
    gate_pass = True
    hard_restricted = licence_verdict == RESTRICTED

    if malformed:
        gate_pass = False
        reasons.append("malformed-config")
    if provider in _config.PAID_PROVIDERS:
        hard_restricted = True
        gate_pass = False
        reasons.append("paid-provider")
        restrictions.append("paid provider refused by the £0 allowlist")
    if provider in PROVIDER_TERMS:
        hard_restricted = True
        reasons.append("provider-terms-restricted")
        restrictions.append(PROVIDER_TERMS[provider])
    if isinstance(provider_spec, dict):
        if "allowed_classes" in provider_spec and not isinstance(
                provider_spec["allowed_classes"], (list, tuple)):
            malformed = True
            reasons.append("malformed-config")
        if "no_personal_context" in provider_spec and not isinstance(
                provider_spec["no_personal_context"], bool):
            malformed = True
            reasons.append("malformed-config")
        classes = provider_spec.get("allowed_classes")
        if isinstance(classes, (list, tuple)) and classes:
            hard_restricted = True
            reasons.append("class-limited")
            restrictions.append("provider lane is limited to named "
                                "task classes")
        if provider_spec.get("no_personal_context") is True:
            hard_restricted = True
            reasons.append("no-personal-context")
            restrictions.append("provider lane forbids personal context")
    if isinstance(model, dict) and "training" in model \
            and not isinstance(model["training"], bool):
        malformed = True
        reasons.append("malformed-config")
    training_ids = _config.TRAINING_MODELS.get(provider, frozenset())
    if (isinstance(model, dict) and model.get("training") is True) \
            or mid in training_ids:
        hard_restricted = True
        reasons.append("trains-on-request-data")
        restrictions.append("model trains on request data")

    # Config free gate (config.check_free is the authority; the checks below
    # only classify *why* it fails so paid-looking ids read as restricted).
    if is_zen:
        if source == "config":
            # [providers.zen] is not a megacook lane; only the opencode
            # worker pool / priority list / declared candidate is Zen.
            gate_pass = False
            reasons.append("zen-not-configured-lane")
        elif source == "opencode_workers-invalid":
            hard_restricted = True
            gate_pass = False
            reasons.append("invalid-zen-model")
            restrictions.append("not an opencode/<id> Zen free model")
        elif mid not in DEFAULT_MODEL_PRIORITY \
                and source not in ("opencode_workers", "candidate"):
            gate_pass = False
            reasons.append("zen-not-in-priority")
    elif is_local:
        if _local.is_cloud_model_id(mid):
            hard_restricted = True
            gate_pass = False
            reasons.append("local-cloud-model")
            restrictions.append("cloud-backed local id is served remotely")
        if isinstance(model, dict) and model.get("free") is False:
            hard_restricted = True
            gate_pass = False
            reasons.append("not-marked-free")
    else:
        probe = {"id": mid,
                 "free": model.get("free") if isinstance(model, dict)
                 else None}
        try:
            _config.check_free(provider, probe, extra=extra_providers)
        except _config.ConfigError:
            gate_pass = False
            if not _config.provider_allowed(provider, extra_providers):
                hard_restricted = True
                reasons.append("provider-not-allowlisted")
                restrictions.append("provider is not on the free allowlist")
            elif isinstance(model, dict) and model.get("free") is False:
                hard_restricted = True
                reasons.append("not-marked-free")
                restrictions.append("model is not marked free = true")
            elif provider == "openrouter" and mid != "openrouter/free" \
                    and not mid.endswith(":free"):
                hard_restricted = True
                reasons.append("paid-looking-id")
                restrictions.append("openrouter id has no :free suffix")
            elif provider in _config.FREE_IDS \
                    and mid not in _config.FREE_IDS[provider]:
                hard_restricted = True
                reasons.append("not-allowlisted-free-id")
                restrictions.append("id is not on the exact free allowlist")
            else:
                reasons.append("config-gate-failed")

    # Freewatch catalogue evidence: a supplied catalogue that no longer
    # lists the id contradicts any declaration (the model went paid/gone).
    catalogue_ok = True
    evidence = "none"
    verification = (_freewatch.SOURCES.get(provider) or {}).get("free")
    if catalogue is not None and provider in catalogue:
        ids = catalogue[provider]
        if ids is None:
            catalogue_ok = False
            reasons.append("catalogue-malformed")
        elif mid not in ids:
            catalogue_ok = False
            reasons.append("catalogue-absent")
        elif verification == "price_zero":
            evidence = "catalogue-price-zero"
        elif verification == "provider_policy":
            evidence = "catalogue-provider-policy"
        else:
            evidence = "catalogue-unverified"
    if evidence == "none":
        if is_local and gate_pass:
            evidence = "local"
        elif verification == "unverified":
            evidence = "unverified"
            reasons.append("free-evidence-unverified")
        elif mid in (allowlist.get(provider) or set()):
            evidence = "allowlist"
        elif gate_pass:
            evidence = "config-gate"

    exact_allowlisted = mid in _config.FREE_IDS.get(provider, frozenset())
    proven_free = bool(
        gate_pass and catalogue_ok and not malformed
        and provider not in _config.PAID_PROVIDERS
        and (licence_verdict == KNOWN_FREE or exact_allowlisted
             or is_local or evidence in ("catalogue-price-zero",
                                         "catalogue-provider-policy",
                                         "allowlist")))
    if verification == "unverified" and licence_verdict != KNOWN_FREE:
        proven_free = False

    if hard_restricted:
        classification = RESTRICTED
    elif licence_verdict == KNOWN_FREE and gate_pass and catalogue_ok \
            and not malformed:
        classification = KNOWN_FREE
    else:
        classification = UNKNOWN
        if licence_verdict == KNOWN_FREE and not catalogue_ok:
            reasons.append("declared-but-unproven")

    return {
        "provider": provider,
        "id": mid,
        "model": f"{provider}/{mid}",
        "in_use": bool(in_use),
        "source": source,
        "classification": classification,
        "zero_cost_safe": bool(in_use and classification == KNOWN_FREE),
        "licence": licence_display,
        "licence_declared": declared is not None,
        "free_evidence": evidence,
        "proven_free": proven_free,
        "reasons": reasons,
        "restrictions": restrictions,
        "replacements": [],
    }


def _invalid_row(provider, *, source, in_use, reason):
    shown = provider if _valid_provider(provider) else "<invalid>"
    return {
        "provider": shown, "id": "<invalid>",
        "model": f"{shown}/<invalid>", "in_use": bool(in_use),
        "source": source, "classification": UNKNOWN,
        "zero_cost_safe": False, "licence": None, "licence_declared": False,
        "free_evidence": "none", "proven_free": False,
        "reasons": [reason], "restrictions": [], "replacements": [],
    }


# -------------------------------------------------------------------- audit

def audit(cfg, *, licences=None, catalogue=None, quality_store=None,
          category="code", include_disabled=False,
          include_zen_priority=False, freewatch_allowlist=None, now=None):
    """Audit in-use models in ``cfg``; return the report dict (read-only).

    ``licences`` maps ``"provider/model-id"`` to a licence string or
    ``{"licence": ...}``; ``catalogue`` maps a freewatch source name to the
    ids its last catalogue proved free (see ``load_catalogue``).  Neither
    ``cfg`` nor the mappings are mutated.
    """
    category_name = _quality.normalize_category(category)
    if not category_name:
        raise LicenceError("category must be a task class name")
    warnings = []
    declarations = _declarations(licences, warnings)
    catalogue_map = _catalogue(catalogue, warnings)
    if freewatch_allowlist is None:
        try:
            allowlist = _freewatch.allowlist()
        except Exception:
            allowlist = {}
            warnings.append("freewatch-allowlist-unavailable")
    elif isinstance(freewatch_allowlist, dict):
        allowlist = {k: set(v) for k, v in freewatch_allowlist.items()
                     if isinstance(v, (list, tuple, set, frozenset))}
    else:
        allowlist = {}
        warnings.append("freewatch-allowlist-malformed")

    if not isinstance(cfg, dict):
        warnings.append("config-malformed")
        cfg = {}
    providers = cfg.get("providers")
    if providers is None:
        providers = {}
    elif not isinstance(providers, dict):
        warnings.append("config-malformed")
        providers = {}
    extra_raw = cfg.get("extra_providers")
    extra_providers = {name for name in extra_raw
                       if _valid_provider(name)} \
        if isinstance(extra_raw, dict) else set()
    try:
        local_names = _local.local_providers(cfg)
    except Exception:
        local_names = set()
    for name, spec in providers.items():
        if isinstance(spec, dict) and spec.get("local_models") is True \
                and _valid_provider(name):
            local_names.add(name)
    extra_providers |= local_names

    rows = []
    seen = {}
    excluded_disabled = 0
    truncated = [0]

    def add(row):
        key = (row["provider"], row["id"])
        if row["id"] != "<invalid>" and key in seen:
            existing = seen[key]
            if "duplicate-model" not in existing["reasons"]:
                existing["reasons"].append("duplicate-model")
            # Config validation refuses duplicates; a second entry with
            # different flags must not hide behind a known-free first one.
            if existing["classification"] == KNOWN_FREE:
                existing["classification"] = UNKNOWN
            existing["in_use"] = existing["in_use"] or row["in_use"]
            existing["zero_cost_safe"] = bool(
                existing["in_use"]
                and existing["classification"] == KNOWN_FREE)
            return existing
        if len(rows) >= MAX_ROWS:
            truncated[0] += 1
            if "rows-truncated" not in warnings:
                warnings.append("rows-truncated")
            return row
        rows.append(row)
        if row["id"] != "<invalid>":
            seen[key] = row
        return row

    def classify(provider, mid, **kw):
        return add(_classify(
            provider, mid, declarations=declarations,
            catalogue=catalogue_map, allowlist=allowlist,
            extra_providers=extra_providers, local_providers=local_names,
            **kw))

    for provider, spec in providers.items():
        if not _valid_provider(provider):
            add(_invalid_row(provider, source="config", in_use=True,
                             reason="malformed-provider"))
            continue
        if not isinstance(spec, dict):
            add(_invalid_row(provider, source="config", in_use=True,
                             reason="malformed-provider"))
            continue
        enabled = spec.get("enabled", True)
        provider_in_use = enabled is True
        malformed = not isinstance(enabled, bool)
        if malformed:
            provider_in_use = True  # attempted use: flag, never hide
        models = spec.get("models", [])
        if not isinstance(models, list):
            if provider_in_use or include_disabled:
                add(_invalid_row(provider, source="config",
                                 in_use=provider_in_use,
                                 reason="malformed-models"))
            continue
        for entry in models:
            if not isinstance(entry, dict) or not _valid_id(entry.get("id")):
                if provider_in_use or include_disabled:
                    add(_invalid_row(provider, source="config",
                                     in_use=provider_in_use,
                                     reason="malformed-model"))
                else:
                    excluded_disabled += 1
                continue
            model_enabled = entry.get("enabled", True)
            model_malformed = malformed or not isinstance(model_enabled, bool)
            in_use = provider_in_use and model_enabled is not False
            if model_malformed:
                in_use = provider_in_use
            if not in_use and not include_disabled:
                excluded_disabled += 1
                continue
            classify(provider, entry["id"], model=entry,
                     provider_spec=spec, source="config", in_use=in_use,
                     malformed=model_malformed)

    # Raw [local_models] (a validated config already synthesised providers).
    section = cfg.get("local_models")
    if isinstance(section, dict) and section.get("enabled") is True \
            and not any(isinstance(s, dict) and s.get("local_models") is True
                        for s in providers.values()):
        endpoints = section.get("endpoints")
        section_models = section.get("models")
        if not isinstance(endpoints, list) or not endpoints:
            add(_invalid_row("local", source="local_models", in_use=True,
                             reason="malformed-local-models"))
        else:
            for index, endpoint in enumerate(endpoints):
                name = _local.provider_name(index)
                local_names.add(name)
                extra_providers.add(name)
                if isinstance(endpoint, dict):
                    url, mids = endpoint.get("url"), endpoint.get("models")
                    if mids is None:
                        mids = section_models
                else:
                    url, mids = endpoint, section_models
                try:
                    _local.validate_endpoint(url)
                    endpoint_ok = True
                except Exception:
                    endpoint_ok = False
                if not isinstance(mids, list) or not mids:
                    add(_invalid_row(name, source="local_models",
                                     in_use=True,
                                     reason="malformed-local-models"))
                    continue
                for mid in mids:
                    if not _valid_id(mid):
                        add(_invalid_row(name, source="local_models",
                                         in_use=True,
                                         reason="malformed-model"))
                        continue
                    classify(name, mid, model={"id": mid, "free": True},
                             provider_spec=None, source="local_models",
                             in_use=True, malformed=not endpoint_ok)

    # Configured OpenCode (Zen) workers are in use; the default priority
    # pool only when asked (offline, discovery cannot be proved).
    oc = cfg.get("opencode_workers")
    configured = oc.get("models") if isinstance(oc, dict) else None
    if isinstance(configured, list) and configured:
        for entry in configured:
            if isinstance(entry, str) and entry.startswith("opencode/") \
                    and _valid_id(entry[len("opencode/"):]) \
                    and "/" not in entry[len("opencode/"):]:
                classify("zen", entry[len("opencode/"):],
                         model={"free": True}, provider_spec=None,
                         source="opencode_workers", in_use=True)
            elif isinstance(entry, str) and entry.startswith("opencode-go/") \
                    and _valid_id(entry[len("opencode-go/"):]):
                classify("zen", entry[len("opencode-go/"):],
                         model={"free": True}, provider_spec=None,
                         source="opencode_workers-invalid", in_use=True)
            else:
                add(_invalid_row("zen", source="opencode_workers",
                                 in_use=True, reason="invalid-zen-model"))
    elif include_zen_priority:
        for mid in DEFAULT_MODEL_PRIORITY:
            classify("zen", mid, model={"free": True}, provider_spec=None,
                     source="zen-priority", in_use=True)

    # Proven-free replacement pool: in-use known-free rows plus declared
    # candidates that pass the same gates (restricted lanes never qualify).
    pool = {}
    for row in rows:
        if row["in_use"] and row["classification"] == KNOWN_FREE:
            pool[(row["provider"], row["id"])] = row
    for (provider, mid) in declarations:
        if (provider, mid) in pool:
            continue
        existing = seen.get((provider, mid))
        if existing is not None and existing["in_use"]:
            continue
        spec = providers.get(provider)
        model = {"id": mid, "free": True}
        if isinstance(spec, dict) and isinstance(spec.get("models"), list):
            for entry in spec["models"]:
                if isinstance(entry, dict) and entry.get("id") == mid:
                    model = entry
                    break
        if provider == "zen":
            if mid not in DEFAULT_MODEL_PRIORITY and not (
                    catalogue_map and mid in (catalogue_map.get("zen")
                                              or set())):
                continue
        elif provider in local_names or provider.startswith("local"):
            continue  # no endpoint proof for a candidate local model
        elif not _config.provider_allowed(provider, extra_providers):
            continue
        candidate = _classify(
            provider, mid, model=model,
            provider_spec=spec if isinstance(spec, dict) else None,
            source="candidate", in_use=False, declarations=declarations,
            catalogue=catalogue_map, allowlist=allowlist,
            extra_providers=extra_providers, local_providers=local_names)
        if candidate["classification"] == KNOWN_FREE:
            pool[(provider, mid)] = candidate

    candidates = sorted(pool)
    quality_rows = {}
    ordered = candidates
    if quality_store is not None and candidates:
        try:
            explained = _quality.explain_order(
                candidates, category=category_name,
                quality_store=quality_store, cfg=cfg, now=now)
            ordered = [(r["provider"], r["id"]) for r in explained]
            quality_rows = {(r["provider"], r["id"]): r for r in explained}
        except Exception:
            warnings.append("quality-order-unavailable")
            ordered = candidates
    # In-use replacements need no config change, so they tier ahead of
    # declared candidates; quality order applies within each tier.  (An
    # unmeasured candidate's neutral prior must not outrank an in-use
    # model merely for being unmeasured.)
    ordered = sorted(ordered, key=lambda k: not pool[k]["in_use"])
    replacement_order = []
    for key in ordered:
        row = pool[key]
        q = quality_rows.get(key) or {}
        replacement_order.append({
            "provider": key[0], "id": key[1], "model": row["model"],
            "in_use": row["in_use"], "classification": KNOWN_FREE,
            "licence": row["licence"], "free_evidence": row["free_evidence"],
            "quality": q.get("quality"), "samples": q.get("samples"),
            "sufficient": q.get("sufficient"),
            "combined": q.get("combined"),
        })
    ordered_models = [r["model"] for r in replacement_order]
    for row in rows:
        row["replacements"] = [m for m in ordered_models
                               if m != row["model"]]

    in_use_rows = [r for r in rows if r["in_use"]]
    summary = {
        "in_use": len(in_use_rows),
        KNOWN_FREE: sum(1 for r in in_use_rows
                        if r["classification"] == KNOWN_FREE),
        RESTRICTED: sum(1 for r in in_use_rows
                        if r["classification"] == RESTRICTED),
        UNKNOWN: sum(1 for r in in_use_rows
                     if r["classification"] == UNKNOWN),
        "flagged": sum(1 for r in in_use_rows if not r["zero_cost_safe"]),
        "excluded_disabled": excluded_disabled,
        "replacements": len(replacement_order),
        "total_rows": len(rows),
        "truncated_rows": truncated[0],
    }
    return {
        "schema": SCHEMA,
        "category": category_name,
        "read_only": True,
        "summary": summary,
        "models": rows,
        "replacement_order": replacement_order,
        "warnings": sorted(set(warnings)),
    }


def render_report(report):
    s = report["summary"]
    lines = [
        f"model licence audit  category={report['category']}  "
        f"in_use={s['in_use']}  licence-known-free={s[KNOWN_FREE]}  "
        f"restricted={s[RESTRICTED]}  unknown={s[UNKNOWN]}  "
        f"flagged={s['flagged']}  excluded_disabled={s['excluded_disabled']}",
    ]
    for row in report["models"]:
        safe = "£0-SAFE" if row["zero_cost_safe"] else "NOT £0-SAFE"
        licence = row["licence"] or "undeclared"
        lines.append(
            f"{safe:<11} {row['classification']:<19} {row['model']}  "
            f"licence={licence}  evidence={row['free_evidence']}"
            + ("" if row["in_use"] else "  (not in use)"))
        for restriction in row["restrictions"]:
            lines.append(f"    restricted: {restriction}")
        if row["reasons"]:
            lines.append(f"    reasons: {', '.join(row['reasons'])}")
    if report["replacement_order"]:
        lines.append("proven-free replacement order:")
        for index, row in enumerate(report["replacement_order"], 1):
            quality = (f"  quality={row['quality']:.3f} "
                       f"samples={row['samples']}"
                       if row["quality"] is not None else "")
            lines.append(f"  {index}. {row['model']}  "
                         f"licence={row['licence']}{quality}"
                         + ("" if row["in_use"] else "  (candidate)"))
    else:
        lines.append("proven-free replacement order: none -- declare a "
                     "permissive licence for a gate-passing model first")
    for warning in report["warnings"]:
        lines.append(f"warning: {warning}")
    return "\n".join(lines)


# ------------------------------------------------------------------ loaders

def _load_json(path, cap, what):
    p = Path(path).expanduser()
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise LicenceError(f"{what} file could not be read "
                           f"({type(exc).__name__})") from exc
    if len(raw) > cap:
        raise LicenceError(f"{what} file exceeds {cap} bytes (refused)")

    def no_duplicates(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise LicenceError(f"{what} file has a duplicate key")
            out[key] = value
        return out

    try:
        return json.loads(raw.decode("utf-8"),
                          object_pairs_hook=no_duplicates)
    except LicenceError:
        raise
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise LicenceError(f"{what} file is not valid JSON") from exc


def load_licences(path):
    """Load operator licence declarations; only licence strings are kept."""
    data = _load_json(path, MAX_LICENCES_BYTES, "licences")
    if not isinstance(data, dict):
        raise LicenceError("licences file must be a JSON object mapping "
                           "'provider/model-id' to a licence")
    if len(data) > MAX_DECLARATIONS:
        raise LicenceError("licences file has too many declarations")
    out = {}
    for key, value in data.items():
        licence = value.get("licence") if isinstance(value, dict) else value
        if not isinstance(licence, str) or not licence.strip() \
                or len(licence) > MAX_LICENCE_LENGTH:
            raise LicenceError("each declaration must name a licence string")
        out[key] = licence
    return out


def load_catalogue(path):
    """Load a freewatch state file (or plain source->[ids] mapping)."""
    data = _load_json(path, MAX_CATALOGUE_BYTES, "catalogue")
    if not isinstance(data, dict):
        raise LicenceError("catalogue file must be a JSON object")
    seen = data.get("seen", data)
    if not isinstance(seen, dict):
        raise LicenceError("catalogue 'seen' must be an object")
    out = {}
    for source, ids in seen.items():
        if source not in _freewatch.SOURCES:
            continue
        if not isinstance(ids, list):
            raise LicenceError("catalogue ids must be a list per source")
        out[source] = [mid for mid in ids[:MAX_CATALOGUE_IDS]
                       if _valid_id(mid)]
    return out


# ----------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python3 -m megacook.model_licence",
        description="Offline licence/free-use audit of in-use models. "
                    "Read-only: edits nothing, spends nothing.")
    ap.add_argument("--config", default=str(_config.DEFAULT_TEMPLATE),
                    help="config.toml to audit (default: shipped template)")
    ap.add_argument("--licences", default=None,
                    help="JSON declarations: 'provider/model-id' -> licence")
    ap.add_argument("--catalogue", default=None,
                    help="freewatch state.json (or source->[ids] JSON)")
    ap.add_argument("--quality-store", default=None,
                    help="quality.json to order replacements by measurement")
    ap.add_argument("--category", default="code",
                    help="task class for quality ordering (default: code)")
    ap.add_argument("--include-disabled", action="store_true",
                    help="also list disabled providers/models")
    ap.add_argument("--include-zen-priority", action="store_true",
                    help="also audit the default Zen priority pool")
    ap.add_argument("--json", action="store_true",
                    help="print the JSON report")
    args = ap.parse_args(argv)

    try:
        raw = Path(args.config).expanduser().read_bytes()
        if len(raw) > MAX_CONFIG_BYTES:
            raise LicenceError("config file is too large (refused)")
        cfg = tomllib.loads(raw.decode("utf-8"))
        licences = load_licences(args.licences) if args.licences else None
        catalogue = load_catalogue(args.catalogue) if args.catalogue else None
        if args.quality_store and not Path(
                args.quality_store).expanduser().is_file():
            raise LicenceError("quality store file not found")
        store = (_quality.QualityStore(args.quality_store)
                 if args.quality_store else None)
        report = audit(cfg, licences=licences, catalogue=catalogue,
                       quality_store=store, category=args.category,
                       include_disabled=args.include_disabled,
                       include_zen_priority=args.include_zen_priority)
    except (LicenceError, OSError, ValueError) as exc:
        # Messages are fixed strings / type names: no config values echoed.
        detail = str(exc) if isinstance(exc, LicenceError) \
            else type(exc).__name__
        print(f"model_licence: {detail}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=1, sort_keys=True))
    else:
        print(render_report(report))
    return 1 if report["summary"]["flagged"] \
        or report["summary"]["truncated_rows"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
