"""Offline model-fleet inventory: what free models are configured, what fits.

Composes the existing main APIs without loading or calling anything:

- ``megacook.config.check_free`` / ``PAID_PROVIDERS`` decide free vs paid
  (paid and non-allowlisted models are excluded, never inventoried as usable);
- ``megacook.local_models.local_providers`` / ``is_cloud_model_id`` mark the
  literal-loopback lane (cloud-backed local ids are excluded);
- ``megacook.resources.plan`` derives a RAM budget from injected machine
  facts (effective RAM minus the autoscaler reserve) when no explicit
  budget is given -- this module probes nothing itself;
- ``QualityStore.summary`` (any object with that method) supplies measured
  quality per category; no store means every model is honestly unmeasured.

Local model sizes are operator-supplied (config carries none, and guessing
RAM from a model name would be inventing data): ``local_sizes_mb`` maps a
model id, or ``provider/model-id``, to MiB as a number or a unit string
(``"8 GiB"``, ``"5000 MiB"``, ``"8 GB"``).  Malformed, non-finite,
non-positive or unknown-target sizes fail closed with ``ValueError``, as do
malformed budgets, configs, categories, env-var names and quality rows.
Only env-var *names* are ever reported, never values; the environment is
not read.  Nothing here routes, loads, downloads or spends: the suggested
working set is advice, bounded by the RAM budget.
"""
from __future__ import annotations

import math
import re

from . import config as config_mod
from . import resources as resources_mod
from .local_models import is_cloud_model_id, local_providers
from .quality import normalize_category

__all__ = ["fleet_inventory", "format_inventory", "parse_size_mb"]

# Sanity cap: 16 TiB in MiB. Beyond this a size/budget is a typo or a lie,
# not a model this fleet could hold; fail closed instead of sizing on it.
_MAX_MB = 16 * 1024 * 1024
_SIZE_RE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(kib|mib|gib|tib|kb|mb|gb|tb)\s*$", re.IGNORECASE)
_UNIT_MB = {"kib": 1 / 1024, "mib": 1.0, "gib": 1024.0, "tib": 1024.0 ** 2,
            "kb": 1 / 1000, "mb": 1.0, "gb": 1000.0, "tb": 1000.0 ** 2}


def _finite_mb(name, value, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number of MiB, got {value!r}")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be a finite number of MiB, got {value!r}") from None
    if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero) \
            or number > _MAX_MB:
        raise ValueError(f"{name} must be finite, "
                         f"{'non-negative' if allow_zero else 'positive'} and "
                         f"<= {_MAX_MB} MiB, got {value!r}")
    return round(number, 3)


def parse_size_mb(value) -> float:
    """A local model size as MiB: a positive number, or ``"<n> <unit>"``.

    Bare numeric strings are refused (unitless text is ambiguous), as are
    NaN/inf in any spelling, bools, zero/negative and absurd sizes.
    """
    if isinstance(value, str):
        match = _SIZE_RE.match(value)
        if not match:
            raise ValueError(
                f"model size {value!r} must be a number of MiB or '<n> KiB|MiB|GiB|TiB|KB|MB|GB|TB'")
        number = float(match.group(1)) * _UNIT_MB[match.group(2).lower()]
        return _finite_mb(f"model size {value!r}", number)
    return _finite_mb("model size", value)


def _is_finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _env_names(provider, spec):
    names = []
    for key in ("api_key_env", "account_id_env"):
        name = spec.get(key)
        if name is None:
            continue
        if not isinstance(name, str) or not config_mod.ENV_NAME.fullmatch(name):
            raise ValueError(f"{provider}.{key} must name one environment variable")
        names.append(name)
    return names


def _quality_row(store, model, category, ranking):
    """Validated quality summary, or an unmeasured row when no store."""
    if store is None:
        return {"quality": None, "samples": 0, "effective_samples": 0.0,
                "sufficient": False, "catastrophic": 0, "last_at": None}
    summary = getattr(store, "summary", None)
    if not callable(summary):
        raise ValueError("quality_store must provide summary(model, category, ...)")
    try:
        info = summary(model, category,
                       half_life_seconds=ranking["half_life"],
                       min_samples=ranking["min_samples"])
    except Exception as exc:  # a broken store must not invent scores
        raise ValueError(f"quality summary for {model} failed: {exc}") from exc
    if not isinstance(info, dict):
        raise ValueError(f"quality summary for {model} is not a table")
    samples = info.get("samples")
    effective = info.get("effective_samples")
    quality = info.get("quality")
    catastrophic = info.get("catastrophic", 0)
    for name, val in (("samples", samples), ("catastrophic", catastrophic)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"quality {name} for {model} is malformed: {val!r}")
    if isinstance(effective, bool) or not isinstance(effective, (int, float)) \
            or not _is_finite(effective) or effective < 0:
        raise ValueError(f"quality effective_samples for {model} is malformed: {effective!r}")
    if samples == 0:
        quality = None  # prior-only score is not a measurement
    elif isinstance(quality, bool) or not isinstance(quality, (int, float)) \
            or not _is_finite(quality) or not 0.0 <= float(quality) <= 1.0:
        raise ValueError(f"quality score for {model} is malformed: {quality!r}")
    else:
        quality = round(float(quality), 6)
    last_at = info.get("last_at")
    if last_at is not None and (isinstance(last_at, bool)
                                or not isinstance(last_at, (int, float))
                                or not _is_finite(last_at)):
        raise ValueError(f"quality last_at for {model} is malformed: {last_at!r}")
    return {"quality": quality, "samples": samples,
            "effective_samples": round(float(effective), 4),
            "sufficient": info.get("sufficient") is True,
            "catastrophic": catastrophic, "last_at": last_at}


def _ranking(cfg):
    ranking = cfg.get("ranking") or {}
    if not isinstance(ranking, dict):
        raise ValueError("ranking must be a table")
    out = {}
    for key, dest, default in (("quality_min_samples", "min_samples", 3),
                               ("quality_half_life_seconds", "half_life", 604800.0)):
        value = ranking.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not _is_finite(value) or float(value) <= 0:
            raise ValueError(f"ranking.{key} must be a finite positive number")
        out[dest] = float(value)
    return out


def fleet_inventory(cfg, *, ram_budget_mb=None, facts=None, local_sizes_mb=None,
                    quality_store=None, category="code", env_names_present=None):
    """Inventory of configured free models, RAM fit and a suggested local set.

    ``cfg`` is a (normally ``config.validate``d) config dict; it is not
    mutated.  Give ``ram_budget_mb`` or injected ``resources.detect``-shaped
    ``facts`` (budget = effective RAM - autoscaler reserve); neither fails
    closed rather than probing the host.  ``env_names_present`` is an
    iterable of env-var *names* known present (e.g. ``facts["keys"]
    ["present"]``); a mapping is refused so values can never ride along.
    """
    if not isinstance(cfg, dict):
        raise ValueError("config must be a table")
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        raise ValueError("providers must be a table")
    normalised_category = normalize_category(category)
    if not normalised_category:
        raise ValueError(f"invalid quality category {category!r}")
    ranking = _ranking(cfg)

    machine = None
    if facts is not None:
        if not isinstance(facts, dict):
            raise ValueError("facts must be a resources.detect() table")
        try:
            plan = resources_mod.plan(facts)
            effective = facts["memory"].get("effective_total_mb") \
                or facts["memory"].get("total_mb") or 0
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError(f"malformed machine facts: {exc}") from exc
        machine = {"effective_total_mb": effective, "reserve_mb": plan["reserve_mb"],
                   "local_model": plan["local_model"]}
        if ram_budget_mb is None:
            ram_budget_mb = max(0, effective - plan["reserve_mb"])
        if env_names_present is None:
            keys = facts.get("keys") or {}
            if isinstance(keys, dict) and isinstance(keys.get("present"), list):
                env_names_present = keys["present"]
    if ram_budget_mb is None:
        raise ValueError("give ram_budget_mb or machine facts; fleet inventory "
                         "does not probe the host")
    budget = _finite_mb("ram_budget_mb", ram_budget_mb, allow_zero=True)

    if env_names_present is None:
        present = None
    else:
        if isinstance(env_names_present, (dict, str)) \
                or not hasattr(env_names_present, "__iter__"):
            raise ValueError("env_names_present must be an iterable of env-var names, "
                             "never a mapping of values")
        present = set()
        for name in env_names_present:
            if not isinstance(name, str) or not config_mod.ENV_NAME.fullmatch(name):
                raise ValueError(f"invalid env-var name {name!r}")
            present.add(name)

    extra = cfg.get("extra_providers") or {}
    if not isinstance(extra, dict):
        raise ValueError("extra_providers must be a table")
    local_names = local_providers(cfg)
    allowed_extra = set(extra) | local_names

    sizes = {}
    if local_sizes_mb is not None:
        if not isinstance(local_sizes_mb, dict):
            raise ValueError("local_sizes_mb must be a table of model -> size")
        for key, value in local_sizes_mb.items():
            if not isinstance(key, str) or not key or key != key.strip() \
                    or any(c.isspace() for c in key):
                raise ValueError(f"invalid local_sizes_mb key {key!r}")
            sizes[key] = parse_size_mb(value)

    entries, excluded, seen = [], [], set()
    for provider in sorted(providers):
        spec = providers[provider]
        if not isinstance(provider, str) or not provider or not isinstance(spec, dict):
            raise ValueError(f"providers.{provider!r} must be a table")
        models = spec.get("models", [])
        if not isinstance(models, list):
            raise ValueError(f"{provider}.models must be an array")
        provider_enabled = spec.get("enabled", True)
        if not isinstance(provider_enabled, bool):
            raise ValueError(f"{provider}.enabled must be boolean")
        env_vars = _env_names(provider, spec)
        # Only the synthesised lane counts as local: a stray
        # local_models=true flag on a remote provider must not reclassify it.
        is_local = provider in local_names
        for model in models:
            if not isinstance(model, dict) or not isinstance(model.get("id"), str) \
                    or not model["id"] or model["id"] != model["id"].strip() \
                    or any(c.isspace() for c in model["id"]):
                raise ValueError(f"{provider}: model entries need a valid id")
            mid = model["id"]
            full = f"{provider}/{mid}"
            if full in seen:
                raise ValueError(f"duplicate configured model {full}")
            seen.add(full)
            model_enabled = model.get("enabled", True)
            if not isinstance(model_enabled, bool):
                raise ValueError(f"{full}.enabled must be boolean")
            # Paid / non-free / cloud-backed-local: excluded, fail closed.
            reason = None
            if provider in config_mod.PAID_PROVIDERS:
                reason = "paid provider, not on the free allowlist"
            elif is_local and is_cloud_model_id(mid):
                reason = "cloud-backed local model id, served off this machine"
            else:
                try:
                    config_mod.check_free(provider, model, extra=allowed_extra)
                except config_mod.ConfigError as exc:
                    reason = str(exc)
            if reason is not None:
                excluded.append({"model": full, "provider": provider, "id": mid,
                                 "reason": reason})
                continue
            entries.append({
                "model": full, "provider": provider, "id": mid,
                "locality": "local" if is_local else "remote",
                "enabled": provider_enabled and model_enabled,
                "anonymous": spec.get("anonymous") is True,
                "env_vars": env_vars,
                "key_present": (None if not env_vars or present is None
                                else all(n in present for n in env_vars)),
            })

    # Sizes may only target inventoried local models; a typo or a remote
    # target fails closed instead of silently leaving a model unsized.
    local_full = {e["model"] for e in entries if e["locality"] == "local"}
    local_ids = {e["id"] for e in entries if e["locality"] == "local"}
    for key in sizes:
        if key not in local_full and key not in local_ids:
            raise ValueError(f"local_sizes_mb target {key!r} is not a configured "
                             "free local model")

    for entry in entries:
        flags = []
        if not entry["enabled"]:
            flags.append("disabled")
        if entry["locality"] == "local":
            size = sizes.get(entry["model"], sizes.get(entry["id"]))
            entry["size_mb"] = size
            if size is None:
                entry["fits_ram"] = None
                entry["oversized"] = False
                flags.append("unknown_size")
            else:
                entry["fits_ram"] = size <= budget
                entry["oversized"] = size > budget
                if entry["oversized"]:
                    flags.append("oversized")
        else:
            entry["size_mb"] = None
            entry["fits_ram"] = None
            entry["oversized"] = False
            if entry["key_present"] is False:
                flags.append("key_missing")
        row = _quality_row(quality_store, entry["model"],
                           normalised_category, ranking)
        entry.update(row)
        entry["measured"] = row["samples"] > 0
        entry["quality_rank"] = None
        if not entry["measured"]:
            flags.append("unmeasured")
        elif not row["sufficient"]:
            flags.append("thin_quality")
        entry["flags"] = flags

    # Rank only enabled, measured models: a disabled lane cannot serve, and
    # an unmeasured one has no rank to claim.
    ranked = sorted((e for e in entries if e["enabled"] and e["measured"]),
                    key=lambda e: (-e["quality"], e["model"]))
    for rank, entry in enumerate(ranked, 1):
        entry["quality_rank"] = rank

    entries.sort(key=lambda e: (not e["enabled"],
                                e["quality_rank"] is None,
                                e["quality_rank"] or 0,
                                e["locality"] != "local",
                                e["model"]))

    # Suggested local working set: greedy in quality order (sufficient
    # evidence first, then thin, then unmeasured; ties by model name),
    # skipping anything unknown-sized, oversized or over the remaining
    # budget so a smaller later model can still fit.  Remote models cost
    # no local RAM and are not part of this set.
    def _set_key(entry):
        tier = 0 if entry["sufficient"] else 1 if entry["measured"] else 2
        return (tier, -(entry["quality"] or 0.0), entry["model"])

    chosen, total = [], 0.0
    for entry in sorted((e for e in entries if e["enabled"]
                         and e["locality"] == "local" and e["size_mb"] is not None),
                        key=_set_key):
        if total + entry["size_mb"] <= budget:
            chosen.append(entry["model"])
            total = round(total + entry["size_mb"], 3)

    counts = {
        "total": len(entries),
        "local": sum(e["locality"] == "local" for e in entries),
        "remote": sum(e["locality"] == "remote" for e in entries),
        "enabled": sum(e["enabled"] for e in entries),
        "measured": sum(e["measured"] for e in entries),
        "unmeasured": sum(not e["measured"] for e in entries),
        "oversized": sum(e["oversized"] for e in entries),
        "unknown_size": sum("unknown_size" in e["flags"] for e in entries),
        "excluded": len(excluded),
    }
    return {
        "category": normalised_category,
        "ram_budget_mb": budget,
        "machine": machine,
        "models": entries,
        "excluded": sorted(excluded, key=lambda e: e["model"]),
        "suggested_working_set": {
            "models": chosen, "total_mb": total, "budget_mb": budget,
            "headroom_mb": round(budget - total, 3),
        },
        "counts": counts,
    }


def format_inventory(report) -> str:
    """Short human summary. Env-var names only; nothing is loaded or called."""
    if not isinstance(report, dict) or not isinstance(report.get("models"), list):
        raise ValueError("report must be a fleet_inventory() result")
    counts = report.get("counts") or {}
    lines = [f"model fleet ({report.get('category')}): "
             f"{counts.get('local', 0)} local, {counts.get('remote', 0)} remote, "
             f"{counts.get('excluded', 0)} excluded (paid/non-free), "
             f"RAM budget {report.get('ram_budget_mb')} MiB"]
    for entry in report["models"]:
        size = (f"{entry['size_mb']} MiB" if entry.get("size_mb") is not None
                else "size unknown" if entry.get("locality") == "local" else "remote")
        quality = (f"quality {entry['quality']} (rank {entry['quality_rank']}, "
                   f"{entry['samples']} samples)" if entry.get("measured")
                   else "unmeasured")
        env = ("env " + ",".join(entry["env_vars"])) if entry.get("env_vars") else "keyless"
        flags = f" [{', '.join(entry['flags'])}]" if entry.get("flags") else ""
        lines.append(f"  {entry['model']}  {entry['locality']}  {size}  "
                     f"{quality}  {env}{flags}")
    for entry in report.get("excluded") or []:
        lines.append(f"  excluded {entry['model']}: {entry['reason']}")
    ws = report.get("suggested_working_set") or {}
    lines.append(f"suggested local working set: "
                 f"{', '.join(ws.get('models') or []) or 'none'} "
                 f"({ws.get('total_mb')} of {ws.get('budget_mb')} MiB, "
                 f"headroom {ws.get('headroom_mb')} MiB)")
    return "\n".join(lines) + "\n"
