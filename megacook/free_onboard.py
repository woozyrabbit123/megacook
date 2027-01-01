"""Offline free-provider onboarding plan.

Wires three existing pieces together into one read-only plan a new user
can act on, without touching the network or printing a credential value:

- ``freekeys.guide()`` / ``freekeys.env_var_names()``: the official free
  providers, the env var NAMES their keys belong in, and constant signup
  labels/URLs (validated by ``freekeys.validate_guide()`` first).
- the config ``[providers.<name>]`` sections: which guide providers are
  configured/enabled, whether their ``base_url`` is still the pinned
  official endpoint, and whether an allowlisted free model is usable
  (``config.check_free``).
- doctor's key-state helpers (``doctor._key_state`` /
  ``doctor._valid_account``): present/absent/invalid per variable, with
  the source (environment vs env-file).  Values are inspected for
  emptiness/newlines only and are never copied into the plan.

£0-only: paid providers (``config.PAID_PROVIDERS``), providers not on
the free allowlist, unaccounted API-key names in the environment, and
the non-zero-cost flat-subscription lane (opencode-go, whose guide
label says "not zero-cost") are excluded from the ready/next-step
lists and flagged.  Extra providers are flagged as not counted and not
verified here (doctor proves those routes).

Secret-echo safety is structural: the only strings the plan can carry
are constants, validated guide fields, provider names matching a strict
pattern, and env var names matching ``config.ENV_NAME``.  A config
``api_key_env`` that differs from the guide name is checked internally
but never printed (only the guide name is shown, with a warning), and
error messages never echo the offending value.  ``render_plan`` goes
further and reconstructs its text from validated structured fields, so
even a tampered plan dict cannot smuggle a value into the output.

Malformed config fails closed with :class:`FreeOnboardError`.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from collections.abc import Mapping

from . import freekeys
from .config import (
    ENV_NAME,
    OFFICIAL,
    PAID_PROVIDERS,
    ConfigError,
    check_free,
    config_path,
    load_env_file,
    provider_allowed,
)
from .doctor import _API_KEY_NAME, _key_state, _valid_account

# Guide entries that are not £0: opencode-go is a flat subscription
# (its freekeys label says "optional, not zero-cost"), so it is never
# counted as a free lane and never appears in the signup next steps.
NON_ZERO_COST = frozenset({"opencode-go"})

_PROVIDER_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_MAX_PROVIDERS = 128
_MAX_MODELS = 512
_MAX_ENV_ENTRIES = 8192
_MAX_ENV_NAME_LEN = 128

_STATUSES = frozenset({
    "ready", "missing_key", "invalid_key", "disabled", "not_configured",
    "no_usable_model", "invalid_endpoint", "excluded_non_zero_cost",
})
_EXCLUDED_REASONS = frozenset({
    "paid_provider", "not_on_free_allowlist", "extra_provider_not_in_guide",
})


class FreeOnboardError(ValueError):
    """Malformed onboarding input; message never echoes the bad value."""


def _fail(message: str) -> None:
    raise FreeOnboardError(message)


def _check_mapping(value, what: str) -> Mapping:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        _fail(f"{what} must be a mapping of env var names to values")
    return value


def _var_state(actual_name: str, guide_name: str, env: Mapping,
               env_file: Mapping) -> dict:
    """Doctor key-state for one variable, reported under the guide name.

    Non-string values are invalid (doctor would stringify them); a
    hostile mapping/value can only produce an "invalid" state, never an
    exception carrying a value and never the value itself.
    """
    try:
        for source, mapping in (("environment", env), ("env-file", env_file)):
            if actual_name not in mapping:
                continue
            raw = mapping.get(actual_name)
            if raw is None:
                continue
            if not isinstance(raw, str):
                return {"name": guide_name, "state": "invalid", "source": source,
                        "note": "value is not text"}
            if raw.strip():
                break
    except Exception:
        return {"name": guide_name, "state": "invalid", "source": "environment",
                "note": "value could not be inspected"}
    try:
        state = _key_state(actual_name, env, env_file)
    except Exception:
        return {"name": guide_name, "state": "invalid", "source": "environment",
                "note": "value could not be inspected"}
    out = {"name": guide_name, "state": state["state"], "source": state["source"]}
    if state.get("note"):
        out["note"] = state["note"]  # doctor's constant notes only
    return out


def _usable_models(provider: str, stanza: dict, extra: set) -> tuple[int, int]:
    models = stanza.get("models", [])
    if not isinstance(models, list) or len(models) > _MAX_MODELS:
        _fail(f"providers.{provider}.models must be a list of model tables")
    usable = 0
    for model in models:
        if not isinstance(model, dict):
            _fail(f"providers.{provider}.models entries must be tables")
        if "enabled" in model and not isinstance(model["enabled"], bool):
            _fail(f"providers.{provider}.models enabled must be boolean")
        if model.get("enabled", True) is False or model.get("paid") is True:
            continue
        try:
            check_free(provider, model, extra=extra)
        except ConfigError:
            continue  # not allowlisted free; never echo the model id
        usable += 1
    return usable, len(models)


def _env_name_field(stanza: dict, field: str, provider: str) -> str | None:
    value = stanza.get(field)
    if value is None:
        return None
    if (not isinstance(value, str) or len(value) > _MAX_ENV_NAME_LEN
            or not ENV_NAME.fullmatch(value)):
        _fail(f"providers.{provider}.{field} must name one environment variable")
    return value


def build_plan(config, env=None, env_file=None) -> dict:
    """Build the onboarding plan from a parsed config dict.

    ``env`` / ``env_file`` are name->value mappings (exported environment
    and key-file contents); only presence is inspected.  Pure and
    offline: no network, no writes, input config is not mutated.
    """
    freekeys.validate_guide()  # malformed guide fails closed, no echo
    guide = freekeys.guide()
    guide_names = set(freekeys.env_var_names())
    env = _check_mapping(env, "env")
    env_file = _check_mapping(env_file, "env_file")

    if not isinstance(config, dict):
        _fail("config must be a table")
    providers = config.get("providers")
    if not isinstance(providers, dict) or len(providers) > _MAX_PROVIDERS:
        _fail("config providers must be a table of provider sections")
    for name in providers:
        if not isinstance(name, str) or not _PROVIDER_NAME.fullmatch(name):
            _fail("config providers has an invalid provider name")
    extra_cfg = config.get("extra_providers", {})
    if not isinstance(extra_cfg, dict) or len(extra_cfg) > _MAX_PROVIDERS:
        _fail("config extra_providers must be a table")
    for name in extra_cfg:
        if not isinstance(name, str) or not _PROVIDER_NAME.fullmatch(name):
            _fail("config extra_providers has an invalid provider name")
    extra = set(extra_cfg)

    warnings: list[str] = []
    referenced: set[str] = set(guide_names)
    rows: list[dict] = []

    for item in guide:
        provider = item.provider
        zero_cost = provider not in NON_ZERO_COST
        stanza = providers.get(provider)
        configured = stanza is not None
        if configured and not isinstance(stanza, dict):
            _fail(f"providers.{provider} must be a table")
        stanza = stanza or {}
        enabled = stanza.get("enabled", True)
        if not isinstance(enabled, bool):
            _fail(f"providers.{provider}.enabled must be boolean")
        anonymous = stanza.get("anonymous", False)
        if not isinstance(anonymous, bool):
            _fail(f"providers.{provider}.anonymous must be boolean")
        api_env = _env_name_field(stanza, "api_key_env", provider)
        account_env = (_env_name_field(stanza, "account_id_env", provider)
                       if provider == "cloudflare" else None)
        if anonymous and api_env is not None:
            _fail(f"providers.{provider}: anonymous provider must not set api_key_env")

        # (guide name, actual config name) pairs; actual names are used
        # for lookup only and never printed when they differ.
        pairs = [(item.env, api_env or item.env)]
        if item.account_env:
            pairs.append((item.account_env, account_env or item.account_env))
        if len({actual for _, actual in pairs}) != len(pairs):
            _fail(f"providers.{provider} reuses one env var name for two fields")
        referenced.update(actual for _, actual in pairs)
        nonstandard = any(actual != guide_name for guide_name, actual in pairs)
        if configured and nonstandard:
            warnings.append(
                f"{provider} uses a nonstandard env var name in config; "
                f"the guide name is {item.env} - rename api_key_env"
                + ("/account_id_env" if item.account_env else "")
                + " to match so the key is found where the guide says")

        if anonymous and configured:
            var_states: list[dict] = []
            key_present = True
        else:
            var_states = [_var_state(actual, guide_name, env, env_file)
                          for guide_name, actual in pairs]
            # Cloudflare account ids have a strict charset (doctor rule).
            if provider == "cloudflare" and len(var_states) > 1:
                state = var_states[1]
                if state["state"] == "present":
                    try:
                        valid = _valid_account(
                            {"name": pairs[1][1], "source": state["source"]},
                            env, env_file)
                    except Exception:
                        valid = False
                    if not valid:
                        state["state"] = "invalid"
                        state["note"] = "unexpected characters"
            key_present = bool(var_states) and all(
                s["state"] == "present" for s in var_states)
        missing = [s["name"] for s in var_states if s["state"] == "absent"]
        invalid = [s["name"] for s in var_states if s["state"] == "invalid"]

        usable, models_total = (0, 0)
        if configured:
            usable, models_total = _usable_models(provider, stanza, extra)
        base = stanza.get("base_url")
        endpoint_ok = (isinstance(base, str)
                       and base.rstrip("/") == OFFICIAL[provider])

        if not zero_cost:
            status = "excluded_non_zero_cost"
            if configured and enabled:
                warnings.append(
                    f"{provider} is enabled but is not zero-cost (flat "
                    "subscription); excluded from the £0 plan - disable it "
                    "for £0-only")
        elif not configured:
            status = "not_configured"
        elif not endpoint_ok:
            status = "invalid_endpoint"
            warnings.append(
                f"{provider} base_url is not the pinned official endpoint; "
                "not counted as a free lane (run megacook doctor)")
        elif not enabled:
            status = "disabled"
        elif invalid:
            status = "invalid_key"
        elif not key_present:
            status = "missing_key"
        elif not usable:
            status = "no_usable_model"
        else:
            status = "ready"

        names_text = " + ".join(missing or invalid or [item.env])
        if status == "ready" or status == "excluded_non_zero_cost":
            next_step = None
        elif status == "not_configured":
            next_step = (f"sign up at {item.signup} ({item.label}), add "
                         f"[providers.{provider}] to the config, and set "
                         f"{' + '.join(g for g, _ in pairs)} in the key file "
                         "or exported env")
        elif status == "missing_key":
            next_step = (f"sign up at {item.signup} ({item.label}) and set "
                         f"{names_text} in the key file or exported env")
        elif status == "invalid_key":
            next_step = (f"replace the invalid value for {names_text} in the "
                         f"key file or exported env (signup: {item.signup})")
        elif status == "disabled":
            next_step = f"set enabled = true in [providers.{provider}]"
            if missing:
                next_step += (f" and set {names_text} (signup: {item.signup})")
        elif status == "no_usable_model":
            next_step = (f"enable an allowlisted free model under "
                         f"[[providers.{provider}.models]] with free = true")
        else:  # invalid_endpoint
            next_step = (f"restore the pinned official base_url in "
                         f"[providers.{provider}] (see megacook doctor)")

        rows.append({
            "provider": provider,
            "label": item.label,
            "signup": item.signup,
            "zero_cost": zero_cost,
            "configured": configured,
            "enabled": bool(configured and enabled),
            "anonymous": bool(configured and anonymous),
            "env_vars": var_states,
            "missing_env": missing,
            "key_present": key_present,
            "nonstandard_env_name": bool(configured and nonstandard),
            "models_usable": usable,
            "models_total": models_total,
            "status": status,
            "next_step": next_step,
        })

    # Configured providers outside the guide: paid / unknown / extra.
    excluded: list[dict] = []
    zero_cost_ok = True
    for name in sorted(providers):
        if name in OFFICIAL:
            continue
        stanza = providers[name]
        if not isinstance(stanza, dict):
            _fail(f"providers.{name} must be a table")
        enabled = stanza.get("enabled", True)
        if not isinstance(enabled, bool):
            _fail(f"providers.{name}.enabled must be boolean")
        if name in PAID_PROVIDERS:
            reason = "paid_provider"
            if enabled:
                zero_cost_ok = False
                warnings.append(
                    f"{name} is a paid provider and is enabled; refused - "
                    "disable or remove it for £0-only")
        elif name in extra and provider_allowed(name, extra):
            reason = "extra_provider_not_in_guide"
            warnings.append(
                f"{name} is an extra provider not in the free-key guide; "
                "not counted or verified here - run megacook doctor")
        else:
            reason = "not_on_free_allowlist"
            if enabled:
                zero_cost_ok = False
                warnings.append(
                    f"{name} is enabled but not on the free allowlist; "
                    "refused - disable or remove it for £0-only")
        excluded.append({"provider": name, "reason": reason, "enabled": enabled})

    # Unaccounted inference-key names present in the environment: names
    # only, and only when they are well-formed env var names.
    unaccounted: set[str] = set()
    try:
        entries = 0
        for mapping in (env, env_file):
            for name, value in mapping.items():
                entries += 1
                if entries > _MAX_ENV_ENTRIES:
                    _fail("environment has too many entries to inspect safely")
                if (isinstance(name, str) and len(name) <= _MAX_ENV_NAME_LEN
                        and ENV_NAME.fullmatch(name)
                        and _API_KEY_NAME.search(name)
                        and name not in referenced
                        and isinstance(value, str) and value.strip()):
                    unaccounted.add(name)
    except FreeOnboardError:
        raise
    except Exception:
        _fail("environment could not be inspected safely")
    if unaccounted:
        zero_cost_ok = False
        warnings.append(
            "unaccounted API key name(s) present in the environment: "
            + ", ".join(sorted(unaccounted))
            + " (names only; remove paid keys for £0-only)")

    if any(r["status"] == "invalid_endpoint" for r in rows):
        zero_cost_ok = False
    if any(r["provider"] in NON_ZERO_COST and r["enabled"] for r in rows):
        zero_cost_ok = False

    ready_providers = [r["provider"] for r in rows if r["status"] == "ready"]
    missing_providers = [r["provider"] for r in rows
                         if r["zero_cost"] and r["status"] != "ready"]
    next_steps = []
    for r in rows:
        if not r["zero_cost"] or r["status"] == "ready":
            continue
        env_names = r["missing_env"] or (
            [v["name"] for v in r["env_vars"]]
            if r["status"] in ("not_configured", "invalid_key") else [])
        next_steps.append({
            "provider": r["provider"],
            "env_names": env_names,
            "signup": r["signup"],
            "action": r["next_step"],
        })

    ready = bool(ready_providers)
    return {
        "object": "megacook.free_onboard_plan",
        "zero_cost_only": True,
        "ready": ready,
        "zero_cost_ok": zero_cost_ok,
        "ok": bool(ready and zero_cost_ok),
        "providers": rows,
        "excluded": excluded,
        "warnings": warnings,
        "unaccounted_api_key_names": sorted(unaccounted),
        "ready_providers": ready_providers,
        "missing_providers": missing_providers,
        "next_steps": next_steps,
        "next_step": next_steps[0] if next_steps else None,
        "keyless_line": None if ready else freekeys.KEYLESS_LINE,
        "summary": {
            "ready": len(ready_providers),
            "missing": len(missing_providers),
            "excluded": len(excluded),
            "warnings": len(warnings),
        },
    }


def render_plan(plan) -> str:
    """Human-readable plan text, rebuilt from validated fields only.

    Free-text fields of ``plan`` (labels, actions, warnings) are never
    printed; guide constants and strictly validated names are, so a
    tampered plan cannot inject a credential value or terminal escape.
    """
    freekeys.validate_guide()
    guide = {item.provider: item for item in freekeys.guide()}
    guide_env = set(freekeys.env_var_names())
    if not isinstance(plan, dict):
        _fail("plan must be a mapping")
    ready = plan.get("ready") is True
    zero_cost_ok = plan.get("zero_cost_ok") is True
    lines = [
        "Free-provider onboarding (£0 only; env var names only, never values)",
        f"ready: {'yes' if ready else 'no'}; "
        f"zero-cost clean: {'yes' if zero_cost_ok else 'no'}",
        "",
    ]
    rows = plan.get("providers")
    if isinstance(rows, list):
        for r in rows:
            if not isinstance(r, dict):
                continue
            item = guide.get(r.get("provider"))
            if item is None:
                continue  # unknown/tampered provider row: withheld
            status = r.get("status") if r.get("status") in _STATUSES else "unknown"
            lines.append(f"  {item.provider}: {status} - {item.label}")
            var_states = r.get("env_vars")
            if isinstance(var_states, list):
                for s in var_states:
                    if not isinstance(s, dict) or s.get("name") not in guide_env:
                        continue
                    state = s.get("state") if s.get("state") in (
                        "present", "absent", "invalid") else "unknown"
                    source = s.get("source") if s.get("source") in (
                        "environment", "env-file", "absent") else "unknown"
                    lines.append(f"    {s['name']}: {state} ({source})")
            if status not in ("ready", "excluded_non_zero_cost"):
                lines.append(f"    next: sign up at {item.signup} and set "
                             f"{item.env}"
                             + (f" + {item.account_env}" if item.account_env else "")
                             + " in the key file or exported env")
            if r.get("nonstandard_env_name") is True:
                lines.append(f"    warning: {item.provider} uses a nonstandard "
                             f"env var name in config; guide name is {item.env}")
            if status == "excluded_non_zero_cost" and r.get("enabled") is True:
                lines.append(f"    warning: {item.provider} is enabled but not "
                             "zero-cost; excluded from the £0 plan")
            if status == "invalid_endpoint":
                lines.append(f"    warning: {item.provider} base_url is not the "
                             "pinned official endpoint; run megacook doctor")
    excluded = plan.get("excluded")
    if isinstance(excluded, list):
        for e in excluded:
            if not isinstance(e, dict):
                continue
            name = e.get("provider")
            if not isinstance(name, str) or not _PROVIDER_NAME.fullmatch(name):
                continue
            reason = e.get("reason") if e.get("reason") in _EXCLUDED_REASONS \
                else "excluded"
            state = "enabled" if e.get("enabled") is True else "disabled"
            lines.append(f"  excluded: {name} ({reason}, {state})")
    unaccounted = plan.get("unaccounted_api_key_names")
    if isinstance(unaccounted, list):
        names = [n for n in unaccounted
                 if isinstance(n, str) and len(n) <= _MAX_ENV_NAME_LEN
                 and ENV_NAME.fullmatch(n) and _API_KEY_NAME.search(n)]
        if names:
            lines.append("  warning: unaccounted API key name(s) present: "
                         + ", ".join(sorted(names))
                         + " (names only; remove paid keys for £0-only)")
    if not ready:
        lines.append("")
        lines.append(freekeys.KEYLESS_LINE)
    return "\n".join(lines)


def main(argv=None, config_file=None, env=None, env_file=None) -> int:
    """`python -m megacook.free_onboard [--json]`; offline, read-only.

    Returns 0 when a free lane is ready and £0-clean, 1 when not (or the
    config cannot be read - fail closed, no config content echoed), 2
    for an unknown argument.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    as_json = False
    for arg in args:
        if arg == "--json":
            as_json = True
        else:
            print("usage: python -m megacook.free_onboard [--json]",
                  file=sys.stderr)
            return 2
    try:
        path = config_path(config_file, env=env) if config_file is None \
            else config_path(config_file)
        with open(path, "rb") as fh:
            config = tomllib.load(fh)
    except Exception:
        print("free-onboard: config could not be read; fail closed "
              "(run megacook doctor)", file=sys.stderr)
        return 1
    if env_file is None:
        env_file_values = load_env_file()
    elif isinstance(env_file, Mapping):
        env_file_values = env_file
    else:
        env_file_values = load_env_file(env_file)
    try:
        plan = build_plan(config,
                          env=os.environ if env is None else env,
                          env_file=env_file_values)
    except FreeOnboardError as exc:
        print(f"free-onboard: {exc} (fail closed)", file=sys.stderr)
        return 1
    print(json.dumps(plan, indent=2) if as_json else render_plan(plan))
    return 0 if plan["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
