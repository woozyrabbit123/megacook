"""Offline doctor-to-fix planner: findings -> ordered £0 remediation.

Composes three existing read-only surfaces and adds the missing step between
them: :mod:`megacook.doctor` diagnoses, :mod:`megacook.freekeys` lists where
free keys come from, and :mod:`megacook.provision` knows the units and env
template the installer writes -- but nothing turned a doctor report into an
ordered list of concrete fixes.  This module does exactly that, and nothing
more:

* it **executes and installs nothing** -- every step is an instruction for the
  operator (a unit to provision, an env var *name* to set/remove, a config
  change), never a command this module runs;
* it is **£0 only** -- paid fixes are excluded, never proposed: the paid deny
  list (``nous``) gets a "disable it" step, and the subscription provider
  (``opencode-go``, labelled "not zero-cost" in the free-key guide) never
  gets a "set its key" step; both are reported under ``excluded_paid``;
* **secret values are never echoed** -- free-text ``detail`` strings from a
  report are never copied into the plan.  Only whitelisted identifiers are
  carried over (known check names, provider names matching a strict pattern,
  env var names, provision unit names, official endpoint URLs), so a
  malformed or hostile report cannot smuggle a credential into the output;
* ordering is **deterministic**: steps sort by (priority tier, kind, target)
  regardless of the order findings arrived in, and duplicates (the same
  missing key seen via providers, keys and the £0 proof) collapse to one
  step naming every check it resolves.

Verdicts: ``ready`` (no fix steps), ``fixable`` (every fail/warn maps to a
concrete £0 step), ``blocked`` (something has no £0 step inside the
provision/config/env surface -- e.g. Python < 3.11, a broken shipped
template, an unknown or malformed failing finding).

Run as ``python3 -m megacook.doctor_fix [--config PATH] [--json]``; exit
0 = ready, 2 = fixable, 1 = blocked.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from . import doctor, freekeys, provision
from .config import ENV_NAME, OFFICIAL, PAID_PROVIDERS

# Providers whose key is not £0 even though they sit on the OFFICIAL
# allowlist: freekeys labels opencode-go a flat subscription, "not
# zero-cost".  PAID_PROVIDERS (nous) is the hard deny list.  Neither ever
# receives a set-env step.
_NON_FREE_PROVIDERS = frozenset({"opencode-go"}) | PAID_PROVIDERS

_PROVIDER_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
_CHECK_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{0,79}")
_OVERRIDE_RE = re.compile(r"[A-Z][A-Z0-9_]*(?:_BASE_URL|_API_BASE)")
_MAX_CHECKS = 500
_MAX_ROWS = 200

# Priority tiers: safety/£0 first, then config validity, key file, keys,
# provider config, services, and a final re-verify.
_T_SAFETY, _T_CONFIG, _T_KEYFILE, _T_KEY, _T_PROVIDER, _T_SERVICE, _T_VERIFY = range(7)

_KNOWN_CHECKS = frozenset({
    "env.python", "env.platform", "env.config", "env.dev_config",
    "env.key_file", "env.env_file_override", "env.config_override",
    "providers.configured", "providers.routable", "providers.paid_deny",
    "gpu.nvidia", "zero_cost.mode", "zero_cost.default_template",
    "zero_cost.proof.models_allowlisted", "zero_cost.proof.paid_keys_absent",
    "zero_cost.proof.gateway_routes", "zero_cost.proof.paid_spend_reported",
})


def _guide_by_provider() -> dict:
    """Free-key guide entries, or {} if the shipped guide fails validation."""
    try:
        freekeys.validate_guide()
    except Exception:
        return {}
    return {g.provider: g for g in freekeys.guide()}


def _template_env_names() -> frozenset:
    """Env var names provision's env template already has slots for."""
    names = set()
    for line in provision.ENV_TEMPLATE.splitlines():
        name, sep, _ = line.partition("=")
        if sep and ENV_NAME.fullmatch(name.strip()):
            names.add(name.strip())
    return frozenset(names)


class _Plan:
    """Accumulates deduped steps; malformed input degrades to blocked."""

    def __init__(self):
        self.steps: dict[str, dict] = {}
        self.optional: dict[str, dict] = {}
        self.excluded_paid: dict[str, dict] = {}
        self.blocked_reasons: list[str] = []
        self.malformed = 0

    def add(self, tier, kind, target, action, check, *, severity="warn",
            blocking=False, optional=False, **fields):
        bucket = self.optional if optional else self.steps
        key = f"{kind}:{target}"
        step = bucket.get(key)
        if step is None:
            step = {"id": key, "kind": kind, "target": target, "action": action,
                    "checks": [], "severity": severity, "blocking": blocking,
                    "cost": "£0", "_tier": tier, **fields}
            bucket[key] = step
        if check and check not in step["checks"]:
            step["checks"].append(check)
        if severity == "fail":
            step["severity"] = "fail"
        step["blocking"] = step["blocking"] or blocking
        return step

    def exclude_paid(self, provider, reason):
        self.excluded_paid.setdefault(
            provider, {"provider": provider, "reason": reason, "cost": "excluded"})

    def block(self, reason):
        if reason not in self.blocked_reasons:
            self.blocked_reasons.append(reason)


def _rows(report, field, plan):
    value = report.get(field)
    if value is None:
        return []
    if not isinstance(value, list):
        plan.malformed += 1
        return []
    if len(value) > _MAX_ROWS:
        plan.malformed += 1
        value = value[:_MAX_ROWS]
    rows = []
    for row in value:
        if isinstance(row, dict):
            rows.append(row)
        else:
            plan.malformed += 1
    return rows


def _provider_name(row, plan):
    name = row.get("name")
    if isinstance(name, str) and _PROVIDER_RE.fullmatch(name):
        return name
    plan.malformed += 1
    return None


def _env_step(plan, guide, template_names, provider, var, check, severity,
              replace=False):
    """One set/replace-env step for a free provider key (name only)."""
    if provider in _NON_FREE_PROVIDERS:
        plan.exclude_paid(provider, "paid/subscription provider: setting its "
                                    "key is not a £0 fix and is never proposed")
        return
    entry = guide.get(provider)
    where = ""
    if entry is not None:
        where = f" (free key: {entry.label} - {entry.signup})"
    slot = ("the provision env template already has a slot for it"
            if var in template_names else
            "add it to the key file or export it")
    verb = "replace the invalid value of" if replace else "set"
    plan.add(_T_KEY, "replace-env" if replace else "set-env", var,
             f"{verb} {var} for provider {provider} in the key file "
             f"(~/.config/megacook/env, chmod 600) or the environment; "
             f"{slot}{where}. The value is never printed here.",
             check, severity=severity, env_var=var, provider=provider)


def _plan_providers(plan, providers, keys, guide, template_names):
    """Provider/key rows -> disable, set-env, enable-model steps.

    Returns (routable_names, enabled_names) for aggregate handling.
    """
    key_vars: dict[str, list[dict]] = {}
    for row in keys:
        provider = row.get("provider")
        if not (isinstance(provider, str) and _PROVIDER_RE.fullmatch(provider)):
            plan.malformed += 1
            continue
        vars_ = row.get("vars")
        if not isinstance(vars_, list):
            plan.malformed += 1
            continue
        clean = []
        for var in vars_[:16]:
            if (isinstance(var, dict) and isinstance(var.get("name"), str)
                    and ENV_NAME.fullmatch(var["name"])
                    and var.get("state") in ("present", "absent", "invalid")):
                clean.append(var)
            else:
                plan.malformed += 1
        merged = {v["name"]: v for v in key_vars.get(provider, [])}
        rank = {"present": 0, "absent": 1, "invalid": 2}
        for var in clean:
            old = merged.get(var["name"])
            if old is None or rank[var["state"]] > rank[old["state"]]:
                merged[var["name"]] = var
        key_vars[provider] = [merged[k] for k in sorted(merged)]

    routable, enabled = [], []
    seen = set()
    for row in providers:
        name = _provider_name(row, plan)
        if name is None or name in seen:
            if name in seen:
                plan.malformed += 1
            continue
        seen.add(name)
        is_enabled = row.get("enabled") is not False
        if is_enabled:
            enabled.append(name)
        if row.get("routable") is True:
            routable.append(name)
        status = row.get("status") if row.get("status") in doctor.STATUSES else "warn"
        if row.get("paid_blocked") is True or name in PAID_PROVIDERS:
            plan.exclude_paid(name, "paid provider on the deny list: refused, "
                                    "never a £0 fix")
            if is_enabled:
                plan.add(_T_SAFETY, "config-change", f"providers.{name}.enabled",
                         f"set enabled = false under [providers.{name}] in the "
                         f"config (paid provider, hard-denied); do not add its key",
                         "providers.paid_deny", severity="fail", blocking=True,
                         config_change=f"[providers.{name}] enabled = false")
            continue
        if row.get("allowed") is False:
            if is_enabled:
                plan.add(_T_SAFETY, "config-change", f"providers.{name}.enabled",
                         f"set enabled = false under [providers.{name}] (not on "
                         f"the free allowlist) or replace it with an allowlisted "
                         f"free provider",
                         "zero_cost.mode", severity="fail", blocking=True,
                         config_change=f"[providers.{name}] enabled = false")
            continue
        if not is_enabled:
            continue
        if name in _NON_FREE_PROVIDERS:
            # Enabled subscription provider: never propose its key; the £0
            # fix is to disable it and use a free lane instead.
            plan.exclude_paid(name, "paid/subscription provider: setting "
                                    "its key is not a £0 fix")
            plan.add(_T_PROVIDER, "config-change", f"providers.{name}.enabled",
                     f"set enabled = false under [providers.{name}] (its key "
                     f"is a paid subscription, excluded at £0) and enable a "
                     f"free provider instead",
                     f"providers.{name}", severity=status,
                     config_change=f"[providers.{name}] enabled = false")
            continue
        vars_ = key_vars.get(name, [])
        missing = [v for v in vars_ if v["state"] != "present"]
        if row.get("key_present") is not True:
            if missing:
                for var in missing:
                    _env_step(plan, guide, template_names, name, var["name"],
                              f"keys.{name}", status,
                              replace=var["state"] == "invalid")
            elif name in guide and name not in _NON_FREE_PROVIDERS:
                entry = guide[name]
                for var in filter(None, (entry.env, entry.account_env)):
                    _env_step(plan, guide, template_names, name, var,
                              f"keys.{name}", status)
            elif name in _NON_FREE_PROVIDERS:
                plan.exclude_paid(name, "paid/subscription provider: setting "
                                        "its key is not a £0 fix")
                plan.add(_T_PROVIDER, "config-change", f"providers.{name}.enabled",
                         f"set enabled = false under [providers.{name}] (its key "
                         f"is a paid subscription, excluded at £0) and enable a "
                         f"free provider instead",
                         f"providers.{name}", severity=status,
                         config_change=f"[providers.{name}] enabled = false")
            else:
                plan.add(_T_PROVIDER, "config-change", f"providers.{name}.api_key_env",
                         f"set api_key_env under [providers.{name}] to the env "
                         f"var name holding its free key, then set that variable",
                         f"providers.{name}", severity=status,
                         config_change=f"[providers.{name}] api_key_env = \"<ENV_VAR_NAME>\"")
        elif isinstance(row.get("models_usable"), int) and row["models_usable"] == 0:
            plan.add(_T_PROVIDER, "config-change", f"providers.{name}.models",
                     f"enable at least one allowlisted free model under "
                     f"[[providers.{name}.models]] (free = true, on the free "
                     f"allowlist); remove any paid = true model",
                     f"providers.{name}", severity=status,
                     config_change=f"[[providers.{name}.models]] free = true")
    return routable, enabled, seen


def _detail_tokens(detail, pattern):
    """Whitelisted identifier tokens from a detail string; nothing else."""
    if not isinstance(detail, str):
        return []
    return sorted(set(pattern.findall(detail[:4000])))


def plan_fixes(report=None, *, config_file=None, env=None, env_file=None,
               gpu_probe=None, doctor_runner=None) -> dict:
    """Plan ordered £0 fixes for a doctor report (collecting one if omitted).

    Pure planning: with ``report`` given this touches nothing at all.  Without
    it, doctor's own read-only diagnosis is collected first.  No step is ever
    executed.
    """
    if report is None:
        runner = doctor_runner or doctor.run_doctor
        report = runner(config_file=config_file, env=env, env_file=env_file,
                        gpu_probe=gpu_probe)
    plan = _Plan()
    if not isinstance(report, dict):
        plan.malformed += 1
        report = {}

    guide = _guide_by_provider()
    template_names = _template_env_names()
    providers = _rows(report, "providers", plan)
    keys = _rows(report, "keys", plan)
    services = _rows(report, "services", plan)
    routable, enabled, provider_names = _plan_providers(
        plan, providers, keys, guide, template_names)

    checks_raw = report.get("checks")
    if not isinstance(checks_raw, list):
        plan.malformed += 1
        checks_raw = []
    if len(checks_raw) > _MAX_CHECKS:
        plan.malformed += 1
        checks_raw = checks_raw[:_MAX_CHECKS]
    checks: dict[str, dict] = {}
    for row in checks_raw:
        if not isinstance(row, dict):
            plan.malformed += 1
            continue
        name, status = row.get("name"), row.get("status")
        if not (isinstance(name, str) and _CHECK_RE.fullmatch(name)
                and status in doctor.STATUSES):
            plan.malformed += 1
            continue
        # Worst status wins on duplicates; detail kept only for whitelisted
        # token extraction, never copied to output.
        rank = {"ok": 0, "info": 1, "warn": 2, "fail": 3}
        detail = row.get("detail") if isinstance(row.get("detail"), str) else ""
        if name not in checks or rank[status] > rank[checks[name]["status"]]:
            checks[name] = {"status": status, "detail": detail}
        elif rank[status] == rank[checks[name]["status"]]:
            parts = sorted({checks[name]["detail"], detail} - {""})
            checks[name]["detail"] = "\n".join(parts)

    zero = report.get("zero_cost") if isinstance(report.get("zero_cost"), dict) else {}
    if "zero_cost" in report and not isinstance(report.get("zero_cost"), dict):
        plan.malformed += 1

    def status_of(name):
        return checks.get(name, {}).get("status")

    # -- safety / £0 proof -------------------------------------------------
    paid_names = zero.get("paid_key_names_present")
    if paid_names is not None and not isinstance(paid_names, list):
        plan.malformed += 1
        paid_names = []
    valid_paid = sorted({v for v in (paid_names or [])
                         if isinstance(v, str) and ENV_NAME.fullmatch(v)})
    if paid_names and len(valid_paid) != len(set(map(str, paid_names))):
        plan.malformed += 1
    for var in valid_paid:
        plan.add(_T_SAFETY, "remove-env", var,
                 f"remove {var} from the worker environment and key file "
                 f"(paid/unaccounted API key name; names only, value never "
                 f"printed) so £0 mode can be proven",
                 "zero_cost.proof.paid_keys_absent", severity="fail",
                 blocking=True, env_var=var)
    if status_of("zero_cost.proof.paid_keys_absent") == "fail" and not valid_paid:
        plan.add(_T_SAFETY, "remove-env", "unaccounted-api-keys",
                 "remove every paid/unaccounted *_API_KEY/*_API_TOKEN name "
                 "from the worker environment (re-run doctor for the names)",
                 "zero_cost.proof.paid_keys_absent", severity="fail",
                 blocking=True)

    if status_of("zero_cost.proof.gateway_routes") == "fail":
        detail = checks["zero_cost.proof.gateway_routes"]["detail"]
        overrides = _detail_tokens(detail, _OVERRIDE_RE)
        for var in overrides:
            plan.add(_T_SAFETY, "remove-env", var,
                     f"remove {var} from the worker environment (endpoint "
                     f"override can route inference around the gateway)",
                     "zero_cost.proof.gateway_routes", severity="fail",
                     blocking=True, env_var=var)
        routed = [p for p in _detail_tokens(detail, _PROVIDER_RE)
                  if p in OFFICIAL or p in provider_names]
        for name in routed:
            endpoint = OFFICIAL.get(name)
            target = f"providers.{name}.base_url"
            if endpoint:
                plan.add(_T_SAFETY, "config-change", target,
                         f"set base_url under [providers.{name}] to the pinned "
                         f"gateway endpoint {endpoint}",
                         "zero_cost.proof.gateway_routes", severity="fail",
                         blocking=True,
                         config_change=f"[providers.{name}] base_url = \"{endpoint}\"")
            else:
                plan.add(_T_SAFETY, "config-change", target,
                         f"point [providers.{name}] at its verified gateway "
                         f"endpoint or disable it (unverified route)",
                         "zero_cost.proof.gateway_routes", severity="fail",
                         blocking=True)
        if not overrides and not routed:
            plan.add(_T_SAFETY, "config-change", "gateway-routes",
                     "pin every enabled provider's base_url to its verified "
                     "gateway endpoint, use only opencode/<id> Zen-free worker "
                     "models, and remove *_BASE_URL/*_API_BASE overrides",
                     "zero_cost.proof.gateway_routes", severity="fail",
                     blocking=True)

    if status_of("zero_cost.proof.models_allowlisted") == "fail":
        detail = checks["zero_cost.proof.models_allowlisted"]["detail"]
        named = [p for p in _detail_tokens(detail, _PROVIDER_RE)
                 if p in provider_names or p in OFFICIAL]
        targets = named or ["enabled-providers"]
        for name in targets:
            plan.add(_T_SAFETY, "config-change", f"providers.{name}.models-allowlist",
                     f"remove or disable every non-allowlisted / paid = true "
                     f"model under [[providers.{name}.models]]; keep only "
                     f"allowlisted free models",
                     "zero_cost.proof.models_allowlisted", severity="fail",
                     blocking=True)
    if status_of("zero_cost.proof.paid_spend_reported") == "fail":
        plan.block("paid-spend field is not populated; that is an internal "
                   "doctor invariant with no operator £0 fix")
    if status_of("zero_cost.default_template") == "fail":
        plan.block("the shipped default template is not £0-valid; reinstall/"
                   "upgrade megacook rather than editing around it")
    if status_of("providers.paid_deny") == "fail" and not any(
            s["checks"] == ["providers.paid_deny"] for s in plan.steps.values()):
        plan.add(_T_SAFETY, "config-change", "providers.paid-deny",
                 "disable the paid provider stanza (paid deny list); never "
                 "add its key", "providers.paid_deny", severity="fail",
                 blocking=True)

    # -- environment / config ---------------------------------------------
    if status_of("env.python") == "fail":
        plan.block("Python >= 3.11 is required; installing an interpreter is "
                   "outside the provision/config/env surface this planner "
                   "can order (it is free, but it is a system change)")
    if status_of("env.config") == "fail":
        plan.add(_T_CONFIG, "config-change", "config.toml",
                 "fix the config file so it loads and validates (syntax, "
                 "permissions/ownership), or regenerate it from the shipped "
                 "template with the installer (--force-config keeps a "
                 "backup); then re-run doctor",
                 "env.config", severity="fail", blocking=True)
    if status_of("providers.configured") == "fail":
        free = next((g.provider for g in freekeys.guide()
                     if g.provider not in _NON_FREE_PROVIDERS), "groq")
        plan.add(_T_CONFIG, "config-change", "providers",
                 f"add at least one free provider stanza from the shipped "
                 f"template (e.g. [providers.{free}] with its pinned "
                 f"base_url and api_key_env) and enable it",
                 "providers.configured", severity="fail", blocking=True)

    env_info = report.get("env") if isinstance(report.get("env"), dict) else {}
    key_file = env_info.get("env_file")
    safe_key_file = (key_file if isinstance(key_file, str)
                     and 0 < len(key_file) <= 512
                     and all(0x21 <= ord(c) <= 0x7E for c in key_file)
                     else "~/.config/megacook/env")
    needs_keys = any(s["kind"] in ("set-env", "replace-env")
                     for s in plan.steps.values())
    if status_of("env.key_file") == "warn":
        plan.add(_T_KEYFILE, "chmod", safe_key_file,
                 f"chmod 600 {safe_key_file} (key file is readable by "
                 f"group/others)", "env.key_file", severity="warn")
    elif status_of("env.key_file") == "info" and needs_keys:
        names = ", ".join(sorted(template_names & {
            s["env_var"] for s in plan.steps.values() if "env_var" in s}))
        plan.add(_T_KEYFILE, "provision-env-file", safe_key_file,
                 f"create the key file {safe_key_file} from the provision "
                 f"env template (chmod 600)"
                 + (f"; it already has slots for: {names}" if names else ""),
                 "env.key_file", severity="warn")
    if status_of("env.dev_config") == "info":
        plan.add(_T_CONFIG, "manual", "MEGACOOK_DEV_CONFIG",
                 "note: MEGACOOK_DEV_CONFIG bypasses root-owned config "
                 "checks; unset it outside the user layout",
                 "env.dev_config", severity="info", optional=True)

    # -- no routable lane: enable a free provider if keys alone won't do it -
    if not routable and not needs_keys and not any(
            s["kind"] == "config-change" and s["_tier"] == _T_PROVIDER
            for s in plan.steps.values()):
        disabled_free = sorted(
            r["name"] for r in providers
            if isinstance(r.get("name"), str) and _PROVIDER_RE.fullmatch(r["name"])
            and r.get("enabled") is False and r.get("allowed") is not False
            and r.get("paid_blocked") is not True
            and r["name"] not in _NON_FREE_PROVIDERS)
        if disabled_free:
            name = disabled_free[0]
            plan.add(_T_PROVIDER, "config-change", f"providers.{name}.enabled",
                     f"set enabled = true under [providers.{name}] (free "
                     f"provider) and set its key env var",
                     "providers.routable", severity="fail", blocking=True,
                     config_change=f"[providers.{name}] enabled = true")
            entry = guide.get(name)
            if entry is not None:
                for var in filter(None, (entry.env, entry.account_env)):
                    _env_step(plan, guide, template_names, name, var,
                              "providers.routable", "fail")

    # -- services ----------------------------------------------------------
    seen_units = set()
    for row in services:
        unit = row.get("unit")
        if isinstance(unit, str) and unit in seen_units:
            plan.malformed += 1
            continue
        if isinstance(unit, str):
            seen_units.add(unit)
        if unit not in provision.UNITS and unit not in doctor.USER_SERVICE_UNITS:
            plan.malformed += 1
            continue
        check = f"service.{unit}"
        if row.get("installed") is not True:
            plan.add(_T_SERVICE, "provision-unit", unit,
                     f"provision {unit} with the installer (it writes the "
                     f"unit to ~/.config/systemd/user), then: systemctl "
                     f"--user enable --now {unit} (instruction only; this "
                     f"planner runs nothing)",
                     check, severity="info", optional=True, unit=unit)
        elif row.get("error"):
            plan.add(_T_SERVICE, "manual", unit,
                     f"check {unit} state by hand (systemctl --user status "
                     f"{unit}); doctor could not read enabled/active",
                     check, severity="warn", unit=unit)
        elif row.get("enabled") is not True or row.get("active") is not True:
            plan.add(_T_SERVICE, "provision-unit", unit,
                     f"enable and start the provisioned unit: systemctl "
                     f"--user enable --now {unit} (instruction only; this "
                     f"planner runs nothing)",
                     check, severity="warn", unit=unit)
    for name, row in sorted(checks.items()):
        if name.startswith("service.") and row["status"] == "warn":
            unit = name[len("service."):]
            if unit in provision.UNITS and not any(
                    s["target"] == unit for s in plan.steps.values()):
                plan.add(_T_SERVICE, "provision-unit", unit,
                         f"provision/enable {unit}: re-run the installer, "
                         f"then systemctl --user enable --now {unit}",
                         name, severity="warn", unit=unit)

    if status_of("gpu.nvidia") in ("warn", "info"):
        plan.add(_T_SERVICE, "manual", "gpu.nvidia",
                 "optional: no usable NVIDIA GPU is required (router is "
                 "cloud-only); install nvidia-smi/driver only if you want "
                 "local models", "gpu.nvidia",
                 severity=status_of("gpu.nvidia"), optional=True)

    # -- aggregates & unknowns ---------------------------------------------
    root_causes = bool(plan.steps)
    for name in ("providers.routable", "zero_cost.mode"):
        if status_of(name) in ("fail", "warn") and not root_causes \
                and not plan.blocked_reasons:
            plan.block(f"{name} reports {status_of(name)} but no root-cause "
                       f"finding maps to a concrete £0 step; inspect the "
                       f"doctor report by hand")
    for name, row in sorted(checks.items()):
        if row["status"] not in ("fail", "warn"):
            continue
        if name in _KNOWN_CHECKS:
            continue
        if name.startswith("service.") and name[len("service."):] in provision.UNITS:
            continue
        plan.block(f"unknown {row['status']} finding {name!r} has no mapped "
                   f"£0 fix")
    if plan.malformed:
        plan.block(f"{plan.malformed} malformed finding(s) in the doctor "
                   f"report; refusing to plan around data that cannot be "
                   f"trusted (values are never echoed)")

    steps = sorted(plan.steps.values(),
                   key=lambda s: (s["_tier"], s["kind"], s["target"]))
    optional = sorted(plan.optional.values(),
                      key=lambda s: (s["_tier"], s["kind"], s["target"]))
    if steps:
        steps.append({
            "id": "verify:doctor", "kind": "verify", "target": "doctor",
            "action": "re-run megacook doctor and confirm £0 mode READY "
                      "with no fail checks before starting workers",
            "checks": ["zero_cost.mode"], "severity": "info",
            "blocking": False, "cost": "£0", "_tier": _T_VERIFY})
    for ordered in (steps, optional):
        for index, step in enumerate(ordered, 1):
            step["order"] = index
            step["checks"] = sorted(set(step["checks"]))
            del step["_tier"]

    verdict = ("blocked" if plan.blocked_reasons
               else "fixable" if steps else "ready")
    return {
        "object": "megacook.doctor_fix",
        "verdict": verdict,
        "cost": "£0",
        "executes": False,
        "steps": steps,
        "optional_steps": optional,
        "excluded_paid": [plan.excluded_paid[k]
                          for k in sorted(plan.excluded_paid)],
        "blocked_reasons": sorted(plan.blocked_reasons),
        "counts": {
            "fail": sum(1 for c in checks.values() if c["status"] == "fail"),
            "warn": sum(1 for c in checks.values() if c["status"] == "warn"),
            "steps": len(steps),
            "optional_steps": len(optional),
        },
    }


def render_plan(plan: dict) -> str:
    """Human-readable plan.  Contains only whitelisted identifiers."""
    lines = [f"megacook doctor-fix: {plan['verdict'].upper()} "
             f"(£0 only; nothing is executed or installed)"]
    for reason in plan["blocked_reasons"]:
        lines.append(f"  blocked: {reason}")
    for step in plan["steps"]:
        lines.append(f"  {step['order']}. [{step['kind']}] {step['action']}")
    for step in plan["optional_steps"]:
        lines.append(f"  optional: [{step['kind']}] {step['action']}")
    for item in plan["excluded_paid"]:
        lines.append(f"  excluded (paid): {item['provider']} - {item['reason']}")
    if plan["verdict"] == "ready":
        lines.append("  no fixes needed")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="megacook doctor-fix",
        description="Ordered £0 fix plan for doctor findings. "
                    "Executes and installs nothing.")
    parser.add_argument("--config", help="config file to diagnose")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)
    plan = plan_fixes(config_file=args.config)
    print(json.dumps(plan, indent=2) if args.json else render_plan(plan))
    return {"ready": 0, "fixable": 2, "blocked": 1}[plan["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
