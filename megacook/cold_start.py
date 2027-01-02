"""Offline cold-start plan: the ordered bring-the-rig-up sequence.

Composes what already exists -- :mod:`megacook.config` validation and the
free-provider wall, :mod:`megacook.provision`'s unit list,
:mod:`megacook.local_models`' loopback lane, :mod:`megacook.resources`'
local-model sizing and the kill switch -- into one deterministic plan an
operator (or a future CLI) can read before starting anything:

1. config validates;
2. kill switch is off;
3. local models that fit the RAM budget;
4. free providers configured, by env-var *name* only;
5. systemd units in bring-up order (router before the units that are
   ``After=`` it, backup via its timer, alert as a template);
6. verify router health once started (described, not probed).

This module executes and starts nothing: no subprocess, no socket, no
service control, no writes.  The only filesystem touch is the kill-switch
existence check (fail-closed, via :func:`megacook.sendguard.kill_switch_active`)
and, for :func:`cold_start_plan_from_file`, a bounded read of the config.

Safety rules (fail closed):

- Missing/corrupt/invalid config blocks every step.  Validation error text
  is never echoed: it can quote operator input (e.g. a local endpoint URL
  carrying credentials), so reasons stay generic.
- Paid providers (``config.PAID_PROVIDERS``) and subscription routes
  (OpenCode Go: a flat subscription, however free its models look) are
  excluded even when enabled and keyed.  £0 means £0.
- Provider readiness is env-var presence only; values are never copied
  into the plan, so the plan is safe to log or paste.
- A local model whose size cannot be parsed from its id, or a RAM figure
  that is missing/invalid, blocks that model: fit must be verifiable.
- If the kill switch is on, every start step is blocked; provider/local
  assessment still runs so the operator sees the whole picture.
"""
from __future__ import annotations

import math
import os
import re
import stat
import tomllib
from pathlib import Path

from . import config as config_mod
from . import provision, resources
from .privacy import PRIVATE_VALUES, SYSTEM_KILL_SWITCH
from .sendguard import kill_switch_active

# Flat-subscription routes: not per-token paid, but not £0 either.
SUBSCRIPTION_PROVIDERS = frozenset({"opencode-go"})

MAX_CONFIG_BYTES = 1024 * 1024
# q4 weights + KV-cache/runtime headroom, per billion parameters (MiB).
_MB_PER_BPARAM = 700
# Share of RAM a local model may claim; the rest stays for router/workers/OS.
# Matches resources.local_model_plan's unified-memory fraction.
_RAM_USABLE_NUM, _RAM_USABLE_DEN = 65, 100
_MAX_RAM_MB = 16 * 1024 * 1024  # 16 TiB: beyond this the figure is lying
_PARAMS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*b(?![a-z])", re.IGNORECASE)

# Bring-up order for provision.UNITS.  Router first: autoscaler, selfbuild
# and heartbeat units are After=megacook-router.service.  backup.service is
# a oneshot the timer triggers; alert@ is a template instantiated on failure.
_UNIT_ORDER = (
    "megacook-router.service",
    "megacook-autoscaler.service",
    "megacook-selfbuild.service",
    "megacook-heartbeat.service",
    "megacook-backup.service",
    "megacook-backup.timer",
    "megacook-alert@.service",
)


def _step(step_id, status, reason, required=True, **detail):
    return {"id": step_id, "status": status, "reason": reason,
            "required": required, **detail}


def _ram_figure(value):
    """RAM in MiB as an int, or None when missing/untrustworthy."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and (not math.isfinite(value)
                                     or not value.is_integer()):
        return None
    value = int(value)
    return value if 0 < value <= _MAX_RAM_MB else None


def _model_params_b(model_id):
    """Parameter count (billions) parsed from a model id, or None."""
    matches = _PARAMS_RE.findall(model_id) if isinstance(model_id, str) else []
    if not matches:
        return None
    try:
        # Max, not last: MoE ids like qwen3-30b-a3b must size by total.
        params = max(float(m) for m in matches)
    except ValueError:
        return None
    return params if 0 < params <= 10000 else None


def _local_step(cfg, ram_mb, gpu):
    section = cfg.get("local_models") or {}
    if not section.get("enabled"):
        return _step("local-models", "skipped",
                     "local model lane not enabled in config", required=False,
                     fits=[], blocked_models=[])
    ram = _ram_figure(ram_mb)
    if ram is None:
        return _step("local-models", "blocked",
                     "RAM figure missing or invalid; local model fit "
                     "cannot be verified", fits=[], blocked_models=[])
    if gpu is not None and not isinstance(gpu, dict):
        return _step("local-models", "blocked",
                     "GPU figure invalid; local model fit cannot be verified",
                     fits=[], blocked_models=[])
    budget_mb = ram * _RAM_USABLE_NUM // _RAM_USABLE_DEN
    max_params = None
    if isinstance(gpu, dict) and gpu:
        try:
            sized = resources.local_model_plan(gpu, ram)
        except (ValueError, TypeError, OverflowError):
            return _step("local-models", "blocked",
                         "GPU figure invalid; local model fit cannot be "
                         "verified", fits=[], blocked_models=[])
        max_params = sized.get("max_params_b")
    fits, blocked = [], []
    for ep in section.get("endpoints") or []:
        for mid in ep.get("models") or []:
            params = _model_params_b(mid)
            if params is None:
                blocked.append({"id": mid, "endpoint": ep.get("url"),
                                "reason": "model size not parseable from id; "
                                          "fit cannot be verified"})
                continue
            est_mb = math.ceil(params * _MB_PER_BPARAM)
            if est_mb > budget_mb:
                blocked.append({"id": mid, "endpoint": ep.get("url"),
                                "params_b": params, "est_mb": est_mb,
                                "reason": f"needs ~{est_mb} MiB, over the "
                                          f"{budget_mb} MiB RAM budget "
                                          f"(65% of {ram} MiB)"})
            elif max_params is not None and params > max_params:
                blocked.append({"id": mid, "endpoint": ep.get("url"),
                                "params_b": params, "est_mb": est_mb,
                                "reason": f"{params}B exceeds the "
                                          f"{max_params}B GPU tier"})
            else:
                fits.append({"id": mid, "endpoint": ep.get("url"),
                             "provider": ep.get("provider"),
                             "params_b": params, "est_mb": est_mb})
    if fits:
        return _step("local-models", "ready",
                     f"{len(fits)} local model(s) fit the {budget_mb} MiB "
                     f"RAM budget", fits=fits, blocked_models=blocked,
                     ram_mb=ram, budget_mb=budget_mb)
    return _step("local-models", "blocked",
                 "local lane enabled but no configured model fits",
                 fits=fits, blocked_models=blocked,
                 ram_mb=ram, budget_mb=budget_mb)


def _providers_step(cfg, env, local_ready):
    ready, blocked, excluded = [], [], []
    env_ok = isinstance(env, dict)
    for name in sorted(cfg.get("providers") or {}):
        spec = cfg["providers"][name]
        if not isinstance(spec, dict):
            excluded.append({"name": name, "reason": "invalid provider stanza"})
            continue
        if name in config_mod.PAID_PROVIDERS:
            excluded.append({"name": name,
                             "reason": "paid provider; refused by the £0 wall"})
            continue
        if name in SUBSCRIPTION_PROVIDERS:
            excluded.append({"name": name,
                             "reason": "subscription route; excluded from "
                                       "the £0 cold-start plan"})
            continue
        if spec.get("local_models") is True:
            excluded.append({"name": name,
                             "reason": "local lane; see local-models step"})
            continue
        if not spec.get("enabled", True):
            excluded.append({"name": name, "reason": "disabled in config"})
            continue
        models = [m["id"] for m in spec.get("models") or []
                  if isinstance(m, dict) and m.get("enabled", True)
                  and isinstance(m.get("id"), str)]
        if not models:
            blocked.append({"name": name, "models": [],
                            "env_vars_present": [], "env_vars_missing": [],
                            "reason": "no enabled models"})
            continue
        if spec.get("anonymous") is True:
            ready.append({"name": name, "models": models,
                          "env_vars_present": [], "env_vars_missing": [],
                          "reason": "anonymous/keyless lane"})
            continue
        names = [spec[k] for k in ("api_key_env", "account_id_env")
                 if isinstance(spec.get(k), str)
                 and config_mod.ENV_NAME.fullmatch(spec[k])]
        if not names:
            blocked.append({"name": name, "models": models,
                            "env_vars_present": [], "env_vars_missing": [],
                            "reason": "no valid env-var name configured"})
            continue
        present = [n for n in names
                   if env_ok and isinstance(env.get(n), str)
                   and env[n].strip()]
        missing = [n for n in names if n not in present]
        entry = {"name": name, "models": models,
                 "env_vars_present": present, "env_vars_missing": missing}
        if missing:
            entry["reason"] = ("env var(s) not set: " + ", ".join(missing)
                               if env_ok else "environment not readable")
            blocked.append(entry)
        else:
            entry["reason"] = ("configured (env-var names only; values "
                               "never read into the plan)")
            ready.append(entry)
    required = not local_ready
    if ready:
        return _step("providers", "ready",
                     f"{len(ready)} free provider(s) configured",
                     required=required, ready=ready, blocked=blocked,
                     excluded=excluded)
    reason = ("no free provider configured and no local model fits; "
              "the rig would have no route" if required else
              "no free provider configured; local lane covers routing")
    return _step("providers", "blocked", reason, required=required,
                 ready=ready, blocked=blocked, excluded=excluded)


def _unit_steps(cfg, installed_units, start_blocked_reason, env=None):
    if installed_units is None:
        installed, invalid = None, False
    elif isinstance(installed_units, (str, bytes)):
        installed, invalid = None, True
    else:
        try:
            items = list(installed_units)
        except TypeError:
            items, invalid = [], True
        else:
            invalid = any(not isinstance(u, str) for u in items)
        installed = set(items) if not invalid else None
    heartbeat_on = bool((cfg.get("heartbeat") or {}).get("enabled"))
    known = [u for u in _UNIT_ORDER if u in provision.UNITS]
    unknown = [u for u in provision.UNITS if u not in _UNIT_ORDER]
    steps = []
    for unit in known + unknown:
        if unit == "megacook-heartbeat.service" and heartbeat_on:
            secret_env = (cfg.get("heartbeat") or {}).get("secret_env")
            if isinstance(secret_env, str) and secret_env and not (
                    isinstance(env, dict)
                    and isinstance(env.get(secret_env), str)
                    and env[secret_env].strip()):
                steps.append(_step(f"unit:{unit}", "blocked",
                                   f"heartbeat secret env var not set: "
                                   f"{secret_env} (name only)"))
                continue
        if unit == "megacook-heartbeat.service" and not heartbeat_on:
            steps.append(_step(f"unit:{unit}", "skipped",
                               "heartbeat disabled in config (single machine)",
                               required=False))
            continue
        if unit == "megacook-backup.service":
            steps.append(_step(f"unit:{unit}", "skipped",
                               "oneshot triggered by megacook-backup.timer; "
                               "not started directly", required=False))
            continue
        if unit == "megacook-alert@.service":
            steps.append(_step(f"unit:{unit}", "skipped",
                               "template unit instantiated on failure; "
                               "not started directly", required=False))
            continue
        if invalid:
            steps.append(_step(f"unit:{unit}", "blocked",
                               "installed_units figure invalid; unit "
                               "presence cannot be verified"))
        elif installed is not None and unit not in installed:
            steps.append(_step(f"unit:{unit}", "blocked",
                               "unit not installed (absent from "
                               "installed_units)"))
        elif start_blocked_reason:
            steps.append(_step(f"unit:{unit}", "blocked",
                               start_blocked_reason))
        else:
            note = ("present in installed_units" if installed is not None
                    else "assumed installed; offline plan does not probe "
                         "systemd (pass installed_units to verify)")
            steps.append(_step(f"unit:{unit}", "ready",
                               f"start after earlier steps; {note}"))
    return steps


def _blocked_plan(reason):
    ids = (["config", "kill-switch", "local-models", "providers"]
           + [f"unit:{u}" for u in _UNIT_ORDER if u in provision.UNITS]
           + ["verify-health"])
    steps = [_step("config", "blocked", reason)]
    steps += [_step(i, "blocked", "blocked: config not usable")
              for i in ids[1:]]
    return {"ok": False, "executes": False, "steps": steps}


def cold_start_plan(cfg, *, env=None, ram_mb=None, gpu=None,
                    installed_units=None, kill_switch_on=None) -> dict:
    """Ordered cold-start plan for ``cfg``; executes/starts nothing.

    ``env`` maps env-var names to values (presence only is used; values
    never enter the plan).  ``env=None`` reads the process environment
    plus the env file, like ``resources.detect_keys``.  ``ram_mb``/``gpu``
    size the local lane (``gpu`` as from ``resources.probe_gpu``).
    ``installed_units=None`` means unit presence is unverified, not absent.
    ``kill_switch_on`` overrides the on-disk/env kill-switch check.
    Corrupt/missing config fails closed: every step blocked, no exception.
    """
    if not isinstance(cfg, dict):
        return _blocked_plan("config missing or not a table")
    try:
        cfg = config_mod.validate(cfg)
    except Exception:  # noqa: BLE001 - any validation failure fails closed
        return _blocked_plan("config invalid (details withheld: they may "
                             "quote operator input)")
    if env is None:
        try:
            env = config_mod.env_with_file()
        except Exception:  # noqa: BLE001 - unreadable env = no keys present
            env = {}
    steps = [_step("config", "ready", "config validates against the "
                                      "free-only wall")]
    kill_path = (cfg.get("security") or {}).get("kill_switch_path")
    if kill_switch_on is None:
        flag = env.get("MEGACOOK_KILL_SWITCH") if isinstance(env, dict) else None
        kill_switch_on = bool(
            (isinstance(flag, str) and flag.strip().lower() in PRIVATE_VALUES)
            or kill_switch_active(kill_path)
            or kill_switch_active(SYSTEM_KILL_SWITCH))
    if kill_switch_on:
        steps.append(_step("kill-switch", "blocked",
                           "kill switch is engaged; do not start anything "
                           "until the operator clears it",
                           kill_switch_path=kill_path))
        start_blocked = "blocked: kill switch engaged"
    else:
        steps.append(_step("kill-switch", "ready",
                           "kill switch off (env flag, configured path and "
                           "system path all clear)",
                           kill_switch_path=kill_path))
        start_blocked = None
    local = _local_step(cfg, ram_mb, gpu)
    steps.append(local)
    steps.append(_providers_step(cfg, env, local["status"] == "ready"))
    steps.extend(_unit_steps(cfg, installed_units, start_blocked, env))
    port = (cfg.get("server") or {}).get("port")
    earlier_blocked = any(s["required"] and s["status"] == "blocked"
                          for s in steps)
    steps.append(_step(
        "verify-health",
        "blocked" if earlier_blocked else "ready",
        ("blocked: an earlier required step is blocked" if earlier_blocked
         else f"after starting, health.check_router must report ok with "
              f"free_only=true on 127.0.0.1:{port}; this plan does not "
              f"probe it")))
    ok = not any(s["required"] and s["status"] == "blocked" for s in steps)
    return {"ok": ok, "executes": False, "steps": steps}


def cold_start_plan_from_file(path, **kwargs) -> dict:
    """Cold-start plan from a config file; missing/corrupt fails closed.

    Bounded regular-file read only; file contents and parse errors are
    never echoed into the plan.
    """
    if path is None:
        return _blocked_plan("config file missing (no path given)")
    try:
        p = Path(path).expanduser()
        st = os.lstat(p)
    except (OSError, RuntimeError, ValueError, TypeError):
        return _blocked_plan("config file missing or unreadable")
    if not stat.S_ISREG(st.st_mode):
        return _blocked_plan("config file is not a regular file")
    if st.st_size > MAX_CONFIG_BYTES:
        return _blocked_plan("config file too large to trust")
    try:
        with p.open("rb") as fh:
            raw = fh.read(MAX_CONFIG_BYTES + 1)
    except OSError:
        return _blocked_plan("config file missing or unreadable")
    if len(raw) > MAX_CONFIG_BYTES:
        return _blocked_plan("config file too large to trust")
    try:
        cfg = tomllib.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, RecursionError):
        return _blocked_plan("config file corrupt (not valid TOML; "
                             "contents withheld)")
    return cold_start_plan(cfg, **kwargs)


def format_plan(plan) -> str:
    """Human-readable plan.  Safe to log: env-var names only, no values."""
    if not isinstance(plan, dict):
        return "cold-start plan (offline: executes and starts nothing; ok=False)\n[blocked] config: no plan\n"
    lines = ["cold-start plan (offline: executes and starts nothing; "
             f"ok={bool(plan.get('ok'))})"]
    for s in plan.get("steps") or []:
        req = "" if s.get("required") else " (optional)"
        lines.append(f"[{s.get('status')}] {s.get('id')}{req}: {s.get('reason')}")
        for m in s.get("fits") or []:
            lines.append(f"    fits: {m['id']} at {m['endpoint']} "
                         f"(~{m['est_mb']} MiB)")
        for m in s.get("blocked_models") or []:
            lines.append(f"    blocked model: {m['id']}: {m['reason']}")
        for label in ("ready", "blocked", "excluded"):
            for p in s.get(label) or []:
                names = p.get("env_vars_present") or p.get("env_vars_missing") or []
                suffix = f" [{', '.join(names)}]" if names else ""
                lines.append(f"    {label}: {p['name']}{suffix}: {p['reason']}")
    return "\n".join(lines) + "\n"
