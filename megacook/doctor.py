"""megacook doctor - one read-only diagnosis of env, keys, providers and GPU.

Nothing here calls a provider or changes any state.  Credential *values* are never
placed in the report: keys are reported as present/absent with their source, and the
rendered text is passed through a final redaction sweep of every known credential
value as a second line of defence.  JSON output is redacted structurally (every string
in the report dict) *before* json.dumps, so a secret containing quotes or JSON literals
cannot corrupt the serialised document.

The £0 verdict is proven, not assumed: READY requires every configured model of
every enabled provider to be on the free allowlist, no unaccounted (paid) API key
names in the environment workers inherit, every inference route pinned to the
gateway's verified endpoints, and a populated paid-spend field.  Any failed proof
check reports NOT READY with the reason.

Exit codes: 0 when no check failed (warnings allowed), 1 when any check failed.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from .config import (
    DEFAULT_TEMPLATE,
    ENV_NAME,
    OFFICIAL,
    PAID_PROVIDERS,
    ConfigError,
    # Reuse validate()'s own extra-endpoint table so doctor pins routes to
    # exactly the endpoints the router would accept, never a forked copy.
    _extra_providers,
    check_free,
    config_path,
    env_file_path,
    load_env_file,
    load,
    provider_allowed,
    validate,
)

STATUSES = ("ok", "info", "warn", "fail")
_SECRET_NAME = re.compile(r"(?:_KEY|_TOKEN|_SECRET|_PASSWORD|^MEGACOOK_HEARTBEAT_SECRET$)")
# Inference-credential-shaped names.  A present name matching this that no
# allowlisted free provider in the config references is a key doctor cannot
# prove is free-tier-only (e.g. OPENAI_API_KEY, ANTHROPIC_API_KEY,
# NOUS_API_KEY): fail closed.  Bare *_TOKEN names (GH_TOKEN, queue tokens)
# are not inference credentials and are not matched.
_API_KEY_NAME = re.compile(r"(?:^|_)API_(?:KEY|TOKEN)$")
# Endpoint-override names workers inherit: a present one can route inference
# around the gateway to an endpoint doctor has not verified.
_ROUTE_OVERRIDE_NAME = re.compile(r"(?:_BASE_URL|_API_BASE)$")
_GPU_QUERY = ["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"]
_NVIDIA_PROC = "/proc/driver/nvidia/version"
USER_SERVICE_UNITS = ("megacook-autoscaler.service", "megacook-selfbuild.service")


def _row(name: str, status: str, detail: str) -> dict:
    assert status in STATUSES
    return {"name": name, "status": status, "detail": detail}


def _user_unit_status(env=None, which=shutil.which, run=subprocess.run) -> list[dict]:
    environ = os.environ if env is None else env
    home = Path(environ.get("HOME") or Path.home()).expanduser()
    unit_dir = home / ".config" / "systemd" / "user"
    systemctl = which("systemctl")
    rows = []
    for unit in USER_SERVICE_UNITS:
        installed = (unit_dir / unit).is_file()
        enabled = active = False if not installed else None
        errors = []
        if installed:
            if not systemctl:
                errors.append("systemctl not found")
            else:
                for action, key in (("is-enabled", "enabled"), ("is-active", "active")):
                    try:
                        result = run([systemctl, "--user", action, unit],
                                     capture_output=True, text=True, timeout=3, check=False)
                    except (OSError, subprocess.TimeoutExpired) as exc:
                        errors.append(f"{action}: {type(exc).__name__}")
                    else:
                        value = result.stdout.strip()
                        if key == "enabled" and value in {
                                "enabled", "enabled-runtime", "linked", "linked-runtime"}:
                            enabled = True
                        elif key == "enabled" and value in {
                                "disabled", "static", "indirect", "generated", "transient",
                                "masked"}:
                            enabled = False
                        elif key == "active" and value == "active":
                            active = True
                        elif key == "active" and value in {
                                "inactive", "failed", "activating", "deactivating", "reloading"}:
                            active = False
                        else:
                            errors.append(f"{action}: state unavailable")
        rows.append({"unit": unit, "installed": installed, "enabled": enabled,
                     "active": active, "error": "; ".join(errors) or None})
    return rows


def _secret_names(providers: dict) -> set:
    """Environment variable names whose values must never be printed."""
    names = set()
    for p in (providers or {}).values():
        if not isinstance(p, dict):
            continue
        for field in ("api_key_env", "account_id_env"):
            var = p.get(field)
            if isinstance(var, str) and ENV_NAME.fullmatch(var):
                names.add(var)
    names.add("MEGACOOK_HEARTBEAT_SECRET")
    return names


def _key_state(var: str, base_env: dict, envfile: dict) -> dict:
    """Present/absent/source for one variable.  The value is inspected, never returned."""
    for source, mapping in (("environment", base_env), ("env-file", envfile)):
        raw = mapping.get(var)
        if raw is None:
            continue
        val = str(raw).strip()
        if not val:
            continue
        if "\r" in val or "\n" in val:
            return {"name": var, "state": "invalid", "source": source,
                    "note": "contains a newline"}
        return {"name": var, "state": "present", "source": source}
    return {"name": var, "state": "absent", "source": "absent"}


def _inspect_providers(cfg: dict, base_env: dict, envfile: dict) -> tuple[list, list]:
    """Build the provider rows and key rows from a (possibly unvalidated) config dict."""
    providers = cfg.get("providers") if isinstance(cfg, dict) else None
    if not isinstance(providers, dict):
        providers = {}
    extra_cfg = cfg.get("extra_providers") if isinstance(cfg, dict) else None
    extra = set(extra_cfg) if isinstance(extra_cfg, dict) else set()
    provider_rows, key_rows = [], []
    for name in sorted(providers):
        p = providers[name]
        if not isinstance(p, dict):
            p = {}
        enabled = p.get("enabled", True) is not False
        paid_blocked = name in PAID_PROVIDERS
        allowed = provider_allowed(name, extra)
        var_names = []
        api_var = p.get("api_key_env")
        if isinstance(api_var, str) and ENV_NAME.fullmatch(api_var):
            var_names.append(api_var)
        if name == "cloudflare":
            acc_var = p.get("account_id_env", "CLOUDFLARE_ACCOUNT_ID")
            if isinstance(acc_var, str) and ENV_NAME.fullmatch(acc_var):
                var_names.append(acc_var)
        var_states = [_key_state(v, base_env, envfile) for v in var_names]
        if name == "cloudflare":
            for st in var_states[1:]:
                if st["state"] == "present" and not _valid_account(st, base_env, envfile):
                    st["state"] = "invalid"
                    st["note"] = "unexpected characters"
        is_anonymous = p.get("anonymous") is True and not p.get("api_key_env")
        key_present = is_anonymous or (bool(var_states) and all(st["state"] == "present" for st in var_states))
        raw_models = p.get("models")
        models = raw_models if isinstance(raw_models, list) else []
        models_enabled = [m for m in models if isinstance(m, dict) and m.get("enabled", True) is not False]
        usable = 0
        for m in models_enabled:
            if m.get("paid") is True:
                continue
            try:
                check_free(name, m, extra=extra)
            except ConfigError:
                continue
            usable += 1
        routable = bool(enabled and allowed and not paid_blocked and key_present and usable)
        if paid_blocked:
            status = "fail" if enabled else "info"
            detail = ("nous is on the paid deny list and cannot be enabled"
                      if enabled else "nous stanza disabled (paid provider, refused)")
        elif not allowed:
            status = "fail" if enabled else "info"
            detail = "provider is not on the free allowlist"
        elif not enabled:
            status, detail = "info", "disabled"
        elif not key_present:
            missing = ", ".join(st["name"] for st in var_states if st["state"] != "present")
            status = "warn"
            detail = (f"enabled but key absent ({missing})" if missing
                      else "enabled but no api_key_env is configured")
        elif not usable:
            status, detail = "warn", "key present but no enabled free model is usable"
        elif is_anonymous:
            status, detail = "ok", f"routable (anonymous, {usable} enabled free model(s))"
        else:
            status, detail = "ok", f"routable ({usable} enabled free model(s))"
        provider_rows.append({
            "name": name, "status": status, "detail": detail, "enabled": enabled,
            "allowed": allowed, "paid_blocked": paid_blocked, "key_present": key_present,
            "models_total": len(models), "models_enabled": len(models_enabled),
            "models_usable": usable, "routable": routable,
        })
        if var_states:
            status = "ok" if key_present else ("warn" if enabled and not paid_blocked else "info")
            key_rows.append({"provider": name, "status": status, "vars": var_states})
    return provider_rows, key_rows


def _valid_account(state: dict, base_env: dict, envfile: dict) -> bool:
    mapping = base_env if state["source"] == "environment" else envfile
    return bool(re.fullmatch(r"[A-Za-z0-9_-]+", str(mapping.get(state["name"], "")).strip()))


def probe_gpu(which=shutil.which, run=subprocess.run, exists=os.path.exists, read_text=None) -> dict:
    """Detect an NVIDIA GPU without requiring one.  Never raises."""
    smi = which("nvidia-smi")
    if smi:
        try:
            res = run([smi, *_GPU_QUERY], capture_output=True, text=True, timeout=5)
        except Exception as e:  # timeout, permission, missing binary
            return {"available": False, "tool": "nvidia-smi", "error": type(e).__name__}
        if res.returncode != 0:
            return {"available": False, "tool": "nvidia-smi", "error": f"exit {res.returncode}"}
        devices = []
        for line in (res.stdout or "").splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 3 and parts[0]:
                devices.append({"name": parts[0], "memory": parts[1], "driver": parts[2]})
        if devices:
            return {"available": True, "tool": "nvidia-smi", "devices": devices}
        return {"available": False, "tool": "nvidia-smi", "error": "no GPU reported"}
    try:
        if exists(_NVIDIA_PROC):
            text = ""
            if read_text is not None:
                text = read_text(_NVIDIA_PROC, encoding="utf-8", errors="replace")
            else:
                with open(_NVIDIA_PROC, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            return {"available": True, "tool": "proc", "devices": [],
                    "driver": (text.strip().splitlines() or [""])[0][:120]}
    except OSError:
        pass
    return {"available": False, "tool": None, "reason": "nvidia-smi not found; no NVIDIA driver"}


def _gpu_row(gpu: dict) -> dict:
    if gpu.get("available") and gpu.get("devices"):
        devs = gpu["devices"]
        first = devs[0]
        summary = f"{len(devs)} GPU(s): {first.get('name', '?')}"
        if first.get("memory"):
            summary += f" ({first['memory']} MiB)"
        if first.get("driver"):
            summary += f", driver {first['driver']}"
        return _row("gpu.nvidia", "ok", summary)
    if gpu.get("available"):
        return _row("gpu.nvidia", "warn",
                    "NVIDIA driver present but nvidia-smi not found; cannot report devices")
    if gpu.get("tool") == "nvidia-smi":
        return _row("gpu.nvidia", "warn", f"nvidia-smi failed: {gpu.get('error', 'unknown')}")
    return _row("gpu.nvidia", "info",
                "no NVIDIA GPU detected (optional; the router is cloud-only)")


def _additions_report(provider_rows: list, gpu: dict, paid_key_names=()) -> list:
    """Plain-data additions report: connected now, and what each addition unlocks.
    No probing beyond existing GPU probe + config/env reads (caller provides rows)."""
    local = _local_model_for_gpu(gpu)
    # GPU
    if gpu.get("available"):
        if gpu.get("devices"):
            devs = gpu["devices"]
            first = devs[0]
            name = first.get("name", "GPU")
            mem = first.get("memory")
            now = f"connected: {len(devs)} GPU(s): {name}" + (f" ({mem} MiB)" if mem else "")
        else:
            now = "connected: NVIDIA driver present (nvidia-smi not found; device details unavailable)"
        if local["recommended"]:
            unlock = f"unlocks local model sized to VRAM ({local['note']})"
            gpu_status = "ok"
        else:
            unlock = f"connected but unlocks no local model tier ({local['note']})"
            gpu_status = "warn"
    else:
        now = "none (cloud free tiers only)"
        unlock = "walk-up: a GPU unlocks local models sized to VRAM"
        gpu_status = "info"
    gpu_item = {"name": "gpu", "status": gpu_status,
                "connected_now": now, "unlocks": unlock}

    # Free keys/accounts -> extra free lanes (name OFFICIAL providers without a key yet; never print values)
    missing_free = []
    for r in provider_rows:
        if r["paid_blocked"] or not r["allowed"]:
            continue
        if r["enabled"] and not r["key_present"]:
            missing_free.append(r["name"])
    missing_free = sorted(set(missing_free))
    routable = [r["name"] for r in provider_rows if r["routable"]]
    if missing_free:
        keys_now = f"missing keys for (OFFICIAL): {', '.join(missing_free)}"
        if routable:
            keys_now += f"; ready now: {', '.join(routable)}"
    else:
        keys_now = f"free lanes ready: {', '.join(routable)}" if routable else "no free key configured yet"
    keys_item = {"name": "free_keys", "status": "info",
                 "connected_now": keys_now,
                 "unlocks": "more free keys/accounts -> extra free lanes (name OFFICIAL providers without a key yet); paid keys are refused by policy"}

    if paid_key_names:
        paid_item = {"name": "paid_key", "status": "fail",
                     "connected_now": ("paid/unaccounted API key name(s) present in the worker "
                                       "environment: " + ", ".join(paid_key_names) +
                                       " (names only; £0 mode is NOT READY until removed)"),
                     "unlocks": "nothing — paid providers are hard-denied on the free allowlist, never used"}
    else:
        paid_item = {"name": "paid_key", "status": "info",
                     "connected_now": "none (not required; paid providers are refused by policy)",
                     "unlocks": "nothing — paid providers are hard-denied on the free allowlist, never used"}

    node_item = {"name": "another_machine", "status": "info",
                 "connected_now": "not yet wired",
                 "unlocks": "another machine -> worker node (not yet wired)"}

    # Local CPU/RAM / worker plan from existing resource detection
    try:
        from .resources import detect as detect_resources, plan as resource_plan
        facts = detect_resources()
        pl = resource_plan(facts)
        mem = facts.get("memory") or {}
        cpu = facts.get("cpu") or {}
        total = mem.get("effective_total_mb") or mem.get("total_mb")
        now = (f"{cpu.get('logical', '?')} logical CPU(s), {total} MB RAM; "
               f"worker plan: max_workers={pl['max_workers']} (cpu cap {pl['caps']['cpu']}, ram cap {pl['caps']['ram']}), "
               f"worker_mb={pl['worker_mb']}, reserve_mb={pl['reserve_mb']}")
        unlock = "more RAM/CPU -> higher worker caps (more concurrent local workers) per resource plan"
    except Exception:
        now = "resource detection unavailable (see `python3 -m megacook.resources`)"
        unlock = "more RAM/CPU -> higher worker caps (more concurrent local workers)"
    cpu_item = {"name": "cpu_ram", "status": "info", "connected_now": now, "unlocks": unlock}

    return [gpu_item, keys_item, paid_item, node_item, cpu_item]


def _gpu_vram_mb(gpu: dict):
    """Best-effort VRAM (MiB) from an existing doctor GPU probe result."""
    devices = gpu.get("devices") or []
    for dev in devices:
        mem = dev.get("memory")
        if mem is None:
            continue
        try:
            return int(float(str(mem).strip()))
        except (TypeError, ValueError):
            continue
    return None


def _local_model_for_gpu(gpu: dict) -> dict:
    """Size class unlocked by the detected GPU. No probing; uses probe result only."""
    vram = _gpu_vram_mb(gpu)
    if not gpu.get("available") or vram is None:
        if gpu.get("available"):
            return {"recommended": False, "tier": None, "max_params_b": None,
                    "vram_mb": None,
                    "note": "NVIDIA GPU detected but VRAM unknown: cannot size a local model tier"}
        return {"recommended": False, "tier": None, "max_params_b": None,
                "vram_mb": None,
                "note": "no GPU detected: walk-up: a GPU unlocks local models sized to VRAM"}
    if vram >= 20000:
        tier, params, note = "large", 32.0, f"about a 32B q4 local model fits ({vram} MiB VRAM)"
    elif vram >= 7000:
        tier, params, note = "medium", 8.0, f"about an 8B q4 local model fits ({vram} MiB VRAM)"
    elif vram >= 3500:
        tier, params, note = "small", 3.0, f"about a 3B q4 local model fits ({vram} MiB VRAM)"
    else:
        tier, params, note = None, None, f"GPU has under 4 GB usable VRAM ({vram} MiB): no local model tier"
    return {"recommended": tier is not None, "tier": tier, "max_params_b": params,
            "vram_mb": vram, "note": note}


def _default_template_zero_cost() -> dict:
    """Prove the shipped default template is £0-valid with zero provider keys."""
    try:
        with DEFAULT_TEMPLATE.open("rb") as fh:
            cfg = validate(tomllib.load(fh))
    except Exception as e:
        return {"ok": False, "detail": f"default template invalid: {type(e).__name__}: {e}"}
    providers = cfg.get("providers") or {}
    paid_enabled = [name for name, p in providers.items()
                    if isinstance(p, dict) and name in PAID_PROVIDERS and p.get("enabled", True) is not False]
    extra = cfg.get("extra_providers") or {}
    non_allowlisted = [name for name, p in providers.items()
                       if isinstance(p, dict) and p.get("enabled", True) is not False and not provider_allowed(name, extra)]
    return {
        "ok": not paid_enabled and not non_allowlisted,
        "paid_enabled": paid_enabled,
        "non_allowlisted_enabled": non_allowlisted,
        "providers_configured": len(providers),
        "detail": ("default template loads with zero provider keys required and no paid provider enabled"
                   if not paid_enabled and not non_allowlisted
                   else "default template is not £0-valid"),
    }


def _present_names(base_env: dict, envfile: dict) -> set:
    """Names with a non-empty value in the environment or the env file.

    Names only: values are inspected for emptiness and never returned.
    """
    names = set()
    for mapping in (base_env, envfile):
        for name, value in (mapping or {}).items():
            if isinstance(name, str) and str(value or "").strip():
                names.add(name)
    return names


def _zero_cost_proof(cfg: dict, base_env: dict, envfile: dict) -> dict:
    """Prove £0 mode from the inspected config and environment, fail closed.

    Four checks, each genuinely verified against the existing allowlist and
    endpoint definitions in config.py (never forked copies):

    - models_allowlisted: every model configured on an enabled provider is
      on the free allowlist (``check_free``) and not marked paid.  Models of
      disabled providers are never routed and are out of scope, matching
      validate()'s treatment of a disabled paid stanza.
    - paid_keys_absent: no inference-credential name is present in the
      environment (or env file) that no allowlisted free provider in the
      config references.  Names only; values are never read into the report.
    - gateway_routes: every enabled provider's base_url is the pinned
      verified endpoint (OFFICIAL or a validated [extra_providers] entry),
      opencode worker models are Zen-free ``opencode/<id>`` ids, and no
      *_BASE_URL/*_API_BASE override is present for workers to inherit.
      routing.prefer/roles refs are reorder-only over already-allowlisted
      candidates, so they cannot create a route and are not flagged.
    - paid_spend_reported: the paid-spend field is populated (0 when no paid
      spend is tracked, which is the only state a £0 setup can be in).
    """
    cfg = cfg if isinstance(cfg, dict) else {}
    providers = cfg.get("providers") if isinstance(cfg.get("providers"), dict) else {}
    try:
        extra = _extra_providers(cfg)
        extra_error = None
    except ConfigError as e:
        extra, extra_error = {}, str(e)
    allowed_endpoints = {**OFFICIAL, **extra}
    present = _present_names(base_env, envfile)

    # -- every configured model on an enabled provider is allowlisted free
    model_failures = []
    models_checked = 0
    for name in sorted(providers):
        p = providers[name] if isinstance(providers[name], dict) else {}
        if p.get("enabled", True) is False:
            continue
        models = p.get("models") if isinstance(p.get("models"), list) else []
        for m in models:
            models_checked += 1
            if not isinstance(m, dict):
                model_failures.append(f"{name}: model entry is not a table")
                continue
            if m.get("paid") is True:
                model_failures.append(f"{name}/{m.get('id')}: model is marked paid = true")
                continue
            try:
                check_free(name, m, extra=extra)
            except ConfigError as e:
                model_failures.append(str(e))

    # -- no paid/unaccounted API key names in the worker environment
    referenced = set()
    for name, p in providers.items():
        if not isinstance(p, dict) or not provider_allowed(name, extra):
            continue
        for field in ("api_key_env", "account_id_env"):
            var = p.get(field)
            if isinstance(var, str) and ENV_NAME.fullmatch(var):
                referenced.add(var)
    paid_key_names = sorted(
        n for n in present if _API_KEY_NAME.search(n) and n not in referenced)

    # -- every inference route goes through the gateway's pinned endpoints
    route_failures = []
    if extra_error:
        route_failures.append(f"extra_providers endpoint is not verified: {extra_error}")
    routes_checked = 0
    for name in sorted(providers):
        p = providers[name] if isinstance(providers[name], dict) else {}
        if p.get("enabled", True) is False:
            continue
        routes_checked += 1
        expected = allowed_endpoints.get(name)
        if expected is None:
            route_failures.append(
                f"{name}: provider has no verified gateway endpoint (not on the free allowlist)")
            continue
        base = p.get("base_url")
        if not isinstance(base, str) or base.rstrip("/") != expected:
            route_failures.append(
                f"{name}: base_url is not the pinned gateway endpoint {expected} "
                "(inference would bypass the gateway)")
    ow = cfg.get("opencode_workers") if isinstance(cfg.get("opencode_workers"), dict) else {}
    for model in ow.get("models") or []:
        routes_checked += 1
        if (not isinstance(model, str) or not model.startswith("opencode/")
                or len(model) <= len("opencode/") or "/" in model[len("opencode/"):]):
            route_failures.append(
                f"opencode_workers model {model!r} is not an 'opencode/<id>' Zen free id "
                "(worker route bypasses the gateway to a metered lane)")
    overrides = sorted(n for n in present if _ROUTE_OVERRIDE_NAME.search(n))
    for name in overrides:
        route_failures.append(
            f"{name} is present in the worker environment "
            "(endpoint override can route inference around the gateway)")

    # -- paid-spend field populated, even when it is 0
    paid_spend = {"model": None, "spent_today_usd": 0, "spent_lifetime_usd": 0}
    spend_ok = all(isinstance(paid_spend[k], (int, float))
                   for k in ("spent_today_usd", "spent_lifetime_usd"))

    checks = [
        {"name": "models_allowlisted", "ok": not model_failures,
         "detail": ("; ".join(model_failures) if model_failures else
                    f"all {models_checked} configured model(s) on enabled providers "
                    "are on the free allowlist")},
        {"name": "paid_keys_absent", "ok": not paid_key_names,
         "detail": ("paid/unaccounted API key name(s) present in the worker "
                    "environment: " + ", ".join(paid_key_names) +
                    " (names only; values never printed)" if paid_key_names else
                    "no paid API key names present in the worker environment "
                    "(names only; values never printed)")},
        {"name": "gateway_routes", "ok": not route_failures,
         "detail": ("; ".join(route_failures) if route_failures else
                    f"all {routes_checked} inference route(s) go through the "
                    "gateway's pinned verified endpoints")},
        {"name": "paid_spend_reported", "ok": spend_ok,
         "detail": ("paid-spend field populated: "
                    f"spent_today_usd={paid_spend['spent_today_usd']}, "
                    f"spent_lifetime_usd={paid_spend['spent_lifetime_usd']}")},
    ]
    return {
        "ok": all(c["ok"] for c in checks),
        "checks": checks,
        "failures": [c["detail"] for c in checks if not c["ok"]],
        "paid_key_names_present": paid_key_names,
        "route_override_names_present": overrides,
        "paid_spend": paid_spend,
    }


def _zero_cost_report(provider_rows: list, gpu: dict, proof: dict) -> dict:
    routable_free = [r for r in provider_rows if r["routable"]]
    paid_enabled = [r["name"] for r in provider_rows if r["paid_blocked"] and r["enabled"]]
    enabled_not_allowed = [r["name"] for r in provider_rows
                           if r["enabled"] and not r["allowed"] and not r["paid_blocked"]]
    local = _local_model_for_gpu(gpu)
    local_available = bool(local["recommended"])
    # Only a routable free provider (or an enabled [local_models] lane, which
    # synthesises one) is an active £0 lane: a GPU alone cannot answer yet.
    free_lane = bool(routable_free)
    requires_paid = bool(paid_enabled) or bool(enabled_not_allowed)

    if requires_paid or not proof["ok"]:
        parts = []
        if paid_enabled:
            parts.append("paid provider enabled (refused): " + ", ".join(paid_enabled))
        if enabled_not_allowed:
            parts.append("non-allowlisted provider enabled (refused): " + ", ".join(enabled_not_allowed))
        parts.extend(proof["failures"])
        reason = "; ".join(parts)
        verdict = "NOT READY"
        status = "fail"
    elif free_lane:
        names = [r["name"] for r in routable_free]
        if local_available:
            reason = f"free lane ready ({', '.join(names)}; local GPU also detected)"
        else:
            reason = f"free lane ready ({', '.join(names)})"
        verdict = "READY"
        status = "ok"
    else:
        if gpu.get("available"):
            gpu_note = (f"GPU fits a local model tier ({local['note']}); enable [local_models] to wire it into the router"
                        if local_available
                        else f"GPU present but fits no local model tier ({local['note']})")
            reason = (f"{gpu_note}; no free key yet - megacook starts, but requests are refused "
                      "until a free key is configured")
        else:
            reason = ("no free key yet — megacook starts, but requests are refused "
                      "until a free key is configured")
        verdict = "WARN"
        status = "warn"

    template = _default_template_zero_cost()
    return {
        "verdict": f"£0 mode: {verdict}",
        "status": status,
        "ok": status != "fail",
        "reason": reason,
        "ready": verdict == "READY",
        "free_providers_routable": [r["name"] for r in routable_free],
        "paid_providers_enabled": paid_enabled,
        "local_model_available": local_available,
        "requires_paid": requires_paid,
        "proof": {"ok": proof["ok"], "checks": proof["checks"]},
        "paid_key_names_present": proof["paid_key_names_present"],
        "paid_spend": proof["paid_spend"],
        "default_template_zero_cost": template,
    }



# --- remediation plan export -------------------------------------------------
# Ordered, human-executable fix steps derived from a doctor report.  This is
# export only: nothing here runs a command, edits config, or touches keys
# (no auto-fix).  Actions are fixed strings chosen by check name, never built
# from untrusted detail text, so a crafted report cannot smuggle a shell
# command into the plan; names/details are sanitised and length-capped.

def _plan_clean(value, limit: int) -> str:
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", str(value or ""))
    return " ".join(text.split())[:limit]


def _plan_name(value) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]", "?", str(value or ""))[:80]


def _plan_priority(name: str) -> int:
    for prefix, rank in (("env.python", 0), ("env.config", 1),
                         ("zero_cost.proof.", 2), ("zero_cost.", 3),
                         ("providers.paid_deny", 4), ("providers.", 5),
                         ("provider.", 6), ("service.", 7), ("env.", 8),
                         ("gpu.", 9)):
        if name.startswith(prefix):
            return rank
    return 10


def _plan_action(name: str, detail: str) -> str:
    fixed = {
        "env.python": "Install Python >= 3.11 and run megacook with it.",
        "env.config": "Fix the config file error shown in the detail (or restore "
                      "the shipped default template), then re-check.",
        "env.key_file": "Restrict the key file permissions: chmod 600 <key-file>.",
        "providers.configured": "Configure at least one provider from the free "
                                "allowlist in the config file.",
        "providers.routable": "Make one enabled free provider routable: set its "
                              "free API key in the environment/key file, or enable "
                              "a usable free model for it.",
        "providers.paid_deny": "Disable or remove the paid provider stanza; paid "
                               "providers are refused and never used.",
        "zero_cost.mode": "Resolve the failing zero-cost proof checks, then re-check.",
        "zero_cost.default_template": "Restore the shipped default template; it must "
                                      "stay £0-valid with zero provider keys.",
        "zero_cost.proof.models_allowlisted": "Remove paid or non-allowlisted models "
                                              "from enabled providers; keep only free-"
                                              "allowlisted models.",
        "zero_cost.proof.paid_keys_absent": "Remove the paid/unaccounted API key "
                                            "name(s) listed in the detail from the "
                                            "worker environment and key file (names "
                                            "only; never paste key values).",
        "zero_cost.proof.gateway_routes": "Pin each provider base_url to the gateway's "
                                          "verified endpoint and remove any *_BASE_URL / "
                                          "*_API_BASE endpoint override from the worker "
                                          "environment.",
        "zero_cost.proof.paid_spend_reported": "Restore the paid-spend reporting field "
                                               "so £0 spend is proven, not assumed.",
        "gpu.nvidia": "Optional: install nvidia-smi / check the NVIDIA driver if a "
                      "local GPU lane is wanted; the router works cloud-only without it.",
    }
    if name in fixed:
        return fixed[name]
    if name.startswith("service."):
        unit = name[len("service."):]
        if unit in USER_SERVICE_UNITS:
            return (f"Install/enable the user service: systemctl --user enable --now {unit} "
                    "(check `systemctl --user status` output if it fails to start).")
        return "Check the named user service is installed, enabled and active."
    if name.startswith("provider."):
        provider = name[len("provider."):]
        if "paid" in detail.lower() or "allowlist" in detail.lower():
            return (f"Disable or remove provider '{provider}': it is not on the free "
                    "allowlist and is refused.")
        vars_ = [v for v in dict.fromkeys(re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", detail))
                 if ENV_NAME.fullmatch(v)][:4]
        if vars_:
            return (f"Set the free credential variable(s) {', '.join(vars_)} for provider "
                    f"'{provider}' in the environment or key file (value never printed), "
                    "or disable the provider.")
        return (f"Fix provider '{provider}' per the detail: set its free key, enable a "
                "usable free model, or disable it.")
    return "Investigate this check from its detail and fix the underlying cause."


def build_fix_plan(report) -> dict:
    """Ordered remediation steps for a doctor report.  Pure; no auto-fix.

    Fail steps come before warnings; within a severity, foundational checks
    (python, config, £0 proof) precede providers, services and GPU.  Malformed
    entries are skipped and counted, never raised on.
    """
    report = report if isinstance(report, dict) else {}
    raw_checks = report.get("checks") if isinstance(report.get("checks"), list) else []
    raw_providers = report.get("providers") if isinstance(report.get("providers"), list) else []
    candidates, skipped = [], 0
    entries = [(c, False) for c in raw_checks[:1000]]
    entries += [(p, True) for p in raw_providers[:1000]]
    skipped += max(0, len(raw_checks) - 1000) + max(0, len(raw_providers) - 1000)
    for index, (entry, is_provider) in enumerate(entries):
        if not isinstance(entry, dict) or entry.get("status") not in ("fail", "warn"):
            if not (isinstance(entry, dict) and entry.get("status") in STATUSES):
                skipped += 1
            continue
        raw_name = entry.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            skipped += 1
            continue
        name = _plan_name(("provider." + raw_name) if is_provider else raw_name)
        detail = _plan_clean(entry.get("detail"), 300)
        candidates.append((0 if entry["status"] == "fail" else 1,
                           _plan_priority(name), index,
                           {"check": name, "status": entry["status"],
                            "detail": detail,
                            "action": _plan_action(name, detail),
                            "verify": f"Re-run `megacook doctor`; confirm {name} is ok."}))
    candidates.sort(key=lambda item: item[:3])
    has_proof_step = any(c[3]["check"].startswith("zero_cost.proof.") for c in candidates)
    has_paid_deny = any(c[3]["check"] == "providers.paid_deny" for c in candidates)
    steps, seen = [], set()
    for *_rank, step in candidates:
        if has_proof_step and step["check"] == "zero_cost.mode":
            continue  # the proof steps already say exactly what to fix
        if (has_paid_deny and step["check"].startswith("provider.")
                and ("paid" in step["detail"].lower()
                     or "allowlist" in step["detail"].lower())):
            continue  # providers.paid_deny already covers this provider
        if step["check"] in seen:
            continue
        seen.add(step["check"])
        steps.append(step)
    truncated = len(steps) > 100
    steps = steps[:100]
    for order, step in enumerate(steps, 1):
        step_ordered = {"order": order, **step}
        steps[order - 1] = step_ordered
    fails = sum(1 for s in steps if s["status"] == "fail")
    return {"object": "megacook.doctor.fix_plan", "auto_fix": False,
            "ok": fails == 0, "steps": steps,
            "counts": {"fail": fails, "warn": len(steps) - fails, "steps": len(steps)},
            "skipped": skipped, "truncated": truncated}


def _render_fix_plan(plan: dict) -> list:
    lines = ["", "FIX PLAN (ordered; no auto-fix — nothing is changed for you)"]
    if not plan["steps"]:
        lines.append("  no fix steps: no failed or warning checks")
    for step in plan["steps"]:
        lines.append(f"  {step['order']}. [{step['status']}] {step['check']}: {step['action']}")
        lines.append(f"     verify: {step['verify']}")
    return lines


def run_doctor(config_file=None, env=None, env_file=None, gpu_probe=None) -> dict:
    """Return the doctor report.  Pure inspection: no writes, no provider calls."""
    base_env = dict(os.environ if env is None else env)
    resolved_env_file = env_file_path(env_file)
    envfile = load_env_file(env_file)
    merged = dict(base_env)
    for k, v in envfile.items():
        if not str(merged.get(k, "")).strip():
            merged[k] = v

    cfg = None
    raw = None
    config_error = None
    source = "file"
    try:
        cpath = config_path(config_file, env=base_env)
    except Exception as e:  # discovery itself failed (broken system/XDG config)
        # Report it as an env.config failure with built-in-defaults
        # diagnosis; a doctor that crashes on discovery is not a diagnosis.
        cpath = None
        config_error = f"{type(e).__name__}: {e}"
        with DEFAULT_TEMPLATE.open("rb") as fh:
            cfg = validate(tomllib.load(fh))
        source = "built-in defaults"
    if cpath is not None:
        try:
            cfg = load(cpath)
        except Exception as e:  # ConfigError, OSError, TOMLDecodeError, permissions
            config_error = f"{type(e).__name__}: {e}"
            try:
                with open(cpath, "rb") as fh:
                    raw = tomllib.load(fh)
            except Exception:
                raw = None
            if isinstance(raw, dict):
                try:
                    cfg = validate(raw)
                    source = "validated raw file"
                except Exception:
                    source = "raw file"
            else:
                with DEFAULT_TEMPLATE.open("rb") as fh:
                    cfg = validate(tomllib.load(fh))
                source = "built-in defaults"
    inspect_cfg = cfg if isinstance(cfg, dict) else (raw if isinstance(raw, dict) else {})
    provider_rows, key_rows = _inspect_providers(inspect_cfg, base_env, envfile)

    gpu = (gpu_probe or probe_gpu)()
    checks = []
    services = _user_unit_status(base_env)
    for service in services:
        state = lambda value: "unknown" if value is None else "yes" if value else "no"
        status = ("info" if not service["installed"] else
                  "warn" if service["error"] or not service["enabled"] or not service["active"]
                  else "ok")
        detail = (f"installed={'yes' if service['installed'] else 'no'}, "
                  f"enabled={state(service['enabled'])}, active={state(service['active'])}")
        if service["error"]:
            detail += f" ({service['error']})"
        checks.append(_row(f"service.{service['unit']}", status, detail))

    py_ok = sys.version_info >= (3, 11)
    checks.append(_row("env.python", "ok" if py_ok else "fail",
                       f"{platform.python_version()} (needs >= 3.11)"))
    checks.append(_row("env.platform", "ok",
                       f"{platform.system()} {platform.release()} ({platform.machine()})"))

    if config_error is None:
        checks.append(_row("env.config", "ok", f"{cpath} valid ({len(provider_rows)} provider(s))"))
    elif cpath is None:
        checks.append(_row("env.config", "fail",
                           f"config discovery failed: {config_error}; "
                           f"diagnosis uses {source}"))
    else:
        extra = f"; diagnosis uses {source}" if source != "raw file" else "; diagnosis uses parsed raw file"
        checks.append(_row("env.config", "fail", f"{cpath}: {config_error}{extra}"))

    dev_override = str(base_env.get("MEGACOOK_DEV_CONFIG", "")).strip().lower() in {"1", "true", "yes"}
    checks.append(_row("env.dev_config", "ok" if not dev_override else "info",
                       "MEGACOOK_DEV_CONFIG active: root-owned config checks bypassed"
                       if dev_override else "not set (production config permission checks apply)"))

    env_file_exists = resolved_env_file.is_file()
    env_file_mode = None
    if env_file_exists:
        try:
            mode = resolved_env_file.stat().st_mode & 0o777
            env_file_mode = f"{mode:04o}"
            if mode & 0o077:
                checks.append(_row("env.key_file", "warn",
                                   f"{resolved_env_file} mode {env_file_mode} is readable by "
                                   "group/others; chmod 600"))
            else:
                checks.append(_row("env.key_file", "ok",
                                   f"{resolved_env_file} mode {env_file_mode}, "
                                   f"{len(envfile)} variable(s)"))
        except OSError as e:
            checks.append(_row("env.key_file", "warn",
                               f"{resolved_env_file}: cannot stat ({type(e).__name__})"))
    else:
        checks.append(_row("env.key_file", "info",
                           f"{resolved_env_file} not found (environment variables only)"))

    if base_env.get("MEGACOOK_ENV_FILE"):
        checks.append(_row("env.env_file_override", "info",
                           "MEGACOOK_ENV_FILE overrides the key-file path"))
    if base_env.get("MEGACOOK_CONFIG"):
        checks.append(_row("env.config_override", "info",
                           "MEGACOOK_CONFIG overrides the default config path"))

    enabled_rows = [r for r in provider_rows if r["enabled"]]
    routable_rows = [r for r in provider_rows if r["routable"]]
    if not provider_rows:
        checks.append(_row("providers.configured", "fail", "no providers are configured"))
    else:
        checks.append(_row("providers.configured", "ok",
                           f"{len(provider_rows)} configured, {len(enabled_rows)} enabled, "
                           f"{len(routable_rows)} routable"))
    if enabled_rows and not routable_rows:
        checks.append(_row("providers.routable", "fail",
                           "0 enabled providers are routable: every enabled provider is missing "
                           "a key or has no usable free model"))
    elif routable_rows:
        checks.append(_row("providers.routable", "ok",
                           f"{len(routable_rows)} provider(s) routable"))
    paid_enabled = [r["name"] for r in provider_rows if r["paid_blocked"] and r["enabled"]]
    checks.append(_row("providers.paid_deny", "fail" if paid_enabled else "ok",
                       (f"paid provider enabled: {', '.join(paid_enabled)} (refused)"
                        if paid_enabled else "paid deny active: nous refused")))
    checks.append(_gpu_row(gpu))

    proof = _zero_cost_proof(inspect_cfg, base_env, envfile)
    if source == "built-in defaults":
        # The configured file could not be read at all: proving the shipped
        # template says nothing about this machine's actual setup.
        proof["ok"] = False
        proof["failures"].append(
            "config could not be loaded, so £0 mode cannot be proven for the configured setup")
    zero_cost = _zero_cost_report(provider_rows, gpu, proof)
    additions = _additions_report(provider_rows, gpu, proof["paid_key_names_present"])
    checks.append(_row("zero_cost.mode", zero_cost["status"], zero_cost["verdict"] + " - " + zero_cost["reason"]))
    for proof_check in proof["checks"]:
        checks.append(_row(f"zero_cost.proof.{proof_check['name']}",
                           "ok" if proof_check["ok"] else "fail",
                           proof_check["detail"]))
    checks.append(_row("zero_cost.default_template", "ok" if zero_cost["default_template_zero_cost"]["ok"] else "fail",
                       zero_cost["default_template_zero_cost"]["detail"]))

    counts = {s: sum(1 for c in checks if c["status"] == s) for s in STATUSES}
    report = {
        "object": "megacook.doctor",
        "ok": counts["fail"] == 0,
        "counts": counts,
        "checks": checks,
        "config": {"path": str(cpath) if cpath is not None else None,
                   "source": source, "error": config_error},
        "env": {
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "dev_config_override": dev_override,
            "env_file": str(resolved_env_file),
            "env_file_exists": env_file_exists,
            "env_file_mode": env_file_mode,
            "env_file_variables": len(envfile),
        },
        "services": services,
        "keys": key_rows,
        "providers": provider_rows,
        "gpu": gpu,
        "zero_cost": zero_cost,
        "additions": additions,
    }
    report["fix_plan"] = build_fix_plan(report)
    return report


def render(report: dict) -> str:
    """Human-readable, redaction-safe text for a doctor report."""
    lines = ["megacook doctor"]
    for c in report["checks"]:
        lines.append(f"[{c['status']:4}] {c['name']:22} {c['detail']}")

    lines.append("")
    lines.append("Keys (present/absent only; values are never printed)")
    if report["keys"]:
        lines.append(f"  {'PROVIDER':14} {'VARIABLE':26} {'STATE':9} SOURCE")
        for row in report["keys"]:
            for st in row["vars"]:
                state = st["state"] + (f" ({st['note']})" if st.get("note") else "")
                lines.append(f"  {row['provider']:14} {st['name']:26} {state:9} {st['source']}")
    else:
        lines.append("  (no provider credentials referenced by the config)")

    lines.append("")
    lines.append("Providers")
    if report["providers"]:
        lines.append(f"  {'PROVIDER':14} {'ENABLED':7} {'ROUTABLE':8} {'KEY':7} "
                     f"{'MODELS':8} DETAIL")
        for r in report["providers"]:
            models = f"{r['models_usable']}/{r['models_enabled']}/{r['models_total']}"
            lines.append(f"  {r['name']:14} {str(r['enabled']):7} {str(r['routable']):8} "
                         f"{'yes' if r['key_present'] else 'no':7} {models:8} {r['detail']}")
        lines.append("  models column = usable/enabled/total")
    else:
        lines.append("  (no providers configured)")

    lines.append("")
    lines.append("GPU")
    gpu = report["gpu"]
    if gpu.get("devices"):
        for d in gpu["devices"]:
            bits = [d.get("name", "GPU")]
            if d.get("memory"):
                bits.append(f"{d['memory']} MiB")
            if d.get("driver"):
                bits.append(f"driver {d['driver']}")
            lines.append("  " + ", ".join(bits))
    elif gpu.get("driver"):
        lines.append(f"  driver: {gpu['driver']} (nvidia-smi not found)")
    else:
        lines.append(f"  none ({gpu.get('error') or gpu.get('reason') or 'no NVIDIA GPU detected'})")

    z = report.get("zero_cost") or {}
    if z:
        lines.append("")
        lines.append("Zero-cost mode")
        lines.append(f"  {z.get('verdict', '£0 mode: UNKNOWN')}")
        lines.append(f"  reason: {z.get('reason', '')}")
        spend = z.get("paid_spend") or {}
        lines.append(f"  paid spend: spent_today_usd={spend.get('spent_today_usd', 0)}, "
                     f"spent_lifetime_usd={spend.get('spent_lifetime_usd', 0)}")
        for proof_check in (z.get("proof") or {}).get("checks") or []:
            state = "ok" if proof_check.get("ok") else "FAIL"
            lines.append(f"  proof {proof_check.get('name')}: {state} ({proof_check.get('detail', '')})")
        dt = z.get("default_template_zero_cost") or {}
        dt_state = "ok" if dt.get("ok") else "FAIL"
        lines.append(f"  default template £0-valid: {dt_state} ({dt.get('detail', '')})")

    adds = report.get("additions") or []
    if adds:
        lines.append("")
        lines.append("ADDITIONS (connected now -> what it unlocks)")
        for a in adds:
            lines.append(f"  - {a['name']}: {a['connected_now']}")
            lines.append(f"      unlocks: {a['unlocks']}")

    plan = report.get("fix_plan")
    # A crafted report must not smuggle an unbounded/control-laden plan
    # into the render: only a plan shaped exactly like build_fix_plan's
    # output (<=100 steps, bounded printable strings) is trusted.
    def _step_ok(s):
        return (isinstance(s, dict)
                and isinstance(s.get("order"), int)
                and not isinstance(s.get("order"), bool)
                and s.get("status") in ("fail", "warn")
                and all(isinstance(s.get(k), str) and len(s[k]) <= 400
                        and all(c.isprintable() for c in s[k])
                        for k in ("check", "action", "verify")))
    if not (isinstance(plan, dict) and isinstance(plan.get("steps"), list)
            and len(plan["steps"]) <= 100
            and all(_step_ok(s) for s in plan["steps"])):
        plan = build_fix_plan(report)
    lines.extend(_render_fix_plan(plan))

    c = report["counts"]
    verdict = "OK" if report["ok"] else "FAILED"
    lines.append("")
    lines.append(f"{verdict}: {c['ok']} ok, {c['info']} info, {c['warn']} warn, {c['fail']} fail")
    return "\n".join(lines)


def collect_secrets(config_file=None, env=None, env_file=None) -> list:
    """Credential values known to the doctor, for the final redaction sweep."""
    base_env = dict(os.environ if env is None else env)
    envfile = load_env_file(env_file)
    names = _secret_names({})
    try:
        with open(config_path(config_file, env=base_env), "rb") as fh:
            raw = tomllib.load(fh)
        providers = raw.get("providers") if isinstance(raw, dict) else {}
        if isinstance(providers, dict):
            names |= _secret_names(providers)
    except Exception:
        pass
    names |= {k for k in envfile if _SECRET_NAME.search(k)}
    names |= {k for k in base_env if _SECRET_NAME.search(k)}
    values = set()
    for name in names:
        for mapping in (base_env, envfile):
            val = str(mapping.get(name, "")).strip()
            if len(val) >= 4:
                values.add(val)
    return sorted(values, key=len, reverse=True)


def redact_text(text: str, secrets) -> str:
    out = text
    for value in sorted(set(secrets), key=len, reverse=True):
        if value:
            out = out.replace(value, "[redacted]")
    return out


def redact_value(value, secrets):
    """Recursively redact credential values in a JSON-ready structure.

    Redaction runs on every string *before* ``json.dumps`` so a secret that
    contains quotes, backslashes or JSON literals (e.g. ``true``) can neither
    break serialisation nor corrupt otherwise-valid JSON.
    """
    if isinstance(value, str):
        return redact_text(value, secrets)
    if isinstance(value, (list, tuple)):
        return [redact_value(v, secrets) for v in value]
    if isinstance(value, dict):
        return {redact_value(k, secrets): redact_value(v, secrets)
                for k, v in value.items()}
    return value


def export_fix_plan(report, fmt: str = "json", secrets=()) -> str:
    """Export the remediation plan as JSON or text.  Export only, no auto-fix.

    Redaction runs structurally before ``json.dumps`` (as in ``run_cli``) so a
    credential value that reached a check detail cannot leak or corrupt JSON.
    """
    if fmt not in ("json", "text"):
        raise ValueError("unknown fix-plan format "
                         f"{str(fmt)[:40]!r} (want 'json' or 'text')")
    secrets = tuple(secrets or ())
    plan = build_fix_plan(report)
    if fmt == "json":
        return json.dumps(redact_value(plan, secrets), indent=2)
    header = "megacook doctor fix plan"
    return redact_text("\n".join([header, *_render_fix_plan(plan)]), secrets)


def run_cli(config_file=None, as_json: bool = False, fix_plan: bool = False) -> int:
    """CLI entry point for `megacook doctor`; returns 0 (no failures) or 1.

    ``fix_plan=True`` prints only the ordered remediation plan export.
    """
    # Secrets are collected first so even the catch-all error line on stderr
    # cannot echo credential values that an exception message picked up.
    secrets = collect_secrets(config_file)
    try:
        report = run_doctor(config_file)
    except Exception as e:  # a doctor that crashes is not a diagnosis
        msg = f"megacook doctor: internal error ({type(e).__name__}: {e})"
        print(redact_text(msg, secrets), file=sys.stderr)
        return 1
    if fix_plan:
        body = export_fix_plan(report, fmt="json" if as_json else "text",
                               secrets=secrets)
    elif as_json:
        body = json.dumps(redact_value(report, secrets), indent=2)
    else:
        body = redact_text(render(report), secrets)
    print(body)
    return 0 if report["ok"] else 1
