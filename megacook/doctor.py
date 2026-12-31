"""megacook doctor - one read-only diagnosis of env, keys, providers and GPU.

Nothing here calls a provider or changes any state.  Credential *values* are never
placed in the report: keys are reported as present/absent with their source, and the
rendered text is passed through a final redaction sweep of every known credential
value as a second line of defence.  JSON output is redacted structurally (every string
in the report dict) *before* json.dumps, so a secret containing quotes or JSON literals
cannot corrupt the serialised document.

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

from .config import (
    DEFAULT_TEMPLATE,
    ENV_NAME,
    PAID_PROVIDERS,
    ConfigError,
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
_GPU_QUERY = ["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"]
_NVIDIA_PROC = "/proc/driver/nvidia/version"


def _row(name: str, status: str, detail: str) -> dict:
    assert status in STATUSES
    return {"name": name, "status": status, "detail": detail}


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


def run_doctor(config_file=None, env=None, env_file=None, gpu_probe=None) -> dict:
    """Return the doctor report.  Pure inspection: no writes, no provider calls."""
    base_env = dict(os.environ if env is None else env)
    resolved_env_file = env_file_path(env_file)
    envfile = load_env_file(env_file)
    merged = dict(base_env)
    for k, v in envfile.items():
        if not str(merged.get(k, "")).strip():
            merged[k] = v

    cpath = config_path(config_file)
    cfg = None
    raw = None
    config_error = None
    source = "file"
    try:
        cfg = load(config_file)
    except Exception as e:  # ConfigError, OSError, TOMLDecodeError, permission errors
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

    py_ok = sys.version_info >= (3, 11)
    checks.append(_row("env.python", "ok" if py_ok else "fail",
                       f"{platform.python_version()} (needs >= 3.11)"))
    checks.append(_row("env.platform", "ok",
                       f"{platform.system()} {platform.release()} ({platform.machine()})"))

    if config_error is None:
        checks.append(_row("env.config", "ok", f"{cpath} valid ({len(provider_rows)} provider(s))"))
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

    counts = {s: sum(1 for c in checks if c["status"] == s) for s in STATUSES}
    return {
        "object": "megacook.doctor",
        "ok": counts["fail"] == 0,
        "counts": counts,
        "checks": checks,
        "config": {"path": str(cpath), "source": source, "error": config_error},
        "env": {
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "dev_config_override": dev_override,
            "env_file": str(resolved_env_file),
            "env_file_exists": env_file_exists,
            "env_file_mode": env_file_mode,
            "env_file_variables": len(envfile),
        },
        "keys": key_rows,
        "providers": provider_rows,
        "gpu": gpu,
    }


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
        with open(config_path(config_file), "rb") as fh:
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


def run_cli(config_file=None, as_json: bool = False) -> int:
    """CLI entry point for `megacook doctor`; returns 0 (no failures) or 1."""
    # Secrets are collected first so even the catch-all error line on stderr
    # cannot echo credential values that an exception message picked up.
    secrets = collect_secrets(config_file)
    try:
        report = run_doctor(config_file)
    except Exception as e:  # a doctor that crashes is not a diagnosis
        msg = f"megacook doctor: internal error ({type(e).__name__}: {e})"
        print(redact_text(msg, secrets), file=sys.stderr)
        return 1
    if as_json:
        body = json.dumps(redact_value(report, secrets), indent=2)
    else:
        body = redact_text(render(report), secrets)
    print(body)
    return 0 if report["ok"] else 1
