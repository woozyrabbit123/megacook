"""Offline config drift flow: effective config vs the packaged template.

Composes existing main APIs only: ``config.DEFAULT_TEMPLATE`` (packaged
defaults), ``config.config_path`` (discovery), ``config.apply_defaults``
(optional-section defaults), ``config.PAID_PROVIDERS`` / ``OFFICIAL`` /
``provider_allowed`` (the £0 allowlist). Distinct from config-show /
doctor: this is drift *accounting* — added / removed / changed keys by
name and section, with risky drift flagged.

Safety contract:
- Read-only and offline: writes nothing, opens no sockets.
- Values are never echoed. The report and its rendering carry key
  names, sections and risk codes only, so a planted secret in the
  config cannot leak through this flow.
- Structurally malformed config (unparseable TOML, non-table section,
  non-string key, unsupported value type, absurd depth/size) fails
  closed with :class:`DriftError` whose message echoes no content.
  Semantically risky but well-formed values (paid provider enabled,
  non-loopback host, moved kill switch, ...) are flagged, not raised,
  so the operator can see exactly what drifted.
"""
from __future__ import annotations

import copy
import ipaddress
import re
import tomllib
from pathlib import Path

from .config import (
    DEFAULT_TEMPLATE,
    OFFICIAL,
    PAID_PROVIDERS,
    ConfigError,
    apply_defaults,
    config_path,
    provider_allowed,
)

__all__ = ["DriftError", "drift_report", "render_drift"]

_MAX_DEPTH = 16
_MAX_LEAVES = 20000
_SCALARS = (str, int, float, bool)
# A key whose *value* would be a secret. ``*_env`` keys hold the NAME of
# an environment variable, not a secret, and are exempt.
_SECRET_KEY = re.compile(
    r"(?i)(^|[_-])(api[_-]?key|access[_-]?token|join[_-]?token|token|secret|"
    r"password|passwd|credential|private[_-]?key)($|[_-])")


class DriftError(ValueError):
    """Malformed config/template; message never echoes config content."""


def _load_toml(path, what: str) -> dict:
    try:
        with Path(path).expanduser().open("rb") as fh:
            data = tomllib.load(fh)
    except FileNotFoundError:
        raise DriftError(f"{what} file not found") from None
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError):
        # Deliberately drop the parser detail: it can quote the line.
        raise DriftError(f"{what} file is not readable TOML") from None
    if not isinstance(data, dict):
        raise DriftError(f"{what} must be a table")
    return data


def _prepare(cfg, what: str) -> dict:
    """Deep-copy, structurally validate, and apply optional defaults."""
    if not isinstance(cfg, dict):
        raise DriftError(f"{what} must be a table")
    for key, value in cfg.items():
        if not isinstance(key, str) or not key:
            raise DriftError(f"{what} has a non-string key")
        if not isinstance(value, dict):
            raise DriftError(f"{what} section {key} must be a table")
    try:
        prepared = apply_defaults(copy.deepcopy(cfg))
    except ConfigError:
        raise DriftError(f"{what} has a malformed optional section") from None
    return prepared


def _flatten(cfg: dict) -> dict:
    """Map dotted leaf path -> value. Lists of id-bearing tables (models)
    flatten by id so a per-model change names the model; other lists are
    leaves compared whole."""
    out: dict = {}

    def walk(value, path: str, depth: int) -> None:
        if depth > _MAX_DEPTH:
            raise DriftError("config is nested too deeply")
        if isinstance(value, dict):
            if not value:
                out[path] = value
                return
            for key in sorted(value):
                if not isinstance(key, str) or not key:
                    raise DriftError("config has a non-string key")
                walk(value[key], f"{path}.{key}" if path else key, depth + 1)
        elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            ids = [v.get("id") for v in value]
            if all(isinstance(i, str) and i for i in ids) and len(set(ids)) == len(ids):
                for item in value:
                    walk(item, f"{path}[{item['id']}]", depth + 1)
            else:
                for index, item in enumerate(value):
                    walk(item, f"{path}[{index}]", depth + 1)
        elif isinstance(value, list):
            for item in value:
                _check_leaf(item, depth)
            out[path] = value
        elif isinstance(value, _SCALARS):
            out[path] = value
        else:
            raise DriftError("config contains an unsupported value type")
        if len(out) > _MAX_LEAVES:
            raise DriftError("config is too large")

    def _check_leaf(item, depth: int) -> None:
        if isinstance(item, _SCALARS):
            return
        if isinstance(item, list) and depth <= _MAX_DEPTH:
            for sub in item:
                _check_leaf(sub, depth + 1)
            return
        raise DriftError("config contains an unsupported value type")

    walk(cfg, "", 0)
    out.pop("", None)
    return out


def _equal(a, b) -> bool:
    """Type-sensitive equality (1 != True, 8787 != 8787.0)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    return a == b


def _entry(path: str, kind: str) -> dict:
    section = re.split(r"[.\[]", path, maxsplit=1)[0]
    key = re.split(r"[.\]]", path)[-1] or path
    return {"path": path, "section": section, "key": key, "kind": kind}


def _is_loopback(host) -> bool:
    if not isinstance(host, str):
        return False
    try:
        return ipaddress.ip_address(host.strip()).is_loopback
    except ValueError:
        return False


def _risks(eff: dict, tpl: dict, eff_flat: dict) -> list:
    risks = []

    def flag(code: str, path: str, severity: str = "high") -> None:
        risks.append({"code": code, "path": path, "severity": severity})

    providers = eff.get("providers") if isinstance(eff.get("providers"), dict) else {}
    extra = eff.get("extra_providers") if isinstance(eff.get("extra_providers"), dict) else {}
    for name in sorted(providers):
        prov = providers[name]
        if not isinstance(prov, dict):
            flag("provider_not_a_table", f"providers.{name}")
            continue
        enabled = prov.get("enabled", True) is not False
        if enabled and name in PAID_PROVIDERS:
            flag("paid_provider_enabled", f"providers.{name}.enabled")
        elif enabled and not provider_allowed(name, extra):
            flag("non_allowlisted_provider_enabled", f"providers.{name}.enabled")
        if name in OFFICIAL and "base_url" in prov and prov["base_url"] != OFFICIAL[name]:
            flag("provider_endpoint_changed", f"providers.{name}.base_url")
        models = prov.get("models")
        if isinstance(models, list):
            for model in models:
                if isinstance(model, dict) and model.get("free") is False:
                    mid = model.get("id") if isinstance(model.get("id"), str) else "?"
                    flag("non_free_model", f"providers.{name}.models[{mid}].free")
    for name in sorted(extra):
        if name in PAID_PROVIDERS:
            flag("paid_provider_enabled", f"extra_providers.{name}")

    server = eff.get("server") if isinstance(eff.get("server"), dict) else {}
    if "host" in server and not _is_loopback(server["host"]):
        flag("non_loopback_host", "server.host")
    heartbeat = eff.get("heartbeat") if isinstance(eff.get("heartbeat"), dict) else {}
    if heartbeat.get("enabled") is True and "bind" in heartbeat \
            and not _is_loopback(heartbeat["bind"]):
        flag("non_loopback_host", "heartbeat.bind")

    security = eff.get("security") if isinstance(eff.get("security"), dict) else {}
    tpl_security = tpl.get("security") if isinstance(tpl.get("security"), dict) else {}
    kill = security.get("kill_switch_path")
    if not isinstance(kill, str) or not kill.strip():
        flag("kill_switch_path_missing", "security.kill_switch_path")
    elif kill != tpl_security.get("kill_switch_path"):
        # Expected in the per-user layout; still surfaced for review.
        flag("kill_switch_path_changed", "security.kill_switch_path", "review")
    if security.get("send_tool_policy") == "off":
        flag("send_tool_policy_off", "security.send_tool_policy")

    for path, value in sorted(eff_flat.items()):
        leaf = re.split(r"[.\]]", path)[-1]
        if leaf.endswith("_env") or not _SECRET_KEY.search(leaf):
            continue
        if isinstance(value, str) and value.strip():
            flag("secret_in_config", path)
    return risks


def drift_report(effective=None, *, config_file=None,
                 template=None, template_file=None) -> dict:
    """Compare the effective config against the packaged template.

    ``effective``/``template`` are config dicts; ``config_file`` /
    ``template_file`` are TOML paths. Defaults: the discovered config
    (``config.config_path``) vs ``config.DEFAULT_TEMPLATE``. Read-only;
    the returned report contains key names and risk codes only.
    """
    if effective is not None and config_file is not None:
        raise DriftError("pass effective or config_file, not both")
    if template is not None and template_file is not None:
        raise DriftError("pass template or template_file, not both")
    if effective is None:
        effective = _load_toml(config_path(config_file), "config")
    if template is None:
        template = _load_toml(template_file or DEFAULT_TEMPLATE, "template")
    eff = _prepare(effective, "config")
    tpl = _prepare(template, "template")
    eff_flat, tpl_flat = _flatten(eff), _flatten(tpl)

    added = [_entry(p, "added") for p in sorted(eff_flat.keys() - tpl_flat.keys())]
    removed = [_entry(p, "removed") for p in sorted(tpl_flat.keys() - eff_flat.keys())]
    changed = [_entry(p, "changed") for p in sorted(eff_flat.keys() & tpl_flat.keys())
               if not _equal(eff_flat[p], tpl_flat[p])]
    risks = _risks(eff, tpl, eff_flat)
    return {
        "ok": not risks,
        "has_drift": bool(added or removed or changed),
        "added": added,
        "removed": removed,
        "changed": changed,
        "risks": risks,
        "counts": {"added": len(added), "removed": len(removed),
                   "changed": len(changed), "risks": len(risks)},
    }


def render_drift(report: dict) -> str:
    """Names-only rendering of a drift report (never any values)."""
    lines = [f"config drift: {'ok' if report['ok'] else 'RISKY'} "
             f"(+{report['counts']['added']} -{report['counts']['removed']} "
             f"~{report['counts']['changed']}, risks {report['counts']['risks']})"]
    for kind in ("added", "removed", "changed"):
        for entry in report[kind]:
            lines.append(f"  {kind}: {entry['path']}")
    for risk in report["risks"]:
        lines.append(f"  risk[{risk['severity']}]: {risk['code']} at {risk['path']}")
    return "\n".join(lines)
