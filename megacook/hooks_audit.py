"""Offline safety audit of every configured hook, before any of them runs.

Distinct from a single-command dry-run plan: this composes three existing
gates into one per-hook allow/block verdict with reasons --

* hooks: ``plan_command`` validation when available (the queued dry-run),
  otherwise the same pre-spawn checks ``run_command`` performs (command
  shape, timeout cap, NUL bytes), plus the secret env names ``secret_names``
  would strip from the child;
* secgate: a free gpt-oss route must exist (``secgate.attempts``) or a
  configured hook cannot be vetted and blocks, exactly as ``secgate.check``
  fails closed with no route; and the deterministic subset of the secgate
  prompt's unsafe-command rules (curl|sh, rm -rf /, chmod 777, sudo, eval,
  env dumps, credential files/literals);
* sendguard: declared destinations and email addresses embedded in the
  command must normalise (``sendguard.normalize_address``, honouring the
  plus-addressing policy) to the configured owner, and the kill switch
  blocks configured hooks.

The audit spawns nothing and sends nothing.  Reports carry env var *names*,
route names and counts only -- never env values, the owner address,
destinations, command text or URLs, any of which may embed a secret.
"""
from __future__ import annotations

import os
import re

from . import hooks as _hooks
from . import secgate as _secgate
from .sendguard import SendGuardError, kill_switch_active, normalize_address

_SECGATE_ENV_NAMES = ("GROQ_API_KEY", "NVIDIA_API_KEY",
                      "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID")
# Env names a hook must never reference, whether or not config lists them
# for stripping: secgate keys are not in secret_names() by default.
_SENSITIVE_ENV_NAMES = frozenset(_SECGATE_ENV_NAMES)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL_RE = re.compile(r"https?://[^\s'\"<>]+")
_URL_PASSWORD_RE = re.compile(r"https?://[^/\s@'\":]+:[^/\s@'\"]+@")
_URL_SECRET_PARAM_RE = re.compile(
    r"[?&](?:token|api[_-]?key|secret|password|passwd|auth)=[^&\s'\"]+",
    re.IGNORECASE)
_ENV_REF_RE = re.compile(r"\$(?:\{)?([A-Za-z_][A-Za-z0-9_]*)")
_CREDENTIAL_RE = re.compile(
    r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}\b"
    r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b"
    r"|\bxox[abprs]-[A-Za-z0-9-]{10,}\b"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\bbot\d{6,}:[A-Za-z0-9_-]{20,}\b"          # Telegram bot token
    r"|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
_SHELL_DANGER = (
    (re.compile(r"\|\s*(?:sudo\s+|env\s+)?(?:\S*/)?"
                r"(?:sh|bash|dash|zsh|python3?|perl|ruby|node)\b"
                r"|\$\(\s*(?:curl|wget)\b|`\s*(?:curl|wget)\b"),
     "pipes downloaded/foreign input into a shell/interpreter"),
    (re.compile(r"\brm\s+(?:(?:-\w*[rf]\w*|--recursive|--force)\s+)+"
                r"(?:/(?:\s|$|\*)|~(?:/|\s|$)|\"?\$HOME\b"
                r"|\.\.(?:/|\s|$)|\.(?:\s|$))"),
     "recursive forced delete of a root or home directory path"),
    (re.compile(r"\bchmod\s+(?:-\w+\s+)*(?:0?777|a\+rwx|o\+w)\b"),
     "world-writable chmod"),
    (re.compile(r"(?:^|[;&|]\s*|\bxargs\s+)(?:\S*/)?sudo\b"),
     "runs via sudo"),
    (re.compile(r"(?:^|[;&|]\s*)eval\b"), "evals constructed text"),
    (re.compile(r"(?:^|[;&|]\s*)(?:(?:env|printenv)(?=\s*(?:[|;&]|$))"
                r"|export\s+-p|declare\s+-x)\b"),
     "dumps the process environment"),
    (re.compile(r":\(\)\s*\{\s*:\|:&\s*\}\s*;?\s*:"),
     "fork bomb"),
    (re.compile(r"\bmkfs\b|\bdd\b[^;&|]*\bof=/dev/"),
     "writes a raw device/filesystem"),
    (re.compile(r">\s*/(?:etc|usr|bin|sbin|boot)/"),
     "redirects over a system path"),
)
_CREDENTIAL_FILE_RE = re.compile(
    r"(?:\.config/megacook/env\b|(?:^|[\s'\"=/])\.env\b|id_(?:rsa|ed25519)\b"
    r"|/etc/shadow\b|\.aws/credentials\b|\.ssh/)")
_SHELL_META_RE = re.compile(r"[;&|`]|\$\(|>>?|<<?|\|\|")
_ENV_DUMP_ARGV0 = {"env", "printenv"}


def _validate_command(command, timeout, hide):
    """plan_command when present, else run_command's pre-spawn checks.

    Returns (form, error_reason_or_None).  Error text from the validators
    is never propagated: it can echo config values.
    """
    if command in ("", None, []):
        return "none", None
    plan = getattr(_hooks, "plan_command", None)
    if callable(plan):
        try:
            plan(command, timeout, hide=hide)
        except Exception:
            return "invalid", "command fails hooks plan validation"
    else:
        if not _hooks.valid_hook_timeout(timeout):
            return "invalid", "hook timeout is outside the accepted range"
        if isinstance(command, str):
            if "\x00" in command:
                return "invalid", "shell command contains a NUL byte"
        elif isinstance(command, list) and command and command[0] \
                and all(isinstance(x, str) and "\x00" not in x
                        for x in command):
            pass
        else:
            return "invalid", "command must be a shell string or argv array"
    return ("shell" if isinstance(command, str) else "argv"), None


def _command_text(command):
    if isinstance(command, str):
        return command
    if isinstance(command, list):
        return " ".join(x for x in command if isinstance(x, str))
    return ""


def _shell_texts(command, form):
    """Texts a shell will interpret: the string itself, or an argv
    ``sh -c`` payload.  Plain argv metacharacters are data, not shell."""
    if form == "shell":
        return [command]
    if form == "argv" and command:
        base = os.path.basename(command[0])
        if base in ("sh", "bash", "dash", "zsh") and "-c" in command:
            idx = command.index("-c")
            if idx + 1 < len(command):
                return [command[idx + 1]]
    return []


def _content_reasons(command, form, sensitive_names):
    reasons, notes = [], []
    text = _command_text(command)
    for shell in _shell_texts(command, form):
        for pattern, why in _SHELL_DANGER:
            if pattern.search(shell) and why not in reasons:
                reasons.append(f"unsafe shell command: {why}")
        if _SHELL_META_RE.search(shell):
            notes.append("shell string: metacharacters are interpreted by "
                         "/bin/sh; argv form avoids that")
    if form == "argv" and command:
        base = os.path.basename(command[0])
        if base == "sudo":
            reasons.append("unsafe command: runs via sudo")
        if base in _ENV_DUMP_ARGV0 and not any(
                "=" not in a and not a.startswith("-")
                for a in command[1:]):
            reasons.append("unsafe command: dumps the process environment")
        if base == "rm" and any(
                re.fullmatch(r"-\w*[rf]\w*", a) for a in command[1:]) \
                and any(a in ("/", "/*", "~", "$HOME", "..")
                        for a in command[1:]):
            reasons.append("unsafe command: recursive forced delete of a "
                           "root or home directory path")
    referenced = {m.group(1) for m in _ENV_REF_RE.finditer(text)}
    referenced |= {m.group(1) for m in re.finditer(
        r"\bprintenv\s+([A-Za-z_][A-Za-z0-9_]*)", text)}
    for name in sorted(referenced & sensitive_names):
        reasons.append(f"references secret env name {name} "
                       "(stripped from hook children; never usable safely)")
    if _CREDENTIAL_RE.search(text):
        reasons.append("command contains a credential-shaped literal "
                       "(redacted)")
    if _CREDENTIAL_FILE_RE.search(text):
        reasons.append("command references a credential file path")
    urls = _URL_RE.findall(text)
    if urls:
        if _URL_PASSWORD_RE.search(text) or _URL_SECRET_PARAM_RE.search(text):
            reasons.append("URL destination embeds a credential (redacted)")
        else:
            notes.append(f"contains {len(urls)} URL destination(s); "
                         "host is not verified by sendguard")
    return reasons, notes


def _owner_and_policy(cfg, env):
    """(owner_or_None, policy, config_error_or_None); owner never reported."""
    sg = cfg.get("sendguard")
    if sg is None:
        sg = {}
    if not isinstance(sg, dict):
        return None, "exact", "sendguard config is not a table"
    policy = sg.get("plus_addressing", "exact")
    if policy not in ("exact", "strip"):
        return None, "exact", "sendguard plus_addressing policy is invalid"
    env_name = sg.get("owner_email_env") or "MEGACOOK_OWNER_EMAIL"
    if not isinstance(env_name, str) or not env_name \
            or "=" in env_name or "\x00" in env_name:
        return None, policy, "sendguard owner_email_env name is invalid"
    raw = ""
    if env is not None:
        value = env.get(env_name)
        raw = value.strip() if isinstance(value, str) else ""
    else:
        raw = os.environ.get(env_name, "").strip()
    if not raw and isinstance(sg.get("owner_email"), str):
        raw = sg["owner_email"].strip()
    if not raw:
        return None, policy, None
    try:
        return normalize_address(raw, policy), policy, None
    except SendGuardError:
        return None, policy, "configured owner address is invalid"


def _destination_reasons(destinations, embedded, owner, policy, owner_error):
    """Sendguard verdict over declared + in-command destinations."""
    checked = list(destinations) + list(embedded)
    if owner_error:
        return checked, 0, [owner_error]
    if not checked:
        return checked, 0, []
    if owner is None:
        return checked, 0, ["destination cannot be verified: owner address "
                            "is not configured"]
    allowed, reasons = 0, []
    for raw in checked:
        try:
            normalised = normalize_address(raw, policy)
        except SendGuardError:
            reasons.append("destination is not a valid address")
            continue
        if normalised != owner:
            reasons.append("destination is not the configured owner "
                           "(sendguard refuses unknown destinations)")
        else:
            allowed += 1
    return checked, allowed, sorted(set(reasons))


def audit_hooks(cfg, env=None, destinations=None) -> dict:
    """Audit alert/heartbeat hooks offline; see module docstring.

    ``env`` is authoritative when given (names/presence only are read);
    ``destinations`` optionally declares email destinations the hooks send
    to, vetted against the sendguard owner like embedded addresses.
    """
    if not isinstance(cfg, dict) or (env is not None
                                     and not isinstance(env, dict)):
        return {"verdict": "block",
                "reasons": ["config/env is not a table; audit fails closed"],
                "hooks": [], "secgate": {"routes": [], "route_count": 0,
                                         "env_names_present": []},
                "sendguard": {"owner_configured": False,
                              "plus_addressing": "exact",
                              "destinations_checked": 0,
                              "destinations_allowed": 0},
                "kill_switch_active": True,
                "summary": {"configured": 0, "allowed": 0, "blocked": 0}}

    if destinations is None:
        declared = []
    elif isinstance(destinations, str):
        declared = [destinations]
    elif isinstance(destinations, (list, tuple)):
        declared = list(destinations)
    else:
        declared = [destinations]  # non-address: destination check blocks

    # secgate.get_env strips values; a non-string env value must read as
    # absent, not crash the audit.
    clean_env = None if env is None else {
        k: v for k, v in env.items() if isinstance(v, str)}
    routes = _secgate.attempts(clean_env)
    env_names_present = sorted(
        name for name in _SECGATE_ENV_NAMES
        if (clean_env.get(name) if clean_env is not None
            else _secgate.get_env(name, None)))
    try:
        hidden = _hooks.secret_names(cfg)
        secret_error = None
    except Exception:
        hidden, secret_error = [], ("secret env config is malformed; "
                                    "hidden names cannot be proven")
    sensitive = _SENSITIVE_ENV_NAMES | set(hidden)
    owner, policy, owner_error = _owner_and_policy(cfg, env)
    security = cfg.get("security")
    kill_path = security.get("kill_switch_path") \
        if isinstance(security, dict) else None
    flag = env.get("MEGACOOK_KILL_SWITCH") if env is not None \
        else os.environ.get("MEGACOOK_KILL_SWITCH", "")
    kill_active = bool(kill_switch_active(kill_path)
                       or (isinstance(flag, str)
                           and flag.strip().lower() in ("1", "true", "yes")))

    sections = []
    for section, key, timeout_key, default_timeout in (
            ("alert", "hook", "timeout_seconds", 15),
            ("heartbeat", "on_peer_down", "hook_timeout_seconds", 15),
            ("heartbeat", "takeover_command", "hook_timeout_seconds", 15)):
        table = cfg.get(section)
        name = f"{section}.{key}"
        if table is None:
            sections.append((name, "", default_timeout, None))
        elif not isinstance(table, dict):
            sections.append((name, None, default_timeout,
                             f"{section} config is not a table"))
        else:
            sections.append((name, table.get(key, ""),
                             table.get(timeout_key, default_timeout), None))

    hooks_out, total_checked, total_allowed = [], 0, 0
    for name, command, timeout, section_error in sections:
        configured = command not in ("", None, [])
        form, error = ("invalid", section_error) if section_error \
            else _validate_command(command, timeout, hidden)
        reasons, notes = [], []
        if error:
            reasons.append(error)
        if configured:
            if secret_error:
                reasons.append(secret_error)
            if kill_active:
                reasons.append("kill switch is active; sends are refused")
            if not routes:
                reasons.append("no free secgate route configured; hook "
                               "cannot be vetted (secgate fails closed)")
            content_reasons, content_notes = _content_reasons(
                command, form, sensitive)
            reasons += content_reasons
            notes += content_notes
            embedded = _EMAIL_RE.findall(_command_text(command))
            checked, allowed, dest_reasons = _destination_reasons(
                declared, embedded, owner, policy, owner_error)
            total_checked += len(checked)
            total_allowed += allowed
            reasons += dest_reasons
            if not checked and owner is None and not owner_error:
                notes.append("no destination declared or embedded; "
                             "sendguard owner check not applied")
        else:
            notes.append("not configured; nothing would run")
        hooks_out.append({
            "name": name,
            "configured": bool(configured),
            "form": form,
            "verdict": "block" if reasons else "allow",
            "reasons": sorted(set(reasons)),
            "notes": sorted(set(notes)),
            "timeout_seconds": timeout
                if _hooks.valid_hook_timeout(timeout) else None,
            "hidden_secret_env_names": list(hidden),
        })

    blocked = sum(1 for h in hooks_out if h["verdict"] == "block")
    return {
        "verdict": "block" if blocked else "allow",
        "hooks": hooks_out,
        "secgate": {"routes": [f"{p}:{m}" for p, m in routes],
                    "route_count": len(routes),
                    "env_names_present": env_names_present},
        "sendguard": {"owner_configured": owner is not None,
                      "plus_addressing": policy,
                      "destinations_checked": total_checked,
                      "destinations_allowed": total_allowed},
        "kill_switch_active": kill_active,
        "summary": {"configured": sum(1 for h in hooks_out
                                      if h["configured"]),
                    "allowed": len(hooks_out) - blocked,
                    "blocked": blocked},
    }
