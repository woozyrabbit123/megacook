"""Offline credential hygiene audit: names, permissions, rotation order.

Composes three existing pieces without duplicating them:

* ``config`` -- the environment-variable *names* a configuration expects
  (``providers.*.api_key_env`` / ``account_id_env``, ``heartbeat.secret_env``,
  ``sendguard.owner_email_env``) and where the key file lives;
* ``freekeys`` -- the signup guide, used to cross-check those names and to
  tell the operator where a missing free key comes from;
* ``private_fs`` -- the permission standard it writes state with (0600
  files), applied here read-only to the key file and any extra paths.

Hard rules, by construction:

* Credential values are never read or echoed.  Presence is decided by
  membership tests against a collection of *names* only (the CLI passes
  ``os.environ`` itself; ``in`` on a mapping touches keys, never values),
  and the key file is only ``lstat``-ed, never opened.  A consequence,
  stated in every report: a name set to an empty string counts as present,
  and names that exist only inside the key file count as missing, because
  inspecting either would mean reading values.
* Nothing is changed: no chmod, no writes, no network.  Findings say what
  to fix; the operator fixes it.
* Malformed config entries fail closed as findings, and offending raw
  values are never echoed (an invalid "env name" may itself be a pasted
  secret or carry terminal escapes).

Usage: ``python -m megacook.credential_hygiene [--json] [--config PATH]
[--env-file PATH] [--path PATH ...] [--max-age-days N]``
Exit status: 0 clean, 1 findings at warn/error level, 2 usage/config error.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import stat
import sys
import time
import tomllib
from pathlib import Path

from . import freekeys
from .config import ENV_NAME, config_path, env_file_path

# The private_fs standard: state files are created 0600; their directory
# should be 0700.  Anything group/other-accessible is over-permissive.
PRIVATE_FILE_MODE = 0o600
PRIVATE_DIR_MODE = 0o700
MAX_EXTRA_PATHS = 64
MAX_PROVIDERS = 256
MAX_CONFIG_BYTES = 4 * 1024 * 1024
DEFAULT_ROTATION_MAX_AGE_DAYS = 90
_PROVIDER_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")
_PRESENCE_NOTE = (
    "presence is by environment-variable name only; values and key-file "
    "contents are never read, so an empty value counts as present and a "
    "name stored only in the key file counts as missing"
)


def _safe_text(value: str, limit: int = 512) -> str:
    """Printable-ASCII rendering for paths/subjects; never raw escapes."""
    cleaned = "".join(c if c.isprintable() else "?" for c in value)
    return cleaned if len(cleaned) <= limit else cleaned[:limit - 1] + "…"


def _finding(findings, severity, code, subject, detail):
    findings.append({"severity": severity, "code": code,
                     "subject": _safe_text(str(subject)),
                     "detail": _safe_text(str(detail), 1024)})


# -- expected env names from config -------------------------------------------

def _collect_expected(cfg):
    """Return (entries, findings, invalid_count).

    entries: env name -> {"env", "owners": [...], "enabled": bool}
    Only validated names/owners are kept; anything malformed is counted
    and reported generically, never echoed.
    """
    entries: dict[str, dict] = {}
    findings: list[dict] = []
    invalid = 0

    def add(env_name, owner, enabled):
        nonlocal invalid
        if not isinstance(env_name, str) or not ENV_NAME.fullmatch(env_name):
            invalid += 1
            _finding(findings, "warn", "invalid-env-name", owner,
                     "configured env var name is invalid; value not shown")
            return
        entry = entries.setdefault(env_name, {"env": env_name, "owners": [],
                                              "enabled": False})
        if owner not in entry["owners"]:
            entry["owners"].append(owner)
        entry["enabled"] = entry["enabled"] or bool(enabled)

    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        _finding(findings, "error", "invalid-config", "config",
                 "configuration is not a table; no env names could be read")
        return entries, findings, invalid + 1

    providers = cfg.get("providers", {})
    if not isinstance(providers, dict):
        invalid += 1
        _finding(findings, "error", "invalid-config", "providers",
                 "providers is not a table; provider env names not read")
        providers = {}
    if len(providers) > MAX_PROVIDERS:
        invalid += 1
        _finding(findings, "error", "invalid-config", "providers",
                 f"more than {MAX_PROVIDERS} providers; refusing to audit all")
        providers = dict(list(providers.items())[:MAX_PROVIDERS])

    for name, stanza in providers.items():
        if not isinstance(name, str) or not _PROVIDER_NAME.fullmatch(name):
            invalid += 1
            _finding(findings, "warn", "invalid-provider", "providers",
                     "a provider name is invalid; name not shown, stanza skipped")
            continue
        if not isinstance(stanza, dict):
            invalid += 1
            _finding(findings, "warn", "invalid-provider", name,
                     "provider stanza is not a table; skipped")
            continue
        enabled = stanza.get("enabled", True)
        if not isinstance(enabled, bool):
            invalid += 1
            _finding(findings, "warn", "invalid-provider", name,
                     "enabled is not boolean; treated as enabled (fail closed)")
            enabled = True
        anonymous = stanza.get("anonymous", False)
        if not isinstance(anonymous, bool):
            invalid += 1
            _finding(findings, "warn", "invalid-provider", name,
                     "anonymous is not boolean; treated as keyed (fail closed)")
            anonymous = False
        if anonymous:
            continue  # keyless lane: no credential expected
        add(stanza.get("api_key_env"), name, enabled)
        if "account_id_env" in stanza:
            add(stanza.get("account_id_env"), name, enabled)

    heartbeat = cfg.get("heartbeat")
    if isinstance(heartbeat, dict):
        hb_enabled = heartbeat.get("enabled", False)
        if not isinstance(hb_enabled, bool):
            invalid += 1
            _finding(findings, "warn", "invalid-config", "heartbeat",
                     "enabled is not boolean; treated as enabled (fail closed)")
            hb_enabled = True
        if hb_enabled:
            add(heartbeat.get("secret_env", "MEGACOOK_HEARTBEAT_SECRET"),
                "heartbeat", True)
    elif heartbeat is not None:
        invalid += 1
        _finding(findings, "warn", "invalid-config", "heartbeat",
                 "heartbeat is not a table; its secret env name not read")

    sendguard = cfg.get("sendguard")
    if isinstance(sendguard, dict):
        owner_email = sendguard.get("owner_email", "")
        if not (isinstance(owner_email, str) and owner_email.strip()):
            # No address configured directly, so it must come from the env
            # name.  The address itself is never echoed either way.
            add(sendguard.get("owner_email_env", "MEGACOOK_OWNER_EMAIL"),
                "sendguard", True)
    elif sendguard is not None:
        invalid += 1
        _finding(findings, "warn", "invalid-config", "sendguard",
                 "sendguard is not a table; its env name not read")

    for entry in entries.values():
        entry["owners"].sort()
    return entries, findings, invalid


def expected_env_names(cfg) -> list[dict]:
    """Validated env names the config expects: [{env, owners, enabled}]."""
    entries, _, _ = _collect_expected(cfg)
    return [{"env": e["env"], "owners": list(e["owners"]),
             "enabled": e["enabled"]}
            for e in sorted(entries.values(), key=lambda e: e["env"])]


def _guide_by_provider(findings):
    try:
        freekeys.validate_guide()
    except Exception:
        _finding(findings, "error", "guide-invalid", "freekeys",
                 "free-key guide failed validation; signup hints omitted")
        return {}
    return {item.provider: item for item in freekeys.guide()}


def _guide_cross_check(cfg, entries, findings):
    """Config names vs the freekeys guide: drift is a hygiene finding."""
    guide = _guide_by_provider(findings)
    providers = cfg.get("providers", {}) if isinstance(cfg, dict) else {}
    if not isinstance(providers, dict):
        providers = {}
    for name, item in guide.items():
        stanza = providers.get(name)
        if not isinstance(stanza, dict):
            _finding(findings, "info", "guide-provider-not-configured", name,
                     f"free provider not in config; its key would be {item.env}")
            continue
        if stanza.get("anonymous") is True:
            continue
        configured = stanza.get("api_key_env")
        if isinstance(configured, str) and ENV_NAME.fullmatch(configured) \
                and configured != item.env:
            _finding(findings, "warn", "guide-mismatch", name,
                     f"config reads {configured} but the free-key guide "
                     f"documents {item.env}; one of them is stale")
        configured_account = stanza.get("account_id_env")
        if item.account_env and isinstance(configured_account, str) \
                and ENV_NAME.fullmatch(configured_account) \
                and configured_account != item.account_env:
            _finding(findings, "warn", "guide-mismatch", name,
                     f"config reads account id from {configured_account} but "
                     f"the guide documents {item.account_env}")
    return guide


# -- file permissions (lstat only, never opened) ------------------------------

def _audit_path(path: Path, role: str, now: float, findings) -> dict:
    display = _safe_text(str(path))
    entry = {"path": display, "role": role, "exists": False, "kind": "missing",
             "mode": None, "over_permissive": False, "hardlinks": None,
             "owner_is_self": None, "age_days": None}
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        severity = "warn" if role == "extra" else "info"
        _finding(findings, severity, "missing-file", display,
                 "path does not exist" + ("; key file is optional if keys "
                 "are exported" if role == "env-file" else ""))
        return entry
    except OSError:
        _finding(findings, "warn", "unreadable-path", display,
                 "path cannot be stat-ed; permissions unknown")
        entry["kind"] = "unknown"
        return entry

    entry["exists"] = True
    mode = stat.S_IMODE(info.st_mode)
    entry["mode"] = f"0o{mode:03o}"
    entry["hardlinks"] = info.st_nlink
    try:
        entry["owner_is_self"] = info.st_uid == os.geteuid()
    except AttributeError:  # non-POSIX; megacook is Linux-only, stay safe
        entry["owner_is_self"] = None
    if info.st_mtime > now:
        _finding(findings, "warn", "future-mtime", display,
                 "modification time is in the future; age is untrustworthy")
        entry["age_days"] = 0
    else:
        entry["age_days"] = int((now - info.st_mtime) // 86400)

    if stat.S_ISLNK(info.st_mode):
        entry["kind"] = "symlink"
        entry["over_permissive"] = True
        _finding(findings, "error", "symlink", display,
                 "credential path is a symlink; target not followed or audited")
        entry["age_days"] = None  # link mtime says nothing about the key
        return entry
    if stat.S_ISDIR(info.st_mode):
        entry["kind"] = "directory"
        expected = PRIVATE_DIR_MODE
    elif stat.S_ISREG(info.st_mode):
        entry["kind"] = "file"
        expected = PRIVATE_FILE_MODE
    else:
        entry["kind"] = "other"
        entry["over_permissive"] = True
        _finding(findings, "error", "not-regular-file", display,
                 "credential path is not a regular file or directory")
        return entry

    if mode & 0o077 or mode & 0o7000:
        entry["over_permissive"] = True
        _finding(findings, "error", "over-permissive", display,
                 f"mode {entry['mode']} is wider than the private_fs "
                 f"standard 0o{expected:03o}; chmod it yourself, "
                 "this audit changes nothing")
    if entry["kind"] == "file" and info.st_nlink > 1:
        _finding(findings, "warn", "hardlink", display,
                 f"file has {info.st_nlink} hard links; another path "
                 "reaches the same credential material")
    if entry["owner_is_self"] is False:
        _finding(findings, "warn", "foreign-owner", display,
                 "path is not owned by the current user")
    return entry


# -- the audit ------------------------------------------------------------------

def audit(cfg=None, *, present_names=(), env_file=None, extra_paths=(),
          now=None, rotation_max_age_days=DEFAULT_ROTATION_MAX_AGE_DAYS) -> dict:
    """Audit credential hygiene.  Read-only; values are never touched.

    ``present_names`` is a collection of env var *names* that are set
    (membership is the only operation used, so passing ``os.environ``
    never reads a value).  ``env_file`` defaults to the configured key
    file path and is only ``lstat``-ed, as is its parent directory and
    each of ``extra_paths``.
    """
    if isinstance(present_names, (str, bytes)) \
            or not hasattr(present_names, "__contains__"):
        raise ValueError("present_names must be a collection of names")
    if isinstance(rotation_max_age_days, bool) \
            or not isinstance(rotation_max_age_days, int) \
            or not 1 <= rotation_max_age_days <= 3650:
        raise ValueError("rotation_max_age_days must be an int in 1..3650")
    if now is None:
        now = time.time()
    if isinstance(now, bool) or not isinstance(now, (int, float)) \
            or not math.isfinite(now):
        raise ValueError("now must be a finite epoch timestamp")
    extra_paths = list(extra_paths)
    if len(extra_paths) > MAX_EXTRA_PATHS:
        raise ValueError(f"at most {MAX_EXTRA_PATHS} extra paths")
    for p in extra_paths:
        if not isinstance(p, (str, Path)) or not str(p):
            raise ValueError("extra paths must be non-empty paths")
    if env_file is not None and (not isinstance(env_file, (str, Path))
                                 or not str(env_file)):
        raise ValueError("env_file must be a non-empty path")

    entries, findings, invalid = _collect_expected(cfg)
    guide = _guide_cross_check(cfg, entries, findings)
    guide_by_env = {}
    for item in guide.values():
        guide_by_env[item.env] = item
        if item.account_env:
            guide_by_env[item.account_env] = item

    key_file = env_file_path(env_file) if env_file is not None \
        else env_file_path()
    files = [_audit_path(key_file, "env-file", now, findings),
             _audit_path(key_file.parent, "env-file-dir", now, findings)]
    seen_paths = {files[0]["path"], files[1]["path"]}
    for p in extra_paths:
        path = Path(p).expanduser()
        if _safe_text(str(path)) in seen_paths:
            continue
        seen_paths.add(_safe_text(str(path)))
        files.append(_audit_path(path, "extra", now, findings))

    present, missing = [], []
    for env_name in sorted(entries):
        entry = entries[env_name]
        try:
            is_present = env_name in present_names  # names only, no values
        except Exception:
            raise ValueError("present_names membership check failed") from None
        if is_present:
            present.append(env_name)
        else:
            item = guide_by_env.get(env_name)
            missing.append({
                "env": env_name, "providers": list(entry["owners"]),
                "enabled": entry["enabled"],
                "label": item.label if item else None,
                "signup": item.signup if item else None,
            })
            if entry["enabled"]:
                hint = f"; free key: {item.signup}" if item else ""
                _finding(findings, "warn", "missing-credential", env_name,
                         "enabled owner(s) " + ", ".join(entry["owners"])
                         + " expect this name, but it is not set" + hint)
        if len(entry["owners"]) > 1:
            _finding(findings, "warn", "shared-credential", env_name,
                     "one credential is shared by "
                     + ", ".join(entry["owners"])
                     + "; rotating it affects all of them")

    # Rotation order: exposed first, then overdue (oldest first), then
    # unknown age, then fresh (oldest first); env name breaks ties.
    env_entry, dir_entry = files[0], files[1]
    exposed = env_entry["over_permissive"] or dir_entry["over_permissive"] \
        or (env_entry["hardlinks"] or 1) > 1
    age_days = env_entry["age_days"] if env_entry["kind"] == "file" else None
    rotation = []
    for env_name in present:
        reasons, due = [], False
        if exposed:
            due = True
            reasons.append("credential file or its directory is "
                           "over-permissive, linked or shared; rotate if "
                           "this credential is stored there")
        if age_days is None:
            reasons.append("age unknown (no regular key file to date it); "
                           "verify manually")
            rank = 2
        elif age_days > rotation_max_age_days:
            due = True
            reasons.append(f"key file is {age_days} days old, over the "
                           f"{rotation_max_age_days}-day rotation limit")
            rank = 1
        else:
            reasons.append(f"key file is {age_days} days old, within the "
                           f"{rotation_max_age_days}-day rotation limit")
            rank = 3
        if exposed:
            rank = 0
        owners = entries[env_name]["owners"]
        if len(owners) > 1:
            reasons.append(f"shared by {len(owners)} owners; widest blast "
                           "radius rotates first")
        rotation.append({"env": env_name, "providers": list(owners),
                         "due": due, "age_days": age_days,
                         "reasons": reasons, "_rank": rank})
    rotation.sort(key=lambda r: (r["_rank"], -len(r["providers"]),
                                 -(r["age_days"] or 0), r["env"]))
    for item in rotation:
        del item["_rank"]

    findings.sort(key=lambda f: ({"error": 0, "warn": 1, "info": 2}[f["severity"]],
                                 f["code"], f["subject"]))
    ok = not any(f["severity"] in ("error", "warn") for f in findings)
    return {
        "ok": ok,
        "presence_note": _PRESENCE_NOTE,
        "present": present,
        "missing": missing,
        "files": files,
        "rotation": rotation,
        "findings": findings,
        "summary": {
            "expected": len(entries),
            "present": len(present),
            "missing": len(missing),
            "missing_enabled": sum(1 for m in missing if m["enabled"]),
            "files_audited": len(files),
            "over_permissive_files": sum(1 for f in files if f["over_permissive"]),
            "rotation_due": sum(1 for r in rotation if r["due"]),
            "invalid_entries": invalid,
        },
    }


def render_text(report: dict) -> str:
    lines = ["Credential hygiene audit (offline; values never read, "
             "nothing changed)",
             f"Note: {report['presence_note']}.",
             f"Present ({len(report['present'])}): "
             + (", ".join(report["present"]) or "none")]
    lines.append(f"Missing ({len(report['missing'])}):")
    for m in report["missing"]:
        state = "enabled" if m["enabled"] else "disabled"
        hint = f"  free key: {m['signup']}" if m["signup"] else ""
        lines.append(f"  {m['env']} ({state}; {', '.join(m['providers'])}){hint}")
    lines.append("Files:")
    for f in report["files"]:
        lines.append(f"  {f['path']} [{f['role']}] {f['kind']} "
                     f"mode={f['mode'] or '-'}"
                     + (" OVER-PERMISSIVE" if f["over_permissive"] else ""))
    lines.append("Rotation order (most urgent first):")
    for r in report["rotation"]:
        lines.append(f"  {r['env']}: {'DUE' if r['due'] else 'ok'} - "
                     + "; ".join(r["reasons"]))
    lines.append("Findings:")
    for f in report["findings"]:
        lines.append(f"  [{f['severity']}] {f['code']} {f['subject']}: {f['detail']}")
    lines.append("Verdict: " + ("clean" if report["ok"] else "action needed"))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="megacook.credential_hygiene",
        description="Offline credential hygiene audit: env names, key-file "
                    "permissions and rotation order. Values are never read "
                    "and nothing is changed.")
    parser.add_argument("--config", help="config TOML (default: discovered)")
    parser.add_argument("--env-file", help="key file to stat (never opened)")
    parser.add_argument("--path", action="append", default=[],
                        help="extra credential path to stat (repeatable)")
    parser.add_argument("--max-age-days", type=int,
                        default=DEFAULT_ROTATION_MAX_AGE_DAYS,
                        help="rotation age limit in days (default 90)")
    parser.add_argument("--json", action="store_true", help="JSON report")
    args = parser.parse_args(argv)

    try:
        path = Path(args.config).expanduser() if args.config else config_path()
        if path.stat().st_size > MAX_CONFIG_BYTES:
            raise ValueError("config too large")
        with path.open("rb") as fh:
            cfg = tomllib.load(fh)
    except Exception:
        # Never echo the exception: a TOML parse error quotes the offending
        # line, which may itself contain a pasted secret.
        error = {"ok": False, "error": "cannot read config"}
        print(json.dumps(error) if args.json else "error: cannot read config",
              file=sys.stdout if args.json else sys.stderr)
        return 2
    try:
        # os.environ itself: membership tests touch names, never values.
        report = audit(cfg, present_names=os.environ, env_file=args.env_file,
                       extra_paths=args.path,
                       rotation_max_age_days=args.max_age_days)
    except ValueError as exc:
        error = {"ok": False, "error": str(exc)}
        print(json.dumps(error) if args.json else f"error: {exc}",
              file=sys.stdout if args.json else sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True) if args.json
          else render_text(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
