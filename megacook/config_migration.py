"""Offline config migration plan: what an old config.toml is missing.

Composes the packaged template (``megacook/config.toml``), the built-in
defaults (:data:`megacook.config.OPTIONAL_DEFAULTS` plus every default
``config.validate`` fills in) and validation itself into one read-only plan::

    python3 -m megacook.config_migration                 # human summary
    python3 -m megacook.config_migration --json          # machine-readable
    python3 -m megacook.config_migration --config PATH   # a specific file

The plan lists missing new keys (with the safe default that would be added),
renamed keys (explicit registry plus probable old-name suggestions),
deprecated/unknown keys, type mismatches and secrets sitting in the config,
then orders the migration steps: secret hygiene, renames, additions,
removals, re-validate.  It also previews, in memory only, whether applying
just the safe steps would make the config validate.

Nothing is ever written, no network is touched, and user values are never
echoed: findings carry key paths only, defaults come from the packaged
template, and validation errors are scrubbed of any secret-looking values
found in the config.  Exit codes: 0 = up to date, 1 = plan needs attention,
2 = config/template unreadable or unparseable.
"""
from __future__ import annotations

import argparse
import copy
import difflib
import json
import math
import os
import re
import stat
import sys
import tomllib
import urllib.parse
from pathlib import Path

from . import config as config_mod

MAX_CONFIG_BYTES = 4 * 1024 * 1024
MAX_DEPTH = 16
MAX_LEAVES = 5000
MAX_KEY_CHARS = 128

# Explicit rename registry: old dotted path -> new dotted path.  Empty today:
# no key has been renamed yet.  When one is, add it here and old configs get
# a rename step instead of an add-plus-remove pair.  Probable renames are
# also suggested heuristically (see _possible_renames) as manual review.
RENAMES: dict[str, str] = {}

# Explicit deprecations: dotted path -> reason.  Paid providers are added
# automatically from config.PAID_PROVIDERS (refused by the free allowlist).
DEPRECATED: dict[str, str] = {}

# Subkeys config.validate accepts inside a [roles.<name>] table (the template
# ships roles commented out, so these cannot be derived from it).
_ROLE_KEYS = frozenset(
    {"max_output_tokens", "model", "reasoning_effort", "priority"})

# "token" only as a whole component: max_output_tokens is a limit, not a secret.
_SECRET_KEY = re.compile(
    r"api[_-]?key|secret|password|passwd|(?<![a-z])token(?![a-z])"
    r"|credential|private[_-]?key|authorization|auth[_-]?key", re.IGNORECASE)
_ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]*")
# Secrets the config format itself defines a home for: reported (never
# echoed) but not treated as hygiene failures.
_CONFIGURED_SECRETS = frozenset({("nodes", "join_token")})
_PERSONAL_PATHS = frozenset({
    ("sendguard", "owner_email"),
    ("security", "redact_denylist"),
    ("security", "private_markers"),
})
# Sections whose defaults change the security/provider posture: adding a
# missing key there is always a human decision, never a silent safe default.
_MANUAL_SECTIONS = frozenset({"security", "providers"})
_MANUAL_KEYS = frozenset({"hook", "command", "url", "token_env", "bin"})


class MigrationError(ValueError):
    """Config/template could not be read or parsed (message carries no values)."""


def _dotted(path) -> str:
    return ".".join(path)


def _split(dotted: str) -> tuple:
    parts = tuple(dotted.split("."))
    if not dotted or any(not p for p in parts):
        raise ValueError(f"invalid dotted config path {dotted!r}")
    return parts


def _flatten(cfg, what: str):
    """(leaves, tables): tuple-path -> value, and the set of table paths.

    Iterative and bounded: a planted config cannot exhaust the stack or
    memory, and non-string keys fail closed without echoing anything.
    """
    if not isinstance(cfg, dict):
        raise ValueError(f"{what} must be a table")
    leaves, tables = {}, set()
    stack = [((), cfg)]
    while stack:
        path, node = stack.pop()
        if len(path) > MAX_DEPTH:
            raise ValueError(f"{what} is nested too deeply (over {MAX_DEPTH} tables)")
        tables.add(path)
        for key, value in node.items():
            if not isinstance(key, str) or len(key) > MAX_KEY_CHARS:
                raise ValueError(f"{what} keys must be short strings")
            child = path + (key,)
            if isinstance(value, dict):
                stack.append((child, value))
            else:
                _check_value_bounds(value, what)
                leaves[child] = value
                if len(leaves) > MAX_LEAVES:
                    raise ValueError(f"{what} has too many keys (over {MAX_LEAVES})")
    return leaves, tables


def _check_value_bounds(value, what: str) -> None:
    """Lists (model tables etc.) are leaves, but still bounded: a deeply
    nested or huge list must fail closed here, not inside deepcopy later."""
    if not isinstance(value, list):
        return
    stack, total = [(0, value)], 0
    while stack:
        depth, node = stack.pop()
        if depth > MAX_DEPTH:
            raise ValueError(f"{what} is nested too deeply (over {MAX_DEPTH} tables)")
        if isinstance(node, list):
            total += len(node)
            if total > MAX_LEAVES * 4:
                raise ValueError(f"{what} has too many list entries")
            stack.extend((depth + 1, item) for item in node)
        elif isinstance(node, dict):
            total += len(node)
            if total > MAX_LEAVES * 4:
                raise ValueError(f"{what} has too many list entries")
            stack.extend((depth + 1, item) for item in node.values())


def _safe_default(path, value):
    """Template/default value safe to print, or (None, True) when redacted."""
    if _SECRET_KEY.search(path[-1]) and not path[-1].endswith("_env"):
        return None, True
    if isinstance(value, bool) or value is None or isinstance(value, int):
        return value, False
    if isinstance(value, float):
        return (value if math.isfinite(value) else repr(value)), False
    if isinstance(value, str):
        return (value if len(value) <= 200 else value[:200] + "…"), False
    if isinstance(value, list):
        if all(isinstance(v, (str, int, float, bool)) or v is None for v in value):
            return [_safe_default(path, v)[0] for v in value[:64]], False
        return {"count": len(value)}, False
    # TOML dates/times and anything else: its ISO/text form, capped.
    text = value.isoformat() if hasattr(value, "isoformat") else type(value).__name__
    return text[:200], False


def _safety(path, value) -> str:
    if path[0] in _MANUAL_SECTIONS:
        return "manual_review"
    if path[-1] in _MANUAL_KEYS or path[-1].endswith("_command"):
        return "manual_review"
    if _SECRET_KEY.search(path[-1]) and not path[-1].endswith("_env"):
        return "manual_review"
    if isinstance(value, list) and any(isinstance(v, dict) for v in value):
        return "manual_review"
    return "safe_default"


def _scrub(text, secrets) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "<redacted>")
    return text[:300]


def _validate(cfg, secrets):
    try:
        return config_mod.validate(copy.deepcopy(cfg)), None
    except Exception as exc:  # ConfigError, RecursionError, ZoneInfo errors…
        return None, _scrub(str(exc) or type(exc).__name__, secrets)


def _scan_secrets(cfg):
    """Secret/personal findings (paths only) plus values to scrub from text."""
    findings, scrub = [], set()
    stack = [((), cfg)]
    seen = 0
    while stack:
        path, node = stack.pop()
        seen += 1
        if seen > MAX_LEAVES * 4:
            break
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(key, str):
                    stack.append((path + (key,), value))
            continue
        if isinstance(node, list):
            for item in node[:256]:
                stack.append((path, item))
            continue
        if not path:
            continue
        key = path[-1]
        # Scrub set for any text we emit (validation errors can quote user
        # values, e.g. an unknown provider name): every long string, plus
        # shorter ones under secret/personal keys.  Valid env-var names are
        # public identifiers and stay readable.
        if isinstance(node, str) and len(scrub) < MAX_LEAVES and not (
                key.endswith("_env") and _ENV_NAME.fullmatch(node.strip())):
            if len(node) >= 12 or (len(node) >= 4 and (
                    _SECRET_KEY.search(key) or path in _PERSONAL_PATHS)):
                scrub.add(node)
        if isinstance(node, str) and "://" in node:
            try:
                parts = urllib.parse.urlsplit(node)
            except ValueError:
                parts = None
            if parts is not None and (parts.username or parts.password):
                if parts.password:
                    scrub.add(parts.password)
                findings.append({"path": path, "kind": "credential_in_url"})
                continue
        if not node or (isinstance(node, str) and not node.strip()):
            continue
        if key.endswith("_env"):
            if isinstance(node, str) and not _ENV_NAME.fullmatch(node.strip()):
                # An *_env key must name a variable; anything else looks
                # like the secret itself pasted into the config.
                scrub.add(node)
                findings.append({"path": path, "kind": "secret_in_config"})
        elif _SECRET_KEY.search(key):
            kind = ("configured_secret" if path in _CONFIGURED_SECRETS
                    else "secret_in_config")
            findings.append({"path": path, "kind": kind})
        elif path in _PERSONAL_PATHS:
            findings.append({"path": path, "kind": "personal_data"})
    # One finding per (path, kind); lists can repeat a path.
    unique = {(f["path"], f["kind"]): f for f in findings}
    return [unique[k] for k in sorted(unique)], scrub


def _get(cfg, path):
    node = cfg
    for part in path:
        if not isinstance(node, dict) or part not in node:
            return None, False
        node = node[part]
    return node, True


def _set(cfg, path, value) -> bool:
    node = cfg
    for part in path[:-1]:
        nxt = node.get(part)
        if nxt is None:
            nxt = node[part] = {}
        if not isinstance(nxt, dict):
            return False
        node = nxt
    node[path[-1]] = value
    return True


def _delete(cfg, path) -> bool:
    node = cfg
    for part in path[:-1]:
        if not isinstance(node.get(part), dict):
            return False
        node = node[part]
    if path[-1] not in node:
        return False
    del node[path[-1]]
    return True


class _Universe:
    """Every key the current release knows, from template + defaults."""

    def __init__(self, template, secrets):
        self.template = template
        self.raw_leaves, self.raw_tables = _flatten(template, "template")
        validated, self.template_error = _validate(template, secrets)
        if validated is None:
            try:
                validated = config_mod.apply_defaults(copy.deepcopy(template))
            except Exception:
                validated = copy.deepcopy(template)
        self.validated = validated
        val_leaves, val_tables = _flatten(validated, "template")
        opt_leaves, opt_tables = _flatten(
            config_mod.OPTIONAL_DEFAULTS, "defaults")
        self.known_leaves = {**opt_leaves, **val_leaves, **self.raw_leaves}
        self.known_tables = self.raw_tables | val_tables | opt_tables
        self.default_only = {
            p: v for p, v in {**opt_leaves, **val_leaves}.items()
            if p not in self.raw_leaves}
        # Subpaths a provider stanza may carry, unioned across the template
        # (monthly only exists on cohere, neurons_daily on cloudflare, …).
        self.provider_subpaths = set()
        for path in list(self.known_leaves) + list(self.known_tables):
            if len(path) > 2 and path[0] == "providers":
                self.provider_subpaths.add(path[2:])

    def expected_kind(self, path):
        """'leaf', 'table' or None (unknown) for a user path."""
        if path in self.known_tables:
            return "table"
        if path in self.known_leaves:
            return "leaf"
        if len(path) >= 2 and path[0] == "providers":
            if len(path) == 2:
                return "table"
            rest = path[2:]
            if rest in self.provider_subpaths:
                return ("table" if any(
                    len(p) > len(rest) and p[:len(rest)] == rest
                    for p in self.provider_subpaths) else "leaf")
            return None
        if len(path) >= 2 and path[0] == "roles":
            if len(path) == 2:
                return "table"
            return "leaf" if len(path) == 3 and path[2] in _ROLE_KEYS else None
        if len(path) == 2 and path[0] == "extra_providers":
            return "leaf"
        if len(path) == 3 and path[:2] in (
                ("routing", "prefer"), ("security", "send_recipient_paths")):
            return "leaf"
        return None


def _is_dynamic_template_path(path) -> bool:
    """Template paths whose presence is the user's choice, not a gap."""
    return (path[0] in ("providers", "roles", "extra_providers")
            or path[:2] in (("routing", "prefer"),
                            ("security", "send_recipient_paths")))


def _covered_by_default(template, missing_paths):
    """Missing keys validate() would fill in anyway, probed per section.

    Deletes the missing keys from a template copy and re-validates: keys
    that reappear with the template value are covered by a built-in
    default, so adding them is explicitness, not a repair.
    """
    covered = set()
    groups = {}
    for path in missing_paths:
        key = path[:2] if path[0] == "providers" else path[:1]
        groups.setdefault(key, []).append(path)
    for paths in groups.values():
        probe = copy.deepcopy(template)
        for path in paths:
            _delete(probe, path)
        validated, error = _validate(probe, set())
        if validated is None:
            continue
        for path in paths:
            value, present = _get(validated, path)
            wanted, _ = _get(template, path)
            if present and value == wanted:
                covered.add(path)
    return covered


def _possible_renames(unknown_paths, missing_paths):
    """Probable old-name -> new-name pairs in the same table.  Suggestions
    only: every pair is a manual-review step, never applied silently to a
    real file (the in-memory preview does apply them, and says so)."""
    scored = []
    for old in unknown_paths:
        for new in missing_paths:
            if old[:-1] != new[:-1] or old[-1] == new[-1]:
                continue
            old_tokens = set(old[-1].split("_"))
            new_tokens = set(new[-1].split("_"))
            if old_tokens < new_tokens or new_tokens < old_tokens:
                score = 0.9
            else:
                score = difflib.SequenceMatcher(None, old[-1], new[-1]).ratio()
            if score >= 0.82:
                scored.append((score, old, new))
    pairs, used_old, used_new = [], set(), set()
    for score, old, new in sorted(scored, reverse=True):
        if old in used_old or new in used_new:
            continue
        used_old.add(old)
        used_new.add(new)
        pairs.append((old, new, round(score, 2)))
    return pairs


def build_plan(user_cfg, template_cfg=None, *, renames=None, deprecated=None) -> dict:
    """Migration plan for ``user_cfg`` against the packaged template.

    ``renames``/``deprecated`` override the module registries (dotted path
    mappings).  Pure: inputs are not mutated and nothing is written.
    """
    if template_cfg is None:
        template_cfg = _read_toml(config_mod.DEFAULT_TEMPLATE)
    user_leaves, user_tables = _flatten(user_cfg, "config")
    secrets, scrub = _scan_secrets(user_cfg)
    universe = _Universe(template_cfg, scrub)

    rename_map = {_split(k): _split(v)
                  for k, v in (RENAMES if renames is None else renames).items()}
    for old, new in rename_map.items():
        if old == new or new in rename_map:
            raise ValueError("rename registry must not contain cycles")
    deprecated_map = {_split(k): v for k, v in
                      (DEPRECATED if deprecated is None else deprecated).items()}
    for paid in sorted(config_mod.PAID_PROVIDERS):
        deprecated_map.setdefault(
            ("providers", paid),
            "paid provider refused by the free allowlist; remove the stanza")

    def present(path):
        return path in user_leaves or path in user_tables

    def under(path, roots):
        return any(path[:len(r)] == r for r in roots)

    # --- type mismatches -------------------------------------------------
    mismatches = []
    for path in sorted(user_tables - {()}):
        if universe.expected_kind(path) == "leaf":
            mismatches.append(path)
    for path in sorted(user_leaves):
        if universe.expected_kind(path) == "table":
            mismatches.append(path)
    mismatch_roots = tuple(mismatches)

    # --- deprecated / renamed present in the user config -----------------
    deprecated_found = [
        {"path": _dotted(p), "reason": _scrub(str(r), scrub)}
        for p, r in sorted(deprecated_map.items()) if present(p)]
    deprecated_roots = tuple(p for p in deprecated_map if present(p))

    renamed_found = []
    for old, new in sorted(rename_map.items()):
        if present(old):
            renamed_found.append({
                "from": _dotted(old), "to": _dotted(new),
                "conflict": present(new),
                "safety": "manual_review" if present(new) else "safe"})
    rename_old_roots = tuple(o for o in rename_map if present(o))
    rename_satisfied = {n for o, n in rename_map.items()
                        if present(o) and not present(n)}

    # --- unknown keys ------------------------------------------------------
    unknown_paths = [
        p for p in sorted(user_leaves)
        if universe.expected_kind(p) is None
        and not under(p, mismatch_roots + deprecated_roots + rename_old_roots)]

    # --- missing keys ------------------------------------------------------
    missing_paths = []
    for path in sorted(universe.raw_leaves):
        if present(path) or path in rename_satisfied:
            continue
        if under(path, mismatch_roots):
            continue
        if _is_dynamic_template_path(path):
            # Only flag subkeys of a provider stanza the user already has.
            if not (path[0] == "providers" and path[:2] in user_tables):
                continue
        missing_paths.append(path)
    covered = _covered_by_default(template_cfg, missing_paths)

    # Probable renames pair unknown leaves with missing leaves, and whole
    # unknown sections whose subkeys match a missing section.
    secret_paths = {s["path"] for s in secrets
                    if s["kind"] in ("secret_in_config", "credential_in_url")}
    pairs = _possible_renames(
        [p for p in unknown_paths if p not in secret_paths], missing_paths)
    paired_old = {o for o, _, _ in pairs}
    paired_new = {n for _, n, _ in pairs}
    section_pairs = []
    missing_sections = {p[:-1] for p in missing_paths if len(p) == 2}
    for table in sorted(t for t in user_tables if len(t) == 1):
        if universe.expected_kind(table) is not None:
            continue
        subkeys = {p[1] for p in unknown_paths if p[:1] == table and len(p) == 2}
        for section in sorted(missing_sections):
            wanted = {p[1] for p in missing_paths if p[:-1] == section}
            overlap = subkeys & wanted
            if len(overlap) >= 2 and len(overlap) >= 0.5 * min(len(subkeys), len(wanted)):
                section_pairs.append((table, section, sorted(overlap)))
                paired_old |= {(table[0], k) for k in overlap}
                paired_new |= {(section[0], k) for k in overlap}
                break

    missing = []
    for path in missing_paths:
        value = universe.raw_leaves[path]
        shown, redacted = _safe_default(path, value)
        entry = {
            "path": _dotted(path),
            "default": shown,
            "safety": _safety(path, value),
            "source": "template",
            "section_missing": len(path) > 1 and path[:-1] not in user_tables,
            "covered_by_builtin_default": path in covered,
        }
        if redacted:
            entry["default_redacted"] = True
        missing.append(entry)

    default_covered = []
    for path in sorted(universe.default_only):
        if present(path) or under(path, mismatch_roots):
            continue
        if _is_dynamic_template_path(path) and not (
                path[0] == "providers" and path[:2] in user_tables):
            continue
        shown, redacted = _safe_default(path, universe.default_only[path])
        entry = {"path": _dotted(path), "default": shown, "source": "builtin_default"}
        if redacted:
            entry["default_redacted"] = True
        default_covered.append(entry)

    possible = [{"from": _dotted(o), "to": _dotted(n), "confidence": score,
                 "safety": "manual_review"} for o, n, score in pairs]
    possible += [{"from": _dotted(o), "to": _dotted(n), "confidence": 0.9,
                  "safety": "manual_review", "section": True,
                  "keys": keys} for o, n, keys in section_pairs]

    # --- ordered steps -------------------------------------------------------
    steps = []

    def step(action, path, safety, detail, **extra):
        steps.append({"action": action, "path": _dotted(path),
                      "safety": safety, "detail": detail, **extra})

    for finding in secrets:
        if finding["kind"] in ("secret_in_config", "credential_in_url"):
            step("remove_secret", finding["path"], "manual_review",
                 "secret value in the config file; move it to the env file "
                 "(chmod 600) and rotate it — the value is not shown here")
    for entry in renamed_found:
        step("rename", _split(entry["from"]), entry["safety"],
             ("both old and new keys are set; keep the new one and remove "
              "the old" if entry["conflict"] else "rename to the current key"),
             to=entry["to"])
    for old, new, _score in pairs:
        step("rename", old, "manual_review",
             "probable old name of the missing key; confirm before renaming",
             to=_dotted(new))
    for old, new, keys in section_pairs:
        step("rename", old, "manual_review",
             "probable old section name; confirm before renaming",
             to=_dotted(new), keys=keys)
    for entry in missing:
        path = _split(entry["path"])
        if path in paired_new:
            continue
        detail = ("already covered by a built-in default; adding it makes "
                  "the choice explicit" if entry["covered_by_builtin_default"]
                  else "new key in the current template")
        step("add_missing", path,
             "safe" if entry["safety"] == "safe_default" else "manual_review",
             detail, default=entry["default"])
    for entry in deprecated_found:
        step("remove_deprecated", _split(entry["path"]), "manual_review",
             entry["reason"])
    for path in mismatches:
        step("fix_type", path, "manual_review",
             "value has the wrong shape (table vs scalar) for this key")
    for path in unknown_paths:
        if path in paired_old:
            continue
        step("remove_unknown", path, "manual_review",
             "not a key in the current template or defaults; "
             "remove it or check for a typo")
    if steps:
        step("validate", (), "safe",
             "re-run validation / restart the router after editing")
        steps[-1]["path"] = ""
    for index, entry in enumerate(steps, 1):
        entry["order"] = index

    # --- in-memory preview: safe steps only --------------------------------
    preview = copy.deepcopy(user_cfg)
    for old, new in rename_map.items():
        if present(old) and not present(new):
            value, _ = _get(preview, old)
            if _set(preview, new, copy.deepcopy(value)):
                _delete(preview, old)
    for old, new, _score in pairs:
        value, found = _get(preview, old)
        if found and _set(preview, new, copy.deepcopy(value)):
            _delete(preview, old)
    for old, new, keys in section_pairs:
        for key in keys:
            value, found = _get(preview, (old[0], key))
            if found:
                _set(preview, (new[0], key), copy.deepcopy(value))
    for entry in missing:
        path = _split(entry["path"])
        if entry["safety"] == "safe_default" and path not in paired_new:
            _set(preview, path, copy.deepcopy(universe.raw_leaves[path]))
    _preview_cfg, preview_error = _validate(preview, scrub)

    _user_cfg, validation_error = _validate(user_cfg, scrub)
    return {
        "version": 1,
        "writes_nothing": True,
        "validation": {"ok": validation_error is None, "error": validation_error},
        "template_validation": {
            "ok": universe.template_error is None,
            "error": universe.template_error},
        "missing": missing,
        "default_covered": default_covered,
        "unknown": [{"path": _dotted(p)} for p in unknown_paths],
        "renamed": renamed_found,
        "possible_renames": possible,
        "deprecated": deprecated_found,
        "type_mismatches": [{"path": _dotted(p)} for p in mismatches],
        "secrets": [{"path": _dotted(s["path"]), "kind": s["kind"]}
                    for s in secrets],
        "steps": steps,
        "would_validate_after_safe_steps": preview_error is None,
        "preview_error": preview_error,
        "summary": {
            "missing": len(missing),
            "unknown": len(unknown_paths),
            "deprecated": len(deprecated_found),
            "renames": len(renamed_found) + len(possible),
            "type_mismatches": len(mismatches),
            "secrets_needing_attention": sum(
                1 for s in secrets
                if s["kind"] in ("secret_in_config", "credential_in_url")),
            "steps": len(steps),
        },
    }


def _read_toml(path) -> dict:
    """Bounded, regular-file-only TOML read.  Errors carry no file content."""
    p = Path(path).expanduser()
    try:
        fd = os.open(p, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except OSError as exc:
        raise MigrationError(f"cannot read {p}: {exc.strerror or exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise MigrationError(f"{p} is not a regular file")
        chunks, remaining = [], MAX_CONFIG_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 65536))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    except OSError as exc:
        raise MigrationError(f"cannot read {p}: {exc.strerror or exc}") from exc
    finally:
        os.close(fd)
    raw = b"".join(chunks)
    if len(raw) > MAX_CONFIG_BYTES:
        raise MigrationError(f"{p} exceeds the {MAX_CONFIG_BYTES}-byte config cap")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise MigrationError(f"{p} is not valid UTF-8") from exc
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        where = re.search(r"line \d+, column \d+", str(exc))
        suffix = f" ({where.group(0)})" if where else ""
        raise MigrationError(f"{p} is not valid TOML{suffix}") from exc


def plan_for_file(config_path=None, template_path=None) -> dict:
    """Plan for a config file on disk (default: normal config discovery)."""
    cfg_path = (Path(config_path).expanduser() if config_path is not None
                else config_mod.config_path())
    tmpl_path = (Path(template_path).expanduser() if template_path is not None
                 else config_mod.DEFAULT_TEMPLATE)
    plan = build_plan(_read_toml(cfg_path), _read_toml(tmpl_path))
    plan["config_path"] = str(cfg_path)
    plan["template_path"] = str(tmpl_path)
    return plan


def render_human(plan: dict) -> str:
    lines = ["config migration plan (offline; nothing was written)"]
    if plan.get("config_path"):
        lines.append(f"config:   {plan['config_path']}")
    validation = plan["validation"]
    lines.append("valid:    " + ("yes" if validation["ok"]
                                  else f"no — {validation['error']}"))
    summary = plan["summary"]
    lines.append(
        f"findings: {summary['missing']} missing, {summary['unknown']} unknown, "
        f"{summary['deprecated']} deprecated, {summary['renames']} renames, "
        f"{summary['type_mismatches']} type mismatches, "
        f"{summary['secrets_needing_attention']} secrets needing attention")
    lines.append("would validate after safe steps: "
                 + ("yes" if plan["would_validate_after_safe_steps"]
                    else f"no — {plan['preview_error']}"))
    if not plan["steps"]:
        lines.append("up to date: no migration steps")
    for entry in plan["steps"]:
        target = f" -> {entry['to']}" if entry.get("to") else ""
        default = ""
        if entry["action"] == "add_missing":
            shown = entry.get("default")
            default = f" = {'<redacted>' if shown is None else shown!r}"
        lines.append(f"{entry['order']}. [{entry['action']}] "
                     f"{entry['path']}{target}{default} "
                     f"({entry['safety']}): {entry['detail']}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.config_migration",
        description="Offline migration plan for an old config.toml "
                    "(read-only; secrets are never echoed)")
    parser.add_argument("--config", help="config file (default: normal discovery)")
    parser.add_argument("--template",
                        help="template to compare against (default: packaged)")
    parser.add_argument("--json", action="store_true", help="print the plan as JSON")
    args = parser.parse_args(argv)
    try:
        plan = plan_for_file(args.config, args.template)
    except (MigrationError, config_mod.ConfigError, ValueError, OSError) as exc:
        print(f"config migration: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(render_human(plan), end="")
    needs_attention = (bool(plan["steps"]) or not plan["validation"]["ok"]
                       or not plan["template_validation"]["ok"])
    return 1 if needs_attention else 0


if __name__ == "__main__":
    sys.exit(main())
