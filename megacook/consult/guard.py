"""Hard-limit guard for anything sent to a browser chatbot.

JUDGEMENT.md section 3 is never model-approvable: keys, passwords, ID numbers and
health/benefits documents never go to outside models or chats; no spending; free surfaces
only; no captcha solvers or stealth.  This module enforces the *content* half before a
single character is typed: it scans the assembled prompt and refuses the whole run on a
finding.  A finding never echoes the matched text -- the refusal message carries only the
rule name, line number and a short non-reversible hint.

The other half of the hard limit lives in the surfaces registry: browser surfaces only
(logged-in sessions), localhost CDP only, rate limits at human pace, and callers stop on a
Cloudflare/captcha/phone wall instead of trying to get past it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..privacy import kill_switch_any
from . import MAX_PACK_CHARS
from .errors import PolicyRefusal, UsageError

_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("private-key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
     "PEM private key block"),
    ("api-key", re.compile(
        r"\b(?:sk-(?:ant-)?[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}"
        r"|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}"
        r"|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|glpat-[A-Za-z0-9_-]{16,}"
        r"|npm_[A-Za-z0-9]{20,})\b"), "API key / access token literal"),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{6,}\b"),
     "JSON Web Token"),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}"), "Bearer token"),
    ("credential-assignment", re.compile(
        r"(?i)\b(?:password|passwd|pwd|passphrase|api[_-]?key|apikey|secret(?:[_-]?key)?"
        r"|access[_-]?token|auth[_-]?token|client[_-]?secret|private[_-]?key)\s*[:=]\s*"
        r"[\"']?([^\s\"']{3,})"), "literal password / secret assignment"),
    ("national-insurance", re.compile(
        r"\b[A-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b"), "UK National Insurance number"),
    ("nhs-number", re.compile(r"\b\d{3}[ -]\d{3}[ -]\d{4}\b"), "NHS-number-shaped ID"),
    ("id-number-labelled", re.compile(
        r"(?i)\b(?:national insurance|nhs|passport|driving licen[cs]e|ni)\s*"
        r"(?:number|no\.?|#)\s*[:=]?\s*[A-Z0-9][A-Z0-9 -]{4,}"), "labelled ID number"),
    ("date-of-birth", re.compile(
        r"(?i)\b(?:date of birth|d\.?o\.?b\.?)\s*[:=]?\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"),
     "date of birth"),
    ("health-benefits-doc", re.compile(
        r"(?i)\b(?:medical record|health record|benefits letter|universal credit|"
        r"personal independence payment|dwp\b|nhs letter|sick note|fit note|gp letter|"
        r"prescription number|diagnosis|disability claim|benefits claim)\b"),
     "health or benefits document content"),
    ("private-store-path", re.compile(
        r"(?:\.ssh/|id_rsa\b|id_ed25519\b|authorized_keys|\.gnupg\b|\.netrc\b|"
        r"\.aws/credentials|\.kube/config|\.docker/config\.json|\.config/gcloud|"
        r"\.config/megacook/env|\.hermes/\.env|\.hermes/state/|\.local/state/bigz/|"
        r"\.bigz-alt-profile|\.config/bigz-accounts|\.config/bigz-free-gate|"
        r"\.config/bigz-zai-gate|/Cookies\b|Login Data\b)"), "private credential store path"),
)

_CODE_PREFIXES = ("os.", "getpass", "input(", "env.", "process.env", "$", "{", "(",
                  "self.", "cls.", "None", "null", "nil", "true", "false", "''", '""',
                  "str(", "int(", "len(", "len(", "sys.", "args.", "cfg.")


@dataclass(frozen=True)
class Finding:
    rule: str
    line: int
    label: str

    def describe(self, source: str = "") -> str:
        where = f" in {source}" if source else ""
        return f"{self.label} (rule {self.rule}, line {self.line}{where})"


def _looks_like_code_value(value: str) -> bool:
    v = value.strip()
    if not v:
        return True
    if v.startswith(_CODE_PREFIXES):
        return True
    # An env-var style placeholder is not a secret.
    if re.fullmatch(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?", v):
        return True
    if v.lower() in {"none", "null", "nil", "true", "false", "unset"}:
        return True
    return False


def scan(text: str) -> list[Finding]:
    """Return every hard-limit finding in ``text`` (never the matched secret)."""
    findings: list[Finding] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for rule, pattern, label in _RULES:
            for match in pattern.finditer(line):
                if rule == "credential-assignment":
                    value = match.group(1) if match.groups() else ""
                    if _looks_like_code_value(value):
                        continue
                findings.append(Finding(rule=rule, line=lineno, label=label))
                break  # one finding per rule per line is enough to refuse
    return findings


def redact(text: str) -> str:
    """Replace every hard-limit finding with a placeholder, never the matched text.

    For quoted text the seats must still read (a pull-request body, for instance):
    a finding is neutralised instead of refusing the whole pack.  Anything still
    judged a finding after redaction is caught by the normal scan.
    """
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        for rule, pattern, label in _RULES:
            def _sub(match, rule=rule, label=label):
                if rule == "credential-assignment":
                    value = match.group(1) if match.groups() else ""
                    if _looks_like_code_value(value):
                        return match.group(0)
                return f"[redacted: {label}]"
            line = pattern.sub(_sub, line)
        out_lines.append(line)
    return "".join(out_lines)


def check_text(text: str, source: str = "") -> None:
    """Raise :class:`PolicyRefusal` if ``text`` contains a hard-limit finding."""
    findings = scan(text)
    if findings:
        detail = "; ".join(f.describe(source) for f in findings[:5])
        more = f" (+{len(findings) - 5} more)" if len(findings) > 5 else ""
        raise PolicyRefusal(
            f"refused by the privacy guard, nothing was sent: {detail}{more}. "
            "JUDGEMENT.md s3: no keys, passwords, ID numbers or health/benefits content "
            "go to any chatbot.")


def check_pack_size(text: str, limit: int = MAX_PACK_CHARS) -> None:
    """Refuse an oversized context pack instead of truncating it."""
    if limit <= 0:
        raise UsageError("context pack limit must be positive")
    if len(text) > limit:
        raise PolicyRefusal(
            f"refused: context pack is {len(text)} chars, over the {limit}-char limit. "
            "Nothing was sent; trim the pack (a truncated pack makes the seats answer about "
            "text they never saw).", )


def check_pack(text: str, limit: int = MAX_PACK_CHARS, source: str = "") -> None:
    check_pack_size(text, limit)
    check_text(text, source)


def check_kill_switch(cfg: dict | None = None) -> None:
    """Refuse to open or drive any consult while the kill switch is on.

    The configured ``security.kill_switch_path`` counts, so a switch created at
    the path the operator configured stops a consult even though no caller
    passes a config.  A config that cannot be loaded fails closed: the
    configured path is then unknowable, so falling back to the
    env/user/system paths could silently drop an active configured switch.
    Only a genuinely absent default config (``load_optional()`` is None, so
    no configured path can exist) falls back to those paths.
    """
    if cfg is None:
        try:
            from .. import config as _config
            cfg = _config.load_optional()
        except Exception as exc:
            raise PolicyRefusal(
                "kill switch check failed: could not load config, so the "
                f"configured kill-switch path cannot be verified: {exc}. "
                "Refusing to contact any chatbot.") from exc
    if kill_switch_any(cfg):
        raise PolicyRefusal("kill switch is active: refusing to contact any chatbot")


def guard_path(path: str | Path) -> None:
    """Refuse a context path that names a private credential store.

    The resolved path is checked too: a symlink with an innocuous name
    pointing into a private store (e.g. the megacook env file) must not
    bypass the refusal, since the content scan does not recognise every
    provider key format such a file can hold.
    """
    p = str(path)
    resolved = str(Path(path).expanduser().resolve())
    findings = scan(p) or (scan(resolved) if resolved != p else [])
    if findings:
        raise PolicyRefusal(
            f"refused: context path names a private credential store: {p}")


def read_context(paths: list[str], *, max_total: int = MAX_PACK_CHARS) -> list[tuple[str, str]]:
    """Read context files, refusing binary files, private-store paths and oversize input."""
    out: list[tuple[str, str]] = []
    total = 0
    for raw in paths:
        guard_path(raw)
        p = Path(raw).expanduser()
        if not p.is_file():
            raise UsageError(f"context file not found: {raw}")
        try:
            data = p.read_bytes()
        except OSError as exc:
            raise UsageError(f"cannot read context file {raw}: {exc}") from None
        if b"\x00" in data[:8192]:
            raise PolicyRefusal(f"refused: context file is binary: {raw}")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise PolicyRefusal(f"refused: context file is not UTF-8 text: {raw}") from None
        total += len(text)
        if total > max_total:
            raise PolicyRefusal(
                f"refused: context files total {total} chars, over the {max_total}-char "
                "limit. Nothing was sent.")
        out.append((str(p), text))
    return out
