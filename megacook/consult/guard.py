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

import codecs
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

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
    # The keyword must be the final component of the name: a plain \b anchor
    # misses the normal env/config shapes (MYSQL_PASSWORD=..., STRIPE_SECRET_KEY=...)
    # because "_" is a word character, misses quoted JSON keys
    # ({"password": "..."}) because the closing quote precedes the colon, and
    # misses camelCase (dbPassword).  Prefix components are bounded so a long
    # line cannot make the scan backtrack, and a keyword that is not final
    # (password_hint, token_count) is not a credential assignment.
    ("credential-assignment", re.compile(
        r"(?i)(?<![A-Za-z0-9$])"
        r"((?:[A-Za-z0-9]{1,32}[_.-]){0,4}"
        r"(?:password|passwd|passphrase|pwd|api[_-]?key|apikey"
        r"|secret[_-]?access[_-]?key|secret(?:[_-]?key)?"
        r"|access[_-]?token|auth[_-]?token|client[_-]?secret|private[_-]?key)"
        r"(?:[_.-](?:hash|digest))?"
        r"|(?:[A-Za-z0-9]{1,32}[_.-]){1,4}token"
        # Bare PASS is only a credential in env-style caps (DB_PASS=...);
        # lowercase *_pass is ordinary code (retry_pass=..., checks_pass).
        r"|(?-i:(?:[A-Z][A-Z0-9]{0,31}[_.-]){1,4}PASS)"
        r"|(?-i:[a-z][a-z0-9]{0,31}(?:Password|Passwd|Passphrase|Pass|Secret|ApiKey"
        r"|AccessToken|AuthToken|PrivateKey|Token)))"
        r"\s*[\"']?\s*[:=]\s*[\"']?([^\s\"']{3,})"),
     "literal password / secret assignment"),
    ("national-insurance", re.compile(
        r"\b[A-Za-z]{2}[\s-]?\d{2}[\s-]?\d{2}[\s-]?\d{2}[\s-]?[A-Da-d]\b"),
     "UK National Insurance number"),
    ("nhs-number", re.compile(r"\b\d{3}[ .-]\d{3}[ .-]\d{4}\b"), "NHS-number-shaped ID"),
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


def _looks_like_code_value(value: str, name: str = "") -> bool:
    v = value.strip()
    if not v:
        return True
    core = v.rstrip(",;}]")
    # A self-reference ({"node_token": node_token}, self.llm_token = llm_token)
    # or an angle-bracket placeholder (join_token=<redacted>) carries no secret.
    if name and (re.search(r"[_.-]", name) or re.search(r"[A-Z]", name[1:])):
        if core in {name, name.rsplit(".", 1)[-1], re.split(r"[_.-]", name)[-1]}:
            return True
    if re.fullmatch(r"<[^<>\s]{1,64}>", core):
        return True
    # A function call (node_token=getattr(args, ...)) or a documentation
    # placeholder (join_token=..., "OPENAI_API_KEY": key) is code, not a literal.
    if re.match(r"[A-Za-z_][A-Za-z0-9_.]*\(", v):
        return True
    if core.lower() in {"...", "…", "key", "token", "changeme", "change-me"}:
        return True
    # A crypt/bcrypt hash starts with "$" like an env placeholder, but it is
    # credential material, not a reference to one.
    if re.match(r"\$(?:2[aby]|5|6)\$", v):
        return False
    if v.startswith(_CODE_PREFIXES):
        return True
    # An env-var style placeholder is not a secret.
    if re.fullmatch(r"\$\{?[A-Za-z_][A-Za-z0-9_]*\}?", v):
        return True
    # Trailing JSON/YAML punctuation rides along on an unquoted placeholder
    # ({"password": null}); it does not turn the placeholder into a secret.
    if v.lower().rstrip(",;}]") in {"none", "null", "nil", "true", "false", "unset"}:
        return True
    return False


def scan(text: str) -> list[Finding]:
    """Return every hard-limit finding in ``text`` (never the matched secret)."""
    findings: list[Finding] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for rule, pattern, label in _RULES:
            for match in pattern.finditer(line):
                if rule == "credential-assignment":
                    if _looks_like_code_value(match.group(2), match.group(1)):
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
                    if _looks_like_code_value(match.group(2), match.group(1)):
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


def _validate_limit(limit: int, label: str) -> None:
    """Reject bool/non-int/non-finite/non-positive limits, fail closed.

    NaN and inf compare False against every size, so a plain ``limit <= 0``
    check lets them disable the size guard entirely; bool is an int subclass
    and floats/strings are not char counts.  Only a positive int is a limit.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise UsageError(f"{label} limit must be positive")


def check_pack_size(text: str, limit: int = MAX_PACK_CHARS) -> None:
    """Refuse an oversized context pack instead of truncating it."""
    _validate_limit(limit, "context pack")
    if len(text) > limit:
        raise PolicyRefusal(
            f"refused: context pack is {len(text)} chars, over the {limit}-char limit. "
            "Nothing was sent; trim the pack (a truncated pack makes the seats answer about "
            "text they never saw).", )


def check_pack(text: str, limit: int = MAX_PACK_CHARS, source: str = "") -> None:
    check_pack_size(text, limit)
    check_text(text, source)


# -- offline explain ---------------------------------------------------------------------
#
# ``check_pack``/``check_text`` answer with an exception carrying at most five
# findings, and the CLI ``check`` command reports findings *or* oversize, never
# both.  ``explain`` is the missing read-only verdict for a sample: it groups
# every finding by rule with counts, (bounded) line numbers and a remediation
# hint, reports oversize at the same time, and never echoes matched text or
# any other part of the sample.  It is a pure function of the text handed to
# it -- it opens no paths (a path-like sample is scanned as text, so symlink /
# FIFO tricks have nothing to act on), writes nothing, and sends nothing.  An
# "allowed" verdict means only that this guard and the size cap pass; rate
# limits and every other gate still apply, and explain approves no send.

#: Hard ceiling on how much of a sample explain will scan.  Beyond it the
#: verdict fails closed (refused, ``scan_complete`` False) rather than
#: scanning unbounded input or claiming a clean result it did not check.
EXPLAIN_SCAN_CAP = 200_000
#: Line numbers listed per rule; the count itself stays exact.
EXPLAIN_MAX_LINES_PER_RULE = 20
_EXPLAIN_SOURCE_MAX = 80

_REMEDIATION = {
    "private-key": "remove the PEM block; never paste key material, reference it by name only",
    "api-key": "remove the token literal; use an environment-variable placeholder instead",
    "jwt": "remove the token; describe the auth flow without a live credential",
    "bearer": "remove the Bearer token; use a placeholder such as Bearer $TOKEN",
    "credential-assignment": "replace the literal value with an env-var / code reference",
    "national-insurance": "remove the National Insurance number; it never goes to a chatbot",
    "nhs-number": "remove the NHS-number-shaped ID; it never goes to a chatbot",
    "id-number-labelled": "remove the labelled ID number; it never goes to a chatbot",
    "date-of-birth": "remove the date of birth; it never goes to a chatbot",
    "health-benefits-doc": "remove the health/benefits content; summarise without the document",
    "private-store-path": "remove the private credential-store path from the sample",
}
_REMEDIATION_FALLBACK = "remove the flagged content; it never goes to a chatbot"


@dataclass(frozen=True)
class RuleSummary:
    rule: str
    label: str
    count: int
    lines: tuple[int, ...]
    lines_truncated: bool
    remediation: str

    def to_dict(self) -> dict:
        return {"rule": self.rule, "label": self.label, "count": self.count,
                "lines": list(self.lines), "lines_truncated": self.lines_truncated,
                "remediation": self.remediation}


@dataclass(frozen=True)
class GuardExplanation:
    allowed: bool
    source: str
    chars: int
    limit: int
    over_by: int
    scanned_chars: int
    scan_complete: bool
    finding_count: int
    rules: tuple[RuleSummary, ...]
    reasons: tuple[str, ...]
    sends_nothing: bool = True

    @property
    def verdict(self) -> str:
        return "allowed" if self.allowed else "refused"

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "allowed": self.allowed, "source": self.source,
                "chars": self.chars, "limit": self.limit, "over_by": self.over_by,
                "scanned_chars": self.scanned_chars, "scan_complete": self.scan_complete,
                "finding_count": self.finding_count,
                "rules": [r.to_dict() for r in self.rules],
                "reasons": list(self.reasons), "sends_nothing": self.sends_nothing}

    def render(self) -> str:
        where = f" for {self.source}" if self.source else ""
        lines = [f"guard verdict{where}: {self.verdict} "
                 f"({self.chars} chars, limit {self.limit}"
                 + (f", {self.over_by} over" if self.over_by else "") + ")"]
        if not self.scan_complete:
            lines.append(f"scan incomplete: only the first {self.scanned_chars} chars "
                         "were scanned; finding counts are a lower bound")
        for rule in self.rules:
            shown = ", ".join(str(n) for n in rule.lines)
            more = ", ..." if rule.lines_truncated else ""
            lines.append(f"- {rule.label} (rule {rule.rule}): {rule.count} finding(s) "
                         f"on line(s) {shown}{more}; fix: {rule.remediation}")
        if self.allowed:
            lines.append("no hard-limit findings and within the size cap; this is the "
                         "guard verdict only -- rate limits and other gates still apply")
        lines.append("offline explain: nothing was sent")
        return "\n".join(lines)


def _explain_source(source: object) -> str:
    if not isinstance(source, str) or not source:
        return ""
    # A label carrying a finding (or a private-store path) is withheld whole:
    # echoing part of it could echo the secret.  Control characters are
    # stripped and the label bounded so it cannot forge extra output lines.
    # Scan a window far wider than the shown prefix (so a finding overlapping
    # it is still caught) without scanning an unbounded label.
    if scan(source[:4096]):
        return "[source withheld]"
    cleaned = "".join(ch if ch.isprintable() else " " for ch in source).strip()
    return cleaned[:_EXPLAIN_SOURCE_MAX]


def explain(text: str, *, limit: int = MAX_PACK_CHARS, source: str = "") -> GuardExplanation:
    """Explain the guard verdict for ``text`` offline; sends and writes nothing.

    Mirrors :func:`check_pack` (same scan, same size cap) but returns the
    whole picture instead of raising on the first problem: oversize and
    findings are reported together, grouped by rule.  Inputs past
    :data:`EXPLAIN_SCAN_CAP` fail closed as refused with an incomplete scan.
    """
    if not isinstance(text, str):
        raise UsageError("guard explain needs text (str); nothing was sent")
    if (isinstance(limit, bool) or not isinstance(limit, int)
            or not 0 < limit <= 100_000_000):
        raise UsageError("context pack limit must be positive")
    chars = len(text)
    scan_complete = chars <= EXPLAIN_SCAN_CAP
    scanned = text if scan_complete else text[:EXPLAIN_SCAN_CAP]
    grouped: dict[str, dict] = {}
    for finding in scan(scanned):
        entry = grouped.setdefault(finding.rule, {"label": finding.label, "lines": []})
        entry["lines"].append(finding.line)
    rules = tuple(
        RuleSummary(rule=rule, label=entry["label"], count=len(entry["lines"]),
                    lines=tuple(entry["lines"][:EXPLAIN_MAX_LINES_PER_RULE]),
                    lines_truncated=len(entry["lines"]) > EXPLAIN_MAX_LINES_PER_RULE,
                    remediation=_REMEDIATION.get(rule, _REMEDIATION_FALLBACK))
        for rule, entry in grouped.items())
    over_by = max(0, chars - limit)
    reasons: list[str] = []
    if not scan_complete:
        reasons.append(f"sample is {chars} chars, too large to explain safely "
                       f"(scan cap {EXPLAIN_SCAN_CAP}); refused without a complete scan")
    if over_by:
        reasons.append(f"{chars} chars is {over_by} over the {limit}-char limit")
    reasons.extend(f"{r.label} (rule {r.rule}): {r.count} finding(s)" for r in rules)
    return GuardExplanation(
        allowed=scan_complete and not over_by and not rules,
        source=_explain_source(source), chars=chars, limit=limit, over_by=over_by,
        scanned_chars=len(scanned), scan_complete=scan_complete,
        finding_count=sum(r.count for r in rules), rules=rules,
        reasons=tuple(reasons))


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


def _read_bounded(p: Path, raw: str, remaining: int, total: int,
                  max_total: int) -> str:
    """Read one context file, never buffering more than the budget allows.

    Reads are capped by the remaining char budget: each chunk requests only
    enough bytes to prove the file fits or to cross the limit (a UTF-8 char
    is at most 4 bytes, so ``remaining + 1 - chars + 3`` bytes always makes
    progress and a huge file is refused after a bounded prefix).  The opened
    file is fstat-checked, so a non-regular file swapped in after the
    existence check (FIFO, device, directory) is refused instead of read,
    and O_NOFOLLOW refuses a symlink swapped in after guard_path() resolved
    the original path (TOCTOU to a private credential file).  A short
    os.read is not EOF (POSIX read(2): /proc, FUSE and NFS regular files may
    return fewer bytes than requested before EOF); only b"" is EOF, so
    content after a short read is still size-checked and scanned, and the
    decoder is finalised only at true EOF.
    """
    try:
        fd = os.open(p, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                     | getattr(os, "O_CLOEXEC", 0)
                     | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        raise UsageError(f"context file not found: {raw}") from None
    except OSError as exc:
        raise UsageError(f"cannot read context file {raw}: {exc}") from None
    try:
        try:
            info = os.fstat(fd)
        except OSError as exc:
            raise UsageError(f"cannot read context file {raw}: {exc}") from None
        if not stat.S_ISREG(info.st_mode):
            raise UsageError(f"context file not found: {raw}")
        decoder = codecs.getincrementaldecoder("utf-8")()
        parts: list[str] = []
        chars = 0
        seen = 0  # bytes read, for the binary sniff window
        while True:
            over_before = chars > remaining
            # Once over budget, probe with at most one UTF-8 char's worth of
            # bytes: b"" proves the exact total, a further decoded char
            # proves "or more", and a huge file is still refused after a
            # bounded prefix.  An empty piece here is a partial multi-byte
            # char, which resolves (complete, invalid, or truncated at EOF)
            # within a few more probed bytes.
            want = 4 if over_before else min(65536, remaining + 1 - chars + 3)
            try:
                chunk = os.read(fd, want)
            except OSError as exc:
                raise UsageError(f"cannot read context file {raw}: {exc}") from None
            if seen < 8192 and b"\x00" in chunk[:8192 - seen]:
                raise PolicyRefusal(f"refused: context file is binary: {raw}")
            seen += len(chunk)
            # Only an empty read is EOF; a short read must not truncate the
            # file or finalise the decoder mid-character.  final=True at
            # true EOF makes a truncated multi-byte sequence non-UTF-8.
            eof = chunk == b""
            try:
                piece = decoder.decode(chunk, final=eof)
            except UnicodeDecodeError:
                raise PolicyRefusal(
                    f"refused: context file is not UTF-8 text: {raw}") from None
            parts.append(piece)
            chars += len(piece)
            if chars > remaining and (eof or (over_before and piece)):
                known = total + chars
                suffix = "" if eof else " or more"
                raise PolicyRefusal(
                    f"refused: context files total {known} chars{suffix}, over the "
                    f"{max_total}-char limit. Nothing was sent.")
            if eof:
                return "".join(parts)
    finally:
        os.close(fd)


def read_context(paths: list[str], *, max_total: int = MAX_PACK_CHARS) -> list[tuple[str, str]]:
    """Read context files, refusing binary files, private-store paths and oversize input."""
    _validate_limit(max_total, "context total")
    out: list[tuple[str, str]] = []
    total = 0
    for raw in paths:
        guard_path(raw)
        p = Path(raw).expanduser()
        if not p.is_file():
            raise UsageError(f"context file not found: {raw}")
        text = _read_bounded(p, raw, max_total - total, total, max_total)
        total += len(text)
        out.append((str(p), text))
    return out
