"""Offline leaked-secret scan plan and report.

The gap this fills: ``privacy`` redacts/classifies outbound chat payloads,
``freekeys`` lists provider env-var *names*, ``sendguard`` vets recipients,
and ``secgate`` asks a free model online.  None of them answers, offline and
deterministically, "does this text / these files I am about to commit, paste
or send contain a leaked secret, and where?"  This module composes those
pieces into that scan:

* privacy credential / private / training-block patterns, by kind;
* freekeys env-var names: an assignment to one of them with a real-looking
  value is a finding (the name alone, as in the guide, is not);
* sendguard recipient fields (``to``/``cc``/``bcc``/``reply_to``) as a
  ``send_header`` kind, and its header-value check for source labels;
* plus private-key headers and URL userinfo passwords, which none of the
  above cover.

Safety contract: counts and locations by kind only.  A matched value is
never stored in a finding, the report, its dict/JSON form, the rendered
text, or an error message.  Scanning is bounded (files, bytes per file,
total bytes, text length, stored locations), refuses symlinks and
non-regular files, flags non-UTF-8/binary content instead of calling it
clean, and makes no network call.  Verdicts: ``clean`` (exit 0),
``findings`` (exit 1), ``incomplete`` (exit 2: something could not be
scanned, so the result must not be read as clean even if findings exist).

Locations are 1-based line/column in the NFKC/invisible-stripped reading
(the same folding privacy uses, so a zero-width splitter cannot hide a
token); columns can shift slightly where folding changed the text.
"""
from __future__ import annotations

import bisect
import errno
import json
import os
import re
import stat
import sys
from collections import Counter
from dataclasses import dataclass, field

from . import freekeys, privacy
from .sendguard import FIELDS as _SEND_FIELDS
from .sendguard import SendGuardError, reject_header_value

EXIT_CODES = {"clean": 0, "findings": 1, "incomplete": 2}

DEFAULT_MAX_FILES = 100
DEFAULT_MAX_FILE_BYTES = 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_FINDINGS = 500
DEFAULT_MAX_TEXT_CHARS = 1_000_000
# Hard caps: a caller may tighten the bounds, never loosen them into a DoS.
_HARD_CAPS = {
    "max_files": 1000,
    "max_file_bytes": 16 * 1024 * 1024,
    "max_total_bytes": 64 * 1024 * 1024,
    "max_findings": 5000,
    "max_text_chars": 4_000_000,
}
_MAX_CANDIDATES_PER_SOURCE = 100_000
_MAX_SOURCE_LEN = 512

_CREDENTIAL_KINDS = (
    "credential_api_key", "credential_github_token",
    "credential_github_pat", "credential_linear_token",
    "credential_slack_token", "credential_aws_access_key",
    "credential_bearer", "credential_jwt", "credential_assignment",
)
_PRIVATE_KINDS = (
    "private_ni_number", "private_postcode", "private_phone",
    "private_email", "private_medical",
)
# TRAINING_BLOCK_PATTERNS is CREDENTIAL_PATTERNS + these extras.
_TRAINING_KINDS = (
    "training_ni_number", "training_nhs_label", "training_nhs_number",
    "training_bank_label", "training_sort_code", "training_iban",
    "training_card_number", "training_street_address",
    "training_health_document",
)
_WARN_KINDS = frozenset(
    _PRIVATE_KINDS + ("send_header", "training_sort_code",
                      "training_street_address", "training_health_document"))

_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")
_URL_CREDENTIAL_RE = re.compile(
    r"\b[a-z][a-z0-9+.-]{1,30}://[^\s/:@]{1,64}:([^\s/@]{4,})@")
_ASSIGNMENT_NAME = (
    r"(?:api[ _-]?key|access[ _-]?token|auth[ _-]?token|secret[ _-]?key|"
    r"client[ _-]?secret|password|passwd|passphrase)")
# Quoted-key ("password": "value") and annotated (password: str = "value")
# assignments, which the privacy assignment pattern does not reach.
_QUOTED_ASSIGNMENT_RE = re.compile(
    r"(?i)[\"']" + _ASSIGNMENT_NAME + r"[\"']\s*:\s*[\"']"
    r"([A-Za-z0-9_!@#$%^&*+=/-]{6,})")
_ANNOTATED_ASSIGNMENT_RE = re.compile(
    r"(?i)\b" + _ASSIGNMENT_NAME + r"\s*:\s*[A-Za-z_][\w.\[\], ]{0,40}?"
    r"=\s*[\"']?([A-Za-z0-9_!@#$%^&*+=/-]{6,})")
_HEADER_RE = re.compile(
    r"(?im)^[ \t]*(" + "|".join(
        re.escape(f.replace("_", "-")) for f in _SEND_FIELDS)
    + r")[ \t]*:[ \t]*[^\n]*@[^\n]*")
_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)

_PLACEHOLDER_VALUES = frozenset({
    "none", "null", "true", "false", "undefined", "redacted", "changeme",
    "change-me", "placeholder", "example", "password", "secret", "token",
    "your-key", "your_key", "yourkey", "insert-here", "replace-me",
    "todo", "tbd", "n/a", "na", "0", "1",
})
_PLACEHOLDER_MARKERS = (
    "example", "placeholder", "changeme", "change-me", "redacted",
    "your-", "your_", "insert-", "replace-", "dummy-", "sample-",
    "fake-", "${", "{{", "...", "<", ">",
)
_CODE_VALUE_PREFIXES = (
    "os.", "process.", "env.", "environ", "getenv", "settings.",
    "config.", "self.", "$",
)


class SecretScanError(ValueError):
    """Bad scan input or bounds.  Messages never echo the offending value."""


@dataclass(frozen=True)
class Finding:
    source: str
    line: int
    column: int
    kind: str
    severity: str  # "block" or "warn"

    def to_dict(self) -> dict:
        return {"source": self.source, "line": self.line,
                "column": self.column, "kind": self.kind,
                "severity": self.severity}


@dataclass(frozen=True)
class ScanIssue:
    source: str
    reason: str  # enum only, never an OS error string

    def to_dict(self) -> dict:
        return {"source": self.source, "reason": self.reason}


@dataclass(frozen=True)
class ScanReport:
    verdict: str
    findings: tuple = ()
    counts: dict = field(default_factory=dict)
    severity_counts: dict = field(
        default_factory=lambda: {"block": 0, "warn": 0})
    total_findings: int = 0
    issues: tuple = ()
    sources_scanned: int = 0
    scanned_bytes: int = 0
    findings_truncated: bool = False
    ignored_kinds: tuple = ()

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.verdict]

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "exit_code": self.exit_code,
            "total_findings": self.total_findings,
            "counts": dict(sorted(self.counts.items())),
            "severity_counts": dict(self.severity_counts),
            "findings": [f.to_dict() for f in self.findings],
            "issues": [i.to_dict() for i in self.issues],
            "sources_scanned": self.sources_scanned,
            "scanned_bytes": self.scanned_bytes,
            "findings_truncated": self.findings_truncated,
            "ignored_kinds": list(self.ignored_kinds),
        }


def _validate_bounds(**overrides) -> dict:
    bounds = {
        "max_files": DEFAULT_MAX_FILES,
        "max_file_bytes": DEFAULT_MAX_FILE_BYTES,
        "max_total_bytes": DEFAULT_MAX_TOTAL_BYTES,
        "max_findings": DEFAULT_MAX_FINDINGS,
        "max_text_chars": DEFAULT_MAX_TEXT_CHARS,
    }
    for name, value in overrides.items():
        if value is None:
            continue
        if name not in bounds:
            raise SecretScanError(f"unknown bound {name}")
        if isinstance(value, bool) or not isinstance(value, int):
            raise SecretScanError(f"{name} must be an integer")
        if not 1 <= value <= _HARD_CAPS[name]:
            raise SecretScanError(f"{name} is out of range")
        bounds[name] = value
    return bounds


def _kinds() -> tuple:
    kinds = ["env_assignment", "private_key", "url_credential", "send_header"]
    kinds += list(_CREDENTIAL_KINDS[:len(privacy.CREDENTIAL_PATTERNS)])
    kinds += [f"credential_pattern_{i}" for i in
              range(len(_CREDENTIAL_KINDS), len(privacy.CREDENTIAL_PATTERNS))]
    kinds += list(_PRIVATE_KINDS[:len(privacy.DEFAULT_PRIVATE_PATTERNS)])
    kinds += [f"private_pattern_{i}" for i in
              range(len(_PRIVATE_KINDS), len(privacy.DEFAULT_PRIVATE_PATTERNS))]
    extra = len(privacy.TRAINING_BLOCK_PATTERNS) - len(privacy.CREDENTIAL_PATTERNS)
    kinds += list(_TRAINING_KINDS[:extra])
    kinds += [f"training_pattern_{i}" for i in range(len(_TRAINING_KINDS), extra)]
    return tuple(kinds)


def _validate_ignore_kinds(ignore_kinds) -> frozenset:
    if ignore_kinds is None:
        return frozenset()
    if isinstance(ignore_kinds, (str, bytes)):
        raise SecretScanError("ignore_kinds must be a collection of kind names")
    try:
        kinds = frozenset(ignore_kinds)
    except TypeError:
        raise SecretScanError(
            "ignore_kinds must be a collection of kind names") from None
    if not kinds <= frozenset(_kinds()):
        # Never echo the unknown name: it may itself be a secret.
        raise SecretScanError("ignore_kinds contains an unknown kind")
    return kinds


def scan_plan(*, ignore_kinds=None, **bound_overrides) -> dict:
    """Describe the scan before running it: kinds, env names, bounds.

    Names and counts only; the plan holds no value and running it reads
    nothing.
    """
    bounds = _validate_bounds(**bound_overrides)
    return {
        "offline": True,
        "values_stored": False,
        "kinds": list(_kinds()),
        "env_names": list(freekeys.env_var_names()),
        "send_fields": list(_SEND_FIELDS),
        "bounds": bounds,
        "exit_codes": dict(EXIT_CODES),
        "ignored_kinds": sorted(_validate_ignore_kinds(ignore_kinds)),
    }


def _is_placeholder(value: str, *, assignment: bool = False) -> bool:
    v = value.strip().strip("\"'").rstrip(",;)]")
    if not v:
        return True
    low = v.lower()
    if low in _PLACEHOLDER_VALUES:
        return True
    if len(set(v)) == 1 and v[0] in "xX*.-_0":
        return True
    if assignment and (low.startswith(_CODE_VALUE_PREFIXES) or "(" in v):
        return True
    markers = _PLACEHOLDER_MARKERS if assignment else (
        "example", "placeholder", "redacted")
    return any(marker in low for marker in markers)


def _email_is_non_personal(address: str) -> bool:
    if privacy.NON_PERSONAL_EMAIL_RE.search(address):
        return True
    domain = address.rsplit("@", 1)[-1].lower().rstrip(".")
    return (domain in ("example.com", "example.org", "example.net",
                       "localhost")
            or domain.startswith("example.")
            or domain.endswith((".example", ".test", ".invalid",
                                ".localhost")))


def _luhn_ok(digits: str) -> bool:
    total, double = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if double:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
        double = not double
    return total % 10 == 0


def _iban_ok(text: str) -> bool:
    compact = re.sub(r"\s+", "", text).upper()
    if not 15 <= len(compact) <= 34:
        return False
    rearranged = compact[4:] + compact[:4]
    remainder = 0
    for ch in rearranged:
        digits = str(int(ch, 36)) if ch.isalpha() else ch
        for d in digits:
            remainder = (remainder * 10 + int(d)) % 97
    return remainder == 1


def _nhs_ok(text: str) -> bool:
    digits = [int(c) for c in text if c.isdigit()]
    if len(digits) != 10:
        return False
    check = 11 - (sum(d * (10 - i) for i, d in enumerate(digits[:9])) % 11)
    return digits[9] == (0 if check == 11 else check)


def _env_assignment_re() -> re.Pattern:
    names = "|".join(re.escape(n) for n in freekeys.env_var_names())
    return re.compile(
        r"(?<![A-Za-z0-9_])[\"']?(?:export[ \t]+)?(?:" + names + r")"
        r"[\"']?[ \t]*[:=][ \t]*[\"']?([^\s\"']{4,})")


def _candidates(text: str):
    """(priority, start, end, kind) for every non-placeholder match.

    Lower priority wins an overlap, so one leak is counted once under its
    most specific kind (env assignment over the bare token it holds, a
    send header over the address inside it).
    """
    out = []

    def add(priority, kind, match):
        out.append((priority, match.start(), match.end(), kind))

    for m in _env_assignment_re().finditer(text):
        if not _is_placeholder(m.group(1), assignment=True):
            add(0, "env_assignment", m)
    for m in _PRIVATE_KEY_RE.finditer(text):
        add(1, "private_key", m)
    for m in _URL_CREDENTIAL_RE.finditer(text):
        if not _is_placeholder(m.group(1), assignment=True):
            add(2, "url_credential", m)
    for regex in (_QUOTED_ASSIGNMENT_RE, _ANNOTATED_ASSIGNMENT_RE):
        for m in regex.finditer(text):
            if not _is_placeholder(m.group(1), assignment=True):
                add(2, "credential_assignment", m)
    for i, pattern in enumerate(privacy.CREDENTIAL_PATTERNS):
        kind = (_CREDENTIAL_KINDS[i] if i < len(_CREDENTIAL_KINDS)
                else f"credential_pattern_{i}")
        for m in re.finditer(pattern, text):
            matched = m.group(0)
            if kind == "credential_assignment":
                value = re.split(r"[:=]|\bis\b", matched, flags=re.I)[-1]
                following = text[m.end():m.end() + 2]
                if (_is_placeholder(value, assignment=True)
                        or following.startswith("(")
                        or re.match(r"\.[A-Za-z_]", following)):
                    continue
            elif _is_placeholder(matched):
                continue
            add(2, kind, m)
    extra = privacy.TRAINING_BLOCK_PATTERNS[len(privacy.CREDENTIAL_PATTERNS):]
    for i, pattern in enumerate(extra):
        kind = (_TRAINING_KINDS[i] if i < len(_TRAINING_KINDS)
                else f"training_pattern_{i}")
        for m in re.finditer(pattern, text):
            matched = m.group(0)
            if kind == "training_card_number" and not _luhn_ok(
                    re.sub(r"\D", "", matched)):
                continue
            if kind == "training_iban" and not _iban_ok(matched):
                continue
            if kind == "training_nhs_number" and not _nhs_ok(matched):
                continue
            add(3, kind, m)
    for m in _HEADER_RE.finditer(text):
        addresses = _EMAIL_RE.findall(m.group(0))
        if addresses and all(_email_is_non_personal(a) for a in addresses):
            continue
        add(4, "send_header", m)
    # Private patterns scan a same-length masked reading (ISO timestamps
    # and non-personal mailboxes blanked, offsets preserved), as privacy
    # does, so ordinary dates and noreply addresses are not findings.
    masked = privacy.ISO_TIMESTAMP_RE.sub(
        lambda m: " " * len(m.group(0)), text)
    masked = privacy.NON_PERSONAL_EMAIL_RE.sub(
        lambda m: " " * len(m.group(0)), masked)
    for i, pattern in enumerate(privacy.DEFAULT_PRIVATE_PATTERNS):
        kind = (_PRIVATE_KINDS[i] if i < len(_PRIVATE_KINDS)
                else f"private_pattern_{i}")
        for m in re.finditer(pattern, masked, re.I):
            if kind == "private_email" and _email_is_non_personal(m.group(0)):
                continue
            add(5, kind, m)
    return out


def _looks_like_secret(text: str) -> bool:
    return bool(_candidates(text)) if len(text) <= _MAX_SOURCE_LEN else True


def _clean_source(source, *, strict: bool) -> str:
    """A source label safe to store/render: bounded, no controls, and
    redacted wholesale if the label itself looks like a secret."""
    if not isinstance(source, str) or not source:
        if strict:
            raise SecretScanError("source label must be a non-empty string")
        return "<invalid-source>"
    if strict:
        if len(source) > _MAX_SOURCE_LEN:
            raise SecretScanError("source label is too long")
        try:
            reject_header_value(source, "source label")
        except SendGuardError:
            raise SecretScanError(
                "source label must not contain control characters") from None
        cleaned = source
    else:
        cleaned = "".join(
            ch if 0x20 <= ord(ch) != 0x7F and not 0x80 <= ord(ch) <= 0x9F
            and ch not in "\u2028\u2029" else "?"
            for ch in source[:_MAX_SOURCE_LEN])
    if _looks_like_secret(cleaned):
        return "<redacted-source>"
    return cleaned


class _Accumulator:
    def __init__(self, bounds, ignore_kinds=frozenset()):
        self.bounds = bounds
        self.ignore_kinds = ignore_kinds
        self.findings = []
        self.counts = Counter()
        self.severity_counts = Counter()
        self.total = 0
        self.issues = []
        self.sources_scanned = 0
        self.scanned_bytes = 0
        self.truncated = False

    def issue(self, source, reason):
        self.issues.append(ScanIssue(source, reason))

    def add_text(self, text: str, source: str, scanned_bytes: int):
        folded = privacy.strip_invisible_nfkc(text)
        candidates = [c for c in _candidates(folded)
                      if c[3] not in self.ignore_kinds]
        if len(candidates) > _MAX_CANDIDATES_PER_SOURCE:
            candidates = candidates[:_MAX_CANDIDATES_PER_SOURCE]
            self.truncated = True
            self.issue(source, "findings_truncated")
        # Most specific first; longest span breaks ties (bearer over the
        # JWT inside it).  Accepted spans stay sorted for neighbour checks.
        candidates.sort(key=lambda c: (c[0], c[1], -(c[2] - c[1])))
        accepted_starts, accepted = [], []
        for _priority, start, end, kind in candidates:
            idx = bisect.bisect_right(accepted_starts, start)
            if idx and accepted[idx - 1][1] > start:
                continue
            if idx < len(accepted) and accepted[idx][0] < end:
                continue
            accepted_starts.insert(idx, start)
            accepted.insert(idx, (start, end, kind))
        line_starts = [0] + [m.end() for m in re.finditer("\n", folded)]
        for start, _end, kind in accepted:
            severity = "warn" if kind in _WARN_KINDS else "block"
            self.total += 1
            self.counts[kind] += 1
            self.severity_counts[severity] += 1
            if len(self.findings) < self.bounds["max_findings"]:
                line = bisect.bisect_right(line_starts, start)
                self.findings.append(Finding(
                    source, line, start - line_starts[line - 1] + 1,
                    kind, severity))
            else:
                self.truncated = True
        self.sources_scanned += 1
        self.scanned_bytes += scanned_bytes

    def add_bytes(self, data: bytes, source: str):
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            self.issue(source, "non_utf8")
            text = data.decode("utf-8", "surrogateescape")
        if b"\x00" in data:
            self.issue(source, "binary_content")
        self.add_text(text, source, len(data))

    def finish(self) -> ScanReport:
        if self.issues:
            verdict = "incomplete"
        elif self.total:
            verdict = "findings"
        else:
            verdict = "clean"
        return ScanReport(
            verdict=verdict,
            findings=tuple(self.findings),
            counts=dict(sorted(self.counts.items())),
            severity_counts={"block": self.severity_counts["block"],
                             "warn": self.severity_counts["warn"]},
            total_findings=self.total,
            issues=tuple(self.issues),
            sources_scanned=self.sources_scanned,
            scanned_bytes=self.scanned_bytes,
            findings_truncated=self.truncated,
            ignored_kinds=tuple(sorted(self.ignore_kinds)),
        )


def _add_caller_text(acc: _Accumulator, value, source: str):
    if isinstance(value, str):
        if len(value) > acc.bounds["max_text_chars"]:
            raise SecretScanError("text exceeds max_text_chars")
        if "\x00" in value:
            acc.issue(source, "binary_content")
        acc.add_text(value, source,
                     len(value.encode("utf-8", "surrogateescape")))
    elif isinstance(value, (bytes, bytearray)):
        if len(value) > acc.bounds["max_text_chars"]:
            raise SecretScanError("text exceeds max_text_chars")
        acc.add_bytes(bytes(value), source)
    else:
        raise SecretScanError("text must be a string or bytes")


def scan_text(text, *, source: str = "<text>", ignore_kinds=None,
              **bound_overrides) -> ScanReport:
    """Scan one caller-supplied string/bytes value.

    ``ignore_kinds`` explicitly drops named kinds (e.g. health-document
    vocabulary when scanning documentation); it is recorded in the report
    so an ignored kind can never silently pass as clean.
    """
    acc = _Accumulator(_validate_bounds(**bound_overrides),
                       _validate_ignore_kinds(ignore_kinds))
    _add_caller_text(acc, text, _clean_source(source, strict=True))
    return acc.finish()


def _add_file(acc: _Accumulator, path) -> None:
    if isinstance(path, (str, os.PathLike)):
        raw = os.fspath(path)
    else:
        acc.issue("<invalid-source>", "invalid_path")
        return
    if isinstance(raw, bytes):
        raw = os.fsdecode(raw)
    source = _clean_source(raw, strict=False)
    if not raw or "\x00" in raw:
        acc.issue(source, "invalid_path")
        return
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) \
        | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(raw, flags)
    except FileNotFoundError:
        acc.issue(source, "missing")
        return
    except NotADirectoryError:
        acc.issue(source, "missing")
        return
    except PermissionError:
        acc.issue(source, "unreadable")
        return
    except OSError as exc:
        reason = "symlink_refused" if exc.errno == errno.ELOOP else "unreadable"
        acc.issue(source, reason)
        return
    except ValueError:
        acc.issue(source, "invalid_path")
        return
    try:
        info = os.fstat(fd)
        if stat.S_ISLNK(info.st_mode):
            acc.issue(source, "symlink_refused")
            return
        if not stat.S_ISREG(info.st_mode):
            acc.issue(source, "not_regular_file")
            return
        if info.st_size > acc.bounds["max_file_bytes"]:
            acc.issue(source, "too_large")
            return
        if acc.scanned_bytes + info.st_size > acc.bounds["max_total_bytes"]:
            acc.issue(source, "total_budget_exceeded")
            return
        chunks, remaining = [], acc.bounds["max_file_bytes"] + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    except OSError:
        acc.issue(source, "unreadable")
        return
    finally:
        os.close(fd)
    if len(data) > acc.bounds["max_file_bytes"]:
        acc.issue(source, "too_large")  # grew between fstat and read
        return
    if acc.scanned_bytes + len(data) > acc.bounds["max_total_bytes"]:
        acc.issue(source, "total_budget_exceeded")
        return
    acc.add_bytes(data, source)


def _add_files(acc: _Accumulator, files) -> None:
    if isinstance(files, (str, bytes, os.PathLike)) or files is None:
        raise SecretScanError("files must be a list of paths")
    try:
        paths = list(files)
    except TypeError:
        raise SecretScanError("files must be a list of paths") from None
    for index, path in enumerate(paths):
        if index >= acc.bounds["max_files"]:
            source = (_clean_source(os.fsdecode(os.fspath(path)), strict=False)
                      if isinstance(path, (str, os.PathLike))
                      else "<invalid-source>")
            acc.issue(source, "too_many_files")
            break
        _add_file(acc, path)


def scan_files(files, *, ignore_kinds=None, **bound_overrides) -> ScanReport:
    """Scan caller-supplied files: bounded, symlink-refusing, read-only."""
    acc = _Accumulator(_validate_bounds(**bound_overrides),
                       _validate_ignore_kinds(ignore_kinds))
    _add_files(acc, files)
    return acc.finish()


def scan(*, texts=None, files=None, ignore_kinds=None,
         **bound_overrides) -> ScanReport:
    """Scan a mix of ``(label, text)`` pairs (or a label->text dict) and files."""
    acc = _Accumulator(_validate_bounds(**bound_overrides),
                       _validate_ignore_kinds(ignore_kinds))
    if texts is not None:
        items = texts.items() if isinstance(texts, dict) else texts
        try:
            items = list(items)
        except TypeError:
            raise SecretScanError(
                "texts must be (label, text) pairs") from None
        for index, item in enumerate(items):
            if index >= acc.bounds["max_files"]:
                acc.issue("<text>", "too_many_files")
                break
            if not (isinstance(item, (tuple, list)) and len(item) == 2):
                raise SecretScanError("texts must be (label, text) pairs")
            label, value = item
            _add_caller_text(acc, value, _clean_source(label, strict=True))
    if files is not None:
        _add_files(acc, files)
    return acc.finish()


def render_report(report: ScanReport) -> str:
    """Plain-text report: verdict, counts, locations, issues.  No values."""
    if not isinstance(report, ScanReport):
        raise SecretScanError("report must be a ScanReport")
    lines = [
        f"secret-scan: verdict={report.verdict} exit={report.exit_code} "
        f"sources={report.sources_scanned} bytes={report.scanned_bytes} "
        f"findings={report.total_findings} "
        f"block={report.severity_counts.get('block', 0)} "
        f"warn={report.severity_counts.get('warn', 0)} "
        f"issues={len(report.issues)}"
    ]
    if report.counts:
        lines.append("counts: " + " ".join(
            f"{kind}={count}" for kind, count in sorted(report.counts.items())))
    for finding in report.findings:
        source = _clean_source(finding.source, strict=False)
        lines.append(f"location: {source}:{finding.line}:{finding.column} "
                     f"{finding.kind} {finding.severity}")
    if report.ignored_kinds:
        lines.append("ignored_kinds: " + " ".join(report.ignored_kinds))
    if report.findings_truncated:
        lines.append("locations truncated; counts are complete unless "
                     "an issue says otherwise")
    for issue in report.issues:
        source = _clean_source(issue.source, strict=False)
        lines.append(f"issue: {source} {issue.reason}")
    return "\n".join(lines)


_USAGE = ("usage: python -m megacook.secret_scan [--json] "
          "[--max-files N] [--max-file-bytes N] [--max-total-bytes N] "
          "[--max-findings N] [--ignore-kind KIND]... "
          "FILE... (use - for stdin)")
_BOUND_OPTIONS = {
    "--max-files": "max_files",
    "--max-file-bytes": "max_file_bytes",
    "--max-total-bytes": "max_total_bytes",
    "--max-findings": "max_findings",
}


def main(argv=None) -> int:
    """CLI over caller-supplied files (or stdin with ``-``); returns the verdict exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    as_json, overrides, paths, ignore = False, {}, [], []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--":
            paths.extend(args[index + 1:])
            break
        if arg == "--json":
            as_json = True
        elif arg in ("--help", "-h"):
            print(_USAGE)
            return 0
        elif arg in _BOUND_OPTIONS:
            index += 1
            if index >= len(args):
                print("secret-scan: missing bound value", file=sys.stderr)
                return 2
            try:
                overrides[_BOUND_OPTIONS[arg]] = int(args[index], 10)
            except ValueError:
                print("secret-scan: bound must be an integer", file=sys.stderr)
                return 2
        elif arg == "--ignore-kind":
            index += 1
            if index >= len(args):
                print("secret-scan: missing kind value", file=sys.stderr)
                return 2
            ignore.append(args[index])
        elif arg == "-":
            paths.append(arg)
        elif isinstance(arg, str) and arg.startswith("-"):
            # Never echo the unknown argument: it may itself be a secret.
            print("secret-scan: unknown option", file=sys.stderr)
            return 2
        else:
            paths.append(arg)
        index += 1
    if not paths:
        print(_USAGE, file=sys.stderr)
        return 2
    try:
        bounds = _validate_bounds(**overrides)
        ignore_kinds = _validate_ignore_kinds(ignore)
    except SecretScanError:
        print("secret-scan: invalid bound or kind", file=sys.stderr)
        return 2
    acc = _Accumulator(bounds, ignore_kinds)
    file_paths = [p for p in paths if p != "-"]
    if file_paths:
        _add_files(acc, file_paths)
    for _ in range(paths.count("-")):
        data = sys.stdin.buffer.read(bounds["max_file_bytes"] + 1)
        if len(data) > bounds["max_file_bytes"]:
            acc.issue("<stdin>", "too_large")
        elif acc.scanned_bytes + len(data) > bounds["max_total_bytes"]:
            acc.issue("<stdin>", "total_budget_exceeded")
        else:
            acc.add_bytes(data, "<stdin>")
    report = acc.finish()
    print(json.dumps(report.to_dict(), sort_keys=True) if as_json
          else render_report(report))
    return report.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
