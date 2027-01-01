from __future__ import annotations

import errno
import json
import os
import re
import stat
import unicodedata
from pathlib import Path

from .sendguard import kill_switch_active

PRIVATE_VALUES = {"private", "1", "true", "yes"}
# The denylist is re-read on the request path, so its file is bounded like
# alerts.json/crash.log: a term list larger than this is corrupt or planted,
# and buffering it whole on every request would OOM the privacy gate.
MAX_DENYLIST_BYTES = 1024 * 1024
# System-wide kill switch: honoured whatever security.kill_switch_path says, so an
# administrator can stop a user-layout router (kill switch at ~/.config/megacook).
SYSTEM_KILL_SWITCH = "/etc/megacook/kill-switch"
PUBLIC_TRUST = {"", "public", "0", "false", "no"}
# Phone numbers in UK national (0... / +44), US (555-123-4567, (555) 123-4567,
# +1 555 123 4567), Australian ((02) 1234 5678, +61 412 345 678) and other E.164
# (+49 ...) forms. Each alternative has a fixed digit shape with optional phone
# separators and bounded repeats (no nested quantifiers), so timestamps such as
# "20261230-0615", test counts like "465542 (401" and bare 10-digit epochs such
# as "1798613737" do not match.
PHONE_NUMBER_PATTERN = (
    r"(?<![\w+])(?:"
    r"\+\d{1,3}[\s.-]?(?:\(0\)[\s.-]?)?\d(?:[\s.-]?\d){6,13}"
    r"|\(\d{3}\)[\s.-]?\d{3}[\s.-]\d{4}"
    r"|\d{3}[\s.-]\d{3}[\s.-]\d{4}"
    r"|\(0[1-9]\d{0,2}\)[\s.-]?(?:\d[\s.-]?){6,7}\d"
    r"|0[1-9](?:[\s.-]?\d){9}"
    r"|\(?0[2-478]\)?[\s.-]?(?:\d[\s.-]?){7}\d"
    r")(?!\w)"
)
# Benefits names are always private. The bare words "diagnosis"/"prescription" are
# common in code and tool output (doctor.py diagnoses, OOM diagnosis, ...), so they
# only count with personal or clinical context: "my diagnosis", "the GP's
# prescription", "diagnosis for her".
MEDICAL_CONTEXT_PATTERN = (
    r"\b(?:medical\s*record|universal\s*credit|personal\s*independence\s*payment|housing\s*benefit)\b"
    r"|\b(?:my|his|her|their|your|our|patient'?s?|gp'?s?|doctor'?s?|nhs|clinical|psychiatric|repeat)"
    r"(?:\s+(?:[a-z'-]{1,20}\s+){0,2}|\s*)(?:diagnosis|prescription)\b"
    r"|\b(?:diagnosis|prescription)\s*(?:of|for)\s*(?:me|him|her|them|my|his|their|your|the\s*patient)\b"
)
DEFAULT_PRIVATE_PATTERNS = (
    r"\b[A-CEGHJ-PR-TW-Z]{2}\d{6}[A-D]\b",
    r"\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b",
    PHONE_NUMBER_PATTERN,
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    MEDICAL_CONTEXT_PATTERN,
)
# Credential shapes (API keys, tokens, passwords). Masked out of the outbound
# payload like an email or a phone number, so the provider receives [REDACTED]
# and the request may still use the public lane.
CREDENTIAL_PATTERNS = (
    r"\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}\b",
    r"\bgh[pousr]_[A-Za-z0-9]{20,}\b",
    r"\bgithub_pat_[A-Za-z0-9_]{20,}\b",
    r"\blin_api_[A-Za-z0-9]{16,}\b",
    r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b",
    r"\bAKIA[0-9A-Z]{16}\b",
    r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}",
    # Bare JWT (three base64url parts, header starting eyJ) — credential-bearing even
    # without a "Bearer" prefix.
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b",
    r"(?i)\b(?:api[ _-]?key|access[ _-]?token|auth[ _-]?token|secret[ _-]?key|"
    r"client[ _-]?secret|password|passwd|passphrase)\b\s*(?:[:=]|is)\s*"
    r"[\"']?[A-Za-z0-9_!@#$%^&*+=/-]{6,}",
)
# Words that show a health or legal phrase is ordinary software text:
# "health check endpoint", "court date field", "criminal record lookup API".
# Up to one word may sit between the phrase and the technical noun
# ("tribunal award dataset"); a personal sentence ("my health has been bad")
# does not follow this shape and stays local-only.
TECHNICAL_FOLLOWER = (
    # Deliberately NOT here: status, test(s), request(s), response(s). "my health
    # status got worse", "my health test results", "my medical tests" are
    # personal disclosures and must stay local-only; a service phrase is already
    # covered by endpoint/check/probe/monitor/metric.
    r"(?!\s*(?:[a-z'-]{1,20}\s+)?(?:check|checks|endpoint|endpoints|probe|"
    r"monitor|metric|metrics|api|field|fields|column|columns|schema|"
    r"object|objects|model|models|class|dataset|datasets|example|"
    r"examples|fixture|mock|parser|validator|variable|statement|flag|lookup|"
    r"table|query|index|handler|config|json|yaml|csv|calculator|code|script|"
    r"scripts|repo|commit|commits|branch|patch|patches|diff|diffs|build|"
    r"builds|errors?|exceptions?|bugs?|"
    r"regressions?|tokens?|regex|regexes)\b)"
)
# Signals that keep a request on security.private_providers even after masking.
# Health and benefits documents must never reach a public provider, masked or
# not: masking is lossy, and [REDACTED] does not make a medical record public.
# Health and benefits documents, by name.  Shared by the local-only gate and the
# training filter so the two lists cannot drift apart.
HEALTH_BENEFITS_DOCUMENT_PATTERN = (
    r"(?i)\b(?:fit\s*note|sick\s*note|benefit\s*letter|benefits\s*award|benefit\s*award|"
    r"disability\s*living\s*allowance|attendance\s*allowance|personal\s*independence\s*payment|"
    r"universal\s*credit|housing\s*benefit|patient\s*record|nhs\s*letter|"
    # Category, not just named schemes: other benefits/health paperwork.
    r"work\s*capability\s*assessment|benefit\s*claim|benefits\s*claim|benefits\s*decision|"
    r"dwp\s*letter|jobseeker'?s?\s*allowance|medical\s*report|medical\s*evidence|"
    r"sick\s*pay|statutory\s*sick\s*pay)\b"
)
# Possessive personal health statements ("my health", "her medication", "his
# condition") stay local-only. Only a short list of modifiers may sit between the
# possessive and the health word, so software text such as "my server health
# check" or "my condition variable is None" stays public.
LOCAL_ONLY_PERSONAL_PATTERN = (
    r"(?i)\b(?:my|his|her|their|our|your)\s*"
    r"(?:(?:own|mental|physical|general|current|overall|recent|daily|new|"
    r"old|bad|chronic|ongoing)\s*)?"
    r"(?:health|medical|illness|disability|condition|medication|meds|symptoms?|"
    r"treatment|diagnosis|prescription|hospital|gp|doctor|surgery)\b"
    + TECHNICAL_FOLLOWER
)
# Legal matters: representation, proceedings and records, with the same
# technical-follower guard so "court date field" and "criminal record lookup API"
# stay public.
LOCAL_ONLY_LEGAL_PATTERN = (
    r"(?i)\b(?:solicitor|barrister|tribunal|court\s*(?:date|hearing|order|"
    r"summons|judg(?:e)?\s?ment|bail)|legal\s*aid|legal\s*advice|small\s*claims|"
    r"criminal\s*record|dbs\s*check|police\s*caution|restraining\s*order|"
    r"custody\s*dispute|child\s*arrangement)\b"
    + TECHNICAL_FOLLOWER
)
LOCAL_ONLY_PATTERNS = (
    MEDICAL_CONTEXT_PATTERN,
    HEALTH_BENEFITS_DOCUMENT_PATTERN,
    LOCAL_ONLY_PERSONAL_PATTERN,
    LOCAL_ONLY_LEGAL_PATTERN,
)
# Pattern strings shipped in older defaults/config.toml that are now superseded.
# A deployed config still lists them under security.private_patterns, so they are
# upgraded on read instead of being re-added as custom patterns.
LEGACY_PRIVATE_PATTERNS = {
    r"\b(?:diagnosis|prescription|medical record|universal credit|personal independence payment|housing benefit)\b":
        MEDICAL_CONTEXT_PATTERN,
}
# Addresses that never identify a person: GitHub commit noreply addresses and
# role/system mailboxes (noreply@, mailer-daemon@, git@...). They are masked before
# scanning so tool output such as git logs or CI mail does not mark a request private.
NON_PERSONAL_EMAIL_RE = re.compile(
    r"\b[A-Z0-9._%+-]+@users\.noreply\.github\.com\b"
    r"|\b(?:no-?reply|do-?not-?reply|mailer-daemon|postmaster|notifications?|git)"
    r"@[A-Z0-9.-]+\.[A-Z]{2,}\b"
    # systemd cgroup/session ids and similar numeric domain labels, e.g.
    # user@1000.service in journal output - not an email address.
    r"|\b[A-Z0-9._%+-]+@[0-9]+\.service\b",
    re.I,
)
# ISO-8601 dates/timestamps are not personal identifiers. Strip them before
# scanning so custom private_patterns cannot flag ordinary dates either.
ISO_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}"
    r"(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?"
    r"\b"
)
# Zero-width and soft-hyphen characters are invisible to a reader but would split
# a privacy pattern ("my\u200b health", "my\u00ad health"). Strip them before any
# privacy match, and fold fullwidth/compatibility forms with NFKC.
INVISIBLE_MATCH_CHARS_RE = re.compile(
    "[\u00ad\u034f\u061c\u115f\u1160\u180b-\u180f\u200b-\u200f\u202a-\u202e"
    "\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff9-\ufffb]"
)
MATCH_SEPARATOR_RE = re.compile(r"[\s\u2010-\u2015\u2212-]+")
# Braille Pattern Blank is rendered as empty space but is category So, not
# whitespace.  Removing it joins tokens split inside a word ("medi<U+2800>cation",
# "sk-<U+2800>ABC...") while treating it as a space keeps a gap between words
# ("my<U+2800>health").  Callers that match phrases scan both variants.
BRAILLE_BLANK = "\u2800"
# A camelCase boundary is a word boundary in source code, not a hidden word
# gap: "myHealth" is an identifier, not "my health".  Matching runs on folded
# text, where case is gone, so the boundary is marked with a character no
# pattern can cross before casefolding.
CAMEL_BOUNDARY = "\x00"
CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")
TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})


def _strip_invisible(text: str, *, as_space: bool = False) -> str:
    """Remove invisible characters that could split a token for matching.

    The regex class covers the common invisible characters; on top of it any
    remaining Unicode format character (Cf) and any combining mark (Mn/Me,
    including U+0300 and the Variation Selectors Supplement U+E0100-U+E01EF)
    is removed, so a control nobody thought of yet cannot reopen the gap that
    the enumerated list leaves.  U+2800 is removed too.

    With as_space set every hiding character is replaced by a space instead,
    so a phrase split by one ("fit<U+0300>note", "my<U+2800>health") is still
    read as two words.  That replacement happens BEFORE decomposition: a
    combining mark already present in the input is a hiding character, while a
    mark produced by decomposing an accented letter belongs to that letter and
    is only ever removed.  ASCII text short-circuits: it can contain neither.
    """
    if as_space and not text.isascii():
        spaced = []
        changed = False
        for ch in text:
            if (
                ch == BRAILLE_BLANK
                or INVISIBLE_MATCH_CHARS_RE.match(ch)
                or unicodedata.category(ch) in ("Cf", "Mn", "Me")
            ):
                spaced.append(" ")
                changed = True
            else:
                spaced.append(ch)
        if changed:
            text = "".join(spaced)
    text = INVISIBLE_MATCH_CHARS_RE.sub("", text)
    if text.isascii():
        return text
    # Decompose first: NFKC has already composed "i\u0300" into the single
    # accented letter "ì", so only NFD exposes the combining mark to remove.
    decomposed = unicodedata.normalize("NFD", text)
    out = []
    changed = False
    for ch in decomposed:
        if ch == BRAILLE_BLANK or unicodedata.category(ch) in ("Cf", "Mn", "Me"):
            changed = True
            continue
        out.append(ch)
    return "".join(out) if changed else text


def _space_hiding(text: str) -> str:
    """Replace every character that can hide a gap with a space, before NFKC.

    Done on the raw text because NFKC composes a base letter and a following
    combining mark into one accented letter ("y" + U+0300 -> U+1EF3), after
    which the mark can no longer be seen as a separator.
    """
    if text.isascii():
        return text
    out = []
    changed = False
    for ch in text:
        if (
            ch == BRAILLE_BLANK
            or INVISIBLE_MATCH_CHARS_RE.match(ch)
            or unicodedata.category(ch) in ("Cf", "Mn", "Me")
        ):
            out.append(" ")
            changed = True
        else:
            out.append(ch)
    return "".join(out) if changed else text


def _letter_gapped(source: str) -> str:
    r"""Copy of a regex source where literal words allow spaces between letters.

    On the spaced reading every hiding character has become a space, so a phrase
    with one hiding character inside a word and another between words
    ("my h<U+0300>ealth<U+200B>record") reads as "my h ealth record".  A phrase
    pattern matches that reading only if a space may sit between the letters of
    a word.  Regex syntax (escapes, character classes, group prefixes,
    quantifiers) is copied through untouched, so \b anchors, (?i) flags and the
    technical-follower lookahead keep their meaning.
    """
    out = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch == "\\":
            out.append(source[i:i + 2])
            i += 2
            continue
        if ch == "[":
            j = i + 1
            if j < n and source[j] == "^":
                j += 1
            if j < n and source[j] == "]":
                j += 1
            while j < n and source[j] != "]":
                if source[j] == "\\":
                    j += 1
                j += 1
            out.append(source[i:j + 1])
            i = j + 1
            continue
        if ch == "(" and source.startswith("(?", i):
            j = i + 2
            while j < n and source[j] not in ":)=!<":
                j += 1
            while j < n and source[j] in ":=!<":
                j += 1
            out.append(source[i:j])
            i = j
            continue
        if ch == "{":
            j = source.find("}", i)
            if j != -1:
                out.append(source[i:j + 1])
                i = j + 1
                continue
        if ch.isascii() and ch.isalpha() and ch.islower():
            j = i
            while (j < n and source[j].isascii() and source[j].isalpha()
                   and source[j].islower()):
                j += 1
            out.append("\\s*".join(source[i:j]))
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


# Phrase patterns (words, not tokens) and their letter-gapped copies.  The gapped
# copy is only ever matched against the spaced reading, where hiding characters
# have become spaces; \b anchors still hold there because the gaps stay as spaces.
GAPPED_PHRASE_PATTERNS = {
    MEDICAL_CONTEXT_PATTERN: _letter_gapped(MEDICAL_CONTEXT_PATTERN),
    HEALTH_BENEFITS_DOCUMENT_PATTERN: _letter_gapped(HEALTH_BENEFITS_DOCUMENT_PATTERN),
    LOCAL_ONLY_PERSONAL_PATTERN: _letter_gapped(LOCAL_ONLY_PERSONAL_PATTERN),
    LOCAL_ONLY_LEGAL_PATTERN: _letter_gapped(LOCAL_ONLY_LEGAL_PATTERN),
}


def fold_for_match(text, *, as_space: bool = False, mark_camel: bool = False):
    r"""NFKC + invisible-character strip + casefold, without altering word gaps.

    ``mark_camel`` marks a lower->upper boundary with a sentinel no \s* can
    cross, so a phrase pattern does not match across a camelCase identifier
    ("universalCredit" is code, not "universal credit").  It is opt-in: token
    patterns (keys, bearer tokens) must see the unbroken text.
    """
    if not isinstance(text, str):
        text = _outbound_value_text(text)
    if as_space:
        text = _space_hiding(text)
    text = unicodedata.normalize("NFKC", text)
    text = _strip_invisible(text, as_space=as_space)
    if mark_camel:
        text = CAMEL_BOUNDARY_RE.sub(CAMEL_BOUNDARY, text)
    return text.casefold()


def strip_invisible_nfkc(text, *, as_space: bool = False):
    """NFKC + invisible-character strip keeping case, for case-sensitive patterns."""
    if not isinstance(text, str):
        text = _outbound_value_text(text)
    if as_space:
        text = _space_hiding(text)
    text = unicodedata.normalize("NFKC", text)
    return _strip_invisible(text, as_space=as_space)


def normalise_for_match(text, *, as_space: bool = False, mark_camel: bool = False):
    """Canonical text for local-only matching.

    NFKC folds fullwidth forms, invisible characters are removed, casefold
    handles casing, and runs of whitespace/hyphens/dashes collapse to one
    space so "my  health", "my - health" and "my health" match alike.
    Both spellings of judgment/judgement are treated as the same word.
    """
    text = fold_for_match(text, as_space=as_space, mark_camel=mark_camel)
    text = text.replace("judgement", "judgment")
    return MATCH_SEPARATOR_RE.sub(" ", text).strip()


def _term_in_variants(folded: str, variants) -> bool:
    """True when a folded term is in any reading, compacting multi-word terms.

    A multi-word phrase split with two hiding characters ("fit<U+2800>no<U+0300>te")
    only appears in the compact reading, so its own folded form is compacted too.
    A single-word term is never matched against the compact reading: with every
    space gone it would match across word joins ("Sam" inside "It's a mess").
    """
    if not folded:
        return False
    joined, separated, compact = variants
    if folded in joined or (separated and folded in separated):
        return True
    if " " in folded:
        flat = folded.replace(" ", "")
        if flat and compact and flat in compact:
            return True
    return False


def _normalised_variants(text: str, *, mark_camel: bool = True) -> tuple[str, str, str]:
    """normalise_for_match with hiding characters read as joiners AND separators.

    Removing them joins a token split inside a word ("medi<U+2800>cation",
    "sk-<U+0300>ABC"); spacing them keeps the gap between words ("my<U+2800>health",
    "fit<U+0300>note").  A phrase that uses hiding characters in BOTH roles
    ("fit<U+2800>no<U+0300>te") matches neither reading, so the compact reading
    (hiding characters and whitespace both removed: "fitnote") is scanned too;
    the phrase patterns allow their inter-word gaps to be absent.  ASCII text
    has no hiding characters and needs only the joined reading.
    """
    joined = normalise_for_match(text, mark_camel=mark_camel)
    if isinstance(text, str) and text.isascii():
        return (joined, "", "")
    separated = normalise_for_match(text, as_space=True, mark_camel=mark_camel)
    compact = re.sub(r"\s+", "", joined)
    return (joined,
            separated if separated != joined else "",
            compact if compact != joined else "")


def _is_text_content_part(part) -> bool:
    if isinstance(part, str):
        return True
    if isinstance(part, dict):
        if not isinstance(part.get("text"), str):
            return False
        part_type = part.get("type")
        if part_type is None:
            # The legacy dict-content shape {"text": "..."} is plain text; any
            # extra key (image_url, audio, ...) makes it a non-text part.
            return set(part) == {"text"}
        return part_type in TEXT_PART_TYPES
    return False


def non_text_content_private(body) -> bool:
    """True when a chat message carries anything that is not plain text.

    Images, audio, arbitrary dicts/objects and any non-string content item can
    contain raw bytes or opaque shapes that text masking cannot judge, so they
    are treated as local-only rather than scanned and assumed public.
    """
    if not isinstance(body, dict):
        return False
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            if isinstance(msg, str):
                continue
            return True
        content = msg.get("content")
        if content is None or isinstance(content, str):
            continue
        if isinstance(content, list):
            if any(not _is_text_content_part(part) for part in content):
                return True
            continue
        if not _is_text_content_part(content):
            return True
    return False


def header_map(headers) -> dict:
    if not headers:
        return {}
    if hasattr(headers, "items"):
        return {str(k).lower(): v for k, v in headers.items()}
    return {}


def _read_denylist_file(path: str) -> str:
    """Denylist file text, refusing links, non-regular files and oversize.

    Every failure is an ``OSError``: the callers on the request path
    (``content_private``, the router) already treat that as "denylist
    unreadable, stay private", so a non-UTF-8, planted or huge file fails
    closed instead of crashing the privacy gate with a raw
    ``UnicodeDecodeError`` or being buffered whole on every request.
    """
    try:
        p = Path(path).expanduser()
    except (OSError, RuntimeError, ValueError) as e:
        raise OSError(errno.EINVAL, f"denylist file {path!r} is not a usable path") from e
    try:
        # O_NOFOLLOW: a planted symlink is refused, never followed to a
        # file that was not the one checked. O_NONBLOCK: opening a FIFO
        # cannot hang the request path before the fstat refusal below.
        fd = os.open(p, os.O_RDONLY | os.O_NONBLOCK
                     | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        raise FileNotFoundError(f"denylist file {p} is missing") from None
    except (OSError, ValueError) as e:
        # ValueError covers an embedded NUL byte in the path.
        raise OSError(getattr(e, "errno", None) or errno.EINVAL,
                      f"denylist file {p} cannot be opened safely") from e
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError(errno.EINVAL,
                          f"denylist file {p} is not a private regular file")
        if info.st_size > MAX_DENYLIST_BYTES:
            raise OSError(errno.EFBIG,
                          f"denylist file {p} is {info.st_size} bytes, over "
                          f"the {MAX_DENYLIST_BYTES}-byte cap")
        chunks = []
        remaining = MAX_DENYLIST_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    finally:
        os.close(fd)
    if len(raw) > MAX_DENYLIST_BYTES:
        # Grew between fstat and read; the size check is not the bound.
        raise OSError(errno.EFBIG,
                      f"denylist file {p} exceeds the {MAX_DENYLIST_BYTES}-byte cap")
    try:
        # utf-8-sig: a BOM (several editors' default) must not corrupt the
        # first term/comment; identical to utf-8 for BOM-less files and
        # still strict on invalid bytes.
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise OSError(errno.EINVAL,
                      f"denylist file {p} is not valid UTF-8") from e


def load_denylist(cfg) -> list[str]:
    """Inline + file denylist terms, longest first; ``OSError`` on any doubt.

    A malformed shape must fail closed the same way an unreadable file
    does, never crash raw (``AttributeError``/``TypeError`` escaping the
    callers' ``OSError`` guards) or silently drop/char-split terms.
    """
    if not isinstance(cfg, dict):
        raise OSError(errno.EINVAL, "denylist config is not a table")
    sec = cfg.get("security")
    if sec is None:
        sec = {}
    if not isinstance(sec, dict):
        raise OSError(errno.EINVAL, "security config is not a table")
    inline = sec.get("redact_denylist")
    if inline is None:
        inline = []
    if not isinstance(inline, (list, tuple)):
        raise OSError(errno.EINVAL, "security.redact_denylist must be an array of strings")
    terms = []
    for item in inline:
        if not isinstance(item, str):
            raise OSError(errno.EINVAL,
                          "security.redact_denylist must be an array of strings")
        if item:
            terms.append(item)
    path = sec.get("redact_denylist_file")
    if path is None:
        path = ""
    if not isinstance(path, str):
        raise OSError(errno.EINVAL, "security.redact_denylist_file must be a string")
    if path:
        for line in _read_denylist_file(path).splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                terms.append(line)
    # Longest first so overlapping terms redact completely.
    return sorted(set(terms), key=lambda s: (-len(s), s))


def message_texts(messages) -> list[str]:
    """Every scannable text part of a message list, including non-string shapes.

    Uses the same _outbound_value_text() serialisation as outbound_texts() so
    dict-shaped content, dict-shaped tool-call arguments and malformed or extra
    message fields are scanned rather than skipped.
    """
    texts = []
    if not isinstance(messages, list):
        text = _outbound_value_text(messages)
        return [text] if text else texts
    for msg in messages:
        if not isinstance(msg, dict):
            text = _outbound_value_text(msg)
            if text:
                texts.append(text)
            continue
        for key, value in msg.items():
            if key == "role" or value is None:
                continue
            if key == "content":
                if isinstance(value, str):
                    texts.append(value)
                elif isinstance(value, list):
                    for part in value:
                        if isinstance(part, str):
                            texts.append(part)
                        elif part is not None:
                            text = _outbound_value_text(part)
                            if text:
                                texts.append(text)
                else:
                    text = _outbound_value_text(value)
                    if text:
                        texts.append(text)
            elif key == "tool_calls":
                if isinstance(value, list):
                    for call in value:
                        text = _outbound_value_text(call)
                        if text:
                            texts.append(text)
                else:
                    text = _outbound_value_text(value)
                    if text:
                        texts.append(text)
            elif key == "function_call":
                if isinstance(value, dict):
                    texts.extend(_function_call_texts(value))
                else:
                    text = _outbound_value_text(value)
                    if text:
                        texts.append(text)
            else:
                text = _outbound_value_text(value)
                if text:
                    texts.append(text)
    return texts


def _function_call_texts(fn) -> list[str]:
    texts = []
    if not isinstance(fn, dict):
        text = _outbound_value_text(fn)
        return [text] if text else texts
    if isinstance(fn.get("name"), str):
        texts.append(fn["name"])
    args = fn.get("arguments")
    if isinstance(args, str):
        texts.append(args)
    elif args is not None:
        text = _outbound_value_text(args)
        if text:
            texts.append(text)
    extra = {k: v for k, v in fn.items() if k not in ("name", "arguments") and v is not None}
    if extra:
        text = _outbound_value_text(extra)
        if text:
            texts.append(text)
    return texts


def tools_text(tools) -> str:
    """Serialised client tool schemas (names, descriptions, parameters)."""
    if not tools:
        return ""
    try:
        return json.dumps(tools, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(tools)


def tagged_private(body, headers) -> bool:
    h = header_map(headers)
    trust = str(h.get("x-megacook-trust") or "").strip().lower()
    private = str(h.get("x-megacook-private") or "").strip().lower()
    if trust and trust not in PUBLIC_TRUST:
        return True
    if private and private not in PUBLIC_TRUST:
        return True
    meta = body.get("metadata") if isinstance(body, dict) else None
    if isinstance(meta, dict):
        trust = str(meta.get("trust") or meta.get("classification") or "").strip().lower()
        if trust and trust not in PUBLIC_TRUST:
            return True
        if meta.get("private") is True:
            return True
    return False


def effective_private_patterns(custom) -> list[str]:
    """Built-in private patterns plus custom ones, with legacy defaults upgraded."""
    patterns = list(DEFAULT_PRIVATE_PATTERNS)
    for pattern in custom or []:
        if not isinstance(pattern, str) or not pattern:
            continue
        pattern = LEGACY_PRIVATE_PATTERNS.get(pattern, pattern)
        if pattern not in patterns:
            patterns.append(pattern)
    return patterns


def redaction_patterns(custom) -> list[str]:
    """Patterns masked out of an outbound payload: private patterns plus credentials.

    Credentials are masked like an email, not classified as personal context, so a
    code snippet carrying an API key is redacted and may still use the public lane.
    """
    return effective_private_patterns(custom) + list(CREDENTIAL_PATTERNS)


def content_private(body, cfg) -> bool:
    if not isinstance(cfg, dict):
        return True  # malformed config: fail closed, never crash raw
    sec = cfg.get("security")
    if not isinstance(sec, dict):
        sec = {}
    if non_text_content_private(body):
        return True
    # Every outbound part counts, not just messages and tools: a value in stop,
    # response_format or tool_choice reaches the provider too.
    if isinstance(body, dict):
        texts = outbound_texts(body)
    else:
        texts = message_texts(body)
    blob = "\n".join(texts)
    normalised_variants = _normalised_variants(blob)
    lowered = blob.lower()
    try:
        terms = load_denylist(cfg)
    except (FileNotFoundError, OSError):
        return True
    for term in terms:
        folded = normalise_for_match(term)
        if term.lower() in lowered or _term_in_variants(folded, normalised_variants):
            return True
    for marker in sec.get("private_markers") or []:
        if isinstance(marker, str) and marker:
            folded = normalise_for_match(marker)
            if marker.lower() in lowered or _term_in_variants(folded, normalised_variants):
                return True
    patterns = effective_private_patterns(sec.get("private_patterns"))
    scan = NON_PERSONAL_EMAIL_RE.sub(" ", ISO_TIMESTAMP_RE.sub(" ", blob))
    scans = [scan, fold_for_match(scan)]
    spaced = normalise_for_match(scan, as_space=True)
    if spaced not in scans:
        scans.append(spaced)
    if not scan.isascii():
        compact = re.sub(r"\s+", "", fold_for_match(scan))
        if compact not in scans:
            scans.append(compact)
    # A phrase pattern with \s* must not match across a camelCase identifier
    # ("universalCredit"); token patterns (email, NI, postcode) must see the
    # unbroken text, so each pattern gets the readings it can trust.
    camel_scans = [fold_for_match(scan, mark_camel=True),
                   normalise_for_match(scan, as_space=True, mark_camel=True)]
    if not scan.isascii():
        camel_scans.append(re.sub(r"\s+", "", camel_scans[0]))
    for pattern in patterns:
        readings = camel_scans if "\\s*" in pattern else scans
        if any(re.search(pattern, reading, re.I) for reading in readings):
            return True
        # Mixed-role splitters leave a phrase glued to the next word in every
        # reading above ("my healthrecord is bad"); on the spaced reading it
        # reads "my h ealth record is bad", which the letter-gapped copy of the
        # phrase pattern matches with its word boundaries intact.
        gapped = GAPPED_PHRASE_PATTERNS.get(pattern)
        if gapped and not scan.isascii() and re.search(gapped, camel_scans[1], re.I):
            return True
    return False


def local_only_private(body, cfg) -> bool:
    """Raw-text signals that keep a request on private providers after masking.

    Health and benefits documents must stay local-only even when masking has
    replaced the terms with [REDACTED], and an explicit security.private_markers
    hit counts even when the marker sits inside a masked email or denylist term.
    Evaluated on the unmasked request, before redaction. Non-string content
    parts (images, audio, arbitrary objects) are always local-only.
    """
    sec = cfg.get("security") or {}
    if non_text_content_private(body):
        return True
    blob = "\n".join(outbound_texts(body))
    normalised_variants = _normalised_variants(blob)
    for marker in sec.get("private_markers") or []:
        if isinstance(marker, str) and marker:
            folded_marker = normalise_for_match(marker)
            if _term_in_variants(folded_marker, normalised_variants):
                return True
    scan = NON_PERSONAL_EMAIL_RE.sub(" ", ISO_TIMESTAMP_RE.sub(" ", blob))
    variants = _normalised_variants(scan)
    for normalised in variants:
        if not normalised:
            continue
        for pattern in LOCAL_ONLY_PATTERNS:
            if re.search(pattern, normalised, re.I):
                return True
    if not scan.isascii() and variants[1]:
        # Mixed-role splitters ("my h<U+0300>ealth<U+200B>record is bad") glue the
        # phrase to the next word in every reading; on the spaced reading the
        # phrase is "my h ealth record is bad", so the letter-gapped copy of the
        # phrase patterns matches it with its word boundaries intact.
        for pattern in LOCAL_ONLY_PATTERNS:
            gapped = GAPPED_PHRASE_PATTERNS.get(pattern)
            if gapped and re.search(gapped, variants[1], re.I):
                return True
    return False


ALLOWED_CONTENT_SOURCES = frozenset({"code", "technical", "public_doc"})
PERSONAL_SOURCE_MARKERS = frozenset({
    "email", "messages", "message", "memory", "memory_derived", "person",
    "contact", "contacts", "personal",
})

# Hard filter for models that train on request data ("contributor" models).
# Zenith's rule: no API keys, tokens, passwords or credentials; no ID numbers
# (NI, NHS), addresses, bank or health/benefits documents. Everything else is fine.
# Any match refuses the request (fail closed); nothing is redacted and forwarded.
TRAINING_BLOCK_PATTERNS = CREDENTIAL_PATTERNS + (
    # National Insurance numbers: compact AB123456C and the spaced AB 12 34 56 C.
    r"\b[A-CEGHJ-PR-TW-Z]{2}(?:\s?\d{2}){3}\s?[A-D]\b",
    # Government IDs, bank details, card numbers (Visa/MC/Amex/Discover shapes).
    r"(?i)\bnhs\s*(?:number|no\.?)\b",
    r"\b\d{3}[\s-]\d{3}[\s-]\d{4}\b",
    r"(?i)\b(?:sort\s*code|account\s*(?:number|no\.?|#)|acct)\b\s*[:#]?\s*\d{6,12}\b",
    r"\b\d{2}-\d{2}-\d{2}\b",
    r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]){11,30}\b",
    r"\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6(?:011|5\d{2}))(?:[ -]?\d){11,15}\b",
    # Addresses: house number + CAPITALISED street name + street type. The capital
    # letter is required so prose like "5 ms each way" or "2 minutes down the road"
    # is not read as an address (false positives there refuse ordinary code).
    r"\b\d{1,4}[A-Za-z]?\s+(?:[A-Z][a-zA-Z'-]+\s+){1,3}"
    r"(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Drive|Dr|Close|Cl|Way|Court|Ct|"
    r"Place|Pl|Terrace|Crescent|Cres|Gardens|Grove|Hill)\b",
    # Health / benefits documents.
    HEALTH_BENEFITS_DOCUMENT_PATTERN,
)


def content_source_label(body, headers) -> str:
    h = header_map(headers)
    value = h.get("x-megacook-content-source")
    if isinstance(value, str) and value.strip():
        return value.strip().lower().replace("-", "_")
    meta = body.get("metadata") if isinstance(body, dict) else None
    if isinstance(meta, dict):
        source = meta.get("content_source") or meta.get("source_label")
        if isinstance(source, str) and source.strip():
            return source.strip().lower().replace("-", "_")
    return ""


def personal_source_markers(body, headers) -> set[str]:
    found = set()
    h = header_map(headers)
    raw = h.get("x-megacook-source-markers") or h.get("x-megacook-sources") or ""
    if isinstance(raw, str) and raw.strip():
        found.update(part.strip().lower().replace("-", "_") for part in raw.split(",") if part.strip())
    meta = body.get("metadata") if isinstance(body, dict) else None
    if isinstance(meta, dict):
        for key in ("source_markers", "sources", "content_markers"):
            value = meta.get(key)
            if isinstance(value, str) and value.strip():
                found.update(part.strip().lower().replace("-", "_") for part in value.split(",") if part.strip())
            elif isinstance(value, list):
                found.update(str(item).strip().lower().replace("-", "_") for item in value if str(item).strip())
        if meta.get("memory") or meta.get("memory_derived"):
            found.add("memory")
    return found


def no_personal_context_ok(body, headers, cfg, trust) -> bool:
    if trust == "private" or tagged_private(body, headers) or content_private(body, cfg):
        return False
    label = content_source_label(body, headers)
    if label not in ALLOWED_CONTENT_SOURCES:
        return False
    markers = personal_source_markers(body, headers)
    if markers & PERSONAL_SOURCE_MARKERS:
        return False
    if markers - ALLOWED_CONTENT_SOURCES:
        # Unknown markers fail closed.
        return False
    return True


def _outbound_value_text(value) -> str:
    """Text for one outbound value: strings as-is, everything else JSON-dumped.

    Non-string shapes (dict message content, dict tool-call arguments, response_format,
    stop, metadata, ...) are serialised rather than skipped so nothing answers a provider
    without being scanned.
    """
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


def outbound_texts(body) -> list[str]:
    """Every outbound text part of a chat request, including non-string shapes.

    Covers every message field except `role` (str, list of parts or dict content,
    tool_calls / function_call arguments of any shape) and every other request field
    (tools, response_format, tool_choice, stop, metadata, ...).
    """
    if not isinstance(body, dict):
        return [_outbound_value_text(body)] if body is not None else []
    texts = []
    messages = body.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict):
                for key, value in msg.items():
                    if key == "role":
                        continue
                    text = _outbound_value_text(value)
                    if text:
                        texts.append(text)
            else:
                text = _outbound_value_text(msg)
                if text:
                    texts.append(text)
    elif messages is not None:
        text = _outbound_value_text(messages)
        if text:
            texts.append(text)
    for key, value in body.items():
        if key == "messages":
            continue
        text = _outbound_value_text(value)
        if text:
            texts.append(text)
    return texts


def training_data_ok(body, headers, cfg, trust) -> bool:
    """Hard filter for a model that trains on request data (fail closed).

    Requires the labelled, non-personal request that no_personal_context_ok already
    checks, then refuses anything shaped like a credential, government ID, bank
    detail, address or health/benefits document. Scans every outbound text part:
    message content (any shape), tool-call names and arguments, client tool schemas
    and every other field of the request body. A request carrying messages but no
    scannable text is refused rather than treated as clean.
    """
    if not no_personal_context_ok(body, headers, cfg, trust):
        return False
    messages = body.get("messages") if isinstance(body, dict) else None
    if isinstance(messages, list) and messages:
        message_texts_only = []
        for msg in messages:
            if isinstance(msg, dict):
                message_texts_only.extend(
                    _outbound_value_text(v) for k, v in msg.items() if k != "role")
            else:
                message_texts_only.append(_outbound_value_text(msg))
        # Fail closed: a conversation whose messages carry no scannable text at all
        # (null content, empty dict, ...) is refused rather than passed as clean.
        if not any(t.strip() for t in message_texts_only):
            return False
    texts = outbound_texts(body)
    scan = ISO_TIMESTAMP_RE.sub(" ", "\n".join(texts))
    if not scan.strip():
        return True
    # Per-pattern flags: patterns that must be case-insensitive carry their own (?i),
    # so the capitalised-address rule keeps its capital-letter requirement.
    # Scan the visible text too: NFKC + invisible-character strip (keeping case) so a
    # zero-width character or fullwidth form cannot split a credential past the check.
    # Read hiding characters both as joiners and as spaces: a credential split
    # inside a token joins ("sk-<U+0300>ABC") and a phrase split between words
    # keeps its gap ("fit<U+0300>note").
    visible = strip_invisible_nfkc(scan)
    spaced = re.sub(r"\s+", " ", strip_invisible_nfkc(scan, as_space=True))
    readings = [scan, visible, spaced]
    if not scan.isascii():
        # Mixed-role splitters ("fit<U+2800>no<U+0300>te") only match when the
        # hiding characters and the whitespace are both gone; the phrase
        # patterns have optional inter-word gaps so they match here too.
        compact = re.sub(r"\s+", "", visible)
        if compact not in readings:
            readings.append(compact)
    # A phrase pattern with \s* must not match across a camelCase identifier
    # ("universalCredit"); token patterns (keys, bearer) must see the unbroken
    # text, so each pattern gets the readings it can trust.
    camel_readings = [CAMEL_BOUNDARY_RE.sub(CAMEL_BOUNDARY, visible),
                      CAMEL_BOUNDARY_RE.sub(CAMEL_BOUNDARY, spaced).casefold()]
    if not scan.isascii():
        camel_readings.append(re.sub(r"\s+", "", camel_readings[0].casefold()))
    for pattern in TRAINING_BLOCK_PATTERNS:
        cand = camel_readings if "\\s*" in pattern else readings
        if any(re.search(pattern, reading) for reading in cand):
            return False
        gapped = GAPPED_PHRASE_PATTERNS.get(pattern)
        if gapped and not scan.isascii() and re.search(gapped, camel_readings[1]):
            return False
    return True


def classify_trust(body, headers, cfg) -> str:
    if tagged_private(body, headers) or content_private(body, cfg):
        return "private"
    return "public"


def agent_identity(body, headers) -> str:
    h = header_map(headers)
    value = h.get("x-megacook-agent")
    if isinstance(value, str) and value.strip():
        return value.strip()
    meta = body.get("metadata") if isinstance(body, dict) else None
    if isinstance(meta, dict):
        agent = meta.get("agent") or meta.get("agent_id")
        if isinstance(agent, str) and agent.strip():
            return agent.strip()
    return "anonymous"


def redact_text(text: str, terms: list[str]) -> str:
    if not isinstance(text, str) or not terms:
        return text
    out = text
    for term in terms:
        if not term:
            continue
        # Case-insensitive replace without importing re for each term.
        lower = out.lower()
        needle = term.lower()
        start = 0
        pieces = []
        while True:
            i = lower.find(needle, start)
            if i < 0:
                pieces.append(out[start:])
                break
            pieces.append(out[start:i])
            pieces.append("[REDACTED]")
            start = i + len(term)
            lower = out.lower()
        out = "".join(pieces)
    return out


def redact_patterns(text: str, patterns) -> str:
    if not isinstance(text, str):
        return text
    out = text
    for pattern in patterns or []:
        if isinstance(pattern, str) and pattern:
            out = re.sub(pattern, "[REDACTED]", out, flags=re.I)
    if patterns:
        # Invisible or compatibility characters can split a secret so the raw
        # scan misses it - and a raw pass that already substituted a visible
        # prefix leaves the hidden remainder with no pattern left to find.
        # Fold the ORIGINAL text and re-scan it whenever any pattern is set:
        # if the folded text matches anything, drop the whole string rather
        # than let an obfuscated credential through unmasked.
        visible = strip_invisible_nfkc(text)
        spaced = strip_invisible_nfkc(text, as_space=True)
        if (visible != text or spaced != text) and any(
            isinstance(pattern, str) and pattern and (
                re.search(pattern, visible, flags=re.I)
                or re.search(pattern, spaced, flags=re.I)
            )
            for pattern in patterns
        ):
            return "[REDACTED]"
    return out


def _redact_structured(value, clean):
    """Redact every string in a structured value, preserving its shape.

    Walks dicts/lists recursively rather than cleaning a serialised JSON
    document, so keys, nested values, non-string scalars and non-JSON shapes
    are cleaned without corrupting structure or missing escaped text.
    """
    return _redact_walk(value, clean)


def _redact_walk(value, clean):
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, list):
        return [_redact_walk(v, clean) for v in value]
    if isinstance(value, tuple):
        return tuple(_redact_walk(v, clean) for v in value)
    if isinstance(value, dict):
        return {
            (_redact_walk(k, clean) if isinstance(k, str) else k): _redact_walk(v, clean)
            for k, v in value.items()
        }
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        text = str(value)
        cleaned = clean(text)
        return cleaned if cleaned != text else value
    return value


def _redact_function_call(fn, clean):
    if isinstance(fn, dict):
        f = {}
        for key, value in fn.items():
            if value is None:
                f[key] = value
            elif key == "arguments":
                if isinstance(value, str):
                    f[key] = clean(value)
                else:
                    f[key] = _redact_structured(value, clean)
            elif isinstance(value, str):
                f[key] = clean(value)
            else:
                f[key] = _redact_structured(value, clean)
        return f
    if isinstance(fn, str):
        return clean(fn)
    return _redact_structured(fn, clean)


def _redact_tool_calls(calls, clean):
    if isinstance(calls, list):
        new_calls = []
        for call in calls:
            if isinstance(call, dict):
                c = {}
                for key, value in call.items():
                    if value is None:
                        c[key] = value
                    elif key == "function" and isinstance(value, dict):
                        c[key] = _redact_function_call(value, clean)
                    elif isinstance(value, str):
                        c[key] = clean(value)
                    else:
                        c[key] = _redact_structured(value, clean)
                new_calls.append(c)
            elif isinstance(call, str):
                new_calls.append(clean(call))
            else:
                new_calls.append(_redact_structured(call, clean))
        return new_calls
    if isinstance(calls, str):
        return clean(calls)
    return _redact_structured(calls, clean)


def redact_messages(messages, terms, patterns=None):
    if (not terms and not patterns) or messages is None:
        return messages
    terms = terms or []

    def clean(s):
        return redact_patterns(redact_text(s, terms), patterns)

    if not isinstance(messages, list):
        if isinstance(messages, str):
            return clean(messages)
        return _redact_structured(messages, clean)

    out = []
    for msg in messages:
        if not isinstance(msg, dict):
            if isinstance(msg, str):
                out.append(clean(msg))
            else:
                out.append(_redact_structured(msg, clean))
            continue
        item = {}
        for key, value in msg.items():
            if value is None or key == "role":
                item[key] = value
            elif key == "content":
                if isinstance(value, str):
                    item[key] = clean(value)
                else:
                    item[key] = _redact_structured(value, clean)
            elif key == "tool_calls":
                item[key] = _redact_tool_calls(value, clean)
            elif key == "function_call":
                item[key] = _redact_function_call(value, clean)
            elif isinstance(value, str):
                item[key] = clean(value)
            else:
                item[key] = _redact_structured(value, clean)
        out.append(item)
    return out


def redact_tools(tools, terms, patterns=None):
    """Redact denylist terms from client tool schemas (descriptions, defaults...)."""
    if (not terms and not patterns) or not isinstance(tools, list):
        return tools

    def clean(s):
        return redact_patterns(redact_text(s, terms), patterns)

    def walk(value):
        if isinstance(value, str):
            return clean(value)
        if isinstance(value, list):
            return [walk(v) for v in value]
        if isinstance(value, dict):
            # Never rewrite tool/field names or type keywords: they are dispatch keys.
            skip = {"name", "type", "format", "pattern"}
            return {k: (v if k in skip else walk(v)) for k, v in value.items()}
        return value

    return walk(tools)


def redact_value(value, terms, patterns=None):
    """Redact denylist terms and private patterns from one structured value.

    Used for outbound fields outside messages and tools (stop, response_format,
    tool_choice) so a value there is masked like any message text.
    """
    if not terms and not patterns:
        return value
    terms = terms or []

    def clean(s):
        return redact_patterns(redact_text(s, terms), patterns)

    return _redact_structured(value, clean)


USER_KILL_SWITCH = "~/.config/megacook/kill-switch"


def _xdg_user_kill_switch_on() -> bool:
    """True when a switch sits beside an XDG-layout config.

    ``USER_KILL_SWITCH`` only names ``~/.config/...``; an operator whose
    config lives under ``$XDG_CONFIG_HOME/megacook/`` will drop the switch
    there.  Per the XDG base-directory spec a relative (or empty)
    ``XDG_CONFIG_HOME`` is ignored, never resolved against the process CWD.
    """
    raw = os.environ.get("XDG_CONFIG_HOME", "")
    if not raw:
        return False
    base = Path(raw)
    if not base.is_absolute():
        return False
    return kill_switch_active(base / "megacook" / "kill-switch")


def _configured_kill_switch_on() -> bool:
    """True when the *currently configured* kill-switch path is flipped.

    The config is reloaded on every check, so an explicit, empty or stale
    ``cfg`` held by a long-lived caller (a worker pool built once, a
    programmatic ``BuildConfig(kill_switch_path=None)``) can never drop a
    configured path that has since moved: paths only ever accumulate.
    ``config.load_optional()`` returning None means no config is installed,
    so no configured path can exist and the env/user/system checks already
    done are complete; any other load failure means the configured path
    cannot be verified, which fails closed (reads ON).
    """
    try:
        # Lazy import: config imports this module, so a top-level import
        # would be circular.  By call time both modules are fully loaded.
        from . import config as _config
        loaded = _config.load_optional()
    except Exception:
        return True
    if loaded is None:
        return False
    try:
        return kill_switch_on(loaded)
    except Exception:
        return True


def kill_switch_any(cfg=None) -> bool:
    """True when the kill switch is on: env, configured, user or system path.

    Use at outbound/worker entry points that do not already run behind the
    router or SendGuard.  Fails closed like :func:`kill_switch_on`.

    ``cfg`` is unioned with, never substituted for, the config currently on
    disk: the configured ``security.kill_switch_path`` is reloaded on every
    call, so passing ``{}`` or a stale cfg cannot silently drop it, and a
    config that cannot be loaded reads as ON.  The user switch is honoured
    at both ``~/.config/megacook/kill-switch`` and, when
    ``XDG_CONFIG_HOME`` is absolute, ``$XDG_CONFIG_HOME/megacook/kill-switch``.
    """
    if kill_switch_on(cfg or {}):
        return True
    if kill_switch_active(USER_KILL_SWITCH):
        return True
    if _xdg_user_kill_switch_on():
        return True
    return _configured_kill_switch_on()


def kill_switch_any_paths(paths=None) -> bool:
    """True when any of ``paths`` (str/tuple/list/None) or a default switch is on.

    The base case is unconditional: ``kill_switch_any(None)`` (env, system,
    user/XDG paths and the currently configured path, reloaded) is always
    checked first, so an empty/None path set can never skip those checks.
    Extra paths only ever add to the OR.
    """
    if kill_switch_any(None):
        return True
    if not paths:
        return False
    if isinstance(paths, (str, os.PathLike)):
        paths = (paths,)
    flat = []
    for p in paths:
        if isinstance(p, (tuple, list)):
            flat.extend(q for q in p if q)
        elif p:
            flat.append(p)
    return any(kill_switch_active(p) for p in flat)


def kill_switch_on(cfg) -> bool:
    path = (cfg.get("security") or {}).get("kill_switch_path")
    env_flag = os.environ.get("MEGACOOK_KILL_SWITCH", "").strip().lower()
    if env_flag in PRIVATE_VALUES:
        return True
    if kill_switch_active(path):
        return True
    # System-wide optional override: an administrator can stop every router,
    # whatever security.kill_switch_path points at (e.g. the user-layout path
    # ~/.config/megacook/kill-switch), by creating /etc/megacook/kill-switch.
    return kill_switch_active(SYSTEM_KILL_SWITCH)


# ------------------------------------------------------------------ offline preview
MAX_PREVIEW_CHARS = 200_000

def preview_redaction(text, terms=()):
    """What the outbound guard would do to *text*, without sending anything.

    Returns the private/local-only verdicts and the redacted text exactly as
    redact_text+redaction_patterns would mask it. The original text is never
    echoed back beyond the redacted form.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if len(text) > MAX_PREVIEW_CHARS:
        raise ValueError("text too large for preview (max %d chars)" % MAX_PREVIEW_CHARS)
    clean_terms = [t for t in (terms or ()) if isinstance(t, str) and t]
    cfg = {"security": {"redact_denylist": clean_terms}}
    body = {"messages": [{"role": "user", "content": text}]}
    patterns = redaction_patterns(None)
    redacted = redact_patterns(redact_text(text, clean_terms), patterns)
    return {
        "private": bool(content_private(body, cfg)),
        "local_only": bool(local_only_private(body, cfg)),
        "redacted": redacted,
        "redactions": redacted.count("[REDACTED]"),
        "changed": redacted != text,
        "chars": len(text),
    }

def main(argv=None):
    """python3 -m megacook.privacy [--term T]... [--file F] [--json] [TEXT...]

    Exit 1 when the text classifies private, 0 when it does not, 2 on error.
    """
    import argparse
    import sys
    parser = argparse.ArgumentParser(prog="megacook privacy-preview",
        description="Offline: show how text would be classified and redacted")
    parser.add_argument("text", nargs="*", help="text to preview (default: stdin)")
    parser.add_argument("--term", action="append", default=[],
                        help="extra denylist term to redact (repeatable)")
    parser.add_argument("--file", help="read text from this file instead")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.file:
            text = Path(args.file).expanduser().read_text(encoding="utf-8")
        elif args.text:
            text = " ".join(args.text)
        else:
            text = sys.stdin.read(MAX_PREVIEW_CHARS + 1)
        result = preview_redaction(text, terms=args.term)
    except (OSError, ValueError) as exc:
        print("privacy-preview: %s" % exc, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["redacted"])
        print("private=%s local_only=%s redactions=%d" % (
            result["private"], result["local_only"], result["redactions"]),
            file=sys.stderr)
    return 1 if result["private"] else 0

if __name__ == "__main__":
    raise SystemExit(main())
