"""Offline preview of a proposed outbound send. Sends and reserves nothing.

This composes the existing guards into one dry-run answer for a caller that
is about to send something (mail, webhook, relay, browser submit):

- sendguard: the destination must be the configured owner address (with its
  plus-addressing policy) or an explicitly allowlisted destination, header
  values must not carry CR/LF injection, and the kill switch blocks.
- privacy: the payload is classified (content_private / local_only_private /
  tagged_private) and the preview is masked with the private + credential
  redaction patterns, the training-data block patterns (cards, IBANs, bank
  details, addresses, health/benefits documents), denylist terms and private
  markers. Sensitive or personal-identifier dict keys (``password``,
  ``api_key``, ``address`` ...) have their whole value masked, because a bare
  value under such a key matches no pattern on its own.
- structured: when a schema is given the payload is validated against the
  documented JSON-Schema subset. Schema errors are sanitised before they are
  returned: structured's raw errors can embed the offending value and payload
  property names, neither of which may be echoed here.

The verdict is fail-closed. ``allow`` requires every check to pass: kill
switch off, destination owner/allowlisted, no detected secret or private
content, payload well-formed and within bounds, and schema valid when given.
Anything detected as secret/private blocks rather than "allow with
redactions": the caller must fix the payload and preview again, so there is
never a question of sending the original while believing the masked preview
went out. An ``allow`` is still not authorisation to send -- the real send
must go through the existing guarded path (sendguard vet / yes-gate), which
is what ``next_action`` says. Detection is pattern-based, as in privacy.py:
encoded or split-across-fields secrets can evade it, so ``allow`` means "no
known problem found", not proof of safety.

The original secret/private text is never echoed: reasons are stable codes,
the preview and destination preview are masked (or omitted when redaction
cannot be trusted, the payload is oversized/deep/cyclic, or it is not UTF-8),
and no exception message from a lower layer is passed through.
"""
from __future__ import annotations

import math
import os
import re
import unicodedata
from dataclasses import dataclass

from .privacy import (
    TRAINING_BLOCK_PATTERNS,
    content_private,
    kill_switch_on,
    load_denylist,
    local_only_private,
    redact_patterns,
    redact_text,
    redaction_patterns,
    strip_invisible_nfkc,
    tagged_private,
)
from .sendguard import (
    POLICIES,
    SendGuardError,
    kill_switch_active,
    normalize_address,
    reject_header_value,
)
from .structured import validate_schema

__all__ = ["SendPreview", "preview_send", "MAX_PAYLOAD_BYTES"]

MAX_PAYLOAD_BYTES = 65_536
_MAX_NODES = 2_000
_MAX_DEPTH = 64
_MAX_DESTINATION_CHARS = 512
_MAX_TERMS = 512
_MAX_PATTERNS = 64
_MAX_SCHEMA_ERRORS = 20
_REDACTED = "[REDACTED]"
_OMITTED = "[omitted: redaction unavailable]"

# Masking beyond privacy.redaction_patterns + TRAINING_BLOCK_PATTERNS.
_EXTRA_PATTERNS = (
    # PEM private-key blocks, including a truncated block with no END line.
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?"
    r"(?:-----END [A-Z ]*PRIVATE KEY-----|$)",
    # URL userinfo credentials and credential-bearing webhook paths.
    r"\b[a-z][a-z0-9+.-]*://[^\s/@:]+:[^\s/@]+@[^\s]+",
    r"\bhttps?://[^\s/]+/(?:services|api/webhooks?|webhooks?)/[^\s]+",
    # Sensitive query parameters.
    r"[?&](?:token|api[_-]?key|secret|signature|auth|password|access[_-]?token)"
    r"=[^&\s]+",
    # Telegram bot tokens and Google API keys (other key shapes are in
    # privacy.CREDENTIAL_PATTERNS).
    r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b",
    r"\bAIza[A-Za-z0-9_-]{35}\b",
    # Bare Basic credentials (require a digit so "basic configuration" is safe).
    r"(?i)\bbasic\s+(?=[A-Za-z0-9+/=]*\d)[A-Za-z0-9+/=]{12,}",
    # Long bare digit runs: card/account numbers without separators.
    r"\b\d{15,19}\b",
    r"(?i)\baccount\s+\d{6,12}\b",
    # Lowercase street address ("12 acacia avenue"); the capitalised form is
    # in TRAINING_BLOCK_PATTERNS. One or two name words only, so prose like
    # "2 minutes down the road" does not match.
    r"\b\d{1,4}[a-z]?\s+(?:[a-z][a-z'-]+\s+){1,2}"
    r"(?:street|road|avenue|lane|drive|close|court|place|terrace|crescent)\b",
)

# key=value / "key": "value" assignments; the callback decides whether the
# key is sensitive, so ordinary prose and token_count=42 stay untouched.
_ASSIGNMENT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])[\"']?([A-Za-z][A-Za-z0-9_-]{0,63})[\"']?\s*[:=]\s*"
    r"(?:\"([^\"]{4,})\"|'([^']{4,})'|([^\s\"',;}\]]{4,}))"
)
_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(authorization|set-cookie|cookie)\s*:\s*[^\r\n]+")

_SAFE_KEY_SUFFIXES = frozenset({
    "count", "counts", "total", "limit", "usage", "remaining", "budget",
    "verified", "valid", "type", "kind",
})
_SENSITIVE_JOINED = frozenset({
    "password", "passwd", "passphrase", "secret", "token", "apikey",
    "secretkey", "privatekey", "accesskey", "sessionkey", "signingkey",
    "authorization", "cookie", "credential", "credentials",
})
_SENSITIVE_ENDINGS = (
    "password", "passwd", "passphrase", "secret", "token", "apikey",
    "secretkey", "privatekey", "accesskey", "sessionkey", "signingkey",
    "authorization", "cookie", "credential", "credentials",
)
_IDENTIFIER_JOINED = frozenset({
    "email", "phone", "mobile", "telephone", "address", "postcode",
    "zipcode", "dob", "dateofbirth", "passport", "iban", "sortcode",
    "accountnumber", "cardnumber", "nationalinsurance", "nhsnumber",
})
_IDENTIFIER_ENDINGS = (
    "email", "phone", "mobile", "telephone", "address", "postcode",
    "zipcode", "dateofbirth", "passport", "iban", "sortcode",
    "accountnumber", "cardnumber", "nationalinsurance", "nhsnumber",
)
_HEADER_KEYS = frozenset({
    "subject", "to", "cc", "bcc", "replyto", "from", "sender",
})
_PLACEHOLDER_VALUES = frozenset({
    "true", "false", "null", "none", "redacted", "[redacted]",
})

# Deterministic reason ordering, most blocking first; also drives next_action.
_REASON_ORDER = (
    "kill_switch_active",
    "preview_failed_closed",
    "configuration_invalid",
    "owner_configuration_invalid",
    "redaction_unavailable",
    "payload_too_large",
    "payload_too_deep",
    "payload_cyclic",
    "payload_not_utf8",
    "payload_empty",
    "payload_malformed",
    "payload_contains_control_characters",
    "payload_contains_invisible_characters",
    "header_injection_risk",
    "destination_missing",
    "destination_invalid",
    "destination_not_allowlisted",
    "secret_or_private_content",
    "schema_invalid",
)
_NEXT_ACTIONS = (
    (("kill_switch_active",), "do_not_send_kill_switch_active"),
    (("preview_failed_closed",), "do_not_send_preview_failed"),
    (("configuration_invalid", "owner_configuration_invalid",
      "redaction_unavailable"), "fix_configuration_and_preview_again"),
    (("payload_too_large", "payload_too_deep", "payload_cyclic",
      "payload_not_utf8", "payload_empty", "payload_malformed",
      "payload_contains_control_characters",
      "payload_contains_invisible_characters", "header_injection_risk"),
     "fix_payload_and_preview_again"),
    (("destination_missing", "destination_invalid",
      "destination_not_allowlisted"),
     "fix_destination_and_preview_again"),
    (("secret_or_private_content",),
     "remove_or_redact_flagged_content_and_preview_again"),
    (("schema_invalid",), "fix_payload_to_match_schema_and_preview_again"),
)


@dataclass(frozen=True)
class SendPreview:
    """Dry-run verdict. Holds only masked text; safe to log or serialise."""

    verdict: str                 # "allow" or "block"
    reasons: tuple               # stable reason codes, empty when allowed
    redacted_preview: object     # masked payload copy, or an "[omitted...]" str
    destination_preview: str     # masked destination
    schema_valid: object        # True/False, or None when no schema given
    schema_errors: tuple         # sanitised schema errors
    next_action: str

    @property
    def allowed(self) -> bool:
        return self.verdict == "allow"

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "allowed": self.allowed,
            "reasons": list(self.reasons),
            "redacted_preview": self.redacted_preview,
            "destination_preview": self.destination_preview,
            "schema_valid": self.schema_valid,
            "schema_errors": list(self.schema_errors),
            "next_action": self.next_action,
        }


class _State:
    def __init__(self):
        self.reasons = set()
        self.secret_flagged = False
        self.malformed = False


class _Context:
    def __init__(self, terms, patterns, cfg_classify):
        self.terms = terms
        self.patterns = patterns
        self.cfg_classify = cfg_classify


def _key_parts(key):
    folded = strip_invisible_nfkc(key).casefold()
    segments = [s for s in re.split(r"[^a-z0-9]+", folded) if s]
    return segments, "".join(segments)


def _sensitive_key(key) -> bool:
    segments, joined = _key_parts(key)
    if segments and segments[-1] in _SAFE_KEY_SUFFIXES:
        return False
    if joined in _SENSITIVE_JOINED or joined.endswith(_SENSITIVE_ENDINGS):
        return True
    return any(s in ("password", "passwd", "passphrase") for s in segments)


def _identifier_key(key) -> bool:
    segments, joined = _key_parts(key)
    if segments and segments[-1] in _SAFE_KEY_SUFFIXES:
        return False
    return joined in _IDENTIFIER_JOINED or joined.endswith(_IDENTIFIER_ENDINGS)


def _mask_assignments(text: str) -> str:
    text = _AUTH_HEADER_RE.sub(lambda m: f"{m.group(1)}: {_REDACTED}", text)

    def replace(match):
        key = match.group(1)
        value = match.group(2) or match.group(3) or match.group(4) or ""
        if not _sensitive_key(key):
            return match.group(0)
        lowered = value.casefold()
        if lowered in _PLACEHOLDER_VALUES or lowered.startswith("[redacted") \
                or set(value) <= set("*xX."):
            return match.group(0)
        if value.startswith("<") and value.endswith(">"):
            return match.group(0)
        return f"{key}={_REDACTED}"

    return _ASSIGNMENT_RE.sub(replace, text)


def _clean_string(text, ctx, state) -> str:
    """Mask one string; flag state when anything secret/private is found."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        state.reasons.add("payload_not_utf8")
        state.malformed = True
        state.secret_flagged = True
        return _REDACTED
    if any((ord(c) < 32 and c not in "\n\r\t") or 127 <= ord(c) <= 159
           or ord(c) in (0x2028, 0x2029) for c in text):
        # Control characters can split a secret past every pattern and can
        # inject into logs; the whole string is untrustworthy.
        state.reasons.add("payload_contains_control_characters")
        state.malformed = True
        state.secret_flagged = True
        return _REDACTED
    try:
        folded = strip_invisible_nfkc(text)
        if folded != text:
            # Obfuscated assignment or denylist term: masking a span of the
            # raw text would leave the hidden remainder readable.
            spaced = strip_invisible_nfkc(text, as_space=True)
            readings = (folded.casefold(), " ".join(spaced.casefold().split()))
            if _mask_assignments(folded) != folded or any(
                    term.casefold() in reading
                    for term in ctx.terms for reading in readings):
                state.secret_flagged = True
                return _REDACTED
        cleaned = _mask_assignments(text)
        cleaned = redact_text(cleaned, ctx.terms)
        cleaned = redact_patterns(cleaned, ctx.patterns)
        changed = cleaned != text
        if any(c.isalpha() for c in text):
            body = {"payload": text}
            if local_only_private(body, ctx.cfg_classify):
                # Health/legal/benefits context: the phrase itself is the
                # private span and no pattern masks it, so mask the node.
                state.secret_flagged = True
                return _REDACTED
            if not changed and content_private(body, ctx.cfg_classify):
                # Classified private but nothing was masked: the cause is a
                # phrase/marker reading we cannot span-mask. Mask the node.
                state.secret_flagged = True
                return _REDACTED
    except Exception:
        state.reasons.add("redaction_unavailable")
        state.malformed = True
        state.secret_flagged = True
        return _REDACTED
    if changed:
        state.secret_flagged = True
    if cleaned.startswith("\ufeff"):
        cleaned = cleaned[1:]
    if any(unicodedata.category(c) == "Cf" and c not in "\u200c\u200d"
           for c in cleaned):
        # Bidi/format controls can spoof how the preview reads.
        cleaned = "".join(
            "\ufffd" if unicodedata.category(c) == "Cf"
            and c not in "\u200c\u200d" else c for c in cleaned)
        state.reasons.add("payload_contains_invisible_characters")
        state.malformed = True
    return cleaned


def _prescan(payload, max_bytes, state) -> bool:
    """Bound size/depth/nodes and detect cycles. False: omit the preview."""
    nodes = 0
    chars = 0
    active = set()
    stack = [(payload, 0, False)]
    while stack:
        value, depth, exiting = stack.pop()
        if exiting:
            active.discard(id(value))
            continue
        nodes += 1
        if nodes > _MAX_NODES:
            state.reasons.add("payload_too_large")
            state.malformed = True
            return False
        if depth > _MAX_DEPTH:
            state.reasons.add("payload_too_deep")
            state.malformed = True
            return False
        if isinstance(value, dict):
            if id(value) in active:
                state.reasons.add("payload_cyclic")
                state.malformed = True
                return False
            active.add(id(value))
            stack.append((value, depth, True))
            for key, item in value.items():
                if isinstance(key, str):
                    chars += len(key) if len(key) > max_bytes else len(
                        key.encode("utf-8", "surrogatepass"))
                else:
                    state.reasons.add("payload_malformed")
                    state.malformed = True
                stack.append((item, depth + 1, False))
        elif isinstance(value, (list, tuple)):
            if id(value) in active:
                state.reasons.add("payload_cyclic")
                state.malformed = True
                return False
            active.add(id(value))
            stack.append((value, depth, True))
            for item in value:
                stack.append((item, depth + 1, False))
        elif isinstance(value, str):
            chars += len(value) if len(value) > max_bytes else len(
                value.encode("utf-8", "surrogatepass"))
        elif isinstance(value, (bytes, bytearray, memoryview)):
            chars += len(value)
            state.reasons.add("payload_malformed")
            state.malformed = True
        elif isinstance(value, bool) or value is None or isinstance(
                value, (int, float)):
            pass
        else:
            state.reasons.add("payload_malformed")
            state.malformed = True
        if chars > max_bytes:
            state.reasons.add("payload_too_large")
            state.malformed = True
            return False
    return True


def _normalize(value):
    """JSON-like deep copy for schema/classifier use; never returned."""
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()
                if isinstance(k, str)}
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    return None


def _walk(value, ctx, state):
    if isinstance(value, dict):
        preview = {}
        for key, item in value.items():
            if not isinstance(key, str):
                state.reasons.add("payload_malformed")
                state.malformed = True
                clean_key = "[omitted: unsupported key]"
                item_preview = _REDACTED
            else:
                clean_key = _clean_string(key, ctx, state)
                present = not (item is None or item is False or (
                    isinstance(item, (str, list, tuple, dict))
                    and len(item) == 0))
                if present and (_sensitive_key(key) or _identifier_key(key)):
                    state.secret_flagged = True
                    item_preview = _REDACTED
                elif _key_parts(key)[1] in _HEADER_KEYS and isinstance(item, str):
                    try:
                        reject_header_value(item, "header")
                    except SendGuardError:
                        state.reasons.add("header_injection_risk")
                        state.malformed = True
                        state.secret_flagged = True
                        item_preview = _REDACTED
                    else:
                        item_preview = _walk(item, ctx, state)
                else:
                    item_preview = _walk(item, ctx, state)
            unique = clean_key
            suffix = 2
            while unique in preview:
                unique = f"{clean_key} [{suffix}]"
                suffix += 1
            preview[unique] = item_preview
        return preview
    if isinstance(value, (list, tuple)):
        return [_walk(item, ctx, state) for item in value]
    if isinstance(value, str):
        return _clean_string(value, ctx, state)
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        if value.bit_length() > 256:
            state.reasons.add("payload_malformed")
            state.malformed = True
            return _REDACTED
        if abs(value) >= 10 ** 14:
            state.secret_flagged = True
            return _REDACTED
        if redact_patterns(str(value), ctx.patterns) != str(value):
            state.secret_flagged = True
            return _REDACTED
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            state.reasons.add("payload_malformed")
            state.malformed = True
            return "[omitted: non-finite number]"
        return value
    state.reasons.add("payload_malformed")
    state.malformed = True
    return "[omitted: unsupported value]"


def _preview_blob_flagged(preview, ctx) -> bool:
    """Final sweep: does the masked preview still read as secret/private?

    Per-node masking cannot see a phrase or token split across fields
    (``{"a": "my", "b": "health record"}``). Joining the preview's own
    strings -- space-joined and concatenated -- and re-running the
    classifiers catches what remains readable after masking; a hit means
    the whole preview is replaced, since the span cannot be isolated.
    """
    parts = []
    values = []

    def collect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                parts.append(key)
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, str):
            parts.append(value)
            values.append(value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            parts.append(str(value))
            values.append(str(value))

    collect(preview)
    for blob in (" ".join(parts), "".join(parts),
                 " ".join(values), "".join(values)):
        if not blob.strip():
            continue
        if _mask_assignments(blob) != blob:
            return True
        if redact_patterns(redact_text(blob, ctx.terms), ctx.patterns) != blob:
            return True
        body = {"payload": blob}
        if content_private(body, ctx.cfg_classify) \
                or local_only_private(body, ctx.cfg_classify):
            return True
    return False


def _str_list(value, max_items, max_len):
    """Validated list of strings, or None when the shape is wrong."""
    if value is None:
        return []
    if not isinstance(value, (list, tuple)) or len(value) > max_items:
        return None
    out = []
    for item in value:
        if not isinstance(item, str) or len(item) > max_len:
            return None
        out.append(item)
    return out


_SCHEMA_KEYWORDS = frozenset({
    "type", "properties", "required", "additionalProperties", "items",
    "enum", "anyOf", "minimum", "maximum", "minLength", "maxLength",
    "title", "description",
})
_SCHEMA_TYPES = frozenset({
    "object", "array", "string", "boolean", "null", "integer", "number",
})


def _json_like(value, depth=0) -> bool:
    if depth > _MAX_DEPTH:
        return False
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_like(v, depth + 1)
                   for k, v in value.items())
    if isinstance(value, list):
        return all(_json_like(v, depth + 1) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, (str, bool, int)) or value is None


def _schema_ok(schema, depth, budget, safe_names) -> bool:
    """Reject schemas structured.validate_schema would silently ignore."""
    budget[0] -= 1
    if budget[0] < 0 or depth > _MAX_DEPTH or not isinstance(schema, dict):
        return False
    if any(not isinstance(k, str) or k not in _SCHEMA_KEYWORDS for k in schema):
        return False
    declared = schema.get("type")
    if declared is not None:
        types = declared if isinstance(declared, list) else [declared]
        if not types or any(t not in _SCHEMA_TYPES for t in types):
            return False
    for word in ("title", "description"):
        if word in schema and (not isinstance(schema[word], str)
                               or len(schema[word]) > 512):
            return False
    for bound in ("minimum", "maximum"):
        if bound in schema and (isinstance(schema[bound], bool)
                                or not isinstance(schema[bound], (int, float))
                                or not math.isfinite(schema[bound])):
            return False
    if "minimum" in schema and "maximum" in schema \
            and schema["minimum"] > schema["maximum"]:
        return False
    for bound in ("minLength", "maxLength"):
        if bound in schema and (isinstance(schema[bound], bool)
                                or not isinstance(schema[bound], int)
                                or not 0 <= schema[bound] <= 1_000_000):
            return False
    if "minLength" in schema and "maxLength" in schema \
            and schema["minLength"] > schema["maxLength"]:
        return False
    if "enum" in schema:
        enum = schema["enum"]
        if not isinstance(enum, list) or not enum or len(enum) > 256 \
                or not all(_json_like(v) for v in enum):
            return False
    if "required" in schema:
        required = _str_list(schema["required"], 256, 128)
        if required is None:
            return False
        safe_names.update(required)
    if "properties" in schema:
        properties = schema["properties"]
        if not isinstance(properties, dict) or len(properties) > 256:
            return False
        for name, sub in properties.items():
            if not isinstance(name, str) or len(name) > 128:
                return False
            safe_names.add(name)
            if not _schema_ok(sub, depth + 1, budget, safe_names):
                return False
    if "additionalProperties" in schema:
        additional = schema["additionalProperties"]
        if not isinstance(additional, bool) and not _schema_ok(
                additional, depth + 1, budget, safe_names):
            return False
    if "items" in schema and not _schema_ok(
            schema["items"], depth + 1, budget, safe_names):
        return False
    if "anyOf" in schema:
        any_of = schema["anyOf"]
        if not isinstance(any_of, list) or not any_of or len(any_of) > 64:
            return False
        if not all(_schema_ok(sub, depth + 1, budget, safe_names)
                   for sub in any_of):
            return False
    return True


_SCHEMA_ERROR_RES = (
    (re.compile(r"^(\$.*): expected type (.+)$", re.S), "type"),
    (re.compile(r"^(\$.*): required field is missing$", re.S), "required"),
    (re.compile(r"^(\$.*): additional property is not allowed$", re.S),
     "additional"),
    (re.compile(r"^(\$.*): shorter than minLength (\d+)$", re.S), "minlen"),
    (re.compile(r"^(\$.*): longer than maxLength (\d+)$", re.S), "maxlen"),
    (re.compile(r"^(\$.*): .* is below minimum .*$", re.S), "minimum"),
    (re.compile(r"^(\$.*): .* is above maximum .*$", re.S), "maximum"),
    (re.compile(r"^(\$.*): .* is not one of .*$", re.S), "enum"),
    (re.compile(r"^(\$.*): does not match any of the anyOf schemas$", re.S),
     "anyof"),
    (re.compile(r"^(\$.*): schema/value nesting exceeds \d+ levels$", re.S),
     "depth"),
    (re.compile(r"^(\$.*): schema validation work exceeds \d+ nodes$", re.S),
     "work"),
)


def _safe_schema_path(path, safe_names) -> str:
    """Keep array indices and schema-declared field names; mask the rest.

    Payload property names are payload text and may themselves be secret, so
    only names the schema declares (and that look like plain identifiers) are
    shown.
    """
    if not path.startswith("$"):
        return "$"
    rest = path[1:]
    out = "$"
    default_patterns = redaction_patterns(None) + list(TRAINING_BLOCK_PATTERNS)
    while rest:
        index = re.match(r"\[(\d+)\]", rest)
        if index:
            out += f"[{index.group(1)}]"
            rest = rest[index.end():]
            continue
        field = re.match(r"\.([^.\[\]]+)", rest)
        if not field:
            return "$"
        name = field.group(1)
        if name in safe_names and len(name) <= 64 \
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) \
                and not _sensitive_key(name) \
                and redact_patterns(name, default_patterns) == name:
            out += f".{name}"
        else:
            out += ".*"
        rest = rest[field.end():]
    return out


def _sanitise_schema_errors(errors, safe_names) -> tuple:
    out = []
    for error in list(errors)[:_MAX_SCHEMA_ERRORS]:
        path, message = "$", "schema validation failed"
        if isinstance(error, str):
            for pattern, kind in _SCHEMA_ERROR_RES:
                match = pattern.match(error)
                if not match:
                    continue
                path = _safe_schema_path(match.group(1), safe_names)
                if kind == "type":
                    types = [t for t in match.group(2).split("/")
                             if t in _SCHEMA_TYPES]
                    message = (f"expected type {'/'.join(types)}" if types
                               else "unexpected type")
                elif kind == "required":
                    message = "required field is missing"
                elif kind == "additional":
                    message = "additional property is not allowed"
                elif kind == "minlen":
                    message = f"shorter than minLength {match.group(2)}"
                elif kind == "maxlen":
                    message = f"longer than maxLength {match.group(2)}"
                elif kind == "minimum":
                    message = "below minimum"
                elif kind == "maximum":
                    message = "above maximum"
                elif kind == "enum":
                    message = "value is not one of the allowed values"
                elif kind == "anyof":
                    message = "does not match any of the anyOf schemas"
                elif kind == "depth":
                    message = "schema/value nesting exceeds limit"
                elif kind == "work":
                    message = "schema validation work exceeds limit"
                break
        out.append(f"{path}: {message}")
    if len(errors) > _MAX_SCHEMA_ERRORS:
        out.append("$: further schema errors omitted")
    return tuple(out)


def _check_schema(schema, normalized, payload_ok):
    """(schema_valid, sanitised errors); (None, ()) when no schema given."""
    if schema is None:
        return None, ()
    if schema is True:
        return (True, ()) if payload_ok else (
            False, ("$: payload could not be validated",))
    if schema is False:
        return False, ("$: schema rejects all values",)
    safe_names = set()
    if not _schema_ok(schema, 0, [2_000], safe_names):
        return False, ("$: schema is malformed or unsupported",)
    if not payload_ok:
        return False, ("$: payload could not be validated",)
    try:
        errors = validate_schema(normalized, schema)
    except Exception:
        return False, ("$: payload could not be validated",)
    return not errors, _sanitise_schema_errors(errors, safe_names)


def _destination_preview(destination, ctx) -> str:
    if ctx is None or not isinstance(destination, str) or not destination.strip():
        return "[omitted]"
    text = destination.strip()
    if "@" in text or "<" in text:
        return _REDACTED
    if "://" in text:
        scheme = text.split("://", 1)[0].casefold()
        if re.fullmatch(r"[a-z][a-z0-9+.-]*", scheme):
            return f"{scheme}://{_REDACTED}"
        return _REDACTED
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}", text):
        # A plain label is shown only if it carries nothing flagged; use a
        # throwaway state so the destination cannot add payload reasons.
        if _clean_string(text, ctx, _State()) == text:
            return text
    return _REDACTED


def preview_send(payload, destination=None, *, owner=None,
                 allowed_destinations=None, schema=None, cfg=None,
                 plus_addressing="exact", kill_switch_path=None,
                 denylist_terms=None, private_patterns=None,
                 max_payload_bytes=MAX_PAYLOAD_BYTES) -> SendPreview:
    """Preview a proposed send offline. Never sends, reserves or raises.

    ``destination`` must match ``owner`` (sendguard owner-only policy) or an
    entry of ``allowed_destinations`` (exact match, email entries compared
    normalised); with neither configured the verdict always blocks.
    ``cfg`` is a megacook config dict whose security section supplies private
    patterns/markers, the redaction denylist and the kill-switch path.
    """
    try:
        return _preview_send(
            payload, destination, owner=owner,
            allowed_destinations=allowed_destinations, schema=schema, cfg=cfg,
            plus_addressing=plus_addressing, kill_switch_path=kill_switch_path,
            denylist_terms=denylist_terms, private_patterns=private_patterns,
            max_payload_bytes=max_payload_bytes)
    except Exception:
        return SendPreview(
            verdict="block", reasons=("preview_failed_closed",),
            redacted_preview=_OMITTED, destination_preview="[omitted]",
            schema_valid=False if schema is not None else None,
            schema_errors=(("$: payload could not be validated",)
                           if schema is not None else ()),
            next_action="do_not_send_preview_failed")


def _preview_send(payload, destination, *, owner, allowed_destinations,
                  schema, cfg, plus_addressing, kill_switch_path,
                  denylist_terms, private_patterns, max_payload_bytes):
    state = _State()
    reasons = state.reasons

    if isinstance(max_payload_bytes, bool) \
            or not isinstance(max_payload_bytes, int) \
            or not 256 <= max_payload_bytes <= 1_000_000:
        reasons.add("configuration_invalid")
        max_payload_bytes = MAX_PAYLOAD_BYTES
    if plus_addressing not in POLICIES:
        reasons.add("configuration_invalid")
        plus_addressing = "exact"

    # --- redaction configuration (privacy) ---
    redaction_ok = True
    cfg_dict = {}
    security = {}
    if cfg is None:
        pass
    elif isinstance(cfg, dict):
        cfg_dict = cfg
        raw_security = cfg.get("security")
        if raw_security is None:
            security = {}
        elif isinstance(raw_security, dict):
            security = raw_security
        else:
            redaction_ok = False
    else:
        redaction_ok = False

    cfg_patterns = _str_list(security.get("private_patterns"),
                             _MAX_PATTERNS, 512)
    markers = _str_list(security.get("private_markers"), _MAX_TERMS, 256)
    cfg_terms = _str_list(security.get("redact_denylist"), _MAX_TERMS, 256)
    denylist_file = security.get("redact_denylist_file")
    extra_patterns = _str_list(private_patterns, _MAX_PATTERNS, 512)
    extra_terms = _str_list(denylist_terms, _MAX_TERMS, 256)
    if cfg_patterns is None or markers is None or cfg_terms is None \
            or extra_patterns is None or extra_terms is None \
            or not (denylist_file is None or isinstance(denylist_file, str)):
        redaction_ok = False
        cfg_patterns = cfg_patterns or []
        markers = markers or []
        extra_patterns = extra_patterns or []
        extra_terms = extra_terms or []

    terms = []
    if redaction_ok:
        try:
            terms = load_denylist(cfg_dict)
        except Exception:
            # Missing/unreadable denylist: its path and terms are not echoed.
            redaction_ok = False
            terms = []
    terms = terms + [t for t in markers + extra_terms if t]
    if len(terms) > _MAX_TERMS or any(len(t) > 256 for t in terms):
        redaction_ok = False
    terms = sorted(set(terms), key=lambda s: (-len(s), s))

    custom_patterns = cfg_patterns + extra_patterns
    if len(custom_patterns) > _MAX_PATTERNS:
        redaction_ok = False
    patterns = []
    seen = set()
    for pattern in redaction_patterns(custom_patterns) \
            + list(TRAINING_BLOCK_PATTERNS) + list(_EXTRA_PATTERNS):
        if pattern not in seen:
            seen.add(pattern)
            patterns.append(pattern)
    if redaction_ok:
        try:
            for pattern in patterns:
                re.compile(pattern, re.I)
        except re.error:
            redaction_ok = False

    ctx = None
    if redaction_ok:
        cfg_classify = {"security": {
            "private_patterns": custom_patterns,
            "private_markers": markers,
            "redact_denylist": terms,
        }}
        ctx = _Context(terms, patterns, cfg_classify)
    else:
        reasons.add("configuration_invalid")

    # --- kill switch (sendguard + privacy, env and system switch included) ---
    cfg_switch = security.get("kill_switch_path")
    if cfg_switch is not None and (not isinstance(cfg_switch, str)
                                   or not cfg_switch):
        reasons.add("configuration_invalid")
        cfg_switch = None
    explicit_switch = None
    if kill_switch_path is not None:
        try:
            explicit_switch = os.fspath(kill_switch_path)
        except TypeError:
            explicit_switch = None
        if not isinstance(explicit_switch, str) or not explicit_switch:
            reasons.add("configuration_invalid")
            explicit_switch = None
    switch_cfg = {"security": {"kill_switch_path": cfg_switch}}
    if kill_switch_on(switch_cfg) or kill_switch_active(explicit_switch):
        reasons.add("kill_switch_active")

    # --- destination (sendguard owner-only / explicit allowlist) ---
    owner_norm = None
    if owner is not None:
        if not isinstance(owner, str) or not owner.strip() \
                or len(owner) > _MAX_DESTINATION_CHARS:
            reasons.add("owner_configuration_invalid")
        else:
            try:
                owner_norm = normalize_address(owner, plus_addressing)
            except SendGuardError:
                reasons.add("owner_configuration_invalid")
    allowlist = _str_list(allowed_destinations, 64, _MAX_DESTINATION_CHARS)
    if allowlist is None or any(not entry.strip() for entry in allowlist or []):
        reasons.add("configuration_invalid")
        allowlist = []
    if destination is None or (isinstance(destination, str)
                               and not destination.strip()):
        reasons.add("destination_missing")
    elif not isinstance(destination, str) \
            or len(destination) > _MAX_DESTINATION_CHARS:
        reasons.add("destination_invalid")
    else:
        try:
            reject_header_value(destination, "destination")
        except SendGuardError:
            reasons.add("destination_invalid")
        else:
            matched = False
            if owner_norm is not None:
                try:
                    matched = normalize_address(
                        destination, plus_addressing) == owner_norm
                except SendGuardError:
                    matched = False
            if not matched:
                for entry in allowlist:
                    if destination.strip() == entry.strip():
                        matched = True
                        break
                    if "@" in destination and "@" in entry:
                        try:
                            if normalize_address(destination, plus_addressing) \
                                    == normalize_address(entry, plus_addressing):
                                matched = True
                                break
                        except SendGuardError:
                            continue
            if not matched:
                reasons.add("destination_not_allowlisted")

    # --- payload ---
    payload_value = payload
    if isinstance(payload, (bytes, bytearray, memoryview)):
        raw = bytes(payload)
        if len(raw) > max_payload_bytes:
            reasons.add("payload_too_large")
            state.malformed = True
            payload_value = None
        else:
            try:
                payload_value = raw.decode("utf-8")
            except UnicodeDecodeError:
                reasons.add("payload_not_utf8")
                state.malformed = True
                state.secret_flagged = True
                payload_value = None
    empty = payload_value is None and "payload_not_utf8" not in reasons \
        and "payload_too_large" not in reasons
    if isinstance(payload_value, str) and not payload_value.strip():
        empty = True
    if isinstance(payload_value, (dict, list, tuple)) and not payload_value:
        empty = True
    if empty:
        reasons.add("payload_empty")
        state.malformed = True

    preview = _OMITTED
    normalized = None
    payload_ok = False
    if payload_value is not None and not empty:
        if _prescan(payload_value, max_payload_bytes, state):
            normalized = _normalize(payload_value)
            payload_ok = not state.malformed
            if ctx is not None:
                preview = _walk(payload_value, ctx, state)
                payload_ok = payload_ok and not state.malformed
                # Whole-payload classification catches tagged-private
                # metadata and anything the per-node masking missed.
                body = normalized if isinstance(normalized, dict) \
                    else {"payload": normalized}
                try:
                    global_private = tagged_private(body, None) \
                        or (isinstance(normalized, dict)
                            and tagged_private({"metadata": normalized}, None)) \
                        or content_private(body, ctx.cfg_classify) \
                        or local_only_private(body, ctx.cfg_classify)
                    sweep_flagged = preview is not _OMITTED \
                        and _preview_blob_flagged(preview, ctx)
                except Exception:
                    global_private = True
                    sweep_flagged = False
                    reasons.add("redaction_unavailable")
                    preview = _OMITTED
                if sweep_flagged:
                    state.secret_flagged = True
                    preview = _REDACTED
                elif global_private and not state.secret_flagged:
                    state.secret_flagged = True
                    if preview is not _OMITTED:
                        preview = _REDACTED
    elif payload_value is not None:
        preview = _normalize(payload_value) if ctx is not None else _OMITTED

    if state.secret_flagged:
        reasons.add("secret_or_private_content")

    schema_valid, schema_errors = _check_schema(schema, normalized, payload_ok)
    if schema_valid is False:
        reasons.add("schema_invalid")

    ordered = tuple(r for r in _REASON_ORDER if r in reasons)
    if ordered:
        next_action = next(
            action for codes, action in _NEXT_ACTIONS
            if any(code in reasons for code in codes))
        verdict = "block"
    else:
        next_action = "proceed_through_existing_guarded_send_path"
        verdict = "allow"
    return SendPreview(
        verdict=verdict, reasons=ordered, redacted_preview=preview,
        destination_preview=_destination_preview(destination, ctx),
        schema_valid=schema_valid, schema_errors=schema_errors,
        next_action=next_action)
