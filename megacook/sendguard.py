"""Standalone outbound send guard.

megacook's router does not send mail or messages. Enforcement exists only in a
sending process that calls vet() (or SendGuard.vet) and then sends the returned
VettedMessage directly. Checking an address and later sending a different
object is not supported: the vetted object is the only payload to send.

Plus-addressing policy is explicit:
- "exact": owner+tag@domain is a different address from owner@domain and is refused
- "strip": the +tag suffix is removed before comparison
"""
from __future__ import annotations

import os
import sqlite3
import time
from dataclasses import dataclass
from email.header import decode_header
from email.utils import getaddresses
from pathlib import Path

POLICIES = ("exact", "strip")
FIELDS = ("to", "cc", "bcc", "reply_to")


class SendGuardError(ValueError):
    pass


@dataclass(frozen=True)
class VettedMessage:
    to: tuple[str, ...]
    cc: tuple[str, ...]
    bcc: tuple[str, ...]
    reply_to: tuple[str, ...]
    subject: str
    body: str
    idempotency_key: str
    owner: str


def _lstat_switch(target: str) -> None:
    """os.lstat seam for kill_switch_active; tests patch this to simulate errors."""
    os.lstat(target)


def kill_switch_active(path) -> bool:
    """True when the kill switch is present, or when its state cannot be verified.

    Fails closed: only FileNotFoundError / NotADirectoryError positively prove
    there is no switch. A PermissionError (for example an unsearchable parent
    directory) or any other OSError leaves the switch's state unknown and reads
    as active, so a stop switch that cannot be checked stops traffic rather than
    letting it through. lstat is used deliberately: the path entry itself counts,
    so a symlink whose target is missing is still a switch someone put there.
    """
    if not path:
        return False
    # Normalise through Path before lstat: it strips trailing slashes (which
    # would otherwise raise NotADirectoryError and read as OFF), collapses
    # redundant separators and '.' segments, resolves a leading ~, and raises
    # RuntimeError for an unresolvable ~ (no HOME and no passwd entry) or
    # ValueError for an embedded NUL byte. Any of those means the switch's
    # state cannot be verified, so they fail closed.
    #
    # Deliberately no os.path.normpath: it collapses '..' lexically, which is
    # wrong when a preceding component is a symlink. 'link/../KILL' with
    # link -> /a/b resolves to /a/KILL in the kernel, not './KILL'. Leaving
    # '..' in the path lets the kernel resolve it against the real filesystem.
    try:
        target = str(Path(path).expanduser())
    except (RuntimeError, ValueError, TypeError):
        return True
    try:
        _lstat_switch(target)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except (OSError, ValueError):
        return True
    return True


def normalize_address(raw, plus_addressing="exact") -> str:
    if plus_addressing not in POLICIES:
        raise SendGuardError("plus_addressing must be 'exact' or 'strip'")
    if not isinstance(raw, str):
        raise SendGuardError("address must be a string")
    text = " ".join(raw.split())
    if not text:
        raise SendGuardError("empty address")
    parsed = getaddresses([text])
    if len(parsed) != 1:
        raise SendGuardError("address must contain exactly one mailbox")
    _name, addr = parsed[0]
    addr = addr.strip()
    if addr.count("@") != 1:
        raise SendGuardError("address must contain a single @")
    local, domain = addr.split("@")
    local = local.strip().lower()
    domain = domain.strip().rstrip(".").lower()
    if not local or not domain or any(c.isspace() for c in local + domain):
        raise SendGuardError("invalid address")
    try:
        domain = domain.encode("idna").decode("ascii")
    except UnicodeError as e:
        raise SendGuardError("invalid IDNA domain") from e
    if plus_addressing == "strip" and "+" in local:
        local = local.split("+", 1)[0]
        if not local:
            raise SendGuardError("invalid address")
    return f"{local}@{domain}"


def _as_list(value):
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    raise SendGuardError("recipient fields must be a string or a list of strings")


def _normalize_field(value, plus_addressing):
    out = []
    for item in _as_list(value):
        if not isinstance(item, str):
            raise SendGuardError("recipient fields must be a string or a list of strings")
        # A single field may contain a comma-separated mailbox list.
        parts = getaddresses([item])
        if not parts:
            raise SendGuardError("invalid address")
        for name, addr in parts:
            display = f"{name} <{addr}>" if name else addr
            out.append(normalize_address(display, plus_addressing))
    return tuple(out)


class KeyStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        os.chmod(self.path, 0o600)
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS sent_keys (
                key TEXT PRIMARY KEY, reserved_at REAL NOT NULL)""")

    def _db(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.execute("BEGIN IMMEDIATE")
        return _Txn(db)

    def reserve(self, key: str) -> None:
        with self._db() as db:
            try:
                db.execute("INSERT INTO sent_keys(key, reserved_at) VALUES(?,?)", (key, time.time()))
            except sqlite3.IntegrityError:
                raise SendGuardError("idempotency key already used; refusing duplicate send") from None


def _validate_key(idempotency_key) -> str:
    if not isinstance(idempotency_key, str) or not idempotency_key.strip() \
            or idempotency_key != idempotency_key.strip():
        raise SendGuardError("idempotency key is required and must be derived from the task id")
    if "\r" in idempotency_key or "\n" in idempotency_key:
        raise SendGuardError("idempotency key must not contain CR or LF")
    return idempotency_key


def reserve_external_send(store_path, idempotency_key, kill_switch_path=None) -> bool:
    """Reserve a non-email external send (hook, webhook, relay, browser submit).

    Same at-most-once store as :meth:`SendGuard.vet`: the key is persisted
    before the caller sends and is never released, so a retried send with the
    same task-derived key returns False and must not go out again. Returns
    True for the first (and only) attempt. The kill switch refuses all sends.
    """
    from .privacy import kill_switch_on
    switch_cfg = {"security": {"kill_switch_path": kill_switch_path or "/etc/megacook/kill-switch"}}
    if kill_switch_on(switch_cfg) or kill_switch_active(kill_switch_path):
        raise SendGuardError("kill switch is active; refusing all sends")
    try:
        KeyStore(store_path).reserve(_validate_key(idempotency_key))
    except SendGuardError as e:
        if "already used" in str(e):
            return False
        raise
    return True


class _Txn:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self.db

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.db.execute("COMMIT")
            elif self.db.in_transaction:
                self.db.execute("ROLLBACK")
        finally:
            self.db.close()
        return False


class SendGuard:
    def __init__(self, owner, store_path, plus_addressing="exact", kill_switch_path=None):
        if plus_addressing not in POLICIES:
            raise SendGuardError("plus_addressing must be 'exact' or 'strip'")
        self.plus_addressing = plus_addressing
        self.owner = normalize_address(owner, plus_addressing)
        self.store = KeyStore(store_path)
        self.kill_switch_path = kill_switch_path

    def vet(self, message, idempotency_key) -> VettedMessage:
        from .privacy import kill_switch_on
        switch_cfg = {"security": {"kill_switch_path": self.kill_switch_path or "/etc/megacook/kill-switch"}}
        if kill_switch_on(switch_cfg) or kill_switch_active(self.kill_switch_path):
            raise SendGuardError("kill switch is active; refusing all sends")
        if not isinstance(idempotency_key, str) or not idempotency_key.strip() or idempotency_key != idempotency_key.strip():
            raise SendGuardError("idempotency key is required and must be derived from the task id")
        if "\r" in idempotency_key or "\n" in idempotency_key:
            raise SendGuardError("idempotency key must not contain CR or LF")
        if not isinstance(message, dict):
            raise SendGuardError("message must be an object")
        fields = {name: _normalize_field(message.get(name), self.plus_addressing) for name in FIELDS}
        recipients = fields["to"] + fields["cc"] + fields["bcc"] + fields["reply_to"]
        if not fields["to"]:
            raise SendGuardError("To is required")
        for addr in recipients:
            if addr != self.owner:
                raise SendGuardError("recipient refused: not the configured owner address")
        subject = message.get("subject", "")
        body = message.get("body", "")
        if not isinstance(subject, str) or not isinstance(body, str):
            raise SendGuardError("subject and body must be strings")
        reject_header_value(subject, "subject")
        for key, value in message.items():
            if key in FIELDS or key in ("subject", "body"):
                continue
            if isinstance(value, str):
                reject_header_value(value, key)
        # Reserve before returning so a crash after vet cannot send twice on retry.
        self.store.reserve(idempotency_key.strip())
        return VettedMessage(
            to=fields["to"], cc=fields["cc"], bcc=fields["bcc"], reply_to=fields["reply_to"],
            subject=subject, body=body, idempotency_key=idempotency_key.strip(), owner=self.owner,
        )


def _decoded_header_text(value: str) -> str:
    parts = []
    try:
        decoded = decode_header(value)
    except Exception:
        return value
    for chunk, charset in decoded:
        if isinstance(chunk, bytes):
            try:
                parts.append(chunk.decode(charset or "utf-8", "replace"))
            except LookupError:
                # Unknown RFC 2047 charset: decode 1:1 so CR/LF/control bytes
                # stay visible to the header check instead of raising.
                parts.append(chunk.decode("latin-1"))
        else:
            parts.append(chunk)
    return "".join(parts)


def reject_header_value(value, what) -> None:
    if not isinstance(value, str):
        raise SendGuardError(f"{what} must not contain CR or LF")
    texts = [value, _decoded_header_text(value)]
    for text in texts:
        for ch in text:
            code = ord(ch)
            if ch in "\r\n\u2028\u2029\u0085" or code < 32 or 127 <= code <= 159:
                raise SendGuardError(f"{what} must not contain CR or LF")


def mime_bytes(vetted: VettedMessage) -> bytes:
    """Build a minimal MIME message from a vetted object. No extra headers."""
    reject_header_value(vetted.subject, "subject")
    lines = [
        "To: " + ", ".join(vetted.to),
        "Subject: " + vetted.subject,
        "MIME-Version: 1.0",
        "Content-Type: text/plain; charset=utf-8",
    ]
    if vetted.cc:
        lines.insert(1, "Cc: " + ", ".join(vetted.cc))
    if vetted.reply_to:
        lines.append("Reply-To: " + ", ".join(vetted.reply_to))
    for line in lines:
        reject_header_value(line, "header")
    return ("\r\n".join(lines) + "\r\n\r\n" + vetted.body).encode()


def vet(message, *, owner, idempotency_key, store_path, plus_addressing="exact", kill_switch_path=None):
    return SendGuard(owner, store_path, plus_addressing, kill_switch_path).vet(message, idempotency_key)
