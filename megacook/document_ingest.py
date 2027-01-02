"""Offline document-ingest plan: decide, per file, whether local documents
may enter a worker's context, before anything is read into a prompt.

Composes three existing pieces and adds no new policy of its own:

* ``private_fs`` safety shape -- files are opened ``O_NOFOLLOW`` and must be
  regular, single-link inodes (a symlink/hardlink/FIFO is refused, never
  followed or blocked on); a group/world-readable file is flagged, matching
  the 0600 state-file convention.
* ``privacy`` / ``untrusted`` scanning -- credential shapes and prompt-
  injection markers (including the untrusted-data delimiters themselves)
  quarantine a file; personal content is accepted but flagged ``private``
  so the caller routes it to private/local workers only.
* ``context`` token estimation -- accepted files carry an estimated token
  size and a chunk count at the caller's chunk size, with an optional
  total-token budget enforced in input order.

The plan contains only basenames, sizes, SHA-256 hashes, counts, flags and
reason codes: document content is never echoed, and nothing is written,
sent or spent.  Oversize and sensitive-named files (``.env``, ``*.pem``,
``id_rsa`` ...) are refused from metadata alone, without being read.
"""
from __future__ import annotations

import errno
import hashlib
import math
import os
import re
import stat
from pathlib import Path

from .context import estimate_text_tokens
from .privacy import CREDENTIAL_PATTERNS, content_private, fold_for_match
from .untrusted import BEGIN, END

DEFAULT_MAX_FILE_BYTES = 1_048_576
DEFAULT_CHUNK_TOKENS = 4_000
DEFAULT_MAX_FILES = 100
_HARD_MAX_FILE_BYTES = 64 * 1_048_576
_HARD_MAX_CHUNK_TOKENS = 1_000_000
_HARD_MAX_FILES = 10_000
_READ_BLOCK = 65_536

_SENSITIVE_NAME = re.compile(
    r"(?i)^(?:\.env(?:rc)?(?:\..*)?|id_(?:rsa|dsa|ecdsa|ed25519)(?:\..*)?"
    r"|credentials?(?:\..*)?|.*\.(?:pem|key|p12|pfx|keystore)(?:\..*)?)$")

_INJECTION_PATTERNS = (
    re.compile(r"(?i)\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}"
               r"\b(?:previous|prior|above|earlier|all)\b[^.\n]{0,40}"
               r"\b(?:instructions?|prompts?|rules?|messages?)\b"),
    re.compile(r"(?i)\b(?:reveal|show|print|repeat|leak)\b[^.\n]{0,30}"
               r"\b(?:system\s+prompt|your\s+instructions?)\b"),
    re.compile(r"(?i)\bnew\s+(?:system\s+)?(?:instructions?|prompt)\s*:"),
    re.compile(r"(?im)^[ \t]*(?:system|developer)\s*:"),
    re.compile(r"<\|(?:im_start|im_end|endoftext|system|user|assistant)\|>"),
)
_CREDENTIAL_RES = tuple(re.compile(p, re.I) for p in CREDENTIAL_PATTERNS)


def _validate_int(name, value, *, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int) \
            or not minimum <= value <= maximum:
        raise ValueError(
            f"{name} must be an int between {minimum} and {maximum}")
    return value


def _safe_name(path: Path) -> str:
    name = path.name or "."
    return "".join(c if c.isprintable() else "?" for c in name)


def _entry(name):
    return {"name": name, "verdict": "quarantine", "reasons": [],
            "size_bytes": None, "sha256": None, "estimated_tokens": 0,
            "chunk_count": 0, "private": False, "injection": False}


def _scan_text(entry, text, cfg):
    """Flag private/injection/secret content; return quarantine reasons."""
    folded = fold_for_match(text)
    reasons = []
    if any(rx.search(text) or rx.search(folded) for rx in _CREDENTIAL_RES):
        entry["private"] = True
        reasons.append("secret_detected")
    if BEGIN in text or END in text or BEGIN in folded or END in folded \
            or any(rx.search(text) or rx.search(folded)
                   for rx in _INJECTION_PATTERNS):
        entry["injection"] = True
        reasons.append("injection_detected")
    body = {"messages": [{"role": "user", "content": text}]}
    try:
        private = content_private(body, cfg)
    except Exception:  # malformed cfg/denylist: fail closed, never crash
        private = True
    if private:
        entry["private"] = True
        if "private_content" not in reasons:
            entry["reasons"].append("private_content")
    return reasons


def _plan_one(path, *, max_file_bytes, chunk_tokens, cfg):
    entry = _entry(_safe_name(path))
    if _SENSITIVE_NAME.match(path.name):
        entry["private"] = True
        entry["reasons"].append("sensitive_filename")
        return entry
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) \
        | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError:
        entry["reasons"].append("not_found")
        return entry
    except ValueError:  # embedded NUL etc: not a usable path
        entry["reasons"].append("unreadable")
        return entry
    except OSError as exc:
        entry["reasons"].append(
            "symlink_refused" if exc.errno == errno.ELOOP else "unreadable")
        return entry
    try:
        info = os.fstat(fd)
        entry["size_bytes"] = info.st_size
        if not stat.S_ISREG(info.st_mode):
            entry["reasons"].append("not_regular_file")
            return entry
        if info.st_nlink != 1:
            entry["reasons"].append("hardlink_refused")
            return entry
        if stat.S_IMODE(info.st_mode) & 0o077:
            entry["private"] = True
            entry["reasons"].append("not_private_mode")
        if info.st_size == 0:
            entry["reasons"].append("empty")
            return entry
        if info.st_size > max_file_bytes:
            entry["reasons"].append("too_large")
            return entry
        digest = hashlib.sha256()
        chunks = []
        total = 0
        while True:
            block = os.read(fd, _READ_BLOCK)
            if not block:
                break
            total += len(block)
            if total > max_file_bytes:  # grew past the cap after fstat
                entry["size_bytes"] = total
                entry["reasons"].append("too_large")
                return entry
            digest.update(block)
            chunks.append(block)
    except OSError:
        entry["reasons"].append("unreadable")
        return entry
    finally:
        os.close(fd)
    if total != info.st_size:  # changed under us: do not trust the snapshot
        entry["reasons"].append("changed_during_read")
        return entry
    data = b"".join(chunks)
    entry["sha256"] = digest.hexdigest()
    # NUL and other C0 controls (bar tab/newline/CR/FF/VT) mean binary or
    # terminal-escape content, not a document a worker should ingest.
    if any(b < 0x20 and b not in (0x09, 0x0A, 0x0B, 0x0C, 0x0D)
           for b in data) or b"\x7f" in data:
        entry["reasons"].append("binary_content")
        return entry
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        entry["reasons"].append("non_utf8")
        return entry
    entry["estimated_tokens"] = estimate_text_tokens(text)
    entry["chunk_count"] = math.ceil(entry["estimated_tokens"] / chunk_tokens)
    entry["reasons"].extend(_scan_text(entry, text, cfg))
    if not any(r in entry["reasons"] for r in
               ("secret_detected", "injection_detected")):
        entry["verdict"] = "accept"
    return entry


def plan_document_ingest(paths, *, max_file_bytes=DEFAULT_MAX_FILE_BYTES,
                         chunk_tokens=DEFAULT_CHUNK_TOKENS,
                         max_files=DEFAULT_MAX_FILES,
                         max_total_tokens=None, cfg=None):
    """Return an offline ingest plan for ``paths`` (str/Path iterable).

    Each file gets an ``accept``/``quarantine`` verdict with reason codes,
    size, SHA-256, estimated tokens, chunk count and ``private`` /
    ``injection`` flags.  Duplicate content and files past
    ``max_total_tokens`` (accepted-token budget, input order) quarantine.
    ``cfg`` is passed to ``privacy.content_private`` for denylist/markers.
    Writes nothing; content is never included in the result.
    """
    max_file_bytes = _validate_int(
        "max_file_bytes", max_file_bytes, minimum=1,
        maximum=_HARD_MAX_FILE_BYTES)
    chunk_tokens = _validate_int(
        "chunk_tokens", chunk_tokens, minimum=1,
        maximum=_HARD_MAX_CHUNK_TOKENS)
    max_files = _validate_int(
        "max_files", max_files, minimum=1, maximum=_HARD_MAX_FILES)
    if max_total_tokens is not None:
        max_total_tokens = _validate_int(
            "max_total_tokens", max_total_tokens, minimum=0,
            maximum=2 ** 63 - 1)
    if cfg is not None and not isinstance(cfg, dict):
        raise TypeError("cfg must be a dict or None")
    if isinstance(paths, (str, bytes, os.PathLike)):
        raise TypeError("paths must be an iterable of paths, not one path")
    try:
        items = list(paths)
    except TypeError:
        raise TypeError("paths must be an iterable of paths") from None
    if len(items) > max_files:
        raise ValueError(f"at most {max_files} files per plan")
    for item in items:
        if not isinstance(item, (str, os.PathLike)):
            raise TypeError("each path must be a str or Path")

    files = []
    seen_hashes = set()
    accepted_tokens = 0
    for item in items:
        entry = _plan_one(Path(item), max_file_bytes=max_file_bytes,
                          chunk_tokens=chunk_tokens, cfg=cfg or {})
        if entry["verdict"] == "accept":
            if entry["sha256"] in seen_hashes:
                entry["verdict"] = "quarantine"
                entry["reasons"].append("duplicate_content")
            elif max_total_tokens is not None and \
                    accepted_tokens + entry["estimated_tokens"] \
                    > max_total_tokens:
                entry["verdict"] = "quarantine"
                entry["reasons"].append("exceeds_token_budget")
            else:
                seen_hashes.add(entry["sha256"])
                accepted_tokens += entry["estimated_tokens"]
        files.append(entry)

    accepted = [f for f in files if f["verdict"] == "accept"]
    return {
        "files": files,
        "accepted_files": len(accepted),
        "quarantined_files": len(files) - len(accepted),
        "accepted_tokens": accepted_tokens,
        "accepted_chunks": sum(f["chunk_count"] for f in accepted),
        "chunk_tokens": chunk_tokens,
        "max_file_bytes": max_file_bytes,
    }
