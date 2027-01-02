#!/usr/bin/env python3
"""zc — shared-awareness CLI for the Jarvis bots (atlas, sentinel, bigz).

State lives in a coordination directory (default ``~/zenith-coord``, override
``ZC_DIR`` or ``--dir``):

  active.json     token: {"holder","since","expires","channel"[,"key","sig"]}
  claims.jsonl    {"ts","bot","item","status","note"[,"key","sig"]}    claimed | done | released
  board.json      {"schema":1,"bots":{...}[,"keys":{bot:{"fingerprint","since","retired"}}]}
  timeline.jsonl  {"ts","bot","kind","text"[,"key","sig"]}  kind: event | token | handoff | takeover | verify
  reviews.jsonl   {"ts","bot","date","did","failed","improvement"[,"key","sig"]}

Every write is signed with the bot's Ed25519 key once the bot has a registered key
(private key in ``~/.config/zc/keys/<bot>.ed25519``, 0600 in a 0700 dir, refused
on load if linked or group/world-accessible; public keys registered in
``board.json``).  ``zc verify`` exits non-zero (1) when any entry is BAD-SIG
(``--advisory`` restores report-only rc 0); unsigned entries are accepted only for a bot
with no registered key yet and are flagged by ``zc verify`` / ``zc brief``.  Retired
keys still verify history but are refused for new appends; registering a key needs a
proof-of-possession signature and rotating needs a signature by the current key.

Every mutation takes an exclusive flock on ``.claims.lock`` (shared with the other bots' helpers) and JSON files are replaced
atomically.  Nothing here stores secrets: callers must keep keys, codes and personal
identifiers (NI, NHS numbers) out of note/text arguments.

Identity comes from ``--bot NAME`` or ``ZC_BOT`` (atlas | sentinel | bigz); the
``active`` and ``status`` commands take the bot as an argument instead.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

BOTS = ("atlas", "sentinel", "bigz")
TOKEN_TTL_SECONDS = 1200       # 20-minute token, renewed while the chat continues
STALE_AFTER_SECONDS = 2 * 3600  # a bot not seen for 2h is flagged in the brief
CLAIM_WINDOW_SECONDS = 48 * 3600
MAX_TEXT = 400
# Bounds for state reads: board/active are tiny objects and ledger entries
# carry at most MAX_TEXT chars of text, so anything past these caps is
# corrupt or planted, not a bigger legitimate state.  The ledger total cap
# is generous (history grows) but still stops an unbounded buffer.
MAX_STATE_BYTES = 8 * 1024 * 1024
MAX_JSONL_BYTES = 64 * 1024 * 1024
MAX_JSONL_LINE_BYTES = 64 * 1024
# Fail-closed filter for free text written to the shared files: a note/text that
# looks like a password, API key, bearer token or card number is refused.
SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|secret|api[_ -]?key|bearer|token\s*[:=]|sk-[a-z0-9]{8,}|"
    r"ghp_[a-z0-9]{10,})\b|\b(?:\d[ -]?){13,19}\b")

# ---------------------------------------------------------------- Ed25519 (RFC 8032)
# Pure-stdlib Ed25519 so zc has no external dependency. Used only to sign and verify
# the ledger entries; keys never touch the shared directory (only public keys do).
_P = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_D2 = (2 * _D) % _P
_I = pow(2, (_P - 1) // 4, _P)


def _ed_xrecover(y):
    xx = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P != 0:
        x = (x * _I) % _P
    if x % 2 != 0:
        x = _P - x
    return x


_B_Y = 4 * pow(5, _P - 2, _P) % _P
_B = (_ed_xrecover(_B_Y), _B_Y)

# Extended twisted Edwards coordinates (X:Y:Z:T), x=X/Z, y=Y/Z, T=XY/Z.
# Complete addition does no inversion in the loop; one inversion at the end.
# This is ~50x faster than the affine formulas, which needed two pow(..., P-2)
# per point add and made `zc verify` take ~131 ms/entry.
_ED_ID = (0, 1, 1, 0)


def _ed_to_ext(P):
    x, y = P
    return (x, y, 1, x * y % _P)


def _ed_from_ext(P):
    X, Y, Z, _T = P
    zinv = pow(Z, _P - 2, _P)
    return (X * zinv % _P, Y * zinv % _P)


def _ed_ext_add(P, Q):
    X1, Y1, Z1, T1 = P
    X2, Y2, Z2, T2 = Q
    A = ((Y1 - X1) * (Y2 - X2)) % _P
    B = ((Y1 + X1) * (Y2 + X2)) % _P
    C = (T1 * _D2 * T2) % _P
    D = (Z1 * 2 * Z2) % _P
    E = (B - A) % _P
    F = (D - C) % _P
    G = (D + C) % _P
    H = (B + A) % _P
    return (E * F % _P, G * H % _P, F * G % _P, E * H % _P)


def _ed_ext_mul(P, e):
    R = _ED_ID
    while e:
        if e & 1:
            R = _ed_ext_add(R, P)
        P = _ed_ext_add(P, P)
        e >>= 1
    return R


def _ed_ext_eq(P, Q):
    X1, Y1, Z1, _T1 = P
    X2, Y2, Z2, _T2 = Q
    return (X1 * Z2 - X2 * Z1) % _P == 0 and (Y1 * Z2 - Y2 * Z1) % _P == 0


_B_EXT = _ed_to_ext(_B)


def _ed_is_small_order(P):
    """True when the point has order dividing 8 (identity or a small-order torsion point).

    Ed25519 verification must refuse small-order public keys and R values: with A or R
    of small order, [S]B = R + [k]A can hold for crafted signatures (e.g. A=R=identity,
    S=0 verifies every message).  Three doublings are enough to test order | 8.
    """
    return _ed_ext_eq(_ed_ext_mul(P, 8), _ED_ID)


def _ed_add(P, Q):
    return _ed_from_ext(_ed_ext_add(_ed_to_ext(P), _ed_to_ext(Q)))


def _ed_mul(P, e):
    return _ed_from_ext(_ed_ext_mul(_ed_to_ext(P), e))


def _ed_encode(P):
    x, y = P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _ed_decode(b):
    if len(b) != 32:
        return None
    v = int.from_bytes(b, "little")
    y = v & ((1 << 255) - 1)
    sign = v >> 255
    if y >= _P:
        return None
    x = _ed_xrecover(y)
    if x == 0 and sign:
        return None          # non-canonical encoding of x = 0
    if x & 1 != sign:
        x = _P - x
    if x >= _P:
        return None
    if (-x * x + y * y - 1 - _D * x * x * y * y) % _P != 0:
        return None
    return x, y


def ed_public(seed):
    h = hashlib.sha512(seed).digest()
    a = bytearray(h[:32])
    a[0] &= 248
    a[31] &= 127
    a[31] |= 64
    return _ed_encode(_ed_from_ext(_ed_ext_mul(_B_EXT, int.from_bytes(a, "little"))))


def ed_sign(seed, msg):
    if len(seed) != 32:
        raise ValueError("ed25519 seed must be 32 bytes")
    h = hashlib.sha512(seed).digest()
    a = bytearray(h[:32])
    a[0] &= 248
    a[31] &= 127
    a[31] |= 64
    A = _ed_encode(_ed_from_ext(_ed_ext_mul(_B_EXT, int.from_bytes(a, "little"))))
    r = int.from_bytes(hashlib.sha512(bytes(h[32:]) + msg).digest(), "little") % _L
    R = _ed_encode(_ed_from_ext(_ed_ext_mul(_B_EXT, r)))
    k = int.from_bytes(hashlib.sha512(R + A + msg).digest(), "little") % _L
    S = (r + k * int.from_bytes(a, "little")) % _L
    return R + S.to_bytes(32, "little")


def _decoded_pub_ext(pub, cache=None):
    """Extended-coordinate public-key point, or None when the key does not
    decode or is small-order.  With a per-pass ``cache`` dict the decode and
    small-order verdict for a given key are computed once and reused for
    every entry that key signed; the verdict itself is unchanged."""
    key = bytes(pub) if isinstance(pub, (bytes, bytearray)) else None
    if cache is not None and key is not None and key in cache:
        return cache[key]
    A = _ed_decode(pub)
    ext = None
    if A is not None:
        ext = _ed_to_ext(A)
        if _ed_is_small_order(ext):
            ext = None
    if cache is not None and key is not None:
        cache[key] = ext
    return ext


def ed_verify(pub, msg, sig, _pub_cache=None):
    try:
        if len(pub) != 32 or len(sig) != 64:
            return False
        A = _decoded_pub_ext(pub, _pub_cache)
        R = _ed_decode(sig[:32])
        if A is None or R is None:
            return False
        if _ed_is_small_order(_ed_to_ext(R)):
            return False
        S = int.from_bytes(sig[32:], "little")
        if S >= _L:
            return False
        k = int.from_bytes(hashlib.sha512(sig[:32] + pub + msg).digest(), "little") % _L
        left = _ed_ext_mul(_B_EXT, S)
        right = _ed_ext_add(_ed_to_ext(R), _ed_ext_mul(A, k))
        return _ed_ext_eq(left, right)
    except Exception:
        return False


def canonical(entry):
    """Canonical bytes that are signed: JSON of the entry without 'sig', sorted keys,
    no whitespace, UTF-8, non-ASCII kept.  The 'key' field is part of the entry and so
    is covered by the signature too."""
    return json.dumps({k: v for k, v in entry.items() if k != "sig"},
                      ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8", "surrogatepass")


def _clean_text(field, value, allow_empty=False):
    """One line, <=400 chars, no secret-looking content. Returns '' when allowed to be empty."""
    text = " ".join(str(value or "").split())
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in text):
        raise Usage(f"{field} contains an invalid Unicode surrogate — refused", 2)
    if not text:
        if allow_empty:
            return ""
        raise Usage(f"{field} must not be empty", 2)
    if len(text) > MAX_TEXT:
        raise Usage(f"{field} is longer than {MAX_TEXT} chars", 2)
    if SECRET_RE.search(text):
        raise Usage(f"{field} looks like a secret (password/key/card) — refused", 2)
    return text


def _now():
    return datetime.now(timezone.utc)


def _iso(dt):
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(ts):
    if not isinstance(ts, str):
        return None
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        try:
            return datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            return None


def default_dir():
    return os.environ.get("ZC_DIR") or os.path.expanduser("~/zenith-coord")


def _path(d, name):
    return os.path.join(d, name)


def _state_error(path, why):
    return Usage(f"refused: {os.path.basename(str(path))} {why}; "
                 "fix or remove the corrupt state file", 2)


def _open_state(path, flags, mode=0o600):
    """Open a state file refusing planted links and non-regular files.

    O_NOFOLLOW keeps a symlink planted in the coordination directory from
    redirecting reads/appends/locks outside it; O_NONBLOCK plus the
    regular-file check keeps a FIFO/device from hanging the caller.
    """
    try:
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, mode)
    except FileNotFoundError:
        raise
    except OSError as e:
        raise _state_error(path, f"cannot be opened safely ({type(e).__name__})") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise _state_error(path, "is not a regular file")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _read_state_bytes(path, cap):
    """Bounded bytes of a state file, or None when it does not exist."""
    try:
        fd = _open_state(path, os.O_RDONLY)
    except FileNotFoundError:
        return None
    try:
        if os.fstat(fd).st_size > cap:
            raise _state_error(path, f"exceeds the {cap}-byte state limit")
        chunks, total = [], 0
        while True:
            chunk = os.read(fd, min(1024 * 1024, cap + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > cap:
                raise _state_error(path, f"exceeds the {cap}-byte state limit")
        return b"".join(chunks)
    except OSError as e:
        raise _state_error(path, f"cannot be read ({type(e).__name__})") from None
    finally:
        os.close(fd)


def _strict_loads(raw, path):
    """JSON object with no duplicate keys and no NaN/Infinity constants.

    Duplicate keys are last-wins in plain json.loads, which would let a
    second "keys"/"holder"/"bot" silently replace the first; deep nesting
    raises RecursionError, which must fail closed, not crash the caller.
    """
    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate key {key!r}")
            obj[key] = value
        return obj

    def no_constants(name):
        raise ValueError(f"non-finite constant {name}")

    try:
        data = json.loads(raw, object_pairs_hook=no_duplicates,
                          parse_constant=no_constants)
    except (ValueError, RecursionError) as e:
        raise _state_error(path, f"is not valid strict JSON ({type(e).__name__})") from None
    if not isinstance(data, dict):
        raise _state_error(path, "is not a JSON object")
    return data


@contextmanager
def _lock(d, exclusive=True, create=True):
    if create:
        os.makedirs(d, exist_ok=True)
    fd = _open_state(_path(d, ".claims.lock"),
                     os.O_CREAT | os.O_RDWR | os.O_APPEND)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _read_json(path, default):
    """Strict state object; only a missing file yields ``default``.

    A corrupt board/active file must never read as fresh/empty: board.json
    carries the registered signing keys, so resetting it would make
    unsigned entries acceptable again, and resetting active.json would
    hand the token to a second holder.
    """
    raw = _read_state_bytes(path, MAX_STATE_BYTES)
    if raw is None:
        return default
    return _strict_loads(raw, path)


def _write_json(path, obj):
    """Replace a JSON state file atomically at 0600 (zc also runs standalone)."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = -1
            json.dump(obj, f, ensure_ascii=True, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_jsonl(path):
    """Every ledger entry, strict; only a missing file yields ``[]``.

    Skipping a corrupt line would hide that entry from verify and from the
    claim guard, so any bad line fails the whole read closed.
    """
    raw = _read_state_bytes(path, MAX_JSONL_BYTES)
    if raw is None:
        return []
    out = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if len(line) > MAX_JSONL_LINE_BYTES:
            raise _state_error(path, "has a line over the "
                               f"{MAX_JSONL_LINE_BYTES}-byte entry limit")
        out.append(_strict_loads(line, path))
    return out


def _append_jsonl(path, obj):
    fd = _open_state(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=True, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _board(d):
    """Registered-key board; missing is fresh, corrupt fails closed."""
    path = _path(d, "board.json")
    b = _read_json(path, None)
    if b is None:
        return {"schema": 1, "bots": {}}
    schema = b.get("schema", 1)  # pre-schema boards are still schema 1
    if isinstance(schema, bool) or schema != 1 \
            or not isinstance(b.get("bots"), dict) \
            or not all(isinstance(e, dict) for e in b["bots"].values()) \
            or ("keys" in b and not isinstance(b["keys"], dict)):
        raise _state_error(path, "does not match the board schema")
    return b


def _touch(board, bot, now):
    e = board["bots"].setdefault(bot, {"doing": None, "since": None, "next": None,
                                       "last_seen": None})
    e["last_seen"] = _iso(now)


def _bot_from(value=None):
    b = (value or os.environ.get("ZC_BOT") or os.environ.get("ZC_WHO") or "").strip().lower()
    if not b:
        raise Usage("set ZC_BOT=<atlas|sentinel|bigz> or pass --bot", 2)
    if b not in BOTS:
        raise Usage(f"unknown bot {b!r}; expected one of {', '.join(BOTS)}", 2)
    return b


# ---------------------------------------------------------------- keys and signatures

KEY_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,40}$")
SIG_RE = re.compile(r"^[A-Za-z0-9+/=_-]{40,120}$")


def default_key_dir():
    return os.environ.get("ZC_KEY_DIR") or os.path.expanduser("~/.config/zc/keys")


def _priv_path(bot):
    return os.path.join(default_key_dir(), bot + ".ed25519")


def _fingerprint(pub):
    return hashlib.sha256(pub).hexdigest()[:16]


def _ensure_private_key_dir(directory):
    """Create/tighten the private-key directory to 0700, failing closed.

    A pre-existing loose directory is tightened (``makedirs(mode=0o700)``
    alone leaves it 0755); a symlinked, non-directory or wrong-owner path is
    refused before any key material is written through it.  The check and
    the chmod go through an ``O_NOFOLLOW`` directory fd so neither follows a
    planted link.
    """
    try:
        os.makedirs(directory, mode=0o700, exist_ok=True)
        fd = os.open(directory,
                     os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        raise Usage(f"refused: private key directory {directory} is not a "
                    "private directory", 12)
    try:
        info = os.fstat(fd)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
            raise Usage(f"refused: private key directory {directory} is not a "
                        "private directory", 12)
        os.fchmod(fd, 0o700)
    finally:
        os.close(fd)


def _load_private(bot):
    """Load the bot's seed, or None if absent/unusable/unsafe.

    Fail closed like SSH: a symlinked, hardlinked, non-regular, wrong-owner
    or group/world-accessible key file is refused rather than silently used
    for signing.  ``O_NONBLOCK`` keeps a planted FIFO from hanging the load;
    the read is bounded (a seed is 64 hex chars).
    """
    try:
        fd = os.open(_priv_path(bot),
                     os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.geteuid() or info.st_mode & 0o077):
            return None
        chunks, total = [], 0
        while total <= 4096:
            chunk = os.read(fd, 4097 - total)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > 4096:
            return None
        seed = bytes.fromhex(b"".join(chunks).decode("ascii").strip())
        return seed if len(seed) == 32 else None
    except (OSError, ValueError):
        return None
    finally:
        os.close(fd)


def _atomic_write_key_file(path, data, mode):
    """Replace ``path`` with ``data`` via an unpredictable temp file.

    ``mkstemp`` creates the temp ``O_CREAT|O_EXCL`` at 0600, so a planted
    symlink/hardlink/loose file at a guessable temp name is never followed,
    truncated or chmodded, and the seed is never world-readable waiting for
    a post-write chmod.  ``fchmod`` to the final mode happens before any
    bytes are written.
    """
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", dir=directory)
    try:
        os.fchmod(fd, mode)
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("short write on key file")
            view = view[written:]
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp, path)
        tmp = None
    finally:
        if fd >= 0:
            os.close(fd)
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    try:  # make the rename itself durable where the platform allows it
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def _write_private_path(path, seed):
    _ensure_private_key_dir(os.path.dirname(path) or ".")
    _atomic_write_key_file(path, (seed.hex() + "\n").encode("ascii"), 0o600)


def _keys_dir(d):
    return os.path.join(d, "keys")


def _write_pub(path, pub):
    # Public keys stay 0644 so the other bots can read them, but the write
    # still goes through mkstemp: a planted symlink at a predictable temp
    # name must not turn keygen/register/rotate into an arbitrary-file
    # truncation.
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    _atomic_write_key_file(path, base64.b64encode(pub) + b"\n", 0o644)


def _read_pub_file(path):
    try:
        with open(path, "r", encoding="ascii") as f:
            raw = f.read().strip()
        pub = base64.b64decode(raw, validate=True)
        return pub if len(pub) == 32 else None
    except (OSError, ValueError):
        return None


def _decode_pub_arg(arg):
    if arg is None:
        text = sys.stdin.read().strip()
    elif os.path.isfile(os.path.expanduser(arg)):
        with open(os.path.expanduser(arg), "r", encoding="ascii") as f:
            text = f.read().strip()
    else:
        text = arg.strip()
    if len(text) == 64 and re.fullmatch(r"[0-9a-fA-F]{64}", text):
        return bytes.fromhex(text)
    try:
        pub = base64.b64decode(text, validate=True)
    except ValueError:
        raise Usage("public key must be 32 bytes as base64 or hex", 2)
    if len(pub) != 32:
        raise Usage("public key must be 32 bytes as base64 or hex", 2)
    return pub


def _pub_b64(pub):
    return base64.b64encode(pub).decode("ascii")


def _decode_board_pub(text):
    if not isinstance(text, str):
        return None
    try:
        pub = base64.b64decode(text, validate=True)
    except Exception:
        return None
    return pub if len(pub) == 32 else None


def _valid_pub(pub):
    """A usable Ed25519 public key: valid curve point, not small-order."""
    if not isinstance(pub, (bytes, bytearray)) or len(pub) != 32:
        return False
    P = _ed_decode(bytes(pub))
    if P is None:
        return False
    return not _ed_is_small_order(_ed_to_ext(P))


def _board_key_entry(d, bot, board=None):
    keys = (_board(d) if board is None else board).get("keys")
    if not isinstance(keys, dict):
        return {}
    entry = keys.get(bot)
    return entry if isinstance(entry, dict) else {}


def _fingerprint_matches_file(d, bot, fp):
    """Legacy boards recorded only the fingerprint; accept a public-key file only when
    its hash equals that board-recorded fingerprint (never trust a bare file)."""
    for name in (bot + ".pub", f"{bot}.{fp}.pub"):
        candidate = _read_pub_file(os.path.join(_keys_dir(d), name))
        if candidate and _fingerprint(candidate) == fp:
            return candidate
    return None


def _current_pub(d, bot, board=None):
    entry = _board_key_entry(d, bot, board)
    fp = entry.get("fingerprint")
    if not isinstance(fp, str):
        return None
    pub = _decode_board_pub(entry.get("pub"))
    if pub is None or _fingerprint(pub) != fp:
        pub = _fingerprint_matches_file(d, bot, fp)
    return (fp, pub) if pub else None


def _retired_fps(d, bot, board=None):
    out = set()
    for r in _board_key_entry(d, bot, board).get("retired") or []:
        fp = r.get("fingerprint") if isinstance(r, dict) else r
        if isinstance(fp, str):
            out.add(fp)
    return out


def _registered_keys(d, bot, board=None):
    """All board-registered public keys for bot (current + retired), fp -> bytes.

    Trust is anchored in board.json (fingerprint + recorded key, or a legacy file whose
    hash matches the board fingerprint), never in an arbitrary keys/<bot>*.pub file.
    ``board`` is an optional snapshot from one ``_board(d)`` read, so a verify
    pass over many entries reads board.json once instead of per entry.
    """
    out = {}
    cur = _current_pub(d, bot, board)
    if cur:
        out[cur[0]] = cur[1]
    for r in _board_key_entry(d, bot, board).get("retired") or []:
        if isinstance(r, dict):
            fp = r.get("fingerprint")
            pub = _decode_board_pub(r.get("pub"))
        else:
            fp, pub = r, None
        if not isinstance(fp, str):
            continue
        if pub is None or _fingerprint(pub) != fp:
            pub = _fingerprint_matches_file(d, bot, fp)
        if pub:
            out[fp] = pub
    return out


def _key_registered_other_bot(d, bot, fp):
    for other in BOTS:
        if other == bot:
            continue
        if fp == _board_key_entry(d, other).get("fingerprint"):
            return True
        if fp in _retired_fps(d, other):
            return True
    return False


def _registration_message(bot, fp, challenge=None):
    msg = f"zc-register-key:{bot}:{fp}"
    return f"{msg}:{challenge}" if challenge else msg


def _rotation_message(bot, old_fp, new_fp):
    return f"zc-rotate-key:{bot}:{old_fp}:{new_fp}"


def _decode_sig_arg(sig):
    if not isinstance(sig, str):
        raise Usage("--sig must be a base64 Ed25519 signature", 2)
    try:
        raw = base64.b64decode(sig, validate=True)
    except Exception:
        raise Usage("malformed --sig (want base64 Ed25519 signature)", 2)
    if len(raw) != 64:
        raise Usage("malformed --sig (want 64 bytes)", 2)
    return raw


def _seal(d, entry, bot, key_id=None, sig=None, require_signed=True):
    """Add key+sig to an entry.

    Explicit --key-id/--sig are verified against the bot's current registered key
    before being stored (invalid or retired -> refused rc 12).  Otherwise, when this
    machine holds bot's matching current private key, sign automatically.  A local
    private key that does not match the current key is refused.  Unsigned writes are
    accepted only while the bot has no registered key (bootstrap grace period); for a
    registered bot a write without a valid signature is refused rc 12.  Internal
    secondary lines may pass require_signed=False.
    """
    out = dict(entry)
    if key_id is not None or sig is not None:
        if not key_id or not sig:
            raise Usage("--key-id and --sig must be given together", 2)
        if not KEY_ID_RE.match(str(key_id)) or not SIG_RE.match(str(sig)):
            raise Usage("malformed --key-id or --sig", 2)
        out["key"] = str(key_id)
        out["sig"] = str(sig)
        state = _verify_entry(d, out, allow_retired=False)
        if state != "signed-ok":
            raise Usage(f"refused: explicit signature is not valid for {bot}'s current "
                        f"registered key ({state})", 12)
        return out
    seed = _load_private(bot)
    cur = _current_pub(d, bot)
    if seed is not None:
        fp = _fingerprint(ed_public(seed))
        if cur and cur[0] == fp:
            out["key"] = fp
            out["sig"] = _pub_b64(ed_sign(seed, canonical(out)))
            return out
        if cur and cur[0] != fp:
            if require_signed:
                raise Usage(f"refused: local private key for {bot} does not match its "
                            "current registered key", 12)
            return out
        if cur is None:
            return out
    if cur is not None and require_signed:
        raise Usage(f"refused: {bot} has a registered key; pass a valid --key-id/--sig "
                    "or use zc sign + zc append-signed", 12)
    return out


def _as_ts(value):
    if value is None:
        return _now()
    t = _parse(value)
    if t is None:
        raise Usage("bad --ts (want YYYY-MM-DDTHH:MM:SSZ)", 2)
    return t


def _verify_entry(d, entry, allow_retired=True, _cache=None):
    """'signed-ok' | 'unsigned' | 'BAD-SIG' for one ledger entry.

    With allow_retired=False (new writes) a signature by a rotated-out key is reported
    as 'RETIRED-KEY' and refused; history verification keeps allow_retired=True.

    ``_cache`` is an optional per-verify-pass dict shared across entries: it
    holds one board.json snapshot, each bot's registered keys and retired
    fingerprints, and each public key's decoded point/small-order verdict, so
    a pass reads the board once and decodes each key once however many
    entries it signed.  A single snapshot per pass is also more consistent
    than re-reading the board mid-pass.  Verdicts are identical with and
    without the cache; it is never kept across passes, so a rotated or
    newly registered key is seen by the next pass.
    """
    if not isinstance(entry, dict):
        return "BAD-SIG"
    if not entry.get("sig"):
        return "unsigned"
    bot = entry.get("bot") or entry.get("holder")
    key_id, sig = entry.get("key"), entry.get("sig")
    if bot not in BOTS or not isinstance(key_id, str) or not isinstance(sig, str):
        return "BAD-SIG"
    cache = {} if _cache is None else _cache
    if "board" not in cache:
        cache["board"] = _board(d)
        cache["registered"] = {}
        cache["retired"] = {}
        cache["pub_points"] = {}
    if bot not in cache["registered"]:
        cache["registered"][bot] = _registered_keys(d, bot, cache["board"])
        cache["retired"][bot] = _retired_fps(d, bot, cache["board"])
    pub = cache["registered"][bot].get(key_id)
    if pub is None:
        return "BAD-SIG"
    if not allow_retired and key_id in cache["retired"][bot]:
        return "RETIRED-KEY"
    try:
        raw = base64.b64decode(sig, validate=True)
    except Exception:
        return "BAD-SIG"
    try:
        msg = canonical(entry)
    except Exception:
        return "BAD-SIG"
    return "signed-ok" if ed_verify(pub, msg, raw, cache["pub_points"]) else "BAD-SIG"


def _ledger_entries(d):
    """Every verifiable entry: (label, entry).  Tool audit lines (kind=verify) are skipped."""
    items = []
    for name in ("claims.jsonl", "timeline.jsonl", "reviews.jsonl"):
        for i, e in enumerate(_read_jsonl(_path(d, name)), 1):
            if isinstance(e, dict) and e.get("kind") == "verify":
                continue
            items.append((f"{name}:{i}", e))
    act = _read_json(_path(d, "active.json"), None)
    if isinstance(act, dict) and act:
        items.append(("active.json", act))
    return items


def _verify_counts(d):
    # Read the board once up front (and reuse it as the verify snapshot):
    # a corrupt registered-key board fails verify even if the ledger is
    # empty and no entry would otherwise trigger a board read.
    cache = {"board": _board(d), "registered": {}, "retired": {},
             "pub_points": {}}
    results = [(label, _verify_entry(d, e, _cache=cache))
               for label, e in _ledger_entries(d)]
    counts = {"signed-ok": 0, "unsigned": 0, "BAD-SIG": 0}
    for _, state in results:
        counts[state] += 1
    return results, counts


def _flag_verify(d, results, counts):
    """Append one timeline audit line when the set of unsigned/BAD-SIG entries changes.

    The digest check and append both happen under the directory lock so concurrent
    verifies cannot both pass the check and duplicate the audit line.
    """
    flagged = [f"{label}={state}" for label, state in results if state != "signed-ok"]
    if not flagged:
        return
    digest = hashlib.sha256("\n".join(flagged).encode("utf-8")).hexdigest()[:16]
    state_path = _path(d, ".verify-state.json")
    bad = [label for label, state in results if state == "BAD-SIG"]
    text = (f"ledger verify: {counts['signed-ok']} signed-ok, {counts['unsigned']} unsigned, "
            f"{counts['BAD-SIG']} BAD-SIG" + (f"; first BAD-SIG {bad[0]}" if bad else ""))
    with _lock(d):
        if (_read_json(state_path, {}) or {}).get("digest") == digest:
            return
        # Tool-authored line: not signed by any bot, so leave it unsigned rather than
        # attributing it to the bot that happens to hold a signing key on this machine.
        entry = {"ts": _iso(_now()), "bot": "zc-verify", "kind": "verify",
                 "text": text[:MAX_TEXT]}
        _append_jsonl(_path(d, "timeline.jsonl"), entry)
        _write_json(state_path, {"digest": digest, "at": _iso(_now())})


def cmd_keygen(d, bot_arg=None):
    bot = _bot_from(bot_arg)
    keydir = default_key_dir()
    _ensure_private_key_dir(keydir)
    with _lock(d):
        if os.path.exists(_priv_path(bot)):
            raise Usage(f"private key already exists for {bot}; use rotate-key", 2)
        if _current_pub(d, bot):
            raise Usage(f"a public key is already registered for {bot}; use rotate-key", 2)
        seed = os.urandom(32)
        pub = ed_public(seed)
        fp = _fingerprint(pub)
        _write_private_path(_priv_path(bot), seed)
        _write_pub(os.path.join(_keys_dir(d), bot + ".pub"), pub)
        board = _board(d)
        board.setdefault("keys", {})[bot] = {
            "fingerprint": fp, "pub": _pub_b64(pub), "since": _iso(_now()), "retired": []}
        _write_json(_path(d, "board.json"), board)
    print(f"keygen: {bot} {fp}")
    return 0


def cmd_register_key(d, bot_arg=None, pub_arg=None, sig=None, challenge=None):
    bot = _bot_from(bot_arg)
    pub = _decode_pub_arg(pub_arg)
    if not _valid_pub(pub):
        raise Usage("public key is not a valid Ed25519 point (or is small-order)", 2)
    fp = _fingerprint(pub)
    if not sig:
        raise Usage("register-key requires proof of possession: --sig <base64 signature by "
                    "the new key over '" + _registration_message(bot, fp, challenge) + "'>", 2)
    raw_sig = _decode_sig_arg(sig)
    msg = _registration_message(bot, fp, challenge).encode("utf-8")
    if not ed_verify(pub, msg, raw_sig):
        raise Usage("refused: proof-of-possession signature does not verify for the new key",
                    12)
    now = _now()
    with _lock(d):
        cur = _current_pub(d, bot)
        if cur and cur[0] != fp:
            raise Usage(f"a different key is already registered for {bot}; use rotate-key", 2)
        if fp in _retired_fps(d, bot):
            raise Usage(f"refused: key {fp} is retired for {bot}", 12)
        if _key_registered_other_bot(d, bot, fp):
            raise Usage(f"refused: key {fp} is already registered to another bot", 12)
        _write_pub(os.path.join(_keys_dir(d), bot + ".pub"), pub)
        board = _board(d)
        ks = board.setdefault("keys", {})
        entry = ks.get(bot) if isinstance(ks.get(bot), dict) else {}
        entry.update({
            "fingerprint": fp,
            "pub": _pub_b64(pub),
            "since": entry.get("since") or _iso(now),
            "retired": entry.get("retired", []),
            "registration": {"challenge": challenge or "", "sig": sig, "at": _iso(now)},
        })
        ks[bot] = entry
        _write_json(_path(d, "board.json"), board)
    print(f"registered {bot} {fp}")
    return 0


def cmd_rotate_key(d, bot_arg=None, new_pub_arg=None, sig=None):
    bot = _bot_from(bot_arg)
    now = _now()
    with _lock(d):
        cur = _current_pub(d, bot)
        if not cur:
            raise Usage(f"no current key for {bot}; use keygen", 2)
        old_fp, old_pub = cur
        seed = new_seed = None
        if new_pub_arg is not None:
            pub = _decode_pub_arg(new_pub_arg)
            if not _valid_pub(pub):
                raise Usage("new public key is not a valid Ed25519 point (or is small-order)",
                            2)
            fp = _fingerprint(pub)
            if fp == old_fp:
                raise Usage("new key equals the current key", 2)
            if not sig:
                raise Usage("rotate-key requires --sig by the current key over '" +
                            _rotation_message(bot, old_fp, fp) + "'", 2)
            raw_sig = _decode_sig_arg(sig)
            if not ed_verify(old_pub, _rotation_message(bot, old_fp, fp).encode("utf-8"),
                             raw_sig):
                raise Usage("refused: rotation signature by the current key does not verify",
                            12)
        else:
            seed = _load_private(bot)
            if seed is None:
                raise Usage(f"refused: no current private key for {bot} to sign the rotation "
                            "(or pass --new-pub and --sig)", 12)
            if ed_public(seed) != old_pub:
                raise Usage(f"refused: local private key for {bot} does not match the current "
                            "registered key", 12)
            new_seed = os.urandom(32)
            pub = ed_public(new_seed)
            fp = _fingerprint(pub)
            if fp == old_fp:
                raise Usage("refused: generated key equals the current key", 12)
            sig = _pub_b64(ed_sign(seed, _rotation_message(bot, old_fp, fp).encode("utf-8")))
        if fp in _retired_fps(d, bot):
            raise Usage(f"refused: key {fp} is retired for {bot}", 12)
        if _key_registered_other_bot(d, bot, fp):
            raise Usage(f"refused: key {fp} is already registered to another bot", 12)
        old_priv = _priv_path(bot)
        _ensure_private_key_dir(default_key_dir())
        if os.path.lexists(old_priv):
            info = os.lstat(old_priv)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise Usage(f"refused: private key path for {bot} is not a "
                            "regular file; not retiring it", 12)
            retired_key = os.path.join(default_key_dir(), f"{bot}.{old_fp}.ed25519")
            os.replace(old_priv, retired_key)
            os.chmod(retired_key, 0o600)
        if new_seed is not None:
            _write_private_path(old_priv, new_seed)
        _write_pub(os.path.join(_keys_dir(d), f"{bot}.{old_fp}.pub"), old_pub)
        _write_pub(os.path.join(_keys_dir(d), bot + ".pub"), pub)
        board = _board(d)
        ks = board.setdefault("keys", {})
        entry = ks.get(bot) if isinstance(ks.get(bot), dict) else {}
        retired = list(entry.get("retired") or [])
        retired.append({"fingerprint": old_fp, "pub": _pub_b64(old_pub), "at": _iso(now)})
        ks[bot] = {
            "fingerprint": fp, "pub": _pub_b64(pub), "since": _iso(now),
            "retired": retired,
            "rotation": {"old_fingerprint": old_fp, "new_fingerprint": fp,
                         "sig": sig, "at": _iso(now)},
        }
        _write_json(_path(d, "board.json"), board)
        # Signed by the key that authorised the rotation (now retired); verifies as
        # signed-ok for history.  On the --new-pub path the old private key may not be
        # present, so the audit line stays unsigned.
        ev = {"ts": _iso(now), "bot": bot, "kind": "event",
              "text": f"key rotated for {bot}: {old_fp} -> {fp}"}
        if seed is not None:
            ev["key"] = old_fp
            ev["sig"] = _pub_b64(ed_sign(seed, canonical(ev)))
        _append_jsonl(_path(d, "timeline.jsonl"), ev)
    print(f"rotated {bot}: {old_fp} -> {fp}")
    return 0


def cmd_sign(d, rest, bot_arg=None):
    """Print a signed entry for a write command without touching the ledger.

    Runs on the bot's own machine (where its private key is).  The printed JSON line is
    fed to `zc append-signed`.  Guard/token rules are enforced when appending.
    """
    sp = _build_parser().parse_args(list(rest))
    if sp.cmd in (None, "sign", "append-signed", "verify", "keygen", "register-key",
                  "rotate-key", "brief", "guard", "token-check", "status"):
        raise Usage("sign supports claim, done, release, event, handoff, review, active", 2)
    bot = _bot_from(sp.bot or bot_arg)
    now = _as_ts(getattr(sp, "ts", None))
    ts = _iso(now)
    if sp.cmd in ("claim", "done", "release"):
        if getattr(sp, "force", False):
            raise Usage("claim --force cannot be pre-signed; the server rewrites its note", 2)
        note = _clean_text("note", " ".join(sp.note), allow_empty=True)
        status = {"claim": "claimed", "done": "done", "release": "released"}[sp.cmd]
        entry = {"ts": ts, "bot": bot, "item": sp.item, "status": status, "note": note}
    elif sp.cmd == "event":
        entry = {"ts": ts, "bot": bot, "kind": "event",
                 "text": _clean_text("event", " ".join(sp.text))}
    elif sp.cmd == "handoff":
        entry = {"ts": ts, "bot": bot, "kind": "handoff",
                 "text": _clean_handoff(" ".join(sp.text))}
    elif sp.cmd == "review":
        entry = {"ts": ts, "bot": bot, "date": ts[:10],
                 "did": _clean_text("did", sp.did),
                 "failed": _clean_text("failed", sp.failed),
                 "improvement": _clean_text("improvement", sp.improvement)}
    else:  # active
        since = sp.since if getattr(sp, "since", None) else ts
        if _parse(since) is None:
            raise Usage("bad --since (want YYYY-MM-DDTHH:MM:SSZ)", 2)
        if sp.bot and sp.bot != bot:
            raise Usage("active bot mismatch", 2)
        entry = {"holder": bot, "since": since,
                 "expires": _iso(now + timedelta(seconds=TOKEN_TTL_SECONDS)),
                 "channel": sp.channel or "shell"}
    seed = _load_private(bot)
    if seed is None:
        raise Usage(f"no private key for {bot} at {_priv_path(bot)}; run zc keygen {bot}", 2)
    fp = _fingerprint(ed_public(seed))
    cur = _current_pub(d, bot)
    if not cur or cur[0] != fp:
        raise Usage(f"private key for {bot} is not the current registered key "
                    "(retired or unregistered); rotate-key / register first", 2)
    entry["key"] = fp
    entry["sig"] = base64.b64encode(ed_sign(seed, canonical(entry))).decode("ascii")
    print(json.dumps(entry, sort_keys=True, ensure_ascii=False, separators=(",", ":")))
    return 0


def _clean_unchanged(fn, value):
    try:
        return fn(value) == value
    except Usage:
        return False


def _append_text_invariants_ok(kind, entry):
    """True when the write-path text checks accept the signed text byte-for-byte.

    append-signed must never rewrite a signed entry, so anything _clean_text /
    _clean_handoff would reject or normalise is refused instead.
    """
    if kind == "claims":
        return _clean_unchanged(lambda v: _clean_text("note", v, allow_empty=True),
                                entry.get("note"))
    if kind == "timeline":
        if entry.get("kind") == "handoff":
            return _clean_unchanged(_clean_handoff, entry.get("text"))
        return _clean_unchanged(lambda v: _clean_text("text", v), entry.get("text"))
    if kind == "reviews":
        return all(_clean_unchanged(lambda v, f=f: _clean_text(f, v), entry.get(f))
                   for f in ("did", "failed", "improvement"))
    return True


def cmd_append_signed(d, payload="", on_behalf=False, bot_arg=None):
    """Verify a signed entry from `zc sign` and append it under the lock.

    Unlike ordinary writes (where verification is advisory), this path requires a valid
    signature for a key registered to the entry's bot; anything else is refused rc 12
    and nothing is written.  Guard and token rules still apply (rc 10 / rc 11 / rc 3).
    """
    text = payload
    if text in ("", "-"):
        text = sys.stdin.read()
    try:
        entry = json.loads(text.strip())
    except ValueError:
        print("refused: not a JSON entry", file=sys.stderr)
        return 12
    if not isinstance(entry, dict):
        print("refused: entry must be a JSON object", file=sys.stderr)
        return 12
    bot = entry.get("bot") or entry.get("holder")
    if bot not in BOTS:
        print("refused: unknown bot", file=sys.stderr)
        return 12
    state = _verify_entry(d, entry, allow_retired=False)
    if state != "signed-ok":
        if state == "RETIRED-KEY":
            print(f"refused: key for {bot} is retired; re-sign with the current key "
                  "(appended nothing)", file=sys.stderr)
        else:
            print("refused: signature is not valid for a key registered to "
                  f"{bot} (appended nothing)", file=sys.stderr)
        return 12
    if bot_arg and _bot_from(bot_arg) != bot:
        print("refused: entry bot does not match --bot", file=sys.stderr)
        return 12
    if "item" in entry and entry.get("status") in ("claimed", "done", "released"):
        kind = "claims"
        need = {"ts", "bot", "item", "status", "note", "key", "sig"}
        if set(entry) != need or not isinstance(entry.get("note"), str):
            print("refused: malformed claim entry", file=sys.stderr)
            return 12
    elif entry.get("kind") in ("event", "handoff"):
        kind = "timeline"
        need = {"ts", "bot", "kind", "text", "key", "sig"}
        if set(entry) != need or not isinstance(entry.get("text"), str):
            print("refused: malformed timeline entry", file=sys.stderr)
            return 12
    elif "did" in entry:
        kind = "reviews"
        need = {"ts", "bot", "date", "did", "failed", "improvement", "key", "sig"}
        if set(entry) != need:
            print("refused: malformed review entry", file=sys.stderr)
            return 12
    elif "holder" in entry:
        kind = "active"
        need = {"holder", "since", "expires", "channel", "key", "sig"}
        if set(entry) != need:
            print("refused: malformed active entry", file=sys.stderr)
            return 12
    else:
        print("refused: unrecognised entry shape", file=sys.stderr)
        return 12
    if not _append_text_invariants_ok(kind, entry):
        print("refused: entry text fails write-path invariants (would be rejected or altered)",
              file=sys.stderr)
        return 12
    if kind == "active":
        now = _now()
    else:
        now = _parse(entry.get("ts"))
        if now is None:
            print("refused: missing or bad ts", file=sys.stderr)
            return 12
        if abs((now - _now()).total_seconds()) > 300:
            print("refused: entry ts is more than 5 min from the module clock", file=sys.stderr)
            return 12

    with _lock(d):
        if kind == "claims" and entry["status"] == "claimed":
            if on_behalf:
                holder, exp, live = _token_state(d, now)
                if live and holder != bot:
                    print(f"refused: token held by {holder} until {_iso(exp)}", file=sys.stderr)
                    return 11
            c, why = _guard_block(_read_jsonl(_path(d, "claims.jsonl")), entry["item"], bot, now)
            if c:
                print(f"refused: {entry['item']} is {why} ({c.get('bot')} {c.get('status')} at "
                      f"{c.get('ts')}): {str(c.get('note', ''))[:160]}", file=sys.stderr)
                return 10
        if kind == "active":
            act = _read_json(_path(d, "active.json"), {}) or {}
            holder = act.get("holder")
            exp = _parse(act.get("expires"))
            live = bool(holder in BOTS and exp and exp > now)
            if live and holder != bot:
                print(f"refused: token held by {holder} until {_iso(exp)}", file=sys.stderr)
                return 3
            e_since = _parse(entry.get("since"))
            e_exp = _parse(entry.get("expires"))
            if e_since is None or e_exp is None or not (e_since <= e_exp and e_exp > now
                    and e_exp <= now + timedelta(seconds=TOKEN_TTL_SECONDS + 120)):
                print("refused: active since/expires out of range", file=sys.stderr)
                return 12
            if holder == bot and live:
                if entry["since"] != act.get("since"):
                    print("refused: token renewal must keep the existing since; re-sign with "
                          f"--since {act.get('since')}", file=sys.stderr)
                    return 12
            elif abs((e_since - now).total_seconds()) > 300:
                print("refused: a new token's since must be within 5 min of now", file=sys.stderr)
                return 12
            _write_json(_path(d, "active.json"), entry)
            board = _board(d)
            _touch(board, bot, now)
            _write_json(_path(d, "board.json"), board)
            print(f"appended signed active {bot}")
            return 0
        if kind == "claims":
            _append_jsonl(_path(d, "claims.jsonl"), entry)
            msg = f"appended signed {entry['status']} {entry['item']}"
        elif kind == "timeline":
            _append_jsonl(_path(d, "timeline.jsonl"), entry)
            msg = f"appended signed {entry['kind']}"
        else:
            _append_jsonl(_path(d, "reviews.jsonl"), entry)
            msg = "appended signed review"
        board = _board(d)
        _touch(board, bot, now)
        _write_json(_path(d, "board.json"), board)
    print(msg)
    return 0


def cmd_verify(d, as_json=False, advisory=False):
    if os.path.isdir(d):
        results, counts = _verify_counts(d)
        try:
            _flag_verify(d, results, counts)
        except OSError:
            pass
    else:
        results, counts = [], {"signed-ok": 0, "unsigned": 0, "BAD-SIG": 0}
    if as_json:
        print(json.dumps({"counts": counts, "entries": [
            {"entry": label, "state": state} for label, state in results]}))
    else:
        for label, state in results:
            print(f"{label} {state}")
        print(f"summary: {counts['signed-ok']} signed-ok, {counts['unsigned']} unsigned, "
              f"{counts['BAD-SIG']} BAD-SIG")
    if advisory or not counts["BAD-SIG"]:
        return 0
    return 1


def cmd_verify_counts_line(d):
    if not os.path.isdir(d):
        return None
    _, counts = _verify_counts(d)
    line = (f"ledger: {counts['signed-ok']} signed-ok, {counts['unsigned']} unsigned, "
            f"{counts['BAD-SIG']} BAD-SIG")
    if counts["BAD-SIG"]:
        line += " | BAD-SIG FLAGGED"
    elif counts["unsigned"]:
        line += " | unsigned flagged"
    return line


class Usage(Exception):
    def __init__(self, message, code=2):
        self.code = code
        super().__init__(message)


def _trim_handoff(text):
    lines = [ln.strip() for ln in str(text).strip().splitlines() if ln.strip()]
    return "\n".join(lines[:5])


def _clean_handoff(text):
    lines = [ln for ln in str(text).strip().splitlines() if ln.strip()]
    if not lines:
        raise Usage("handoff note must not be empty", 2)
    return "\n".join(_clean_text("handoff", ln) for ln in lines[:5])


def _age(seconds):
    if seconds < 120:
        return f"{int(seconds)}s"
    if seconds < 7200:
        return f"{seconds / 60:.0f}m"
    if seconds < 2 * 86400:
        return f"{seconds / 3600:.1f}h"
    return f"{seconds / 86400:.1f}d"


def _hhmm(ts):
    dt = _parse(ts) if isinstance(ts, str) else ts
    return dt.strftime("%H:%M") if dt else "--:--"


def _safe_text(value):
    """Render any string safely for terminal output (lone surrogates -> U+FFFD)."""
    try:
        return str(value).encode("utf-8", "surrogatepass").decode("utf-8", "replace")
    except Exception:
        return ""


def _one_line(text, limit=110):
    return " / ".join(_safe_text(text).replace("\r", "").splitlines()).strip()[:limit]


# ---------------------------------------------------------------- commands

def cmd_active(d, bot, channel=None, handoff=None, ts=None, since=None,
               key_id=None, sig=None):
    now = _as_ts(ts)
    with _lock(d):
        act = _read_json(_path(d, "active.json"), {}) or {}
        holder = act.get("holder")
        exp = _parse(act.get("expires"))
        live = bool(holder in BOTS and exp and exp > now)
        if live and holder != bot:
            print(f"refused: token held by {holder} until {_iso(exp)}", file=sys.stderr)
            return 3
        prev = holder if holder in BOTS and holder != bot else None
        if prev:
            if handoff:
                _append_jsonl(_path(d, "timeline.jsonl"), _seal(d, {
                    "ts": _iso(now), "bot": prev, "kind": "handoff",
                    "text": _clean_handoff(handoff)}, prev, require_signed=False))
            _append_jsonl(_path(d, "timeline.jsonl"), _seal(d, {
                "ts": _iso(now), "bot": bot, "kind": "token",
                "text": f"token {prev} -> {bot}"}, bot, require_signed=False))
        elif handoff:
            _append_jsonl(_path(d, "timeline.jsonl"), _seal(d, {
                "ts": _iso(now), "bot": bot, "kind": "handoff",
                "text": _clean_handoff(handoff)}, bot, require_signed=False))
        since_val = act.get("since") if (holder == bot and act.get("since")) else _iso(now)
        if since is not None:
            if _parse(since) is None:
                raise Usage("bad --since (want YYYY-MM-DDTHH:MM:SSZ)", 2)
            since_val = since
        chan = channel or (act.get("channel") if holder == bot else None) or "shell"
        until = now + timedelta(seconds=TOKEN_TTL_SECONDS)
        entry = _seal(d, {"holder": bot, "since": since_val, "expires": _iso(until),
                          "channel": chan}, bot, key_id=key_id, sig=sig)
        _write_json(_path(d, "active.json"), entry)
        board = _board(d)
        _touch(board, bot, now)
        _write_json(_path(d, "board.json"), board)
    print(f"active: {bot} until {_iso(until)}")
    return 0


def cmd_claim(d, status, item, note, bot_arg=None, force=False, on_behalf=False,
              ts=None, key_id=None, sig=None):
    bot = _bot_from(bot_arg)
    now = _as_ts(ts)
    note = _clean_text("note", " ".join(note) if isinstance(note, (list, tuple)) else note,
                       allow_empty=True)
    if not item or any(ch.isspace() for ch in item):
        raise Usage("item must be one non-empty token (no spaces)", 2)
    with _lock(d):
        if status == "claimed":
            if on_behalf:
                holder, exp, live = _token_state(d, now)
                if live and holder != bot:
                    print(f"refused: token held by {holder} until {_iso(exp)}", file=sys.stderr)
                    return 11
            c, why = _guard_block(_read_jsonl(_path(d, "claims.jsonl")), item, bot, now)
            if c and not force:
                print(f"refused: {item} is {why} ({c.get('bot')} {c.get('status')} at "
                      f"{c.get('ts')}): {c.get('note', '')[:160]}", file=sys.stderr)
                return 10
            if c and force:
                note = _clean_text("note", f"takeover: {note}" if note else "takeover")
                _append_jsonl(_path(d, "timeline.jsonl"), _seal(d, {
                    "ts": _iso(now), "bot": bot, "kind": "takeover",
                    "text": f"takeover: {bot} claimed {item} over {c.get('bot')} "
                            f"{c.get('status')} — {note}"}, bot))
        entry = _seal(d, {"ts": _iso(now), "bot": bot, "item": item, "status": status,
                          "note": note}, bot, key_id=key_id, sig=sig)
        _append_jsonl(_path(d, "claims.jsonl"), entry)
        board = _board(d)
        _touch(board, bot, now)
        _write_json(_path(d, "board.json"), board)
    print(f"{status} {item}")
    return 0


def _optional_bot(value=None):
    raw = (value or os.environ.get("ZC_BOT") or os.environ.get("ZC_WHO") or "").strip().lower()
    return raw if raw in BOTS else None


def _token_state(d, now):
    act = _read_json(_path(d, "active.json"), {}) or {}
    holder = act.get("holder")
    exp = _parse(act.get("expires"))
    live = bool(holder in BOTS and exp and exp > now)
    return holder, exp, live


def cmd_token_check(d, bot_arg=None):
    """rc 0 when no live token or the caller holds it; rc 11 when another bot holds it."""
    bot = _optional_bot(bot_arg)
    holder, exp, live = _token_state(d, _now())
    if live and holder != bot:
        print(f"refused: token held by {holder} until {_iso(exp)}", file=sys.stderr)
        return 11
    print("ok: " + (f"token held by {holder} until {_iso(exp)}" if live else "no live token"))
    return 0


def _guard_block(claims, item, bot, now):
    """Any done in the 48h window blocks (sticky — a later release does not erase it); then the
    latest line per bot: a claimed by another bot (or any claimed when the caller has no
    identity) blocks; the caller's own live claim does not."""
    cutoff = now.timestamp() - CLAIM_WINDOW_SECONDS
    latest = {}
    for c in claims:
        if c.get("item") != item:
            continue
        t = _parse(c.get("ts"))
        if not t or t.timestamp() < cutoff:
            continue
        if c.get("status") == "done":
            return c, "done"
        latest[c.get("bot")] = c
    for c in latest.values():
        if c.get("status") == "claimed" and c.get("bot") != bot:
            return c, "claimed by another bot" if bot else "claimed"
    return None, ""


def cmd_guard(d, item, bot_arg=None, on_behalf=False):
    now = _now()
    if on_behalf:
        rc = cmd_token_check(d, bot_arg)
        if rc:
            return rc
    if os.path.isdir(d):
        with _lock(d, exclusive=False, create=False):
            claims = _read_jsonl(_path(d, "claims.jsonl"))
    else:
        claims = []
    c, why = _guard_block(claims, item, _optional_bot(bot_arg), now)
    if c:
        print(f"refused: {item} is {why} ({c.get('bot')} {c.get('status')} at {c.get('ts')}): "
              f"{c.get('note', '')[:160]}", file=sys.stderr)
        return 10
    print("ok")
    return 0


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def cmd_status(d, bot, doing, next_=None):
    if bot not in BOTS:
        raise Usage(f"unknown bot {bot!r}; expected one of {', '.join(BOTS)}", 2)
    now = _now()
    doing = _clean_text("doing", doing)
    if next_ is not None:
        next_ = _clean_text("next", next_)
    with _lock(d):
        board = _board(d)
        e = board["bots"].get(bot) or {}
        same = e.get("doing") == doing
        since = e.get("since") if (same and e.get("since")) else _iso(now)
        entry = {"doing": doing, "since": since,
                 "next": next_ if next_ is not None else e.get("next"),
                 "last_seen": _iso(now)}
        board["bots"][bot] = entry
        _write_json(_path(d, "board.json"), board)
    print(f"status: {bot} doing={doing!r}" + (f" next={entry['next']!r}" if entry["next"] else ""))
    ledger = cmd_verify_counts_line(d)
    if ledger:
        print(ledger)
    return 0


def cmd_event(d, text, bot_arg=None, ts=None, key_id=None, sig=None):
    bot = _bot_from(bot_arg)
    text = _clean_text("event", " ".join(text) if isinstance(text, (list, tuple)) else text)
    now = _as_ts(ts)
    with _lock(d):
        _append_jsonl(_path(d, "timeline.jsonl"), _seal(d, {
            "ts": _iso(now), "bot": bot, "kind": "event", "text": text},
            bot, key_id=key_id, sig=sig))
        board = _board(d)
        _touch(board, bot, now)
        _write_json(_path(d, "board.json"), board)
    print("event logged")
    return 0


def cmd_handoff(d, text, bot_arg=None, ts=None, key_id=None, sig=None):
    bot = _bot_from(bot_arg)
    note = _clean_handoff(" ".join(text) if isinstance(text, (list, tuple)) else text)
    now = _as_ts(ts)
    with _lock(d):
        _append_jsonl(_path(d, "timeline.jsonl"), _seal(d, {
            "ts": _iso(now), "bot": bot, "kind": "handoff", "text": note},
            bot, key_id=key_id, sig=sig))
        board = _board(d)
        _touch(board, bot, now)
        _write_json(_path(d, "board.json"), board)
    print("handoff noted")
    return 0


def cmd_review(d, did, failed, improvement, bot_arg=None, ts=None, key_id=None, sig=None):
    bot = _bot_from(bot_arg)
    did = _clean_text("did", did)
    failed = _clean_text("failed", failed)
    improvement = _clean_text("improvement", improvement)
    now = _as_ts(ts)
    with _lock(d):
        _append_jsonl(_path(d, "reviews.jsonl"), _seal(d, {
            "ts": _iso(now), "bot": bot, "date": now.strftime("%Y-%m-%d"),
            "did": did, "failed": failed, "improvement": improvement},
            bot, key_id=key_id, sig=sig))
        board = _board(d)
        _touch(board, bot, now)
        _write_json(_path(d, "board.json"), board)
    print("review logged")
    return 0


def _open_claims(claims, now):
    """Items whose most recent line in the last 48h is still 'claimed'."""
    cutoff = now.timestamp() - CLAIM_WINDOW_SECONDS
    latest = {}
    order = []
    for c in claims:
        t = _parse(c.get("ts"))
        if not t or t.timestamp() < cutoff:
            continue
        item = c.get("item")
        if item not in latest:
            order.append(item)
        latest[item] = c
    return [latest[i] for i in order if latest[i].get("status") == "claimed"]


def _compose_brief(d, now):
    act = _read_json(_path(d, "active.json"), {}) or {}
    holder = act.get("holder")
    exp = _parse(act.get("expires"))
    if holder in BOTS and exp and exp > now:
        mins = round((exp - now).total_seconds() / 60)
        token = f"token: {holder} exp {exp.strftime('%H:%M')}Z ({mins}m left)"
    elif holder in BOTS and exp:
        token = f"token: {holder} EXPIRED {exp.strftime('%H:%M')}Z"
    else:
        token = "token: none"
    board = _board(d)["bots"]
    claims = _read_jsonl(_path(d, "claims.jsonl"))
    timeline = _read_jsonl(_path(d, "timeline.jsonl"))
    today = now.strftime("%Y-%m-%d")

    stale = []
    board_lines = []
    for bot in BOTS:
        if bot not in board:
            continue
        e = board[bot] or {}
        seen = _parse(e.get("last_seen"))
        age = (now - seen).total_seconds() if seen else None
        is_stale = age is not None and age > STALE_AFTER_SECONDS
        if is_stale:
            stale.append(bot)
        board_lines.append(
            f"{bot} | doing: {str(e.get('doing') or '-')[:48]} | since {_hhmm(e.get('since'))} | "
            f"next: {str(e.get('next') or '-')[:30]} | seen "
            f"{_age(age) + ' ago' if age is not None else 'never'}"
            f"{' | STALE' if is_stale else ''}")
    lines = [f"Jarvis brief {today} {now.strftime('%H:%M')}Z | {token} | stale: "
             f"{', '.join(stale) or 'none'}"]
    lines += board_lines
    open_items = _open_claims(claims, now)
    if open_items:
        shown = ", ".join(f"{c['item']} ({c.get('bot')} {_hhmm(c.get('ts'))})"
                          for c in open_items[:4])
        more = f" +{len(open_items) - 4} more" if len(open_items) > 4 else ""
        lines.append(f"open claims: {shown}{more}")
    else:
        lines.append("open claims: none")
    ledger = cmd_verify_counts_line(d)
    if ledger:
        lines.append(ledger)
    # Last 10 events, but never more lines than the 15-line brief allows.
    events = timeline[-10:]
    room = max(0, 15 - len(lines))
    for ev in events[-room:] if room else []:
        kind = ev.get("kind", "event")
        tag = "" if kind == "event" else f"[{kind}] "
        lines.append(f"{_hhmm(ev.get('ts'))} {ev.get('bot', 'system')}: {tag}"
                     f"{_one_line(ev.get('text', ''), 100)}")
    return lines


def cmd_brief(d, bot_arg=None):
    now = _now()
    touch = None
    try:
        touch = _bot_from(bot_arg) if (bot_arg or os.environ.get("ZC_BOT") or os.environ.get("ZC_WHO")) else None
    except Usage:
        touch = None
    if touch and os.path.isdir(d):
        with _lock(d):
            board = _board(d)
            _touch(board, touch, now)
            _write_json(_path(d, "board.json"), board)
    if os.path.isdir(d):
        with _lock(d, exclusive=False, create=False):
            lines = _compose_brief(d, now)
    else:
        lines = [f"Jarvis brief {now.strftime('%Y-%m-%d')} {now.strftime('%H:%M')}Z | "
                 f"token: none | stale: none", "open claims: none"]
    print("\n".join(_safe_text(line) for line in lines))
    return 0


def snapshot(directory=None):
    """Read-only board summary for /stats. Returns None when there is no directory."""
    d = directory or os.environ.get("MEGACOOK_ZC_DIR") or default_dir()
    if not os.path.isdir(d):
        return None
    try:
        with _lock(d, exclusive=False, create=False):
            act = _read_json(_path(d, "active.json"), None)
            board = _board(d)["bots"]
            claims = _read_jsonl(_path(d, "claims.jsonl"))
            timeline = _read_jsonl(_path(d, "timeline.jsonl"))
    except (OSError, Usage):
        # Read-only /stats summary: corrupt state reports as unavailable,
        # never as a healthy empty board (writes/verify fail closed).
        return None
    now = _now()
    exp = _parse((act or {}).get("expires"))
    active = bool((act or {}).get("holder") in BOTS and exp and exp > now)
    stale = []
    for bot, e in board.items():
        seen = _parse((e or {}).get("last_seen"))
        if seen and (now - seen).total_seconds() > STALE_AFTER_SECONDS:
            stale.append(bot)
    cutoff = now.timestamp() - CLAIM_WINDOW_SECONDS
    recent_claims = []
    for c in claims:
        t = _parse(c.get("ts"))
        if t and t.timestamp() >= cutoff:
            recent_claims.append(c)
    return {
        "dir": d,
        "active": active,
        "token": act,
        "board": board,
        "stale": stale,
        "open_claims": _open_claims(claims, now),
        "claims_last_48h": len(recent_claims),
        "events": timeline[-10:],
    }



# ------------------------------------------------------------------ claims report
MAX_CLAIMS_BYTES = 4 * 1024 * 1024

def _claim_field(value, limit):
    # Str only: str() of a planted dict/list field would repr nested
    # material (e.g. a sig) into the report. _one_line alone leaves
    # ESC/other control chars, so strip C0/C1/DEL for terminal safety.
    if not isinstance(value, str):
        return ""
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", "", _one_line(value, limit))

def claims_report(d, *, holder=None, status=None, open_only=False,
                  limit=50, now=None):
    """Read-only claims list/report; brief only shows 4 open items truncated.

    Never creates the directory or lock, never returns key/sig material
    (only signed=True/False), fields capped and terminal-safe. Corrupt
    lines are counted, not presented. Only the last MAX_CLAIMS_BYTES
    are read; ``truncated`` says when totals cover that tail only.
    """
    if status is not None and status not in ("claimed", "done", "released"):
        raise Usage(f"unknown claim status {status!r}", 2)
    if isinstance(limit, bool):
        raise Usage(f"invalid claims limit {limit!r}", 2)
    try:
        limit = max(1, min(int(limit), 500))
    except (TypeError, ValueError, OverflowError):
        raise Usage(f"invalid claims limit {limit!r}", 2) from None
    now = now or _now()
    claims, corrupt, truncated = [], 0, False
    path = _path(d, "claims.jsonl")
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        fd = None
    except OSError as exc:  # symlink (ELOOP), permission, not-a-directory...
        raise Usage(f"claims.jsonl unreadable: {exc.strerror or exc}", 2) from None
    if fd is not None:
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise Usage("claims.jsonl is not a regular file", 2)
            start = max(0, info.st_size - MAX_CLAIMS_BYTES)
            truncated = bool(start)
            raw = os.pread(fd, info.st_size - start, start)
        except OSError as exc:
            raise Usage(f"claims.jsonl unreadable: {exc.strerror or exc}",
                        2) from None
        finally:
            os.close(fd)
        lines = raw.decode("utf-8", "replace").splitlines()
        if start:
            lines = lines[1:]  # first line may be cut mid-record
            corrupt += 1
        for line in lines:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except (ValueError, RecursionError):
                corrupt += 1
                continue
            if not isinstance(entry, dict) or not isinstance(entry.get("item"), str):
                corrupt += 1
                continue
            claims.append(entry)
    counts = {}
    for entry in claims:
        key = entry.get("status") if entry.get("status") in (
            "claimed", "done", "released") else "other"
        counts[key] = counts.get(key, 0) + 1
    open_items = _open_claims(claims, now)
    rows = open_items if open_only else list(reversed(claims))
    if holder:
        rows = [r for r in rows if r.get("bot") == holder]
    if status:
        rows = [r for r in rows if r.get("status") == status]
    shown = [{
        "ts": _claim_field(r.get("ts"), 32), "bot": _claim_field(r.get("bot"), 32),
        "item": _claim_field(r.get("item"), 160),
        "status": _claim_field(r.get("status"), 16),
        "note": _claim_field(r.get("note"), 200),
        "signed": bool(r.get("sig")),
    } for r in rows[:limit]]
    return {"counts": counts, "total": len(claims), "open": len(open_items),
            "corrupt_lines": corrupt, "matched": len(rows),
            "truncated": truncated, "claims": shown}

def cmd_claims(d, holder=None, status=None, open_only=False, limit=50,
               as_json=False):
    result = claims_report(d, holder=holder, status=status,
                           open_only=open_only, limit=limit)
    if as_json:
        print(json.dumps(result, indent=2))
    else:
        print("claims total=%d open=%d corrupt=%d counts=%s%s" % (
            result["total"], result["open"], result["corrupt_lines"],
            result["counts"], " truncated=tail-only" if result["truncated"] else ""))
        for row in result["claims"]:
            print("  %s %-8s %-9s %s %s" % (row["ts"], row["bot"],
                  row["status"], row["item"], row["note"]))
    return 0

# ---------------------------------------------------------------- CLI

def _build_parser():
    p = argparse.ArgumentParser(prog="zc", description="Jarvis shared-awareness CLI")
    p.add_argument("--dir", default=None, help="coordination directory (default ~/zenith-coord or ZC_DIR)")
    p.add_argument("--bot", default=None, help="bot identity (default ZC_BOT): atlas | sentinel | bigz")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("active", help="take or renew the 20-minute token")
    a.add_argument("bot", choices=BOTS)
    a.add_argument("--channel", default=None)
    a.add_argument("--handoff", default=None, help="5-line note from the outgoing holder")
    a.add_argument("--since", default=None, help=argparse.SUPPRESS)
    _add_sign_opts(a)

    for name in ("claim", "done", "release"):
        c = sub.add_parser(name, help=f"write a {name} line to claims.jsonl")
        c.add_argument("item")
        c.add_argument("note", nargs="*")
        if name == "claim":
            c.add_argument("--force", action="store_true",
                           help="deliberate takeover of a guarded item; records a takeover note")
            c.add_argument("--on-behalf", action="store_true",
                           help="also require the token (exit 11 when another bot holds it)")
        _add_sign_opts(c)

    s = sub.add_parser("status", help="update board.json: what a bot is doing and next")
    s.add_argument("bot", choices=BOTS)
    s.add_argument("doing")
    s.add_argument("next", nargs="?", default=None)

    e = sub.add_parser("event", help="append an event to timeline.jsonl")
    e.add_argument("text", nargs="+")
    _add_sign_opts(e)

    h = sub.add_parser("handoff", help="append a handoff note to timeline.jsonl")
    h.add_argument("text", nargs="+")
    _add_sign_opts(h)

    g = sub.add_parser("guard", help="exit 10 if item is claimed by another bot or done in 48h")
    g.add_argument("item")
    g.add_argument("--on-behalf", action="store_true",
                   help="also refuse (exit 11) when another bot holds a live token")

    sub.add_parser("token-check", help="exit 11 when another bot holds a live token")

    r = sub.add_parser("review", help="append a daily self-review line")
    r.add_argument("did")
    r.add_argument("failed")
    r.add_argument("improvement")
    _add_sign_opts(r)

    kg = sub.add_parser("keygen", help="generate this bot's Ed25519 key and publish its public key")
    kg.add_argument("bot", nargs="?", choices=BOTS, default=None)

    rk = sub.add_parser("register-key",
                        help="register a bot's public key with a proof-of-possession signature")
    rk.add_argument("bot", choices=BOTS)
    rk.add_argument("pub", nargs="?", default=None)
    rk.add_argument("--sig", default=None,
                    help="base64 Ed25519 signature by the new key over "
                         "'zc-register-key:<bot>:<fp>' (or ':challenge')")
    rk.add_argument("--challenge", default=None,
                    help="optional nonce included in the signed registration message")

    rot = sub.add_parser("rotate-key",
                         help="rotate this bot's key (signed by the current key); old key is retired")
    rot.add_argument("bot", nargs="?", choices=BOTS, default=None)
    rot.add_argument("--new-pub", default=None,
                     help="new public key held elsewhere (requires --sig by the current key)")
    rot.add_argument("--sig", default=None,
                     help="base64 Ed25519 signature by the current key over "
                          "'zc-rotate-key:<bot>:<old_fp>:<new_fp>'")

    v = sub.add_parser("verify",
                       help="verify ledger signatures (exit 1 when any BAD-SIG; --advisory for report-only)")
    v.add_argument("--json", action="store_true", dest="as_json")
    v.add_argument("--advisory", action="store_true",
                   help="report only: exit 0 even when BAD-SIG entries are present")

    sg = sub.add_parser("sign", help="print a signed entry for a write command; does not write")
    sg.add_argument("entry_args", nargs=argparse.REMAINDER)

    ap = sub.add_parser("append-signed", help="verify a signed entry and append it under the lock")
    ap.add_argument("entry", nargs="?", default="-", help="signed JSON string, or - for stdin")
    ap.add_argument("--on-behalf", action="store_true",
                    help="also require the token when appending a claim")

    cl = sub.add_parser("claims", help="list/report claims (read-only)")
    cl.add_argument("--holder", default=None, help="only this bot")
    cl.add_argument("--status", choices=("claimed", "done", "released"))
    cl.add_argument("--open-only", action="store_true")
    cl.add_argument("--limit", type=int, default=50)
    cl.add_argument("--json", action="store_true", dest="as_json")
    sub.add_parser("brief", help="print the 15-line summary")
    return p


def _add_sign_opts(sp):
    sp.add_argument("--ts", default=None, help=argparse.SUPPRESS)
    sp.add_argument("--key-id", default=None, help=argparse.SUPPRESS)
    sp.add_argument("--sig", default=None, help=argparse.SUPPRESS)


def main(argv=None):
    raw = list(sys.argv[1:] if argv is None else argv)
    # `zc [--dir D] [--bot B] sign <write args...>` is handled before argparse so the
    # write args (and a --bot after sign) are passed through verbatim to a second parse.
    i = 0
    gdir = gbot = None
    while i < len(raw) and raw[i] in ("--dir", "--bot") and i + 1 < len(raw):
        if raw[i] == "--dir":
            gdir = raw[i + 1]
        else:
            gbot = raw[i + 1]
        i += 2
    if i < len(raw) and raw[i] == "sign":
        try:
            return cmd_sign(gdir or default_dir(), raw[i + 1:], bot_arg=gbot)
        except Usage as e:
            print(f"zc: {e}", file=sys.stderr)
            return e.code
    p = _build_parser()
    args = p.parse_args(raw)
    d = args.dir or default_dir()
    try:
        if args.cmd == "active":
            return cmd_active(d, args.bot, channel=args.channel, handoff=args.handoff,
                              ts=args.ts, since=args.since, key_id=args.key_id, sig=args.sig)
        if args.cmd in ("claim", "done", "release"):
            status = {"claim": "claimed", "done": "done", "release": "released"}[args.cmd]
            return cmd_claim(d, status, args.item, args.note, bot_arg=args.bot,
                             force=getattr(args, "force", False),
                             on_behalf=getattr(args, "on_behalf", False),
                             ts=args.ts, key_id=args.key_id, sig=args.sig)
        if args.cmd == "status":
            return cmd_status(d, args.bot, args.doing, args.next)
        if args.cmd == "event":
            return cmd_event(d, args.text, bot_arg=args.bot, ts=args.ts,
                             key_id=args.key_id, sig=args.sig)
        if args.cmd == "handoff":
            return cmd_handoff(d, args.text, bot_arg=args.bot, ts=args.ts,
                               key_id=args.key_id, sig=args.sig)
        if args.cmd == "guard":
            return cmd_guard(d, args.item, bot_arg=args.bot, on_behalf=args.on_behalf)
        if args.cmd == "token-check":
            return cmd_token_check(d, bot_arg=args.bot)
        if args.cmd == "review":
            return cmd_review(d, args.did, args.failed, args.improvement, bot_arg=args.bot,
                              ts=args.ts, key_id=args.key_id, sig=args.sig)
        if args.cmd == "keygen":
            return cmd_keygen(d, args.bot)
        if args.cmd == "register-key":
            return cmd_register_key(d, args.bot, args.pub, sig=args.sig,
                                    challenge=args.challenge)
        if args.cmd == "rotate-key":
            return cmd_rotate_key(d, args.bot, new_pub_arg=args.new_pub, sig=args.sig)
        if args.cmd == "verify":
            return cmd_verify(d, as_json=args.as_json, advisory=args.advisory)
        if args.cmd == "sign":
            return cmd_sign(d, args.entry_args, bot_arg=args.bot)
        if args.cmd == "append-signed":
            return cmd_append_signed(d, args.entry, on_behalf=args.on_behalf,
                                     bot_arg=args.bot)
        if args.cmd == "claims":
            return cmd_claims(d, holder=args.holder, status=args.status,
                              open_only=args.open_only, limit=args.limit,
                              as_json=args.as_json)
        if args.cmd == "brief":
            return cmd_brief(d, bot_arg=args.bot)
    except Usage as e:
        print(f"zc: {e}", file=sys.stderr)
        return e.code
    return 2


if __name__ == "__main__":
    sys.exit(main())
