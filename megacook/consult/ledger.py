"""Append-only consult ledger and hit-rate accounting.

Every consult appends one JSON row to ``~/.hermes/state/jarvis-consult.jsonl`` (or
``$JARVIS_CONSULT_LEDGER``)::

    {"ts": "2026-12-30T21:00:00Z", "id": "1230-2100-a1b2", "item": "ledger key",
     "question": "one line", "surfaces": [{"name": "gemini", "role": "propose"},
     {"name": "claude", "role": "attack"}], "rounds": 1, "result": "unresolved",
     "changed": [], "hit_for": [], "verified": false, "note": "path/to/note"}

``result`` is one of ``verified-change``, ``verified-proposal``, ``rejected``,
``unresolved``.  ``hit_for`` lists the surfaces that materially changed the outcome.

Hit rate per chatbot = hit_for hits / consults that surface sat in.  A consult that was
only agreement, or was never verified, is not a hit -- it is a consult and nothing more.

Rows are validated strictly and fail closed (``UsageError``) on both write and load:
types are never coerced (``verified: "false"`` is corrupt, not true; ``rounds`` must be
a non-bool int >= 1 when present), unknown keys are rejected rather than preserved,
``changed``/``hit_for`` must be lists of strings, surface names and ``hit_for`` entries
must not repeat, and a corrupt on-disk row is reported as ``path:line`` instead of
being counted.  Missing/``None`` optional fields keep their historical defaults
(``ts`` = now, ``rounds`` = 1, ``changed``/``hit_for`` = ``[]``, ``verified`` = false,
``item``/``note`` = ``""``) so well-formed existing ledgers keep loading.

The file itself is treated as untrusted state too (#367): ``load_rows`` opens it
``O_NOFOLLOW|O_NONBLOCK``, refuses symlinked/hardlinked/non-regular ledgers instead
of following or blocking on them, bounds the total and per-row bytes it will read,
and rejects duplicate JSON keys, non-finite constants and deeply nested JSON as
``path:line`` ``UsageError`` rather than last-wins or a raw ``RecursionError``.
``append_row`` refuses a hardlinked ledger, tightens an existing ledger to 0600,
never writes a row (or grows the file) past the caps ``load_rows`` enforces, and
``validate_row`` rejects lone-surrogate strings that could never be encoded as the
UTF-8 JSONL on disk.
"""
from __future__ import annotations

import errno
import json
import math
import os
import secrets
import stat
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX: process-local fallback only
    fcntl = None

from . import ledger_path
from .errors import UsageError

RESULT_VALUES = ("verified-change", "verified-proposal", "rejected", "unresolved")
HIT_RESULTS = ("verified-change", "verified-proposal")
ROW_KEYS = ("ts", "id", "item", "question", "surfaces", "rounds", "result", "changed",
            "hit_for", "verified", "note")
# Generous bounds for a ledger of one-line consult rows: anything larger is
# corrupt or planted, and reading it unbounded would let it OOM reporting.
MAX_LEDGER_BYTES = 16 * 1024 * 1024
MAX_LEDGER_ROW_BYTES = 1024 * 1024
# A consult runs a handful of rounds; an absurd count is corrupt state (and a
# huge int cannot even be serialised back to JSONL).
MAX_ROUNDS = 1_000_000


def _timestamp(now: float | None) -> float:
    """A finite, in-range epoch second, or UsageError -- never a raw crash."""
    if now is None:
        return time.time()
    if isinstance(now, bool) or not isinstance(now, (int, float)):
        raise UsageError(f"timestamp must be a number; got {now!r}")
    try:
        ts = float(now)
    except OverflowError:
        raise UsageError(f"timestamp out of range: {now!r}") from None
    if not math.isfinite(ts):
        raise UsageError(f"timestamp must be finite; got {now!r}")
    try:
        datetime.fromtimestamp(ts, tz=timezone.utc)
    except (OverflowError, ValueError, OSError):
        raise UsageError(f"timestamp out of range: {now!r}") from None
    return ts


def utc_now(now: float | None = None) -> str:
    ts = _timestamp(now)
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_id(now: float | None = None) -> str:
    ts = _timestamp(now)
    stamp = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(2)}"


def _path(path: Path | str | None) -> Path:
    if path is None or path == "":
        return ledger_path()
    if not isinstance(path, (str, Path)):
        raise UsageError(f"ledger path must be a string or Path; got {path!r}")
    return Path(path).expanduser()


def _non_empty_str(value, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise UsageError(f"{what} must be a non-empty string; got {value!r}")
    return value


def _normalize_surfaces(surfaces) -> list[dict]:
    out: list[dict] = []
    if not isinstance(surfaces, list) or not surfaces:
        raise UsageError("surfaces must be a non-empty list of {name, role}")
    seen: set[str] = set()
    for item in surfaces:
        if isinstance(item, dict):
            if set(item) - {"name", "role"}:
                raise UsageError(
                    f"each surface must have only name and role; got {sorted(map(repr, item))!r}")
            name, role = item.get("name"), item.get("role")
        elif isinstance(item, (list, tuple)):
            try:
                name, role = item
            except ValueError:
                raise UsageError("each surface must be {name, role}") from None
        else:
            raise UsageError("each surface must be {name, role}")
        if (not isinstance(name, str) or not name.strip()
                or not isinstance(role, str) or not role.strip()):
            raise UsageError(
                f"each surface needs a name and a role (non-empty strings); "
                f"got name={name!r} role={role!r}")
        if name in seen:
            raise UsageError(f"duplicate surface {name!r} in one consult")
        seen.add(name)
        out.append({"name": name, "role": role})
    return out


def _str_list(value, what: str, *, unique: bool = False) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise UsageError(f"{what} must be a list of strings; got {value!r}")
    out = [_non_empty_str(item, f"each {what} entry") for item in value]
    if unique and len(set(out)) != len(out):
        raise UsageError(f"{what} must not contain duplicates; got {value!r}")
    return out


def validate_row(row: dict) -> dict:
    """Return a clean row with every contract key present; raise UsageError on bad values.

    Strict and fail-closed: present values are never coerced, so a corrupt row
    (``verified: "false"``, ``rounds: "3"``, ``hit_for: "grok"``) is rejected
    instead of silently inflating hit rates.  Only missing/``None`` optional
    fields take their historical defaults (see the module docstring).
    """
    if not isinstance(row, dict):
        raise UsageError("ledger row must be an object")
    unknown = set(row) - set(ROW_KEYS)
    if unknown:
        raise UsageError(f"ledger row has unknown keys: {', '.join(sorted(map(repr, unknown)))}")
    clean = {key: row.get(key) for key in ROW_KEYS}
    if clean["ts"] is None or clean["ts"] == "":
        clean["ts"] = utc_now()
    else:
        clean["ts"] = _non_empty_str(clean["ts"], "ledger row ts")
    if not isinstance(clean["id"], str) or not clean["id"].strip():
        raise UsageError("ledger row needs an id (a non-empty string)")
    if not isinstance(clean["question"], str) or not clean["question"].strip():
        raise UsageError("ledger row needs a question (a non-empty string)")
    for key in ("item", "note"):
        if clean[key] is None:
            clean[key] = ""
        elif not isinstance(clean[key], str):
            raise UsageError(f"ledger row {key} must be a string; got {clean[key]!r}")
    clean["surfaces"] = _normalize_surfaces(clean["surfaces"])
    rounds = clean["rounds"]
    if rounds is None:
        clean["rounds"] = 1
    elif isinstance(rounds, bool) or not isinstance(rounds, int) \
            or rounds < 1 or rounds > MAX_ROUNDS:
        raise UsageError(
            f"rounds must be an int between 1 and {MAX_ROUNDS}; got {rounds!r}")
    if clean["result"] not in RESULT_VALUES:
        raise UsageError(
            f"result must be one of {', '.join(RESULT_VALUES)}; got {clean['result']!r}")
    clean["changed"] = _str_list(clean["changed"], "changed")
    clean["hit_for"] = _str_list(clean["hit_for"], "hit_for", unique=True)
    names = {s["name"] for s in clean["surfaces"]}
    for hit in clean["hit_for"]:
        if hit not in names:
            raise UsageError(
                f"hit_for names {hit!r}, which did not sit in this consult "
                f"({', '.join(sorted(names))})")
    if clean["verified"] is None:
        clean["verified"] = False
    elif not isinstance(clean["verified"], bool):
        raise UsageError(f"verified must be true or false; got {clean['verified']!r}")
    if clean["verified"] and clean["result"] not in HIT_RESULTS:
        raise UsageError(
            "verified=true only fits a verified-change or verified-proposal result")
    if clean["result"] in HIT_RESULTS and not clean["verified"]:
        raise UsageError(
            f"result {clean['result']!r} requires verified=true (a change that was not "
            "verified is unresolved)")
    # Every string must survive the UTF-8 JSONL encoding on disk: a lone
    # surrogate (e.g. copied from a provider reply) used to pass validation
    # and then crash append_row with a raw UnicodeEncodeError.
    strings = [clean[key] for key in ("ts", "id", "item", "question", "note")]
    strings += [part for surface in clean["surfaces"]
                for part in (surface["name"], surface["role"])]
    strings += clean["changed"] + clean["hit_for"]
    for value in strings:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise UsageError(
                "ledger row contains a string that is not encodable as UTF-8 "
                "(lone surrogate)") from None
    return clean


_fallback_lock = threading.Lock()


def _lock(target: Path) -> int:
    """Exclusive lock serialising ledger writers; leaves no sidecar file behind.

    POSIX: ``flock(LOCK_EX)`` on the ledger's directory inode -- an flock belongs to
    the open file description, so separate ``os.open`` calls (threads or processes)
    do block each other, and replacing the ledger file does not invalidate the lock.
    Non-POSIX fallback: a process-local ``threading.Lock`` (single-process only).
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    if fcntl is None:  # pragma: no cover - non-POSIX
        _fallback_lock.acquire()
        return -1
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(target.parent, flags)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _unlock(fd: int) -> None:
    if fd < 0:  # pragma: no cover - non-POSIX
        _fallback_lock.release()
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def append_row(row: dict, path: Path | str | None = None) -> dict:
    clean = validate_row(row)
    target = _path(path)
    try:
        data = (json.dumps(clean, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    except (UnicodeEncodeError, ValueError) as exc:
        raise UsageError(f"ledger row is not encodable as UTF-8 JSON: {exc}") from None
    if len(data) - 1 > MAX_LEDGER_ROW_BYTES:
        raise UsageError(
            f"ledger row exceeds the {MAX_LEDGER_ROW_BYTES}-byte row cap; "
            "refusing to write a row load_rows could never read back")
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = _lock(target)
    try:
        # O_NOFOLLOW + fstat, mirroring crashlog: a planted symlink (or a fifo /
        # device) at the ledger path is refused, never appended through.
        # O_NONBLOCK keeps a planted FIFO from blocking the open forever.
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT \
            | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(target, flags, 0o600)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise UsageError(
                    f"refusing to append to symlinked ledger {target}") from None
            raise
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise UsageError(f"ledger {target} is not a regular file")
            if info.st_nlink != 1:
                raise UsageError(
                    f"refusing to append to hardlinked ledger {target}: "
                    "the row would also land in the other link")
            if info.st_size + len(data) > MAX_LEDGER_BYTES:
                raise UsageError(
                    f"appending would grow ledger {target} so it exceeds the "
                    f"{MAX_LEDGER_BYTES}-byte cap; refusing to write a ledger "
                    "load_rows could never read back")
            # Rows carry questions/notes: an existing loose-permission ledger
            # is tightened, not left at the umask default.
            os.fchmod(fd, 0o600)
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError(f"short write appending to ledger {target}")
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        _unlock(lock_fd)
    return clean


def load_rows(path: Path | str | None = None) -> list[dict]:
    """Load and strictly validate every row; corrupt rows raise ``path:line`` UsageError.

    A genuinely absent ledger is ``[]``.  A planted symlink/hardlink/FIFO or
    other non-regular file, an oversized ledger or row, duplicate JSON keys,
    non-finite constants and deeply nested JSON all fail closed with
    ``UsageError`` -- never followed, blocked on, buffered unbounded,
    counted last-wins or crashed on raw.
    """
    target = _path(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) \
        | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(target, flags)
    except FileNotFoundError:
        return []
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise UsageError(
                f"refusing to read symlinked ledger {target}") from None
        raise UsageError(f"cannot read ledger {target}: {exc}") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise UsageError(f"ledger {target} is not a private regular file")
        if info.st_size > MAX_LEDGER_BYTES:
            raise UsageError(
                f"ledger {target} is {info.st_size} bytes, exceeds the "
                f"{MAX_LEDGER_BYTES}-byte cap")
        chunks = []
        remaining = MAX_LEDGER_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except UsageError:
        raise
    except OSError as exc:
        raise UsageError(f"cannot read ledger {target}: {exc}") from None
    finally:
        os.close(fd)
    if len(raw) > MAX_LEDGER_BYTES:
        raise UsageError(
            f"ledger {target} exceeds the {MAX_LEDGER_BYTES}-byte cap")
    rows: list[dict] = []
    for lineno, raw_line in enumerate(raw.split(b"\n"), 1):
        if len(raw_line) > MAX_LEDGER_ROW_BYTES:
            raise UsageError(
                f"{target}:{lineno}: row exceeds the "
                f"{MAX_LEDGER_ROW_BYTES}-byte row cap")
        try:
            text = raw_line.decode("utf-8").strip()
        except UnicodeDecodeError:
            raise UsageError(f"{target}:{lineno}: invalid UTF-8") from None
        if not text:
            continue

        def _no_duplicates(pairs, _lineno=lineno):
            data = {}
            for key, value in pairs:
                if key in data:
                    raise UsageError(
                        f"{target}:{_lineno}: duplicate key {key!r}")
                data[key] = value
            return data

        def _reject_constant(name, _lineno=lineno):
            raise UsageError(
                f"{target}:{_lineno}: non-finite constant {name}")

        try:
            row = json.loads(text, object_pairs_hook=_no_duplicates,
                             parse_constant=_reject_constant)
        except UsageError:
            raise
        except RecursionError:
            raise UsageError(
                f"{target}:{lineno}: JSON nested too deeply") from None
        except ValueError as exc:
            raise UsageError(f"{target}:{lineno}: invalid JSON ({exc})") from None
        if not isinstance(row, dict):
            raise UsageError(f"{target}:{lineno}: row is not a JSON object")
        try:
            rows.append(validate_row(row))
        except UsageError as exc:
            raise UsageError(f"{target}:{lineno}: {exc}") from None
    return rows


def _rewrite(rows: list[dict], target: Path) -> None:
    try:
        lines = [(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
                 for row in rows]
    except (UnicodeEncodeError, ValueError) as exc:
        raise UsageError(f"ledger row is not encodable as UTF-8 JSON: {exc}") from None
    if any(len(line) - 1 > MAX_LEDGER_ROW_BYTES for line in lines):
        raise UsageError(
            f"ledger row exceeds the {MAX_LEDGER_ROW_BYTES}-byte row cap; "
            "refusing to write a row load_rows could never read back")
    payload = b"".join(lines)
    if len(payload) > MAX_LEDGER_BYTES:
        raise UsageError(
            f"rewriting ledger {target} would exceed the "
            f"{MAX_LEDGER_BYTES}-byte cap; refusing to write a ledger "
            "load_rows could never read back")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=target.name + ".", dir=str(target.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:  # make the rename itself durable where the platform allows it
        dir_fd = os.open(str(target.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def record_outcome(consult_id: str, *, result: str, changed=None, hit_for=None,
                   verified: bool = False, note: str | None = None,
                   path: Path | str | None = None) -> dict:
    """Update the ledger row for ``consult_id`` with the verified outcome."""
    if not isinstance(consult_id, str) or not consult_id.strip():
        raise UsageError(f"consult id must be a non-empty string; got {consult_id!r}")
    target = _path(path)
    # Serialise read-modify-rewrite with append_row: flock the ledger's directory
    # so concurrent writers cannot drop each other's update.  A directory lock leaves
    # no sidecar file beside the ledger (unlike a .lock file) and survives os.replace.
    lock_fd = _lock(target)
    try:
        rows = load_rows(target)
        idx = None
        for i in range(len(rows) - 1, -1, -1):
            if rows[i].get("id") == consult_id:
                idx = i
                break
        if idx is None:
            raise UsageError(f"no consult with id {consult_id!r} in {target}")
        row = dict(rows[idx])
        row["result"] = result
        if changed is not None:
            row["changed"] = changed
        if hit_for is not None:
            # A single surface name is a convenience here; validate_row itself
            # stays strict (an on-disk string hit_for is corrupt, not wrapped).
            row["hit_for"] = hit_for if isinstance(hit_for, list) else [hit_for]
        row["verified"] = verified
        if note is not None:
            row["note"] = note
        rows[idx] = validate_row(row)
        _rewrite(rows, target)
        return rows[idx]
    finally:
        _unlock(lock_fd)


def _is_hit(row: dict) -> bool:
    """Only meaningful on a validated row (see _validated_rows)."""
    return (row["verified"] and row["result"] in HIT_RESULTS and bool(row["hit_for"]))


def _validated_rows(rows: list[dict] | None,
                    path: Path | str | None) -> list[dict]:
    """Rows from disk or from the caller, strictly validated either way.

    Reporting must never crash raw on, or silently count, a corrupt row, so
    caller-supplied rows go through the same validator as loaded ones.
    """
    if rows is None:
        return load_rows(path)
    if not isinstance(rows, (list, tuple)):
        raise UsageError(f"ledger rows must be a list; got {rows!r}")
    out = []
    for i, row in enumerate(rows, 1):
        try:
            out.append(validate_row(row))
        except UsageError as exc:
            raise UsageError(f"ledger row {i}: {exc}") from None
    return out


def hit_rates(rows: list[dict] | None = None,
              path: Path | str | None = None) -> dict[str, dict]:
    """Per-chatbot hit rate: hits / consults sat in."""
    rows = _validated_rows(rows, path)
    stats: dict[str, dict] = {}
    for row in rows:
        hits = set(row["hit_for"]) if _is_hit(row) else set()
        for surface in row["surfaces"]:
            name = surface["name"]
            slot = stats.setdefault(name, {"consults": 0, "hits": 0, "rate": 0.0})
            slot["consults"] += 1
            if name in hits:
                slot["hits"] += 1
    for slot in stats.values():
        slot["rate"] = round(slot["hits"] / slot["consults"], 4) if slot["consults"] else 0.0
    return dict(sorted(stats.items(), key=lambda kv: (-kv[1]["rate"], kv[0])))


def summary(rows: list[dict] | None = None,
            path: Path | str | None = None) -> dict:
    rows = _validated_rows(rows, path)
    results = {r: 0 for r in RESULT_VALUES}
    for row in rows:
        results[row["result"]] += 1
    changed = [row["changed"] for row in rows if _is_hit(row) and row["changed"]]
    return {
        "consults": len(rows),
        "results": results,
        "hits": sum(1 for row in rows if _is_hit(row)),
        "per_surface": hit_rates(rows),
        "best_win": changed[-1] if changed else None,
    }


def daily_line(rows: list[dict] | None = None,
               path: Path | str | None = None, day: str | None = None) -> str:
    """One-line daily report: count, best win, per-chatbot hit rate."""
    if day is not None and not isinstance(day, str):
        raise UsageError(f"day must be a string; got {day!r}")
    rows = _validated_rows(rows, path)
    if day:
        rows = [r for r in rows if r["ts"].startswith(day)]
    info = summary(rows)
    per = ", ".join(f"{name} {s['hits']}/{s['consults']} ({s['rate']:.0%})"
                    for name, s in info["per_surface"].items()) or "none"
    best = info["best_win"]
    if isinstance(best, (list, tuple)):
        best = "; ".join(str(x) for x in best)
    return (f"jarvis-consult: {info['consults']} consults, {info['hits']} verified hits; "
            f"best win: {best or 'none'}; per-chatbot hit rate: {per}")


def pending_outcomes(rows: list[dict] | None = None,
                     path: Path | str | None = None, *,
                     now: float | None = None,
                     older_than_days: float = 7.0,
                     limit: int = 50) -> dict:
    """Consults still awaiting an outcome, oldest first: the follow-up queue.

    A consult is recorded ``unresolved`` and only leaves that state when
    ``record_outcome`` verifies/rejects it, so unresolved rows are work
    owed -- but nothing listed them, and hit rates silently treat a stale
    unresolved consult the same as yesterday's.  This reports pending
    counts by age bucket and per surface, plus the oldest ``limit`` rows
    (id/item/surfaces only; question and note text are never echoed).
    Rows whose timestamp does not parse are counted separately, never
    guessed at; future timestamps are counted, not aged negative.
    Read-only: rows are validated exactly as for hit_rates/summary.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) \
            or not 1 <= limit <= 1000:
        raise UsageError("pending limit must be an integer in 1..1000")
    if isinstance(older_than_days, bool) \
            or not isinstance(older_than_days, (int, float)) \
            or not math.isfinite(float(older_than_days)) \
            or not 0 <= float(older_than_days) <= 3650:
        raise UsageError("older_than_days must be a finite number in 0..3650")
    stamp = _timestamp(now)
    validated = _validated_rows(rows, path)
    buckets = {"under_1d": 0, "1_to_7d": 0, "7_to_30d": 0, "over_30d": 0,
               "future": 0, "bad_timestamp": 0}
    per_surface: dict[str, int] = {}
    pending: list[dict] = []
    stale = 0
    for row in validated:
        if row["result"] != "unresolved":
            continue
        for surface in row["surfaces"]:
            name = surface["name"][:80]
            per_surface[name] = per_surface.get(name, 0) + 1
        try:
            when = datetime.strptime(
                row["ts"], "%Y-%m-%dT%H:%M:%SZ").replace(
                    tzinfo=timezone.utc).timestamp()
        except (ValueError, OverflowError, OSError):
            buckets["bad_timestamp"] += 1
            age_days = None
        else:
            age_days = (stamp - when) / 86400.0
            if age_days < 0:
                buckets["future"] += 1
            elif age_days < 1:
                buckets["under_1d"] += 1
            elif age_days < 7:
                buckets["1_to_7d"] += 1
            elif age_days < 30:
                buckets["7_to_30d"] += 1
            else:
                buckets["over_30d"] += 1
            if age_days >= float(older_than_days):
                stale += 1
        pending.append({
            "id": "".join(c if c.isprintable() else "?"
                          for c in row["id"])[:80],
            "item": "".join(c if c.isprintable() else "?"
                            for c in row["item"])[:120],
            "ts": row["ts"] if age_days is not None else None,
            "age_days": round(age_days, 2) if age_days is not None else None,
            "surfaces": [s["name"][:80] for s in row["surfaces"]],
            "rounds": row["rounds"],
            "_sort": age_days if age_days is not None else -1e18,
        })
    pending.sort(key=lambda r: (-r["_sort"], r["id"]))
    listed = [{k: v for k, v in row.items() if k != "_sort"}
              for row in pending[:limit]]
    return {
        "pending": len(pending),
        "stale": stale,
        "older_than_days": float(older_than_days),
        "buckets": buckets,
        "per_surface": dict(sorted(per_surface.items(),
                                   key=lambda kv: (-kv[1], kv[0]))),
        "oldest": listed,
        "truncated": len(pending) > limit,
    }
