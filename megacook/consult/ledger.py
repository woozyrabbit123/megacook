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
"""
from __future__ import annotations

import json
import os
import secrets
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


def utc_now(now: float | None = None) -> str:
    ts = time.time() if now is None else float(now)
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_id(now: float | None = None) -> str:
    ts = time.time() if now is None else float(now)
    stamp = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(2)}"


def _path(path: Path | str | None) -> Path:
    return Path(path).expanduser() if path else ledger_path()


def _normalize_surfaces(surfaces) -> list[dict]:
    out: list[dict] = []
    if not isinstance(surfaces, list) or not surfaces:
        raise UsageError("surfaces must be a non-empty list of {name, role}")
    for item in surfaces:
        if isinstance(item, dict):
            name, role = item.get("name"), item.get("role")
        else:
            try:
                name, role = item
            except (TypeError, ValueError):
                raise UsageError("each surface must be {name, role}") from None
        if not name or not role:
            raise UsageError("each surface needs a name and a role")
        out.append({"name": str(name), "role": str(role)})
    return out


def validate_row(row: dict) -> dict:
    """Return a clean row with every contract key present; raise UsageError on bad values."""
    if not isinstance(row, dict):
        raise UsageError("ledger row must be an object")
    clean = dict(row)
    for key in ROW_KEYS:
        clean.setdefault(key, None)
    if not clean["ts"]:
        clean["ts"] = utc_now()
    if not clean["id"]:
        raise UsageError("ledger row needs an id")
    if not clean["question"]:
        raise UsageError("ledger row needs a question")
    clean["surfaces"] = _normalize_surfaces(clean["surfaces"])
    clean["rounds"] = int(clean["rounds"] or 1)
    if clean["result"] not in RESULT_VALUES:
        raise UsageError(
            f"result must be one of {', '.join(RESULT_VALUES)}; got {clean['result']!r}")
    if clean["changed"] is None:
        clean["changed"] = []
    if clean["hit_for"] is None:
        clean["hit_for"] = []
    if not isinstance(clean["hit_for"], list):
        clean["hit_for"] = [clean["hit_for"]]
    names = {s["name"] for s in clean["surfaces"]}
    for hit in clean["hit_for"]:
        if hit not in names:
            raise UsageError(
                f"hit_for names {hit!r}, which did not sit in this consult "
                f"({', '.join(sorted(names))})")
    clean["verified"] = bool(clean["verified"])
    if clean["verified"] and clean["result"] not in HIT_RESULTS:
        raise UsageError(
            "verified=true only fits a verified-change or verified-proposal result")
    if clean["result"] in HIT_RESULTS and not clean["verified"]:
        raise UsageError(
            f"result {clean['result']!r} requires verified=true (a change that was not "
            "verified is unresolved)")
    if clean["item"] is None:
        clean["item"] = ""
    if clean["note"] is None:
        clean["note"] = ""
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
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(clean, ensure_ascii=False, sort_keys=True) + "\n"
    lock_fd = _lock(target)
    try:
        fd = os.open(target, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        _unlock(lock_fd)
    return clean


def load_rows(path: Path | str | None = None) -> list[dict]:
    target = _path(path)
    if not target.exists():
        return []
    rows: list[dict] = []
    with open(target, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except ValueError as exc:
                raise UsageError(f"{target}:{lineno}: invalid JSON ({exc})") from None
            if not isinstance(row, dict):
                raise UsageError(f"{target}:{lineno}: row is not a JSON object")
            rows.append(row)
    return rows


def _rewrite(rows: list[dict], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=target.name + ".", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def record_outcome(consult_id: str, *, result: str, changed=None, hit_for=None,
                   verified: bool = False, note: str | None = None,
                   path: Path | str | None = None) -> dict:
    """Update the ledger row for ``consult_id`` with the verified outcome."""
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
            row["hit_for"] = hit_for if isinstance(hit_for, list) else [hit_for]
        row["verified"] = bool(verified)
        if note is not None:
            row["note"] = note
        rows[idx] = validate_row(row)
        _rewrite(rows, target)
        return rows[idx]
    finally:
        _unlock(lock_fd)


def _is_hit(row: dict) -> bool:
    return (bool(row.get("verified")) and row.get("result") in HIT_RESULTS
            and bool(row.get("hit_for")))


def hit_rates(rows: list[dict] | None = None,
              path: Path | str | None = None) -> dict[str, dict]:
    """Per-chatbot hit rate: hits / consults sat in."""
    rows = load_rows(path) if rows is None else rows
    stats: dict[str, dict] = {}
    for row in rows:
        names: list[str] = []
        for s in row.get("surfaces") or []:
            name = s.get("name") if isinstance(s, dict) else None
            if name and name not in names:
                names.append(name)
        hits = set(row.get("hit_for") or []) if _is_hit(row) else set()
        for name in names:
            slot = stats.setdefault(name, {"consults": 0, "hits": 0, "rate": 0.0})
            slot["consults"] += 1
            if name in hits:
                slot["hits"] += 1
    for slot in stats.values():
        slot["rate"] = round(slot["hits"] / slot["consults"], 4) if slot["consults"] else 0.0
    return dict(sorted(stats.items(), key=lambda kv: (-kv[1]["rate"], kv[0])))


def summary(rows: list[dict] | None = None,
            path: Path | str | None = None) -> dict:
    rows = load_rows(path) if rows is None else rows
    results = {r: 0 for r in RESULT_VALUES}
    for row in rows:
        if row.get("result") in results:
            results[row["result"]] += 1
    changed = []
    for row in rows:
        if _is_hit(row) and row.get("changed"):
            changed.append(row["changed"])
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
    rows = load_rows(path) if rows is None else rows
    if day:
        rows = [r for r in rows if str(r.get("ts", "")).startswith(day)]
    info = summary(rows)
    per = ", ".join(f"{name} {s['hits']}/{s['consults']} ({s['rate']:.0%})"
                    for name, s in info["per_surface"].items()) or "none"
    best = info["best_win"]
    if isinstance(best, (list, tuple)):
        best = "; ".join(str(x) for x in best)
    return (f"jarvis-consult: {info['consults']} consults, {info['hits']} verified hits; "
            f"best win: {best or 'none'}; per-chatbot hit rate: {per}")
