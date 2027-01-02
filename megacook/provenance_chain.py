"""Offline provenance/lineage verification across megacook artifacts.

Nothing in megacook could answer "prove this result came from that job, run
by that model, and nothing was swapped afterwards" without trusting each
artifact in isolation.  The pieces existed -- batch manifests
(:mod:`megacook.batch`), worker checkpoints
(:mod:`megacook.worker_checkpoint`), the quota/usage store
(:mod:`megacook.store`) and backup snapshots (:mod:`megacook.backup`) --
but no verifier composed them.  This module does, read-only and offline:

* builds a deterministic hash chain ``job -> model -> checkpoint/batch ->
  result -> store -> backup`` over whichever artifacts the caller supplies;
* cross-checks the links against each other (prompt hash vs job spec,
  model agreement across checkpoint/batch/store/backup, result agreement
  between batch and checkpoint, batch identity vs its ``batch_id``, backup
  members vs their ``SHA256SUMS``);
* flags every gap, tamper signal and corrupt/hostile input as a finding
  and reports the chain ``untrusted`` (or ``incomplete`` when only gaps
  were found) instead of raising or silently trusting it;
* never echoes prompt, answer, error, config or secret text: reports carry
  hashes, sizes, counts and strictly validated identifiers only;
* writes nothing: files are opened ``O_NOFOLLOW | O_NONBLOCK``, symlinks,
  hardlinks, FIFOs and oversized files are refused, and SQLite databases
  are read through an immutable read-only connection pinned to the
  validated fd (a non-empty ``-wal`` sidecar is flagged unverified rather
  than checkpointed, because reading it properly would write).

Trust model: ``trusted`` means the supplied artifacts are internally
consistent and complete.  It is not authentication -- anyone who can
rewrite every artifact consistently can forge a chain.  Pass
``expected_chain_sha256`` (recorded when the chain was first verified) or
``expected_result_sha256`` to anchor the chain and detect later tampering.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import stat
from pathlib import Path

from . import backup as _backup
from . import batch as _batch
from .worker_checkpoint import _validate_checkpoint, checkpoint_key, sanitize_job_spec

__all__ = ["verify_provenance_chain"]

MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_EVENTS_BYTES = 64 * 1024 * 1024
MAX_CONFIG_BYTES = 4 * 1024 * 1024
MAX_DB_BYTES = 512 * 1024 * 1024
MAX_JSON_DEPTH = 100
MAX_BATCH_RECORDS = 100_000
MAX_ATTEMPTS = 10_000
MAX_USAGE_ROWS = 10_000
MAX_TOKEN_VALUE = 10 ** 15
MAX_TIMESTAMP = 253402300800.0  # 9999-12-31 UTC; beyond is corrupt, not future

_SAFE_TEXT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+\-]{0,255}\Z")
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_HEX16_RE = re.compile(r"[0-9a-f]{16}\Z")
_HEX24_RE = re.compile(r"[0-9a-f]{24}\Z")
_ZERO = "0" * 64


class _Findings:
    def __init__(self):
        self.items = []

    def add(self, code, link, severity="error"):
        entry = {"code": code, "link": link, "severity": severity}
        if entry not in self.items:
            self.items.append(entry)

    def gap(self, code, link):
        self.add(code, link, "gap")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8", "surrogatepass"))


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _safe_text(value):
    """Identifier safe to echo, else None (caller reports hash/size only)."""
    if isinstance(value, str) and _SAFE_TEXT_RE.fullmatch(value):
        return value
    return None


def _is_int(value, lo, hi) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and lo <= value <= hi


def _is_number(value, lo, hi) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and lo <= value <= hi)


def _text_fingerprint(value):
    """(sha256, size_bytes) for a string, else (None, None). Never the text."""
    if not isinstance(value, str):
        return None, None
    data = value.encode("utf-8", "surrogatepass")
    return _sha256_bytes(data), len(data)


# ---------------------------------------------------------------------------
# Read-only, hostile-input-safe file access (writes nothing)
# ---------------------------------------------------------------------------

def _open_regular(path, findings, link, *, max_bytes):
    """Open a regular, single-link file without following symlinks.

    Returns ``(fd, size)`` or ``(None, None)`` after recording a finding.
    ``O_NONBLOCK`` keeps a planted FIFO from blocking the open; the fstat
    check runs before any read.
    """
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        findings.gap("source_missing", link)
        return None, None
    except (OSError, ValueError, TypeError):
        findings.add("source_unreadable", link)
        return None, None
    if stat.S_ISLNK(info.st_mode):
        findings.add("symlink_refused", link)
        return None, None
    if not stat.S_ISREG(info.st_mode):
        findings.add("not_regular_file", link)
        return None, None
    if info.st_nlink != 1:
        findings.add("hardlink_refused", link)
        return None, None
    if info.st_size > max_bytes:
        findings.add("file_too_large", link)
        return None, None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        findings.add("source_unreadable", link)
        return None, None
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
            findings.add("not_regular_file", link)
            os.close(fd)
            return None, None
        if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
            findings.add("source_swapped", link)
            os.close(fd)
            return None, None
        if opened.st_size > max_bytes:
            findings.add("file_too_large", link)
            os.close(fd)
            return None, None
        return fd, opened.st_size
    except OSError:
        findings.add("source_unreadable", link)
        os.close(fd)
        return None, None


def _read_fd(fd, max_bytes):
    chunks = []
    total = 0
    while True:
        chunk = os.read(fd, min(1024 * 1024, max_bytes + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > max_bytes:
            return None
    return b"".join(chunks)


def _hash_fd(fd, max_bytes):
    """Streaming (sha256, size, newline_count) or (None, None, None)."""
    digest = hashlib.sha256()
    total = 0
    lines = 0
    while True:
        chunk = os.read(fd, 1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            return None, None, None
        digest.update(chunk)
        lines += chunk.count(b"\n")
    return digest.hexdigest(), total, lines


def _check_dir(path, findings, link) -> bool:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        findings.gap("source_missing", link)
        return False
    except (OSError, ValueError, TypeError):
        findings.add("source_unreadable", link)
        return False
    if stat.S_ISLNK(info.st_mode):
        findings.add("symlink_refused", link)
        return False
    if not stat.S_ISDIR(info.st_mode):
        findings.add("not_a_directory", link)
        return False
    return True


def _json_too_deep(text: str) -> bool:
    depth = 0
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                return True
        elif char in "]}":
            depth -= 1
    return False


def _strict_json(data: bytes):
    """Parse strict JSON: no duplicate keys, NaN/Infinity, deep nesting."""
    text = data.decode("utf-8")
    if _json_too_deep(text):
        raise ValueError("too deep")

    def no_dupes(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj

    def no_constant(name):
        raise ValueError("non-finite constant")

    def finite_float(raw):
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return value

    return json.loads(text, object_pairs_hook=no_dupes,
                      parse_constant=no_constant, parse_float=finite_float)


def _read_json_file(path, findings, link):
    """(parsed, sha256, size) or (None, sha256|None, size|None)."""
    fd, _size = _open_regular(path, findings, link, max_bytes=MAX_JSON_BYTES)
    if fd is None:
        return None, None, None
    try:
        data = _read_fd(fd, MAX_JSON_BYTES)
    except OSError:
        findings.add("source_unreadable", link)
        return None, None, None
    finally:
        os.close(fd)
    if data is None:
        findings.add("file_too_large", link)
        return None, None, None
    digest = _sha256_bytes(data)
    try:
        return _strict_json(data), digest, len(data)
    except (ValueError, RecursionError, UnicodeDecodeError):
        findings.add("corrupt_json", link)
        return None, digest, len(data)


# ---------------------------------------------------------------------------
# Batch manifest
# ---------------------------------------------------------------------------

_BATCH_IDENTITY_FIELDS = {
    "run": ("kind", "input", "prompt_file", "out", "input_hash", "template_hash"),
    "document": ("kind", "source", "task", "target_language", "out",
                 "document_hash", "chunk_chars", "reduce_group"),
}


def _batch_identity_ok(manifest) -> bool:
    """Recompute batch_id from the identity fields, as batch._prepare_state."""
    fields = _BATCH_IDENTITY_FIELDS.get(manifest.get("kind"))
    if fields is None or any(f not in manifest for f in fields):
        return False
    identity = {f: manifest[f] for f in fields}
    try:
        encoded = json.dumps(identity, sort_keys=True).encode()
    except (TypeError, ValueError):
        return False
    return manifest.get("batch_id") == _sha256_bytes(encoded)[:16]


def _read_batch(state_dir, job_id, findings):
    """Validate a batch checkpoint; return evidence dict or None."""
    if not _check_dir(state_dir, findings, "batch"):
        return None
    manifest, digest, size = _read_json_file(
        Path(state_dir) / _batch.MANIFEST_NAME, findings, "batch")
    if manifest is None:
        return None
    ev = {"sha256": digest, "size_bytes": size, "kind": None, "status": None,
          "records": 0, "ok": 0, "errors": 0, "models": [], "focused": None,
          "aggregate_result_sha256": None, "identity_hashes": {}}
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        findings.add("batch_corrupt", "batch")
        return ev
    kind = manifest.get("kind")
    if kind not in _BATCH_IDENTITY_FIELDS:
        findings.add("batch_corrupt", "batch")
        return ev
    ev["kind"] = kind
    for field in ("input_hash", "template_hash", "document_hash"):
        value = manifest.get(field)
        if value is not None:
            if isinstance(value, str) and _HEX64_RE.fullmatch(value):
                ev["identity_hashes"][field] = value
            else:
                findings.add("batch_identity_corrupt", "batch")
    if not _batch_identity_ok(manifest):
        findings.add("batch_identity_mismatch", "batch")
    status = manifest.get("status")
    if status not in ("running", "complete", "paused", "cancelled", "error"):
        findings.add("batch_corrupt", "batch")
        status = None
    ev["status"] = status
    order = manifest.get("order")
    results = manifest.get("results")
    if (not isinstance(order, list) or len(order) > MAX_BATCH_RECORDS
            or not all(isinstance(k, str) and len(k) <= 4096 for k in order)
            or len(set(order)) != len(order)
            or not isinstance(results, dict)
            or len(results) > MAX_BATCH_RECORDS):
        findings.add("batch_corrupt", "batch")
        return ev
    ev["records"] = len(order)
    if set(results) - set(order):
        findings.add("batch_result_unknown_record", "batch")
    calls = manifest.get("calls_made")
    if not _is_int(calls, 0, 10 ** 9):
        findings.add("batch_corrupt", "batch")
        calls = None
    aggregate = hashlib.sha256()
    models = []
    focused_key = None
    if job_id is not None:
        for key in order:
            if key == job_id:
                focused_key = key
                break
            if kind == "run":
                try:
                    parsed = json.loads(key)
                except ValueError:
                    continue
                if isinstance(parsed, (str, int)) and str(parsed) == job_id:
                    focused_key = key
                    break
        if focused_key is None:
            findings.gap("batch_record_missing", "batch")
    for key in order:
        row = results.get(key)
        key_hash = _sha256_text(key)
        if row is None:
            aggregate.update(_canonical([key_hash, "missing"]))
            if status == "complete":
                findings.gap("batch_result_missing", "batch")
            continue
        if not isinstance(row, dict) or row.get("status") not in ("ok", "error"):
            findings.add("batch_result_corrupt", "batch")
            aggregate.update(_canonical([key_hash, "corrupt"]))
            continue
        model = row.get("model")
        safe_model = _safe_text(model) if model is not None else None
        if model is not None and safe_model is None:
            findings.add("unsafe_model_text", "model")
        result_hash, result_size = _text_fingerprint(row.get("result"))
        error_hash, error_size = _text_fingerprint(row.get("error"))
        if row["status"] == "ok":
            ev["ok"] += 1
            if result_hash is None:
                findings.add("batch_result_corrupt", "batch")
            if safe_model is None:
                findings.gap("model_missing", "model")
            else:
                models.append(safe_model)
        else:
            ev["errors"] += 1
            if status == "complete" and key == focused_key:
                findings.gap("result_not_successful", "result")
        aggregate.update(_canonical(
            [key_hash, row["status"], safe_model, result_hash, result_size,
             error_hash, error_size]))
        if key == focused_key:
            ev["focused"] = {"record_sha256": key_hash, "status": row["status"],
                             "model": safe_model, "result_sha256": result_hash,
                             "result_size_bytes": result_size}
    ev["models"] = sorted(set(models))
    ev["aggregate_result_sha256"] = aggregate.hexdigest()
    if status != "complete":
        findings.gap("batch_not_complete", "batch")
    elif ev["ok"] + ev["errors"] != len(order):
        findings.gap("batch_result_missing", "batch")
    if calls is not None and calls < ev["ok"] + ev["errors"]:
        findings.add("batch_calls_inconsistent", "batch")
    if focused_key is not None and ev["focused"] is None and status == "complete":
        findings.gap("batch_result_missing", "batch")
    return ev


# ---------------------------------------------------------------------------
# Worker checkpoint + job spec + event journal
# ---------------------------------------------------------------------------

def _read_checkpoint(checkpoint_dir, job_id, findings):
    if job_id is None:
        findings.gap("job_id_required", "checkpoint")
        return None
    if not _check_dir(checkpoint_dir, findings, "checkpoint"):
        return None
    root = Path(checkpoint_dir)
    key = checkpoint_key(job_id)
    cp_path = root / (key + ".json")
    job_path = root / (key + ".job.json")
    events_path = root / (key + ".events.jsonl")
    ev = {"sha256": None, "size_bytes": None, "status": None, "model": None,
          "prompt_sha256": None, "answer_sha256": None,
          "answer_size_bytes": None, "attempts": 0, "successful_attempts": 0,
          "steps": None, "job_spec_sha256": None, "events_sha256": None,
          "events_size_bytes": None, "events_lines": None}
    cp, digest, size = _read_json_file(cp_path, findings, "checkpoint")
    ev["sha256"], ev["size_bytes"] = digest, size
    if cp is not None:
        try:
            _validate_checkpoint(cp, cp_path, expected_job_id=job_id)
        except Exception:  # CheckpointError text may echo values; never surface it
            findings.add("checkpoint_corrupt", "checkpoint")
            cp = None
    if cp is not None:
        ev["status"] = cp.get("status")
        if ev["status"] != "done":
            findings.gap("checkpoint_not_terminal", "checkpoint")
        prompt_hash = cp.get("prompt_sha256")
        if isinstance(prompt_hash, str) and (
                _HEX16_RE.fullmatch(prompt_hash) or _HEX64_RE.fullmatch(prompt_hash)):
            ev["prompt_sha256"] = prompt_hash
        else:
            findings.gap("prompt_hash_missing", "job")
        model = cp.get("model")
        ev["model"] = _safe_text(model) if model is not None else None
        if model is not None and ev["model"] is None:
            findings.add("unsafe_model_text", "model")
        if ev["status"] == "done" and ev["model"] is None and model is None:
            findings.gap("model_missing", "model")
        ev["steps"] = cp.get("steps") if _is_int(cp.get("steps"), 0, 10 ** 9) else None
        created, updated = cp.get("created_at"), cp.get("updated_at")
        if (_is_number(created, 0, MAX_TIMESTAMP)
                and _is_number(updated, 0, MAX_TIMESTAMP) and updated < created):
            findings.add("checkpoint_timestamps_inconsistent", "checkpoint")
        tokens = cp.get("tokens")
        if isinstance(tokens, dict) and any(
                not _is_number(v, 0, MAX_TOKEN_VALUE) for v in tokens.values()):
            findings.add("checkpoint_corrupt", "checkpoint")
        attempts = cp.get("attempts") or []
        if not isinstance(attempts, list) or len(attempts) > MAX_ATTEMPTS:
            findings.add("checkpoint_corrupt", "checkpoint")
            attempts = []
        ev["attempts"] = len(attempts)
        for attempt in attempts:
            if not isinstance(attempt, dict):
                findings.add("checkpoint_corrupt", "checkpoint")
                continue
            if attempt.get("success") is True:
                ev["successful_attempts"] += 1
            a_model = attempt.get("model")
            if a_model is not None and _safe_text(a_model) is None:
                findings.add("unsafe_model_text", "model")
            seconds = attempt.get("seconds")
            if seconds is not None and not _is_number(seconds, 0, 7 * 86400.0):
                findings.add("checkpoint_corrupt", "checkpoint")
        if ev["status"] == "done" and attempts and ev["successful_attempts"] == 0:
            findings.add("checkpoint_no_successful_attempt", "checkpoint")
        answer_hash, answer_size = _text_fingerprint(cp.get("answer"))
        ev["answer_sha256"], ev["answer_size_bytes"] = answer_hash, answer_size
        if ev["status"] == "done" and answer_hash is None:
            findings.gap("result_missing", "result")
        record = cp.get("record")
        if ev["status"] == "done":
            if not isinstance(record, dict):
                findings.gap("checkpoint_record_missing", "checkpoint")
            else:
                if record.get("job_id") not in (None, job_id):
                    findings.add("checkpoint_record_mismatch", "checkpoint")
                if record.get("success") is not True:
                    findings.add("checkpoint_record_mismatch", "checkpoint")
                r_model = record.get("model")
                if (isinstance(r_model, str) and ev["model"] is not None
                        and _safe_text(r_model) != ev["model"]):
                    findings.add("model_mismatch", "model")
                r_prompt = record.get("prompt_sha256")
                if (isinstance(r_prompt, str) and ev["prompt_sha256"]
                        and not ev["prompt_sha256"].startswith(r_prompt)
                        and not r_prompt.startswith(ev["prompt_sha256"])):
                    findings.add("prompt_hash_mismatch", "job")
    # Job spec: prompt is hashed, never echoed; secret-bearing keys flagged.
    spec, spec_digest, _spec_size = _read_json_file(job_path, findings, "job")
    ev["job_spec_sha256"] = spec_digest
    if spec is None:
        if not any(f["link"] == "job" and f["code"] in
                   ("symlink_refused", "hardlink_refused", "not_regular_file",
                    "file_too_large", "corrupt_json") for f in findings.items):
            findings.gap("job_spec_missing", "job")
    elif not isinstance(spec, dict):
        findings.add("job_spec_corrupt", "job")
    else:
        if spec.get("job_id") not in (None, job_id):
            findings.add("job_spec_mismatch", "job")
        job = spec.get("job")
        if isinstance(job, dict):
            if job.get("id") not in (None, job_id):
                findings.add("job_spec_mismatch", "job")
            try:
                if sanitize_job_spec(job) != job:
                    findings.add("secret_keys_present", "job")
            except RecursionError:
                findings.add("job_spec_corrupt", "job")
        elif job is not None:
            findings.add("job_spec_corrupt", "job")
        prompt = spec.get("prompt")
        if isinstance(prompt, str):
            full = _sha256_text(prompt)
            ev["prompt_full_sha256"] = full
            ev["prompt_size_bytes"] = len(prompt.encode("utf-8", "surrogatepass"))
            if ev["prompt_sha256"] and not full.startswith(ev["prompt_sha256"]):
                findings.add("prompt_hash_mismatch", "job")
        else:
            findings.gap("prompt_missing", "job")
    # Event journal: hash/size/line count only; content never echoed.
    fd, _size = _open_regular(events_path, findings, "checkpoint",
                              max_bytes=MAX_EVENTS_BYTES)
    if fd is None:
        if not any(f["code"] in ("symlink_refused", "hardlink_refused",
                                 "not_regular_file", "file_too_large")
                   for f in findings.items):
            findings.gap("events_missing", "checkpoint")
    else:
        try:
            digest, size, lines = _hash_fd(fd, MAX_EVENTS_BYTES)
        except OSError:
            digest, size, lines = None, None, None
            findings.add("source_unreadable", "checkpoint")
        finally:
            os.close(fd)
        if digest is None and size is None:
            findings.add("file_too_large", "checkpoint")
        ev["events_sha256"] = digest
        ev["events_size_bytes"] = size
        ev["events_lines"] = lines
        if ev["status"] == "done" and size == 0:
            findings.gap("events_empty", "checkpoint")
    return ev


# ---------------------------------------------------------------------------
# Store / backup SQLite (immutable, read-only, pinned fd)
# ---------------------------------------------------------------------------

def _db_job_evidence(db_path, job_id, findings, link, *, require_core_tables):
    """Hash + integrity + job rows for one SQLite file. Writes nothing."""
    ev = {"sha256": None, "size_bytes": None, "usage_rows": 0,
          "successful_rows": 0, "models": [], "task_success": None,
          "request_hashes": 0}
    # A live WAL holds rows the main file does not; reading it would need a
    # writable -shm, so flag it unverified instead of writing anything.
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(db_path) + suffix)
        try:
            info = os.lstat(sidecar)
        except (OSError, ValueError, TypeError):
            continue
        if stat.S_ISLNK(info.st_mode):
            findings.add("symlink_refused", link)
        elif suffix == "-wal" and info.st_size > 0:
            findings.gap("wal_unverified", link)
    fd, _size = _open_regular(db_path, findings, link, max_bytes=MAX_DB_BYTES)
    if fd is None:
        return ev
    try:
        digest, size, _lines = _hash_fd(fd, MAX_DB_BYTES)
        if digest is None:
            findings.add("file_too_large", link)
            return ev
        ev["sha256"], ev["size_bytes"] = digest, size
        os.lseek(fd, 0, os.SEEK_SET)
        proc = f"/proc/self/fd/{fd}"
        if not os.path.exists(proc):
            findings.add(f"{link}_corrupt", link)
            return ev
        try:
            db = sqlite3.connect(f"file:{proc}?mode=ro&immutable=1", uri=True,
                                 timeout=5)
        except sqlite3.Error:
            findings.add(f"{link}_corrupt", link)
            return ev
        try:
            db.execute("PRAGMA query_only=ON")
            row = db.execute("PRAGMA integrity_check(1)").fetchone()
            if not row or row[0] != "ok":
                findings.add(f"{link}_corrupt", link)
                return ev
            tables = {r[0] for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            required = set(_backup.TABLES) if require_core_tables else set()
            required |= {"usage", "tasks", "task_requests"}
            if not required <= tables:
                findings.add(f"{link}_schema_missing", link)
                return ev
            columns = {r[1] for r in db.execute("PRAGMA table_info(usage)")}
            if not {"model", "ts", "success", "task_id"} <= columns:
                findings.add(f"{link}_schema_missing", link)
                return ev
            if job_id is None:
                return ev
            rows = db.execute(
                "SELECT model, ts, success FROM usage WHERE task_id=? "
                "ORDER BY id LIMIT ?", (job_id, MAX_USAGE_ROWS + 1)).fetchall()
            if len(rows) > MAX_USAGE_ROWS:
                findings.add(f"{link}_row_corrupt", link)
                rows = rows[:MAX_USAGE_ROWS]
            ev["usage_rows"] = len(rows)
            models = []
            for model, ts, success in rows:
                if (not _is_number(ts, 0, MAX_TIMESTAMP)
                        or success not in (0, 1)
                        or not isinstance(model, str)):
                    findings.add(f"{link}_row_corrupt", link)
                    continue
                if success == 1:
                    ev["successful_rows"] += 1
                    safe = _safe_text(model)
                    if safe is None:
                        findings.add("unsafe_model_text", "model")
                    else:
                        models.append(safe)
            ev["models"] = sorted(set(models))
            if ev["usage_rows"] == 0:
                findings.gap(f"{link}_job_missing", link)
            elif ev["successful_rows"] == 0:
                findings.gap(f"{link}_no_success", link)
            task = db.execute(
                "SELECT success FROM tasks WHERE task_id=?", (job_id,)).fetchone()
            if task is not None:
                if task[0] in (0, 1):
                    ev["task_success"] = bool(task[0])
                    if task[0] == 0 and ev["successful_rows"]:
                        findings.add(f"{link}_task_mismatch", link)
                else:
                    findings.add(f"{link}_row_corrupt", link)
            hashes = db.execute(
                "SELECT req_hash FROM task_requests WHERE task_id=? LIMIT ?",
                (job_id, MAX_USAGE_ROWS + 1)).fetchall()
            ev["request_hashes"] = len(hashes)
            if any(not isinstance(h[0], str) or not _HEX24_RE.fullmatch(h[0])
                   for h in hashes):
                findings.add(f"{link}_row_corrupt", link)
            return ev
        except sqlite3.Error:
            findings.add(f"{link}_corrupt", link)
            return ev
        finally:
            db.close()
    except OSError:
        findings.add("source_unreadable", link)
        return ev
    finally:
        os.close(fd)


def _read_backup(snapshot, job_id, findings):
    if not _check_dir(snapshot, findings, "backup"):
        return None
    root = Path(snapshot)
    ev = {"members": {}, "db": None}
    sums_fd, _ = _open_regular(root / "SHA256SUMS", findings, "backup",
                               max_bytes=MAX_CONFIG_BYTES)
    expected = {}
    if sums_fd is None:
        findings.gap("backup_manifest_missing", "backup")
    else:
        try:
            data = _read_fd(sums_fd, MAX_CONFIG_BYTES)
        except OSError:
            data = None
            findings.add("source_unreadable", "backup")
        finally:
            os.close(sums_fd)
        if data is None:
            findings.add("file_too_large", "backup")
        else:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                text = ""
                findings.add("backup_manifest_corrupt", "backup")
            for line in text.splitlines():
                digest, sep, name = line.partition("  ")
                if (not sep or not _HEX64_RE.fullmatch(digest)
                        or name not in ("megacook.sqlite3", "config.toml")
                        or name in expected):
                    findings.add("backup_manifest_corrupt", "backup")
                    continue
                expected[name] = digest
            if set(expected) != {"megacook.sqlite3", "config.toml"}:
                findings.add("backup_manifest_corrupt", "backup")
    for name, cap in (("megacook.sqlite3", MAX_DB_BYTES),
                      ("config.toml", MAX_CONFIG_BYTES)):
        fd, _ = _open_regular(root / name, findings, "backup", max_bytes=cap)
        if fd is None:
            findings.gap("backup_member_missing", "backup")
            continue
        try:
            digest, size, _lines = _hash_fd(fd, cap)
        except OSError:
            digest, size = None, None
            findings.add("source_unreadable", "backup")
        finally:
            os.close(fd)
        if digest is None:
            findings.add("file_too_large", "backup")
            continue
        ev["members"][name] = {"sha256": digest, "size_bytes": size}
        if name in expected and expected[name] != digest:
            findings.add("backup_hash_mismatch", "backup")
    if "megacook.sqlite3" in ev["members"]:
        ev["db"] = _db_job_evidence(root / "megacook.sqlite3", job_id,
                                    findings, "backup",
                                    require_core_tables=True)
    return ev


# ---------------------------------------------------------------------------
# Chain assembly
# ---------------------------------------------------------------------------

def _models_compatible(models):
    """Models agree if equal or one is the provider-qualified form of another."""
    unique = sorted(set(models))
    for i, a in enumerate(unique):
        for b in unique[i + 1:]:
            if a != b and not a.endswith("/" + b) and not b.endswith("/" + a):
                return False
    return True


def verify_provenance_chain(job_id=None, *, batch_state_dir=None,
                            checkpoint_dir=None, store_db=None,
                            backup_snapshot=None,
                            expected_result_sha256=None,
                            expected_chain_sha256=None) -> dict:
    """Verify provenance across the supplied artifacts; see module docstring.

    Returns a JSON-serialisable report.  Corrupt, missing or hostile inputs
    are reported as findings with ``trusted=False``; this function does not
    raise for bad artifacts and writes nothing.
    """
    findings = _Findings()
    if job_id is not None and not isinstance(job_id, str):
        findings.add("job_id_invalid", "job")
        job_id = None
    if isinstance(job_id, str):
        try:
            job_id.encode("utf-8")
            valid_id = bool(job_id) and len(job_id) <= 4096 and "\0" not in job_id
        except UnicodeEncodeError:  # lone surrogates cannot name a checkpoint
            valid_id = False
        if not valid_id:
            findings.add("job_id_invalid", "job")
            job_id = None
    cleaned = {}
    for name, value in (("batch_state_dir", batch_state_dir),
                        ("checkpoint_dir", checkpoint_dir),
                        ("store_db", store_db),
                        ("backup_snapshot", backup_snapshot)):
        if value is None or isinstance(value, (str, os.PathLike)):
            cleaned[name] = value
        else:
            findings.add("source_invalid", "job")
            cleaned[name] = None
    batch_state_dir = cleaned["batch_state_dir"]
    checkpoint_dir = cleaned["checkpoint_dir"]
    store_db = cleaned["store_db"]
    backup_snapshot = cleaned["backup_snapshot"]
    for label, value in (("result", expected_result_sha256),
                         ("chain", expected_chain_sha256)):
        if value is not None and not (isinstance(value, str)
                                      and _HEX64_RE.fullmatch(value)):
            findings.add(f"{label}_anchor_invalid", label)
    sources = [batch_state_dir, checkpoint_dir, store_db, backup_snapshot]
    if all(s is None for s in sources):
        findings.gap("no_sources", "job")

    batch_ev = (_read_batch(batch_state_dir, job_id, findings)
                if batch_state_dir is not None else None)
    cp_ev = (_read_checkpoint(checkpoint_dir, job_id, findings)
             if checkpoint_dir is not None else None)
    store_ev = (_db_job_evidence(store_db, job_id, findings, "store",
                                 require_core_tables=False)
                if store_db is not None else None)
    if store_db is not None and job_id is None:
        findings.gap("job_id_required", "store")
    backup_ev = (_read_backup(backup_snapshot, job_id, findings)
                 if backup_snapshot is not None else None)
    if backup_snapshot is not None and job_id is None:
        findings.gap("job_id_required", "backup")

    # Reconcile models across every source that names one.
    model_candidates = []
    if cp_ev and cp_ev["model"]:
        model_candidates.append(cp_ev["model"])
    if batch_ev:
        if batch_ev["focused"] and batch_ev["focused"]["model"]:
            model_candidates.append(batch_ev["focused"]["model"])
        elif job_id is None:
            model_candidates.extend(batch_ev["models"])
    for ev in (store_ev, (backup_ev or {}).get("db")):
        if ev:
            model_candidates.extend(ev["models"])
    model = None
    if model_candidates:
        if _models_compatible(model_candidates):
            model = max(model_candidates, key=len)
        else:
            findings.add("model_mismatch", "model")
    elif batch_ev or cp_ev:
        findings.gap("model_missing", "model")

    # Reconcile results: checkpoint answer vs focused batch result.
    result_hash = result_size = None
    result_sources = []
    if cp_ev and cp_ev["answer_sha256"]:
        result_sources.append((cp_ev["answer_sha256"], cp_ev["answer_size_bytes"]))
    if batch_ev and batch_ev["focused"] and batch_ev["focused"]["result_sha256"]:
        result_sources.append((batch_ev["focused"]["result_sha256"],
                               batch_ev["focused"]["result_size_bytes"]))
    if result_sources:
        if len({h for h, _s in result_sources}) > 1:
            findings.add("result_mismatch", "result")
        result_hash, result_size = result_sources[0]
    elif batch_ev and job_id is None and batch_ev["aggregate_result_sha256"]:
        result_hash = batch_ev["aggregate_result_sha256"]
        result_size = None
    if result_hash is None and any(s is not None for s in sources):
        findings.gap("result_missing", "result")
    if batch_ev and job_id is None and batch_ev["errors"]:
        # An unfocused aggregate containing failed records is a faithful
        # record, but not a trusted successful result.
        findings.gap("batch_has_errors", "batch")
    if (isinstance(expected_result_sha256, str)
            and _HEX64_RE.fullmatch(expected_result_sha256)
            and result_hash is not None
            and expected_result_sha256 != result_hash):
        findings.add("result_anchor_mismatch", "result")

    # Build the hash chain over safe evidence only.
    links = []

    def add_link(kind, status, detail, size_bytes=None):
        digest = _sha256_bytes(_canonical({"kind": kind, "detail": detail}))
        prev = links[-1]["link_sha256"] if links else _ZERO
        link_hash = _sha256_bytes(_canonical(
            {"prev": prev, "kind": kind, "sha256": digest}))
        links.append({"kind": kind, "status": status, "sha256": digest,
                      "size_bytes": size_bytes, "prev_sha256": prev,
                      "link_sha256": link_hash, "detail": detail})

    job_detail = {
        "job_id_sha256": _sha256_text(job_id) if job_id else None,
        "prompt_sha256": (cp_ev or {}).get("prompt_full_sha256")
                         or (cp_ev or {}).get("prompt_sha256"),
        "prompt_size_bytes": (cp_ev or {}).get("prompt_size_bytes"),
        "job_spec_sha256": (cp_ev or {}).get("job_spec_sha256"),
        "batch_identity_hashes": (batch_ev or {}).get("identity_hashes") or {},
        "batch_record_sha256": ((batch_ev or {}).get("focused") or {}).get(
            "record_sha256"),
    }
    add_link("job", "present" if (cp_ev or batch_ev or job_id) else "missing",
             job_detail, job_detail["prompt_size_bytes"])
    add_link("model", "present" if model else "missing",
             {"model": model, "candidates": sorted(set(model_candidates))})
    if cp_ev is not None:
        add_link("checkpoint", cp_ev["status"] or "corrupt", {
            "checkpoint_sha256": cp_ev["sha256"],
            "events_sha256": cp_ev["events_sha256"],
            "events_lines": cp_ev["events_lines"],
            "attempts": cp_ev["attempts"],
            "successful_attempts": cp_ev["successful_attempts"],
            "steps": cp_ev["steps"],
        }, cp_ev["size_bytes"])
    if batch_ev is not None:
        add_link("batch", batch_ev["status"] or "corrupt", {
            "manifest_sha256": batch_ev["sha256"], "kind": batch_ev["kind"],
            "records": batch_ev["records"], "ok": batch_ev["ok"],
            "errors": batch_ev["errors"],
            "aggregate_result_sha256": batch_ev["aggregate_result_sha256"],
        }, batch_ev["size_bytes"])
    add_link("result", "present" if result_hash else "missing",
             {"result_sha256": result_hash}, result_size)
    if store_ev is not None:
        add_link("store", "present" if store_ev["sha256"] else "corrupt", {
            "db_sha256": store_ev["sha256"],
            "usage_rows": store_ev["usage_rows"],
            "successful_rows": store_ev["successful_rows"],
            "task_success": store_ev["task_success"],
            "request_hashes": store_ev["request_hashes"],
        }, store_ev["size_bytes"])
    if backup_ev is not None:
        db_ev = backup_ev.get("db") or {}
        add_link("backup", "present" if backup_ev["members"] else "corrupt", {
            "members": backup_ev["members"],
            "usage_rows": db_ev.get("usage_rows"),
            "successful_rows": db_ev.get("successful_rows"),
        }, (backup_ev["members"].get("megacook.sqlite3") or {}).get("size_bytes"))

    chain_hash = links[-1]["link_sha256"]
    anchored = expected_chain_sha256 is not None
    if (isinstance(expected_chain_sha256, str)
            and _HEX64_RE.fullmatch(expected_chain_sha256)
            and expected_chain_sha256 != chain_hash):
        findings.add("chain_anchor_mismatch", "chain")

    has_error = any(f["severity"] == "error" for f in findings.items)
    trusted = not findings.items and result_hash is not None and model is not None
    status = "trusted" if trusted else ("untrusted" if has_error else "incomplete")
    return {
        "trusted": trusted,
        "status": status,
        "job_id": _safe_text(job_id) if job_id else None,
        "job_id_sha256": _sha256_text(job_id) if job_id else None,
        "model": model,
        "result_sha256": result_hash,
        "result_size_bytes": result_size,
        "chain_sha256": chain_hash,
        "anchored": anchored,
        "links": links,
        "findings": findings.items,
        "counts": {
            "links": len(links),
            "findings": len(findings.items),
            "batch_records": (batch_ev or {}).get("records", 0),
            "batch_ok": (batch_ev or {}).get("ok", 0),
            "batch_errors": (batch_ev or {}).get("errors", 0),
            "checkpoint_attempts": (cp_ev or {}).get("attempts", 0),
            "store_usage_rows": (store_ev or {}).get("usage_rows", 0),
            "backup_usage_rows": ((backup_ev or {}).get("db") or {}).get(
                "usage_rows", 0),
        },
    }
