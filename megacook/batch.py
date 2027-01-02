"""Resumable batch and document processing through the loopback router.

``megacook batch`` runs many small model calls (one per JSONL record, or a
map/reduce over document chunks) with progress persisted after every record,
so a crash or free-quota exhaustion can be resumed without redoing finished
work.  All model calls go to the local megacook router over literal loopback
HTTP; the router keeps enforcing the kill switch, the £0/free-model wall,
privacy and approval checks.  Nothing here sends results anywhere else.

Safety properties:

- templates use ``{field}`` placeholders only -- no attribute access, no
  format specs, no code evaluation;
- checkpoints live in a private (0700) state directory with 0600 files, are
  written atomically, and a lock file stops two processes running one batch;
- resume refuses a changed input/template/document unless ``--new-batch``
  explicitly starts over;
- symlinks are never followed out of a document input directory, input files
  are never overwritten, and an existing output symlink is never written
  through;
- prompts and upstream error bodies never appear in error messages;
- finished JSONL results can be exported to Markdown/CSV for humans
  (``export_batch_results`` / ``python -m megacook.batch export ...``):
  streamed with bounded line/row limits, format-escaped, private (0600),
  and never written through a symlink or over an existing file unless
  overwrite is explicit.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from .private_fs import atomic_write_text, open_private_lock

MANIFEST_NAME = "manifest.json"
# A checkpoint holds every finished result, so the cap is generous; it exists
# so a huge planted/corrupt manifest is refused instead of being read whole
# into memory by status/cancel/resume before any validation (#303).
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
CANCEL_NAME = "cancel"
LOCK_NAME = "lock"
DEFAULT_MAX_CALLS = 1000
DEFAULT_CONCURRENCY = 4
DEFAULT_MAX_WAIT_SECONDS = 3600.0
DEFAULT_CHUNK_CHARS = 6000
DEFAULT_REDUCE_GROUP = 4
# Queue bounds (#371): generous caps so a huge/malformed input or config
# fails closed with BatchError instead of exhausting memory, threads or
# quota.  All are far above the defaults (1,000 max calls, 6,000-char
# chunks, concurrency 4, 1h quota wait).
MAX_INPUT_BYTES = 64 * 1024 * 1024
MAX_TEMPLATE_BYTES = 1024 * 1024
MAX_DOCUMENT_BYTES = 64 * 1024 * 1024
MAX_DOCUMENT_FILES = 10_000
MAX_RECORDS = 100_000
MAX_CHUNKS = 100_000
MAX_QUEUE_STEPS = 100_000
MAX_RECORD_LINE_CHARS = 1024 * 1024
MAX_ID_CHARS = 512
MAX_PROMPT_CHARS = 2_000_000
MAX_CONCURRENCY = 64
MAX_CALLS_CAP = 1_000_000
MAX_WAIT_SECONDS = 7 * 24 * 3600.0
MAX_TIMEOUT_SECONDS = 3600.0
MAX_CHUNK_CHARS = 1_000_000
MAX_REDUCE_GROUP = 256
MAX_REPLY_BYTES = 4 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 64 * 1024
MAX_RECORD_DEPTH = 100
DOCUMENT_TASKS = ("summarise", "extract", "translate")
DOCUMENT_SUFFIXES = {".txt", ".md", ".markdown"}
_QUOTA_CODES = ("free_lanes_exhausted", "free_lanes_exhausted_queued",
                "rate_limit", "rate_limited", "quota_exhausted")


class BatchError(RuntimeError):
    """A batch cannot start or continue; the message never contains prompts."""


class BatchCallError(RuntimeError):
    """One router call failed.  Carries only status/code/Retry-After."""

    def __init__(self, status=None, code=None, retry_after=None):
        self.status = status
        self.code = code
        self.retry_after = retry_after
        label = f"router HTTP {status}" if status else "router unreachable"
        if code:
            label += f" ({code})"
        super().__init__(label)

    @property
    def is_kill_switch(self):
        return self.code == "kill_switch"

    @property
    def is_quota(self):
        return self.status == 429 or (self.code or "") in _QUOTA_CODES


def _bounded_int(value, name, lo, hi) -> int:
    """Operator count config: a real integer in [lo, hi], else BatchError.

    Bool/string/NaN/inf/non-integral values fail closed instead of crashing
    int() or silently unbounding the queue.  Integral floats (4.0) keep
    working, as they did through int().
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BatchError(f"{name} must be an integer between {lo} and {hi}")
    if isinstance(value, float) and (not math.isfinite(value)
                                     or value != int(value)):
        raise BatchError(f"{name} must be an integer between {lo} and {hi}")
    value = int(value)
    if not lo <= value <= hi:
        raise BatchError(f"{name} must be an integer between {lo} and {hi}")
    return value


def _bounded_seconds(value, name, lo, hi) -> float:
    """Operator duration config: finite seconds in [lo, hi], else BatchError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BatchError(f"{name} must be a number of seconds between {lo} and {hi}")
    value = float(value)
    if not math.isfinite(value) or not lo <= value <= hi:
        raise BatchError(f"{name} must be a number of seconds between {lo} and {hi}")
    return value


def _read_bounded(path: Path, cap: int, label: str) -> bytes:
    """Read at most cap+1 bytes; refuse a file larger than cap.

    The +1 byte (rather than a stat size check alone) also catches a file
    that grows between stat and read.
    """
    try:
        with open(path, "rb") as handle:
            data = handle.read(cap + 1)
    except OSError:
        raise BatchError(f"{label} {path} cannot be read") from None
    if len(data) > cap:
        raise BatchError(f"{label} {path} is too large (over {cap} bytes); refusing")
    return data


# ---------------------------------------------------------------------------
# Loopback router client
# ---------------------------------------------------------------------------

def validate_router_url(url: str) -> str:
    """Only literal loopback HTTP URLs: no hostnames, no proxy, no TLS games."""
    parts = urllib.parse.urlsplit(url or "")
    if parts.scheme != "http" or parts.hostname not in ("127.0.0.1", "::1"):
        raise BatchError("router URL must be literal loopback http://127.0.0.1:<port> "
                         "(or http://[::1]:<port>)")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise BatchError("router URL must not carry credentials, query or fragment")
    if parts.path not in ("", "/"):
        raise BatchError("router URL must not carry a path")
    try:
        port = parts.port
    except ValueError:
        raise BatchError("router URL has an invalid port") from None
    if not port:
        raise BatchError("router URL must name a port")
    host = "[::1]" if parts.hostname == "::1" else "127.0.0.1"
    return f"http://{host}:{port}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise BatchCallError(status=code, code="redirect_refused")


def _parse_retry_after(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        try:
            when = parsedate_to_datetime(str(value))
        except (TypeError, ValueError):
            return None
        if when is None:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(seconds):
        return None
    # A provider hint can never extend a wait past the bounded deadline.
    return min(MAX_WAIT_SECONDS, max(0.0, seconds))


class RouterBatchClient:
    """Callable ``(prompt, task_id) -> (text, model)`` via the local router."""

    def __init__(self, base_url="http://127.0.0.1:8787", model="auto", timeout=120.0):
        self.base_url = validate_router_url(base_url)
        self.model = model or "auto"
        timeout = _bounded_seconds(timeout, "timeout", 0.0, MAX_TIMEOUT_SECONDS)
        if timeout <= 0:
            raise BatchError("timeout must be a positive number of seconds")
        self.timeout = timeout
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect())

    def __call__(self, prompt, task_id):
        payload = {"model": self.model,
                   "messages": [{"role": "user", "content": prompt}]}
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json",
                     "X-Megacook-Task": "batch",
                     "X-Megacook-Task-Id": str(task_id)[:200]})
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read(MAX_REPLY_BYTES + 1)
                header_model = resp.headers.get("X-Megacook-Model")
            if len(raw) > MAX_REPLY_BYTES:
                raise BatchCallError(code="reply_too_large")
        except urllib.error.HTTPError as e:
            code = None
            retry_after = _parse_retry_after(e.headers.get("Retry-After") if e.headers else None)
            try:
                body = json.loads(
                    e.read(MAX_ERROR_BODY_BYTES).decode("utf-8", "replace") or "{}")
                err = body.get("error") if isinstance(body, dict) else None
                if isinstance(err, dict) and isinstance(err.get("code"), str):
                    code = err["code"][:80]
                if retry_after is None and isinstance(body, dict):
                    retry_after = _parse_retry_after(body.get("retry_after"))
            except (ValueError, OSError):
                pass  # never surface the upstream body: it may echo the prompt
            raise BatchCallError(status=e.code, code=code,
                                 retry_after=retry_after) from None
        except BatchCallError:
            raise
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise BatchCallError(code=type(e).__name__) from None
        try:
            data = json.loads(raw)
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise BatchCallError(code="unreadable_reply") from None
        if not isinstance(content, str) or not content.strip():
            raise BatchCallError(code="empty_reply")
        if len(content) > MAX_PROMPT_CHARS:
            raise BatchCallError(code="reply_too_large")
        model = data.get("model") if isinstance(data, dict) else None
        return content, (model if isinstance(model, str) and model else header_model or self.model)


# ---------------------------------------------------------------------------
# Templates and input records
# ---------------------------------------------------------------------------

_FIELD_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def template_fields(template: str) -> list:
    """Named fields in order; ``{{``/``}}`` are literal braces."""
    stripped = template.replace("{{", "").replace("}}", "")
    fields = []
    seen = set()
    for name in _FIELD_RE.findall(stripped):
        if name not in seen:
            seen.add(name)
            fields.append(name)
    residue = _FIELD_RE.sub("", stripped)
    if "{" in residue or "}" in residue:
        raise BatchError("template has an unsupported placeholder; use {field} "
                         "with a plain field name, or {{ }} for literal braces")
    return fields


def render_template(template: str, record: dict, record_id) -> str:
    fields = template_fields(template)
    missing = [f for f in fields if f not in record]
    if missing:
        raise BatchError(f"record {record_id!r} is missing template field(s): "
                         + ", ".join(missing))

    def value(name):
        v = record[name]
        if isinstance(v, str):
            return v
        try:
            return json.dumps(v, ensure_ascii=False, sort_keys=True,
                              allow_nan=False)
        except (ValueError, RecursionError):
            raise BatchError(
                f"record {record_id!r} field {name!r} is not plain JSON data") from None

    out = []
    total = 0

    def emit(piece):
        nonlocal total
        total += len(piece)
        if total > MAX_PROMPT_CHARS:
            raise BatchError(
                f"rendered prompt for record {record_id!r} is too large "
                f"(over {MAX_PROMPT_CHARS} chars); refusing")
        out.append(piece)

    i = 0
    while i < len(template):
        if template.startswith("{{", i):
            emit("{"); i += 2
        elif template.startswith("}}", i):
            emit("}"); i += 2
        elif template[i] == "{":
            m = _FIELD_RE.match(template, i)
            emit(value(m.group(1))); i = m.end()
        else:
            emit(template[i]); i += 1
    return "".join(out)


def _record_key(record_id) -> str:
    return json.dumps(record_id, ensure_ascii=False, sort_keys=True)


def _json_too_deep(line: str) -> bool:
    """Bracket depth outside strings; deep nesting must fail closed, not
    depend on the JSON scanner's recursion behaviour."""
    depth = 0
    in_string = False
    escaped = False
    for char in line:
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
            if depth > MAX_RECORD_DEPTH:
                return True
        elif char in "]}":
            depth -= 1
    return False


def _reject_json_constant(name):
    # Strict JSON: NaN/Infinity are not JSON and must not reach a prompt.
    raise ValueError(f"non-finite JSON constant {name}")


def parse_records(text: str) -> list:
    if not isinstance(text, str):
        raise BatchError("input must be UTF-8 JSONL text")
    if len(text) > MAX_INPUT_BYTES:
        raise BatchError(f"input is too large (over {MAX_INPUT_BYTES} chars); refusing")
    records = []
    seen = set()
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        if len(line) > MAX_RECORD_LINE_CHARS:
            raise BatchError(f"input line {lineno} is too long "
                             f"(over {MAX_RECORD_LINE_CHARS} chars); refusing")
        if len(records) >= MAX_RECORDS:
            raise BatchError(f"input has too many records "
                             f"(over {MAX_RECORDS}); refusing")
        if _json_too_deep(line):
            raise BatchError(f"input line {lineno} is nested too deeply "
                             f"(over {MAX_RECORD_DEPTH} levels); refusing")
        try:
            obj = json.loads(line, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            raise BatchError(f"input line {lineno} is not valid JSON") from None
        if not isinstance(obj, dict):
            raise BatchError(f"input line {lineno} is not a JSON object")
        rid = obj.get("id")
        if isinstance(rid, bool) or not isinstance(rid, (str, int)) or rid == "":
            raise BatchError(f"input line {lineno} has no stable string/integer 'id'")
        if len(str(rid)) > MAX_ID_CHARS:
            raise BatchError(f"input line {lineno} has an 'id' that is too long "
                             f"(over {MAX_ID_CHARS} chars); refusing")
        key = _record_key(rid)
        if key in seen:
            raise BatchError(f"duplicate record id {rid!r} at input line {lineno}")
        seen.add(key)
        records.append(obj)
    if not records:
        raise BatchError("input contains no records")
    return records


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Checkpoint state
# ---------------------------------------------------------------------------

def default_state_dir(out_path) -> Path:
    out = Path(out_path)
    return out.parent / (out.name + ".megacook-batch")


def _ensure_private_dir(path: Path) -> Path:
    if path.is_symlink():
        raise BatchError(f"batch state directory {path} is a symlink; refusing")
    path.mkdir(parents=True, exist_ok=True)
    if not path.is_dir():
        raise BatchError(f"batch state path {path} is not a directory")
    os.chmod(path, 0o700)
    return path


def _check_output_path(out: Path, protected: list) -> None:
    if out.is_symlink():
        raise BatchError(f"output {out} is an existing symlink; refusing to write through it")
    resolved = out.resolve()
    for other in protected:
        if other is not None and resolved == Path(other).resolve():
            raise BatchError(f"output {out} would overwrite an input file; refusing")
    if out.exists() and out.is_dir():
        raise BatchError(f"output {out} is a directory")


def _write_manifest(state_dir: Path, manifest: dict) -> None:
    atomic_write_text(state_dir / MANIFEST_NAME,
                      json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n")


def _is_nonneg_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _utf8_clean(obj) -> bool:
    """Reject lone surrogates (which json.dumps writes but UTF-8 cannot encode)."""
    if isinstance(obj, str):
        try:
            obj.encode("utf-8")
        except UnicodeEncodeError:
            return False
    elif isinstance(obj, dict):
        return all(_utf8_clean(k) and _utf8_clean(v) for k, v in obj.items())
    elif isinstance(obj, list):
        return all(_utf8_clean(v) for v in obj)
    return True


def _strict_json_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def _reject_constant(value):
    raise ValueError("non-finite constant")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        # 1e999 overflows to inf; loaded, it rewrites as literal
        # Infinity and the checkpoint then refuses itself as corrupt.
        raise ValueError("non-finite number")
    return value


def _validate_manifest(manifest: dict, state_dir: Path) -> dict:
    """Fail closed on a corrupt checkpoint instead of crashing consumers.

    Only the fields consumers rely on are checked, and only when present
    (missing fields keep their long-standing defaults), so every manifest
    the writer emits -- and minimal hand-written ones -- still load.  The
    error names the field but never echoes its value.
    """
    def corrupt(field):
        raise BatchError(f"batch checkpoint in {state_dir} is unreadable/corrupt: "
                         f"{field} has an unexpected shape")

    try:
        utf8_clean = _utf8_clean(manifest)
    except RecursionError:
        utf8_clean = False
    if not utf8_clean:
        corrupt("string encoding")
    if "results" in manifest:
        results = manifest["results"]
        if not isinstance(results, dict):
            corrupt("results")
        for row in results.values():
            if not isinstance(row, dict) or row.get("status") not in ("ok", "error"):
                corrupt("results row")
            for field in ("model", "result", "error"):
                if field in row and row[field] is not None \
                        and not isinstance(row[field], str):
                    corrupt(f"results row {field}")
            status = row["status"]
            required = "result" if status == "ok" else "error"
            if not isinstance(row.get(required), str):
                corrupt(f"results row {required}")
    if "order" in manifest and (not isinstance(manifest["order"], list)
                                or not all(isinstance(k, str)
                                           for k in manifest["order"])):
        corrupt("order")
    for field in ("calls_made", "max_calls", "chunk_chars", "reduce_group",
                  "estimated_calls", "skipped_symlinks"):
        if field in manifest and not _is_nonneg_int(manifest[field]):
            corrupt(field)
    for field, minimum in (("max_calls", 1), ("chunk_chars", 1),
                           ("reduce_group", 2)):
        if field in manifest and manifest[field] < minimum:
            corrupt(field)
    for field in ("kind", "status", "pause_reason", "out", "input",
                  "prompt_file", "source", "task", "batch_id", "created_at",
                  "input_hash", "template_hash", "document_hash"):
        if field in manifest and not isinstance(manifest[field], str):
            corrupt(field)
    if manifest.get("target_language") is not None \
            and not isinstance(manifest["target_language"], str):
        corrupt("target_language")
    # Resume-identity paths: a NUL byte crashes resume with raw
    # ValueError (embedded null byte); result strings stay exempt.
    for field in ("out", "input", "prompt_file", "source"):
        if isinstance(manifest.get(field), str) and "\x00" in manifest[field]:
            corrupt(field)
    return manifest


def load_manifest(state_dir) -> dict:
    state_dir = Path(state_dir)
    path = state_dir / MANIFEST_NAME
    if path.is_symlink() or not path.is_file():
        raise BatchError(f"no batch checkpoint found in {state_dir}")
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES:
            raise BatchError(f"batch checkpoint in {state_dir} is unreadable/corrupt: "
                             f"manifest exceeds {MAX_MANIFEST_BYTES} bytes")
        manifest = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_json_pairs,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except BatchError:
        raise
    except (OSError, ValueError, UnicodeError, RecursionError):
        raise BatchError(f"batch checkpoint in {state_dir} is unreadable/corrupt") from None
    if not isinstance(manifest, dict) \
            or not _is_nonneg_int(manifest.get("version")) \
            or manifest["version"] != 1:
        raise BatchError(f"batch checkpoint in {state_dir} has an unknown format")
    return _validate_manifest(manifest, state_dir)


def _acquire_lock(state_dir: Path):
    if (state_dir / LOCK_NAME).is_symlink():
        raise BatchError("batch lock file is a symlink; refusing")
    handle = open_private_lock(state_dir / LOCK_NAME)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise BatchError("another process is already running this batch") from None
    return handle


def cancel_batch(state_dir) -> dict:
    state_dir = Path(state_dir)
    manifest = load_manifest(state_dir)
    _ensure_private_dir(state_dir)
    atomic_write_text(state_dir / CANCEL_NAME, "cancel\n")
    return batch_status(state_dir, manifest=manifest)


def batch_status(state_dir, manifest=None) -> dict:
    state_dir = Path(state_dir)
    manifest = manifest if manifest is not None else load_manifest(state_dir)
    results = manifest.get("results") or {}
    counts = {"ok": 0, "error": 0}
    for row in results.values():
        if isinstance(row, dict) and row.get("status") in counts:
            counts[row["status"]] += 1
    total = len(manifest.get("order") or [])
    done = counts["ok"] + counts["error"]
    status = manifest.get("status", "unknown")
    if (state_dir / CANCEL_NAME).exists() and status not in ("complete",):
        status = "cancelled"
    return {"kind": manifest.get("kind"), "status": status, "total": total,
            "completed": counts["ok"], "errors": counts["error"],
            "pending": max(0, total - done), "calls_made": manifest.get("calls_made", 0),
            "max_calls": manifest.get("max_calls"), "out": manifest.get("out"),
            "state_dir": str(state_dir)}


# ---------------------------------------------------------------------------
# Core runner: bounded concurrency, per-record persistence, quota waits
# ---------------------------------------------------------------------------

def _validate_runner_config(concurrency, max_calls, max_wait_seconds):
    """Fail closed on bad config before any checkpoint/state side effect."""
    _bounded_int(concurrency, "concurrency", 1, MAX_CONCURRENCY)
    if max_calls is not None:
        _bounded_int(max_calls, "max_calls", 0, MAX_CALLS_CAP)
    _bounded_seconds(max_wait_seconds, "max_wait_seconds", 0.0, MAX_WAIT_SECONDS)


class _Runner:
    def __init__(self, state_dir, manifest, client, *, concurrency, max_calls,
                 max_wait_seconds, kill_switch_check=None, sleep=time.sleep,
                 clock=time.monotonic):
        self.state_dir = state_dir
        self.manifest = manifest
        self.client = client
        self.concurrency = _bounded_int(concurrency, "concurrency",
                                        1, MAX_CONCURRENCY)
        self.max_calls = _bounded_int(max_calls, "max_calls", 0, MAX_CALLS_CAP)
        self.max_wait = _bounded_seconds(max_wait_seconds, "max_wait_seconds",
                                         0.0, MAX_WAIT_SECONDS)
        self.kill_switch_check = kill_switch_check or (lambda: False)
        self.sleep = sleep
        self.clock = clock
        self.deadline = clock() + self.max_wait
        self.pause_reason = None

    def _persist(self):
        self.manifest["max_calls"] = self.max_calls
        _write_manifest(self.state_dir, self.manifest)

    def _cancelled(self):
        return (self.state_dir / CANCEL_NAME).exists()

    def _wait(self, seconds) -> bool:
        """Sleep in slices so cancel/kill-switch interrupt a quota wait."""
        end = min(self.clock() + max(0.0, seconds), self.deadline)
        while True:
            if self._cancelled():
                self.pause_reason = "cancelled"
                return False
            if self.kill_switch_check():
                self.pause_reason = "kill_switch"
                return False
            remaining = end - self.clock()
            if remaining <= 0:
                return self.clock() < self.deadline or seconds <= 0
            self.sleep(min(remaining, 0.25))

    def run_steps(self, steps) -> str:
        """Run ``[(key, prompt)]``; returns complete/paused/cancelled.

        Completed steps are skipped.  Results land in manifest['results'].
        """
        steps = list(steps)
        if len(steps) > MAX_QUEUE_STEPS:
            raise BatchError(f"batch queue is too large "
                             f"(over {MAX_QUEUE_STEPS} steps); refusing")
        seen_keys = set()
        for key, prompt in steps:
            if key in seen_keys:
                raise BatchError(f"duplicate batch step key {key!r}; refusing")
            seen_keys.add(key)
            if not isinstance(prompt, str) or len(prompt) > MAX_PROMPT_CHARS:
                raise BatchError(
                    f"batch prompt for step {key!r} is too large "
                    f"(over {MAX_PROMPT_CHARS} chars); refusing")
        results = self.manifest.setdefault("results", {})
        if not isinstance(results, dict):
            raise BatchError("batch checkpoint results are corrupt; refusing")
        calls_made = self.manifest.get("calls_made", 0)
        if isinstance(calls_made, bool) or not isinstance(calls_made, int) \
                or calls_made < 0:
            raise BatchError("batch checkpoint call count is corrupt; refusing")
        pending = [(k, p) for k, p in steps if k not in results]
        retry_at = {}   # key -> earliest retry time (quota)
        prompts = dict(steps)
        in_flight = {}
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            while pending or in_flight:
                # Dispatch while there is capacity and no pause condition.
                while pending and len(in_flight) < self.concurrency and not self.pause_reason:
                    ready = next((i for i, (k, _p) in enumerate(pending)
                                  if retry_at.get(k, 0) <= self.clock()), None)
                    if ready is None:
                        break
                    key, prompt = pending[ready]
                    if self._cancelled():
                        self.pause_reason = "cancelled"; break
                    if self.kill_switch_check():
                        self.pause_reason = "kill_switch"; break
                    if self.manifest.get("calls_made", 0) >= self.max_calls:
                        self.pause_reason = "call_limit"; break
                    pending.pop(ready)
                    self.manifest["calls_made"] = self.manifest.get("calls_made", 0) + 1
                    self._persist()  # count the call before it can crash us
                    task_id = f"batch:{self.manifest.get('batch_id', '')}:{key}"
                    in_flight[pool.submit(self.client, prompt, task_id)] = key
                if not in_flight:
                    if self.pause_reason:
                        break
                    # Everything pending is waiting out a quota Retry-After.
                    wait_for = min(retry_at[k] for k, _ in pending) - self.clock()
                    if self.clock() + wait_for > self.deadline:
                        self.pause_reason = "quota_exhausted"; break
                    if not self._wait(wait_for):
                        if not self.pause_reason:
                            self.pause_reason = "quota_exhausted"
                        break
                    continue
                done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
                for fut in done:
                    key = in_flight.pop(fut)
                    try:
                        text, model = fut.result()
                    except BatchCallError as e:
                        if e.is_kill_switch:
                            self.pause_reason = "kill_switch"
                            pending.insert(0, (key, prompts[key]))
                        elif e.is_quota:
                            delay = e.retry_after if e.retry_after is not None else 60.0
                            if self.clock() + delay > self.deadline:
                                self.pause_reason = "quota_exhausted"
                            retry_at[key] = self.clock() + delay
                            pending.insert(0, (key, prompts[key]))
                        else:
                            results[key] = {"status": "error", "model": None,
                                            "result": None, "error": str(e)}
                            self._persist()
                    except BaseException:
                        # Crash (or KeyboardInterrupt): finished records are
                        # already persisted; let the caller see the failure.
                        for other in in_flight:
                            other.cancel()
                        raise
                    else:
                        results[key] = {"status": "ok", "model": model, "result": text}
                        self._persist()
        if self.pause_reason == "cancelled":
            return "cancelled"
        if self.pause_reason:
            return "paused"
        return "complete"


def _summary(manifest, state_dir, status):
    out = batch_status(state_dir, manifest=manifest)
    out["status"] = status
    if manifest.get("pause_reason"):
        out["pause_reason"] = manifest["pause_reason"]
    return out


def _prepare_state(state_dir, identity, *, new_batch, order):
    """Create or validate a checkpoint; returns (manifest, lock_handle)."""
    state_dir = _ensure_private_dir(Path(state_dir))
    lock = _acquire_lock(state_dir)
    try:
        existing = None
        if (state_dir / MANIFEST_NAME).exists():
            existing = load_manifest(state_dir)
        if existing is not None and not new_batch:
            for field, value in identity.items():
                if existing.get(field) != value:
                    raise BatchError(
                        f"batch inputs changed since it started ({field} differs); "
                        "refusing to resume -- pass --new-batch to start a new batch")
            manifest = existing
        else:
            manifest = {"version": 1, **identity, "order": order, "results": {},
                        "calls_made": 0, "status": "running",
                        "batch_id": _sha256(json.dumps(identity, sort_keys=True).encode())[:16],
                        "created_at": datetime.now(timezone.utc).isoformat()}
            cancel = state_dir / CANCEL_NAME
            if cancel.exists() or cancel.is_symlink():
                cancel.unlink()
        manifest["order"] = order
        manifest["status"] = "running"
        manifest.pop("pause_reason", None)
        # An explicit run/resume clears a previous cancellation.
        cancel = state_dir / CANCEL_NAME
        if cancel.exists() or cancel.is_symlink():
            cancel.unlink()
        _write_manifest(state_dir, manifest)
        return manifest, lock
    except BaseException:
        lock.close()
        raise


# ---------------------------------------------------------------------------
# JSONL record batches
# ---------------------------------------------------------------------------

def _load_run_inputs(input_path, prompt_file):
    input_path, prompt_file = Path(input_path), Path(prompt_file)
    for path, label in ((input_path, "input"), (prompt_file, "prompt file")):
        if not path.is_file():
            raise BatchError(f"{label} {path} does not exist or is not a file")
    input_bytes = _read_bounded(input_path, MAX_INPUT_BYTES, "input")
    template_bytes = _read_bounded(prompt_file, MAX_TEMPLATE_BYTES, "prompt file")
    try:
        records = parse_records(input_bytes.decode("utf-8"))
        template = template_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise BatchError("input and prompt file must be UTF-8 text") from None
    # Render everything up front: a missing field fails before any model call.
    prompts = [(r["id"], render_template(template, r, r["id"])) for r in records]
    return records, prompts, _sha256(input_bytes), _sha256(template_bytes)


def dry_run_records(input_path, prompt_file, max_calls=DEFAULT_MAX_CALLS) -> dict:
    max_calls = _bounded_int(max_calls, "max_calls", 0, MAX_CALLS_CAP)
    records, _prompts, _ih, _th = _load_run_inputs(input_path, prompt_file)
    return {"kind": "run", "dry_run": True, "records": len(records),
            "estimated_calls": len(records), "max_calls": max_calls,
            "exceeds_max_calls": len(records) > max_calls}


def _write_record_output(out: Path, order_ids, results, batch_status_value):
    lines = []
    for rid in order_ids:
        row = results.get(_record_key(rid))
        if row is None:
            status = "cancelled" if batch_status_value == "cancelled" else "pending"
            lines.append({"id": rid, "status": status, "model": None, "result": None})
        else:
            line = {"id": rid, "status": row["status"], "model": row.get("model"),
                    "result": row.get("result")}
            if row.get("error"):
                line["error"] = row["error"]
            lines.append(line)
    _check_output_path(out, [])
    atomic_write_text(out, "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines),
                      mkdir=True)


def run_records(input_path, prompt_file, out_path, client, *, state_dir=None,
                concurrency=DEFAULT_CONCURRENCY, max_calls=None,
                max_wait_seconds=DEFAULT_MAX_WAIT_SECONDS, new_batch=False,
                kill_switch_check=None, sleep=time.sleep, clock=time.monotonic) -> dict:
    _validate_runner_config(concurrency, max_calls, max_wait_seconds)
    input_path, prompt_file, out = Path(input_path), Path(prompt_file), Path(out_path)
    _check_output_path(out, [input_path, prompt_file])
    state_dir = Path(state_dir) if state_dir else default_state_dir(out)
    if state_dir.resolve() == input_path.resolve().parent and \
            input_path.name.startswith(state_dir.name):
        raise BatchError("batch state directory would collide with the input")
    records, prompts, input_hash, template_hash = _load_run_inputs(input_path, prompt_file)
    identity = {"kind": "run", "input": str(input_path.resolve()),
                "prompt_file": str(prompt_file.resolve()), "out": str(out.resolve()),
                "input_hash": input_hash, "template_hash": template_hash}
    order = [_record_key(r["id"]) for r in records]
    manifest, lock = _prepare_state(state_dir, identity, new_batch=new_batch, order=order)
    try:
        if max_calls is None:
            max_calls = manifest.get("max_calls") or DEFAULT_MAX_CALLS
        runner = _Runner(state_dir, manifest, client, concurrency=concurrency,
                         max_calls=max_calls, max_wait_seconds=max_wait_seconds,
                         kill_switch_check=kill_switch_check, sleep=sleep, clock=clock)
        steps = [(_record_key(rid), prompt) for rid, prompt in prompts]
        status = runner.run_steps(steps)
        manifest["status"] = status
        if runner.pause_reason:
            manifest["pause_reason"] = runner.pause_reason
        _write_manifest(state_dir, manifest)
        _write_record_output(out, [r["id"] for r in records], manifest["results"], status)
        return _summary(manifest, state_dir, status)
    finally:
        lock.close()


# ---------------------------------------------------------------------------
# Document batches: chunk, map, hierarchically reduce
# ---------------------------------------------------------------------------

def _split_sections(text: str):
    """(heading, body) sections split at Markdown headings."""
    sections = []
    heading, lines = None, []
    for line in text.splitlines():
        if re.match(r"^#{1,6}\s", line):
            if lines or heading is not None:
                sections.append((heading, "\n".join(lines).strip()))
            heading, lines = line.strip(), []
        else:
            lines.append(line)
    if lines or heading is not None:
        sections.append((heading, "\n".join(lines).strip()))
    return [(h, b) for h, b in sections if b or h]


def chunk_document(relpath: str, text: str, max_chars: int) -> list:
    max_chars = _bounded_int(max_chars, "chunk_chars", 1, MAX_CHUNK_CHARS)
    chunks = []
    for heading, body in _split_sections(text):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        if heading and not paragraphs:
            paragraphs = [heading]
            heading = None
        current = ""
        for para in paragraphs:
            # Lazy pieces: chunk_chars=1 on a huge paragraph must hit the
            # chunk cap, not materialise millions of slices first.
            starts = range(0, len(para), max_chars) or [0]
            for start in starts:
                piece = para[start:start + max_chars]
                if current and len(current) + 2 + len(piece) > max_chars:
                    chunks.append((heading, current)); current = piece
                    if len(chunks) > MAX_CHUNKS:
                        raise BatchError(f"document has too many chunks "
                                         f"(over {MAX_CHUNKS}); refusing")
                else:
                    current = f"{current}\n\n{piece}" if current else piece
        if current:
            chunks.append((heading, current))
            if len(chunks) > MAX_CHUNKS:
                raise BatchError(f"document has too many chunks "
                                 f"(over {MAX_CHUNKS}); refusing")
    return [{"id": f"{relpath}#{i + 1}", "file": relpath, "chunk": i + 1,
             "heading": heading, "text": body}
            for i, (heading, body) in enumerate(chunks)]


def _load_document(source):
    """Return (chunks, identity_hash, files, skipped_symlinks)."""
    source = Path(source)
    files = []          # (relpath, bytes)
    skipped = 0
    total_bytes = 0

    def add_file(relpath, entry):
        nonlocal total_bytes
        if len(files) >= MAX_DOCUMENT_FILES:
            raise BatchError(f"document source has too many files "
                             f"(over {MAX_DOCUMENT_FILES}); refusing")
        data = _read_bounded(entry, MAX_DOCUMENT_BYTES - total_bytes,
                             "document source")
        total_bytes += len(data)
        files.append((relpath, data))

    if source.is_symlink():
        raise BatchError(f"document source {source} is a symlink; refusing to follow it")
    if source.is_file():
        if source.suffix.lower() not in DOCUMENT_SUFFIXES:
            raise BatchError("document file must be plain text or Markdown (.txt/.md)")
        add_file(source.name, source)
    elif source.is_dir():
        root = source.resolve()
        visited = 0
        for dirpath, dirnames, filenames in os.walk(source, followlinks=False):
            visited += len(dirnames) + len(filenames)
            if visited > MAX_QUEUE_STEPS:
                raise BatchError("document source has too many entries; refusing")
            kept = []
            for name in sorted(dirnames):
                entry = Path(dirpath) / name
                if entry.is_symlink():
                    skipped += 1   # never follow symlinks out of the input dir
                else:
                    kept.append(name)
            dirnames[:] = kept
            for name in sorted(filenames):
                entry = Path(dirpath) / name
                if entry.suffix.lower() not in DOCUMENT_SUFFIXES:
                    continue
                if entry.is_symlink() or not entry.is_file():
                    skipped += 1
                    continue
                # Belt and braces: the real path must stay under the root.
                if root not in entry.resolve().parents:
                    skipped += 1
                    continue
                add_file(str(entry.relative_to(source)), entry)
        files.sort(key=lambda item: item[0])
    else:
        raise BatchError(f"document source {source} does not exist")
    if not files:
        raise BatchError("no plain-text/Markdown files found in document source")
    digest = hashlib.sha256()
    for relpath, data in files:
        digest.update(relpath.encode()); digest.update(b"\0"); digest.update(data); digest.update(b"\0")
    return files, digest.hexdigest(), skipped


def _document_chunks(source, chunk_chars):
    chunk_chars = _bounded_int(chunk_chars, "chunk_chars", 1, MAX_CHUNK_CHARS)
    files, doc_hash, skipped = _load_document(source)
    chunks = []
    for relpath, data in files:
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            raise BatchError(f"document file {relpath} is not UTF-8 text") from None
        chunks.extend(chunk_document(relpath, text, chunk_chars))
        if len(chunks) > MAX_CHUNKS:
            raise BatchError(f"document has too many chunks "
                             f"(over {MAX_CHUNKS}); refusing")
    if not chunks:
        raise BatchError("document source contains no text to process")
    return chunks, doc_hash, [name for name, _ in files], skipped


def estimate_document_calls(chunk_count: int, reduce_group: int) -> int:
    chunk_count = _bounded_int(chunk_count, "chunk_count", 0, MAX_CHUNKS)
    reduce_group = _bounded_int(reduce_group, "reduce_group", 2, MAX_REDUCE_GROUP)
    calls, level = chunk_count, chunk_count
    while level > 1:
        level = math.ceil(level / reduce_group)
        calls += level
    return calls


def dry_run_document(source, task, *, chunk_chars=DEFAULT_CHUNK_CHARS,
                     reduce_group=DEFAULT_REDUCE_GROUP,
                     max_calls=DEFAULT_MAX_CALLS) -> dict:
    if task not in DOCUMENT_TASKS:
        raise BatchError(f"task must be one of {', '.join(DOCUMENT_TASKS)}")
    max_calls = _bounded_int(max_calls, "max_calls", 0, MAX_CALLS_CAP)
    chunks, _hash, files, skipped = _document_chunks(source, chunk_chars)
    estimated = estimate_document_calls(len(chunks), reduce_group)
    return {"kind": "document", "dry_run": True, "task": task, "files": len(files),
            "chunks": len(chunks), "skipped_symlinks": skipped,
            "estimated_calls": estimated, "max_calls": max_calls,
            "exceeds_max_calls": estimated > max_calls}


_MAP_PROMPTS = {
    "summarise": "Summarise the following document chunk concisely, keeping key facts, "
                 "names and numbers.\n\n{chunk}",
    "extract": "Extract the key items (facts, decisions, actions, entities) from the "
               "following document chunk, one item per line, no preamble.\n\n{chunk}",
    "translate": "Translate the following document chunk into English, preserving "
                 "structure. If it is already English, return it unchanged.\n\n{chunk}",
}
_REDUCE_PROMPTS = {
    "summarise": "Combine these partial summaries into one coherent summary, keeping "
                 "key facts and removing duplication.\n\n{parts}",
    "extract": "Combine these extracted item lists into one deduplicated list, one "
               "item per line, no preamble.\n\n{parts}",
    "translate": "Join these translated sections into one continuous document, in "
                 "order, without adding commentary.\n\n{parts}",
}


def run_document(source, task, out_path, client, *, state_dir=None, target_language=None,
                 chunk_chars=DEFAULT_CHUNK_CHARS, reduce_group=DEFAULT_REDUCE_GROUP,
                 concurrency=DEFAULT_CONCURRENCY, max_calls=None,
                 max_wait_seconds=DEFAULT_MAX_WAIT_SECONDS, new_batch=False,
                 kill_switch_check=None, sleep=time.sleep, clock=time.monotonic) -> dict:
    if task not in DOCUMENT_TASKS:
        raise BatchError(f"task must be one of {', '.join(DOCUMENT_TASKS)}")
    _validate_runner_config(concurrency, max_calls, max_wait_seconds)
    chunk_chars = _bounded_int(chunk_chars, "chunk_chars", 1, MAX_CHUNK_CHARS)
    reduce_group = _bounded_int(reduce_group, "reduce_group", 2, MAX_REDUCE_GROUP)
    if target_language and not re.fullmatch(r"[A-Za-z][A-Za-z \-]{0,40}", target_language):
        raise BatchError("--language must be a plain language name")
    source, out = Path(source), Path(out_path)
    chunks, doc_hash, files, skipped = _document_chunks(source, chunk_chars)
    protected = [source] if source.is_file() else []
    _check_output_path(out, protected)
    if source.is_dir():
        root = source.resolve()
        if root in out.resolve().parents or out.resolve() == root:
            raise BatchError("output must not be inside the document input directory")
    state_dir = Path(state_dir) if state_dir else default_state_dir(out)
    if source.is_dir() and source.resolve() in state_dir.resolve().parents:
        raise BatchError("batch state directory must not be inside the document input directory")
    map_template = _MAP_PROMPTS[task]
    reduce_template = _REDUCE_PROMPTS[task]
    if task == "translate" and target_language:
        map_template = map_template.replace("into English", f"into {target_language}")
        map_template = map_template.replace("already English", f"already {target_language}")
    identity = {"kind": "document", "source": str(source.resolve()), "task": task,
                "target_language": target_language, "out": str(out.resolve()),
                "document_hash": doc_hash, "chunk_chars": int(chunk_chars),
                "reduce_group": int(reduce_group)}
    estimated = estimate_document_calls(len(chunks), reduce_group)
    order = [c["id"] for c in chunks]
    manifest, lock = _prepare_state(state_dir, identity, new_batch=new_batch, order=order)
    try:
        manifest["estimated_calls"] = estimated
        manifest["skipped_symlinks"] = skipped
        if max_calls is None:
            max_calls = manifest.get("max_calls") or DEFAULT_MAX_CALLS
        runner = _Runner(state_dir, manifest, client, concurrency=concurrency,
                         max_calls=max_calls, max_wait_seconds=max_wait_seconds,
                         kill_switch_check=kill_switch_check, sleep=sleep, clock=clock)
        map_steps = [(c["id"], map_template.format(chunk=c["text"])) for c in chunks]
        status = runner.run_steps(map_steps)
        if status == "complete" and any(
                (manifest["results"].get(c["id"]) or {}).get("status") != "ok"
                for c in chunks):
            status = "error"
        level_keys = [c["id"] for c in chunks]
        level = 0
        while status == "complete" and len(level_keys) > 1:
            level += 1
            groups = [level_keys[i:i + max(2, reduce_group)]
                      for i in range(0, len(level_keys), max(2, reduce_group))]
            steps = []
            next_keys = []
            for gi, group in enumerate(groups):
                if len(group) == 1:
                    next_keys.append(group[0])
                    continue
                key = f"reduce:{level}:{gi + 1}"
                parts = "\n\n---\n\n".join(manifest["results"][k]["result"] for k in group)
                steps.append((key, reduce_template.format(parts=parts)))
                next_keys.append(key)
            if steps:
                # Reduce steps count towards the same total/order bookkeeping.
                for key, _prompt in steps:
                    if key not in manifest["order"]:
                        manifest["order"].append(key)
                status = runner.run_steps(steps)
                if status == "complete" and any(
                        (manifest["results"].get(k) or {}).get("status") != "ok"
                        for k, _p in steps):
                    status = "error"
            level_keys = next_keys
        manifest["status"] = status
        if runner.pause_reason:
            manifest["pause_reason"] = runner.pause_reason
        _write_manifest(state_dir, manifest)
        sources = [{"file": c["file"], "chunk": c["chunk"], "chunk_id": c["id"],
                    "heading": c["heading"]} for c in chunks]
        final = None
        model = None
        if status == "complete" and len(level_keys) == 1:
            row = manifest["results"].get(level_keys[0]) or {}
            final, model = row.get("result"), row.get("model")
        payload = {"task": task, "status": status, "model": model, "result": final,
                   "sources": sources, "files": files, "chunks": len(chunks),
                   "skipped_symlinks": skipped, "calls_made": manifest["calls_made"]}
        if task == "extract":
            payload["extracted"] = [
                {"text": line.strip(), "source_file": c["file"], "chunk": c["chunk"],
                 "chunk_id": c["id"]}
                for c in chunks
                for line in ((manifest["results"].get(c["id"]) or {}).get("result") or "").splitlines()
                if line.strip()]
        _check_output_path(out, protected)
        atomic_write_text(out, json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                          mkdir=True)
        summary = _summary(manifest, state_dir, status)
        summary.update({"chunks": len(chunks), "estimated_calls": estimated,
                        "skipped_symlinks": skipped})
        return summary
    finally:
        lock.close()


def _plan_display_id(key, kind) -> str:
    """Operator-facing id for an order entry (which is a results key).

    Run batches store order as ``_record_key(id)`` (JSON-encoded), document
    batches as raw chunk/reduce keys.  Decode the former; never echo
    control characters or unbounded text from a planted checkpoint.
    """
    value = key
    if kind == "run" and isinstance(key, str):
        try:
            decoded = json.loads(key)
        except ValueError:
            decoded = key
        if isinstance(decoded, (str, int)) and not isinstance(decoded, bool):
            value = decoded
    text = str(value)[:MAX_ID_CHARS]
    return "".join(c if c.isprintable() else "?" for c in text)


def resume_plan(state_dir, limit=100) -> dict:
    """Read-only plan for resuming a checkpoint: pending/error ids and call
    budget, without running anything or echoing results/errors/prompts.

    Order entries are results keys as written by the runner (run batches:
    ``_record_key(id)``; document batches: chunk/reduce keys), so they are
    looked up directly, never re-encoded.  Only pending steps are resumable:
    the runner skips steps already in results, so an error-only checkpoint
    would make no further calls.  Counts are recomputed from the order scan
    and planted status/kind/out/call figures are sanitised, so a crafted
    checkpoint cannot echo unbounded text or inconsistent totals.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
        raise BatchError("resume plan limit must be an integer between 1 and 10000")
    state_dir = Path(state_dir)
    manifest = load_manifest(state_dir)
    status = batch_status(state_dir, manifest=manifest)
    order = manifest.get("order")
    results = manifest.get("results")
    if order is None:
        order = []
    if results is None:
        results = {}
    cap = MAX_RECORDS + MAX_CHUNKS
    if not isinstance(order, list) or not isinstance(results, dict) \
            or len(order) > cap or len(results) > cap:
        raise BatchError("batch checkpoint order/results are corrupt; refusing")
    kind = manifest.get("kind") if manifest.get("kind") in ("run", "document") else None
    pending_ids, error_ids = [], []
    pending = errors = completed = duplicates = 0
    seen = set()
    for key in order:
        if not isinstance(key, str) or len(key) > MAX_ID_CHARS + 2:
            raise BatchError("batch checkpoint order/results are corrupt; refusing")
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        row = results.get(key)
        if isinstance(row, dict) and row.get("status") == "error":
            errors += 1
            if len(error_ids) < limit:
                error_ids.append(_plan_display_id(key, kind))
        elif isinstance(row, dict) and row.get("status") == "ok":
            completed += 1
        else:
            pending += 1
            if len(pending_ids) < limit:
                pending_ids.append(_plan_display_id(key, kind))
    def _calls(value):
        return value if (isinstance(value, int) and not isinstance(value, bool)
                         and 0 <= value <= MAX_CALLS_CAP) else None
    calls_made = _calls(manifest.get("calls_made", 0))
    max_calls = _calls(manifest.get("max_calls"))
    remaining = (max(0, max_calls - calls_made)
                 if calls_made is not None and max_calls is not None else None)
    raw_status = status.get("status")
    clean_status = raw_status if raw_status in (
        "running", "paused", "cancelled", "complete", "error") else "unknown"
    out = manifest.get("out")
    clean_out = ("".join(c if c.isprintable() else "?" for c in out[:512])
                 if isinstance(out, str) else None)
    resumable = kind is not None and pending > 0
    inconsistent = clean_status == "complete" and pending > 0
    return {**status, "kind": kind, "status": clean_status,
            "total": len(seen), "completed": completed, "errors": errors,
            "pending": pending, "calls_made": calls_made,
            "max_calls": max_calls, "out": clean_out,
            "resumable": resumable, "inconsistent": inconsistent,
            "duplicate_order_entries": duplicates,
            "pending_ids": pending_ids, "error_ids": error_ids,
            "pending_truncated": pending > len(pending_ids),
            "error_truncated": errors > len(error_ids),
            "calls_remaining": remaining,
            "next_action": ("resume" if resumable else
                            "inspect-errors" if errors and not pending else
                            "none-complete" if clean_status == "complete"
                            else "inspect-checkpoint")}


def resume_batch(state_dir, client, **kwargs) -> dict:
    """Resume whatever kind of batch a checkpoint describes."""
    manifest = load_manifest(state_dir)
    required = {"run": ("input", "prompt_file", "out"),
                "document": ("source", "task", "out")}.get(manifest.get("kind"), ())
    if required and not all(isinstance(manifest.get(field), str) and manifest[field]
                            for field in required):
        raise BatchError(f"batch checkpoint in {state_dir} is unreadable/corrupt: "
                         "missing resume identity")
    if manifest.get("kind") == "run":
        return run_records(manifest["input"], manifest["prompt_file"], manifest["out"],
                           client, state_dir=state_dir, **kwargs)
    if manifest.get("kind") == "document":
        kwargs.setdefault("chunk_chars", manifest.get("chunk_chars", DEFAULT_CHUNK_CHARS))
        kwargs.setdefault("reduce_group", manifest.get("reduce_group", DEFAULT_REDUCE_GROUP))
        return run_document(manifest["source"], manifest["task"], manifest["out"], client,
                            state_dir=state_dir,
                            target_language=manifest.get("target_language"), **kwargs)
    raise BatchError("checkpoint does not describe a resumable batch")


# ---------------------------------------------------------------------------
# Export finished JSONL results to Markdown / CSV for humans
# ---------------------------------------------------------------------------

EXPORT_FORMATS = ("markdown", "csv")
_EXPORT_SUFFIX_FORMATS = {".md": "markdown", ".markdown": "markdown", ".csv": "csv"}
DEFAULT_EXPORT_MAX_ROWS = 100_000
DEFAULT_EXPORT_MAX_LINE_BYTES = 4 * 1024 * 1024
# Hard caps: a caller may raise the defaults explicitly, but may not
# remove the bound altogether and unbound memory or the row count.
MAX_EXPORT_ROWS = MAX_CALLS_CAP
MAX_EXPORT_LINE_BYTES = MAX_INPUT_BYTES
_EXPORT_STATUS_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_CSV_FORMULA_RE = re.compile(r"[ \t\r\n]*[=+\-@]")


def _export_format(output_path: Path, format) -> str:
    if format is not None:
        fmt = str(format).strip().lower()
        if fmt == "md":
            fmt = "markdown"
        if fmt not in EXPORT_FORMATS:
            raise BatchError(
                f"unknown export format {format!r}; use 'markdown' or 'csv'")
        return fmt
    fmt = _EXPORT_SUFFIX_FORMATS.get(output_path.suffix.lower())
    if fmt is None:
        raise BatchError(
            "cannot infer export format from the output name; "
            "use a .md/.markdown/.csv suffix or pass format='markdown'/'csv'")
    return fmt


def _export_limit(value, default, name, cap) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 1 <= value <= cap:
        raise BatchError(f"{name} must be an integer between 1 and {cap}")
    return value


def _export_object(pairs) -> dict:
    """Strict JSON object: a duplicate key must not let a later value
    silently replace the row the first value described."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _validate_export_row(obj, lineno) -> dict:
    """One result row, or BatchError naming only the line (never content)."""
    def bad(why):
        raise BatchError(f"batch output line {lineno} {why}")

    if not isinstance(obj, dict):
        bad("is not a JSON object")
    for field in ("id", "status", "model", "result"):
        if field not in obj:
            bad(f"is missing {field!r}; not a finished batch result row")
    rid = obj["id"]
    if isinstance(rid, bool) or not isinstance(rid, (str, int)) or rid == "":
        bad("has no stable string/integer 'id'")
    if not isinstance(obj["status"], str) or not _EXPORT_STATUS_RE.match(obj["status"]):
        bad("has an invalid 'status'")
    for field in ("model", "result", "error"):
        value = obj.get(field)
        if value is not None and not isinstance(value, str):
            bad(f"has a non-string {field!r}")
    for value in (rid, obj["status"], obj["model"], obj["result"],
                  obj.get("error")):
        if isinstance(value, str):
            try:
                value.encode("utf-8")
            except UnicodeEncodeError:  # lone surrogates from \udXXX escapes
                bad("contains text that is not valid Unicode")
    return {"id": rid, "status": obj["status"], "model": obj["model"],
            "result": obj["result"], "error": obj.get("error")}


def _iter_export_rows(input_path: Path, max_rows: int, max_line_bytes: int):
    """Stream validated rows one line at a time; memory is O(one row)."""
    seen = set()  # sha256 digests of ids: bounded by max_rows, no id text kept
    rows = 0
    try:
        fh = open(input_path, "rb")
    except OSError as e:
        raise BatchError(f"cannot read batch output {input_path}: "
                         f"{e.strerror or e}") from None
    with fh:
        lineno = 0
        while True:
            # readline(size) caps the read, so one absurd line cannot be
            # loaded whole just to discover it is too large.
            raw = fh.readline(max_line_bytes + 1)
            if not raw:
                break
            lineno += 1
            if len(raw) > max_line_bytes:
                raise BatchError(
                    f"batch output line {lineno} exceeds max_line_bytes="
                    f"{max_line_bytes}; refusing to export an unbounded row")
            if not raw.strip():
                continue
            try:
                text = raw.decode("utf-8-sig" if lineno == 1 else "utf-8")
            except UnicodeDecodeError:
                raise BatchError(
                    f"batch output line {lineno} is not UTF-8 text") from None
            if _json_too_deep(text):
                raise BatchError(
                    f"batch output line {lineno} is nested too deeply "
                    f"(over {MAX_RECORD_DEPTH} levels); refusing")
            try:
                obj = json.loads(text, object_pairs_hook=_export_object,
                                 parse_constant=_reject_json_constant)
            except (ValueError, RecursionError):
                raise BatchError(
                    f"batch output line {lineno} is not valid JSON") from None
            row = _validate_export_row(obj, lineno)
            digest = hashlib.sha256(_record_key(row["id"]).encode("utf-8")).digest()
            if digest in seen:
                raise BatchError(
                    f"duplicate record id at batch output line {lineno}")
            seen.add(digest)
            rows += 1
            if rows > max_rows:
                raise BatchError(
                    f"batch output has too many rows (max_rows={max_rows}); "
                    "raise max_rows explicitly to export more")
            yield row
    if rows == 0:
        raise BatchError("batch output contains no result rows to export")


def _sanitise_text(value: str) -> str:
    # NUL is invalid in CSV and breaks Markdown renderers; show it visibly.
    return value.replace("\x00", "�")


def _md_code_span(value: str) -> str:
    """Inline code span that cannot break out, whatever the value holds."""
    encoded = []
    for ch in _sanitise_text(value):
        if ch == "\n":
            encoded.append("\\n")
        elif ch == "\r":
            encoded.append("\\r")
        elif ch == "\t":
            encoded.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            encoded.append(f"\\x{ord(ch):02x}")
        else:
            encoded.append(ch)
    text = "".join(encoded)
    if not text:
        return "_(empty)_"
    fence = "`" * (max((len(m) for m in re.findall(r"`+", text)), default=0) + 1)
    # CommonMark trims one padding space each side; pad when the content
    # itself starts/ends with a space or backtick so it survives verbatim.
    pad = " " if text[0] in " `" or text[-1] in " `" else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _write_markdown_row(fh, row) -> None:
    fh.write(f"\n## {_md_code_span(str(row['id']))}\n\n")
    fh.write(f"- Status: {_md_code_span(row['status'])}\n")
    model = row["model"]
    fh.write(f"- Model: {_md_code_span(model) if model is not None else '—'}\n")
    if row["error"] is not None:
        fh.write(f"- Error: {_md_code_span(row['error'])}\n")
    fh.write("\n")
    result = row["result"]
    if result is None:
        fh.write("_(no result)_\n")
        return
    result = _sanitise_text(result)
    # A fence longer than any backtick run in the result keeps its
    # headings, tables and raw HTML inert inside this record's section.
    fence = "`" * max(3, max((len(m) for m in re.findall(r"`+", result)),
                              default=0) + 1)
    fh.write(f"{fence}text\n{result}")
    if not result.endswith("\n"):
        fh.write("\n")
    fh.write(f"{fence}\n")


def _csv_cell(value) -> str:
    if value is None:
        return ""
    text = _sanitise_text(str(value))
    # Spreadsheet formula injection: a shared CSV opened in a spreadsheet
    # must not execute a model result starting with = + - @ (OWASP rule).
    if text[:1] in ("\t", "\r") or _CSV_FORMULA_RE.match(text):
        return "'" + text
    return text


def export_batch_results(input_path, output_path, format=None, *,
                         overwrite=False, max_rows=None,
                         max_line_bytes=None) -> dict:
    """Export finished batch JSONL results to Markdown or CSV.

    ``format`` is ``"markdown"``/``"md"`` or ``"csv"``; when omitted it is
    inferred from the output suffix (.md/.markdown/.csv).  Each row's
    id/status/model/result (and error, when present) is preserved -- extra
    fields are ignored -- and escaped
    for the target: Markdown results sit in a fence longer than any fence
    inside them, CSV uses standard quoting plus a formula-injection guard.

    The input is streamed line by line (never loaded whole) under bounded
    ``max_rows`` / ``max_line_bytes`` caps (``None`` selects the defaults).
    The export is written to a private (0600) temp file and published only
    on complete success, so a malformed row leaves any existing destination
    untouched.  An existing destination is refused unless ``overwrite=True``;
    a symlink destination is refused always, as is exporting onto the input.
    Returns ``{"format", "rows", "counts", "input", "output"}``.
    """
    source, dest = Path(input_path), Path(output_path)
    fmt = _export_format(dest, format)
    row_cap = _export_limit(max_rows, DEFAULT_EXPORT_MAX_ROWS, "max_rows",
                            MAX_EXPORT_ROWS)
    line_cap = _export_limit(max_line_bytes, DEFAULT_EXPORT_MAX_LINE_BYTES,
                             "max_line_bytes", MAX_EXPORT_LINE_BYTES)
    if not source.is_file():
        raise BatchError(f"batch output {source} does not exist or is not a file")
    if dest.is_symlink():
        raise BatchError(
            f"export destination {dest} is an existing symlink; "
            "refusing to write through it")
    if dest.exists() and dest.is_dir():
        raise BatchError(f"export destination {dest} is a directory")
    if dest.resolve() == source.resolve():
        raise BatchError("export destination would overwrite the batch "
                         "output input; refusing")
    if dest.exists() and not overwrite:
        raise BatchError(
            f"export destination {dest} already exists; "
            "pass overwrite=True (or --overwrite) to replace it")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise BatchError(f"cannot create export directory {dest.parent}: "
                         f"{e.strerror or e}") from None
    if dest.is_symlink():  # parent creation must not have changed the answer
        raise BatchError(
            f"export destination {dest} is an existing symlink; "
            "refusing to write through it")

    try:
        before = source.stat()
    except OSError as e:
        raise BatchError(f"cannot read batch output {source}: "
                         f"{e.strerror or e}") from None
    counts = {}
    rows = 0
    try:
        fd, tmp = tempfile.mkstemp(prefix=f".{dest.name}.",
                                   dir=str(dest.parent))
    except OSError as e:
        raise BatchError(f"cannot export batch results to {dest}: "
                         f"{e.strerror or e}") from None
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fd = -1
            writer = None
            if fmt == "markdown":
                safe_name = source.name.encode("utf-8", "replace").decode("utf-8")
                fh.write("# Batch results\n\n"
                         f"Source: {_md_code_span(safe_name)}\n")
            else:
                writer = csv.writer(fh, lineterminator="\n")
                writer.writerow(["id", "status", "model", "result", "error"])
            for row in _iter_export_rows(source, row_cap, line_cap):
                rows += 1
                counts[row["status"]] = counts.get(row["status"], 0) + 1
                if fmt == "markdown":
                    _write_markdown_row(fh, row)
                else:
                    # A numeric id is data, not a formula: only guard text.
                    rid = row["id"] if isinstance(row["id"], int) \
                        else _csv_cell(row["id"])
                    writer.writerow([rid, _csv_cell(row["status"]),
                                     _csv_cell(row["model"]),
                                     _csv_cell(row["result"]),
                                     _csv_cell(row["error"])])
            if fmt == "markdown":
                known = [s for s in ("ok", "error", "pending", "cancelled")
                         if s in counts]
                ordered = known + sorted(s for s in counts if s not in known)
                detail = ", ".join(f"{counts[s]} {s}" for s in ordered)
                fh.write(f"\n---\n\nExported {rows} "
                         f"record{'s' if rows != 1 else ''}: {detail}.\n")
            fh.flush()
            os.fsync(fh.fileno())
        after = source.stat()
        if (after.st_ino, after.st_size, after.st_mtime_ns) != \
                (before.st_ino, before.st_size, before.st_mtime_ns):
            raise BatchError("batch output changed during export; "
                             "refusing to publish a mixed snapshot")
        # Publish atomically.  Without overwrite, link() fails if the
        # destination appeared meanwhile -- there is no check/use race.
        # With overwrite, replace() swaps the directory entry itself, and
        # a symlink planted meanwhile is refused rather than followed.
        if overwrite:
            if dest.is_symlink():
                raise BatchError(
                    f"export destination {dest} is an existing symlink; "
                    "refusing to write through it")
            os.replace(tmp, dest)
        else:
            try:
                os.link(tmp, dest)
            except FileExistsError:
                raise BatchError(
                    f"export destination {dest} already exists; "
                    "pass overwrite=True (or --overwrite) to replace it") from None
            os.unlink(tmp)
        tmp = None
    except BatchError:
        raise
    except OSError as e:
        raise BatchError(f"cannot export batch results to {dest}: "
                         f"{e.strerror or e}") from None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    try:  # make the rename/link durable where the platform allows it
        dir_fd = os.open(str(dest.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass
    return {"format": fmt, "rows": rows, "counts": counts,
            "input": str(source), "output": str(dest)}


def main(argv=None) -> int:
    """Module entry: ``python -m megacook.batch export IN.jsonl OUT.md``.

    Deliberately export-only: running batches stays with ``megacook batch``
    in cli.py.  Prints the export summary as JSON; returns 0, or 2 with the
    reason on stderr (never row content).
    """
    class _Parser(argparse.ArgumentParser):
        # main() returns an exit code; usage errors must not SystemExit
        # out from under a caller (argparse's error() ignores
        # exit_on_error=False for missing required arguments).
        def error(self, message):
            raise argparse.ArgumentError(None, message)

    parser = _Parser(
        prog="python -m megacook.batch", exit_on_error=False,
        description="Export finished megacook batch results for humans.")
    sub = parser.add_subparsers(dest="command")
    export = sub.add_parser(
        "export", exit_on_error=False,
        help="export batch JSONL results to Markdown or CSV")
    export.add_argument("input", help="finished batch output (.jsonl)")
    export.add_argument("output", help="destination (.md/.markdown/.csv)")
    export.add_argument("--format", choices=("markdown", "md", "csv"),
                        default=None, help="default: infer from output suffix")
    export.add_argument("--overwrite", action="store_true",
                        help="replace an existing regular destination file")
    export.add_argument("--max-rows", type=int, default=None,
                        help=f"row cap (default {DEFAULT_EXPORT_MAX_ROWS})")
    export.add_argument("--max-line-bytes", type=int, default=None,
                        help="per-row byte cap "
                             f"(default {DEFAULT_EXPORT_MAX_LINE_BYTES})")
    plan = sub.add_parser(
        "resume-plan",
        help="show pending/error ids and call budget, run nothing")
    plan.add_argument("state_dir")
    plan.add_argument("--limit", type=int, default=100)
    plan.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
    except argparse.ArgumentError as e:
        print(f"error: {e}", file=sys.stderr)
        parser.print_usage(sys.stderr)
        return 2
    if getattr(args, "command", None) == "resume-plan":
        try:
            result = resume_plan(args.state_dir, limit=args.limit)
        except BatchError as exc:
            print(f"batch: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(result, indent=1, sort_keys=True))
        else:
            print(f"{result['status']} pending={result['pending']} errors={result['errors']} "
                  f"calls_remaining={result['calls_remaining']} next={result['next_action']}")
        return 0
    if getattr(args, "command", None) != "export":
        parser.print_usage(sys.stderr)
        return 2
    try:
        summary = export_batch_results(
            args.input, args.output, format=args.format,
            overwrite=args.overwrite, max_rows=args.max_rows,
            max_line_bytes=args.max_line_bytes)
    except BatchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
