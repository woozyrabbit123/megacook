"""Shared helpers for the council scoreboard harness.

Stdlib only. No network here; the model client lives in model_client.py.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "council-scoreboard/1"
COUNCIL_DIR = Path(__file__).resolve().parent
REPO_ROOT = COUNCIL_DIR.parent
TASKS_DIR = COUNCIL_DIR / "tasks"
SCOREBOARD = COUNCIL_DIR / "scoreboard.jsonl"

SOLO_MODEL = "go/gpt-6-luna"
FALSIFIER_MODEL = "go/glm-5.3-flash"
ARBITER_MODEL = "go/claude-haiku-5-5"
GRADER_MODEL = "go/qwen3.8-flash"

# The scoreboard drives keep/drop and routing recommendations, so it is
# read fail-closed: a planted symlink/FIFO, an unbounded file, duplicate
# JSON keys (last-wins could flip "winner") or NaN/Infinity scores must
# never be silently trusted. 16 MiB is ~250x the committed scoreboard.
MAX_SCOREBOARD_BYTES = 16 * 1024 * 1024
# Real rows nest a handful of levels; deeper is planted and would blow the
# recursion limit in later serialisation/roll-up walks.
MAX_ROW_DEPTH = 100


class ScoreboardError(ValueError):
    """Scoreboard exists but is planted, corrupt or untrustworthy."""


def transport(model: str) -> str:
    """Which client serves a model id.

    go/<id>    -> OpenCode Go Plus API (https://opencode.ai/zen/go/v1)
    local/<id> -> local llama-server arbiter (127.0.0.1:8743)
    anything else -> local megacook router (free-only gate, 127.0.0.1:8787)
    """
    if model.startswith("go/"):
        return "opencode-go"
    if model.startswith("local/"):
        return "local-arbiter"
    return "megacook-router"


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_json(obj) -> str:
    # allow_nan=False: NaN/Infinity are not JSON; writing them would poison
    # every later strict reader (and silently skew roll-up means).
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _no_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _reject_constant(name):
    raise ValueError(f"non-finite JSON constant {name}")


def _finite_float(text):
    # parse_constant fires only for NaN/Infinity tokens; an overflow
    # literal like 1e999 would otherwise parse silently to inf.
    value = float(text)
    if not math.isfinite(value):
        raise ScoreboardError(f"non-finite JSON number {text}")
    return value


def _check_depth(obj, what: str) -> None:
    stack = [(obj, 0)]
    while stack:
        value, depth = stack.pop()
        if depth > MAX_ROW_DEPTH:
            raise ScoreboardError(f"{what} nests deeper than {MAX_ROW_DEPTH} levels")
        if isinstance(value, dict):
            stack.extend((v, depth + 1) for v in value.values())
        elif isinstance(value, (list, tuple)):
            stack.extend((v, depth + 1) for v in value)


def _strict_decoder() -> json.JSONDecoder:
    return json.JSONDecoder(object_pairs_hook=_no_duplicate_keys,
                            parse_constant=_reject_constant,
                            parse_float=_finite_float)


def parse_json_answer(text, required_keys=()):
    """Extract the first JSON object from a model reply.

    Tolerates code fences and leading/trailing prose. Returns (obj, error).
    """
    if not isinstance(text, str):
        return None, "reply is not text"
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    decoder = _strict_decoder()
    best = None
    for i, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            obj, _end = decoder.raw_decode(s[i:])
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict):
            if not required_keys or all(k in obj for k in required_keys):
                return obj, None
            if best is None:
                best = obj
    if best is not None:
        missing = [k for k in required_keys if k not in best]
        return best, f"missing keys: {missing}"
    return None, "no JSON object found in reply"


def load_tasks():
    tasks = []
    for path in sorted(TASKS_DIR.glob("*.json")):
        tasks.append(json.loads(path.read_text(encoding="utf-8")))
    return tasks


def load_task(task_id: str):
    for t in load_tasks():
        if t["id"] == task_id:
            return t
    raise KeyError(f"unknown task: {task_id}")


def suite_sha256(tasks) -> str:
    return sha256_text(canonical_json(
        [{k: t[k] for k in ("id", "type", "prompt", "answer_hint", "verify")} for t in tasks]
    ))


def append_row(path: Path, row: dict) -> None:
    """Append one row, refusing a planted link/non-regular scoreboard.

    The row is serialised (strictly) before the file is touched, so a
    non-finite or non-dict row writes nothing. A row (or existing file
    plus row) over ``MAX_SCOREBOARD_BYTES`` is refused before writing,
    so append can never write a scoreboard ``read_rows`` then rejects.
    ``O_NOFOLLOW|O_NONBLOCK`` means a symlink is never followed and a
    FIFO never blocks the writer; a hardlinked file (``st_nlink != 1``)
    is refused so appends cannot write into a planted target inode.
    """
    if not isinstance(row, dict):
        raise ScoreboardError("scoreboard row must be a JSON object")
    _check_depth(row, "scoreboard row")
    data = (canonical_json(row) + "\n").encode("utf-8")
    if len(data) > MAX_SCOREBOARD_BYTES:
        raise ScoreboardError(
            f"scoreboard row is {len(data)} bytes, over the "
            f"{MAX_SCOREBOARD_BYTES}-byte cap")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = (os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NONBLOCK
             | getattr(os, "O_NOFOLLOW", 0))
    try:
        fd = os.open(path, flags, 0o644)
    except OSError as e:
        raise ScoreboardError(f"scoreboard {path} cannot be opened safely: {e}") from e
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ScoreboardError(f"scoreboard {path} is not a regular file")
        if info.st_nlink != 1:
            raise ScoreboardError(
                f"scoreboard {path} has {info.st_nlink} links, refusing")
        if info.st_size + len(data) > MAX_SCOREBOARD_BYTES:
            raise ScoreboardError(
                f"scoreboard {path} is {info.st_size} bytes; appending "
                f"{len(data)} would exceed the {MAX_SCOREBOARD_BYTES}-byte cap")
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise ScoreboardError(f"scoreboard {path}: short write")
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)


def read_rows(path=None):
    """All scoreboard rows; ``[]`` only when the file is genuinely absent.

    Present-but-untrustworthy state (symlink, FIFO/device, oversized,
    non-UTF-8, duplicate keys, NaN/Infinity, non-object or deeply nested
    lines) raises :class:`ScoreboardError` naming the line, instead of
    being trusted or crashing with a raw RecursionError.
    """
    path = Path(path or SCOREBOARD)
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return []
    except OSError as e:
        raise ScoreboardError(f"scoreboard {path} cannot be opened safely: {e}") from e
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ScoreboardError(f"scoreboard {path} is not a regular file")
        if info.st_size > MAX_SCOREBOARD_BYTES:
            raise ScoreboardError(
                f"scoreboard {path} is {info.st_size} bytes, over the "
                f"{MAX_SCOREBOARD_BYTES}-byte cap")
        chunks = []
        remaining = MAX_SCOREBOARD_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw_bytes = b"".join(chunks)
    except ScoreboardError:
        raise
    except OSError as e:
        raise ScoreboardError(f"scoreboard {path} cannot be read: {e}") from e
    finally:
        os.close(fd)
    if len(raw_bytes) > MAX_SCOREBOARD_BYTES:
        raise ScoreboardError(
            f"scoreboard {path} exceeds the {MAX_SCOREBOARD_BYTES}-byte cap")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as e:
        raise ScoreboardError(f"scoreboard {path} is not UTF-8: {e}") from e
    rows = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        raw = raw.strip()
        if not raw:
            continue
        try:
            row = json.loads(raw, object_pairs_hook=_no_duplicate_keys,
                             parse_constant=_reject_constant,
                             parse_float=_finite_float)
        except (ValueError, RecursionError) as e:
            raise ScoreboardError(
                f"scoreboard {path} line {lineno} is corrupt: {e}") from e
        if not isinstance(row, dict):
            raise ScoreboardError(
                f"scoreboard {path} line {lineno} is not a JSON object")
        _check_depth(row, f"scoreboard {path} line {lineno}")
        rows.append(row)
    return rows


def ensure_repo_on_path():
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
