from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import stat
import threading
import time
from collections import OrderedDict
from pathlib import Path

from .private_fs import atomic_write_text

# Fields that change the completion and therefore the cache key.
KEY_FIELDS = (
    "model", "messages", "temperature", "top_p", "stop", "seed", "tools", "tool_choice",
    "parallel_tool_calls", "response_format", "frequency_penalty", "presence_penalty",
    "n", "reasoning_effort", "max_tokens", "max_completion_tokens",
)


def cache_opt_out(body, headers) -> bool:
    """True when the caller refuses a cached answer (read or write).

    ``no-store`` forbids storage, ``no-cache`` demands revalidation (this
    cache cannot revalidate, so it must not replay), and ``max-age=0``
    declares any stored response already stale. Directives are matched as
    whole tokens, so lookalikes such as ``x-no-cache`` do not opt out.
    """
    if isinstance(body, dict) and body.get("cache") is False:
        return True
    if not headers:
        return False
    items = {str(k).lower(): str(v) for k, v in headers.items()} if hasattr(headers, "items") else {}
    for directive in items.get("cache-control", "").lower().split(","):
        name, _, value = directive.strip().partition("=")
        if name in ("no-store", "no-cache"):
            return True
        if name == "max-age" and value.strip().strip('"') == "0":
            return True
    flag = items.get("x-megacook-cache", "").strip().lower()
    return flag in ("bypass", "no", "off", "0", "false", "no-store", "no-cache")


def normalize_request(body) -> dict:
    out = {}
    for key in KEY_FIELDS:
        if key in body:
            out[key] = body[key]
    out.setdefault("model", "auto")
    return out


def cache_key(body, agent: str, trust: str, gate: str = "") -> str:
    payload = {
        "agent": agent or "",
        "trust": trust or "public",
        "gate": gate or "",
        "request": normalize_request(body),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _validate_ttl(ttl_seconds) -> float:
    """A TTL must be finite and positive, mirroring config validation.

    NaN/inf TTLs never expire (``expires <= now`` is False for NaN), and
    bool/zero/negative TTLs silently turn the cache off or shrink it to a
    second, so reject them instead of coercing.
    """
    if isinstance(ttl_seconds, bool):
        raise ValueError("ttl_seconds must be a finite number > 0")
    try:
        ttl = float(ttl_seconds)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("ttl_seconds must be a finite number > 0") from None
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError("ttl_seconds must be a finite number > 0")
    return ttl


def _validate_limit(name, value) -> int:
    """An entry/byte limit must be an integer >= 1, mirroring config.

    Bool, fractional, non-finite, zero and negative limits were silently
    coerced by int() (True -> 1, 2.9 -> 2, -5 -> evict everything).
    Integral floats and numeric strings keep working as before.
    """
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= 1")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{name} must be an integer >= 1")
        value = int(value)
    else:
        try:
            value = int(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{name} must be an integer >= 1") from None
    if value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return value


def _sse(obj) -> bytes:
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


def completion_to_events(body: dict) -> list:
    """Render a cached chat-completion JSON body as a valid SSE stream.

    One delta chunk per choice (role, content, tool calls), a finish chunk
    carrying usage when present, then a single ``[DONE]``.
    """
    events = []
    base = {k: body[k] for k in ("id", "created", "model") if k in body}
    base["object"] = "chat.completion.chunk"
    choices = body.get("choices") or []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        delta = {"role": message.get("role") or "assistant"}
        if message.get("content") is not None:
            delta["content"] = message["content"]
        if message.get("tool_calls"):
            delta["tool_calls"] = copy.deepcopy(message["tool_calls"])
        if message.get("function_call"):
            delta["function_call"] = copy.deepcopy(message["function_call"])
        events.append(_sse({**base, "choices": [{
            "index": choice.get("index", 0), "delta": delta,
            "finish_reason": choice.get("finish_reason") or "stop"}]}))
    if isinstance(body.get("usage"), dict):
        events.append(_sse({**base, "choices": [], "usage": copy.deepcopy(body["usage"])}))
    events.append(b"data: [DONE]\n\n")
    return events


def _valid_index(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 0


def _strict_json(text):
    """json.loads that rejects duplicate keys and NaN/Infinity constants."""
    def reject_constant(name):
        raise ValueError(f"non-finite JSON constant {name}")

    def reject_duplicates(pairs):
        obj = {}
        for key, item in pairs:
            if key in obj:
                raise ValueError("duplicate key in stream event")
            obj[key] = item
        return obj

    return json.loads(text, parse_constant=reject_constant,
                      object_pairs_hook=reject_duplicates)


def events_to_completion(events):
    """Assemble SSE events into a chat-completion body, or None if incomplete.

    Only a stream that ended with ``[DONE]``, carried no error and produced at
    least one choice is complete enough to cache/replay.  Any malformed
    event (duplicate keys, non-finite constants, data after ``[DONE]``,
    wrong container/scalar types, mixed content shapes) also returns
    None: assembly must fail closed as "not cacheable", never crash,
    silently drop/truncate part of the answer, or cache coerced types
    that replay as if the provider had sent them.
    """
    choices = {}
    meta = {}
    usage = None
    saw_done = False
    for event in events:
        try:
            lines = event.decode("utf-8").splitlines()
        except (UnicodeDecodeError, AttributeError):
            return None
        data = [line[5:].lstrip() for line in lines if line.startswith("data:")]
        if not data:
            continue
        text = "\n".join(data)
        if text.strip() == "[DONE]":
            saw_done = True
            continue
        if saw_done:
            return None
        try:
            obj = _strict_json(text)
        except (ValueError, RecursionError):
            return None
        if not isinstance(obj, dict) or obj.get("error"):
            return None
        for key in ("id", "created", "model"):
            if key in obj:
                value = obj[key]
                if key == "created":
                    if not _valid_index(value):
                        return None
                elif not isinstance(value, str):
                    return None
                meta.setdefault(key, value)
        if obj.get("usage") is not None:
            if not isinstance(obj["usage"], dict):
                return None
            usage = copy.deepcopy(obj["usage"])
        raw_choices = obj.get("choices")
        if raw_choices is None:
            raw_choices = []
        if not isinstance(raw_choices, list):
            return None
        for choice in raw_choices:
            if not isinstance(choice, dict):
                return None
            idx = choice.get("index", 0)
            if not _valid_index(idx):
                return None
            slot = choices.setdefault(idx, {
                "index": idx, "message": {"role": "assistant", "content": ""},
                "finish_reason": None, "_tools": {}, "_list_content": False})
            if "delta" in choice:
                delta = choice["delta"]
            else:
                delta = choice.get("message")
            if delta is None:
                delta = {}
            if not isinstance(delta, dict):
                return None
            role = delta.get("role")
            if role is not None:
                if not isinstance(role, str):
                    return None
                if role:
                    slot["message"]["role"] = role
            content = delta.get("content")
            if isinstance(content, str):
                if slot["_list_content"] and content:
                    return None
                if not slot["_list_content"]:
                    slot["message"]["content"] += content
            elif isinstance(content, list):
                if not slot["_list_content"] and slot["message"]["content"]:
                    return None
                if not slot["_list_content"]:
                    slot["message"]["content"] = []
                    slot["_list_content"] = True
                slot["message"]["content"] += copy.deepcopy(content)
            elif content is not None:
                return None
            raw_calls = delta.get("tool_calls")
            if raw_calls is None:
                raw_calls = []
            if not isinstance(raw_calls, list):
                return None
            for i, call in enumerate(raw_calls):
                if not isinstance(call, dict):
                    return None
                call_idx = call.get("index", i)
                if not _valid_index(call_idx):
                    return None
                tslot = slot["_tools"].setdefault(call_idx, {
                    "id": "", "type": "function",
                    "function": {"name": "", "arguments": ""}})
                for key in ("id", "type"):
                    if call.get(key) is not None:
                        if not isinstance(call[key], str):
                            return None
                        if call[key]:
                            tslot[key] = call[key]
                fn = call.get("function")
                if fn is None:
                    fn = {}
                if not isinstance(fn, dict):
                    return None
                for key in ("name", "arguments"):
                    if fn.get(key) is not None:
                        if not isinstance(fn[key], str):
                            return None
                        tslot["function"][key] += fn[key]
            raw_fc = delta.get("function_call")
            if raw_fc is not None:
                if not isinstance(raw_fc, dict):
                    return None
                fc = slot["message"].setdefault(
                    "function_call", {"name": "", "arguments": ""})
                for key in ("name", "arguments"):
                    if raw_fc.get(key) is not None:
                        if not isinstance(raw_fc[key], str):
                            return None
                        fc[key] += raw_fc[key]
            finish = choice.get("finish_reason")
            if finish is not None:
                if not isinstance(finish, str):
                    return None
                slot["finish_reason"] = finish
    if not saw_done or not choices:
        return None
    out_choices = []
    for idx in sorted(choices):
        slot = choices[idx]
        slot.pop("_list_content")
        tools = slot.pop("_tools")
        if tools:
            slot["message"]["tool_calls"] = [tools[k] for k in sorted(tools)]
            if not slot["message"]["content"]:
                slot["message"]["content"] = None
        if slot["finish_reason"] is None:
            slot["finish_reason"] = "tool_calls" if tools else "stop"
        out_choices.append(slot)
    body = {**meta, "object": "chat.completion", "choices": out_choices}
    if usage is not None:
        body["usage"] = usage
    return body


def stream_text_and_flags(events):
    """(partial text, saw_tool_call, saw_done, saw_finish) for raw SSE events."""
    text, tool, done, finished = "", False, False, False
    for event in events:
        try:
            lines = event.decode("utf-8").splitlines()
        except (UnicodeDecodeError, AttributeError):
            continue
        data = [line[5:].lstrip() for line in lines if line.startswith("data:")]
        if not data:
            continue
        joined = "\n".join(data)
        if joined.strip() == "[DONE]":
            done = True
            continue
        try:
            obj = json.loads(joined)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        for choice in obj.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason") is not None:
                finished = True
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
            if isinstance(delta.get("content"), str):
                text += delta["content"]
            if delta.get("tool_calls") or delta.get("function_call"):
                tool = True
    return text, tool, done, finished


def continuation_suffix(partial: str, continued: str) -> str:
    """The part of ``continued`` that is new after ``partial`` (no duplication)."""
    if continued.startswith(partial):
        return continued[len(partial):]
    for overlap in range(min(len(partial), len(continued)), 0, -1):
        if partial.endswith(continued[:overlap]):
            return continued[overlap:]
    return continued


class ResponseCache:
    def __init__(self, ttl_seconds=300, max_entries=256, max_bytes=8 * 1024 * 1024,
                 clock=time.time, directory=None):
        self.ttl = _validate_ttl(ttl_seconds)
        self.max_entries = _validate_limit("max_entries", max_entries)
        self.max_bytes = _validate_limit("max_bytes", max_bytes)
        self.clock = clock
        self.directory = Path(directory).expanduser() if directory else None
        self._lock = threading.Lock()
        self._items = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0
        if self.directory is not None:
            self._load()

    # -- optional on-disk persistence (opt-in; separate from quota data) --
    # A persisted record is the value plus a small {"key","expires"} wrapper,
    # so a record file larger than max_bytes + this slack is one this cache
    # could never have written and is not read at all.
    _RECORD_SLACK_BYTES = 8192

    def _path(self, key):
        name = hashlib.sha256(str(key).encode()).hexdigest() + ".json"
        return self.directory / name

    def _now(self):
        """Finite clock reading, or None: a NaN/inf clock must neither serve
        nor store entries (``expires <= nan`` is always False, so entries
        would never expire)."""
        try:
            now = self.clock()
        except Exception:  # noqa: BLE001 - a broken clock is a cache miss
            return None
        if isinstance(now, bool) or not isinstance(now, (int, float)) \
                or not math.isfinite(now):
            return None
        return float(now)

    def _directory_is_link(self):
        try:
            return stat.S_ISLNK(os.lstat(self.directory).st_mode)
        except OSError:
            return False

    def _ensure_dir(self):
        # Refuse a planted symlink (or non-directory) at the cache path:
        # mkdir(exist_ok=True) + chmod would otherwise follow it and
        # chmod/write/delete through the link target.
        try:
            info = os.lstat(self.directory)
        except FileNotFoundError:
            self.directory.mkdir(parents=True, exist_ok=True)
            info = os.lstat(self.directory)
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise OSError("cache directory is not a real directory")
        try:
            os.chmod(self.directory, 0o700)
        except OSError:
            pass

    def _read_record(self, path):
        """Read one record file without following planted links.

        O_NOFOLLOW refuses symlinks, O_NONBLOCK keeps a planted FIFO from
        blocking startup, fstat requires a private regular file, and the
        read is capped at max_bytes + wrapper slack so a huge planted file
        cannot OOM the parent.  Strict JSON: NaN/Infinity literals and
        duplicate keys are rejected, not coerced.
        """
        cap = self.max_bytes + self._RECORD_SLACK_BYTES
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0))
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 \
                    or info.st_size > cap:
                raise ValueError("unusable cache record file")
            chunks, total = [], 0
            while total <= cap:
                chunk = os.read(fd, min(65536, cap + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
            if total > cap:
                raise ValueError("oversized cache record file")
        finally:
            os.close(fd)

        def _reject_constant(name):
            raise ValueError(f"non-finite JSON constant {name}")

        def _reject_duplicates(pairs):
            obj = {}
            for k, v in pairs:
                if k in obj:
                    raise ValueError("duplicate key in cache record")
                obj[k] = v
            return obj

        return json.loads(b"".join(chunks).decode("utf-8"),
                          parse_constant=_reject_constant,
                          object_pairs_hook=_reject_duplicates)

    def _load(self):
        """Load persisted entries; anything this cache could not have
        written is discarded as a miss (a miss is always safe)."""
        try:
            self._ensure_dir()
            paths = list(self.directory.glob("*.json"))
        except OSError:
            return
        now = self._now()
        if now is None:
            return  # leave records for a start with a sane clock
        # Keep only the newest max_entries records; forget the rest unread
        # so load work/memory stay bounded however many files were planted.
        candidates = []
        for path in paths:
            try:
                candidates.append((path.lstat().st_mtime, path.name, path))
            except OSError:
                continue
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, _, path in candidates[self.max_entries:]:
            try:
                path.unlink()
            except OSError:
                pass
        # Oldest first, so eviction order matches entry age.
        for _, _, path in reversed(candidates[:self.max_entries]):
            try:
                record = self._read_record(path)
                if not isinstance(record, dict):
                    raise ValueError("unusable cache record")
                key, expires, value = record["key"], record["expires"], record["value"]
                body = value.get("body") if isinstance(value, dict) else None
                # Expiry must be a real finite number this cache could have
                # written: in the future, but no further out than its own
                # TTL (plus a second of clock granularity).  NaN/inf/string/
                # bool expiries previously loaded and never expired.
                if not isinstance(key, str) or not key \
                        or path.name != self._path(key).name \
                        or isinstance(expires, bool) \
                        or not isinstance(expires, (int, float)) \
                        or not math.isfinite(expires) \
                        or not now < expires <= now + self.ttl + 1.0 \
                        or not isinstance(body, dict) \
                        or body.get("error") or not body.get("choices"):
                    raise ValueError("unusable cache record")
                size = len(json.dumps(value, ensure_ascii=False,
                                      allow_nan=False).encode())
                if size > self.max_bytes:
                    raise ValueError("oversized cache record")
            except Exception:  # noqa: BLE001 - corrupt cache must never block startup
                try:
                    path.unlink()
                except OSError:
                    pass
                continue
            old = self._items.pop(key, None)
            if old:
                self._bytes -= old[1]
            self._items[key] = (float(expires), size, value)
            self._bytes += size
            self._evict(now)  # stay within byte/entry caps throughout load

    def _persist(self, key, expires, value):
        if self.directory is None:
            return
        try:
            self._ensure_dir()
            atomic_write_text(self._path(key), json.dumps(
                {"key": key, "expires": expires, "value": value},
                ensure_ascii=False, allow_nan=False))
        except (OSError, TypeError, ValueError):
            pass  # persistence is best-effort; the in-memory entry still serves

    def _forget(self, key):
        if self.directory is None or self._directory_is_link():
            return
        try:
            self._path(key).unlink()
        except OSError:
            pass

    def clear(self):
        with self._lock:
            removed = len(self._items)
            self._items.clear()
            self._bytes = 0
            if self.directory is not None and not self._directory_is_link():
                try:
                    for path in self.directory.glob("*.json"):
                        try:
                            path.unlink()
                            removed = max(removed, 0)
                        except OSError:
                            pass
                except OSError:
                    pass
            return removed

    def get(self, key):
        now = self._now()
        if now is None:
            with self._lock:
                self.misses += 1
            return None
        with self._lock:
            item = self._items.get(key)
            if item is None:
                self.misses += 1
                return None
            expires, size, value = item
            if expires <= now:
                self._items.pop(key, None)
                self._bytes -= size
                self._forget(key)
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(value)

    def put(self, key, value):
        body = value.get("body") if isinstance(value, dict) and isinstance(value.get("body"), dict) else value
        if not isinstance(value, dict) or not isinstance(body, dict) or body.get("error") or not body.get("choices"):
            return
        try:
            blob = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        except (TypeError, ValueError):
            return  # unserialisable / non-finite bodies are never cached
        size = len(blob)
        now = self._now()
        if now is None:
            return
        with self._lock:
            if size > self.max_bytes:
                return
            old = self._items.pop(key, None)
            if old:
                self._bytes -= old[1]
            self._items[key] = (now + self.ttl, size, copy.deepcopy(value))
            self._bytes += size
            self._persist(key, now + self.ttl, value)
            self._evict(now)

    def _evict(self, now):
        expired = [k for k, (expires, _, _) in self._items.items() if expires <= now]
        for k in expired:
            _, size, _ = self._items.pop(k)
            self._bytes -= size
            self._forget(k)
        while self._items and (len(self._items) > self.max_entries or self._bytes > self.max_bytes):
            k, (_, size, _) = self._items.popitem(last=False)
            self._bytes -= size
            self._forget(k)

    def reconfigure(self, ttl_seconds=None, max_entries=None, max_bytes=None):
        """Apply new limits in place, keeping entries and counters.

        Shrinking evicts immediately so the cache never retains more than the
        new limits allow. A new TTL applies to entries written afterwards;
        existing entries keep the expiry they were stored with.
        """
        # Validate/convert and read the clock before mutating anything, so a
        # bad argument or clock error leaves the old limits fully intact.
        ttl = None if ttl_seconds is None else _validate_ttl(ttl_seconds)
        entries = None if max_entries is None else _validate_limit("max_entries", max_entries)
        nbytes = None if max_bytes is None else _validate_limit("max_bytes", max_bytes)
        now = self._now()
        if now is None:
            raise ValueError("clock must return a finite number")
        with self._lock:
            if ttl is not None:
                self.ttl = ttl
            if entries is not None:
                self.max_entries = entries
            if nbytes is not None:
                self.max_bytes = nbytes
            self._evict(now)

    def snapshot(self):
        with self._lock:
            return {"entries": len(self._items), "bytes": self._bytes, "hits": self.hits,
                    "misses": self.misses, "persistent": self.directory is not None,
                    "directory": str(self.directory) if self.directory else None,
                    "ttl_seconds": self.ttl, "max_entries": self.max_entries,
                    "max_bytes": self.max_bytes}


class Inflight:
    """Coalesce identical in-flight work. Keys must already include agent and trust."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pending = {}

    def lead(self, key):
        with self._lock:
            slot = self._pending.get(key)
            if slot is None:
                slot = {"event": threading.Event(), "result": None, "error": None}
                self._pending[key] = slot
                return True, slot
            return False, slot

    def finish(self, key, slot, result=None, error=None):
        if slot["event"].is_set():
            return
        slot["result"] = result
        slot["error"] = error
        slot["event"].set()
        with self._lock:
            if self._pending.get(key) is slot:
                self._pending.pop(key, None)

    def wait(self, slot, timeout):
        if not slot["event"].wait(timeout):
            raise TimeoutError("coalesced request timed out")
        if slot["error"] is not None:
            raise slot["error"]
        return copy.deepcopy(slot["result"])


# -- prune report (read-only) ---------------------------------------------------
# ResponseCache(directory=...) deletes expired/corrupt files on load and
# `megacook cache clear` deletes everything; neither can answer "how much
# would pruning reclaim" first. prune_report() scans a persistent cache
# directory without constructing ResponseCache: it creates/deletes nothing,
# follows no symlinks, returns no keys or cached bodies, and bounds its scan.
# A record counts live/expired only if ResponseCache._load would accept it
# (strict JSON, private regular file, filename bound to its key, usable
# body); anything _load would discard is corrupt/reclaimable here too, so
# the report never calls reclaimable bytes live. The one _load rule not
# mirrored is the TTL window: the report has no configured TTL, so a
# far-future expiry counts live.
def prune_report(directory, *, now=None, limit=10000) -> dict:
    if isinstance(now, bool) or (now is not None
                                 and not isinstance(now, (int, float))):
        raise ValueError("now must be a finite timestamp")
    moment = time.time() if now is None else float(now)
    if not math.isfinite(moment):
        # A NaN/inf clock would silently report every expired file as live.
        raise ValueError("now must be a finite timestamp")
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("limit must be an integer")
    limit = max(1, min(limit, 1_000_000))
    root = Path(directory).expanduser() if directory else None
    out = {"directory": str(root) if root else None, "exists": False,
           "files": 0, "live": 0, "expired": 0, "corrupt": 0, "other": 0,
           "bytes_total": 0, "bytes_reclaimable": 0,
           "oldest_expiry": None, "next_expiry": None, "truncated": False,
           "deletes_nothing": True, "creates_nothing": True}
    if root is None:
        return out
    # Open the directory itself with O_NOFOLLOW and scan/open entries
    # relative to that fd: a root swapped for a symlink after a path check
    # must not redirect the scan, and entries cannot escape the opened dir.
    try:
        root_fd = os.open(root, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                          | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return out
    try:
        out["exists"] = True
        try:
            names = []
            with os.scandir(root_fd) as it:
                for entry in it:
                    names.append(entry.name)
                    if len(names) > limit:
                        break
            names.sort()
        except OSError:
            out["exists"] = False
            return out
        for name in names:
            if out["files"] + out["other"] >= limit:
                out["truncated"] = True
                break
            try:
                info = os.stat(name, dir_fd=root_fd, follow_symlinks=False)
            except OSError:
                out["files"] += 1
                out["corrupt"] += 1
                continue
            if not stat.S_ISREG(info.st_mode) or not name.endswith(".json") \
                    or len(name) <= len(".json"):
                out["other"] += 1
                continue
            out["files"] += 1
            size = info.st_size
            try:
                if size > 16 * 1024 * 1024:
                    raise ValueError("cache record too large to inspect")
                # O_NOFOLLOW + O_NONBLOCK + a bounded read on the opened fd:
                # an entry swapped for a symlink/FIFO/huge file after stat
                # must not be followed, block the scan, or be read unbounded.
                fd = os.open(name, os.O_RDONLY
                             | getattr(os, "O_NOFOLLOW", 0)
                             | getattr(os, "O_NONBLOCK", 0), dir_fd=root_fd)
                try:
                    opened = os.fstat(fd)
                    size = opened.st_size
                    if not stat.S_ISREG(opened.st_mode) \
                            or opened.st_nlink != 1 \
                            or size > 16 * 1024 * 1024:
                        raise ValueError("unusable cache record file")
                    chunks, total = [], 0
                    while total <= 16 * 1024 * 1024:
                        chunk = os.read(fd, min(65536,
                                                16 * 1024 * 1024 + 1 - total))
                        if not chunk:
                            break
                        chunks.append(chunk)
                        total += len(chunk)
                    if total > 16 * 1024 * 1024:
                        raise ValueError("cache record too large to inspect")
                finally:
                    os.close(fd)

                def _reject_constant(constant):
                    raise ValueError(f"non-finite JSON constant {constant}")

                def _reject_duplicates(pairs):
                    obj = {}
                    for key, item in pairs:
                        if key in obj:
                            raise ValueError("duplicate key in cache record")
                        obj[key] = item
                    return obj

                record = json.loads(b"".join(chunks).decode("utf-8"),
                                    parse_constant=_reject_constant,
                                    object_pairs_hook=_reject_duplicates)
                if not isinstance(record, dict):
                    raise ValueError("unusable cache record")
                key, expires, value = (record["key"], record["expires"],
                                       record["value"])
                body = value.get("body") if isinstance(value, dict) else None
                if not isinstance(key, str) or not key \
                        or name != hashlib.sha256(key.encode()).hexdigest() \
                        + ".json" \
                        or isinstance(expires, bool) \
                        or not isinstance(expires, (int, float)) \
                        or not math.isfinite(expires) \
                        or not isinstance(body, dict) \
                        or body.get("error") or not body.get("choices"):
                    raise ValueError("unusable cache record")
                expires = float(expires)
            except Exception:  # noqa: BLE001 - corrupt cache is a count
                out["corrupt"] += 1
                out["bytes_total"] += size
                out["bytes_reclaimable"] += size
                continue
            out["bytes_total"] += size
            if expires <= moment:
                out["expired"] += 1
                out["bytes_reclaimable"] += size
                if out["oldest_expiry"] is None \
                        or expires < out["oldest_expiry"]:
                    out["oldest_expiry"] = expires
            else:
                out["live"] += 1
                if out["next_expiry"] is None or expires < out["next_expiry"]:
                    out["next_expiry"] = expires
        return out
    finally:
        os.close(root_fd)

def main(argv=None) -> int:
    """``python3 -m megacook.cache prune-report DIRECTORY`` (read-only)."""
    import argparse

    parser = argparse.ArgumentParser(prog="python3 -m megacook.cache")
    sub = parser.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("prune-report",
                        help="expired/corrupt/reclaimable bytes; deletes nothing")
    pr.add_argument("directory")
    args = parser.parse_args(argv)
    print(json.dumps(prune_report(args.directory), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
