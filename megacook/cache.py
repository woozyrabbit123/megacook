from __future__ import annotations

import copy
import hashlib
import json
import math
import os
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
    if isinstance(body, dict) and body.get("cache") is False:
        return True
    if not headers:
        return False
    items = {str(k).lower(): str(v) for k, v in headers.items()} if hasattr(headers, "items") else {}
    cache_control = items.get("cache-control", "").lower()
    flag = items.get("x-megacook-cache", "").lower()
    return "no-store" in cache_control or flag in ("bypass", "no", "off", "0")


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


def events_to_completion(events):
    """Assemble SSE events into a chat-completion body, or None if incomplete.

    Only a stream that ended with ``[DONE]``, carried no error and produced at
    least one choice is complete enough to cache/replay.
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
        try:
            obj = json.loads(text)
        except ValueError:
            return None
        if not isinstance(obj, dict) or obj.get("error"):
            return None
        for key in ("id", "created", "model"):
            if key in obj and key not in meta:
                meta[key] = obj[key]
        if isinstance(obj.get("usage"), dict):
            usage = obj["usage"]
        for choice in obj.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            idx = choice.get("index", 0)
            slot = choices.setdefault(idx, {
                "index": idx, "message": {"role": "assistant", "content": ""},
                "finish_reason": None, "_tools": {}})
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else (
                choice.get("message") if isinstance(choice.get("message"), dict) else {})
            if delta.get("role"):
                slot["message"]["role"] = delta["role"]
            content = delta.get("content")
            if isinstance(content, str):
                slot["message"]["content"] += content
            elif content is not None and not slot["message"]["content"]:
                slot["message"]["content"] = copy.deepcopy(content)
            for i, call in enumerate(delta.get("tool_calls") or []):
                if not isinstance(call, dict):
                    continue
                tslot = slot["_tools"].setdefault(call.get("index", i), {
                    "id": "", "type": "function",
                    "function": {"name": "", "arguments": ""}})
                if call.get("id"):
                    tslot["id"] = call["id"]
                if call.get("type"):
                    tslot["type"] = call["type"]
                fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                if fn.get("name"):
                    tslot["function"]["name"] += fn["name"]
                if isinstance(fn.get("arguments"), str):
                    tslot["function"]["arguments"] += fn["arguments"]
            if isinstance(delta.get("function_call"), dict):
                fc = slot["message"].setdefault("function_call", {"name": "", "arguments": ""})
                if delta["function_call"].get("name"):
                    fc["name"] += delta["function_call"]["name"]
                if isinstance(delta["function_call"].get("arguments"), str):
                    fc["arguments"] += delta["function_call"]["arguments"]
            if choice.get("finish_reason") is not None:
                slot["finish_reason"] = choice["finish_reason"]
    if not saw_done or not choices:
        return None
    out_choices = []
    for idx in sorted(choices, key=lambda k: (0, k) if isinstance(k, int) else (1, str(k))):
        slot = choices[idx]
        tools = slot.pop("_tools")
        if tools:
            slot["message"]["tool_calls"] = [
                tools[k] for k in sorted(tools, key=lambda k: (0, k) if isinstance(k, int) else (1, str(k)))]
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
    def _path(self, key):
        name = hashlib.sha256(str(key).encode()).hexdigest() + ".json"
        return self.directory / name

    def _ensure_dir(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.directory, 0o700)
        except OSError:
            pass

    def _load(self):
        """Load persisted entries; corrupt/expired files are discarded as misses."""
        try:
            self._ensure_dir()
            paths = sorted(self.directory.glob("*.json"))
        except OSError:
            return
        now = self.clock()
        for path in paths:
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                key, expires, value = record["key"], float(record["expires"]), record["value"]
                body = value.get("body") if isinstance(value, dict) else None
                if not isinstance(key, str) or not isinstance(body, dict) \
                        or body.get("error") or not body.get("choices") or expires <= now:
                    raise ValueError("unusable cache record")
                size = len(json.dumps(value, ensure_ascii=False).encode())
            except Exception:  # noqa: BLE001 - corrupt cache must never block startup
                try:
                    path.unlink()
                except OSError:
                    pass
                continue
            old = self._items.pop(key, None)
            if old:
                self._bytes -= old[1]
            self._items[key] = (expires, size, value)
            self._bytes += size
        with self._lock:
            self._evict(now)

    def _persist(self, key, expires, value):
        if self.directory is None:
            return
        try:
            self._ensure_dir()
            atomic_write_text(self._path(key), json.dumps(
                {"key": key, "expires": expires, "value": value}, ensure_ascii=False))
        except OSError:
            pass  # persistence is best-effort; the in-memory entry still serves

    def _forget(self, key):
        if self.directory is None:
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
            if self.directory is not None:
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
        now = self.clock()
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
        blob = json.dumps(value, ensure_ascii=False).encode()
        size = len(blob)
        now = self.clock()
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
        now = self.clock()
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
