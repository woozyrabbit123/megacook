from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
from collections import OrderedDict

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


class ResponseCache:
    def __init__(self, ttl_seconds=300, max_entries=256, max_bytes=8 * 1024 * 1024, clock=time.time):
        self.ttl = _validate_ttl(ttl_seconds)
        self.max_entries = _validate_limit("max_entries", max_entries)
        self.max_bytes = _validate_limit("max_bytes", max_bytes)
        self.clock = clock
        self._lock = threading.Lock()
        self._items = OrderedDict()
        self._bytes = 0
        self.hits = 0
        self.misses = 0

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
            self._evict(now)

    def _evict(self, now):
        expired = [k for k, (expires, _, _) in self._items.items() if expires <= now]
        for k in expired:
            _, size, _ = self._items.pop(k)
            self._bytes -= size
        while self._items and (len(self._items) > self.max_entries or self._bytes > self.max_bytes):
            _, (_, size, _) = self._items.popitem(last=False)
            self._bytes -= size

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
            return {"entries": len(self._items), "bytes": self._bytes, "hits": self.hits, "misses": self.misses}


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
