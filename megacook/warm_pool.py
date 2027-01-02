"""Warm worker pool: prefix/KV-cache keying, lease-aware reuse, compaction.

A worker that already holds a model's system prompt + memory in its KV
cache can answer the next matching request without re-prefilling that
prefix. This module is the registry that makes that reuse safe:

* ``prefix_cache_key`` hashes (model, system prompt, memory, tools) into a
  deterministic, content-free key. Only the digest ever leaves this
  module; prompts and memory are never stored, logged or echoed.
* ``WarmPool`` is a bounded LRU registry of warm workers keyed by that
  digest. Checkout is lease-based: a checked-out worker cannot be handed
  to a second caller until it is checked back in. Idle workers are
  evicted least-recently-used first, and a kill-switch hook can refuse
  every checkout (fail closed: a hook that raises also refuses).
* ``compact_context`` shrinks a message list to a hard byte budget,
  keeping system/developer head messages and the latest turn, replacing
  dropped middle turns with a counts-only marker. Malformed input fails
  closed with ``ValueError``; content that cannot fit returns ``None``.

Linux only, no network, no paid anything. This module never touches the
kill switch, £0 wall, sendguard, leases elsewhere, or the yes-gate; it
only *reads* a caller-supplied kill-switch check.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from collections import OrderedDict

# Hard bounds: a prefix bigger than this is not a cacheable prefix, it is
# an accident or an attack. Refuse rather than hash unbounded input.
MAX_PREFIX_BYTES = 4 * 1024 * 1024
MAX_MODEL_CHARS = 256
MAX_WORKERS = 1024
MAX_IDLE_SECONDS = 24 * 3600


def _check_text(name, value, *, allow_empty=False):
    if not isinstance(value, str) or isinstance(value, bool):
        raise ValueError(f"{name} must be a string")
    if not allow_empty and not value:
        raise ValueError(f"{name} must not be empty")
    if len(value.encode("utf-8", "surrogatepass")) > MAX_PREFIX_BYTES:
        raise ValueError(f"{name} exceeds prefix size bound")
    return value


def prefix_cache_key(model, system_prompt, memory="", tools=None, *,
                     tokenizer_version="", context_version="",
                     compaction_version="", route="", repo_id="") -> str:
    """Deterministic digest key for a cacheable prefix.

    Length-prefixed fields so no field boundary can be forged by crafted
    content (``("ab", "c")`` never collides with ``("a", "bc")``). The
    result is hex only and reveals nothing about the inputs.
    """
    _check_text("model", model)
    if len(model) > MAX_MODEL_CHARS:
        raise ValueError("model exceeds length bound")
    _check_text("system_prompt", system_prompt, allow_empty=True)
    _check_text("memory", memory, allow_empty=True)
    if tools is None:
        tools_blob = b""
    else:
        if not isinstance(tools, list):
            raise ValueError("tools must be a list or None")
        try:
            tools_blob = json.dumps(
                tools, sort_keys=True, ensure_ascii=False,
                separators=(",", ":")).encode("utf-8", "surrogatepass")
        except (TypeError, ValueError, RecursionError):
            raise ValueError("tools must be JSON-serialisable") from None
        if len(tools_blob) > MAX_PREFIX_BYTES:
            raise ValueError("tools exceeds prefix size bound")
    for name, value in (("tokenizer_version", tokenizer_version),
                        ("context_version", context_version),
                        ("compaction_version", compaction_version),
                        ("route", route), ("repo_id", repo_id)):
        _check_text(name, value, allow_empty=True)
        if len(value) > MAX_MODEL_CHARS:
            raise ValueError(f"{name} exceeds length bound")
    digest = hashlib.sha256()
    digest.update(b"megacook-warm-prefix-v2")
    for field in (model.encode("utf-8", "surrogatepass"),
                  tokenizer_version.encode("utf-8", "surrogatepass"),
                  system_prompt.encode("utf-8", "surrogatepass"),
                  memory.encode("utf-8", "surrogatepass"),
                  tools_blob,
                  context_version.encode("utf-8", "surrogatepass"),
                  compaction_version.encode("utf-8", "surrogatepass"),
                  route.encode("utf-8", "surrogatepass"),
                  repo_id.encode("utf-8", "surrogatepass")):
        digest.update(len(field).to_bytes(8, "big"))
        digest.update(field)
    return digest.hexdigest()


def _hash_text(value):
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()


def _hash_tools(tools):
    if tools is None:
        return _hash_text("")
    if not isinstance(tools, list):
        raise ValueError("tools must be a list or None")
    try:
        blob = json.dumps(tools, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":")).encode(
                              "utf-8", "surrogatepass")
    except (TypeError, ValueError, RecursionError):
        raise ValueError("tools must be JSON-serialisable") from None
    if len(blob) > MAX_PREFIX_BYTES:
        raise ValueError("tools exceeds prefix size bound")
    return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class PrefixKey:
    """Cookie router lock key (v=1): hashes only, never raw content.

    Frozen and hashable, so it can key dicts/locks directly. Build it
    with :meth:`from_raw`; the raw system prompt, memory and tools are
    hashed in and never stored or echoed.
    """
    model: str
    system_hash: str
    tools_hash: str
    tokenizer: str = ""
    memory_hash: str = ""
    context_version: str = ""
    compaction_version: str = ""
    route: str = ""
    repo_id: str = ""
    v: int = 1

    def __post_init__(self):
        if self.v != 1 or isinstance(self.v, bool):
            raise ValueError("PrefixKey v must be 1")
        for name in ("system_hash", "tools_hash", "memory_hash"):
            value = getattr(self, name)
            if name == "memory_hash" and value == "":
                continue
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"{name} must be a sha256 hex digest")
            try:
                int(value, 16)
            except ValueError:
                raise ValueError(
                    f"{name} must be a sha256 hex digest") from None
        _check_text("model", self.model)
        for name in ("tokenizer", "context_version", "compaction_version",
                     "route", "repo_id"):
            value = getattr(self, name)
            _check_text(name, value, allow_empty=True)
            if len(value) > MAX_MODEL_CHARS:
                raise ValueError(f"{name} exceeds length bound")
        if len(self.model) > MAX_MODEL_CHARS:
            raise ValueError("model exceeds length bound")

    @classmethod
    def from_hashes(cls, model, system_hash, tools_hash, *,
                    tokenizer="", tokenizer_version=None, memory_hash="",
                    context_version="", compaction_version="", route="",
                    repo_id=""):
        """Build from precomputed hashes (router never hands raw text)."""
        if tokenizer_version is not None:
            if tokenizer and tokenizer != tokenizer_version:
                raise ValueError("tokenizer and tokenizer_version differ")
            tokenizer = tokenizer_version
        return cls(model=model, system_hash=system_hash,
                   tools_hash=tools_hash, tokenizer=tokenizer,
                   memory_hash=memory_hash, context_version=context_version,
                   compaction_version=compaction_version, route=route,
                   repo_id=repo_id)

    @classmethod
    def from_raw(cls, model, system_prompt, memory="", tools=None, *,
                 tokenizer="", tokenizer_version=None, context_version="",
                 compaction_version="", route="", repo_id=""):
        """Build from raw inputs; only their hashes are kept."""
        _check_text("model", model)
        _check_text("system_prompt", system_prompt, allow_empty=True)
        _check_text("memory", memory, allow_empty=True)
        if tokenizer_version is not None:
            if tokenizer and tokenizer != tokenizer_version:
                raise ValueError("tokenizer and tokenizer_version differ")
            tokenizer = tokenizer_version
        return cls(system_hash=_hash_text(system_prompt),
                   tools_hash=_hash_tools(tools),
                   memory_hash=_hash_text(memory), model=model,
                   tokenizer=tokenizer, context_version=context_version,
                   compaction_version=compaction_version, route=route,
                   repo_id=repo_id)

    @property
    def tokenizer_version(self):
        return self.tokenizer

    def digest(self) -> str:
        """Stable pool-internal digest over every field, length-prefixed."""
        digest = hashlib.sha256()
        digest.update(b"megacook-prefix-key-v1")
        for field in (str(self.v), self.system_hash, self.tools_hash,
                      self.memory_hash, self.model, self.tokenizer,
                      self.context_version, self.compaction_version,
                      self.route, self.repo_id):
            blob = field.encode("utf-8", "surrogatepass")
            digest.update(len(blob).to_bytes(8, "big"))
            digest.update(blob)
        return digest.hexdigest()



class WarmPoolRefused(RuntimeError):
    """Work refused (kill switch on / pool shut down). Fail closed."""


@dataclass
class Lease:
    """A checked-out warm worker. Release it, or use as a context manager.

    ``worker`` is the warm worker; on a cold fallback the caller builds
    its own worker when ``try_checkout`` returns ``None``.
    """
    key: object  # str digest or PrefixKey, as checked out
    worker: object
    token: str
    _pool: object = None
    _digest: str = ""

    def release(self, ok=True) -> bool:
        if self._pool is None:
            return False
        done = self._pool.release(self, ok=ok)
        return done

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        # Dirty on exception: invalidate, never check a failed worker in.
        self.release(ok=exc_type is None)
        return False


class _Entry:
    __slots__ = ("worker", "last_used", "lease")

    def __init__(self, worker, now):
        self.worker = worker
        self.last_used = now
        self.lease = None  # token string while checked out


class WarmPool:
    """Bounded LRU registry of warm workers, one per prefix key.

    ``kill_switch_check`` is a zero-arg callable returning True when the
    kill switch is on. Checkout refuses (returns ``None``) while it is
    on, and also if the check itself raises: fail closed, never guess.
    """

    def __init__(self, max_workers=64, idle_ttl_seconds=900,
                 kill_switch_check=None, clock=time.monotonic):
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) \
                or not 1 <= max_workers <= MAX_WORKERS:
            raise ValueError("max_workers out of bounds")
        if isinstance(idle_ttl_seconds, bool) \
                or not isinstance(idle_ttl_seconds, (int, float)) \
                or not 0 < idle_ttl_seconds <= MAX_IDLE_SECONDS:
            raise ValueError("idle_ttl_seconds out of bounds")
        self._max = max_workers
        self._ttl = float(idle_ttl_seconds)
        self._kill = kill_switch_check or (lambda: False)
        self._clock = clock
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._executor = None
        self._shutdown = False
        self._entries: "OrderedDict[str, _Entry]" = OrderedDict()
        self._stats = {"hits": 0, "misses": 0, "evictions": 0,
                       "refused_kill_switch": 0, "refused_leased": 0, "invalidated": 0}

    def _killed(self) -> bool:
        try:
            return bool(self._kill())
        except Exception:
            return True  # unknown state refuses; never assume safe

    @staticmethod
    def _check_key(key):
        """Normalise a str digest or PrefixKey to the internal digest."""
        if isinstance(key, PrefixKey):
            return key.digest()
        if not isinstance(key, str) or len(key) != 64:
            raise ValueError("key must be a prefix_cache_key digest")
        try:
            int(key, 16)
        except ValueError:
            raise ValueError("key must be a prefix_cache_key digest") from None
        return key

    def _evict_idle_locked(self, now):
        stale = [k for k, e in self._entries.items()
                 if e.lease is None and now - e.last_used > self._ttl]
        for key in stale:
            del self._entries[key]
            self._stats["evictions"] += 1

    def register(self, key, worker) -> bool:
        """Offer a warm worker for ``key``. False if refused.

        Refused when the kill switch is on, when a worker for the key is
        currently leased out (never replace a worker mid-flight), or when
        the pool is full of leased workers. Evicts LRU idle workers to
        make room.
        """
        key = self._check_key(key)
        if worker is None:
            raise ValueError("worker must not be None")
        if self._killed():
            with self._lock:
                self._stats["refused_kill_switch"] += 1
            return False
        now = self._clock()
        with self._lock:
            self._evict_idle_locked(now)
            existing = self._entries.get(key)
            if existing is not None and existing.lease is not None:
                self._stats["refused_leased"] += 1
                return False
            if existing is None:
                while len(self._entries) >= self._max:
                    victim = next((k for k, e in self._entries.items()
                                   if e.lease is None), None)
                    if victim is None:
                        return False  # everything leased; stay bounded
                    del self._entries[victim]
                    self._stats["evictions"] += 1
            self._entries[key] = _Entry(worker, now)
            self._entries.move_to_end(key)
            return True

    def checkout(self, key):
        """Lease the warm worker for ``key``.

        Returns ``(worker, lease_token)`` or ``None`` on miss, while the
        worker is already leased, or while the kill switch is on.
        """
        key = self._check_key(key)
        if self._killed():
            with self._lock:
                self._stats["refused_kill_switch"] += 1
            return None
        now = self._clock()
        with self._lock:
            self._evict_idle_locked(now)
            entry = self._entries.get(key)
            if entry is None:
                self._stats["misses"] += 1
                return None
            if entry.lease is not None:
                self._stats["refused_leased"] += 1
                return None
            entry.lease = secrets.token_hex(16)
            entry.last_used = now
            self._entries.move_to_end(key)
            self._stats["hits"] += 1
            return entry.worker, entry.lease

    def checkin(self, key, lease_token) -> bool:
        """Return a leased worker. Only the exact lease token is accepted."""
        key = self._check_key(key)
        if not isinstance(lease_token, str) or not lease_token:
            return False
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.lease is None:
                return False
            if not secrets.compare_digest(entry.lease, lease_token):
                return False
            entry.lease = None
            entry.last_used = self._clock()
            self._cond.notify_all()
            self._entries.move_to_end(key)
            return True

    def drop(self, key) -> bool:
        """Remove an idle worker (e.g. it died). Leased workers stay."""
        key = self._check_key(key)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.lease is not None:
                return False
            del self._entries[key]
            return True

    def try_checkout(self, key, deadline_ms=0):
        """Cookie router contract: non-blocking lease or cold fallback.

        Returns a ``Lease`` if a warm worker for ``key`` is free, else
        ``None`` (caller falls back to a cold worker). With
        ``deadline_ms > 0`` waits at most that long for a leased worker
        to be returned; never blocks past the deadline, never queues
        unboundedly. Kill switch on (or unreadable) returns ``None``.
        """
        original_key = key
        key = self._check_key(key)
        if isinstance(deadline_ms, bool) \
                or not isinstance(deadline_ms, (int, float)) \
                or not 0 <= deadline_ms <= 60_000:
            raise ValueError("deadline_ms out of bounds")
        if self._killed():
            with self._lock:
                self._stats["refused_kill_switch"] += 1
            return None
        end = self._clock() + deadline_ms / 1000.0
        with self._cond:
            while True:
                now = self._clock()
                self._evict_idle_locked(now)
                entry = self._entries.get(key)
                if entry is not None and entry.lease is None:
                    entry.lease = secrets.token_hex(16)
                    entry.last_used = now
                    self._entries.move_to_end(key)
                    self._stats["hits"] += 1
                    return Lease(key=original_key, worker=entry.worker,
                                 token=entry.lease, _pool=self, _digest=key)
                remaining = end - now
                if remaining <= 0 or entry is None:
                    # Cold fallback immediately on a miss; only a leased
                    # (present but busy) worker is worth a bounded wait.
                    self._stats["misses" if entry is None
                                else "refused_leased"] += 1
                    return None
                self._cond.wait(timeout=remaining)
                if self._killed():
                    self._stats["refused_kill_switch"] += 1
                    return None

    def submit(self, fn, *args, **kwargs) -> Future:
        """Executor contract: ``submit(fn, *args) -> Future``.

        Injectable wherever a ``concurrent.futures.Executor`` is expected.
        Bounded thread pool sized to ``max_workers``. While the kill
        switch is on (or after ``shutdown``) returns a Future already
        failed with ``WarmPoolRefused`` instead of running the work.
        """
        if not callable(fn):
            raise ValueError("fn must be callable")
        future = Future()
        if self._killed():
            with self._lock:
                self._stats["refused_kill_switch"] += 1
            future.set_exception(WarmPoolRefused("kill switch on"))
            return future
        with self._lock:
            if self._shutdown:
                future.set_exception(WarmPoolRefused("pool shut down"))
                return future
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=self._max, thread_name_prefix="warm-pool")
            executor = self._executor
        return executor.submit(fn, *args, **kwargs)

    def shutdown(self, wait=True):
        with self._lock:
            self._shutdown = True
            executor, self._executor = self._executor, None
            self._cond.notify_all()
        if executor is not None:
            executor.shutdown(wait=wait)

    def snapshot(self) -> dict:
        """Counts only: never keys' contents, never worker internals."""
        with self._lock:
            leased = sum(1 for e in self._entries.values()
                         if e.lease is not None)
            return {"workers": len(self._entries), "leased": leased,
                    "max_workers": self._max, **self._stats}

    # --- Cookie router compatibility aliases ---
    def warm(self, key, worker) -> bool:
        """Alias for register(): offer a warm worker for ``key``."""
        return self.register(key, worker)

    def stats(self) -> dict:
        """Alias for snapshot()."""
        return self.snapshot()

    def close(self, wait=True):
        """Alias for shutdown()."""
        self.shutdown(wait=wait)

    def release(self, lease, ok=True) -> bool:
        """Return a Lease. ``ok=False`` = dirty worker: evict, never reuse.

        Only the exact lease token is honoured; a stale or foreign lease
        changes nothing and returns False.
        """
        if not isinstance(ok, bool):
            raise ValueError("ok must be a bool")
        if not isinstance(lease, Lease) or lease._pool is not self:
            return False
        key = lease._digest or self._check_key(lease.key)
        if ok:
            done = self.checkin(key, lease.token)
        else:
            with self._lock:
                entry = self._entries.get(key)
                if entry is None or entry.lease is None or \
                        not secrets.compare_digest(entry.lease, lease.token):
                    return False
                del self._entries[key]
                self._stats["invalidated"] += 1
                self._cond.notify_all()
            done = True
        if done:
            lease._pool = None
        return done


def _message_bytes(message) -> int:
    return len(json.dumps(message, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")).encode(
                              "utf-8", "surrogatepass"))


def compact_context(messages, budget_bytes):
    """Fit ``messages`` into a hard byte budget, head+tail preserved.

    System/developer messages and the latest user turn (last user message
    and everything after it) are never dropped. Oldest middle messages go
    first, replaced by one counts-only marker. Returns
    ``(messages, dropped_count)``, or ``None`` when even the protected
    content exceeds the budget. Malformed input raises ``ValueError``:
    compaction must never silently mangle a conversation it cannot read.
    """
    if isinstance(budget_bytes, bool) \
            or not isinstance(budget_bytes, int) or budget_bytes <= 0:
        raise ValueError("budget_bytes must be a positive int")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for message in messages:
        if not isinstance(message, dict) \
                or not isinstance(message.get("role"), str) \
                or "content" not in message:
            raise ValueError("each message needs a role and content")
        try:
            _message_bytes(message)
        except (TypeError, ValueError, RecursionError):
            raise ValueError("messages must be JSON-serialisable") from None

    last_user = max((i for i, m in enumerate(messages)
                     if m["role"] == "user"), default=None)
    if last_user is None:
        before, tail = list(messages), []
    else:
        before, tail = messages[:last_user], list(messages[last_user:])
    head = [m for m in before if m["role"] in ("system", "developer")]
    middle = [m for m in before if m["role"] not in ("system", "developer")]

    def build(kept, dropped):
        out = list(head)
        if dropped:
            out.append({"role": "system", "content": (
                f"[megacook: {dropped} earlier message(s) compacted "
                "to fit the context budget]")})
        out.extend(kept)
        out.extend(tail)
        return out

    def size(kept, dropped):
        return sum(_message_bytes(m) for m in build(kept, dropped))

    kept = list(middle)
    dropped = 0
    while kept and size(kept, dropped) > budget_bytes:
        kept.pop(0)
        dropped += 1
    if size(kept, dropped) > budget_bytes:
        return None
    return build(kept, dropped), dropped
