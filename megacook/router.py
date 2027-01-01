from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request

from .cache import (
    Inflight, ResponseCache, cache_key, cache_opt_out, completion_to_events,
    continuation_suffix, events_to_completion, stream_text_and_flags,
)
from .context import (
    MAX_TOKEN_COUNT, compact_messages, estimate_message_tokens,
    estimate_request_tokens, is_context_length_error,
)
from . import __version__
from .config import ConfigError, check_free
from .local_models import local_providers
from .privacy import (
    agent_identity, classify_trust, content_source_label, kill_switch_on, load_denylist,
    local_only_private, no_personal_context_ok, personal_source_markers, redact_messages,
    redact_tools, redact_value, training_data_ok,
)
from .routing import adaptive_order, classify_task, order_for_task, provider_allows
from .sendtools import (
    assemble_tool_calls, check_send_call, enforce_completion, event_has_tool_calls,
    is_send_tool, parse_sse_obj, refusal_events, request_has_send_tools,
)
from .structured import (
    model_lacks, previous_content, repair_work, required_capabilities,
    validate_completion,
)
from .config import ENV_NAME, load as load_config, provider_allowed, state_dir
from .store import PRIORITIES, model_key
from .opencode_workers import DeadLetterError, dead_letter_path, read_dead_letter
from .untrusted import wrap_tool_messages
from .store import day_window
from .config import env_with_file
from . import zc as jarvis_zc

log = logging.getLogger("megacook")

# Only forward ordinary chat parameters. Routing controls such as models, route,
# provider, plugins and provider-hosted tools can bypass the free-only allowlist.
ALLOWED = {
    "messages", "temperature", "top_p", "stop", "seed", "tools", "tool_choice",
    "parallel_tool_calls", "response_format", "frequency_penalty", "presence_penalty",
    "stream", "stream_options", "n", "reasoning_effort", "max_tokens", "max_completion_tokens",
}
IGNORED = {"model", "user", "metadata", "store", "cache"}


class RequestError(Exception):
    def __init__(self, status, message, code="invalid_request", retry_after=None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.retry_after = retry_after


class UpstreamError(Exception):
    def __init__(self, status, retry_after=None, message=None, provider_code=None,
                 provider_message=None, rate_limit=None):
        self.status = status
        self.retry_after = retry_after
        self.provider_code = provider_code
        self.provider_message = provider_message
        # Parsed provider rate-limit headers (issue #246), or None.
        self.rate_limit = rate_limit
        super().__init__(message or (f"HTTP {status}" if status else "upstream connection error"))


# Upstream answers that mean "not now": rate limited (429) or overloaded /
# temporarily unavailable (503). Every other status is a real answer and is
# never retried or failed over on behalf of an explicitly requested model.
RETRYABLE_STATUSES = frozenset({429, 503})

# credentials() sentinel for a provider declared anonymous = true. It is a
# truthy string so every "is this provider configured?" gate keeps working,
# and it is never sent upstream: the request builder omits Authorization.
ANONYMOUS_KEY = "anonymous"


def retryable_error(error) -> bool:
    """True when an upstream failure is transient: HTTP 429 or 503."""
    if not isinstance(error, UpstreamError):
        return False
    if str(error.provider_code) == "1302":
        return True  # z.ai rate-limit code; _failure() records it as a 429
    return error.status in RETRYABLE_STATUSES


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def http_transport(provider, url, payload, headers, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        return opener.open(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        retry = e.headers.get("Retry-After") if e.headers else None
        provider_code = None
        provider_message = None
        try:
            raw = e.read(65536)
            obj = json.loads(raw) if raw else None
            if isinstance(obj, dict):
                err = obj.get("error") if isinstance(obj.get("error"), dict) else obj
                if isinstance(err, dict):
                    provider_code = err.get("code")
                    provider_message = err.get("message")
                elif isinstance(obj.get("message"), str):
                    provider_message = obj.get("message")
        except (OSError, ValueError, TypeError):
            provider_code = None
            provider_message = None
        rate_limit = parse_rate_limit_headers(provider, e.headers, time.time())
        e.close()
        raise UpstreamError(e.code, retry, provider_code=provider_code,
                            provider_message=provider_message,
                            rate_limit=rate_limit) from None


def header(resp, name):
    h = getattr(resp, "headers", None) or {}
    return h.get(name)


# Provider rate-limit header feedback (issue #246). Groq sends
# x-ratelimit-{limit,remaining,reset}-{requests,tokens} (reset is a duration
# like "2m59.56s"); OpenRouter sends x-ratelimit-{limit,remaining,reset}
# (reset is epoch milliseconds); Gemini's OpenAI-compatible endpoint and
# generic providers may send x-ratelimit-* or the IETF ratelimit-* names.
# Absence is normal. Parsing is strict and bounded: malformed, negative or
# non-finite values are ignored, never guessed, and the result is only an
# ordering hint -- it never admits a request.
_RL_ALIASES = {
    "remaining_requests": ("x-ratelimit-remaining-requests",
                           "x-ratelimit-remaining", "ratelimit-remaining"),
    "limit_requests": ("x-ratelimit-limit-requests",
                       "x-ratelimit-limit", "ratelimit-limit"),
    "remaining_tokens": ("x-ratelimit-remaining-tokens",),
    "limit_tokens": ("x-ratelimit-limit-tokens",),
}
_RL_RESET = ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens",
             "x-ratelimit-reset", "ratelimit-reset")
_RL_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h)")


def _bounded_count(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        n = float(str(value).strip())
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(n) or n < 0:
        return None
    return int(min(n, 10 ** 12))


def _reset_at(value, now):
    """Epoch seconds for a reset header, or None if unusable/out of window.

    Accepts a duration ("2m59.56s", "7.66s"), plain delta seconds, epoch
    seconds, or epoch milliseconds. The result must land in
    [now - 60, now + 8 days]; anything else is ignored.
    """
    if isinstance(value, bool) or value is None:
        return None
    try:
        text = str(value).strip().lower()
    except (TypeError, ValueError):
        # e.g. an int past the int<->str digit limit: malformed, ignore it
        # like every other unusable reset value instead of raising raw.
        return None
    if not text:
        return None
    reset = None
    parts = _RL_DURATION.findall(text)
    if parts and "".join(n + u for n, u in parts) == text.replace(" ", ""):
        factors = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
        reset = now + sum(float(n) * factors[u] for n, u in parts)
    else:
        try:
            n = float(text)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(n) or n < 0:
            return None
        if n >= 10 ** 11:  # epoch milliseconds (OpenRouter)
            reset = n / 1000.0
        elif n >= 10 ** 9:  # epoch seconds
            reset = n
        else:  # delta seconds (IETF ratelimit-reset)
            reset = now + n
    if reset is None or not math.isfinite(reset):
        return None
    if reset < now - 60 or reset > now + 8 * 86400:
        return None
    return reset


def parse_rate_limit_headers(provider, headers, now=None):
    """Bounded remaining/limit view from response headers, or None.

    Only fields actually present and valid are returned. `provider` is
    accepted for future per-provider quirks; the alias table above covers
    Groq, OpenRouter, Gemini-style and generic names uniformly.
    """
    if not headers or not hasattr(headers, "items"):
        return None
    if now is None:
        now = time.time()
    lower = {}
    for k, v in headers.items():
        lower.setdefault(str(k).lower(), v)
    out = {}
    for field, names in _RL_ALIASES.items():
        for name in names:
            if name in lower:
                n = _bounded_count(lower[name])
                if n is not None:
                    out[field] = n
                break
    for name in _RL_RESET:
        if name in lower:
            reset = _reset_at(lower[name], now)
            if reset is not None:
                out["reset_at"] = reset
            break
    return out or None


class _PriorityGate:
    """In-process queue admission by priority, with ageing (issue #246).

    Waiters are admitted in effective-priority order (one level gained per
    ageing interval waited, FIFO within a level, so background eventually
    proceeds), but a waiter whose lane is not ready does not block later
    waiters whose lanes are free (skip-not-ready: no head-of-line
    blocking for a pinned model cooling while another lane is open).
    No quota is reserved while waiting; the atomic consume_result() in
    the post-admission pass is still the proof. One process serves the
    queue; multi-process fairness is out of scope (remote-queue, #232).
    """

    def __init__(self, ageing_seconds=30.0, clock=time.monotonic):
        self.ageing = self._sane_ageing(ageing_seconds)
        self.clock = clock
        self._lock = threading.Lock()
        self._waiters = []
        self._seq = 0

    @staticmethod
    def _sane_ageing(value):
        try:
            ageing = float(value)
        except (TypeError, ValueError, OverflowError):
            return 30.0
        if isinstance(value, bool) or not math.isfinite(ageing) or ageing <= 0:
            return 30.0
        return max(1.0, ageing)

    def _effective(self, waiter, now):
        steps = int(max(0.0, now - waiter["enqueued_at"]) // self.ageing)
        return (max(0, waiter["rank"] - steps), waiter["seq"])

    def wait_turn(self, priority, bound, lane_ready, client_gone, sleep,
                  ageing_seconds=None):
        """(admitted, waited_seconds); raises RequestError(499) if gone.

        False means the bound expired. Always deregisters, so a
        disconnected or timed-out waiter never blocks or reserves quota.
        """
        if ageing_seconds is not None:
            self.ageing = self._sane_ageing(ageing_seconds)
        rank = PRIORITIES.index(priority) if priority in PRIORITIES else 1
        with self._lock:
            self._seq += 1
            me = {"seq": self._seq, "enqueued_at": self.clock(),
                  "rank": rank, "lane_ready": lane_ready}
            self._waiters.append(me)
        waited = 0.0
        try:
            while True:
                if client_gone is not None and client_gone():
                    raise RequestError(499, "client disconnected while queued",
                                       "client_disconnected")
                now = self.clock()
                with self._lock:
                    snapshot = list(self._waiters)
                # Only a ready waiter ahead of me blocks me (skip-not-ready);
                # lower-priority ready waiters do not.
                blocked = False
                mine_ready = False
                for waiter in sorted(snapshot,
                                     key=lambda w: self._effective(w, now)):
                    try:
                        ready = bool(waiter["lane_ready"]())
                    except Exception:  # a lane that cannot be checked is not ready
                        ready = False
                    if waiter is me:
                        mine_ready = ready
                        break
                    if ready:
                        blocked = True
                        break
                if mine_ready and not blocked:
                    return True, waited
                if waited >= bound:
                    return False, waited
                step = min(0.1, bound - waited)
                sleep(step)
                waited += step
        finally:
            with self._lock:
                if me in self._waiters:
                    self._waiters.remove(me)


def sse_events(resp):
    lines = []
    size = 0
    while True:
        line = resp.readline(1024 * 1024 + 1)
        if not line:
            if lines:
                yield b"".join(lines) + bytes([10])
            return
        size += len(line)
        if size > 1024 * 1024:
            raise UpstreamError(502, message="upstream stream event too large")
        lines.append(line)
        if line.strip() == b"":
            yield b"".join(lines)
            lines, size = [], 0


def inspect_event(event):
    """Return (done, finished, has_data), raising on embedded upstream errors."""
    data = []
    for line in event.decode("utf-8").splitlines():
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
    if not data:
        return False, False, False
    text = chr(10).join(data)
    if text.strip() == "[DONE]":
        return True, True, True
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise UpstreamError(502, message="invalid upstream stream")
    raise_embedded(obj)
    choices = obj.get("choices", [])
    finished = isinstance(choices, list) and any(
        isinstance(c, dict) and c.get("finish_reason") is not None for c in choices
    )
    return False, finished, True


MAX_TOKENS = 2 ** 63 - 1


def _token_count_or_none(value):
    """A positive int token count clamped to MAX_TOKEN_COUNT, else None.

    Config/client token counts (context window, output cap/request/floor)
    are clamped rather than trusted unbounded: a huge int would otherwise
    crash the context validator's float conversion or land verbatim in an
    upstream payload.  Bool is not a count (True must not act as 1).
    """
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return min(value, MAX_TOKEN_COUNT)


# A model-not-found answer (400 model-not-found text or 404) marks that one model
# unavailable for this long and no longer, so a transient 404 or a fixed catalogue
# recovers on its own instead of retiring the model for good.
MODEL_UNAVAILABLE_TTL_SECONDS = 3600


def extract_usage(obj):
    """Normalise a chat-completion `usage` block into integer token counts, or None.

    Non-finite (NaN/Infinity), negative or out-of-int64 values are dropped, so a
    malformed usage block can never fail an already-received completion.
    """
    if not isinstance(obj, dict):
        return None
    u = obj.get("usage")
    if not isinstance(u, dict):
        return None

    def num(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return None
        if isinstance(v, float):
            if not math.isfinite(v):
                return None
            v = int(v)
        if v < 0 or v > MAX_TOKENS:
            return None
        return v

    prompt = num(u.get("prompt_tokens"))
    completion = num(u.get("completion_tokens"))
    total = num(u.get("total_tokens"))
    if prompt is None and completion is None and total is None:
        return None
    if total is None:
        total = min(MAX_TOKENS, (prompt or 0) + (completion or 0))
    cdetails = u.get("completion_tokens_details")
    pdetails = u.get("prompt_tokens_details")
    reasoning = num(cdetails.get("reasoning_tokens")) if isinstance(cdetails, dict) else None
    cached = num(pdetails.get("cached_tokens")) if isinstance(pdetails, dict) else None
    if reasoning is None:
        reasoning = num(u.get("reasoning_tokens"))
    if cached is None:
        cached = num(u.get("cached_tokens"))
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total,
            "reasoning_tokens": reasoning, "cached_tokens": cached}


def safe_usage(obj):
    """Best-effort extract_usage for the response path: never raises."""
    try:
        return extract_usage(obj)
    except Exception:  # noqa: BLE001 - usage must never fail a delivered completion
        log.debug("usage extraction failed", exc_info=True)
        return None


def event_usage(event):
    """Usage from one SSE event (final stream chunk), or None. Never raises."""
    if b'"usage"' not in event:
        return None
    try:
        data = []
        for line in event.decode("utf-8").splitlines():
            if line.startswith("data:"):
                data.append(line[5:].lstrip())
        if not data:
            return None
        text = chr(10).join(data)
        if text.strip() == "[DONE]":
            return None
        return extract_usage(json.loads(text))
    except Exception:  # noqa: BLE001 - usage must never abort the stream
        log.debug("stream usage extraction failed", exc_info=True)
        return None


def task_hash(body):
    """Stable hash of a client request for repeated-call detection (ignores stream fields)."""
    probe = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
    encoded = json.dumps(probe, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:24]


NORMALISED_MARKER = "[megacook: tool result compacted"


def normalise_tool_result(content, opts):
    """Deterministic, idempotent tool-result compaction with optional field projection.

    Only JSON strings over compact_over_chars are touched: they are re-serialised
    compactly, optionally projected to keep_fields, and a note is appended. A result
    already normalised on an earlier turn is returned unchanged (byte-identical prefix).
    The appended note means the rewritten content is no longer strict JSON.
    """
    if not isinstance(content, str) or NORMALISED_MARKER in content:
        return content
    limit = opts.get("compact_over_chars", 4000)
    if len(content) <= limit:
        return content
    try:
        obj = json.loads(content.strip())
    except ValueError:
        return content
    if not isinstance(obj, (dict, list)):
        return content
    fields = opts.get("keep_fields") or []
    if fields:
        if isinstance(obj, dict):
            projected = {k: obj[k] for k in fields if k in obj}
            if projected:
                obj = projected
        elif obj and all(isinstance(x, dict) for x in obj):
            obj = [{k: x[k] for k in fields if k in x} for x in obj]
    compact = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    if len(compact) >= len(content):
        return content
    return f"{compact}\n{NORMALISED_MARKER} JSON {len(content)}->{len(compact)} chars]"


def normalise_messages(messages, opts):
    """Apply normalise_tool_result to role=tool messages; returns a new list only if changed."""
    out = None
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") != "tool":
            continue
        content = m.get("content")
        new = normalise_tool_result(content, opts)
        if new != content:
            if out is None:
                out = list(messages)
            out[i] = {**m, "content": new}
    return messages if out is None else out


UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")


def prefix_fingerprint(body):
    """Fingerprint the cacheable prefix: leading system/developer messages + tools."""
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    head = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") in ("system", "developer"):
            head.append(m)
        else:
            break
    tools = body.get("tools") if isinstance(body.get("tools"), list) else []
    raw = json.dumps({"system": head, "tools": tools}, ensure_ascii=False)
    canonical = json.dumps({"system": head, "tools": tools}, sort_keys=True,
                           ensure_ascii=False, separators=(",", ":"))
    text = json.dumps(head, ensure_ascii=False)
    volatile = []
    if TIMESTAMP_RE.search(text):
        volatile.append("system_timestamp")
    if UUID_RE.search(text):
        volatile.append("system_uuid")
    names = [(t.get("function", {}).get("name") if isinstance(t.get("function"), dict) else None)
             if isinstance(t, dict) else None for t in tools]
    return {"hash": hashlib.sha256(raw.encode()).hexdigest()[:24],
            "canonical": hashlib.sha256(canonical.encode()).hexdigest()[:24],
            "tool_names": names, "volatile": volatile}


def raise_embedded(obj):
    if obj.get("error"):
        err = obj["error"]
        code = err.get("code") if isinstance(err, dict) else None
        message = err.get("message") if isinstance(err, dict) else None
        try:
            status = int(code)
        except (TypeError, ValueError):
            status = 400 if is_context_length_error(400, code, message) else 502
        if not 400 <= status <= 599:
            status = 502
        raise UpstreamError(status, message=f"upstream embedded error {status}",
                            provider_code=code, provider_message=message)


class SlotStream:
    def __init__(self, inner, slot):
        self.inner = inner
        self.slot = slot
        self._released = False

    def __iter__(self):
        try:
            yield from self.inner
        finally:
            self.close()

    def close(self):
        self.inner.close()
        if not self._released:
            self._released = True
            self.slot.release()

    def __getattr__(self, name):
        return getattr(self.inner, name)


class SendToolStream:
    """Buffer streamed tool_call deltas until complete, then enforce send rules."""

    def __init__(self, inner, router):
        self.inner = inner
        self.router = router

    def __iter__(self):
        policy = self.router.cfg.get("security", {}).get("send_tool_policy", "enforce")
        held = []
        chunks = []
        saw_done = False
        for event in self.inner:
            if policy == "off":
                yield event
                continue
            obj, done = parse_sse_obj(event)
            if done:
                # Keep draining so the inner stream records usage and releases cleanly.
                saw_done = True
                continue
            if event_has_tool_calls(event):
                held.append(event)
                if obj is not None:
                    chunks.append(obj)
                continue
            yield event
        if policy == "off":
            return
        if held:
            calls = assemble_tool_calls(chunks)
            patterns = self.router.cfg.get("security", {}).get("send_tool_patterns")
            blocked = False
            for call in calls:
                name = call.get("name") or ""
                if not is_send_tool(name, patterns):
                    continue
                reason = check_send_call(name, call.get("arguments"), self.router.cfg, self.router.env)
                if reason is not None:
                    blocked = True
                    from .sendtools import alert
                    alert(self.router.send_alerts, name, reason)
            if blocked:
                self.router.last_flags["send_tools"] = ["refused"]
                for event in refusal_events():
                    yield event
                return
            for event in held:
                yield event
        if saw_done:
            yield b"data: [DONE]\n\n"

    def close(self):
        self.inner.close()

    def __getattr__(self, name):
        return getattr(self.inner, name)


class BufferedStream:
    """Already-validated strict stream events, replayed to the caller.

    Strict structured streams are buffered in full, validated (including
    send-tool checks) and only then emitted, so an invalid tool call or
    JSON answer never reaches the client. Holds the provider slot until
    consumed or closed, like SlotStream.
    """

    def __init__(self, events, slot=None):
        self.events = list(events)
        self.slot = slot
        self._released = False

    def __iter__(self):
        try:
            yield from self.events
        finally:
            self.close()

    def close(self):
        if not self._released:
            self._released = True
            if self.slot is not None:
                self.slot.release()


class Stream:
    def __init__(self, resp, events, prefix, finish):
        self.resp = resp
        self.events = events
        self.prefix = prefix
        self.finish = finish
        self.closed = False
        self.usage = None

    def __iter__(self):
        done = self.done
        try:
            for event in self.prefix:
                yield event
            if not done:
                for event in self.events:
                    d, f, _ = inspect_event(event)
                    self.finished = self.finished or f
                    u = event_usage(event)
                    if u is not None:
                        self.usage = u
                    yield event
                    if d:
                        done = True
                        break
            if not done and not self.finished:
                raise UpstreamError(502, message="upstream stream ended prematurely")
        except (BrokenPipeError, ConnectionResetError):
            self.close()
            raise
        except GeneratorExit:
            self.close()
            raise
        except Exception as e:
            self.fail(e)
            raise
        else:
            self.finish(True, None, usage=self.usage)
            self.close()

    def fail(self, e):
        self.finish(False, e)
        self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            self.resp.close()
            self.resp = None


class ReplayStream:
    """A completed cached answer rendered as SSE events."""

    def __init__(self, events):
        self.events = list(events)
        self.closed = False

    def __iter__(self):
        yield from self.events

    def close(self):
        self.closed = True


class ManagedStream:
    """Tee a live stream for caching/coalescing, with optional one-shot recovery.

    ``on_complete(events)`` runs only for a complete successful stream;
    ``on_error(exc)`` unblocks coalesced followers on failure/disconnect.
    ``recover(partial_text)`` returns an iterable of continuation events or
    raises/returns None when recovery is impossible.
    """

    def __init__(self, inner, on_complete=None, on_error=None, recover=None,
                 max_buffer=8 * 1024 * 1024):
        self.inner = inner
        self.on_complete = on_complete
        self.on_error = on_error
        self.recover = recover
        self.max_buffer = max_buffer
        self.closed = False
        self._settled = False

    def _complete(self, events):
        if not self._settled:
            self._settled = True
            if self.on_complete:
                self.on_complete(events)

    def _fail(self, exc):
        if not self._settled:
            self._settled = True
            if self.on_error:
                self.on_error(exc)

    def __iter__(self):
        events = []
        buffered = 0
        error = None
        try:
            for event in self.inner:
                if events is not None:
                    buffered += len(event)
                    if buffered > self.max_buffer:
                        events = None  # too large to cache/recover; stream on
                    else:
                        events.append(event)
                yield event
        except (BrokenPipeError, ConnectionResetError, GeneratorExit) as e:
            # Client disconnect: never recover, never cache, unblock followers.
            self._fail(e)
            self.close()
            raise
        except Exception as e:  # noqa: BLE001 - recovery decides; else re-raised
            error = e
        text, tool, done, finished = stream_text_and_flags(events or [])
        if error is None and (done or finished):
            if not done:
                done_event = b"data: [DONE]\n\n"
                if events is not None:
                    events.append(done_event)
                yield done_event
            self._complete(events or [])
            return
        if error is None:
            error = UpstreamError(502, message="upstream stream ended prematurely")
        recovered = None
        if self.recover is not None and text and not tool:
            try:
                recovered = self.recover(text)
            except Exception:  # noqa: BLE001 - fall back to the existing error
                recovered = None
        if recovered is None:
            self._fail(error)
            raise error
        # Buffer the continuation before emitting any of it: a tool call or a
        # second premature end must not leak partial recovery to the client.
        cont_events = []
        cont_bytes = 0
        try:
            for event in recovered:
                cont_bytes += len(event)
                if cont_bytes > self.max_buffer:
                    raise UpstreamError(502, message="continuation too large")
                cont_events.append(event)
        except (BrokenPipeError, ConnectionResetError, GeneratorExit) as e:
            self._fail(e)
            raise
        except Exception:  # noqa: BLE001 - one attempt only; existing error stands
            self._fail(error)
            raise error from None
        finally:
            close = getattr(recovered, "close", None)
            if close:
                close()
        cont_text, cont_tool, cont_done, cont_finished = stream_text_and_flags(cont_events)
        if cont_tool or not (cont_done or cont_finished):
            self._fail(error)
            raise error
        suffix = continuation_suffix(text, cont_text)
        suffix_events = []
        if suffix:
            suffix_events.append(b"data: " + json.dumps({"choices": [{
                "index": 0, "delta": {"content": suffix},
                "finish_reason": "stop"}]}, ensure_ascii=False).encode() + b"\n\n")
        usage = None
        for event in cont_events:
            obj, _ = parse_sse_obj(event)
            if obj and isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
        if usage is not None:
            suffix_events.append(b"data: " + json.dumps(
                {"choices": [], "usage": usage}).encode() + b"\n\n")
        suffix_events.append(b"data: [DONE]\n\n")
        try:
            for event in suffix_events:
                if events is not None:
                    events.append(event)
                yield event
        except (BrokenPipeError, ConnectionResetError, GeneratorExit) as e:
            self._fail(e)
            raise
        self._complete(events or [])

    def close(self):
        if not self.closed:
            self.closed = True
            close = getattr(self.inner, "close", None)
            if close:
                close()
            if not self._settled:
                self._fail(RequestError(503, "stream closed before completion",
                                        "stream_closed"))

    def __getattr__(self, name):
        return getattr(self.inner, name)


class Router:
    def __init__(self, cfg, store, transport=None, env=None, rand=random.random, sleep=time.sleep):
        self.cfg = cfg
        self.store = store
        self.transport = transport or http_transport
        # Explicit env is used as-is; otherwise the environment is filled from
        # ~/.config/megacook/env for keys that are missing or empty.
        self.env = env_with_file(env) if env is None else env
        self.rand = rand
        self.sleep = sleep
        self._local = threading.local()
        self._spread_index = 0
        # Guards publication of cfg and derived state (slots/cache limits) and
        # paired reads of them. Re-entrant so reload_config can be called while
        # the lock is held by the same thread.
        self._state_lock = threading.RLock()
        self.cache = ResponseCache(clock=store.clock, directory=self._cache_directory(cfg),
                                   **self._cache_limits(cfg))
        self.config_path = None
        self.cfg_error = None
        self.config_reloads = 0
        self.inflight = Inflight()
        self.send_alerts = set()
        # (provider, model) -> (learned context limit, expiry) from upstream
        # context-length rejections; bounded by routing.context_learned_ttl_seconds.
        self._learned_context = {}
        self._learned_context_lock = threading.Lock()
        self._priority_gate = _PriorityGate(
            (cfg.get("priority") or {}).get("queue_ageing_seconds", 30.0))
        self._slots = self._build_slots(cfg)

    @staticmethod
    def _cache_limits(cfg):
        c = cfg.get("cache") or {}
        return {
            "ttl_seconds": c.get("ttl_seconds", 300),
            "max_entries": c.get("max_entries", 256),
            "max_bytes": c.get("max_bytes", 8 * 1024 * 1024),
        }

    @staticmethod
    def _cache_directory(cfg):
        c = cfg.get("cache") or {}
        if not c.get("persistent"):
            return None
        if c.get("dir"):
            from pathlib import Path
            return Path(str(c["dir"])).expanduser()
        return state_dir(cfg) / "response-cache"

    @staticmethod
    def _build_slots(cfg):
        slots = {}
        for name, p in cfg["providers"].items():
            n = p.get("max_concurrency")
            if n:
                slots[name] = threading.BoundedSemaphore(n)
        return slots

    @property
    def last_flags(self):
        return getattr(self._local, "flags", {})

    @last_flags.setter
    def last_flags(self, value):
        self._local.flags = value

    def reload_config(self, path=None):
        """Re-read the config file and swap it in, but only if it is valid.

        A failed reload leaves the previous in-memory settings in place and sets
        cfg_error, which makes the router refuse new requests until the file is
        fixed. The router does not keep serving on a stale config.
        """
        path = path or self.config_path
        try:
            new_cfg = load_config(path)
        except Exception as e:  # ConfigError, OSError, TOMLDecodeError
            self.cfg_error = f"{type(e).__name__}: {e}"
            return False
        # Build derived state before touching live state so a failure cannot
        # leave the router half-reconfigured.
        new_slots = self._build_slots(new_cfg)
        cache_limits = self._cache_limits(new_cfg)
        with self._state_lock:
            if self._cache_directory(new_cfg) != self.cache.directory:
                self.cache = ResponseCache(clock=self.store.clock,
                                           directory=self._cache_directory(new_cfg),
                                           **cache_limits)
            else:
                self.cache.reconfigure(**cache_limits)
            self.cfg = new_cfg
            self.store.cfg = new_cfg
            # Swap the whole dict atomically. Requests already admitted hold the
            # old semaphore object and release it when they finish, so they never
            # touch or over-release the replacement. New requests use the new
            # limits; until in-flight requests drain, a provider may briefly run
            # above a lowered limit, but never above it for newly admitted work.
            # That overlap is transitional and bounded by requests already open.
            self._slots = new_slots
        self.cfg_error = None
        self.config_reloads += 1
        return True

    def credentials(self, provider):
        return credentials(self.cfg, provider, self.env)

    def models(self):
        out = []
        for name, p in self.cfg["providers"].items():
            if not p.get("enabled", True):
                continue
            if not provider_allowed(name, self.cfg["providers"]):
                continue  # hard free allowlist — never list or route anything else
            if not self.credentials(name)[0]:
                continue  # key not present in the environment/key file: skip this provider
            for m in p.get("models") or []:
                if m.get("enabled", True) and m.get("paid") is not True:
                    check_free(name, m, extra=self.cfg["providers"])
                    out.append((name, m["id"]))
        return out

    def model_spec(self, provider, mid):
        p = self.cfg["providers"].get(provider) or {}
        for m in p.get("models", []) or []:
            if m.get("id") == mid:
                return m
        return {}

    def model_trains(self, provider, mid) -> bool:
        """True when the model's config declares that it trains on request data."""
        return self.model_spec(provider, mid).get("training") is True

    def user_agent(self, provider) -> str:
        if provider == "opencode-go":
            return f"megacook/{__version__} (+opencode-go)"
        return f"megacook/{__version__}"

    def _cohere_candidates(self, requested, candidates):
        chain = [(p, m) for p, m in self.models() if p == "cohere"]
        if not chain:
            return candidates
        if isinstance(requested, str) and requested != "auto":
            pinned = [c for c in candidates if c[0] == "cohere"]
            if not pinned:
                return candidates
            start = next((i for i, pair in enumerate(chain) if pair in pinned), None)
            return chain[start:] if start is not None else candidates
        if not any(p == "cohere" for p, _ in candidates):
            return candidates
        out = []
        inserted = False
        for pair in candidates:
            if pair[0] != "cohere":
                out.append(pair)
                continue
            if not inserted:
                out.extend(chain)
                inserted = True
        return out

    def _refusal(self, provider, mid, body, headers, task, trust, allowed_private=None):
        """Why policy forbids this provider/model for this request, or None if it may serve."""
        if allowed_private is not None and provider not in allowed_private:
            return "private_provider_required"
        spec = self.cfg["providers"].get(provider) or {}
        if spec.get("no_personal_context") and not no_personal_context_ok(body, headers, self.cfg, trust):
            return "personal_context_refused"
        if provider == "zai" and task in ("feedback", "rating"):
            return "task_not_allowed"
        if self.model_trains(provider, mid) and not training_data_ok(body, headers, self.cfg, trust):
            return "training_data_refused"
        return None

    def _spread(self, candidates, task):
        """Rotate the leading equal-priority group of free candidates.

        A bounded, deterministic (in-process counter) spread so one free
        provider's per-minute limit is not hit first by every auto request.
        Only the leading run of candidates that share the same availability /
        demotion tier and the same task-preference status is rotated, so task
        preference, adaptive health and the failover tail keep their order.
        Explicit-model requests never reach here.
        """
        if len(candidates) < 2:
            return candidates
        routing = self.cfg.get("routing") or {}
        prefer = set()
        if routing.get("enabled", True):
            prefer = set((routing.get("prefer") or {}).get(task) or [])
        adaptive = (self.cfg.get("adaptive") or {}).get("enabled", True)
        health = self.store.provider_health([p for p, _ in candidates]) if adaptive else {}
        try:
            low = self.store.low_quota_models(candidates)
        except Exception:  # ordering hint only
            low = set()

        def tier(pair):
            provider, mid = pair
            demoted = 1 if (health.get(provider) or {}).get("demoted") else 0
            available = 0 if self.store.status(provider, mid)["available"] else 1
            nearly_out = 1 if model_key(provider, mid) in low else 0
            return (available, demoted, nearly_out)

        first_pref = f"{candidates[0][0]}/{candidates[0][1]}" in prefer
        first_tier = tier(candidates[0])
        head = 0
        for pair in candidates:
            if tier(pair) != first_tier:
                break
            if (f"{pair[0]}/{pair[1]}" in prefer) != first_pref:
                break
            head += 1
        if head < 2:
            return candidates
        shift = self._spread_index % head
        self._spread_index = (self._spread_index + 1) % head
        return candidates[shift:head] + candidates[:shift] + candidates[head:]

    def _queue_bound(self, headers):
        """Longest wait (seconds) this request may spend queued for a free lane.

        0 means never queue (the default). Queueing is enabled by
        ``[retry] queue_when_exhausted = true`` and/or a per-request
        ``x-megacook-queue: <seconds>`` header, always clamped by
        ``[retry] queue_max_wait_seconds`` (which must be > 0).
        """
        r = self.cfg.get("retry") or {}
        try:
            cfg_bound = float(r.get("queue_max_wait_seconds", 0) or 0)
        except (TypeError, ValueError):
            cfg_bound = 0.0
        if cfg_bound <= 0:
            return 0.0
        want = cfg_bound if r.get("queue_when_exhausted") else 0.0
        if headers and hasattr(headers, "items"):
            for key, value in headers.items():
                if str(key).lower() == "x-megacook-queue" and isinstance(value, str):
                    try:
                        asked = float(value.strip())
                    except ValueError:
                        raise RequestError(400, "x-megacook-queue must be a number of seconds") from None
                    if asked < 0:
                        raise RequestError(400, "x-megacook-queue must not be negative")
                    want = max(want, min(asked, cfg_bound))
        return min(want, cfg_bound) if want > 0 else 0.0

    def _retry_policy(self):
        """(enabled, retry passes, longest wait) for 429/503 recovery per call."""
        r = self.cfg.get("retry")
        if not isinstance(r, dict):
            r = {}
        if not r.get("enabled", True):
            return False, 0, 0.0
        try:
            retries = max(0, int(r.get("max_retries", 2)))
        except (TypeError, ValueError):
            retries = 2
        try:
            wait = max(0.0, float(r.get("max_wait_seconds", 8.0)))
        except (TypeError, ValueError):
            wait = 8.0
        return True, retries, wait

    def _fallback_chain(self, pinned, task):
        """Free models to fail over to after an explicitly requested model.

        Same order an `auto` request uses (task preference, ranking, adaptive
        health), minus the requested model and minus cohere (never a failover
        target: its trial terms forbid rotating through the provider).
        """
        ranked = self.resolve("auto")
        if (self.cfg.get("routing") or {}).get("enabled", True):
            ordered = order_for_task(self.cfg, self.store, self.models(), ranked, task)
        else:
            ordered = adaptive_order(self.cfg, self.store, ranked)
        return [(p, m) for p, m in ordered if (p, m) not in pinned and p != "cohere"]

    def _quality_rows(self, candidates, task):
        """Quality/health/latency explanation rows for gated candidates."""
        from .quality import QualityStore, explain_order
        ranking = {r["model"]: r for r in self.store.ranking(candidates)}
        health = self.store.provider_health([p for p, _ in candidates])
        return explain_order(
            candidates, category=task,
            quality_store=QualityStore.for_config(self.cfg, clock=self.store.clock),
            base_scores={m: r["score"] for m, r in ranking.items()},
            health=health,
            availability={f"{p}/{m}": self.store.status(p, m)["available"]
                          for p, m in candidates},
            latencies={m: r["p50_latency_seconds"] for m, r in ranking.items()},
            cfg=self.cfg, now=self.store.clock())

    def _quality_order(self, candidates, task):
        try:
            rows = self._quality_rows(candidates, task)
        except Exception:
            # A damaged quality store must never break routing: fall back to
            # the existing health/latency order.
            log.warning("quality-aware ordering failed; using base order",
                        exc_info=True)
            return list(candidates)
        return [(r["provider"], r["id"]) for r in rows]

    def explain_rank(self, task):
        """`megacook rank --task <class>` rows over all configured free models."""
        ranked = self.resolve("auto")
        if (self.cfg.get("routing") or {}).get("enabled", True):
            ordered = order_for_task(self.cfg, self.store, self.models(), ranked, task)
        else:
            ordered = adaptive_order(self.cfg, self.store, ranked)
        return self._quality_rows(ordered, task)

    def _cooling(self, provider, mid):
        """True when the provider or model is in a cooldown right now."""
        until = self.store.status(provider, mid).get("cooling_until")
        return bool(until and until > self.store.clock())

    def _next_retry_delay(self, candidates):
        """Seconds until the soonest cooling candidate can be tried again.

        None when nothing is cooling: with no known cooldown to wait out there
        is nothing a short retry could fix.
        """
        now = self.store.clock()
        delays = []
        for provider, mid in candidates:
            until = self.store.status(provider, mid).get("cooling_until")
            if until and until > now:
                delays.append(until - now)
        return min(delays) if delays else None

    def _reserved_output(self, provider, mid, work, role=None):
        """Output tokens prepare() would reserve for this model."""
        spec = self.model_spec(provider, mid)
        cap = _token_count_or_none(spec.get("max_output_tokens")) or 2048
        requested = [n for k in ("max_tokens", "max_completion_tokens")
                     if (n := _token_count_or_none(work.get(k))) is not None]
        output = min([cap] + requested)
        role_cfg = (self.cfg.get("roles") or {}).get(role) if role else None
        if isinstance(role_cfg, dict):
            role_cap = _token_count_or_none(role_cfg.get("max_output_tokens"))
            if role_cap is not None:
                output = min(output, role_cap)
        floor = _token_count_or_none(spec.get("min_output_tokens"))
        if floor is not None:
            output = max(output, min(floor, cap))
        return output

    def _effective_context(self, provider, mid):
        """Declared context_tokens, tightened by any unexpired learned limit."""
        declared = self.model_spec(provider, mid).get("context_tokens")
        limit = _token_count_or_none(declared)
        with self._learned_context_lock:
            learned = self._learned_context.get((provider, mid))
            if learned and learned[1] <= self.store.clock():
                self._learned_context.pop((provider, mid), None)
                learned = None
        if learned:
            limit = learned[0] if limit is None else min(limit, learned[0])
        return limit

    def _fits_context(self, provider, mid, work, role=None, prompt_estimate=None):
        limit = self._effective_context(provider, mid)
        if limit is None:
            return True
        if prompt_estimate is None:
            prompt_estimate = estimate_request_tokens(work)
        return prompt_estimate + self._reserved_output(provider, mid, work, role) <= limit

    def _learn_context_limit(self, provider, mid, work, role=None):
        """Remember, for a bounded time, that this request did not fit."""
        estimate = estimate_request_tokens(
            work, self._reserved_output(provider, mid, work, role))
        ttl = (self.cfg.get("routing") or {}).get("context_learned_ttl_seconds", 3600)
        # Bounded: a huge-int TTL must not overflow clock() + ttl or make the
        # learned limit effectively permanent.
        ttl = (min(ttl, 30 * 86400) if isinstance(ttl, int)
               and not isinstance(ttl, bool) and ttl > 0 else 3600)
        with self._learned_context_lock:
            self._learned_context[(provider, mid)] = (
                min(MAX_TOKEN_COUNT, max(0, estimate - 1)),
                self.store.clock() + ttl)

    def _compact_to(self, work, provider, mid, role=None):
        """Compact work's history to one model's window; None if impossible."""
        limit = self._effective_context(provider, mid)
        if limit is None:
            return None
        messages = work.get("messages") or []
        overhead = estimate_request_tokens(work) - sum(
            estimate_message_tokens(m) for m in messages if isinstance(m, dict))
        result = compact_messages(
            messages, budget_tokens=limit,
            reserved_output=self._reserved_output(provider, mid, work, role),
            overhead_tokens=max(0, overhead))
        if result is None:
            return None
        new_messages, removed_turns, removed_messages = result
        if not removed_turns:
            return None
        new_work = dict(work)
        new_work["messages"] = new_messages
        return new_work, f"turns={removed_turns};messages={removed_messages}"

    def _apply_context_policy(self, work, candidates, primary, auto, role=None):
        """Skip models whose context cannot hold the request.

        Runs after privacy classification/redaction and every policy gate, so
        compaction can never turn a private request into a public one and a
        too-small private lane is never replaced by a big disallowed model.
        Returns (work, candidates, pending_error, compaction_flag). A pending
        error is raised by the caller only after a cache lookup, so an exact
        cached answer can still be replayed without an upstream call.
        Explicitly requested models keep their existing semantics (the
        upstream decides) unless opt-in compaction is enabled; their
        failover tail is always fit-filtered.
        """
        compact = bool((self.cfg.get("routing") or {}).get("compact_context"))
        prompt_estimate = estimate_request_tokens(work)
        if auto:
            fitting = [c for c in candidates
                       if self._fits_context(c[0], c[1], work, role, prompt_estimate)]
            if fitting:
                return work, fitting, None, None
            if compact and candidates:
                best = max(candidates,
                           key=lambda c: self._effective_context(c[0], c[1]) or 0)
                compacted = self._compact_to(work, best[0], best[1], role)
                if compacted is not None:
                    new_work, flag = compacted
                    estimate = estimate_request_tokens(new_work)
                    fitting = [c for c in candidates
                               if self._fits_context(c[0], c[1], new_work, role, estimate)]
                    return new_work, fitting or [best], None, flag
            return work, candidates, RequestError(
                413, "request exceeds the context window of every eligible free model",
                "context_length_exceeded"), None
        head_count = primary if primary else 1
        head, tail = candidates[:head_count], candidates[head_count:]
        flag = None
        if compact and head and not self._fits_context(
                head[0][0], head[0][1], work, role, prompt_estimate):
            compacted = self._compact_to(work, head[0][0], head[0][1], role)
            if compacted is None:
                return work, candidates, RequestError(
                    413, "protected content exceeds the requested model's context window",
                    "context_length_exceeded"), None
            work, flag = compacted
            prompt_estimate = estimate_request_tokens(work)
        tail = [c for c in tail
                if self._fits_context(c[0], c[1], work, role, prompt_estimate)]
        return work, head + tail, None, flag

    def resolve(self, requested):
        models = self.models()
        if requested == "local":
            # Local-only alias: every enabled local-lane model, never cloud.
            local = local_providers(self.cfg)
            return [(p, m) for p, m in models if p in local]
        if requested == "auto":
            ranking = self.store.ranking(models)
            return [(r["provider"], r["id"]) for r in ranking]
        if isinstance(requested, str):
            qualified = [(p, m) for p, m in models if model_key(p, m) == requested]
            if qualified:
                return qualified
            bare = [(p, m) for p, m in models if m == requested]
            if len(bare) == 1:
                return bare
            if len(bare) > 1:
                raise RequestError(400, "ambiguous model id; use provider/model-id", "model_not_allowed")
        raise RequestError(400, "model refused: not an explicitly configured free model", "model_not_allowed")

    def list_models(self):
        ids = ["auto"] + [model_key(p, m) for p, m in self.models()]
        return {"object": "list", "data": [
            {"id": x, "object": "model", "created": 0,
             "owned_by": "megacook" if x == "auto" else x.split("/", 1)[0]} for x in ids
        ]}

    def prepare(self, body, provider, mid, role=None):
        p = self.cfg["providers"][provider]
        m = next((m for m in p.get("models", []) if m["id"] == mid), None)
        if m is None or (provider, mid) not in self.models():
            raise RequestError(400, "model refused", "model_not_allowed")
        check_free(provider, m, extra=self.cfg["providers"])
        payload = {k: v for k, v in body.items() if k in ALLOWED}
        if isinstance(payload.get("messages"), list):
            opts = self.cfg.get("tool_results") or {}
            if opts.get("enabled"):
                payload["messages"] = normalise_messages(payload["messages"], opts)
            payload["messages"] = wrap_tool_messages(payload["messages"])
        payload["model"] = mid
        # Clamped like _reserved_output: a huge-int cap/request must never
        # land verbatim in the upstream payload (json.dumps itself raises
        # past the int<->str digit limit).
        cap = _token_count_or_none(m.get("max_output_tokens")) or 2048
        requested = [body[k] for k in ("max_tokens", "max_completion_tokens") if body.get(k) is not None]
        for v in requested:
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise RequestError(400, "token limits must be positive integers")
        output = min([cap] + [min(v, MAX_TOKEN_COUNT) for v in requested])
        role_cfg = (self.cfg.get("roles") or {}).get(role) if role else None
        if isinstance(role_cfg, dict):
            role_cap = _token_count_or_none(role_cfg.get("max_output_tokens"))
            if role_cap is not None:
                output = min(output, role_cap)
            effort = role_cfg.get("reasoning_effort")
            if effort and "reasoning_effort" not in payload:
                payload["reasoning_effort"] = effort
        floor = _token_count_or_none(m.get("min_output_tokens"))
        if floor is not None:
            # Reasoning models (e.g. muse-ember-1.1) return null content when the
            # reasoning budget eats a tiny answer cap; this floor is a property of
            # the model, so it is applied after any role cap as well.
            output = max(output, min(floor, cap))
        payload.pop("max_completion_tokens", None)
        payload["max_tokens"] = output
        encoded = json.dumps(payload, ensure_ascii=False).encode()
        if m.get("max_request_bytes") and len(encoded) > m["max_request_bytes"]:
            return None
        neurons = 0
        if provider == "cloudflare":
            # Conservative text estimate: one input token per two UTF-8 bytes.
            input_estimate = math.ceil(len(encoded) / 2) + 64
            neurons = math.ceil(
                (input_estimate * m["input_neurons_per_million"]
                 + output * m["output_neurons_per_million"]) / 1_000_000
            )
        return payload, neurons

    def _local_only(self, headers, requested) -> bool:
        """Local-only routing: model="local" or x-megacook-local-only: 1/true/yes.

        A local-only request must fail without contacting a cloud provider.
        An unrecognised header value is a 400, never silently ignored.
        """
        if requested == "local":
            return True
        if headers and hasattr(headers, "items"):
            for key, value in headers.items():
                if str(key).lower() == "x-megacook-local-only":
                    v = str(value).strip().lower()
                    if v in ("1", "true", "yes"):
                        return True
                    if v in ("0", "false", "no", ""):
                        return False
                    raise RequestError(400, "x-megacook-local-only must be 1/true/yes or 0/false/no")
        return False

    def _apply_local_policy(self, candidates):
        """Order local-lane candidates per [local_models] policy (auto only).

        fallback: local after every cloud free lane. prefer: local first.
        Relative order within each group is preserved.
        """
        local = local_providers(self.cfg)
        if not local or not any(p in local for p, _ in candidates):
            return candidates
        policy = (self.cfg.get("local_models") or {}).get("policy", "fallback")
        mine = [c for c in candidates if c[0] in local]
        rest = [c for c in candidates if c[0] not in local]
        return mine + rest if policy == "prefer" else rest + mine

    def complete(self, body, headers=None, task_id=None, role=None, session=None,
                 client_gone=None):
        self.last_flags = {}
        if session is None:
            session = header_session(headers)
        if self.cfg_error:
            raise RequestError(503, f"configuration invalid: {self.cfg_error}", "config_error")
        if not isinstance(body, dict):
            raise RequestError(400, "request body must be a JSON object")
        if kill_switch_on(self.cfg):
            raise RequestError(503, "kill switch is active; refusing external model calls", "kill_switch")
        # Priority is resolved after the kill switch (its precedence is
        # unchanged) and is only a scheduling hint: it never bypasses
        # quota, privacy, free-model or approval gates below, all of which
        # also run before any cache replay. It is self-asserted, like the
        # role header: cooperative scheduling among trusted local callers,
        # not a security boundary.
        priority = self._priority(headers, role)
        self.last_flags = {"priority": priority}
        requested = body.get("model", "auto")
        pinned_cohere = isinstance(requested, str) and requested != "auto" and (
            requested.startswith("cohere/") or requested in {
                m["id"] for m in self.cfg["providers"].get("cohere", {}).get("models", [])
            })
        local_only_request = self._local_only(headers, requested)
        strict = self._strict_requested(headers)
        required_caps = required_capabilities(body)
        strict_active = bool(strict and required_caps)
        self._local.structured_errors = []
        self._local.structured_attempts = 0
        candidates = self._cohere_candidates(requested, self.resolve(requested))
        if local_only_request:
            local = local_providers(self.cfg)
            candidates = [c for c in candidates if c[0] in local]
            if not candidates:
                raise RequestError(
                    503, "local-only request refused: no local model lane is available",
                    "local_model_unavailable")
        if requested == "auto" and role and not local_only_request:
            role_model = ((self.cfg.get("roles") or {}).get(role) or {}).get("model")
            if role_model:
                try:
                    preferred = self.resolve(role_model)
                except RequestError:
                    preferred = []
                if preferred:
                    candidates = preferred + [c for c in candidates if c not in preferred]
        if requested == "auto" and required_caps:
            # Capability declarations: skip models explicitly marked as
            # lacking what this request needs. Undeclared models stay.
            candidates = [(p, m) for p, m in candidates
                          if not model_lacks(self.model_spec(p, m), required_caps)]
            if strict_active:
                # Cohere is never a structured repair/failover target (its
                # trial terms forbid rotating through the provider); a
                # pinned cohere model is unaffected, auto never lands there
                # for a strict structured request.
                candidates = [(p, m) for p, m in candidates if p != "cohere"]
            if not candidates:
                raise RequestError(
                    503, "no free model declares the required capability "
                         f"({', '.join(sorted(required_caps))})",
                    "no_capable_model")
        if not isinstance(body.get("messages"), list) or not body["messages"]:
            raise RequestError(400, "messages must be a non-empty array")
        task = classify_task(body, headers, self.cfg)
        unknown = set(body) - ALLOWED - IGNORED
        if unknown:
            raise RequestError(400, "unsupported request fields: " + ", ".join(sorted(unknown)))
        if "stream" in body and not isinstance(body["stream"], bool):
            raise RequestError(400, "stream must be boolean")
        if body.get("n", 1) != 1:
            raise RequestError(400, "only n=1 is supported")
        tools = body.get("tools")
        if tools is not None:
            if not isinstance(tools, list) or any(
                not isinstance(t, dict) or t.get("type") != "function" for t in tools
            ):
                raise RequestError(400, "only client-side function tools are allowed")
        if (self.cfg.get("security") or {}).get("send_tool_strict") and request_has_send_tools(
            body, (self.cfg.get("security") or {}).get("send_tool_patterns")
        ):
            raise RequestError(403, "request refused: send-type tools are not allowed", "send_tool_refused")

        if (self.cfg.get("prefix_guard") or {}).get("enabled", True):
            scope = session or task_id
            if scope:  # unscoped requests have no conversation to compare against
                self._check_prefix(body, scope)

        limits = self.cfg.get("limits") or {}
        max_attempts = int(limits.get("max_attempts_per_task", 6))
        max_identical = int(limits.get("max_identical_requests_per_task", 3))
        req_hash = task_hash(body) if task_id else None
        if task_id:
            if self.store.task_identical(task_id, req_hash) >= max_identical:
                raise RequestError(429, f"task {task_id}: identical request repeated {max_identical} "
                                        "times; stopping to protect quota", "task_identical_loop")
            self.store.record_task_request(task_id, req_hash)

        work = dict(body)
        agent = agent_identity(work, headers)
        retry_enabled = self._retry_policy()[0]
        primary = 0
        if requested == "auto":
            if (self.cfg.get("routing") or {}).get("enabled", True):
                ranked = candidates
                candidates = order_for_task(self.cfg, self.store, self.models(), ranked, task)
            else:
                # Task-class preference is off, but 429/slow-provider avoidance is not.
                candidates = adaptive_order(self.cfg, self.store, candidates)
        candidates = [(p, m) for p, m in candidates if provider_allows(self.cfg, p, task)]
        if requested == "auto":
            candidates = self._spread(candidates, task)
            if not local_only_request:
                candidates = self._apply_local_policy(candidates)
            if required_caps:
                candidates = self._structured_order(candidates)
        if requested != "auto" and not pinned_cohere:
            primary = len(candidates)
        if not candidates:
            raise RequestError(403, "no free model is allowed for this task class", "task_class_refused")
        try:
            terms = load_denylist(self.cfg)
            denylist_unreadable = False
        except (FileNotFoundError, OSError):
            terms = []
            denylist_unreadable = True
        from .privacy import redaction_patterns
        patterns = redaction_patterns((self.cfg.get("security") or {}).get("private_patterns"))
        try:
            # Judged on the raw request, before masking: a masked medical or
            # benefits term must not downgrade to the public lane, and a marker
            # inside a masked email still counts. The local-only scan and the
            # classifier run inside the same guard: neither may throw raw.
            local_only = local_only_private(work, self.cfg)
            work["messages"] = redact_messages(work["messages"], terms, patterns)
            if work.get("tools"):
                work["tools"] = redact_tools(work["tools"], terms, patterns)
            for field in ("stop", "response_format", "tool_choice"):
                if work.get(field) is not None:
                    work[field] = redact_value(work[field], terms, patterns)
            # Mask before classification: the provider only ever receives the
            # masked payload, so classify what would actually be sent. Explicit
            # private tags and private markers are not redacted and keep a
            # request private; any private pattern that survived masking keeps
            # it private too, and an unreadable denylist fails closed below.
            trust = classify_trust(work, headers, self.cfg)
        except Exception as e:
            # A masker (or classifier) that fails must refuse the request,
            # never send raw text or throw a raw server error.
            raise RequestError(500, "request refused: masking failed", "masker_failed") from e
        if local_only:
            trust = "private"
        if denylist_unreadable:
            trust = "private"
        self.last_flags = {"trust": trust, "agent": agent, "task": task,
                           "send_tools": [], "priority": priority}
        allowed_private = None
        if trust == "private":
            allowed_private = set(self.cfg.get("security", {}).get("private_providers") or [])
            candidates = [(p, m) for p, m in candidates if p in allowed_private]
            if not candidates:
                raise RequestError(
                    403, "private request refused: no allowlisted provider is available",
                    "private_provider_required")
        gated = []
        refused = set()
        for provider, mid in candidates:
            why = self._refusal(provider, mid, body, headers, task, trust, allowed_private)
            if why:
                refused.add(why)
                continue
            gated.append((provider, mid))
        candidates = gated
        if not candidates:
            if "training_data_refused" in refused:
                raise RequestError(
                    403, "request refused: training-on-data model needs a labelled public request "
                         "(x-megacook-content-source: code|technical|public_doc) with no personal, "
                         "credential, ID, bank or health data",
                    "training_data_refused")
            raise RequestError(
                403, "request refused: provider requires a non-personal content label",
                "personal_context_refused")
        if requested == "auto" and (self.cfg.get("ranking") or {}).get("quality_aware"):
            # Quality scores only reorder models that already passed every
            # policy gate above (free allowlist, privacy, task class,
            # training-data); explicit-model requests never reach here.
            quality_task = "tool_calling" if tools else task
            candidates = self._quality_order(candidates, quality_task)
        if (primary and (retry_enabled or strict_active)
                and len(candidates) == primary and not pinned_cohere
                and not local_only_request):
            # An explicitly requested model stays first; the rest of the free chain
            # follows as failover targets for a transient 429/503 (and, for strict
            # structured requests, for an answer that still fails validation after
            # one repair). They passed the same policy gates as the requested
            # model just did; _fallback_chain already excludes cohere.
            extra = [pm for pm in self._fallback_chain(candidates, task)
                     if self._refusal(pm[0], pm[1], body, headers, task, trust, allowed_private) is None
                     and not model_lacks(self.model_spec(pm[0], pm[1]), required_caps)]
            if required_caps:
                extra = self._structured_order(extra)
            candidates = candidates + extra

        work, candidates, context_error, compaction = self._apply_context_policy(
            work, candidates, primary, requested == "auto", role=role)
        if compaction:
            self.last_flags["compaction"] = compaction
        streaming = work.get("stream", False)
        cache_cfg = self.cfg.get("cache") or {}
        has_agent = bool(agent) and agent != "anonymous"
        # Streaming and non-streaming share entries: the cache key excludes
        # stream/stream_options, and hits are converted between SSE and JSON.
        use_cache = (
            bool(cache_cfg.get("enabled", True))
            and not cache_opt_out(body, headers) and has_agent
            # A cached cloud answer must never satisfy a local-only request,
            # and a local-only answer must not enter the shared cache.
            and not local_only_request
        )
        slot = None
        ckey = None
        # JSON-encode the gate fields: joining with "|" let crafted
        # separators in free-form role/task/session values collide across
        # isolation boundaries (role="a|b",task="c" == role="a",task="b|c").
        gate = json.dumps([
            trust,
            str(self.last_flags.get("task") or ""),
            content_source_label(body, headers),
            sorted(personal_source_markers(body, headers)),
            "1" if no_personal_context_ok(body, headers, self.cfg, trust) else "0",
            str(role or ""),
            str(task_id or ""),
            str(session or ""),
            # A non-strict cached answer was never validated; it must never
            # be replayed to a strict request (and vice versa).
            "strict" if strict_active else "nonstrict",
            f"compaction:{compaction or 'none'}",
        ], separators=(",", ":"))

        def replay(selected, obj):
            # Replayed/coalesced tool calls pass current send-tool checks.
            import copy as _copy
            enforced = self._enforce_send_tools(_copy.deepcopy(obj))
            if streaming:
                return selected, ReplayStream(completion_to_events(enforced))
            return selected, enforced

        if use_cache:
            ckey = cache_key(work, agent, trust, gate)
            hit = self.cache.get(ckey)
            if hit is not None:
                # Config/privacy invalidation: only replay from a model that is
                # still an eligible candidate for this exact request. The kill
                # switch was already checked above and refuses cached replies.
                eligible = {model_key(p, m) for p, m in candidates}
                provider = str(hit.get("model") or "").split("/", 1)[0]
                if hit.get("model") in eligible and not self.store.get_state(
                        f"hard_disabled:{provider}"):
                    self.last_flags["cache"] = "hit"
                    return replay(hit["model"], hit["body"])
                self.last_flags["cache"] = "ineligible"
            leader, slot = self.inflight.lead(ckey)
            if not leader:
                try:
                    selected, obj = self.inflight.wait(slot, self.cfg["server"]["timeout_seconds"])
                except RequestError:
                    raise
                except Exception as e:
                    raise RequestError(503, str(e), "no_free_model_available") from e
                self.last_flags["cache"] = "coalesced"
                return replay(selected, obj)
        if context_error is not None:
            raise context_error
        try:
            selected, result = self._complete_upstream(work, candidates, streaming,
                                                        task_id=task_id, role=role,
                                                        max_attempts=max_attempts,
                                                        pinned_cohere=pinned_cohere,
                                                        session=session, primary=primary,
                                                        queue_bound=self._queue_bound(headers),
                                                        strict_active=strict_active,
                                                        priority=priority,
                                                        client_gone=client_gone)
            if streaming and not isinstance(result, dict):
                recover = None
                # A strict stream was buffered and validated upstream; a
                # recovery continuation would be unvalidated structured
                # text, so recovery never applies to strict requests.
                if cache_cfg.get("recover_streams") and not strict_active:
                    def recover(partial, _selected=selected):
                        return self._recover_stream(
                            work, candidates, _selected, partial,
                            task_id=task_id, role=role, session=session,
                            max_attempts=max_attempts, priority=priority)
                if use_cache or recover is not None:
                    def on_complete(events, _selected=selected):
                        assembled = events_to_completion(events)
                        if use_cache and assembled is not None:
                            self.cache.put(ckey, {"model": _selected, "body": assembled})
                        if slot is not None:
                            if assembled is not None:
                                self.inflight.finish(ckey, slot, result=(_selected, assembled))
                            else:
                                self.inflight.finish(ckey, slot, error=UpstreamError(
                                    502, message="upstream stream ended prematurely"))
                    def on_error(exc):
                        if slot is not None:
                            self.inflight.finish(ckey, slot, error=exc)
                    result = ManagedStream(result, on_complete=on_complete,
                                           on_error=on_error, recover=recover,
                                           max_buffer=self.cache.max_bytes)
                if use_cache:
                    self.last_flags["cache"] = "miss"
                return selected, result
            if use_cache and isinstance(result, dict):
                self.cache.put(ckey, {"model": selected, "body": result})
            if slot is not None:
                self.inflight.finish(ckey, slot, result=(selected, result))
            if use_cache:
                self.last_flags["cache"] = "miss"
            return selected, result
        except Exception as e:
            if slot is not None:
                self.inflight.finish(ckey, slot, error=e)
            raise

    def _recover_stream(self, work, candidates, selected, partial,
                        task_id=None, role=None, session=None, max_attempts=6,
                        priority="normal"):
        """One continuation attempt on another eligible free model.

        Reserves quota and counts against the task attempt budget through the
        normal upstream path (same privacy/free/send-tool gates, since the
        candidates were already gated for this request). Returns the
        continuation stream, or None when recovery is impossible.
        """
        if kill_switch_on(self.cfg):
            return None
        others = [(p, m) for p, m in candidates if model_key(p, m) != selected]
        if not others:
            return None
        if task_id and self.store.task_attempts(task_id) >= max_attempts:
            return None
        cont = dict(work)
        cont["stream"] = True
        cont.pop("tools", None)
        cont.pop("tool_choice", None)
        cont.pop("parallel_tool_calls", None)
        cont["messages"] = list(work.get("messages") or []) + [
            {"role": "assistant", "content": partial},
            {"role": "user", "content":
             "Continue exactly where the previous answer stopped. "
             "Do not repeat any of it and do not restart."},
        ]
        if task_id:
            self.store.record_task_request(task_id, task_hash(cont))
        _, stream = self._complete_upstream(
            cont, others, True, task_id=task_id, role=role,
            max_attempts=max_attempts, session=session, primary=0,
            priority=priority)
        return stream

    def _priority(self, headers, role):
        """X-Megacook-Priority, else roles.<role>.priority, else normal.

        Unknown, empty or conflicting values are a 400, never silently
        ignored (same fail-closed rule as the strict-output header).
        Identical duplicates are fine.
        """
        seen = set()
        if headers and hasattr(headers, "items"):
            for key, value in headers.items():
                if str(key).lower() != "x-megacook-priority":
                    continue
                if not isinstance(value, str) or \
                        value.strip().lower() not in PRIORITIES:
                    raise RequestError(
                        400, "x-megacook-priority must be interactive, "
                             "normal or background")
                seen.add(value.strip().lower())
        if len(seen) > 1:
            raise RequestError(400, "conflicting x-megacook-priority headers")
        if seen:
            return seen.pop()
        role_cfg = (self.cfg.get("roles") or {}).get(role) if role else None
        if isinstance(role_cfg, dict) and role_cfg.get("priority") in PRIORITIES:
            return role_cfg["priority"]
        return "normal"

    def _note_rate_limit_headers(self, provider, mid, headers, parsed=None):
        """Persist provider header feedback; never fail a completion on it."""
        try:
            if parsed is None:
                parsed = parse_rate_limit_headers(
                    provider, headers, self.store.clock())
            if parsed:
                self.store.record_rate_limit_headers(provider, mid, parsed)
        except Exception:  # noqa: BLE001 - bookkeeping must not fail a call
            log.warning("rate-limit headers not recorded", exc_info=True)

    def _priority_block(self, snap=None, usage=None):
        """Reserve + usage-by-priority + header view for stats/status."""
        pr = self.cfg.get("priority") or {}
        if snap is None:
            snap = self.store.quota_snapshot()
        if usage is None:
            usage = self.store.usage_summary()
        reserve = {}
        for provider, info in snap.items():
            reserve[provider] = {
                key: {k: bucket.get(k) for k in (
                    "daily_limit", "daily_remaining", "reserve_interactive",
                    "reserve_normal", "remaining_interactive",
                    "remaining_normal", "remaining_background",
                    "next_daily_reset")}
                for key, bucket in (info.get("buckets") or {}).items()}
        return {
            "interactive_reserve_fraction":
                pr.get("interactive_reserve_fraction", 0.0),
            "normal_reserve_fraction": pr.get("normal_reserve_fraction", 0.0),
            "queue_ageing_seconds": pr.get("queue_ageing_seconds", 30.0),
            "low_quota_fraction": pr.get("low_quota_fraction", 0.10),
            "reserve": reserve,
            "usage_by_priority": usage.get("by_priority") or {},
            "rate_limit_headers": self.store.rate_limit_header_summary(),
        }

    def _strict_requested(self, headers) -> bool:
        """Strict structured validation: config default, header overrides.

        ``[structured] strict`` in config, overridden per request by
        ``x-megacook-strict-output: true|false``. A malformed header is a
        400, never silently ignored.
        """
        strict = bool((self.cfg.get("structured") or {}).get("strict", False))
        if headers and hasattr(headers, "items"):
            for key, value in headers.items():
                if str(key).lower() != "x-megacook-strict-output":
                    continue
                if not isinstance(value, str):
                    raise RequestError(400, "x-megacook-strict-output must be true or false")
                lowered = value.strip().lower()
                if lowered in ("true", "1", "yes", "on"):
                    strict = True
                elif lowered in ("false", "0", "no", "off"):
                    strict = False
                else:
                    raise RequestError(400, "x-megacook-strict-output must be true or false")
        return strict

    def _structured_order(self, candidates):
        """Order auto candidates by past structured-output validity.

        Laplace-smoothed valid rate from the store counts; unseen models sit
        in the middle (0.5), known-good rise, known-bad sink. Stable, so
        equal scores keep the existing routing order.
        """
        by_model = self.store.structured_summary()["by_model"]

        def score(pair):
            row = by_model.get(model_key(pair[0], pair[1])) or {}
            return (row.get("valid", 0) + 1) / (row.get("total", 0) + 2)

        return sorted(candidates, key=lambda pair: -score(pair))

    def _validate_structured(self, obj, work):
        """(errors, obj, refused) for a strict answer.

        Send-tool enforcement runs first and wins: a refused send call is
        never repaired, rewritten or failed over. When a refusal happened,
        only the remaining tool calls are validated (the refusal text is
        not judged against response_format); if those are also invalid the
        caller fails closed with 502 rather than emitting them.
        """
        self.last_flags["send_tools"] = []
        enforced = self._enforce_send_tools(obj)
        refused = self.last_flags.get("send_tools") == ["refused"]
        if refused:
            probe = {k: v for k, v in work.items()
                     if k not in ("response_format", "tool_choice")}
            errors, _ = validate_completion(enforced, probe)
            return errors, enforced, True
        errors, normalised = validate_completion(enforced, work)
        return errors, normalised, False

    @staticmethod
    def _assembled_completion(chunks):
        """Assemble buffered stream chunks into a completion for validation."""
        content = []
        finish = None
        for obj in chunks:
            for choice in obj.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta") if isinstance(choice.get("delta"), dict) \
                    else choice.get("message")
                if isinstance(delta, dict):
                    part = delta.get("content")
                    if isinstance(part, str):
                        content.append(part)
                    elif isinstance(part, list):
                        content.extend(x["text"] for x in part
                                       if isinstance(x, dict)
                                       and isinstance(x.get("text"), str))
                if choice.get("finish_reason") is not None:
                    finish = choice["finish_reason"]
        message = {"role": "assistant", "content": "".join(content) or None}
        calls = assemble_tool_calls(chunks)
        if calls:
            message["tool_calls"] = [
                {"id": c.get("id") or f"call_{i}", "type": "function",
                 "function": {"name": c.get("name") or "",
                              "arguments": c.get("arguments") or ""}}
                for i, c in enumerate(calls)]
        return {"id": "megacook-strict", "object": "chat.completion",
                "choices": [{"index": 0, "message": message,
                             "finish_reason": finish or "stop"}]}

    @staticmethod
    def _sse_events_for(obj):
        """Synthesise SSE events for a normalised (fence-stripped) answer."""
        message = obj["choices"][0]["message"]
        delta = {"role": "assistant"}
        if message.get("content"):
            delta["content"] = message["content"]
        if message.get("tool_calls"):
            delta["tool_calls"] = [
                {"index": i, "id": c.get("id"), "type": "function",
                 "function": c.get("function") or {}}
                for i, c in enumerate(message["tool_calls"])]
        chunk = {"id": obj.get("id") or "megacook-strict",
                 "object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": delta,
                              "finish_reason": obj["choices"][0].get("finish_reason") or "stop"}]}
        return [b"data: " + json.dumps(chunk).encode() + b"\n\n", b"data: [DONE]\n\n"]

    def _complete_upstream(self, work, candidates, streaming, task_id=None, role=None,
                           max_attempts=6, pinned_cohere=False, session=None, primary=0,
                           queue_bound=0.0, strict_active=False, priority="normal",
                           client_gone=None):
        """One walk down the candidate chain per pass, retrying transient 429/503s.

        A call that only saw 429/503 (or found every candidate cooling) waits
        out the shortest cooldown, as long as that wait is at most
        ``retry.max_wait_seconds``, and walks the chain again — up to
        ``retry.max_retries`` times — instead of failing the call.

        Retried attempts count against the per-task attempt budget
        (``max_attempts_per_task``): the router never starts a retry it has no
        budget for, and a retry pass stops cleanly when the budget is spent
        instead of tripping the task breaker mid-pass — the call then fails
        with the same 503 as with retry off.
        """
        _, retry_max, retry_wait = self._retry_policy()
        errors = []
        tries = 0
        queued = 0.0
        queue_tried = False
        while True:
            out = self._attempt_pass(
                work, candidates, streaming, errors, task_id=task_id, role=role,
                max_attempts=max_attempts, pinned_cohere=pinned_cohere,
                session=session, primary=primary, retry_pass=tries > 0 or queued > 0,
                strict_active=strict_active, priority=priority)
            if out[0] is not None:
                if queued > 0:
                    self.last_flags["queued_seconds"] = round(queued, 2)
                return out
            retryable_only = out[1]
            reserve_after = getattr(self._local, "reserve_after", None)

            # Queue rather than fail when every free lane is cooling and the
            # caller allowed it (queue_bound > 0): wait out the soonest
            # cooldown in slices, rechecking, then walk the chain again. A wait
            # longer than the bound is refused at once with Retry-After.
            if queue_bound > 0 and not queue_tried and (retryable_only or reserve_after is not None):
                queue_tried = True
                delay = self._next_retry_delay(candidates)
                waits = [w for w in (delay, reserve_after) if w is not None and w > 0]
                if waits:
                    wait_needed = min(waits)
                    reserve_bound = reserve_after is not None and reserve_after <= wait_needed
                    if task_id and self.store.task_attempts(task_id) >= max_attempts:
                        # The per-task attempt budget is spent: waiting for a
                        # lane could not buy an attempt, so refuse at once
                        # with the documented queue error, never a 429.
                        if reserve_bound and delay is None:
                            raise RequestError(
                                503, "only the priority reserve remains on every "
                                     "free lane and the task attempt budget is "
                                     f"spent; earliest reset in {math.ceil(wait_needed)}s",
                                "priority_reserve",
                                retry_after=max(1, math.ceil(wait_needed)))
                        raise RequestError(
                            503, "every free lane is cooling and the task attempt "
                                 f"budget is spent; earliest free lane in {math.ceil(wait_needed)}s",
                            "free_lanes_exhausted_queued",
                            retry_after=math.ceil(wait_needed))
                    if wait_needed > queue_bound:
                        if reserve_bound:
                            raise RequestError(
                                503, "only the priority reserve remains on every "
                                     f"free lane; earliest reset in {math.ceil(wait_needed)}s",
                                "priority_reserve",
                                retry_after=max(1, math.ceil(wait_needed)))
                        raise RequestError(
                            503, "every free lane is cooling; earliest free lane in "
                                 f"{math.ceil(wait_needed)}s", "free_lanes_exhausted_queued",
                            retry_after=math.ceil(wait_needed))

                    def lane_ready(candidates=candidates, priority=priority):
                        for provider, mid in candidates:
                            try:
                                if self.store.status_priority(
                                        provider, mid, priority)["available"]:
                                    return True
                            except Exception:  # lane vanished on reload etc.
                                continue
                        return False

                    # Priority-ordered admission with ageing; a waiter whose
                    # lane is not ready does not block ready waiters, and a
                    # disconnected waiter is removed without reserving quota.
                    # Known gap, owned by the kill-switch lane (#204/#234),
                    # not changed here: gates ran before queueing, so a kill
                    # switch flipped while queued is not re-checked on
                    # admission (pre-existing behaviour, preserved).
                    admitted, waited = self._priority_gate.wait_turn(
                        priority, queue_bound, lane_ready, client_gone,
                        self.sleep,
                        ageing_seconds=(self.cfg.get("priority") or {}).get(
                            "queue_ageing_seconds", 30.0))
                    if admitted:
                        log.warning("all free lanes were cooling; queued %.1fs then retrying", waited)
                        queued += waited
                        tries = 0
                        errors = []
                        continue
                    delay = self._next_retry_delay(candidates)
                    remaining_reserve = (max(0.0, reserve_after - waited)
                                         if reserve_after is not None else None)
                    if remaining_reserve and (delay is None or remaining_reserve <= delay):
                        raise RequestError(
                            503, "only the priority reserve remains on every "
                                 f"free lane after queueing {waited:.1f}s; "
                                 f"earliest reset in {math.ceil(remaining_reserve)}s",
                            "priority_reserve",
                            retry_after=max(1, math.ceil(remaining_reserve)))
                    delay = delay or 0.0
                    raise RequestError(
                        503, "every free lane is still cooling after queueing "
                             f"{waited:.1f}s; earliest free lane in {math.ceil(delay)}s",
                        "free_lanes_exhausted_queued", retry_after=math.ceil(delay))

            if tries >= retry_max or not retryable_only:
                break
            if task_id and self.store.task_attempts(task_id) >= max_attempts:
                break  # no per-task attempt budget left for another pass
            delay = self._next_retry_delay(candidates)
            if delay is None or delay > retry_wait:
                break
            tries += 1
            log.warning("upstream only answered 429/503; retrying in %.1fs (retry %d of %d)",
                        delay, tries, retry_max)
            self.sleep(delay)
        structured_errors = getattr(self._local, "structured_errors", [])
        if structured_errors:
            # Strict validation failed on every model that answered (after
            # the one repair attempt and failover): a stable 502, and the
            # invalid answer was never cached or emitted.
            raise RequestError(
                502, "model output failed structured validation: "
                     + "; ".join(structured_errors[:5]),
                "invalid_model_output")
        reserve_after = getattr(self._local, "reserve_after", None)
        if reserve_after is not None:
            message = ("only the priority reserve remains on every free lane; "
                       f"earliest reset in {math.ceil(reserve_after)}s")
            if errors:
                message += "; " + "; ".join(errors)
            raise RequestError(503, message, "priority_reserve",
                               retry_after=max(1, math.ceil(reserve_after)))
        status = 503
        message = "no free model is currently available (missing credentials, quota, cooldown, or upstream failure)"
        if errors:
            message += "; " + "; ".join(errors)
        if queued > 0 and retryable_only:
            # We waited for a lane and the post-queue walk still found only
            # 429/503: keep the documented queue error and Retry-After.
            delay = self._next_retry_delay(candidates) or 0.0
            raise RequestError(
                503, "every free lane is still cooling after queueing "
                     f"{queued:.1f}s; earliest free lane in {math.ceil(delay)}s",
                "free_lanes_exhausted_queued", retry_after=math.ceil(delay))
        raise RequestError(status, message, "no_free_model_available")

    def _acquire_slot(self, provider, spec):
        """Acquire the provider concurrency slot; returns (slot, admitted).

        Cloud lanes never queue here (the candidate chain moves on). A local
        server is usually single-flight, so local-lane requests queue briefly
        (``queue_timeout_seconds``) instead of failing over instantly. The
        wait happens outside the state lock; after acquiring, the slot is
        re-checked against the published generation so a config reload can
        never admit work on a stale, higher-limit semaphore.
        """
        queue = 0.0
        if provider in local_providers(self.cfg):
            try:
                queue = max(0.0, float(spec.get("queue_timeout_seconds", 0) or 0))
            except (TypeError, ValueError):
                queue = 0.0
        deadline = time.monotonic() + queue
        while True:
            with self._state_lock:
                slot = self._slots.get(provider)
                if slot is None or slot.acquire(blocking=False):
                    return slot, True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return slot, False
            if not slot.acquire(timeout=remaining):
                return slot, False
            with self._state_lock:
                if self._slots.get(provider) is slot:
                    return slot, True
            slot.release()  # generation changed while queued; retry on the new slot
            if time.monotonic() >= deadline:
                with self._state_lock:
                    return self._slots.get(provider), False

    def _attempt_pass(self, work, candidates, streaming, errors, task_id=None, role=None,
                      max_attempts=6, pinned_cohere=False, session=None, primary=0,
                      retry_pass=False, strict_active=False, priority="normal"):
        """Walk the candidate chain once; returns (model, obj) or (None, retryable_only).

        ``primary`` is how many leading candidates come from an explicitly
        requested model: those only move on to a fallback target on a transient
        429/503, never on a real error answer. ``retryable_only`` reports
        whether every upstream failure this pass was a transient 429/503.
        ``retry_pass`` marks passes the retry loop started on its own: those
        stop at the per-task attempt budget instead of raising the breaker, so
        a retry cannot turn a 503 into a mid-pass task_attempt_limit.
        """
        retryable_only = True
        left_other_provider = False
        dropped = set()
        self._local.reserve_after = None
        # Strict structured state: at most one repair attempt per request,
        # then failover down the remaining chain, all inside the attempt
        # budget. Every queued attempt still reserves quota via consume().
        structured_errors = []
        self._local.structured_errors = structured_errors
        repair_used = False
        # Attempt cap spans retry passes too, not just one pass.
        structured_attempts = getattr(self._local, "structured_attempts", 0)
        entries = [{"provider": p, "mid": m, "work": work,
                    "primary": i < primary} for i, (p, m) in enumerate(candidates)]
        while entries:
            entry = entries.pop(0)
            provider, mid = entry["provider"], entry["mid"]
            work = entry["work"]
            is_primary = entry["primary"]
            if provider in dropped and not entry.get("repair"):
                continue
            if strict_active and structured_attempts >= max_attempts:
                break
            self._local.structured_attempts = structured_attempts
            if task_id and self.store.task_attempts(task_id) >= max_attempts:
                if retry_pass or structured_errors:
                    break
                last = ("; last error: " + errors[-1]) if errors else ""
                raise RequestError(429, f"task {task_id}: attempt budget exhausted "
                                        f"({max_attempts} failed upstream attempts){last}",
                                   "task_attempt_limit")
            # Snapshot provider settings under the same lock reload_config()
            # uses, so the early checks and the slot admission below see a
            # coherent generation.
            with self._state_lock:
                spec = self.cfg["providers"].get(provider) or {}
            if left_other_provider and spec.get("no_personal_context"):
                errors.append(f"{provider}: outside-gated provider is not a fallback target")
                continue
            if not spec.get("no_personal_context"):
                left_other_provider = True
            if self.store.get_state(f"hard_disabled:{provider}"):
                errors.append(f"{provider}: hard-disabled until the owner re-enables it")
                if is_primary:
                    retryable_only = False
                    break
                continue
            if self.store.unavailable(f"unavailable_model:{model_key(provider, mid)}"):
                errors.append(f"{model_key(provider, mid)}: marked unavailable")
                if is_primary:
                    retryable_only = False
                    break
                continue
            key, base = self.credentials(provider)
            if not key:
                if is_primary:
                    retryable_only = False
                    break
                continue
            # Acquire after every path that may still skip this provider, so
            # no early continue can leak a slot (see _acquire_slot for the
            # reload-generation guarantee and local-lane queueing).
            slot, admitted = self._acquire_slot(provider, spec)
            if not admitted:
                errors.append(f"{provider}: concurrency limit reached")
                continue
            prepared = self.prepare(work, provider, mid, role=role)
            if prepared is None:
                if slot is not None:
                    slot.release()
                errors.append(f"{model_key(provider, mid)}: request too large")
                if is_primary:
                    retryable_only = False
                    break
                continue
            payload, neurons = prepared
            if strict_active:
                structured_attempts += 1
                self._local.structured_attempts = structured_attempts
            admitted, reason, reserve_after = self.store.consume_result(
                provider, mid, neurons, priority)
            if not admitted:
                if strict_active:
                    structured_attempts -= 1
                    self._local.structured_attempts = structured_attempts
                if slot is not None:
                    slot.release()
                if reason == "reserve":
                    # Only the protected reserve remains here: try the next
                    # eligible free lane; a pinned model stops instead of
                    # drifting (same rule as pinned quota exhaustion).
                    current = getattr(self._local, "reserve_after", None)
                    self._local.reserve_after = (reserve_after if current is None
                                                 else min(current, reserve_after))
                    errors.append(f"{model_key(provider, mid)}: priority reserve only")
                    if is_primary:
                        break
                    continue
                if is_primary and not self._cooling(provider, mid):
                    # The requested model is out of local quota or budget, not
                    # cooling from a 429/503: report that instead of drifting.
                    retryable_only = False
                    break
                continue
            started = time.monotonic()
            resp = None
            try:
                req_headers = {
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream" if streaming else "application/json",
                    "User-Agent": self.user_agent(provider),
                }
                if not spec.get("anonymous") and key != ANONYMOUS_KEY:
                    req_headers["Authorization"] = f"Bearer {key}"
                if provider == "opencode-go":
                    # OpenCode monitors traffic for abuse: identify the client and keep one
                    # stable session id per conversation (a missing header is HTTP 400).
                    req_headers["x-opencode-session"] = opencode_session_id(work, session, task_id)
                chat_path = spec.get("chat_path") or "/chat/completions"
                timeout = spec.get("timeout_seconds") or self.cfg["server"]["timeout_seconds"]
                resp = self.transport(provider, base + chat_path, payload, req_headers,
                                      timeout)
                self._note_rate_limit_headers(
                    provider, mid, getattr(resp, "headers", None))
                status = getattr(resp, "status", 200)
                if status != 200:
                    raise UpstreamError(status, header(resp, "Retry-After"))

                record_state = {"done": False}

                def finish(success, error, provider=provider, mid=mid, started=started,
                           record_state=record_state, usage=None,
                           task_id=task_id, role=role, priority=priority):
                    if record_state["done"]:
                        return
                    record_state["done"] = True
                    latency = time.monotonic() - started
                    if success:
                        self.store.record(provider, mid, True, latency, usage=usage,
                                          task_id=task_id, role=role, priority=priority)
                    else:
                        self._failure(provider, mid, latency, error, task_id=task_id,
                                      role=role, priority=priority)

                def fail_invalid(verrors, provider=provider, mid=mid, started=started,
                                 record_state=record_state, task_id=task_id, role=role,
                                 priority=priority):
                    # Invalid structured output is a failed attempt (quota
                    # already reserved, task budget charged) but never a
                    # cooldown: the same model gets its one repair attempt
                    # immediately, and other models are not punished.
                    if record_state["done"]:
                        return
                    record_state["done"] = True
                    self.store.record_structured(provider, mid, False)
                    self.store.record(
                        provider, mid, False, time.monotonic() - started,
                        "invalid structured output: " + "; ".join(verrors[:3]),
                        task_id=task_id, role=role, priority=priority)

                if not streaming:
                    raw = resp.read(16 * 1024 * 1024 + 1)
                    if len(raw) > 16 * 1024 * 1024:
                        raise UpstreamError(502, message="upstream response too large")
                    obj = json.loads(raw)
                    if not isinstance(obj, dict):
                        raise UpstreamError(502, message="invalid upstream response")
                    raise_embedded(obj)
                    if not isinstance(obj.get("choices"), list) or not obj["choices"]:
                        raise UpstreamError(502, message="upstream response has no choices")
                    self._check_routed_model(provider, mid, obj)
                    if strict_active:
                        verrors, obj, refused = self._validate_structured(obj, work)
                        if verrors:
                            fail_invalid(verrors)
                            structured_errors.extend(verrors)
                            errors.append(
                                f"{model_key(provider, mid)}: invalid structured output")
                            retryable_only = False
                            resp.close()
                            if slot is not None:
                                slot.release()
                            if not refused and not repair_used:
                                repair_used = True
                                prev = previous_content(obj)
                                if prev is None:
                                    calls = obj["choices"][0]["message"].get("tool_calls")
                                    prev = json.dumps(calls) if calls else None
                                entries.insert(0, {
                                    "provider": provider, "mid": mid,
                                    "work": repair_work(work, verrors, prev),
                                    "primary": is_primary, "repair": True})
                            continue
                        if not refused:
                            self.store.record_structured(provider, mid, True)
                    else:
                        obj = self._enforce_send_tools(obj)
                    finish(True, None, usage=safe_usage(obj))
                    resp.close()
                    if slot is not None:
                        slot.release()
                    return model_key(provider, mid), obj

                if "text/event-stream" not in (header(resp, "Content-Type") or "").lower():
                    raise UpstreamError(502, message="upstream did not return an event stream")
                if strict_active:
                    # Strict streams are buffered in full and validated
                    # (send-tool checks included) before anything is
                    # emitted; non-strict streams below stay unbuffered.
                    buffered, chunks, total = [], [], 0
                    done = finished = False
                    stream_usage = None
                    for event in sse_events(resp):
                        buffered.append(event)
                        total += len(event)
                        if total > 16 * 1024 * 1024:
                            raise UpstreamError(502, message="upstream stream too large")
                        d, f, has_data = inspect_event(event)
                        finished = finished or f
                        u = event_usage(event)
                        if u is not None:
                            stream_usage = u
                        if has_data and not d:
                            event_obj, _ = parse_sse_obj(event)
                            if event_obj is not None:
                                if not chunks:
                                    self._check_routed_model(provider, mid, event_obj)
                                chunks.append(event_obj)
                        if d:
                            done = True
                            break
                    if not done and not finished:
                        raise UpstreamError(502, message="upstream stream ended prematurely")
                    assembled = self._assembled_completion(chunks)
                    verrors, normalised, refused = self._validate_structured(assembled, work)
                    if verrors:
                        fail_invalid(verrors)
                        structured_errors.extend(verrors)
                        errors.append(
                            f"{model_key(provider, mid)}: invalid structured output")
                        retryable_only = False
                        resp.close()
                        if slot is not None:
                            slot.release()
                        if not refused and not repair_used:
                            repair_used = True
                            prev = previous_content(assembled)
                            if prev is None:
                                calls = assembled["choices"][0]["message"].get("tool_calls")
                                prev = json.dumps(calls) if calls else None
                            entries.insert(0, {
                                "provider": provider, "mid": mid,
                                "work": repair_work(work, verrors, prev),
                                "primary": is_primary, "repair": True})
                        continue
                    if not refused:
                        self.store.record_structured(provider, mid, True)
                    finish(True, None, usage=stream_usage)
                    resp.close()
                    if refused:
                        out_events = refusal_events()
                    elif normalised is not assembled and \
                            previous_content(normalised) != previous_content(assembled):
                        out_events = self._sse_events_for(normalised)
                    else:
                        out_events = buffered
                        if not done:
                            out_events = buffered + [b"data: [DONE]\n\n"]
                    return model_key(provider, mid), BufferedStream(out_events, slot)
                events = sse_events(resp)
                prefix = []
                done = finished = False
                prefix_usage = None
                for event in events:
                    prefix.append(event)
                    done, finished, has_data = inspect_event(event)
                    u = event_usage(event)
                    if u is not None:
                        prefix_usage = u
                    if has_data:
                        if not done:
                            event_obj, _ = parse_sse_obj(event)
                            self._check_routed_model(provider, mid, event_obj)
                        break
                    if len(prefix) > 100:
                        raise UpstreamError(502, message="upstream stream had no data")
                else:
                    raise UpstreamError(502, message="empty upstream stream")
                stream = Stream(resp, events, prefix, finish)
                stream.finished = finished
                stream.done = done
                stream.usage = prefix_usage
                stream = SendToolStream(stream, self)
                if slot is not None:
                    # Hold the slot until the stream closes.
                    stream = SlotStream(stream, slot)
                return model_key(provider, mid), stream
            except RequestError:
                if resp is not None:
                    resp.close()
                if slot is not None:
                    slot.release()
                raise
            except Exception as e:
                if resp is not None:
                    resp.close()
                if slot is not None:
                    slot.release()
                if isinstance(e, UpstreamError) and getattr(e, "rate_limit", None):
                    self._note_rate_limit_headers(provider, mid, None,
                                                  parsed=e.rate_limit)
                latency = time.monotonic() - started
                if isinstance(e, RoutedModelError):
                    # openrouter/free answered with a model that is not proven free:
                    # record the failure and move on; the response never reaches the
                    # caller, and an explicitly requested model is reported, not
                    # silently replaced.
                    errors.append(f"{model_key(provider, mid)}: "
                                  f"{self._failure(provider, mid, latency, e, task_id=task_id, role=role, priority=priority)}")
                    # _failure leaves 400-class rejections uncooled (they are usually
                    # the caller's fault); this one is the upstream's, so cool just
                    # this model so the same route is not retried on every call.
                    self.store.cool(model_key(provider, mid), None, self.rand(), 0)
                    retryable_only = False
                    if is_primary:
                        break
                    continue
                if isinstance(e, UpstreamError) and is_context_length_error(
                        e.status, e.provider_code, e.provider_message):
                    # The prompt does not fit this model: remember the observed
                    # limit for a bounded time and, for auto, fail over to the
                    # next eligible (fit-filtered) model instead of giving up.
                    # An explicitly requested model keeps its existing error
                    # semantics: its answer is reported, not routed around.
                    self._learn_context_limit(provider, mid, work, role=role)
                    errors.append(f"{model_key(provider, mid)}: context length exceeded")
                    self._failure(provider, mid, latency, e, task_id=task_id, role=role,
                                  priority=priority)
                    retryable_only = False
                    if is_primary or (pinned_cohere and provider == "cohere"):
                        break
                    continue
                if model_not_found(e):
                    self.store.mark_unavailable(
                        f"unavailable_model:{model_key(provider, mid)}",
                        MODEL_UNAVAILABLE_TTL_SECONDS,)
                    self.store.record(provider, mid, False, latency, "model not found",
                                      task_id=task_id, role=role, priority=priority)
                    log.warning("%s marked unavailable after model-not-found", model_key(provider, mid))
                    errors.append(f"{model_key(provider, mid)}: model not found")
                    retryable_only = False
                    if is_primary:
                        # The requested model does not exist upstream: that is a
                        # real answer from it, not a transient failure to route around.
                        break
                    continue
                errors.append(f"{model_key(provider, mid)}: {self._failure(provider, mid, latency, e, task_id=task_id, role=role, priority=priority)}")
                transient = retryable_error(e)
                if not transient:
                    retryable_only = False
                if pinned_cohere and provider == "cohere":
                    break
                if is_primary and not transient:
                    # An explicitly requested model answered with something other
                    # than 429/503: report that instead of quietly serving another model.
                    break
                if (not streaming and provider not in dropped
                        and any(e["provider"] != provider for e in entries)
                        and self._provider_demoted(provider)):
                    # The provider just crossed into demoted territory (for example
                    # after repeated 429s): do not spend the rest of this request on
                    # its other models when a healthy provider is still queued.
                    dropped.add(provider)

        return None, retryable_only

    def _check_prefix(self, body, scope):
        """Report-only stable-prefix guard: log when system+tools prefix changes per scope."""
        cur = prefix_fingerprint(body)
        key = f"prefix:{scope}"
        prev_raw = self.store.get_state(key)
        if prev_raw:
            try:
                prev = json.loads(prev_raw)
            except ValueError:
                prev = None
            if isinstance(prev, dict) and prev.get("hash") != cur["hash"]:
                reasons = []
                if prev.get("canonical") != cur["canonical"]:
                    if prev.get("tool_names") != cur["tool_names"]:
                        same = sorted(prev.get("tool_names") or []) == sorted(cur["tool_names"])
                        reasons.append("tool_order_change" if same else "tools_changed")
                    else:
                        reasons.append("system_changed")
                    reasons.extend(cur["volatile"])
                else:
                    reasons.append("whitespace_or_key_order")
                if not reasons:
                    reasons = ["prefix_changed"]
                self.store.record_prefix_change(scope, reasons)
                log.info("prefix change scope=%s reasons=%s", scope, ",".join(reasons))
        self.store.set_state(key, json.dumps({"hash": cur["hash"], "canonical": cur["canonical"],
                                              "tool_names": cur["tool_names"]}))

    def _check_routed_model(self, provider, mid, obj):
        """Refuse an answer whose routed model is not proven free.

        Only openrouter/free is checked (routed_model_is_free): its upstream
        response must name a concrete ``vendor/model:free`` model. Anything else
        raises RoutedModelError so the candidate chain moves on and the response
        never reaches the caller.
        """
        routed = obj.get("model") if isinstance(obj, dict) else None
        if routed_model_is_free(provider, mid, routed):
            return
        shown = repr(routed)
        if len(shown) > 80:
            shown = shown[:77] + "..."
        raise RoutedModelError(
            400,
            message=(f"{model_key(provider, mid)}: routed model {shown} is not a free model; "
                     "response refused"),
        )

    def _enforce_send_tools(self, obj):
        before = json.dumps(obj, sort_keys=True, default=str)
        obj = enforce_completion(obj, self.cfg, self.env, self.send_alerts)
        if json.dumps(obj, sort_keys=True, default=str) != before:
            self.last_flags["send_tools"] = ["refused"]
        return obj

    def _provider_demoted(self, provider):
        if not (self.cfg.get("adaptive") or {}).get("enabled", True):
            return False
        return bool((self.store.provider_health([provider]).get(provider) or {}).get("demoted"))

    def _failure(self, provider, mid, latency, error, task_id=None, role=None,
                 priority=None):
        if isinstance(error, UpstreamError):
            status = error.status
            message = str(error)
            retry = error.retry_after
            code = str(error.provider_code) if error.provider_code is not None else ""
            if code == "1302":
                status = 429
                message = "HTTP 429 (provider rate limit 1302)"
            elif code == "1113":
                self.store.set_state(f"hard_disabled:{provider}", "1")
                self.store.record(provider, mid, False, latency,
                                  "provider error 1113: no balance",
                                  task_id=task_id, role=role, priority=priority)
                log.warning("%s hard-disabled after provider error 1113", provider)
                return "provider error 1113: no balance"
        elif isinstance(error, (json.JSONDecodeError, UnicodeDecodeError)):
            status, message, retry = 502, "invalid upstream response", None
        else:
            status, message, retry = 0, f"upstream connection error ({type(error).__name__})", None
        self.store.record(provider, mid, False, latency, message, task_id=task_id,
                          role=role, priority=priority)
        target = provider
        minimum = 0
        if status == 429:
            # Rate limits are per model on free tiers: cool just this model and
            # let the loop rotate to the next free one.
            target = model_key(provider, mid)
            self.store.record_rate_limit(provider, mid, retry)
        elif status in (401, 402, 403):
            minimum = self.cfg["server"]["backoff_max_seconds"]
        elif status in (400, 404, 409, 413, 422):
            # Request/model-specific rejection: don't cool other models on this provider.
            target = model_key(provider, mid)
            if status in (400, 413, 422):
                log.warning("%s failed: %s", model_key(provider, mid), message)
                return message
        if provider in local_providers(self.cfg) and status in (0, 502, 503):
            # A stopped local server is marked down for the recheck window:
            # later requests skip it with no added delay, and the first
            # request after the window passively rechecks it.
            spec = self.cfg["providers"].get(provider) or {}
            try:
                minimum = max(minimum, float(spec.get("recheck_seconds", 30) or 30))
            except (TypeError, ValueError):
                minimum = max(minimum, 30)
        delay = self.store.cool(target, retry, self.rand(), minimum)
        log.warning("%s failed: %s; %s cooling for %.1fs", model_key(provider, mid), message, target, delay)
        return message

    def stats(self):
        ranking = self.store.ranking(self.models())
        structured = self.store.structured_summary()
        for r in ranking:
            configured = bool(self.credentials(r["provider"])[0])
            status = self.store.status(r["provider"], r["id"])
            counts = structured["by_model"].get(r["model"]) or {}
            r.update(configured=configured, available=configured and status["available"],
                     cooling_until=status["cooling_until"],
                     structured_valid=counts.get("valid", 0),
                     structured_invalid=counts.get("invalid", 0))
        auto = self.store.get_state("autoscaler")
        snap = self.store.quota_snapshot()
        usage = self.store.usage_summary()
        return {
            "free_only": True,
            "config": {"reloads": self.config_reloads, "error": self.cfg_error},
            "models": ranking,
            "providers": snap,
            "priority": self._priority_block(snap, usage),
            "provider_usage": self.store.provider_ledger(),
            "provider_health": self.store.provider_health(),
            "autoscaler": json.loads(auto) if auto else None,
            "usage": usage,
            "tasks": self.store.task_summary(),
            "rate_limits": self.store.rate_limit_summary(),
            "prefix": self.store.prefix_summary(),
            "structured": structured,
            "cache": self.cache.snapshot(),
            "jarvis": jarvis_zc.snapshot(),
            "paid": self._paid_report(self.store.clock()),
        }

    def _paid_report(self, now):
        """Paid-spend field, always populated (0 when no paid spend is tracked).

        Real values are reported when a paid model and the store's spend
        methods exist; otherwise the field is an explicit zero, never null,
        so dashboards/CLI consumers can distinguish "£0 proven" from
        "not reported".
        """
        pm = self.paid_model() if hasattr(self, "paid_model") else None
        # paid_spent_since/paid_spent_total were dropped from Store as dead code;
        # only report tracked paid spend when both the paid model and store
        # methods exist.
        if (pm and hasattr(self.store, "paid_spent_since")
                and hasattr(self.store, "paid_spent_total")):
            pcfg = self.cfg.get("paid") or {}
            day_start, _ = day_window(now, "UTC", "00:00")
            return {
                "model": model_key(pm[0], pm[1]["id"]),
                "daily_usd": pcfg.get("daily_usd"),
                "lifetime_usd": pcfg.get("lifetime_usd"),
                "spent_today_usd": round(self.store.paid_spent_since(day_start), 6),
                "spent_lifetime_usd": round(self.store.paid_spent_total(), 6),
                "roles": pcfg.get("roles"),
            }
        return {
            "model": None,
            "daily_usd": 0,
            "lifetime_usd": 0,
            "spent_today_usd": 0,
            "spent_lifetime_usd": 0,
            "roles": [],
        }

    def status_report(self):
        """Compact read-only summary for dashboards (no credentials, no prompts)."""
        now = self.store.clock()
        snap = self.store.quota_snapshot()
        rl = self.store.rate_limit_summary()
        ranking = self.store.ranking(self.models())
        for row in ranking:
            row["configured"] = bool(self.credentials(row["provider"])[0])
            st = self.store.status(row["provider"], row["id"])
            row["available"] = row["configured"] and st["available"]
            row["cooling_until"] = st["cooling_until"]
        auto_raw = self.store.get_state("autoscaler")
        try:
            auto = json.loads(auto_raw) if auto_raw else None
        except ValueError:
            auto = {"status": "unreadable"}
        cooldowns = {}
        providers = {}
        usage_by_provider = self.store.provider_ledger()
        health_by_provider = self.store.provider_health()
        for name, p in self.cfg["providers"].items():
            if not p.get("enabled", True):
                providers[name] = {"enabled": False}
                continue
            buckets = snap.get(name, {}).get("buckets", {})
            cools = snap.get(name, {}).get("cooldowns", {})
            cooldowns.update({k: v["until"] for k, v in cools.items()})
            mine = [k for k in rl["by_model"] if k.startswith(name + "/")]
            providers[name] = {
                "enabled": True,
                "configured": bool(self.credentials(name)[0]),
                "models": [model_key(pp, mid) for pp, mid in self.models() if pp == name],
                "buckets": buckets,
                "rate_limits_today": sum(rl["by_model"][k]["today"] for k in mine),
                "last_rate_limited_at": max((rl["by_model"][k]["last_at"] for k in mine),
                                            default=None),
                "usage": usage_by_provider.get(name),
                "health": health_by_provider.get(name),
            }
        try:
            dead_letter = read_dead_letter(self.cfg, limit=20)
        except DeadLetterError as e:
            # An unreadable/corrupt dead-letter file must be visible, not look empty.
            dead_letter = {"file": str(dead_letter_path(self.cfg)), "count": None,
                           "items": [], "error": str(e)}
        workers = {
            "current": auto.get("current_workers") if auto else None,
            "target": auto.get("target_workers") if auto else None,
            "queue_depth": auto.get("queue_depth") if auto else None,
            "dry_run": auto.get("dry_run") if auto else None,
            "status": auto.get("status") if auto else "autoscaler_not_ticked",
            "last_tick": auto.get("timestamp") if auto else None,
        }
        paid = self._paid_report(now)
        stale_after = (self.cfg.get("nodes") or {}).get("stale_after_seconds", 90)
        nodes = self.store.list_nodes(stale_after=stale_after)
        active_nodes = [n for n in nodes if not n["stale"]]
        return {
            "object": "megacook.status",
            "time": now,
            "free_only": True,
            "providers": providers,
            "models": ranking,
            "workers": workers,
            "queue_depth": workers["queue_depth"],
            "cooldowns": cooldowns,
            "rate_limits": rl,
            "priority": self._priority_block(snap),
            "last_errors": self.store.last_errors(20),
            "dead_letter": dead_letter,
            "paid": paid,
            "tokens": self.tokens_split(),
            "nodes": {"count": len(active_nodes),
                      "active_count": len(active_nodes),
                      "stale_count": len(nodes) - len(active_nodes),
                      "stale_after_seconds": stale_after,
                      "items": active_nodes},
        }

    def tokens_split(self):
        """Reported token usage split free vs paid, for dashboards.

        Paid rows are the usage table rows whose model key is configured
        `paid = true` right now; every other row is free. Failed attempts are
        counted in requests/failed (never in the token sums, which only include
        success=1 rows in usage_summary()).
        """
        u = self.store.usage_summary()
        paid_keys = set()
        for name, p in self.cfg["providers"].items():
            for m in p.get("models") or []:
                if m.get("paid") is True:
                    paid_keys.add(model_key(name, m["id"]))
        paid_rows = [v for k, v in u["by_model"].items() if k in paid_keys]
        paid_tokens = sum(v["total_tokens"] for v in paid_rows)
        paid_requests = sum(v["requests"] for v in paid_rows)
        paid_successful = sum(v["successful"] for v in paid_rows)
        return {
            "total": u["total_tokens"],
            "prompt": u["prompt_tokens"],
            "completion": u["completion_tokens"],
            "reasoning": u["reasoning_tokens"],
            "cached": u["cached_tokens"],
            "requests": u["requests"],
            "successful": u["successful"],
            "failed": u["requests"] - u["successful"],
            "no_usage": u["no_usage"],
            "tokens_per_success": u["tokens_per_success"],
            "free": {
                "tokens": u["total_tokens"] - paid_tokens,
                "requests": u["requests"] - paid_requests,
                "successful": u["successful"] - paid_successful,
            },
            "paid": {
                "tokens": paid_tokens,
                "requests": paid_requests,
                "successful": paid_successful,
                "models": sorted(k for k in paid_keys if k in u["by_model"]),
            },
        }


SESSION_ID_RE = re.compile(r"[A-Za-z0-9._:@-]{1,128}")


def header_session(headers):
    """Validated X-Megacook-Session header value, or None."""
    if not headers or not hasattr(headers, "items"):
        return None
    for key, value in headers.items():
        if str(key).lower() == "x-megacook-session" and isinstance(value, str):
            return value if SESSION_ID_RE.fullmatch(value) else None
    return None


def opencode_session_id(body, session=None, task_id=None) -> str:
    """Stable OpenCode Go session id (x-opencode-session).

    Prefers the caller's session id, then the task id, and falls back to a hash of
    the conversation's first message so every turn of one conversation shares it.
    """
    if session:
        return session
    if task_id:
        return task_id
    messages = body.get("messages") if isinstance(body, dict) else None
    head = messages[0] if isinstance(messages, list) and messages and isinstance(messages[0], dict) else {}
    seed = json.dumps({"role": head.get("role"), "content": head.get("content")},
                      ensure_ascii=False, sort_keys=True, default=str)
    return "megacook-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]


class RoutedModelError(UpstreamError):
    """The upstream answered with a model that is not proven free."""


ORFREE_ID = "openrouter/free"
OPENROUTER_FREE_ID = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+:free")


def routed_model_is_free(provider, mid, routed) -> bool:
    """Whether the upstream response proves the model that answered is free.

    Only OpenRouter's auto free router (``openrouter/free``) needs the proof: it
    chooses the real model per call, so the response's top-level ``model`` field
    is the only evidence of what answered. The value must be a concrete free id
    (``vendor/model:free`` — the same shape config.check_free accepts for
    openrouter). Missing, null or anything else fails closed.
    """
    if provider != "openrouter" or mid != ORFREE_ID:
        return True
    if not isinstance(routed, str) or routed == ORFREE_ID + ":free":
        return False
    return bool(OPENROUTER_FREE_ID.fullmatch(routed))


def model_not_found(error) -> bool:
    if not isinstance(error, UpstreamError) or error.status not in (400, 404):
        return False
    if error.status == 404:
        return True
    text = " ".join(str(x) for x in (error.provider_code, error.provider_message, error) if x)
    return bool(re.search(
        r"model.{0,48}(not found|does not exist|unknown|invalid|not available)|"
        r"(unknown|invalid|no such) model",
        text, re.I))


def credentials(cfg, provider, env=None):
    env = os.environ if env is None else env
    p = cfg["providers"][provider]
    base = p["base_url"]
    if provider == "cloudflare":
        account = env.get(p["account_id_env"], "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", account):
            return "", base
        base = base.replace("{account_id}", account)
    if p.get("anonymous") is True:
        # No credential on this lane: return the sentinel so the provider is
        # considered configured, and send no Authorization header upstream.
        return ANONYMOUS_KEY, base
    key = env.get(p["api_key_env"], "").strip()
    if not key or chr(13) in key or chr(10) in key:
        return "", base
    return key, base


def remaining_capacity(cfg, store, env=None):
    """Estimate remaining daily requests, counting shared provider pools only once."""
    snap = store.quota_snapshot()
    now = store.clock()
    pools = []
    a = cfg["autoscaler"]
    local = local_providers(cfg)
    for provider, p in cfg["providers"].items():
        if provider in local:
            continue  # local lane has no quota and must not inflate capacity
        if not p.get("enabled", True) or not credentials(cfg, provider, env)[0]:
            continue
        bs = snap[provider]["buckets"]
        shared = bs[f"provider:{provider}"]
        per_model = sum(bs[f"model:{model_key(provider, m['id'])}"]["daily_remaining"]
                        for m in p.get("models", []) if m.get("enabled", True))
        remaining = min(shared["daily_remaining"], per_model)
        if f"monthly:{provider}" in bs:
            remaining = min(remaining, bs[f"monthly:{provider}"]["daily_remaining"])
        if f"neurons:{provider}" in bs:
            # Estimate a typical Cloudflare request at 150 Neurons.
            remaining = min(remaining, math.floor(bs[f"neurons:{provider}"]["daily_remaining"] / 150))
        factor = 1.0
        if a["pacing_minutes"] > 0:
            seconds_left = max(60.0, shared["next_daily_reset"] - now)
            factor = min(1.0, a["pacing_minutes"] * 60.0 / seconds_left)
        pools.append({"provider": provider, "remaining": int(remaining), "pacing_factor": factor})
    return pools


# -- offline model inventory ----------------------------------------------------
# Router.models()/list_models() need a Store (and constructing a Router loads
# the persistent cache), and they silently drop every unusable lane, so
# "why is model X not listed?" had no offline answer. offline_models()
# explains every configured provider/model from config + env presence only:
# no Store, no cache, no network, and no credential value is ever returned
# (env var names and a present/absent boolean only).
def offline_models(cfg, env=None) -> dict:
    cfg = cfg if isinstance(cfg, dict) else {}
    providers = cfg.get("providers") if isinstance(cfg.get("providers"), dict) else {}
    env = {} if env is None else env
    rows, usable = [], 0
    for name in sorted(providers, key=str):
        p = providers[name] if isinstance(providers[name], dict) else {}
        allowed = provider_allowed(str(name), providers)
        anonymous = p.get("anonymous") is True
        # Mirror credentials() exactly, or "usable" here disagrees with
        # Router.models(): cloudflare also needs a valid account id, and a
        # key containing CR/LF is rejected there. Only echo a value that is
        # actually an env var name -- a secret pasted into api_key_env by
        # mistake must never be printed back as "credential_env".
        def _env_name(value):
            return value if isinstance(value, str) and ENV_NAME.fullmatch(value) else None

        env_name = _env_name(p.get("api_key_env"))
        account_env = _env_name(p.get("account_id_env"))
        key = str(env.get(env_name) or "").strip() if env_name else ""
        credential_present = anonymous or bool(
            key and "\r" not in key and "\n" not in key)
        # credentials() checks the cloudflare account before the anonymous
        # sentinel, so even an anonymous cloudflare lane needs a valid
        # account id to be listed by Router.models().
        if credential_present and str(name) == "cloudflare":
            account = str(env.get(account_env) or "").strip() if account_env else ""
            credential_present = bool(re.fullmatch(r"[A-Za-z0-9_-]+", account))
        models = p.get("models") if isinstance(p.get("models"), list) else []
        for m in models:
            if not isinstance(m, dict):
                continue
            reasons = []
            if not p.get("enabled", True):
                reasons.append("provider-disabled")
            if not m.get("enabled", True):
                reasons.append("model-disabled")
            if not allowed:
                reasons.append("provider-not-on-free-allowlist")
            if m.get("paid") is True:
                reasons.append("paid")
            if m.get("free") is not True:
                reasons.append("not-marked-free")
            else:
                try:
                    check_free(str(name), m, extra=providers)
                except Exception:  # ConfigError: not an allowlisted free id
                    if allowed:
                        reasons.append("not-an-allowlisted-free-model")
            if not credential_present:
                reasons.append("credential-env-missing")
            ok = not reasons
            usable += int(ok)
            rows.append({
                "provider": str(name), "model": m.get("id"),
                "key": f"{name}/{m.get('id')}", "usable": ok,
                "reasons": reasons, "anonymous": anonymous,
                "credential_env": env_name,
                "account_id_env": account_env if str(name) == "cloudflare" else None,
                "credential_present": credential_present,
                "training": m.get("training") is True,
                "free": m.get("free") is True,
            })
    return {"models": rows, "configured": len(rows), "usable": usable,
            "aliases": ["auto"], "network_used": False, "spends_nothing": True}


def main(argv=None) -> int:
    """``python3 -m megacook.router models [--config PATH]`` (offline)."""
    import argparse

    parser = argparse.ArgumentParser(prog="python3 -m megacook.router")
    sub = parser.add_subparsers(dest="command", required=True)
    md = sub.add_parser("models", help="offline model inventory with exclusion reasons")
    md.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except Exception as exc:
        print(f"router models: {exc}")
        return 2
    print(json.dumps(offline_models(cfg, env_with_file()), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
