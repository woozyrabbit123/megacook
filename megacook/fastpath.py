"""Fast-path router: instant ack/chat/status, heavy work handed off async.

Cookie's part of the Jarvis speed plan. Rules answer acks and status with
no model at all; short chat goes to a tiny *local* model (literal-loopback
endpoint only, validated by :mod:`megacook.local_models`, so it is £0 and
never leaves the machine); anything heavy is handed to the big model
asynchronously. The first event is always an ack, produced by rules only
before any model or handoff runs, so it lands well inside the 300 ms
budget. Replies stream as chunk events.

Fail closed: malformed input, a disabled gate, or a missing/broken tiny
model never invents an answer -- chat escalates to the heavy handoff, and
with no handoff configured the caller gets an explicit error event. This
module does not touch the kill switch, £0 wall, sendguard, leases or the
yes-gate; callers wire ``enabled`` to the existing kill-switch check.
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import time
import urllib.request

from .local_models import validate_endpoint, validate_model_id

ACK_BUDGET_MS = 300
MAX_INPUT_CHARS = 8000
_HEAVY_CHARS = 400

_ACKS = {
    "yo", "hi", "hello", "hey", "ok", "okay", "thanks", "thank you",
    "cheers", "good", "nice", "lol", "haha", "yes", "yeah", "no",
    "got it", "sound", "cool",
}
_STATUS = ("status", "progress", "how's it going", "hows it going",
           "how is it going", "what's happening", "whats happening",
           "any update", "update?")
_HEAVY = re.compile(
    r"\b(build|fix|debug|code|write|implement|refactor|research|plan|"
    r"email|push|merge|deploy|review|analyse|analyze|investigate|"
    r"create|open a pr|pull request|run the tests?|test suite)\b")


def classify(text) -> str:
    """Route by rules only: 'ack', 'status', 'chat' or 'heavy'."""
    if not isinstance(text, str):
        return "heavy"
    stripped = text.strip()
    lowered = stripped.lower().rstrip("!. ")
    if lowered in _ACKS or lowered.startswith(("thanks", "thank you", "cheers")):
        return "ack"
    if any(s in lowered for s in _STATUS):
        return "status"
    if "```" in stripped or len(stripped) > _HEAVY_CHARS or _HEAVY.search(lowered):
        return "heavy"
    return "chat"


class FastPathRouter:
    """Stream ack -> chunks/handoff events for one message.

    ``tiny_model``: callable(text) -> str or iterable of str chunks.
    ``heavy_handoff``: callable(text) -> result, run on a worker thread.
    ``status_provider``: callable() -> str, answered by rules, no model.
    ``enabled``: callable() -> bool gate (wire to the kill switch).
    ``clock``: monotonic clock, injectable for deterministic ack timing.
    """

    def __init__(self, tiny_model=None, heavy_handoff=None,
                 status_provider=None, enabled=None, clock=time.monotonic,
                 ack_budget_ms=ACK_BUDGET_MS, executor=None):
        self._tiny = tiny_model
        self._heavy = heavy_handoff
        self._status = status_provider
        self._enabled = enabled
        self._clock = clock
        self._budget = ack_budget_ms
        self._executor = executor
        self._own_executor = None

    def close(self):
        if self._own_executor is not None:
            self._own_executor.shutdown(wait=False)
            self._own_executor = None

    def _submit(self, text):
        if self._executor is not None:
            return self._executor.submit(self._heavy, text)
        if self._own_executor is None:
            self._own_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="megacook-fastpath")
        return self._own_executor.submit(self._heavy, text)

    def handle(self, text):
        """Yield events: ack first (<budget, rules only), then chunks,
        a handoff (with a Future), done, or an explicit error."""
        if self._enabled is not None and not self._enabled():
            yield {"type": "error", "route": "disabled",
                   "text": "fast-path disabled"}
            return
        if not isinstance(text, str) or not text.strip() \
                or len(text) > MAX_INPUT_CHARS:
            yield {"type": "error", "route": "invalid",
                   "text": "invalid input"}
            return
        start = self._clock()
        route = classify(text)
        ack_ms = (self._clock() - start) * 1000.0
        yield {"type": "ack", "route": route, "ack_ms": ack_ms,
               "within_budget": ack_ms < self._budget,
               "text": "on it" if route == "heavy" else "yo"}
        if route == "ack":
            yield {"type": "done", "route": route}
            return
        if route == "status":
            if self._status is None:
                yield {"type": "error", "route": route,
                       "text": "no status provider configured"}
                return
            yield {"type": "chunk", "route": route, "text": str(self._status())}
            yield {"type": "done", "route": route}
            return
        if route == "chat" and self._tiny is not None:
            try:
                reply = self._tiny(text)
                chunks = [reply] if isinstance(reply, str) else reply
                for chunk in chunks:
                    if not isinstance(chunk, str):
                        raise TypeError("tiny model yielded a non-string chunk")
                    if chunk:
                        yield {"type": "chunk", "route": route, "text": chunk}
                yield {"type": "done", "route": route}
                return
            except Exception:
                route = "heavy"  # fail closed: escalate, never invent
        if self._heavy is None:
            yield {"type": "error", "route": route,
                   "text": "no heavy handoff configured"}
            return
        yield {"type": "handoff", "route": "heavy",
               "future": self._submit(text)}


def make_tiny_model(endpoint, model, transport=None, timeout=0.25):
    """Tiny-model callable against a literal-loopback endpoint only.

    Endpoint/model are validated by local_models (loopback IP, explicit
    port, no cloud model ids), so this lane is £0 and on-machine. The
    short timeout keeps chat inside the fast path; on timeout the router
    escalates to the heavy handoff.
    """
    base = validate_endpoint(endpoint)
    model_id = validate_model_id(model)
    if not 0 < timeout <= 0.3:
        raise ValueError("tiny model timeout must be in (0, 0.3] seconds")

    def call(text):
        payload = {"model": model_id, "stream": False,
                   "messages": [{"role": "user", "content": text}]}
        if transport is not None:
            data = transport(base + "/chat/completions", payload, timeout)
        else:
            request = urllib.request.Request(
                base + "/chat/completions",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"})
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}),
                _NoRedirect())
            with opener.open(request, timeout=timeout) as response:
                data = json.loads(response.read())
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content:
            raise ValueError("tiny model returned no content")
        return content

    return call


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None
