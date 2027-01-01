"""One-shot `megacook ask "..."` through the loopback router.

The simplest way to ask megacook one question without curling the router or
setting up a batch: the prompt goes to the local router as an ordinary
chat-completions request, so the kill switch, £0/free-model wall, privacy
and approval checks all apply exactly as they do for any other client.
Nothing here talks to a provider directly, sends messages, or spends money;
the router URL must be literal loopback (same rule as `megacook batch`).

Exit codes: 0 answer printed, 1 router refused/unreachable (including the
kill switch), 2 usage error (no prompt, non-loopback router URL).
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
import uuid

from .batch import BatchError, validate_router_url
from .privacy import kill_switch_on

EXIT_OK = 0
EXIT_ROUTER_ERROR = 1
EXIT_USAGE = 2
DEFAULT_TIMEOUT = 120.0


class AskError(RuntimeError):
    """One router call failed. Carries only status/code, never the body
    (an upstream error body may echo the prompt)."""

    def __init__(self, status=None, code=None):
        self.status = status
        self.code = code
        label = f"router HTTP {status}" if status else "router unreachable"
        if code:
            label += f" ({code})"
        super().__init__(label)

    @property
    def is_kill_switch(self):
        return self.code == "kill_switch"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise AskError(status=code, code="redirect_refused")


class RouterAskClient:
    """Callable ``prompt -> {answer, model, ...}`` via the local router."""

    def __init__(self, base_url="http://127.0.0.1:8787", model="auto",
                 timeout=DEFAULT_TIMEOUT):
        self.base_url = validate_router_url(base_url)
        self.model = model or "auto"
        self.timeout = float(timeout)
        # No proxy: loopback must stay loopback even if *_PROXY is set.
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect())

    def __call__(self, prompt):
        payload = {"model": self.model,
                   "messages": [{"role": "user", "content": prompt}]}
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json",
                     "X-Megacook-Task": "ask",
                     "X-Megacook-Task-Id": "ask-" + uuid.uuid4().hex[:10]})
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read()
                header_model = resp.headers.get("X-Megacook-Model")
        except urllib.error.HTTPError as e:
            code = None
            try:
                body = json.loads(e.read().decode("utf-8", "replace") or "{}")
                err = body.get("error") if isinstance(body, dict) else None
                if isinstance(err, dict) and isinstance(err.get("code"), str):
                    code = err["code"][:80]
            except (ValueError, OSError):
                pass  # never surface the upstream body: it may echo the prompt
            raise AskError(status=e.code, code=code) from None
        except AskError:
            raise
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise AskError(code=type(e).__name__) from None
        try:
            data = json.loads(raw)
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise AskError(code="unreadable_reply") from None
        if isinstance(content, list):  # OpenAI content-parts shape
            content = "".join(part.get("text", "") for part in content
                              if isinstance(part, dict)
                              and isinstance(part.get("text"), str))
        if not isinstance(content, str) or not content.strip():
            raise AskError(code="empty_reply")
        model = data.get("model") if isinstance(data, dict) else None
        result = {"answer": content,
                  "model": model if isinstance(model, str) and model
                  else header_model or self.model}
        if isinstance(choice, dict) and choice.get("finish_reason"):
            result["finish_reason"] = choice["finish_reason"]
        if isinstance(data.get("usage"), dict):
            result["usage"] = data["usage"]
        return result


def _resolve_prompt(prompt_parts, stdin):
    """Prompt text from argv words, or stdin for no words / a lone '-'."""
    parts = list(prompt_parts or [])
    if parts and parts != ["-"]:
        return " ".join(parts).strip()
    stream = sys.stdin if stdin is None else stdin
    if stream is None or (hasattr(stream, "isatty") and stream.isatty()):
        return ""
    return stream.read().strip()


def run_ask(prompt_parts, *, model="auto", as_json=False, router_url=None,
            timeout=None, cfg=None, stdin=None, client=None):
    """Run one ask; returns the process exit code (see module docstring)."""
    cfg = cfg or {}
    prompt = _resolve_prompt(prompt_parts, stdin)
    if not prompt:
        print("megacook: give a prompt, e.g. megacook ask \"...\" "
              "(or pipe one on stdin)", file=sys.stderr)
        return EXIT_USAGE
    if kill_switch_on(cfg):
        print("megacook: kill switch is on; ask refused before any call",
              file=sys.stderr)
        return EXIT_ROUTER_ERROR
    if client is None:
        port = ((cfg.get("server") or {}).get("port")) or 8787
        if timeout is None:
            cfg_timeout = (cfg.get("server") or {}).get("timeout_seconds")
            timeout = cfg_timeout if isinstance(cfg_timeout, (int, float)) \
                and not isinstance(cfg_timeout, bool) and cfg_timeout > 0 \
                else DEFAULT_TIMEOUT
        try:
            client = RouterAskClient(router_url or f"http://127.0.0.1:{port}",
                                     model=model, timeout=timeout)
        except BatchError as e:
            print(f"megacook: {e}", file=sys.stderr)
            return EXIT_USAGE
    try:
        result = client(prompt)
    except AskError as e:
        if e.is_kill_switch:
            print("megacook: kill switch is on; the router refused the ask",
                  file=sys.stderr)
        elif e.status:
            print(f"megacook: ask failed: {e}", file=sys.stderr)
        else:
            print(f"megacook: router unreachable ({e.code}); "
                  "is `megacook router` running?", file=sys.stderr)
        return EXIT_ROUTER_ERROR
    if as_json:
        print(json.dumps(result, indent=2))
    else:
        answer = result["answer"]
        sys.stdout.write(answer if answer.endswith("\n") else answer + "\n")
    return EXIT_OK
