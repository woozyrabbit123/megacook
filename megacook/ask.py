"""One-shot `megacook ask "..."` (or `python -m megacook.ask`) via the router.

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

import argparse
import json
import math
import re
import sys
import urllib.error
import urllib.request
import uuid

from .batch import (MAX_ERROR_BODY_BYTES, MAX_PROMPT_CHARS, MAX_REPLY_BYTES,
                    BatchError, validate_router_url)
from .privacy import kill_switch_on

EXIT_OK = 0
EXIT_ROUTER_ERROR = 1
EXIT_USAGE = 2
DEFAULT_TIMEOUT = 120.0
# Same ceiling as the CLI duration flags (cli._seconds): a week.
MAX_TIMEOUT = 7 * 24 * 3600.0
# An error code is the one fragment of an upstream error body ever shown;
# only a plain identifier-shaped token may pass, never free text that could
# echo the prompt or inject terminal escapes.
_CODE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")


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
        if isinstance(timeout, bool) \
                or not isinstance(timeout, (int, float)) \
                or not math.isfinite(timeout) \
                or not 0 < timeout <= MAX_TIMEOUT:
            raise BatchError(
                f"timeout must be a finite number of seconds between 0 "
                f"and {MAX_TIMEOUT:g}")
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
                raw = resp.read(MAX_REPLY_BYTES + 1)
                header_model = resp.headers.get("X-Megacook-Model")
            if len(raw) > MAX_REPLY_BYTES:
                raise AskError(code="reply_too_large")
        except urllib.error.HTTPError as e:
            code = None
            try:
                body = json.loads(
                    e.read(MAX_ERROR_BODY_BYTES).decode("utf-8", "replace")
                    or "{}")
                err = body.get("error") if isinstance(body, dict) else None
                if isinstance(err, dict) and isinstance(err.get("code"), str) \
                        and _CODE_RE.fullmatch(err["code"]):
                    code = err["code"]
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
        if len(content) > MAX_PROMPT_CHARS:
            raise AskError(code="reply_too_large")
        model = data.get("model") if isinstance(data, dict) else None
        result = {"answer": content,
                  "model": model if isinstance(model, str) and model
                  else header_model or self.model}
        if isinstance(choice, dict) \
                and isinstance(choice.get("finish_reason"), str) \
                and choice["finish_reason"]:
            result["finish_reason"] = choice["finish_reason"]
        if isinstance(data.get("usage"), dict):
            result["usage"] = data["usage"]
        return result


def _resolve_prompt(prompt_parts, stdin):
    """Prompt text from argv words, or stdin for no words / a lone '-'.

    Returns None when the prompt exceeds MAX_PROMPT_CHARS (the same cap
    batch applies), so an unbounded stdin pipe cannot exhaust memory.
    """
    parts = list(prompt_parts or [])
    if parts and parts != ["-"]:
        prompt = " ".join(parts).strip()
        return prompt if len(prompt) <= MAX_PROMPT_CHARS else None
    stream = sys.stdin if stdin is None else stdin
    if stream is None or (hasattr(stream, "isatty") and stream.isatty()):
        return ""
    text = stream.read(MAX_PROMPT_CHARS + 1)
    if len(text) > MAX_PROMPT_CHARS:
        return None
    return text.strip()


def run_ask(prompt_parts, *, model="auto", as_json=False, router_url=None,
            timeout=None, cfg=None, stdin=None, client=None):
    """Run one ask; returns the process exit code (see module docstring)."""
    cfg = cfg or {}
    prompt = _resolve_prompt(prompt_parts, stdin)
    if prompt is None:
        print(f"megacook: prompt is too large (over {MAX_PROMPT_CHARS} "
              "characters); refusing", file=sys.stderr)
        return EXIT_USAGE
    if not prompt:
        print("megacook: give a prompt, e.g. megacook ask \"...\" "
              "(or pipe one on stdin)", file=sys.stderr)
        return EXIT_USAGE
    if kill_switch_on(cfg):
        print("megacook: kill switch is on; ask refused before any call",
              file=sys.stderr)
        return EXIT_ROUTER_ERROR
    if client is None:
        server = cfg.get("server")
        server = server if isinstance(server, dict) else {}
        port = server.get("port", 8787)
        if port is None:
            port = 8787
        if isinstance(port, bool) or not isinstance(port, int) \
                or not 1 <= port <= 65535:
            print("megacook: config server.port must be an integer "
                  "between 1 and 65535", file=sys.stderr)
            return EXIT_USAGE
        if timeout is None:
            cfg_timeout = server.get("timeout_seconds")
            timeout = cfg_timeout if isinstance(cfg_timeout, (int, float)) \
                and not isinstance(cfg_timeout, bool) \
                and math.isfinite(cfg_timeout) \
                and 0 < cfg_timeout <= MAX_TIMEOUT \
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


def _timeout_arg(value):
    """argparse type: finite seconds in (0, MAX_TIMEOUT], like cli._seconds.

    Plain ``type=float`` would accept nan/inf, which never fires as a
    socket timeout and would silently defeat the bound.
    """
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid seconds value: {value!r}") from None
    if not math.isfinite(seconds) or not 0 < seconds <= MAX_TIMEOUT:
        raise argparse.ArgumentTypeError(
            f"must be greater than 0 and at most {MAX_TIMEOUT:g} seconds, "
            f"got {value!r}")
    return seconds


def main(argv=None, *, stdin=None, cfg=None):
    """Module entry: ``python -m megacook.ask "..."``.

    Same flags and exit codes as the ``megacook ask`` subcommand in
    cli.py (which stays the primary entry point); this exists so the
    one-shot ask also works where only the module is invoked. Returns
    the exit code instead of raising SystemExit, except for ``--help``.
    Config is best-effort for router port / kill-switch path / timeout,
    except an explicitly named ``--config`` that cannot be read fails
    closed (exit 2, no call) rather than silently dropping the
    kill-switch path it may have carried.
    """
    class _Parser(argparse.ArgumentParser):
        # main() returns an exit code; usage errors must not SystemExit
        # out from under a caller (same pattern as batch.main).
        def error(self, message):
            raise argparse.ArgumentError(None, message)

    parser = _Parser(
        prog="python -m megacook.ask", allow_abbrev=False,
        exit_on_error=False,
        description="Ask one question through the loopback router (kill "
                    "switch, £0/free-model wall, privacy and approval "
                    "checks apply) and print the answer. With no prompt "
                    "words, or a lone '-', the prompt is read from stdin. "
                    "Exit codes: 0 answer printed, 1 router "
                    "refused/unreachable (including the kill switch), "
                    "2 usage error.")
    parser.add_argument("prompt", nargs="*",
                        help="the question (words are joined); omit or use "
                             "'-' to read stdin")
    parser.add_argument("--model", default="auto",
                        help="model to request (default: auto, free "
                             "models only)")
    parser.add_argument("--json", action="store_true",
                        help="print {answer, model, finish_reason, usage} "
                             "as JSON")
    parser.add_argument("--router-url",
                        help="loopback router URL (default: config port "
                             "on 127.0.0.1)")
    parser.add_argument("--timeout", type=_timeout_arg,
                        help="seconds to wait for the router (default: "
                             "config timeout)")
    parser.add_argument("--config",
                        help="configuration file (default: XDG discovery, "
                             "then packaged config)")
    try:
        args = parser.parse_args(argv)
    except argparse.ArgumentError as e:
        print(f"megacook: {e}", file=sys.stderr)
        parser.print_usage(sys.stderr)
        return EXIT_USAGE
    if cfg is None:
        from .config import ConfigError, load
        try:
            cfg = load(args.config)
        except (ConfigError, OSError, ValueError):
            if args.config:
                # Never echo the config error: it may quote file content.
                print(f"megacook: cannot read config {args.config}; "
                      "refusing", file=sys.stderr)
                return EXIT_USAGE
            cfg = {}
    return run_ask(args.prompt, model=args.model, as_json=args.json,
                   router_url=args.router_url, timeout=args.timeout,
                   cfg=cfg, stdin=stdin)


if __name__ == "__main__":
    raise SystemExit(main())
