"""Model client for the council scoreboard.

One `chat()` surface over the rig's authorised model pools, chosen by the model
id prefix (see council.common.transport):

  go/<id>      OpenCode Go Plus API   (https://opencode.ai/zen/go/v1, key in ~/.hermes/.env)
  local/<id>   local llama-server arbiter 127.0.0.1:8743 (key in ~/.hermes/.env)
  <anything>   local megacook router 127.0.0.1:8787 (free-only gate, rate limits,
               cooldowns; refuses to start unless the router reports free_only)

Stdlib only. API keys are read from the env files at call time and never logged.

Fail-closed network rules (same pattern as megacook.health/batch): every
request goes through a no-redirect, no-proxy opener, so a compromised or
squatting endpoint answering 30x can never bounce a request -- with its
Authorization header -- to another host; response bodies are read with a
hard cap; response shapes and numeric parameters are validated before use,
so malformed data (NaN quota counters, string percents, ...) refuses
instead of failing open.
"""
from __future__ import annotations

import json
import math
import os
import stat
import time
import urllib.error
import urllib.parse
import urllib.request

GO_BASE = "https://opencode.ai/zen/go/v1"
USER_AGENT = "council-scoreboard/1"

# Chat completions can be long but never legitimately multi-megabyte;
# health/quota/usage probes are tiny JSON objects.
MAX_CHAT_BYTES = 4 * 1024 * 1024
MAX_PROBE_BYTES = 64 * 1024
MAX_ENV_BYTES = 64 * 1024
MAX_ERROR_BYTES = 400


class QuotaError(RuntimeError):
    pass


class _BadResponse(Exception):
    """Oversized or malformed response body; retrying cannot fix it."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: returning None makes urllib raise HTTPError for
    the 30x instead of re-sending the request (Authorization included) to
    the redirect target."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(req, timeout):
    # ProxyHandler({}) also stops env proxies from seeing the key headers.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    return opener.open(req, timeout=timeout)


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _valid_timeout(v):
    return _is_number(v) and 0 < v <= 3600


def _read_capped(resp, cap):
    data = resp.read(cap + 1)
    if not isinstance(data, (bytes, bytearray)) or len(data) > cap:
        raise _BadResponse(f"response body exceeds {cap} bytes")
    return bytes(data)


def _parse_json(data):
    try:
        return json.loads(data.decode("utf-8", "replace"))
    except ValueError as e:
        raise _BadResponse(f"invalid JSON response: {e}") from e


def _get_json(url, headers, timeout, cap=MAX_PROBE_BYTES):
    req = urllib.request.Request(url, headers=headers)
    with _open(req, timeout) as r:
        return _parse_json(_read_capped(r, cap))


def _read_env(name, *paths):
    for p in paths or ("~/.hermes/.env", "~/.config/megacook/env"):
        try:
            # O_NOFOLLOW: a symlinked env file is not the operator's file.
            # O_NONBLOCK so a FIFO squatting the path cannot hang the read;
            # the fstat regular-file check then rejects it.
            fd = os.open(os.path.expanduser(p),
                         os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            continue
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_ENV_BYTES:
                continue
            chunks, total = [], 0
            while total <= MAX_ENV_BYTES:
                chunk = os.read(fd, MAX_ENV_BYTES + 1 - total)
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
            if total > MAX_ENV_BYTES:
                continue
            text = b"".join(chunks).decode("utf-8", "replace")
        except OSError:
            continue
        finally:
            os.close(fd)
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            key, sep, value = line.partition("=")
            if sep and key.strip() == name:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                # A key with whitespace/control characters is malformed;
                # treat it as not found rather than sending it as a header.
                if value and not any(c.isspace() or ord(c) < 0x20 for c in value):
                    return value
                return None
    return None


def _post_json(url, body, headers, timeout):
    if not _valid_timeout(timeout):
        raise ValueError("invalid timeout")
    # allow_nan=False: NaN/Infinity must never be serialised into a request.
    data = json.dumps(body, allow_nan=False).encode()
    req = urllib.request.Request(url, data=data, headers=headers)
    with _open(req, timeout) as r:
        return _parse_json(_read_capped(r, MAX_CHAT_BYTES)), r.headers


def _check_chat_params(max_tokens, temperature):
    """Return (max_tokens int, temperature) or raise ValueError."""
    if not _is_number(max_tokens):
        raise ValueError("max_tokens must be a finite number")
    if not _is_number(temperature) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be a finite number in [0, 2]")
    return int(max_tokens), temperature


def _check_client_config(base_url, timeout, retries, min_or_remaining):
    if not isinstance(base_url, str) or not base_url:
        raise ValueError("base_url must be a non-empty string")
    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.netloc \
            or parts.username or parts.password:
        raise ValueError("base_url must be an http(s) URL without credentials")
    if not _valid_timeout(timeout):
        raise ValueError("timeout must be a finite number in (0, 3600]")
    if isinstance(retries, bool) or not isinstance(retries, int) or not 0 <= retries <= 10:
        raise ValueError("retries must be an int in [0, 10]")
    if not _is_number(min_or_remaining) or min_or_remaining < 0:
        raise ValueError("min_or_remaining must be a finite number >= 0")


class RouterClient:
    """Client for the local megacook router (free-only)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8787", timeout: int = 240,
                 retries: int = 2, min_or_remaining: int = 0):
        _check_client_config(base_url, timeout, retries, min_or_remaining)
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.min_or_remaining = min_or_remaining

    def openrouter_remaining(self):
        """Authoritative OpenRouter free-tier remaining counter, or None.

        None means only "probe unavailable" (no key, transport failure, or
        no limit reported).  A response that arrives but is malformed --
        including a redirect trying to bounce the key elsewhere -- raises
        QuotaError: bad data must fail closed, not look like an outage.
        """
        key = _read_env("OPENROUTER_API_KEY", "~/.config/megacook/env")
        if not key:
            return None
        try:
            d = _get_json("https://openrouter.ai/api/v1/key",
                          {"Authorization": "Bearer " + key, "User-Agent": USER_AGENT},
                          timeout=10)
        except urllib.error.HTTPError as e:
            if 300 <= e.code < 400:
                raise QuotaError(
                    "OpenRouter quota probe was redirected; refusing to follow "
                    "with the API key") from e
            return None
        except _BadResponse as e:
            raise QuotaError(f"OpenRouter quota probe returned bad data: {e}") from e
        except Exception:  # noqa: BLE001 - transport failure: probe unavailable
            return None
        if not isinstance(d, dict) or not isinstance(d.get("data"), dict):
            raise QuotaError("OpenRouter quota probe returned a malformed payload")
        remaining = d["data"].get("limit_remaining")
        if remaining is None:
            return None
        if not _is_number(remaining):
            raise QuotaError(
                f"OpenRouter limit_remaining is not a finite number: {remaining!r}")
        return remaining

    def guard_quota(self, models):
        if not _is_number(self.min_or_remaining) or self.min_or_remaining < 0:
            raise QuotaError("min_or_remaining is not a finite number >= 0; refusing")
        if not any(isinstance(m, str) and m.startswith("openrouter/") for m in models) \
                or self.min_or_remaining <= 0:
            return
        remaining = self.openrouter_remaining()
        if remaining is None:
            return  # probe unavailable (transport), as before
        if not _is_number(remaining):
            raise QuotaError(
                f"OpenRouter remaining {remaining!r} is not a finite number; "
                "not starting this run")
        if remaining < self.min_or_remaining:
            raise QuotaError(
                f"OpenRouter free-tier remaining {remaining} < reserve {self.min_or_remaining}; "
                "not starting this run")

    def health(self):
        try:
            d = _get_json(self.base_url + "/health", {}, timeout=5)
        except Exception as e:  # noqa: BLE001
            return {"status": "down", "error": str(e)}
        if not isinstance(d, dict):
            return {"status": "down", "error": "malformed health payload"}
        return d

    def chat(self, model, messages, max_tokens=900, temperature=0, task_id=None):
        try:
            max_tokens, temperature = _check_chat_params(max_tokens, temperature)
        except ValueError as e:
            return _fail(model, str(e), transport=None, drop_transport=True)
        body = {"model": model, "messages": messages, "max_tokens": max(64, min(max_tokens, 900)),
                "temperature": temperature}
        headers = {"Content-Type": "application/json"}
        if task_id:
            headers["X-Megacook-Task-Id"] = task_id
        return self._with_retries(self.base_url + "/v1/chat/completions", body, headers, model)

    def _with_retries(self, url, body, headers, model):
        last_err = None
        attempts = 0
        t0 = time.monotonic()
        for attempt in range(self.retries + 1):
            attempts += 1
            try:
                d, hdrs = _post_json(url, body, headers, self.timeout)
                content, finish, usage = _chat_fields(d)
                return {
                    "ok": True, "model": model, "served_by": hdrs.get("X-Megacook-Model"),
                    "content": content,
                    "finish_reason": finish,
                    "usage": usage,
                    "seconds": round(time.monotonic() - t0, 2), "attempts": attempts, "error": None,
                }
            except urllib.error.HTTPError as e:
                try:
                    detail = e.read(MAX_ERROR_BYTES + 1).decode("utf-8", "replace")[:MAX_ERROR_BYTES]
                except Exception:  # noqa: BLE001 - error detail is best effort
                    detail = ""
                last_err = f"HTTP {e.code}: {detail}"
                retryable = e.code in (429, 500, 502, 503, 504)
            except _BadResponse as e:
                last_err = f"bad response: {e}"
                retryable = False
            except Exception as e:  # noqa: BLE001 - timeout / connection reset
                last_err = f"{type(e).__name__}: {e}"
                retryable = True
            if attempt < self.retries and retryable:
                time.sleep(3 * (attempt + 1))
                continue
            break
        return {"ok": False, "model": model, "served_by": None, "content": "", "finish_reason": None,
                "usage": {}, "seconds": round(time.monotonic() - t0, 2), "attempts": attempts,
                "error": last_err}


def _chat_fields(d):
    """Strictly extract (content, finish_reason, usage) or raise _BadResponse."""
    if not isinstance(d, dict):
        raise _BadResponse("chat response is not a JSON object")
    choices = d.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise _BadResponse("chat response has no choices list")
    choice = choices[0]
    msg = choice.get("message")
    if msg is None:
        msg = {}
    if not isinstance(msg, dict):
        raise _BadResponse("chat choice message is not an object")
    content = msg.get("content")
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise _BadResponse("chat content is not a string")
    finish = choice.get("finish_reason")
    if finish is not None and not isinstance(finish, str):
        raise _BadResponse("chat finish_reason is not a string")
    usage = d.get("usage")
    if usage is None:
        usage = {}
    if not isinstance(usage, dict):
        raise _BadResponse("chat usage is not an object")
    return content, finish, usage


class ModelClient:
    """Dispatches chat() by model id prefix (see council.common.transport)."""

    def __init__(self, router_url: str = "http://127.0.0.1:8787", timeout: int = 300,
                 retries: int = 2, min_or_remaining: int = 0):
        self.router = RouterClient(router_url, timeout=timeout, retries=retries,
                                   min_or_remaining=min_or_remaining)
        self.timeout = timeout
        self.retries = retries
        self.go_key = _read_env("OPENCODE_GO_API_KEY", "~/.hermes/.env")
        self.local_key = _read_env("BIGZ_LOCAL_LLM_KEY", "~/.hermes/.env")

    def opencode_go_usage(self):
        """Rolling/weekly/monthly percent used on the Go Plus plan, or None.

        None on any failure or malformed payload -- never a partial dict,
        so callers' spend guard cannot read a missing/NaN window as 0%.
        """
        if not self.go_key:
            return None
        try:
            d = _get_json(GO_BASE + "/usage", {
                "Authorization": "Bearer " + self.go_key, "User-Agent": USER_AGENT,
                "Accept": "application/json"}, timeout=15)
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(d, dict) or not isinstance(d.get("usage"), dict):
            return None
        u = d["usage"]
        out = {}
        for w in ("rolling", "weekly", "monthly"):
            window = u.get(w)
            if not isinstance(window, dict) or not _is_number(window.get("percent")):
                return None
            out[w] = window["percent"]
        return out

    def chat(self, model, messages, max_tokens=1200, temperature=0, task_id=None):
        try:
            max_tokens, temperature = _check_chat_params(max_tokens, temperature)
        except ValueError as e:
            return _fail(model, str(e))
        if model.startswith("go/"):
            if not self.go_key:
                return _fail(model, "OPENCODE_GO_API_KEY not found in ~/.hermes/.env")
            body = {"model": model[3:], "messages": messages,
                    "max_tokens": max(64, min(max_tokens, 4000)), "temperature": temperature}
            headers = {"Content-Type": "application/json",
                       "Authorization": "Bearer " + self.go_key,
                       "Accept": "application/json", "User-Agent": USER_AGENT,
                       "x-opencode-session": (task_id or "council-scoreboard")[:64]}
            res = self.router._with_retries(GO_BASE + "/chat/completions", body, headers, model)
            res["transport"] = "opencode-go"
            return res
        if model.startswith("local/"):
            if not self.local_key:
                return _fail(model, "BIGZ_LOCAL_LLM_KEY not found in ~/.hermes/.env")
            body = {"model": model[6:], "messages": messages,
                    "max_tokens": max(64, min(max_tokens, 1200)),
                    "temperature": temperature}
            headers = {"Content-Type": "application/json",
                       "Authorization": "Bearer " + self.local_key}
            res = self.router._with_retries("http://127.0.0.1:8743/v1/chat/completions",
                                            body, headers, model)
            res["transport"] = "local-arbiter"
            return res
        res = self.router.chat(model, messages, max_tokens=max_tokens,
                               temperature=temperature, task_id=task_id)
        res["transport"] = "megacook-router"
        return res


def _fail(model, err, transport=None, drop_transport=False):
    res = {"ok": False, "model": model, "served_by": None, "content": "", "finish_reason": None,
           "usage": {}, "seconds": 0.0, "attempts": 1, "error": err, "transport": transport}
    if drop_transport:
        # RouterClient results historically carry no transport key;
        # ModelClient adds it when dispatching through the router.
        del res["transport"]
    return res
