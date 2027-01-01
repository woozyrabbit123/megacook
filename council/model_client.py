"""Model client for the council scoreboard.

One `chat()` surface over the rig's authorised model pools, chosen by the model
id prefix (see council.common.transport):

  go/<id>      OpenCode Go Plus API   (https://opencode.ai/zen/go/v1, key in ~/.hermes/.env)
  local/<id>   local llama-server arbiter 127.0.0.1:8743 (key in ~/.hermes/.env)
  <anything>   local megacook router 127.0.0.1:8787 (free-only gate, rate limits,
               cooldowns; refuses to start unless the router reports free_only)

Stdlib only. API keys are read from the env files at call time and never logged.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

GO_BASE = "https://opencode.ai/zen/go/v1"
USER_AGENT = "council-scoreboard/1"


class QuotaError(RuntimeError):
    pass


def _read_env(name, *paths):
    for p in paths or ("~/.hermes/.env", "~/.config/megacook/env"):
        try:
            with open(os.path.expanduser(p), encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith(name + "="):
                        return line.split("=", 1)[1].strip().strip('"').strip("'")
        except OSError:
            continue
    return None


def _post_json(url, body, headers, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace")), r.headers


class RouterClient:
    """Client for the local megacook router (free-only)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8787", timeout: int = 240,
                 retries: int = 2, min_or_remaining: int = 0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.min_or_remaining = min_or_remaining

    def openrouter_remaining(self):
        """Authoritative OpenRouter free-tier remaining counter, or None."""
        key = _read_env("OPENROUTER_API_KEY", "~/.config/megacook/env")
        if not key:
            return None
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/key",
                                         headers={"Authorization": "Bearer " + key,
                                                  "User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=10) as r:
                return json.loads(r.read().decode("utf-8", "replace")).get("data", {}).get(
                    "limit_remaining")
        except Exception:  # noqa: BLE001 - quota probe is best effort
            return None

    def guard_quota(self, models):
        if not any(m.startswith("openrouter/") for m in models) or self.min_or_remaining <= 0:
            return
        remaining = self.openrouter_remaining()
        if remaining is not None and remaining < self.min_or_remaining:
            raise QuotaError(
                f"OpenRouter free-tier remaining {remaining} < reserve {self.min_or_remaining}; "
                "not starting this run")

    def health(self):
        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=5) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except Exception as e:  # noqa: BLE001
            return {"status": "down", "error": str(e)}

    def chat(self, model, messages, max_tokens=900, temperature=0, task_id=None):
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
                choice = (d.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                return {
                    "ok": True, "model": model, "served_by": hdrs.get("X-Megacook-Model"),
                    "content": msg.get("content") or "",
                    "finish_reason": choice.get("finish_reason"),
                    "usage": d.get("usage") or {},
                    "seconds": round(time.monotonic() - t0, 2), "attempts": attempts, "error": None,
                }
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:400]
                last_err = f"HTTP {e.code}: {detail}"
                retryable = e.code in (429, 500, 502, 503, 504)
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
        """Rolling/weekly/monthly percent used on the Go Plus plan, or None."""
        if not self.go_key:
            return None
        try:
            req = urllib.request.Request(GO_BASE + "/usage", headers={
                "Authorization": "Bearer " + self.go_key, "User-Agent": USER_AGENT,
                "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as r:
                u = json.loads(r.read().decode("utf-8", "replace")).get("usage", {})
            return {w: (u.get(w) or {}).get("percent") for w in ("rolling", "weekly", "monthly")}
        except Exception:  # noqa: BLE001
            return None

    def chat(self, model, messages, max_tokens=1200, temperature=0, task_id=None):
        if model.startswith("go/"):
            if not self.go_key:
                return _fail(model, "OPENCODE_GO_API_KEY not found in ~/.hermes/.env")
            body = {"model": model[3:], "messages": messages,
                    "max_tokens": max(64, min(int(max_tokens), 4000)), "temperature": temperature}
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
                    "max_tokens": max(64, min(int(max_tokens), 1200)),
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


def _fail(model, err):
    return {"ok": False, "model": model, "served_by": None, "content": "", "finish_reason": None,
            "usage": {}, "seconds": 0.0, "attempts": 1, "error": err, "transport": None}
