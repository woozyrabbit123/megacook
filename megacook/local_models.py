"""Built-in local model lane: literal-loopback OpenAI-compatible servers.

A keyless machine running llama.cpp or Ollama should be able to answer
requests without any cloud provider. This module owns the safety rules for
that lane; ``megacook.config`` validates the ``[local_models]`` section with
them and synthesises one anonymous provider (``local``, ``local-2``, ...)
per endpoint, so the router's existing free-only, privacy, kill-switch,
sendguard and streaming machinery applies unchanged.

Safety rules (fail closed):

- Endpoints are literal loopback IPs only (127.0.0.0/8 or ::1) over plain
  HTTP with an explicit port. Hostnames -- even ``localhost`` -- are refused:
  a name is not proof the next connection lands on loopback (DNS rebinding),
  and this lane never needs TLS because it never leaves the machine.
- Only model ids the operator explicitly listed are routed. Ids that
  indicate a cloud-backed model (Ollama's ``-cloud`` / ``:cloud`` models,
  which are served remotely) are refused outright: listing one here would
  silently send requests off the machine.
- Discovery probes only configured endpoints plus the standard llama.cpp /
  Ollama loopback ports, with short timeouts, no redirects and no proxy.
  It prints a proposed config snippet and never rewrites the config or
  downloads a model.
"""
from __future__ import annotations

import ipaddress
import json
import re
import urllib.error
import urllib.parse
import urllib.request

# Standard loopback OpenAI-compatible bases: Ollama, then llama.cpp.
STANDARD_ENDPOINTS = (
    "http://127.0.0.1:11434/v1",
    "http://127.0.0.1:8080/v1",
)

POLICIES = ("fallback", "prefer")

_CLOUD = re.compile(r"(?i)(?:^|[:/_-])cloud(?:$|[:/_-])")
_PATH = re.compile(r"(?:/[A-Za-z0-9._~-]+)*")


def is_cloud_model_id(mid) -> bool:
    """True when a model id indicates a remotely served (cloud) model."""
    return isinstance(mid, str) and bool(_CLOUD.search(mid))


def validate_endpoint(url) -> str:
    """Return the normalised endpoint, or raise ValueError.

    Literal loopback IP, plain HTTP, explicit port, no credentials, query,
    fragment or dot segments.
    """
    if not isinstance(url, str) or not url or url != url.strip():
        raise ValueError("local_models endpoint must be a URL string")
    if any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in url) or "\\" in url:
        raise ValueError(f"local_models endpoint {url!r} contains illegal characters")
    parts = urllib.parse.urlsplit(url.rstrip("/"))
    if parts.scheme != "http":
        raise ValueError(
            f"local_models endpoint {url!r} must be plain http to a literal "
            "loopback address (https/hostnames are refused for this lane)")
    if parts.username or parts.password or "@" in parts.netloc:
        raise ValueError(f"local_models endpoint {url!r} must not carry credentials")
    if parts.query or parts.fragment:
        raise ValueError(f"local_models endpoint {url!r} must not carry a query or fragment")
    host = parts.hostname or ""
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        raise ValueError(
            f"local_models endpoint {url!r}: hostnames are refused; use a "
            "literal loopback IP (127.0.0.1 or ::1)") from None
    # IPv4-mapped/6to4 forms can smuggle a non-loopback v4 address past a
    # naive is_loopback check on some stacks; only plain loopback is allowed.
    if not addr.is_loopback or getattr(addr, "ipv4_mapped", None) is not None \
            or getattr(addr, "sixtofour", None) is not None:
        raise ValueError(f"local_models endpoint {url!r} is not a loopback address")
    try:
        port = parts.port
    except ValueError:
        raise ValueError(f"local_models endpoint {url!r} has an invalid port") from None
    if port is None or not 1 <= port <= 65535:
        raise ValueError(f"local_models endpoint {url!r} must carry an explicit port")
    if not _PATH.fullmatch(parts.path) or ".." in parts.path:
        raise ValueError(f"local_models endpoint {url!r} has an invalid path")
    return url.rstrip("/")


def validate_model_id(mid) -> str:
    if not isinstance(mid, str) or not mid or mid != mid.strip() \
            or any(c.isspace() for c in mid) or "://" in mid:
        raise ValueError(f"local_models model id {mid!r} is invalid")
    if is_cloud_model_id(mid):
        raise ValueError(
            f"local_models model {mid!r} indicates a cloud-backed model and "
            "is refused: it would be served off this machine")
    return mid


def provider_name(index: int) -> str:
    return "local" if index == 0 else f"local-{index + 1}"


def normalise_section(section) -> dict:
    """Validate a raw ``[local_models]`` table; return the normalised form.

    Raises ValueError with an operator-facing message. ``config.validate``
    wraps these as ConfigError. Endpoints may be plain URL strings (using
    the section-level ``models`` allowlist) or tables with their own
    ``url``/``models``.
    """
    if section is None:
        section = {}
    if not isinstance(section, dict):
        raise ValueError("local_models must be a table")
    known = {"enabled", "policy", "endpoints", "models", "max_concurrency",
             "queue_timeout_seconds", "recheck_seconds", "timeout_seconds",
             "probe_timeout_seconds"}
    unknown = set(section) - known
    if unknown:
        raise ValueError("local_models: unknown keys: " + ", ".join(sorted(unknown)))
    out = {
        "enabled": section.get("enabled", False),
        "policy": section.get("policy", "fallback"),
        "max_concurrency": section.get("max_concurrency", 1),
        "queue_timeout_seconds": section.get("queue_timeout_seconds", 5),
        "recheck_seconds": section.get("recheck_seconds", 30),
        "timeout_seconds": section.get("timeout_seconds", 120),
        "probe_timeout_seconds": section.get("probe_timeout_seconds", 1),
    }
    if not isinstance(out["enabled"], bool):
        raise ValueError("local_models.enabled must be true or false")
    if out["policy"] not in POLICIES:
        raise ValueError("local_models.policy must be 'fallback' or 'prefer'")
    for key, lo, hi in (("max_concurrency", 1, 8),
                        ("queue_timeout_seconds", 0, 60),
                        ("recheck_seconds", 1, 3600),
                        ("timeout_seconds", 1, 600),
                        ("probe_timeout_seconds", 0.1, 10)):
        v = out[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise ValueError(f"local_models.{key} must be a number between {lo} and {hi}")
    if isinstance(out["max_concurrency"], float):
        if not out["max_concurrency"].is_integer():
            raise ValueError("local_models.max_concurrency must be an integer")
        out["max_concurrency"] = int(out["max_concurrency"])

    models = section.get("models", [])
    if not isinstance(models, list):
        raise ValueError("local_models.models must be an array of model ids")
    models = [validate_model_id(m) for m in models]
    if len(set(models)) != len(models):
        raise ValueError("local_models.models contains duplicates")

    raw_endpoints = section.get("endpoints", [])
    if not isinstance(raw_endpoints, list):
        raise ValueError("local_models.endpoints must be an array")
    endpoints = []
    seen_urls = set()
    for i, entry in enumerate(raw_endpoints):
        if isinstance(entry, str):
            url, entry_models = entry, list(models)
        elif isinstance(entry, dict):
            if set(entry) - {"url", "models", "provider"}:
                raise ValueError("local_models endpoint tables may only set url and models")
            if "provider" in entry and entry["provider"] != provider_name(i):
                # Only the normalised form from a previous validate() may
                # carry the synthesised provider name, and only in place.
                raise ValueError("local_models endpoint provider name is assigned, not configured")
            url = entry.get("url")
            entry_models = entry.get("models", list(models))
            if not isinstance(entry_models, list):
                raise ValueError("local_models endpoint models must be an array of model ids")
            entry_models = [validate_model_id(m) for m in entry_models]
            if len(set(entry_models)) != len(entry_models):
                raise ValueError("local_models endpoint models contains duplicates")
        else:
            raise ValueError("local_models.endpoints entries must be URLs or {url, models} tables")
        url = validate_endpoint(url)
        if url in seen_urls:
            raise ValueError(f"local_models endpoint {url} is listed twice")
        seen_urls.add(url)
        endpoints.append({"url": url, "models": entry_models,
                          "provider": provider_name(i)})
    if out["enabled"]:
        if not endpoints:
            raise ValueError("local_models.enabled needs at least one endpoint")
        for ep in endpoints:
            if not ep["models"]:
                raise ValueError(
                    f"local_models endpoint {ep['url']} has no allowed models; "
                    "list them in local_models.models or the endpoint table")
    out["models"] = models
    out["endpoints"] = endpoints
    return out


def local_providers(cfg) -> set:
    """Provider names synthesised from the local lane in a validated config."""
    section = (cfg or {}).get("local_models") or {}
    if not section.get("enabled"):
        return set()
    return {ep["provider"] for ep in section.get("endpoints") or []
            if isinstance(ep, dict) and ep.get("provider")}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def discover(endpoints, timeout=1.0) -> list:
    """Probe loopback endpoints' ``/models``; return what answered.

    Each result is ``{url, models, rejected_cloud_models}``. Unreachable,
    redirecting or malformed endpoints are simply absent. Non-loopback or
    hostname endpoints raise ValueError before any connection is made.
    No proxy is used and redirects are never followed.
    """
    urls = [validate_endpoint(u) for u in endpoints]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    results = []
    for url in urls:
        req = urllib.request.Request(url + "/models",
                                     headers={"Accept": "application/json"})
        try:
            with opener.open(req, timeout=timeout) as resp:
                if getattr(resp, "status", 200) != 200:
                    continue
                raw = resp.read(1024 * 1024 + 1)
        except (OSError, urllib.error.URLError):
            continue
        if len(raw) > 1024 * 1024:
            continue
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        data = obj.get("data") if isinstance(obj, dict) else None
        if not isinstance(data, list):
            continue
        models, rejected = [], []
        for row in data:
            mid = row.get("id") if isinstance(row, dict) else None
            if not isinstance(mid, str) or not mid or any(c.isspace() for c in mid):
                continue
            (rejected if is_cloud_model_id(mid) else models).append(mid)
        results.append({"url": url, "models": models,
                        "rejected_cloud_models": rejected})
    return results


def proposed_snippet(results) -> str:
    """A ``[local_models]`` snippet for the operator to paste, never applied.

    With no usable models (nothing answered, or only cloud-backed models
    did) the snippet stays disabled: proposing ``enabled = true`` with
    no endpoints/models would be a config ``normalise_section`` rejects.
    """
    usable = [r for r in results if r.get("models")]
    if not usable:
        return ("[local_models]\n"
                "# No usable local models were discovered, so the lane "
                "stays off.\n"
                "# Start llama.cpp/Ollama on loopback, then re-run "
                "`megacook local discover`.\n"
                "enabled = false\n"
                'policy = "fallback"\n'
                "endpoints = []\n"
                "models = []\n")
    lines = ["[local_models]", "enabled = true", 'policy = "fallback"']
    if len(usable) == 1:
        r = usable[0]
        lines.append(f"endpoints = [{json.dumps(r['url'])}]")
        lines.append("models = [" + ", ".join(json.dumps(m) for m in r["models"]) + "]")
    else:
        lines.append("endpoints = [")
        for r in usable:
            models = ", ".join(json.dumps(m) for m in r["models"])
            lines.append(f"  {{ url = {json.dumps(r['url'])}, models = [{models}] }},")
        lines.append("]")
        lines.append("models = []")
    lines.append("# Add \"local\" to security.private_providers only if this lane")
    lines.append("# may receive private requests.")
    return "\n".join(lines) + "\n"
