from __future__ import annotations

import copy
import difflib
import ipaddress
import math
import os
import re
import socket
import stat
import tomllib
import urllib.parse
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from .hooks import MAX_HOOK_TIMEOUT_SECONDS
from .local_models import normalise_section as _normalise_local_models
from .privacy import DEFAULT_PRIVATE_PATTERNS

DEFAULT_TEMPLATE = Path(__file__).with_name("config.toml")

# System layout (--system): root-owned config probed first in discovery,
# before any user/XDG config, so it can never be silently shadowed (and a
# custom kill_switch_path in it never silently dropped).
SYSTEM_CONFIG_PATH = Path("/etc/megacook/config.toml")

# Built-in providers: only these documented official endpoints may receive provider credentials.
OFFICIAL = {
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "cloudflare": "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "cohere": "https://api.cohere.ai/compatibility/v1",
    "zai": "https://api.z.ai/api/paas/v4",
    "opencode-go": "https://opencode.ai/zen/go/v1",
}

# Exact free model ids. A paid or unlisted id is refused even if marked free = true.
FREE_IDS = {
    # NVIDIA build.nvidia.com free tier (rate-limited, no per-token billing).
    # Only ids probed live 2026-12-30 are allowlisted: the earlier
    # openai/gpt-oss-120b / -20b ids are end-of-life there (HTTP 410).
    "nvidia": frozenset({
        "nvidia/nemotron-3-ultra-550b-a55b",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        "qwen/qwen4-35b-a3b",
    }),
    "cohere": frozenset({"command-a-03-2025", "command-r7b-12-2024", "north-mini-code-1.0"}),
    "zai": frozenset({"glm-4.7-flash", "glm-4.6v-flash"}),
    # Anonymous extra lanes verified live 2026-12-31 (no credential). They are
    # configured through [extra_providers] + [providers.<name>] and pinned here
    # so a typo or a paid-looking id cannot slip into one of these lanes.
    "ovh": frozenset({"Mistral-Small-3.2-24B-Instruct-2506"}),
    "pollinations": frozenset({"openai", "openai-fast"}),
    "kilo": frozenset({"kilo-auto/free"}),
    # OpenCode Go Plus is a flat subscription (no per-token billing on this endpoint).
    # Only ids verified against the Go catalogue are allowed; a paid Zen-only id is refused.
    "opencode-go": frozenset({"hy4-flash", "deepseek-v4.1-flash"}),
}

# Models verified to train on request data (OpenCode Go "contributor" models,
# Kilo's kilo-auto/free, which advertises mayTrainOnYourPrompts = true, and
# OpenRouter's auto free router "openrouter/free", which picks any free model
# on the fly and some of those train on prompts).
# A model in this set MUST be declared training = true; no other model may claim it.
# The router refuses any request to a training = true model unless it passes the
# public, credential-free hard filter in privacy.training_data_ok.
TRAINING_MODELS = {
    "opencode-go": frozenset(),
    "kilo": frozenset({"kilo-auto/free"}),
    "openrouter": frozenset({"openrouter/free"}),
}

EXTRA_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*")

# Hard paid deny: a provider refused even when a ":free"-named model is declared.
# "upstage/solar-mini-4-5:free" billed Nous's paid balance on 29 Dec, so a
# ":free" name is not proof. [extra_providers] cannot declare these either.
PAID_PROVIDERS = frozenset({"nous"})


def provider_allowed(name: str, extra=()) -> bool:
    """The hard free allowlist: a built-in or configured extra endpoint that is not paid."""
    return name not in PAID_PROVIDERS and (name in OFFICIAL or name in extra)


class ConfigError(ValueError):
    pass


NODE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]*")

OPTIONAL_DEFAULTS = {
    "heartbeat": {
        "enabled": False,
        "node_id": "sentinel",
        "peer_id": "bigz",
        "transport": "file",
        "shared_dir": "~/.local/state/megacook/heartbeat",
        "bind": "127.0.0.1",
        "port": 8788,
        "peer_url": "http://bigz.local:8788",
        "interval_seconds": 15,
        "miss_threshold": 3,
        "down_threshold": 6,
        "max_skew_seconds": 60,
        "secret_env": "MEGACOOK_HEARTBEAT_SECRET",
        "on_peer_down": "",
        "takeover_command": "",
        "takeover_priority": "secondary",
        "hook_timeout_seconds": 15,
    },
    "backup": {
        "dir": "~/.local/state/megacook/backups",
        "keep": 14,
    },
    "health": {
        "router_timeout_seconds": 2,
        "autoscaler_stale_seconds": 180,
        "watchdog_interval_seconds": 10,
    },
    "alert": {
        "hook": "",
        "timeout_seconds": 15,
    },
    "opencode_workers": {
        "bin": "opencode",
        "models": [],
        "queue_file": "",
        "checkpoint_dir": "",
        "events_max_bytes": 8 * 1024 * 1024,
        "max_concurrency": 8,
        "job_timeout_seconds": 900,
        "max_attempts": 2,
        "backoff_base_seconds": 30,
        "backoff_max_seconds": 600,
        "poll_seconds": 2,
        "state_refresh_seconds": 5,
        "retry_delay_seconds": 1,
        "max_retries": 3,
        "retry_backoff_seconds": 30,
        "dead_letter_file": "",
    },
    "nodes": {
        "join_token": "",
        "stale_after_seconds": 90,
    },
}


def apply_defaults(cfg: dict) -> dict:
    for section, defaults in OPTIONAL_DEFAULTS.items():
        current = cfg.get(section)
        if current is None:
            cfg[section] = copy.deepcopy(defaults)
        elif isinstance(current, dict):
            for key, value in defaults.items():
                current.setdefault(key, copy.deepcopy(value))
        else:
            raise ConfigError(f"{section} must be a table")
    return cfg


def _command(value, key):
    if value in ("", None):
        return
    if isinstance(value, str):
        return
    if isinstance(value, list) and value and all(isinstance(x, str) and x for x in value):
        return
    raise ConfigError(f"{key} must be empty, a shell string, or an argument array")


def _peer_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.username or parsed.password or parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ConfigError("heartbeat.peer_url must be an http(s) URL without credentials")


def check_free(provider: str, model: dict, extra=()) -> None:
    if not provider_allowed(provider, extra):
        raise ConfigError(f"{provider}: provider is not on the free allowlist")
    mid = model.get("id")
    if not isinstance(mid, str) or not mid or mid != mid.strip() or any(c.isspace() for c in mid):
        raise ConfigError(f"{provider}: invalid model id")
    if model.get("free") is not True:
        raise ConfigError(f"{provider}/{mid}: model must be explicitly marked free = true")
    if provider == "openrouter":
        # OpenRouter's own auto free router ("Free Models Router", 0/0 pricing,
        # 200k context) has no ":free" suffix. Exact match only - every other
        # openrouter id still has to end in ":free".
        if mid != "openrouter/free" and not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+:free", mid):
            raise ConfigError(f"{provider}/{mid}: refused; only model ids ending in :free are allowed")
    allowed = FREE_IDS.get(provider)
    if allowed is not None and mid not in allowed:
        raise ConfigError(f"{provider}/{mid}: refused; not an allowlisted free model id")


def _int(d, key, minimum=0, maximum=None):
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum or (maximum is not None and v > maximum):
        raise ConfigError(f"{key} must be an integer >= {minimum}" + (f" and <= {maximum}" if maximum is not None else ""))


def _num(d, key, minimum=0, strict=False):
    v = d.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ConfigError(f"{key} must be a finite number")
    try:
        f = float(v)
    except (OverflowError, ValueError):
        # Huge ints pass the type check but overflow every later float() use
        # (int*float in Store.cool, float division in Store.ranking).
        raise ConfigError(f"{key} must be a finite number")
    if not math.isfinite(f):
        raise ConfigError(f"{key} must be a finite number")
    if v < minimum or (strict and v == minimum):
        raise ConfigError(f"invalid value for {key}")


def dev_config_override() -> bool:
    return os.environ.get("MEGACOOK_DEV_CONFIG", "").strip().lower() in {"1", "true", "yes"}


def check_not_writable(path: Path, what: str) -> None:
    if not path.exists():
        raise ConfigError(f"{what} is missing")
    st = path.stat()
    if st.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
        raise ConfigError(f"{what} must not be writable")


def check_config_permissions(path, kill_switch_path=None) -> Path:
    p = Path(path).expanduser()
    check_not_writable(p, f"config file {p}")
    check_not_writable(p.parent, f"config directory {p.parent}")
    if kill_switch_path:
        switch_dir = Path(kill_switch_path).expanduser().parent
        if not switch_dir.exists():
            if not dev_config_override():
                raise ConfigError(f"kill-switch directory {switch_dir} is missing")
        else:
            check_not_writable(switch_dir, f"kill-switch directory {switch_dir}")
    if not dev_config_override():
        for item, what in ((p, f"config file {p}"), (p.parent, f"config directory {p.parent}")):
            if item.stat().st_uid != 0:
                raise ConfigError(f"{what} must be owned by root")
        if kill_switch_path:
            switch_dir = Path(kill_switch_path).expanduser().parent
            if switch_dir.exists() and switch_dir.stat().st_uid != 0:
                raise ConfigError(f"kill-switch directory {switch_dir} must be owned by root")
    return p


def _string_list(value, key):
    if not isinstance(value, list) or any(not isinstance(x, str) or not x.strip() or x != x.strip() for x in value):
        raise ConfigError(f"{key} must be an array of non-empty strings")


def _loopback_http_host(host: str) -> bool:
    """Allow plain HTTP only to the local machine.

    Accepted: a literal loopback IP (127.0.0.0/8 or ::1), or the literal name "localhost"
    when every address it resolves to is loopback. Every other hostname is refused, because
    DNS can be re-pointed after the check (rebinding) — a name is not proof that the next
    connection still lands on the loopback interface.
    """
    h = host.strip("[]").lower()
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        pass
    if h != "localhost":
        return False
    try:
        infos = socket.getaddrinfo(h, None, proto=socket.IPPROTO_TCP)
    except (OSError, UnicodeError):
        return False
    addrs = [str(i[4][0]) for i in infos]
    if not addrs:
        return False
    for a in addrs:
        try:
            if not ipaddress.ip_address(a.split("%", 1)[0]).is_loopback:
                return False
        except ValueError:
            return False
    return True


def _extra_providers(cfg: dict) -> dict:
    """Read the optional [extra_providers] table: provider name -> https base URL
    (plain HTTP is allowed only for loopback)."""
    extra = cfg.get("extra_providers", {})
    if not isinstance(extra, dict):
        raise ConfigError("extra_providers must be a table of provider name = base_url")
    out = {}
    for name, base in extra.items():
        if not isinstance(name, str) or not EXTRA_NAME.fullmatch(name):
            raise ConfigError(f"extra_providers: invalid provider name {name!r}")
        if name in PAID_PROVIDERS:
            raise ConfigError(f"extra_providers: {name} is a paid provider and is refused")
        if name in OFFICIAL:
            raise ConfigError(f"extra_providers: {name} is a built-in provider and cannot be redefined")
        if not isinstance(base, str):
            raise ConfigError(f"extra_providers.{name} must be an https base URL string")
        base = base.rstrip("/")
        parts = urllib.parse.urlsplit(base)
        if (parts.scheme not in ("http", "https") or not parts.hostname
                or parts.username or parts.password
                or parts.query or parts.fragment or "@" in base or "\\" in base
                or any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7f for c in base)):
            raise ConfigError(
                f"extra_providers.{name} must be an https base URL with no credentials, query or fragment"
            )
        if parts.scheme == "http" and not _loopback_http_host(parts.hostname):
            raise ConfigError(
                f"extra_providers.{name}: plain HTTP is only allowed for loopback "
                "(127.0.0.1 or ::1); use https or a literal loopback IP"
            )
        out[name] = base
    return out


# Every key validate() understands, per section.  Anything else is
# rejected: an unknown key is almost always a typo (kill_swtich_path,
# enabeld = false, a misspelled [securty] table), and silently ignoring
# it leaves the operator believing a safeguard or limit is configured
# while the default applies.  Free-form tables whose keys are names,
# not settings -- extra_providers, providers, roles, routing.prefer,
# security.send_recipient_paths -- are checked one level down instead.
# Synthesised keys (local_models providers) are listed so a validated
# config re-validates.
_KNOWN_SECTION_KEYS = {
    "server": {"host", "port", "timeout_seconds", "max_body_bytes",
               "state_dir", "backoff_base_seconds", "backoff_max_seconds"},
    "ranking": {"half_life_seconds", "latency_scale_seconds",
                "latency_penalty", "quality_aware", "quality_min_samples",
                "quality_half_life_seconds", "quality_weight",
                "quality_live_outcomes"},
    "adaptive": {"enabled", "half_life_seconds", "rate_limit_threshold",
                 "rate_limit_streak", "slow_seconds"},
    "limits": {"max_attempts_per_task", "max_identical_requests_per_task"},
    "retry": {"enabled", "max_retries", "max_wait_seconds",
              "queue_when_exhausted", "queue_max_wait_seconds"},
    "tool_results": {"enabled", "compact_over_chars", "keep_fields"},
    "prefix_guard": {"enabled"},
    "structured": {"strict"},
    "priority": {"interactive_reserve_fraction", "normal_reserve_fraction",
                 "queue_ageing_seconds", "low_quota_fraction"},
    "local_models": {"enabled", "policy", "endpoints", "models",
                     "max_concurrency", "queue_timeout_seconds",
                     "recheck_seconds", "timeout_seconds",
                     "probe_timeout_seconds"},
    "autoscaler": {"dry_run", "max_workers", "min_workers",
                   "ram_brake_fraction", "max_load", "rate_limit_brake",
                   "rate_limit_window_seconds", "interval_seconds",
                   "tasks_per_worker", "worker_mb", "requests_per_task",
                   "scale_up_cycles", "scale_down_cycles", "reserve_mb",
                   "swap_extra_reserve_mb", "pacing_minutes",
                   "swap_pressure_fraction", "quota_safety_fraction",
                   "adapter_timeout_seconds", "adapter"},
    "heartbeat": {"enabled", "node_id", "peer_id", "transport",
                  "shared_dir", "bind", "port", "peer_url",
                  "interval_seconds", "miss_threshold", "down_threshold",
                  "max_skew_seconds", "secret_env", "on_peer_down",
                  "takeover_command", "takeover_priority",
                  "hook_timeout_seconds"},
    "backup": {"dir", "keep"},
    "health": {"router_timeout_seconds", "autoscaler_stale_seconds",
               "watchdog_interval_seconds"},
    "alert": {"hook", "timeout_seconds"},
    "nodes": {"join_token", "stale_after_seconds"},
    "security": {"kill_switch_path", "send_tool_policy",
                 "send_tool_patterns", "send_tool_names",
                 "send_tool_strict", "send_recipient_paths",
                 "private_providers", "private_patterns",
                 "redact_denylist", "redact_denylist_file",
                 "private_markers"},
    "routing": {"enabled", "long_context_chars", "compact_context",
                "context_learned_ttl_seconds", "prefer"},
    "cache": {"enabled", "ttl_seconds", "max_entries", "max_bytes",
              "persistent", "dir", "recover_streams"},
    "opencode_workers": {"bin", "models", "queue_file", "checkpoint_dir",
                         "events_max_bytes", "max_concurrency",
                         "job_timeout_seconds", "max_attempts",
                         "backoff_base_seconds", "backoff_max_seconds",
                         "poll_seconds", "state_refresh_seconds",
                         "retry_delay_seconds", "max_retries",
                         "retry_backoff_seconds", "dead_letter_file"},
    "sendguard": {"owner_email", "owner_email_env", "plus_addressing"},
}
_KNOWN_TOP_KEYS = set(_KNOWN_SECTION_KEYS) | {
    "providers", "extra_providers", "roles"}
_KNOWN_PROVIDER_KEYS = {
    "enabled", "base_url", "anonymous", "api_key_env", "account_id_env",
    "chat_path", "reset_timezone", "reset_time", "models",
    "allowed_classes", "no_personal_context", "max_concurrency",
    "monthly", "rpm", "daily", "neurons_daily",
    # Synthesised for [local_models] endpoints by validate() itself.
    "local_models", "queue_timeout_seconds", "recheck_seconds",
    "timeout_seconds",
}
_KNOWN_MODEL_KEYS = {
    "id", "free", "enabled", "rpm", "daily", "training", "capabilities",
    "max_output_tokens", "min_output_tokens", "max_request_bytes",
    "context_tokens", "input_neurons_per_million",
    "output_neurons_per_million",
}
_KNOWN_ROLE_KEYS = {"max_output_tokens", "model", "reasoning_effort",
                    "priority"}
_KNOWN_ADAPTER_KEYS = {"type", "plugin", "queue_depth",
                       "current_workers", "set_workers"}
_KNOWN_ADAPTER_ACTION_KEYS = {"command", "url", "method", "json_path",
                              "token_env", "body_field"}


def _unknown_keys(table, known, path, problems):
    if not isinstance(table, dict):
        return  # shape errors are reported by the main validation below
    for key in table:
        if key in known:
            continue
        shown = key if isinstance(key, str) and key.isprintable() \
            and len(key) <= 64 else repr(key)[:64]
        where = f"{path}.{shown}" if path else shown
        hint = ""
        if isinstance(key, str):
            close = difflib.get_close_matches(key, sorted(known), n=1)
            if close:
                hint = f" (did you mean {close[0]}?)"
        problems.append(f"{where}{hint}")


def _reject_unknown_keys(cfg: dict) -> None:
    problems = []
    _unknown_keys(cfg, _KNOWN_TOP_KEYS, "", problems)
    for section, known in _KNOWN_SECTION_KEYS.items():
        _unknown_keys(cfg.get(section), known, section, problems)
    providers = cfg.get("providers")
    if isinstance(providers, dict):
        for name, spec in providers.items():
            _unknown_keys(spec, _KNOWN_PROVIDER_KEYS,
                          f"providers.{name}", problems)
            models = spec.get("models") if isinstance(spec, dict) else None
            if isinstance(models, list):
                for i, model in enumerate(models):
                    _unknown_keys(model, _KNOWN_MODEL_KEYS,
                                  f"providers.{name}.models[{i}]", problems)
    roles = cfg.get("roles")
    if isinstance(roles, dict):
        for name, spec in roles.items():
            _unknown_keys(spec, _KNOWN_ROLE_KEYS, f"roles.{name}", problems)
    autoscaler = cfg.get("autoscaler")
    adapter = autoscaler.get("adapter") if isinstance(autoscaler, dict) else None
    _unknown_keys(adapter, _KNOWN_ADAPTER_KEYS, "autoscaler.adapter", problems)
    if isinstance(adapter, dict):
        for action in ("queue_depth", "current_workers", "set_workers"):
            _unknown_keys(adapter.get(action), _KNOWN_ADAPTER_ACTION_KEYS,
                          f"autoscaler.adapter.{action}", problems)
    if problems:
        shown = ", ".join(problems[:20])
        if len(problems) > 20:
            shown += f", and {len(problems) - 20} more"
        raise ConfigError("unknown config key(s): " + shown
                          + " -- fix the spelling or remove them; "
                          "unknown keys are never silently ignored")


def validate(cfg: dict) -> dict:
    if not isinstance(cfg, dict):
        raise ConfigError("config must be a table")
    _reject_unknown_keys(cfg)
    cfg = apply_defaults(copy.deepcopy(cfg))
    try:
        s = cfg["server"]
        if s.get("host") != "127.0.0.1":
            raise ConfigError("server.host must be 127.0.0.1")
        _int(s, "port", 1, 65535)
        _num(s, "timeout_seconds", 0, True)
        _int(s, "max_body_bytes", 1)
        if not isinstance(s.get("state_dir"), str) or not s["state_dir"].strip():
            raise ConfigError("server.state_dir must be a non-empty path string")
        _num(s, "backoff_base_seconds", 0, True)
        _num(s, "backoff_max_seconds", 0, True)

        r = cfg["ranking"]
        _num(r, "half_life_seconds", 0, True)
        _num(r, "latency_scale_seconds", 0, True)
        _num(r, "latency_penalty", 0)
        if r["latency_penalty"] >= 1:
            raise ConfigError("latency_penalty must be < 1")
        # Quality-aware routing is opt-in; existing configs keep the old order.
        r.setdefault("quality_aware", False)
        r.setdefault("quality_min_samples", 3)
        r.setdefault("quality_half_life_seconds", 604800.0)
        r.setdefault("quality_weight", 0.5)
        r.setdefault("quality_live_outcomes", False)
        for key in ("quality_aware", "quality_live_outcomes"):
            if not isinstance(r[key], bool):
                raise ConfigError(f"ranking.{key} must be boolean")
        _num(r, "quality_min_samples", 0, True)
        _num(r, "quality_half_life_seconds", 0, True)
        _num(r, "quality_weight", 0)
        if r["quality_weight"] > 1:
            raise ConfigError("ranking.quality_weight must be <= 1")

        ad = cfg.get("adaptive")
        if ad is None:
            ad = {}
        if not isinstance(ad, dict):
            raise ConfigError("adaptive must be a table")
        ad.setdefault("enabled", True)
        ad.setdefault("half_life_seconds", 60.0)
        ad.setdefault("rate_limit_threshold", 0.20)
        ad.setdefault("rate_limit_streak", 2)
        ad.setdefault("slow_seconds", 10.0)
        if not isinstance(ad["enabled"], bool):
            raise ConfigError("adaptive.enabled must be boolean")
        _num(ad, "half_life_seconds", 0, True)
        _num(ad, "rate_limit_threshold", 0)
        if ad["rate_limit_threshold"] > 1:
            raise ConfigError("adaptive.rate_limit_threshold must be <= 1 (0 disables 429 demotion)")
        _int(ad, "rate_limit_streak", 1, 1000)
        _num(ad, "slow_seconds", 0)
        cfg["adaptive"] = ad

        lim = cfg.get("limits")
        if lim is None:
            lim = {}
        if not isinstance(lim, dict):
            raise ConfigError("limits must be a table")
        lim.setdefault("max_attempts_per_task", 6)
        lim.setdefault("max_identical_requests_per_task", 3)
        _int(lim, "max_attempts_per_task", 1, 1000)
        _int(lim, "max_identical_requests_per_task", 1, 1000)
        cfg["limits"] = lim

        rt = cfg.get("retry")
        if rt is None:
            rt = {}
        if not isinstance(rt, dict):
            raise ConfigError("retry must be a table")
        rt.setdefault("enabled", True)
        rt.setdefault("max_retries", 2)
        rt.setdefault("max_wait_seconds", 8.0)
        rt.setdefault("queue_when_exhausted", False)
        rt.setdefault("queue_max_wait_seconds", 0)
        if not isinstance(rt["enabled"], bool):
            raise ConfigError("retry.enabled must be boolean")
        _int(rt, "max_retries", 0, 10)
        _num(rt, "max_wait_seconds", 0)
        if rt["max_wait_seconds"] > 60:
            raise ConfigError("retry.max_wait_seconds must be <= 60")
        _num(rt, "queue_max_wait_seconds", 0)
        if rt["queue_max_wait_seconds"] > 300:
            raise ConfigError("retry.queue_max_wait_seconds must be <= 300")
        if rt["queue_when_exhausted"] not in (True, False):
            raise ConfigError("retry.queue_when_exhausted must be true or false")
        cfg["retry"] = rt

        tr = cfg.get("tool_results")
        if tr is None:
            tr = {}
        if not isinstance(tr, dict):
            raise ConfigError("tool_results must be a table")
        tr.setdefault("enabled", False)
        tr.setdefault("compact_over_chars", 4000)
        tr.setdefault("keep_fields", [])
        if not isinstance(tr["enabled"], bool):
            raise ConfigError("tool_results.enabled must be boolean")
        _int(tr, "compact_over_chars", 1, 10_000_000)
        kf = tr["keep_fields"]
        if not isinstance(kf, list) or any(not isinstance(x, str) or not x for x in kf):
            raise ConfigError("tool_results.keep_fields must be a list of field names")
        cfg["tool_results"] = tr

        pg = cfg.get("prefix_guard")
        if pg is None:
            pg = {}
        if not isinstance(pg, dict):
            raise ConfigError("prefix_guard must be a table")
        pg.setdefault("enabled", True)
        if not isinstance(pg["enabled"], bool):
            raise ConfigError("prefix_guard.enabled must be boolean")
        cfg["prefix_guard"] = pg

        st = cfg.get("structured")
        if st is None:
            st = {}
        if not isinstance(st, dict):
            raise ConfigError("structured must be a table")
        st.setdefault("strict", False)
        if not isinstance(st["strict"], bool):
            raise ConfigError("structured.strict must be boolean")
        cfg["structured"] = st

        # Priority admission (issue #246). Reserve fractions default to 0:
        # with no [priority] section, admission is exactly as before.
        # low_quota_fraction defaults to 0.10, so provider rate-limit
        # header feedback (demote-only ordering) is ON by default; set it
        # to 0 to disable. _num rejects bool/non-finite (TOML inf/nan).
        pr = cfg.get("priority")
        if pr is None:
            pr = {}
        if not isinstance(pr, dict):
            raise ConfigError("priority must be a table")
        pr.setdefault("interactive_reserve_fraction", 0.0)
        pr.setdefault("normal_reserve_fraction", 0.0)
        pr.setdefault("queue_ageing_seconds", 30.0)
        pr.setdefault("low_quota_fraction", 0.10)
        for key in ("interactive_reserve_fraction", "normal_reserve_fraction"):
            _num(pr, key, 0)
            if pr[key] >= 1:
                raise ConfigError(f"priority.{key} must be < 1")
        if pr["interactive_reserve_fraction"] + pr["normal_reserve_fraction"] >= 1:
            raise ConfigError("priority reserve fractions must sum to < 1")
        _num(pr, "low_quota_fraction", 0)
        if pr["low_quota_fraction"] > 1:
            raise ConfigError("priority.low_quota_fraction must be <= 1 (0 disables)")
        _num(pr, "queue_ageing_seconds", 0, True)
        if pr["queue_ageing_seconds"] > 300:
            raise ConfigError("priority.queue_ageing_seconds must be <= 300")
        cfg["priority"] = pr

        roles = cfg.get("roles")
        if roles is None:
            roles = {}
        if not isinstance(roles, dict):
            raise ConfigError("roles must be a table")
        for name, rc in roles.items():
            if not re.match(r"^[A-Za-z0-9._-]{1,32}$", name):
                raise ConfigError(f"roles.{name}: invalid role name")
            if not isinstance(rc, dict):
                raise ConfigError(f"roles.{name} must be a table")
            if "max_output_tokens" in rc:
                _int(rc, "max_output_tokens", 1, 10_000_000)
            if "model" in rc and (not isinstance(rc["model"], str) or not rc["model"].strip()):
                raise ConfigError(f"roles.{name}.model must be a model id string")
            if "reasoning_effort" in rc and rc["reasoning_effort"] not in (
                    "low", "medium", "high", "minimal", "none"):
                raise ConfigError(f"roles.{name}.reasoning_effort must be low/medium/high/none")
            if "priority" in rc and rc["priority"] not in (
                    "interactive", "normal", "background"):
                raise ConfigError(
                    f"roles.{name}.priority must be interactive/normal/background")
        cfg["roles"] = roles

        # [local_models]: literal-loopback llama.cpp/Ollama lane. Each enabled
        # endpoint is synthesised as an anonymous provider (local, local-2, ...)
        # plus a matching [extra_providers] entry, so every existing gate --
        # free allowlist, privacy/private_providers, kill switch, sendguard,
        # streaming -- applies to it unchanged. Synthesis is idempotent:
        # providers marked local_models from a previous validate() are dropped
        # and rebuilt, never treated as operator-defined conflicts.
        try:
            local = _normalise_local_models(cfg.get("local_models"))
        except ValueError as e:
            raise ConfigError(str(e)) from e
        cfg["local_models"] = local
        if isinstance(cfg.get("providers"), dict):
            for name in list(cfg["providers"]):
                spec = cfg["providers"][name]
                if isinstance(spec, dict) and spec.get("local_models") is True:
                    del cfg["providers"][name]
        if local["enabled"]:
            if not isinstance(cfg.get("providers"), dict):
                raise ConfigError("providers must be a table")
            extra_raw = cfg.setdefault("extra_providers", {})
            if not isinstance(extra_raw, dict):
                raise ConfigError("extra_providers must be a table of provider name = base_url")
            for ep in local["endpoints"]:
                name = ep["provider"]
                if name in cfg["providers"] or name in OFFICIAL or name in PAID_PROVIDERS:
                    raise ConfigError(
                        f"local_models: provider name {name} is already defined; "
                        "remove the manual [providers.local] stanza")
                if name in extra_raw and str(extra_raw[name]).rstrip("/") != ep["url"]:
                    raise ConfigError(
                        f"local_models: [extra_providers] {name} conflicts with "
                        f"the local endpoint {ep['url']}")
                extra_raw[name] = ep["url"]
                cfg["providers"][name] = {
                    "enabled": True,
                    "anonymous": True,
                    "local_models": True,
                    "base_url": ep["url"],
                    "max_concurrency": local["max_concurrency"],
                    "queue_timeout_seconds": local["queue_timeout_seconds"],
                    "recheck_seconds": local["recheck_seconds"],
                    "timeout_seconds": local["timeout_seconds"],
                    # A local server has no quota; the buckets exist only so
                    # the shared consume/cooldown machinery works. They are
                    # excluded from autoscaler capacity (remaining_capacity).
                    "models": [{"id": mid, "free": True, "rpm": 100000,
                                "daily": 10000000, "max_output_tokens": 8192}
                               for mid in ep["models"]],
                }

        allowed = {**OFFICIAL, **_extra_providers(cfg)}
        providers = cfg["providers"]
        if not isinstance(providers, dict):
            raise ConfigError("providers must be a table")
        for name, p in providers.items():
            if name in PAID_PROVIDERS:
                if not isinstance(p, dict):
                    raise ConfigError(f"providers.{name} must be a table")
                if p.get("enabled", True):
                    raise ConfigError(f"{name}: paid provider refused — not on the free allowlist")
                continue  # disabled stanza: kept for reference, never routed
            if name not in allowed:
                raise ConfigError(f"unknown provider {name}; allowed: {', '.join(OFFICIAL)}")
            if not isinstance(p.get("enabled", True), bool):
                raise ConfigError(f"{name}.enabled must be boolean")
            raw_base = p.get("base_url")
            if not isinstance(raw_base, str):
                raise ConfigError(f"{name}.base_url must be a string")
            base = raw_base.rstrip("/")
            if base != allowed[name]:
                raise ConfigError(f"{name}: base_url must be the verified endpoint {allowed[name]}")
            p["base_url"] = base
            if "anonymous" in p and not isinstance(p["anonymous"], bool):
                raise ConfigError(f"{name}.anonymous must be boolean")
            anonymous = p.get("anonymous") is True
            if anonymous:
                # A keyless provider must not also name a key variable: that
                # would be silently ignored while looking configured.
                if "api_key_env" in p:
                    raise ConfigError(f"{name}: anonymous provider must not set api_key_env")
                p.pop("api_key_env", None)
            else:
                v = p.get("api_key_env")
                if not isinstance(v, str) or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", v):
                    raise ConfigError(f"{name}.api_key_env must name one environment variable")
            if name == "cloudflare":
                v = p.get("account_id_env")
                if not isinstance(v, str) or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", v):
                    raise ConfigError(f"{name}.account_id_env must name one environment variable")
            if "chat_path" in p:
                # Most endpoints append /chat/completions to the base URL; a few
                # publish the chat endpoint directly under another path.
                cp = p["chat_path"]
                if (not isinstance(cp, str) or not re.fullmatch(r"/[A-Za-z0-9._/-]+", cp)
                        or ".." in cp or "//" in cp):
                    raise ConfigError(f"{name}.chat_path must be a relative URL path starting with /")
            p.setdefault("reset_timezone", "UTC")
            p.setdefault("reset_time", "00:00")
            ZoneInfo(p["reset_timezone"])
            if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", p["reset_time"]):
                raise ConfigError(f"{name}: reset_time must be HH:MM")
            seen = set()
            for m in p.get("models", []):
                check_free(name, m, extra=allowed)
                if m["id"] in seen:
                    raise ConfigError(f"{name}: duplicate model {m['id']}")
                seen.add(m["id"])
                if not isinstance(m.get("enabled", True), bool):
                    raise ConfigError("model.enabled must be boolean")
                _int(m, "rpm")
                _int(m, "daily")
                if "training" in m and not isinstance(m["training"], bool):
                    raise ConfigError(f"{name}/{m['id']}: training must be boolean")
                if "capabilities" in m:
                    caps = m["capabilities"]
                    known = ("tools", "json_object", "json_schema")
                    if isinstance(caps, list):
                        if (any(c not in known for c in caps)
                                or len(set(caps)) != len(caps)):
                            raise ConfigError(
                                f"{name}/{m['id']}: capabilities must be a list drawn "
                                f"from {', '.join(known)} with no duplicates")
                    elif isinstance(caps, dict):
                        if (any(k not in known for k in caps)
                                or any(not isinstance(v, bool) for v in caps.values())):
                            raise ConfigError(
                                f"{name}/{m['id']}: capabilities table keys must be "
                                f"drawn from {', '.join(known)} with boolean values")
                    else:
                        raise ConfigError(
                            f"{name}/{m['id']}: capabilities must be a list or a table")
                trains = TRAINING_MODELS.get(name, frozenset())
                if m["id"] in trains and m.get("training") is not True:
                    raise ConfigError(
                        f"{name}/{m['id']}: this model trains on request data and must be "
                        "declared training = true"
                    )
                if m.get("training") is True and m["id"] not in trains:
                    raise ConfigError(
                        f"{name}/{m['id']}: training = true is not verified for this model"
                    )
                _int({"max_output_tokens": m.setdefault("max_output_tokens", 2048)}, "max_output_tokens", 1)
                if "min_output_tokens" in m:
                    _int(m, "min_output_tokens", 1, 10_000_000)
                    if m["min_output_tokens"] > m["max_output_tokens"]:
                        raise ConfigError(f"{name}/{m['id']}: min_output_tokens must be <= max_output_tokens")
                if "max_request_bytes" in m:
                    _int(m, "max_request_bytes", 1)
                if "context_tokens" in m:
                    # Declared context window; auto routing skips models whose
                    # window cannot hold the estimated request + reserved output.
                    _int(m, "context_tokens", 1)
            if "allowed_classes" in p:
                _string_list(p["allowed_classes"], f"{name}.allowed_classes")
            if name in ("cohere", "zai"):
                p.setdefault("no_personal_context", True)
            if "no_personal_context" in p and not isinstance(p["no_personal_context"], bool):
                raise ConfigError(f"{name}.no_personal_context must be boolean")
            trains_here = [m for m in p.get("models", []) if m.get("training") is True]
            if trains_here and p.get("no_personal_context") is not True:
                # A training-enabled model only ever receives a labelled, personal-free request,
                # so the provider must also be kept off the private-provider allowlist.
                raise ConfigError(
                    f"{name}: provider with training-enabled models must set no_personal_context = true"
                )
            if "max_concurrency" in p:
                _int(p, "max_concurrency", 1, 8)
            if "monthly" in p:
                _int(p, "monthly", 0)
            if name == "zai" and p.get("max_concurrency", 1) != 1:
                raise ConfigError("zai: max_concurrency must be 1")
            active = [m for m in p.get("models", []) if m.get("enabled", True)]
            for k in ("rpm", "daily"):
                p.setdefault(k, sum(m[k] for m in active))
                _int(p, k)
            if name == "cohere":
                if "monthly" not in p:
                    raise ConfigError("cohere: monthly limit is required")
                if p.get("monthly", 0) > 500 or p.get("rpm", 0) > 10:
                    raise ConfigError("cohere: monthly cap cannot exceed 500 and rpm cannot exceed 10")
                for m in p.get("models", []):
                    if m.get("rpm", 0) > 10:
                        raise ConfigError("cohere: model rpm cannot exceed 10")
            if name == "cloudflare":
                _int(p, "neurons_daily", 0, 10000)
                for m in p.get("models", []):
                    _num(m, "input_neurons_per_million", 0, True)
                    _num(m, "output_neurons_per_million", 0, True)
            elif "neurons_daily" in p:
                raise ConfigError("neurons_daily is only supported for Cloudflare")

        a = cfg["autoscaler"]
        if not isinstance(a.get("dry_run"), bool):
            raise ConfigError("autoscaler.dry_run must be true or false")
        _int(a, "max_workers", 1, 32)
        _int(a, "min_workers", 0, a["max_workers"])
        # Optional back-off brakes: absent = disabled.
        for k in ("ram_brake_fraction", "max_load"):
            if k in a:
                _num(a, k, 0, True)
        if a.get("ram_brake_fraction", 0) > 1:
            raise ConfigError("ram_brake_fraction must be <= 1")
        for k in ("rate_limit_brake", "rate_limit_window_seconds"):
            if k in a:
                _int(a, k, 1)
        for k in ("interval_seconds", "tasks_per_worker", "worker_mb", "requests_per_task",
                  "scale_up_cycles", "scale_down_cycles"):
            _int(a, k, 1)
        for k in ("reserve_mb", "swap_extra_reserve_mb", "pacing_minutes"):
            _num(a, k, 0)
        _num(a, "swap_pressure_fraction", 0)
        _num(a, "quota_safety_fraction", 0, True)
        _num(a, "adapter_timeout_seconds", 0, True)
        if a["quota_safety_fraction"] > 1 or a["swap_pressure_fraction"] > 1:
            raise ConfigError("fractions must be <= 1")
        ad = a["adapter"]
        if ad.get("type") not in ("command", "http", "plugin"):
            raise ConfigError("autoscaler.adapter.type must be command, http or plugin")

        h = cfg["heartbeat"]
        if not isinstance(h.get("enabled"), bool):
            raise ConfigError("heartbeat.enabled must be true or false")
        for key in ("node_id", "peer_id"):
            if not isinstance(h.get(key), str) or not NODE_ID.fullmatch(h[key]):
                raise ConfigError(f"heartbeat.{key} must be a short identifier")
        if h["node_id"] == h["peer_id"]:
            raise ConfigError("heartbeat.node_id and peer_id must differ")
        if h.get("transport") not in ("file", "http"):
            raise ConfigError("heartbeat.transport must be file or http")
        if not isinstance(h.get("shared_dir"), str) or not h["shared_dir"]:
            raise ConfigError("heartbeat.shared_dir must be a directory path")
        if not isinstance(h.get("bind"), str) or not h["bind"]:
            raise ConfigError("heartbeat.bind must be an address")
        _int(h, "port", 0, 65535)
        if not isinstance(h.get("peer_url"), str):
            raise ConfigError("heartbeat.peer_url must be a string")
        _peer_url(h["peer_url"])
        _int(h, "interval_seconds", 1)
        _int(h, "max_skew_seconds", 1)
        _int(h, "hook_timeout_seconds", 1, int(MAX_HOOK_TIMEOUT_SECONDS))
        for key in ("miss_threshold", "down_threshold"):
            if isinstance(h.get(key), bool) or not isinstance(h.get(key), int) or h[key] < 3:
                raise ConfigError(f"heartbeat.{key} must be an integer >= 3")
        if h["down_threshold"] < h["miss_threshold"]:
            raise ConfigError("heartbeat.down_threshold must be >= miss_threshold")
        if h.get("takeover_priority") not in ("primary", "secondary"):
            raise ConfigError("heartbeat.takeover_priority must be primary or secondary")
        if not isinstance(h.get("secret_env"), str) or not ENV_NAME.fullmatch(h["secret_env"]):
            raise ConfigError("heartbeat.secret_env must name one environment variable")
        _command(h.get("on_peer_down"), "heartbeat.on_peer_down")
        _command(h.get("takeover_command"), "heartbeat.takeover_command")

        b = cfg["backup"]
        if not isinstance(b.get("dir"), str) or not b["dir"]:
            raise ConfigError("backup.dir must be a directory path")
        _int(b, "keep", 1, 365)

        health = cfg["health"]
        _num(health, "router_timeout_seconds", 0, True)
        _num(health, "autoscaler_stale_seconds", 0, True)
        _num(health, "watchdog_interval_seconds", 0, True)

        alert = cfg["alert"]
        _command(alert.get("hook"), "alert.hook")
        _num(alert, "timeout_seconds", 0, True)
        if alert["timeout_seconds"] > MAX_HOOK_TIMEOUT_SECONDS:
            raise ConfigError(
                f"alert.timeout_seconds must be <= {MAX_HOOK_TIMEOUT_SECONDS:g}")

        nodes = cfg.setdefault("nodes", {})
        if not isinstance(nodes, dict):
            raise ConfigError("nodes must be a table")
        nodes.setdefault("join_token", "")
        nodes.setdefault("stale_after_seconds", 90)
        if not isinstance(nodes.get("join_token"), str):
            raise ConfigError("nodes.join_token must be a string")
        if nodes["join_token"] and not nodes["join_token"].strip():
            raise ConfigError("nodes.join_token must not be whitespace-only")
        _num(nodes, "stale_after_seconds", 0, True)


        sec = cfg.setdefault("security", {})
        if not isinstance(sec, dict):
            raise ConfigError("security must be a table")
        sec.setdefault("kill_switch_path", "/etc/megacook/kill-switch")
        if not isinstance(sec["kill_switch_path"], str) or not sec["kill_switch_path"].strip():
            raise ConfigError("security.kill_switch_path must be a non-empty path")
        sec.setdefault("send_tool_policy", "enforce")
        if sec["send_tool_policy"] not in ("off", "flag", "block", "enforce"):
            raise ConfigError("security.send_tool_policy must be off, flag, block or enforce")
        sec.setdefault("send_tool_patterns", [
            "GMAIL_SEND_EMAIL", "GMAIL_REPLY*", "GMAIL_CREATE_DRAFT",
            "gmail_send", "gmail_reply", "*send_email*", "*share*",
            "send_email", "send_mail", "email_send", "smtp_send", "mail_send",
            "send_message", "post_message", "send_sms", "publish_post",
        ])
        _string_list(sec["send_tool_patterns"], "security.send_tool_patterns")
        sec.setdefault("send_tool_names", list(sec["send_tool_patterns"]))
        _string_list(sec["send_tool_names"], "security.send_tool_names")
        sec.setdefault("send_tool_strict", False)
        if not isinstance(sec["send_tool_strict"], bool):
            raise ConfigError("security.send_tool_strict must be boolean")
        paths = sec.setdefault("send_recipient_paths", {
            "*": ["to", "cc", "bcc", "reply_to", "replyTo", "recipient_email",
                  "email", "recipient", "recipients", "to_email", "share_with"],
        })
        if not isinstance(paths, dict):
            raise ConfigError("security.send_recipient_paths must be a table")
        for key, value in paths.items():
            if not isinstance(key, str) or not key:
                raise ConfigError("security.send_recipient_paths keys must be tool patterns")
            _string_list(value, f"security.send_recipient_paths.{key}")
        sec.setdefault("private_providers", [])
        _string_list(sec["private_providers"], "security.private_providers")
        for name in sec["private_providers"]:
            if name not in providers:
                raise ConfigError(f"security.private_providers: unknown provider {name}")
            if name in ("cohere", "zai") or providers[name].get("no_personal_context") is True:
                raise ConfigError(f"security.private_providers: {name} cannot receive private requests")
        sec.setdefault("private_patterns", list(DEFAULT_PRIVATE_PATTERNS))
        if not isinstance(sec["private_patterns"], list) or any(not isinstance(x, str) or not x for x in sec["private_patterns"]):
            raise ConfigError("security.private_patterns must be an array of non-empty regex strings")
        sec.setdefault("redact_denylist", [])
        if not isinstance(sec["redact_denylist"], list) or any(not isinstance(x, str) for x in sec["redact_denylist"]):
            raise ConfigError("security.redact_denylist must be an array of strings")
        sec.setdefault("redact_denylist_file", "")
        if not isinstance(sec["redact_denylist_file"], str):
            raise ConfigError("security.redact_denylist_file must be a string")
        sec.setdefault("private_markers", [])
        if not isinstance(sec["private_markers"], list) or any(not isinstance(x, str) for x in sec["private_markers"]):
            raise ConfigError("security.private_markers must be an array of strings")

        routing = cfg.setdefault("routing", {})
        if not isinstance(routing, dict):
            raise ConfigError("routing must be a table")
        routing.setdefault("enabled", True)
        if not isinstance(routing["enabled"], bool):
            raise ConfigError("routing.enabled must be boolean")
        routing.setdefault("long_context_chars", 12000)
        _int(routing, "long_context_chars", 1)
        routing.setdefault("compact_context", False)
        if not isinstance(routing["compact_context"], bool):
            raise ConfigError("routing.compact_context must be boolean")
        routing.setdefault("context_learned_ttl_seconds", 3600)
        _int(routing, "context_learned_ttl_seconds", 1)
        prefer = routing.setdefault("prefer", {})
        if not isinstance(prefer, dict):
            raise ConfigError("routing.prefer must be a table")
        for task, keys in prefer.items():
            _string_list(keys, f"routing.prefer.{task}")

        cache = cfg.setdefault("cache", {})
        if not isinstance(cache, dict):
            raise ConfigError("cache must be a table")
        cache.setdefault("enabled", True)
        if not isinstance(cache["enabled"], bool):
            raise ConfigError("cache.enabled must be boolean")
        cache.setdefault("ttl_seconds", 300)
        _num(cache, "ttl_seconds", 0, True)
        cache.setdefault("max_entries", 256)
        _int(cache, "max_entries", 1)
        cache.setdefault("max_bytes", 8 * 1024 * 1024)
        _int(cache, "max_bytes", 1)
        cache.setdefault("persistent", False)
        if not isinstance(cache["persistent"], bool):
            raise ConfigError("cache.persistent must be boolean")
        cache.setdefault("dir", "")
        if not isinstance(cache["dir"], str):
            raise ConfigError("cache.dir must be a path string")
        cache.setdefault("recover_streams", False)
        if not isinstance(cache["recover_streams"], bool):
            raise ConfigError("cache.recover_streams must be boolean")

        ow = cfg.get("opencode_workers")
        if not isinstance(ow, dict):
            raise ConfigError("opencode_workers must be a table")
        if not isinstance(ow["bin"], str) or not ow["bin"].strip():
            raise ConfigError("opencode_workers.bin must be a command name or path")
        if not isinstance(ow["models"], list) or any(not isinstance(m, str) for m in ow["models"]):
            raise ConfigError("opencode_workers.models must be an array of 'opencode/<id>' strings")
        for name in ow["models"]:
            if not name.startswith("opencode/") or len(name) <= len("opencode/") \
                    or "/" in name[len("opencode/"):]:
                raise ConfigError(
                    f"opencode_workers.models: {name!r} must be an 'opencode/<id>' Zen free model id "
                    "(metered opencode-go ids are refused here)")
        if not isinstance(ow["queue_file"], str):
            raise ConfigError("opencode_workers.queue_file must be a path string")
        if not isinstance(ow["dead_letter_file"], str):
            raise ConfigError("opencode_workers.dead_letter_file must be a path string")
        _int(ow, "max_retries", 0, 20)
        _num(ow, "retry_backoff_seconds", 0)
        if not isinstance(ow["checkpoint_dir"], str):
            raise ConfigError("opencode_workers.checkpoint_dir must be a path string")
        _int(ow, "events_max_bytes", 1024)
        _int(ow, "max_concurrency", 1, 64)
        _int(ow, "job_timeout_seconds", 1)
        _int(ow, "max_attempts", 1, 10)
        _num(ow, "backoff_base_seconds", 0, True)
        _num(ow, "backoff_max_seconds", 0, True)
        _num(ow, "poll_seconds", 0, True)
        _num(ow, "state_refresh_seconds", 0, True)
        _num(ow, "retry_delay_seconds", 0, True)

        sg = cfg.setdefault("sendguard", {})
        if not isinstance(sg, dict):
            raise ConfigError("sendguard must be a table")
        sg.setdefault("owner_email", "")
        sg.setdefault("owner_email_env", "MEGACOOK_OWNER_EMAIL")
        sg.setdefault("plus_addressing", "exact")
        if sg["plus_addressing"] not in ("exact", "strip"):
            raise ConfigError("sendguard.plus_addressing must be exact or strip")
        if not isinstance(sg["owner_email"], str):
            raise ConfigError("sendguard.owner_email must be a string")
        if not isinstance(sg["owner_email_env"], str) or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", sg["owner_email_env"]):
            raise ConfigError("sendguard.owner_email_env must name one environment variable")
    except ConfigError:
        raise
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        raise ConfigError(f"invalid configuration: {e}") from e
    return cfg


def _probe_discovered(candidate: Path, *, directory: bool) -> bool:
    """Fail closed while probing a discovered config path (or its directory).

    A missing component is a normal miss; anything unreadable, dangling,
    looping, non-regular or blocked by a non-directory component (ENOTDIR)
    raises ConfigError instead of silently dropping a config (and with it a
    custom kill_switch_path) or falling through to a lower-precedence one.
    Intermediate components are checked root-down so a dangling parent
    symlink cannot masquerade as ENOENT.
    """
    chain = [p for p in candidate.parents if str(p) != candidate.anchor]
    chain.reverse()
    chain.append(candidate)
    for part in chain:
        try:
            st = part.lstat()
        except FileNotFoundError:
            return False
        except NotADirectoryError as e:
            raise ConfigError(
                f"config candidate {candidate} is blocked by a "
                f"non-directory component: {e}") from e
        except OSError as e:
            raise ConfigError(f"cannot stat config candidate {candidate}: {e}") from e
        if stat.S_ISLNK(st.st_mode):
            try:
                st = part.stat()
            except OSError as e:
                raise ConfigError(f"cannot resolve config symlink {part}: {e}") from e
        if part == candidate:
            if directory:
                if not stat.S_ISDIR(st.st_mode):
                    raise ConfigError(
                        f"config candidate {candidate} is not a directory")
            elif not stat.S_ISREG(st.st_mode):
                raise ConfigError(f"config candidate {candidate} is not a regular file")
            return True
        if not stat.S_ISDIR(st.st_mode):
            raise ConfigError(
                f"config candidate {candidate} is blocked by "
                f"non-directory {part}")
    return False


def _discovered_config_exists(candidate: Path) -> bool:
    return _probe_discovered(candidate, directory=False)


def _system_config() -> Path | None:
    """The system-layout config, or None when there is no system layout.

    Probed first and fail-closed like every candidate. A system directory
    that exists without its config is a broken system layout: raise rather
    than downgrading to a user/XDG config or the packaged template, which
    would silently drop e.g. a custom kill_switch_path. Only a wholly
    absent system directory falls through.
    """
    if _discovered_config_exists(SYSTEM_CONFIG_PATH):
        return SYSTEM_CONFIG_PATH
    if _probe_discovered(SYSTEM_CONFIG_PATH.parent, directory=True):
        raise ConfigError(f"config file {SYSTEM_CONFIG_PATH} is missing")
    return None


def config_path(path=None, env=None) -> Path:
    if path is not None:
        return Path(path).expanduser()
    if env is None:
        environ = os.environ
        raw_home = environ.get("HOME")
        try:
            home = Path(raw_home) if raw_home else Path.home()
        except RuntimeError:
            home = None
    else:
        environ = env
        raw_home = environ.get("HOME")
        home = Path(raw_home) if raw_home else None
    override = environ.get("MEGACOOK_CONFIG")
    if override:
        return Path(override).expanduser()
    # Explicit path / MEGACOOK_CONFIG above win and ignore the system
    # layout entirely; otherwise it is probed before XDG/home.
    system = _system_config()
    if system is not None:
        return system
    xdg_home = environ.get("XDG_CONFIG_HOME")
    candidates = []
    if xdg_home:
        # XDG base-directory spec: the value must be absolute; tilde and
        # relative values are ignored, never expanded against process HOME.
        expanded = Path(xdg_home)
        if expanded.is_absolute():
            candidates.append(expanded / "megacook" / "config.toml")
    if home is not None and home.is_absolute():
        candidates.append(home / ".config" / "megacook" / "config.toml")
    for candidate in candidates:
        if _discovered_config_exists(candidate):
            return candidate
    return DEFAULT_TEMPLATE


def env_file_path(path=None) -> Path:
    return Path(path or os.environ.get("MEGACOOK_ENV_FILE") or "~/.config/megacook/env").expanduser()


def load_env_file(path=None) -> dict:
    """Read simple KEY=VALUE lines from the key file (default ~/.config/megacook/env).

    Blank lines and # comments are ignored; an optional leading 'export ' and matching
    single/double quotes are accepted. Missing or unreadable files yield {}. Values are
    never logged.
    """
    out = {}
    try:
        text = env_file_path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        # An unreadable file (including invalid UTF-8) yields {}, as documented.
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        out[key] = val
    return out


def env_with_file(env=None, path=None) -> dict:
    """Mapping with empty/missing keys filled from the env file; explicit values win."""
    base = dict(os.environ if env is None else env)
    for key, val in load_env_file(path).items():
        if not str(base.get(key, "")).strip():
            base[key] = val
    return base


def load(path=None) -> dict:
    p = config_path(path)
    check_not_writable(p, f"config file {p}")
    check_not_writable(p.parent, f"config directory {p.parent}")
    with p.open("rb") as f:
        cfg = validate(tomllib.load(f))
    check_config_permissions(p, cfg["security"]["kill_switch_path"])
    denylist = cfg["security"].get("redact_denylist_file") or ""
    if denylist and not Path(denylist).expanduser().is_file():
        raise ConfigError(f"denylist file {denylist} is missing")
    return cfg


def state_dir(cfg) -> Path:
    server = cfg.get("server") if isinstance(cfg, dict) else None
    raw = server.get("state_dir") if isinstance(server, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        raise ConfigError("server.state_dir must be a non-empty path string")
    return Path(raw).expanduser()
