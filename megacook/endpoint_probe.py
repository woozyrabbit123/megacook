"""Offline endpoint-probe plan: what to probe, in what order, proving £0.

Composes the existing allowlist machinery -- ``config`` (OFFICIAL endpoints,
FREE_IDS pins, PAID_PROVIDERS, ``check_free``, the validated
``[extra_providers]`` table), ``freewatch.SOURCES`` (catalogue URLs and how
"free" is evidenced per source) and ``secgate.attempts`` (free gpt-oss
routes) -- into one deterministic plan an operator (or a later, separately
approved prober) can execute.  This module itself makes **no network
calls**, reads no environment or files, and never emits a credential value:
env vars are reported by name only (present/missing), and secgate is fed a
dummy placeholder for each present name, never a real key.

Input is a config dict as produced by ``config.load``/``config.validate``
(a raw table with ``providers`` / ``extra_providers`` also works: every
provider and model is re-checked here, fail-closed, so one paid or unknown
endpoint is excluded with a reason instead of poisoning the whole plan).

Probe order is cheapest/safest first.  Every planned probe is a single
catalogue/models GET -- never a chat completion, never a prompt -- so a
probe cannot spend or leak request data even if an endpoint's free status
has changed.  Ready endpoints (all required env names present) come before
blocked ones; within each group: loopback anonymous, anonymous pinned,
zero-priced-catalogue, pinned free ids, other official endpoints, and
operator-declared extra endpoints with no pin/catalogue evidence last.
"""
from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit

from . import freewatch, secgate
from .config import (
    ENV_NAME,
    FREE_IDS,
    OFFICIAL,
    PAID_PROVIDERS,
    TRAINING_MODELS,
    ConfigError,
    _extra_providers,
    check_free,
    provider_allowed,
)

SCHEMA = "megacook.endpoint_probe/1"

_MAX_PROVIDERS = 256
_MAX_MODELS = 512
_SAFE_PROVIDER = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_SAFE_MODEL = re.compile(r"[A-Za-z0-9_.\-/@:]{1,128}")


def _shown_provider(name) -> str:
    """Echo a provider name only when it is a plain identifier.

    A hostile config key could contain a secret or newlines; such names are
    reported as a placeholder, never copied into the plan."""
    if isinstance(name, str) and _SAFE_PROVIDER.fullmatch(name):
        return name
    return "<invalid-provider>"


def _shown_model(mid) -> str:
    if isinstance(mid, str) and _SAFE_MODEL.fullmatch(mid):
        return mid
    return "<invalid-model>"


def _present_names(env, present_env) -> set:
    """Names of env vars that are present.  Values are inspected only for
    non-emptiness and are never stored or returned."""
    if present_env is not None:
        if isinstance(present_env, (str, bytes)) or not hasattr(
                present_env, "__iter__"):
            raise ValueError("present_env must be an iterable of env var names")
        return {n for n in present_env
                if isinstance(n, str) and ENV_NAME.fullmatch(n)}
    if env is None:
        return set()
    if not isinstance(env, dict):
        raise ValueError("env must be a mapping of env var names to values")
    return {k for k, v in env.items()
            if isinstance(k, str) and ENV_NAME.fullmatch(k)
            and isinstance(v, str) and v.strip()}


def _is_loopback(base_url: str) -> bool:
    host = (urlsplit(base_url).hostname or "").strip("[]").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _evidence(provider, *, official, pinned, catalogue, loopback,
              neurons_daily) -> str:
    parts = []
    if loopback:
        parts.append("loopback endpoint: no credential and no external "
                     "spend; £0 by construction")
    if provider == "openrouter":
        parts.append("every id ends :free (or is openrouter/free) and the "
                     "catalogue pricing prompt/completion must be zero "
                     "(freewatch price_zero)")
    if pinned:
        parts.append(f"pinned free model ids (config.FREE_IDS[{provider}]); "
                     "an unpinned id is refused even if marked free = true")
    if catalogue is not None and provider != "openrouter":
        parts.append(f"freewatch catalogue verification="
                     f"{catalogue['verification']}")
    if provider == "nvidia":
        parts.append("free-trial developer endpoint (provider_policy, "
                     "rate-limited only; catalogue carries no pricing)")
    elif provider == "gemini":
        parts.append("catalogue carries no pricing (unverified): confirm "
                     "the AI Studio free plan before any chat probe")
    elif provider == "cloudflare":
        cap = (f"capped at neurons_daily={neurons_daily} neurons/day"
               if neurons_daily is not None else
               "bounded by the daily free neuron allocation")
        parts.append(f"Workers AI free allocation, {cap}")
    elif provider == "opencode-go":
        parts.append("flat subscription endpoint with no per-token billing; "
                     "pinned ids only, a paid Zen-only id is refused")
    if not official and not pinned and not loopback:
        parts.append("operator-declared free = true only (no pinned "
                     "FREE_IDS entry and no catalogue price evidence): "
                     "weakest £0 evidence, probe last")
    elif official and not pinned and catalogue is None and not loopback:
        parts.append("official endpoint with free = true models; no pinned "
                     "FREE_IDS or catalogue price evidence in the repo")
    return "; ".join(parts)


def _expect(provider, catalogue, loopback) -> list:
    expect = ["£0: one catalogue/models GET only, no chat completion billed"]
    if loopback:
        expect.append("models listed from loopback; no external request")
    elif provider == "openrouter":
        expect.append("every planned id listed with all pricing fields zero")
    elif provider == "nvidia":
        expect.append("pinned ids listed; a 429 rate limit is acceptable "
                      "£0 evidence, a billing prompt is not")
    elif provider == "gemini":
        expect.append("ids listed only; pricing is unverified, so listing "
                      "alone is not £0 proof")
    elif catalogue is not None:
        expect.append("planned free ids listed in the catalogue")
    else:
        expect.append("response lists only the planned free model ids; "
                      "any price/billing field must be zero/absent")
    return expect


def _tier(*, loopback, anonymous, pinned, catalogue, official) -> int:
    if loopback:
        return 0
    if anonymous and pinned:
        return 1
    if catalogue is not None and catalogue["verification"] == "price_zero":
        return 2
    if pinned:
        return 3
    if official:
        return 4
    return 5


def build_plan(cfg, env=None, present_env=None) -> dict:
    """Build the offline probe plan for a config dict.  Pure: no network,
    no file or environment reads, no credential values in the result."""
    if not isinstance(cfg, dict):
        raise ValueError("cfg must be a table")
    providers = cfg.get("providers", {})
    if not isinstance(providers, dict):
        raise ValueError("providers must be a table")
    present = _present_names(env, present_env)

    # Reuse validate()'s own extra-endpoint table (as doctor does) so the
    # plan pins extra endpoints exactly as the router would; a refused
    # table fails closed for extra providers only, never echoing its text.
    try:
        extra = _extra_providers(cfg)
        extra_refused = False
    except ConfigError:
        extra, extra_refused = {}, True
    raw_extra = cfg.get("extra_providers")
    raw_extra_names = set(raw_extra) if isinstance(raw_extra, dict) else set()
    allowed_endpoints = {**OFFICIAL, **extra}

    # Secgate routes from present *names* only: dummy placeholders, so a
    # real key value never enters this module's output (or secgate's).
    secgate_models = {}
    for provider, model in secgate.attempts(
            {name: "present" for name in present}):
        secgate_models.setdefault(provider, []).append(model)

    steps, excluded = [], []

    def exclude(provider, reason, model=None):
        excluded.append({"provider": _shown_provider(provider),
                         "model": model, "reason": reason})

    names = sorted(providers, key=lambda n: str(n))
    if len(names) > _MAX_PROVIDERS:
        exclude("<invalid-provider>",
                f"provider table truncated at {_MAX_PROVIDERS} entries")
        names = names[:_MAX_PROVIDERS]

    for name in names:
        spec = providers[name]
        if isinstance(name, str) and name in PAID_PROVIDERS:
            exclude(name, "paid provider refused by the hard free allowlist "
                          "(config.PAID_PROVIDERS); never probe")
            continue
        if not isinstance(name, str) or not _SAFE_PROVIDER.fullmatch(name) \
                or not provider_allowed(name, extra=extra):
            if extra_refused and name in raw_extra_names:
                exclude(name, "extra_providers table refused by config "
                              "validation; endpoint not verified")
            else:
                exclude(name, "unknown provider: not an official endpoint "
                              "and not declared in [extra_providers]")
            continue
        if not isinstance(spec, dict):
            exclude(name, "provider stanza must be a table")
            continue
        enabled = spec.get("enabled", True)
        if not isinstance(enabled, bool):
            exclude(name, "provider enabled flag must be boolean")
            continue
        if not enabled:
            exclude(name, "provider disabled in config; not probed")
            continue
        base_url = spec.get("base_url")
        if not isinstance(base_url, str) \
                or base_url.rstrip("/") != allowed_endpoints[name]:
            # Never echo the configured URL: it may carry a credential.
            exclude(name, "base_url is not the verified endpoint for this "
                          "provider; refusing to plan a probe to it")
            continue
        base_url = allowed_endpoints[name]
        anonymous = spec.get("anonymous", False)
        if not isinstance(anonymous, bool):
            exclude(name, "provider anonymous flag must be boolean")
            continue
        required = []
        if anonymous:
            if "api_key_env" in spec:
                exclude(name, "anonymous provider must not set api_key_env")
                continue
        else:
            key_env = spec.get("api_key_env")
            if not isinstance(key_env, str) \
                    or not ENV_NAME.fullmatch(key_env):
                exclude(name, "api_key_env must name one environment "
                              "variable (name only, never a value)")
                continue
            required.append(key_env)
        if name == "cloudflare":
            account_env = spec.get("account_id_env")
            if not isinstance(account_env, str) \
                    or not ENV_NAME.fullmatch(account_env):
                exclude(name, "account_id_env must name one environment "
                              "variable (name only, never a value)")
                continue
            required.append(account_env)
        # The planned probe for a freewatch-watched provider IS its
        # catalogue GET, which freewatch authenticates with a fixed env
        # name; that name is required for the probe even when the provider
        # stanza names a custom key variable, or "ready" would lie.
        source = freewatch.SOURCES.get(name)
        if source is not None and source["key_env"]:
            required.append(source["key_env"])
        required = list(dict.fromkeys(required))

        raw_models = spec.get("models", [])
        if not isinstance(raw_models, list):
            exclude(name, "provider models must be a list")
            continue
        if len(raw_models) > _MAX_MODELS:
            exclude(name, f"model list truncated at {_MAX_MODELS} entries")
            raw_models = raw_models[:_MAX_MODELS]
        models, training = [], []
        for model in raw_models:
            if not isinstance(model, dict):
                exclude(name, "model entry must be a table",
                        model="<invalid-model>")
                continue
            mid = model.get("id")
            model_enabled = model.get("enabled", True)
            if not isinstance(model_enabled, bool):
                exclude(name, "model enabled flag must be boolean",
                        model=_shown_model(mid))
                continue
            if not model_enabled:
                exclude(name, "model disabled in config; not probed",
                        model=_shown_model(mid))
                continue
            try:
                check_free(name, model, extra=extra)
            except ConfigError:
                # Generic reason: check_free's message echoes the model id.
                exclude(name, "model refused by config.check_free: not an "
                              "allowlisted free model id",
                        model=_shown_model(mid))
                continue
            if mid in models:
                continue
            models.append(mid)
            if model.get("training") is True or mid in TRAINING_MODELS.get(
                    name, frozenset()):
                training.append(mid)
        if not models:
            exclude(name, "no eligible free models; nothing to probe")
            continue

        catalogue = None
        if source is not None:
            catalogue = {"source": name, "url": source["url"],
                         "verification": source["free"],
                         "key_env": source["key_env"],
                         "auth": source["auth"]}
        pinned = name in FREE_IDS
        loopback = _is_loopback(base_url)
        neurons = spec.get("neurons_daily")
        neurons_daily = neurons if isinstance(neurons, int) \
            and not isinstance(neurons, bool) and neurons >= 0 else None
        missing = [n for n in required if n not in present]
        probe_url = catalogue["url"] if catalogue else base_url + "/models"
        step = {
            "provider": name,
            "base_url": base_url,
            "models": models,
            "training_models": training,
            "auth": "anonymous" if anonymous else "api_key",
            "required_env": required,
            "present_env": [n for n in required if n in present],
            "missing_env": missing,
            "ready": not missing,
            "evidence": _evidence(
                name, official=name in OFFICIAL, pinned=pinned,
                catalogue=catalogue, loopback=loopback,
                neurons_daily=neurons_daily),
            "catalogue": catalogue,
            "secgate_models": secgate_models.get(name, []),
            "probe": {
                "method": "GET",
                "url": probe_url,
                # Which env var (name only) authenticates this GET, and how.
                "auth_env": (catalogue["key_env"] if catalogue
                             else (required[0] if required and not anonymous
                                   else None)),
                "auth": ((catalogue["auth"] or "none") if catalogue
                         else ("bearer" if required and not anonymous
                               else "none")),
                "max_requests": 1,
                "expect": _expect(name, catalogue, loopback),
                "never": "no chat completion, no prompt, no credential "
                         "value in output",
            },
            "_tier": _tier(loopback=loopback, anonymous=anonymous,
                           pinned=pinned, catalogue=catalogue,
                           official=name in OFFICIAL),
        }
        for key in ("rpm", "daily"):
            value = spec.get(key)
            if isinstance(value, int) and not isinstance(value, bool) \
                    and value >= 0:
                step[key] = value
        steps.append(step)

    steps.sort(key=lambda s: (not s["ready"], s["_tier"],
                              len(s["required_env"]), s["provider"]))
    for index, step in enumerate(steps, 1):
        step["order"] = index
        del step["_tier"]
    excluded.sort(key=lambda e: (e["provider"], e["model"] or "",
                                 e["reason"]))
    ready = sum(1 for s in steps if s["ready"])
    return {
        "schema": SCHEMA,
        "network_calls": False,
        "spend_gbp": 0,
        "probe_order": steps,
        "excluded": excluded,
        "summary": {"probeable": len(steps), "ready": ready,
                    "blocked_missing_env": len(steps) - ready,
                    "excluded": len(excluded)},
    }


# Alias matching the module's purpose for callers that prefer the noun.
probe_plan = build_plan


def render_plan(plan: dict) -> str:
    """Plain-text rendering of build_plan(); names and evidence only."""
    summary = plan["summary"]
    lines = [
        f"endpoint-probe plan  schema={plan['schema']}  £0  "
        f"network_calls={str(plan['network_calls']).lower()}  "
        f"probeable={summary['probeable']} ready={summary['ready']} "
        f"blocked_missing_env={summary['blocked_missing_env']} "
        f"excluded={summary['excluded']}",
    ]
    for step in plan["probe_order"]:
        state = "ready" if step["ready"] else "blocked"
        lines.append(
            f"{step['order']}. {step['provider']} [{state}] "
            f"{step['base_url']} auth={step['auth']} "
            f"models={','.join(step['models'])}")
        if step["required_env"]:
            lines.append(f"   required env: {', '.join(step['required_env'])}")
        if step["missing_env"]:
            lines.append(f"   missing env: {', '.join(step['missing_env'])}")
        if step["training_models"]:
            lines.append("   training models (catalogue GET only, never "
                         f"send prompt data): "
                         f"{', '.join(step['training_models'])}")
        lines.append(f"   £0 evidence: {step['evidence']}")
        lines.append(f"   probe: {step['probe']['method']} "
                     f"{step['probe']['url']} "
                     f"(max {step['probe']['max_requests']} request; "
                     f"{step['probe']['never']})")
        for expected in step["probe"]["expect"]:
            lines.append(f"   expect: {expected}")
        if step["secgate_models"]:
            lines.append(f"   secgate routes: "
                         f"{', '.join(step['secgate_models'])}")
    if plan["excluded"]:
        lines.append("excluded:")
        for entry in plan["excluded"]:
            label = entry["provider"]
            if entry["model"]:
                label += f"/{entry['model']}"
            lines.append(f"  - {label}: {entry['reason']}")
    return "\n".join(lines) + "\n"
