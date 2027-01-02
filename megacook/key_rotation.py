"""Offline free-key rotation plan.

Composes three existing pieces into the one thing none of them does --
planning the replacement of a compromised, expired or ageing provider key:

* ``freekeys`` -- the official provider guide: env-var *names*, signup
  labels/URLs (validated by ``freekeys.validate_guide``);
* ``config`` -- the £0 proof: ``provider_allowed`` / ``PAID_PROVIDERS`` and
  ``check_free`` over every configured model of a planned provider;
* ``secgate`` -- which providers carry the security gate
  (``secgate.attempts``), so those rotate last and one at a time, never
  leaving the gate without a route.

The plan is a pure function of names and presence.  It sends nothing,
changes nothing, makes no network call and never holds a key value:
callers pass either the set of env-var names that are present or an env
mapping whose values are inspected only for emptiness and never copied,
stored or echoed.  Error messages never echo caller input, which may
itself be a planted secret.

Rotation order: enabled providers that do not carry secgate first, then
enabled secgate carriers, then disabled providers whose key is still
present (a stale credential is still a credential).  Providers with no
key present are provisioning, not rotation, and get no order slot.
OpenCode Go is a flat subscription, not zero-cost, so it is listed as
excluded and never enters a £0 rotation order.  Cohere's trial terms
allow one key only: its step says replace a compromised/expired key,
never rotate to circumvent limits.
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from . import freekeys, secgate
from .config import OFFICIAL, PAID_PROVIDERS, check_free, provider_allowed

# In the freekeys guide (it is an OFFICIAL endpoint) but a paid flat
# subscription: rotating it can never be part of a £0 plan.
NOT_FREE_PROVIDERS = frozenset({"opencode-go"})

STATUSES = ("rotate", "rotate-partial", "provision-missing-key",
            "excluded-not-free")
_EXTRA_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
EXCLUDED_REASONS = (
    "paid provider, disabled; never enable or rotate under £0",
    "keyless provider; no key to rotate",
)

VERIFICATION_STEPS = (
    "Rotate one provider at a time, in the order above; finish and verify "
    "each before starting the next.",
    "After each swap run `megacook doctor` (read-only): it must show the "
    "env-var name present and the £0 verdict still READY.",
    "Send one request through a free model of the rotated provider and "
    "confirm it succeeds before revoking the old key.",
    "Keep at least one secgate route (groq / nvidia / cloudflare) "
    "configured throughout; with no route the secgate fails closed and "
    "blocks checkpoints.",
    "Confirm no billing or payment method was added at the provider and "
    "the account is still on its free tier; if a paid plan was required, "
    "stop -- that provider leaves the £0 plan.",
)


@dataclass(frozen=True)
class ProviderRotation:
    provider: str
    order: int | None            # 1-based rotation slot, None = not rotated
    status: str                  # one of STATUSES
    enabled: bool | None         # None when no config was supplied
    key_env: str                 # env-var NAME only, never a value
    account_env: str             # second NAME (cloudflare), "" if none
    present_env: tuple[str, ...]
    missing_env: tuple[str, ...]
    free_only: bool
    secgate_route: bool          # currently carries a secgate route
    sole_secgate_route: bool     # the only secgate route right now
    signup: str
    label: str
    steps: tuple[str, ...] = field(repr=False)

    def to_dict(self) -> dict:
        freekeys.validate_guide()
        _validate_entry(self, {i.provider: i for i in freekeys.guide()})
        return {
            "provider": self.provider, "order": self.order,
            "status": self.status, "enabled": self.enabled,
            "key_env": self.key_env, "account_env": self.account_env,
            "present_env": list(self.present_env),
            "missing_env": list(self.missing_env),
            "free_only": self.free_only,
            "secgate_route": self.secgate_route,
            "sole_secgate_route": self.sole_secgate_route,
            "signup": self.signup, "label": self.label,
            "steps": list(_steps_for(self)),
        }


@dataclass(frozen=True)
class RotationPlan:
    entries: tuple[ProviderRotation, ...]
    rotation_order: tuple[str, ...]
    free_only_confirmed: bool
    secgate_routes: tuple[str, ...]
    excluded: tuple[tuple[str, str], ...] = ()   # (provider, reason)
    not_configured: tuple[str, ...] = ()         # guide providers absent from cfg
    verification_steps: tuple[str, ...] = VERIFICATION_STEPS

    def to_dict(self) -> dict:
        _validate_plan(self)
        return {
            "object": "megacook.key_rotation_plan",
            "rotation_order": list(self.rotation_order),
            "free_only_confirmed": self.free_only_confirmed,
            "secgate_routes": list(self.secgate_routes),
            "entries": [e.to_dict() for e in self.entries],
            "excluded": [{"provider": p, "reason": r}
                         for p, r in self.excluded],
            "not_configured": list(self.not_configured),
            "verification_steps": list(VERIFICATION_STEPS),
            "sends_nothing": True, "changes_nothing": True,
        }


def _steps_for(entry: ProviderRotation) -> tuple[str, ...]:
    """Regenerate steps from validated fields only.

    Rendering and ``to_dict`` use this rather than trusting stored step
    text, so a forged plan cannot smuggle a secret into the output.
    Callers must validate ``entry`` first (see ``_validate_entry``).
    """
    env = entry.key_env
    if entry.status == "excluded-not-free":
        return (f"Do not rotate {entry.provider} under a £0 plan: "
                f"{entry.label}. No rotation step is planned; leave it "
                "disabled for strict £0.",)
    steps = []
    if entry.status == "provision-missing-key":
        steps.append(
            f"No {env} is present, so there is nothing to rotate: create a "
            f"free key at {entry.signup} ({entry.label}) and do not enable "
            "billing or add a payment method.")
    else:
        steps.append(
            f"Create the replacement free key at {entry.signup} "
            f"({entry.label}); do not enable billing, add a payment method "
            "or accept a paid plan -- £0/free tier only.")
    if entry.provider == "cohere":
        steps.append(
            "Cohere trial terms allow one key only: replace a compromised "
            "or expired key, never rotate keys to circumvent rate or "
            "monthly limits.")
    if entry.account_env:
        if entry.account_env in entry.missing_env:
            steps.append(
                f"{entry.account_env} is missing: set it (an account "
                "identifier, not a secret) before verification, or the "
                "provider cannot route.")
        else:
            steps.append(
                f"Keep {entry.account_env} as it is: the account identifier "
                "does not rotate with the token.")
    steps.append(
        f"Store the new value under {env} in ~/.config/megacook/env (or "
        "the MEGACOOK_ENV_FILE file / exported env var). Never paste the "
        "value into chat, a commit, a log or a ticket.")
    steps.append(
        "Restart the router and autoscaler so the new key is loaded "
        "(systemctl --user restart megacook-router megacook-autoscaler); "
        "keep the old key valid until verification passes.")
    verify = (f"Verify: `megacook doctor` shows {env} present with the £0 "
              f"verdict READY, and one request through a free "
              f"{entry.provider} model succeeds.")
    if entry.sole_secgate_route:
        verify += (" This is the sole secgate route: if the old key is "
                   "revoked before the replacement verifies, the secgate "
                   "has no route and blocks checkpoints (fails closed).")
    elif entry.secgate_route:
        verify += " Confirm a secgate route is still configured afterwards."
    steps.append(verify)
    if entry.status != "provision-missing-key":
        steps.append(
            "Only after verification, revoke/delete the old key at the "
            "provider. If verification fails, restore the previous value, "
            "restart, stop, and do not revoke the old key.")
    steps.append(
        "Confirm £0: the account is still on the free tier with no billing "
        "enabled, and every configured model remains on the free allowlist.")
    return tuple(steps)


def _validate_entry(entry: ProviderRotation,
                    guide: dict[str, freekeys.FreeKeyGuide]) -> None:
    """Fail closed (generic message, no echo) on a forged/malformed entry."""
    item = guide.get(entry.provider) if isinstance(entry.provider, str) else None
    if item is None or entry.key_env != item.env \
            or entry.account_env != item.account_env \
            or entry.signup != item.signup or entry.label != item.label \
            or entry.status not in STATUSES \
            or entry.free_only is not (entry.provider not in NOT_FREE_PROVIDERS) \
            or not isinstance(entry.enabled, (bool, type(None))) \
            or not isinstance(entry.secgate_route, bool) \
            or not isinstance(entry.sole_secgate_route, bool) \
            or (entry.order is not None
                and (isinstance(entry.order, bool)
                     or not isinstance(entry.order, int) or entry.order < 1)) \
            or (entry.status in ("rotate", "rotate-partial")) \
            is not (entry.order is not None):
        raise ValueError("invalid key rotation plan entry")
    names = (item.env,) + ((item.account_env,) if item.account_env else ())
    if not isinstance(entry.present_env, tuple) \
            or not isinstance(entry.missing_env, tuple) \
            or sorted(entry.present_env + entry.missing_env) != sorted(names):
        raise ValueError("invalid key rotation plan entry")


def _validate_plan(plan) -> None:
    """Fail closed on a forged plan; no field is echoed in the error."""
    if not isinstance(plan, RotationPlan):
        raise ValueError("not a key rotation plan")
    freekeys.validate_guide()
    guide = {item.provider: item for item in freekeys.guide()}
    if not isinstance(plan.entries, tuple) or not plan.entries:
        raise ValueError("invalid key rotation plan")
    for entry in plan.entries:
        if not isinstance(entry, ProviderRotation):
            raise ValueError("invalid key rotation plan")
        _validate_entry(entry, guide)
    providers = [e.provider for e in plan.entries]
    if len(set(providers)) != len(providers):
        raise ValueError("invalid key rotation plan")
    ordered = [e.provider for e in plan.entries if e.order is not None]
    if tuple(plan.rotation_order) != tuple(ordered) \
            or [e.order for e in plan.entries if e.order is not None] \
            != list(range(1, len(ordered) + 1)):
        raise ValueError("invalid key rotation plan")
    if not isinstance(plan.free_only_confirmed, bool) \
            or (plan.free_only_confirmed and not ordered) \
            or (plan.free_only_confirmed and any(
                not e.free_only for e in plan.entries if e.order is not None)):
        raise ValueError("invalid key rotation plan")
    if not isinstance(plan.secgate_routes, tuple) \
            or any(r not in guide for r in plan.secgate_routes) \
            or len(set(plan.secgate_routes)) != len(plan.secgate_routes):
        raise ValueError("invalid key rotation plan")
    if not isinstance(plan.excluded, tuple) or any(
            not isinstance(pair, tuple) or len(pair) != 2
            or not isinstance(pair[0], str)
            or not _EXTRA_NAME_RE.fullmatch(pair[0])
            or pair[1] not in EXCLUDED_REASONS
            for pair in plan.excluded):
        raise ValueError("invalid key rotation plan")
    if not isinstance(plan.not_configured, tuple) \
            or any(n not in guide for n in plan.not_configured):
        raise ValueError("invalid key rotation plan")


def _present_names(present, guide_names: tuple[str, ...]) -> set[str]:
    """Resolve presence to a set of guide env-var NAMES. Values never kept."""
    if present is None:
        # Process environment, presence/emptiness only.
        return {n for n in guide_names if os.environ.get(n, "").strip()}
    if isinstance(present, Mapping):
        out = set()
        for name in guide_names:  # unrelated vars are never even read
            value = present.get(name)
            if value is None or value is False:
                continue
            if value is True:
                out.add(name)
            elif isinstance(value, str):
                if value.strip():
                    out.add(name)
            else:
                raise ValueError(
                    "env mapping values must be strings (presence only)")
        return out
    if isinstance(present, (str, bytes)) or not isinstance(present, Iterable):
        raise ValueError("present must be an env mapping or env-var names")
    out = set()
    for name in present:
        if not isinstance(name, str) or name not in guide_names:
            # Unknown/invalid name: a typo would silently report a key
            # missing, and the input may be a secret -- fail, never echo.
            raise ValueError("present names must be known key env-var names")
        out.add(name)
    return out


def _selection(providers, guide: dict) -> list[str] | None:
    if providers is None:
        return None
    if isinstance(providers, (str, bytes)) \
            or not isinstance(providers, Iterable):
        raise ValueError("providers must be an iterable of provider names")
    chosen = list(providers)
    if not chosen:
        raise ValueError("providers selection is empty")
    for name in chosen:
        if not isinstance(name, str) or name not in guide:
            raise ValueError("unknown provider in selection")
    if len(set(chosen)) != len(chosen):
        raise ValueError("duplicate provider in selection")
    return chosen


def _cfg_providers(cfg) -> dict:
    if not isinstance(cfg, dict):
        raise ValueError("cfg must be a config table")
    providers = cfg.get("providers")
    if not isinstance(providers, dict) or not providers:
        raise ValueError("cfg has no providers table")
    return providers


def _check_stanza(name: str, stanza, item: freekeys.FreeKeyGuide) -> bool:
    """Validate one guide provider's stanza; return its enabled flag.

    Any drift -- a different env-var name than the guide, a non-official
    endpoint, a model ``check_free`` refuses -- fails closed with a
    generic message instead of producing a plan that rotates the wrong
    variable or claims £0 for a paid model.
    """
    if not isinstance(stanza, dict):
        raise ValueError(f"{name}: provider stanza must be a table")
    enabled = stanza.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"{name}: enabled must be boolean")
    if "anonymous" in stanza and stanza["anonymous"] is not False:
        raise ValueError(f"{name}: guide provider must not be anonymous")
    if stanza.get("api_key_env") != item.env:
        raise ValueError(f"{name}: api_key_env does not match the guide")
    account = stanza.get("account_id_env", "")
    if account != item.account_env:
        raise ValueError(f"{name}: account_id_env does not match the guide")
    base = stanza.get("base_url")
    if base is not None and (not isinstance(base, str)
                             or base.rstrip("/") != OFFICIAL[name]):
        raise ValueError(f"{name}: base_url is not the verified endpoint")
    models = stanza.get("models", [])
    if not isinstance(models, list) \
            or any(not isinstance(m, dict) for m in models):
        raise ValueError(f"{name}: models must be a list of tables")
    for model in models:
        try:
            check_free(name, model)
        except Exception:
            raise ValueError(
                f"{name}: a configured model is not on the free allowlist"
            ) from None
    return enabled


def build_rotation_plan(cfg=None, *, present=None,
                        providers=None) -> RotationPlan:
    """Build the offline rotation plan. Sends and changes nothing.

    ``cfg`` is a config table (e.g. ``config.validate(...)`` output) or
    None for a guide-only plan.  ``present`` is None (process-env
    presence), an env mapping (values checked for emptiness only), or an
    iterable of present env-var names.  ``providers`` optionally restricts
    the plan to named guide providers; a selected provider missing from
    ``cfg``, an unknown provider, or any £0 drift fails closed.
    """
    freekeys.validate_guide()
    guide_items = freekeys.guide()
    guide = {item.provider: item for item in guide_items}
    chosen = _selection(providers, guide)
    present_set = _present_names(present, freekeys.env_var_names())

    # Which providers currently carry a secgate route, via secgate's own
    # preference logic fed presence placeholders (never real values).
    placeholder = {name: "present" for name in present_set}
    secgate_routes = tuple(dict.fromkeys(
        provider for provider, _model in secgate.attempts(placeholder)))

    excluded: list[tuple[str, str]] = []
    not_configured: tuple[str, ...] = ()
    enabled_by: dict[str, bool | None] = {}
    if cfg is None:
        planned = chosen if chosen is not None else [i.provider for i in guide_items]
        enabled_by = {name: None for name in planned}
    else:
        stanzas = _cfg_providers(cfg)
        for name, stanza in stanzas.items():
            if name in guide:
                continue
            if not isinstance(name, str) or not _EXTRA_NAME_RE.fullmatch(name):
                raise ValueError("cfg contains an invalid provider name")
            if not isinstance(stanza, dict):
                raise ValueError("cfg provider stanza must be a table")
            if name in PAID_PROVIDERS:
                if stanza.get("enabled", True):
                    raise ValueError(
                        "cfg enables a paid provider; no £0 plan is possible")
                excluded.append((name, EXCLUDED_REASONS[0]))
            elif stanza.get("anonymous") is True \
                    and "api_key_env" not in stanza:
                excluded.append((name, EXCLUDED_REASONS[1]))
            else:
                raise ValueError(
                    "cfg contains a provider with no guide key entry; "
                    "refusing to guess how its key rotates")
        if chosen is not None:
            for name in chosen:
                if name not in stanzas:
                    raise ValueError(
                        "selected provider is missing from cfg")
            planned = chosen
        else:
            planned = [i.provider for i in guide_items if i.provider in stanzas]
            not_configured = tuple(
                i.provider for i in guide_items if i.provider not in stanzas)
            if not planned:
                raise ValueError("cfg configures no guide provider")
        for name in planned:
            enabled_by[name] = _check_stanza(name, stanzas[name], guide[name])

    # Tier: enabled/unknown non-secgate, then enabled/unknown secgate
    # carriers, then disabled. Guide order breaks ties.
    guide_index = {item.provider: i for i, item in enumerate(guide_items)}

    def tier(name: str) -> int:
        if enabled_by[name] is False:
            return 2
        return 1 if name in secgate_routes else 0

    entries: list[ProviderRotation] = []
    order = 0
    for name in sorted(planned, key=lambda n: (tier(n), guide_index[n])):
        item = guide[name]
        names = (item.env,) + ((item.account_env,) if item.account_env else ())
        present_env = tuple(n for n in names if n in present_set)
        missing_env = tuple(n for n in names if n not in present_set)
        free_only = name not in NOT_FREE_PROVIDERS \
            and provider_allowed(name) and name not in PAID_PROVIDERS
        if not free_only:
            status, slot = "excluded-not-free", None
        elif item.env not in present_set:
            status, slot = "provision-missing-key", None
        else:
            status = "rotate-partial" if missing_env else "rotate"
            order += 1
            slot = order
        entry = ProviderRotation(
            provider=name, order=slot, status=status,
            enabled=enabled_by[name], key_env=item.env,
            account_env=item.account_env, present_env=present_env,
            missing_env=missing_env, free_only=free_only,
            secgate_route=name in secgate_routes,
            sole_secgate_route=secgate_routes == (name,),
            signup=item.signup, label=item.label, steps=())
        entries.append(ProviderRotation(
            **{**entry.__dict__, "steps": _steps_for(entry)}))

    rotation_order = tuple(e.provider for e in entries if e.order is not None)
    # £0 is confirmed only for a non-empty order whose every provider is
    # free-only and passed the config checks above; an empty order or a
    # subscription-only selection confirms nothing.
    free_confirmed = bool(rotation_order) and all(
        e.free_only for e in entries if e.order is not None)
    return RotationPlan(
        entries=tuple(entries), rotation_order=rotation_order,
        free_only_confirmed=free_confirmed, secgate_routes=secgate_routes,
        excluded=tuple(excluded), not_configured=not_configured)


def render_rotation_plan(plan: RotationPlan) -> str:
    """Plain-text plan: env-var names and steps only, never a value."""
    _validate_plan(plan)
    lines = ["Free-key rotation plan (offline; sends nothing, changes nothing)",
             "£0/free-only confirmed: "
             + ("yes" if plan.free_only_confirmed and plan.rotation_order
                else "no"),
             "Rotation order: "
             + (", ".join(plan.rotation_order) or "(nothing to rotate)"),
             "Secgate routes now: "
             + (", ".join(plan.secgate_routes) or "(none -- gate blocks)")]
    for entry in plan.entries:
        slot = f"{entry.order}. " if entry.order is not None else "- "
        state = "enabled" if entry.enabled else \
            "disabled" if entry.enabled is False else "enabled unknown"
        lines.append(
            f"{slot}{entry.provider} [{entry.status}, {state}] "
            f"present: {', '.join(entry.present_env) or 'none'}; "
            f"missing: {', '.join(entry.missing_env) or 'none'}")
        lines.extend(f"   - {step}" for step in _steps_for(entry))
    for provider, reason in plan.excluded:
        lines.append(f"- {provider} [excluded] {reason}")
    if plan.not_configured:
        lines.append("Not configured (no stanza, not planned): "
                     + ", ".join(plan.not_configured))
    lines.append("Verification:")
    lines.extend(f"  - {step}" for step in VERIFICATION_STEPS)
    return "\n".join(lines)
