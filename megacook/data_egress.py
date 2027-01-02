"""Offline data-egress map: every configured outbound destination, and what
class of data may go there.

This module is a *map and verdict*, not a sender. It composes the existing
gates -- ``config.validate`` (free allowlist, verified endpoints,
private-provider rules), ``privacy`` classification, ``hooks.secret_names``,
``secgate.attempts``, ``freewatch.SOURCES`` and ``sendguard`` address
normalisation -- and answers, without sending or spawning anything:

- which destinations are configured (providers incl. extra/local lanes,
  secgate routes, freewatch catalogues, heartbeat peer, alert/heartbeat
  hooks, autoscaler adapter, opencode workers, sendguard owner mailbox);
- which data class each may receive;
- whether a given (destination, class) pair is allowed.

Data classes:

- ``public`` / ``public_labelled``: non-private payloads; the labelled form
  additionally passes ``privacy.training_data_ok`` (labelled code/technical/
  public_doc, no personal markers, no credential/ID/bank/health shapes) and
  is the only class ``no_personal_context`` / training lanes may take.
- ``private``: raw private payload. Blocked from *every* destination.
- ``private_redacted``: the masked payload of a private request (what the
  router actually sends after redaction). Only ``security.private_providers``
  may take it.
- ``local_only``: ``privacy.local_only_private`` payloads (health/benefits
  documents, private markers, non-text parts). Blocked from every
  destination, even redacted -- deliberately stricter than the router,
  which would send the masked form to a private provider.
- ``operational``: counts, status and alert metadata; no prompt/personal
  content. ``checkpoint_artifact``: secgate review text (scrubbed first).
  ``owner_message``: a sendguard-vetted message to the owner mailbox only.
- ``credential``: a secret value. Never a payload class: credentials travel
  only as the auth header to their own destination, so verdicts block it
  everywhere. This map lists env-var *names* only and never reads a secret
  value, a hook command, or the owner address into its output.

Unknown destinations and unknown classes are blocked. A disabled
destination is blocked. An active kill switch blocks everything. Corrupt
config raises :class:`EgressError` and yields no map at all (fail closed:
a partial map that silently omitted a destination would be worse than
none). ``env_names`` is the set of env-var names known to be present;
when it is not supplied, keyed routes that cannot be proven configured
(secgate, keyed freewatch catalogues, owner mailbox by env) are reported
disabled rather than probed from the process environment.
"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from . import secgate
from .config import PAID_PROVIDERS, ConfigError, validate
from .hooks import secret_names
from .local_models import local_providers
from .privacy import (
    content_private,
    kill_switch_on,
    local_only_private,
    tagged_private,
    training_data_ok,
)
from .sendguard import SendGuardError, normalize_address

DATA_CLASSES = (
    "public", "public_labelled", "private", "private_redacted",
    "local_only", "operational", "checkpoint_artifact", "owner_message",
    "credential",
)
_NEVER_EGRESS = ("private", "local_only", "credential")
_ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]*")
_MAX_DESTINATIONS = 512
_MAX_MODELS = 256
_MAX_ENV_NAMES = 256
_MAX_TEXT = 256

# secgate routes are hardcoded in secgate._message; the env names that gate
# each route come from secgate.attempts. Endpoint hosts are listed without
# the Cloudflare account id (that value never enters the map).
_SECGATE = {
    "groq": ("https://api.groq.com/openai/v1/chat/completions",
             ("GROQ_API_KEY",)),
    "nvidia": ("https://integrate.api.nvidia.com/v1/chat/completions",
               ("NVIDIA_API_KEY",)),
    "cloudflare": ("https://api.cloudflare.com/client/v4/accounts/"
                   "{account_id}/ai/run/{model}",
                   ("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID")),
}


class EgressError(ValueError):
    """Config is corrupt or unmappable; no egress map is produced."""


@dataclass(frozen=True)
class Destination:
    id: str
    kind: str
    endpoint: str
    enabled: bool
    leaves_machine: bool
    allowed_classes: tuple = ()
    env_names: tuple = ()
    models: tuple = ()
    restrictions: tuple = ()

    def to_dict(self) -> dict:
        return {
            "id": self.id, "kind": self.kind, "endpoint": self.endpoint,
            "enabled": self.enabled, "leaves_machine": self.leaves_machine,
            "allowed_classes": list(self.allowed_classes),
            "env_names": list(self.env_names), "models": list(self.models),
            "restrictions": list(self.restrictions),
        }


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    destination_id: object
    data_class: object
    reasons: tuple = ()

    def __bool__(self) -> bool:
        return self.allowed

    def to_dict(self) -> dict:
        return {"allowed": self.allowed,
                "destination_id": self.destination_id,
                "data_class": self.data_class,
                "reasons": list(self.reasons)}


@dataclass(frozen=True)
class EgressMap:
    destinations: tuple
    kill_switch_active: bool
    secret_env_names: tuple = ()
    _cfg: dict = field(default_factory=dict, repr=False, compare=False)

    def ids(self) -> tuple:
        return tuple(d.id for d in self.destinations)

    def get(self, destination_id):
        if not isinstance(destination_id, str):
            return None
        for dest in self.destinations:
            if dest.id == destination_id:
                return dest
        return None

    def to_dict(self) -> dict:
        return {
            "kill_switch_active": self.kill_switch_active,
            "secret_env_names": list(self.secret_env_names),
            "destinations": [d.to_dict() for d in self.destinations],
        }

    def verdict(self, destination_id, data_class) -> Verdict:
        """Fail-closed verdict for one (destination, data class) pair."""
        def blocked(reason):
            return Verdict(False, destination_id, data_class, (reason,))

        if data_class not in DATA_CLASSES:
            return blocked(f"unknown data class {data_class!r}; blocked")
        if data_class in _NEVER_EGRESS:
            return blocked(
                f"{data_class} data never egresses to any destination")
        dest = self.get(destination_id)
        if dest is None:
            return blocked(f"unknown destination {destination_id!r}; blocked")
        if self.kill_switch_active:
            return blocked("kill switch is active; all egress refused")
        if not dest.enabled:
            return blocked(f"destination {dest.id} is not enabled")
        if dest.kind in ("provider", "secgate", "opencode_worker") \
                and not dest.models:
            return blocked(f"destination {dest.id} has no enabled model")
        if data_class not in dest.allowed_classes:
            return blocked(
                f"{dest.id} may not receive {data_class} data "
                f"(allowed: {', '.join(dest.allowed_classes) or 'none'})")
        return Verdict(True, destination_id, data_class,
                       (f"{dest.id} may receive {data_class} data",))

    def check_payload(self, destination_id, body, headers=None,
                      redacted=False) -> Verdict:
        """Classify a chat payload with ``privacy`` and verdict it.

        ``redacted=True`` asserts the payload that would be sent is the
        masked form; it only downgrades ``private`` to
        ``private_redacted``. ``local_only`` stays blocked either way.
        A malformed payload is blocked, never raised through.
        """
        try:
            data_class = classify_payload(self._cfg, body, headers)
        except EgressError as e:
            return Verdict(False, destination_id, "unclassifiable",
                           (f"payload cannot be classified ({e}); blocked",))
        if data_class == "private" and redacted is True:
            data_class = "private_redacted"
        return self.verdict(destination_id, data_class)


def classify_payload(cfg, body, headers=None) -> str:
    """Data class of a chat payload, composing the ``privacy`` gates."""
    if not isinstance(cfg, dict):
        raise EgressError("config must be a table")
    sec = cfg.get("security")
    if sec is not None and not isinstance(sec, dict):
        raise EgressError("security must be a table")
    if not isinstance(body, dict):
        raise EgressError("payload must be a JSON object")
    try:
        if local_only_private(body, cfg):
            return "local_only"
        if tagged_private(body, headers) or content_private(body, cfg):
            return "private"
        if training_data_ok(body, headers, cfg, "public"):
            return "public_labelled"
    except EgressError:
        raise
    except Exception as e:  # bad regex in config, unreadable denylist, ...
        raise EgressError(f"privacy classification failed: {e}") from e
    return "public"


def _env_names(env_names):
    """Validated set of present env-var names, or None if not supplied."""
    if env_names is None:
        return None
    if isinstance(env_names, (str, bytes)) or not hasattr(env_names, "__iter__"):
        raise EgressError("env_names must be an iterable of env-var names")
    names = list(env_names)
    if len(names) > _MAX_ENV_NAMES:
        raise EgressError("too many env-var names")
    for name in names:
        if not isinstance(name, str) or not _ENV_NAME.fullmatch(name):
            raise EgressError(f"invalid env-var name {name!r}")
    return frozenset(names)


def _safe_url(url, where):
    """Scheme://host[:port]/path only: credentials, query and fragment --
    which may carry tokens -- never enter the map."""
    if not isinstance(url, str) or not url or len(url) > 2048 \
            or any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in url):
        raise EgressError(f"{where} must be a URL string")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise EgressError(f"{where} must be an http(s) URL with a host")
    try:
        port = parts.port
    except ValueError as e:
        raise EgressError(f"{where} has an invalid port") from e
    host = parts.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port else host
    return f"{parts.scheme}://{netloc}{parts.path}", parts.hostname


def _leaves_machine(hostname) -> bool:
    if hostname == "localhost":
        return False
    try:
        return not ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return True


def _text_list(values, where):
    if not isinstance(values, list) or len(values) > _MAX_MODELS:
        raise EgressError(f"{where} must be a list of at most {_MAX_MODELS}")
    for value in values:
        if not isinstance(value, str) or not value or len(value) > _MAX_TEXT \
                or any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
            raise EgressError(f"{where} contains an invalid entry")
    return tuple(values)


def _provider_destinations(cfg, private_providers, local_names):
    out = []
    for name in sorted(cfg["providers"]):
        spec = cfg["providers"][name]
        if name in PAID_PROVIDERS:
            # Disabled paid stanza kept for reference; never routed.
            out.append(Destination(
                id=f"provider:{name}", kind="provider",
                endpoint="(paid provider refused; endpoint withheld)",
                enabled=False, leaves_machine=True, allowed_classes=(),
                restrictions=("paid provider: refused by the free allowlist",)))
            continue
        endpoint, host = _safe_url(spec["base_url"], f"providers.{name}.base_url")
        env_names = tuple(spec[k] for k in ("api_key_env", "account_id_env")
                          if k in spec)
        for env_name in env_names:
            if not _ENV_NAME.fullmatch(env_name):
                raise EgressError(f"providers.{name} has an invalid env name")
        models = tuple(m["id"] for m in spec.get("models", [])
                       if isinstance(m, dict) and m.get("enabled", True))
        if len(models) > _MAX_MODELS or any(len(m) > _MAX_TEXT for m in models):
            raise EgressError(f"providers.{name}.models is unmappable")
        restrictions = []
        if spec.get("no_personal_context") is True:
            allowed = ("public_labelled",)
            restrictions.append(
                "no_personal_context: labelled non-personal payloads only")
        else:
            allowed = ("public", "public_labelled")
            if name in private_providers:
                allowed += ("private_redacted",)
                restrictions.append(
                    "security.private_providers: may receive the masked "
                    "payload of a private request")
        if any(isinstance(m, dict) and m.get("training") is True
               for m in spec.get("models", [])):
            restrictions.append(
                "training-enabled model(s): privacy.training_data_ok hard "
                "filter applies")
        if spec.get("allowed_classes"):
            classes = _text_list(spec["allowed_classes"],
                                 f"providers.{name}.allowed_classes")
            restrictions.append("allowed task classes: " + ", ".join(classes))
        if spec.get("anonymous") is True:
            restrictions.append("anonymous lane: no credential is sent")
        if name in local_names:
            restrictions.append("local loopback lane: does not leave the machine")
        out.append(Destination(
            id=f"provider:{name}", kind="provider", endpoint=endpoint,
            enabled=spec.get("enabled", True) is True,
            leaves_machine=_leaves_machine(host),
            allowed_classes=allowed, env_names=env_names, models=models,
            restrictions=tuple(restrictions)))
    return out


def _secgate_destinations(present):
    # Dummy values only: attempts() checks presence, and no secret value is
    # ever read. Potential routes are computed with every name present so
    # the map shows the route shape even when it is not configured.
    potential = {}
    for provider, model in secgate.attempts(
            {name: "present" for _url, names in _SECGATE.values()
             for name in names}):
        potential.setdefault(provider, []).append(model)
    active = {provider for provider, _model in secgate.attempts(
        {name: "present" for name in (present or ())})}
    out = []
    for provider in sorted(_SECGATE):
        endpoint, env_names = _SECGATE[provider]
        restrictions = [
            "checkpoint artifact text leaves the machine; scrub secrets "
            "and private data before review",
            "advisory only: the gate never acts on its verdict",
        ]
        if present is None:
            restrictions.append(
                "env presence not supplied; treated as disabled")
        out.append(Destination(
            id=f"secgate:{provider}", kind="secgate", endpoint=endpoint,
            enabled=provider in active, leaves_machine=True,
            allowed_classes=("checkpoint_artifact",), env_names=env_names,
            models=tuple(potential.get(provider, ())),
            restrictions=tuple(restrictions)))
    return out


def _freewatch_destinations(present):
    # Lazy: freewatch pulls in the opencode worker machinery, which an
    # offline map should not import until it is actually built.
    from .freewatch import SOURCES

    out = []
    for source in sorted(SOURCES):
        spec = SOURCES[source]
        if not isinstance(spec, dict):
            raise EgressError(f"freewatch source {source!r} is unmappable")
        endpoint, host = _safe_url(spec.get("url"), f"freewatch.{source}.url")
        key_env = spec.get("key_env")
        if key_env is not None and not _ENV_NAME.fullmatch(str(key_env)):
            raise EgressError(f"freewatch.{source} has an invalid env name")
        enabled = key_env is None or (present is not None and key_env in present)
        restrictions = ["catalogue fetch only; no payload is sent"]
        if key_env is not None and present is None:
            restrictions.append("env presence not supplied; treated as disabled")
        out.append(Destination(
            id=f"freewatch:{source}", kind="catalogue", endpoint=endpoint,
            enabled=enabled, leaves_machine=_leaves_machine(host),
            allowed_classes=("operational",),
            env_names=(key_env,) if key_env else (),
            restrictions=tuple(restrictions)))
    return out


def _command_configured(value, where) -> bool:
    if value in ("", None, []):
        return False
    if isinstance(value, str):
        return True
    if isinstance(value, list) and all(isinstance(x, str) and x for x in value):
        return True
    raise EgressError(f"{where} must be empty, a shell string, or an array")


def _hook_destination(dest_id, command, where, enabled, restriction):
    configured = _command_configured(command, where)
    return Destination(
        id=dest_id, kind="hook",
        endpoint="(local hook command; command withheld)",
        enabled=bool(configured and enabled), leaves_machine=True,
        allowed_classes=("operational",),
        restrictions=(restriction,
                      "provider/heartbeat secret env names are stripped "
                      "from the hook child (hooks.secret_names)",
                      "sendguard reservation + kill switch gate the send"))


def _adapter_destinations(cfg):
    autoscaler = cfg["autoscaler"]
    adapter = autoscaler["adapter"]
    kind = adapter.get("type")
    dry_run = autoscaler.get("dry_run", True) is not False
    if kind == "plugin":
        configured = bool(str(adapter.get("plugin") or "").strip())
        return [Destination(
            id="autoscaler:adapter-plugin", kind="adapter",
            endpoint="(in-process plugin; name withheld)",
            enabled=configured, leaves_machine=True,
            allowed_classes=("operational",),
            restrictions=("plugin code runs in-process; worker counts only",
                          "set_workers is suppressed while dry_run is on"
                          if dry_run else "dry_run is off"))]
    if kind not in ("command", "http"):
        raise EgressError("autoscaler.adapter.type is unmappable")
    out = []
    for op in ("queue_depth", "current_workers", "set_workers"):
        spec = adapter.get(op)
        if spec is None:
            spec = {}
        if not isinstance(spec, dict):
            raise EgressError(f"autoscaler.adapter.{op} must be a table")
        token_env = spec.get("token_env") or ""
        if token_env and not (isinstance(token_env, str)
                              and _ENV_NAME.fullmatch(token_env)):
            raise EgressError(
                f"autoscaler.adapter.{op}.token_env must name one env var")
        restrictions = ["worker counts only; no prompt/personal content"]
        if kind == "http":
            url = spec.get("url") or ""
            if url:
                endpoint, host = _safe_url(url, f"autoscaler.adapter.{op}.url")
                leaves = _leaves_machine(host)
                if urlsplit(url).username or urlsplit(url).password:
                    raise EgressError(
                        f"autoscaler.adapter.{op}.url must not carry credentials")
                # Same rule GenericAdapter enforces at call time: an http
                # adapter URL off-loopback would send its bearer token in
                # clear, so the map refuses to call it configured.
                if urlsplit(url).scheme != "https" and leaves:
                    raise EgressError(
                        f"autoscaler.adapter.{op}.url must use HTTPS or "
                        "loopback HTTP")
            else:
                endpoint, leaves = "(not configured)", True
            configured = bool(url)
        else:
            configured = _command_configured(
                spec.get("command"), f"autoscaler.adapter.{op}.command")
            endpoint, leaves = "(local adapter command; command withheld)", True
            restrictions.append(
                "provider/heartbeat secret env names are stripped from "
                "the adapter child")
        enabled = configured and not (op == "set_workers" and dry_run)
        if op == "set_workers" and dry_run:
            restrictions.append("suppressed while autoscaler dry_run is on")
        out.append(Destination(
            id=f"autoscaler:adapter-{op}", kind="adapter", endpoint=endpoint,
            enabled=enabled, leaves_machine=leaves,
            allowed_classes=("operational",),
            env_names=(token_env,) if token_env else (),
            restrictions=tuple(restrictions)))
    return out


def build_egress_map(cfg, env_names=None, kill_switch=None) -> EgressMap:
    """Build the offline egress map for a config dict.

    The config is run through ``config.validate`` first, so a corrupt or
    unallowlisted config raises :class:`EgressError` and no partial map is
    returned. ``kill_switch=None`` reads the real switch state via
    ``privacy.kill_switch_on``; pass a bool for a hermetic verdict.
    """
    present = _env_names(env_names)
    if kill_switch is not None and not isinstance(kill_switch, bool):
        raise EgressError("kill_switch must be a bool or None")
    if not isinstance(cfg, dict):
        raise EgressError("config must be a table")
    try:
        validated = validate(cfg)
    except ConfigError as e:
        raise EgressError(f"invalid configuration: {e}") from e
    try:
        withheld = tuple(secret_names(validated))
    except ValueError as e:
        raise EgressError(str(e)) from e

    # config.validate checks private_patterns are strings but never
    # compiles them; a pattern that does not compile would break privacy
    # classification at request time, so the map fails closed on it here.
    for pattern in validated["security"].get("private_patterns") or ():
        try:
            re.compile(pattern)
        except re.error as e:
            raise EgressError(
                f"security.private_patterns does not compile: {e}") from e
    private_providers = frozenset(
        validated["security"].get("private_providers") or ())
    destinations = _provider_destinations(
        validated, private_providers, local_providers(validated))
    destinations += _secgate_destinations(present)
    destinations += _freewatch_destinations(present)

    heartbeat = validated["heartbeat"]
    hb_enabled = heartbeat.get("enabled") is True
    if heartbeat.get("transport") == "http":
        peer_endpoint, peer_host = _safe_url(
            heartbeat["peer_url"], "heartbeat.peer_url")
        peer_leaves = _leaves_machine(peer_host)
        peer_restriction = "HMAC-signed heartbeat status to the peer node"
        if peer_leaves and urlsplit(heartbeat["peer_url"]).scheme == "http":
            peer_restriction += ("; plain HTTP off-loopback: status is "
                                 "signed but not encrypted")
    else:
        peer_endpoint = "(shared-dir file transport; path withheld)"
        peer_leaves = False
        peer_restriction = ("heartbeat status written to the shared dir; "
                            "treat a synced dir as egress")
    destinations.append(Destination(
        id="heartbeat:peer", kind="heartbeat", endpoint=peer_endpoint,
        enabled=hb_enabled, leaves_machine=peer_leaves,
        allowed_classes=("operational",),
        env_names=(heartbeat["secret_env"],),
        restrictions=(peer_restriction,)))
    destinations.append(_hook_destination(
        "hook:alert", validated["alert"].get("hook"), "alert.hook", True,
        "alert key/message metadata only; keep messages operational"))
    destinations.append(_hook_destination(
        "hook:heartbeat-on-peer-down", heartbeat.get("on_peer_down"),
        "heartbeat.on_peer_down", hb_enabled,
        "peer-down notification metadata only"))
    destinations.append(_hook_destination(
        "hook:heartbeat-takeover", heartbeat.get("takeover_command"),
        "heartbeat.takeover_command", hb_enabled,
        "takeover command; primary node only"))
    destinations += _adapter_destinations(validated)

    for model in _text_list(validated["opencode_workers"].get("models"),
                            "opencode_workers.models"):
        destinations.append(Destination(
            id=f"opencode-worker:{model}", kind="opencode_worker",
            endpoint="(opencode CLI worker; prompt leaves via the CLI)",
            enabled=True, leaves_machine=True,
            allowed_classes=("public", "public_labelled"), models=(model,),
            restrictions=("worker environment is cleared and provider "
                          "secrets are not forwarded",)))

    sendguard_cfg = validated["sendguard"]
    owner_email = sendguard_cfg.get("owner_email") or ""
    if owner_email:
        try:
            normalize_address(owner_email,
                              sendguard_cfg.get("plus_addressing", "exact"))
        except SendGuardError as e:
            raise EgressError(f"sendguard.owner_email is invalid: {e}") from e
    owner_env = sendguard_cfg["owner_email_env"]
    owner_enabled = bool(owner_email) or (
        present is not None and owner_env in present)
    owner_restrictions = [
        "sendguard-vetted messages to the configured owner only; every "
        "other recipient is refused",
        "at-most-once idempotency reservation; kill switch refuses sends",
    ]
    if not owner_email and present is None:
        owner_restrictions.append(
            "env presence not supplied; treated as disabled")
    destinations.append(Destination(
        id="sendguard:owner", kind="sendguard",
        endpoint="(owner mailbox; address withheld)",
        enabled=owner_enabled, leaves_machine=True,
        allowed_classes=("owner_message",), env_names=(owner_env,),
        restrictions=tuple(owner_restrictions)))

    if len(destinations) > _MAX_DESTINATIONS:
        raise EgressError("too many configured destinations to map")
    ids = [d.id for d in destinations]
    if len(set(ids)) != len(ids):
        raise EgressError("duplicate destination ids in egress map")
    if kill_switch is None:
        try:
            kill_switch = bool(kill_switch_on(validated))
        except Exception as e:
            raise EgressError(f"kill switch state unverifiable: {e}") from e
    return EgressMap(destinations=tuple(destinations),
                     kill_switch_active=kill_switch,
                     secret_env_names=withheld, _cfg=validated)


def egress_verdict(cfg, destination_id, data_class, env_names=None,
                   kill_switch=None) -> Verdict:
    """One-shot verdict: build the map and answer for one destination."""
    return build_egress_map(cfg, env_names=env_names,
                            kill_switch=kill_switch).verdict(
                                destination_id, data_class)
