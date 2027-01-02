"""Offline blast-radius analysis: if a provider/model/peer dies, what breaks?

Pure composition of the existing config / routing / heartbeat / local-models
rules over a config snapshot. It executes nothing: no network, no subprocess,
no file or environment access, and it never reads or echoes credential
values, base URLs, hook commands or job payloads -- only provider/model
names, task categories and status codes.

Fail-closed semantics (unknown = at-risk, never surviving):

- A fallback counts as *surviving* only when it is proven free under
  ``config.check_free`` on a verified endpoint, its credential presence is
  asserted by the caller (``configured_providers``, names only -- or the
  lane is anonymous/local), and the caller supplied a healthy observation
  for it. Unknown health or unknown credential presence is at-risk.
- Training / no-personal-context lanes are at-risk for a request of unknown
  trust; they survive only for a job explicitly marked ``public``.
- Cohere is never a failover target for a pinned model (router rule).
- Unknown failure targets, models, categories and hosts are at-risk:
  the analysis cannot prove they have no blast radius.

Candidate order mirrors the offline-known part of routing: task preference
(``routing.prefer``) first, then config order, with the local lane moved
per ``local_models.policy``. Live ranking/adaptive health ordering is not
modelled; that is stated in the report's ``assumptions``.
"""
from __future__ import annotations

import itertools
import math
import re

from .config import OFFICIAL, ConfigError, check_free, provider_allowed
from .heartbeat import classify_peer
from .local_models import is_cloud_model_id, local_providers, validate_endpoint
from .routing import TASK_CLASSES, provider_allows

__all__ = [
    "BlastRadiusError",
    "analyse_blast_radius",
    "format_blast_radius",
    "single_points_of_failure",
]

SCHEMA = "megacook.blast_radius/1"
MAX_PROVIDERS = 128
MAX_MODELS_PER_PROVIDER = 256
MAX_CANDIDATES = 2048
MAX_JOBS = 1000
MAX_FAILURES = 256
MAX_OBSERVATIONS = 2048

_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,299}")
_HEALTHY = {"healthy", "available", "up", "ok", "alive"}
_DEGRADED = {"degraded", "missed", "slow", "rate_limited", "cooling"}
_DOWN = {"down", "dead", "unavailable", "failed", "failure", "offline"}
_STATUS_RANK = {"ok": 0, "not_configured": 0, "degraded": 1, "at_risk": 2, "down": 3}


class BlastRadiusError(ValueError):
    pass


def _safe(value, limit=300):
    return isinstance(value, str) and len(value) <= limit and bool(_SAFE.fullmatch(value))


def _clean_id(value, fallback):
    if isinstance(value, bool):
        return fallback
    if isinstance(value, int):
        value = str(value)
    if not isinstance(value, str):
        return fallback
    cleaned = "".join(c for c in value.strip() if c.isprintable())[:128]
    return cleaned or fallback


def _health_value(value):
    if not isinstance(value, str):
        return "unknown"
    v = value.strip().lower()
    if v in _HEALTHY:
        return "healthy"
    if v in _DEGRADED:
        return "degraded"
    if v in _DOWN:
        return "down"
    return "unknown"


def _parse_observations(observations):
    """Return (provider, model, peer, node) health dicts; keys are names only."""
    out = ({}, {}, {}, {})
    if observations is None:
        return out
    if not isinstance(observations, dict):
        raise BlastRadiusError("observations must be a table of name -> status")
    for key, value in itertools.islice(observations.items(), MAX_OBSERVATIONS):
        if not _safe(key):
            continue
        status = _health_value(value)
        if key.startswith("provider:"):
            out[0][key[9:]] = status
        elif key.startswith("model:"):
            out[1][key[6:]] = status
        elif key.startswith("peer:"):
            out[2][key[5:]] = status
        elif key.startswith("node:"):
            out[3][key[5:]] = status
        elif "/" in key:
            out[1][key] = status
        else:
            out[0][key] = status
    return out


def _candidate_health(provider, key, prov_health, model_health):
    p = prov_health.get(provider, "unknown")
    m = model_health.get(key, "unknown")
    if p == "down" or m == "down":
        return "down"
    if m == "healthy":
        return "healthy"
    if m == "degraded" or p == "degraded":
        return "degraded"
    if p == "healthy":
        return "healthy"
    return "unknown"


class _Snapshot:
    """Whitelisted, secret-free view of a config dict."""

    def __init__(self, cfg, observations, configured_providers):
        if not isinstance(cfg, dict):
            raise BlastRadiusError("config must be a table")
        self.cfg = cfg
        self.notes = []
        self.unproven = []
        self.candidates = []          # proven-free, enabled model dicts
        self.disabled_providers = set()
        self.disabled_models = set()
        self.known_providers = set()
        prov_health, model_health, self.peer_health, self.node_health = \
            _parse_observations(observations)
        self._prov_health, self._model_health = prov_health, model_health

        if configured_providers is None:
            configured = None
        elif isinstance(configured_providers, (str, bytes)) or \
                not hasattr(configured_providers, "__iter__"):
            raise BlastRadiusError(
                "configured_providers must be an iterable of provider names")
        else:
            configured = {p for p in itertools.islice(configured_providers, MAX_PROVIDERS)
                          if _safe(p, 128)}

        extra_raw = cfg.get("extra_providers")
        extra = {}
        if isinstance(extra_raw, dict):
            extra = {k: v for k, v in extra_raw.items() if _safe(k, 128)}
        elif extra_raw is not None:
            self.notes.append("extra_providers_malformed")
        self.extra = extra

        try:
            self.local_names = set(local_providers(cfg))
        except Exception:
            self.local_names = set()
            self.notes.append("local_models_malformed")
        local_section = cfg.get("local_models")
        self.local_section = local_section if isinstance(local_section, dict) else {}
        self.local_policy = self.local_section.get("policy")
        if self.local_policy not in ("fallback", "prefer"):
            self.local_policy = "unknown"
        self.local_endpoints = {}
        endpoints = self.local_section.get("endpoints")
        if isinstance(endpoints, list):
            for ep in endpoints[:MAX_PROVIDERS]:
                if isinstance(ep, dict) and _safe(ep.get("provider"), 128):
                    self.local_endpoints[ep["provider"]] = ep
        if self.local_section.get("enabled") is True and not self.local_names:
            self.notes.append("local_lane_configured_but_not_synthesised")

        providers = cfg.get("providers")
        if not isinstance(providers, dict):
            self.notes.append("providers_malformed")
            providers = {}
        for name, spec in list(providers.items())[:MAX_PROVIDERS]:
            if not _safe(name, 128):
                self.notes.append("provider_name_invalid")
                continue
            self.known_providers.add(name)
            if not isinstance(spec, dict):
                self._unproven(name, None, "provider_malformed")
                continue
            enabled = spec.get("enabled", True)
            if enabled is False:
                self.disabled_providers.add(name)
                continue
            if enabled is not True:
                self._unproven(name, None, "provider_enabled_unknown")
                continue
            models = spec.get("models")
            if not isinstance(models, list):
                if models is not None:
                    self.notes.append(f"models_malformed:{name}")
                continue
            seen = set()
            for model in models[:MAX_MODELS_PER_PROVIDER]:
                if len(self.candidates) >= MAX_CANDIDATES:
                    self.notes.append("candidate_limit_reached")
                    break
                self._add_model(name, spec, model, seen, configured)
        self._add_opencode(cfg)
        self.by_key = {c["key"]: c for c in self.candidates}

        routing = cfg.get("routing")
        self.routing = routing if isinstance(routing, dict) else {}
        security = cfg.get("security")
        self.security = security if isinstance(security, dict) else {}
        private = self.security.get("private_providers")
        self.private_providers = [p for p in private if _safe(p, 128)] \
            if isinstance(private, list) else []
        if private is not None and not isinstance(private, list):
            self.notes.append("private_providers_malformed")
        for name in self.private_providers:
            if name not in self.known_providers:
                self.notes.append(f"private_provider_unknown:{name}")
        heartbeat = cfg.get("heartbeat")
        self.heartbeat = heartbeat if isinstance(heartbeat, dict) else {}
        if heartbeat is not None and not isinstance(heartbeat, dict):
            self.notes.append("heartbeat_malformed")

    def _unproven(self, provider, model, reason):
        if len(self.unproven) < MAX_CANDIDATES:
            self.unproven.append({
                "provider": provider,
                "model": model if _safe(model) else None,
                "reason": reason,
            })

    def _base_url_verified(self, name, spec):
        base = spec.get("base_url")
        if not isinstance(base, str):
            return False
        base = base.rstrip("/")
        if name in self.local_names:
            endpoint = self.local_endpoints.get(name) or {}
            try:
                return validate_endpoint(base) == base and \
                    endpoint.get("url", base).rstrip("/") == base
            except ValueError:
                return False
        expected = OFFICIAL.get(name, self.extra.get(name))
        return expected is not None and base == str(expected).rstrip("/")

    def _add_model(self, name, spec, model, seen, configured):
        if not isinstance(model, dict):
            self._unproven(name, None, "model_malformed")
            return
        mid = model.get("id")
        if not _safe(mid) or any(c.isspace() for c in mid):
            self._unproven(name, None, "model_id_invalid")
            return
        key = f"{name}/{mid}"
        if key in seen:
            self.notes.append(f"duplicate_model:{key}")
            return
        seen.add(key)
        enabled = model.get("enabled", True)
        if enabled is False:
            self.disabled_models.add(key)
            return
        if enabled is not True:
            self._unproven(name, mid, "model_enabled_unknown")
            return
        if model.get("paid") is True or model.get("free") is not True:
            self._unproven(name, mid, "not_proven_free")
            return
        extra = set(self.extra) | self.local_names
        if not provider_allowed(name, extra):
            self._unproven(name, mid, "provider_not_on_free_allowlist")
            return
        try:
            check_free(name, model, extra=extra)
        except ConfigError:
            self._unproven(name, mid, "not_proven_free")
            return
        if name in self.local_names and is_cloud_model_id(mid):
            self._unproven(name, mid, "cloud_model_on_local_lane")
            return
        if not self._base_url_verified(name, spec):
            self._unproven(name, mid, "base_url_not_verified")
            return
        if spec.get("anonymous") is True or name in self.local_names:
            is_configured = True
        elif configured is None:
            is_configured = None
        else:
            is_configured = name in configured
        allowed = spec.get("allowed_classes")
        self.candidates.append({
            "provider": name, "model": mid, "key": key,
            "lane": "local" if name in self.local_names else "cloud",
            "configured": is_configured,
            "health": _candidate_health(name, key, self._prov_health,
                                         self._model_health),
            "training": model.get("training") is True,
            "no_personal_context": spec.get("no_personal_context") is True,
            "allowed_classes": allowed,
        })

    def _add_opencode(self, cfg):
        section = cfg.get("opencode_workers")
        models = section.get("models") if isinstance(section, dict) else None
        if not isinstance(models, list):
            return
        for entry in models[:MAX_MODELS_PER_PROVIDER]:
            if not _safe(entry) or not entry.startswith("opencode/") \
                    or "/" in entry[len("opencode/"):]:
                self.notes.append("opencode_model_invalid")
                continue
            if any(c["key"] == entry for c in self.candidates):
                continue
            self.candidates.append({
                "provider": "opencode", "model": entry[len("opencode/"):],
                "key": entry, "lane": "opencode", "configured": True,
                "health": _candidate_health("opencode", entry,
                                             self._prov_health,
                                             self._model_health),
                "training": False, "no_personal_context": False,
                "allowed_classes": None,
            })
            self.known_providers.add("opencode")

    # -- routing composition -------------------------------------------------
    def prefer_keys(self, category):
        if self.routing.get("enabled", True) is not True or category is None:
            return []
        prefer = self.routing.get("prefer")
        keys = prefer.get(category) if isinstance(prefer, dict) else None
        if not isinstance(keys, list):
            return []
        out = []
        for key in keys[:MAX_MODELS_PER_PROVIDER]:
            if _safe(key):
                out.append(key)
                if key not in self.by_key and \
                        key not in self.disabled_models and \
                        f"prefer_unknown_model:{key}" not in self.notes:
                    self.notes.append(f"prefer_unknown_model:{key}")
        return out

    def ordered(self, candidates, category):
        prefer = self.prefer_keys(category)
        rank = {key: i for i, key in enumerate(prefer)}
        ordered = sorted(candidates,
                         key=lambda c: (0, rank[c["key"]]) if c["key"] in rank
                         else (1, 0))
        # sorted() is stable: non-preferred keep config order.
        if self.local_names and any(c["lane"] == "local" for c in ordered):
            local = [c for c in ordered if c["lane"] == "local"]
            rest = [c for c in ordered if c["lane"] != "local"]
            ordered = local + rest if self.local_policy == "prefer" \
                else rest + local
        return ordered

    def eligibility(self, cand, category, private=False, public=False,
                    fallback=False, primary_provider=None):
        """'eligible' | 'at_risk' | 'ineligible' for one candidate."""
        if fallback and cand["provider"] == "cohere" \
                and primary_provider != "cohere":
            return "ineligible"
        if private:
            if cand["provider"] not in self.private_providers:
                return "ineligible"
            if cand["training"] or cand["no_personal_context"]:
                return "ineligible"
        allowed = cand["allowed_classes"]
        if allowed:
            if not isinstance(allowed, list) or \
                    any(not isinstance(a, str) for a in allowed):
                return "at_risk"
            if category is None:
                return "at_risk"
            # Compose the real routing rule on a whitelisted mini-config.
            mini = {"providers": {cand["provider"]: {"allowed_classes": allowed}}}
            if not provider_allows(mini, cand["provider"], category):
                return "ineligible"
        if cand["provider"] == "zai" and category in ("feedback", "rating"):
            return "ineligible"
        if not public and (cand["training"] or cand["no_personal_context"]):
            return "at_risk"
        return "eligible"


def _parse_failures(failures, snap, peer_id, node_id):
    if failures is None:
        failures = []
    elif isinstance(failures, str):
        failures = [failures]
    elif not hasattr(failures, "__iter__"):
        raise BlastRadiusError("failures must be a string or iterable of strings")
    parsed, unknown, invalid = [], [], 0
    failed = {"provider": set(), "model": set(), "peer": set(), "node": set()}
    items = list(itertools.islice(failures, MAX_FAILURES + 1))
    invalid += max(0, len(items) - MAX_FAILURES)
    for raw in items[:MAX_FAILURES]:
        if not _safe(raw.strip() if isinstance(raw, str) else raw):
            invalid += 1
            continue
        text = raw.strip()
        kind = ident = None
        for prefix in ("provider", "model", "peer", "node", "local"):
            if text.startswith(prefix + ":"):
                kind, ident = prefix, text[len(prefix) + 1:]
                break
        if kind is None:
            if text in snap.by_key or text in snap.disabled_models:
                kind, ident = "model", text
            elif text in snap.known_providers:
                kind, ident = "provider", text
            elif peer_id and text == peer_id:
                kind, ident = "peer", text
            elif node_id and text == node_id:
                kind, ident = "node", text
            elif "/" in text and text.split("/", 1)[0] in snap.known_providers:
                kind, ident = "model", text
            else:
                unknown.append(text)
                continue
        if kind == "local":
            kind = "provider"
            if ident not in snap.local_names:
                unknown.append(text)
                continue
        known = (
            (kind == "provider" and ident in snap.known_providers) or
            (kind == "model" and (ident in snap.by_key or
                                  ident in snap.disabled_models)) or
            (kind == "peer" and peer_id and ident == peer_id) or
            (kind == "node" and node_id and ident == node_id))
        if not known:
            unknown.append(text)
            continue
        disabled = (kind == "provider" and ident in snap.disabled_providers) or \
            (kind == "model" and ident in snap.disabled_models)
        if not disabled:
            failed[kind].add(ident)
        entry = {"kind": kind, "id": ident}
        if disabled:
            entry["state"] = "disabled"
        if entry not in parsed:
            parsed.append(entry)
    return parsed, sorted(set(unknown)), invalid, failed


def _route_result(snap, route_id, kind, ordered, failed, unknown_failures,
                  category=None, private=False, public=False,
                  primary_key=None, host_status=None,
                  node_kills_candidates=True):
    """Score one ordered candidate list under the failure scenario."""
    lost, unavailable, surviving, at_risk = [], [], [], []
    for cand in ordered:
        key = cand["key"]
        eligibility = snap.eligibility(
            cand, category, private=private, public=public,
            fallback=primary_key is not None and key != primary_key,
            primary_provider=(primary_key or "").split("/", 1)[0] or None)
        if eligibility == "ineligible":
            continue
        if cand["provider"] in failed["provider"] or key in failed["model"] \
                or (failed["node"] and node_kills_candidates):
            lost.append(key)
        elif cand["configured"] is False or cand["health"] == "down":
            unavailable.append(key)
        elif eligibility == "eligible" and cand["configured"] is True \
                and cand["health"] == "healthy":
            surviving.append(key)
        else:
            at_risk.append(key)
    candidates = [c["key"] for c in ordered
                  if c["key"] in lost or c["key"] in unavailable
                  or c["key"] in surviving or c["key"] in at_risk]
    primary = primary_key or (candidates[0] if candidates else None)
    if host_status == "down":
        status = "down"
    elif not surviving and not at_risk:
        status = "down"
    elif not surviving:
        status = "at_risk"
    elif unknown_failures or host_status == "at_risk":
        status = "at_risk"
    elif lost or unavailable or primary not in surviving:
        status = "degraded"
    else:
        status = "ok"
    return {
        "id": route_id, "kind": kind, "category": category,
        "status": status, "affected": bool(lost) or host_status == "down",
        "possibly_affected": bool(unknown_failures),
        "primary": primary, "candidates": candidates, "lost": lost,
        "unavailable": unavailable, "surviving": surviving,
        "surviving_fallbacks": list(surviving),
        "at_risk_fallbacks": at_risk,
    }


def _peer_info(snap, failed, peer_last_seen, now):
    hb = snap.heartbeat
    enabled = hb.get("enabled") is True
    node_id = hb.get("node_id") if _safe(hb.get("node_id"), 128) else None
    peer_id = hb.get("peer_id") if _safe(hb.get("peer_id"), 128) else None
    if not enabled:
        return {"configured": False, "node_id": node_id, "peer_id": peer_id,
                "health": "unknown", "status": "not_configured",
                "takeover": "not_configured"}, node_id, peer_id
    health = snap.peer_health.get(peer_id, "unknown") if peer_id else "unknown"
    if health == "unknown" and peer_last_seen is not None and now is not None:
        def num(v):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return None
            try:
                f = float(v)
            except OverflowError:
                return None
            return f if math.isfinite(f) else None
        last, at = num(peer_last_seen), num(now)
        if last is None or at is None:
            health = "down"  # classify_peer fails closed on bad timestamps
        else:
            health = classify_peer(last, at, hb.get("interval_seconds"),
                                   hb.get("miss_threshold"),
                                   hb.get("down_threshold"))
    if peer_id and peer_id in failed["peer"]:
        status = "down"
    elif health == "healthy":
        status = "ok"
    elif health == "down":
        status = "down"
    elif health == "degraded":
        status = "degraded"
    else:
        status = "at_risk"
    command = hb.get("takeover_command")
    has_command = bool(command) and isinstance(command, (str, list))
    if hb.get("takeover_priority") == "primary":
        takeover = "primary_with_command" if has_command \
            else "primary_without_command"
    elif hb.get("takeover_priority") == "secondary":
        takeover = "secondary_no_takeover"
    else:
        takeover = "unknown"
    return {"configured": True, "node_id": node_id, "peer_id": peer_id,
            "health": health, "status": status, "takeover": takeover,
            "transport": hb.get("transport")
            if hb.get("transport") in ("file", "http") else "unknown"}, \
        node_id, peer_id


def _spofs(snap, routes, jobs, peer, node_id):
    """Entities whose sole loss structurally empties a route or job."""
    structural = {}
    for route in routes:
        if route["status"] == "not_configured" or route["kind"] == "peer":
            continue
        keys = [k for k in route["candidates"] if k not in route["unavailable"]]
        if keys:
            structural[route["id"]] = (route, keys)
    job_keys = {i: [k for k in j["candidates"] if k not in j["unavailable"]]
                for i, j in enumerate(jobs) if j["candidates"]}
    entities = {}
    for cand in snap.candidates:
        entities.setdefault(("provider", cand["provider"]), None)
        entities.setdefault(("model", cand["key"]), None)
    if peer["configured"] and peer["peer_id"]:
        entities[("peer", peer["peer_id"])] = None
    if node_id:
        entities[("node", node_id)] = None

    def removed(kind, ident, key):
        if kind == "node":
            return True
        if kind == "provider":
            return snap.by_key[key]["provider"] == ident
        if kind == "model":
            return key == ident
        return False

    out = []
    for kind, ident in sorted(entities):
        hit_routes, hit_categories, hit_jobs = [], [], []
        conditional = False
        for route_id, (route, keys) in structural.items():
            if kind == "peer":
                continue
            if all(removed(kind, ident, k) for k in keys):
                hit_routes.append(route_id)
                if route["kind"] == "category":
                    hit_categories.append(route["category"])
                if any(k in route["at_risk_fallbacks"] for k in keys):
                    conditional = True
        for index, job in enumerate(jobs):
            keys = job_keys.get(index, [])
            if kind == "peer" and job.get("assigned_peer") == ident:
                hit_jobs.append(job["id"])
            elif kind != "peer" and keys and \
                    all(removed(kind, ident, k) for k in keys):
                hit_jobs.append(job["id"])
        if kind == "peer" and peer["configured"]:
            hit_routes.append(f"peer:{ident}")
        if hit_routes or hit_jobs:
            out.append({
                "kind": kind, "id": ident,
                "routes": sorted(hit_routes),
                "categories": sorted(hit_categories),
                "jobs": sorted(set(hit_jobs)),
                "conditional": conditional,
                "reason": "sole_host" if kind in ("peer", "node")
                else "sole_candidate" if kind == "model"
                else "sole_provider",
            })
    return out


def analyse_blast_radius(cfg, failures=(), jobs=(), observations=None,
                         configured_providers=None, peer_last_seen=None,
                         now=None):
    """Analyse a failure scenario offline. See module docstring."""
    snap = _Snapshot(cfg, observations, configured_providers)
    hb = snap.heartbeat
    node_id = hb.get("node_id") if _safe(hb.get("node_id"), 128) else None
    peer_id = hb.get("peer_id") if _safe(hb.get("peer_id"), 128) else None
    parsed, unknown_failures, invalid_failures, failed = _parse_failures(
        failures, snap, peer_id, node_id)
    peer, node_id, peer_id = _peer_info(snap, failed, peer_last_seen, now)
    cloud_local = [c for c in snap.candidates if c["lane"] != "opencode"]

    routes, categories = [], {}
    for task in TASK_CLASSES:
        route = _route_result(snap, f"auto:{task}", "category",
                              snap.ordered(cloud_local, task), failed,
                              unknown_failures, category=task)
        categories[task] = route
        routes.append(route)

    if snap.private_providers:
        routes.append(_route_result(
            snap, "private", "private", snap.ordered(cloud_local, None),
            failed, unknown_failures, private=True))
    else:
        routes.append({"id": "private", "kind": "private", "category": None,
                       "status": "not_configured", "affected": False,
                       "possibly_affected": False, "primary": None,
                       "candidates": [], "lost": [], "unavailable": [],
                       "surviving": [], "surviving_fallbacks": [],
                       "at_risk_fallbacks": []})
    local_cands = [c for c in snap.candidates if c["lane"] == "local"]
    if local_cands or snap.local_section.get("enabled") is True:
        local_route = _route_result(snap, "local", "local", local_cands,
                                    failed, unknown_failures)
    else:
        local_route = {"id": "local", "kind": "local", "category": None,
                       "status": "not_configured", "affected": False,
                       "possibly_affected": False, "primary": None,
                       "candidates": [], "lost": [], "unavailable": [],
                       "surviving": [], "surviving_fallbacks": [],
                       "at_risk_fallbacks": []}
    routes.append(local_route)

    for cand in cloud_local:
        routes.append(_route_result(
            snap, f"pinned:{cand['key']}", "pinned",
            [cand] + [c for c in snap.ordered(cloud_local, None)
                      if c["key"] != cand["key"]],
            failed, unknown_failures, primary_key=cand["key"]))

    roles = cfg.get("roles") if isinstance(cfg, dict) else None
    if isinstance(roles, dict):
        for name, spec in list(roles.items())[:MAX_PROVIDERS]:
            if not _safe(name, 128) or not isinstance(spec, dict):
                continue
            model = spec.get("model")
            if not _safe(model):
                continue
            category = name if name in TASK_CLASSES else None
            primary = snap.by_key.get(model)
            if primary is None:
                route = _route_result(snap, f"role:{name}", "role", [],
                                      failed, unknown_failures,
                                      category=category)
                route["status"] = "at_risk"
                route["primary"] = model
            else:
                route = _route_result(
                    snap, f"role:{name}", "role",
                    [primary] + [c for c in snap.ordered(cloud_local, category)
                                 if c["key"] != model],
                    failed, unknown_failures, category=category,
                    primary_key=model)
            routes.append(route)

    for cand in snap.candidates:
        if cand["lane"] == "opencode":
            routes.append(_route_result(
                snap, f"opencode:{cand['key']}", "opencode", [cand], failed,
                unknown_failures, primary_key=cand["key"]))

    if peer["configured"] and peer_id:
        routes.append({
            "id": f"peer:{peer_id}", "kind": "peer", "category": None,
            "status": peer["status"],
            "affected": peer_id in failed["peer"],
            "possibly_affected": bool(unknown_failures),
            "primary": peer_id, "candidates": [],
            "lost": [peer_id] if peer_id in failed["peer"] else [],
            "unavailable": [], "surviving": [], "surviving_fallbacks": [],
            "at_risk_fallbacks": []})

    job_results = _analyse_jobs(snap, jobs, failed, unknown_failures, peer,
                                node_id, peer_id, cloud_local, local_cands)
    spofs = _spofs(snap, routes, job_results, peer, node_id)

    affected_providers = sorted({snap.by_key[k]["provider"]
                                 for r in routes + job_results
                                 for k in r["lost"] if k in snap.by_key})
    affected_models = sorted({k for r in routes + job_results
                              for k in r["lost"] if k in snap.by_key})
    scored = list(categories.values()) + job_results
    for route in routes:
        if route["kind"] in ("private", "local", "peer") and \
                route["status"] != "not_configured":
            scored.append(route)
    status = max((r["status"] for r in scored),
                 key=lambda s: _STATUS_RANK[s], default="ok")
    if invalid_failures and _STATUS_RANK[status] < _STATUS_RANK["at_risk"]:
        status = "at_risk"
    return {
        "schema": SCHEMA,
        "scenario": {"failures": parsed, "unknown_failures": unknown_failures,
                     "invalid_failures": invalid_failures},
        "summary": {
            "status": status,
            "affected_routes": sum(1 for r in routes if r["affected"]),
            "down_routes": sum(1 for r in routes if r["status"] == "down"),
            "at_risk_routes": sum(1 for r in routes
                                  if r["status"] == "at_risk"),
            "affected_jobs": sum(1 for j in job_results if j["affected"]),
            "down_jobs": sum(1 for j in job_results if j["status"] == "down"),
            "at_risk_jobs": sum(1 for j in job_results
                                if j["status"] == "at_risk"),
        },
        "categories": categories,
        "routes": routes,
        "jobs": job_results,
        "affected": {
            "providers": affected_providers,
            "models": affected_models,
            "categories": sorted(t for t, r in categories.items()
                                 if r["affected"]),
            "routes": sorted(r["id"] for r in routes if r["affected"]),
            "jobs": sorted(j["id"] for j in job_results if j["affected"]),
            "peers": [peer_id] if peer_id and peer_id in failed["peer"] else [],
        },
        "surviving_fallbacks": sorted({k for r in categories.values()
                                       for k in r["surviving_fallbacks"]}),
        "single_points_of_failure": spofs,
        "peer": peer,
        "local": {"providers": sorted(snap.local_names),
                  "policy": snap.local_policy,
                  "status": local_route["status"]},
        "unproven": snap.unproven,
        "unknown": sorted(set(snap.notes)),
        "assumptions": [
            "offline snapshot only: nothing was executed or probed",
            "surviving requires proven-free, asserted credential presence "
            "and a healthy observation; unknown is at-risk",
            "candidate order is routing.prefer then config order with the "
            "local policy applied; live ranking is not modelled",
        ],
    }


def _analyse_jobs(snap, jobs, failed, unknown_failures, peer, node_id,
                  peer_id, cloud_local, local_cands):
    if jobs is None:
        jobs = []
    if isinstance(jobs, (str, bytes, dict)) or not hasattr(jobs, "__iter__"):
        raise BlastRadiusError("jobs must be an iterable of job tables")
    out = []
    for index, job in enumerate(itertools.islice(jobs, MAX_JOBS)):
        fallback_id = f"job-{index + 1}"
        if not isinstance(job, dict):
            out.append({"id": fallback_id, "status": "at_risk",
                        "affected": False, "possibly_affected": True,
                        "category": None, "model": None, "assigned_peer": None,
                        "primary": None, "candidates": [], "lost": [],
                        "unavailable": [], "surviving": [],
                        "surviving_fallbacks": [], "at_risk_fallbacks": [],
                        "reasons": ["job_malformed"]})
            continue
        job_id = _clean_id(job.get("id", job.get("job_id")), fallback_id)
        raw_category = job.get("category", job.get("task",
                                                   job.get("task_class")))
        category, reasons = None, []
        if isinstance(raw_category, str) and raw_category.strip():
            normalised = raw_category.strip().lower().replace("-", "_")
            if normalised in TASK_CLASSES:
                category = normalised
            else:
                reasons.append("unknown_category")
        elif raw_category is not None:
            reasons.append("unknown_category")
        model = job.get("model", job.get("route", "auto"))
        if not isinstance(model, str) or not model.strip():
            model, reasons = "auto", reasons + ["unknown_model"]
        model = model.strip()
        private = job.get("private") is True
        public = job.get("public") is True and not private
        assigned = job.get("peer", job.get("assigned_peer",
                                           job.get("assigned_to",
                                                   job.get("node"))))
        assigned = assigned.strip() if _safe(
            assigned.strip() if isinstance(assigned, str) else assigned,
            128) else None
        if job.get("peer") is not None or job.get("assigned_peer") is not None \
                or job.get("assigned_to") is not None \
                or job.get("node") is not None:
            if assigned is None:
                reasons.append("unknown_host")

        host_status = None
        if assigned is not None and peer_id and assigned == peer_id:
            if peer_id in failed["peer"] or peer["health"] == "down":
                host_status = "down"
            elif failed["node"]:
                host_status = "at_risk"  # peer's own config is unknown here
            elif peer["health"] != "healthy":
                host_status = "at_risk"
        elif assigned is not None and node_id and assigned == node_id:
            if failed["node"]:
                host_status = "down"
        elif assigned is not None:
            host_status = "at_risk"
            reasons.append("unknown_host")
        elif failed["node"]:
            host_status = "down"

        primary_key, ordered = None, []
        if model == "auto":
            ordered = snap.ordered(cloud_local, category)
        elif model == "local":
            ordered = list(local_cands)
            if not ordered:
                reasons.append("local_not_configured")
        elif model in snap.by_key:
            primary_key = model
            primary = snap.by_key[model]
            rest = [] if primary["lane"] == "opencode" else \
                [c for c in snap.ordered(cloud_local, category)
                 if c["key"] != model]
            ordered = [primary] + rest
        else:
            bare = [c for c in snap.candidates if c["model"] == model]
            if len(bare) == 1:
                primary_key = bare[0]["key"]
                rest = [] if bare[0]["lane"] == "opencode" else \
                    [c for c in snap.ordered(cloud_local, category)
                     if c["key"] != primary_key]
                ordered = [bare[0]] + rest
            elif len(bare) > 1:
                reasons.append("ambiguous_model")
            elif model in snap.disabled_models:
                reasons.append("model_disabled")
            else:
                reasons.append("unknown_model")

        route = _route_result(snap, job_id, "job", ordered, failed,
                              unknown_failures, category=category,
                              private=private, public=public,
                              primary_key=primary_key,
                              host_status=host_status,
                              node_kills_candidates=not (
                                  assigned is not None and assigned == peer_id))
        if reasons and route["status"] in ("ok", "degraded"):
            route["status"] = "at_risk"
        if route["status"] == "down" and host_status != "down" and any(
                r in reasons for r in ("unknown_model", "ambiguous_model",
                                       "unknown_category",
                                       "local_not_configured")):
            route["status"] = "at_risk"
        if "model_disabled" in reasons and host_status != "down":
            route["status"] = "down"
        if primary_key and primary_key not in route["candidates"]:
            reasons.append("primary_ineligible")
            if route["status"] == "ok":
                route["status"] = "degraded"
        if host_status == "down":
            route["affected"] = True
        route.update({"model": model if _safe(model) else None,
                      "assigned_peer": assigned if assigned == peer_id else None,
                      "assigned_host": assigned, "reasons": reasons})
        out.append(route)
    return out


def single_points_of_failure(cfg, jobs=(), observations=None,
                            configured_providers=None, peer_last_seen=None,
                            now=None):
    """Entities whose sole loss empties a route/category/job (structural)."""
    return analyse_blast_radius(
        cfg, jobs=jobs, observations=observations,
        configured_providers=configured_providers,
        peer_last_seen=peer_last_seen, now=now)["single_points_of_failure"]


def format_blast_radius(report):
    """Plain-text rendering of a report dict; deterministic, secret-free."""
    if not isinstance(report, dict):
        raise BlastRadiusError("report must be a table")
    summary = report.get("summary") or {}
    scenario = report.get("scenario") or {}
    lines = [f"blast radius: {summary.get('status', 'unknown')}"]
    failures = [f"{f.get('kind')}:{f.get('id')}"
                for f in scenario.get("failures") or [] if isinstance(f, dict)]
    lines.append("failures: " + (", ".join(failures) or "none"))
    if scenario.get("unknown_failures"):
        lines.append("unknown failures (at-risk): "
                     + ", ".join(scenario["unknown_failures"]))
    for task, route in (report.get("categories") or {}).items():
        if route.get("status") != "ok":
            lines.append(
                f"category {task}: {route.get('status')} "
                f"lost={','.join(route.get('lost') or []) or '-'} "
                f"surviving={','.join(route.get('surviving_fallbacks') or []) or '-'} "
                f"at-risk={','.join(route.get('at_risk_fallbacks') or []) or '-'}")
    for job in report.get("jobs") or []:
        if job.get("status") != "ok":
            lines.append(
                f"job {job.get('id')}: {job.get('status')} "
                f"surviving={','.join(job.get('surviving_fallbacks') or []) or '-'}")
    for spof in report.get("single_points_of_failure") or []:
        lines.append(f"single point of failure: {spof.get('kind')}:{spof.get('id')}"
                     f" routes={','.join(spof.get('routes') or []) or '-'}")
    peer = report.get("peer") or {}
    if peer.get("configured"):
        lines.append(f"peer {peer.get('peer_id')}: {peer.get('status')} "
                     f"takeover={peer.get('takeover')}")
    return "\n".join(str(line).replace("\n", " ") for line in lines) + "\n"
