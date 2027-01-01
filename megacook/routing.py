from __future__ import annotations

import math

from .privacy import header_map, message_texts

DEFAULT_LONG_CONTEXT_CHARS = 12000
# Far above any text that can exist in memory; capping keeps a huge (but
# otherwise valid) threshold from overflowing float conversions downstream
# while preserving its meaning: nothing real reaches it.
MAX_LONG_CONTEXT_CHARS = 1_000_000_000

TASK_CLASSES = (
    "code", "long_context", "reasoning", "chat",
    "drafting", "summarising", "extraction", "second_opinion", "review",
    "routing", "approval", "review_gate", "security", "feedback", "rating",
)

DECISION_CLASSES = frozenset({"routing", "approval", "review_gate", "security"})

CODE_HINTS = ("```", "def ", "class ", "function ", "import ", "SELECT ", "#include", "console.log")
REASON_HINTS = ("step by step", "reason carefully", "prove that", "chain of thought")
DRAFT_HINTS = ("draft ", "write a ", "compose ")
SUMMARY_HINTS = ("summarise", "summarize", "tl;dr", "in brief")
EXTRACT_HINTS = ("extract ", "list the fields", "pull out")
SECOND_HINTS = ("second opinion", "double-check", "sanity check")


def _section(cfg, name) -> dict:
    """Config section ``name`` as a dict; anything malformed degrades to {}."""
    if not isinstance(cfg, dict):
        return {}
    section = cfg.get(name)
    return section if isinstance(section, dict) else {}


def _long_context_chars(routing) -> int:
    """Validated long-context threshold; invalid values use the default.

    Config validation already requires an int >= 1, but routing must not
    crash classification (or classify everything long_context) if a malformed
    value reaches it anyway: bool, non-numeric, NaN/inf and zero/negative
    values fall back to the documented default, huge values are capped.
    """
    value = routing.get("long_context_chars", DEFAULT_LONG_CONTEXT_CHARS)
    if isinstance(value, bool):
        return DEFAULT_LONG_CONTEXT_CHARS
    if isinstance(value, float):
        if not math.isfinite(value) or value < 1:
            return DEFAULT_LONG_CONTEXT_CHARS
        value = int(value) if value <= MAX_LONG_CONTEXT_CHARS \
            else MAX_LONG_CONTEXT_CHARS
    elif isinstance(value, str):
        text = value.strip()
        digits = text[1:] if text[:1] in "+-" else text
        if not (digits.isascii() and digits.isdigit()):
            return DEFAULT_LONG_CONTEXT_CHARS
        if text.startswith("-") or not digits.strip("0"):
            return DEFAULT_LONG_CONTEXT_CHARS
        # Length-check before int(): absurdly long digit strings hit
        # Python's int conversion limit instead of simply being huge.
        value = MAX_LONG_CONTEXT_CHARS if len(digits.lstrip("0")) > 10 \
            else int(digits, 10)
    elif not isinstance(value, int):
        return DEFAULT_LONG_CONTEXT_CHARS
    if value < 1:
        return DEFAULT_LONG_CONTEXT_CHARS
    return min(value, MAX_LONG_CONTEXT_CHARS)


def classify_task(body, headers, cfg) -> str:
    hint = task_hint(body, headers)
    if hint in TASK_CLASSES:
        return hint
    data = body if isinstance(body, dict) else {}
    text = "\n".join(message_texts(data.get("messages")))
    lowered = text.lower()
    long_chars = _long_context_chars(_section(cfg, "routing"))
    if len(text) >= long_chars:
        return "long_context"
    if data.get("reasoning_effort") or any(h in lowered for h in REASON_HINTS):
        return "reasoning"
    if data.get("tools") or any(h.lower() in lowered for h in CODE_HINTS):
        return "code"
    if any(h in lowered for h in SECOND_HINTS):
        return "second_opinion"
    if any(h in lowered for h in EXTRACT_HINTS):
        return "extraction"
    if any(h in lowered for h in SUMMARY_HINTS):
        return "summarising"
    if any(h in lowered for h in DRAFT_HINTS):
        return "drafting"
    return "chat"


def task_hint(body, headers) -> str:
    h = header_map(headers)
    value = h.get("x-megacook-task")
    if isinstance(value, str) and value.strip():
        return value.strip().lower().replace("-", "_")
    meta = body.get("metadata") if isinstance(body, dict) else None
    if isinstance(meta, dict):
        task = meta.get("task") or meta.get("megacook_task")
        if isinstance(task, str) and task.strip():
            return task.strip().lower().replace("-", "_")
    return ""


def provider_allows(cfg, provider, task) -> bool:
    """Whether ``provider`` may serve ``task`` under its class restriction.

    Absent/empty ``allowed_classes`` means unrestricted, as before. Anything
    else is a safety boundary and fails closed: only a list/tuple/set of
    non-empty strings is honoured, so a bare string can never substring-match
    (``review`` via ``"review_gate"``) and a malformed value allows nothing
    instead of crashing or widening the restriction.
    """
    if not isinstance(cfg, dict):
        return False
    if "providers" not in cfg:
        return True
    providers = cfg["providers"]
    if not isinstance(providers, dict) or not isinstance(provider, str):
        return False
    if provider not in providers:
        return True
    p = providers[provider]
    if not isinstance(p, dict):
        return False
    if "allowed_classes" not in p:
        return True
    allowed = p["allowed_classes"]
    if not isinstance(allowed, (list, tuple, set, frozenset)):
        return False
    if not allowed:
        return True
    if any(not isinstance(c, str) or not c or c != c.strip() for c in allowed):
        return False
    return isinstance(task, str) and task in allowed


def _prefer_keys(cfg, task) -> list:
    """Configured preference keys for ``task``; malformed shapes degrade to [].

    Only a list/tuple of non-empty, unpadded strings is honoured (matching
    config validation): a bare string or a list holding non-strings is
    ignored whole rather than iterated character-by-character or crashing
    on an unhashable entry.
    """
    prefer = _section(cfg, "routing").get("prefer")
    if not isinstance(prefer, dict) or not isinstance(task, str):
        return []
    keys = prefer.get(task)
    if not isinstance(keys, (list, tuple)):
        return []
    if any(not isinstance(k, str) or not k or k != k.strip() for k in keys):
        return []
    return list(keys)


def order_for_task(cfg, store, models, ranked, task):
    """Prefer configured models for the class, then the remaining ranked free models."""
    if not isinstance(cfg, dict):
        cfg = {}
    prefer = _prefer_keys(cfg, task)
    by_key = {f"{p}/{m}": (p, m) for p, m in models}
    ordered = []
    seen = set()
    for key in prefer:
        pair = by_key.get(key)
        if pair and pair not in seen and provider_allows(cfg, pair[0], task):
            ordered.append(pair)
            seen.add(pair)
    for pair in ranked:
        if pair not in seen and provider_allows(cfg, pair[0], task):
            ordered.append(pair)
            seen.add(pair)
    return adaptive_order(cfg, store, ordered)


def adaptive_order(cfg, store, ordered):
    """Move providers with recent 429s or slow responses behind healthy ones.

    `ordered` is the task-preference / model-ranking list. The reorder is stable:
    among healthy providers the configured preference and the model ranking still
    decide everything. Availability stays a primary key, so failover still starts
    with models the store knows it can call right now, and a demoted provider is
    only delayed — never removed — so it still serves when nothing healthy can.
    """
    if not ordered:
        return list(ordered)
    adaptive = True
    if isinstance(cfg, dict) and "adaptive" in cfg:
        section = cfg["adaptive"]
        # A malformed section or non-boolean flag degrades to the ranked
        # order instead of raising or guessing at the operator's intent.
        if not isinstance(section, dict):
            return list(ordered)
        flag = section.get("enabled", True)
        if not isinstance(flag, bool):
            return list(ordered)
        adaptive = flag
    health = store.provider_health([p for p, _ in ordered]) if adaptive else {}
    # Provider rate-limit header feedback (issue #246): a model whose fresh
    # headers say nearly exhausted moves later for auto, before a 429.
    # Demote-only, never removed; priority.low_quota_fraction = 0 disables.
    # Independent of [adaptive] enabled: it has its own opt-out.
    low = set()
    if hasattr(store, "low_quota_models"):
        try:
            low = store.low_quota_models(ordered)
        except Exception:  # ordering hint only; never fail routing on it
            low = set()
    if not adaptive and not low:
        return list(ordered)

    def key(pair):
        provider, mid = pair
        demoted = 1 if (health.get(provider) or {}).get("demoted") else 0
        available = 0 if store.status(provider, mid)["available"] else 1
        nearly_out = 1 if f"{provider}/{mid}" in low else 0
        return (available, demoted, nearly_out)

    return sorted(ordered, key=key)
