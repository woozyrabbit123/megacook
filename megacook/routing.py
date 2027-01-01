from __future__ import annotations

from .privacy import header_map, message_texts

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


def classify_task(body, headers, cfg) -> str:
    hint = task_hint(body, headers)
    if hint in TASK_CLASSES:
        return hint
    data = body if isinstance(body, dict) else {}
    text = "\n".join(message_texts(data.get("messages")))
    lowered = text.lower()
    routing = cfg.get("routing") or {}
    long_chars = int(routing.get("long_context_chars", 12000))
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
    p = cfg["providers"].get(provider) or {}
    allowed = p.get("allowed_classes")
    if not allowed:
        return True
    return task in allowed


def order_for_task(cfg, store, models, ranked, task):
    """Prefer configured models for the class, then the remaining ranked free models."""
    prefer = ((cfg.get("routing") or {}).get("prefer") or {}).get(task) or []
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
    adaptive = (cfg.get("adaptive") or {}).get("enabled", True)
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
