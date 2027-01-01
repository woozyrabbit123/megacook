"""Jarvis consult: ask 2-3 browser chatbot seats on a question with full context.

Chatbots are an extension of the collective's reasoning, not a search box.  This package drives
logged-in browser surfaces over localhost CDP (ChatGPT, Gemini/AI Studio, Claude, Perplexity,
Grok, DeepSeek, Qwen, Kimi, z.ai), gives each seat a different job (propose / attack /
alternatives), makes them write real patches or tests, logs every consult, and enforces the
hard limits: no keys, passwords, ID numbers or health/benefits documents are ever sent; no
spending; free surfaces only; no captcha solvers or stealth.

Use the CLI::

    jarvis-consult seats
    jarvis-consult run --question "..." --context file.py --seats propose:aistudio,attack:perplexity
    jarvis-consult hook stuck --first-failure 2026-12-30T20:00:00Z --attempts 2
    jarvis-consult log record <id> --result verified-change --changed "..." --hit-for claude --verified
    jarvis-consult hitrate

Run deep dives, wording and pitfalls: ``README.md`` (section "Chatbot council",
``jarvis-consult``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "ROLES", "SURFACES", "STATE_HOME", "LEDGER_PATH", "CDP_URL", "EXIT_OK", "EXIT_USAGE",
    "EXIT_REFUSED", "EXIT_TRANSPORT", "MAX_PACK_CHARS", "Surface", "state_home", "ledger_path",
    "cdp_url",
]

STATE_HOME = "~/.hermes/state/jarvis-consult"
LEDGER_PATH = "~/.hermes/state/jarvis-consult.jsonl"
CDP_URL = "http://127.0.0.1:9222"

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_REFUSED = 3        # privacy guard, size cap or rate limits: nothing was sent
EXIT_TRANSPORT = 4      # no CDP endpoint, no usable seat, or every seat failed to deliver

# Context pack ceiling.  The pack refuses rather than truncates: a truncated context pack makes
# a seat answer about text it never saw, which reads exactly like a wrong answer.
MAX_PACK_CHARS = 40_000

ROLES = ("propose", "attack", "alternatives")


@dataclass(frozen=True)
class Surface:
    name: str
    label: str
    hosts: tuple[str, ...]
    base_url: str
    min_gap_seconds: int = 30
    max_per_hour: int = 6
    max_per_day: int = 24
    note: str = ""


# The consumer surfaces Zenith authorised for browser use on 2026-12-30 (CDP on localhost
# only, existing logged-in sessions only, code/public context only, never secrets or personal
# data).  Limits default to a handful an hour at human pace; override per surface in
# <STATE_HOME>/limits.json = {"surfaces": {"claude": {"max_per_hour": 4}}}.
SURFACES: dict[str, Surface] = {
    "gemini": Surface("gemini", "Gemini (AI Studio)",
                      ("aistudio.google.com", "gemini.google.com"),
                      "https://aistudio.google.com/prompts/new_chat", 30, 6, 24),
    "chatgpt": Surface("chatgpt", "ChatGPT", ("chatgpt.com", "chat.openai.com"),
                       "https://chatgpt.com/", 45, 4, 16, "sceptic seat by default"),
    "claude": Surface("claude", "Claude", ("claude.ai",), "https://claude.ai/", 45, 4, 16),
    "perplexity": Surface("perplexity", "Perplexity", ("perplexity.ai",),
                          "https://www.perplexity.ai/", 30, 6, 24),
    "deepseek": Surface("deepseek", "DeepSeek", ("chat.deepseek.com",),
                        "https://chat.deepseek.com/", 30, 6, 24),
    "qwen": Surface("qwen", "Qwen Chat", ("chat.qwen.ai",), "https://chat.qwen.ai/", 30, 6, 24),
    "grok": Surface("grok", "Grok", ("grok.com",), "https://grok.com/", 30, 6, 24),
    "kimi": Surface("kimi", "Kimi", ("kimi.com", "kimi.moonshot.cn"), "https://www.kimi.com/",
                    30, 6, 24),
    "zai": Surface("zai", "Z.ai (GLM)", ("chat.z.ai",), "https://chat.z.ai/", 30, 6, 24),
}

# CLI spellings that map onto a registry key (the ledger uses the registry key).
SURFACE_ALIASES = {
    "aistudio": "gemini",
    "ai-studio": "gemini",
    "ai_studio": "gemini",
    "google": "gemini",
    "glm": "zai",
    "z.ai": "zai",
    "qwen-chat": "qwen",
}

# Order used when `--seats auto` chooses surfaces for propose / attack / alternatives.
AUTO_PRIORITY = ("gemini", "chatgpt", "perplexity", "deepseek", "qwen", "grok", "claude",
                 "kimi", "zai")


def resolve_surface(name: str) -> str:
    """Map a CLI spelling (``aistudio``, ``glm``...) onto the registry key."""
    from .errors import UsageError

    key = (name or "").strip().lower()
    key = SURFACE_ALIASES.get(key, key)
    if key not in SURFACES:
        raise UsageError(
            f"unknown surface {name!r}; known: {', '.join(sorted(SURFACES))}")
    return key


def state_home() -> Path:
    return Path(os.environ.get("JARVIS_CONSULT_HOME", STATE_HOME)).expanduser()


def ledger_path() -> Path:
    return Path(os.environ.get("JARVIS_CONSULT_LEDGER", LEDGER_PATH)).expanduser()


def cdp_url() -> str:
    return os.environ.get("JARVIS_CONSULT_CDP", CDP_URL).rstrip("/")
