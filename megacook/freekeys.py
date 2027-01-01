"""Offline guided free-key helper.

Lists the official free providers, only the environment-variable names they
read and a constant signup label/URL.  It never makes network calls and never
holds, reads or prints a key value.  It is deliberately tiny so the installer
can show it without becoming a configuration wizard.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urlsplit

from .config import OFFICIAL

KEYLESS_LINE = (
    "No key yet? megacook installs and starts, but requests are refused until a "
    "free key is configured for an enabled provider (MEGACOOK_ENV_FILE overrides "
    "the default ~/.config/megacook/env key file; exported env vars are read first)."
)
ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


@dataclass(frozen=True)
class FreeKeyGuide:
    provider: str
    env: str
    label: str
    signup: str
    account_env: str = ""


FREE_KEY_GUIDE: tuple[FreeKeyGuide, ...] = (
    FreeKeyGuide("openrouter", "OPENROUTER_API_KEY",
                 "OpenRouter free models", "https://openrouter.ai/keys"),
    FreeKeyGuide("groq", "GROQ_API_KEY",
                 "Groq free tier", "https://console.groq.com/keys"),
    FreeKeyGuide("nvidia", "NVIDIA_API_KEY",
                 "NVIDIA build free tier", "https://build.nvidia.com"),
    FreeKeyGuide("cloudflare", "CLOUDFLARE_API_TOKEN",
                 "Cloudflare Workers AI free tier",
                 "https://dash.cloudflare.com/profile/api-tokens",
                 "CLOUDFLARE_ACCOUNT_ID"),
    FreeKeyGuide("gemini", "GEMINI_API_KEY",
                 "Google AI Studio free tier",
                 "https://aistudio.google.com/apikey"),
    FreeKeyGuide("cohere", "COHERE_API_KEY",
                 "Cohere free trial", "https://dashboard.cohere.com/api-keys"),
    FreeKeyGuide("zai", "ZAI_API_KEY",
                 "Z.ai free models", "https://z.ai/manage-apikey/apikey-list"),
    FreeKeyGuide("opencode-go", "OPENCODE_GO_API_KEY",
                 "OpenCode Go flat subscription (optional, not zero-cost)",
                 "https://opencode.ai/auth"),
)


def guide() -> tuple[FreeKeyGuide, ...]:
    """Return the built-in guide, in stable order."""
    return FREE_KEY_GUIDE


def env_var_names() -> tuple[str, ...]:
    """Every environment variable name the guide mentions, secrets never included."""
    names: list[str] = []
    for item in FREE_KEY_GUIDE:
        names.append(item.env)
        if item.account_env:
            names.append(item.account_env)
    return tuple(names)


def validate_guide() -> None:
    """Cheap invariant check: guide covers OFFICIAL exactly and entries are sane."""
    names = [item.provider for item in FREE_KEY_GUIDE]
    if len(names) != len(set(names)) or set(names) != set(OFFICIAL):
        raise ValueError("free-key guide does not match the OFFICIAL provider allowlist")
    for item in FREE_KEY_GUIDE:
        if not item.env or not ENV_NAME_RE.fullmatch(item.env):
            raise ValueError(f"{item.provider}: invalid env var name {item.env!r}")
        if item.account_env and not ENV_NAME_RE.fullmatch(item.account_env):
            raise ValueError(f"{item.provider}: invalid env var name {item.account_env!r}")
        if not item.label or not item.label.strip():
            raise ValueError(f"{item.provider}: empty signup label")
        url = urlsplit(item.signup)
        if (url.scheme != "https" or not url.netloc or " " in item.signup
                or any(c.isspace() for c in item.signup)):
            raise ValueError(f"{item.provider}: invalid signup URL {item.signup!r}")


def render_guide() -> str:
    """Plain-text signup list: provider, env var name only, constant label/URL."""
    validate_guide()
    lines = ["Free keys (optional; values go only in the key file or exported env vars):"]
    for item in FREE_KEY_GUIDE:
        env = item.env if not item.account_env else f"{item.env} + {item.account_env}"
        lines.append(f"  {item.provider}: {env}  -  {item.label}  -  {item.signup}")
    lines.append(KEYLESS_LINE)
    return "\n".join(lines)


def should_show_guide(stream, dry_run: bool = False, no_start: bool = False) -> bool:
    """Show the guide only on an interactive install, never in dry/no-start runs."""
    if dry_run or no_start or stream is None:
        return False
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except (ValueError, OSError):
        # A closed stream raises ValueError on isatty(); never abort the installer.
        return False


def render_install_hint(stream=None, dry_run: bool = False, no_start: bool = False) -> Iterable[str]:
    """Lines for the optional installer step; empty unless interactive."""
    if not should_show_guide(stream if stream is not None else sys.stdin, dry_run, no_start):
        return ()
    return tuple(render_guide().splitlines())


if __name__ == "__main__":
    print(render_guide())
