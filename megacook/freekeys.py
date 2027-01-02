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
PROVIDER_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")
# Bounds for printed guide fields.  The shipped entries are far below all
# of these; the caps stop a malformed entry flooding the installer's
# terminal, and the printable-ASCII rule stops forged guide lines and
# terminal-escape injection through a label or signup URL.
MAX_ENV_NAME_LEN = 128
MAX_LABEL_LEN = 120
MAX_SIGNUP_LEN = 512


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
    """Every environment variable name the guide mentions, secrets never included.

    Validates first: a malformed guide fails closed instead of handing
    callers duplicate or non-string names.
    """
    validate_guide()
    names: list[str] = []
    for item in FREE_KEY_GUIDE:
        names.append(item.env)
        if item.account_env:
            names.append(item.account_env)
    return tuple(names)


def _printable_ascii(value: str, *, allow_space: bool = False) -> bool:
    low = 0x20 if allow_space else 0x21
    return all(low <= ord(c) <= 0x7E for c in value)


def _valid_signup_url(signup: str) -> bool:
    """A plain public https signup page: no credentials, query or fragment.

    The URL is printed to the terminal for the user to type, so anything
    ambiguous (userinfo, backslashes, non-public or malformed hosts, bad
    ports) is refused rather than rendered.
    """
    if not signup or len(signup) > MAX_SIGNUP_LEN:
        return False
    if not _printable_ascii(signup) or "\\" in signup:
        return False
    try:
        url = urlsplit(signup)
        port = url.port
    except ValueError:
        return False
    if (url.scheme != "https" or not url.netloc or url.username
            or url.password or url.query or url.fragment
            or "@" in url.netloc):
        return False
    if port is not None and not 1 <= port <= 65535:
        return False
    host = url.hostname
    if not host or host != host.lower() or "." not in host:
        return False
    labels = host.split(".")
    if len(host) > 253 or any(len(label) > 63
                               or not HOST_LABEL_RE.fullmatch(label)
                               for label in labels):
        return False
    # Final label must be alphabetic: rejects bare IPs and numeric TLDs.
    return labels[-1].isalpha() and len(labels[-1]) >= 2


def validate_guide() -> None:
    """Cheap invariant check: guide covers OFFICIAL exactly and entries are sane.

    Fails closed with ValueError for every malformed entry (never a raw
    TypeError/AttributeError), and error messages never echo the offending
    value, which may itself carry credentials or terminal escapes.
    """
    if not isinstance(FREE_KEY_GUIDE, (tuple, list)):
        raise ValueError("free-key guide is not a sequence of entries")
    for item in FREE_KEY_GUIDE:
        if not isinstance(item, FreeKeyGuide):
            raise ValueError("free-key guide entry is not a FreeKeyGuide")
        if not all(isinstance(field, str) for field in
                   (item.provider, item.env, item.label, item.signup,
                    item.account_env)):
            raise ValueError("free-key guide entry has a non-string field")
    names = [item.provider for item in FREE_KEY_GUIDE]
    if len(names) != len(set(names)) or set(names) != set(OFFICIAL):
        raise ValueError("free-key guide does not match the OFFICIAL provider allowlist")
    seen_env: set[str] = set()
    for item in FREE_KEY_GUIDE:
        if not PROVIDER_RE.fullmatch(item.provider):
            raise ValueError("free-key guide entry has an invalid provider name")
        for env_name, required in ((item.env, True), (item.account_env, False)):
            if not env_name:
                if required:
                    raise ValueError(f"{item.provider}: empty env var name")
                continue
            if (len(env_name) > MAX_ENV_NAME_LEN
                    or not ENV_NAME_RE.fullmatch(env_name)):
                raise ValueError(f"{item.provider}: invalid env var name")
            if env_name in seen_env:
                raise ValueError(
                    f"{item.provider}: env var name already used by another entry")
            seen_env.add(env_name)
        if (not item.label or item.label != item.label.strip()
                or len(item.label) > MAX_LABEL_LEN
                or not _printable_ascii(item.label, allow_space=True)):
            raise ValueError(f"{item.provider}: invalid signup label")
        if not _valid_signup_url(item.signup):
            raise ValueError(f"{item.provider}: invalid signup URL")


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
    try:
        isatty = getattr(stream, "isatty", None)
        if not callable(isatty):
            return False
        return bool(isatty())
    except Exception:
        # A closed/broken stream may raise anything from isatty() (or even
        # from attribute access / truth-testing its result); the optional
        # guide must never abort the installer.
        return False


def render_install_hint(stream=None, dry_run: bool = False, no_start: bool = False) -> Iterable[str]:
    """Lines for the optional installer step; empty unless interactive."""
    if not should_show_guide(stream if stream is not None else sys.stdin, dry_run, no_start):
        return ()
    return tuple(render_guide().splitlines())



def export_guide(fmt: str = "json") -> str:
    """Export the free-key guide as json/markdown/env-template.

    Names and constant signup URLs only -- never a key value. The env
    template has empty values, ready to paste into the key file.
    """
    validate_guide()
    if fmt == "json":
        import json
        return json.dumps([{
            "provider": item.provider, "env": item.env,
            "account_env": item.account_env or None,
            "label": item.label, "signup": item.signup,
        } for item in FREE_KEY_GUIDE], indent=2)
    if fmt == "markdown":
        lines = ["| Provider | Env var | Signup |", "| --- | --- | --- |"]
        for item in FREE_KEY_GUIDE:
            env = item.env if not item.account_env else f"{item.env} + {item.account_env}"
            label = item.label.replace("|", "\\|")
            lines.append(f"| {item.provider} | `{env}` | [{label}]({item.signup}) |")
        return "\n".join(lines)
    if fmt == "env":
        lines = ["# megacook free keys: fill in values, keep this file private (0600)"]
        for item in FREE_KEY_GUIDE:
            lines.append(f"# {item.label} - {item.signup}")
            lines.append(f"{item.env}=")
            if item.account_env:
                lines.append(f"{item.account_env}=")
        return "\n".join(lines)
    raise ValueError(f"unknown export format {fmt!r}; want json, markdown or env")

def main(argv=None) -> int:
    """python3 -m megacook.freekeys [--format text|json|markdown|env]"""
    import argparse
    parser = argparse.ArgumentParser(prog="megacook freekeys",
        description="Offline free-key guide (names only, no values)")
    parser.add_argument("--format", default="text",
                        choices=("text", "json", "markdown", "env"))
    args = parser.parse_args(argv)
    print(render_guide() if args.format == "text" else export_guide(args.format))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
