#!/usr/bin/env python3
"""Local post-install patch for the OpenHands CLI venv.

openhands 1.21 pins a conversation id as `prompt_cache_key` and sends it on
every chat-completions request.  The local megacook router rejects requests with
unknown top-level fields ("unsupported request fields: prompt_cache_key") so
every turn fails with LLMBadRequestError.  The field is an OpenAI-only caching
hint and is meaningless for our router, so drop it when building the request.

Re-run after `uv pip install --python venvs/openhands/bin/python openhands`.
Exits non-zero when a target file is missing or an anchor was not found, so
setup.sh cannot report success for a venv that was not patched.
"""
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent / "venvs/openhands/lib/python3.12/site-packages/openhands/sdk/llm/options"

PATCHES = {
    "chat_options.py": (
        '    if llm._prompt_cache_key:\n        out["prompt_cache_key"] = llm._prompt_cache_key\n',
        '    # [openhands-crew patch] local megacook router rejects prompt_cache_key\n'
        '    if llm._prompt_cache_key and False:\n        out["prompt_cache_key"] = llm._prompt_cache_key\n',
    ),
    "responses_options.py": (
        '    if llm._prompt_cache_key:\n        out["prompt_cache_key"] = llm._prompt_cache_key\n',
        '    # [openhands-crew patch] local megacook router rejects prompt_cache_key\n'
        '    if llm._prompt_cache_key and False:\n        out["prompt_cache_key"] = llm._prompt_cache_key\n',
    ),
}


LLM_PY = Path(__file__).resolve().parent / "venvs/openhands/lib/python3.12/site-packages/openhands/sdk/llm/llm.py"
# openhands' LLM model declares `extra_headers` but never passes it to litellm,
# so an OpenAI-compatible relay that needs an affinity header (OpenCode Go wants
# x-opencode-session on every request) cannot be configured by env. Inject the
# headers from OPENHANDS_EXTRA_HEADERS (JSON) at both litellm_completion sites.
LLM_OLD = "drop_params=self.drop_params,"
LLM_NEW = (
    'drop_params=self.drop_params,\n'
    '                    # [openhands-crew patch] extra request headers from env\n'
    '                    extra_headers=(json.loads(os.environ.get("OPENHANDS_EXTRA_HEADERS") or "{}") or None),'
)


def patch_llm_py() -> bool:
    """Return True when llm.py is patched (or already was); False on failure."""
    if not LLM_PY.is_file():
        print("ERROR llm.py: not found (openhands venv missing?)")
        return False
    text = LLM_PY.read_text()
    if "[openhands-crew patch] extra request headers" in text:
        print("already patched llm.py")
        return True
    n = text.count(LLM_OLD)
    if n == 0:
        print("ERROR llm.py: anchor not found (version drift?)")
        return False
    LLM_PY.write_text(text.replace(LLM_OLD, LLM_NEW))
    print(f"patched llm.py ({n} sites)")
    return True


def main() -> int:
    changed = 0
    failures: list[str] = []
    if not patch_llm_py():
        failures.append("llm.py")
    for name, (old, new) in PATCHES.items():
        p = BASE / name
        if not p.is_file():
            print(f"ERROR {name}: not found")
            failures.append(name)
            continue
        text = p.read_text()
        if new in text:
            print(f"already patched {name}")
            continue
        if old not in text:
            print(f"ERROR {name}: anchor not found (version drift?)")
            failures.append(name)
            continue
        p.write_text(text.replace(old, new, 1))
        changed += 1
        print(f"patched {name}")
    if failures:
        print(f"patch_openhands: FAILED {len(failures)} file(s) not patched: {', '.join(failures)}")
        return 1
    print(f"patch_openhands: ok ({changed} file(s) patched)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
