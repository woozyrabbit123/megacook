"""Docs-vs-code: every `megacook enable-provider <name>` example in the docs
must name a provider in the shipped config template.

`megacook/cli.py` refuses any other name with "unknown provider" (exit 2), so
an example naming a non-provider (e.g. a model id) sends the owner following
the recovery docs straight into an error.
"""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / "docs" / "cli-reference.md", ROOT / "PROVIDERS.md", ROOT / "README.md"]


def _documented_examples():
    found = []
    for doc in DOCS:
        for name in re.findall(r"megacook enable-provider ([A-Za-z0-9_-]+)",
                               doc.read_text(encoding="utf-8")):
            if name != "provider":  # the `<provider>` placeholder form
                found.append((doc.name, name))
    return found


def test_enable_provider_examples_name_shipped_providers():
    with open(ROOT / "megacook" / "config.toml", "rb") as fh:
        providers = set(tomllib.load(fh)["providers"])
    examples = _documented_examples()
    assert examples, "expected at least one enable-provider example in the docs"
    bad = [(doc, name) for doc, name in examples if name not in providers]
    assert not bad, (
        f"enable-provider example(s) name non-provider(s) {bad}; "
        f"shipped providers are {sorted(providers)}")
