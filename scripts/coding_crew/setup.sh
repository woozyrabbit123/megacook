#!/bin/bash
# setup.sh — install the user-space parts of the sandboxed coding crew (no sudo).
#
# Needs: bwrap (bubblewrap), python3, node, uv, a GitHub token for gh (only for PRs).
# Installs into $CREW_DIR (default: this script's directory):
#   venvs/openhands   OpenHands CLI (python 3.12) + local patch_openhands.py
#   ~/.local/bin/goose  goose CLI (aaif-goose/goose stable channel)
set -euo pipefail

CREW_DIR="${CREW_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$CREW_DIR"

command -v bwrap >/dev/null || { echo "bwrap missing: apt install bubblewrap (needs root)"; exit 1; }
command -v uv >/dev/null || { echo "uv missing (~/.hermes/bin/uv)"; exit 1; }

# goose CLI
if ! command -v goose >/dev/null || [ ! -x "$HOME/.local/bin/goose" ]; then
  echo "== installing goose CLI"
  curl -fsSL https://github.com/aaif-goose/goose/releases/download/stable/download_cli.sh -o download_cli.sh
  GOOSE_BIN_DIR="$HOME/.local/bin" CONFIGURE=false bash download_cli.sh
fi
"$HOME/.local/bin/goose" --version

# OpenHands CLI in its own venv (SDK expects py3.12; system python3.12)
if [ ! -x venvs/openhands/bin/openhands ]; then
  echo "== installing openhands CLI (python 3.12 venv)"
  uv venv --python /usr/bin/python3.12 venvs/openhands
  uv pip install --python venvs/openhands/bin/python openhands authlib
fi
python3 patch_openhands.py || { echo "ERROR: patch_openhands.py failed; OpenHands would fail on its first LLM call (not reporting done)" >&2; exit 1; }
echo "== done: bwrap=$(command -v bwrap) goose=$("$HOME/.local/bin/goose" --version 2>&1 | tail -1) openhands=$("$CREW_DIR/venvs/openhands/bin/python" -c 'import importlib.metadata as m; print(m.version("openhands"))' 2>/dev/null || echo ok)"
