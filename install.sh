#!/usr/bin/env bash
# megacook one-command installer — Linux, macOS and WSL.
#
#   bash install.sh                # install, detect the rig, start the services
#   bash install.sh --dry-run      # detect and print the plan, write nothing
#   bash install.sh --no-start     # install files and units, start nothing
#   bash install.sh --system       # classic root-owned /etc/megacook/config.toml (sudo)
#   bash install.sh --force-config # rewrite an existing config
#
# Needs Python 3.11+ (only to run the installer and megacook itself; no
# packages are downloaded).  The steps live in megacook/provision.py so they
# are covered by the test suite.
set -euo pipefail

if [[ "$(id -u)" -eq 0 ]]; then
  echo "Run install.sh as your normal user, not root." >&2
  exit 1
fi

SRC="$(cd -- "$(dirname -- "$0")" && pwd)"

usage() {
  # Print the header comment block: every leading '#' line after the shebang,
  # stopping at the first line that is not a comment (no hardcoded line range).
  awk 'NR == 1 { next }
       /^#/ { sub(/^# ?/, ""); print; next }
       { exit }' "$0"
}

case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
esac

PY=""
for cand in python3 python3.13 python3.12 python3.11; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      PY="$cand"
      break
    fi
  fi
done
if [[ -z "$PY" ]]; then
  have="not found"
  if command -v python3 >/dev/null 2>&1; then have="$(python3 --version 2>&1)"; fi
  echo "megacook needs Python 3.11 or newer (python3: $have)." >&2
  echo "  Debian/Ubuntu (3.11+ in repos): sudo apt install python3 python3-venv" >&2
  echo "  Ubuntu 22.04 (default python3 is 3.10): sudo add-apt-repository ppa:deadsnakes/ppa && sudo apt install python3.11 python3.11-venv" >&2
  echo "  Fedora:        sudo dnf install python3" >&2
  echo "  macOS:         brew install python@3.12  (or https://www.python.org/downloads/)" >&2
  exit 1
fi

PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}" exec "$PY" -m megacook.provision --src "$SRC" "$@"
