#!/usr/bin/env bash
# Remove the megacook install (services, units, runtime). Keeps the key file
# ~/.config/megacook and the state in ~/.local/state/megacook.
set -euo pipefail

if [[ "$(id -u)" -eq 0 ]]; then
  echo "Run uninstall.sh as your normal user, not root." >&2
  exit 1
fi

SHARE="$HOME/.local/share/megacook"
UNITS="$HOME/.config/systemd/user"
BIN="$HOME/.local/bin/megacook"
AGENTS="$HOME/Library/LaunchAgents"

# systemd (Linux, WSL with systemd)
if command -v systemctl >/dev/null 2>&1; then
  systemctl --user disable --now megacook-backup.timer megacook-heartbeat.service \
    megacook-autoscaler.service megacook-router.service 2>/dev/null || true
fi

# launchd (macOS)
if [[ "$(uname -s)" == "Darwin" ]] && command -v launchctl >/dev/null 2>&1; then
  for label in com.megacook.router com.megacook.autoscaler; do
    launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
    rm -f "$AGENTS/$label.plist"
  done
fi

for unit in megacook-router.service megacook-autoscaler.service megacook-heartbeat.service \
            megacook-backup.service megacook-backup.timer megacook-alert@.service; do
  rm -f "$UNITS/$unit"
  rm -rf "$UNITS/$unit.d"
done

if command -v systemctl >/dev/null 2>&1; then
  systemctl --user daemon-reload 2>/dev/null || true
  systemctl --user reset-failed megacook-autoscaler.service megacook-router.service \
    megacook-heartbeat.service 2>/dev/null || true
fi

if [[ -L "$BIN" ]]; then
  target="$(readlink "$BIN")"
  if [[ "$target" == "$SHARE/venv/bin/megacook" || "$target" == "$SHARE/megacook-runner" ]]; then
    rm -f "$BIN"
  fi
fi
rm -rf "$SHARE"

echo "megacook removed. Preserved ~/.config/megacook and ~/.local/state/megacook"
echo "(preserving state keeps today's quota counts if you reinstall)."
echo "Restore Hermes' previous model endpoint and worker cap manually."
echo "Linger was left unchanged; disable only if no other user service needs it:"
echo "  loginctl disable-linger $(id -un)"
