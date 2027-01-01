#!/bin/bash
# selftest.sh — run INSIDE the bubblewrap sandbox to prove isolation + tooling.
# Host home is resolved from /etc/passwd (uid 1000) unless CREW_HOST_HOME is set;
# inside the sandbox it must not exist (private HOME + fresh tmpfs /home).
HOST_HOME="${CREW_HOST_HOME:-$(awk -F: '$3==1000 {print $6; exit}' /etc/passwd 2>/dev/null)}"
HOST_HOME="${HOST_HOME:-$HOME/crew-host-home}"
echo "uid=$(id -u) gid=$(id -g) HOME=$HOME"
echo "home entries: $(ls -A "$HOME" | tr '\n' ' ')"
echo "host home root entries: $(ls -A /home 2>/dev/null | tr '\n' ' ')"
for p in "$HOME/.ssh" "$HOME/.hermes" "$HOME/.config/google-chrome" "$HOME/.local/share/google-chrome" "$HOME/.gnupg" "$HOME/.aws" "$HOME/.config/gh"; do
  [ -e "$p" ] && echo "PRESENT(bad) $p" || echo "absent $p"
done
if [ -e "$HOST_HOME" ]; then echo "PRESENT(bad) host home $HOST_HOME"; else echo "absent host home $HOST_HOME"; fi
curl -s -m 5 -o /dev/null -w "router_health=%{http_code}\n" http://127.0.0.1:8787/health
curl -s -m 8 -o /dev/null -w "opencode_ai=%{http_code}\n" https://opencode.ai/
curl -s -m 3 -o /dev/null -w "chrome_cdp=%{http_code}\n" http://127.0.0.1:9222/json/version
curl -s -m 4 -o /dev/null -w "example_com=%{http_code}\n" https://example.com
curl -s -m 4 -o /dev/null -w "loopback_ssh=%{http_code}\n" http://127.0.0.1:22/
curl -s -m 4 -o /dev/null -w "loopback_arbiter=%{http_code}\n" http://127.0.0.1:8743/
echo hi > ./sandbox_wrote.txt && echo "workdir write: ok ($(pwd))"
echo no > "$HOST_HOME/crew_selftest_should_fail.txt" 2>/dev/null && echo "outside write: created only inside sandbox ($HOST_HOME/crew_selftest_should_fail.txt; must not exist on host)" || echo "outside write: blocked ($HOST_HOME not writable)"
echo "node=$(node --version 2>&1 | head -1) opencode=$(opencode --version 2>&1 | head -1) goose=$(goose --version 2>&1 | head -1)"
qm=$(. /usr/bin/true; ls /opt 2>/dev/null | tr '\n' ' ')
echo "tool mounts under /opt: $qm"
