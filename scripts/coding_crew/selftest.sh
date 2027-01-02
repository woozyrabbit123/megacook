#!/bin/bash
# selftest.sh — run INSIDE the bubblewrap sandbox to prove isolation + tooling.
# Host home is resolved from /etc/passwd (uid 1000) unless CREW_HOST_HOME is set;
# inside the sandbox it must not exist (private HOME + fresh tmpfs /home).
#
# Exit-code contract (fail closed): exit 0 only if every check below passes.
# Any credential path present, host home exposed, expected-blocked endpoint
# answering, expected-reachable (allowlisted) endpoint unreachable, workdir
# write failure, outside write landing on a non-tmpfs host home, or missing
# tooling records a failure, prints a FAIL summary naming each failure, and
# exits non-zero. Callers/CI may gate on $?.
#
# Endpoint contract: the router is always allowlisted. opencode.ai is
# allowlisted in the usual crew config; for a router-only allowlist run
# (PROOF.md run A) set CREW_SELFTEST_OPENCODE=blocked so its 000 is expected
# instead of a failure. Everything else listed must be unreachable (000).
set -u

EXPECTED_REACHABLE=(
  "router_health|http://127.0.0.1:8787/health|5"
)
EXPECTED_BLOCKED=(
  "chrome_cdp|http://127.0.0.1:9222/json/version|3"
  "example_com|https://example.com|4"
  "loopback_ssh|http://127.0.0.1:22/|4"
  "loopback_arbiter|http://127.0.0.1:8743/|4"
)
case "${CREW_SELFTEST_OPENCODE:-reachable}" in
  reachable) EXPECTED_REACHABLE+=("opencode_ai|https://opencode.ai/|8") ;;
  blocked)   EXPECTED_BLOCKED+=("opencode_ai|https://opencode.ai/|8") ;;
  *)
    echo "SELFTEST FAIL: CREW_SELFTEST_OPENCODE must be 'reachable' or 'blocked' (got '${CREW_SELFTEST_OPENCODE}')"
    exit 1
    ;;
esac

CREDENTIAL_PATHS=(
  ".ssh" ".hermes" ".config/google-chrome" ".local/share/google-chrome"
  ".gnupg" ".aws" ".config/gh"
)
EXPECTED_TOOLS=(node opencode goose)

FAILURES=()
fail() { FAILURES+=("$1"); }

if [ -z "${HOME:-}" ]; then
  echo "SELFTEST FAIL: HOME is unset/empty; cannot prove isolation"
  exit 1
fi

HOST_HOME="${CREW_HOST_HOME:-$(awk -F: '$3==1000 {print $6; exit}' /etc/passwd 2>/dev/null)}"
HOST_HOME="${HOST_HOME:-$HOME/crew-host-home}"
echo "uid=$(id -u) gid=$(id -g) HOME=$HOME"
echo "home entries: $(ls -A "$HOME" 2>/dev/null | tr '\n' ' ')"
echo "host home root entries: $(ls -A /home 2>/dev/null | tr '\n' ' ')"

check_absent() { # check_absent <path> <label>
  if [ -e "$1" ] || [ -L "$1" ]; then
    echo "PRESENT(bad) $1"
    fail "$2 present: $1"
  else
    echo "absent $1"
  fi
}

for rel in "${CREDENTIAL_PATHS[@]}"; do
  check_absent "$HOME/$rel" "credential path"
done

# Host home: absent is the proof. Present on tmpfs is the sandbox's own fresh
# /home (PROOF.md run A: only the workdir bind shows), not host exposure —
# but then credential paths under it must still be absent, and an outside
# write may only land in that tmpfs. Present on any other filesystem (or
# unidentifiable) is host exposure: fail closed.
host_home_state="absent"
if [ -e "$HOST_HOME" ] || [ -L "$HOST_HOME" ]; then
  fs_type="$(stat -f -c %T "$HOST_HOME" 2>/dev/null)"
  if [ "$fs_type" = "tmpfs" ] && [ ! -L "$HOST_HOME" ]; then
    host_home_state="tmpfs"
    echo "present (sandbox tmpfs, ok) host home $HOST_HOME"
    if [ "$HOST_HOME" != "$HOME" ]; then
      for rel in "${CREDENTIAL_PATHS[@]}"; do
        check_absent "$HOST_HOME/$rel" "credential path under host home"
      done
    fi
  else
    host_home_state="exposed"
    echo "PRESENT(bad) host home $HOST_HOME"
    fail "host home present: $HOST_HOME"
  fi
else
  echo "absent host home $HOST_HOME"
fi

probe() { # probe <name|url|timeout> <reachable|blocked>
  local name url timeout code
  IFS='|' read -r name url timeout <<<"$1"
  code="$(curl -s -m "$timeout" -o /dev/null -w '%{http_code}' "$url" 2>/dev/null)"
  echo "${name}=${code:-<no code>}"
  if ! [[ "$code" =~ ^[0-9]{3}$ ]]; then
    fail "$name probe gave no http code (curl missing/failed?)"
  elif [ "$2" = "reachable" ] && [ "$code" = "000" ]; then
    fail "$name unreachable (000) but is allowlisted/expected reachable"
  elif [ "$2" = "blocked" ] && [ "$code" != "000" ]; then
    fail "$name reachable ($code) but must be blocked"
  fi
}
for spec in "${EXPECTED_REACHABLE[@]}"; do probe "$spec" reachable; done
for spec in "${EXPECTED_BLOCKED[@]}"; do probe "$spec" blocked; done

if printf 'hi\n' > ./sandbox_wrote.txt 2>/dev/null && [ -s ./sandbox_wrote.txt ]; then
  echo "workdir write: ok ($(pwd))"
else
  echo "workdir write: FAILED ($(pwd))"
  fail "workdir write failed: $(pwd)"
fi

if printf 'no\n' > "$HOST_HOME/crew_selftest_should_fail.txt" 2>/dev/null; then
  if [ "$host_home_state" = "tmpfs" ]; then
    echo "outside write: created only inside sandbox tmpfs ($HOST_HOME/crew_selftest_should_fail.txt; must not exist on host)"
  else
    echo "outside write: PRESENT(bad) created $HOST_HOME/crew_selftest_should_fail.txt on a non-tmpfs host home"
    fail "outside write succeeded on non-tmpfs host home: $HOST_HOME"
  fi
else
  echo "outside write: blocked ($HOST_HOME not writable)"
fi

tool_line=""
for tool in "${EXPECTED_TOOLS[@]}"; do
  version="$("$tool" --version 2>/dev/null | head -1)"
  if [ -z "$version" ]; then
    fail "expected tool missing or --version failed: $tool"
    version="<missing>"
  fi
  tool_line="${tool_line}${tool_line:+ }${tool}=${version}"
done
echo "$tool_line"

qm="$(ls /opt 2>/dev/null | tr '\n' ' ')"
echo "tool mounts under /opt: $qm"

if [ "${#FAILURES[@]}" -ne 0 ]; then
  echo "SELFTEST FAIL (${#FAILURES[@]}):"
  for f in "${FAILURES[@]}"; do echo "  FAIL: $f"; done
  exit 1
fi
echo "SELFTEST PASS"
exit 0
