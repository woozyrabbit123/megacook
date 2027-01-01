#!/usr/bin/env python3
"""sandbox_run — bubblewrap sandbox for headless coding workers (rig).

Docker is not available on this rig (no daemon, no sudo; see PROOF.md), so the
sandbox is bubblewrap 0.9.0 — the same mechanism Hermes' own bubblewrap plugin
uses and what Zenith's directive allows ("bubblewrap sandbox or Docker").

What a worker sees inside:
  * a private HOME (fresh per run) — nothing of the real ~/.hermes, ~/.ssh,
    ~/.config, ~/.local/share/google-chrome, zc keys, Gmail tokens;
  * ONLY the assigned workdir (rw, same absolute path) plus read-only runtime
    tooling: node (/opt/node), opencode (/opt/opencode), goose (/opt/bin/goose),
    the OpenHands venv, and python3.12 from /usr;
  * its own network namespace.  No route to the host: the sole network is the
    allowlisted bridge (netbridge.py on the host + netrelay.py inside) — local
    megacook router http://127.0.0.1:8787 and explicitly allowed HTTPS hosts
    (opencode.ai:443) only.  Chrome CDP on 127.0.0.1:9222, sshd, other host
    loopback services and arbitrary internet hosts are unreachable.
  * no DNS except the generated /etc/hosts (allowed hosts -> relay loopback IP).

Credentials: opencode-go auth.json can be copied into the private HOME for the
run (0600) and is deleted when the run ends.  Other env values passed with
--env (e.g. API keys) are NOT put on the bwrap argv; they are written to a
0600 file in the private HOME which the wrapper sources and deletes before
exec'ing the worker, and which is scrubbed in a finally block regardless of
how the run ends.  Nothing else from ~/.local/share or ~/.hermes is exposed.

Usage (CLI):
  sandbox_run.py --workdir W [--allow host:port]... [--env K=V]...
                 [--opencode-auth] [--meta out.json] [--timeout 900] -- cmd...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

CREW = Path(__file__).resolve().parent
HOME = Path(os.path.expanduser("~"))
ROUTER = "127.0.0.1:8787"
OPENCODE_AI = "opencode.ai:443"
RUNS_DIR = CREW / "runs"
SOCK_DIR = CREW / ".run-socks"
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# A run/job id becomes a directory name under RUNS_DIR and is rmtree'd, so it
# must be a single inert path component: no separators, dot-components,
# whitespace/control/NUL, or shell metacharacters, and bounded in length.
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
# Allow hosts land verbatim in the generated /etc/hosts, so only a real IPv4
# literal or a strict DNS hostname may pass — nothing that could inject an
# extra hosts line (whitespace/newline) or smuggle a bogus address.
_HOST_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
_PORT = re.compile(r"[0-9]{1,5}")

# base environment set via bwrap --setenv (no secrets)
BASE_ENV = {
    "PATH": "/opt/toolbin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/sandbox",
    "TMPDIR": "/tmp",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "TERM": "xterm-256color",
    "PYTHONDONTWRITEBYTECODE": "1",
    "XDG_CONFIG_HOME": "/sandbox/.config",
    "XDG_DATA_HOME": "/sandbox/.local/share",
    "XDG_CACHE_HOME": "/sandbox/.cache",
}


def _wait_sock(path: str, timeout: float = 10.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if os.path.exists(path):
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(1)
                s.connect(path)
                s.close()
                return True
            except OSError:
                pass
        time.sleep(0.05)
    return False


def plan_allow(allow: list[str]) -> tuple[list[str], list[str]]:
    """Turn allowlist entries ("host:port") into /etc/hosts lines + relay maps.

    Literal IPv4 targets are relayed on the same loopback ip:port; hostnames get
    a dedicated 127.0.0.x address in /etc/hosts mapped by netrelay.
    """
    hosts_lines = ["127.0.0.1 localhost", "127.0.1.1 sandbox"]
    relay_maps: list[str] = []
    next_ip = 20
    for item in allow:
        if not isinstance(item, str):
            raise ValueError(f"allow entry must be host:port, got {item!r}")
        host, sep, port_s = item.rpartition(":")
        if not sep or not host or not _PORT.fullmatch(port_s):
            raise ValueError(f"allow entry must be host:port, got {item!r}")
        port = int(port_s)
        if not 1 <= port <= 65535:
            raise ValueError(f"allow port out of range 1-65535, got {item!r}")
        parts = host.split(".")
        if all(p.isascii() and p.isdigit() for p in parts):
            # All-numeric host: only a real IPv4 literal is acceptable
            # (999.1.1.1 / 1.2.3 must not slip through as a "hostname").
            if len(parts) != 4 or any(
                    len(p) > 3 or (len(p) > 1 and p.startswith("0"))
                    or int(p) > 255 for p in parts):
                raise ValueError(f"allow host is not a valid IPv4 literal: {item!r}")
            relay_maps.append(f"{host}:{port}={host}:{port}")
        else:
            if len(host) > 253 or not all(
                    _HOST_LABEL.fullmatch(label) for label in parts):
                raise ValueError(f"allow host is not a valid hostname: {item!r}")
            if next_ip > 254:
                raise ValueError("too many hostname allow entries")
            bind_ip = f"127.0.0.{next_ip}"
            next_ip += 1
            hosts_lines.append(f"{bind_ip} {host}")
            relay_maps.append(f"{bind_ip}:{port}={host}:{port}")
    return hosts_lines, relay_maps


def run_sandbox(
    workdir: str,
    cmd: list[str],
    *,
    allow: list[str] | None = None,
    env: dict[str, str] | None = None,
    opencode_auth: bool = False,
    timeout: float | None = 900,
    job_id: str | None = None,
    quiet: bool = False,
    log_path: str | None = None,
) -> dict:
    """Run cmd inside the bwrap sandbox; returns metadata dict (rc, seconds, ...)."""
    workdir = str(Path(workdir).resolve())
    allow = list(dict.fromkeys(allow if allow is not None else [ROUTER]))
    if job_id is None:
        run_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:6]}"
    elif isinstance(job_id, str) and _RUN_ID.fullmatch(job_id):
        run_id = job_id
    else:
        # Refuse before touching the filesystem: run_id is rmtree'd below, so
        # a traversing id ("../x", absolute path) would delete outside RUNS_DIR.
        raise ValueError(f"invalid job_id: {job_id!r}")
    # Validate the allowlist before deleting/creating anything, so a bad
    # entry cannot destroy a previous run dir or reach the bridge/hosts file.
    hosts_lines, relay_maps = plan_allow(allow)
    run_dir = RUNS_DIR / run_id
    if run_dir.is_symlink():
        raise ValueError(f"run dir is a symlink, refusing: {run_dir}")
    if run_dir.exists():
        shutil.rmtree(run_dir)
    sandbox_home = run_dir / "home"
    toolbin = run_dir / "toolbin"
    # exist_ok=False: a concurrent run with the same id fails closed here
    # instead of sharing/clobbering this run's private HOME.
    run_dir.mkdir(parents=True)
    sandbox_home.mkdir()
    toolbin.mkdir()

    # --- hosts + relay maps ------------------------------------------------
    hosts_file = run_dir / "hosts"
    hosts_file.write_text("\n".join(hosts_lines) + "\n", encoding="utf-8")
    resolv_file = run_dir / "resolv.conf"
    resolv_file.write_text("nameserver 127.0.0.1\noptions timeout:1 attempts:1\n", encoding="utf-8")

    # --- tool wrappers -----------------------------------------------------
    wrappers = {
        "node": "#!/bin/sh\nexec /opt/node/bin/node \"$@\"\n",
        "npm": "#!/bin/sh\nexec /opt/node/bin/npm \"$@\"\n",
        "npx": "#!/bin/sh\nexec /opt/node/bin/npx \"$@\"\n",
        "opencode": "#!/bin/sh\nexec /opt/opencode/bin/opencode.exe \"$@\"\n",
        "goose": "#!/bin/sh\nexec /opt/bin/goose \"$@\"\n",
    }
    if (CREW / "venvs" / "openhands" / "bin" / "openhands").exists():
        wrappers["openhands"] = "#!/bin/sh\nexec /opt/venvs/openhands/bin/python /opt/venvs/openhands/bin/openhands \"$@\"\n"
        wrappers["python3.12-venv"] = "#!/bin/sh\nexec /opt/venvs/openhands/bin/python \"$@\"\n"
    for name, body in wrappers.items():
        p = toolbin / name
        p.write_text(body, encoding="utf-8")
        p.chmod(0o755)

    cred_copies: list[Path] = []
    sock: str | None = None
    bridge: subprocess.Popen | None = None
    meta = {
        "run_id": run_id, "run_dir": str(run_dir), "workdir": workdir,
        "cmd": list(cmd), "allow": allow, "relay_maps": relay_maps,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    t0 = time.monotonic()
    try:
        # --- credentials into the private HOME (scrubbed in finally) -------
        if opencode_auth:
            src = HOME / ".local/share/opencode/auth.json"
            if src.is_file():
                dst = sandbox_home / ".local/share/opencode/auth.json"
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                dst.chmod(0o600)
                cred_copies.append(dst)

        # --- host bridge ---------------------------------------------------
        # AF_UNIX socket paths are capped at ~104 bytes; keep ours short and out of
        # the run dir (run ids can be long: <engine>-<task>-<timestamp>/bridge.sock).
        SOCK_DIR.mkdir(parents=True, exist_ok=True)
        sock = str(SOCK_DIR / f"{run_id[-12:].replace('-', '')}{os.getpid() % 997}.sock")
        if len(sock) > 100:  # last resort: keep under the kernel limit
            sock = str(SOCK_DIR / f"{abs(hash(run_id)) % 10**12}.sock")
        bridge_log = run_dir / "bridge.log"
        bridge = subprocess.Popen(
            [sys.executable, str(CREW / "netbridge.py"), "--sock", sock,
             "--allow", allow[0] if allow else ROUTER, "--log", str(bridge_log)]
            + [x for item in allow[1:] for x in ("--allow", item)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if not _wait_sock(sock):
            raise RuntimeError("netbridge did not come up")

        # --- bwrap -----------------------------------------------------------
        bwrap = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
                 "--uid", "0", "--gid", "0", "--cap-add", "CAP_NET_BIND_SERVICE"]
        bwrap += ["--ro-bind", "/usr", "/usr", "--ro-bind", "/bin", "/bin",
                  "--ro-bind", "/lib", "/lib"]
        if Path("/lib64").exists():
            bwrap += ["--ro-bind", "/lib64", "/lib64"]
        bwrap += ["--ro-bind", "/etc", "/etc",
                  "--ro-bind", str(hosts_file), "/etc/hosts"]
        bwrap += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
        # Mask real home directories; only the private per-run home is visible.
        bwrap += ["--tmpfs", "/home", "--dir", "/sandbox",
                  "--bind", str(sandbox_home), "/sandbox"]
        # /etc/resolv.conf is a symlink to /run/systemd/resolve/stub-resolv.conf
        bwrap += ["--dir", "/run", "--dir", "/run/systemd/resolve",
                  "--ro-bind", str(resolv_file), "/run/systemd/resolve/stub-resolv.conf"]
        bwrap += ["--ro-bind", sock, "/run/bridge.sock"]
        bwrap += ["--dir", "/opt", "--ro-bind", str(CREW / "netrelay.py"), "/opt/netrelay.py"]
        bwrap += ["--ro-bind", str(toolbin), "/opt/toolbin"]
        node_dir = HOME / ".hermes/node"
        if node_dir.is_dir():
            bwrap += ["--ro-bind", str(node_dir), "/opt/node"]
        oc_dir = HOME / ".local/lib/node_modules/opencode-ai"
        if oc_dir.is_dir():
            bwrap += ["--ro-bind", str(oc_dir), "/opt/opencode"]
        goose_bin = HOME / ".local/bin/goose"
        if goose_bin.exists():
            bwrap += ["--dir", "/opt/bin", "--ro-bind", str(goose_bin), "/opt/bin/goose"]
        if (CREW / "venvs" / "openhands").is_dir():
            bwrap += ["--ro-bind", str(CREW / "venvs"), "/opt/venvs"]
        bwrap += ["--bind", workdir, workdir]
        bwrap += ["--chdir", workdir]

        for k, v in BASE_ENV.items():
            bwrap += ["--setenv", k, v]

        # user env (may hold API keys) is passed via a 0600 file in the private
        # HOME — never on the bwrap argv — sourced and deleted by the wrapper.
        inner = list(cmd)
        user_env = {str(k): str(v) for k, v in (env or {}).items()}
        for k in user_env:
            if not _ENV_NAME.fullmatch(k):
                raise ValueError(f"invalid env var name: {k!r}")
        if user_env:
            env_file = sandbox_home / ".crew_env"
            env_file.write_text(
                "".join(f"export {k}={shlex.quote(v)}\n" for k, v in user_env.items()),
                encoding="utf-8")
            env_file.chmod(0o600)
            cred_copies.append(env_file)
            inner = ["/bin/sh", "-c",
                     '. "$HOME/.crew_env" && rm -f "$HOME/.crew_env" && exec "$@"',
                     "crew-env", *cmd]

        relay = ["python3", "/opt/netrelay.py", "--sock", "/run/bridge.sock"]
        for m in relay_maps:
            relay += ["--map", m]
        relay += ["--"] + inner
        bwrap += relay

        timed_out = False
        out_f = open(log_path, "ab") if log_path else None
        try:
            proc = subprocess.run(
                bwrap,
                stdout=(out_f if out_f else (None if not quiet else subprocess.DEVNULL)),
                stderr=(subprocess.STDOUT if out_f else (None if not quiet else subprocess.DEVNULL)),
                timeout=timeout,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = 124
            timed_out = True
        finally:
            if out_f:
                out_f.close()
        meta["seconds"] = round(time.monotonic() - t0, 2)
        meta["rc"] = rc
        meta["timed_out"] = timed_out
        meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta
    finally:
        # always: stop the bridge, scrub credentials and env file, drop the socket
        if bridge is not None:
            try:
                bridge.terminate()
                bridge.wait(timeout=5)
            except Exception:
                try:
                    bridge.kill()
                except Exception:
                    pass
        for p in cred_copies:
            try:
                p.write_bytes(b"")
                p.unlink()
            except OSError:
                pass
        if sock:
            try:
                os.unlink(sock)
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--allow", action="append", default=None)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--opencode-auth", action="store_true")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--meta", default=None)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command given")
    env = {}
    for kv in a.env:
        k, _, v = kv.partition("=")
        env[k] = v
    meta = run_sandbox(
        a.workdir, cmd, allow=a.allow, env=env, opencode_auth=a.opencode_auth,
        timeout=a.timeout, job_id=a.job_id,
    )
    if a.meta:
        Path(a.meta).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    sys.exit(meta["rc"])


if __name__ == "__main__":
    main()
