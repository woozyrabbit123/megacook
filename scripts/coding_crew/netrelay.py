#!/usr/bin/env python3
"""netrelay — inside-sandbox loopback listeners that tunnel to netbridge.

Runs inside the bwrap sandbox's private network namespace.  For every
--map BINDIP:PORT=HOST:PORT it listens on BINDIP:PORT (loopback) and forwards
each accepted connection over /run/bridge.sock to the host-side netbridge,
asking it to connect to HOST:PORT.  Then it execs the worker command as a
child and exits with the child's code.

The sandbox has no DNS and no route: hostnames only resolve through the
/etc/hosts the wrapper writes (allowed hosts point at the relay's loopback
address), so the worker can reach exactly the allowlisted destinations.

Loopback-only is enforced, not just documented: every map is validated
(bind IP in 127.0.0.0/8 or ::1, ports 1-65535, hostname charset) and the
worker command checked BEFORE anything binds, so a bad map or an empty
command refuses cleanly with no listener left up — even if this is ever
run outside the private netns.  Concurrent connections are capped and
idle ones reaped, so a worker cannot exhaust relay threads/FDs.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import math
import re
import socket
import subprocess
import sys
import threading
import time

MAX_MAPS = 64
MAX_CONNECTIONS_DEFAULT = 64
MAX_CONNECTIONS_LIMIT = 1024
IDLE_TIMEOUT_DEFAULT = 600.0
IDLE_TIMEOUT_LIMIT = 86400.0
CONNECT_TIMEOUT = 15.0

_HOST_LABEL = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\Z")


def _parse_port(text: str, what: str) -> int:
    if not text.isdigit() or len(text) > 5:
        raise ValueError(f"{what} port must be a number 1-65535, got {text!r}")
    port = int(text)
    if not 1 <= port <= 65535:
        raise ValueError(f"{what} port must be 1-65535, got {port}")
    return port


def _validate_host(host: str) -> str:
    if not host or len(host) > 253:
        raise ValueError(f"invalid destination host {host!r}")
    if any(not _HOST_LABEL.match(label) for label in host.split(".")):
        raise ValueError(f"invalid destination host {host!r}")
    return host


def parse_map(text: str) -> tuple[str, int, str, int]:
    """Parse and validate one BINDIP:PORT=HOST:PORT map (fail closed).

    BINDIP must be a loopback IP literal: 127.0.0.0/8 (the sandbox uses
    127.0.0.20+ aliases) or [::1].  Anything else — 0.0.0.0, a LAN
    address, a hostname — is refused so the tunnel can never be exposed
    beyond loopback.
    """
    left, sep, right = text.partition("=")
    if not sep or not left or not right or "=" in right:
        raise ValueError(f"map must be BINDIP:PORT=HOST:PORT, got {text!r}")
    if left.startswith("["):
        end = left.find("]")
        if end < 0 or not left[end + 1:].startswith(":"):
            raise ValueError(f"map must be [BINDIP]:PORT=HOST:PORT, got {text!r}")
        bind_ip, bind_port_s = left[1:end], left[end + 2:]
    else:
        bind_ip, sep, bind_port_s = left.rpartition(":")
        if not sep:
            raise ValueError(f"map must be BINDIP:PORT=HOST:PORT, got {text!r}")
    try:
        addr = ipaddress.ip_address(bind_ip)
    except ValueError:
        raise ValueError(
            f"bind address must be a loopback IP literal, got {bind_ip!r}") from None
    if not addr.is_loopback:
        raise ValueError(f"refusing non-loopback bind address {bind_ip!r}")
    host, sep, port_s = right.rpartition(":")
    if not sep:
        raise ValueError(f"map must be BINDIP:PORT=HOST:PORT, got {text!r}")
    return (str(addr), _parse_port(bind_port_s, "bind"),
            _validate_host(host), _parse_port(port_s, "destination"))


def pump(a: socket.socket, b: socket.socket,
         idle_timeout: float = IDLE_TIMEOUT_DEFAULT):
    """Relay both ways; close both ends after idle_timeout with no traffic."""
    activity = [time.monotonic()]
    lock = threading.Lock()
    poll = max(0.05, min(1.0, idle_timeout / 4))

    def idle_expired() -> bool:
        with lock:
            return time.monotonic() - activity[0] >= idle_timeout

    def touch():
        with lock:
            activity[0] = time.monotonic()

    def send_all(dst, data) -> bool:
        view = memoryview(data)
        while view:
            try:
                sent = dst.send(view)
            except (socket.timeout, TimeoutError):
                if idle_expired():
                    return False
                continue
            except OSError:
                return False
            if sent <= 0:
                return False
            view = view[sent:]
            touch()
        return True

    def one(src, dst):
        try:
            src.settimeout(poll)
            dst.settimeout(poll)
            while not idle_expired():
                try:
                    data = src.recv(65536)
                except (socket.timeout, TimeoutError):
                    continue
                if not data:
                    break
                touch()
                if not send_all(dst, data):
                    break
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    t = threading.Thread(target=one, args=(b, a), daemon=True)
    t.start()
    one(a, b)
    t.join(timeout=5)
    for s in (a, b):
        try:
            s.close()
        except OSError:
            pass


def serve_conn(conn: socket.socket, sock_path: str, host: str, port: int,
               idle_timeout: float = IDLE_TIMEOUT_DEFAULT):
    try:
        up = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        up.settimeout(CONNECT_TIMEOUT)
        up.connect(sock_path)
        up.sendall((json.dumps({"host": host, "port": port}) + "\n").encode())
        pump(conn, up, idle_timeout)
    except Exception:
        try:
            conn.close()
        except OSError:
            pass


def make_listener(bind_ip: str, bind_port: int) -> socket.socket:
    """Bind one loopback listener (re-validated here, defence in depth)."""
    addr = ipaddress.ip_address(bind_ip)
    if not addr.is_loopback:
        raise ValueError(f"refusing non-loopback bind address {bind_ip!r}")
    family = socket.AF_INET6 if addr.version == 6 else socket.AF_INET
    srv = socket.socket(family, socket.SOCK_STREAM)
    try:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((bind_ip, bind_port))
        srv.listen(64)
    except BaseException:
        srv.close()
        raise
    return srv


def serve_listener(srv: socket.socket, sock_path: str, host: str, port: int,
                   slots: threading.BoundedSemaphore,
                   idle_timeout: float = IDLE_TIMEOUT_DEFAULT):
    while True:
        try:
            conn, _ = srv.accept()
        except OSError:
            time.sleep(0.1)
            continue
        if not slots.acquire(blocking=False):
            # At cap: refuse immediately instead of queueing unbounded
            # threads/FDs behind a worker that opens connections forever.
            try:
                conn.close()
            except OSError:
                pass
            continue

        def run(conn=conn):
            try:
                serve_conn(conn, sock_path, host, port, idle_timeout)
            finally:
                slots.release()

        threading.Thread(target=run, daemon=True).start()


def listener(bind_ip: str, bind_port: int, sock_path: str, host: str, port: int,
             ready: threading.Event,
             slots: threading.BoundedSemaphore | None = None,
             idle_timeout: float = IDLE_TIMEOUT_DEFAULT):
    srv = make_listener(bind_ip, bind_port)
    ready.set()
    serve_listener(srv, sock_path, host, port,
                   slots or threading.BoundedSemaphore(MAX_CONNECTIONS_DEFAULT),
                   idle_timeout)


def _bounded_int(low: int, high: int):
    def parse(text: str) -> int:
        try:
            value = int(text, 10)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"must be an integer {low}-{high}") from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"must be {low}-{high}, got {value}")
        return value
    return parse


def _bounded_float(low: float, high: float):
    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"must be a number in ({low}, {high}]") from None
        if not math.isfinite(value) or not low < value <= high:
            raise argparse.ArgumentTypeError(
                f"must be in ({low}, {high}], got {text!r}")
        return value
    return parse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sock", default="/run/bridge.sock")
    ap.add_argument("--map", action="append", default=[],
                    help="BINDIP:PORT=HOST:PORT")
    ap.add_argument("--max-connections",
                    type=_bounded_int(1, MAX_CONNECTIONS_LIMIT),
                    default=MAX_CONNECTIONS_DEFAULT,
                    help="cap on concurrent relayed connections")
    ap.add_argument("--idle-timeout",
                    type=_bounded_float(0, IDLE_TIMEOUT_LIMIT),
                    default=IDLE_TIMEOUT_DEFAULT,
                    help="close connections idle this many seconds")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]

    # Validate everything before binding anything: a bad map or an empty
    # command must refuse cleanly with no listener left up.
    if not cmd:
        sys.stderr.write("netrelay: no worker command given\n")
        return 2
    if not a.sock:
        sys.stderr.write("netrelay: --sock must not be empty\n")
        return 2
    if len(a.map) > MAX_MAPS:
        sys.stderr.write(f"netrelay: too many --map entries (max {MAX_MAPS})\n")
        return 2
    try:
        maps = [parse_map(m) for m in a.map]
    except ValueError as exc:
        sys.stderr.write(f"netrelay: {exc}\n")
        return 2
    binds = [(bind_ip, bind_port) for bind_ip, bind_port, _, _ in maps]
    if len(set(binds)) != len(binds):
        sys.stderr.write("netrelay: duplicate bind address in --map entries\n")
        return 2

    # Bind all listeners synchronously; on any failure close the ones
    # already bound rather than leaving a partial set up.
    servers = []
    try:
        for bind_ip, bind_port, _host, _port in maps:
            servers.append(make_listener(bind_ip, bind_port))
    except (OSError, ValueError) as exc:
        for srv in servers:
            srv.close()
        sys.stderr.write(f"netrelay: failed to bind: {exc}\n")
        return 111

    slots = threading.BoundedSemaphore(a.max_connections)
    for srv, (_bind_ip, _bind_port, host, port) in zip(servers, maps):
        threading.Thread(
            target=serve_listener,
            args=(srv, a.sock, host, port, slots, a.idle_timeout),
            daemon=True,
        ).start()

    try:
        proc = subprocess.run(cmd)
    except OSError as exc:
        sys.stderr.write(f"netrelay: cannot run worker command: {exc}\n")
        return 127
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
