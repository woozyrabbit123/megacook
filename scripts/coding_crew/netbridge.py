#!/usr/bin/env python3
"""netbridge — allowlisted TCP bridge for a bubblewrap sandbox (host side).

The sandbox runs with its own network namespace (bwrap --unshare-net), so the
only network it has is its loopback.  Inside the sandbox a tiny relay
(netrelay.py) listens on one loopback ip:port per allowlisted destination and
forwards each connection over an AF_UNIX socket bound into the sandbox.

This process owns the unix socket.  For each connection it reads one JSON line
{"host": ..., "port": ...}, refuses anything not in the allowlist, then pipes
the bytes to the real destination.  Result: a worker can reach exactly the
destinations listed (e.g. the local megacook router and opencode.ai:443) and
nothing else on the rig — not Chrome CDP on 127.0.0.1:9222, not sshd, not
other host loopback services, not arbitrary internet hosts.

The sandbox side is untrusted, so connections are bounded: a cap on
concurrent handled connections, an absolute handshake deadline, and an idle
deadline (no bytes in either direction) after which a connection is reaped.
Request fields are strictly validated and never logged unsanitised.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import socket
import stat
import sys
import threading
import time

MAX_CONNECTIONS_DEFAULT = 64
IDLE_TIMEOUT_DEFAULT = 600.0
HANDSHAKE_TIMEOUT = 10.0
MAX_REQUEST_BYTES = 512
_HOST_RE = re.compile(r"^[A-Za-z0-9._:\[\]-]{1,253}$")


def _sanitise(msg) -> str:
    """One physical log line: no control characters from untrusted input."""
    return "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in str(msg))[:512]


def log_line(log_path, msg):
    if not log_path:
        return
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                    f"{_sanitise(msg)}\n")
    except OSError:
        pass


def _valid_host(host) -> bool:
    return isinstance(host, str) and bool(_HOST_RE.match(host))


def _valid_port(port) -> bool:
    # bool is an int subclass; float/str spellings must not alias a real port.
    return type(port) is int and 1 <= port <= 65535


def pump(a: socket.socket, b: socket.socket, idle_timeout=IDLE_TIMEOUT_DEFAULT):
    """Pipe both ways; reap when no bytes move in either direction.

    Activity is shared across directions so a long one-way stream (e.g. an
    LLM response while the client sends nothing) is not cut off.
    """
    poll = max(0.05, min(1.0, idle_timeout / 4))
    for s in (a, b):
        s.settimeout(poll)
    activity = [time.monotonic()]
    lock = threading.Lock()

    def touch():
        with lock:
            activity[0] = time.monotonic()

    def idle_expired():
        with lock:
            return time.monotonic() - activity[0] >= idle_timeout

    def one(src, dst):
        try:
            while True:
                try:
                    data = src.recv(65536)
                except (socket.timeout, TimeoutError):
                    if idle_expired():
                        # Reap both directions, not just this one.
                        for s in (a, b):
                            try:
                                s.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                        return
                    continue
                if not data:
                    break
                touch()
                # Manual send loop: a poll timeout mid-send must not lose
                # bytes or kill a slow-but-progressing transfer.
                view = memoryview(data)
                while view:
                    try:
                        sent = dst.send(view)
                    except (socket.timeout, TimeoutError):
                        if idle_expired():
                            raise OSError("idle timeout")
                        continue
                    if not sent:
                        raise OSError("connection closed")
                    view = view[sent:]
                    touch()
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


def handle(conn: socket.socket, allow: set, log_path,
           idle_timeout=IDLE_TIMEOUT_DEFAULT):
    try:
        deadline = time.monotonic() + HANDSHAKE_TIMEOUT
        buf = b""
        while b"\n" not in buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or len(buf) > MAX_REQUEST_BYTES:
                return
            conn.settimeout(remaining)
            chunk = conn.recv(256)
            if not chunk:
                return
            buf += chunk
        line, _, rest = buf.partition(b"\n")
        try:
            if len(line) > MAX_REQUEST_BYTES:
                raise ValueError("request too large")
            req = json.loads(line.decode("utf-8"))
            if not isinstance(req, dict):
                raise ValueError("request is not an object")
        except ValueError:
            log_line(log_path, "DENY invalid request")
            conn.settimeout(5)
            conn.sendall(b'{"ok": false, "error": "not allowed"}\n')
            return
        host, port = req.get("host"), req.get("port")
        if not _valid_host(host) or not _valid_port(port) \
                or (host, port) not in allow:
            # Never echo untrusted fields into the log (log-line forgery).
            if _valid_host(host) and _valid_port(port):
                log_line(log_path, f"DENY {host}:{port}")
            else:
                log_line(log_path, "DENY invalid request")
            conn.settimeout(5)
            conn.sendall(b'{"ok": false, "error": "not allowed"}\n')
            return
        log_line(log_path, f"ALLOW {host}:{port}")
        upstream = socket.create_connection((host, port), timeout=15)
        try:
            if rest:
                upstream.settimeout(15)
                upstream.sendall(rest)
            pump(conn, upstream, idle_timeout)
        finally:
            try:
                upstream.close()
            except OSError:
                pass
    except Exception as e:  # noqa: BLE001 - bridge must never crash the run
        # Exception text can embed untrusted input; log_line sanitises it,
        # but keep only the type for request-shaped failures.
        log_line(log_path, f"ERR {type(e).__name__}")
    finally:
        try:
            conn.close()
        except OSError:
            pass


def _parse_allow(item):
    host, sep, port = item.rpartition(":")
    if not sep or not _valid_host(host) or not port.isdigit() \
            or not _valid_port(int(port)):
        raise argparse.ArgumentTypeError(f"invalid --allow {item!r} (want host:port)")
    return (host, int(port))


def _bounded_int(lo, hi):
    def parse(value):
        try:
            n = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not an integer: {value!r}")
        if str(n) != value.strip() or not lo <= n <= hi:
            raise argparse.ArgumentTypeError(f"must be an integer in [{lo}, {hi}]")
        return n
    return parse


def _bounded_float(lo, hi):
    def parse(value):
        try:
            n = float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {value!r}")
        if not math.isfinite(n) or not lo < n <= hi:
            raise argparse.ArgumentTypeError(f"must be finite and in ({lo}, {hi}]")
        return n
    return parse


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sock", required=True)
    ap.add_argument("--allow", action="append", default=[], type=_parse_allow,
                    help="host:port (host may be an IP)")
    ap.add_argument("--log", default=None)
    ap.add_argument("--max-connections", type=_bounded_int(1, 1024),
                    default=MAX_CONNECTIONS_DEFAULT,
                    help="cap on concurrent handled connections")
    ap.add_argument("--idle-timeout", type=_bounded_float(0, 86400),
                    default=IDLE_TIMEOUT_DEFAULT,
                    help="seconds with no bytes in either direction before reaping")
    a = ap.parse_args(argv)
    allow = set(a.allow)

    # Only ever remove a stale socket. A regular file, symlink or anything
    # else at the path is not ours to delete: fail closed and leave it intact.
    try:
        st = os.lstat(a.sock)
    except FileNotFoundError:
        pass
    except OSError as e:
        print(f"netbridge: cannot stat socket path: {type(e).__name__}",
              file=sys.stderr)
        return 2
    else:
        if not stat.S_ISSOCK(st.st_mode):
            print("netbridge: socket path exists and is not a socket; refusing",
                  file=sys.stderr)
            return 2
        try:
            os.unlink(a.sock)
        except OSError as e:
            print(f"netbridge: cannot remove stale socket: {type(e).__name__}",
                  file=sys.stderr)
            return 2
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    # Restrictive umask before bind: no permissive window before chmod.
    old_umask = os.umask(0o177)
    try:
        srv.bind(a.sock)
    finally:
        os.umask(old_umask)
    os.chmod(a.sock, 0o600)
    srv.listen(64)
    log_line(a.log, f"bridge up sock={a.sock} allow={sorted(allow)}")
    slots = threading.BoundedSemaphore(a.max_connections)
    while True:
        try:
            conn, _ = srv.accept()
        except OSError:
            time.sleep(0.1)
            continue
        if not slots.acquire(blocking=False):
            # Beyond the cap: close immediately rather than spawn a thread.
            # Not logged per-connection, so refusals cannot flood the log.
            try:
                conn.close()
            except OSError:
                pass
            continue

        def run(conn=conn):
            try:
                handle(conn, allow, a.log, a.idle_timeout)
            finally:
                slots.release()

        try:
            threading.Thread(target=run, daemon=True).start()
        except RuntimeError:
            slots.release()
            try:
                conn.close()
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main())
