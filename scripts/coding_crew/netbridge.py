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
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time


def log_line(log_path, msg):
    if not log_path:
        return
    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}\n")
    except OSError:
        pass


def pump(a: socket.socket, b: socket.socket):
    def one(src, dst):
        try:
            while True:
                data = src.recv(65536)
                if not data:
                    break
                dst.sendall(data)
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


def handle(conn: socket.socket, allow: set, log_path):
    try:
        conn.settimeout(10)
        buf = b""
        while b"\n" not in buf and len(buf) < 512:
            chunk = conn.recv(256)
            if not chunk:
                return
            buf += chunk
        line, _, rest = buf.partition(b"\n")
        req = json.loads(line.decode("utf-8"))
        host = str(req.get("host", ""))
        port = int(req.get("port", 0))
        if (host, port) not in allow:
            log_line(log_path, f"DENY {host}:{port}")
            conn.sendall(b'{"ok": false, "error": "not allowed"}\n')
            return
        log_line(log_path, f"ALLOW {host}:{port}")
        upstream = socket.create_connection((host, port), timeout=15)
        upstream.settimeout(None)
        conn.settimeout(None)
        if rest:
            upstream.sendall(rest)
        pump(conn, upstream)
    except Exception as e:  # noqa: BLE001 - bridge must never crash the run
        log_line(log_path, f"ERR {type(e).__name__}: {e}")
        try:
            conn.close()
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sock", required=True)
    ap.add_argument("--allow", action="append", default=[], help="host:port (host may be an IP)")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()

    allow = set()
    for item in a.allow:
        host, _, port = item.rpartition(":")
        allow.add((host, int(port)))

    try:
        os.unlink(a.sock)
    except FileNotFoundError:
        pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(a.sock)
    os.chmod(a.sock, 0o600)
    srv.listen(64)
    log_line(a.log, f"bridge up sock={a.sock} allow={sorted(allow)}")
    while True:
        try:
            conn, _ = srv.accept()
        except OSError:
            time.sleep(0.1)
            continue
        threading.Thread(target=handle, args=(conn, allow, a.log), daemon=True).start()


if __name__ == "__main__":
    sys.exit(main())
