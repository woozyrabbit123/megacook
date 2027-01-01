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
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time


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


def serve_conn(conn: socket.socket, sock_path: str, host: str, port: int):
    try:
        up = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        up.settimeout(15)
        up.connect(sock_path)
        up.sendall((json.dumps({"host": host, "port": port}) + "\n").encode())
        up.settimeout(None)
        conn.settimeout(None)
        pump(conn, up)
    except Exception:
        try:
            conn.close()
        except OSError:
            pass


def listener(bind_ip: str, bind_port: int, sock_path: str, host: str, port: int, ready: threading.Event):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((bind_ip, bind_port))
    srv.listen(64)
    ready.set()
    while True:
        try:
            conn, _ = srv.accept()
        except OSError:
            time.sleep(0.1)
            continue
        threading.Thread(target=serve_conn, args=(conn, sock_path, host, port), daemon=True).start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sock", default="/run/bridge.sock")
    ap.add_argument("--map", action="append", default=[], help="BINDIP:PORT=HOST:PORT")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]

    threads = []
    for m in a.map:
        left, _, right = m.partition("=")
        bind_ip, _, bind_port = left.rpartition(":")
        host, _, port = right.rpartition(":")
        ev = threading.Event()
        t = threading.Thread(
            target=listener, args=(bind_ip, int(bind_port), a.sock, host, int(port), ev), daemon=True
        )
        t.start()
        if not ev.wait(5):
            sys.stderr.write(f"netrelay: failed to bind {bind_ip}:{bind_port}\n")
            return 111
        threads.append(t)

    proc = subprocess.run(cmd)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
