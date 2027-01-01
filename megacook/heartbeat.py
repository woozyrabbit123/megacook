from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import math
import os
import signal
import stat
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .alert import clear_alert, raise_alert
from .config import state_dir
from .hooks import run_command, secret_names
from .private_fs import atomic_write_text
from .sendguard import reserve_external_send

log = logging.getLogger("megacook")

MAX_BODY = 8192


class HeartbeatError(ValueError):
    pass


def canonical(payload: dict) -> bytes:
    body = {k: payload[k] for k in payload if k != "mac"}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def sign_payload(payload: dict, secret: str) -> str:
    return hmac.new(secret.encode(), canonical(payload), hashlib.sha256).hexdigest()


def encode_message(node_id, ts, seq, status, secret) -> dict:
    payload = {"node_id": node_id, "ts": ts, "seq": seq, "status": status}
    payload["mac"] = sign_payload(payload, secret)
    return payload


SPLIT_BRAIN_WARNING = (
    "WARNING: takeover_command is set. A partition can make both nodes believe the peer "
    "is down. Only takeover_priority=primary may run takeover; keep takeover off unless "
    "exactly one node is primary."
)


def decode_message(message, secret, now, max_skew, expected_node) -> dict:
    if not isinstance(message, dict):
        raise HeartbeatError("heartbeat must be an object")
    mac = message.get("mac")
    if not isinstance(mac, str) or not mac:
        raise HeartbeatError("heartbeat mac missing")
    if not mac.isascii() or not expected_node.isascii():
        raise HeartbeatError("heartbeat mac mismatch")
    expected = sign_payload(message, secret)
    try:
        matched = hmac.compare_digest(mac, expected)
    except (TypeError, ValueError):
        raise HeartbeatError("heartbeat mac mismatch") from None
    if not matched:
        raise HeartbeatError("heartbeat mac mismatch")
    node_id = message.get("node_id")
    if node_id != expected_node:
        raise HeartbeatError("heartbeat node_id mismatch")
    try:
        ts = float(message["ts"])
        seq = int(message["seq"])
    except (KeyError, TypeError, ValueError) as e:
        raise HeartbeatError("heartbeat timestamp or sequence is invalid") from e
    if abs(now - ts) > max_skew:
        raise HeartbeatError("heartbeat timestamp outside allowed skew")
    if seq < 1:
        raise HeartbeatError("heartbeat sequence is invalid")
    status = message.get("status")
    if not isinstance(status, dict):
        raise HeartbeatError("heartbeat status must be an object")
    return {"node_id": node_id, "ts": ts, "seq": seq, "status": status, "mac": mac}


def classify_peer(last_ts, now, interval, miss_threshold, down_threshold) -> str:
    if last_ts is None:
        return "unknown"
    age = now - last_ts
    if age >= interval * down_threshold:
        return "down"
    if age >= interval * miss_threshold:
        return "degraded"
    return "healthy"


class FileTransport:
    def __init__(self, shared_dir, node_id, peer_id):
        self.dir = Path(shared_dir).expanduser()
        self.node_id = node_id
        self.peer_id = peer_id

    def _ensure(self):
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.dir, 0o700)

    def publish(self, message):
        self._ensure()
        path = self.dir / f"{self.node_id}.json"
        atomic_write_text(path, json.dumps(message, sort_keys=True) + "\n")

    def fetch_peer(self):
        path = self.dir / f"{self.peer_id}.json"
        if path.is_symlink() or not path.is_file():
            return None
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return None


class Heartbeat:
    def __init__(self, cfg, env=None, clock=time.time, health=None):
        self.cfg = cfg
        self.h = cfg["heartbeat"]
        self.env = os.environ if env is None else env
        self.clock = clock
        self.health = health
        self.seq = 0
        self.peer_status = "disabled" if not self.h.get("enabled") else "unknown"
        self.last_peer_ts = None
        self.last_peer_seq = 0
        self.last_peer_seen = None
        self.watch_started = None
        self.last_tick = None
        self.last_message = None
        self.server = None
        self.server_thread = None
        self.peer_url = self.h.get("peer_url", "")
        self._lock = threading.Lock()
        # Serialises state snapshots and writes.  Never held across _lock, so
        # callers that already hold _lock (_accept_peer) cannot deadlock.
        self._save_lock = threading.Lock()
        if self.h.get("enabled"):
            secret = (self.env.get(self.h["secret_env"]) or "").strip()
            if not secret:
                raise HeartbeatError(f"heartbeat secret environment variable {self.h['secret_env']} is missing")
            self.secret = secret
        else:
            self.secret = ""
        self.transport = FileTransport(self.h["shared_dir"], self.h["node_id"], self.h["peer_id"])
        self.last_peer_status = {}
        self.fresh_peer = False
        self.down_ticks = 0
        self.takeover_disabled = False
        self.peer_role_verified = False
        self.takeover_done = False
        self._load_state()
        if self.h.get("enabled") and (self.h.get("takeover_command") or ""):
            log.warning("%s", SPLIT_BRAIN_WARNING)

    def _state_path(self):
        directory = Path(self.cfg["server"]["state_dir"]).expanduser()
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        return directory / f"heartbeat-state-{self.h['node_id']}.json"

    def _load_state(self):
        path = self._state_path()
        if path.is_symlink() or not path.is_file():
            return
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        try:
            self.seq = max(self.seq, int(data.get("seq", 0)))
            self.last_peer_seq = int(data.get("peer_seq", 0))
            ts = data.get("peer_ts")
            self.last_peer_ts = None if ts is None else float(ts)
            self.takeover_disabled = bool(data.get("takeover_disabled"))
            self.peer_role_verified = bool(data.get("peer_role_verified"))
            self.takeover_done = bool(data.get("takeover_done"))
            role = data.get("peer_role")
            if isinstance(role, dict):
                self.last_peer_status = role
        except (TypeError, ValueError):
            return

    def _save_state(self):
        # Snapshot and replace under one lock so a slower saver can never
        # overwrite a newer snapshot (which would regress seq / peer_seq).
        with self._save_lock:
            path = self._state_path()
            payload = {
                "seq": self.seq,
                "peer_seq": self.last_peer_seq,
                "peer_ts": self.last_peer_ts,
                "takeover_disabled": self.takeover_disabled,
                "peer_role_verified": self.peer_role_verified,
                "takeover_done": self.takeover_done,
                "peer_role": self.last_peer_status,
            }
            data = (json.dumps(payload, sort_keys=True) + "\n").encode()
            fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
            try:
                os.fchmod(fd, 0o600)
                try:
                    os.write(fd, data)
                    os.fsync(fd)
                finally:
                    os.close(fd)
                    fd = -1
                os.replace(tmp, path)
                os.chmod(path, 0o600)
                dir_fd = os.open(str(path.parent), os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except BaseException:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise

    def _probe_health(self):
        if self.health is not None:
            try:
                return self.health() or {}
            except Exception:
                return {"router": "down"}
        from .health import check_router
        result = check_router(self.cfg)
        return {"router": result["status"]}

    @property
    def server_port(self):
        return None if self.server is None else self.server.server_address[1]

    def start_server(self):
        node = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _read_json(self):
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    return None
                if length <= 0 or length > MAX_BODY:
                    return None
                try:
                    return json.loads(self.rfile.read(length))
                except (ValueError, UnicodeDecodeError):
                    return None

            def _send(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if urlsplit(self.path).path != "/heartbeat":
                    self._send(404, {"error": "not found"})
                    return
                with node._lock:
                    message = node.last_message
                if not message:
                    self._send(503, {"error": "no heartbeat published yet"})
                    return
                self._send(200, message)

            def do_POST(self):
                if urlsplit(self.path).path != "/heartbeat":
                    self._send(404, {"error": "not found"})
                    return
                body = self._read_json()
                try:
                    decoded = decode_message(
                        body, node.secret, now=node.clock(),
                        max_skew=node.h["max_skew_seconds"], expected_node=node.h["peer_id"])
                except (HeartbeatError, TypeError, ValueError):
                    self._send(401, {"error": "unauthenticated heartbeat"})
                    return
                node._accept_peer(decoded)
                self._send(200, {"status": "ok"})

        self.server = ThreadingHTTPServer((self.h["bind"], self.h["port"]), Handler)
        self.server_thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.server_thread.start()

    def stop_server(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            if self.server_thread is not None:
                self.server_thread.join(timeout=2)
            self.server = None
            self.server_thread = None

    def _accept_peer(self, decoded):
        with self._lock:
            if decoded["seq"] <= self.last_peer_seq and (
                self.last_peer_ts is None or decoded["ts"] <= self.last_peer_ts
            ):
                # Replay or duplicate: keep the persisted high-water mark.
                self.last_peer_status = decoded.get("status") or self.last_peer_status
                return
            if self.last_peer_ts is not None and decoded["ts"] < self.last_peer_ts:
                return
            self.last_peer_seq = decoded["seq"]
            self.last_peer_ts = decoded["ts"]
            self.last_peer_seen = self.clock()
            self.last_peer_status = decoded.get("status") or {}
            self.fresh_peer = True
            self.peer_role_verified = True
            self._arbitrate_takeover(self.last_peer_status)
            self._save_state()

    def _fetch_http_peer(self):
        url = self.peer_url.rstrip("/") + "/heartbeat"
        req = urllib.request.Request(url, method="GET")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=min(5, self.h["interval_seconds"])) as resp:
                raw = json.loads(resp.read(MAX_BODY))
        except (OSError, ValueError, urllib.error.URLError):
            return None
        try:
            return decode_message(
                raw, self.secret, now=self.clock(),
                max_skew=self.h["max_skew_seconds"], expected_node=self.h["peer_id"])
        except HeartbeatError:
            log.warning("rejected peer heartbeat from %s", self.h["peer_id"])
            return None

    def _observe_peer(self):
        if self.h["transport"] == "file":
            raw = self.transport.fetch_peer()
            if raw is None:
                return
            try:
                decoded = decode_message(
                    raw, self.secret, now=self.clock(),
                    max_skew=self.h["max_skew_seconds"], expected_node=self.h["peer_id"])
            except HeartbeatError:
                log.warning("rejected peer heartbeat file for %s", self.h["peer_id"])
                return
            self._accept_peer(decoded)
            return
        decoded = self._fetch_http_peer()
        if decoded is not None:
            self._accept_peer(decoded)

    def _peer_age_status(self, now):
        if self.last_peer_ts is not None:
            status = classify_peer(self.last_peer_ts, now, self.h["interval_seconds"],
                                   self.h["miss_threshold"], self.h["down_threshold"])
            if status == "healthy" and not self.fresh_peer:
                return "unknown"
            return status
        if self.watch_started is None:
            return "unknown"
        status = classify_peer(self.watch_started, now, self.h["interval_seconds"],
                               self.h["miss_threshold"], self.h["down_threshold"])
        return "unknown" if status == "healthy" else status

    def _reserve_hook(self, kind):
        """sendguard reservation for a hook send; None means duplicate, skip it.

        The incident identity is the peer plus when it was last seen (or when
        watching started), so a restart/retry of the same down incident cannot
        run the hook twice, while a later incident gets a fresh key.
        """
        incident = self.last_peer_ts if self.last_peer_ts is not None else self.watch_started
        key = f"heartbeat:{kind}:{self.h['peer_id']}:{incident}"
        if not reserve_external_send(state_dir(self.cfg) / "sendguard.sqlite3", key):
            log.info("heartbeat %s hook suppressed duplicate for %s", kind, self.h["peer_id"])
            return None
        return key

    def _on_down(self):
        peer = self.h["peer_id"]
        raise_alert(self.cfg, f"peer-down:{peer}",
                    f"peer {peer} missed heartbeats; marked down", env=self.env, clock=self.clock)
        extra = {"MEGACOOK_PEER_ID": peer, "MEGACOOK_PEER_STATUS": "down"}
        hide = secret_names(self.cfg)
        timeout = self.h["hook_timeout_seconds"]
        command = self.h.get("on_peer_down") or ""
        if command:
            try:
                key = self._reserve_hook("on-peer-down")
                if key is not None:
                    extra["MEGACOOK_IDEMPOTENCY_KEY"] = key
                    run_command(command, timeout, env=self.env, extra=extra, hide=hide)
            except Exception as e:
                log.error("heartbeat on_peer_down hook failed (%s)", type(e).__name__)
        self._maybe_takeover()

    def _local_takeover_role(self):
        return {
            "takeover_priority": self.h.get("takeover_priority", "secondary"),
            "takeover_enabled": bool(self.h.get("takeover_command") or ""),
        }

    def _arbitrate_takeover(self, peer_status):
        local = self._local_takeover_role()
        peer_priority = (peer_status or {}).get("takeover_priority")
        peer_enabled = bool((peer_status or {}).get("takeover_enabled"))
        conflict = False
        if local["takeover_priority"] == "primary" and peer_priority == "primary":
            conflict = True
        if local["takeover_enabled"] and peer_enabled:
            conflict = True
        if conflict and not self.takeover_disabled:
            self.takeover_disabled = True
            self._save_state()
            raise_alert(self.cfg, f"takeover-conflict:{self.h['peer_id']}",
                        "peer also claims takeover; disabling local takeover",
                        env=self.env, clock=self.clock)

    def _maybe_takeover(self):
        # Only the static primary may run takeover, and only after consecutive misses.
        needed = max(3, int(self.h.get("down_threshold", 6)))
        takeover = self.h.get("takeover_command") or ""
        if (self.takeover_disabled or self.takeover_done or not self.peer_role_verified
                or self.h.get("takeover_priority") != "primary"
                or not takeover or self.down_ticks < needed or self.down_ticks != needed):
            return
        peer_role = self.last_peer_status or {}
        if peer_role.get("takeover_priority") == "primary" or peer_role.get("takeover_enabled"):
            return
        extra = {"MEGACOOK_PEER_ID": self.h["peer_id"], "MEGACOOK_PEER_STATUS": "down"}
        try:
            key = self._reserve_hook("takeover")
            if key is None:
                self.takeover_done = True
                self._save_state()
                return
            extra["MEGACOOK_IDEMPOTENCY_KEY"] = key
            run_command(takeover, self.h["hook_timeout_seconds"], env=self.env,
                        extra=extra, hide=secret_names(self.cfg))
            self.takeover_done = True
            self._save_state()
        except Exception as e:
            log.error("heartbeat takeover_command hook failed (%s)", type(e).__name__)

    def tick(self):
        if not self.h.get("enabled"):
            self.peer_status = "disabled"
            self.last_tick = self.clock()
            return {"enabled": False, "peer_status": self.peer_status}
        now = self.clock()
        if self.watch_started is None:
            self.watch_started = now
        self.seq += 1
        status = dict(self._probe_health())
        status.update(self._local_takeover_role())
        message = encode_message(self.h["node_id"], now, self.seq, status, self.secret)
        with self._lock:
            self.last_message = message
        self._save_state()
        if self.h["transport"] == "file":
            self.transport.publish(message)
        elif self.server is None:
            self.start_server()
        self._observe_peer()
        previous = self.peer_status
        self.peer_status = self._peer_age_status(now)
        if self.peer_status == "down":
            self.down_ticks += 1
        else:
            self.down_ticks = 0
        if self.peer_status != previous:
            log.warning("peer %s is %s", self.h["peer_id"], self.peer_status)
        peer_router = (self.last_peer_status or {}).get("router")
        if peer_router and peer_router != "ok":
            raise_alert(self.cfg, f"peer-router-down:{self.h['peer_id']}",
                        f"peer {self.h['peer_id']} router is {peer_router}",
                        env=self.env, clock=self.clock)
        elif peer_router == "ok":
            clear_alert(self.cfg, f"peer-router-down:{self.h['peer_id']}")
        if self.peer_status == "down" and previous != "down":
            # Local response only: mark down, alert once, optional local takeover.
            # Never kill, restart, or otherwise act on the peer.
            self._on_down()
        elif self.peer_status == "down":
            self._maybe_takeover()
        if self.peer_status == "healthy" and previous in ("degraded", "down", "unknown"):
            clear_alert(self.cfg, f"peer-down:{self.h['peer_id']}")
        self.last_tick = now
        return {
            "enabled": True,
            "node_id": self.h["node_id"],
            "peer_id": self.h["peer_id"],
            "peer_status": self.peer_status,
            "seq": self.seq,
        }

    def run(self):
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        if self.h.get("enabled") and self.h["transport"] == "http":
            self.start_server()
        try:
            while not stop.is_set():
                try:
                    self.tick()
                except Exception as e:
                    log.error("heartbeat cycle failed (%s)", type(e).__name__)
                stop.wait(self.h["interval_seconds"] if self.h.get("enabled") else 30)
        finally:
            self.stop_server()


# --- Peer inventory report -------------------------------------------------
# `heartbeat --once` answers "is my one configured peer alive?".  Operators
# running several nodes sharing one heartbeat directory had no way to list
# every peer that has ever published there, how old each record is, or which
# records are corrupt/forged.  peers_report() is that read-only inventory:
# it never publishes, never runs hooks, and never trusts a record whose
# HMAC does not verify (fail-closed: flagged "corrupt", timestamps withheld).


MAX_PEER_RECORD = 65536
_STATUS = {"healthy": "ok", "degraded": "stale", "down": "down", "unknown": "unknown"}


def _corrupt(peer_id, error):
    return {"peer_id": peer_id, "status": "corrupt", "classification": "corrupt",
            "trusted": False, "last_seen": None, "age_seconds": None,
            "seq": None, "error": error}


def _read_peer_record(path, peer_id, secret, now, max_skew):
    """Return (ts, seq) for a verified record, else raise HeartbeatError."""
    if not secret:
        raise HeartbeatError("no secret configured; record cannot be trusted")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as e:
        raise HeartbeatError(f"unreadable record ({type(e).__name__})") from e
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise HeartbeatError("record is not a regular file")
        if info.st_size > MAX_PEER_RECORD:
            raise HeartbeatError("record too large")
        raw = os.read(fd, MAX_PEER_RECORD + 1)
    except OSError as e:
        raise HeartbeatError(f"unreadable record ({type(e).__name__})") from e
    finally:
        os.close(fd)
    try:
        message = json.loads(raw)
    except ValueError as e:
        raise HeartbeatError("record is not valid JSON") from e
    if not isinstance(message, dict):
        raise HeartbeatError("record is not an object")
    mac = message.get("mac")
    if not isinstance(mac, str) or not mac or not mac.isascii():
        raise HeartbeatError("record mac missing")
    try:
        matched = hmac.compare_digest(mac, sign_payload(message, secret))
    except (TypeError, ValueError):
        matched = False
    if not matched:
        raise HeartbeatError("record mac mismatch (forged or wrong secret)")
    if message.get("node_id") != peer_id:
        raise HeartbeatError("record node_id does not match its file name")
    ts, seq = message.get("ts"), message.get("seq")
    if isinstance(ts, bool) or not isinstance(ts, (int, float)) or not math.isfinite(ts):
        raise HeartbeatError("record timestamp is invalid")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
        raise HeartbeatError("record sequence is invalid")
    if not isinstance(message.get("status"), dict):
        raise HeartbeatError("record status must be an object")
    if ts - now > max_skew:
        raise HeartbeatError("record timestamp is in the future beyond allowed skew")
    return float(ts), seq


def peers_report(shared_dir, *, now=None, interval=15.0, miss_threshold=3,
                 down_threshold=6, secret=None, expected=(), max_skew=60.0):
    """Inventory every peer heartbeat record in *shared_dir*.

    Known peers are the union of ``<peer_id>.json`` records found on disk and
    *expected* ids (reported ``unknown`` when no record exists).  Each entry
    carries last-seen time, age, and an ok/stale/down status derived from
    classify_peer().  Corrupt, forged, symlinked, future-dated or
    unverifiable records are fail-closed: status ``corrupt``, ``trusted``
    False, and their claimed timestamps are withheld.
    """
    now = time.time() if now is None else float(now)
    if not math.isfinite(now):
        raise HeartbeatError("now must be finite")
    for name, value in (("interval", interval), ("miss_threshold", miss_threshold),
                        ("down_threshold", down_threshold), ("max_skew", max_skew)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value) or value <= 0:
            raise HeartbeatError(f"{name} must be a positive number")
    if down_threshold < miss_threshold:
        raise HeartbeatError("down_threshold must be >= miss_threshold")
    expected_ids = []
    for peer_id in expected or ():
        if not isinstance(peer_id, str) or not peer_id or not peer_id.isascii() \
                or "/" in peer_id or peer_id in (".", ".."):
            raise HeartbeatError(f"invalid expected peer id: {peer_id!r}")
        if peer_id not in expected_ids:
            expected_ids.append(peer_id)
    directory = Path(shared_dir).expanduser()
    found = {}
    if directory.is_dir():
        for path in sorted(directory.glob("*.json")):
            found[path.stem] = path
    peers = []
    for peer_id in sorted(set(found) | set(expected_ids)):
        path = found.get(peer_id)
        if path is None:
            peers.append({"peer_id": peer_id, "status": "unknown",
                          "classification": "unknown", "trusted": False,
                          "last_seen": None, "age_seconds": None, "seq": None,
                          "error": "no heartbeat record found"})
            continue
        try:
            ts, seq = _read_peer_record(path, peer_id, secret, now, max_skew)
        except HeartbeatError as e:
            peers.append(_corrupt(peer_id, str(e)))
            continue
        classification = classify_peer(ts, now, interval, miss_threshold, down_threshold)
        peers.append({"peer_id": peer_id, "status": _STATUS[classification],
                      "classification": classification, "trusted": True,
                      "last_seen": ts, "age_seconds": max(0.0, now - ts),
                      "seq": seq, "error": None})
    summary = {"total": len(peers), "ok": 0, "stale": 0, "down": 0,
               "unknown": 0, "corrupt": 0}
    for peer in peers:
        summary[peer["status"]] += 1
    return {"generated_at": now, "shared_dir": str(directory),
            "peers": peers, "summary": summary}


def render_peers_report(report):
    lines = [f"heartbeat peers in {report['shared_dir']} "
             f"({report['summary']['total']} known)"]
    for peer in report["peers"]:
        peer_id = "".join(c if c.isprintable() else "?" for c in peer["peer_id"])
        age = "-" if peer["age_seconds"] is None else f"{peer['age_seconds']:.1f}s"
        line = f"{peer_id:24} {peer['status']:8} age={age}"
        if peer["seq"] is not None:
            line += f" seq={peer['seq']}"
        if peer["error"]:
            line += f"  ({peer['error']})"
        lines.append(line)
    s = report["summary"]
    lines.append(f"summary: ok={s['ok']} stale={s['stale']} down={s['down']} "
                 f"unknown={s['unknown']} corrupt={s['corrupt']}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m megacook.heartbeat",
        description="read-only peer heartbeat inventory (never publishes or runs hooks)")
    sub = parser.add_subparsers(dest="command", required=True)
    peers = sub.add_parser("peers", help="list known peers with age and ok/stale/down status")
    peers.add_argument("--shared-dir", default="~/.local/state/megacook/heartbeat")
    peers.add_argument("--secret-env", default="MEGACOOK_HEARTBEAT_SECRET",
                       help="env var holding the heartbeat HMAC secret")
    peers.add_argument("--interval", type=float, default=15.0)
    peers.add_argument("--miss-threshold", type=float, default=3)
    peers.add_argument("--down-threshold", type=float, default=6)
    peers.add_argument("--max-skew", type=float, default=60.0)
    peers.add_argument("--peer", action="append", default=[],
                       help="expected peer id (repeatable); missing peers report unknown")
    peers.add_argument("--now", type=float, help="override current time (epoch seconds)")
    peers.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    secret = (os.environ.get(args.secret_env) or "").strip()
    if not secret:
        print(f"megacook: heartbeat secret environment variable {args.secret_env} "
              "is missing; refusing to trust any peer record", file=sys.stderr)
        return 2
    try:
        report = peers_report(args.shared_dir, now=args.now, interval=args.interval,
                              miss_threshold=args.miss_threshold,
                              down_threshold=args.down_threshold, secret=secret,
                              expected=args.peer, max_skew=args.max_skew)
    except HeartbeatError as e:
        print(f"megacook: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True) if args.json
          else render_peers_report(report))
    summary = report["summary"]
    return 0 if summary["total"] and summary["ok"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
