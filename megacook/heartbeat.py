from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import signal
import stat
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
from .hooks import run_command, secret_names, valid_hook_timeout
from .private_fs import atomic_write_text
from .sendguard import reserve_external_send

log = logging.getLogger("megacook")

MAX_BODY = 8192
MAX_SEQ = 2 ** 63 - 1
# Persisted state is a handful of scalars plus the peer role (itself from a
# MAX_BODY-bounded message); anything larger is corrupt or planted.
MAX_STATE_BYTES = 16384
# Sanity ceiling for a persisted peer timestamp (2100-01-01 UTC). A finite
# but absurd peer_ts would otherwise pin the peer healthy for millennia.
_MAX_PEER_TS = 4102444800.0


class HeartbeatError(ValueError):
    pass


def canonical(payload: dict) -> bytes:
    body = {k: payload[k] for k in payload if k != "mac"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def _finite_float(value):
    """float(value) for a non-bool finite int/float, else None.

    Strings/bools are never coerced: ``float("1")`` / ``int(True)`` style
    coercion is how a corrupt peer message or state file used to install
    NaN/huge high-water marks. Huge ints overflow float() and are rejected.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _valid_seq(value, minimum):
    return type(value) is int and minimum <= value <= MAX_SEQ


def _read_bounded_regular(path, limit):
    """Read at most ``limit`` bytes from a regular file, or return None.

    O_NOFOLLOW closes the symlink check-then-read TOCTOU, O_NONBLOCK plus
    the fstat regular-file check means a planted FIFO/device cannot block
    or be read, and the bounded read means a spewing peer/state file
    cannot OOM the loop. Oversized is rejected, never truncated.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        chunks = []
        total = 0
        while total <= limit:
            chunk = os.read(fd, min(65536, limit + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > limit:
            return None
        return b"".join(chunks)
    except OSError:
        return None
    finally:
        os.close(fd)


def _strict_json_ok(value):
    """True if value is strict-JSON encodable as UTF-8 (no NaN/Infinity,
    no lone surrogates, no deep/cyclic structures)."""
    try:
        json.dumps(value, sort_keys=True, allow_nan=False,
                   ensure_ascii=False).encode()
    except (TypeError, ValueError, OverflowError, RecursionError):
        return False
    return True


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
    if not mac.isascii() or not isinstance(expected_node, str) \
            or not expected_node.isascii():
        raise HeartbeatError("heartbeat mac mismatch")
    try:
        expected = sign_payload(message, secret)
    except (TypeError, ValueError, OverflowError, RecursionError):
        # NaN/Infinity anywhere (strict canonical JSON), lone surrogates,
        # absurdly huge ints, deep/cyclic status: a malformed message is
        # rejected, never an OverflowError/UnicodeEncodeError crash.
        raise HeartbeatError("heartbeat message is invalid") from None
    try:
        matched = hmac.compare_digest(mac, expected)
    except (TypeError, ValueError):
        raise HeartbeatError("heartbeat mac mismatch") from None
    if not matched:
        raise HeartbeatError("heartbeat mac mismatch")
    node_id = message.get("node_id")
    if node_id != expected_node:
        raise HeartbeatError("heartbeat node_id mismatch")
    ts = _finite_float(message.get("ts"))
    seq = message.get("seq")
    now_value = _finite_float(now)
    skew = _finite_float(max_skew)
    if ts is None or now_value is None or skew is None or skew < 0 \
            or not _valid_seq(seq, 1):
        raise HeartbeatError("heartbeat timestamp or sequence is invalid")
    if abs(now_value - ts) > skew:
        raise HeartbeatError("heartbeat timestamp outside allowed skew")
    status = message.get("status")
    if not isinstance(status, dict):
        raise HeartbeatError("heartbeat status must be an object")
    if not _strict_json_ok(status):
        raise HeartbeatError("heartbeat status is invalid")
    return {"node_id": node_id, "ts": ts, "seq": seq, "status": status, "mac": mac}


def classify_peer(last_ts, now, interval, miss_threshold, down_threshold) -> str:
    if last_ts is None:
        return "unknown"
    values = [_finite_float(v) for v in
              (last_ts, now, interval, miss_threshold, down_threshold)]
    if any(v is None for v in values):
        # NaN comparisons are all False, which used to classify a peer
        # with a NaN timestamp healthy at any age. Fail closed instead.
        return "down"
    last_ts, now, interval, miss_threshold, down_threshold = values
    if interval <= 0 or miss_threshold < 0 or down_threshold < 0:
        return "down"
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
        atomic_write_text(path, json.dumps(message, sort_keys=True,
                                           allow_nan=False) + "\n")

    def fetch_peer(self):
        path = self.dir / f"{self.peer_id}.json"
        raw = _read_bounded_regular(path, MAX_BODY)
        if raw is None:
            return None
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            return None
        return data if isinstance(data, dict) else None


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
        # Corrupt state is ignored field-by-field, never crashes startup
        # and never installs NaN/negative/huge high-water marks. Salvaging
        # per field means a corrupt peer_ts cannot clear the persisted
        # takeover_disabled split-brain guard.
        raw = _read_bounded_regular(self._state_path(), MAX_STATE_BYTES)
        if raw is None:
            return
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError):
            return
        if not isinstance(data, dict):
            return
        if _valid_seq(data.get("seq"), 0):
            self.seq = max(self.seq, data["seq"])
        if _valid_seq(data.get("peer_seq"), 0):
            self.last_peer_seq = data["peer_seq"]
        peer_ts = _finite_float(data.get("peer_ts"))
        if peer_ts is not None and 0 <= peer_ts <= _MAX_PEER_TS:
            try:
                now = _finite_float(self.clock())
            except Exception:
                now = None
            skew = _finite_float(self.h.get("max_skew_seconds", 60))
            if skew is None or skew < 0:
                skew = 60.0
            # A peer_ts ahead of the local clock (beyond skew) would pin
            # the peer healthy until real time catches up; drop it. A
            # fresh heartbeat re-establishes liveness.
            if now is None or peer_ts <= now + skew:
                self.last_peer_ts = peer_ts
        # bool() is the fail-closed direction for these two guards: a
        # corrupt truthy value keeps takeover disabled / not re-run.
        self.takeover_disabled = bool(data.get("takeover_disabled"))
        self.takeover_done = bool(data.get("takeover_done"))
        # ...while peer_role_verified enables takeover, so only an exact
        # JSON true counts.
        self.peer_role_verified = data.get("peer_role_verified") is True
        role = data.get("peer_role")
        if isinstance(role, dict) and _strict_json_ok(role):
            self.last_peer_status = role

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
            data = (json.dumps(payload, sort_keys=True, allow_nan=False)
                    + "\n").encode()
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
                except (ValueError, RecursionError):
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
                body = resp.read(MAX_BODY + 1)
                if len(body) > MAX_BODY:
                    return None
                raw = json.loads(body)
        except (OSError, ValueError, RecursionError, urllib.error.URLError):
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
        if not reserve_external_send(
                state_dir(self.cfg) / "sendguard.sqlite3", key,
                kill_switch_path=(self.cfg.get("security") or {}).get(
                    "kill_switch_path")):
            log.info("heartbeat %s hook suppressed duplicate for %s", kind, self.h["peer_id"])
            return None
        return key

    def _on_down(self):
        peer = self.h["peer_id"]
        raise_alert(self.cfg, f"peer-down:{peer}",
                    f"peer {peer} missed heartbeats; marked down", env=self.env, clock=self.clock)
        extra = {"MEGACOOK_PEER_ID": peer, "MEGACOOK_PEER_STATUS": "down"}
        hide = secret_names(self.cfg)
        timeout = self.h.get("hook_timeout_seconds")
        command = self.h.get("on_peer_down") or ""
        if command and not valid_hook_timeout(timeout):
            # Skip before the sendguard reservation: an over-cap timeout
            # must not burn the incident's one external send.
            log.error("heartbeat hook_timeout_seconds %r is invalid; "
                      "on_peer_down hook skipped", timeout)
            command = ""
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
        if not valid_hook_timeout(self.h.get("hook_timeout_seconds")):
            # Skip before the sendguard reservation (see _on_down); do not
            # mark takeover done for a hook that never ran.
            log.error("heartbeat hook_timeout_seconds %r is invalid; "
                      "takeover hook skipped", self.h.get("hook_timeout_seconds"))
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
