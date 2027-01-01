from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import logging
import math
import os
import re
import secrets
import select
import signal
import socket
import stat
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import monotonic
from urllib.parse import urlsplit

from .router import RequestError, Stream
from .store import NodeLimitError, clean_node_capabilities

log = logging.getLogger("megacook")

# Client-supplied task correlation headers (X-Megacook-Task-Id / X-Megacook-Task).
TASK_ID_RE = re.compile(r"[A-Za-z0-9._:@-]{1,128}")
ROLE_RE = re.compile(r"[A-Za-z0-9._-]{1,32}")
NODE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")


# Upper bound on simultaneously open client connections (each is a thread).
# Hermes runs at most 8 workers; excess local connections get 503 instead of
# growing threads and memory without limit on a swap-full rig.
MAX_CONNECTIONS = 32

# Bounds on draining an excess (busy) connection before closing it. The drain
# runs in the accept thread, so it must be capped in both bytes and total time:
# a client that keeps sending (flood, or a drip inside the per-recv timeout)
# must never stall accepting new connections after slots have freed up.
MAX_BUSY_DRAIN_BYTES = 256 * 1024
BUSY_DRAIN_SECONDS = 2.0

# Total budget for reading one request (request line + headers + body).
# Handler.timeout is a per-recv socket timeout, so without this a drip
# client (1 byte per <180s) holds one of the MAX_CONNECTIONS slots
# indefinitely and guard/auth never run. The deadline disarms once the
# body is read, so long chat/streaming responses are unaffected.
REQUEST_READ_DEADLINE_SECONDS = 30.0

# Total header-block budget. Stdlib alone allows ~100 headers x 64KiB
# (~6.4MiB) per connection before guard/auth run; loopback API headers
# (Host, Authorization, Content-Type, ...) are nowhere near 64KiB total.
MAX_HEADER_BYTES = 64 * 1024

# Headers that must appear at most once: duplicates are framing ambiguity
# (email.message get() silently returns the first), so refuse them instead
# of first-winning. Host/Origin duplicates are guard failures (403), the
# rest are bad requests (400).
_SINGLETON_HEADERS = ("Host", "Content-Length", "Content-Type",
                      "Authorization", "Transfer-Encoding", "Origin",
                      "Expect")

# HTTP Content-Length grammar: ASCII digits only. Python int() would also
# accept "+5", "1_0" and non-ASCII decimal digits, none of which are HTTP.
_CONTENT_LENGTH_RE = re.compile(r"[0-9]{1,18}")


class _HeaderBudgetReader:
    """Wrap rfile, refusing a header block over MAX_HEADER_BYTES total.

    The first readline is the request line (stdlib already caps it at
    64KiB); subsequent readlines are header lines until the blank line.
    Raising http.client.HTTPException makes parse_request answer 431.
    Body reads delegate untouched.
    """

    def __init__(self, raw):
        self._raw = raw
        self._seen_request_line = False
        self._header_bytes = 0
        self._headers_done = False

    def readline(self, limit=-1):
        line = self._raw.readline(limit)
        if not self._seen_request_line:
            self._seen_request_line = True
            return line
        if not self._headers_done:
            self._header_bytes += len(line)
            if self._header_bytes > MAX_HEADER_BYTES:
                raise http.client.HTTPException("headers too large")
            if line in (b"\r\n", b"\n", b""):
                self._headers_done = True
        return line

    def read(self, size=-1):
        return self._raw.read(size)

    def close(self):
        self._raw.close()

    def __getattr__(self, name):
        return getattr(self._raw, name)


# Config files are small; the reload watcher refuses to read anything larger
# (or any non-regular file such as a FIFO, which would block the poll loop).
MAX_WATCH_BYTES = 1024 * 1024

# Static status deck served at GET /dashboard: one self-contained HTML file that
# polls /v1/status same-origin (no external assets, no framework).
DASHBOARD_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")
DASHBOARD_CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; "
                 "style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; "
                 "base-uri 'none'; form-action 'none'")

_BUSY = (b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\n"
         b"Connection: close\r\n")
_BUSY_BODY = b'{"error":{"message":"too many concurrent requests","type":"megacook_error","code":"busy"}}'
_BUSY += b"Content-Length: " + str(len(_BUSY_BODY)).encode() + b"\r\n\r\n" + _BUSY_BODY


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_deadline_seconds = REQUEST_READ_DEADLINE_SECONDS
    # Absorb bursts in the accept queue so excess connections receive the 503
    # response instead of a TCP reset.
    request_queue_size = 128

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.slots = threading.BoundedSemaphore(MAX_CONNECTIONS)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            try:
                request.settimeout(2)
                request.sendall(_BUSY)
                # Close gracefully: drain what the client already sent so the
                # 503 is delivered instead of being dropped by a TCP reset.
                request.shutdown(socket.SHUT_WR)
                deadline = monotonic() + BUSY_DRAIN_SECONDS
                drained = 0
                while drained < MAX_BUSY_DRAIN_BYTES:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        break
                    request.settimeout(remaining)
                    chunk = request.recv(
                        min(65536, MAX_BUSY_DRAIN_BYTES - drained))
                    if not chunk:
                        break
                    drained += len(chunk)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            try:
                self.shutdown_request(request)
            except Exception as e:
                log.error("failed to close request after thread start error (%s)",
                          type(e).__name__)
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class ConfigWatcher(threading.Thread):
    """Poll the config file and hot-reload the router when it changes.

    A valid change is swapped in without a restart. An invalid change leaves the
    last known-good settings in place but marks the router as failed
    (``router.cfg_error``) so requests are refused until the file is fixed —
    the router does not keep serving on a stale config.
    """

    def __init__(self, router, path, interval=2.0):
        super().__init__(name="megacook-config-reload", daemon=True)
        self.router = router
        self.path = path
        self.interval = interval
        self.stop_event = threading.Event()
        self.signature = self._stat()

    def _stat(self):
        """Fingerprint the config file, or None when it cannot be trusted.

        Regular files up to MAX_WATCH_BYTES only (a FIFO or device at this path
        must never block the poll loop, and an unbounded read would). Metadata is
        taken with fstat on the same descriptor as the bytes so a poll can never
        pair one file's stat with another file's content.
        """
        fd = -1
        try:
            st = os.stat(self.path)
            if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_WATCH_BYTES:
                return None
            fd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_WATCH_BYTES:
                return None
            with os.fdopen(fd, "rb") as fh:
                fd = -1
                data = fh.read(MAX_WATCH_BYTES + 1)
            if len(data) > MAX_WATCH_BYTES:
                return None
            digest = hashlib.sha256(data).hexdigest()
            return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns,
                    st.st_mode, digest)
        except OSError:
            return None
        finally:
            if fd != -1:
                os.close(fd)

    def check_once(self):
        sig = self._stat()
        if sig == self.signature:
            return
        if sig is None:
            self.signature = sig
            self.router.cfg_error = f"config file missing: {self.path}"
            return
        # Only latch the new signature once the reload succeeds: a transient
        # failure (e.g. an editor mid-save, or a mode not yet locked down) must
        # not pin cfg_error forever when the file changes no further.
        if self.router.reload_config(self.path):
            self.signature = sig

    def run(self):
        while not self.stop_event.wait(self.interval):
            try:
                self.check_once()
            except Exception as e:  # never let the watcher thread die
                log.error("config watcher failed (%s)", type(e).__name__)


def make_server(router, port=None,
                request_deadline_seconds=REQUEST_READ_DEADLINE_SECONDS):
    if (isinstance(request_deadline_seconds, bool)
            or not isinstance(request_deadline_seconds, (int, float))
            or not math.isfinite(request_deadline_seconds)
            or request_deadline_seconds <= 0):
        raise ValueError("request_deadline_seconds must be a positive number")

    class Handler(BaseHTTPRequestHandler):
        server_version = "megacook"
        sys_version = ""
        timeout = 180

        def log_message(self, fmt, *args):
            # Avoid logging request URLs, headers, prompts or credentials.
            pass

        def setup(self):
            super().setup()
            self.rfile = _HeaderBudgetReader(self.rfile)
            self._continue_sent = False
            # Slowloris watchdog: shut the socket down if the whole
            # request (line + headers + body) is not read within the
            # deadline, however slowly the client drips. The lock pairs
            # expiry with disarm/close so a late timer can never shut
            # down a reused fd.
            self._read_deadline_lock = threading.Lock()
            self._read_deadline_armed = True
            deadline = getattr(self.server, "request_deadline_seconds",
                               REQUEST_READ_DEADLINE_SECONDS)
            self._read_deadline_timer = threading.Timer(
                deadline, self._expire_read_deadline)
            self._read_deadline_timer.daemon = True
            self._read_deadline_timer.start()

        def finish(self):
            try:
                self._disarm_read_deadline()
            finally:
                super().finish()

        def _expire_read_deadline(self):
            with self._read_deadline_lock:
                if not self._read_deadline_armed:
                    return
                self._read_deadline_armed = False
                try:
                    self.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        def _disarm_read_deadline(self):
            timer = getattr(self, "_read_deadline_timer", None)
            if timer is None:
                return
            with self._read_deadline_lock:
                self._read_deadline_armed = False
            timer.cancel()
            try:
                self.connection.settimeout(self.timeout)
            except OSError:
                pass

        def handle_expect_100(self):
            # Only reached if protocol_version ever becomes HTTP/1.1
            # (stdlib skips this for HTTP/1.0); never invite a body
            # before the guard has passed.
            try:
                self.guard()
            except RequestError as e:
                self.error(e)
                return False
            self._send_100_continue()
            return True

        def _send_100_continue(self):
            if not self._continue_sent:
                self._continue_sent = True
                self.send_response_only(100)
                self.end_headers()

        def _maybe_send_100_continue(self):
            expect = (self.headers.get("Expect") or "").strip().lower()
            if expect == "100-continue":
                self._send_100_continue()

        def _strict_content_length(self, status, message):
            """Content-Length as int, None if absent, else refuse.

            ASCII digits only (optional surrounding OWS): int() would
            accept "+5" / "1_0" / unicode digits, and a negative DELETE
            length used to be silently treated as "no body".
            """
            raw = self.headers.get("Content-Length")
            if raw is None:
                return None
            value = raw.strip(" \t")
            if not _CONTENT_LENGTH_RE.fullmatch(value):
                raise RequestError(status, message)
            return int(value)

        def _read_body(self, length):
            data = self.rfile.read(length)
            if len(data) < length:
                # Client vanished or the read deadline shut the socket.
                raise ConnectionResetError("incomplete request body")
            return data

        def send_json(self, status, obj, selected=None, extra_headers=None):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if selected:
                self.send_header("X-Megacook-Model", selected)
            flags = getattr(router, "last_flags", {}) or {}
            if flags.get("send_tools"):
                self.send_header("X-Megacook-Send-Tool", "flagged")
            if flags.get("trust"):
                self.send_header("X-Megacook-Trust", flags["trust"])
            if flags.get("cache"):
                self.send_header("X-Megacook-Cache", flags["cache"])
            if flags.get("queued_seconds"):
                self.send_header("X-Megacook-Queued-Seconds", str(flags["queued_seconds"]))
            if flags.get("compaction"):
                self.send_header("X-Megacook-Compaction", str(flags["compaction"]))
            if flags.get("priority"):
                self.send_header("X-Megacook-Priority", str(flags["priority"]))
            for name, value in (extra_headers or {}).items():
                self.send_header(name, str(value))
            self.end_headers()
            self.wfile.write(data)

        def guard(self):
            for name in _SINGLETON_HEADERS:
                if len(self.headers.get_all(name, [])) > 1:
                    if name in ("Host", "Origin"):
                        raise RequestError(403, f"duplicate {name} header",
                                           "forbidden")
                    raise RequestError(400, f"duplicate {name} header")
            host = (self.headers.get("Host") or "").lower().strip()
            # Accept loopback on any local port (SSH tunnels forward a remote
            # port such as 8787 to a different local port), but keep rejecting
            # non-loopback Host headers and browser Origins.
            try:
                parsed = urlsplit("//" + host)
                hostname, hostport = (parsed.hostname or ""), parsed.port
            except ValueError:
                hostname, hostport = "", None
            if hostname not in ("127.0.0.1", "localhost", "::1") or hostport is None:
                raise RequestError(403, "invalid Host header", "forbidden")
            if self.headers.get("Origin") is not None:
                raise RequestError(403, "browser origins are not allowed", "forbidden")

        def send_dashboard(self):
            try:
                with open(DASHBOARD_FILE, "rb") as fh:
                    data = fh.read()
            except OSError:
                raise RequestError(404, "dashboard page not installed", "not_found")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", DASHBOARD_CSP)
            self.end_headers()
            self.wfile.write(data)

        def error(self, e):
            payload = {"error": {"message": str(e), "type": "megacook_error", "code": e.code}}
            extra = None
            retry_after = getattr(e, "retry_after", None)
            if retry_after:
                # Any error carrying retry_after (queue exhaustion and
                # priority_reserve alike) emits the header + body field.
                payload["retry_after"] = retry_after
                extra = {"Retry-After": retry_after}
            try:
                self.send_json(e.status, payload, extra_headers=extra)
            except OSError:
                pass  # client already gone (e.g. read deadline); nothing to tell

        def client_gone(self):
            """Best-effort disconnect probe for a queued request (issue #246).

            Only consulted while queued, before any response bytes. Any
            probe error means "not gone": a buggy probe must never drop a
            live client.
            """
            try:
                readable, _, _ = select.select([self.connection], [], [], 0)
                if not readable:
                    return False
                return self.connection.recv(
                    1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
            except (OSError, ValueError):
                return False

        def do_GET(self):
            # Headers are fully parsed and GET reads no body: the read
            # deadline has done its job.
            self._disarm_read_deadline()
            try:
                self.guard()
                path = urlsplit(self.path).path
                if path == "/health":
                    if router.cfg_error:
                        self.send_json(503, {"status": "config_error", "free_only": True,
                                             "configured_providers": [],
                                             "error": router.cfg_error})
                    else:
                        configured = [p for p, c in router.cfg["providers"].items()
                                      if c.get("enabled", True) and router.credentials(p)[0]]
                        self.send_json(200, {"status": "ok", "free_only": True,
                                             "configured_providers": configured})
                elif path == "/v1/models":
                    if router.cfg_error:
                        raise RequestError(503, f"configuration invalid: {router.cfg_error}", "config_error")
                    self.send_json(200, router.list_models())
                elif path == "/stats":
                    self.send_json(200, router.stats())
                elif path == "/v1/status":
                    self.send_json(200, router.status_report())
                elif path == "/v1/nodes":
                    self._node_join_token()  # fails closed on cfg_error
                    stale_after = (router.cfg.get("nodes") or {}).get("stale_after_seconds", 90)
                    nodes = router.store.list_nodes(stale_after=stale_after)
                    self.send_json(200, {"object": "megacook.nodes", "stale_after_seconds": stale_after,
                                         "nodes": nodes, "count": len(nodes),
                                         "active_count": sum(1 for n in nodes if not n["stale"])})
                elif path == "/dashboard":
                    self.send_dashboard()
                else:
                    raise RequestError(404, "not found", "not_found")
            except RequestError as e:
                self.error(e)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                log.error("GET failed (%s)", type(e).__name__)
                self.error(RequestError(500, "internal error", "internal_error"))

        def task_header(self, name, pattern):
            value = (self.headers.get(name) or "").strip()
            return value if value and pattern.fullmatch(value) else None

        def task_outcome(self, body):
            if not isinstance(body, dict):
                raise RequestError(400, "request body must be a JSON object")
            task_id = body.get("task_id")
            success = body.get("success")
            role = body.get("role")
            if not isinstance(task_id, str) or not TASK_ID_RE.fullmatch(task_id):
                raise RequestError(400, "task_id must match [A-Za-z0-9._:@-]{1,128}")
            if not isinstance(success, bool):
                raise RequestError(400, "success must be boolean")
            if role is not None and (not isinstance(role, str) or not ROLE_RE.fullmatch(role)):
                raise RequestError(400, "role must match [A-Za-z0-9._-]{1,32}")
            # Optional quality feedback: only a configured free model id and a
            # task class are accepted, and only when the owner opted in via
            # [ranking] quality_live_outcomes. Prompt/response text is never
            # read or stored here.
            model = body.get("model")
            task_class = body.get("task_class") or body.get("category") or role
            invalid_tool_call = body.get("invalid_tool_call", False)
            if model is not None and not isinstance(model, str):
                raise RequestError(400, "model must be a string")
            if not isinstance(invalid_tool_call, bool):
                raise RequestError(400, "invalid_tool_call must be boolean")
            router.store.record_task(task_id, success, role)
            quality_recorded = False
            ranking = router.cfg.get("ranking") or {}
            if model and ranking.get("quality_live_outcomes"):
                from .quality import QualityStore, normalize_category
                category = normalize_category(task_class)
                known = {f"{p}/{m}" for p, m in router.models()}
                if category and model in known:
                    QualityStore.for_config(
                        router.cfg, clock=router.store.clock).record(
                        model, category, 1.0 if success else 0.0,
                        source="live", catastrophic=invalid_tool_call)
                    quality_recorded = True
            payload = {"ok": True, "task_id": task_id, "success": success}
            if model is not None:
                payload["quality_recorded"] = quality_recorded
            self.send_json(200, payload)

        def _node_join_token(self):
            if router.cfg_error:
                raise RequestError(503, f"configuration invalid: {router.cfg_error}", "config_error")
            nodes = router.cfg.get("nodes") or {}
            token = nodes.get("join_token")
            if not isinstance(token, str) or not token.strip():
                return None
            return token

        def _require_node_auth(self, body):
            want = self._node_join_token()
            if not want:
                raise RequestError(403, "node registration is disabled (nodes.join_token not set)", "nodes_disabled")
            auth = self.headers.get("Authorization")
            supplied = None
            if auth is not None:
                # A present Authorization header must be a Bearer token;
                # a malformed one fails closed instead of silently
                # falling back to the body token.
                auth = auth.strip()
                if not auth.lower().startswith("bearer "):
                    raise RequestError(403, "invalid node join token", "forbidden")
                supplied = auth[7:].strip()
            if supplied is None and isinstance(body, dict):
                t = body.get("token")
                if isinstance(t, str) and t:
                    supplied = t
            if not supplied:
                raise RequestError(403, "invalid node join token", "forbidden")
            try:
                ok = hmac.compare_digest(supplied.encode("utf-8"), want.encode("utf-8"))
            except (UnicodeEncodeError, AttributeError):
                ok = False
            if not ok:
                raise RequestError(403, "invalid node join token", "forbidden")

        def _register_node(self, body):
            if not isinstance(body, dict):
                raise RequestError(400, "request body must be a JSON object")
            self._require_node_auth(body)
            name = body.get("name")
            if not isinstance(name, str) or not NODE_NAME_RE.fullmatch(name):
                raise RequestError(400, "name must match [A-Za-z0-9][A-Za-z0-9._:-]{0,63}")
            addr = body.get("addr")
            if addr is not None and (not isinstance(addr, str) or len(addr) > 256
                                     or any(ord(c) < 0x20 or ord(c) == 0x7F
                                            or 0xD800 <= ord(c) <= 0xDFFF
                                            for c in addr)):
                # Surrogates used to pass here then 500 in sqlite; control
                # chars would be stored and echoed to operator terminals.
                raise RequestError(400, "addr must be a short printable string")
            caps = body.get("capabilities")
            if caps is None:
                caps = {}
            if not isinstance(caps, dict):
                raise RequestError(400, "capabilities must be an object")
            # Keep capabilities small and JSON-safe (shared cleaner with the
            # store): drop non-finite numbers, control/surrogate strings,
            # excess entries and oversized payloads instead of coercing them.
            clean = clean_node_capabilities(caps)
            node_id = str(uuid.uuid4())
            token = secrets.token_urlsafe(24)
            try:
                node = router.store.register_node(node_id, name, token, addr, clean)
            except NodeLimitError:
                raise RequestError(409, "node registry is full", "nodes_full") from None
            except ValueError:
                raise RequestError(400, "invalid node registration") from None
            node["token"] = token
            self.send_json(200, {"ok": True, "node": node})

        @staticmethod
        def _node_token(body):
            if not isinstance(body, dict):
                raise RequestError(400, "request body must be a JSON object")
            token = body.get("node_token")
            if not isinstance(token, str) or not token:
                raise RequestError(400, "node_token is required")
            if len(token) > 512:
                raise RequestError(403, "invalid node token", "forbidden")
            try:
                token.encode("utf-8")
            except UnicodeEncodeError:
                raise RequestError(403, "invalid node token", "forbidden") from None
            return token

        @staticmethod
        def _check_node_id(node_id):
            if not node_id or len(node_id) > 128 or "/" in node_id or any(
                    ord(c) < 0x20 or ord(c) == 0x7F for c in node_id):
                raise RequestError(404, "node not found", "not_found")

        def _heartbeat_node(self, node_id, body):
            self._check_node_id(node_id)
            self._require_node_auth(body)
            token = self._node_token(body)
            node, status = router.store.heartbeat_node(node_id, token)
            if status == "unknown":
                raise RequestError(404, "node not found", "not_found")
            if status == "forbidden":
                raise RequestError(403, "invalid node token", "forbidden")
            self.send_json(200, {"ok": True, "node": node})

        def _delete_node(self, node_id, body):
            self._check_node_id(node_id)
            if not isinstance(body, dict):
                body = {}
            self._require_node_auth(body)
            token = self._node_token(body)
            status = router.store.delete_node(node_id, token)
            if status == "unknown":
                raise RequestError(404, "node not found", "not_found")
            if status == "forbidden":
                raise RequestError(403, "invalid node token", "forbidden")
            self.send_json(200, {"ok": True, "deleted": node_id})

        def do_DELETE(self):
            try:
                self.guard()
                path = urlsplit(self.path).path
                if not path.startswith("/v1/nodes/"):
                    raise RequestError(404, "not found", "not_found")
                node_id = path[len("/v1/nodes/"):]
                if not node_id or "/" in node_id:
                    raise RequestError(404, "not found", "not_found")
                body = {}
                if self.headers.get("Transfer-Encoding") is not None:
                    raise RequestError(400, "transfer encoding is not supported")
                n = self._strict_content_length(400, "bad Content-Length")
                if n is not None:
                    if n > router.cfg["server"]["max_body_bytes"]:
                        raise RequestError(413, "request body too large")
                    if n > 0:
                        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                        if ctype and ctype != "application/json":
                            raise RequestError(415, "Content-Type must be application/json")
                        self._maybe_send_100_continue()
                        try:
                            body = json.loads(self._read_body(n))
                        except (ValueError, UnicodeDecodeError):
                            raise RequestError(400, "invalid JSON") from None
                self._disarm_read_deadline()
                if not isinstance(body, dict):
                    body = {}
                self._delete_node(node_id, body)
            except RequestError as e:
                self.error(e)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                log.error("DELETE failed (%s)", type(e).__name__)
                self.error(RequestError(500, "internal error", "internal_error"))

        def do_POST(self):
            stream = None
            started = False
            try:
                self.guard()
                path = urlsplit(self.path).path
                # Only chat completions is routed, plus the task-outcome and
                # worker-node endpoints. Anything else (embeddings, rerank,
                # audio, images, ...) has no handler and is refused outright
                # here, before the body is read — never forwarded to a
                # provider under public trust.
                node_heartbeat = path.startswith("/v1/nodes/") and path.endswith("/heartbeat")
                if path not in ("/v1/chat/completions", "/v1/megacook/task",
                                "/v1/nodes/register") and not node_heartbeat:
                    raise RequestError(404, "not found", "not_found")
                if router.cfg_error and path == "/v1/chat/completions":
                    raise RequestError(503, f"configuration invalid: {router.cfg_error}", "config_error")
                if self.headers.get("Transfer-Encoding") is not None:
                    raise RequestError(400, "transfer encoding is not supported")
                ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if ctype != "application/json":
                    raise RequestError(415, "Content-Type must be application/json")
                length = self._strict_content_length(
                    411, "Content-Length required")
                if length is None:
                    raise RequestError(411, "Content-Length required")
                if length <= 0:
                    raise RequestError(400, "empty request body")
                if length > router.cfg["server"]["max_body_bytes"]:
                    raise RequestError(413, "request body too large")
                # Guard and framing checks passed: only now invite the body.
                self._maybe_send_100_continue()
                raw_body = self._read_body(length)
                self._disarm_read_deadline()
                try:
                    body = json.loads(raw_body)
                except (ValueError, UnicodeDecodeError):
                    raise RequestError(400, "invalid JSON") from None

                if path == "/v1/megacook/task":
                    self.task_outcome(body)
                    return
                if path == "/v1/nodes/register":
                    self._register_node(body)
                    return
                if path.startswith("/v1/nodes/") and path.endswith("/heartbeat"):
                    node_id = path[len("/v1/nodes/"):-len("/heartbeat")]
                    self._heartbeat_node(node_id, body)
                    return

                # Only chat completions is routed. Non-chat endpoints (embeddings,
                # rerank, audio, images, ...) have no handler and are refused
                # outright above — never forwarded to a provider under public trust.
                if path != "/v1/chat/completions":
                    raise RequestError(404, "not found", "not_found")
                selected, result = router.complete(
                    body,
                    headers=self.headers,
                    task_id=self.task_header("X-Megacook-Task-Id", TASK_ID_RE),
                    role=self.task_header("X-Megacook-Task", ROLE_RE),
                    session=self.task_header("X-Megacook-Session", TASK_ID_RE),
                    client_gone=self.client_gone)
                if isinstance(result, dict):
                    self.send_json(200, result, selected)
                    return
                stream = result
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Megacook-Model", selected)
                flags = getattr(router, "last_flags", {}) or {}
                if flags.get("trust"):
                    self.send_header("X-Megacook-Trust", flags["trust"])
                if flags.get("queued_seconds"):
                    self.send_header("X-Megacook-Queued-Seconds", str(flags["queued_seconds"]))
                if flags.get("compaction"):
                    self.send_header("X-Megacook-Compaction", str(flags["compaction"]))
                if flags.get("priority"):
                    self.send_header("X-Megacook-Priority", str(flags["priority"]))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                started = True
                iterator = iter(stream)
                try:
                    while True:
                        try:
                            event = next(iterator)
                        except StopIteration:
                            break
                        self.wfile.write(event)
                        self.wfile.flush()
                finally:
                    iterator.close()
            except RequestError as e:
                if started:
                    try:
                        payload = {"error": {"message": str(e), "type": "megacook_error", "code": e.code}}
                        self.wfile.write(b"data: " + json.dumps(payload).encode() + bytes([10, 10]))
                        self.wfile.flush()
                    except OSError:
                        pass
                else:
                    self.error(e)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                log.error("POST failed (%s)", type(e).__name__)
                if started:
                    try:
                        payload = {"error": {"message": "upstream stream interrupted",
                                             "type": "megacook_error", "code": "stream_error"}}
                        self.wfile.write(b"data: " + json.dumps(payload).encode()  + bytes([10, 10]))
                        self.wfile.flush()
                    except OSError:
                        pass
                else:
                    self.error(RequestError(500, "internal error", "internal_error"))
            finally:
                if stream is not None:
                    stream.close()

    server = Server(("127.0.0.1", router.cfg["server"]["port"] if port is None else port), Handler)
    server.request_deadline_seconds = float(request_deadline_seconds)
    return server


def serve(router):
    server = make_server(router)
    watcher = None
    config_path = getattr(router, "config_path", None)
    if config_path:
        watcher = ConfigWatcher(router, config_path)
        watcher.start()

    def stop(*_):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log.info("megacook listening on http://127.0.0.1:%d/v1", server.server_address[1])
    try:
        server.serve_forever()
    finally:
        if watcher is not None:
            watcher.stop_event.set()
        server.server_close()


# ------------------------------------------------------------------ route catalogue
# Every route Handler serves, for operators/clients that need the list
# without starting the server. The drift-guard test asserts each path
# literal still appears in this module's handler source.
ROUTES = (
    {"method": "GET", "path": "/health", "auth": "loopback Host guard",
     "description": "liveness + configured free providers"},
    {"method": "GET", "path": "/v1/models", "auth": "loopback Host guard",
     "description": "OpenAI-style model list"},
    {"method": "GET", "path": "/stats", "auth": "loopback Host guard",
     "description": "usage/cache/node statistics"},
    {"method": "GET", "path": "/v1/status", "auth": "loopback Host guard",
     "description": "router status report"},
    {"method": "GET", "path": "/v1/nodes", "auth": "loopback Host guard",
     "description": "registered worker nodes"},
    {"method": "GET", "path": "/dashboard", "auth": "loopback Host guard",
     "description": "static status page"},
    {"method": "POST", "path": "/v1/chat/completions",
     "auth": "loopback Host guard",
     "description": "chat completions (only completion route)"},
    {"method": "POST", "path": "/v1/megacook/task",
     "auth": "loopback Host guard",
     "description": "record a task outcome"},
    {"method": "POST", "path": "/v1/nodes/register",
     "auth": "loopback Host guard + node join token",
     "description": "register a worker node"},
    {"method": "POST", "path": "/v1/nodes/<node_id>/heartbeat",
     "auth": "loopback Host guard + node join token + node token",
     "description": "worker node heartbeat"},
    {"method": "DELETE", "path": "/v1/nodes/<node_id>",
     "auth": "loopback Host guard + node join token + node token",
     "description": "remove a worker node"},
)

def routes_report() -> dict:
    """The route catalogue as data; starts no server, reads no config."""
    return {"routes": [dict(route) for route in ROUTES],
            "count": len(ROUTES),
            "methods": sorted({route["method"] for route in ROUTES})}

def main(argv=None) -> int:
    """python3 -m megacook.server [routes] [--json]  (starts no server)"""
    import argparse
    parser = argparse.ArgumentParser(prog="megacook server",
        description="List HTTP routes offline (starts no server)")
    parser.add_argument("command", nargs="?", default="routes",
                        choices=("routes",))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = routes_report()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for route in report["routes"]:
            print("%-6s %-36s %-52s %s" % (route["method"], route["path"],
                  route["auth"], route["description"]))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
