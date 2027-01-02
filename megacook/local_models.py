"""Built-in local model lane: literal-loopback OpenAI-compatible servers.

A keyless machine running llama.cpp or Ollama should be able to answer
requests without any cloud provider. This module owns the safety rules for
that lane; ``megacook.config`` validates the ``[local_models]`` section with
them and synthesises one anonymous provider (``local``, ``local-2``, ...)
per endpoint, so the router's existing free-only, privacy, kill-switch,
sendguard and streaming machinery applies unchanged.

Safety rules (fail closed):

- Endpoints are literal loopback IPs only (127.0.0.0/8 or ::1) over plain
  HTTP with an explicit port. Hostnames -- even ``localhost`` -- are refused:
  a name is not proof the next connection lands on loopback (DNS rebinding),
  and this lane never needs TLS because it never leaves the machine.
- Only model ids the operator explicitly listed are routed. Ids that
  indicate a cloud-backed model (Ollama's ``-cloud`` / ``:cloud`` models,
  which are served remotely) are refused outright: listing one here would
  silently send requests off the machine.
- Discovery probes only configured endpoints plus the standard llama.cpp /
  Ollama loopback ports, with short timeouts, no redirects and no proxy.
  It prints a proposed config snippet and never rewrites the config or
  downloads a model.
- The module CLI (``python3 -m megacook.local_models start|stop|status``)
  manages only servers it started itself, bound to 127.0.0.1, from binaries
  already on PATH (nothing is downloaded, £0). It records pid + /proc
  start-time + cmdline in a private state dir and re-verifies all three
  before signalling, so a planted or stale state file can never make
  ``stop`` kill somebody else's process. The child environment is scrubbed
  to an allowlist: provider API keys never reach the local server.

- The opt-in lifecycle (``start_server``/``stop_server``/``server_status``)
  can start an already-installed llama.cpp/Ollama binary itself, pinned to a
  literal loopback address, with pidfile/state under a caller-chosen state
  directory. It never downloads a model (Ollama is only ``serve``; llama.cpp
  needs an existing local model file), never spends, and fails closed: an
  unhealthy or exiting server is killed and its state removed, and
  ``stop_server`` never signals a pid whose recorded /proc start-time does
  not match (pid reuse).

"""
from __future__ import annotations

import argparse
import contextlib
import signal
import stat as _stat
import subprocess
import sys
import tempfile
import time
import fcntl
import ipaddress
import math
import json
import os
import re
import shutil
import signal
import stat as _stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Standard loopback OpenAI-compatible bases: Ollama, then llama.cpp.
STANDARD_ENDPOINTS = (
    "http://127.0.0.1:11434/v1",
    "http://127.0.0.1:8080/v1",
)

POLICIES = ("fallback", "prefer")

_CLOUD = re.compile(r"(?i)(?:^|[:/_-])cloud(?:$|[:/_-])")
_PATH = re.compile(r"(?:/[A-Za-z0-9._~-]+)*")


def is_cloud_model_id(mid) -> bool:
    """True when a model id indicates a remotely served (cloud) model."""
    return isinstance(mid, str) and bool(_CLOUD.search(mid))


def validate_endpoint(url) -> str:
    """Return the normalised endpoint, or raise ValueError.

    Literal loopback IP, plain HTTP, explicit port, no credentials, query,
    fragment or dot segments.
    """
    if not isinstance(url, str) or not url or url != url.strip():
        raise ValueError("local_models endpoint must be a URL string")
    if any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in url) or "\\" in url:
        raise ValueError(f"local_models endpoint {url!r} contains illegal characters")
    parts = urllib.parse.urlsplit(url.rstrip("/"))
    if parts.scheme != "http":
        raise ValueError(
            f"local_models endpoint {url!r} must be plain http to a literal "
            "loopback address (https/hostnames are refused for this lane)")
    if parts.username or parts.password or "@" in parts.netloc:
        raise ValueError(f"local_models endpoint {url!r} must not carry credentials")
    if parts.query or parts.fragment:
        raise ValueError(f"local_models endpoint {url!r} must not carry a query or fragment")
    host = parts.hostname or ""
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        raise ValueError(
            f"local_models endpoint {url!r}: hostnames are refused; use a "
            "literal loopback IP (127.0.0.1 or ::1)") from None
    # IPv4-mapped/6to4 forms can smuggle a non-loopback v4 address past a
    # naive is_loopback check on some stacks; only plain loopback is allowed.
    if not addr.is_loopback or getattr(addr, "ipv4_mapped", None) is not None \
            or getattr(addr, "sixtofour", None) is not None:
        raise ValueError(f"local_models endpoint {url!r} is not a loopback address")
    try:
        port = parts.port
    except ValueError:
        raise ValueError(f"local_models endpoint {url!r} has an invalid port") from None
    if port is None or not 1 <= port <= 65535:
        raise ValueError(f"local_models endpoint {url!r} must carry an explicit port")
    if not _PATH.fullmatch(parts.path) or ".." in parts.path:
        raise ValueError(f"local_models endpoint {url!r} has an invalid path")
    return url.rstrip("/")


def validate_model_id(mid) -> str:
    if not isinstance(mid, str) or not mid or mid != mid.strip() \
            or any(c.isspace() for c in mid) or "://" in mid:
        raise ValueError(f"local_models model id {mid!r} is invalid")
    if is_cloud_model_id(mid):
        raise ValueError(
            f"local_models model {mid!r} indicates a cloud-backed model and "
            "is refused: it would be served off this machine")
    return mid


def provider_name(index: int) -> str:
    return "local" if index == 0 else f"local-{index + 1}"


def normalise_section(section) -> dict:
    """Validate a raw ``[local_models]`` table; return the normalised form.

    Raises ValueError with an operator-facing message. ``config.validate``
    wraps these as ConfigError. Endpoints may be plain URL strings (using
    the section-level ``models`` allowlist) or tables with their own
    ``url``/``models``.
    """
    if section is None:
        section = {}
    if not isinstance(section, dict):
        raise ValueError("local_models must be a table")
    known = {"enabled", "policy", "endpoints", "models", "max_concurrency",
             "queue_timeout_seconds", "recheck_seconds", "timeout_seconds",
             "probe_timeout_seconds"}
    unknown = set(section) - known
    if unknown:
        raise ValueError("local_models: unknown keys: " + ", ".join(sorted(unknown)))
    out = {
        "enabled": section.get("enabled", False),
        "policy": section.get("policy", "fallback"),
        "max_concurrency": section.get("max_concurrency", 1),
        "queue_timeout_seconds": section.get("queue_timeout_seconds", 5),
        "recheck_seconds": section.get("recheck_seconds", 30),
        "timeout_seconds": section.get("timeout_seconds", 120),
        "probe_timeout_seconds": section.get("probe_timeout_seconds", 1),
    }
    if not isinstance(out["enabled"], bool):
        raise ValueError("local_models.enabled must be true or false")
    if out["policy"] not in POLICIES:
        raise ValueError("local_models.policy must be 'fallback' or 'prefer'")
    for key, lo, hi in (("max_concurrency", 1, 8),
                        ("queue_timeout_seconds", 0, 60),
                        ("recheck_seconds", 1, 3600),
                        ("timeout_seconds", 1, 600),
                        ("probe_timeout_seconds", 0.1, 10)):
        v = out[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise ValueError(f"local_models.{key} must be a number between {lo} and {hi}")
    if isinstance(out["max_concurrency"], float):
        if not out["max_concurrency"].is_integer():
            raise ValueError("local_models.max_concurrency must be an integer")
        out["max_concurrency"] = int(out["max_concurrency"])

    models = section.get("models", [])
    if not isinstance(models, list):
        raise ValueError("local_models.models must be an array of model ids")
    models = [validate_model_id(m) for m in models]
    if len(set(models)) != len(models):
        raise ValueError("local_models.models contains duplicates")

    raw_endpoints = section.get("endpoints", [])
    if not isinstance(raw_endpoints, list):
        raise ValueError("local_models.endpoints must be an array")
    endpoints = []
    seen_urls = set()
    for i, entry in enumerate(raw_endpoints):
        if isinstance(entry, str):
            url, entry_models = entry, list(models)
        elif isinstance(entry, dict):
            if set(entry) - {"url", "models", "provider"}:
                raise ValueError("local_models endpoint tables may only set url and models")
            if "provider" in entry and entry["provider"] != provider_name(i):
                # Only the normalised form from a previous validate() may
                # carry the synthesised provider name, and only in place.
                raise ValueError("local_models endpoint provider name is assigned, not configured")
            url = entry.get("url")
            entry_models = entry.get("models", list(models))
            if not isinstance(entry_models, list):
                raise ValueError("local_models endpoint models must be an array of model ids")
            entry_models = [validate_model_id(m) for m in entry_models]
            if len(set(entry_models)) != len(entry_models):
                raise ValueError("local_models endpoint models contains duplicates")
        else:
            raise ValueError("local_models.endpoints entries must be URLs or {url, models} tables")
        url = validate_endpoint(url)
        if url in seen_urls:
            raise ValueError(f"local_models endpoint {url} is listed twice")
        seen_urls.add(url)
        endpoints.append({"url": url, "models": entry_models,
                          "provider": provider_name(i)})
    if out["enabled"]:
        if not endpoints:
            raise ValueError("local_models.enabled needs at least one endpoint")
        for ep in endpoints:
            if not ep["models"]:
                raise ValueError(
                    f"local_models endpoint {ep['url']} has no allowed models; "
                    "list them in local_models.models or the endpoint table")
    out["models"] = models
    out["endpoints"] = endpoints
    return out


def local_providers(cfg) -> set:
    """Provider names synthesised from the local lane in a validated config."""
    section = (cfg or {}).get("local_models") or {}
    if not section.get("enabled"):
        return set()
    return {ep["provider"] for ep in section.get("endpoints") or []
            if isinstance(ep, dict) and ep.get("provider")}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def discover(endpoints, timeout=1.0) -> list:
    """Probe loopback endpoints' ``/models``; return what answered.

    Each result is ``{url, models, rejected_cloud_models}``. Unreachable,
    redirecting or malformed endpoints are simply absent. Non-loopback or
    hostname endpoints raise ValueError before any connection is made.
    No proxy is used and redirects are never followed.
    """
    urls = [validate_endpoint(u) for u in endpoints]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    results = []
    for url in urls:
        req = urllib.request.Request(url + "/models",
                                     headers={"Accept": "application/json"})
        try:
            with opener.open(req, timeout=timeout) as resp:
                if getattr(resp, "status", 200) != 200:
                    continue
                raw = resp.read(1024 * 1024 + 1)
        except (OSError, urllib.error.URLError):
            continue
        if len(raw) > 1024 * 1024:
            continue
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        data = obj.get("data") if isinstance(obj, dict) else None
        if not isinstance(data, list):
            continue
        models, rejected = [], []
        for row in data:
            mid = row.get("id") if isinstance(row, dict) else None
            if not isinstance(mid, str) or not mid or any(c.isspace() for c in mid):
                continue
            (rejected if is_cloud_model_id(mid) else models).append(mid)
        results.append({"url": url, "models": models,
                        "rejected_cloud_models": rejected})
    return results


def proposed_snippet(results) -> str:
    """A ``[local_models]`` snippet for the operator to paste, never applied."""
    lines = ["[local_models]", "enabled = true", 'policy = "fallback"']
    usable = [r for r in results if r.get("models")]
    if len(usable) == 1:
        r = usable[0]
        lines.append(f"endpoints = [{json.dumps(r['url'])}]")
        lines.append("models = [" + ", ".join(json.dumps(m) for m in r["models"]) + "]")
    else:
        lines.append("endpoints = [")
        for r in usable:
            models = ", ".join(json.dumps(m) for m in r["models"])
            lines.append(f"  {{ url = {json.dumps(r['url'])}, models = [{models}] }},")
        lines.append("]")
        lines.append("models = []")
    lines.append("# Add \"local\" to security.private_providers only if this lane")
    lines.append("# may receive private requests.")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Lifecycle: start/stop/status for a server megacook itself manages.
# ---------------------------------------------------------------------------

ENGINES = {
    "ollama": {"binary": "ollama", "port": 11434},
    "llama": {"binary": "llama-server", "port": 8080},
}

# Only these variables reach the child; everything else (provider keys,
# tokens, proxy settings) is scrubbed.
_ENV_ALLOW = ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR",
              "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
              "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
              "OLLAMA_MODELS")
_LOG_CAP = 5_000_000


class LocalServerError(RuntimeError):
    """Operator-facing lifecycle failure (fail closed, nothing signalled)."""


def _is_regular(st) -> bool:
    return _stat.S_ISREG(st.st_mode)


def _endpoint(port: int) -> str:
    return f"http://127.0.0.1:{port}/v1"


def default_state_dir() -> Path:
    xdg = os.environ.get("XDG_STATE_HOME") or ""
    base = Path(xdg) if os.path.isabs(xdg) else Path.home() / ".local" / "state"
    return base / "megacook" / "local-models"


def _check_engine(engine) -> str:
    if not isinstance(engine, str) or engine not in ENGINES:
        raise LocalServerError(
            f"unknown engine {engine!r}; choose from {', '.join(sorted(ENGINES))}")
    return engine


def _ensure_state_dir(state_dir, create: bool = True,
                      strict: bool = False) -> Path:
    d = Path(state_dir) if state_dir else default_state_dir()
    if d.is_symlink():
        raise LocalServerError(f"state dir {d} is a symlink; refusing")
    if not create and not d.exists():
        return d  # status/stop on a fresh machine create nothing
    try:
        d.mkdir(parents=True, mode=0o700, exist_ok=True)
    except OSError as exc:
        raise LocalServerError(f"cannot create state dir {d}: {exc}") from None
    st = d.stat()
    if st.st_uid != os.getuid():
        raise LocalServerError(f"state dir {d} must be owned by you")
    # Group/world-writable would let another user plant a state file naming
    # a foreign pid (pid+starttime+cmdline are all world-readable in /proc)
    # and have stop signal it: write access to this dir is the authority.
    # Start/stop therefore tighten an owned dir to 0700 first; status is a
    # read path and changes nothing.
    if strict and st.st_mode & 0o022:
        try:
            d.chmod(0o700)
        except OSError as exc:
            raise LocalServerError(
                f"cannot tighten state dir {d} to 0700: {exc}") from None
    return d


@contextlib.contextmanager
def _locked(d: Path, engine: str):
    path = d / f"{engine}.lock"
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
                     | os.O_NONBLOCK, 0o600)
    except OSError as exc:
        raise LocalServerError(f"cannot open lock file {path}: {exc}") from None
    try:
        st = os.fstat(fd)
        if not _is_regular(st) or st.st_nlink != 1:
            raise LocalServerError(
                f"lock file {path} is not a private regular file; refusing")
        os.fchmod(fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _proc_identity(pid: int):
    """{state, starttime, cmdline} from /proc, or None if pid is gone."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_bytes()
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return None
    except OSError:
        return {"state": "?", "starttime": None, "cmdline": []}
    # comm (field 2) may contain spaces/parens; fields after the last ')'
    # start at field 3 (state), so starttime (field 22) is index 19.
    rest = stat.rpartition(b")")[2].split()
    if len(rest) < 20:
        return {"state": "?", "starttime": None, "cmdline": []}
    # First two tokens identify the process: a real binary is argv[0], a
    # shebang wrapper shows as [interpreter, /path/to/binary, ...].
    tokens = [os.path.basename(t.decode(errors="replace"))
              for t in cmdline.split(b"\0")[:2] if t]
    return {"state": rest[0].decode(errors="replace"),
            "starttime": int(rest[19]), "cmdline": tokens}


def _read_state(d: Path, engine: str):
    path = d / f"{engine}.json"
    try:
        # O_NONBLOCK: a planted FIFO must not hang status/stop; the size
        # cap is enforced while reading, not after an unbounded read.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise LocalServerError(
            f"state file {path} is a symlink; refusing"
            if path.is_symlink() else
            f"cannot read state file {path}: {exc}") from None
    try:
        st = os.fstat(fd)
        if not _is_regular(st) or st.st_nlink != 1 or st.st_size > 65536:
            return {"malformed": True}
        chunks, remaining = [], 65537
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except OSError as exc:
        raise LocalServerError(f"cannot read state file {path}: {exc}") from None
    finally:
        os.close(fd)
    if len(raw) > 65536:
        return {"malformed": True}
    try:
        obj = json.loads(raw)
    except ValueError:
        return {"malformed": True}
    return obj if isinstance(obj, dict) else {"malformed": True}

def _classify(d: Path, engine: str) -> dict:
    """Status dict; state is running|stopped|stale|unverified."""
    port = ENGINES[engine]["port"]
    out = {"engine": engine, "state": "stopped", "pid": None, "port": port,
           "endpoint": _endpoint(port), "answering": False, "models": [],
           "rejected_cloud_models": [], "already_running": False}
    raw = _read_state(d, engine)
    if raw is None:
        return out
    pid, sport = raw.get("pid"), raw.get("port")
    if isinstance(sport, int) and not isinstance(sport, bool) \
            and 1 <= sport <= 65535:
        out["port"], out["endpoint"] = sport, _endpoint(sport)
    if isinstance(pid, int) and not isinstance(pid, bool):
        out["pid"] = pid
    ident = None
    if out["pid"] is not None and out["pid"] > 1 \
            and out["pid"] != os.getpid():
        ident = _proc_identity(out["pid"])
        if ident is None or ident["state"] == "Z":
            out["state"] = "stale"  # dead pid: nothing to signal, safe
            return out
    if raw.get("malformed") or raw.get("engine") != engine \
            or ident is None \
            or raw.get("endpoint") != out["endpoint"] \
            or not isinstance(raw.get("starttime"), int) \
            or not isinstance(raw.get("cmdline"), list) \
            or not raw["cmdline"] \
            or not all(isinstance(t, str) and t for t in raw["cmdline"]) \
            or ident["starttime"] != raw["starttime"] \
            or ident["cmdline"] != raw["cmdline"]:
        # Pid reuse or a foreign process: never signal it.
        out["state"] = "unverified"
    else:
        out["state"] = "running"
    return out


def _probe(status: dict) -> dict:
    found = discover([status["endpoint"]], timeout=1.0)
    if found:
        status["answering"] = True
        status["models"] = found[0]["models"]
        status["rejected_cloud_models"] = found[0]["rejected_cloud_models"]
    return status


def server_status(engine, *, state_dir=None, probe: bool = True) -> dict:
    _check_engine(engine)
    d = _ensure_state_dir(state_dir, create=False)
    status = _classify(d, engine)
    return _probe(status) if probe else status


def _write_state(d: Path, engine: str, state: dict) -> None:
    tmp = d / f".{engine}.json.tmp{os.getpid()}"
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(state, fh, sort_keys=True)
            fh.write("\n")
        os.replace(tmp, d / f"{engine}.json")
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _remove_state(d: Path, engine: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        (d / f"{engine}.json").unlink()


def _log_tail(d: Path, engine: str) -> str:
    try:
        fd = os.open(d / f"{engine}.log",
                     os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return ""
    try:
        st = os.fstat(fd)
        if not _is_regular(st):
            return ""
        os.lseek(fd, max(0, st.st_size - 2000), os.SEEK_SET)
        raw = os.read(fd, 2000)
    except OSError:
        return ""
    finally:
        os.close(fd)
    lines = raw.decode(errors="replace").splitlines()[-5:]
    clean = ["".join(c if c.isprintable() else "?" for c in line)[:200]
             for line in lines]
    return "; ".join(clean)

def start_server(engine, *, state_dir=None, port=None, model=None,
                 wait: float = 10.0) -> dict:
    """Start the engine on 127.0.0.1 (detached) or report it already running."""
    _check_engine(engine)
    if port is not None and (isinstance(port, bool)
                             or not isinstance(port, int)
                             or not 1 <= port <= 65535):
        raise LocalServerError(f"invalid port {port!r}")
    if not 0 <= wait <= 120:
        raise LocalServerError("wait must be between 0 and 120 seconds")
    port = port or ENGINES[engine]["port"]
    if engine == "llama":
        if not model:
            raise LocalServerError(
                "llama needs --model PATH to an existing .gguf file "
                "(megacook never downloads models)")
        mpath = Path(model).expanduser()
        if mpath.suffix.lower() != ".gguf" or not mpath.is_file() \
                or mpath.stat().st_size == 0:
            raise LocalServerError(f"model {model!r} is not an existing .gguf file")
        model = str(mpath.resolve())
    elif model:
        raise LocalServerError("--model only applies to --engine llama")

    d = _ensure_state_dir(state_dir, strict=True)
    with _locked(d, engine):
        status = _classify(d, engine)
        if status["state"] == "running":
            status["already_running"] = True
            return _probe(status)
        if status["state"] == "unverified":
            raise LocalServerError(
                f"{engine} state file names pid {status['pid']} which cannot "
                "be verified as a server megacook started; refusing to start "
                f"over it (inspect/remove {d / (engine + '.json')} manually)")
        if status["state"] == "stale":
            _remove_state(d, engine)

        if discover([_endpoint(port)], timeout=0.5):
            raise LocalServerError(
                f"something already answers on {_endpoint(port)}; refusing "
                "to start over it or claim it as managed")
        binary_name = ENGINES[engine]["binary"]
        binary = shutil.which(binary_name)
        if not binary:
            raise LocalServerError(
                f"{binary_name} not found on PATH; install it yourself -- "
                "megacook never downloads binaries or models (£0)")
        env = {k: os.environ[k] for k in _ENV_ALLOW if k in os.environ}
        if engine == "ollama":
            argv = [binary, "serve"]
            env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
            # Honoured by newer Ollama; cloud ids are refused regardless.
            env["OLLAMA_NO_CLOUD"] = "1"
        else:
            argv = [binary, "--host=127.0.0.1", f"--port={port}",
                    f"--model={model}"]

        log_path = d / f"{engine}.log"
        try:
            log_fd = os.open(log_path,
                             os.O_CREAT | os.O_WRONLY | os.O_APPEND
                             | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        except OSError as exc:
            raise LocalServerError(f"cannot open log {log_path}: {exc}") from None
        try:
            log_st = os.fstat(log_fd)
            if not _is_regular(log_st) or log_st.st_nlink != 1:
                raise LocalServerError(
                    f"log {log_path} is not a private regular file; refusing")
            os.fchmod(log_fd, 0o600)
            if log_st.st_size > _LOG_CAP:
                os.ftruncate(log_fd, 0)
            try:
                proc = subprocess.Popen(
                    argv, stdin=subprocess.DEVNULL, stdout=log_fd,
                    stderr=subprocess.STDOUT, env=env,
                    start_new_session=True, close_fds=True)
            except OSError as exc:
                raise LocalServerError(
                    f"cannot start {binary_name}: {exc}") from None
        finally:
            os.close(log_fd)

        # Record identity only once the child has exec'd the real binary;
        # before exec, /proc still shows this process's cmdline.
        ident, deadline = None, time.monotonic() + 5
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            ident = _proc_identity(proc.pid)
            if ident and binary_name in ident["cmdline"]:
                break
            ident = None
            time.sleep(0.02)
        if ident is None:
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
            tail = _log_tail(d, engine)
            raise LocalServerError(
                f"{binary_name} exited during startup"
                + (f": {tail}" if tail else f" (see {log_path})"))
        try:
            _write_state(d, engine, {
                "engine": engine, "pid": proc.pid, "port": port,
                "endpoint": _endpoint(port), "cmdline": ident["cmdline"],
                "starttime": ident["starttime"],
            })
        except OSError as exc:
            with contextlib.suppress(OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
            raise LocalServerError(
                f"cannot record {engine} state, server stopped: {exc}"
            ) from None

        status = _classify(d, engine)
        deadline = time.monotonic() + max(wait, 0.2)
        while True:
            if proc.poll() is not None:
                _remove_state(d, engine)
                tail = _log_tail(d, engine)
                raise LocalServerError(
                    f"{binary_name} exited during startup"
                    + (f": {tail}" if tail else f" (see {log_path})"))
            _probe(status)
            if status["answering"] or time.monotonic() >= deadline:
                if proc.poll() is not None:
                    _remove_state(d, engine)
                    raise LocalServerError(
                        f"{binary_name} exited during startup "
                        f"(see {log_path})")
                return status
            time.sleep(0.05)


def _gone(pid: int) -> bool:
    with contextlib.suppress(ChildProcessError, OSError):
        os.waitpid(pid, os.WNOHANG)  # reap if it is our child
    ident = _proc_identity(pid)
    return ident is None or ident["state"] == "Z"


def stop_server(engine, *, state_dir=None, timeout: float = 10.0) -> dict:
    """Stop a verified managed server; idempotent when not running."""
    _check_engine(engine)
    if not 0 <= timeout <= 60:
        raise LocalServerError("timeout must be between 0 and 60 seconds")
    d = _ensure_state_dir(state_dir, create=False, strict=True)
    if not d.exists():
        return {"engine": engine, "state": "stopped", "pid": None,
                "port": ENGINES[engine]["port"],
                "endpoint": _endpoint(ENGINES[engine]["port"]),
                "answering": False, "models": [],
                "rejected_cloud_models": [], "already_running": False}
    with _locked(d, engine):
        status = _classify(d, engine)
        if status["state"] in ("stopped", "stale"):
            _remove_state(d, engine)
            status.update(state="stopped", pid=None)
            return status
        if status["state"] == "unverified":
            raise LocalServerError(
                f"refusing to stop {engine}: pid {status['pid']} cannot be "
                "verified as a server megacook started, so nothing was "
                "signalled")
        pid = status["pid"]
        for sig, grace in ((signal.SIGTERM, timeout), (signal.SIGKILL, 5.0)):
            # Re-verify immediately before each signal: the pid may have
            # been recycled while we waited.
            if _classify(d, engine)["state"] != "running":
                break
            try:
                if os.getpgid(pid) == pid:
                    os.killpg(pid, sig)
                else:
                    os.kill(pid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + grace
            while not _gone(pid) and time.monotonic() < deadline:
                time.sleep(0.02)
            if _gone(pid):
                break
        if not _gone(pid):
            raise LocalServerError(
                f"{engine} pid {pid} did not exit; state file kept")
        _remove_state(d, engine)
        status.update(state="stopped", pid=None, answering=False, models=[])
        return status


def _format(status: dict) -> str:
    parts = [f"{status['engine']}: {status['state']}"]
    if status["pid"]:
        parts.append(f"pid {status['pid']}")
    parts.append(status["endpoint"])
    parts.append("answering" if status["answering"] else "not answering")
    if status["models"]:
        parts.append("models: " + ", ".join(status["models"]))
    if status.get("already_running"):
        parts.append("already running")
    return parts[0] + " (" + ", ".join(parts[1:]) + ")"


def _port_arg(value: str) -> int:
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid port {value!r}") from None
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.local_models",
        description="Start, stop or inspect a loopback local-model server "
                    "(Ollama or llama.cpp) managed by megacook. Nothing is "
                    "downloaded; the server binds 127.0.0.1 only. "
                    "status exits 3 when not running.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    parsers = {}
    for cmd, helptext in (("start", "start a managed local server"),
                          ("stop", "stop the managed local server"),
                          ("status", "show managed local server status")):
        p = sub.add_parser(cmd, help=helptext)
        p.add_argument("--engine", choices=sorted(ENGINES),
                       default=None if cmd == "status" else "ollama",
                       help="ollama (default) or llama"
                            + ("; status shows both if omitted"
                               if cmd == "status" else ""))
        p.add_argument("--state-dir",
                       help="state directory (default: "
                            "$XDG_STATE_HOME/megacook/local-models)")
        p.add_argument("--json", action="store_true", help="print JSON")
        parsers[cmd] = p
    parsers["start"].add_argument("--port", type=_port_arg,
                                  help="loopback port (default: engine standard)")
    parsers["start"].add_argument("--model",
                                  help="existing .gguf file (llama only)")
    parsers["start"].add_argument("--wait", type=float, default=10.0,
                                  help="seconds to wait for it to answer")
    parsers["stop"].add_argument("--timeout", type=float, default=10.0,
                                 help="seconds before SIGKILL")
    parsers["status"].add_argument("--no-probe", action="store_true",
                                   help="do not probe the endpoint")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "start":
            result = start_server(args.engine, state_dir=args.state_dir,
                                  port=args.port, model=args.model,
                                  wait=args.wait)
            print(json.dumps(result, sort_keys=True) if args.json
                  else _format(result))
            return 0
        if args.cmd == "stop":
            result = stop_server(args.engine, state_dir=args.state_dir,
                                 timeout=args.timeout)
            print(json.dumps(result, sort_keys=True) if args.json
                  else f"{args.engine}: stopped")
            return 0
        engines = [args.engine] if args.engine else list(ENGINES)
        rows = [server_status(e, state_dir=args.state_dir,
                              probe=not args.no_probe) for e in engines]
        if args.json:
            print(json.dumps(rows, sort_keys=True))
        else:
            for row in rows:
                print(_format(row))
        return 0 if all(r["state"] == "running" for r in rows) else 3
    except (LocalServerError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
# Opt-in local server lifecycle: detect / start / stop / status / health.
# ---------------------------------------------------------------------------

class LocalServerError(RuntimeError):
    """The local model server could not be started/stopped safely."""


# engine -> (binary name, default port, state-file stem)
_ENGINES = {
    "ollama": ("ollama", 11434, "ollama"),
    "llama.cpp": ("llama-server", 8080, "llama-cpp"),
}
_ENGINE_ALIASES = {"llama-cpp": "llama.cpp", "llama-server": "llama.cpp",
                   "llamacpp": "llama.cpp"}


def _engine(engine) -> str:
    if not isinstance(engine, str):
        raise LocalServerError(
            f"unknown local engine {engine!r}; use 'ollama' or 'llama.cpp'")
    name = _ENGINE_ALIASES.get(engine, engine)
    if name not in _ENGINES:
        raise LocalServerError(
            f"unknown local engine {engine!r}; use 'ollama' or 'llama.cpp'")
    return name


def _timeout(value, name: str, maximum: float) -> float:
    """A finite, bounded, positive timeout; NaN/inf/huge values fail closed.

    Without this, ``health_timeout=float('nan')`` makes every deadline
    comparison False and the health loop never times out.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LocalServerError(f"{name} must be a positive number")
    try:
        seconds = float(value)
    except OverflowError:
        raise LocalServerError(f"{name} must be a positive number") from None
    if not math.isfinite(seconds) or not 0 < seconds <= maximum:
        raise LocalServerError(
            f"{name} must be between 0 and {maximum:g} seconds")
    return seconds


def detect_binaries(path=None) -> dict:
    """Installed local-server binaries: ``{engine: path or None}``.

    Detection only looks on ``path`` (default: ``$PATH``); it runs nothing,
    installs nothing and downloads nothing.
    """
    return {engine: shutil.which(binary, path=path)
            for engine, (binary, _port, _stem) in _ENGINES.items()}


def _state_paths(engine: str, state_dir) -> tuple[Path, Path, Path, Path]:
    stem = _ENGINES[engine][2]
    base = Path(state_dir)
    return (base / f"local-model-{stem}.json",
            base / f"local-model-{stem}.pid",
            base / f"local-model-{stem}.log",
            base / f"local-model-{stem}.lock")


def _proc_starttime(pid: int):
    """``/proc/<pid>`` start-time token, or None when unreadable/dead/zombie."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rest = raw.rpartition(")")[2].split()
    if len(rest) < 20 or rest[0] == "Z":
        return None
    return rest[19]  # field 22 overall; rest[0] is field 3 (state)


def _pid_alive(pid) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        return False
    return _proc_starttime(pid) is not None


def _read_state(engine: str, state_dir):
    statefile, _pidfile, _log, _lock = _state_paths(engine, state_dir)
    if not statefile.is_file():
        return None
    try:
        state = json.loads(statefile.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise LocalServerError(f"corrupt local server state {statefile}: {e}") from e
    if not isinstance(state, dict) or state.get("engine") != engine \
            or not isinstance(state.get("pid"), int) \
            or isinstance(state.get("pid"), bool) or state["pid"] <= 1:
        raise LocalServerError(f"corrupt local server state {statefile}")
    try:
        validate_endpoint(state.get("endpoint"))
    except ValueError as e:
        raise LocalServerError(f"corrupt local server state {statefile}: {e}") from e
    return state


def _identity_matches(state: dict) -> bool:
    """True only when the recorded pid is alive and is the process we started."""
    recorded = state.get("proc_starttime")
    current = _proc_starttime(state["pid"])
    return current is not None and recorded is not None \
        and str(recorded) == current


def _remove_state(engine: str, state_dir) -> None:
    statefile, pidfile, _log, _lock = _state_paths(engine, state_dir)
    for p in (statefile, pidfile):
        try:
            p.unlink()
        except OSError:
            pass


def _write_state(engine: str, state_dir, state: dict) -> None:
    statefile, pidfile, _log, _lock = _state_paths(engine, state_dir)
    for path, text in ((statefile, json.dumps(state, indent=2) + "\n"),
                       (pidfile, f"{state['pid']}\n")):
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


class _EngineLock:
    """Serialise start/stop transitions for one engine (Linux flock)."""

    def __init__(self, engine: str, state_dir):
        self._path = _state_paths(engine, state_dir)[3]
        self._fh = None

    def __enter__(self):
        self._path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # O_NOFOLLOW: a planted symlink must not redirect the lock
            # (or, below, the log) onto an unrelated file.
            fd = os.open(self._path,
                         os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        except OSError as e:
            raise LocalServerError(
                f"cannot open local server lock {self._path}: {e}") from e
        self._fh = os.fdopen(fd, "a+", encoding="utf-8")
        fcntl.flock(self._fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self._fh, fcntl.LOCK_UN)
        self._fh.close()
        self._fh = None
        return False


def server_status(engine, *, state_dir, probe: bool = True) -> dict:
    """Status of a megacook-started local server; never starts/kills anything.

    ``running`` is True only when the recorded pid is alive and its /proc
    start-time matches the state file (a reused pid reports not running).
    With ``probe``, ``healthy``/``models`` come from the loopback /models
    endpoint via :func:`discover`.
    """
    engine = _engine(engine)
    state = _read_state(engine, state_dir)
    if state is None:
        return {"engine": engine, "running": False, "healthy": False,
                "pid": None, "endpoint": None, "models": []}
    running = _identity_matches(state)
    models: list = []
    healthy = False
    if running and probe:
        found = discover([state["endpoint"]], timeout=1.0)
        if found:
            healthy = True
            models = found[0]["models"]
    return {"engine": engine, "running": running, "healthy": healthy,
            "pid": state["pid"] if running else None,
            "endpoint": state["endpoint"], "models": models,
            "model": state.get("model"), "binary": state.get("binary"),
            "started_at": state.get("started_at")}


def _reap(pid: int) -> None:
    """Reap the server if it is this process's child (no zombie left)."""
    try:
        os.waitpid(pid, os.WNOHANG)
    except (ChildProcessError, OSError):
        pass


def _terminate(pid: int, timeout: float, expected_starttime=None) -> bool:
    """SIGTERM then SIGKILL our process group; True when the pid is gone.

    Identity is re-checked immediately before each signal: if the pid
    died and was reused since the caller's check, the new process is
    never signalled and the original counts as gone.
    """
    for sig, wait in ((signal.SIGTERM, timeout), (signal.SIGKILL, 5.0)):
        current = _proc_starttime(pid)
        if current is None:
            _reap(pid)
            return True
        if expected_starttime is not None \
                and str(expected_starttime) != current:
            return True  # reused pid: not ours, do not signal it
        try:
            if os.getpgid(pid) == pid:
                os.killpg(pid, sig)
            else:
                os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            return _proc_starttime(pid) is None
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            current = _proc_starttime(pid)
            if current is None:
                _reap(pid)
                return True
            if expected_starttime is not None \
                    and str(expected_starttime) != current:
                return True
            time.sleep(0.05)
    current = _proc_starttime(pid)
    return current is None or (expected_starttime is not None
                               and str(expected_starttime) != current)


def stop_server(engine, *, state_dir, timeout: float = 10.0) -> dict:
    """Stop a megacook-started local server; idempotent.

    A dead or pid-reused state file is cleaned without signalling anything.
    """
    engine = _engine(engine)
    timeout = _timeout(timeout, "timeout", 300.0)
    with _EngineLock(engine, state_dir):
        state = _read_state(engine, state_dir)
        if state is None:
            return {"engine": engine, "stopped": False, "reason": "not running"}
        if not _identity_matches(state):
            _remove_state(engine, state_dir)
            return {"engine": engine, "stopped": False,
                    "reason": "stale state cleaned; recorded pid not signalled"}
        if not _terminate(state["pid"], timeout, state.get("proc_starttime")):
            raise LocalServerError(
                f"{engine} server pid {state['pid']} did not stop; state kept")
        _remove_state(engine, state_dir)
        return {"engine": engine, "stopped": True, "pid": state["pid"],
                "endpoint": state["endpoint"]}


def start_server(engine, *, state_dir, host: str = "127.0.0.1", port=None,
                 model=None, model_path=None, binary=None,
                 health_timeout: float = 30.0) -> dict:
    """Start an installed local model server on loopback; return its status.

    Opt-in and fail closed. ``ollama`` runs ``ollama serve`` with
    ``OLLAMA_HOST`` pinned to the loopback endpoint (never ``pull``/``run``,
    so nothing downloads; a named ``model`` must already be present
    locally). ``llama.cpp`` runs ``llama-server -m <model_path>`` and
    ``model_path`` must be an existing local file. The server must answer
    ``/models`` within ``health_timeout`` seconds or it is killed and no
    state is left behind.
    """
    engine = _engine(engine)
    binary_name, default_port, _stem = _ENGINES[engine]
    if port is None:
        port = default_port
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise LocalServerError(f"port must be an integer 1-65535, got {port!r}")
    if not isinstance(host, str) or not host:
        raise LocalServerError("host must be a literal loopback IP")
    hostport = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    try:
        endpoint = validate_endpoint(f"http://{hostport}/v1")
    except ValueError as e:
        raise LocalServerError(str(e)) from e
    health_timeout = _timeout(health_timeout, "health_timeout", 3600.0)
    if model is not None:
        try:
            model = validate_model_id(model)
        except ValueError as e:
            raise LocalServerError(str(e)) from e

    argv: list[str]
    env = dict(os.environ)
    if engine == "ollama":
        if model_path is not None:
            raise LocalServerError("ollama takes model=, not model_path=")
        argv = ["serve"]  # never pull/run: those can download a model
        env["OLLAMA_HOST"] = hostport
        env["OLLAMA_NO_CLOUD"] = "1"
    else:
        if not model_path or not isinstance(model_path, str) \
                or "://" in model_path:
            raise LocalServerError(
                "llama.cpp needs model_path= to an existing local model file; "
                "megacook never downloads models")
        model_file = Path(model_path).expanduser()
        if not model_file.is_file():
            raise LocalServerError(f"model file not found: {model_path}")
        argv = ["-m", str(model_file.resolve()), "--host", host,
                "--port", str(port)]
        if model:
            argv += ["--alias", model]

    if binary is not None:
        if not isinstance(binary, (str, os.PathLike)):
            raise LocalServerError(
                f"binary not found or not executable: {binary!r}")
        exe = Path(binary).expanduser()
        if not exe.is_file() or not os.access(exe, os.X_OK):
            raise LocalServerError(f"binary not found or not executable: {binary}")
        exe_path = str(exe.resolve())
    else:
        exe_path = shutil.which(binary_name)
        if not exe_path:
            raise LocalServerError(
                f"{binary_name} not found on PATH; install {engine} yourself "
                "first (megacook never downloads binaries or models)")

    with _EngineLock(engine, state_dir):
        existing = _read_state(engine, state_dir)
        if existing is not None:
            if _identity_matches(existing):
                raise LocalServerError(
                    f"{engine} server already running (pid {existing['pid']}, "
                    f"{existing['endpoint']}); stop it first")
            _remove_state(engine, state_dir)  # stale: dead or reused pid

        if discover([endpoint], timeout=1.0):
            # Something already answers /models there. Never adopt a
            # foreign server as ours (its health/models would be
            # attributed to the pid we are about to record).
            raise LocalServerError(
                f"a server already answers at {endpoint}; refusing to "
                "start over it")
        _statefile, _pidfile, logfile, _lock = _state_paths(engine, state_dir)
        logfile.parent.mkdir(parents=True, exist_ok=True)
        try:
            log_fd = os.open(
                logfile,
                os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
                0o600)
        except OSError as e:
            raise LocalServerError(
                f"cannot open local server log {logfile}: {e}") from e
        os.fchmod(log_fd, 0o600)
        try:
            proc = subprocess.Popen(
                [exe_path, *argv], stdin=subprocess.DEVNULL,
                stdout=log_fd, stderr=subprocess.STDOUT,
                start_new_session=True, env=env, close_fds=True)
        except OSError as e:
            raise LocalServerError(f"could not start {exe_path}: {e}") from e
        finally:
            os.close(log_fd)

        state = {"engine": engine, "pid": proc.pid,
                 "proc_starttime": _proc_starttime(proc.pid),
                 "endpoint": endpoint, "host": host, "port": port,
                 "binary": exe_path, "model": model,
                 "model_path": str(Path(model_path).expanduser().resolve())
                 if model_path else None,
                 "log": str(logfile), "started_at": time.time()}
        try:
            _write_state(engine, state_dir, state)
            deadline = time.monotonic() + float(health_timeout)
            while True:
                if proc.poll() is not None:
                    raise LocalServerError(
                        f"{engine} server exited with code {proc.returncode} "
                        f"before becoming healthy; see {logfile}")
                found = discover([endpoint], timeout=1.0)
                if found and proc.poll() is not None:
                    raise LocalServerError(
                        f"{engine} server exited with code {proc.returncode} "
                        f"before becoming healthy; see {logfile}")
                if found:
                    if model and engine == "ollama" \
                            and model not in found[0]["models"]:
                        raise LocalServerError(
                            f"ollama model {model!r} is not present locally "
                            f"({found[0]['models'] or 'no models'}); megacook "
                            "never downloads models")
                    break
                if time.monotonic() >= deadline:
                    raise LocalServerError(
                        f"{engine} server did not become healthy at {endpoint} "
                        f"within {health_timeout}s; see {logfile}")
                time.sleep(0.1)
        except BaseException:
            _terminate(proc.pid, 5.0, state.get("proc_starttime"))
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
            _remove_state(engine, state_dir)
            raise
    return server_status(engine, state_dir=state_dir)

