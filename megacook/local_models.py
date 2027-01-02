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
- The opt-in lifecycle below (``start_server``/``stop_server``/
  ``server_status``) can start an already-installed llama.cpp/Ollama binary
  itself, pinned to a literal loopback address, with pidfile/state under a
  caller-chosen state directory. It never downloads a model (Ollama is only
  ever ``serve``; llama.cpp needs an existing local model file), never
  spends, and fails closed: an unhealthy or exiting server is killed and
  its state removed, and ``stop_server`` never signals a pid whose
  recorded /proc start-time does not match (pid reuse).
"""
from __future__ import annotations

import fcntl
import ipaddress
import math
import json
import os
import re
import shutil
import signal
import subprocess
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
