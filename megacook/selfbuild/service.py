"""Persistent self-build service.

``megacook selfbuild serve`` is a long-running process (systemd unit
``megacook-selfbuild.service``, ``Restart=always``):

* it takes the oldest ``*.request`` file from ``<state>/inbox/``,
  moves it to ``active/`` and creates the job checkpoint,
* it resumes any ``active`` job checkpoint first (so a reboot, crash or
  ``systemctl restart`` continues exactly where the job stopped),
* it runs one job at a time through ``runner.run_job`` (worktree -> worker
  rounds -> tests -> gates -> commit -> push -> draft PR),
* on completion the request file moves to ``done/`` (job done) or ``parked/``
  (job parked with a reason a human can read),
* it sends ``READY=1`` once, ``WATCHDOG=1`` every ``watchdog_interval``
  seconds from a background thread (so a long build round never trips
  systemd's watchdog) and ``STOPPING=1`` on SIGTERM/SIGINT.

Nothing here is required to verify state: the checkpoint files are the source
of truth and ``megacook selfbuild status`` reads them directly.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path

from ..private_fs import atomic_write_text, open_private_lock
from .checkpoint import CheckpointError, JobStore, job_id_for, utc_now
from .runner import BuildConfig, run_job

# Claim-command bounds: only the tail is ever reported, so retain no more.
_CLAIM_TAIL_BYTES = 64 * 1024
_CLAIM_REAP_SECONDS = 5.0
# Grace for output pipes to reach EOF after the claim itself exits; a
# grandchild still holding them past this is killed with the group.
_CLAIM_PIPE_GRACE_SECONDS = 0.5
_CLAIM_SECRET_RE = re.compile(
    r"API_KEY|ACCESS_KEY|PRIVATE_KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL")
_CLAIM_ENV_PREFIXES = ("MEGACOOK_", "HERMES_", "BIGZ_", "GH_", "GITHUB_", "ZENITH_")
# NOTIFY_SOCKET/WATCHDOG_* would let a claim command spoof systemd
# READY/WATCHDOG datagrams; PYTHONPATH/LD_PRELOAD would hijack its imports.
_CLAIM_ENV_DROP = frozenset({
    "NOTIFY_SOCKET", "WATCHDOG_USEC", "WATCHDOG_PID",
    "PYTHONPATH", "LD_PRELOAD", "LD_LIBRARY_PATH",
})


def _claim_env() -> dict:
    """Service environment minus secrets and systemd/import hijack vars."""
    return {name: value for name, value in os.environ.items()
            if name not in _CLAIM_ENV_DROP
            and not name.startswith(_CLAIM_ENV_PREFIXES)
            and not _CLAIM_SECRET_RE.search(name.upper())}


def _kill_claim_group(proc: subprocess.Popen) -> None:
    """SIGKILL the claim's whole process group (it is a session leader)."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


def _drain_tail(stream, sink: bytearray) -> None:
    """Drain a pipe to EOF retaining only the last _CLAIM_TAIL_BYTES.

    Draining (rather than not reading) is what stops a spewing claim from
    deadlocking on a full pipe; the cap stops it OOMing the service.
    """
    try:
        while True:
            chunk = os.read(stream.fileno(), 65536)
            if not chunk:
                return
            sink += chunk
            if len(sink) > _CLAIM_TAIL_BYTES:
                del sink[:len(sink) - _CLAIM_TAIL_BYTES]
    except OSError:
        return


def sd_notify(state: str, *, sock_path: str | None = None) -> bool:
    """Send a systemd ``sd_notify`` datagram.  Returns False when not under systemd."""
    addr = sock_path if sock_path is not None else os.environ.get("NOTIFY_SOCKET", "")
    if not addr:
        return False
    if addr.startswith("@"):  # abstract namespace socket
        addr = "\x00" + addr[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.sendto(state.encode("utf-8"), addr)
        return True
    except OSError:
        return False


class Watchdog(threading.Thread):
    """Ticks ``WATCHDOG=1`` while the main thread is busy inside a build round.

    If ``heartbeat_path`` is given it is also rewritten with the UTC time on
    every tick — a cross-process liveness signal for anything that cannot see
    systemd's notify socket (an external healthcheck, a zc board reader).
    """

    def __init__(self, interval: float = 15.0, notify_fn=sd_notify, heartbeat_path=None):
        super().__init__(daemon=True, name="selfbuild-watchdog")
        self.interval = max(0.01, float(interval))
        self.notify_fn = notify_fn
        self.heartbeat_path = Path(heartbeat_path) if heartbeat_path else None
        self._stop_event = threading.Event()
        self.ticks = 0

    def beat(self) -> None:
        self.notify_fn("WATCHDOG=1")
        if self.heartbeat_path is not None:
            try:
                atomic_write_text(self.heartbeat_path, utc_now() + "\n")
            except OSError:
                pass
        self.ticks += 1

    def run(self) -> None:  # pragma: no cover - timing thread
        while not self._stop_event.wait(self.interval):
            self.beat()

    def stop(self) -> None:
        self._stop_event.set()


class ServiceStop(Exception):
    """Raised in the main loop when systemd or the operator asks us to stop."""


class SelfbuildService:
    def __init__(self, store: JobStore, cfg: BuildConfig, worker, *, inbox=None,
                 poll: float = 5.0, watchdog_interval: float = 15.0, notify_fn=sd_notify,
                 claim_cmd=None, claim_timeout: float = 60.0,
                 once: bool = False, log=None):
        if (isinstance(claim_timeout, bool)
                or not isinstance(claim_timeout, (int, float))
                or not math.isfinite(claim_timeout)
                or not 0 < claim_timeout <= 3600):
            raise ValueError("claim_timeout must be a finite number in (0, 3600]")
        self.store = store
        self.cfg = cfg
        self.worker = worker
        self.inbox = Path(inbox) if inbox else store.root / "inbox"
        self.active_dir = store.root / "active"
        self.done_dir = store.root / "done"
        self.parked_dir = store.root / "parked"
        self.poll = max(0.05, float(poll))
        self.watchdog_interval = float(watchdog_interval)
        self.notify_fn = notify_fn
        self.claim_cmd = claim_cmd
        self.claim_timeout = float(claim_timeout)
        self.once = bool(once)
        self.log = log or (lambda msg: print(f"[selfbuild] {msg}", flush=True))
        self._stopping = False

    # -- setup -----------------------------------------------------------
    def ensure_dirs(self) -> None:
        for path in (self.inbox, self.active_dir, self.done_dir, self.parked_dir):
            path.mkdir(parents=True, exist_ok=True)

    def _handle_signal(self, signum, frame):  # pragma: no cover - signal path
        self._stopping = True
        raise ServiceStop(f"signal {signum}")

    # -- work source -----------------------------------------------------
    def _move_request(self, src: Path, dest_dir: Path, name: str | None = None) -> Path:
        """Move a request file into ``dest_dir`` without ever overwriting one.

        A bare rename silently replaces an earlier request of the same name
        (e.g. the parked request a human was meant to read).  Claim the
        destination with ``os.link``/``O_EXCL`` instead, suffixing
        ``-1``, ``-2`` ... until a free name is found; the copy fallback
        covers a custom inbox on another filesystem (``EXDEV``), where a
        rename would raise and crash-loop the service.
        """
        dest_dir.mkdir(parents=True, exist_ok=True)
        name = name or src.name
        stem, suffix = (name[:-len(".request")], ".request") \
            if name.endswith(".request") else (Path(name).stem, Path(name).suffix)
        for n in range(1000):
            dest = dest_dir / (name if n == 0 else f"{stem}-{n}{suffix}")
            if dest.is_dir() and not dest.is_symlink():
                raise IsADirectoryError(f"destination is a directory: {dest}")
            try:
                os.link(src, dest)
            except FileExistsError:
                continue
            except OSError:
                try:
                    fd = os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                except FileExistsError:
                    continue
                try:
                    with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
                        shutil.copyfileobj(inp, out)
                        out.flush()
                        os.fsync(out.fileno())
                except BaseException:
                    dest.unlink(missing_ok=True)
                    raise
            try:
                src.unlink()
            except OSError:
                dest.unlink(missing_ok=True)
                raise
            return dest
        raise OSError(f"no free request filename in {dest_dir} for {name}")

    def _park_request_file(self, req: Path, reason: str) -> None:
        """Move a bad request to parked/; a failed move must not brick the loop."""
        self.log(f"bad request {req.name}: {reason}")
        try:
            self._move_request(req, self.parked_dir)
        except OSError as e:
            # Leave it in the inbox for the next poll rather than crashing;
            # later requests still get processed in this pass.
            self.log(f"could not park {req.name}: {e}")

    def _claim(self, job: dict) -> bool:
        """Optional external claim (e.g. zc) before work starts.

        The claim runs in its own session with stdin from /dev/null, a
        secret-scrubbed environment and output drained into a bounded tail.
        On timeout the whole process group is killed: killing only the
        direct child would leave a grandchild holding the output pipes,
        which blocks EOF (and thus the service) past the timeout and lets
        the grandchild act unsupervised.  A grandchild still holding the
        pipes after a clean exit gets a short grace, then the same kill.
        """
        if not self.claim_cmd:
            return True
        args = [part.replace("{id}", job["id"]).replace("{branch}", job["branch"])
                for part in self.claim_cmd]
        try:
            proc = subprocess.Popen(
                args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, env=_claim_env(),
                start_new_session=True)
        except OSError as e:
            self.store.event(job, "claim_failed", error=str(e)[:200])
            return False
        tails = [bytearray(), bytearray()]
        readers = [threading.Thread(target=_drain_tail, args=(stream, sink),
                                     daemon=True)
                   for stream, sink in zip((proc.stdout, proc.stderr), tails)]
        for reader in readers:
            reader.start()

        def finish_readers(grace: float) -> None:
            deadline = time.monotonic() + grace
            for reader in readers:
                reader.join(timeout=max(0.0, deadline - time.monotonic()))
            if any(reader.is_alive() for reader in readers):
                # A grandchild inherited the pipes; kill the group so EOF
                # arrives, then close our ends if one escaped the group.
                _kill_claim_group(proc)
                deadline = time.monotonic() + _CLAIM_REAP_SECONDS
                for reader in readers:
                    reader.join(timeout=max(0.0, deadline - time.monotonic()))
            for stream in (proc.stdout, proc.stderr):
                try:
                    stream.close()
                except OSError:
                    pass

        try:
            rc = proc.wait(timeout=self.claim_timeout)
        except subprocess.TimeoutExpired:
            _kill_claim_group(proc)
            try:
                proc.wait(timeout=_CLAIM_REAP_SECONDS)
            except subprocess.TimeoutExpired:  # pragma: no cover - SIGKILL reap
                pass
            finish_readers(_CLAIM_REAP_SECONDS)
            self.store.event(
                job, "claim_failed",
                error=f"claim timed out after {self.claim_timeout:g}s")
            return False
        finish_readers(_CLAIM_PIPE_GRACE_SECONDS)
        if rc != 0:
            output = b"".join(bytes(tail) for tail in tails)
            self.store.event(job, "claim_failed", rc=rc,
                             output=output.decode("utf-8", "replace")[-200:])
            return False
        return True

    def next_job(self) -> dict | None:
        """Resume an active job first, otherwise take the oldest inbox request."""
        self.ensure_dirs()
        active = self.store.active()
        if active:
            return active[0]
        stamped: list[tuple[float, str, Path]] = []
        for p in self.inbox.glob("*.request"):
            try:
                stamped.append((p.stat().st_mtime, p.name, p))
            except OSError:
                # The request vanished between glob and stat; skip it.
                continue
        stamped.sort(key=lambda item: (item[0], item[1]))
        requests = [p for _mtime, _name, p in stamped]
        for req in requests:
            try:
                text = req.read_text(encoding="utf-8")
            except UnicodeDecodeError as e:
                # Poison file: letting this escape crash-loops the service
                # (systemd Restart=always) on the same file forever, blocking
                # every later job.  Park it like any other bad request.
                self._park_request_file(req, f"not valid UTF-8: {e}")
                continue
            except OSError:
                continue
            try:
                job = self.store.create(text, repo=self.cfg.repo, base=self.cfg.base,
                                        base_branch=self.cfg.base_branch)
            except CheckpointError as e:
                self._park_request_file(req, str(e))
                continue
            if job.get("status") != "active":
                # Same request already finished or parked: don't build it twice.
                self.log(f"duplicate request {job['id']} ({job.get('status')}); moving to done/")
                try:
                    self._move_request(req, self.done_dir)
                except OSError as e:
                    self.log(f"could not move duplicate {req.name} to done/: {e}")
                continue
            if not self._claim(job):
                job["status"] = "parked"
                job["parked_reason"] = "claim refused"
                job["result"] = {"status": "parked", "reason": "claim refused"}
                self.store.event(job, "parked", reason="claim refused")
                try:
                    self._move_request(req, self.parked_dir, f"{job['id']}.request")
                except OSError as e:
                    self.log(f"could not park {req.name}: {e}")
                self.log(f"{job['id']} parked: claim refused")
                continue
            try:
                dest = self._move_request(req, self.active_dir, f"{job['id']}.request")
            except OSError as e:
                # The checkpoint is active and the claim already ran; build
                # the job anyway rather than crashing and re-claiming on
                # restart.  The request file stays where it is.
                self.log(f"could not move {req.name} to active/: {e}")
                dest = req
            job["request_file"] = str(dest)
            self.store.event(job, "queued", request_file=str(dest))
            self.log(f"{job['id']} picked up: {job['title']}")
            return job
        return None

    def _finalise(self, job: dict) -> None:
        src = Path(job.get("request_file") or "")
        if not src or not src.exists():
            return
        dest_dir = self.done_dir if job.get("status") == "done" else self.parked_dir
        try:
            dest = self._move_request(src, dest_dir, f"{job['id']}.request")
            job["request_file"] = str(dest)
            self.store.save(job)
        except OSError:
            pass

    # -- loop ------------------------------------------------------------
    def run(self) -> int:
        self.ensure_dirs()
        lock_path = self.store.root / "service.lock"
        lock = open_private_lock(lock_path)
        lock_fd = lock.fileno()
        try:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self.log("another selfbuild service holds service.lock; exiting")
                return 0
            os.ftruncate(lock_fd, 0)
            os.write(lock_fd, f"{os.getpid()} {utc_now()}\n".encode())
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGTERM, self._handle_signal)
                signal.signal(signal.SIGINT, self._handle_signal)
            watchdog = Watchdog(self.watchdog_interval, self.notify_fn,
                                heartbeat_path=self.store.root / "service.heartbeat")
            watchdog.start()
            self.notify_fn("READY=1")
            self.notify_fn("STATUS=self-build service idle")
            self.log(f"service ready: inbox={self.inbox} state={self.store.root}")
            try:
                while not self._stopping:
                    watchdog.beat()
                    try:
                        job = self.next_job()
                    except CheckpointError as e:
                        self.log(f"checkpoint problem: {e}")
                        job = None
                    if job is None:
                        if self.once:
                            break
                        deadline = time.monotonic() + self.poll
                        while time.monotonic() < deadline and not self._stopping:
                            time.sleep(min(0.2, self.poll))
                        continue
                    self.notify_fn(f"STATUS=building {job['id']}")
                    self.log(f"{job['id']} build start ({job['title']})")
                    t0 = time.monotonic()
                    run_job(job, self.store, self.cfg, self.worker)
                    self._finalise(job)
                    self.log(f"{job['id']} {job.get('status')} in "
                             f"{time.monotonic() - t0:.1f}s"
                             + (f": {job.get('parked_reason')}" if job.get("parked_reason") else ""))
                    self.notify_fn("STATUS=self-build service idle")
                    if self.once:
                        break
            except ServiceStop as e:
                self.log(f"stopping: {e}")
            finally:
                watchdog.stop()
                self.notify_fn("STOPPING=1")
                try:
                    os.close(lock_fd)
                except OSError:
                    pass
            return 0
        except Exception:
            try:
                self.notify_fn("STOPPING=1")
            except Exception:
                pass
            raise


def read_status(store: JobStore) -> dict:
    """A JSON-friendly summary of the checkpoint store (for `selfbuild status`)."""
    jobs = store.all()
    return {
        "state": str(store.root),
        "generated_at": utc_now(),
        "jobs": [
            {
                "id": j.get("id"), "title": j.get("title"), "status": j.get("status"),
                "stage": j.get("stage"), "rounds": j.get("rounds"),
                "branch": j.get("branch"), "commit": j.get("commit"),
                "pr_url": j.get("pr_url"), "parked_reason": j.get("parked_reason"),
                "updated_at": j.get("updated_at"),
            }
            for j in jobs
        ],
    }
