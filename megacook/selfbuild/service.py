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
import stat
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from ..private_fs import atomic_write_text, open_private_lock
from .checkpoint import STAGES, STATUSES, CheckpointError, JobStore, job_id_for, utc_now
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


# -- offline status / plan report ---------------------------------------
# Bounds for the read-only report below: a planted state tree must not make
# a status check read unbounded input or scan unbounded directories.
_REPORT_MAX_DIR_ENTRIES = 1000
_REPORT_MAX_JOB_ITEMS = 200
_REPORT_MAX_ACTIONS = 20
_REPORT_MAX_REQUEST_BYTES = 256 * 1024
_REPORT_MAX_PLAN_BYTES = 4 * 1024 * 1024
_REPORT_MAX_SMALL_BYTES = 256
_REPORT_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


def _report_timestamp_epoch(value) -> float | None:
    """Epoch for a strict ``utc_now()`` timestamp, else None."""
    if not isinstance(value, str) or not _REPORT_TIMESTAMP_RE.fullmatch(value):
        return None
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc).timestamp()


def _read_small_state_file(path: Path) -> tuple[str, str | None]:
    """Bounded, no-follow read of heartbeat/lock: (missing|invalid|present, text).

    A symlink, FIFO, hardlink or oversized file is invalid and is never
    opened for content (O_NONBLOCK + fstat, so a FIFO cannot hang us).
    """
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "invalid", None
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_size > _REPORT_MAX_SMALL_BYTES):
            return "invalid", None
        raw = os.read(fd, _REPORT_MAX_SMALL_BYTES + 1)
        if len(raw) > _REPORT_MAX_SMALL_BYTES:
            return "invalid", None
    except OSError:
        return "invalid", None
    finally:
        os.close(fd)
    try:
        return "present", raw.decode("utf-8")
    except UnicodeDecodeError:
        return "invalid", None


def _open_report_dir(path: Path) -> tuple[str, int | None]:
    """Open a queue/jobs directory without following a planted symlink.

    Holding the fd (and opening entries relative to it) also closes the
    swap-the-directory race between checking and scanning.
    """
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                     | getattr(os, "O_NOFOLLOW", 0)
                     | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return "missing", None
    except OSError:
        return "invalid", None
    return "present", fd


def _scan_report_dir(fd: int, suffix: str):
    """Count ``*suffix`` entries in an open directory, bounded.

    Returns (matching entries [(mtime, name, stat)], matching, ignored,
    truncated).  Counts are exact only when ``truncated`` is False.
    """
    entries = []
    matching = ignored = seen = 0
    truncated = False
    try:
        with os.scandir(fd) as scan:
            for entry in scan:
                seen += 1
                if seen > _REPORT_MAX_DIR_ENTRIES:
                    truncated = True
                    break
                if not entry.name.endswith(suffix):
                    ignored += 1
                    continue
                matching += 1
                try:
                    info = entry.stat(follow_symlinks=False)
                except OSError:
                    continue  # vanished mid-scan; the count still stands
                entries.append((info.st_mtime, entry.name, info))
    except OSError:
        truncated = True
    return entries, matching, ignored, truncated


def _queue_summary(path: Path):
    """(summary, inbox entries or None, open fd or None) for one queue dir."""
    state, fd = _open_report_dir(path)
    if fd is None:
        summary = {"state": state,
                   "requests": 0 if state == "missing" else None,
                   "ignored": 0 if state == "missing" else None,
                   "truncated": False}
        return summary, [], None
    entries, matching, ignored, truncated = _scan_report_dir(fd, ".request")
    summary = {"state": "present",
               "requests": None if truncated else matching,
               "ignored": None if truncated else ignored,
               "truncated": truncated}
    return summary, entries, fd


def _plan_action_for_request(fd: int, name: str, info, jobs_by_id: dict,
                             budget: list) -> dict:
    """Classify one inbox request the way ``next_job`` would treat it.

    Only the derived job id ever leaves this function: request text (the
    prompt) is read solely to hash it, never reported.  Anything the live
    service would unsafely follow or block on (symlink, FIFO, hardlink,
    oversized) blocks the plan instead of being predicted.
    """
    if stat.S_ISLNK(info.st_mode):
        return {"kind": "blocked", "reason": "symlink_request"}
    if not stat.S_ISREG(info.st_mode):
        return {"kind": "blocked", "reason": "non_regular_request"}
    if info.st_nlink != 1:
        return {"kind": "blocked", "reason": "hardlinked_request"}
    if info.st_size > _REPORT_MAX_REQUEST_BYTES:
        return {"kind": "blocked", "reason": "oversized_request"}
    if budget[0] < info.st_size:
        return {"kind": "blocked", "reason": "plan_budget_exceeded"}
    budget[0] -= info.st_size
    try:
        req_fd = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                         | getattr(os, "O_NONBLOCK", 0), dir_fd=fd)
    except FileNotFoundError:
        return {"kind": "skip_request", "reason": "vanished"}
    except OSError:
        return {"kind": "skip_request", "reason": "unreadable"}
    try:
        opened = os.fstat(req_fd)
        if (not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1
                or (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino)):
            return {"kind": "blocked", "reason": "request_changed"}
        if opened.st_size > _REPORT_MAX_REQUEST_BYTES:
            return {"kind": "blocked", "reason": "oversized_request"}
        chunks, total = [], 0
        while total <= _REPORT_MAX_REQUEST_BYTES:
            chunk = os.read(req_fd, min(65536, _REPORT_MAX_REQUEST_BYTES + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > _REPORT_MAX_REQUEST_BYTES:
            return {"kind": "blocked", "reason": "oversized_request"}
        raw = b"".join(chunks)
    except OSError:
        return {"kind": "skip_request", "reason": "unreadable"}
    finally:
        os.close(req_fd)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {"kind": "park_request", "reason": "invalid_utf8"}
    try:
        job_id = job_id_for(text)
    except CheckpointError:
        return {"kind": "park_request", "reason": "empty_request"}
    existing = jobs_by_id.get(job_id)
    if existing is not None and existing.get("status") != "active":
        return {"kind": "move_duplicate_to_done", "job_id": job_id,
                "status": existing.get("status")}
    if existing is not None:  # defensive: resume normally wins earlier
        return {"kind": "resume", "job_id": job_id,
                "stage": existing.get("stage")}
    # The optional external claim is never run by a status report.
    return {"kind": "pickup", "job_id": job_id, "claim_check": "not_run"}


def service_status_report(store: JobStore, *, inbox=None, now_epoch=None,
                          stale_after_seconds: float = 60.0) -> dict:
    """Offline service status and next-action plan; starts/stops nothing.

    Unlike :func:`read_status` (job checkpoints only, titles included),
    this answers the operator questions ``read_status`` cannot: is there
    a recent heartbeat, what is queued in inbox/active/done/parked, how
    many checkpoints are unreadable, and what would the service do on its
    next poll (resume, park poison, move a duplicate, pick up, idle)?

    Strictly read-only: it creates no directories, moves no requests,
    runs no claim command, takes no lock (probing ``service.lock`` with
    flock could make a starting service see the lock held and exit, so
    ``running`` is honestly ``"unknown"`` and liveness is heartbeat
    evidence only), and sends no signal.  Request text, titles, parked
    reasons, branches, PR URLs and filenames are never echoed -- jobs
    and pickups are identified by id alone.  Symlinked/non-directory
    queues, symlink/FIFO/hardlinked/oversized requests and corrupt
    checkpoints fail closed as ``blocked``/counted, never followed.
    """
    if (isinstance(stale_after_seconds, bool)
            or not isinstance(stale_after_seconds, (int, float))
            or not math.isfinite(stale_after_seconds)
            or not 0 < stale_after_seconds <= 86400):
        raise ValueError("stale_after_seconds must be a finite number in (0, 86400]")
    if now_epoch is None:
        now = time.time()
    elif (isinstance(now_epoch, bool)
            or not isinstance(now_epoch, (int, float))
            or not math.isfinite(now_epoch)
            or not 0 <= now_epoch <= 4102444800):  # 1970..2100
        raise ValueError("now_epoch must be a finite epoch in [0, 4102444800]")
    else:
        now = float(now_epoch)
    try:
        inbox_path = Path(inbox).expanduser() if inbox else store.root / "inbox"
    except TypeError as e:
        raise ValueError("inbox must be a path") from e

    # Heartbeat / lock evidence (bounded, no-follow; never probed further).
    beat_state, beat_text = _read_small_state_file(store.root / "service.heartbeat")
    beat_at = beat_text.strip() if beat_text is not None else None
    beat_epoch = _report_timestamp_epoch(beat_at)
    if beat_state == "present" and beat_epoch is None:
        beat_state = "invalid"
    if beat_state != "present":
        heartbeat = {"state": beat_state, "last_beat_at": None,
                     "age_seconds": None, "stale": None}
        liveness = "no_heartbeat" if beat_state == "missing" else "invalid_heartbeat"
    else:
        age = now - beat_epoch
        if age < -60:  # heartbeat from the future: clock or file is wrong
            heartbeat = {"state": "present", "last_beat_at": beat_at,
                         "age_seconds": round(age, 3), "stale": None}
            liveness = "invalid_heartbeat"
        else:
            age = max(0.0, age)
            stale = age > stale_after_seconds
            heartbeat = {"state": "present", "last_beat_at": beat_at,
                         "age_seconds": round(age, 3), "stale": stale}
            liveness = "stale_heartbeat" if stale else "recent_heartbeat"
    lock_state, lock_text = _read_small_state_file(store.root / "service.lock")
    lock_pid, lock_at = None, None
    if lock_state == "present" and lock_text:
        parts = lock_text.split()
        if parts and parts[0].isascii() and parts[0].isdigit() \
                and 1 <= int(parts[0]) <= 4194304:
            lock_pid = int(parts[0])
        if len(parts) > 1 and _report_timestamp_epoch(parts[1]) is not None:
            lock_at = parts[1]

    # Jobs: readable checkpoints plus an honest unreadable count.
    jobs_state, jobs_fd = _open_report_dir(store.jobs_dir)
    checkpoint_stems: set = set()
    checkpoints_truncated = False
    if jobs_fd is not None:
        try:
            entries, _m, _i, checkpoints_truncated = _scan_report_dir(jobs_fd, ".json")
            checkpoint_stems = {name[:-len(".json")] for _t, name, _s in entries}
        finally:
            os.close(jobs_fd)
    jobs: list = []
    if jobs_state == "present":
        try:
            jobs = store.all()
        except CheckpointError:
            jobs_state, jobs = "invalid", []
    jobs_by_id = {j.get("id"): j for j in jobs}
    if jobs_state == "invalid" or checkpoints_truncated:
        unreadable = None
    else:
        unreadable = len(checkpoint_stems - set(jobs_by_id))
    by_status = {status: 0 for status in STATUSES}
    by_stage = {stage: 0 for stage in STAGES}
    for job in jobs:
        if job.get("status") in by_status:
            by_status[job["status"]] += 1
        if job.get("stage") in by_stage:
            by_stage[job["stage"]] += 1
    items = []
    for job in jobs[:_REPORT_MAX_JOB_ITEMS]:
        rounds = job.get("rounds")
        updated = job.get("updated_at")
        items.append({
            "id": job.get("id"), "status": job.get("status"),
            "stage": job.get("stage"),
            "rounds": rounds if type(rounds) is int and 0 <= rounds <= 100000 else None,
            "updated_at": updated if _report_timestamp_epoch(updated) is not None else None,
        })

    # Queues and the plan.  The inbox fd stays open while planning so
    # requests are opened relative to the checked directory.
    queues = {}
    inbox_summary, inbox_entries, inbox_fd = _queue_summary(inbox_path)
    queues["inbox"] = inbox_summary
    try:
        for name in ("active", "done", "parked"):
            summary, _entries, fd = _queue_summary(store.root / name)
            queues[name] = summary
            if fd is not None:
                os.close(fd)

        actions: list = []
        active = [j for j in jobs if j.get("status") == "active"]
        if jobs_state == "invalid":
            actions = [{"kind": "blocked", "reason": "jobs_not_directory"}]
        elif active:
            actions = [{"kind": "resume", "job_id": active[0].get("id"),
                        "stage": active[0].get("stage")}]
        elif inbox_summary["state"] == "invalid":
            actions = [{"kind": "blocked", "reason": "inbox_not_directory"}]
        elif inbox_summary["truncated"]:
            actions = [{"kind": "blocked", "reason": "queue_too_large"}]
        elif inbox_fd is not None:
            budget = [_REPORT_MAX_PLAN_BYTES]
            for _mtime, name, info in sorted(inbox_entries,
                                             key=lambda row: (row[0], row[1])):
                action = _plan_action_for_request(
                    inbox_fd, name, info, jobs_by_id, budget)
                actions.append(action)
                if action["kind"] in ("pickup", "resume", "blocked"):
                    break
            else:
                actions.append({"kind": "idle",
                                "reason": "no_active_job_or_inbox_request"})
        else:  # inbox missing: the service would create it, then idle
            actions = [{"kind": "idle",
                        "reason": "no_active_job_or_inbox_request"}]
    finally:
        if inbox_fd is not None:
            os.close(inbox_fd)

    return {
        "schema": 1,
        "state": str(store.root),
        "generated_at": datetime.fromtimestamp(
            now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "read_only": True,
        "service": {
            "running": "unknown",
            "liveness": liveness,
            "heartbeat": heartbeat,
            "lock": {"state": lock_state, "pid": lock_pid,
                     "recorded_at": lock_at},
        },
        "jobs": {
            "state": jobs_state,
            "total": None if jobs_state == "invalid" else len(jobs),
            "by_status": by_status,
            "by_stage": by_stage,
            "unreadable_checkpoints": unreadable,
            "items": items,
            "items_truncated": len(jobs) > _REPORT_MAX_JOB_ITEMS,
        },
        "queues": queues,
        "plan": {
            "next_action": actions[0],
            "actions": actions[:_REPORT_MAX_ACTIONS],
            "actions_truncated": len(actions) > _REPORT_MAX_ACTIONS,
            "claim_check": "not_run",
        },
    }
