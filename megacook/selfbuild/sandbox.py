"""bubblewrap sandbox for build workers.

A build worker is an LLM agent that edits files and runs commands inside a git
worktree.  It must not be able to read the rig's secrets, so it runs under
``bwrap`` with:

* the whole filesystem mounted **read-only**,
* a **tmpfs over $HOME** — so ``~/.ssh``, ``~/.config/gh``, the Gmail token,
  ``~/.config/megacook/env``, browser profiles and the ``zc`` keys simply do
  not exist inside the sandbox,
* a **tmpfs over /run** — so the user D-Bus socket (``/run/user/<uid>/bus``),
  the system bus (``/run/dbus``) and systemd's control paths do not exist: a
  read-only mount alone does not stop ``connect()`` to a unix socket, and a
  worker on the user bus could ask ``systemd-run --user`` to start a transient
  unit *outside* bwrap with the real ``$HOME``.  Only the systemd-resolved
  directory is re-bound read-only when ``/etc/resolv.conf`` points into /run,
  so the model API host still resolves,
* only the job worktree bound **read-write** (plus a private ``/tmp``),
* the worker binary and its own credential file re-bound read-only after the
  tmpfs, because the model call needs them,
* a clean environment (PATH, HOME, LANG, TMPDIR only — no inherited tokens),
* user/IPC/UTS namespaces unshared and ``--die-with-parent`` so a killed
  service takes its worker down with it.

Network stays on: the model API is remote.  Nothing here grants the worker
GitHub, Gmail, SSH or zc access — the GitHub push/PR step runs *outside* the
sandbox, after the worker has finished.

``bwrap_argv`` is a pure function (tested without running bwrap); ``probe``
runs a real sandbox control check.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

# Environment a sandboxed worker is allowed to see.  Everything else
# (OPENCODE_GO_API_KEY, HERMES_*, BIGZ_*, GH_*, AWS_*, ...) is dropped.
SANDBOX_PATH = "/usr/local/bin:/usr/bin:/bin"


class SandboxError(RuntimeError):
    """The sandbox could not be built or the worker binary is missing."""


def opencode_realpath(binary: str = "opencode") -> Path:
    """Resolve the opencode executable to the real file a bind mount needs."""
    found = shutil.which(binary) or binary
    path = Path(found).expanduser()
    if not path.exists():
        raise SandboxError(f"worker binary not found: {binary!r}")
    return path.resolve()


def resolve_home(home=None) -> Path:
    """Expand and resolve the sandbox home so ``~`` never reaches the argv."""
    return Path(home if home is not None else Path.home()).expanduser().resolve()


# System locations that hold machine or application credentials.  Masked when
# they exist; bwrap cannot mount a tmpfs over a path that does not exist.
CREDENTIAL_MASKS = ("/etc/megacook", "/var/lib/megacook", "/var/cache/megacook",
                    "/var/lib/systemd")
# World-writable scratch directories.  They are masked too, but a worktree is
# allowed to live under them: the explicit worktree bind wins over the tmpfs.
SCRATCH_MASKS = ("/tmp", "/var/tmp")


def _under(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def masked_paths(home=None, *, scratch: bool = True) -> list[Path]:
    """Every host path the sandbox replaces with an empty tmpfs, in argv order.

    One list for ``bwrap_argv``, ``validate_workdir`` and the runner's
    rebind logic, so a path masked in one place is known to the others.
    ``scratch=False`` drops /tmp and /var/tmp, which a worktree may live in.
    """
    home_path = resolve_home(home)
    masks = [home_path, Path("/run")]
    home_root = Path("/home")
    if home_root.is_dir():
        try:
            siblings = sorted(home_root.iterdir())
        except OSError as exc:
            # Fail closed: skipping the sibling homes would leave their
            # credentials readable inside the sandbox.
            raise SandboxError(
                f"cannot list {home_root} to mask sibling homes: {exc}") from exc
        for sibling in siblings:
            if sibling.is_dir() and sibling.resolve() != home_path:
                masks.append(sibling)
    if Path("/root").exists() and Path("/root").resolve() != home_path:
        masks.append(Path("/root"))
    if scratch:
        masks += [Path(m) for m in SCRATCH_MASKS]
    masks += [Path(m) for m in CREDENTIAL_MASKS if Path(m).exists()]
    return masks


def validate_workdir(workdir, home=None) -> Path:
    """Resolve ``workdir`` and refuse paths that would undo the sandbox masks.

    The workdir is bound read-write *over* the tmpfs masks.  A workdir of
    ``/``, the home directory, a sibling home, /root, /run or a credential
    directory — or any path that contains one of them or sits inside one —
    would re-expose what the tmpfs hides, so those are rejected after
    resolving symlinks.  The shared scratch roots (/tmp, /var/tmp) themselves
    are refused too; only a dedicated subdirectory strictly beneath one of
    them may be a worktree, so the worktree bind wins over the tmpfs without
    re-exposing host scratch.
    """
    home_path = resolve_home(home)
    work = Path(workdir).expanduser().resolve()
    if work == Path("/"):
        raise SandboxError(
            f"refusing workdir {str(work)!r}: / would re-expose the whole filesystem")
    if work.is_file():
        raise SandboxError(
            f"refusing workdir {str(work)!r}: a worktree must be a directory")
    if work == home_path or work in home_path.parents:
        raise SandboxError(
            f"refusing workdir {str(work)!r}: the home directory or an ancestor "
            "of it would re-expose the host home directory")
    for scratch in SCRATCH_MASKS:
        root = Path(scratch).resolve()
        if work == root or _under(root, work):
            raise SandboxError(
                f"refusing workdir {str(work)!r}: the shared scratch directory "
                f"{str(root)!r} would re-expose host scratch; use a dedicated "
                "subdirectory beneath it")
    strict_masks = {Path("/run").resolve(), Path("/root").resolve()} | {
        Path(m).resolve() for m in CREDENTIAL_MASKS}
    for mask in masked_paths(home_path, scratch=False):
        mask = mask.resolve()
        if mask not in strict_masks and _under(work, mask) and work != mask:
            # A dedicated worktree strictly under a home / sibling-home tmpfs
            # mask (including an ancestor mask containing the run's home, e.g.
            # TMPDIR under /home/<user>) is bound back over that tmpfs by the
            # explicit worktree bind at the end of bwrap_argv; everything else
            # under the mask stays hidden.  The mask itself, ancestors of it,
            # /run, /root and credential masks are still refused.
            continue
        if _under(work, mask) or _under(mask, work):
            raise SandboxError(
                f"refusing workdir {str(work)!r}: it is, contains, or sits inside "
                f"the masked path {str(mask)!r}")
    return work


def default_auth_file(home=None) -> Path:
    return resolve_home(home) / ".local" / "share" / "opencode" / "auth.json"


def bwrap_argv(command, *, workdir, home=None, ro_files=(), bwrap: str = "bwrap",
               path: str = SANDBOX_PATH, env=None) -> list[str]:
    """Build the ``bwrap`` argv that runs ``command`` inside the sandbox.

    ``ro_files`` are ``(source, dest)`` pairs (or bare paths) re-bound
    read-only *after* $HOME is masked — used for the worker binary and its own
    credential file.  ``home`` defaults to the real home directory so the
    default is the restrictive one.
    """
    if not command:
        raise SandboxError("empty sandbox command")
    home_path = resolve_home(home)
    work = validate_workdir(workdir, home=home_path)
    # One mask list for the whole sandbox: the run's own home, /run (the user
    # and system D-Bus sockets), sibling users' homes and /root (masked
    # individually — a tmpfs over /home would hide the real path of the run's
    # own home on CI), the scratch dirs, and the credential locations.
    masks = masked_paths(home_path)
    argv = [bwrap, "--ro-bind", "/", "/"]
    for mask in masks:
        argv += ["--tmpfs", str(mask)]
        if mask == Path("/run"):
            # systemd-resolved puts resolv.conf under /run; keep only its
            # directory visible so the worker can still resolve the API host.
            try:
                resolv = Path("/etc/resolv.conf").resolve()
                if resolv.is_relative_to("/run") and resolv.exists():
                    resolver_dir = resolv.parent
                    argv += ["--ro-bind", str(resolver_dir), str(resolver_dir)]
            except OSError:
                pass
    # The worktree bind comes *after* the masks, so a worktree under /tmp (a
    # dev run, pytest's tmp_path) wins over the blanket tmpfs there.
    argv += ["--bind", str(work), str(work)]
    # .git must stay read-only inside the sandbox: the host runner runs git
    # and gh against this worktree afterwards, and a writable .git lets
    # sandboxed code plant core.fsmonitor / hooks / clean filters that the
    # host-side git then executes with the real HOME and provider keys.
    # (A linked worktree has .git as a file pointing outside the worktree;
    # binding the file read-only stops it being replaced either way.)
    git_path = work / ".git"
    if git_path.exists() or git_path.is_symlink():
        argv += ["--ro-bind", str(git_path), str(git_path)]
    for item in ro_files:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            src, dest = Path(item[0]), item[1]
        else:
            src, dest = Path(item), str(item)
        argv += ["--ro-bind", str(src), str(dest)]
    argv += [
        "--dev", "/dev",
        "--proc", "/proc",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--die-with-parent",
        "--new-session",
        "--chdir", str(work),
        "--clearenv",
        "--setenv", "PATH", path,
        "--setenv", "HOME", str(home_path),
        "--setenv", "TMPDIR", "/tmp",
        "--setenv", "LANG", os.environ.get("LANG", "C.UTF-8"),
    ]
    for key, value in (env or {}).items():
        if key in ("PATH", "HOME", "TMPDIR", "LANG"):
            continue
        argv += ["--setenv", str(key), str(value)]
    argv += ["--", *[str(part) for part in command]]
    return argv


def sandbox_available(bwrap: str = "bwrap") -> bool:
    return shutil.which(bwrap) is not None


# Per-stream cap on captured output from untrusted code (answers, workers,
# worker-written tests and gates).  Matches megacook.evalset's
# MAX_COMMAND_OUTPUT_BYTES precedent: output is only ever tail-sliced or
# TAP/JSON-parsed by callers, so buffering more than this in host memory is
# pure flood surface.
MAX_CAPTURE_BYTES = 1024 * 1024


def _kill_capped_group(proc: subprocess.Popen) -> None:
    """SIGKILL proc's process group (only if it leads one), else proc itself.

    The group check matters: a proc that was not started in its own session
    shares our group, and killpg on it would kill the host.
    """
    try:
        if os.getpgid(proc.pid) == proc.pid:
            os.killpg(proc.pid, signal.SIGKILL)
            return
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.kill()
    except OSError:
        pass


def communicate_capped(proc: subprocess.Popen, timeout: float,
                       cap: int = MAX_CAPTURE_BYTES):
    """``proc.communicate(timeout)`` with a per-stream capture cap.

    Returns ``(returncode, stdout, stderr, exceeded)`` with stdout/stderr as
    text (utf-8, errors replaced) of at most ``cap`` bytes each.  The moment
    either stream passes the cap the process group is SIGKILLed and
    ``exceeded`` is True with returncode -9: a flooding child is stopped at
    the cap instead of buffered unbounded in host memory for the whole
    timeout.  Output of exactly ``cap`` bytes is not excess.  On timeout the
    group is killed, the proc reaped, and ``subprocess.TimeoutExpired`` is
    raised carrying the capped output, like ``communicate``.

    ``proc`` must have stdout/stderr pipes; it should be a session leader
    (``start_new_session=True``) so the kill reaches grandchildren.
    """
    if cap <= 0:
        raise ValueError("cap must be positive")
    deadline = time.monotonic() + timeout
    bufs: dict[str, bytearray] = {"stdout": bytearray(), "stderr": bytearray()}
    exceeded = threading.Event()

    def drain(name: str, stream) -> None:
        fd = stream.fileno()
        total = 0
        try:
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    return
                total += len(chunk)
                room = cap - len(bufs[name])
                if room > 0:
                    bufs[name] += chunk[:room]
                if total > cap and not exceeded.is_set():
                    exceeded.set()
                    _kill_capped_group(proc)
                    # Keep draining (discarding) until EOF so a child that
                    # somehow survives the kill cannot block on a full pipe.
        except OSError:
            return

    threads = [threading.Thread(target=drain, args=(name, stream), daemon=True)
               for name, stream in (("stdout", proc.stdout), ("stderr", proc.stderr))
               if stream is not None]
    for t in threads:
        t.start()
    timed_out = False
    try:
        proc.wait(timeout=max(0.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_capped_group(proc)
        proc.wait()
    # Pipes reach EOF when the group dies; a setsid-escaped grandchild can
    # hold one open past the deadline, which is a timeout, not a hang.
    for t in threads:
        t.join(timeout=max(0.0, deadline - time.monotonic()))
    if any(t.is_alive() for t in threads):
        if not timed_out:
            timed_out = True
            _kill_capped_group(proc)
            proc.wait()
        for t in threads:
            t.join(timeout=5)
    stdout = bytes(bufs["stdout"]).decode("utf-8", errors="replace")
    stderr = bytes(bufs["stderr"]).decode("utf-8", errors="replace")
    if timed_out:
        raise subprocess.TimeoutExpired(proc.args, timeout,
                                        output=stdout, stderr=stderr)
    if exceeded.is_set():
        marker = f"\n[output exceeded {cap} bytes per stream; process killed]"
        stderr = stderr[:max(0, cap - len(marker))] + marker
        return -9, stdout, stderr, True
    return proc.returncode, stdout, stderr, False


def run_capped(argv, *, cwd=None, env=None, timeout: float,
               cap: int = MAX_CAPTURE_BYTES) -> subprocess.CompletedProcess:
    """Run argv with stdin closed and per-stream captured output capped.

    Drop-in for ``subprocess.run(argv, capture_output=True, text=True,
    timeout=timeout)`` on untrusted code; see ``communicate_capped`` for the
    cap/timeout semantics.  Raises ``FileNotFoundError``/``TimeoutExpired``
    exactly like ``subprocess.run``.
    """
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            start_new_session=True)
    rc, stdout, stderr, _exceeded = communicate_capped(proc, timeout, cap=cap)
    return subprocess.CompletedProcess(argv, rc, stdout, stderr)


def run_sandboxed(command, *, workdir, home=None, ro_files=(), bwrap: str = "bwrap",
                  timeout: float = 60.0) -> subprocess.CompletedProcess:
    """Run one command inside the sandbox (used for control checks, not workers)."""
    argv = bwrap_argv(command, workdir=workdir, home=home, ro_files=ro_files, bwrap=bwrap)
    # Minimal env for the bwrap process itself; --clearenv inside already
    # keeps the parent environment out of the sandboxed command.
    env = {"PATH": SANDBOX_PATH, "LANG": os.environ.get("LANG", "C.UTF-8")}
    return run_capped(argv, env=env, timeout=timeout)


def probe(*, workdir, home=None, bwrap: str = "bwrap") -> dict:
    """Real control check: inside the sandbox $HOME is empty and the worktree is writable.

    Returns ``{"ok": bool, "home_hidden": bool, "worktree_writable": bool, ...}``.
    """
    home_path = Path(home or Path.home())
    secret = home_path / ".ssh" / "id_ed25519"
    script = (
        "set -u; "
        f"if [ -e {str(secret)!r} ]; then echo HOME_VISIBLE; else echo HOME_HIDDEN; fi; "
        f"touch {str(Path(workdir) / '.sb-write-probe')!r} && echo WT_WRITABLE"
    )
    if not sandbox_available(bwrap):
        return {"ok": False, "error": "bwrap not installed"}
    proc = run_sandboxed(["/bin/sh", "-c", script], workdir=workdir, home=home_path, bwrap=bwrap)
    out = (proc.stdout or "").strip()
    home_hidden = "HOME_HIDDEN" in out
    writable = "WT_WRITABLE" in out
    return {
        "ok": bool(proc.returncode == 0 and home_hidden and writable),
        "home_hidden": home_hidden,
        "worktree_writable": writable,
        "rc": proc.returncode,
        "output": out[:400],
        "stderr": (proc.stderr or "")[:400],
    }
