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
import subprocess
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


def validate_workdir(workdir, home=None) -> Path:
    """Resolve ``workdir`` and refuse paths that would expose the host home.

    The workdir is bound read-write *over* the tmpfs that hides ``$HOME``.  A
    workdir of ``/``, the home directory itself, or any ancestor of home would
    re-expose the real home directory (or the whole filesystem), so those are
    rejected after resolving symlinks.
    """
    home_path = resolve_home(home)
    work = Path(workdir).expanduser().resolve()
    if work == Path("/") or work == home_path or work in home_path.parents:
        raise SandboxError(
            f"refusing workdir {str(work)!r}: /, home, or an ancestor of home "
            "would re-expose the host home directory")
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
    argv = [
        bwrap,
        "--ro-bind", "/", "/",
        "--tmpfs", str(home_path),
        # The run's own home is not the only home on the host: mask sibling
        # users' home directories and root's too, so a credential file in a
        # different home is not readable merely because it is not $HOME.
        # Mask children individually: a tmpfs over /home would hide the real
        # path of the run's own (already masked) home on CI.
        "--tmpfs", "/run",
    ]
    home_root = Path("/home")
    if home_root.is_dir():
        try:
            for sibling in sorted(home_root.iterdir()):
                if sibling.is_dir() and sibling != home_path:
                    argv += ["--tmpfs", str(sibling)]
        except OSError:
            pass
    if Path("/root").exists() and Path("/root") != home_path:
        argv += ["--tmpfs", "/root"]
    # systemd-resolved puts resolv.conf under /run; keep only its directory
    # visible so the worker can still resolve the model API host.
    try:
        resolv = Path("/etc/resolv.conf").resolve()
        if resolv.is_relative_to("/run") and resolv.exists():
            resolver_dir = resolv.parent
            argv += ["--ro-bind", str(resolver_dir), str(resolver_dir)]
    except OSError:
        pass
    argv += [
        # The private /tmp comes *before* the worktree bind: if the worktree
        # lives under /tmp (pytest's tmp_path, a dev run), the explicit bind
        # must win over the blanket tmpfs.
        "--tmpfs", "/tmp",
        # Other system locations that hold machine or application credentials.
        # Explicit worktree and ro_files binds below still win over these.
        "--tmpfs", "/var/tmp",
    ]
    # Mask megacook/system credential locations when present; bwrap cannot
    # mount a tmpfs over a path that does not exist on the host.
    for mask in ("/etc/megacook", "/var/lib/megacook", "/var/cache/megacook",
                 "/var/lib/systemd"):
        if Path(mask).exists():
            argv += ["--tmpfs", mask]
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


def run_sandboxed(command, *, workdir, home=None, ro_files=(), bwrap: str = "bwrap",
                  timeout: float = 60.0) -> subprocess.CompletedProcess:
    """Run one command inside the sandbox (used for control checks, not workers)."""
    argv = bwrap_argv(command, workdir=workdir, home=home, ro_files=ro_files, bwrap=bwrap)
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL)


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
