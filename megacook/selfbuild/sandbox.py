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
runs a real sandbox control check.  ``sandbox_plan`` is the offline
explain/preview: it derives mounts, env *names* and limits from the real
argv, runs nothing, and never carries env values or command arguments
(a worker command line routinely contains the prompt).
"""
from __future__ import annotations

import math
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


# ---------------------------------------------------------------------------
# Offline sandbox plan / explain
# ---------------------------------------------------------------------------
# Bounds for the preview path: a plan is for a human/CLI to read, so inputs
# far beyond any real worker launch fail closed instead of producing an
# unbounded (or misleading) document.  These caps only restrict the plan;
# they never change what bwrap_argv builds.
_PLAN_MAX_COMMAND = 1024
_PLAN_MAX_PART = 1_048_576
_PLAN_MAX_ENV = 256
_PLAN_MAX_ENV_VALUE = 65_536
_PLAN_MAX_RO_FILES = 256
_PLAN_MAX_PATH = 4096
_PLAN_MAX_MOUNTS = 512
_SECRET_ENV_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD",
                       "CREDENTIAL", "AUTH")
_CREDENTIAL_BASENAMES = ("auth.json", "credentials", "credentials.json")


def _plan_program_name(value) -> str:
    """Basename of a program, or ``<redacted>`` if it is not a plain name.

    The program slot is operator-visible, but a hostile/odd value (newlines,
    spaces, a pasted secret) must not reach logs or the plan verbatim.
    """
    name = str(value).replace("\\", "/").rsplit("/", 1)[-1]
    if not name or len(name) > 64:
        return "<redacted>"
    if all(ch.isalnum() or ch in "._+-" for ch in name):
        return name
    return "<redacted>"


def _plan_check_path(value, what: str) -> str:
    if not isinstance(value, (str, os.PathLike)):
        raise SandboxError(f"sandbox plan: {what} must be a path")
    text = os.fspath(value)
    if isinstance(text, bytes) or not text or "\x00" in text \
            or len(text) > _PLAN_MAX_PATH:
        raise SandboxError(f"sandbox plan: invalid {what}")
    return text


def _plan_valid_env_name(name) -> bool:
    return (isinstance(name, str) and name.isascii()
            and 0 < len(name) <= 128
            and (name[0].isalpha() or name[0] == "_")
            and all(ch.isalnum() or ch == "_" for ch in name))


def _plan_validate_inputs(command, ro_files, env, path, timeout_seconds):
    if isinstance(command, (str, bytes)) or not isinstance(command, (list, tuple)):
        raise SandboxError("sandbox plan: command must be a list of strings")
    if not command or len(command) > _PLAN_MAX_COMMAND:
        raise SandboxError("sandbox plan: command is empty or too long")
    for part in command:
        if not isinstance(part, str) or "\x00" in part \
                or len(part) > _PLAN_MAX_PART:
            raise SandboxError("sandbox plan: command parts must be bounded strings")
    if isinstance(ro_files, (str, bytes)) \
            or not isinstance(ro_files, (list, tuple)):
        raise SandboxError("sandbox plan: ro_files must be a list")
    if len(ro_files) > _PLAN_MAX_RO_FILES:
        raise SandboxError("sandbox plan: too many ro_files")
    ro_detail = []
    for item in ro_files:
        if isinstance(item, (list, tuple)):
            if len(item) != 2:
                raise SandboxError("sandbox plan: ro_files pairs must be (source, dest)")
            src = _plan_check_path(item[0], "ro_file source")
            dest = _plan_check_path(item[1], "ro_file destination")
        else:
            src = dest = _plan_check_path(item, "ro_file")
        if not Path(dest).is_absolute():
            raise SandboxError("sandbox plan: ro_file destination must be absolute")
        src_path = Path(src)
        # A FIFO/device/socket re-bound into the sandbox can block or expose
        # a host channel; refuse anything that exists and is not file/dir.
        # A missing source is only a warning: planning may precede creation.
        if src_path.exists() and not (src_path.is_file() or src_path.is_dir()):
            raise SandboxError(
                f"sandbox plan: refusing ro_file {src!r}: not a regular file or directory")
        try:
            resolved = str(src_path.resolve())
        except (OSError, RuntimeError) as exc:
            raise SandboxError(
                f"sandbox plan: cannot resolve ro_file {src!r}: {exc}") from exc
        if len(resolved) > _PLAN_MAX_PATH:
            raise SandboxError("sandbox plan: ro_file resolves to an over-long path")
        ro_detail.append({"source": src, "resolved_source": resolved,
                          "destination": dest,
                          "exists": src_path.exists(),
                          "is_dir": src_path.is_dir()})
    if env is not None:
        if not isinstance(env, dict) or len(env) > _PLAN_MAX_ENV:
            raise SandboxError("sandbox plan: env must be a bounded mapping")
        for key, value in env.items():
            if not _plan_valid_env_name(key):
                raise SandboxError(f"sandbox plan: invalid env name {key!r}")
            if not isinstance(value, (str, int, float, bool)) \
                    or (isinstance(value, str)
                        and ("\x00" in value or len(value) > _PLAN_MAX_ENV_VALUE)):
                raise SandboxError(
                    f"sandbox plan: env value for {key} must be a bounded scalar")
    if not isinstance(path, str) or "\x00" in path or len(path) > _PLAN_MAX_PATH:
        raise SandboxError("sandbox plan: invalid PATH value")
    if timeout_seconds is not None:
        if isinstance(timeout_seconds, bool) \
                or not isinstance(timeout_seconds, (int, float)) \
                or not math.isfinite(timeout_seconds) \
                or not 0 < timeout_seconds <= 86_400:
            raise SandboxError(
                "sandbox plan: timeout_seconds must be a finite number in (0, 86400]")
    return ro_detail


def _plan_parse_argv(argv) -> dict:
    """Extract mounts/env-names/flags from a bwrap argv, values dropped.

    Fail closed on any flag this parser does not understand: a plan that
    silently omits a mount or a setenv would be worse than no plan.
    """
    # Walk by flag arity rather than searching for "--": an env value or a
    # mount path may legitimately be "--" before the real separator.
    sep = None
    mounts, env_names, namespaces = [], [], []
    flags = {"clearenv": False, "die_with_parent": False, "new_session": False}
    chdir = None
    i = 1
    while i < len(argv):
        flag = argv[i]
        if flag == "--":
            sep = i
            break
        if flag in ("--ro-bind", "--bind"):
            if i + 2 >= len(argv):
                raise SandboxError("sandbox plan: truncated bind in argv")
            mounts.append({
                "kind": "read_only_bind" if flag == "--ro-bind" else "read_write_bind",
                "source": argv[i + 1], "destination": argv[i + 2]})
            i += 3
        elif flag in ("--tmpfs", "--dev", "--proc"):
            if i + 1 >= len(argv):
                raise SandboxError("sandbox plan: truncated mount in argv")
            mounts.append({"kind": flag[2:], "source": None,
                           "destination": argv[i + 1]})
            i += 2
        elif flag == "--setenv":
            if i + 2 >= len(argv):
                raise SandboxError("sandbox plan: truncated setenv in argv")
            name = argv[i + 1]  # value at i+2 is deliberately never read out
            if not _plan_valid_env_name(name):
                raise SandboxError(f"sandbox plan: invalid env name {name!r}")
            env_names.append(name)
            i += 3
        elif flag == "--chdir":
            if i + 1 >= len(argv):
                raise SandboxError("sandbox plan: truncated chdir in argv")
            chdir = argv[i + 1]
            i += 2
        elif flag.startswith("--unshare-") and len(flag) > len("--unshare-"):
            namespaces.append(flag[len("--unshare-"):])
            i += 1
        elif flag in ("--clearenv", "--die-with-parent", "--new-session"):
            flags[flag[2:].replace("-", "_")] = True
            i += 1
        else:
            raise SandboxError(
                f"sandbox plan: unrecognised bwrap flag {_plan_program_name(flag)!r}")
    if sep is None:
        raise SandboxError("sandbox plan: argv has no command separator")
    if len(mounts) > _PLAN_MAX_MOUNTS or len(env_names) > _PLAN_MAX_ENV + 4:
        raise SandboxError("sandbox plan: argv is implausibly large")
    return {"mounts": mounts, "env_names": env_names,
            "namespaces": sorted(set(namespaces)), "flags": flags,
            "chdir": chdir, "command_argc": len(argv) - sep - 1}


def sandbox_plan(command, *, workdir, home=None, ro_files=(), bwrap: str = "bwrap",
                 path: str = SANDBOX_PATH, env=None, timeout_seconds=None) -> dict:
    """Explain, offline, exactly what ``bwrap_argv`` would mount and expose.

    Runs nothing and writes nothing (only the same filesystem reads
    ``bwrap_argv``/``validate_workdir`` already do).  The plan is parsed from
    the real argv, so it cannot drift from or weaken the sandbox.  Env
    *values* and command arguments beyond the program basename are never
    included.  ``timeout_seconds`` is the caller's intended bound, reported
    as such; the argv itself sets no cpu/memory limit and does not unshare
    the network namespace, and the plan says so in ``warnings``.  A plan is
    a snapshot: existence checks can race the filesystem, so launching must
    still go through ``bwrap_argv``/``validate_workdir`` as usual.
    """
    ro_detail = _plan_validate_inputs(command, ro_files, env, path, timeout_seconds)
    _plan_check_path(workdir, "workdir")
    if home is not None:
        _plan_check_path(home, "home")
    if not isinstance(bwrap, str) or "\x00" in bwrap or len(bwrap) > _PLAN_MAX_PATH:
        raise SandboxError("sandbox plan: invalid bwrap program")
    try:
        argv = bwrap_argv(command, workdir=workdir, home=home, ro_files=ro_files,
                          bwrap=bwrap, path=path, env=env)
    except SandboxError:
        raise
    except (TypeError, ValueError, OSError) as exc:
        raise SandboxError(f"sandbox plan: cannot build argv: {exc}") from exc
    parsed = _plan_parse_argv(argv)
    home_path = resolve_home(home)
    work = validate_workdir(workdir, home=home_path)
    # validate_workdir refuses files; a FIFO/socket/device workdir would be
    # bound read-write just the same, so refuse any existing non-directory.
    # A not-yet-created workdir is plannable (pre-flight) with a warning.
    work_exists = work.exists()
    if work_exists and not work.is_dir():
        raise SandboxError(
            f"sandbox plan: refusing workdir {str(work)!r}: not a directory")
    mounts = parsed["mounts"]
    masked = [m["destination"] for m in mounts if m["kind"] == "tmpfs"]
    read_write = [m["destination"] for m in mounts if m["kind"] == "read_write_bind"]
    read_only = [m["destination"] for m in mounts if m["kind"] == "read_only_bind"]
    git_path = str(work / ".git")
    git_read_only = git_path in read_only
    namespaces = parsed["namespaces"]
    network = "unshared" if "net" in namespaces else "shared"
    available = sandbox_available(bwrap)
    warnings = []
    if network == "shared":
        warnings.append("network namespace is shared: the worker can reach "
                        "the network (model API); no egress filtering here")
    warnings.append("no cpu/memory limit is set by the bwrap argv; "
                    "bound the worker with an external timeout/cgroup")
    if timeout_seconds is None:
        warnings.append("no timeout_seconds supplied: nothing in this plan "
                        "bounds how long the worker may run")
    if not available:
        warnings.append("bwrap not found on PATH: plan is a preview only, "
                        "the sandbox cannot launch")
    if not work_exists:
        warnings.append("workdir does not exist yet (see workdir field)")
    if not git_read_only:
        warnings.append("no read-only .git mount: workdir has no .git, or "
                        "git metadata is not protected in this plan")
    for name in parsed["env_names"]:
        if name not in ("PATH", "HOME", "TMPDIR", "LANG") and any(
                marker in name.upper() for marker in _SECRET_ENV_MARKERS):
            warnings.append(f"env name {name} looks secret-bearing; its value "
                            "is passed into the sandbox (not shown here)")
    for detail in ro_detail:
        # Check the resolved target too: an innocuously-named symlink to a
        # credential file is still a credential file inside the sandbox.
        base = Path(detail["resolved_source"]).name
        if base in _CREDENTIAL_BASENAMES or base.startswith("id_"):
            warnings.append(
                f"ro_file {_plan_program_name(base)!r} looks like a credential "
                "file re-bound read-only into the sandbox (contents not shown)")
        if not detail["exists"]:
            warnings.append("an ro_file source does not exist yet "
                            "(see ro_files field)")
    return {
        "ok": True,
        "dry_run": True,
        "runs_command": False,
        "bwrap": _plan_program_name(bwrap),
        "bwrap_available": available,
        "program": _plan_program_name(command[0]),
        "command_argc": parsed["command_argc"],
        "workdir": str(work),
        "workdir_exists": work_exists,
        "home": str(home_path),
        "chdir": parsed["chdir"],
        "mounts": mounts,
        "masked_paths": masked,
        "read_write_paths": read_write,
        "read_only_paths": read_only,
        "root_read_only": "/" in read_only,
        "git_read_only": git_read_only,
        "ro_files": ro_detail,
        "env_names": parsed["env_names"],
        "clearenv": parsed["flags"]["clearenv"],
        "die_with_parent": parsed["flags"]["die_with_parent"],
        "new_session": parsed["flags"]["new_session"],
        "namespaces_unshared": namespaces,
        "network": network,
        "limits": {"cpu": None, "memory_bytes": None,
                   "timeout_seconds": timeout_seconds},
        "warnings": warnings,
    }


_PLAN_MOUNT_KINDS = ("read_only_bind", "read_write_bind", "tmpfs", "dev", "proc")


def format_sandbox_plan(plan) -> str:
    """Render a ``sandbox_plan`` dict as bounded, escaped plain text.

    Only known fields are rendered (unknown keys are ignored, so a corrupt
    or poisoned plan cannot smuggle extra text out), every operator-derived
    string is ``repr``-escaped against log/terminal injection, and malformed
    plans fail closed with ``SandboxError``.
    """
    if not isinstance(plan, dict):
        raise SandboxError("sandbox plan: plan must be a dict")
    mounts = plan.get("mounts")
    env_names = plan.get("env_names")
    warnings = plan.get("warnings")
    limits = plan.get("limits")
    if not isinstance(mounts, list) or len(mounts) > _PLAN_MAX_MOUNTS \
            or not isinstance(env_names, list) \
            or len(env_names) > _PLAN_MAX_ENV + 4 \
            or not all(_plan_valid_env_name(n) for n in env_names) \
            or not isinstance(warnings, list) or len(warnings) > 64 \
            or not all(isinstance(w, str) and len(w) <= 512 for w in warnings) \
            or not isinstance(limits, dict):
        raise SandboxError("sandbox plan: malformed plan")
    for key in ("program", "workdir", "bwrap", "network"):
        if not isinstance(plan.get(key), str) or len(plan[key]) > _PLAN_MAX_PATH:
            raise SandboxError("sandbox plan: malformed plan")
    if not isinstance(plan.get("command_argc"), int) \
            or isinstance(plan.get("command_argc"), bool) \
            or not 0 <= plan["command_argc"] <= _PLAN_MAX_COMMAND:
        raise SandboxError("sandbox plan: malformed plan")
    for key in ("cpu", "memory_bytes", "timeout_seconds"):
        value = limits.get(key)
        if value is not None and (isinstance(value, bool)
                                  or not isinstance(value, (int, float))
                                  or not math.isfinite(value)):
            raise SandboxError("sandbox plan: malformed limits in plan")
    namespaces = plan.get("namespaces_unshared")
    if not isinstance(namespaces, list) or len(namespaces) > 16 \
            or not all(isinstance(n, str) and n.isalpha() and len(n) <= 16
                       for n in namespaces):
        raise SandboxError("sandbox plan: malformed plan")
    lines = [
        "sandbox plan (dry-run, runs nothing)",
        f"program: {plan['program']!r} (argc={plan['command_argc']})",
        f"bwrap: {plan['bwrap']!r} available={bool(plan.get('bwrap_available'))}",
        f"workdir: {plan['workdir']!r} exists={bool(plan.get('workdir_exists'))}",
        f"network: {plan['network']!r}; namespaces unshared: "
        f"{', '.join(namespaces) or 'none'}",
        f"limits: cpu={limits.get('cpu')!r} "
        f"memory_bytes={limits.get('memory_bytes')!r} "
        f"timeout_seconds={limits.get('timeout_seconds')!r}",
        f"env names only: {', '.join(env_names) or 'none'}",
        "mounts:",
    ]
    for mount in mounts:
        if not isinstance(mount, dict) or mount.get("kind") not in _PLAN_MOUNT_KINDS \
                or not isinstance(mount.get("destination"), str) \
                or len(mount["destination"]) > _PLAN_MAX_PATH \
                or not (mount.get("source") is None
                        or (isinstance(mount.get("source"), str)
                            and len(mount["source"]) <= _PLAN_MAX_PATH)):
            raise SandboxError("sandbox plan: malformed mount in plan")
        label = {"read_only_bind": "read-only bind",
                 "read_write_bind": "read-write bind"}.get(
                     mount["kind"], mount["kind"])
        if mount["source"] is None:
            lines.append(f"  {label} -> {mount['destination']!r}")
        else:
            lines.append(f"  {label} {mount['source']!r} -> {mount['destination']!r}")
    if warnings:
        lines.append("warnings:")
        lines.extend(f"  - {warning!r}" for warning in warnings)
    return "\n".join(lines)
