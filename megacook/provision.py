"""Install megacook on this machine — the logic behind ``install.sh``.

``install.sh`` only finds Python 3.11+ and runs this module from the source
tree, so every step below is plain Python and testable:

    python3 -m megacook.provision --src <checkout> [--dry-run] [--no-start]
                                  [--system] [--force-config]

What it does, in order:

1. detects CPU / RAM / GPU / provider keys (:mod:`megacook.resources`) and
   prints the sizing plan it will write into ``[autoscaler]``;
2. installs the runtime under ``~/.local/share/megacook`` (venv when Python's
   ``venv`` module works, a plain site directory otherwise) and the
   ``~/.local/bin/megacook`` launcher;
3. writes the config from the shipped template with the detected
   ``max_workers`` / ``min_workers`` / ``worker_mb`` / ``reserve_mb``;
4. wires the service manager it found: systemd user units (Linux, WSL with
   systemd), launchd LaunchAgents (macOS), or no services at all (containers,
   WSL without systemd) where it prints the two commands to run by hand.

Two layouts:

* **user** (default): config at ``~/.config/megacook/config.toml``, read-only
  to the user, services run with ``MEGACOOK_DEV_CONFIG=1`` (same layout the
  live rig runs).  No sudo anywhere.
* **system** (``--system``): the classic root-owned ``/etc/megacook/config.toml``
  and unmodified systemd units; needs ``sudo``.
"""
from __future__ import annotations

import argparse
import json
import os
import plistlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from . import resources

ROOT = Path(__file__).resolve().parent
SYSTEM_CONFIG = "/etc/megacook/config.toml"
SYSTEM_CONFIG_DIR = "/etc/megacook"
USER_CONFIG_REF = "%h/.config/megacook/config.toml"
USER_KILL_SWITCH = "~/.config/megacook/kill-switch"
# Launcher path baked into the shipped unit templates.  The no-venv fallback
# installs megacook-runner instead, so rendering must substitute the launcher
# that was actually installed or every unit execs a nonexistent file.
VENV_LAUNCHER_REF = "%h/.local/share/megacook/venv/bin/megacook"

UNITS = ("megacook-router.service", "megacook-autoscaler.service",
         "megacook-selfbuild.service",
         "megacook-heartbeat.service", "megacook-backup.service",
         "megacook-backup.timer", "megacook-alert@.service")
# Units that load the config file: they get the dev-config drop-in in user mode.
CONFIG_UNITS = ("megacook-router.service", "megacook-autoscaler.service",
                "megacook-selfbuild.service",
                "megacook-heartbeat.service", "megacook-backup.service",
                "megacook-alert@.service")
LAUNCHD_LABELS = {"router": "com.megacook.router", "autoscaler": "com.megacook.autoscaler"}

ENV_TEMPLATE = """\
# megacook provider keys. Keep this file chmod 600.
# Use one existing account per provider. Leave unused providers empty.
# Comments must be on their own line: the env file reader keeps anything
# after '=' as the value.
OPENROUTER_API_KEY=
# stays blocked: Nous is refused by the router regardless
NOUS_API_KEY=
GROQ_API_KEY=
CLOUDFLARE_API_TOKEN=
CLOUDFLARE_ACCOUNT_ID=
GEMINI_API_KEY=
# ships disabled
NVIDIA_API_KEY=
# Shared by both machines when heartbeat is enabled. Never commit this value.
MEGACOOK_HEARTBEAT_SECRET=
# ships disabled
COHERE_API_KEY=
# ships disabled
ZAI_API_KEY=
# ships disabled
OPENCODE_GO_API_KEY=
"""

DEV_DROPIN = "[Service]\nEnvironment=MEGACOOK_DEV_CONFIG=1\n"


# --------------------------------------------------------------------------
# Symlink guard: installer-owned paths are never followed through a link
# --------------------------------------------------------------------------

def _refuse_symlink(path, what: str) -> bool:
    """Fail closed if an installer-owned path is a symlink.

    Returns True when the path exists (as a non-symlink), False when it is
    absent.  Writing/chmodding/executing through a pre-planted symlink would
    overwrite or widen the permissions of whatever file it points at, so the
    installer refuses and tells the operator to remove the link.  Generic
    shared parents (``~/.config``, ``~/.local/share`` ...) are deliberately
    not checked: dotfiles setups legitimately symlink those.  Only the
    megacook-owned components below them, and every file the installer
    writes, are guarded.  The two legitimate links are handled by their
    callers: ``~/.local/bin/megacook`` -> launcher, and a real venv's
    ``bin/python`` -> system python.
    """
    path = Path(path)
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise RuntimeError(f"cannot inspect {what} {path}: {exc}") from exc
    if stat.S_ISLNK(mode):
        raise RuntimeError(
            f"refusing to follow symlinked {what}: {path} -> "
            f"{os.readlink(path)}; remove the symlink and re-run the installer")
    return True


def _refuse_symlinks(*items) -> None:
    for path, what in items:
        _refuse_symlink(path, what)


def _ensure_dir(path, what: str) -> None:
    _refuse_symlink(path, what)
    Path(path).mkdir(parents=True, exist_ok=True)
    _refuse_symlink(path, what)


# --------------------------------------------------------------------------
# Pure helpers (no filesystem side effects beyond the paths given)
# --------------------------------------------------------------------------

def render_unit(text: str, config_ref: str, launcher_ref: str = VENV_LAUNCHER_REF) -> str:
    """Point a unit template at this layout's config file and launcher."""
    return text.replace(SYSTEM_CONFIG, config_ref).replace(VENV_LAUNCHER_REF, launcher_ref)


def render_units(template_dir, config_ref: str, dev_override: bool,
                 launcher_ref: str = VENV_LAUNCHER_REF) -> dict:
    """Unit files and drop-ins for ~/.config/systemd/user.

    Returns ``{"units": {name: text}, "dropins": {relative_path: text}}``.
    """
    template_dir = Path(template_dir)
    units, dropins = {}, {}
    for name in UNITS:
        text = (template_dir / name).read_text(encoding="utf-8")
        units[name] = render_unit(text, config_ref, launcher_ref)
        if dev_override and name in CONFIG_UNITS:
            dropins[f"{name}.d/override.conf"] = DEV_DROPIN
    return {"units": units, "dropins": dropins}


def launchd_plist(label: str, args, env: dict, log_dir) -> str:
    """A LaunchAgent that keeps the service alive, as a plist XML string."""
    log_dir = Path(log_dir)
    body = {
        "Label": label,
        "ProgramArguments": [str(a) for a in args],
        "EnvironmentVariables": {str(k): str(v) for k, v in env.items()},
        "RunAtLoad": True,
        "KeepAlive": True,
        "StandardOutPath": str(log_dir / f"{label}.out.log"),
        "StandardErrorPath": str(log_dir / f"{label}.err.log"),
    }
    return plistlib.dumps(body, fmt=plistlib.FMT_XML).decode("utf-8")


def user_config_text(template_text: str, pl: dict) -> str:
    """Config for the user layout: detected autoscaler numbers + a kill switch
    the user can actually reach without sudo."""
    text = resources.apply_plan(template_text, {
        "min_workers": pl["min_workers"], "max_workers": pl["max_workers"],
        "worker_mb": pl["worker_mb"], "reserve_mb": pl["reserve_mb"],
    })
    return resources.set_config_value(text, "security", "kill_switch_path", USER_KILL_SWITCH)


def system_config_text(template_text: str, pl: dict) -> str:
    return resources.apply_plan(template_text, {
        "min_workers": pl["min_workers"], "max_workers": pl["max_workers"],
        "worker_mb": pl["worker_mb"], "reserve_mb": pl["reserve_mb"],
    })


def launcher_text(python: str, extra_args=(), env_defaults=None) -> str:
    """Executable script that runs megacook.cli with an isolated interpreter.

    ``env_defaults`` are applied with ``os.environ.setdefault`` before the CLI
    starts, so the installed user layout finds its own config without the
    operator prefixing every command with MEGACOOK_CONFIG/--config and
    MEGACOOK_DEV_CONFIG. Anything the caller already set wins.
    """
    head = f"#!{python}"
    if extra_args:
        head += " " + " ".join(extra_args)
    lines = [head]
    if env_defaults:
        lines.append("import os, sys")
        lines.append("_explicit_config = 'MEGACOOK_CONFIG' in os.environ or any("
                     "a == '--config' or a.startswith('--config=') for a in sys.argv[1:])")
        for key, value in env_defaults.items():
            if key == "MEGACOOK_DEV_CONFIG":
                # Only a bare user-layout invocation (no explicit --config or
                # MEGACOOK_CONFIG, even an empty one) gets the dev override.
                lines.append("if not _explicit_config:")
                lines.append(f"    os.environ.setdefault({key!r}, {str(value)!r})")
            else:
                lines.append(f"os.environ.setdefault({key!r}, {str(value)!r})")
    lines.append("from megacook.cli import main")
    lines.append("raise SystemExit(main())")
    return "\n".join(lines) + "\n"


def runner_text(site_dir, env_defaults=None) -> str:
    """Standalone runner for the no-venv fallback (isolated mode drops sys.path[0])."""
    lines = [
        "import os, sys",
        f"sys.path.insert(0, {str(site_dir)!r})",
        "_explicit_config = 'MEGACOOK_CONFIG' in os.environ or any("
        "a == '--config' or a.startswith('--config=') for a in sys.argv[1:])",
    ]
    for key, value in (env_defaults or {}).items():
        if key == "MEGACOOK_DEV_CONFIG":
            lines.append("if not _explicit_config:")
            lines.append(f"    os.environ.setdefault({key!r}, {str(value)!r})")
        else:
            lines.append(f"os.environ.setdefault({key!r}, {str(value)!r})")
    lines += [
        "from megacook.cli import main",
        "raise SystemExit(main())",
    ]
    return "\n".join(lines) + "\n"


def shell_launcher_text(python: str, runner) -> str:
    """POSIX launcher: a shebang line carries only one argument, so use sh."""
    return f'#!/bin/sh\nexec "{python}" -I "{runner}" "$@"\n'


def _relax_permissions(root: Path) -> None:
    """copy2 preserves source modes; a read-only source dir would make the next
    install unable to replace the copy, so normalise to 0755 dirs / 0644 files."""
    if os.path.islink(root):
        return
    for dirpath, _dirnames, filenames in os.walk(root):
        if os.path.islink(dirpath):
            continue
        os.chmod(dirpath, 0o755)
        for name in filenames:
            path = os.path.join(dirpath, name)
            if os.path.islink(path):
                continue  # never chmod through a planted link
            try:
                os.chmod(path, 0o644)
            except OSError:
                pass


def copy_package(src: Path, site: Path) -> None:
    """Copy the megacook package (no bytecode) over the installed copy."""
    new = site / "megacook.new"
    old = site / "megacook"
    _refuse_symlinks((site, "site directory"),
                     (new, "staging package directory"),
                     (old, "installed package directory"))
    if new.exists():
        _relax_permissions(new)
        shutil.rmtree(new)
    shutil.copytree(src, new, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    _relax_permissions(new)
    if old.exists():
        _refuse_symlink(old, "installed package directory")
        _relax_permissions(old)
        shutil.rmtree(old)
    _refuse_symlink(new, "staging package directory")
    new.rename(old)


class Result:
    """The bits of subprocess.CompletedProcess the installer reads."""

    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


# --------------------------------------------------------------------------
# Installer
# --------------------------------------------------------------------------

class Installer:
    def __init__(self, src, home=None, env=None, run=None, which=None, out=None,
                 facts=None, dry_run=False, no_start=False, system_mode=False,
                 force_config=False, env_file=None, config_template=None,
                 platform_info=None, probes=None, pid=None, uid=None, python=None):
        self.src = Path(src).resolve()
        self.home = Path(home or Path.home()).resolve()
        self.env = dict(os.environ if env is None else env)
        self._run = run or self._default_run
        self._which = which or shutil.which
        self.out = out or print
        self.dry_run = dry_run
        self.no_start = no_start
        self.system_mode = system_mode
        self.force_config = force_config
        self.env_file = env_file
        self.config_template = config_template
        self.platform_info = platform_info
        # Extra/injected resources.detect() keyword arguments (read, exists,
        # logical, darwin_memory, ...).  Tests use this seam to simulate any
        # machine class without touching the host.
        self.probes = dict(probes or {})
        self.pid = pid
        self.uid = uid
        self._python = python

        self.share = self.home / ".local/share/megacook"
        self.conf = self.home / ".config/megacook"
        self.venv = self.share / "venv"
        self.state = self.home / ".local/state/megacook"
        self.bin_dir = self.home / ".local/bin"
        self.bin = self.bin_dir / "megacook"
        self.units_dir = self.home / ".config/systemd/user"
        self.agents_dir = self.home / "Library/LaunchAgents"
        self.user_config = self.conf / "config.toml"
        self.resources_report = self.state / "resources.json"

        self.facts = facts
        self.pl = {}
        self.launcher = None
        self.python = None
        self.config_path = None

    # -- plumbing ---------------------------------------------------------

    def _default_run(self, args, **kwargs):
        kwargs.setdefault("capture_output", True)
        kwargs.setdefault("text", True)
        return subprocess.run(args, **kwargs)

    def run(self, args, check=True, **kwargs):
        res = self._run(list(args), **kwargs)
        if check and res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip().splitlines()
            tail = detail[-1] if detail else ""
            raise RuntimeError(f"command failed ({res.returncode}): {' '.join(args)}"
                               + (f" — {tail}" if tail else ""))
        return res

    def _detect_kwargs(self):
        kwargs = {"env": self.env, "which": self._which, "run": self._run,
                  "env_file": self.env_file}
        if self.platform_info:
            kwargs.update(self.platform_info)
        kwargs.update(self.probes)
        return kwargs

    # -- steps ------------------------------------------------------------

    def step_detect(self):
        if self.facts is None:
            self.facts = resources.detect(**self._detect_kwargs())
        self.pl = resources.plan(self.facts)
        self.out(resources.report(self.facts, self.pl).rstrip("\n"))
        return self.pl

    def step_dirs(self):
        _refuse_symlinks((self.share, "share directory"),
                         (self.bin_dir, "bin directory"),
                         (self.state, "state directory"),
                         (self.conf, "config directory"))
        for path, what in ((self.share, "share directory"),
                           (self.bin_dir, "bin directory"),
                           (self.state, "state directory"),
                           (self.conf, "config directory")):
            _ensure_dir(path, what)
        os.chmod(self.state, 0o700)
        os.chmod(self.conf, 0o700)

    def step_env_file(self):
        path = self.conf / "env"
        _refuse_symlinks((self.conf, "config directory"),
                         (path, "env file"))
        if path.exists():
            os.chmod(path, 0o600)
            return False
        path.write_text(ENV_TEMPLATE, encoding="utf-8")
        os.chmod(path, 0o600)
        return True

    def _existing_venv_python(self) -> bool:
        """True when a pre-existing venv python may be trusted and run.

        A real venv's ``bin/python`` is a symlink to the system python (or a
        copy, with ``--copies``); that link is legitimate only alongside a
        regular ``pyvenv.cfg`` and pointing at an executable actually named
        ``python*``.  A planted link to an arbitrary executable, a dangling
        link, or a non-regular file is refused before anything runs it.
        """
        path = self.venv / "bin/python"
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise RuntimeError(f"cannot inspect venv python {path}: {exc}") from exc
        if stat.S_ISREG(mode):
            return True
        if not stat.S_ISLNK(mode):
            raise RuntimeError(
                f"refusing non-regular venv python: {path}; "
                "remove it and re-run the installer")
        cfg = self.venv / "pyvenv.cfg"
        target = Path(os.path.realpath(path))
        if (not _refuse_symlink(cfg, "venv config")
                or not cfg.is_file()
                or not target.is_file()
                or not os.access(target, os.X_OK)
                or not re.fullmatch(r"python(\d+(\.\d+)*)?", target.name)):
            raise RuntimeError(
                f"refusing to follow symlinked venv python: {path} -> "
                f"{os.readlink(path)}; it does not look like a venv python "
                "(no regular pyvenv.cfg, or target is not an executable "
                "python); remove the venv and re-run the installer")
        return True

    def step_runtime(self):
        """venv (preferred) or the plain-site fallback; then the launcher."""
        _refuse_symlinks(
            (self.share, "share directory"),
            (self.share / "uninstall.sh", "uninstall script"),
            (self.venv, "venv directory"),
            (self.venv / "bin", "venv bin directory"),
            (self.venv / "bin/megacook", "launcher"),
            (self.share / "lib", "fallback site directory"),
            (self.share / "lib/run_megacook.py", "fallback runner"),
            (self.share / "megacook-runner", "fallback launcher"))
        _ensure_dir(self.share, "share directory")
        uninstall = self.src / "uninstall.sh"
        if uninstall.exists():
            shutil.copy2(uninstall, self.share / "uninstall.sh")
            os.chmod(self.share / "uninstall.sh", 0o755)
        python = self._python or sys.executable
        # User layout: the config lives at ~/.config/megacook/config.toml and the
        # services run with MEGACOOK_DEV_CONFIG=1 (systemd drop-in). Bake both
        # defaults into the launcher so `megacook doctor` works straight after
        # install without --config/prefixes, but only enable the dev override
        # when no explicit --config or MEGACOOK_CONFIG was supplied (see
        # launcher_text/runner_text) so explicit configs keep root-owned checks.
        # --system keeps the /etc/megacook/config.toml default: no defaults baked.
        env_defaults = None
        if not self.system_mode:
            env_defaults = {"MEGACOOK_CONFIG": str(self.user_config),
                            "MEGACOOK_DEV_CONFIG": "1"}
        use_venv = self._existing_venv_python()
        if not use_venv:
            res = self._run([python, "-m", "venv", "--without-pip", str(self.venv)])
            if res.returncode == 0:
                try:
                    use_venv = self._existing_venv_python()
                except RuntimeError:
                    use_venv = False  # half-created venv: plain-site fallback
        if use_venv:
            venv_python = str(self.venv / "bin/python")
            purelib = self.run([venv_python, "-c",
                                "import sysconfig; print(sysconfig.get_paths()['purelib'])"])
            site = Path(purelib.stdout.strip())
            if not site.is_absolute():
                raise RuntimeError(
                    f"venv python reported a non-absolute purelib: {site!r}")
            try:
                below_venv = site.relative_to(self.venv)
            except ValueError:
                below_venv = None
            if below_venv is not None:
                # e.g. a planted venv/lib symlink must not redirect the
                # package copy outside the venv.
                component = self.venv
                for part in below_venv.parts:
                    component = component / part
                    _refuse_symlink(component, "venv site-packages path")
            _refuse_symlink(site, "site-packages directory")
            _ensure_dir(site, "site-packages directory")
            copy_package(self.src / "megacook", site)
            launcher = self.venv / "bin/megacook"
            _refuse_symlink(launcher, "launcher")
            launcher.write_text(launcher_text(venv_python, ("-I",), env_defaults=env_defaults), encoding="utf-8")
            os.chmod(launcher, 0o755)
            self.python = venv_python
            self.launcher = launcher
            self.out(f"runtime: venv at {self.venv}")
        else:
            site = self.share / "lib"
            _ensure_dir(site, "fallback site directory")
            copy_package(self.src / "megacook", site)
            runner = site / "run_megacook.py"
            _refuse_symlink(runner, "fallback runner")
            runner.write_text(runner_text(site, env_defaults=env_defaults), encoding="utf-8")
            launcher = self.share / "megacook-runner"
            _refuse_symlink(launcher, "fallback launcher")
            launcher.write_text(shell_launcher_text(python, runner), encoding="utf-8")
            os.chmod(launcher, 0o755)
            self.python = python
            self.launcher = launcher
            self.out(f"runtime: python venv unavailable, installed to {site}")
        self._link_launcher(launcher)

    def _link_launcher(self, launcher: Path):
        # ~/.local/bin/megacook -> launcher is the one legitimate link: an
        # existing entry (ours or the operator's) is left exactly as found.
        _refuse_symlink(self.bin_dir, "bin directory")
        if self.bin.exists() or self.bin.is_symlink():
            if self.bin.is_symlink() and os.readlink(self.bin) == str(launcher):
                return
            self.out(f"note: {self.bin} exists and was left alone; use {launcher}")
            return
        _ensure_dir(self.bin_dir, "bin directory")
        self.bin.symlink_to(launcher)

    @staticmethod
    def _backup_stamp():
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    def step_config(self):
        """Write the config for the chosen layout; keep an existing one unless asked."""
        template = self.config_template
        if template is None:
            template = (self.src / "megacook/config.toml").read_text(encoding="utf-8")
        if self.system_mode:
            text = system_config_text(template, self.pl)
            self._system_config(text)
            return
        target = self.user_config
        # Preflight every path this step writes/chmods (config, its backup,
        # the resources report) so a planted link refuses before any write.
        _refuse_symlinks((self.conf, "config directory"),
                         (target, "config file"),
                         (self.state, "state directory"),
                         (self.resources_report, "resources report"))
        backup = None
        if target.exists() and self.force_config:
            backup = target.with_name(f"{target.name}.bak-{self._backup_stamp()}")
            _refuse_symlink(backup, "config backup")
        if target.exists() and not self.force_config:
            self.config_path = target
            os.chmod(self.conf, 0o555)
            self.out(f"config: kept existing {target} (pass --force-config to rewrite it)")
            self._write_report()
            return
        text = user_config_text(template, self.pl)
        _ensure_dir(self.conf, "config directory")
        os.chmod(self.conf, 0o700)
        if target.exists():
            os.chmod(target, 0o600)
            shutil.copy2(target, backup)
            os.chmod(backup, 0o600)
            self.out(f"config: backed up the previous config to {backup}")
        _refuse_symlink(target, "config file")
        target.write_text(text, encoding="utf-8")
        os.chmod(target, 0o444)
        os.chmod(self.conf, 0o555)
        self.config_path = target
        self.out(f"config: {target} (mode 0444; edit with chmod u+w {self.conf} first)")
        self._write_report()

    def _write_report(self):
        import json
        _refuse_symlinks((self.state, "state directory"),
                         (self.resources_report, "resources report"))
        _ensure_dir(self.state, "state directory")
        if self.resources_report.exists():
            os.chmod(self.resources_report, 0o600)
        self.resources_report.write_text(
            json.dumps({"facts": self.facts, "plan": self.pl}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")
        os.chmod(self.resources_report, 0o444)

    def _system_config(self, text: str):
        sudo = self._which("sudo")
        if not sudo:
            raise RuntimeError("--system needs sudo; use the default user layout instead")
        _refuse_symlinks((SYSTEM_CONFIG_DIR, "system config directory"),
                         (SYSTEM_CONFIG, "system config file"),
                         (self.state, "state directory"),
                         (self.resources_report, "resources report"))
        self.config_path = Path(SYSTEM_CONFIG)
        if Path(SYSTEM_CONFIG).exists() and not self.force_config:
            self.out(f"config: kept existing {SYSTEM_CONFIG} (pass --force-config to rewrite it)")
            self._write_report()
            return
        if Path(SYSTEM_CONFIG).exists():
            backup = f"{SYSTEM_CONFIG}.bak-{self._backup_stamp()}"
            _refuse_symlink(backup, "system config backup")
            self.run([sudo, "cp", "-a", SYSTEM_CONFIG, backup])
            self.out(f"config: backed up the previous config to {backup}")
        _ensure_dir(self.state, "state directory")
        with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False,
                                         dir=str(self.state)) as fh:
            fh.write(text)
            tmp = Path(fh.name)
        try:
            os.chmod(tmp, 0o600)
            self.run([sudo, "install", "-d", "-o", "root", "-g", "root", "-m", "755",
                      SYSTEM_CONFIG_DIR])
            self.run([sudo, "install", "-o", "root", "-g", "root", "-m", "644", str(tmp),
                      SYSTEM_CONFIG])
        finally:
            tmp.unlink(missing_ok=True)
        self.out(f"config: {SYSTEM_CONFIG} (root-owned, mode 0644)")
        self._write_report()

    def step_services(self):
        init = self.facts.get("init")
        if init == "systemd":
            self._install_systemd()
        elif init == "launchd":
            self._install_launchd()
        else:
            self._print_manual_start()
        return init

    def _launcher_ref(self) -> str:
        """Installed launcher as a systemd reference (%h-relative under $HOME,
        so a home path with spaces stays one Exec argument as before)."""
        if self.launcher is None:
            return VENV_LAUNCHER_REF
        try:
            return "%h/" + self.launcher.relative_to(self.home).as_posix()
        except ValueError:
            return str(self.launcher)

    def _install_systemd(self):
        conf_ref = SYSTEM_CONFIG if self.system_mode else USER_CONFIG_REF
        rendered = render_units(self.src / "systemd", conf_ref,
                                dev_override=not self.system_mode,
                                launcher_ref=self._launcher_ref())
        # Preflight all unit/drop-in paths so a planted link refuses before
        # any unit is written, not halfway through the set.
        _refuse_symlink(self.units_dir, "systemd user units directory")
        for name in rendered["units"]:
            _refuse_symlink(self.units_dir / name, "systemd unit file")
        for rel in rendered["dropins"]:
            path = self.units_dir / rel
            _refuse_symlinks((path.parent, "systemd drop-in directory"),
                             (path, "systemd drop-in file"))
        _ensure_dir(self.units_dir, "systemd user units directory")
        for name, text in rendered["units"].items():
            path = self.units_dir / name
            _refuse_symlink(path, "systemd unit file")
            path.write_text(text, encoding="utf-8")
            os.chmod(path, 0o644)
        for rel, text in rendered["dropins"].items():
            path = self.units_dir / rel
            _ensure_dir(path.parent, "systemd drop-in directory")
            _refuse_symlink(path, "systemd drop-in file")
            path.write_text(text, encoding="utf-8")
        self.out(f"systemd: wrote {len(rendered['units'])} units to {self.units_dir}")
        if self.no_start:
            self.out("systemd: --no-start given; units written but not enabled or started")
            return
        self.run(["systemctl", "--user", "daemon-reload"])
        self.run(["systemctl", "--user", "enable", "megacook-router.service",
                  "megacook-autoscaler.service", "megacook-selfbuild.service",
                  "megacook-backup.timer"])
        self.run(["systemctl", "--user", "restart", "megacook-router.service",
                  "megacook-autoscaler.service", "megacook-selfbuild.service"])
        self.run(["systemctl", "--user", "start", "megacook-backup.timer"])
        self.out("systemd: enabled and started router, autoscaler, selfbuild (+ backup timer)")
        if self._which("loginctl"):
            res = self.run(["loginctl", "enable-linger", self._user_name()], check=False)
            if res.returncode != 0:
                self.out(f"systemd: could not enable linger; retry: sudo loginctl enable-linger "
                         f"{self._user_name()}")

    def _user_name(self):
        return self.env.get("USER") or os.environ.get("USER") or ""

    def _macos_env(self):
        env = {"HOME": str(self.home),
               "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"}
        if not self.system_mode:
            env["MEGACOOK_DEV_CONFIG"] = "1"
        return env

    def _install_launchd(self):
        logs = self.state / "logs"
        _refuse_symlinks((self.state, "state directory"),
                         (logs, "log directory"),
                         (self.agents_dir, "LaunchAgents directory"))
        for label in LAUNCHD_LABELS.values():
            _refuse_symlink(self.agents_dir / f"{label}.plist", "LaunchAgent plist")
        _ensure_dir(logs, "log directory")
        _ensure_dir(self.agents_dir, "LaunchAgents directory")
        plists = {}
        for name, sub in (("router", "router"), ("autoscaler", "autoscaler")):
            label = LAUNCHD_LABELS[name]
            text = launchd_plist(label, [str(self.launcher), "--config", str(self.config_path), sub],
                                 self._macos_env(), logs)
            path = self.agents_dir / f"{label}.plist"
            _refuse_symlink(path, "LaunchAgent plist")
            path.write_text(text, encoding="utf-8")
            plists[name] = path
        self.out(f"launchd: wrote LaunchAgents to {self.agents_dir}")
        if self.no_start:
            self.out("launchd: --no-start given; plists written but not bootstrapped")
            return
        uid = self.uid if self.uid is not None else os.getuid()
        for path in plists.values():
            self.run(["launchctl", "bootout", f"gui/{uid}/{path.stem}"], check=False)
            self.run(["launchctl", "bootstrap", f"gui/{uid}", str(path)])
        self.out("launchd: bootstrapped router + autoscaler")

    def _print_manual_start(self):
        cmd = (f"MEGACOOK_DEV_CONFIG=1 {self.launcher} --config {self.config_path} router")
        auto = (f"MEGACOOK_DEV_CONFIG=1 {self.launcher} --config {self.config_path} autoscaler")
        self.out("services: no systemd user session or launchd here; start by hand:")
        self.out(f"  {cmd}")
        self.out(f"  {auto}")
        if self.facts.get("wsl"):
            self.out("WSL: enable systemd for the user services — put [boot] systemd=true in "
                     "/etc/wsl.conf, run `wsl --shutdown` from Windows, then re-run bash install.sh")

    def step_verify(self):
        _refuse_symlink(self.launcher, "launcher")
        cfg = str(self.config_path)
        env = dict(self.env)
        if not self.system_mode:
            env["MEGACOOK_DEV_CONFIG"] = "1"
        # Verify through the installed launcher, not ``python -m megacook``:
        # in the venv-less fallback the package lives in
        # ~/.local/share/megacook/lib, which only the launcher's runner adds
        # to sys.path (the system python has no megacook installed).
        res = self.run([str(self.launcher), "--config", cfg, "check-config"],
                       check=False, env=env, cwd=self.home)
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"check-config failed for {cfg}: {detail}")
        self.out(f"check-config: OK ({cfg})")

    def summary(self):
        self.out("")
        self.out("Installed megacook.")
        self.out(f"  command:  {self.bin}  (launcher: {self.launcher})")
        self.out(f"  config:   {self.config_path}")
        self.out(f"  keys:     {self.conf / 'env'} (chmod 600) — edit to add provider keys")
        self.out(f"  detected: {self.resources_report}")
        self.out(f"  autoscaler: max_workers={self.pl['max_workers']} "
                 f"worker_mb={self.pl['worker_mb']} reserve_mb={self.pl['reserve_mb']} "
                 f"(starts in dry-run until [autoscaler.adapter] is configured)")
        self.out("  router:   http://127.0.0.1:8787/v1  (model: auto)")
        if not self.system_mode:
            self.out(f"  layout:   user (config read-only; MEGACOOK_DEV_CONFIG=1 in the unit)")

    def step_free_keys(self):
        """Optional: print where to get a free key. Interactive installs only —
        silent when stdin is not a TTY and in --dry-run/--no-start (the caller
        never sees a prompt it cannot answer)."""
        from .freekeys import render_install_hint
        lines = render_install_hint(sys.stdin, dry_run=self.dry_run, no_start=self.no_start)
        for line in lines:
            self.out(line)
        return lines

    # -- entry point ------------------------------------------------------

    def run_all(self) -> int:
        self.step_detect()
        if self.dry_run:
            self.out("dry run: detection and plan only, nothing written")
            return 0
        self.step_dirs()
        created = self.step_env_file()
        if created:
            self.out(f"keys: wrote empty template {self.conf / 'env'} (chmod 600)")
        self.step_runtime()
        self.step_config()
        self.step_services()
        self.step_verify()
        self.step_free_keys()
        self.summary()
        return 0




def provision_plan(installer) -> dict:
    """Pure preview of an install: units, files and commands, nothing done.

    Reuses the Installer's own paths and the systemd command sequence from
    _install_systemd, so the preview cannot drift from the real install.
    Writes nothing, runs nothing, contains no secrets (paths only).
    """
    config = SYSTEM_CONFIG if installer.system_mode else str(installer.user_config)
    units = [{"name": name, "path": str(installer.units_dir / name),
              "loads_config": name in CONFIG_UNITS} for name in UNITS]
    dropins = [str(installer.units_dir / f"{name}.d/override.conf")
               for name in CONFIG_UNITS] if not installer.system_mode else []
    files = [
        {"path": config, "what": "config"},
        {"path": str(installer.conf / "env"), "what": "provider key template (0600)"},
        {"path": str(installer.bin), "what": "launcher"},
        {"path": str(installer.venv), "what": "runtime venv"},
        {"path": str(installer.resources_report), "what": "detected resources report"},
    ] + [{"path": path, "what": "systemd drop-in"} for path in dropins]
    commands = [] if installer.no_start else [
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", "megacook-router.service",
         "megacook-autoscaler.service", "megacook-selfbuild.service",
         "megacook-backup.timer"],
        ["systemctl", "--user", "restart", "megacook-router.service",
         "megacook-autoscaler.service", "megacook-selfbuild.service"],
        ["systemctl", "--user", "start", "megacook-backup.timer"],
    ]
    return {
        "layout": "system" if installer.system_mode else "user",
        "no_start": bool(installer.no_start),
        "steps": ["detect", "dirs", "env-file", "runtime", "config",
                  "services", "verify"],
        "dirs": [str(p) for p in (installer.share, installer.bin_dir,
                                  installer.state, installer.conf,
                                  installer.units_dir)],
        "files": files,
        "units": units,
        "commands": commands,
    }


def render_provision_plan(plan: dict) -> str:
    lines = [f"install plan ({plan['layout']} layout"
             + (", no-start" if plan["no_start"] else "") + "), nothing written or run:"]
    lines.append("steps: " + " -> ".join(plan["steps"]))
    lines.append("units:")
    lines += [f"  {u['name']} -> {u['path']}" for u in plan["units"]]
    lines.append("files:")
    lines += [f"  {f['path']} ({f['what']})" for f in plan["files"]]
    lines.append("commands:")
    lines += ["  " + " ".join(cmd) for cmd in plan["commands"]] or ["  (none)"]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        prog="install.sh",
        description="Install megacook on this machine (Linux, macOS, WSL).")
    parser.add_argument("--src", default=str(ROOT.parent), help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true",
                        help="detect and print the plan, write nothing")
    parser.add_argument("--no-start", action="store_true",
                        help="install files and service definitions but do not start anything")
    parser.add_argument("--system", dest="system_mode", action="store_true",
                        help="classic layout: root-owned /etc/megacook/config.toml (needs sudo)")
    parser.add_argument("--force-config", action="store_true",
                        help="rewrite an existing config instead of keeping it")
    parser.add_argument("--env-file", help="provider key file to read for key detection")
    parser.add_argument("--plan", action="store_true",
                        help="print the install plan (units/files/commands), write and run nothing")
    parser.add_argument("--json", action="store_true", help="with --plan, print JSON")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    installer = Installer(args.src, dry_run=args.dry_run, no_start=args.no_start,
                          system_mode=args.system_mode, force_config=args.force_config,
                          env_file=args.env_file)
    if args.plan:
        plan = provision_plan(installer)
        print(json.dumps(plan, indent=1, sort_keys=True) if args.json
              else render_provision_plan(plan))
        return 0
    try:
        return installer.run_all()
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"install failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
