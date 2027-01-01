"""The installer logic behind install.sh (megacook.provision).

The full-flow test uses a real venv and a real check-config; the
service-manager tests inject a recorder so the exact commands are asserted
without touching this machine's systemd or launchd.
"""
import copy
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from megacook import provision, resources

REPO = Path(__file__).resolve().parents[1]


def facts(init="systemd", wsl=False, container=False, logical=8, total=16384,
          available=8000, cgroup=None):
    eff = min(total, cgroup) if cgroup else total
    return {
        "platform": "Linux", "arch": "x86_64",
        "flavor": "wsl" if wsl else "linux", "init": init,
        "container": container, "wsl": wsl,
        "cpu": {"logical": logical, "physical": logical // 2, "model": "Test CPU"},
        "memory": {"total_mb": total, "available_mb": available, "swap_total_mb": 0,
                   "cgroup_limit_mb": cgroup, "effective_total_mb": eff},
        "gpu": {"vendor": None, "name": None, "count": 0, "vram_mb": None, "vram_source": None},
        "keys": {"present": [], "ready_providers": [], "waiting_providers": ["openrouter"]},
    }


class Recorder:
    """Stands in for subprocess.run; records argv and env, answers what the code reads."""

    def __init__(self, purelib=None, fail=None):
        self.calls = []
        self.purelib = purelib
        self.fail = fail or (lambda args: False)

    def __call__(self, args, **kwargs):
        self.calls.append({"args": list(args), "env": kwargs.get("env"), "cwd": kwargs.get("cwd")})
        if self.fail(args):
            return provision.Result(1, "", "injected failure")
        if len(args) > 2 and args[1] == "-c" and self.purelib is not None:
            return provision.Result(0, str(self.purelib), "")
        if args[0] == "systemctl" and "show-environment" in args:
            return provision.Result(0, "", "")
        return provision.Result(0, "configuration OK", "")

    def commands(self):
        return [" ".join(c["args"]) for c in self.calls]

    def args(self):
        return [c["args"] for c in self.calls]


def fake_venv(home: Path):
    """Pre-create the venv markers so the installer takes the venv path."""
    python = home / ".local/share/megacook/venv/bin/python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("#!/bin/sh\nexit 0\n")
    os.chmod(python, 0o755)
    return python


def make(tmp_path, **kw):
    lines = []
    home = tmp_path / "home"
    env = {"HOME": str(home), "USER": "tester", "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    defaults = dict(src=REPO, home=home, env=env, facts=facts(), no_start=True,
                    out=lines.append, platform_info=None)
    defaults.update(kw)
    installer = provision.Installer(**defaults)
    return installer, lines


# -- pure helpers ----------------------------------------------------------

def test_render_units_user_layout_points_at_user_config_and_adds_dropins():
    rendered = provision.render_units(REPO / "systemd", provision.USER_CONFIG_REF, dev_override=True)
    assert set(rendered["units"]) == set(provision.UNITS)
    for name, text in rendered["units"].items():
        assert "/etc/megacook/config.toml" not in text, name
    router = rendered["units"]["megacook-router.service"]
    assert "%h/.config/megacook/config.toml router" in router
    assert set(rendered["dropins"]) == {f"{n}.d/override.conf" for n in provision.CONFIG_UNITS}
    assert "megacook-backup.timer.d/override.conf" not in rendered["dropins"]
    for text in rendered["dropins"].values():
        assert text == "[Service]\nEnvironment=MEGACOOK_DEV_CONFIG=1\n"


def test_render_units_system_layout_is_the_shipped_units_untouched():
    rendered = provision.render_units(REPO / "systemd", provision.SYSTEM_CONFIG, dev_override=False)
    for name in provision.UNITS:
        assert rendered["units"][name] == (REPO / "systemd" / name).read_text()
    assert rendered["dropins"] == {}


def test_launchd_plist_roundtrips_through_plistlib(tmp_path):
    home = tmp_path / "home"
    launcher = home / ".local/share/megacook/venv/bin/megacook"
    config = home / ".config/megacook/config.toml"
    text = provision.launchd_plist("com.megacook.router",
                                   [str(launcher), "--config", str(config), "router"],
                                   {"HOME": str(home), "MEGACOOK_DEV_CONFIG": "1"},
                                   tmp_path / "logs")
    plist = plistlib.loads(text.encode())
    assert plist["Label"] == "com.megacook.router"
    assert plist["ProgramArguments"][-1] == "router"
    assert plist["EnvironmentVariables"]["MEGACOOK_DEV_CONFIG"] == "1"
    assert plist["RunAtLoad"] is True and plist["KeepAlive"] is True
    assert plist["StandardOutPath"] == str(tmp_path / "logs/com.megacook.router.out.log")


def test_user_config_text_applies_plan_and_points_the_kill_switch_at_the_user_dir():
    template = (REPO / "megacook/config.toml").read_text()
    pl = resources.plan(facts())
    import tomllib
    parsed = tomllib.loads(provision.user_config_text(template, pl))
    assert parsed["autoscaler"]["max_workers"] == pl["max_workers"] == 4
    assert parsed["autoscaler"]["reserve_mb"] == pl["reserve_mb"]
    assert parsed["security"]["kill_switch_path"] == "~/.config/megacook/kill-switch"
    assert parsed["server"]["host"] == "127.0.0.1"


def test_launcher_text_is_a_shebang_on_the_interpreter():
    text = provision.launcher_text("/x/venv/bin/python", ("-I",))
    assert text.splitlines()[0] == "#!/x/venv/bin/python -I"
    assert "from megacook.cli import main" in text


def test_launcher_text_bakes_env_defaults_with_setdefault(tmp_path):
    config = tmp_path / ".config/megacook/config.toml"
    text = provision.launcher_text(
        "/x/venv/bin/python", ("-I",),
        env_defaults={"MEGACOOK_CONFIG": str(config),
                      "MEGACOOK_DEV_CONFIG": "1"})
    assert text.splitlines()[0] == "#!/x/venv/bin/python -I"
    assert f"os.environ.setdefault('MEGACOOK_CONFIG', {str(config)!r})" in text
    assert "os.environ.setdefault('MEGACOOK_DEV_CONFIG', '1')" in text
    assert text.index("setdefault") < text.index("from megacook.cli import main")


def test_launcher_text_without_env_defaults_has_no_setdefault():
    text = provision.launcher_text("/x/venv/bin/python", ("-I",))
    assert "setdefault" not in text
    assert text == "#!/x/venv/bin/python -I\nfrom megacook.cli import main\nraise SystemExit(main())\n"


def test_runner_text_bakes_env_defaults_after_sys_path():
    text = provision.runner_text("/s/site", env_defaults={"MEGACOOK_CONFIG": "/c.toml"})
    assert "os.environ.setdefault('MEGACOOK_CONFIG', '/c.toml')" in text
    assert text.index("sys.path.insert") < text.index("setdefault") < text.index("from megacook.cli import main")


def test_shell_launcher_text_quotes_both_paths(tmp_path):
    runner = tmp_path / "home/.local/share/megacook/lib/run_megacook.py"
    text = provision.shell_launcher_text("/usr/bin/python3", str(runner))
    assert text.splitlines()[0] == "#!/bin/sh"
    assert f'exec "/usr/bin/python3" -I "{runner}" "$@"' in text


def test_copy_package_skips_bytecode(tmp_path):
    src = tmp_path / "src"
    (src / "__pycache__").mkdir(parents=True)
    (src / "__pycache__/x.pyc").write_bytes(b"junk")
    (src / "mod.py").write_text("x = 1\n")
    site = tmp_path / "site"
    site.mkdir()
    (site / "megacook").mkdir()
    (site / "megacook/old.py").write_text("stale\n")
    provision.copy_package(src, site)
    assert (site / "megacook/mod.py").exists()
    assert not (site / "megacook/old.py").exists()
    assert not (site / "megacook/__pycache__").exists()


# -- full flow (real venv, real check-config, no service manager touched) --

def test_install_user_layout_end_to_end_without_starting_services(tmp_path):
    installer, lines = make(tmp_path, python=sys.executable)
    assert installer.run_all() == 0
    home = installer.home
    text = "\n".join(lines)

    cfg = home / ".config/megacook/config.toml"
    assert cfg.exists()
    assert cfg.stat().st_mode & 0o777 == 0o444
    assert cfg.parent.stat().st_mode & 0o777 == 0o555
    assert (home / ".config/megacook/env").stat().st_mode & 0o777 == 0o600
    assert "OPENROUTER_API_KEY=" in (home / ".config/megacook/env").read_text()

    assert "runtime: venv at" in text
    assert "check-config: OK" in text
    assert "Installed megacook." in text

    units = home / ".config/systemd/user"
    assert len(list(units.glob("megacook-*.service"))) == 6
    assert (units / "megacook-backup.timer").exists()
    assert (units / "megacook-router.service.d/override.conf").exists()
    assert "%h/.config/megacook/config.toml router" in (units / "megacook-router.service").read_text()

    report = home / ".local/state/megacook/resources.json"
    assert '"max_workers": 4' in report.read_text()

    # The installed launcher really runs the copied package (isolated from the repo).
    env = {"HOME": str(home), "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
           "MEGACOOK_DEV_CONFIG": "1"}
    res = subprocess.run([str(home / ".local/bin/megacook"), "--config", str(cfg), "check-config"],
                         capture_output=True, text=True, env=env, cwd="/", timeout=60)
    assert res.returncode == 0, res.stderr
    assert "configuration OK" in res.stdout



def test_user_layout_launcher_finds_its_own_config_with_no_flags_or_env(tmp_path):
    """The one-command install leaves `megacook doctor`/`check-config` working
    in a fresh shell: the launcher carries MEGACOOK_CONFIG (user config path) as
    a setdefault, but MEGACOOK_DEV_CONFIG=1 is only set when no config was
    explicitly requested (--config or MEGACOOK_CONFIG) — otherwise an explicit
    --config or MEGACOOK_CONFIG would also bypass root-owned config checks."""
    installer, lines = make(tmp_path, python=sys.executable)
    assert installer.run_all() == 0
    home = installer.home
    cfg = home / ".config/megacook/config.toml"
    launcher = home / ".local/share/megacook/venv/bin/megacook"
    text = launcher.read_text()
    assert f"os.environ.setdefault('MEGACOOK_CONFIG', {str(cfg)!r})" in text
    assert "_explicit_config = 'MEGACOOK_CONFIG' in os.environ" in text
    assert "os.environ.setdefault('MEGACOOK_DEV_CONFIG', '1')" in text

    env = {"HOME": str(home), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    res = subprocess.run([str(home / ".local/bin/megacook"), "check-config"],
                         capture_output=True, text=True, env=env, cwd="/", timeout=60)
    assert res.returncode == 0, res.stderr
    assert "configuration OK" in res.stdout

    # An explicit environment value still wins over the baked default.
    env2 = dict(env, MEGACOOK_CONFIG=str(tmp_path / "elsewhere.toml"))
    res2 = subprocess.run([str(home / ".local/bin/megacook"), "check-config"],
                          capture_output=True, text=True, env=env2, cwd="/", timeout=60)
    assert res2.returncode != 0
    assert "elsewhere.toml" in (res2.stderr + res2.stdout)


def test_user_layout_explicit_config_keeps_root_owned_checks(tmp_path):
    """An explicit non-root-owned config must be refused even through the
    installed user-layout launcher (MEGACOOK_DEV_CONFIG=1 is not baked in)."""
    installer, lines = make(tmp_path, python=sys.executable)
    assert installer.run_all() == 0
    home = installer.home
    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    custom = custom_dir / "config.toml"
    custom.write_text((home / ".config/megacook/config.toml").read_text())
    os.chmod(custom, 0o444)
    os.chmod(custom_dir, 0o555)
    env = {"HOME": str(home), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    for argv in ([str(home / ".local/bin/megacook"), "check-config", "--config", str(custom)],
                 [str(home / ".local/bin/megacook"), "--config", str(custom), "check-config"]):
        res = subprocess.run(argv, capture_output=True, text=True, env=env, cwd="/", timeout=60)
        assert res.returncode == 2, (argv, res.stdout, res.stderr)
        assert "must be owned by root" in (res.stderr + res.stdout)
    # Abbreviations must be rejected by argparse, never silently accepted by
    # the launcher/argparse mismatch (which used to bypass the dev-config guard).
    for argv in ([str(home / ".local/bin/megacook"), "--conf", str(custom), "check-config"],
                 [str(home / ".local/bin/megacook"), "--co", str(custom), "check-config"],
                 [str(home / ".local/bin/megacook"), f"--conf={custom}", "check-config"]):
        res = subprocess.run(argv, capture_output=True, text=True, env=env, cwd="/", timeout=60)
        assert res.returncode == 2, (argv, res.stdout, res.stderr)
        assert "configuration OK" not in (res.stderr + res.stdout)
    # An explicitly exported (even empty) MEGACOOK_CONFIG also keeps the checks.
    res3 = subprocess.run([str(home / ".local/bin/megacook"), "check-config", "--config", str(custom)],
                          capture_output=True, text=True, env=dict(env, MEGACOOK_CONFIG=""), cwd="/", timeout=60)
    assert res3.returncode == 2


def test_system_layout_launcher_keeps_the_etc_config_default(tmp_path):
    home = tmp_path / "home"
    fake_venv(home)
    site = home / ".local/share/megacook/venv/lib/python3.12/site-packages"
    site.mkdir(parents=True)
    rec = Recorder(purelib=site)
    installer, lines = make(tmp_path, run=rec, system_mode=True)
    installer.step_runtime()
    text = (home / ".local/share/megacook/venv/bin/megacook").read_text()
    assert "setdefault" not in text
    assert "from megacook.cli import main" in text


def test_second_run_keeps_the_existing_config(tmp_path):
    installer, lines = make(tmp_path, python=sys.executable, no_start=True)
    assert installer.run_all() == 0
    cfg = installer.home / ".config/megacook/config.toml"
    before = cfg.read_text()
    assert cfg.parent.stat().st_mode & 0o777 == 0o555

    installer2, lines2 = make(tmp_path, python=sys.executable, no_start=True)
    assert installer2.run_all() == 0
    assert cfg.read_text() == before
    assert any("kept existing" in line for line in lines2)
    # The directory stays read-only for the next run too.
    assert cfg.parent.stat().st_mode & 0o777 == 0o555


def test_force_config_rewrites_an_existing_config(tmp_path):
    installer, _ = make(tmp_path, python=sys.executable, no_start=True)
    installer.run_all()
    cfg = installer.home / ".config/megacook/config.toml"
    os.chmod(cfg.parent, 0o700)
    os.chmod(cfg, 0o644)
    cfg.write_text(cfg.read_text().replace("max_workers = 4", "max_workers = 31"))
    os.chmod(cfg, 0o444)
    os.chmod(cfg.parent, 0o555)

    installer2, lines2 = make(tmp_path, python=sys.executable, no_start=True, force_config=True)
    assert installer2.run_all() == 0
    assert "max_workers = 4" in cfg.read_text()
    assert "max_workers = 31" not in cfg.read_text()
    assert any("config: " + str(cfg) in line for line in lines2)


def test_force_config_backs_up_the_config_it_overwrites(tmp_path):
    """--force-config must leave the previous config behind as a dated 0600 copy."""
    installer, _ = make(tmp_path, python=sys.executable, no_start=True)
    assert installer.run_all() == 0
    cfg = installer.home / ".config/megacook/config.toml"
    os.chmod(cfg.parent, 0o700)
    os.chmod(cfg, 0o644)
    previous = cfg.read_text().replace("max_workers = 4", "max_workers = 31")
    cfg.write_text(previous)
    os.chmod(cfg, 0o444)
    os.chmod(cfg.parent, 0o555)

    installer2, lines2 = make(tmp_path, python=sys.executable, no_start=True, force_config=True)
    assert installer2.run_all() == 0
    assert "max_workers = 4" in cfg.read_text()

    backups = sorted(cfg.parent.glob("config.toml.bak-*"))
    assert len(backups) == 1, backups
    assert backups[0].read_text() == previous
    assert backups[0].stat().st_mode & 0o777 == 0o600
    assert any("backed up the previous config" in line for line in lines2)


def test_fresh_install_writes_no_config_backup(tmp_path):
    installer, lines = make(tmp_path, python=sys.executable, no_start=True)
    assert installer.run_all() == 0
    cfg = installer.home / ".config/megacook/config.toml"
    assert list(cfg.parent.glob("config.toml.bak-*")) == []
    assert not any("backed up" in line for line in lines)


def python_without_venv_or_megacook(tmp_path):
    """A real interpreter where `-m venv` fails and `import megacook` fails.

    The test venv has megacook installed (editable), so a plain
    ``python -m megacook`` would wrongly succeed there; ``-S`` hides site
    packages, which is exactly what a system python without megacook looks
    like (the package is only in ~/.local/share/megacook/lib).
    """
    wrapper = tmp_path / "python-no-venv"
    wrapper.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then\n'
        '  echo "No module named venv" >&2\n'
        "  exit 1\n"
        "fi\n"
        f'exec "{sys.executable}" -S "$@"\n'
    )
    os.chmod(wrapper, 0o755)
    return wrapper


def test_fallback_runtime_when_venv_is_unavailable(tmp_path):
    """Real subprocesses: `python -m venv` fails, so the installer uses a plain
    site dir + sh launcher and its own check-config step really runs against
    it (regression: the old `python -m megacook` verify could not import the
    package and failed with "No module named megacook")."""
    home = tmp_path / "home"
    site = home / ".local/share/megacook/lib"
    python = python_without_venv_or_megacook(tmp_path)
    installer, lines = make(tmp_path, python=str(python), facts=facts(init="none"))
    assert installer.run_all() == 0
    assert (site / "megacook/__init__.py").exists()
    assert not (home / ".local/share/megacook/venv/bin/python").exists()
    runner = site / "run_megacook.py"
    assert runner.exists()
    assert "sys.path.insert" in runner.read_text()
    launcher = home / ".local/share/megacook/megacook-runner"
    assert launcher.stat().st_mode & 0o111
    assert launcher.read_text().startswith("#!/bin/sh\nexec ")
    assert (home / ".local/bin/megacook").resolve() == launcher.resolve()
    text = "\n".join(lines)
    assert "runtime: python venv unavailable, installed to" in text
    assert "check-config: OK" in text  # the installer's own verify, a real subprocess

    # And the fallback launcher itself works against the installed copy.
    env = {"HOME": str(home), "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
           "MEGACOOK_DEV_CONFIG": "1"}
    res = subprocess.run([str(home / ".local/bin/megacook"), "--config",
                          str(home / ".config/megacook/config.toml"), "check-config"],
                         capture_output=True, text=True, env=env, cwd="/", timeout=60)
    assert res.returncode == 0, res.stderr
    assert "configuration OK" in res.stdout


# -- service managers (injected runner) ------------------------------------

def test_fallback_runtime_systemd_units_point_at_fallback_launcher(tmp_path):
    """No-venv fallback + systemd: units must exec the launcher that was
    actually installed (megacook-runner), not the venv launcher that was
    never created — otherwise install succeeds but every service 203/EXECs."""
    home = tmp_path / "home"
    python = python_without_venv_or_megacook(tmp_path)
    installer, lines = make(tmp_path, python=str(python), facts=facts(init="systemd"))
    assert installer.run_all() == 0
    assert (home / ".local/share/megacook/megacook-runner").exists()
    assert not (home / ".local/share/megacook/venv/bin/megacook").exists()
    units = home / ".config/systemd/user"
    for name in provision.UNITS:
        text = (units / name).read_text()
        assert "venv/bin/megacook" not in text, name
        if name.endswith(".service"):
            assert "%h/.local/share/megacook/megacook-runner" in text, name


def test_systemd_layout_starts_router_autoscaler_and_selfbuild(tmp_path):
    home = tmp_path / "home"
    fake_venv(home)
    site = home / ".local/share/megacook/venv/lib/python3.12/site-packages"
    site.mkdir(parents=True)
    rec = Recorder(purelib=site)
    installer, lines = make(tmp_path, run=rec, which=lambda n: f"/usr/bin/{n}",
                            facts=facts(init="systemd"), no_start=False)
    assert installer.run_all() == 0
    cmds = rec.commands()
    assert "systemctl --user daemon-reload" in cmds
    assert ("systemctl --user enable megacook-router.service megacook-autoscaler.service "
            "megacook-selfbuild.service megacook-backup.timer") in cmds
    assert ("systemctl --user restart megacook-router.service megacook-autoscaler.service "
            "megacook-selfbuild.service") in cmds
    assert "systemctl --user start megacook-backup.timer" in cmds
    unit_dir = home / ".config/systemd/user"
    assert (unit_dir / "megacook-selfbuild.service").is_file()
    assert "Environment=MEGACOOK_DEV_CONFIG=1" in (
        unit_dir / "megacook-selfbuild.service.d/override.conf").read_text()
    assert "loginctl enable-linger tester" in cmds
    # check-config ran through the installed launcher with the dev override
    launcher = str(home / ".local/share/megacook/venv/bin/megacook")
    checks = [c for c in rec.calls if c["args"][0] == launcher]
    assert checks and checks[0]["args"][-1] == "check-config"
    assert checks[0]["env"]["MEGACOOK_DEV_CONFIG"] == "1"
    assert checks[0]["cwd"] == home
    assert any("enabled and started router, autoscaler, selfbuild" in line for line in lines)


def test_systemd_linger_failure_only_warns(tmp_path):
    home = tmp_path / "home"
    fake_venv(home)
    site = home / ".local/share/megacook/venv/lib/site-packages"
    site.mkdir(parents=True)
    rec = Recorder(purelib=site, fail=lambda args: args[0] == "loginctl")
    installer, lines = make(tmp_path, run=rec, which=lambda n: f"/usr/bin/{n}", no_start=False)
    assert installer.run_all() == 0
    assert any("could not enable linger" in line for line in lines)


def test_launchd_layout_writes_and_bootstraps_plists(tmp_path):
    home = tmp_path / "home"
    fake_venv(home)
    site = home / ".local/share/megacook/venv/lib/site-packages"
    site.mkdir(parents=True)
    rec = Recorder(purelib=site)
    mac = facts(init="launchd")
    mac.update({"platform": "Darwin", "flavor": "macos", "arch": "arm64"})
    installer, lines = make(tmp_path, run=rec, which=lambda n: None, facts=mac, no_start=False,
                            uid=501)
    assert installer.run_all() == 0

    agents = home / "Library/LaunchAgents"
    router = plistlib.loads((agents / "com.megacook.router.plist").read_bytes())
    autoscaler = plistlib.loads((agents / "com.megacook.autoscaler.plist").read_bytes())
    assert router["ProgramArguments"] == [
        str(home / ".local/share/megacook/venv/bin/megacook"),
        "--config", str(home / ".config/megacook/config.toml"), "router"]
    assert autoscaler["ProgramArguments"][-1] == "autoscaler"
    assert router["EnvironmentVariables"]["MEGACOOK_DEV_CONFIG"] == "1"
    assert router["EnvironmentVariables"]["HOME"] == str(home)

    cmds = rec.commands()
    assert "launchctl bootstrap gui/501 " + str(agents / "com.megacook.router.plist") in cmds
    assert "launchctl bootstrap gui/501 " + str(agents / "com.megacook.autoscaler.plist") in cmds
    assert not any(c.startswith("systemctl") for c in cmds)
    assert any("bootstrapped router + autoscaler" in line for line in lines)


def test_no_service_manager_prints_manual_start_and_wsl_notes(tmp_path):
    home = tmp_path / "home"
    fake_venv(home)
    site = home / ".local/share/megacook/venv/lib/site-packages"
    site.mkdir(parents=True)
    rec = Recorder(purelib=site)
    installer, lines = make(tmp_path, run=rec, which=lambda n: None,
                            facts=facts(init="none", wsl=True, container=True), no_start=False)
    assert installer.run_all() == 0
    text = "\n".join(lines)
    assert "start by hand" in text
    assert f"MEGACOOK_DEV_CONFIG=1 {home}/.local/share/megacook/venv/bin/megacook" in text
    assert "router" in text and "autoscaler" in text
    assert "/etc/wsl.conf" in text and "wsl --shutdown" in text
    assert not any(c[0] in ("systemctl", "launchctl") for c in rec.args())


def test_system_mode_installs_root_owned_config_via_sudo(tmp_path):
    home = tmp_path / "home"
    fake_venv(home)
    site = home / ".local/share/megacook/venv/lib/site-packages"
    site.mkdir(parents=True)
    rec = Recorder(purelib=site)
    installer, lines = make(tmp_path, run=rec, which=lambda n: f"/usr/bin/{n}",
                            facts=facts(init="systemd"), no_start=False, system_mode=True)
    assert installer.run_all() == 0
    args = rec.args()
    assert ["/usr/bin/sudo", "install", "-d", "-o", "root", "-g", "root", "-m", "755",
            "/etc/megacook"] in args
    install_commands = [a for a in args if a[:2] == ["/usr/bin/sudo", "install"] and "-d" not in a]
    assert len(install_commands) == 1
    assert install_commands[0][-1] == "/etc/megacook/config.toml"
    assert install_commands[0][-2].endswith(".toml")

    units = home / ".config/systemd/user"
    assert "/etc/megacook/config.toml router" in (units / "megacook-router.service").read_text()
    assert not (units / "megacook-router.service.d/override.conf").exists()

    checks = [c for c in rec.calls if c["args"][-1] == "check-config"]
    assert checks and checks[0]["args"][0] == str(home / ".local/share/megacook/venv/bin/megacook")
    assert "MEGACOOK_DEV_CONFIG" not in (checks[0]["env"] or {})
    assert any("root-owned" in line for line in lines)


def test_system_mode_backs_up_an_existing_config_before_overwriting(tmp_path, monkeypatch):
    """--system --force-config must copy the old /etc file aside first (via sudo cp -a)."""
    etc = tmp_path / "etc-megacook"
    etc.mkdir()
    existing = etc / "config.toml"
    previous = "# old system config\nmax_workers = 9\n"
    existing.write_text(previous)
    monkeypatch.setattr(provision, "SYSTEM_CONFIG", str(existing))
    monkeypatch.setattr(provision, "SYSTEM_CONFIG_DIR", str(etc))

    home = tmp_path / "home"
    fake_venv(home)
    site = home / ".local/share/megacook/venv/lib/site-packages"
    site.mkdir(parents=True)

    class CopyingRecorder(Recorder):
        def __call__(self, args, **kwargs):
            result = super().__call__(args, **kwargs)
            if len(args) > 4 and list(args[1:3]) == ["cp", "-a"]:
                shutil.copy2(args[3], args[4])
            return result

    rec = CopyingRecorder(purelib=site)
    installer, lines = make(tmp_path, run=rec, which=lambda n: f"/usr/bin/{n}",
                            facts=facts(init="systemd"), no_start=False,
                            system_mode=True, force_config=True)
    assert installer.run_all() == 0
    cps = [c["args"] for c in rec.calls if c["args"][0:2] == ["/usr/bin/sudo", "cp"]]
    assert len(cps) == 1, rec.commands()
    assert list(cps[0][3:4]) == [str(existing)]
    backup = Path(cps[0][4])
    assert backup.parent == etc and backup.name.startswith("config.toml.bak-"), backup
    assert backup.read_text() == previous
    assert any("backed up the previous config" in line for line in lines)


def test_system_mode_fresh_install_makes_no_backup(tmp_path, monkeypatch):
    etc = tmp_path / "etc-megacook"
    etc.mkdir()
    monkeypatch.setattr(provision, "SYSTEM_CONFIG", str(etc / "config.toml"))
    monkeypatch.setattr(provision, "SYSTEM_CONFIG_DIR", str(etc))

    home = tmp_path / "home"
    fake_venv(home)
    site = home / ".local/share/megacook/venv/lib/site-packages"
    site.mkdir(parents=True)
    rec = Recorder(purelib=site)
    installer, lines = make(tmp_path, run=rec, which=lambda n: f"/usr/bin/{n}",
                            facts=facts(init="systemd"), no_start=False,
                            system_mode=True)
    assert installer.run_all() == 0
    assert not [c for c in rec.calls if c["args"][0:2] == ["/usr/bin/sudo", "cp"]]
    assert not any("backed up" in line for line in lines)


def test_system_mode_without_sudo_fails_with_a_clear_error(tmp_path):
    home = tmp_path / "home"
    fake_venv(home)
    site = home / ".local/share/megacook/venv/lib/site-packages"
    site.mkdir(parents=True)
    rec = Recorder(purelib=site)
    installer, _ = make(tmp_path, run=rec, which=lambda n: None, facts=facts(init="systemd"),
                        no_start=False, system_mode=True)
    with pytest.raises(RuntimeError, match="needs sudo"):
        installer.run_all()


def test_dry_run_writes_nothing(tmp_path):
    installer, lines = make(tmp_path, run=Recorder(), python=sys.executable, dry_run=True)
    assert installer.run_all() == 0
    assert not installer.home.exists()
    text = "\n".join(lines)
    assert "dry run: detection and plan only" in text
    assert "plan:    max_workers=4" in text


def test_check_config_failure_is_reported(tmp_path):
    home = tmp_path / "home"
    fake_venv(home)
    site = home / ".local/share/megacook/venv/lib/site-packages"
    site.mkdir(parents=True)
    rec = Recorder(purelib=site,
                   fail=lambda args: args[-1] == "check-config")
    installer, _ = make(tmp_path, run=rec, which=lambda n: None, facts=facts(init="none"))
    with pytest.raises(RuntimeError, match="check-config failed"):
        installer.run_all()


# -- install.sh itself -----------------------------------------------------

@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.skipif(os.geteuid() == 0,
                    reason="install.sh refuses to run as root by design")
def test_install_sh_dry_run(tmp_path):
    pythons = [p for p in ("python3", "python3.13", "python3.12", "python3.11") if shutil.which(p)]
    assert pythons, "no python3 on PATH for install.sh"
    home = tmp_path / "home"
    home.mkdir()
    env = {"HOME": str(home), "PATH": os.environ["PATH"]}
    res = subprocess.run(["bash", str(REPO / "install.sh"), "--dry-run"],
                         capture_output=True, text=True, env=env, cwd=str(REPO), timeout=120)
    assert res.returncode == 0, res.stderr
    assert "dry run: detection and plan only" in res.stdout
    assert list(home.iterdir()) == []


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.skipif(os.geteuid() == 0,
                    reason="install.sh refuses to run as root by design")
def test_install_sh_help_and_root_refusal(tmp_path):
    res = subprocess.run(["bash", str(REPO / "install.sh"), "--help"],
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0
    assert "--dry-run" in res.stdout and "--system" in res.stdout
    assert "Needs Python 3.11+" in res.stdout
    assert "#!/usr/bin/env bash" not in res.stdout

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "id").write_text("#!/bin/sh\necho 0\n")
    os.chmod(fake_bin / "id", 0o755)
    res = subprocess.run(["bash", str(REPO / "install.sh"), "--dry-run"],
                         capture_output=True, text=True, timeout=60,
                         env={"PATH": f"{fake_bin}:{os.environ['PATH']}", "HOME": str(tmp_path)})
    assert res.returncode == 1
    assert "not root" in res.stderr


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.skipif(os.geteuid() == 0,
                    reason="install.sh refuses to run as root by design")
def test_install_sh_help_follows_the_header_comment_not_a_line_range(tmp_path):
    copy = tmp_path / "install.sh"
    lines = (REPO / "install.sh").read_text(encoding="utf-8").splitlines(keepends=True)
    lines.insert(2, "# extra header line outside the old hardcoded sed range\n")
    copy.write_text("".join(lines), encoding="utf-8")
    os.chmod(copy, 0o755)
    res = subprocess.run(["bash", str(copy), "--help"], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert "extra header line outside the old hardcoded sed range" in res.stdout
    assert "covered by the test suite." in res.stdout
    assert "#!/usr/bin/env bash" not in res.stdout
