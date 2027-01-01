"""Planted symlinks must not redirect installer writes/chmods (issue #382).

Every installer-owned path is lstat-checked before it is written, chmodded
or executed: a pre-planted symlink is refused (RuntimeError) and the victim
file/dir it points at keeps its exact content and mode.  The two legitimate
links keep working: ``~/.local/bin/megacook`` -> launcher, and a real venv's
``bin/python`` -> system python.
"""
import os
import sys
from pathlib import Path

import pytest

from megacook import provision

REPO = Path(__file__).resolve().parents[1]


def facts(init="systemd"):
    return {
        "platform": "Linux", "arch": "x86_64", "flavor": "linux", "init": init,
        "container": False, "wsl": False,
        "cpu": {"logical": 8, "physical": 4, "model": "Test CPU"},
        "memory": {"total_mb": 16384, "available_mb": 8000, "swap_total_mb": 0,
                   "cgroup_limit_mb": None, "effective_total_mb": 16384},
        "gpu": {"vendor": None, "name": None, "count": 0, "vram_mb": None,
                "vram_source": None},
        "keys": {"present": [], "ready_providers": [], "waiting_providers": []},
    }


class Recorder:
    def __init__(self, purelib=None, fail=None):
        self.calls = []
        self.purelib = purelib
        self.fail = fail or (lambda args: False)

    def __call__(self, args, **kwargs):
        self.calls.append(list(args))
        if self.fail(args):
            return provision.Result(1, "", "injected failure")
        if len(args) > 2 and args[1] == "-c" and self.purelib is not None:
            return provision.Result(0, str(self.purelib), "")
        return provision.Result(0, "configuration OK", "")


def make(tmp_path, **kw):
    home = tmp_path / "home"
    env = {"HOME": str(home), "USER": "tester",
           "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    defaults = dict(src=REPO, home=home, env=env, facts=facts(), no_start=True,
                    out=lambda line: None, run=Recorder())
    defaults.update(kw)
    return provision.Installer(**defaults)


def victim(tmp_path, name="victim", mode=0o640):
    path = tmp_path / name
    path.write_text("VICTIM\n", encoding="utf-8")
    os.chmod(path, mode)
    return path


def assert_unchanged(path, mode=0o640):
    assert path.read_text(encoding="utf-8") == "VICTIM\n"
    assert path.stat().st_mode & 0o777 == mode


def plant(link: Path, target: Path):
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)


def fake_venv(home: Path):
    python = home / ".local/share/megacook/venv/bin/python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(python, 0o755)
    site = home / ".local/share/megacook/venv/lib/site-packages"
    site.mkdir(parents=True, exist_ok=True)
    return site


# -- directories -----------------------------------------------------------

@pytest.mark.parametrize("rel", [".config/megacook", ".local/state/megacook",
                                 ".local/share/megacook", ".local/bin"])
def test_step_dirs_refuses_symlinked_installer_dir(tmp_path, rel):
    home = tmp_path / "home"
    target = tmp_path / "victim-dir"
    target.mkdir()
    os.chmod(target, 0o755)
    plant(home / rel, target)
    installer = make(tmp_path)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_dirs()
    assert target.stat().st_mode & 0o777 == 0o755
    assert list(target.iterdir()) == []


# -- env / config / report -------------------------------------------------

def test_env_file_symlink_refused_victim_unchanged(tmp_path):
    installer = make(tmp_path)
    installer.step_dirs()
    target = victim(tmp_path)
    plant(installer.home / ".config/megacook/env", target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_env_file()
    assert_unchanged(target)


def test_dangling_env_symlink_refused_target_not_created(tmp_path):
    installer = make(tmp_path)
    installer.step_dirs()
    target = tmp_path / "not-there-yet"
    plant(installer.home / ".config/megacook/env", target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_env_file()
    assert not target.exists()


@pytest.mark.parametrize("force", [False, True])
def test_config_symlink_refused_victim_unchanged(tmp_path, force):
    installer = make(tmp_path, force_config=force)
    installer.step_detect()
    installer.step_dirs()
    target = victim(tmp_path)
    plant(installer.home / ".config/megacook/config.toml", target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_config()
    assert_unchanged(target)


def test_config_backup_symlink_refused_victim_and_config_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(provision.Installer, "_backup_stamp",
                        staticmethod(lambda: "20000101T000000Z"))
    installer = make(tmp_path, force_config=True)
    installer.step_detect()
    installer.step_dirs()
    cfg = installer.home / ".config/megacook/config.toml"
    cfg.write_text("# previous config\n", encoding="utf-8")
    target = victim(tmp_path)
    plant(cfg.with_name("config.toml.bak-20000101T000000Z"), target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_config()
    assert_unchanged(target)
    assert cfg.read_text(encoding="utf-8") == "# previous config\n"


def test_report_symlink_refused_before_config_written(tmp_path):
    installer = make(tmp_path)
    installer.step_detect()
    installer.step_dirs()
    target = victim(tmp_path)
    plant(installer.home / ".local/state/megacook/resources.json", target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_config()
    assert_unchanged(target)
    assert not (installer.home / ".config/megacook/config.toml").exists()


def test_system_config_symlink_refused_no_sudo_run(tmp_path, monkeypatch):
    target = victim(tmp_path)
    link = tmp_path / "etc-config.toml"
    link.symlink_to(target)
    monkeypatch.setattr(provision, "SYSTEM_CONFIG", str(link))
    monkeypatch.setattr(provision, "SYSTEM_CONFIG_DIR", str(tmp_path))
    rec = Recorder()
    installer = make(tmp_path, run=rec, system_mode=True, force_config=True,
                     which=lambda name: "/usr/bin/sudo")
    installer.step_detect()
    installer.step_dirs()
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_config()
    assert_unchanged(target)
    assert not [c for c in rec.calls if c and c[0] == "/usr/bin/sudo"]


# -- runtime ---------------------------------------------------------------

def test_uninstall_copy_symlink_refused_victim_unchanged(tmp_path):
    home = tmp_path / "home"
    site = fake_venv(home)
    installer = make(tmp_path, run=Recorder(purelib=site))
    installer.step_dirs()
    target = victim(tmp_path)
    plant(home / ".local/share/megacook/uninstall.sh", target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_runtime()
    assert_unchanged(target)


def test_venv_launcher_symlink_refused_victim_unchanged(tmp_path):
    home = tmp_path / "home"
    site = fake_venv(home)
    installer = make(tmp_path, run=Recorder(purelib=site))
    installer.step_dirs()
    target = victim(tmp_path)
    plant(home / ".local/share/megacook/venv/bin/megacook", target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_runtime()
    assert_unchanged(target)


def test_venv_python_symlink_to_arbitrary_executable_refused_not_run(tmp_path):
    home = tmp_path / "home"
    evil = victim(tmp_path, "evil", mode=0o755)
    plant(home / ".local/share/megacook/venv/bin/python", evil)
    site = home / ".local/share/megacook/venv/lib/site-packages"
    site.mkdir(parents=True)
    rec = Recorder(purelib=site)
    installer = make(tmp_path, run=rec)
    installer.step_dirs()
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_runtime()
    assert_unchanged(evil, mode=0o755)
    assert not [c for c in rec.calls
                if c and "venv/bin/python" in c[0]]


@pytest.mark.parametrize("rel", [".local/share/megacook/venv",
                                 ".local/share/megacook/venv/bin"])
def test_venv_dir_symlink_refused(tmp_path, rel):
    home = tmp_path / "home"
    target = tmp_path / "victim-dir"
    target.mkdir()
    plant(home / rel, target)
    installer = make(tmp_path)
    installer.step_dirs()
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_runtime()
    assert list(target.iterdir()) == []


def test_site_packages_symlink_refused_victim_dir_untouched(tmp_path):
    home = tmp_path / "home"
    fake_venv(home)
    target = tmp_path / "victim-dir"
    target.mkdir()
    site_link = home / ".local/share/megacook/venv/lib/site-packages-link"
    site_link.parent.mkdir(parents=True, exist_ok=True)
    site_link.symlink_to(target, target_is_directory=True)
    installer = make(tmp_path, run=Recorder(purelib=site_link))
    installer.step_dirs()
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_runtime()
    assert list(target.iterdir()) == []


def test_venv_lib_symlink_refused_package_not_copied_outside(tmp_path):
    home = tmp_path / "home"
    fake_venv(home)
    venv = home / ".local/share/megacook/venv"
    target = tmp_path / "victim-dir"
    (target / "site-packages").mkdir(parents=True)
    # Replace the real lib dir with a link; purelib resolves through it.
    import shutil
    shutil.rmtree(venv / "lib")
    (venv / "lib").symlink_to(target, target_is_directory=True)
    installer = make(tmp_path, run=Recorder(purelib=venv / "lib/site-packages"))
    installer.step_dirs()
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_runtime()
    assert list((target / "site-packages").iterdir()) == []


def test_relative_purelib_refused(tmp_path, monkeypatch):
    home = tmp_path / "home"
    fake_venv(home)
    monkeypatch.chdir(tmp_path)
    installer = make(tmp_path, run=Recorder(purelib=Path("relative/site")))
    installer.step_dirs()
    with pytest.raises(RuntimeError, match="purelib"):
        installer.step_runtime()
    assert not (tmp_path / "relative").exists()


def no_venv_recorder():
    return Recorder(fail=lambda args: len(args) > 2 and args[1:3] == ["-m", "venv"])


@pytest.mark.parametrize("rel", [".local/share/megacook/lib/run_megacook.py",
                                 ".local/share/megacook/megacook-runner"])
def test_fallback_runner_and_launcher_symlinks_refused(tmp_path, rel):
    home = tmp_path / "home"
    installer = make(tmp_path, run=no_venv_recorder())
    installer.step_dirs()
    target = victim(tmp_path)
    plant(home / rel, target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_runtime()
    assert_unchanged(target)


def test_fallback_lib_dir_symlink_refused(tmp_path):
    home = tmp_path / "home"
    target = tmp_path / "victim-dir"
    target.mkdir()
    plant(home / ".local/share/megacook/lib", target)
    installer = make(tmp_path, run=no_venv_recorder())
    installer.step_dirs()
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_runtime()
    assert list(target.iterdir()) == []


def test_legit_venv_python_symlink_still_installs(tmp_path):
    """A real venv: pyvenv.cfg plus bin/python -> the system python."""
    home = tmp_path / "home"
    venv = home / ".local/share/megacook/venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (venv / "bin/python").symlink_to(sys.executable)
    site = venv / "lib/site-packages"
    site.mkdir(parents=True)
    installer = make(tmp_path, run=Recorder(purelib=site))
    installer.step_dirs()
    installer.step_runtime()
    launcher = venv / "bin/megacook"
    assert launcher.read_text(encoding="utf-8").startswith(
        f"#!{venv / 'bin/python'} -I")
    assert (site / "megacook/__init__.py").exists()


def test_legit_local_bin_link_preserved(tmp_path):
    home = tmp_path / "home"
    site = fake_venv(home)
    launcher = home / ".local/share/megacook/venv/bin/megacook"
    plant(home / ".local/bin/megacook", launcher)
    installer = make(tmp_path, run=Recorder(purelib=site))
    installer.step_dirs()
    installer.step_runtime()
    link = home / ".local/bin/megacook"
    assert link.is_symlink() and os.readlink(link) == str(launcher)
    assert launcher.exists()


# -- copy_package ----------------------------------------------------------

def test_copy_package_does_not_chmod_through_symlinked_files(tmp_path):
    site = tmp_path / "site"
    pkg = site / "megacook"
    pkg.mkdir(parents=True)
    target = victim(tmp_path)
    (pkg / "x.py").symlink_to(target)
    src = tmp_path / "srcpkg"
    src.mkdir()
    (src / "mod.py").write_text("x = 1\n", encoding="utf-8")
    provision.copy_package(src, site)
    assert_unchanged(target)
    assert (site / "megacook/mod.py").exists()
    assert not (site / "megacook/x.py").exists()


@pytest.mark.parametrize("name", ["megacook.new", "megacook"])
def test_copy_package_refuses_symlinked_package_dir(tmp_path, name):
    site = tmp_path / "site"
    site.mkdir()
    target = tmp_path / "victim-dir"
    target.mkdir()
    (target / "keep.txt").write_text("VICTIM\n", encoding="utf-8")
    (site / name).symlink_to(target, target_is_directory=True)
    src = tmp_path / "srcpkg"
    src.mkdir()
    (src / "mod.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="symlink"):
        provision.copy_package(src, site)
    assert (target / "keep.txt").read_text(encoding="utf-8") == "VICTIM\n"


# -- services --------------------------------------------------------------

def test_unit_file_symlink_refused_no_units_written(tmp_path):
    installer = make(tmp_path)
    installer.launcher = installer.home / ".local/share/megacook/venv/bin/megacook"
    target = victim(tmp_path)
    plant(installer.home / ".config/systemd/user/megacook-router.service", target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_services()
    assert_unchanged(target)
    units = installer.home / ".config/systemd/user"
    assert [p.name for p in units.iterdir()] == ["megacook-router.service"]


def test_units_dir_symlink_refused(tmp_path):
    installer = make(tmp_path)
    installer.launcher = installer.home / ".local/share/megacook/venv/bin/megacook"
    target = tmp_path / "victim-dir"
    target.mkdir()
    plant(installer.home / ".config/systemd/user", target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_services()
    assert list(target.iterdir()) == []


@pytest.mark.parametrize("rel", ["megacook-router.service.d",
                                 "megacook-router.service.d/override.conf"])
def test_dropin_symlink_refused_no_units_written(tmp_path, rel):
    installer = make(tmp_path)
    installer.launcher = installer.home / ".local/share/megacook/venv/bin/megacook"
    units = installer.home / ".config/systemd/user"
    if rel.endswith(".d"):
        target = tmp_path / "victim-dir"
        target.mkdir()
        plant(units / rel, target)
    else:
        target = victim(tmp_path)
        plant(units / rel, target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_services()
    if rel.endswith(".d"):
        assert list(target.iterdir()) == []
    else:
        assert_unchanged(target)
    assert not (units / "megacook-router.service").exists()


def test_launchd_plist_symlink_refused_victim_unchanged(tmp_path):
    installer = make(tmp_path, facts=facts(init="launchd"))
    installer.launcher = installer.home / ".local/share/megacook/venv/bin/megacook"
    installer.config_path = installer.home / ".config/megacook/config.toml"
    target = victim(tmp_path)
    plant(installer.home / "Library/LaunchAgents/com.megacook.router.plist", target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_services()
    assert_unchanged(target)


def test_launchd_agents_dir_symlink_refused(tmp_path):
    installer = make(tmp_path, facts=facts(init="launchd"))
    installer.launcher = installer.home / ".local/share/megacook/venv/bin/megacook"
    installer.config_path = installer.home / ".config/megacook/config.toml"
    target = tmp_path / "victim-dir"
    target.mkdir()
    plant(installer.home / "Library/LaunchAgents", target)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.step_services()
    assert list(target.iterdir()) == []


# -- normal install still works --------------------------------------------

def test_normal_install_still_succeeds(tmp_path):
    home = tmp_path / "home"
    site = fake_venv(home)
    installer = make(tmp_path, run=Recorder(purelib=site))
    assert installer.run_all() == 0
    assert (home / ".config/megacook/config.toml").exists()
    assert (home / ".config/systemd/user/megacook-router.service").exists()
    link = home / ".local/bin/megacook"
    assert link.is_symlink()
    assert os.readlink(link) == str(
        home / ".local/share/megacook/venv/bin/megacook")
