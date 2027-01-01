"""Behavioural coverage for megacook.provision edge paths."""
import os
import plistlib
import pytest

from megacook import provision, resources

REPO = __import__("pathlib").Path(__file__).resolve().parents[1]


def facts(init="systemd"):
    return {
        "platform": "Linux", "arch": "x86_64", "flavor": "linux", "init": init,
        "container": False, "wsl": False,
        "cpu": {"logical": 8, "physical": 4, "model": "Test CPU"},
        "memory": {"total_mb": 16384, "available_mb": 8000, "swap_total_mb": 0,
                   "cgroup_limit_mb": None, "effective_total_mb": 16384},
        "gpu": {"vendor": None, "name": None, "count": 0, "vram_mb": None,
                "vram_source": None},
        "keys": {"present": [], "ready_providers": [], "waiting_providers": ["openrouter"]},
    }


class Result:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class Recorder:
    def __init__(self, purelib=None, fail=None):
        self.calls = []
        self.purelib = purelib
        self.fail = fail or (lambda args: False)

    def __call__(self, args, **kwargs):
        self.calls.append({"args": list(args), "env": kwargs.get("env")})
        if self.fail(args):
            return Result(1, "", "injected failure")
        if len(args) > 2 and args[1] == "-c" and self.purelib is not None:
            return Result(0, str(self.purelib), "")
        if args[0] == "systemctl" and "show-environment" in args:
            return Result(0, "", "")
        return Result(0, "configuration OK", "")

    def commands(self):
        return [" ".join(c["args"]) for c in self.calls]


def fake_venv(home):
    python = home / ".local/share/megacook/venv/bin/python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("#!/bin/sh\nexit 0\n")
    os.chmod(python, 0o755)
    return python


def make(tmp_path, **kw):
    lines = []
    home = tmp_path / "home"
    env = {"HOME": str(home), "USER": "tester",
           "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    defaults = dict(src=REPO, home=home, env=env, facts=facts(), no_start=True,
                    out=lines.append, platform_info=None)
    defaults.update(kw)
    return provision.Installer(**defaults), lines


def test_relax_permissions_ignores_file_chmod_errors(tmp_path, monkeypatch):
    root = tmp_path / "pkg"
    root.mkdir()
    bad = root / "locked.py"
    bad.write_text("x = 1\n")
    good = root / "ok.py"
    good.write_text("y = 2\n")
    real_chmod = os.chmod
    seen = []

    def flaky(path, mode):
        seen.append(str(path))
        if str(path).endswith("locked.py"):
            raise OSError("permission denied")
        return real_chmod(path, mode)

    monkeypatch.setattr(provision.os, "chmod", flaky)
    provision._relax_permissions(root)
    assert str(bad) in seen and str(good) in seen
    assert str(root) in seen


def test_copy_package_replaces_stale_new_directory(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "mod.py").write_text("x = 1\n")
    site = tmp_path / "site"
    stale = site / "megacook.new"
    stale.mkdir(parents=True)
    (stale / "stale.py").write_text("old\n")
    provision.copy_package(src, site)
    assert (site / "megacook/mod.py").exists()
    assert not stale.exists()
    assert not (site / "megacook/stale.py").exists()


def test_run_failure_reports_last_detail_line(tmp_path):
    installer, _ = make(tmp_path, run=lambda args, **kw: Result(2, "out", "first\nlast detail"))
    with pytest.raises(RuntimeError, match="command failed \\(2\\): boom — last detail"):
        installer.run(["boom"])
    # check=False returns the failing result without raising.
    res = installer.run(["boom2"], check=False)
    assert res.returncode == 2


def test_run_failure_without_detail_has_no_dash(tmp_path):
    installer, _ = make(tmp_path, run=lambda args, **kw: Result(3, "", ""))
    with pytest.raises(RuntimeError, match="command failed \\(3\\): silent$"):
        installer.run(["silent"])


def test_detect_merges_platform_info_and_probes(tmp_path, monkeypatch):
    captured = {}

    def fake_detect(**kwargs):
        captured.update(kwargs)
        return facts()

    monkeypatch.setattr(provision.resources, "detect", fake_detect)
    installer, lines = make(tmp_path, facts=None,
                            platform_info={"system": "Linux", "machine": "x86_64"},
                            probes={"logical": 4})
    plan = installer.step_detect()
    assert installer.facts["cpu"]["logical"] == 8
    assert plan == resources.plan(facts())
    assert captured["system"] == "Linux"
    assert captured["machine"] == "x86_64"
    assert captured["logical"] == 4
    assert captured["env"] is installer.env
    assert callable(captured["which"]) and callable(captured["run"])
    assert any("max_workers=" in line for line in lines)


def test_link_launcher_keeps_existing_file_and_other_symlink(tmp_path):
    installer, lines = make(tmp_path)
    launcher = installer.share / "real-launcher"
    launcher.parent.mkdir(parents=True, exist_ok=True)
    launcher.write_text("#!/bin/sh\n")
    installer.bin_dir.mkdir(parents=True, exist_ok=True)
    installer.bin.write_text("user script\n")
    installer._link_launcher(launcher)
    assert installer.bin.read_text() == "user script\n"
    assert any("exists and was left alone" in line for line in lines)

    # A symlink pointing somewhere else is also left alone.
    other = tmp_path / "elsewhere"
    other.write_text("#!/bin/sh\n")
    installer.bin.unlink()
    installer.bin.symlink_to(other)
    lines.clear()
    installer._link_launcher(launcher)
    assert installer.bin.resolve() == other.resolve()
    assert any("exists and was left alone" in line for line in lines)

    # A symlink already pointing at our launcher is left in place silently.
    installer.bin.unlink()
    installer.bin.symlink_to(launcher)
    lines.clear()
    installer._link_launcher(launcher)
    assert installer.bin.resolve() == launcher.resolve()
    assert lines == []


def test_launchd_no_start_writes_plists_without_bootstrapping(tmp_path):
    home = tmp_path / "home"
    fake_venv(home)
    site = home / ".local/share/megacook/venv/lib/site-packages"
    site.mkdir(parents=True)
    rec = Recorder(purelib=site)
    mac = facts(init="launchd")
    mac.update({"platform": "Darwin", "flavor": "macos", "arch": "arm64"})
    installer, lines = make(tmp_path, run=rec, which=lambda n: None, facts=mac,
                            no_start=True, uid=501)
    assert installer.run_all() == 0
    agents = home / "Library/LaunchAgents"
    assert (agents / "com.megacook.router.plist").exists()
    plist = plistlib.loads((agents / "com.megacook.autoscaler.plist").read_bytes())
    assert plist["Label"] == "com.megacook.autoscaler"
    assert any("launchd: --no-start given" in line for line in lines)
    assert not any(c["args"][0] == "launchctl" for c in rec.calls)


def test_system_mode_keeps_existing_config_without_force(tmp_path, monkeypatch):
    etc = tmp_path / "etc-megacook"
    etc.mkdir()
    existing = etc / "config.toml"
    existing.write_text("# keep me\nmax_workers = 3\n")
    monkeypatch.setattr(provision, "SYSTEM_CONFIG", str(existing))
    monkeypatch.setattr(provision, "SYSTEM_CONFIG_DIR", str(etc))
    home = tmp_path / "home"
    fake_venv(home)
    site = home / ".local/share/megacook/venv/lib/site-packages"
    site.mkdir(parents=True)
    rec = Recorder(purelib=site)
    installer, lines = make(tmp_path, run=rec, which=lambda n: f"/usr/bin/{n}",
                            facts=facts(), no_start=True, system_mode=True)
    installer.pl = resources.plan(facts())
    installer.step_config()
    assert existing.read_text() == "# keep me\nmax_workers = 3\n"
    assert installer.config_path == existing
    assert any("kept existing" in line for line in lines)
    assert (installer.state / "resources.json").exists()
    assert not any(a[0].endswith("sudo") and "install" in a for a in
                   [c["args"] for c in rec.calls])


def test_build_parser_parses_all_flags():
    parser = provision.build_parser()
    args = parser.parse_args(["--src", "/tmp/src", "--dry-run", "--no-start",
                              "--system", "--force-config", "--env-file", "/tmp/env"])
    assert args.src == "/tmp/src"
    assert args.dry_run is True
    assert args.no_start is True
    assert args.system_mode is True
    assert args.force_config is True
    assert args.env_file == "/tmp/env"
    defaults = parser.parse_args([])
    assert defaults.dry_run is False and defaults.system_mode is False


def test_main_returns_zero_and_passes_flags(tmp_path, monkeypatch):
    seen = {}

    class FakeInstaller:
        def __init__(self, src, **kwargs):
            seen["src"] = src
            seen.update(kwargs)

        def run_all(self):
            return 0

    monkeypatch.setattr(provision, "Installer", FakeInstaller)
    assert provision.main(["--src", "/tmp/src", "--dry-run", "--no-start",
                           "--system", "--force-config", "--env-file", "/tmp/env"]) == 0
    assert seen["src"] == "/tmp/src"
    assert seen["dry_run"] is True and seen["no_start"] is True
    assert seen["system_mode"] is True and seen["force_config"] is True
    assert seen["env_file"] == "/tmp/env"


def test_main_reports_failure_and_returns_one(monkeypatch, capsys):
    class FailingInstaller:
        def __init__(self, *args, **kwargs):
            pass

        def run_all(self):
            raise RuntimeError("boom happened")

    monkeypatch.setattr(provision, "Installer", FailingInstaller)
    assert provision.main(["--dry-run"]) == 1
    err = capsys.readouterr().err
    assert "install failed: boom happened" in err

    class OSErrorInstaller(FailingInstaller):
        def run_all(self):
            raise OSError("disk full")

    monkeypatch.setattr(provision, "Installer", OSErrorInstaller)
    assert provision.main(["--dry-run"]) == 1
    assert "disk full" in capsys.readouterr().err
