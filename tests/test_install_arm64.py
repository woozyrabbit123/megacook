"""aarch64 no-GPU no-key install path: plan + config/units written, no local model."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from megacook import provision

REPO = Path(__file__).resolve().parents[1]


def _read_for(total_mb, arch="aarch64"):
    meminfo = (
        f"MemTotal: {total_mb * 1024} kB\n"
        f"MemAvailable: {total_mb * 512} kB\n"
        "SwapTotal: 0 kB\n"
        "SwapFree: 0 kB\n"
    )
    if arch == "aarch64":
        cpuinfo = (
            "processor\t: 0\n"
            "BogoMIPS\t: 108.00\n"
            "Features\t: fp asimd evtstrm crc32 cpuid\n"
            "CPU implementer\t: 0x41\n"
            "CPU architecture: 8\n"
            "CPU part\t: 0xd0c\n"
            "processor\t: 1\n"
            "processor\t: 2\n"
            "processor\t: 3\n"
        )
        version = "Linux version 6.8.0-generic #1 SMP aarch64\n"
    else:
        cpuinfo = "processor\t: 0\nmodel name\t: Synthetic Test CPU\ncpu cores\t: 1\n"
        version = "Linux version 6.8.0-generic\n"
    mapping = {"/proc/meminfo": meminfo, "/proc/cpuinfo": cpuinfo, "/proc/version": version}
    return lambda path: mapping.get(path)


def test_aarch64_no_gpu_no_keys_install_writes_config_and_units(tmp_path):
    home = tmp_path / "home"
    env = {"HOME": str(home), "USER": "tester", "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    probes = {
        "system": "Linux",
        "machine": "aarch64",
        "logical": 4,
        "read": _read_for(24576, arch="aarch64"),
        "exists": lambda path: path == "/run/systemd/system",
        "which": lambda name: "/usr/bin/" + name if name != "nvidia-smi" else None,
        "run": lambda args, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""),
    }
    lines = []
    installer = provision.Installer(
        src=REPO,
        home=home,
        env=env,
        env_file=str(tmp_path / "missing-env"),
        probes=probes,
        no_start=True,
        out=lines.append,
        python=sys.executable,
    )

    assert installer.run_all() == 0

    # Detection / plan: aarch64, no GPU, no local model, sane worker sizing.
    facts, pl = installer.facts, installer.pl
    assert facts["arch"] == "aarch64"
    assert facts["flavor"] == "linux"
    assert facts["gpu"]["vendor"] is None
    assert facts["gpu"]["count"] == 0
    assert facts["gpu"]["vram_mb"] is None
    assert pl["local_model"]["recommended"] is False
    assert pl["local_model"]["tier"] is None
    assert "no GPU" in pl["local_model"]["note"]

    # 4 logical / 24 GB / no GPU: cpu cap 2, RAM cap large => 2 workers, 512 MB each.
    assert pl["max_workers"] == 2
    assert pl["min_workers"] == 1
    assert pl["worker_mb"] == 512
    assert pl["reserve_mb"] == 3072
    assert pl["caps"]["cpu"] == 2

    # Zero provider keys required: plan is not ready but install still succeeds.
    assert facts["keys"]["present"] == []
    assert pl["providers_ready"] == []
    assert pl["has_ready_provider"] is False

    # Config + units written.
    cfg = home / ".config/megacook/config.toml"
    assert cfg.exists()
    text = cfg.read_text(encoding="utf-8")
    assert "max_workers = 2" in text
    assert "min_workers = 1" in text
    assert "worker_mb = 512" in text
    assert "reserve_mb = 3072" in text

    env_file = home / ".config/megacook/env"
    assert env_file.exists()
    assert (env_file.stat().st_mode & 0o777) == 0o600

    units = home / ".config/systemd/user"
    for name in provision.UNITS:
        assert (units / name).exists(), name
    assert (units / "megacook-router.service.d/override.conf").exists()

    report = home / ".local/state/megacook/resources.json"
    assert report.exists()

    # The installed launcher works (config+layout is runnable) with no keys.
    run_env = {"HOME": str(home), "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
               "MEGACOOK_DEV_CONFIG": "1"}
    res = subprocess.run(
        [str(home / ".local/bin/megacook"), "--config", str(cfg), "check-config"],
        capture_output=True, text=True, env=run_env, cwd="/", timeout=60,
    )
    assert res.returncode == 0, res.stderr
    assert "configuration OK" in res.stdout
