"""Auto-detect sizing across machine classes, through the installer seam.

Each case builds a synthetic Linux host (probe ``read``/``which``/``run``/
``exists`` outputs and ``env`` keys) and drives ``Installer.run_all()`` in
dry-run mode.  Nothing reads the test host, runs a real probe or writes a file.

Expected numbers follow the formula in README.md / INSTALL.md:
    worker_mb = 256 under 4 GB RAM, else 512
    reserve_mb = clamp(round128(RAM * 0.125), 384, 4096)
    max_workers = max(1, min(logical // 2, (RAM - reserve) // worker_mb, 32))
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from megacook import provision

REPO = Path(__file__).resolve().parents[1]
NVIDIA_RTX3060 = "NVIDIA GeForce RTX 3060, 12288\n"
NVIDIA_RTX3090 = "NVIDIA RTX 3090, 24576\n"


def _read_for(total_mb, arch="x86_64"):
    meminfo = (
        f"MemTotal: {total_mb * 1024} kB\n"
        f"MemAvailable: {total_mb * 512} kB\n"
        "SwapTotal: 0 kB\n"
        "SwapFree: 0 kB\n"
    )
    if arch == "aarch64":
        cpuinfo = "Processor\t: AArch64 Processor rev 4 (aarch64)\nprocessor\t: 0\n"
        version = "Linux version 6.1.0-rpi\n"
    else:
        cpuinfo = (
            "processor\t: 0\n"
            "model name\t: Synthetic Test CPU\n"
            "cpu cores\t: 1\n"
        )
        version = "Linux version 6.8.0-generic\n"
    mapping = {"/proc/meminfo": meminfo, "/proc/cpuinfo": cpuinfo, "/proc/version": version}
    return lambda path: mapping.get(path)


def _run_for(gpu_csv):
    def run(args, **kwargs):
        if args and args[0] == "nvidia-smi" and gpu_csv is not None:
            return SimpleNamespace(returncode=0, stdout=gpu_csv, stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    return run


def _which_for(gpu_present):
    def which(name):
        if name == "nvidia-smi":
            return "/usr/bin/nvidia-smi" if gpu_present else None
        return "/usr/bin/" + name

    return which


def detect_plan(tmp_path, *, logical, total_mb, gpu_csv=None, arch="x86_64",
                keys=None, env_file_text=None):
    """Run the installer's detect step for a synthetic Linux machine."""
    env = {"HOME": str(tmp_path / "home"), "USER": "tester"}
    env.update(keys or {})
    env_file = tmp_path / "missing-env"
    if env_file_text is not None:
        env_file.parent.mkdir(parents=True, exist_ok=True)
        env_file.write_text(env_file_text, encoding="utf-8")
    probes = {
        "system": "Linux",
        "machine": arch,
        "logical": logical,
        "read": _read_for(total_mb, arch=arch),
        "exists": lambda path: path == "/run/systemd/system",
        "which": _which_for(gpu_csv is not None),
        "run": _run_for(gpu_csv),
    }
    lines = []
    installer = provision.Installer(
        src=REPO,
        home=tmp_path / "home",
        env=env,
        env_file=str(env_file),
        probes=probes,
        dry_run=True,
        out=lines.append,
    )
    assert installer.run_all() == 0
    return installer, lines


@pytest.mark.parametrize(
    "logical,total_mb,gpu_csv,arch,expected_max,expected_worker,expected_reserve,"
    "expected_cpu_cap,expected_ram_cap,expected_tier,expected_params,expected_vram",
    [
        # Raspberry Pi 3-class: 4 threads, 1 GB RAM, no GPU.
        (4, 1024, None, "aarch64", 2, 256, 384, 2, 2, None, None, None),
        # Laptop: 8 threads, 16 GB, no GPU.
        (8, 16384, None, "x86_64", 4, 512, 2048, 4, 28, None, None, None),
        # Gaming box: laptop plus a 12 GB NVIDIA GPU -> local 8B tier, same workers.
        (8, 16384, NVIDIA_RTX3060, "x86_64", 4, 512, 2048, 4, 28, "medium", 8.0, 12288),
        # Big server: 64 threads, 128 GB, 24 GB GPU -> hard 32-worker cap, local 32B.
        (64, 131072, NVIDIA_RTX3090, "x86_64", 32, 512, 4096, 32, 248, "large", 32.0, 24576),
    ],
    ids=["raspberry-pi", "laptop", "gaming-box", "big-server"],
)
def test_machine_class_worker_counts_and_local_model(
    tmp_path, logical, total_mb, gpu_csv, arch, expected_max, expected_worker,
    expected_reserve, expected_cpu_cap, expected_ram_cap, expected_tier,
    expected_params, expected_vram,
):
    installer, lines = detect_plan(tmp_path, logical=logical, total_mb=total_mb,
                                   gpu_csv=gpu_csv, arch=arch)
    facts, pl = installer.facts, installer.pl

    assert facts["cpu"]["logical"] == logical
    assert facts["memory"]["effective_total_mb"] == total_mb
    assert facts["gpu"]["vram_mb"] == expected_vram
    assert pl["max_workers"] == expected_max
    assert pl["min_workers"] == 1
    assert pl["worker_mb"] == expected_worker
    assert pl["reserve_mb"] == expected_reserve
    assert pl["caps"] == {"cpu": expected_cpu_cap, "ram": expected_ram_cap}
    assert pl["max_workers"] <= 32

    lm = pl["local_model"]
    assert lm["tier"] == expected_tier
    assert lm["max_params_b"] == expected_params
    assert lm["recommended"] is (expected_tier is not None)
    if expected_tier is None:
        assert "no GPU" in lm["note"] or "under 4 GB" in lm["note"]

    report = "\n".join(lines)
    assert f"max_workers={expected_max}" in report
    assert f"worker_mb={expected_worker}" in report
    assert f"reserve_mb={expected_reserve}" in report
    # No keys in any of these cases: the plan says so and is not routing-ready.
    assert pl["providers_ready"] == [] and pl["has_ready_provider"] is False
    assert any("no default provider has a key" in n for n in pl["notes"])


def test_tiny_raspberry_pi_at_512mb_holds_at_one_worker_with_note(tmp_path):
    installer, _ = detect_plan(tmp_path, logical=2, total_mb=512, arch="aarch64")
    pl = installer.pl
    assert pl["worker_mb"] == 256
    assert pl["reserve_mb"] == 384
    assert pl["caps"]["ram"] == 0
    assert pl["max_workers"] == 1
    assert pl["local_model"]["tier"] is None
    assert any("below reserve" in n for n in pl["notes"])


def test_keys_present_vs_absent_change_the_plan_without_touching_worker_counts(tmp_path):
    absent, _ = detect_plan(tmp_path / "absent", logical=8, total_mb=16384)
    present, lines = detect_plan(
        tmp_path / "present", logical=8, total_mb=16384,
        keys={"OPENROUTER_API_KEY": "dummy-secret-value"},
    )

    assert absent.pl["providers_ready"] == [] and absent.pl["has_ready_provider"] is False
    assert present.pl["providers_ready"] == ["openrouter"] and present.pl["has_ready_provider"] is True
    assert any("no default provider has a key" in n for n in absent.pl["notes"])
    assert any("provider keys ready: openrouter" in n for n in present.pl["notes"])
    assert absent.pl != present.pl

    # Keys gate readiness/routing; hardware worker counts and local-model tiers are unchanged.
    for key in ("max_workers", "min_workers", "worker_mb", "reserve_mb", "caps", "local_model"):
        assert absent.pl[key] == present.pl[key]

    report = "\n".join(lines)
    assert "ready: openrouter" in report
    assert "dummy-secret-value" not in report
    assert "dummy-secret-value" not in json.dumps({"facts": present.facts, "plan": present.pl})


def test_keys_from_env_file_change_plan_and_partial_key_does_not(tmp_path):
    partial, partial_lines = detect_plan(
        tmp_path / "partial", logical=8, total_mb=16384,
        env_file_text="CLOUDFLARE_API_TOKEN=partial-secret\n",
    )
    # Cloudflare needs both token and account id: a lone token leaves it waiting.
    assert partial.pl["providers_ready"] == []
    assert partial.pl["has_ready_provider"] is False
    assert "cloudflare" in partial.facts["keys"]["waiting_providers"]
    assert any("no default provider has a key" in n for n in partial.pl["notes"])

    complete, lines = detect_plan(
        tmp_path / "complete", logical=8, total_mb=16384,
        env_file_text="GEMINI_API_KEY=file-secret-value\n",
    )
    assert complete.pl["providers_ready"] == ["gemini"]
    assert complete.pl["has_ready_provider"] is True
    assert any("provider keys ready: gemini" in n for n in complete.pl["notes"])
    assert complete.pl != partial.pl
    for hidden in ("partial-secret", "file-secret-value"):
        assert hidden not in "\n".join(partial_lines + lines)
        assert hidden not in json.dumps({"facts": complete.facts, "plan": complete.pl})
        assert hidden not in json.dumps({"facts": partial.facts, "plan": partial.pl})
