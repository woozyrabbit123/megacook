"""Behavioural coverage for resource probing, planning and config editing."""
from __future__ import annotations

import os
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

from megacook import config as config_mod
from megacook import resources

MEMINFO = """\
MemTotal:       16316328 kB
MemFree:         2000000 kB
MemAvailable:    9135260 kB
SwapTotal:       4194300 kB
SwapFree:        3940000 kB
"""

CPUINFO = """\
processor\t: 0
model name\t: Test CPU
cpu cores\t: 4
"""

VM_STAT = """\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               10000.
Pages active:                            200000.
Pages inactive:                          120000.
Pages speculative:                         5000.
Pages wired down:                         60000.
Pages purgeable:                           2000.
"""


def fake_read(mapping):
    return lambda path: mapping.get(path)


def fake_run(responses):
    def run(args, **kwargs):
        key = " ".join(args)
        out = responses.get(key, "")
        if isinstance(out, tuple):
            rc, out = out
        else:
            rc = 0
        return SimpleNamespace(returncode=rc, stdout=out, stderr="")

    return run


def facts_for(total_mb=16384, logical=8, gpu=None, cgroup=None):
    eff = min(total_mb, cgroup) if cgroup else total_mb
    return {
        "platform": "Linux", "arch": "x86_64", "flavor": "linux", "init": "systemd",
        "container": bool(cgroup), "wsl": False,
        "cpu": {"logical": logical, "physical": None, "model": None},
        "memory": {"total_mb": total_mb, "available_mb": total_mb // 2,
                   "swap_total_mb": 0, "cgroup_limit_mb": cgroup,
                   "effective_total_mb": eff},
        "gpu": gpu or {"vendor": None, "name": None, "count": 0, "vram_mb": None,
                       "vram_source": None},
        "keys": {"present": [], "ready_providers": [], "waiting_providers": ["openrouter"]},
    }


# -- read helpers ------------------------------------------------------------

def test_read_text_returns_text_and_none_on_missing_or_directory(tmp_path):
    good = tmp_path / "note.txt"
    good.write_text("hello\n", encoding="utf-8")
    assert resources.read_text(good) == "hello\n"
    assert resources.read_text(tmp_path / "missing.txt") is None
    # A directory raises IsADirectoryError, an OSError subclass: treated as unreadable.
    assert resources.read_text(tmp_path) is None


def test_exists_helper(tmp_path):
    assert resources._exists(tmp_path) is True
    assert resources._exists(tmp_path / "absent") is False


# -- parsing -----------------------------------------------------------------

def test_parse_meminfo_skips_malformed_lines_and_defaults_missing_fields():
    text = """\
MemTotal: 1024 kB
MemFree:
NoColonHere
MemAvailable: garbage kB
SwapTotal: 2048 kB
"""
    mem = resources.parse_meminfo(text)
    assert mem == {"total_mb": 1.0, "available_mb": 0.0,
                   "swap_total_mb": 2.0, "swap_free_mb": 0.0}


def test_parse_cpuinfo_ignores_unparseable_core_count():
    cpu = resources.parse_cpuinfo("model name : Test CPU\ncpu cores : lots\n")
    assert cpu == {"physical": None, "model": "Test CPU"}


# -- gpu probes --------------------------------------------------------------

def test_probe_nvidia_handles_subprocess_error_and_unparseable_vram():
    def boom(*args, **kwargs):
        raise OSError("nvidia-smi unavailable")

    assert resources.probe_nvidia(which=lambda name: "/usr/bin/nvidia-smi", run=boom) == []

    run = fake_run({"nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits":
                    "NVIDIA Test, N/A\n"})
    gpus = resources.probe_nvidia(which=lambda name: "/usr/bin/nvidia-smi", run=run)
    assert gpus == [{"vendor": "nvidia", "name": "NVIDIA Test",
                     "vram_mb": None, "vram_source": "dedicated"}]


def test_probe_nvidia_handles_timeout():
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=10)

    assert resources.probe_nvidia(which=lambda name: "/usr/bin/nvidia-smi", run=timeout) == []


def test_probe_apple_handles_subprocess_error_and_nonzero_exit():
    def boom(*args, **kwargs):
        raise OSError("sysctl failed")

    assert resources.probe_apple("arm64", run=boom) == []

    failed = fake_run({"sysctl -n machdep.cpu.brand_string": (1, "Apple M2\n")})
    assert resources.probe_apple("arm64", run=failed) == []


def test_probe_gpu_uses_known_vram_from_another_device(monkeypatch):
    gpus = [
        {"vendor": "nvidia", "name": "First", "vram_mb": None, "vram_source": "dedicated"},
        {"vendor": "nvidia", "name": "Second", "vram_mb": 8192, "vram_source": "dedicated"},
    ]
    monkeypatch.setattr(resources, "probe_nvidia", lambda **kwargs: gpus)
    gpu = resources.probe_gpu("Linux", "x86_64")
    assert gpu["vendor"] == "nvidia" and gpu["name"] == "First"
    assert gpu["count"] == 2 and gpu["vram_mb"] == 8192

    unknown = [dict(g, vram_mb=None) for g in gpus]
    monkeypatch.setattr(resources, "probe_nvidia", lambda **kwargs: unknown)
    gpu = resources.probe_gpu("Linux", "x86_64")
    assert gpu["vram_mb"] is None


# -- keys and detect ---------------------------------------------------------

def test_detect_keys_falls_back_to_env_when_env_file_errors(monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("env file unreadable")

    monkeypatch.setattr(config_mod, "env_with_file", boom)
    keys = resources.detect_keys(env={"OPENROUTER_API_KEY": "dummy"}, env_file="/ignored")
    assert keys["present"] == ["OPENROUTER_API_KEY"]
    assert keys["ready_providers"] == ["openrouter"]
    assert "dummy" not in repr(keys)


def test_detect_keys_skips_provider_without_configured_key_vars(tmp_path, monkeypatch):
    template = tmp_path / "template.toml"
    template.write_text(
        "[providers.nokey]\nenabled = true\n\n"
        "[providers.openrouter]\nenabled = true\napi_key_env = \"OPENROUTER_API_KEY\"\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config_mod, "DEFAULT_TEMPLATE", template)
    keys = resources.detect_keys(env={"OPENROUTER_API_KEY": "dummy"},
                                 env_file=str(tmp_path / "missing"))
    assert keys["ready_providers"] == ["openrouter"]
    assert "nokey" not in keys["ready_providers"] + keys["waiting_providers"]


def test_detect_logical_cpu_falls_back_when_affinity_unavailable(monkeypatch):
    mapping = {
        "/proc/meminfo": MEMINFO,
        "/proc/cpuinfo": CPUINFO,
        "/proc/version": "Linux version 6.8.0-generic\n",
    }

    def unavailable(*args, **kwargs):
        raise OSError("affinity not supported")

    monkeypatch.setattr(resources.os, "sched_getaffinity", unavailable)
    monkeypatch.setattr(resources.os, "cpu_count", lambda: 7)
    facts = resources.detect(env={}, system="Linux", machine="x86_64", logical=None,
                             which=lambda name: None, run=fake_run({}), read=fake_read(mapping),
                             exists=lambda p: False, env_file="/nonexistent/megacook-env")
    assert facts["cpu"]["logical"] == 7

    monkeypatch.setattr(resources.os, "sched_getaffinity",
                        lambda *a, **k: (_ for _ in ()).throw(AttributeError("gone")))
    monkeypatch.setattr(resources.os, "cpu_count", lambda: None)
    facts = resources.detect(env={}, system="Linux", machine="x86_64", logical=None,
                             which=lambda name: None, run=fake_run({}), read=fake_read(mapping),
                             exists=lambda p: False, env_file="/nonexistent/megacook-env")
    assert facts["cpu"]["logical"] == 1


def test_detect_darwin_reads_memory_when_not_injected():
    run = fake_run({
        "sysctl -n hw.memsize": "17179869184\n",
        "sysctl -n vm.swapusage": "total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)\n",
        "vm_stat": VM_STAT,
        "sysctl -n machdep.cpu.brand_string": "Apple M2\n",
    })
    facts = resources.detect(env={}, system="Darwin", machine="arm64", logical=8,
                             which=lambda name: None, run=run, read=fake_read({}),
                             exists=lambda p: False, env_file="/nonexistent/megacook-env",
                             darwin_memory=None)
    assert facts["memory"]["total_mb"] == 16384
    assert facts["gpu"]["vendor"] == "apple" and facts["gpu"]["vram_source"] == "unified"


# -- config editing and reporting -------------------------------------------

def test_set_config_value_raises_when_value_does_not_round_trip():
    # The only matching "k = 1" line is inside a multiline string, so the edit
    # parses but the section has no k key: set_config_value must refuse it.
    template = '[security]\ntext = """\nk = 1\n"""\n'
    with pytest.raises(ValueError, match="security.k did not take the value 5"):
        resources.set_config_value(template, "security", "k", 5)


def test_apply_plan_raises_when_value_does_not_round_trip():
    template = '[autoscaler]\nnote = """\nmax_workers = 2\n"""\n'
    with pytest.raises(ValueError, match=r"autoscaler\.max_workers did not take the value 4"):
        resources.apply_plan(template, {"max_workers": 4})


def test_report_marks_apple_unified_memory_gpu():
    facts = facts_for()
    facts["gpu"] = {"vendor": "apple", "name": "Apple M2", "count": 1,
                    "vram_mb": None, "vram_source": "unified"}
    text = resources.report(facts, resources.plan(facts))
    assert "gpu:     apple Apple M2 (unified)" in text


def test_cli_env_flag_skips_key_file_and_prints_human_report(monkeypatch, capsys):
    seen = {}

    def detect(**kwargs):
        seen.update(kwargs)
        return facts_for(8192, 4)

    monkeypatch.setattr(resources, "detect", detect)
    assert resources.main(["--env"]) == 0
    assert seen["env_file"] == os.path.join(os.sep, "nonexistent", "megacook-env")
    out = capsys.readouterr().out
    assert out.startswith("machine: linux/x86_64")
    assert "plan:    max_workers=2" in out


def test_module_entrypoint_help_exits_cleanly(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["megacook.resources", "--help"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("megacook.resources", run_name="__main__", alter_sys=True)
    assert exc.value.code == 0
