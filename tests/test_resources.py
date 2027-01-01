"""Resource detection, sizing plan, and the macOS memory reader.

Every probe is injected, so nothing here reads the test host or runs a real
GPU tool — the expected numbers are literal.
"""
import tomllib
from types import SimpleNamespace

import pytest

from megacook import resources
from megacook.autoscaler import _parse_size_mb, read_memory_darwin
from megacook.config import DEFAULT_TEMPLATE

MEMINFO = """\
MemTotal:       16316328 kB
MemFree:         2000000 kB
MemAvailable:    9135260 kB
SwapTotal:       4194300 kB
SwapFree:        3940000 kB
"""

CPUINFO_X86 = """\
processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Intel(R) Core(TM) i5-11600KF @ 3.90GHz
cpu cores\t: 6
processor\t: 1
vendor_id\t: GenuineIntel
model name\t: Intel(R) Core(TM) i5-11600KF @ 3.90GHz
cpu cores\t: 6
"""

CPUINFO_ARM = """\
processor\t: 0
BogoMIPS\t: 108.00
Features\t: fp asimd evtstrm
CPU implementer\t: 0x41
processor\t: 1
BogoMIPS\t: 108.00
"""


def fake_read(mapping):
    return lambda path: mapping.get(path)


def fake_run(responses):
    calls = []

    def run(args, **kwargs):
        calls.append(list(args))
        key = " ".join(args)
        out = responses.get(key, "")
        if isinstance(out, tuple):
            rc, out = out
        else:
            rc = 0
        return SimpleNamespace(returncode=rc, stdout=out, stderr="")

    run.calls = calls
    return run


# -- parsing ---------------------------------------------------------------

def test_parse_meminfo_gives_the_four_figures():
    mem = resources.parse_meminfo(MEMINFO)
    assert mem == {"total_mb": 15933.9, "available_mb": 8921.2,
                   "swap_total_mb": 4096.0, "swap_free_mb": 3847.7}


def test_parse_meminfo_requires_memtotal():
    with pytest.raises(ValueError):
        resources.parse_meminfo("MemFree: 100 kB\n")


def test_parse_cpuinfo_x86_does_not_take_processor_id_as_model():
    cpu = resources.parse_cpuinfo(CPUINFO_X86)
    assert cpu == {"physical": 6, "model": "Intel(R) Core(TM) i5-11600KF @ 3.90GHz"}


def test_parse_cpuinfo_arm_has_no_model_and_no_core_count():
    cpu = resources.parse_cpuinfo(CPUINFO_ARM)
    assert cpu == {"physical": None, "model": None}


def test_parse_cpuinfo_arm_takes_capital_Processor_line():
    text = "Processor\t: AArch64 Processor rev 4 (aarch64)\nprocessor\t: 0\n"
    assert resources.parse_cpuinfo(text)["model"] == "AArch64 Processor rev 4 (aarch64)"


# -- cgroup ----------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("max\n", None),
    ("1073741824\n", 1024),
    ("536870912\n", 512),
    ("0\n", None),
    ("not-a-number\n", None),
    ("9223372036854771712\n", None),  # cgroup v1 "no limit"
])
def test_read_cgroup_limit_mb(text, expected):
    assert resources.read_cgroup_limit_mb(read=fake_read({resources._CGROUP_LIMIT_FILES[0]: text})) == expected


def test_read_cgroup_limit_mb_falls_back_to_v1():
    mapping = {resources._CGROUP_LIMIT_FILES[1]: "2147483648\n"}
    assert resources.read_cgroup_limit_mb(read=fake_read(mapping)) == 2048


def test_read_cgroup_limit_mb_none_when_absent():
    assert resources.read_cgroup_limit_mb(read=fake_read({})) is None


# -- gpu -------------------------------------------------------------------

NVIDIA_CSV = "NVIDIA GeForce RTX 3060, 12288\n"


def test_probe_nvidia_reads_name_and_vram():
    run = fake_run({"nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits": NVIDIA_CSV})
    gpus = resources.probe_nvidia(which=lambda name: "/usr/bin/nvidia-smi", run=run)
    assert gpus == [{"vendor": "nvidia", "name": "NVIDIA GeForce RTX 3060",
                     "vram_mb": 12288, "vram_source": "dedicated"}]


def test_probe_nvidia_absent_binary_or_failure_is_no_gpu():
    assert resources.probe_nvidia(which=lambda name: None, run=fake_run({})) == []
    run = fake_run({"nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits": (9, "")})
    assert resources.probe_nvidia(which=lambda name: "/usr/bin/nvidia-smi", run=run) == []


def test_probe_apple_only_on_arm_macs():
    run = fake_run({"sysctl -n machdep.cpu.brand_string": "Apple M2\n"})
    assert resources.probe_apple("arm64", run=run) == [
        {"vendor": "apple", "name": "Apple M2", "vram_mb": None, "vram_source": "unified"}]
    assert resources.probe_apple("x86_64", run=run) == []
    run = fake_run({"sysctl -n machdep.cpu.brand_string": "Intel(R) Xeon\n"})
    assert resources.probe_apple("arm64", run=run) == []


def test_probe_gpu_none():
    gpu = resources.probe_gpu("Linux", "x86_64", which=lambda name: None, run=fake_run({}))
    assert gpu["vendor"] is None and gpu["count"] == 0 and gpu["vram_mb"] is None


# -- keys ------------------------------------------------------------------

def test_detect_keys_from_env_and_file(tmp_path):
    env_file = tmp_path / "env"
    env_file.write_text("GEMINI_API_KEY=abc\nCLOUDFLARE_API_TOKEN=tok\n")
    keys = resources.detect_keys(env={"OPENROUTER_API_KEY": "x"}, env_file=str(env_file))
    assert "OPENROUTER_API_KEY" in keys["present"]
    assert "GEMINI_API_KEY" in keys["present"]
    assert keys["ready_providers"] == ["openrouter", "gemini"]
    # Cloudflare needs the account id too: a token alone leaves it waiting.
    assert "cloudflare" in keys["waiting_providers"]


def test_detect_keys_nothing_present(tmp_path):
    keys = resources.detect_keys(env={}, env_file=str(tmp_path / "missing"))
    assert keys["present"] == [] and keys["ready_providers"] == []
    assert set(keys["waiting_providers"]) >= {"openrouter"}


def test_detect_keys_never_reports_values(tmp_path):
    keys = resources.detect_keys(env={"OPENROUTER_API_KEY": "dummy-value-for-test"},
                                 env_file=str(tmp_path / "missing"))
    assert "dummy-value-for-test" not in repr(keys)


# -- detect ----------------------------------------------------------------

def linux_read(extra=None):
    mapping = {"/proc/meminfo": MEMINFO, "/proc/cpuinfo": CPUINFO_X86,
               "/proc/version": "Linux version 6.8.0-generic\n"}
    mapping.update(extra or {})
    return fake_read(mapping)


def test_detect_linux_with_systemd_and_gpu():
    facts = resources.detect(env={}, system="Linux", machine="x86_64", logical=12,
                             which=lambda name: "/usr/bin/" + name,
                             run=fake_run({"nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits": NVIDIA_CSV}),
                             read=linux_read(), exists=lambda p: p == "/run/systemd/system",
                             env_file="/nonexistent/megacook-env")
    assert facts["flavor"] == "linux" and facts["init"] == "systemd"
    assert facts["container"] is False and facts["wsl"] is False
    assert facts["cpu"] == {"logical": 12, "physical": 6,
                            "model": "Intel(R) Core(TM) i5-11600KF @ 3.90GHz"}
    assert facts["memory"]["total_mb"] == 15933
    assert facts["memory"]["effective_total_mb"] == 15933
    assert facts["gpu"]["vram_mb"] == 12288 and facts["gpu"]["count"] == 1


def test_detect_container_without_systemd_and_cgroup_limit():
    facts = resources.detect(env={}, system="Linux", machine="x86_64", logical=12,
                             which=lambda name: None, run=fake_run({}), read=linux_read(
                                 {resources._CGROUP_LIMIT_FILES[0]: str(2048 * 1024 * 1024)}),
                             exists=lambda p: p == "/.dockerenv",
                             env_file="/nonexistent/megacook-env")
    assert facts["init"] == "none" and facts["container"] is True
    assert facts["memory"]["cgroup_limit_mb"] == 2048
    assert facts["memory"]["effective_total_mb"] == 2048
    assert facts["gpu"]["vendor"] is None


def test_detect_wsl_from_env_without_systemd():
    facts = resources.detect(env={"WSL_DISTRO_NAME": "Ubuntu"}, system="Linux", machine="x86_64",
                             logical=8, which=lambda name: None, run=fake_run({}),
                             read=linux_read(), exists=lambda p: False,
                             env_file="/nonexistent/megacook-env")
    assert facts["flavor"] == "wsl" and facts["init"] == "none"
    assert facts["wsl"] is True


def test_detect_wsl_from_proc_version_with_systemd():
    facts = resources.detect(env={}, system="Linux", machine="x86_64", logical=8,
                             which=lambda name: "/usr/bin/systemctl", run=fake_run({}),
                             read=linux_read({"/proc/version": "Linux version 5.15 (microsoft-standard-WSL2)\n"}),
                             exists=lambda p: p == "/run/systemd/system",
                             env_file="/nonexistent/megacook-env")
    assert facts["flavor"] == "wsl" and facts["init"] == "systemd"


def test_detect_darwin_apple_silicon():
    facts = resources.detect(env={}, system="Darwin", machine="arm64", logical=10,
                             which=lambda name: None,
                             run=fake_run({"sysctl -n machdep.cpu.brand_string": "Apple M2 Pro\n"}),
                             read=fake_read({}), exists=lambda p: False,
                             darwin_memory={"total_mb": 32768.0, "available_mb": 20000.0,
                                            "swap_total_mb": 0.0, "swap_free_mb": 0.0},
                             env_file="/nonexistent/megacook-env")
    assert facts["flavor"] == "macos" and facts["init"] == "launchd"
    assert facts["memory"]["total_mb"] == 32768
    assert facts["memory"]["effective_total_mb"] == 32768
    assert facts["gpu"]["vendor"] == "apple" and facts["gpu"]["vram_source"] == "unified"


def test_detect_raises_when_meminfo_missing_on_linux():
    with pytest.raises(RuntimeError, match="/proc/meminfo is not readable on Linux"):
        resources.detect(env={}, system="Linux", machine="x86_64", which=lambda n: None,
                         run=fake_run({}), read=fake_read({}), exists=lambda p: False,
                         env_file="/nonexistent/megacook-env")


def test_detect_refuses_an_unsupported_os():
    with pytest.raises(RuntimeError, match=r"unsupported OS 'FreeBSD'.*Linux"):
        resources.detect(env={}, system="FreeBSD", machine="amd64", which=lambda n: None,
                         run=fake_run({}), read=fake_read({"/proc/meminfo": MEMINFO}),
                         exists=lambda p: False, env_file="/nonexistent/megacook-env")


# -- plan ------------------------------------------------------------------

def facts_for(total_mb, logical, gpu=None, cgroup=None, physical=None):
    eff = min(total_mb, cgroup) if cgroup else total_mb
    return {
        "platform": "Linux", "arch": "x86_64", "flavor": "linux", "init": "systemd",
        "container": bool(cgroup), "wsl": False,
        "cpu": {"logical": logical, "physical": physical, "model": None},
        "memory": {"total_mb": total_mb, "available_mb": total_mb // 2,
                   "swap_total_mb": 0, "cgroup_limit_mb": cgroup, "effective_total_mb": eff},
        "gpu": gpu or {"vendor": None, "name": None, "count": 0, "vram_mb": None, "vram_source": None},
        "keys": {"present": [], "ready_providers": [], "waiting_providers": ["openrouter"]},
    }


@pytest.mark.parametrize("total_mb,logical,cgroup,expected_max,expected_reserve,expected_worker", [
    (512, 2, None, 1, 384, 256),            # too small: one worker, glaring note
    (4096, 4, None, 2, 512, 512),           # Raspberry Pi 4 (4 threads)
    (8192, 4, None, 2, 1024, 512),
    (16384, 8, None, 4, 2048, 512),
    (65536, 12, None, 6, 4096, 512),        # this rig: CPU-capped, reserve capped at 4096
    (262144, 64, None, 32, 4096, 512),      # big server: hard 32-worker cap
    (32768, 16, 2048, 6, 384, 256),         # 2 GB container: cgroup RAM and its CPU cap
])
def test_plan_numbers(total_mb, logical, cgroup, expected_max, expected_reserve, expected_worker):
    pl = resources.plan(facts_for(total_mb, logical, cgroup=cgroup))
    assert pl["max_workers"] == expected_max
    assert pl["min_workers"] == 1
    assert pl["reserve_mb"] == expected_reserve
    assert pl["worker_mb"] == expected_worker
    assert pl["max_workers"] <= resources.MAX_WORKERS_LIMIT


def test_plan_flags_ram_below_reserve():
    pl = resources.plan(facts_for(512, 2))
    assert any("below reserve" in n for n in pl["notes"])


def test_plan_notes_cgroup_limit_and_keys():
    facts = facts_for(32768, 16, cgroup=2048)
    facts["keys"] = {"present": ["OPENROUTER_API_KEY"], "ready_providers": ["openrouter"],
                     "waiting_providers": []}
    pl = resources.plan(facts)
    assert any("container memory limit 2048 MB" in n for n in pl["notes"])
    assert any("openrouter" in n for n in pl["notes"])


def test_plan_without_keys_says_so():
    pl = resources.plan(facts_for(8192, 4))
    assert any("no default provider has a key" in n for n in pl["notes"])


@pytest.mark.parametrize("vram,tier,params", [
    (None, None, None), (2048, None, None), (4096, "small", 3.0),
    (8192, "medium", 8.0), (12288, "medium", 8.0), (24576, "large", 32.0),
])
def test_local_model_tiers(vram, tier, params):
    gpu = {"vendor": "nvidia" if vram else None, "name": None, "count": 1 if vram else 0,
           "vram_mb": vram, "vram_source": "dedicated" if vram else None}
    lm = resources.local_model_plan(gpu, 16384)
    assert lm["tier"] == tier and lm["max_params_b"] == params
    assert lm["recommended"] is (tier is not None)


def test_local_model_apple_unified_uses_65_percent():
    # 16 GB unified: 0.65 * 16384 = 10649 MB -> medium (8B) tier.
    gpu = {"vendor": "apple", "name": "Apple M2", "count": 1, "vram_mb": None, "vram_source": "unified"}
    lm = resources.local_model_plan(gpu, 16384)
    assert lm["vram_mb"] == int(16384 * 0.65)
    assert lm["tier"] == "medium"
    assert "unified" in lm["note"]


# -- config editing --------------------------------------------------------

def test_apply_plan_sets_the_autoscaler_and_keeps_everything_else():
    original = DEFAULT_TEMPLATE.read_text(encoding="utf-8")
    updated = resources.apply_plan(original, {"min_workers": 1, "max_workers": 6,
                                              "worker_mb": 512, "reserve_mb": 4096})
    a, b = tomllib.loads(original), tomllib.loads(updated)
    for key, value in {"min_workers": 1, "max_workers": 6, "worker_mb": 512, "reserve_mb": 4096}.items():
        assert b["autoscaler"][key] == value
    assert a["autoscaler"]["max_workers"] == 8  # the template default that was rewritten
    for section in a:
        if section != "autoscaler":
            assert a[section] == b[section]


def test_apply_plan_inserts_missing_keys():
    text = "[autoscaler]\ndry_run = true\n\n[server]\nport = 8787\n"
    out = resources.apply_plan(text, {"min_workers": 1, "max_workers": 3})
    parsed = tomllib.loads(out)
    assert parsed["autoscaler"] == {"dry_run": True, "min_workers": 1, "max_workers": 3}
    assert parsed["server"] == {"port": 8787}


def test_apply_plan_without_section_raises():
    with pytest.raises(ValueError):
        resources.apply_plan("[server]\nport = 1\n", {"max_workers": 2})


def test_set_config_value_security_kill_switch():
    original = DEFAULT_TEMPLATE.read_text(encoding="utf-8")
    out = resources.set_config_value(original, "security", "kill_switch_path",
                                     "~/.config/megacook/kill-switch")
    parsed = tomllib.loads(out)
    assert parsed["security"]["kill_switch_path"] == "~/.config/megacook/kill-switch"


def test_set_config_value_rejects_a_value_that_does_not_parse():
    with pytest.raises(ValueError):
        resources.set_config_value("[security]\nk = 1\n", "security", "k", '"unterminated')


# -- report ----------------------------------------------------------------

def test_report_names_the_machine_and_the_plan():
    facts = facts_for(16384, 8)
    facts["gpu"] = {"vendor": "nvidia", "name": "RTX 3060", "count": 2,
                    "vram_mb": 12288, "vram_source": "dedicated"}
    text = resources.report(facts, resources.plan(facts))
    assert "max_workers=4" in text
    assert "nvidia RTX 3060, 12288 MB VRAM x2" in text
    assert "local:   about an 8B q4 local model fits" in text


def test_cli_json_is_machine_readable(monkeypatch, capsys):
    monkeypatch.setattr(resources, "detect", lambda **kw: facts_for(8192, 4))
    assert resources.main(["--json"]) == 0
    import json
    out = json.loads(capsys.readouterr().out)
    assert out["plan"]["max_workers"] == 2 and out["facts"]["memory"]["total_mb"] == 8192


# -- macOS memory reader ---------------------------------------------------

VM_STAT = """\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               10000.
Pages active:                            200000.
Pages inactive:                          120000.
Pages speculative:                         5000.
Pages wired down:                         60000.
Pages purgeable:                           2000.
"""


@pytest.mark.parametrize("raw,expected", [
    ("2048.00M", 2048.0), ("512K", 0.5), ("2G", 2048.0), ("nonsense", None)])
def test_parse_size_mb(raw, expected):
    assert _parse_size_mb(raw) == expected


def test_read_memory_darwin_uses_vm_stat_and_sysctl():
    run = fake_run({
        "sysctl -n hw.memsize": "17179869184\n",
        "sysctl -n vm.swapusage": "total = 2048.00M  used = 100.00M  free = 1948.00M  (encrypted)\n",
        "vm_stat": VM_STAT,
    })
    mem = read_memory_darwin(run=run)
    # (10000 + 120000 + 5000 + 2000) pages * 16384 bytes = 137000 pages = 2140.625 MiB
    assert mem["total_mb"] == 16384.0
    assert round(mem["available_mb"], 3) == round(137000 * 16384 / (1024 * 1024), 3)
    assert mem["swap_total_mb"] == 2048.0 and mem["swap_free_mb"] == 1948.0


def test_read_memory_darwin_falls_back_when_vm_stat_fails():
    run = fake_run({
        "sysctl -n hw.memsize": "8589934592\n",
        "sysctl -n vm.swapusage": (1, ""),
        "vm_stat": (1, ""),
    })
    mem = read_memory_darwin(run=run)
    assert mem["total_mb"] == 8192.0
    assert mem["available_mb"] == 8192.0 - 2048.0
    assert mem["swap_total_mb"] == 0.0


def test_read_memory_darwin_raises_without_hw_memsize():
    run = fake_run({"sysctl -n hw.memsize": (1, "")})
    with pytest.raises(RuntimeError):
        read_memory_darwin(run=run)


def test_read_memory_still_reads_proc_meminfo_when_present(tmp_path):
    from megacook.autoscaler import read_memory
    p = tmp_path / "meminfo"
    p.write_text(MEMINFO)
    assert round(read_memory(str(p))["total_mb"], 1) == 15933.9


# -- fail-closed probe figures (#267) ---------------------------------------

BAD_FIGURES = [float("nan"), float("inf"), float("-inf"), True, False,
               "16384", -1, -0.5, 16384.5, object()]


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", "-1024", "1e999"])
def test_parse_meminfo_rejects_bad_memtotal(raw):
    with pytest.raises(ValueError, match="MemTotal"):
        resources.parse_meminfo(f"MemTotal: {raw} kB\nMemAvailable: 1024 kB\n")


@pytest.mark.parametrize("key", ["MemAvailable", "SwapTotal", "SwapFree"])
@pytest.mark.parametrize("raw", ["nan", "inf", "-1", "1e999"])
def test_parse_meminfo_rejects_bad_optional_figure(key, raw):
    with pytest.raises(ValueError, match=key):
        resources.parse_meminfo(f"MemTotal: 16384000 kB\n{key}: {raw} kB\n")


def test_parse_meminfo_still_defaults_unparseable_optional_figure():
    mem = resources.parse_meminfo("MemTotal: 1024 kB\nMemAvailable: garbage kB\n")
    assert mem["available_mb"] == 0.0


@pytest.mark.parametrize("raw", ["inf", "-inf", "nan", "-8192", "1e999", "999999999999"])
def test_probe_nvidia_bad_vram_is_unknown_not_a_crash(raw):
    run = fake_run({"nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits":
                    f"NVIDIA Test, {raw}\n"})
    gpus = resources.probe_nvidia(which=lambda name: "/usr/bin/nvidia-smi", run=run)
    assert gpus[0]["vram_mb"] is None


def test_probe_nvidia_finite_vram_unchanged_and_bad_gpu_falls_back_to_known():
    query = "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits"
    run = fake_run({query: "First, inf\nSecond, 8192\n"})
    gpu = resources.probe_gpu("Linux", "x86_64", which=lambda name: "/usr/bin/nvidia-smi", run=run)
    assert gpu["vram_mb"] == 8192 and gpu["count"] == 2


@pytest.mark.parametrize("raw", ["-6", "0", "999999999999", "999999999999999999999999999"])
def test_parse_cpuinfo_ignores_bad_core_count_but_keeps_model(raw):
    cpu = resources.parse_cpuinfo(f"model name : Test CPU\ncpu cores : {raw}\n")
    assert cpu == {"physical": None, "model": "Test CPU"}


def test_parse_cpuinfo_bad_core_count_does_not_mask_a_good_one():
    cpu = resources.parse_cpuinfo("cpu cores : -6\ncpu cores : 6\n")
    assert cpu["physical"] == 6


@pytest.mark.parametrize("bad", BAD_FIGURES)
def test_plan_rejects_bad_ram(bad):
    facts = facts_for(16384, 8)
    facts["memory"]["effective_total_mb"] = bad
    with pytest.raises(ValueError, match="effective_total_mb"):
        resources.plan(facts)


@pytest.mark.parametrize("bad", BAD_FIGURES)
def test_plan_rejects_bad_total_ram(bad):
    facts = facts_for(16384, 8)
    facts["memory"]["total_mb"] = bad
    with pytest.raises(ValueError, match="total_mb"):
        resources.plan(facts)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "8", -8, 8.5])
def test_plan_rejects_bad_logical(bad):
    facts = facts_for(16384, 8)
    facts["cpu"]["logical"] = bad
    with pytest.raises(ValueError, match="logical"):
        resources.plan(facts)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "8192", -8192, 8192.5])
def test_local_model_plan_rejects_bad_vram(bad):
    gpu = {"vendor": "nvidia", "name": None, "count": 1,
           "vram_mb": bad, "vram_source": "dedicated"}
    with pytest.raises(ValueError, match="vram_mb"):
        resources.local_model_plan(gpu, 16384)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "16384", -16384, 16384.5])
def test_local_model_plan_rejects_bad_ram(bad):
    gpu = {"vendor": "apple", "name": "Apple M2", "count": 1,
           "vram_mb": None, "vram_source": "unified"}
    with pytest.raises(ValueError, match="ram_mb"):
        resources.local_model_plan(gpu, bad)


def test_plan_huge_finite_ram_and_logical_stay_capped():
    pl = resources.plan(facts_for(10**30, 10**12))
    assert pl["max_workers"] == resources.MAX_WORKERS_LIMIT
    assert pl["reserve_mb"] == 4096


def test_plan_integral_float_figures_still_work():
    facts = facts_for(16384, 8)
    facts["memory"]["effective_total_mb"] = 16384.0
    facts["cpu"]["logical"] = 8.0
    assert resources.plan(facts)["max_workers"] == 4


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "8", -8, 0, 8.5])
def test_detect_rejects_bad_injected_logical(bad):
    with pytest.raises(ValueError, match="logical"):
        resources.detect(env={}, system="Linux", machine="x86_64", logical=bad,
                         which=lambda n: None, run=fake_run({}), read=linux_read(),
                         exists=lambda p: False, env_file="/nonexistent/megacook-env")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "32768", -32768])
def test_detect_rejects_bad_injected_memory(bad):
    with pytest.raises(ValueError, match="total_mb"):
        resources.detect(env={}, system="Darwin", machine="arm64", logical=10,
                         which=lambda n: None, run=fake_run({}), read=fake_read({}),
                         exists=lambda p: False,
                         darwin_memory={"total_mb": bad, "available_mb": 1.0,
                                        "swap_total_mb": 0.0, "swap_free_mb": 0.0},
                         env_file="/nonexistent/megacook-env")


def test_detect_bad_meminfo_is_a_clean_value_error():
    read = linux_read({"/proc/meminfo": "MemTotal: inf kB\n"})
    with pytest.raises(ValueError, match="MemTotal"):
        resources.detect(env={}, system="Linux", machine="x86_64", logical=8,
                         which=lambda n: None, run=fake_run({}), read=read,
                         exists=lambda p: False, env_file="/nonexistent/megacook-env")
