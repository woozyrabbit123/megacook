"""AMD/Intel GPU detection via DRM sysfs (resources.probe_drm / probe_gpu).

INSTALL.md used to say only NVIDIA is probed and AMD/Intel are reported as
none, which breaks local-model sizing on any non-NVIDIA rig.  Every sysfs
read and the directory listing are injected, so nothing touches the host.
"""
from types import SimpleNamespace

import pytest

from megacook import resources

DRM = "/sys/class/drm"
PCI_IDS = """\
1002  Advanced Micro Devices, Inc. [AMD/ATI]
\t744c  Navi 31 [Radeon RX 7900 XTX]
\t15bf  Raphael
8086  Intel Corporation
\t7d55  Meteor Lake-P [Intel Arc Graphics]
\t56a0  DG2 [Arc A770]
"""


def fake_run(responses):
    def run(args, **kwargs):
        out = responses.get(" ".join(args), "")
        rc, out = out if isinstance(out, tuple) else (0, out)
        return SimpleNamespace(returncode=rc, stdout=out, stderr="")
    return run


def sysfs(cards, pci_ids=PCI_IDS):
    """cards: {card_name: {file_name: text}} -> (read, listdir) injections."""
    mapping = {}
    for card, files in cards.items():
        for name, text in files.items():
            mapping[f"{DRM}/{card}/device/{name}"] = text
    if pci_ids is not None:
        mapping["/usr/share/hwdata/pci.ids"] = pci_ids
    return (lambda path: mapping.get(path)), (lambda root: list(cards))


AMD_7900 = {"vendor": "0x1002\n", "device": "0x744c\n",
            "mem_info_vram_total": str(24 * 1024 ** 3) + "\n"}
INTEL_IGPU = {"vendor": "0x8086\n", "device": "0x7d55\n"}


def test_amd_gpu_detected_with_dedicated_vram_and_pci_ids_name():
    read, listdir = sysfs({"card0": AMD_7900})
    gpu = resources.probe_gpu("Linux", "x86_64", which=lambda n: None,
                              run=fake_run({}), read=read, listdir=listdir)
    assert gpu["vendor"] == "amd" and gpu["count"] == 1
    assert gpu["vram_mb"] == 24576 and gpu["vram_source"] == "dedicated"
    assert "Radeon RX 7900 XTX" in gpu["name"]
    plan = resources.local_model_plan(gpu, 32768)
    assert plan["tier"] == "large" and plan["recommended"] is True


def test_intel_gpu_detected_with_unknown_vram_not_reported_as_none():
    read, listdir = sysfs({"card0": INTEL_IGPU})
    gpu = resources.probe_gpu("Linux", "x86_64", which=lambda n: None,
                              run=fake_run({}), read=read, listdir=listdir)
    assert gpu["vendor"] == "intel" and gpu["count"] == 1
    assert "Intel Arc Graphics" in gpu["name"]
    assert gpu["vram_mb"] is None
    plan = resources.local_model_plan(gpu, 32768)
    assert plan["tier"] is None and plan["recommended"] is False
    assert "VRAM unknown" in plan["note"] and "no GPU detected" not in plan["note"]


def test_mixed_intel_igpu_and_amd_discrete_sizes_against_amd():
    read, listdir = sysfs({
        "card0": INTEL_IGPU,
        "card0-DP-1": {"vendor": "0x8086\n"},          # connector, not a GPU
        "card1": {"vendor": "0x1002\n", "device": "0x744c\n",
                  "mem_info_vram_total": str(16 * 1024 ** 3)},
        "card2": {"vendor": "0x10de\n", "device": "0x2504\n"},   # NVIDIA: nvidia-smi's job
        "card3": {"vendor": "0x1234\n", "device": "0x1111\n"},   # unknown vendor
        "renderD128": {"vendor": "0x1002\n"},
        "version": {},
    })
    gpu = resources.probe_gpu("Linux", "x86_64", which=lambda n: None,
                              run=fake_run({}), read=read, listdir=listdir)
    assert gpu["vendor"] == "amd" and gpu["count"] == 2
    assert gpu["vram_mb"] == 16384
    assert [d["vendor"] for d in gpu["devices"]] == ["amd", "intel"]


def test_nvidia_smi_still_wins_over_drm():
    read, listdir = sysfs({"card1": AMD_7900})
    run = fake_run({"nvidia-smi --query-gpu=name,memory.total "
                    "--format=csv,noheader,nounits": "NVIDIA GeForce RTX 3060, 12288\n"})
    gpu = resources.probe_gpu("Linux", "x86_64",
                              which=lambda n: "/usr/bin/nvidia-smi",
                              run=run, read=read, listdir=listdir)
    assert gpu["vendor"] == "nvidia" and gpu["count"] == 1 and gpu["vram_mb"] == 12288


@pytest.mark.parametrize("vram_text", ["abc\n", "-1\n", "0\n", str(2 * 1024 ** 4), ""])
def test_malformed_amd_vram_is_unknown_not_a_crash(vram_text):
    card = dict(AMD_7900, mem_info_vram_total=vram_text)
    read, listdir = sysfs({"card0": card})
    gpus = resources.probe_drm(read=read, listdir=listdir)
    assert len(gpus) == 1 and gpus[0]["vendor"] == "amd" and gpus[0]["vram_mb"] is None


def test_missing_or_garbage_sysfs_fails_closed_to_no_gpu():
    read, listdir = sysfs({"card0": {"vendor": "garbage\n"},
                           "card1": {"device": "0x744c\n"}})
    assert resources.probe_drm(read=read, listdir=listdir) == []

    def boom(root):
        raise OSError("no drm")
    assert resources.probe_drm(read=read, listdir=boom) == []
    gpu = resources.probe_gpu("Linux", "x86_64", which=lambda n: None,
                              run=fake_run({}), read=lambda p: None, listdir=boom)
    assert gpu["vendor"] is None and gpu["count"] == 0


def test_fallback_name_without_pci_ids():
    read, listdir = sysfs({"card0": AMD_7900}, pci_ids=None)
    gpus = resources.probe_drm(read=read, listdir=listdir)
    assert gpus[0]["name"] == "AMD GPU (1002:744c)"


def test_detect_linux_reports_amd_gpu_and_sizes_local_model():
    read, listdir = sysfs({"card0": AMD_7900})
    mapping = {"/proc/meminfo": "MemTotal: 32768000 kB\nMemAvailable: 16000000 kB\n",
               "/proc/cpuinfo": "model name\t: AMD Ryzen\ncpu cores\t: 8\n",
               "/proc/version": "Linux version 6.8.0\n"}

    def combined(path):
        return mapping.get(path, read(path))

    facts = resources.detect(env={}, system="Linux", machine="x86_64", logical=16,
                             which=lambda n: None, run=fake_run({}), read=combined,
                             listdir=listdir, exists=lambda p: False,
                             env_file="/nonexistent/megacook-env")
    assert facts["gpu"]["vendor"] == "amd" and facts["gpu"]["vram_mb"] == 24576
    assert resources.plan(facts)["local_model"]["tier"] == "large"
    assert "gpu:     amd" in resources.report(facts, resources.plan(facts))


def test_malformed_drm_listing_fails_closed_not_a_crash():
    read, _ = sysfs({"card0": AMD_7900})
    for entries in ("card0", ["card²"], ["card" + "9" * 5000], [None, 7],
                    [f"card{i}" for i in range(resources.MAX_GPU_DEVICES + 1)]):
        assert resources.probe_drm(read=read, listdir=lambda root, e=entries: e) == []


def test_non_text_sysfs_and_forged_vram_fail_closed():
    read, listdir = sysfs({"card0": dict(AMD_7900, mem_info_vram_total="1_000_000_000")})
    assert resources.probe_drm(read=read, listdir=listdir)[0]["vram_mb"] is None
    assert resources.probe_drm(read=lambda p: b"0x1002", listdir=listdir) == []


def test_oversized_or_control_char_pci_ids_name_falls_back():
    for bad_name in ("X" * (resources._MAX_GPU_NAME_CHARS + 1), "Radeon\x1b[31m"):
        pci_ids = f"1002  AMD\n\t744c  {bad_name}\n"
        read, listdir = sysfs({"card0": AMD_7900}, pci_ids=pci_ids)
        assert resources.probe_drm(read=read, listdir=listdir)[0]["name"] == "AMD GPU (1002:744c)"
