"""Detect this machine's resources and derive the autoscaler numbers that fit it.

Used by ``install.sh`` (via :mod:`megacook.provision`) and runnable on its own::

    python3 -m megacook.resources            # human summary
    python3 -m megacook.resources --json     # facts + plan + sizing report as JSON
    python3 -m megacook.resources --sizing-plan  # why that many workers, and +1's cost

Read-only: nothing is written or called except the local probes listed below.
Probe results are injected as arguments so every branch is testable without
touching the host.  Only provider key *names* are reported, never values.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

from . import config as config_mod

DEFAULT_ENV_FILE = "~/.config/megacook/env"
MAX_WORKERS_LIMIT = 32
# cgroup v1 reports "no limit" as a huge page-rounded number.
_NO_LIMIT = 1 << 60
_CGROUP_LIMIT_FILES = ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")
# Generous sanity bounds for probe figures: beyond these the probe is lying,
# so the figure is reported unknown/ignored instead of sizing against it.
_MAX_PHYSICAL_CORES = 1 << 20
_MAX_VRAM_MB = 1 << 20  # 1 TiB of VRAM
# Probe inputs are small by construction (/proc, /sys, the config template,
# one line per GPU).  Anything past these caps is a planted file or a lying
# probe binary, so the probe fails closed instead of reading it whole.
# 4 MiB still covers /proc/cpuinfo on a many-hundred-thread host.
MAX_PROBE_BYTES = 4 * 1024 * 1024
MAX_PROBE_OUTPUT_CHARS = 64 * 1024
MAX_GPU_DEVICES = 64
_MAX_GPU_NAME_CHARS = 256
# Same shapes config.py enforces for a provider name and for the env-var name
# in api_key_env/account_id_env, with length caps.  detect_keys reports those
# names in present/report/JSON, so anything that does not match -- e.g. a key
# *value* pasted into api_key_env -- must be refused, never echoed.
_PROVIDER_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]{0,127}")


def _figure(name, value, minimum=0) -> int:
    """A sizing figure as an int, failing closed on anything untrustworthy.

    Bool, strings, non-finite, fractional and below-minimum figures used to
    crash int() raw (OverflowError/ValueError/TypeError) or silently
    mis-size the plan (True counts as 1, 8.5 truncates to 8, negative RAM
    still produced a plan).  Integral floats keep working.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite integer >= {minimum}, got {value!r}")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ValueError(f"{name} must be a finite integer >= {minimum}, got {value!r}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be a finite integer >= {minimum}, got {value!r}")
    return value


def _memory_figure(name, value):
    """A memory figure in MiB (fractional is fine), failing closed as above."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite, non-negative figure, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be a finite, non-negative figure, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be a finite, non-negative figure, got {value!r}")
    return value


def read_text(path):
    """Text of ``path`` or None when it cannot be trusted/read.

    Bounded and non-blocking: only a regular file of at most
    ``MAX_PROBE_BYTES`` is read (cap + 1, refuse beyond it).  A planted
    huge file, FIFO, device or directory at a probe path returns None
    instead of being read whole into memory or blocking the installer.
    """
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except (OSError, TypeError, ValueError):
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        chunks = []
        remaining = MAX_PROBE_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 65536))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except OSError:
        return None
    finally:
        os.close(fd)
    if len(raw) > MAX_PROBE_BYTES:
        return None
    return raw.decode("utf-8", errors="replace")


def _exists(path):
    return Path(path).exists()


def parse_meminfo(text: str) -> dict:
    """``/proc/meminfo`` text -> the four memory figures the plan uses (MiB)."""
    values = {}
    for line in text.splitlines():
        key, sep, rest = line.partition(":")
        parts = rest.split()
        if not sep or not parts:
            continue
        try:
            values[key.strip()] = float(parts[0])
        except ValueError:
            continue
    if "MemTotal" not in values:
        raise ValueError("MemTotal missing from meminfo")
    names = (("total_mb", "MemTotal"), ("available_mb", "MemAvailable"),
             ("swap_total_mb", "SwapTotal"), ("swap_free_mb", "SwapFree"))
    for _out, key in names:
        if key in values:
            # Unparseable text already defaulted above; a figure that parsed
            # but is nan/inf/negative/overflowing must not reach the plan.
            _memory_figure(f"{key} in meminfo", values[key])
    return {out: round(values.get(key, 0.0) / 1024.0, 1) for out, key in names}


def read_cgroup_limit_mb(read=read_text):
    """Memory cap set by the container runtime (cgroup v2 or v1), or None."""
    for path in _CGROUP_LIMIT_FILES:
        raw = read(path)
        if raw is None:
            continue
        raw = raw.strip()
        if raw in ("", "max"):
            continue
        try:
            value = int(raw)
        except ValueError:
            continue
        if value >= _NO_LIMIT or value <= 0:
            continue
        return max(1, value // (1024 * 1024))
    return None


def parse_cpuinfo(text: str) -> dict:
    """Physical core count and model name from ``/proc/cpuinfo`` (when reported)."""
    model = None
    physical = None
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        key = key.strip()
        rest = rest.strip()
        if key == "model name" and model is None:
            model = rest
        elif key == "Processor" and model is None and rest:
            # aarch64 lists "Processor : <model>" once; x86 has "processor : <n>" per CPU.
            model = rest
        elif key.lower() == "cpu cores":
            try:
                cores = int(rest)
            except ValueError:
                continue
            if 0 < cores <= _MAX_PHYSICAL_CORES:
                physical = max(physical or 0, cores)
    return {"physical": physical, "model": model}


def _probe_stdout(res):
    """Captured probe stdout as bounded text, or None to fail closed."""
    out = getattr(res, "stdout", None)
    if not isinstance(out, str) or len(out) > MAX_PROBE_OUTPUT_CHARS:
        return None
    return out


def probe_nvidia(which=shutil.which, run=subprocess.run) -> list:
    """NVIDIA GPUs and their dedicated VRAM (MiB), via nvidia-smi."""
    if not which("nvidia-smi"):
        return []
    try:
        res = run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                  capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    if getattr(res, "returncode", 1) != 0:
        return []
    stdout = _probe_stdout(res)
    if stdout is None:
        return []
    lines = [line for line in stdout.splitlines() if line.strip()]
    if len(lines) > MAX_GPU_DEVICES:
        return []
    gpus = []
    for line in lines:
        name, _, mem = line.partition(",")
        if len(name.strip()) > _MAX_GPU_NAME_CHARS:
            return []
        try:
            parsed = float(mem.strip())
        except ValueError:
            parsed = None
        # inf/nan/negative/absurd VRAM is unknown (None), like unparseable
        # output -- never an OverflowError out of int(float(...)).
        vram = int(parsed) if parsed is not None and math.isfinite(parsed) \
            and 0 <= parsed <= _MAX_VRAM_MB else None
        gpus.append({"vendor": "nvidia", "name": name.strip() or "NVIDIA GPU",
                     "vram_mb": vram, "vram_source": "dedicated"})
    return gpus


def probe_apple(machine: str, run=subprocess.run) -> list:
    """Apple Silicon GPU (unified memory: VRAM is derived from total RAM later)."""
    if machine not in ("arm64", "aarch64"):
        return []
    try:
        res = run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    if getattr(res, "returncode", 1) != 0:
        return []
    stdout = _probe_stdout(res)
    if stdout is None:
        return []
    brand = stdout.strip()
    if len(brand) > _MAX_GPU_NAME_CHARS:
        return []
    if not brand.startswith("Apple"):
        return []
    return [{"vendor": "apple", "name": brand, "vram_mb": None, "vram_source": "unified"}]


# PCI vendor ids for the DRM probe.  NVIDIA is deliberately absent:
# nvidia-smi (above) is authoritative for it, name and VRAM included.
_DRM_VENDORS = {"1002": ("amd", "AMD"), "8086": ("intel", "Intel")}
_PCI_IDS_FILES = ("/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids",
                  "/usr/share/pci.ids")
_DRM_ROOT = "/sys/class/drm"


def _pci_id(text):
    """A sysfs PCI id (``0x1002``) as four lowercase hex digits, or None."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    if len(text) < 3 or len(text) > 6 or text[:2].lower() != "0x" \
            or any(c not in "0123456789abcdefABCDEF" for c in text[2:]):
        return None
    return f"{int(text, 16):04x}"


def _pci_ids_name(text, vendor_id, device_id):
    """Marketing name for a PCI device from pci.ids text, or None."""
    if not isinstance(text, str) or not text or not device_id \
            or len(text) > MAX_PROBE_BYTES:
        return None
    in_vendor = False
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if not line.startswith("\t"):
            in_vendor = line[:4].lower() == vendor_id
        elif in_vendor and not line.startswith("\t\t") \
                and line[1:5].lower() == device_id:
            name = line[5:].strip()
            if not name or len(name) > _MAX_GPU_NAME_CHARS \
                    or any(ord(c) < 32 or ord(c) == 127 for c in name):
                return None
            return name
    return None


def probe_drm(read=read_text, listdir=None, root=_DRM_ROOT) -> list:
    """AMD/Intel GPUs via DRM sysfs (``/sys/class/drm/cardN/device``).

    Vendor/device ids come from the ``vendor``/``device`` files, the name
    from pci.ids when present, and dedicated VRAM from amdgpu's
    ``mem_info_vram_total`` (bytes) where the driver exposes it -- Intel
    integrated GPUs expose none, so their VRAM stays unknown (None) rather
    than being guessed from shared RAM.  Anything missing or malformed
    fails closed to no device / unknown VRAM.  Devices with known VRAM
    sort first, so a discrete card wins over an integrated GPU for sizing.
    """
    def _read(path):
        try:
            text = read(path)
        except (OSError, TypeError, ValueError):
            return None
        return text if isinstance(text, str) else None

    try:
        entries = (listdir or os.listdir)(root)
    except (OSError, TypeError, ValueError):
        return []
    if not isinstance(entries, (list, tuple)) or len(entries) > 4096:
        return []
    cards = []
    for entry in entries:
        suffix = entry[4:] if isinstance(entry, str) else ""
        if isinstance(entry, str) and entry.startswith("card") \
                and 0 < len(suffix) <= 6 and suffix.isascii() and suffix.isdigit():
            cards.append((int(suffix), entry))
    if len(cards) > MAX_GPU_DEVICES:
        return []
    gpus = []
    pci_ids = None
    for _index, card in sorted(cards):
        device_dir = f"{root}/{card}/device"
        vendor_id = _pci_id(_read(f"{device_dir}/vendor"))
        if vendor_id not in _DRM_VENDORS:
            continue
        vendor, label = _DRM_VENDORS[vendor_id]
        device_id = _pci_id(_read(f"{device_dir}/device"))
        if pci_ids is None:
            pci_ids = ""
            for path in _PCI_IDS_FILES:
                pci_ids = _read(path) or ""
                if pci_ids:
                    break
        name = _pci_ids_name(pci_ids, vendor_id, device_id) or (
            f"{label} GPU ({vendor_id}:{device_id})" if device_id
            else f"{label} GPU")
        vram = None
        vram_text = (_read(f"{device_dir}/mem_info_vram_total") or "").strip()
        vram_bytes = int(vram_text) if 0 < len(vram_text) <= 20 \
            and vram_text.isascii() and vram_text.isdigit() else 0
        if vram_bytes > 0:
            vram = vram_bytes // (1024 * 1024)
            if not 0 < vram <= _MAX_VRAM_MB:
                vram = None
        gpus.append({"vendor": vendor, "name": name, "vram_mb": vram,
                     "vram_source": "dedicated" if vram is not None
                     or vendor == "amd" else None})
    gpus.sort(key=lambda g: (g["vram_mb"] is None, -(g["vram_mb"] or 0)))
    return gpus


def probe_gpu(system, machine, which=shutil.which, run=subprocess.run,
              read=None, listdir=None) -> dict:
    """Best GPU for sizing: NVIDIA, else AMD/Intel via DRM, else Apple.

    The DRM probe runs only when a ``read``/``listdir`` injection is given
    (``detect`` always passes its own), so a bare legacy call stays
    host-independent instead of reading the real sysfs behind the caller.
    """
    gpus = probe_nvidia(which=which, run=run)
    if not gpus and system == "Linux" and (read is not None or listdir is not None):
        gpus = probe_drm(read=read or read_text, listdir=listdir)
    if not gpus and system == "Darwin":
        gpus = probe_apple(machine, run=run)
    if not gpus:
        return {"vendor": None, "name": None, "count": 0, "vram_mb": None, "vram_source": None}
    first = gpus[0]
    vram = first["vram_mb"]
    if vram is None and first["vram_source"] == "dedicated":
        known = [g["vram_mb"] for g in gpus if g["vram_mb"] is not None]
        vram = max(known) if known else None
    return {"vendor": first["vendor"], "name": first["name"], "count": len(gpus),
            "vram_mb": vram, "vram_source": first["vram_source"], "devices": gpus}


def detect_keys(env=None, env_file=None) -> dict:
    """Provider key *names* that are present, plus which providers are ready to route.

    Fail closed on a malformed template instead of crashing the installer or
    echoing unvalidated strings: unparseable TOML or a non-table ``providers``
    reports nothing present/ready/waiting; a malformed provider entry or an
    ``api_key_env``/``account_id_env`` that is not a plain env-var name makes
    only that provider not-ready (waiting, when ``enabled`` is exactly True)
    and is never echoed.  ``enabled`` counts only as boolean True -- the
    string "false" used to count as ready.  Only a non-empty string env
    value counts as a present key.
    """
    env = dict(os.environ if env is None else env)
    try:
        merged = config_mod.env_with_file(env, env_file)
    except OSError:
        merged = env
    if not isinstance(merged, dict):
        merged = env
    template_text = read_text(config_mod.DEFAULT_TEMPLATE)
    if template_text is None:
        raise OSError(f"config template {config_mod.DEFAULT_TEMPLATE} is "
                      "unreadable or exceeds the probe size cap")
    try:
        template = tomllib.loads(template_text)
    except tomllib.TOMLDecodeError:
        return {"present": [], "ready_providers": [], "waiting_providers": []}
    providers = template.get("providers", {})
    if not isinstance(providers, dict):
        return {"present": [], "ready_providers": [], "waiting_providers": []}
    present, ready, waiting = [], [], []
    for name, prov in providers.items():
        if not isinstance(name, str) or not _PROVIDER_NAME.fullmatch(name) \
                or not isinstance(prov, dict):
            continue
        fields = [prov[k] for k in ("api_key_env", "account_id_env") if k in prov]
        if not fields:
            continue
        keys = [var for var in fields
                if isinstance(var, str) and _ENV_NAME.fullmatch(var)]
        have = len(keys) == len(fields) and all(
            isinstance(merged.get(var), str) and merged[var].strip() for var in keys)
        for var in keys:
            if isinstance(merged.get(var), str) and merged[var].strip() \
                    and var not in present:
                present.append(var)
        if prov.get("enabled") is True:
            (ready if have else waiting).append(name)
    return {"present": sorted(present), "ready_providers": ready, "waiting_providers": waiting}


def detect(env=None, system=None, machine=None, which=shutil.which, run=subprocess.run,
           read=read_text, exists=_exists, logical=None, env_file=None,
           darwin_memory=None, listdir=None) -> dict:
    """Probe the machine.  Every probe is injectable; defaults read the host."""
    env = os.environ if env is None else env
    system = system or platform.system()
    machine = machine or platform.machine()
    if system not in ("Linux", "Darwin"):
        raise RuntimeError(f"unsupported OS {system!r}: megacook installs on Linux, "
                           "macOS and WSL only")
    if logical is None:
        # Affinity-aware: a container pinned to 4 CPUs reports 4, not the host's count.
        try:
            logical = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            logical = os.cpu_count() or 1
    logical = _figure("logical", logical, minimum=1)

    proc_version = (read("/proc/version") or "").lower()
    wsl = system == "Linux" and ("microsoft" in proc_version or bool(env.get("WSL_DISTRO_NAME")))
    container = exists("/.dockerenv") or exists("/run/.containerenv") or bool(env.get("container"))
    if system == "Darwin":
        init = "launchd"
        flavor = "macos"
    else:
        init = "systemd" if (which("systemctl") and exists("/run/systemd/system")) else "none"
        flavor = "wsl" if wsl else "linux"

    if system == "Darwin":
        if darwin_memory is None:
            from .autoscaler import read_memory_darwin
            darwin_memory = read_memory_darwin(run=run)
        mem = darwin_memory
    else:
        text = read("/proc/meminfo")
        if text is None:
            raise RuntimeError("/proc/meminfo is not readable on Linux; cannot detect memory")
        mem = parse_meminfo(text)
    cgroup_mb = read_cgroup_limit_mb(read=read)

    def mem_mb(key):
        value = mem.get(key)
        return 0 if value is None else int(_memory_figure(key, value))

    total_mb = mem_mb("total_mb")
    effective_mb = min(total_mb, cgroup_mb) if cgroup_mb else total_mb

    cpuinfo = parse_cpuinfo(read("/proc/cpuinfo") or "")
    gpu = probe_gpu(system, machine, which=which, run=run, read=read, listdir=listdir)
    return {
        "platform": system,
        "arch": machine,
        "flavor": flavor,
        "init": init,
        "container": bool(container),
        "wsl": wsl,
        "cpu": {"logical": logical, "physical": cpuinfo["physical"], "model": cpuinfo["model"]},
        "memory": {"total_mb": total_mb, "available_mb": mem_mb("available_mb"),
                   "swap_total_mb": mem_mb("swap_total_mb"),
                   "cgroup_limit_mb": cgroup_mb, "effective_total_mb": int(effective_mb)},
        "gpu": gpu,
        "keys": detect_keys(env=env, env_file=env_file),
    }


def local_model_plan(gpu: dict, ram_mb: int) -> dict:
    """What local model (if any) this machine could host, from VRAM or Apple RAM."""
    ram_mb = _figure("ram_mb", ram_mb)
    vram = gpu.get("vram_mb")
    source = gpu.get("vram_source")
    if vram is None and source == "unified":
        vram = ram_mb * 65 // 100  # 65% of RAM, exact for huge figures too
    elif vram is not None:
        vram = _figure("vram_mb", vram)
    vram = vram or None
    if vram is None and gpu.get("vendor"):
        tier, params, note = None, None, ("GPU detected but usable VRAM unknown: no local model "
                                          "tier; cloud free tiers only")
    elif vram is None:
        tier, params, note = None, None, ("no GPU detected: cloud free tiers only; a CPU-only local "
                                          "model is too slow to size workers against")
    elif vram >= 20000:
        tier, params, note = "large", 32.0, "about a 32B q4 local model fits"
    elif vram >= 7000:
        tier, params, note = "medium", 8.0, "about an 8B q4 local model fits"
    elif vram >= 3500:
        tier, params, note = "small", 3.0, "about a 3B q4 local model fits"
    else:
        tier, params, note = None, None, "GPU has under 4 GB usable VRAM: no local model tier"
    if source == "unified" and vram:
        note += " (Apple unified memory: 65% of RAM counted as usable)"
    return {"recommended": tier is not None, "tier": tier, "max_params_b": params,
            "vram_mb": vram, "source": source, "note": note}


def _worker_mb(ram: int) -> int:
    return 256 if 0 < ram < 4096 else 512


def _reserve_mb(ram: int) -> int:
    # Reserve is 12.5% of RAM rounded to 128 MiB (half-to-even), computed in
    # integers so a huge-but-finite RAM figure cannot overflow float.
    blocks, rem = divmod(ram, 1024)
    if rem > 512 or (rem == 512 and blocks % 2):
        blocks += 1
    return min(4096, max(384, blocks * 128))


def _ram_cap(ram: int) -> int:
    return max(0, (ram - _reserve_mb(ram)) // _worker_mb(ram)) if ram else 0


def plan(facts: dict) -> dict:
    """Autoscaler numbers for these facts.  Deterministic and documented in INSTALL.md."""
    mem = facts["memory"]
    figures = {key: _figure(key, mem[key]) for key in ("effective_total_mb", "total_mb")
               if mem.get(key) is not None}
    ram = figures.get("effective_total_mb") or figures.get("total_mb") or 0
    logical_raw = facts["cpu"].get("logical")
    logical = 1 if logical_raw is None else max(1, _figure("logical", logical_raw))
    cgroup_mb = mem.get("cgroup_limit_mb")
    if cgroup_mb is not None:
        cgroup_mb = _figure("cgroup_limit_mb", cgroup_mb)

    # One worker per two logical CPUs, and one worker_mb of RAM each after reserve.
    worker_mb = _worker_mb(ram)
    reserve_mb = _reserve_mb(ram)
    cpu_cap = max(1, logical // 2)
    ram_cap = _ram_cap(ram)
    max_workers = max(1, min(cpu_cap, ram_cap or 1, MAX_WORKERS_LIMIT))

    notes = []
    if ram and ram_cap == 0:
        notes.append(f"RAM {ram} MB is below reserve {reserve_mb} + one worker of {worker_mb} MB; "
                     "the autoscaler will hold at its RAM safety cap")
    if facts.get("container") and cgroup_mb:
        notes.append(f"container memory limit {cgroup_mb} MB used instead of host RAM")
    ready = list(facts["keys"]["ready_providers"])
    if ready:
        notes.append("provider keys ready: " + ", ".join(ready))
    else:
        notes.append("no default provider has a key yet: add one to ~/.config/megacook/env")
    return {
        "min_workers": 1,
        "max_workers": max_workers,
        "worker_mb": worker_mb,
        "reserve_mb": reserve_mb,
        "caps": {"cpu": cpu_cap, "ram": ram_cap},
        "local_model": local_model_plan(facts.get("gpu") or {}, ram),
        "providers_ready": ready,
        "has_ready_provider": bool(ready),
        "notes": notes,
    }


def sizing_plan_report(facts: dict, pl: dict = None) -> dict:
    """Why the plan sizes to ``max_workers``, and what one more worker needs.

    ``plan()`` gives the numbers; this explains them: the binding
    constraint (cpu, ram, both, or the hard worker limit), committed vs
    headroom RAM (negative when the one-worker floor over-commits a tiny
    machine -- shown, not clamped away), unused CPU threads, and the
    exact extra RAM / logical CPUs the next worker would need.  The RAM
    figure is searched through the real sizing rules, so crossing the
    4096 MB worker-size threshold cannot quote extra RAM that buys
    nothing.  A supplied ``pl`` must match ``plan(facts)`` exactly, so a
    stale or doctored plan cannot be dressed up as this machine's report.
    Read-only; provider key values are never included.
    """
    expected = plan(facts)
    if pl is not None and pl != expected:
        raise ValueError("supplied plan does not match plan(facts)")
    pl = expected
    mem = facts["memory"]
    figures = {key: _figure(key, mem[key]) for key in ("effective_total_mb", "total_mb")
               if mem.get(key) is not None}
    ram = figures.get("effective_total_mb") or figures.get("total_mb") or 0
    logical_raw = facts["cpu"].get("logical")
    logical = 1 if logical_raw is None else max(1, _figure("logical", logical_raw))
    cpu_cap, ram_cap = pl["caps"]["cpu"], pl["caps"]["ram"]
    max_workers = pl["max_workers"]
    if ram_cap == 0:
        binding = "ram"
    elif max_workers == MAX_WORKERS_LIMIT and cpu_cap >= MAX_WORKERS_LIMIT \
            and ram_cap >= MAX_WORKERS_LIMIT:
        binding = "worker_limit"
    elif cpu_cap < ram_cap:
        binding = "cpu"
    elif ram_cap < cpu_cap:
        binding = "ram"
    else:
        binding = "cpu+ram"
    committed = pl["reserve_mb"] + max_workers * pl["worker_mb"]
    target = max_workers + 1
    # Minimal extra RAM whose own plan really reaches the target ram cap.
    # Bounded: reserve caps at 4096 and target <= MAX_WORKERS_LIMIT + 1, so
    # the search ends within ~21k single-MB steps even from zero RAM.
    grown = ram
    while _ram_cap(grown) < target:
        grown += 1
    additional_ram = grown - ram
    additional_cpus = max(0, 2 * target - logical)
    blocked = []
    if target > MAX_WORKERS_LIMIT:
        blocked.append("worker_limit")
    if additional_cpus:
        blocked.append("cpu")
    if additional_ram:
        blocked.append("ram")
    return {
        "max_workers": max_workers,
        "binding_constraint": binding,
        "caps": {"cpu": cpu_cap, "ram": ram_cap, "worker_limit": MAX_WORKERS_LIMIT},
        "ram_mb": ram,
        "worker_mb": pl["worker_mb"],
        "reserve_mb": pl["reserve_mb"],
        "committed_mb": committed,
        "headroom_mb": ram - committed,
        # Integer percent: a huge-but-finite RAM figure cannot overflow float.
        "ram_committed_pct": committed * 100 // ram if ram else None,
        "logical_cpus": logical,
        "cpu_threads_unused": max(0, logical - 2 * max_workers),
        "next_worker": {"target_workers": target, "blocked_by": blocked,
                        "additional_ram_mb": additional_ram,
                        "additional_logical_cpus": additional_cpus},
        "providers_ready": list(pl["providers_ready"]),
        "summary": (f"{max_workers} workers, bound by {binding} "
                    f"(cpu cap {cpu_cap}, ram cap {ram_cap}, limit {MAX_WORKERS_LIMIT}); "
                    f"{ram - committed} MB headroom after reserve + workers"),
    }


def format_sizing_plan(sizing: dict) -> str:
    """Human-readable sizing-plan report (see :func:`sizing_plan_report`)."""
    nxt = sizing["next_worker"]
    blocked = ", ".join(nxt["blocked_by"]) or "nothing"
    pct = sizing["ram_committed_pct"]
    return (
        f"sizing:  max_workers={sizing['max_workers']} "
        f"(cpu cap {sizing['caps']['cpu']}, ram cap {sizing['caps']['ram']}, "
        f"limit {sizing['caps']['worker_limit']})\n"
        f"binding: {sizing['binding_constraint']}\n"
        f"memory:  {sizing['committed_mb']} MB committed of {sizing['ram_mb']} MB"
        + (f" ({pct}%)" if pct is not None else "")
        + f", headroom {sizing['headroom_mb']} MB "
        f"(reserve {sizing['reserve_mb']} MB, worker {sizing['worker_mb']} MB)\n"
        f"cpu:     {sizing['logical_cpus']} logical, "
        f"{sizing['cpu_threads_unused']} threads unused by the sizing rule\n"
        f"next worker ({nxt['target_workers']}): blocked by {blocked}; needs "
        f"+{nxt['additional_ram_mb']} MB RAM, "
        f"+{nxt['additional_logical_cpus']} logical CPUs\n"
    )


def _edit_section(template_text: str, section: str, settings: dict) -> str:
    """Replace (or insert) ``key = value`` lines inside one ``[section]`` block."""
    lines = template_text.splitlines(keepends=True)
    header = f"[{section}]"
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == header)
    except StopIteration:
        raise ValueError(f"template has no {header} section") from None
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if lines[i].lstrip().startswith("["):
            end = i
            break
    block = lines[start + 1:end]
    remaining = dict(settings)
    for i, line in enumerate(block):
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        if key in remaining:
            block[i] = f"{key} = {remaining.pop(key)}\n"
    if remaining:
        insert = [f"{key} = {value}\n" for key, value in remaining.items()]
        block = insert + block
    return "".join(lines[:start + 1] + block + lines[end:])


def set_config_value(template_text: str, section: str, key: str, value) -> str:
    """Set one scalar in a section (value rendered as a TOML basic string)."""
    rendered = f'"{value}"' if isinstance(value, str) else value
    result = _edit_section(template_text, section, {key: rendered})
    parsed = tomllib.loads(result)[section]
    if parsed.get(key) != value:
        raise ValueError(f"{section}.{key} did not take the value {value!r}")
    return result


def apply_plan(template_text: str, settings: dict) -> str:
    """Rewrite the ``[autoscaler]`` keys in a config template and validate the result."""
    result = _edit_section(template_text, "autoscaler", settings)
    parsed = tomllib.loads(result)["autoscaler"]
    for key, value in settings.items():
        if parsed.get(key) != value:
            raise ValueError(f"autoscaler.{key} did not take the value {value!r}")
    return result


def report(facts: dict, pl: dict) -> str:
    """Short human summary printed by the installer and the CLI."""
    mem, cpu, gpu = facts["memory"], facts["cpu"], facts["gpu"]
    where = facts["flavor"]
    extra = [facts["init"]]
    if facts["container"]:
        extra.append("container")
    total = mem.get("effective_total_mb") or mem.get("total_mb")
    gpu_line = "none"
    if gpu.get("vendor"):
        vram = f", {gpu['vram_mb']} MB VRAM" if gpu.get("vram_mb") else ""
        gpu_line = f"{gpu['vendor']} {gpu['name'] or ''}{vram}".strip()
        if gpu.get("count", 1) > 1:
            gpu_line += f" x{gpu['count']}"
        if gpu.get("vram_source") == "unified":
            gpu_line += " (unified)"
    keys = facts["keys"]
    ready = ", ".join(keys["ready_providers"]) or "none"
    present = ", ".join(keys["present"]) or "none"
    notes = "".join(f"  - {n}\n" for n in pl["notes"])
    return (
        f"machine: {where}/{facts['arch']} (init: {', '.join(extra)})\n"
        f"cpu:     {cpu['logical']} logical threads" + (f", {cpu['physical']} cores" if cpu.get("physical") else "")
        + (f", {cpu['model']}" if cpu.get("model") else "") + "\n"
        f"memory:  {total} MB total" + (f" of {mem['total_mb']} MB host" if total != mem.get("total_mb") else "")
        + f", {mem.get('available_mb', 0)} MB available\n"
        f"gpu:     {gpu_line}\n"
        f"keys:    ready: {ready}; present: {present}\n"
        f"plan:    max_workers={pl['max_workers']} (cpu cap {pl['caps']['cpu']}, ram cap {pl['caps']['ram']}), "
        f"worker_mb={pl['worker_mb']}, reserve_mb={pl['reserve_mb']}, min_workers={pl['min_workers']}\n"
        f"local:   {pl['local_model']['note']}\n"
        f"notes:\n{notes}"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m megacook.resources",
                                     description="Detect CPU/RAM/GPU/keys and print the sizing plan")
    parser.add_argument("--json", action="store_true", help="print the facts, plan and sizing report as JSON")
    parser.add_argument("--sizing-plan", action="store_true",
                        help="print why the plan sizes as it does and what one more worker needs")
    parser.add_argument("--env-file", help="provider key file (default: MEGACOOK_ENV_FILE or ~/.config/megacook/env)")
    parser.add_argument("--env", action="store_true",
                        help="report key names from the environment only (skip the key file)")
    args = parser.parse_args(argv)
    env_file = "" if args.env else args.env_file
    if args.env:
        # An empty env_file path must mean "no file": point at a path that cannot exist.
        env_file = os.path.join(os.sep, "nonexistent", "megacook-env")
    facts = detect(env_file=env_file)
    pl = plan(facts)
    if args.json:
        print(json.dumps({"facts": facts, "plan": pl,
                          "sizing": sizing_plan_report(facts, pl)}, indent=2, sort_keys=True))
    elif args.sizing_plan:
        print(format_sizing_plan(sizing_plan_report(facts, pl)), end="")
    else:
        print(report(facts, pl), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
