from __future__ import annotations

import importlib
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

from .hooks import kill_and_reap
from .router import NoRedirect, remaining_capacity

log = logging.getLogger("megacook")

# Bounded grace for reaping a timed-out adapter command; see hooks.kill_and_reap.
_REAP_TIMEOUT_SECONDS = 5.0


class WorkerAdapter(Protocol):
    def queue_depth(self) -> int: ...
    def current_workers(self) -> int: ...
    def set_workers(self, n: int) -> None: ...


class AdapterNotConfigured(RuntimeError):
    pass


def parse_count(raw: str, path: str = ""):
    text = raw.strip()
    if path:
        value = json.loads(text)
        for part in path.split("."):
            value = value[int(part)] if isinstance(value, list) else value[part]
    else:
        value = json.loads(text)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("adapter must return a non-negative integer")
    return value


class GenericAdapter:
    """TODO: configure the real Hermes commands or API. None are assumed here."""

    def __init__(self, cfg):
        self.cfg = cfg["adapter"]
        self.kind = self.cfg["type"]
        self.timeout = cfg.get("adapter_timeout_seconds", 15)
        self.secret_names = cfg.get("_secret_names", [])
        # The adapter never sets more workers than the configured ceiling: a
        # hardcoded 8 here silently capped configs that legitimately ask for more.
        self.max_workers = cfg.get("_max_workers", 8)

    def validate(self):
        field = "command" if self.kind == "command" else "url"
        missing = [name for name in ("queue_depth", "current_workers", "set_workers")
                   if not self.cfg.get(name, {}).get(field)]
        for name in ("queue_depth", "current_workers", "set_workers"):
            value = str(self.cfg.get(name, {}).get(field, ""))
            if "TODO" in value:
                missing.append(name)
        if missing:
            raise AdapterNotConfigured(
                "TODO: configure autoscaler.adapter for Hermes: " + ", ".join(sorted(set(missing))))

    def _call(self, name, n=None):
        spec = self.cfg[name]
        if self.kind == "command":
            command = spec["command"]
            env = os.environ.copy()
            for secret_name in self.secret_names:
                env.pop(secret_name, None)
            if n is not None:
                env["MEGACOOK_WORKERS"] = str(n)
            if isinstance(command, str):
                args = ["/bin/sh", "-c", command.replace("{n}", str(n)) if n is not None else command]
            elif isinstance(command, list) and command and all(isinstance(x, str) for x in command):
                args = [x.replace("{n}", str(n)) if n is not None else x for x in command]
            else:
                raise ValueError(f"{name}.command must be a shell string or an argument array")
            proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True, env=env, start_new_session=True)
            try:
                stdout, _ = proc.communicate(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                kill_and_reap(proc, _REAP_TIMEOUT_SECONDS)
                raise RuntimeError(f"adapter {name} timed out") from None
            if proc.returncode:
                raise RuntimeError(f"adapter {name} exited with status {proc.returncode}")
            return stdout

        if self.kind == "http":
            url = spec["url"]
            parsed = urlsplit(url)
            if parsed.username or parsed.password or (
                parsed.scheme != "https" and not (
                    parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1"))
            ):
                raise ValueError("adapter URL must use HTTPS or loopback HTTP")
            headers = {"Accept": "application/json"}
            if spec.get("token_env"):
                token = os.environ.get(spec["token_env"])
                if not token:
                    raise RuntimeError(f"adapter token environment variable {spec['token_env']} is missing")
                headers["Authorization"] = f"Bearer {token}"
            data = None
            if n is not None:
                data = json.dumps({spec.get("body_field") or "workers": n}).encode()
                headers["Content-Type"] = "application/json"
            method = (spec.get("method") or ("POST" if n is not None else "GET")).upper()
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
            with opener.open(req, timeout=self.timeout) as resp:
                return resp.read(1024 * 1024).decode()
        raise ValueError(f"unsupported adapter type {self.kind}")

    def queue_depth(self):
        return parse_count(self._call("queue_depth"), self.cfg["queue_depth"].get("json_path", ""))

    def current_workers(self):
        return parse_count(self._call("current_workers"), self.cfg["current_workers"].get("json_path", ""))

    def set_workers(self, n):
        if isinstance(n, bool) or not isinstance(n, int) or not 0 <= n <= self.max_workers:
            raise ValueError(f"worker count must be an integer between 0 and {self.max_workers}")
        self._call("set_workers", n)


def make_adapter(cfg) -> WorkerAdapter:
    a = cfg["autoscaler"]
    if a["adapter"]["type"] == "plugin":
        module, sep, name = a["adapter"].get("plugin", "").partition(":")
        if not sep or not module or not name:
            raise AdapterNotConfigured("TODO: set autoscaler.adapter.plugin to module:Class")
        return getattr(importlib.import_module(module), name)(a)
    hidden = set()
    for p in cfg.get("providers", {}).values():
        hidden.update(p[k] for k in ("api_key_env", "account_id_env") if k in p)
    heartbeat = cfg.get("heartbeat") or {}
    if heartbeat.get("secret_env"):
        hidden.add(heartbeat["secret_env"])
    hidden.add("MEGACOOK_HEARTBEAT_SECRET")
    adapter = GenericAdapter({**a, "_secret_names": sorted(hidden),
                              "_max_workers": a["max_workers"]})
    adapter.validate()
    return adapter


def _macos_run(args):
    return subprocess.run(args, capture_output=True, text=True, timeout=10)


def _is_finite_non_negative(value) -> bool:
    """True only for a real, finite, non-negative measurement.

    Bool, non-numeric, nan/inf, negative and overflowing (e.g. 10**400)
    values are not measurements: comparisons against them are silently
    False, which would disable the RAM/load brakes instead of engaging
    them.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        number = float(value)
    except OverflowError:
        return False
    return math.isfinite(number) and number >= 0


def _parse_size_mb(raw: str):
    """'2048.00M' / '512K' / '2G' (sysctl vm.swapusage units) -> MiB."""
    raw = raw.strip()
    scale = {"K": 1 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}
    result = None
    for suffix in ("T", "G", "M", "K"):
        if raw.endswith(suffix):
            try:
                result = float(raw[:-1]) * scale[suffix]
            except ValueError:
                return None
            break
    else:
        try:
            result = float(raw) / (1024.0 * 1024.0)  # bare bytes
        except ValueError:
            return None
    # 'infM' / 'nanM' / '1e999M' parse as floats but are not sizes.
    return result if math.isfinite(result) else None


def read_memory_darwin(run=None):
    """macOS memory figures in the same shape as read_memory().

    Total from ``sysctl hw.memsize``; swap from ``sysctl vm.swapusage``;
    "available" approximates Linux MemAvailable as free + inactive +
    speculative + purgeable pages reported by ``vm_stat``.
    """
    run = run or _macos_run
    try:
        total = run(["sysctl", "-n", "hw.memsize"])
        if total.returncode != 0:
            raise RuntimeError("sysctl hw.memsize failed")
        total_mb = int((total.stdout or "").strip()) / (1024.0 * 1024.0)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError(f"cannot read macOS memory: {exc}") from None
    swap_total = swap_free = 0.0
    try:
        swap = run(["sysctl", "-n", "vm.swapusage"])
        body = swap.stdout or ""
        m = re.search(r"total\s*=\s*(\S+)", body)
        if m and _parse_size_mb(m.group(1)) is not None:
            swap_total = _parse_size_mb(m.group(1))
        m = re.search(r"free\s*=\s*(\S+)", body)
        if m and _parse_size_mb(m.group(1)) is not None:
            swap_free = _parse_size_mb(m.group(1))
    except (OSError, subprocess.SubprocessError):
        pass
    available = None
    try:
        stats = run(["vm_stat"])
        text = stats.stdout or ""
        page = re.search(r"page size of (\d+) bytes", text)
        page_size = int(page.group(1)) if page else 16384
        wanted = ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")
        pages = 0
        seen = 0
        for line in text.splitlines():
            key, _, rest = line.partition(":")
            if key.strip() in wanted:
                digits = "".join(ch for ch in rest if ch.isdigit())
                if digits:
                    pages += int(digits)
                    seen += 1
        if stats.returncode == 0 and seen:
            available = pages * page_size / (1024.0 * 1024.0)
    except (OSError, subprocess.SubprocessError):
        available = None
    if available is None:
        available = max(0.0, total_mb - 2048.0)
    return {"available_mb": available, "total_mb": total_mb,
            "swap_total_mb": swap_total, "swap_free_mb": swap_free}


def read_memory(path="/proc/meminfo"):
    if path == "/proc/meminfo" and not Path(path).exists() and sys.platform == "darwin":
        return read_memory_darwin()
    values = {}
    for line in Path(path).read_text().splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts:
            try:
                values[key] = int(parts[0]) / 1024.0
            except (OverflowError, ValueError):
                raise RuntimeError(f"invalid memory figure in {path}") from None
    if "MemAvailable" not in values:
        raise RuntimeError("MemAvailable missing from /proc/meminfo")
    return {
        "available_mb": values["MemAvailable"],
        "total_mb": values.get("MemTotal", 0.0),
        "swap_total_mb": values.get("SwapTotal", 0.0),
        "swap_free_mb": values.get("SwapFree", 0.0),
    }


def read_loadavg(path="/proc/loadavg"):
    """One-minute load average, or None when the host does not expose it."""
    try:
        load = float(Path(path).read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None
    # A nan/inf/negative reading is not a measurement; reporting it would
    # make `load > max_load` False and silently disable the load brake.
    return load if _is_finite_non_negative(load) else None


class Autoscaler:
    def __init__(self, cfg, store, adapter=None, memory=read_memory, env=None, ramp_on_start=False,
                 loadavg=read_loadavg):
        self.cfg = cfg
        self.a = cfg["autoscaler"]
        self.store = store
        self.adapter = adapter
        self.memory = memory
        self.env = env
        self.loadavg = loadavg
        self.pending_direction = 0
        self.pending_count = 0
        self.ramp_pending = bool(ramp_on_start)

    def reset(self):
        self.pending_direction = 0
        self.pending_count = 0

    def tick(self):
        a = self.a
        dry = a.get("dry_run", True) is not False
        try:
            if self.adapter is None:
                self.adapter = make_adapter(self.cfg)
            depth = self.adapter.queue_depth()
            current = self.adapter.current_workers()
            for value in (depth, current):
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError("adapter returned an invalid count")
            mem = self.memory()
            # Validate the memory figures like the adapter counts: a
            # non-finite/bool/negative figure must fail closed (no scaling
            # this cycle), not crash math.floor mid-tick or make the RAM
            # brake / swap-pressure comparisons silently False.
            # total_mb is optional (older callers omit it); the rest are not.
            if not isinstance(mem, dict):
                raise ValueError("memory reader returned an invalid result")
            for key in ("available_mb", "total_mb", "swap_total_mb", "swap_free_mb"):
                if key == "total_mb" and key not in mem:
                    continue
                if not _is_finite_non_negative(mem.get(key)):
                    raise ValueError(f"memory figure {key} is invalid")
        except Exception:
            self.reset()
            raise

        swap_total = mem["swap_total_mb"]
        swap_pressure = swap_total > 0 and (
            (swap_total - mem["swap_free_mb"]) / swap_total >= a["swap_pressure_fraction"])
        reserve = a["reserve_mb"] + (a["swap_extra_reserve_mb"] if swap_pressure else 0)
        # MemAvailable already excludes memory used by existing workers.
        ram_cap = max(0, current + math.floor((mem["available_mb"] - reserve) / a["worker_mb"]))

        pools = remaining_capacity(self.cfg, self.store, self.env)
        remaining = sum(p["remaining"] for p in pools)
        tasks = sum(p["remaining"] * p["pacing_factor"] for p in pools)
        tasks = tasks * a["quota_safety_fraction"] / a["requests_per_task"]
        quota_cap = math.floor(tasks)
        if quota_cap == 0 and remaining >= a["requests_per_task"]:
            # Let one worker make progress when a full task is affordable.
            quota_cap = 1

        # Worker-node registry capacity: connected nodes' advertised
        # cpu/ram counts toward cluster capacity (and the demand they
        # could absorb), stale/malformed nodes count zero.  There is no
        # remote dispatch yet, so node capacity must NOT raise the local
        # target -- those workers would run on this machine's RAM.  A
        # registry read failure counts zero, never crashes the tick.
        try:
            nodes_cfg = self.cfg.get("nodes")
            if not isinstance(nodes_cfg, dict):
                nodes_cfg = {}
            node_cap = self.store.node_capacity(
                stale_after=nodes_cfg.get("stale_after_seconds", 90),
                worker_mb=a["worker_mb"], reserve_mb=a["reserve_mb"])
            # A malformed registry summary must not inflate cluster cap or
            # poison the JSON decision: counts are bounded plain ints.
            for key in ("connected_nodes", "stale_nodes", "malformed_nodes",
                        "node_workers"):
                value = node_cap[key]
                if (isinstance(value, bool) or not isinstance(value, int)
                        or not 0 <= value <= 512 * 32):
                    raise ValueError(f"node capacity {key} is invalid")
            node_workers = node_cap["node_workers"]
            node_capacity_error = None
        except Exception as exc:  # noqa: BLE001 - fail closed, keep scaling locally
            node_cap = {"connected_nodes": 0, "stale_nodes": 0, "malformed_nodes": 0}
            node_workers = 0
            node_capacity_error = type(exc).__name__
        cluster_cap = min(a["max_workers"] + node_workers,
                          ram_cap + node_workers, quota_cap)

        safety = min(a["max_workers"], ram_cap, quota_cap)
        demand = math.ceil(depth / a["tasks_per_worker"])
        desired = max(a["min_workers"], min(a["max_workers"], demand))
        target = min(desired, safety)

        # Optional automatic back-off brakes. Each key is opt-in: absent means
        # the brake is disabled, so older configs keep their exact behaviour.
        brakes = []
        ram_used_fraction = None
        if mem.get("total_mb"):
            ram_used_fraction = 1.0 - mem["available_mb"] / mem["total_mb"]
            if a.get("ram_brake_fraction") is not None and ram_used_fraction >= a["ram_brake_fraction"]:
                brakes.append("ram")
        load1 = None
        if a.get("max_load") is not None:
            raw_load = self.loadavg()
            if raw_load is not None:
                if not _is_finite_non_negative(raw_load):
                    # Fail closed: an unreadable-as-a-number load (nan/inf/
                    # negative/bool) engages the brake instead of disabling
                    # it. load1 stays None so the decision stays valid JSON.
                    brakes.append("load")
                else:
                    load1 = raw_load
                    if load1 > a["max_load"]:
                        brakes.append("load")
        recent_rate_limits = None
        if a.get("rate_limit_brake") is not None:
            recent_rate_limits = self.store.recent_rate_limits(
                a.get("rate_limit_window_seconds", 600))
            if recent_rate_limits >= a["rate_limit_brake"]:
                brakes.append("rate_limits")
        if brakes:
            # At most halve the pool, never below one worker, and cut now
            # instead of waiting out the scale-down hysteresis.
            target = min(target, max(1, current // 2))

        apply = False
        reason = "unchanged"
        restart_ramp = False
        if self.ramp_pending:
            # After a process restart, start at the floor and ramp up later so a
            # restart storm cannot immediately restore a large worker pool.
            restart_ramp = True
            target = min(target, a["min_workers"])
            self.ramp_pending = False
            if target != current:
                apply, reason = True, "restart ramp: start low"
            else:
                reason = "restart ramp: already low"
            self.reset()
        elif target == current:
            self.reset()
        elif target < current and (current > safety or brakes):
            apply, reason = True, ("immediate brake: " + ",".join(brakes)) if brakes else (
                "immediate safety or ceiling reduction")
            self.reset()
        else:
            direction = 1 if target > current else -1
            if direction == self.pending_direction:
                self.pending_count += 1
            else:
                self.pending_direction, self.pending_count = direction, 1
            required = a["scale_up_cycles"] if direction > 0 else a["scale_down_cycles"]
            if self.pending_count >= required:
                apply, reason = True, "hysteresis satisfied"
                self.reset()
            else:
                reason = f"waiting for hysteresis ({self.pending_count}/{required})"

        decision = {
            "timestamp": self.store.clock(), "dry_run": dry,
            "queue_depth": depth, "current_workers": current, "target_workers": target,
            "ram_cap": ram_cap, "quota_cap": quota_cap,
            "remaining_daily_requests": remaining, "swap_pressure": swap_pressure,
            "reserve_mb": reserve, "apply": apply, "applied": False, "reason": reason,
            "restart_ramp": restart_ramp,
            "brakes": brakes, "ram_used_fraction": (
                round(ram_used_fraction, 4) if ram_used_fraction is not None else None),
            "load1": round(load1, 2) if load1 is not None else None,
            "recent_rate_limits": recent_rate_limits,
            "connected_nodes": node_cap["connected_nodes"],
            "stale_nodes": node_cap["stale_nodes"],
            "malformed_nodes": node_cap["malformed_nodes"],
            "node_workers": node_workers,
            "cluster_capacity_workers": cluster_cap,
            # Unmet demand connected nodes could absorb once dispatch
            # lands; counted now so status/doctor show real headroom.
            "node_absorbable_workers": min(
                node_workers, max(0, desired - target),
                max(0, cluster_cap - target)),
            "node_capacity_error": node_capacity_error,
        }
        if apply and not dry:
            self.adapter.set_workers(target)
            decision["applied"] = True
        self.store.set_state("autoscaler", json.dumps(decision))
        log.info("autoscaler %s", json.dumps(decision, sort_keys=True))
        return decision

    def run(self):
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        while not stop.is_set():
            try:
                self.tick()
            except AdapterNotConfigured as e:
                log.warning("%s", e)
                self.store.set_state("autoscaler", json.dumps({
                    "timestamp": self.store.clock(), "dry_run": self.a.get("dry_run", True),
                    "status": "adapter_not_configured", "message": str(e)}))
                if self.a.get("dry_run") is False:
                    # Live mode with no verified adapter: exit rather than silently doing nothing.
                    raise SystemExit(2)
            except Exception as e:
                log.error("autoscaler cycle failed (%s); no further action this cycle: %s",
                          type(e).__name__, e if isinstance(e, (ValueError, RuntimeError)) else "")
            stop.wait(self.a["interval_seconds"])
