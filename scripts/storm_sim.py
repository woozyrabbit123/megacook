#!/usr/bin/env python3
"""Deterministic 429-storm / slow-provider simulation for the adaptive router.

Runs the real Router and Store over an in-process fake transport and a simulated
clock, so there is no network, no real waiting and no configuration drift. The
same script measures the baseline (adaptive ordering off) and the adaptive router
(ordering on), and prints or emits JSON numbers for both.

Scenarios
  storm  OpenRouter (four free models) has warm history, then answers every call
         with 429 for the storm window; Gemini is healthy. Warm-up pins each
         OpenRouter model to seed a realistic per-model history; the measured
         phases only send model=auto.
  slow   Groq (one free model) is fast during warm-up, then degrades to 25 s per
         call for the degradation window; Gemini is healthy.

Usage (run from the checkout you want to measure):
  python scripts/storm_sim.py [--scenario storm|slow|all] [--adaptive on|off] [--json]

`--adaptive off` sets adaptive.enabled = false, which reproduces the previous
ordering on every commit that carries the flag. On a checkout without the
adaptive code the flag is ignored and the run is the baseline.
"""

import argparse
import json
import sys
import tempfile
import tomllib
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import megacook.router as router_mod  # noqa: E402
from megacook.config import DEFAULT_TEMPLATE, validate  # noqa: E402
from megacook.router import Router, RequestError  # noqa: E402
from megacook.store import Store  # noqa: E402

REQUEST = {"model": "auto", "messages": [{"role": "user", "content": "say hi"}]}

STORM_OR = [
    "recursive/flint-v1.1:free",
    "example/second:free",
    "example/third:free",
    "example/fourth:free",
]
STORM_PROVIDERS = [
    # (provider, models, warm latency, fault latency, healthy latency, status in fault phase)
    ("openrouter", STORM_OR, 0.2, 0.1, 0.25, 429),
    ("gemini", ["gemini-3.5-flash-lite"], 0.6, 0.6, 0.6, 429),
]
SLOW_GROQ = ["openai/gpt-oss-20b"]
SLOW_PROVIDERS = [
    # groq (a free provider that accepts the same requests as Gemini) is fast
    # during warm-up and then degrades to 25 s per call for the fault window.
    ("groq", SLOW_GROQ, 0.2, 25.0, 0.2, 200),
    ("gemini", ["gemini-3.5-flash-lite"], 0.6, 0.6, 0.6, 200),
]

# scenario -> (request phases, call outcomes)
# A phase is (name, count, mode, kind, pin_provider):
#   mode "pin"  sends a model of pin_provider explicitly (seeds history only)
#   mode "auto" sends model=auto (the measured traffic)
#   kind selects the latency/status column for every provider not under fault.
PLANS = {
    "storm": {
        "providers": STORM_PROVIDERS,
        "fault": "openrouter",
        "phases": [
            ("warmup", 80, "pin", "healthy", "openrouter"),
            ("storm", 40, "auto", "fault", None),
            ("recovery", 5, "auto", "healthy", None),
            ("settled", 3, "auto", "healthy", None),
        ],
        "settle_wait": 180.0,
    },
    "slow": {
        "providers": SLOW_PROVIDERS,
        "fault": "groq",
        "phases": [
            ("warmup", 10, "pin", "healthy", "groq"),
            ("degraded", 20, "auto", "fault", None),
            ("recovery", 5, "auto", "healthy", None),
        ],
        "settle_wait": 0.0,
    },
}


class Sim:
    """Simulated clock: the store clock and the router's monotonic source."""

    def __init__(self):
        self.t = 1_800_000_000.0
        self.t0 = self.t
        self.phase = "warmup"
        self.kind = "healthy"

    def clock(self):
        return self.t

    def monotonic(self):
        return self.t

    def time(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


class FakeResp:
    def __init__(self, status, payload, headers=None):
        self.status = status
        self.headers = headers or {}
        self._payload = payload

    def read(self, n=-1):
        return json.dumps(self._payload).encode()

    def close(self):
        pass


class FakeTransport:
    def __init__(self, sim, plan):
        self.sim = sim
        self.plan = plan
        self.specs = {name: spec for name, *spec in plan["providers"]}
        self.calls = []

    def __call__(self, provider, url, payload, headers, timeout):
        mid = payload.get("model", "")
        _, warm_lat, fault_lat, healthy_lat, fault_status = self.specs[provider]
        sim = self.sim
        if sim.kind == "fault" and provider == self.plan["fault"]:
            latency = fault_lat
            status = fault_status
        elif sim.kind == "fault":
            latency = healthy_lat
            status = 200
        else:
            latency = warm_lat if sim.phase == "warmup" else healthy_lat
            status = 200
        started = sim.t
        sim.advance(latency)
        self.calls.append({"provider": provider, "model": mid, "status": status,
                           "at": started, "latency": latency})
        if status == 200:
            body = {
                "id": "sim", "object": "chat.completion", "model": mid,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "hi"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            }
            return FakeResp(200, body, {"Content-Type": "application/json"})
        return FakeResp(status, {"error": {"message": f"simulated {status}"}},
                        {"Content-Type": "application/json", "Retry-After": "1"})


def build_cfg(tmp, plan_name, adaptive):
    spec = PLANS[plan_name]
    with DEFAULT_TEMPLATE.open("rb") as fh:
        raw = tomllib.load(fh)
    keep = {name for name, *_ in spec["providers"]}
    providers = {name: raw["providers"][name] for name in keep}
    for name, models, *_ in spec["providers"]:
        stanza = providers[name]
        stanza["enabled"] = True
        template_models = {m["id"]: m for m in stanza["models"]}
        stanza["models"] = []
        for mid in models:
            m = dict(template_models.get(mid) or template_models[list(template_models)[0]])
            m["id"] = mid
            # The simulation measures routing, not the small live free-tier
            # quotas: give every simulated provider ample room for the run.
            m["rpm"] = 1000
            m["daily"] = 5000
            stanza["models"].append(m)
        stanza["rpm"] = 1000
        stanza["daily"] = 5000
    raw["providers"] = providers
    raw["routing"]["prefer"] = {}
    raw.setdefault("adaptive", {})["enabled"] = adaptive
    raw["server"]["state_dir"] = str(Path(tmp) / "state")
    raw.setdefault("cache", {})["enabled"] = False
    raw.setdefault("autoscaler", {})["pacing_minutes"] = 0
    raw.setdefault("security", {})["kill_switch_path"] = str(Path(tmp) / "kill-switch")
    return validate(raw)


def env_for(plan_name):
    env = {"MEGACOOK_OWNER_EMAIL": "owner@example.invalid"}
    for name, *_ in PLANS[plan_name]["providers"]:
        env["OPENROUTER_API_KEY" if name == "openrouter" else
            ("GROQ_API_KEY" if name == "groq" else "GEMINI_API_KEY")] = "sim-key"
    return env


def run_scenario(plan_name, adaptive=True):
    spec = PLANS[plan_name]
    with tempfile.TemporaryDirectory(prefix="mc-storm-") as tmp:
        cfg = build_cfg(tmp, plan_name, adaptive)
        sim = Sim()
        store = Store(cfg, sim.clock)
        transport = FakeTransport(sim, spec)
        router = Router(cfg, store, transport=transport, env=env_for(plan_name),
                        rand=lambda: 0.5)
        real_time = router_mod.time
        router_mod.time = sim
        requests = []
        try:
            for phase, count, mode, kind, pin_provider in spec["phases"]:
                sim.phase, sim.kind = phase, kind
                for i in range(count):
                    if mode == "pin":
                        provider, models, *_ = next(p for p in spec["providers"]
                                                    if p[0] == pin_provider)
                        body = {"model": f"{provider}/{models[i % len(models)]}",
                                "messages": REQUEST["messages"]}
                    else:
                        body = REQUEST
                    started = sim.t
                    call_start = len(transport.calls)
                    ok, selected, error = True, None, None
                    try:
                        selected, _ = router.complete(body)
                    except RequestError as exc:
                        ok, error = False, str(exc)
                    requests.append({"phase": phase, "ok": ok, "model": selected,
                                     "latency": round(sim.t - started, 3), "error": error,
                                     "call_start": call_start,
                                     "call_end": len(transport.calls)})
                if phase != spec["phases"][-1][0]:
                    next_phase = spec["phases"][[p[0] for p in spec["phases"]].index(phase) + 1][0]
                    if next_phase == "settled" and spec["settle_wait"]:
                        sim.advance(spec["settle_wait"])
            summary = summarise(plan_name, adaptive, requests, transport.calls, sim)
            summary["phase_metrics"] = phase_metrics(requests, transport.calls, spec)
            summary["provider_health"] = store.provider_health()
        finally:
            router_mod.time = real_time
    return summary


def summarise(plan_name, adaptive, requests, calls, sim):
    status = Counter(str(c["status"]) for c in calls)
    latencies = [r["latency"] for r in requests]
    measured = [r for r in requests if r["phase"] not in ("warmup",)]
    measured_lat = [r["latency"] for r in measured]
    return {
        "scenario": plan_name,
        "adaptive": adaptive,
        "requests": len(requests),
        "measured_requests": len(measured),
        "ok": sum(1 for r in requests if r["ok"]),
        "failed": sum(1 for r in requests if not r["ok"]),
        "upstream_calls": len(calls),
        "status_counts": dict(status),
        "rate_limited_calls": status.get("429", 0),
        "calls_by_provider": dict(Counter(c["provider"] for c in calls)),
        "served_by_provider": dict(Counter(c["provider"] for c in calls if c["status"] == 200)),
        "total_latency_seconds": round(sum(latencies), 3),
        "measured_latency_seconds": round(sum(measured_lat), 3),
        "measured_mean_latency_seconds": (round(sum(measured_lat) / len(measured_lat), 3)
                                          if measured_lat else None),
        "sim_seconds": round(sim.t - sim.t0, 3),
    }


def phase_metrics(requests, calls, spec):
    by_phase = {}
    for entry in spec["phases"]:
        phase = entry[0]
        reqs = [r for r in requests if r["phase"] == phase]
        if reqs:
            lo = min(r["call_start"] for r in reqs)
            hi = max(r["call_end"] for r in reqs)
            phase_calls = calls[lo:hi]
        else:
            phase_calls = []
        status = Counter(str(c["status"]) for c in phase_calls)
        by_phase[phase] = {
            "requests": len(reqs),
            "ok": sum(1 for r in reqs if r["ok"]),
            "failed": sum(1 for r in reqs if not r["ok"]),
            "upstream_calls": len(phase_calls),
            "status_counts": dict(status),
            "calls_by_provider": dict(Counter(c["provider"] for c in phase_calls)),
            "latency_seconds": round(sum(r["latency"] for r in reqs), 3),
            "mean_latency_seconds": (round(sum(r["latency"] for r in reqs) / len(reqs), 3)
                                     if reqs else None),
            "models": dict(Counter(r["model"] for r in reqs if r["model"])),
        }
    return by_phase


def print_table(results):
    for r in results:
        print(f"{r['scenario']:6} adaptive={'on ' if r['adaptive'] else 'off'} "
              f"requests={r['requests']} ok={r['ok']} failed={r['failed']} "
              f"upstream_calls={r['upstream_calls']} 429s={r['rate_limited_calls']} "
              f"measured_latency={r['measured_latency_seconds']}s "
              f"served_by={r['served_by_provider']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenario", choices=["storm", "slow", "all"], default="all")
    ap.add_argument("--adaptive", choices=["on", "off"], default="on")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    names = ["storm", "slow"] if args.scenario == "all" else [args.scenario]
    results = [run_scenario(name, adaptive=(args.adaptive == "on")) for name in names]
    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True))
    else:
        print_table(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
