#!/usr/bin/env python3
"""Fast-reply integration probe: ack + first-token through Cookie's router,
warm-pool executor and Milk's metrics harness."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from megacook.fastpath import FastPathRouter
from megacook.metrics_harness import MetricsHarness, RequestTimer
from megacook.warm_pool import WarmPool


def fake_tiny(text):
    time.sleep(0.02)
    return "Here is a short answer."

def heavy(text):
    time.sleep(0.3)
    return "heavy result for " + text[:20]

def main():
    harness = MetricsHarness()
    pool = WarmPool(max_workers=4)
    router = FastPathRouter(
        tiny_model=fake_tiny,
        heavy_handoff=heavy,
        status_provider=lambda: "all good",
        enabled=lambda: True,
        executor=pool,
    )
    # acks: the ack event is the content; first token == ack
    for i in range(200):
        timer = RequestTimer(harness); timer.dispatched()
        for ev in router.handle("yo"):
            if ev["type"] == "ack":
                timer.ack(); timer.first_token()
            elif ev["type"] == "done":
                timer.finish(0); break
    # chat: rules ack, then a fast tiny model streams a short reply
    for i in range(100):
        timer = RequestTimer(harness); timer.dispatched()
        out = 0
        for ev in router.handle("chat token " + str(i % 7)):
            if ev["type"] == "ack":
                timer.ack()
            elif ev["type"] == "chunk":
                if not getattr(timer, "_first", False):
                    timer.first_token(); timer._first = True
                out += max(1, len(ev.get("text", "").split()))
            elif ev["type"] == "done":
                timer.finish(out); break
    # status: rules-only chunk
    for i in range(50):
        timer = RequestTimer(harness); timer.dispatched()
        for ev in router.handle("status?"):
            if ev["type"] == "ack":
                timer.ack()
            elif ev["type"] == "chunk":
                if not getattr(timer, "_first", False):
                    timer.first_token(); timer._first = True
            elif ev["type"] == "done":
                timer.finish(1); break
    # heavy: ack only in the harness; completion tracked separately
    heavy_acks, heavy_done = [], 0
    for i in range(20):
        timer = RequestTimer(harness); timer.dispatched()
        for ev in router.handle("write a poem about the sea " + str(i)):
            if ev["type"] == "ack":
                heavy_acks.append(ev["ack_ms"])
            elif ev["type"] == "handoff":
                ev["future"].result(timeout=10); heavy_done += 1
                break
    report = harness.summary()
    report["heavy_handoffs_completed"] = heavy_done
    report["heavy_ack_ms_max"] = max(heavy_acks) if heavy_acks else None
    report["warm_pool_snapshot"] = pool.snapshot()
    print(json.dumps(report, indent=2, default=str))
    pool.shutdown()

if __name__ == "__main__":
    main()
