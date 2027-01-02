import time

import pytest

from megacook.fastpath import FastPathRouter, classify, make_tiny_model


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def test_rules_classify_ack_status_chat_and_heavy():
    assert classify("yo") == "ack"
    assert classify("thanks bro") == "ack"
    assert classify("status?") == "status"
    assert classify("how's it going") == "status"
    assert classify("tell me a joke") == "chat"
    assert classify("fix the failing CI and push a PR") == "heavy"
    assert classify("```python\nprint(1)\n```") == "heavy"
    assert classify("x" * 500) == "heavy"


def test_ack_is_first_under_300ms_before_heavy_work_starts():
    clock = FakeClock()
    calls = []

    def heavy(text):
        calls.append(text)
        clock.advance(60)  # big model takes a minute
        return "done"

    router = FastPathRouter(heavy_handoff=heavy, clock=clock)
    stream = router.handle("build the thing")
    ack = next(stream)
    assert ack["type"] == "ack"
    assert ack["ack_ms"] < 300
    assert calls == []  # heavy work has not started before the ack
    events = list(stream)
    assert events[0]["type"] == "handoff"
    assert events[0]["future"].result(timeout=5) == "done"
    assert calls == ["build the thing"]
    router.close()


def test_status_answered_by_rules_without_any_model():
    router = FastPathRouter(
        tiny_model=lambda t: pytest.fail("tiny model must not run"),
        heavy_handoff=lambda t: pytest.fail("heavy must not run"),
        status_provider=lambda: "26 merged, burst staged",
    )
    events = list(router.handle("status?"))
    assert events[0]["type"] == "ack" and events[0]["ack_ms"] < 300
    assert "".join(e["text"] for e in events if e["type"] == "chunk") \
        == "26 merged, burst staged"


def test_chat_streams_tiny_model_chunks():
    router = FastPathRouter(tiny_model=lambda t: iter(["ha", "ha", " bro"]))
    events = list(router.handle("tell me a joke"))
    assert [e["text"] for e in events if e["type"] == "chunk"] == ["ha", "ha", " bro"]
    assert events[-1]["type"] == "done" and events[-1]["route"] == "chat"


def test_tiny_failure_fails_closed_to_heavy_handoff():
    def broken(text):
        raise RuntimeError("tiny down")

    router = FastPathRouter(tiny_model=broken, heavy_handoff=lambda t: "big answer")
    events = list(router.handle("tell me a joke"))
    assert events[0]["type"] == "ack"
    assert events[1]["type"] == "handoff"
    assert events[1]["future"].result(timeout=5) == "big answer"
    router.close()


def test_no_tiny_no_heavy_fails_closed_not_invented():
    events = list(FastPathRouter().handle("tell me a joke"))
    assert events[-1]["type"] == "error"


def test_disabled_gate_blocks_everything():
    router = FastPathRouter(tiny_model=lambda t: "hi", enabled=lambda: False)
    events = list(router.handle("yo"))
    assert events == [{"type": "error", "route": "disabled",
                       "text": "fast-path disabled"}]


@pytest.mark.parametrize("bad", ["", "   ", None, 42, "x" * 9000])
def test_malformed_input_fails_closed(bad):
    events = list(FastPathRouter(tiny_model=lambda t: "hi").handle(bad))
    assert events[-1]["type"] == "error"


def test_tiny_model_is_loopback_only_and_free():
    with pytest.raises(ValueError):
        make_tiny_model("https://api.example.com/v1", "tiny")
    with pytest.raises(ValueError):
        make_tiny_model("http://127.0.0.1:11434/v1", "big-cloud")
    seen = {}

    def transport(url, payload, timeout):
        seen.update(url=url, payload=payload, timeout=timeout)
        return {"choices": [{"message": {"content": "yo bro"}}]}

    tiny = make_tiny_model("http://127.0.0.1:11434/v1", "qwen-tiny",
                           transport=transport)
    assert "".join(tiny("yo")) == "yo bro"
    assert seen["timeout"] <= 0.3
    assert seen["payload"]["model"] == "qwen-tiny"


def test_real_ack_latency_well_under_budget():
    router = FastPathRouter(heavy_handoff=lambda t: time.sleep(0.5))
    start = time.perf_counter()
    ack = next(router.handle("build it"))
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert ack["ack_ms"] < 300 and elapsed_ms < 300
    router.close()
