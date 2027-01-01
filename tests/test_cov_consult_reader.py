"""Behavioural coverage for megacook.consult.reader error and shaping paths."""
from __future__ import annotations

from megacook.consult import reader
from megacook.consult.errors import TransportError


class FakeClock:
    def __init__(self, start: float = 1_000_000.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(0.0, seconds)


ANSWER = (
    "MECHANISM: -O sets __debug__ false and drops assert statements. "
    "FALSIFIER: -O still raises AssertionError. TEST: python3 -O exits 0. "
    "PREDICTION: exit 0. CONFIDENCE: high - language reference."
)


class ScriptedTab:
    """Tab whose eval answers are keyed by the JS shape being asked about."""

    def __init__(self, **overrides):
        self.overrides = overrides
        self.composer = ""
        self.conversation = ""
        self.typed = []
        self.clicks = []
        self.screenshot_calls = 0

    def insert_text(self, text):
        self.typed.append(text)
        self.composer = text

    def press_enter(self):
        if self.composer:
            self.conversation = self.composer + "\n"
            self.composer = ""

    def click_xy(self, x, y):
        self.clicks.append((x, y))

    def eval(self, expression, timeout=None, await_promise=True):
        for key, value in self.overrides.items():
            if key in expression:
                return value(expression, timeout) if callable(value) else value
        if "'Show more'" in expression:
            return 0
        if "stop (generating" in expression:
            return False
        if "NO-COMPOSER" in expression:
            return "OK:TEXTAREA"
        if "__val(c).length" in expression and "Math.max" in expression:
            return len(self.composer)
        if "return {x:" in expression:
            return {"x": 10.0, "y": 20.0, "label": "send"}
        if "b.click()" in expression:
            return True
        if "t.includes(m)" in expression:
            return bool(self.conversation)
        if "lastIndexOf('MECHANISM:')" in expression:
            return "\n" + ANSWER
        raise AssertionError(f"unexpected JS: {expression[:100]}")

    def screenshot_png(self):
        self.screenshot_calls += 1
        return b"png"


# -- clean_answer / _drop_trailing_chips ------------------------------------------------

def test_clean_answer_drops_chrome_regex_lines():
    raw = (
        "Thinking for 4 seconds\n"
        "Analyzing request\n"
        "3 sources\n"
        "Show more\n"
        "Searched the web.\n"
        "MECHANISM: real answer text that stays.\n"
    )
    text = reader.clean_answer(raw)
    assert text == "MECHANISM: real answer text that stays."
    for junk in ("Thinking", "Analyzing", "3 sources", "Search"):
        assert junk not in text


def test_clean_answer_empty_and_none_return_empty_string():
    assert reader.clean_answer(None) == ""
    assert reader.clean_answer("") == ""


def test_drop_trailing_chips_handles_blank_lines_and_chips():
    text = "Real answer.\n\nExplore Python bytecode\nWrite a faster loop\n\n"
    assert reader._drop_trailing_chips(text) == "Real answer."
    # A chip ending in sentence punctuation is kept (could be real prose).
    kept = "Real answer.\nExplain why this works."
    assert reader._drop_trailing_chips(kept) == kept
    # Non-chip line stops the stripping even after blank lines.
    assert reader._drop_trailing_chips("A.\n\nJoin the army") == "A.\n\nJoin the army"


def test_shape_slice_requires_all_labels_in_order():
    assert reader._shape_slice("MECHANISM: x CONFIDENCE: low") is None
    out_of_order = ("CONFIDENCE: low MECHANISM: a FALSIFIER: b TEST: c PREDICTION: d")
    assert reader._shape_slice(out_of_order) is None


# -- wait_ready -------------------------------------------------------------------------

def test_wait_ready_retries_generic_exception_and_times_out():
    clock = FakeClock()
    calls = {"n": 0}

    class Tab:
        def eval(self, expression, timeout=None):
            calls["n"] += 1
            raise RuntimeError("navigation in flight")

    res = reader.wait_ready(Tab(), timeout=3, sleep=clock.sleep, clock=clock)
    assert res["ready"] is False
    assert res["reason"] == "no-composer"
    assert res["error"] == "navigation in flight"
    assert calls["n"] >= 2


def test_wait_ready_empty_info_times_out_with_default_reason():
    clock = FakeClock()

    class Tab:
        def eval(self, expression, timeout=None):
            return {}

    res = reader.wait_ready(Tab(), timeout=0, sleep=clock.sleep, clock=clock)
    assert res["ready"] is False
    assert res["reason"] == "no-composer"


# -- _marker_in_body --------------------------------------------------------------------

def test_marker_in_body_swallows_eval_exceptions():
    class Tab:
        def eval(self, expression, timeout=None):
            raise TransportError("tab gone")

    assert reader._marker_in_body(Tab(), "MARKER") is False


def test_marker_in_body_returns_truthiness_of_eval():
    class Tab:
        def eval(self, expression, timeout=None):
            assert "MARKER" in expression
            return 1

    assert reader._marker_in_body(Tab(), "MARKER", "END") is True


# -- submit_prompt ----------------------------------------------------------------------

def test_submit_prompt_composer_empty_after_insert_not_sent():
    class Tab:
        def eval(self, expression, timeout=None):
            if "NO-COMPOSER" in expression:
                return "OK:TEXTAREA"
            if "Math.max" in expression:
                return 0
            raise AssertionError("must stop after composer check")

        def insert_text(self, text):
            pass

        def press_enter(self):  # pragma: no cover - never reached
            raise AssertionError("must not press enter")

    res = reader.submit_prompt(Tab(), "hello", "x")
    assert res == {"status": "not-sent", "detail": "composer-empty-after-insert"}


def test_submit_prompt_js_click_fallback_when_click_does_not_deliver():
    clock = FakeClock()
    state = {"conversation": "", "composer": ""}

    class Tab:
        def eval(self, expression, timeout=None):
            if "NO-COMPOSER" in expression:
                return "OK:TEXTAREA"
            if "Math.max" in expression:
                return len(state["composer"])
            if "return {x:" in expression:
                return {"x": 5.0, "y": 6.0, "label": "send"}
            if "b.click()" in expression:
                state["conversation"] = state["composer"] + "\n"
                state["composer"] = ""
                return True
            if "t.includes(m)" in expression:
                return "x" in state["conversation"]
            raise AssertionError(expression[:80])

        def insert_text(self, text):
            state["composer"] = text

        def press_enter(self):
            state["composer"] += "\n"  # Enter inserts newline, does not send

        def click_xy(self, x, y):
            pass  # trusted click does not send

    res = reader.submit_prompt(Tab(), "hello x", "x", None,
                               sleep=clock.sleep, clock=clock)
    assert res["status"] == "delivered"
    assert res["submit"] == "click+js"


def test_submit_prompt_click_with_no_send_button_does_not_deliver():
    clock = FakeClock()
    state = {"composer": ""}

    class Tab:
        def eval(self, expression, timeout=None):
            if "NO-COMPOSER" in expression:
                return "OK:TEXTAREA"
            if "Math.max" in expression:
                return len(state["composer"])
            if "return {x:" in expression:
                return None
            if "b.click()" in expression:
                return False
            if "t.includes(m)" in expression:
                return False
            raise AssertionError(expression[:80])

        def insert_text(self, text):
            state["composer"] = text

        def press_enter(self):
            state["composer"] += "\n"

        def click_xy(self, x, y):
            pass

    res = reader.submit_prompt(Tab(), "hello", "x", None,
                               sleep=clock.sleep, clock=clock)
    assert res["status"] == "sent-unverified"
    assert res["delivered"] is False
    assert res["submit"] == "enter"


# -- read_answer ------------------------------------------------------------------------

def test_read_answer_survives_expand_slice_and_streaming_exceptions():
    clock = FakeClock()
    calls = {"slice": 0}

    class Tab:
        def eval(self, expression, timeout=None):
            if "'Show more'" in expression:
                raise RuntimeError("expand failed")
            if "lastIndexOf('MECHANISM:')" in expression:
                calls["slice"] += 1
                if calls["slice"] == 1:
                    raise RuntimeError("slice failed")
                return "\n" + ANSWER
            if "stop (generating" in expression:
                raise RuntimeError("streaming check failed")
            raise AssertionError(expression[:80])

    res = reader.read_answer(Tab(), "m", "e", timeout=60, poll=1, quiet_reads=2,
                             sleep=clock.sleep, clock=clock)
    assert res["status"] == "answered"
    assert calls["slice"] >= 2


def test_read_answer_timeout_with_no_text_returns_empty_partial():
    clock = FakeClock()

    class Tab:
        def eval(self, expression, timeout=None):
            if "'Show more'" in expression:
                return 0
            if "lastIndexOf('MECHANISM:')" in expression:
                return None
            if "stop (generating" in expression:
                return False
            raise AssertionError(expression[:80])

    res = reader.read_answer(Tab(), "m", "e", timeout=2, poll=1, quiet_reads=2,
                             sleep=clock.sleep, clock=clock)
    assert res["status"] == "sent-not-yet"
    assert res["text"] == ""
    assert res["quiet_reads"] == 0


# -- deliver_and_read -------------------------------------------------------------------

def test_deliver_and_read_wraps_submit_exceptions_as_not_sent():
    clock = FakeClock()

    class Tab:
        def eval(self, expression, timeout=None):
            raise TransportError("browser died")

    res = reader.deliver_and_read(Tab(), "prompt", "m", None,
                                  sleep=clock.sleep, clock=clock)
    assert res["status"] == "not-sent"
    assert res["delivered"] is False
    assert "TransportError: browser died" in res["detail"]


def test_deliver_and_read_returns_submit_failure_without_reading():
    clock = FakeClock()
    clock_sleep = clock.sleep

    class Tab:
        def eval(self, expression, timeout=None):
            if "NO-COMPOSER" in expression:
                return "NO-COMPOSER"
            raise AssertionError("must stop at focus")

    res = reader.deliver_and_read(Tab(), "prompt", "m", None,
                                  sleep=clock_sleep, clock=clock)
    assert res == {"status": "not-sent", "detail": "no-composer"}
