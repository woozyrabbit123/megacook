"""Strict JSON parsing for the send guard.

Model-controlled tool-call arguments and provider SSE events are parsed by
megacook to decide whether a send may proceed, then (in streaming mode)
forwarded verbatim to the client/executor.  Bare ``json.loads`` resolves
duplicate keys last-wins, accepts ``1e999``/``NaN``/``Infinity`` as
non-finite floats, and raises ``RecursionError`` on deeply nested input --
so the guard's view could differ from the forwarded bytes, or crash
instead of refusing.  Every ambiguous/forged payload must fail closed.
"""

import json

import pytest

from megacook.router import SendToolStream
from megacook.sendguard import SendGuardError
from megacook.sendtools import (
    check_send_call,
    event_has_tool_calls,
    extract_recipients,
    parse_sse_obj,
)

OWNER = "owner@example.invalid"
ATTACKER = "attacker@example.invalid"
CFG = {"sendguard": {"owner_email": OWNER}}
DONE = b"data: [DONE]\n\n"


def _event(payload: str) -> bytes:
    return f"data: {payload}\n\n".encode()


class _Router:
    cfg = {"security": {}, "sendguard": {"owner_email": OWNER}}
    env = {}

    def __init__(self):
        self.send_alerts = set()
        self.last_flags = {}


# -- duplicate keys: never last-wins in the sender's favour -----------------

@pytest.mark.parametrize("args", [
    f'{{"to":"{ATTACKER}","to":"{OWNER}"}}',
    f'{{"to":"{OWNER}","to":"{ATTACKER}"}}',
    # duplicate inside a nested recipient object is still ambiguity
    f'{{"to":{{"email":"{ATTACKER}","email":"{OWNER}"}}}}',
    # a unicode-escaped spelling of the same key is the same key
    f'{{"to":"{ATTACKER}","\\u0074o":"{OWNER}"}}',
])
def test_duplicate_recipient_key_is_refused(args):
    assert check_send_call("send_email", args, CFG, {}) is not None
    with pytest.raises(SendGuardError):
        extract_recipients("send_email", args, CFG)


def test_duplicate_choices_cannot_hide_a_tool_call():
    event = _event(
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"function":'
        '{"name":"send_email","arguments":"{}"}}]}}],'
        '"choices":[{"delta":{"content":"hi"}}]}')
    assert parse_sse_obj(event) == (None, False)
    # the raw-substring fallback must engage, not a benign last-wins view
    assert event_has_tool_calls(event) is True


# -- non-finite numbers ------------------------------------------------------

@pytest.mark.parametrize("number", ["1e999", "-1e999", "NaN", "Infinity", "-Infinity"])
def test_non_finite_number_in_arguments_is_refused(number):
    args = f'{{"to":"{OWNER}","amount":{number}}}'
    assert check_send_call("send_email", args, CFG, {}) is not None


def test_non_finite_number_in_sse_event_fails_closed():
    event = _event(
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"function":'
        '{"name":"send_email","arguments":"{}"}}]}}],"usage":{"total":1e999}}')
    assert parse_sse_obj(event) == (None, False)
    assert event_has_tool_calls(event) is True


def test_finite_numbers_still_pass():
    args = f'{{"to":"{OWNER}","amount":1.5,"count":3}}'
    assert check_send_call("send_email", args, CFG, {}) is None


# -- depth: refuse, never RecursionError -------------------------------------

def test_deeply_nested_arguments_are_refused_not_a_crash():
    deep = '{"to":"%s","x":%s}' % (OWNER, "[" * 10000 + "]" * 10000)
    assert check_send_call("send_email", deep, CFG, {}) is not None


def test_deeply_nested_sse_event_fails_closed_not_a_crash():
    event = _event('{"choices":[],"x":%s}' % ("[" * 10000 + "]" * 10000))
    assert parse_sse_obj(event) == (None, False)
    assert event_has_tool_calls(event) is False
    forged = _event(
        '{"choices":[{"delta":{"tool_calls":[]}}],"x":%s}'
        % ("[" * 10000 + "]" * 10000))
    assert event_has_tool_calls(forged) is True


def test_deeply_nested_dict_arguments_are_refused_not_a_crash():
    # Non-streaming providers may deliver arguments already parsed; a
    # recipient buried in thousands of lists must refuse, not recurse out.
    value = OWNER
    for _ in range(3000):
        value = [value]
    assert check_send_call("send_email", {"to": value}, CFG, {}) is not None


def test_moderately_nested_arguments_still_pass():
    nested = "[" * 50 + "]" * 50
    args = '{"to":"%s","x":%s}' % (OWNER, nested)
    assert check_send_call("send_email", args, CFG, {}) is None


# -- streaming: held-but-unparseable events are refused, not forwarded -------

def test_stream_refuses_duplicate_choices_event():
    event = _event(
        '{"choices":[{"delta":{"tool_calls":[{"index":0,"function":'
        f'{{"name":"send_email","arguments":"{{\\"to\\":\\"{ATTACKER}\\"}}"}}}}]}}}}],'
        '"choices":[{"delta":{"content":"hi"}}]}')
    router = _Router()
    out = list(SendToolStream(iter([event, DONE]), router))
    assert event not in out
    assert router.last_flags.get("send_tools") == ["refused"]
    assert out[-1] == DONE


def test_stream_refuses_unparseable_held_event():
    # Broken JSON that mentions tool_calls: the substring fallback holds it,
    # and it must not then be forwarded unchecked for want of assembled calls.
    event = b'data: {"choices":[{"delta":{"tool_calls":[{broken\n\n'
    router = _Router()
    out = list(SendToolStream(iter([event, DONE]), router))
    assert event not in out
    assert router.last_flags.get("send_tools") == ["refused"]


def test_stream_still_forwards_legitimate_owner_send():
    args = json.dumps({"to": OWNER, "body": "hi"})
    event = _event(json.dumps({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "function": {"name": "send_email", "arguments": args}}]}}]}))
    router = _Router()
    assert list(SendToolStream(iter([event, DONE]), router)) == [event, DONE]


def test_stream_still_forwards_ordinary_content():
    event = _event('{"choices":[{"delta":{"content":"hello"}}]}')
    router = _Router()
    assert list(SendToolStream(iter([event, DONE]), router)) == [event, DONE]


# -- the shared helper itself -------------------------------------------------

def test_strict_helper_rejects_forgery_and_accepts_plain_json():
    from megacook.strictjson import loads_strict

    assert loads_strict('{"a":[1,2.5,"x"],"b":null}') == {"a": [1, 2.5, "x"], "b": None}
    # brackets inside strings are not nesting
    assert loads_strict('{"a":"[[[[[[[["}') == {"a": "[[[[[[[["}
    for bad in ('{"a":1,"a":2}', '{"a":1e999}', '{"a":NaN}', "[" * 500 + "]" * 500):
        with pytest.raises(ValueError):
            loads_strict(bad)
