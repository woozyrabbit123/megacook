from megacook import sendtools


def test_assemble_tool_calls_orders_ten_plus_indexes_numerically():
    n = 12
    delta_calls = [
        {"index": i, "id": f"call_{i}",
         "function": {"name": f"tool_{i}", "arguments": "{}"}}
        for i in range(n)
    ]
    chunks = [{"choices": [{"delta": {"tool_calls": delta_calls}}]}]
    calls = sendtools.assemble_tool_calls(chunks)
    assert [c["name"] for c in calls] == [f"tool_{i}" for i in range(n)]
    assert [c["id"] for c in calls] == [f"call_{i}" for i in range(n)]


def test_assemble_tool_calls_keeps_legacy_function_call_last():
    chunks = [
        {"choices": [{"delta": {"tool_calls": [
            {"index": i, "id": f"call_{i}",
             "function": {"name": f"tool_{i}", "arguments": "{}"}}
            for i in range(12)
        ]}}]},
        {"choices": [{"delta": {"function_call": {
            "name": "legacy_fn", "arguments": '{"a": 1}'}}}]},
    ]
    calls = sendtools.assemble_tool_calls(chunks)
    assert [c["name"] for c in calls] == [f"tool_{i}" for i in range(12)] + ["legacy_fn"]
    assert calls[-1] == {"id": "", "name": "legacy_fn", "arguments": '{"a": 1}'}
