"""Strict JSON parsing + bounded schema recursion (issue #298).

The structured-output gate must fail closed: duplicate object keys and
non-JSON constants (NaN/Infinity) are validation errors, never silently
last-wins/accepted, and a deeply nested schema+value returns errors
instead of raising RecursionError. Enum matching must not conflate the
JSON types boolean and number.
"""

from megacook.structured import validate_completion, validate_schema

TOOL_BODY = {
    "tools": [{
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {
                "type": "object",
                "properties": {"x": {"type": "number"}},
                "required": ["x"],
            },
        },
    }],
}

TOOL_BODY_NO_SCHEMA = {
    "tools": [{"type": "function", "function": {"name": "f"}}],
}


def tool_completion(arguments):
    return {"choices": [{"message": {"tool_calls": [
        {"function": {"name": "f", "arguments": arguments}}]}}]}


def content_completion(content):
    return {"choices": [{"message": {"content": content}}]}


JSON_OBJECT_BODY = {"response_format": {"type": "json_object"}}
JSON_SCHEMA_BODY = {
    "response_format": {
        "type": "json_schema",
        "json_schema": {"name": "s", "schema": {
            "type": "object",
            "properties": {"a": {"type": "number"}},
        }},
    },
}


# --- duplicate keys: tool arguments -------------------------------------

def test_tool_arguments_duplicate_keys_rejected():
    errors, _ = validate_completion(
        tool_completion('{"x": 1, "x": 999}'), TOOL_BODY)
    assert errors


def test_tool_arguments_nested_duplicate_keys_rejected():
    errors, _ = validate_completion(
        tool_completion('{"x": 1, "y": {"a": 1, "a": 2}}'), TOOL_BODY)
    assert errors


def test_tool_arguments_duplicate_keys_rejected_without_schema():
    errors, _ = validate_completion(
        tool_completion('{"x": 1, "x": 2}'), TOOL_BODY_NO_SCHEMA)
    assert errors


# --- non-finite constants: tool arguments --------------------------------

def test_tool_arguments_nan_rejected_without_schema():
    errors, _ = validate_completion(
        tool_completion('{"x": NaN}'), TOOL_BODY_NO_SCHEMA)
    assert errors


def test_tool_arguments_infinity_rejected_without_schema():
    for args in ('{"x": Infinity}', '{"x": -Infinity}'):
        errors, _ = validate_completion(
            tool_completion(args), TOOL_BODY_NO_SCHEMA)
        assert errors, args


def test_tool_arguments_valid_still_passes():
    errors, _ = validate_completion(tool_completion('{"x": 1.5}'), TOOL_BODY)
    assert errors == []


# --- duplicate keys / constants: JSON content ----------------------------

def test_json_object_content_duplicate_keys_rejected():
    errors, _ = validate_completion(
        content_completion('{"a": 1, "a": 2}'), JSON_OBJECT_BODY)
    assert errors


def test_json_object_content_nested_duplicate_keys_rejected():
    errors, _ = validate_completion(
        content_completion('{"a": {"b": 1, "b": 2}}'), JSON_OBJECT_BODY)
    assert errors


def test_json_object_content_non_finite_rejected():
    for content in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
        errors, _ = validate_completion(
            content_completion(content), JSON_OBJECT_BODY)
        assert errors, content


def test_json_schema_content_duplicate_keys_rejected():
    errors, _ = validate_completion(
        content_completion('{"a": 1, "a": 2}'), JSON_SCHEMA_BODY)
    assert errors


def test_fenced_content_duplicate_keys_rejected_and_not_normalised():
    obj = content_completion('```json\n{"a": 1, "a": 2}\n```')
    errors, normalised = validate_completion(obj, JSON_OBJECT_BODY)
    assert errors
    assert normalised is obj


def test_fenced_content_non_finite_rejected():
    errors, _ = validate_completion(
        content_completion('```json\n{"a": NaN}\n```'), JSON_OBJECT_BODY)
    assert errors


def test_json_content_valid_still_passes_and_fence_normalises():
    errors, _ = validate_completion(
        content_completion('{"a": 1}'), JSON_OBJECT_BODY)
    assert errors == []
    errors, normalised = validate_completion(
        content_completion('```json\n{"a": 1}\n```'), JSON_OBJECT_BODY)
    assert errors == []
    assert normalised["choices"][0]["message"]["content"] == '{"a": 1}'


# --- bounded schema recursion --------------------------------------------

def _nested(depth):
    value, schema = {}, {"type": "object", "properties": {}}
    vcur, scur = value, schema
    for _ in range(depth):
        vcur["a"] = {}
        vcur = vcur["a"]
        nxt = {"type": "object", "properties": {}}
        scur["properties"]["a"] = nxt
        scur = nxt
    return value, schema


def _deep_object_has_errors(depth):
    value, schema = _nested(depth)
    return bool(validate_schema(value, schema))


def test_deeply_nested_schema_and_value_returns_errors_not_crash():
    # 300 levels is past the documented cap but shallow enough that a
    # regression fails cleanly instead of blowing up pytest's repr.
    assert _deep_object_has_errors(300)


def test_moderately_nested_schema_and_value_still_validates():
    value, schema = _nested(50)
    assert validate_schema(value, schema) == []


def test_deeply_nested_arrays_return_errors_not_crash():
    value, schema = [], {"type": "array", "items": {}}
    vcur, scur = value, schema
    for _ in range(300):
        nxt_v, nxt_s = [], {"type": "array", "items": {}}
        vcur.append(nxt_v)
        vcur = nxt_v
        scur["items"] = nxt_s
        scur = nxt_s
    assert bool(validate_schema(value, schema))


# --- enum bool/number conflation ------------------------------------------

def test_enum_boolean_does_not_match_integer():
    assert validate_schema(1, {"enum": [True]})
    assert validate_schema(0, {"enum": [False]})


def test_enum_number_does_not_match_boolean():
    assert validate_schema(True, {"enum": [1]})
    assert validate_schema(False, {"enum": [0]})


def test_enum_exact_matches_still_pass():
    assert validate_schema(True, {"enum": [True]}) == []
    assert validate_schema(1, {"enum": [1]}) == []
    assert validate_schema(1.0, {"enum": [1]}) == []
    assert validate_schema("a", {"enum": ["a", "b"]}) == []
    assert validate_schema(None, {"enum": [None]}) == []


def test_deeply_nested_json_content_returns_errors_not_crash():
    content = '{"a": ' + "[" * 5000 + "]" * 5000 + "}"
    errors, _ = validate_completion(
        content_completion(content), JSON_OBJECT_BODY)
    assert bool(errors)


def test_deeply_nested_tool_arguments_returns_errors_not_crash():
    arguments = '{"x": ' + "[" * 5000 + "]" * 5000 + "}"
    errors, _ = validate_completion(
        tool_completion(arguments), TOOL_BODY_NO_SCHEMA)
    assert bool(errors)


def test_enum_deeply_nested_value_returns_errors_not_crash():
    value = current = []
    for _ in range(5000):
        nxt = []
        current.append(nxt)
        current = nxt
    assert bool(validate_schema(value, {"enum": [[1]]}))


def test_brackets_inside_strings_do_not_count_toward_depth():
    import json as _json
    content = _json.dumps({"a": "[" * 5000 + '"}' + "]" * 5000})
    errors, _ = validate_completion(
        content_completion(content), JSON_OBJECT_BODY)
    assert errors == []


# --- Milk review #313: overflow floats + bounded work -------------------

def test_tool_arguments_overflow_float_rejected_without_schema():
    for args in ('{"x": 1e999}', '{"x": -1e999}'):
        errors, _ = validate_completion(
            tool_completion(args), TOOL_BODY_NO_SCHEMA)
        assert errors, args


def test_json_object_content_overflow_float_rejected():
    for content in ('{"a": 1e999}', '{"a": -1e999}',
                    '```json\n{"a": 1e999}\n```'):
        errors, _ = validate_completion(
            content_completion(content), JSON_OBJECT_BODY)
        assert errors, content


def test_anyof_binary_schema_work_is_bounded():
    import time
    schema = {"type": "string"}
    for _ in range(25):
        schema = {"anyOf": [schema, schema]}
    started = time.monotonic()
    errors = validate_schema(123, schema)
    assert time.monotonic() - started < 5
    assert errors  # fails closed, never hangs / silently passes


def test_huge_int_value_does_not_crash_number_check():
    errors = validate_schema(10 ** 400, {"type": "number", "minimum": 0})
    assert isinstance(errors, list)
