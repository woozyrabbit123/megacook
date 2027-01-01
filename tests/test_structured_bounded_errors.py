"""Issue #244 slice: huge integers / unbounded errors fail into repair.

Distinct from PR #313 (strict JSON: duplicate keys, NaN/Infinity, schema
recursion depth, enum bool/number) and PR #462 (offline validate CLI):
here the model-influenced value is well-formed JSON, but validation on
main either raises OverflowError on a huge integer or builds an
unbounded error list / error strings that then bloat the repair prompt.
Validation must instead return a bounded, non-empty error list (or a
clean pass for a legitimately huge in-range integer) so strict mode
repairs/fails over instead of crashing.
"""

from megacook import structured

HUGE = 10 ** 400  # valid JSON integer, too large for float()


def completion(content=None, tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message}]}


# -- huge integers: exact comparison, never OverflowError -------------------

def test_huge_int_is_a_valid_number_and_integer():
    assert structured.validate_schema(HUGE, {"type": "number"}) == []
    assert structured.validate_schema(HUGE, {"type": "integer"}) == []
    assert structured.validate_schema(-HUGE, {"type": "integer"}) == []


def test_huge_int_bounds_compare_exactly():
    assert structured.validate_schema(HUGE, {"maximum": 5})
    assert structured.validate_schema(-HUGE, {"minimum": -5})
    assert structured.validate_schema(5, {"minimum": HUGE})
    assert structured.validate_schema(5, {"maximum": -HUGE})
    assert structured.validate_schema(HUGE, {"minimum": 5, "maximum": HUGE * 2}) == []
    # Float bounds still work against huge ints (no float() conversion).
    assert structured.validate_schema(HUGE, {"maximum": 1e308})
    assert structured.validate_schema(HUGE, {"minimum": 1e308}) == []


def test_huge_int_in_json_schema_content_is_error_not_crash():
    body = {"response_format": {"type": "json_schema", "json_schema": {
        "schema": {"type": "object", "properties": {
            "x": {"type": "number", "maximum": 5}}}}}}
    errors, _ = structured.validate_completion(
        completion('{"x": ' + "9" * 400 + "}"), body)
    assert errors


def test_huge_int_in_tool_arguments_is_error_not_crash():
    body = {"tools": [{"function": {"name": "f", "parameters": {
        "type": "object", "properties": {"x": {"type": "integer",
                                               "maximum": 5}}}}}]}

    call = {"function": {"name": "f", "arguments": '{"x": ' + "9" * 400 + "}"}}
    errors, _ = structured.validate_completion(
        completion(tool_calls=[call]), body)
    assert errors


def test_bool_is_not_a_length_bound():
    # True/False are not JSON numbers; a malformed schema bound must not
    # silently become minLength=1 / maxLength=0.
    assert structured.validate_schema("", {"type": "string",
                                           "minLength": True}) == []
    assert structured.validate_schema("abc", {"type": "string",
                                              "maxLength": False}) == []


# -- bounded error count ------------------------------------------------------

def test_error_count_is_capped_for_huge_array():
    errors = structured.validate_schema(["x"] * 100_000,
                                        {"items": {"type": "integer"}})
    assert 0 < len(errors) <= structured.MAX_VALIDATION_ERRORS


def test_error_count_is_capped_for_huge_object_and_required():
    errors = structured.validate_schema(
        {f"k{i}": "x" for i in range(50_000)},
        {"type": "object", "additionalProperties": {"type": "integer"}})
    assert 0 < len(errors) <= structured.MAX_VALIDATION_ERRORS
    errors = structured.validate_schema(
        {}, {"required": [f"f{i}" for i in range(50_000)]})
    assert 0 < len(errors) <= structured.MAX_VALIDATION_ERRORS


def test_error_count_is_capped_for_many_tool_calls():
    body = {"tools": [{"function": {"name": "f",
                                    "parameters": {"type": "object"}}}]}
    calls = [{"function": {"name": "nope", "arguments": "{}"}}] * 50_000
    errors, _ = structured.validate_completion(
        completion(tool_calls=calls), body)
    assert 0 < len(errors) <= structured.MAX_VALIDATION_ERRORS


def test_valid_input_still_valid_after_caps():
    # 10k valid items (>> error cap) still pass; main's MAX_SCHEMA_NODES
    # work budget (100k, #313) deliberately fails larger inputs closed.
    assert structured.validate_schema([1] * 10_000,
                                      {"items": {"type": "integer"}}) == []


# -- bounded error text -------------------------------------------------------

def test_error_text_is_bounded_for_huge_values_and_names():
    cases = [
        structured.validate_schema("x" * 1_000_000, {"enum": ["a"]}),
        structured.validate_schema({"x" * 1_000_000: 1},
                                   {"additionalProperties": False}),
        structured.validate_schema(5, {"minimum": 10 ** 5000}),
        structured.validate_schema("abc", {"minLength": 10 ** 5000}),
    ]
    body = {"tools": [{"function": {"name": "f",
                                    "parameters": {"type": "object"}}}]}
    call = {"function": {"name": "x" * 1_000_000, "arguments": "{}"}}
    cases.append(structured.validate_completion(
        completion(tool_calls=[call]), body)[0])
    for errors in cases:
        assert errors
        assert all(len(e) <= structured.MAX_ERROR_CHARS for e in errors)


def test_repair_prompt_is_bounded_even_with_hostile_errors():
    work = {"messages": [{"role": "user", "content": "hi"}]}
    fixed = structured.repair_work(work, ["x" * 1_000_000] * 12,
                                   previous_content="y" * 100_000)
    prompt = fixed["messages"][-1]["content"]
    assert len(prompt) <= 12 * structured.MAX_ERROR_CHARS + 1000
    assert len(fixed["messages"][-2]["content"]) <= 4000
    # Original request untouched.
    assert work["messages"] == [{"role": "user", "content": "hi"}]
