"""Structured-output validation shared by the router and the vibe client.

Issue #244. Pure standard-library helpers, no I/O: capability declarations,
a documented subset of JSON Schema, single-fence normalisation, and
validation of a chat completion against the request that produced it
(``response_format`` plus tool-call names/arguments).

Documented JSON Schema subset: ``type``, ``properties``, ``required``,
``additionalProperties`` (boolean or schema), ``items``, ``enum``,
``anyOf``, ``minimum``/``maximum`` and ``minLength``/``maxLength``.
Keywords outside the subset are ignored, never treated as failures, so a
schema using e.g. ``pattern`` still validates on the supported keywords.

JSON text from the model (tool-call arguments, JSON content) is parsed
strictly: duplicate object keys and the non-JSON constants ``NaN`` /
``Infinity`` / ``-Infinity`` are validation errors, never silently
last-wins or accepted, and over-deep nesting returns errors instead of
raising. Schema validation recursion is likewise depth-capped.
"""

from __future__ import annotations

import copy
import json
import math
import re

CAPABILITIES = frozenset({"tools", "json_object", "json_schema"})

# Bounds on validation output. Errors drive the repair prompt (which uses
# at most 12), so a hostile or broken completion must not be able to make
# validation build an unbounded list of unbounded strings. Caps are
# generous relative to that prompt; hitting one still leaves a non-empty
# error list, so strict mode repairs/fails over exactly as before.
MAX_VALIDATION_ERRORS = 100
MAX_ERROR_CHARS = 500


def _truncate(text, limit=MAX_ERROR_CHARS):
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _short_repr(value, limit=200, _depth=0):
    """Bounded repr that never materialises a huge string.

    A plain ``repr`` of a 1M-char string (or ``str`` of a 5000-digit int,
    which also trips Python's int-to-string digit limit) would bloat or
    crash the very error meant to report the problem.
    """
    if isinstance(value, str):
        return _truncate(repr(value[:limit]), limit)
    if isinstance(value, bool) or value is None or isinstance(value, float):
        return repr(value)
    if isinstance(value, int):
        if value.bit_length() <= 256:
            return str(value)
        digits = int(value.bit_length() * 0.30103) + 1
        sign = "negative " if value < 0 else ""
        return f"<{sign}integer with about {digits} digits>"
    if isinstance(value, (list, tuple)):
        if _depth > 10:  # deeply nested/cyclic: never recurse unbounded
            return "<nested list>"
        inner = ", ".join(_short_repr(item, 60, _depth + 1)
                          for item in value[:10])
        if len(value) > 10:
            inner += ", ..."
        return _truncate(f"[{inner}]", limit)
    if isinstance(value, dict):
        if _depth > 10:
            return "<nested dict>"
        inner = ", ".join(
            f"{_short_repr(k, 60, _depth + 1)}: "
            f"{_short_repr(v, 60, _depth + 1)}"
            for k, v in list(value.items())[:10])
        if len(value) > 10:
            inner += ", ..."
        return _truncate("{" + inner + "}", limit)
    return _truncate(repr(value), limit)


def _short_name(name, limit=120):
    """Bounded form of a (possibly huge) key/tool name for paths/errors."""
    return _truncate(name, limit) if isinstance(name, str) else _short_repr(name, limit)


def _add_error(errors, message):
    """Append one bounded error unless the cap is already reached."""
    if len(errors) < MAX_VALIDATION_ERRORS:
        errors.append(_truncate(message))


def _extend_errors(errors, new_errors):
    """Extend with bounded errors up to the cap; True when cap reached."""
    for message in new_errors:
        if len(errors) >= MAX_VALIDATION_ERRORS:
            return True
        errors.append(_truncate(message))
    return len(errors) >= MAX_VALIDATION_ERRORS


_FENCE_RE = re.compile(r"```([A-Za-z0-9_-]*)\n(.*)\n```", re.S)

# Generous for real schemas/answers (the shipped tests nest ~5 deep) while
# keeping validation recursion far from the interpreter limit, so a deeply
# nested schema+value fails closed with an error instead of RecursionError.
MAX_SCHEMA_DEPTH = 100
# Total validate_schema node visits: depth alone does not bound work
# (a binary anyOf re-validates exponentially in its depth).
MAX_SCHEMA_NODES = 100_000
# Bracket nesting cap for model JSON text: far beyond real answers, far
# below anything that stresses downstream recursive consumers.
MAX_JSON_DEPTH = 200


def _strict_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate object key {key!r}")
        obj[key] = value
    return obj


def _reject_constant(name):
    raise ValueError(f"non-JSON constant {name}")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        # 1e999 overflows to inf without parse_constant ever firing.
        raise ValueError(f"non-finite JSON number {text}")
    return value


def _check_json_depth(text):
    depth = 0
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise ValueError(
                    f"JSON nesting exceeds {MAX_JSON_DEPTH} levels")
        elif char in "]}":
            depth -= 1


def _strict_json_loads(text):
    """json.loads, but duplicate keys / NaN / Infinity are errors.

    Raises ValueError (never RecursionError) on any invalid input.
    """
    _check_json_depth(text)
    try:
        return json.loads(text, object_pairs_hook=_strict_object,
                          parse_constant=_reject_constant,
                          parse_float=_finite_float)
    except RecursionError:
        raise ValueError("JSON nesting too deep") from None


def _bounded_repr(value, limit=256) -> str:
    """Short repr that fails closed on hostile nesting instead of raising RecursionError."""
    try:
        text = repr(value)
    except RecursionError:
        return f"<{type(value).__name__} repr depth exceeded>"
    return text if len(text) <= limit else text[:limit] + "..."


def _json_equal(value, option, _depth=0) -> bool:
    """JSON equality: bool is not a number, containers compare strictly."""
    if _depth > MAX_SCHEMA_DEPTH:
        return False
    if isinstance(value, bool) or isinstance(option, bool):
        return isinstance(value, bool) and isinstance(option, bool) \
            and value == option
    if isinstance(value, (int, float)) and isinstance(option, (int, float)):
        return value == option
    if isinstance(value, list) and isinstance(option, list):
        return len(value) == len(option) and all(
            _json_equal(v, o, _depth + 1) for v, o in zip(value, option))
    if isinstance(value, dict) and isinstance(option, dict):
        return value.keys() == option.keys() and all(
            _json_equal(value[k], option[k], _depth + 1) for k in value)
    return type(value) is type(option) and value == option


def required_capabilities(body) -> set:
    """Capabilities a request needs from a model, based on its own fields."""
    required = set()
    if not isinstance(body, dict):
        return required
    fmt = body.get("response_format")
    if isinstance(fmt, dict) and fmt.get("type") in ("json_object", "json_schema"):
        required.add(fmt["type"])
    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        required.add("tools")
    return required


def declared_capabilities(model_spec):
    """Declared capability set for a model spec, or None when undeclared.

    Two spellings are accepted in config: a list of the capabilities the
    model has (``capabilities = ["tools"]`` — anything not listed is
    explicitly lacking), or a table of booleans
    (``capabilities = { tools = true, json_schema = false }`` — only the
    ``false`` entries are explicit lacks, unmentioned ones stay undeclared).
    """
    if not isinstance(model_spec, dict) or "capabilities" not in model_spec:
        return None
    caps = model_spec.get("capabilities")
    if isinstance(caps, (list, tuple, set)):
        return {c for c in caps if c in CAPABILITIES}
    if isinstance(caps, dict):
        return {name for name, ok in caps.items() if ok is True and name in CAPABILITIES}
    return None


def model_lacks(model_spec, required) -> bool:
    """True only when the model is *explicitly* marked as lacking a need.

    Undeclared models keep current behaviour (never skipped). For the
    table spelling only an explicit ``false`` counts as lacking.
    """
    if not required or not isinstance(model_spec, dict):
        return False
    caps = model_spec.get("capabilities")
    if isinstance(caps, (list, tuple, set)):
        declared = {c for c in caps if c in CAPABILITIES}
        return bool(set(required) - declared)
    if isinstance(caps, dict):
        return any(caps.get(name) is False for name in required)
    return False


def strip_single_fence(text):
    """Inner text when ``text`` is exactly one surrounding Markdown fence.

    Returns None otherwise (no fence, prose around it, or nested fences):
    normalisation is deterministic and never salvages part of an answer.
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    match = _FENCE_RE.fullmatch(stripped)
    if not match:
        return None
    inner = match.group(2)
    if "```" in inner:
        return None
    return inner.strip()


def _type_ok(value, name) -> bool:
    if name == "object":
        return isinstance(value, dict)
    if name == "array":
        return isinstance(value, list)
    if name == "string":
        return isinstance(value, str)
    if name == "boolean":
        return isinstance(value, bool)
    if name == "null":
        return value is None
    if name == "integer":
        if isinstance(value, bool):
            return False
        return isinstance(value, int) or (
            isinstance(value, float) and math.isfinite(value) and value.is_integer())
    if name == "number":
        return _is_number(value)
    return True  # unknown type name: outside the subset, do not fail on it


def _is_number(value) -> bool:
    # Ints are always finite and compare exactly against int/float bounds;
    # math.isfinite(huge_int) would raise OverflowError converting to
    # float, crashing validation on valid JSON such as a 400-digit integer.
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def validate_schema(value, schema, path="$", _depth=0, _budget=None) -> list:
    """Validate ``value`` against the documented subset; return error strings.

    At most ``MAX_VALIDATION_ERRORS`` errors, each at most
    ``MAX_ERROR_CHARS`` long; loops stop once the cap is reached so a huge
    array/object/tool-call list cannot make validation do unbounded work
    building errors nobody will read.
    """
    errors = []
    if _budget is None:
        _budget = [MAX_SCHEMA_NODES]
    _budget[0] -= 1
    if _budget[0] < 0:
        return [f"{path}: schema validation work exceeds "
                f"{MAX_SCHEMA_NODES} nodes"]
    if _depth > MAX_SCHEMA_DEPTH:
        return [f"{path}: schema/value nesting exceeds "
                f"{MAX_SCHEMA_DEPTH} levels"]
    if not isinstance(schema, dict) or not schema:
        return errors
    path = _truncate(path, 200) if isinstance(path, str) else "$"

    if "enum" in schema and isinstance(schema["enum"], list):
        if not any(_json_equal(value, option) for option in schema["enum"]):
            _add_error(errors, f"{path}: {_short_repr(value)} is not one of "
                               f"{_short_repr(schema['enum'])}")
            return errors

    any_of = schema.get("anyOf")
    if isinstance(any_of, list) and any_of:
        if not any(not validate_schema(value, sub, path, _depth + 1, _budget)
                   for sub in any_of
                   if isinstance(sub, dict)):
            _add_error(errors, f"{path}: does not match any of the anyOf schemas")
            return errors

    declared = schema.get("type")
    types = declared if isinstance(declared, list) else [declared]
    types = [t for t in types if isinstance(t, str)]
    if types and not any(_type_ok(value, t) for t in types):
        _add_error(errors, f"{path}: expected type "
                           f"{'/'.join(_short_name(t, 60) for t in types[:10])}")
        return errors

    if _is_number(value):
        if _is_number(schema.get("minimum")) and value < schema["minimum"]:
            _add_error(errors, f"{path}: {_short_repr(value)} is below minimum "
                               f"{_short_repr(schema['minimum'])}")
        if _is_number(schema.get("maximum")) and value > schema["maximum"]:
            _add_error(errors, f"{path}: {_short_repr(value)} is above maximum "
                               f"{_short_repr(schema['maximum'])}")
    if isinstance(value, str):
        # bool is an int subclass but not a JSON number: minLength=true
        # must not silently enforce 1 (nor maxLength=false enforce 0).
        min_len = schema.get("minLength")
        if isinstance(min_len, int) and not isinstance(min_len, bool) \
                and len(value) < min_len:
            _add_error(errors, f"{path}: shorter than minLength "
                               f"{_short_repr(min_len)}")
        max_len = schema.get("maxLength")
        if isinstance(max_len, int) and not isinstance(max_len, bool) \
                and len(value) > max_len:
            _add_error(errors, f"{path}: longer than maxLength "
                               f"{_short_repr(max_len)}")

    if isinstance(value, dict):
        properties = schema.get("properties")
        properties = properties if isinstance(properties, dict) else {}
        required = schema.get("required")
        if isinstance(required, list):
            for name in required:
                if isinstance(name, str) and name not in value:
                    _add_error(errors, f"{path}.{_short_name(name)}: "
                                       "required field is missing")
                    if len(errors) >= MAX_VALIDATION_ERRORS:
                        return errors
        additional = schema.get("additionalProperties", True)
        for name, item in value.items():
            child = f"{path}.{_short_name(name)}"
            if name in properties:
                if _extend_errors(errors, validate_schema(
                        item, properties[name], child, _depth + 1, _budget)):
                    return errors
            elif additional is False:
                _add_error(errors, f"{child}: additional property is not allowed")
                if len(errors) >= MAX_VALIDATION_ERRORS:
                    return errors
            elif isinstance(additional, dict):
                if _extend_errors(errors, validate_schema(
                        item, additional, child, _depth + 1, _budget)):
                    return errors

    if isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            for i, item in enumerate(value):
                if _extend_errors(errors, validate_schema(
                        item, items, f"{path}[{i}]", _depth + 1, _budget)):
                    return errors
    return errors


def _tool_schemas(body) -> dict:
    """Declared function tools: name -> parameter schema (or None)."""
    out = {}
    tools = body.get("tools") if isinstance(body, dict) else None
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = fn.get("name") if isinstance(fn, dict) else None
        if isinstance(name, str) and name:
            params = fn.get("parameters")
            out[name] = params if isinstance(params, dict) else None
    return out


def _validate_tool_call(name, arguments, schemas, errors):
    if not isinstance(name, str) or name not in schemas:
        _add_error(errors, f"tool call name {_short_repr(name)} is not one of "
                           "the declared tools")
        return
    if isinstance(arguments, str):
        try:
            parsed = _strict_json_loads(arguments) \
                if arguments.strip() else None
        except ValueError as exc:
            _add_error(errors, f"tool call {_short_name(name)}: arguments are "
                               f"not valid JSON ({_truncate(str(exc), 200)})")
            return
    else:
        parsed = arguments
    if not isinstance(parsed, dict):
        _add_error(errors, f"tool call {_short_name(name)}: arguments must be "
                           "a JSON object")
        return
    schema = schemas.get(name)
    if schema:
        _extend_errors(errors, validate_schema(
            parsed, schema, f"tool call {_short_name(name)} arguments"))


def validate_completion(obj, body):
    """Validate a chat completion against its request.

    Returns ``(errors, normalised_obj)``. ``errors`` is empty when valid.
    ``normalised_obj`` is a copy with a single surrounding Markdown fence
    stripped from JSON content when that was the only problem; otherwise it
    is the original object. Tool calls are checked against the declared
    tools (name, JSON-object arguments, parameter schema). Content is
    checked against ``response_format`` only when the answer carries no
    tool calls.
    """
    errors = []
    if not isinstance(obj, dict):
        return ["response is not a JSON object"], obj
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ["response has no choices"], obj
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return ["response choice has no message"], obj

    schemas = _tool_schemas(body)
    calls = message.get("tool_calls")
    calls = calls if isinstance(calls, list) else []
    for call in calls:
        if len(errors) >= MAX_VALIDATION_ERRORS:
            break
        if not isinstance(call, dict):
            _add_error(errors, "tool call is not an object")
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        _validate_tool_call(fn.get("name"), fn.get("arguments"), schemas, errors)
    legacy = message.get("function_call")
    if isinstance(legacy, dict):
        _validate_tool_call(legacy.get("name"), legacy.get("arguments"), schemas, errors)
        calls = calls or [legacy]

    choice = body.get("tool_choice") if isinstance(body, dict) else None
    if schemas and not calls:
        if choice == "required":
            _add_error(errors, "tool_choice is required but the answer has no tool call")
        elif isinstance(choice, dict):
            fn = choice.get("function") if isinstance(choice.get("function"), dict) else {}
            if fn.get("name"):
                _add_error(errors, f"tool_choice requires "
                                   f"{_short_repr(fn['name'])} but the answer "
                                   "has no tool call")

    fmt = body.get("response_format") if isinstance(body, dict) else None
    fmt_type = fmt.get("type") if isinstance(fmt, dict) else None
    if fmt_type in ("json_object", "json_schema") and not calls:
        content = message.get("content")
        if isinstance(content, list):  # content-parts form: join text parts
            content = "".join(x["text"] for x in content
                              if isinstance(x, dict) and isinstance(x.get("text"), str))
        if not isinstance(content, str) or not content.strip():
            _add_error(errors, "content: expected a JSON string answer")
            return errors, obj
        candidate = content.strip()
        normalised = None
        try:
            parsed = _strict_json_loads(candidate)
        except ValueError:
            inner = strip_single_fence(content)
            if inner is None:
                _add_error(errors, "content: not valid JSON")
                return errors, obj
            try:
                parsed = _strict_json_loads(inner)
            except ValueError:
                _add_error(errors, "content: not valid JSON")
                return errors, obj
            normalised = inner
        if fmt_type == "json_object":
            if not isinstance(parsed, dict):
                _add_error(errors, "content: expected a JSON object")
        else:
            spec = fmt.get("json_schema") if isinstance(fmt.get("json_schema"), dict) else {}
            schema = spec.get("schema") if isinstance(spec, dict) else None
            if isinstance(schema, dict):
                _extend_errors(errors, validate_schema(parsed, schema, "content"))
        if not errors and normalised is not None:
            fixed = copy.deepcopy(obj)
            fixed["choices"][0]["message"]["content"] = normalised
            return errors, fixed
    return errors, obj


def repair_work(work, errors, previous_content=None):
    """Copy of the request body asking the same model to fix its answer.

    Only the validation errors and (truncated) previous answer are added;
    the original tools/response_format are kept so the repair is judged by
    exactly the same rules. Never used for a refused send tool: the router
    short-circuits those before any repair is considered.
    """
    fixed = dict(work)
    messages = list(work.get("messages") or [])
    if isinstance(previous_content, str) and previous_content.strip():
        messages.append({"role": "assistant", "content": previous_content[:4000]})
    lines = [
        "Your previous reply did not follow the requested structured output "
        "format. Fix every problem below and return the complete corrected "
        "answer only (valid JSON or valid tool calls, no Markdown fences):",
    ]
    # Defence in depth: truncate again here so even a caller-supplied
    # error list cannot bloat the repair prompt.
    lines += [f"- {_truncate(e) if isinstance(e, str) else _short_repr(e)}"
              for e in list(errors)[:12]]
    messages.append({"role": "user", "content": "\n".join(lines)})
    fixed["messages"] = messages
    return fixed


def previous_content(obj):
    """Assistant text of a completion, for the repair prompt (or None)."""
    try:
        content = obj["choices"][0]["message"].get("content")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    return content if isinstance(content, str) else None
