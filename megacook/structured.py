"""Structured-output validation shared by the router and the vibe client.

Issue #244. Pure standard-library helpers: capability declarations,
a documented subset of JSON Schema, single-fence normalisation, and
validation of a chat completion against the request that produced it
(``response_format`` plus tool-call names/arguments).

Documented JSON Schema subset: ``type``, ``properties``, ``required``,
``additionalProperties`` (boolean or schema), ``items``, ``enum``,
``anyOf``, ``minimum``/``maximum`` and ``minLength``/``maxLength``.
Keywords outside the subset are ignored, never treated as failures, so a
schema using e.g. ``pattern`` still validates on the supported keywords.

The same validator is available offline, with no router or provider:

    python3 -m megacook.structured validate SCHEMA.json DATA.json [--json]

Exit 0 when valid, 1 when invalid (including unreadable, malformed,
non-UTF-8 or oversized files), 2 on usage errors.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import stat
import sys

CAPABILITIES = frozenset({"tools", "json_object", "json_schema"})

# Bounds for the offline validate CLI: files are read capped, parsed
# values are counted iteratively, and reported errors are truncated, so
# a hostile or accidental huge input fails closed instead of exhausting
# memory or flooding the terminal.
MAX_VALIDATE_FILE_BYTES = 1024 * 1024
MAX_VALIDATE_DEPTH = 100
MAX_VALIDATE_NODES = 100_000
MAX_VALIDATE_ERRORS = 20
MAX_VALIDATE_ERROR_CHARS = 500

_FENCE_RE = re.compile(r"```([A-Za-z0-9_-]*)\n(.*)\n```", re.S)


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
        return (not isinstance(value, bool) and isinstance(value, (int, float))
                and math.isfinite(value))
    return True  # unknown type name: outside the subset, do not fail on it


def _is_number(value) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value))


def validate_schema(value, schema, path="$") -> list:
    """Validate ``value`` against the documented subset; return error strings."""
    errors = []
    if not isinstance(schema, dict) or not schema:
        return errors

    if "enum" in schema and isinstance(schema["enum"], list):
        if value not in schema["enum"]:
            errors.append(f"{path}: {value!r} is not one of {schema['enum']!r}")
            return errors

    any_of = schema.get("anyOf")
    if isinstance(any_of, list) and any_of:
        if not any(not validate_schema(value, sub, path) for sub in any_of
                   if isinstance(sub, dict)):
            errors.append(f"{path}: does not match any of the anyOf schemas")
            return errors

    declared = schema.get("type")
    types = declared if isinstance(declared, list) else [declared]
    types = [t for t in types if isinstance(t, str)]
    if types and not any(_type_ok(value, t) for t in types):
        errors.append(f"{path}: expected type {'/'.join(types)}")
        return errors

    if _is_number(value):
        if _is_number(schema.get("minimum")) and value < schema["minimum"]:
            errors.append(f"{path}: {value} is below minimum {schema['minimum']}")
        if _is_number(schema.get("maximum")) and value > schema["maximum"]:
            errors.append(f"{path}: {value} is above maximum {schema['maximum']}")
    if isinstance(value, str):
        if isinstance(schema.get("minLength"), int) and len(value) < schema["minLength"]:
            errors.append(f"{path}: shorter than minLength {schema['minLength']}")
        if isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than maxLength {schema['maxLength']}")

    if isinstance(value, dict):
        properties = schema.get("properties")
        properties = properties if isinstance(properties, dict) else {}
        required = schema.get("required")
        if isinstance(required, list):
            for name in required:
                if isinstance(name, str) and name not in value:
                    errors.append(f"{path}.{name}: required field is missing")
        additional = schema.get("additionalProperties", True)
        for name, item in value.items():
            if name in properties:
                errors.extend(validate_schema(item, properties[name], f"{path}.{name}"))
            elif additional is False:
                errors.append(f"{path}.{name}: additional property is not allowed")
            elif isinstance(additional, dict):
                errors.extend(validate_schema(item, additional, f"{path}.{name}"))

    if isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            for i, item in enumerate(value):
                errors.extend(validate_schema(item, items, f"{path}[{i}]"))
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
        errors.append(f"tool call name {name!r} is not one of the declared tools")
        return
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments) if arguments.strip() else None
        except ValueError:
            errors.append(f"tool call {name}: arguments are not valid JSON")
            return
    else:
        parsed = arguments
    if not isinstance(parsed, dict):
        errors.append(f"tool call {name}: arguments must be a JSON object")
        return
    schema = schemas.get(name)
    if schema:
        for err in validate_schema(parsed, schema, f"tool call {name} arguments"):
            errors.append(err)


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
        if not isinstance(call, dict):
            errors.append("tool call is not an object")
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
            errors.append("tool_choice is required but the answer has no tool call")
        elif isinstance(choice, dict):
            fn = choice.get("function") if isinstance(choice.get("function"), dict) else {}
            if fn.get("name"):
                errors.append(
                    f"tool_choice requires {fn['name']!r} but the answer has no tool call")

    fmt = body.get("response_format") if isinstance(body, dict) else None
    fmt_type = fmt.get("type") if isinstance(fmt, dict) else None
    if fmt_type in ("json_object", "json_schema") and not calls:
        content = message.get("content")
        if isinstance(content, list):  # content-parts form: join text parts
            content = "".join(x["text"] for x in content
                              if isinstance(x, dict) and isinstance(x.get("text"), str))
        if not isinstance(content, str) or not content.strip():
            errors.append("content: expected a JSON string answer")
            return errors, obj
        candidate = content.strip()
        normalised = None
        try:
            parsed = json.loads(candidate)
        except ValueError:
            inner = strip_single_fence(content)
            if inner is None:
                errors.append("content: not valid JSON")
                return errors, obj
            try:
                parsed = json.loads(inner)
            except ValueError:
                errors.append("content: not valid JSON")
                return errors, obj
            normalised = inner
        if fmt_type == "json_object":
            if not isinstance(parsed, dict):
                errors.append("content: expected a JSON object")
        else:
            spec = fmt.get("json_schema") if isinstance(fmt.get("json_schema"), dict) else {}
            schema = spec.get("schema") if isinstance(spec, dict) else None
            if isinstance(schema, dict):
                errors.extend(validate_schema(parsed, schema, "content"))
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
    lines += [f"- {e}" for e in list(errors)[:12]]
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


# -- offline validate CLI -----------------------------------------------------
# Internal only: reads two local files and judges them with validate_schema
# exactly as the router does. Parsing is stricter than json.loads defaults
# (duplicate keys, NaN/Infinity, lone surrogates and oversized/deep inputs
# are refused) so an ambiguous file can never pass by accident; the schema
# semantics themselves are unchanged.


class _ValidateError(Exception):
    """A bounded, user-facing validate failure (already label-prefixed)."""


class _BadJson(ValueError):
    """Strict-JSON refusal with a safe, content-free message."""


def _reject_constant(name):
    raise _BadJson(f"non-finite number {name} is not valid JSON")


def _parse_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise _BadJson("non-finite number is not valid JSON")
    return value


def _object_no_duplicates(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise _BadJson("duplicate object key")
        obj[key] = value
    return obj


def _check_bounds(value, label):
    """Iteratively bound node count/depth and refuse lone surrogates."""
    nodes = 0
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        nodes += 1
        if nodes > MAX_VALIDATE_NODES:
            raise _ValidateError(
                f"{label}: too many JSON values (over {MAX_VALIDATE_NODES})")
        if isinstance(item, str):
            if any(0xD800 <= ord(ch) <= 0xDFFF for ch in item):
                raise _ValidateError(f"{label}: contains a lone surrogate")
        elif isinstance(item, float) and not math.isfinite(item):
            raise _ValidateError(f"{label}: non-finite number is not valid JSON")
        elif isinstance(item, (dict, list)):
            if depth + 1 > MAX_VALIDATE_DEPTH:
                raise _ValidateError(
                    f"{label}: JSON nested deeper than {MAX_VALIDATE_DEPTH} levels")
            if isinstance(item, dict):
                for key, sub in item.items():
                    stack.append((key, depth + 1))
                    stack.append((sub, depth + 1))
            else:
                stack.extend((sub, depth + 1) for sub in item)


def _read_json_file(path, label):
    """Read one bounded regular file and parse it as strict JSON."""
    try:
        # O_NONBLOCK so a FIFO/device swapped in after any check can never
        # block the open; the fstat below then refuses non-regular files.
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except FileNotFoundError:
        raise _ValidateError(f"{label}: no such file") from None
    except PermissionError:
        raise _ValidateError(f"{label}: permission denied") from None
    except (OSError, ValueError):
        raise _ValidateError(f"{label}: cannot read file") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise _ValidateError(f"{label}: not a regular file")
        if info.st_size > MAX_VALIDATE_FILE_BYTES:
            raise _ValidateError(
                f"{label}: file exceeds the {MAX_VALIDATE_FILE_BYTES}-byte cap")
        chunks = []
        remaining = MAX_VALIDATE_FILE_BYTES + 1
        with os.fdopen(fd, "rb") as fh:
            fd = None
            while remaining > 0:
                chunk = fh.read(remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
    except PermissionError:
        raise _ValidateError(f"{label}: permission denied") from None
    except OSError:
        raise _ValidateError(f"{label}: cannot read file") from None
    finally:
        if fd is not None:
            os.close(fd)
    raw = b"".join(chunks)
    if len(raw) > MAX_VALIDATE_FILE_BYTES:
        raise _ValidateError(
            f"{label}: file exceeds the {MAX_VALIDATE_FILE_BYTES}-byte cap")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _ValidateError(f"{label}: not valid UTF-8") from None
    try:
        value = json.loads(
            text,
            object_pairs_hook=_object_no_duplicates,
            parse_constant=_reject_constant,
            parse_float=_parse_float,
        )
    except _BadJson as exc:
        raise _ValidateError(f"{label}: {exc}") from None
    except json.JSONDecodeError as exc:
        raise _ValidateError(
            f"{label}: not valid JSON (line {exc.lineno} column {exc.colno})"
        ) from None
    except RecursionError:
        raise _ValidateError(f"{label}: JSON nested too deeply") from None
    except ValueError:
        # e.g. an integer past Python's digit limit
        raise _ValidateError(f"{label}: not valid JSON") from None
    _check_bounds(value, label)
    return value


def _bounded_error(text):
    """One printable, length-capped error line (no terminal escapes)."""
    clean = "".join(
        ch if ch == " " or ch.isprintable() else f"\\u{ord(ch):04x}"
        for ch in text)
    if len(clean) > MAX_VALIDATE_ERROR_CHARS:
        clean = clean[:MAX_VALIDATE_ERROR_CHARS - 1] + "…"
    return clean


def _print(text):
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None:
        buffer.write((text + "\n").encode("utf-8", "backslashreplace"))
    else:
        print(text)


def _cmd_validate(schema_path, data_path, as_json) -> int:
    errors = []
    try:
        schema = _read_json_file(schema_path, "schema")
        if not isinstance(schema, dict):
            # validate_schema treats a non-object schema as "no check";
            # a file the user named as their schema must not pass all data.
            raise _ValidateError("schema: top-level schema must be a JSON object")
        data = _read_json_file(data_path, "data")
    except _ValidateError as exc:
        errors = [str(exc)]
    if not errors:
        try:
            errors = validate_schema(data, schema)
        except RecursionError:
            errors = ["data: nested too deeply to validate"]
    shown = [_bounded_error(error) for error in errors[:MAX_VALIDATE_ERRORS]]
    if as_json:
        _print(json.dumps({
            "valid": not errors,
            "errors": shown,
            "error_count": len(errors),
            "truncated": len(errors) > len(shown),
        }))
    elif not errors:
        _print("valid")
    else:
        for error in shown:
            _print(error)
        if len(errors) > len(shown):
            _print(f"... and {len(errors) - len(shown)} more errors")
    return 0 if not errors else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m megacook.structured", allow_abbrev=False,
        description="Structured-output validation, offline.")
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser(
        "validate", allow_abbrev=False,
        help="validate DATA.json against SCHEMA.json",
        description=(
            "Validate DATA.json against SCHEMA.json using exactly the "
            "router's documented JSON Schema subset (type, properties, "
            "required, additionalProperties, items, enum, anyOf, "
            "minimum/maximum, minLength/maxLength; other keywords are "
            "ignored). Exit 0 valid, 1 invalid, 2 usage error."),
        epilog=(
            f"Each file must be a regular UTF-8 JSON file of at most "
            f"{MAX_VALIDATE_FILE_BYTES} bytes, nested at most "
            f"{MAX_VALIDATE_DEPTH} levels with at most "
            f"{MAX_VALIDATE_NODES} values; anything else fails closed. "
            f"At most {MAX_VALIDATE_ERRORS} errors are shown."))
    validate.add_argument("schema", metavar="SCHEMA.json")
    validate.add_argument("data", metavar="DATA.json")
    validate.add_argument("--json", action="store_true",
                          help="report {valid, errors, error_count, truncated} as JSON")
    args = parser.parse_args(argv)
    if args.command == "validate":
        try:
            return _cmd_validate(args.schema, args.data, args.json)
        except BrokenPipeError:
            try:
                os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
            except (OSError, ValueError, AttributeError):
                pass
            return 1
    parser.error(f"unknown command {args.command!r}")  # unreachable: required subparser
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
