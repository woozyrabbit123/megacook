"""Offline structured-output repair planner.

Composes the existing pieces without calling anything:

- ``structured.validate_schema`` is the validity oracle for the documented
  JSON Schema subset, and ``structured.strip_single_fence`` /
  ``declared_capabilities`` / ``model_lacks`` supply fence handling and
  capability declarations.  Its error strings are *never* surfaced: they
  embed candidate and schema literal values (enum options, numeric bounds),
  so violations are re-derived here as value-free
  ``{path, code, expected, actual}`` records.  If the two derivations ever
  disagree on validity the planner fails closed (``blocked``).
- ``routing.provider_allows`` / ``order_for_task`` apply the task-class
  allowlist and, when a store is supplied, the usual preference/health
  ordering.
- ``quality.quality_order`` optionally reorders the already-eligible
  models by measured quality, exactly as the router does.

Safety posture (fail closed, £0, Linux, no I/O):

- Candidate values, unknown candidate keys, and schema literal values
  (enum options, bounds, lengths) are withheld from every output field,
  including the repair instruction.  Only schema-declared field paths,
  expected types/constraint names, and actual JSON types appear.
- A retry model must be configured, enabled, pass the hard free allowlist
  (``config.check_free``), not be paid/training/cohere, and *explicitly*
  declare ``json_schema`` capability (undeclared is not capable enough for
  a repair retry).  Caller-supplied candidate entries can only name
  configured models; they cannot self-declare free/capable.
- Malformed schemas, unsupported schema keywords (which
  ``validate_schema`` would silently ignore), cyclic/deep/huge inputs,
  and validation-work overruns are ``blocked``, never ``valid``.
- The planner calls nothing and mutates nothing.  Actually retrying is
  the caller's job through the normal gated router path (kill switch,
  privacy, sendguard, yes-gate all still apply there).
"""

from __future__ import annotations

import json
import math
import re

from .config import ConfigError, check_free
from .quality import quality_order
from .routing import TASK_CLASSES, order_for_task, provider_allows
from .structured import (
    declared_capabilities,
    model_lacks,
    strip_single_fence,
    validate_schema,
)

MAX_CANDIDATE_CHARS = 262_144
MAX_CANDIDATE_NODES = 20_000
MAX_CANDIDATE_DEPTH = 64
MAX_SCHEMA_NODES = 5_000
MAX_SCHEMA_DEPTH = 64
MAX_VALIDATION_VISITS = 100_000
MAX_CANDIDATES = 1_000
MAX_MODEL_SCAN = 10_000
MAX_INSTRUCTION_CHARS = 8_000
DEFAULT_MAX_VIOLATIONS = 50

_TYPES = frozenset(
    {"object", "array", "string", "boolean", "null", "integer", "number"})
_SUPPORTED = frozenset({
    "type", "properties", "required", "additionalProperties", "items",
    "enum", "anyOf", "minimum", "maximum", "minLength", "maxLength",
})
_ANNOTATIONS = frozenset({"title", "description", "$schema", "$id"})
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class _Blocked(Exception):
    """Internal control flow: plan is blocked for ``reason`` (a bare code)."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


# -- schema sanity (fail closed; structured.py ignores what it cannot read) --

def _check_json_value(value, budget, depth, stack):
    """Bounded JSON-ness check for schema literals (enum options)."""
    budget[0] -= 1
    if budget[0] < 0 or depth > MAX_SCHEMA_DEPTH:
        raise _Blocked("schema_too_large")
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _Blocked("malformed_schema")
        return
    if isinstance(value, (list, dict)):
        if id(value) in stack:
            raise _Blocked("cyclic_schema")
        stack.add(id(value))
        try:
            items = value if isinstance(value, list) else value.values()
            if isinstance(value, dict) and any(
                    not isinstance(k, str) for k in value):
                raise _Blocked("malformed_schema")
            for item in items:
                _check_json_value(item, budget, depth + 1, stack)
        finally:
            stack.discard(id(value))
        return
    raise _Blocked("malformed_schema")


def _check_schema(schema, budget, depth, stack):
    budget[0] -= 1
    if budget[0] < 0:
        raise _Blocked("schema_too_large")
    if depth > MAX_SCHEMA_DEPTH:
        raise _Blocked("schema_too_deep")
    if not isinstance(schema, dict):
        raise _Blocked("malformed_schema")
    if id(schema) in stack:
        raise _Blocked("cyclic_schema")
    keys = set(schema)
    if not keys <= (_SUPPORTED | _ANNOTATIONS):
        # An unsupported keyword (pattern, format, allOf, ...) would be
        # silently ignored by validate_schema; never call that "valid".
        raise _Blocked("unsupported_schema")
    for name in _ANNOTATIONS & keys:
        if not isinstance(schema[name], str) or len(schema[name]) > 512:
            raise _Blocked("malformed_schema")
    stack.add(id(schema))
    try:
        declared = schema.get("type")
        if declared is not None:
            types = declared if isinstance(declared, list) else [declared]
            if (not types or len(types) > len(_TYPES) or len(set(map(str, types))) != len(types)
                    or any(t not in _TYPES for t in types)):
                raise _Blocked("malformed_schema")
        for bound in ("minimum", "maximum"):
            value = schema.get(bound)
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, (int, float))
                                      or (isinstance(value, float)
                                          and not math.isfinite(value))):
                raise _Blocked("malformed_schema")
        if ("minimum" in schema and "maximum" in schema
                and schema["minimum"] > schema["maximum"]):
            raise _Blocked("malformed_schema")
        for bound in ("minLength", "maxLength"):
            value = schema.get(bound)
            if value is not None and (isinstance(value, bool)
                                      or not isinstance(value, int)
                                      or value < 0):
                raise _Blocked("malformed_schema")
        if ("minLength" in schema and "maxLength" in schema
                and schema["minLength"] > schema["maxLength"]):
            raise _Blocked("malformed_schema")
        if "enum" in schema:
            options = schema["enum"]
            if not isinstance(options, list) or not options:
                raise _Blocked("malformed_schema")
            for option in options:
                _check_json_value(option, budget, depth + 1, stack)
        if "anyOf" in schema:
            alternatives = schema["anyOf"]
            if not isinstance(alternatives, list) or not alternatives:
                raise _Blocked("malformed_schema")
            for sub in alternatives:
                _check_schema(sub, budget, depth + 1, stack)
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise _Blocked("malformed_schema")
        for name, sub in properties.items():
            if not isinstance(name, str) or len(name) > 64:
                raise _Blocked("malformed_schema")
            _check_schema(sub, budget, depth + 1, stack)
        required = schema.get("required", [])
        if isinstance(required, list) and len(required) > MAX_SCHEMA_NODES:
            raise _Blocked("schema_too_large")
        if (not isinstance(required, list)
                or any(not isinstance(n, str) or len(n) > 64 for n in required)
                or len(set(required)) != len(required)):
            raise _Blocked("malformed_schema")
        additional = schema.get("additionalProperties", True)
        if additional is not True and additional is not False:
            if not isinstance(additional, dict):
                raise _Blocked("malformed_schema")
            _check_schema(additional, budget, depth + 1, stack)
        if additional is False and any(n not in properties for n in required):
            raise _Blocked("malformed_schema")  # unsatisfiable
        if "items" in schema:
            _check_schema(schema["items"], budget, depth + 1, stack)
    finally:
        stack.discard(id(schema))


# -- candidate intake --------------------------------------------------------

def _strict_loads(text):
    """Strict JSON parse (duplicate keys / NaN / Infinity refused).

    Mirrors structured.py's parser; error detail is discarded by callers
    because it can embed candidate keys/values.
    """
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
            if depth > MAX_CANDIDATE_DEPTH:
                raise _Blocked("candidate_too_deep")
        elif char in "]}":
            depth -= 1

    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj

    def finite_float(raw):
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return value

    try:
        return json.loads(
            text, object_pairs_hook=no_duplicates,
            parse_constant=lambda name: (_ for _ in ()).throw(
                ValueError("non-JSON constant")),
            parse_float=finite_float)
    except RecursionError:
        raise _Blocked("candidate_too_deep") from None


def _check_candidate(value, budget, depth, stack, chars):
    """Bound a parsed candidate; collect non-JSON spots as violations."""
    budget[0] -= 1
    if budget[0] < 0:
        raise _Blocked("candidate_too_large")
    if depth > MAX_CANDIDATE_DEPTH:
        raise _Blocked("candidate_too_deep")
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return 0
    if isinstance(value, float):
        return 0 if math.isfinite(value) else 1
    if isinstance(value, str):
        chars[0] += len(value)
        if chars[0] > MAX_CANDIDATE_CHARS:
            raise _Blocked("candidate_too_large")
        return 0
    if isinstance(value, (list, dict)):
        if id(value) in stack:
            raise _Blocked("candidate_cyclic")
        stack.add(id(value))
        bad = 0
        try:
            if isinstance(value, dict):
                for key, item in value.items():
                    if not isinstance(key, str):
                        bad += 1
                    else:
                        chars[0] += len(key)
                        if chars[0] > MAX_CANDIDATE_CHARS:
                            raise _Blocked("candidate_too_large")
                    bad += _check_candidate(
                        item, budget, depth + 1, stack, chars)
            else:
                for item in value:
                    bad += _check_candidate(
                        item, budget, depth + 1, stack, chars)
        finally:
            stack.discard(id(value))
        return bad
    return 1  # tuple/set/bytes/custom object: not JSON


# -- value-free violation derivation -----------------------------------------

def _actual_type(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number" if math.isfinite(value) else "non_json"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return "non_json"


def _type_ok(value, name):
    actual = _actual_type(value)
    if name == "number":
        return actual in ("integer", "number")
    if name == "integer":
        return actual == "integer" or (
            actual == "number" and float(value).is_integer())
    return actual == name


def _expected(schema):
    if "enum" in schema:
        return "one of the allowed values (withheld)"
    declared = schema.get("type")
    if declared is not None:
        types = declared if isinstance(declared, list) else [declared]
        return " or ".join(types)
    if "anyOf" in schema:
        parts = []
        for sub in schema["anyOf"]:
            label = _expected(sub)
            if label not in parts:
                parts.append(label)
        return " or ".join(parts)
    if "properties" in schema or "required" in schema:
        return "object"
    if "items" in schema:
        return "array"
    return "a value conforming to the schema"


def _segment(path, name):
    if _IDENT.match(name):
        return f"{path}.{name}"
    return f"{path}[{json.dumps(name, ensure_ascii=True)}]"


def _json_equal(value, option, visits, depth=0):
    visits[0] -= 1
    if visits[0] < 0:
        raise _Blocked("validation_budget_exceeded")
    if depth > MAX_CANDIDATE_DEPTH:
        return False
    if isinstance(value, bool) or isinstance(option, bool):
        return isinstance(value, bool) and isinstance(option, bool) \
            and value == option
    if isinstance(value, (int, float)) and isinstance(option, (int, float)):
        return value == option
    if isinstance(value, list) and isinstance(option, list):
        return len(value) == len(option) and all(
            _json_equal(v, o, visits, depth + 1) for v, o in zip(value, option))
    if isinstance(value, dict) and isinstance(option, dict):
        visits[0] -= len(value)  # key-set comparison scans the candidate
        if visits[0] < 0:
            raise _Blocked("validation_budget_exceeded")
        return value.keys() == option.keys() and all(
            _json_equal(value[k], option[k], visits, depth + 1) for k in value)
    return type(value) is type(option) and value == option


def _violations(value, schema, path, out, cap, visits, depth=0):
    """Append value-free violations; ``out`` may exceed cap by design of
    the caller checking truncation, so stop once clearly past it."""
    visits[0] -= 1
    if visits[0] < 0:
        raise _Blocked("validation_budget_exceeded")
    if len(out) > cap:
        return
    if _actual_type(value) == "non_json":
        out.append({"path": path, "code": "invalid_json_value",
                    "expected": _expected(schema), "actual": "non_json"})
        return
    if "enum" in schema:
        if not any(_json_equal(value, option, visits) for option in schema["enum"]):
            out.append({"path": path, "code": "enum_mismatch",
                        "expected": _expected(schema),
                        "actual": _actual_type(value)})
            return
    if "anyOf" in schema:
        for sub in schema["anyOf"]:
            probe = []
            _violations(value, sub, path, probe, cap, visits, depth + 1)
            if not probe:
                break
        else:
            out.append({"path": path, "code": "anyof_mismatch",
                        "expected": _expected(schema),
                        "actual": _actual_type(value)})
            return
    declared = schema.get("type")
    if declared is not None:
        types = declared if isinstance(declared, list) else [declared]
        if not any(_type_ok(value, t) for t in types):
            out.append({"path": path, "code": "type_mismatch",
                        "expected": _expected(schema),
                        "actual": _actual_type(value)})
            return
    if _actual_type(value) in ("integer", "number"):
        if "minimum" in schema and value < schema["minimum"]:
            out.append({"path": path, "code": "below_minimum",
                        "expected": "number at or above the schema minimum "
                                    "(bound withheld)",
                        "actual": _actual_type(value)})
        if "maximum" in schema and value > schema["maximum"]:
            out.append({"path": path, "code": "above_maximum",
                        "expected": "number at or below the schema maximum "
                                    "(bound withheld)",
                        "actual": _actual_type(value)})
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            out.append({"path": path, "code": "too_short",
                        "expected": "string at or above the schema minimum "
                                    "length (bound withheld)",
                        "actual": "string"})
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            out.append({"path": path, "code": "too_long",
                        "expected": "string at or below the schema maximum "
                                    "length (bound withheld)",
                        "actual": "string"})
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                sub = properties.get(name)
                out.append({
                    "path": _segment(path, name),
                    "code": "required_missing",
                    "expected": _expected(sub) if sub else
                    "a present field conforming to the schema",
                    "actual": "missing"})
        additional = schema.get("additionalProperties", True)
        extra_index = 0
        for name, item in value.items():
            if not isinstance(name, str):
                out.append({"path": path, "code": "invalid_json_value",
                            "expected": "object with string keys",
                            "actual": "non_json"})
                continue
            if name in properties:
                _violations(item, properties[name], _segment(path, name),
                            out, cap, visits, depth + 1)
            elif additional is False:
                extra_index += 1
                out.append({"path": f"{path}.<additional-{extra_index}>",
                            "code": "additional_property",
                            "expected": "no additional properties",
                            "actual": _actual_type(item)})
            elif isinstance(additional, dict):
                extra_index += 1
                _violations(item, additional,
                            f"{path}.<additional-{extra_index}>",
                            out, cap, visits, depth + 1)
            if len(out) > cap:
                return
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            _violations(item, schema["items"], f"{path}[{index}]",
                        out, cap, visits, depth + 1)
            if len(out) > cap:
                return


# -- retry model selection -----------------------------------------------------

def _eligible_models(cfg, candidates, task):
    if not isinstance(cfg, dict):
        return []
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        return []

    def configured_pairs():
        scanned = 0
        for provider, spec in providers.items():
            if isinstance(spec, dict) and isinstance(spec.get("models"), list):
                for model in spec["models"]:
                    scanned += 1
                    if scanned > MAX_MODEL_SCAN:
                        return
                    if isinstance(model, dict):
                        yield provider, model.get("id")

    if candidates is None:
        pairs = configured_pairs()
    else:
        if isinstance(candidates, (str, bytes, dict)):
            raise _Blocked("invalid_candidates")
        try:
            iterator = iter(candidates)
        except TypeError:
            raise _Blocked("invalid_candidates") from None

        def supplied_pairs():
            for index, entry in enumerate(iterator):
                if index >= MAX_CANDIDATES:
                    raise _Blocked("invalid_candidates")
                if isinstance(entry, dict):
                    yield entry.get("provider"), entry.get("id")
                elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                    yield entry[0], entry[1]
                elif isinstance(entry, str) and "/" in entry:
                    yield tuple(entry.split("/", 1))

        pairs = supplied_pairs()

    spec_index = {}

    def lookup(provider, mid):
        if provider not in spec_index:
            provider_spec = providers.get(provider)
            index = {}
            if isinstance(provider_spec, dict) \
                    and isinstance(provider_spec.get("models"), list):
                for model in provider_spec["models"][:MAX_MODEL_SCAN]:
                    if isinstance(model, dict) \
                            and isinstance(model.get("id"), str):
                        index.setdefault(model["id"], model)
            spec_index[provider] = index
        return spec_index[provider].get(mid)

    eligible, seen = [], set()
    for provider, mid in pairs:
        if not isinstance(provider, str) or not isinstance(mid, str):
            continue
        if len(provider) > 64 or len(mid) > 256:
            continue
        if (provider, mid) in seen or provider == "cohere":
            continue  # cohere is never a structured repair target
        seen.add((provider, mid))
        provider_spec = providers.get(provider)
        if not isinstance(provider_spec, dict):
            continue
        if provider_spec.get("enabled", True) is not True:
            continue
        spec = lookup(provider, mid)
        if spec is None:
            continue
        if spec.get("enabled", True) is not True:
            continue
        if spec.get("paid") not in (None, False):
            continue
        if spec.get("training") is True:
            continue
        try:
            check_free(provider, spec, extra=providers)
        except ConfigError:
            continue
        declared = declared_capabilities(spec)
        if not declared or "json_schema" not in declared:
            continue  # repair retry needs explicit capability
        if model_lacks(spec, {"json_schema"}):
            continue
        try:
            if not provider_allows(cfg, provider, task):
                continue
        except Exception:
            continue
        eligible.append((provider, mid))
    return eligible


def _order_models(cfg, eligible, task, store, quality_store, now):
    ordered = list(eligible)
    if store is not None:
        try:
            routed = order_for_task(cfg, store, ordered, ordered, task)
            keep = [pair for pair in routed if pair in eligible]
            if keep:
                ordered = keep
        except Exception:
            pass  # ordering hint only; eligibility already decided above
    if quality_store is not None:
        try:
            ranked = quality_order(ordered, category=task,
                                   quality_store=quality_store, cfg=cfg,
                                   now=now)
            keep = [pair for pair in ranked if pair in eligible]
            if keep:
                ordered = keep
        except Exception:
            pass
    return ordered


# -- public planner ------------------------------------------------------------

def plan_structured_repair(candidate, schema, cfg=None, candidates=None, *,
                           task="extraction", store=None, quality_store=None,
                           now=None, max_violations=DEFAULT_MAX_VIOLATIONS):
    """Plan (never perform) a structured-output repair.

    Returns a JSON-serialisable dict: ``verdict`` is ``valid``,
    ``repairable`` (violations + redacted instruction + retry model), or
    ``blocked`` (malformed schema/input, or no capable free model).
    ``candidate`` is JSON text (optionally single-fenced) or an already
    parsed JSON value.  ``candidates`` optionally restricts/orders the
    configured models considered, as ``(provider, id)`` pairs,
    ``"provider/id"`` strings, or ``{"provider": ..., "id": ...}`` dicts.
    """
    if isinstance(max_violations, bool) or not isinstance(max_violations, int):
        cap = DEFAULT_MAX_VIOLATIONS
    else:
        cap = min(DEFAULT_MAX_VIOLATIONS, max(1, max_violations))
    plan = {"verdict": "blocked", "violations": [],
            "violations_truncated": False, "instruction": None,
            "retry_model": None, "reasons": [], "candidate_format": None}
    try:
        if task not in TASK_CLASSES:
            raise _Blocked("invalid_task")
        _check_schema(schema, [MAX_SCHEMA_NODES], 0, set())

        parsed, fmt, invalid_json = None, "parsed", False
        if isinstance(candidate, str):
            if len(candidate) > MAX_CANDIDATE_CHARS:
                raise _Blocked("candidate_too_large")
            text = candidate.strip()
            fmt = "json"
            try:
                if not text:
                    raise ValueError("empty candidate")
                parsed = _strict_loads(text)
            except ValueError:
                inner = strip_single_fence(candidate)
                if inner is None:
                    invalid_json = True
                else:
                    try:
                        parsed = _strict_loads(inner)
                        fmt = "fenced_json"
                    except ValueError:
                        invalid_json = True
        elif isinstance(candidate, (bytes, bytearray)):
            raise _Blocked("invalid_candidate")
        else:
            parsed = candidate
        plan["candidate_format"] = "invalid_json" if invalid_json else fmt

        violations = []
        if invalid_json:
            violations.append({
                "path": "$", "code": "invalid_json",
                "expected": _expected(schema), "actual": "invalid_json"})
        else:
            non_json = _check_candidate(
                parsed, [MAX_CANDIDATE_NODES], 0, set(), [0])
            _violations(parsed, schema, "$", violations, cap,
                        [MAX_VALIDATION_VISITS])
            if not non_json and not violations:
                # Cross-check the dangerous direction (claiming "valid")
                # against the shared oracle; discard its value-bearing
                # error strings.  Disagreement fails closed.
                if validate_schema(parsed, schema):
                    raise _Blocked("validation_mismatch")
        plan["violations_truncated"] = len(violations) > cap
        plan["violations"] = violations[:cap]

        if not violations:
            plan["verdict"] = "valid"
            return plan

        lines = [
            "Return the complete corrected JSON only (no Markdown fences, "
            "no commentary), conforming to the requested schema. "
            "Candidate values are withheld; fix every problem below:",
        ]
        for v in plan["violations"]:
            line = (f"- {v['path']}: expected {v['expected']}, "
                    f"got {v['actual']} ({v['code']})")
            if sum(len(x) + 1 for x in lines) + len(line) \
                    > MAX_INSTRUCTION_CHARS:
                plan["violations_truncated"] = True
                break
            lines.append(line)
        if plan["violations_truncated"]:
            lines.append("- Further violations were truncated; re-check "
                         "the whole answer against the schema.")
        plan["instruction"] = "\n".join(lines)

        eligible = _eligible_models(cfg, candidates, task)
        ordered = _order_models(cfg, eligible, task, store, quality_store,
                                now)
        if not ordered:
            plan["reasons"] = ["no_capable_free_model"]
            return plan
        provider, mid = ordered[0]
        plan["retry_model"] = {"provider": provider, "id": mid,
                               "model": f"{provider}/{mid}"}
        plan["verdict"] = "repairable"
        return plan
    except _Blocked as blocked:
        plan["verdict"] = "blocked"
        plan["reasons"] = [blocked.reason]
        plan["retry_model"] = None
        if not plan["violations"]:
            # Schema/input blocks carry no trustworthy instruction.
            plan["instruction"] = None
        return plan

