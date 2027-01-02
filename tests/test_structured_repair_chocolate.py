"""Offline structured-output repair planner (chocolate).

The planner never calls a model: it validates a candidate against a schema,
lists precise but value-free violations, builds a redacted repair
instruction, and picks an explicitly capable free model for a retry the
caller may (or may not) make through the normal gated router path.
"""

import copy
import json

import pytest

from megacook.quality import QualityStore
from megacook.structured_repair import plan_structured_repair

SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 20},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "kind": {"enum": ["person", "SECRET-ENUM-VALUE"]},
        "tags": {"type": "array", "items": {"type": "string"}},
        "score": {"anyOf": [{"type": "number"}, {"type": "null"}]},
    },
    "required": ["name", "age"],
    "additionalProperties": False,
}


def cfg():
    return {
        "providers": {
            "groq": {"enabled": True, "models": [
                {"id": "undeclared", "free": True},
                {"id": "capable-a", "free": True,
                 "capabilities": ["json_schema"]},
                {"id": "capable-b", "free": True,
                 "capabilities": {"json_schema": True, "tools": False}},
            ]},
            "openrouter": {"enabled": True, "models": [
                {"id": "vendor/model:free", "free": True,
                 "capabilities": ["json_schema"]},
            ]},
        },
        "routing": {},
        "ranking": {},
    }


def test_valid_candidate_needs_no_retry_or_model():
    plan = plan_structured_repair(
        '{"name": "Ada", "age": 36, "kind": "person", "tags": ["x"],'
        ' "score": null}', SCHEMA)
    assert plan["verdict"] == "valid"
    assert plan["violations"] == []
    assert plan["instruction"] is None
    assert plan["retry_model"] is None
    json.dumps(plan)


def test_fenced_and_parsed_candidates_can_be_valid():
    fenced = plan_structured_repair(
        '```json\n{"name": "Ada", "age": 36}\n```', SCHEMA, cfg())
    assert fenced["verdict"] == "valid"
    assert fenced["candidate_format"] == "fenced_json"
    parsed = plan_structured_repair({"name": "Ada", "age": 36}, SCHEMA, cfg())
    assert parsed["verdict"] == "valid"
    assert parsed["candidate_format"] == "parsed"


def test_repairable_violations_are_precise_and_value_free():
    secret = "SECRET-CANDIDATE-VALUE"
    candidate = json.dumps({
        "age": secret, "kind": "alien", "tags": ["ok", 7],
        "score": "high", secret: True,
    })
    plan = plan_structured_repair(candidate, SCHEMA, cfg())
    assert plan["verdict"] == "repairable"
    by_path = {v["path"]: v for v in plan["violations"]}
    assert by_path["$.name"]["code"] == "required_missing"
    assert by_path["$.name"]["expected"] == "string"
    assert by_path["$.name"]["actual"] == "missing"
    assert by_path["$.age"] == {"path": "$.age", "code": "type_mismatch",
                                "expected": "integer", "actual": "string"}
    assert by_path["$.kind"]["code"] == "enum_mismatch"
    assert by_path["$.tags[1]"]["expected"] == "string"
    assert by_path["$.tags[1]"]["actual"] == "integer"
    assert by_path["$.score"]["code"] == "anyof_mismatch"
    assert "$.<additional-1>" in by_path
    assert by_path["$.<additional-1>"]["code"] == "additional_property"
    # Neither candidate values/keys nor schema literal values leak anywhere.
    blob = json.dumps(plan)
    assert secret not in blob
    assert "SECRET-ENUM-VALUE" not in blob
    assert "alien" not in blob
    # Instruction carries paths + expected types only.
    assert "$.age" in plan["instruction"]
    assert "integer" in plan["instruction"]
    assert "values are withheld" in plan["instruction"]
    # Undeclared model is skipped: retry needs explicit json_schema.
    assert plan["retry_model"] == {
        "provider": "groq", "id": "capable-a", "model": "groq/capable-a"}


def test_bounds_and_length_violations_withhold_literals():
    plan = plan_structured_repair(
        {"name": "x" * 21, "age": 999}, SCHEMA, cfg())
    codes = {(v["path"], v["code"]) for v in plan["violations"]}
    assert ("$.name", "too_long") in codes
    assert ("$.age", "above_maximum") in codes
    blob = json.dumps(plan)
    assert "999" not in blob and "150" not in blob and "x" * 21 not in blob
    plan = plan_structured_repair({"name": "", "age": -5}, SCHEMA, cfg())
    codes = {(v["path"], v["code"]) for v in plan["violations"]}
    assert ("$.name", "too_short") in codes
    assert ("$.age", "below_minimum") in codes


@pytest.mark.parametrize("candidate", [
    "{not json",
    '{"name": "Ada", "name": "Bob", "age": 1}',   # duplicate keys
    '{"name": "Ada", "age": NaN}',
    '{"name": "Ada", "age": Infinity}',
    "",
    "prose {\"name\": \"Ada\", \"age\": 1}",
])
def test_invalid_json_is_repairable_without_echoing_it(candidate):
    plan = plan_structured_repair(candidate, SCHEMA, cfg())
    assert plan["verdict"] == "repairable"
    assert plan["violations"][0]["code"] == "invalid_json"
    assert plan["violations"][0]["path"] == "$"
    assert plan["retry_model"]["id"] == "capable-a"
    if candidate.strip():
        assert candidate not in json.dumps(plan)


def test_non_json_parsed_values_are_violations_not_crashes():
    for candidate in ({"name": "Ada", "age": float("nan")},
                      {"name": "Ada", "age": (1, 2)},
                      {1: "x", "name": "Ada", "age": 3}):
        plan = plan_structured_repair(candidate, SCHEMA, cfg())
        assert plan["verdict"] == "repairable"
        assert any(v["code"] == "invalid_json_value"
                   for v in plan["violations"])


@pytest.mark.parametrize("schema", [
    None, True, "object", [],
    {"type": "objekt"},
    {"type": []},
    {"type": ["string", "string"]},
    {"properties": []},
    {"properties": {"a": "string"}},
    {"required": "name"},
    {"required": ["a", "a"]},
    {"required": [1]},
    {"additionalProperties": "no"},
    {"items": []},
    {"enum": []},
    {"enum": "person"},
    {"anyOf": []},
    {"anyOf": [{"type": "string"}, "null"]},
    {"type": "number", "minimum": 10, "maximum": 1},
    {"type": "number", "minimum": float("inf")},
    {"type": "number", "minimum": True},
    {"type": "string", "minLength": -1},
    {"type": "string", "minLength": 5, "maxLength": 2},
    {"type": "string", "minLength": True},
    # Unsupported keyword: structured.py ignores it, so declaring "valid"
    # would be a lie. The planner fails closed instead.
    {"type": "string", "pattern": "^SECRET-PATTERN$"},
    {"type": "object", "properties": {}, "required": ["a"],
     "additionalProperties": False},
])
def test_malformed_or_unsupported_schema_fails_closed(schema):
    plan = plan_structured_repair('{"name": "Ada", "age": 1}', schema, cfg())
    assert plan["verdict"] == "blocked"
    assert plan["retry_model"] is None
    assert plan["instruction"] is None
    assert plan["reasons"]
    assert "SECRET-PATTERN" not in json.dumps(plan)


def test_cyclic_and_deep_and_huge_inputs_are_bounded():
    cyclic_schema = {"type": "object", "properties": {}}
    cyclic_schema["properties"]["self"] = cyclic_schema
    assert plan_structured_repair({}, cyclic_schema, cfg())["verdict"] == "blocked"

    cyclic_candidate = {"name": "Ada", "age": 1}
    cyclic_candidate["loop"] = cyclic_candidate
    plan = plan_structured_repair(cyclic_candidate, SCHEMA, cfg())
    assert plan["verdict"] == "blocked"
    assert "candidate_cyclic" in plan["reasons"]

    deep_text = "[" * 500 + "]" * 500
    plan = plan_structured_repair(deep_text, {"type": "array"}, cfg())
    assert plan["verdict"] == "blocked"

    deep = current = []
    for _ in range(200):
        nxt = []
        current.append(nxt)
        current = nxt
    assert plan_structured_repair(deep, {"type": "array"}, cfg())["verdict"] == "blocked"

    huge_text = '{"name": "' + "x" * 300_000 + '", "age": 1}'
    plan = plan_structured_repair(huge_text, SCHEMA, cfg())
    assert plan["verdict"] == "blocked"
    assert "candidate_too_large" in plan["reasons"]

    huge_parsed = {"name": "Ada", "age": 1, "tags": ["x"] * 30_000}
    assert plan_structured_repair(huge_parsed, SCHEMA, cfg())["verdict"] == "blocked"


def test_no_capable_free_model_blocks_but_keeps_instruction():
    config = cfg()
    config["providers"]["groq"]["models"] = [
        {"id": "undeclared", "free": True},
        {"id": "lacking", "free": True, "capabilities": ["tools"]},
        {"id": "paid-flag", "free": True, "paid": True,
         "capabilities": ["json_schema"]},
        {"id": "not-free", "free": False, "capabilities": ["json_schema"]},
        {"id": "disabled", "free": True, "enabled": False,
         "capabilities": ["json_schema"]},
        {"id": "trainer", "free": True, "training": True,
         "capabilities": ["json_schema"]},
    ]
    config["providers"]["openrouter"]["models"] = [
        # Not a :free id: the hard free allowlist refuses it.
        {"id": "vendor/paid-model", "free": True,
         "capabilities": ["json_schema"]},
    ]
    config["providers"]["cohere"] = {"enabled": True, "models": [
        # Cohere is never a structured repair target (router rule).
        {"id": "command-a-03-2025", "free": True,
         "capabilities": ["json_schema"]},
    ]}
    plan = plan_structured_repair('{"age": "x"}', SCHEMA, config)
    assert plan["verdict"] == "blocked"
    assert plan["retry_model"] is None
    assert "no_capable_free_model" in plan["reasons"]
    assert plan["violations"] and plan["instruction"]


def test_candidate_list_cannot_self_declare_free_or_capable():
    # Dict entries only name a configured model; invented specs are ignored.
    plan = plan_structured_repair(
        '{"age": "x"}', SCHEMA, cfg(),
        candidates=[{"provider": "groq", "id": "invented", "free": True,
                     "capabilities": ["json_schema"]},
                    ("groq", "capable-b")])
    assert plan["verdict"] == "repairable"
    assert plan["retry_model"]["id"] == "capable-b"


def test_task_class_allowlist_filters_retry_model():
    config = cfg()
    config["providers"]["groq"]["allowed_classes"] = ["code"]
    plan = plan_structured_repair('{"age": "x"}', SCHEMA, config,
                                  task="extraction")
    assert plan["retry_model"]["provider"] == "openrouter"
    plan = plan_structured_repair('{"age": "x"}', SCHEMA, config, task="bogus")
    assert plan["verdict"] == "blocked"
    assert "invalid_task" in plan["reasons"]


class FakeStore:
    def provider_health(self, providers):
        return {p: {"demoted": False} for p in providers}

    def status(self, provider, mid):
        return {"available": True}


def test_routing_preference_orders_retry_choice():
    config = cfg()
    config["routing"] = {"prefer": {"extraction": ["groq/capable-b"]}}
    plan = plan_structured_repair('{"age": "x"}', SCHEMA, config,
                                  store=FakeStore())
    assert plan["retry_model"]["id"] == "capable-b"


def test_quality_ordering_picks_measured_better_model(tmp_path):
    store = QualityStore(tmp_path / "quality.json", clock=lambda: 1_700_000_000.0)
    for _ in range(5):
        store.record("groq/capable-a", "extraction", 0.0)
        store.record("groq/capable-b", "extraction", 1.0)
    plan = plan_structured_repair(
        '{"age": "x"}', SCHEMA, cfg(),
        candidates=[("groq", "capable-a"), ("groq", "capable-b")],
        quality_store=store, now=1_700_000_000.0)
    assert plan["retry_model"]["id"] == "capable-b"


def test_violations_are_capped_with_truncation_flag():
    schema = {"type": "object",
              "properties": {f"f{i}": {"type": "integer"} for i in range(20)},
              "required": [f"f{i}" for i in range(20)]}
    plan = plan_structured_repair({}, schema, cfg(), max_violations=3)
    assert plan["verdict"] == "repairable"
    assert len(plan["violations"]) == 3
    assert plan["violations_truncated"] is True
    # 3 violation lines plus the truncation notice.
    assert plan["instruction"].count("\n- ") == 4
    assert "truncated" in plan["instruction"]


def test_additional_properties_schema_uses_redacted_paths():
    schema = {"type": "object", "properties": {"name": {"type": "string"}},
              "additionalProperties": {"type": "integer"}}
    plan = plan_structured_repair(
        {"name": "Ada", "SECRET-KEY": "nope"}, schema, cfg())
    assert plan["verdict"] == "repairable"
    assert plan["violations"] == [{
        "path": "$.<additional-1>", "code": "type_mismatch",
        "expected": "integer", "actual": "string"}]
    assert "SECRET-KEY" not in json.dumps(plan)


def test_inputs_are_not_mutated():
    candidate = {"age": "x", "tags": [1]}
    schema = copy.deepcopy(SCHEMA)
    config = cfg()
    snapshot = copy.deepcopy((candidate, schema, config))
    plan_structured_repair(candidate, schema, config)
    assert (candidate, schema, config) == snapshot


def test_anyof_explosion_and_endless_candidates_are_bounded():
    schema = {"type": "string"}
    for _ in range(30):
        schema = {"anyOf": [schema, schema]}  # shared: 2**30 naive paths
    plan = plan_structured_repair('"x"', schema, cfg())
    assert plan["verdict"] == "blocked"

    def endless():
        while True:
            yield ("groq", "capable-a")

    plan = plan_structured_repair('{"age": "x"}', SCHEMA, cfg(),
                                  candidates=endless())
    assert plan["verdict"] == "blocked"
    assert "invalid_candidates" in plan["reasons"]
