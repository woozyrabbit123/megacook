"""Offline context-compression plan: keep/summarise/drop per segment.

The plan composes the context estimator, privacy classification and a target
model's declared limits.  It never summarises anything itself, never touches
the network, and reports hashes/sizes only -- segment content must not appear
anywhere in the plan, and private segments must never be marked as sendable
to a remote summariser.
"""
import json
import subprocess
import sys

import pytest

from megacook.context import estimate_message_tokens
from megacook.context_compress import main, plan_compression


def msg(role, text, **extra):
    return {"role": role, "content": text, **extra}


def big(role, words=400):
    return msg(role, " ".join(["lorem"] * words))


def actions(plan):
    return [s["action"] for s in plan["segments"]]


# --- fits already -----------------------------------------------------------

def test_fitting_history_is_all_keep():
    messages = [msg("system", "be brief"), msg("user", "hello"),
                msg("assistant", "hi"), msg("user", "thanks")]
    plan = plan_compression(messages, context_tokens=100_000)
    assert plan["fits"] is True
    assert actions(plan) == ["keep"] * 4
    assert plan["planned_tokens"] == plan["original_tokens"]
    assert plan["saved_tokens"] == 0
    assert plan["counts"] == {"keep": 4, "summarise": 0, "drop": 0}


def test_original_tokens_match_estimator():
    messages = [big("user"), big("assistant"), msg("user", "now?")]
    plan = plan_compression(messages, context_tokens=100_000)
    assert plan["original_tokens"] == sum(
        estimate_message_tokens(m) for m in messages)
    for seg, m in zip(plan["segments"], messages):
        assert seg["estimated_tokens"] == estimate_message_tokens(m)


# --- compression behaviour --------------------------------------------------

def test_oldest_summarised_first_recent_kept_verbatim():
    messages = [big("user"), big("assistant"), big("user"), big("assistant"),
                msg("user", "final question")]
    total = sum(estimate_message_tokens(m) for m in messages)
    plan = plan_compression(messages, context_tokens=total - 100)
    assert plan["fits"] is True
    assert plan["planned_tokens"] <= plan["budget_tokens"]
    # Oldest goes first; the latest user turn is protected verbatim.
    assert actions(plan)[0] == "summarise"
    assert actions(plan)[-1] == "keep"
    assert plan["segments"][-1]["protected"] is True
    # Summaries are strictly smaller than the originals they replace.
    for seg in plan["segments"]:
        if seg["action"] == "summarise":
            assert 0 < seg["planned_tokens"] < seg["estimated_tokens"]


def test_drop_phase_after_summarising_is_not_enough():
    messages = [big("user"), big("assistant"), big("user"), big("assistant"),
                msg("user", "final")]
    plan = plan_compression(messages, context_tokens=300)
    assert plan["fits"] is True
    assert plan["planned_tokens"] <= 300
    assert "drop" in actions(plan)
    # Drops also take the oldest first.
    first_drop = actions(plan).index("drop")
    assert all(a == "drop" for a in actions(plan)[:first_drop + 1]
               if a != "summarise") or first_drop == 0
    assert actions(plan)[-1] == "keep"


def test_system_and_pinned_never_summarised_or_dropped():
    messages = [big("system"), big("user", ), big("assistant"),
                {**big("assistant"), "pinned": True}, msg("user", "go")]
    plan = plan_compression(messages, context_tokens=200)
    assert actions(plan)[0] == "keep"
    assert plan["segments"][0]["protected"] is True
    assert actions(plan)[3] == "keep"
    assert plan["segments"][3]["protected"] is True


def test_protected_alone_over_budget_is_infeasible_not_dropped():
    messages = [big("system", 2000), msg("user", "hi")]
    plan = plan_compression(messages, context_tokens=100)
    assert plan["fits"] is False
    assert plan["feasible"] is False
    assert plan["over_by_tokens"] > 0
    assert actions(plan) == ["keep", "keep"]


def test_small_segments_drop_rather_than_summarise():
    messages = [msg("user", "tiny old note"), big("assistant", 2000),
                msg("user", "final")]
    total = sum(estimate_message_tokens(m) for m in messages)
    plan = plan_compression(messages, context_tokens=total - 5)
    # The tiny segment cannot shrink usefully; it is dropped, not summarised.
    assert actions(plan)[0] == "drop"


def test_summary_cap_and_ratio_respected():
    messages = [big("user", 4000), msg("user", "final")]
    plan = plan_compression(messages, context_tokens=600,
                            summary_ratio=0.5, summary_cap_tokens=128)
    seg = plan["segments"][0]
    assert seg["action"] == "summarise"
    assert seg["planned_tokens"] <= 128


# --- privacy ----------------------------------------------------------------

PRIVATE_TEXT = " ".join(["contact me at jane.doe@example.com please"] * 60)
LOCAL_ONLY_TEXT = " ".join(["my medical record and diagnosis details"] * 60)


def test_private_segment_summarise_is_local_only_never_remote():
    messages = [msg("user", PRIVATE_TEXT), big("assistant"),
                msg("user", "final")]
    total = sum(estimate_message_tokens(m) for m in messages)
    plan = plan_compression(messages, context_tokens=total - 50)
    seg = plan["segments"][0]
    assert seg["classification"] in ("private", "local_only")
    if seg["action"] == "summarise":
        assert seg["summarise_lane"] == "local_only"
    assert seg["remote_summarise_allowed"] is False
    assert plan["remote_summarise_tokens"] == sum(
        s["estimated_tokens"] for s in plan["segments"]
        if s["action"] == "summarise" and s["remote_summarise_allowed"])


def test_local_only_classification_for_health_text():
    messages = [msg("user", LOCAL_ONLY_TEXT), msg("user", "final")]
    plan = plan_compression(messages, context_tokens=100_000)
    assert plan["segments"][0]["classification"] == "local_only"
    assert plan["segments"][0]["remote_summarise_allowed"] is False


def test_public_segment_may_summarise_remotely():
    messages = [big("user"), msg("user", "final")]
    total = sum(estimate_message_tokens(m) for m in messages)
    plan = plan_compression(messages, context_tokens=total - 50)
    seg = plan["segments"][0]
    assert seg["classification"] == "public"
    assert seg["action"] == "summarise"
    assert seg["summarise_lane"] == "any"
    assert seg["remote_summarise_allowed"] is True


def test_no_local_summariser_means_private_drops_never_remote():
    messages = [msg("user", PRIVATE_TEXT), big("assistant"),
                msg("user", "final")]
    total = sum(estimate_message_tokens(m) for m in messages)
    plan = plan_compression(messages, context_tokens=total - 50,
                            local_summariser_available=False)
    seg = plan["segments"][0]
    assert seg["action"] != "summarise" or seg["summarise_lane"] == "local_only"
    assert seg["remote_summarise_allowed"] is False
    # With no local summariser the private segment is dropped outright
    # rather than sent anywhere.
    assert seg["action"] == "drop"
    assert seg["reason"] == "private_no_local_summariser"


def test_explicit_public_label_cannot_downgrade_detected_private():
    m = msg("user", PRIVATE_TEXT, classification="public")
    plan = plan_compression([m, msg("user", "final")],
                            context_tokens=100_000)
    assert plan["segments"][0]["classification"] != "public"


def test_explicit_private_label_upgrades_public_text():
    m = msg("user", "ordinary words here", classification="private")
    plan = plan_compression([m, msg("user", "final")],
                            context_tokens=100_000)
    assert plan["segments"][0]["classification"] == "private"
    assert plan["segments"][0]["remote_summarise_allowed"] is False


def test_non_text_content_is_local_only():
    m = {"role": "user",
         "content": [{"type": "image_url",
                      "image_url": {"url": "data:image/png;base64,AAAA"}}]}
    plan = plan_compression([m, msg("user", "final")],
                            context_tokens=100_000)
    assert plan["segments"][0]["classification"] == "local_only"


def test_private_marker_from_cfg():
    cfg = {"security": {"private_markers": ["project codename zebra"]}}
    messages = [msg("user", "the project codename zebra plan"),
                msg("user", "final")]
    plan = plan_compression(messages, context_tokens=100_000, cfg=cfg)
    assert plan["segments"][0]["classification"] != "public"
    assert plan["segments"][0]["remote_summarise_allowed"] is False


def test_plan_contains_no_content_only_hash_and_size():
    secret = "zebra-secret-phrase-12345"
    messages = [msg("user", f"{secret} " + PRIVATE_TEXT),
                msg("user", "final")]
    plan = plan_compression(messages, context_tokens=200)
    blob = json.dumps(plan)
    assert secret not in blob
    assert "jane.doe@example.com" not in blob
    assert "lorem" not in blob
    seg = plan["segments"][0]
    assert len(seg["sha256"]) == 16
    assert all(c in "0123456789abcdef" for c in seg["sha256"])
    assert seg["bytes"] > 0
    # Identical content hashes identically; different content differs.
    again = plan_compression(messages, context_tokens=200)
    assert again["segments"][0]["sha256"] == seg["sha256"]
    other = plan_compression([msg("user", "different"), msg("user", "f")],
                             context_tokens=200)
    assert other["segments"][0]["sha256"] != seg["sha256"]


def test_unknown_role_is_not_echoed():
    m = {"role": "secret-role-name", "content": "hello there"}
    plan = plan_compression([m, msg("user", "final")],
                            context_tokens=100_000)
    assert "secret-role-name" not in json.dumps(plan)
    assert plan["segments"][0]["role"] == "other"


# --- model limits -----------------------------------------------------------

def test_model_spec_supplies_context_and_reserved_output():
    messages = [big("user"), msg("user", "final")]
    spec = {"context_tokens": 1000, "max_output_tokens": 400}
    plan = plan_compression(messages, model=spec)
    assert plan["context_tokens"] == 1000
    assert plan["reserved_output_tokens"] == 400
    assert plan["budget_tokens"] == 600


def test_reserved_output_capped_at_model_max_and_floored_at_min():
    messages = [msg("user", "hi")]
    spec = {"context_tokens": 1000, "max_output_tokens": 100,
            "min_output_tokens": 50}
    plan = plan_compression(messages, model=spec, reserved_output=9999)
    assert plan["reserved_output_tokens"] == 100
    plan = plan_compression(messages, model=spec, reserved_output=1)
    assert plan["reserved_output_tokens"] == 50


def test_overhead_reduces_budget():
    plan = plan_compression([msg("user", "hi")], context_tokens=1000,
                            reserved_output=100, overhead_tokens=50)
    assert plan["budget_tokens"] == 850


@pytest.mark.parametrize("kwargs", [
    {},
    {"context_tokens": 0},
    {"context_tokens": -5},
    {"context_tokens": True},
    {"context_tokens": "1000"},
    {"context_tokens": float("nan")},
    {"context_tokens": 10 ** 30},
    {"model": {}},
    {"model": {"context_tokens": "x"}},
    {"model": {"context_tokens": 100, "max_output_tokens": -1}},
    {"context_tokens": 100, "reserved_output": -1},
    {"context_tokens": 100, "overhead_tokens": float("inf")},
    {"context_tokens": 100, "summary_ratio": 0},
    {"context_tokens": 100, "summary_ratio": 1.5},
    {"context_tokens": 100, "summary_ratio": "x"},
    {"context_tokens": 100, "summary_cap_tokens": 0},
    {"context_tokens": 100, "min_summarise_tokens": -1},
])
def test_invalid_limits_rejected(kwargs):
    with pytest.raises(ValueError):
        plan_compression([msg("user", "hi")], **kwargs)


def test_both_context_and_model_rejected():
    with pytest.raises(ValueError):
        plan_compression([msg("user", "hi")], context_tokens=100,
                         model={"context_tokens": 100})


@pytest.mark.parametrize("bad", [None, "x", 42, {"messages": []}])
def test_invalid_messages_rejected(bad):
    with pytest.raises(ValueError):
        plan_compression(bad, context_tokens=100)


def test_empty_history_fits_trivially():
    plan = plan_compression([], context_tokens=100)
    assert plan["fits"] is True
    assert plan["segments"] == []
    assert plan["original_tokens"] == 0


def test_non_dict_segment_is_classified_private_and_planned():
    plan = plan_compression(["raw string segment", msg("user", "final")],
                            context_tokens=100_000)
    seg = plan["segments"][0]
    assert seg["classification"] != "public"
    assert seg["remote_summarise_allowed"] is False


# --- CLI --------------------------------------------------------------------

def run_cli(payload, *args):
    return subprocess.run(
        [sys.executable, "-m", "megacook.context_compress", *args],
        input=payload, capture_output=True, text=True, timeout=60)


def test_cli_json_from_stdin():
    payload = json.dumps({"messages": [big("user"), msg("user", "final")],
                          "model": {"context_tokens": 400,
                                    "max_output_tokens": 100}})
    proc = run_cli(payload, "--json")
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["fits"] is True
    assert "lorem" not in proc.stdout


def test_cli_bare_list_and_context_flag():
    payload = json.dumps([msg("user", "hello")])
    proc = run_cli(payload, "--json", "--context-tokens", "1000")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["fits"] is True


def test_cli_infeasible_exit_3_still_prints_plan():
    payload = json.dumps({"messages": [big("system", 2000),
                                       msg("user", "hi")]})
    proc = run_cli(payload, "--json", "--context-tokens", "100")
    assert proc.returncode == 3
    assert json.loads(proc.stdout)["fits"] is False


def test_cli_bad_input_exit_1_no_content_echo():
    proc = run_cli('{"messages": [{"role": "user", "content": "sekrit"', "--json")
    assert proc.returncode == 1
    assert "sekrit" not in proc.stdout + proc.stderr


def test_cli_rejects_nan_and_duplicate_keys():
    for payload in ('{"messages": [], "context_tokens": NaN}',
                    '{"messages": [], "messages": []}'):
        proc = run_cli(payload, "--json", "--context-tokens", "100")
        assert proc.returncode == 1, payload


def test_cli_private_marker_flag():
    payload = json.dumps([msg("user", "codename zebra stuff"),
                          msg("user", "final")])
    proc = run_cli(payload, "--json", "--context-tokens", "1000",
                   "--private-marker", "codename zebra")
    assert proc.returncode == 0, proc.stderr
    seg = json.loads(proc.stdout)["segments"][0]
    assert seg["classification"] != "public"


def test_main_human_output_is_counts_only(tmp_path, capsys):
    path = tmp_path / "in.json"
    path.write_text(json.dumps([big("user"), msg("user", "final")]))
    rc = main(["--context-tokens", "300", str(path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "lorem" not in out
    assert "summarise" in out or "drop" in out


def test_private_in_tool_call_arguments_is_not_remote_summarisable():
    m = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "1", "type": "function", "function": {
            "name": "send", "arguments": '{"to": "jane.doe@example.com"}'}}]}
    plan = plan_compression([m, msg("user", "final")], context_tokens=100_000)
    assert plan["segments"][0]["classification"] != "public"
    assert plan["segments"][0]["remote_summarise_allowed"] is False
    assert "jane.doe@example.com" not in json.dumps(plan)


def test_metadata_private_tag_upgrades_segment():
    m = msg("user", "ordinary words", metadata={"private": True})
    plan = plan_compression([m, msg("user", "final")], context_tokens=100_000)
    assert plan["segments"][0]["classification"] != "public"


def test_broken_privacy_cfg_fails_closed():
    cfg = {"security": {"private_patterns": ["(["]}}
    plan = plan_compression([msg("user", "ordinary"), msg("user", "final")],
                            context_tokens=100_000, cfg=cfg)
    assert plan["segments"][0]["classification"] == "local_only"
    assert plan["segments"][0]["remote_summarise_allowed"] is False


def test_reserved_over_context_is_infeasible_even_empty():
    plan = plan_compression([], context_tokens=100, reserved_output=200)
    assert plan["fits"] is False
    assert plan["budget_tokens"] == -100
    assert plan["over_by_tokens"] == 100


def test_cyclic_segment_does_not_crash_or_leak():
    m = {"role": "user", "content": "loop"}
    m["self"] = m
    plan = plan_compression([m, msg("user", "final")], context_tokens=100_000)
    assert "loop" not in json.dumps(plan)
