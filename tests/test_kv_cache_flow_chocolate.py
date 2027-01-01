"""Tests for the offline KV-cache prefix-reuse / eviction planner."""
import json
import subprocess
import sys

import pytest

from megacook.kv_cache_flow import main, plan_kv_cache

H1 = "a" * 64
H2 = "b" * 64
H3 = "c" * 64
NOW = 1_700_000_000.0


def prompt(pid, h=H1, size=1000, tokens=100, **kw):
    rec = {"id": pid, "prefix_hash": h, "size_bytes": size,
           "prefix_tokens": tokens, "model": "local-7b", "state": "queued"}
    rec.update(kw)
    return rec


def entry(h=H1, size=1000, tokens=100, **kw):
    rec = {"prefix_hash": h, "size_bytes": size, "prefix_tokens": tokens,
           "model": "local-7b", "last_used_ts": NOW - 60}
    rec.update(kw)
    return rec


def actions(plan):
    return [p["action"] for p in plan["prompts"]]


# --- prefix reuse -----------------------------------------------------------

def test_queued_prompts_share_one_prefix_compute():
    plan = plan_kv_cache([prompt("p1"), prompt("p2"), prompt("p3")], [], now=NOW)
    assert actions(plan) == ["compute_prefix", "reuse_queued", "reuse_queued"]
    assert plan["summary"]["tokens_saved"] == 200
    assert plan["summary"]["kv_bytes_avoided"] == 2000
    assert plan["summary"]["new_prefix_bytes"] == 1000
    assert plan["summary"]["groups"] == 1


def test_resident_entry_is_reused_by_all_queued():
    plan = plan_kv_cache([prompt("p1"), prompt("p2")], [entry()], now=NOW)
    assert actions(plan) == ["reuse_resident", "reuse_resident"]
    assert plan["summary"]["tokens_saved"] == 200
    assert plan["summary"]["new_prefix_bytes"] == 0
    assert plan["entries"][0]["action"] == "protected"
    assert plan["entries"][0]["protected_reason"] == "queued_reuse"


def test_leader_is_earliest_queued_not_first_listed():
    plan = plan_kv_cache(
        [prompt("late", created_ts=NOW - 10), prompt("early", created_ts=NOW - 99)],
        [], now=NOW)
    assert actions(plan) == ["reuse_queued", "compute_prefix"]


def test_different_model_never_reuses():
    plan = plan_kv_cache([prompt("p1", model="m-a"), prompt("p2", model="m-b")],
                         [entry(model="m-c")], now=NOW)
    assert actions(plan) == ["compute_prefix", "compute_prefix"]


def test_metadata_conflict_blocks_sharing():
    plan = plan_kv_cache([prompt("p1", size=1000), prompt("p2", size=2000)],
                         [entry(size=1000)], now=NOW)
    assert "reuse_queued" not in actions(plan)
    assert "reuse_resident" not in actions(plan)
    assert "metadata_conflict" in plan["warnings"]


def test_missing_size_metadata_still_shares_by_hash():
    p2 = prompt("p2")
    del p2["size_bytes"]
    plan = plan_kv_cache([prompt("p1"), p2], [], now=NOW)
    assert actions(plan) == ["compute_prefix", "reuse_queued"]
    assert plan["summary"]["new_prefix_bytes"] == 1000


def test_bytes_per_token_derives_size():
    p = prompt("p1")
    del p["size_bytes"]
    plan = plan_kv_cache([p], [], now=NOW, bytes_per_token=16)
    assert plan["summary"]["new_prefix_bytes"] == 1600


def test_no_or_bad_hash_computes_full_and_never_groups():
    plan = plan_kv_cache(
        [prompt("p1", h="not a hash!!"), prompt("p2", h="not a hash!!"),
         {"id": "p3", "state": "queued"}],
        [], now=NOW)
    assert actions(plan) == ["compute_full"] * 3
    assert plan["summary"]["tokens_saved"] == 0


def test_sha256_prefixed_hash_normalised():
    plan = plan_kv_cache([prompt("p1", h="sha256:" + H1.upper())],
                         [entry(h=H1)], now=NOW)
    assert actions(plan) == ["reuse_resident"]


# --- privacy ----------------------------------------------------------------

def test_private_prefix_never_shared_across_tenants():
    plan = plan_kv_cache(
        [prompt("p1", private=True, tenant="alice"),
         prompt("p2", private=True, tenant="bob")],
        [entry(private=True, tenant="alice")], now=NOW)
    # alice reuses her resident entry; bob must compute his own copy.
    assert actions(plan) == ["reuse_resident", "compute_prefix"]


def test_private_same_tenant_shares():
    plan = plan_kv_cache(
        [prompt("p1", private=True, tenant="alice"),
         prompt("p2", trust="private", submitter="alice")],
        [], now=NOW)
    assert actions(plan) == ["compute_prefix", "reuse_queued"]


def test_private_and_public_never_mix_either_way():
    plan = plan_kv_cache(
        [prompt("priv", private=True, tenant="alice"), prompt("pub")],
        [entry()], now=NOW)  # public resident entry
    assert actions(plan) == ["compute_prefix", "reuse_resident"]
    plan2 = plan_kv_cache([prompt("pub")],
                          [entry(private=True, tenant="alice")], now=NOW)
    assert actions(plan2) == ["compute_prefix"]


def test_private_without_tenant_is_isolated():
    plan = plan_kv_cache(
        [prompt("p1", private=True), prompt("p2", private=True)],
        [entry(private=True)], now=NOW)
    assert actions(plan) == ["compute_prefix", "compute_prefix"]
    assert "private_without_tenant" in plan["warnings"]


def test_public_prefix_shared_across_tenants():
    plan = plan_kv_cache(
        [prompt("p1", tenant="alice"), prompt("p2", tenant="bob")], [], now=NOW)
    assert actions(plan) == ["compute_prefix", "reuse_queued"]


def test_ambiguous_private_flag_fails_closed():
    plan = plan_kv_cache(
        [prompt("p1", private="yes", tenant="alice"),
         prompt("p2", tenant="bob")],
        [], now=NOW)
    assert actions(plan) == ["compute_prefix", "compute_prefix"]


def test_overlong_tenant_never_truncated_into_a_match():
    long_a = "t" * 300 + "A"
    long_b = "t" * 300 + "B"
    plan = plan_kv_cache(
        [prompt("p1", private=True, tenant=long_a),
         prompt("p2", private=True, tenant=long_b)],
        [], now=NOW)
    assert actions(plan) == ["compute_prefix", "compute_prefix"]


# --- eviction ---------------------------------------------------------------

def test_lru_eviction_order_and_minimal_evict_now():
    entries = [
        entry(H1, size=500, last_used_ts=NOW - 10),    # freshest
        entry(H2, size=500, last_used_ts=NOW - 1000),  # oldest
        entry(H3, size=500, last_used_ts=NOW - 100),
    ]
    plan = plan_kv_cache([], entries, now=NOW, vram_budget_bytes=1000)
    cand = [e["index"] for e in plan["eviction_candidates"]]
    assert cand == [1, 2, 0]
    assert [e["index"] for e in plan["evict_now"]] == [1]
    assert plan["summary"]["projected_bytes"] == 1000
    assert plan["summary"]["fits"] is True


def test_pinned_live_and_refcount_entries_never_evicted():
    entries = [
        entry(H1, size=900, pinned=True, last_used_ts=NOW - 9999),
        entry(H2, size=900, live_session=True, last_used_ts=NOW - 9999),
        entry(H3, size=900, refcount=2, last_used_ts=NOW - 9999),
        entry("d" * 64, size=100, last_used_ts=NOW - 9999),
    ]
    plan = plan_kv_cache([], entries, now=NOW, vram_budget_bytes=100)
    assert [e["index"] for e in plan["evict_now"]] == [3]
    assert plan["summary"]["fits"] is False
    assert plan["summary"]["shortfall_bytes"] == 2700 - 100
    assert plan["summary"]["protected_bytes"] == 2700


def test_live_sessions_argument_protects_entry():
    entries = [entry(H1, size=500, session_id="sess-1", last_used_ts=NOW - 9999),
               entry(H2, size=500, last_used_ts=NOW - 9999)]
    plan = plan_kv_cache([], entries, now=NOW, vram_budget_bytes=500,
                         live_sessions=["sess-1"])
    assert [e["index"] for e in plan["evict_now"]] == [1]
    assert plan["entries"][0]["protected_reason"] == "live_session"


def test_queued_reuse_entry_protected_from_eviction():
    entries = [entry(H1, size=800, last_used_ts=NOW - 9999),
               entry(H2, size=800, last_used_ts=NOW - 9999)]
    plan = plan_kv_cache([prompt("p1", size=800)], entries, now=NOW,
                         vram_budget_bytes=800)
    assert [e["index"] for e in plan["evict_now"]] == [1]
    assert actions(plan) == ["reuse_resident"]


def test_duplicate_resident_copy_evicted_first():
    entries = [entry(H1, size=500, last_used_ts=NOW - 10),
               entry(H1, size=500, last_used_ts=NOW - 5),
               entry(H2, size=500, last_used_ts=NOW - 9999)]
    plan = plan_kv_cache([], entries, now=NOW, vram_budget_bytes=1000)
    assert plan["eviction_candidates"][0]["duplicate"] is True
    assert len(plan["evict_now"]) == 1
    assert plan["evict_now"][0]["duplicate"] is True


def test_new_prefix_reservation_drives_eviction():
    entries = [entry(H2, size=900, last_used_ts=NOW - 9999)]
    plan = plan_kv_cache([prompt("p1", size=500)], entries, now=NOW,
                         vram_budget_bytes=1000)
    assert [e["index"] for e in plan["evict_now"]] == [0]
    assert plan["summary"]["projected_bytes"] == 500
    assert actions(plan) == ["compute_prefix"]


def test_too_big_leader_deferred_smaller_later_admitted():
    plan = plan_kv_cache(
        [prompt("big", H1, size=5000), prompt("big2", H1, size=5000),
         prompt("small", H2, size=100, tokens=10)],
        [], now=NOW, vram_budget_bytes=1000)
    assert actions(plan) == ["deferred", "deferred", "compute_prefix"]
    assert plan["summary"]["deferred"] == 2
    assert plan["summary"]["fits"] is False


def test_unknown_size_leader_deferred_under_budget_only():
    p = prompt("p1")
    del p["size_bytes"]
    del p["prefix_tokens"]
    plan = plan_kv_cache([p], [], now=NOW, vram_budget_bytes=10**9)
    assert actions(plan) == ["deferred"]
    plan2 = plan_kv_cache([dict(p)], [], now=NOW)
    assert actions(plan2) == ["compute_prefix"]
    assert plan2["summary"]["fits"] is None


def test_zero_budget_evicts_all_evictable_defers_new():
    plan = plan_kv_cache([prompt("p1")], [entry(H2, size=10)], now=NOW,
                         vram_budget_bytes=0)
    assert [e["index"] for e in plan["evict_now"]] == [0]
    assert actions(plan) == ["deferred"]
    assert plan["summary"]["projected_bytes"] == 0


def test_no_budget_no_eviction():
    plan = plan_kv_cache([], [entry(size=10**9)], now=NOW)
    assert plan["evict_now"] == []
    assert plan["summary"]["fits"] is None
    assert len(plan["eviction_candidates"]) == 1


def test_unknown_age_evicted_after_known_old():
    e_old = entry(H1, size=100, last_used_ts=NOW - 5000)
    e_unknown = entry(H2, size=100)
    del e_unknown["last_used_ts"]
    e_nan = entry(H3, size=100, last_used_ts=float("nan"))
    plan = plan_kv_cache([], [e_unknown, e_nan, e_old], now=NOW,
                         vram_budget_bytes=100)
    cand = [e["index"] for e in plan["eviction_candidates"]]
    assert cand[0] == 2 and sorted(cand[1:]) == [0, 1]


def test_future_timestamp_clamped_not_oldest():
    entries = [entry(H1, size=100, last_used_ts=NOW + 10**6),
               entry(H2, size=100, last_used_ts=NOW - 5)]
    plan = plan_kv_cache([], entries, now=NOW, vram_budget_bytes=100)
    assert [e["index"] for e in plan["evict_now"]] == [1]


def test_age_seconds_shape_supported():
    e = entry(H1, size=100)
    del e["last_used_ts"]
    e["age_seconds"] = 5000
    plan = plan_kv_cache([], [e, entry(H2, size=100, last_used_ts=NOW - 5)],
                         now=NOW, vram_budget_bytes=100)
    assert [x["index"] for x in plan["evict_now"]] == [0]


# --- validation / safety ----------------------------------------------------

@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), True, "1000"])
def test_invalid_budget_rejected(bad):
    with pytest.raises(ValueError):
        plan_kv_cache([], [], now=NOW, vram_budget_bytes=bad)


def test_bool_and_nan_sizes_are_invalid_entries():
    plan = plan_kv_cache(
        [prompt("p1")],
        [entry(size=True), entry(H2, size=float("nan")), entry(H3, size=-5)],
        now=NOW, vram_budget_bytes=10**6)
    assert plan["summary"]["invalid_entries"] == 3
    assert actions(plan) == ["compute_prefix"]  # no bogus resident hit
    assert plan["summary"]["fits"] is False  # unknown occupancy: fail closed


def test_duplicate_prompt_id_and_terminal_states_skipped():
    plan = plan_kv_cache(
        [prompt("p1"), prompt("p1"), prompt("done1", state="done"),
         prompt("run1", state="running"), prompt("p2")],
        [], now=NOW)
    assert actions(plan) == ["compute_prefix", "skipped", "skipped",
                             "skipped", "reuse_queued"]
    assert "duplicate_prompt_id" in plan["warnings"]


def test_output_is_hash_and_size_only():
    secret = "SECRET-PROMPT-TEXT-xyzzy"
    plan = plan_kv_cache(
        [prompt("job-secret-id", private=True, tenant="tenant-secret",
                prompt=secret, session_id="session-secret")],
        [entry(private=True, tenant="tenant-secret", session_id="s2")],
        now=NOW, vram_budget_bytes=10**6, live_sessions=["session-secret"])
    blob = json.dumps(plan)
    for leaked in (secret, "job-secret-id", "tenant-secret",
                   "session-secret", H1, "local-7b"):
        assert leaked not in blob


def test_suggested_order_clusters_reusers_behind_leader():
    plan = plan_kv_cache(
        [prompt("a1", H1), prompt("b1", H2), prompt("a2", H1),
         prompt("b2", H2), prompt("solo", h="zz")],
        [], now=NOW)
    order = plan["suggested_order"]
    assert len(order) == 5
    pos = {fp: i for i, fp in enumerate(order)}
    by_index = {p["index"]: p["prompt"] for p in plan["prompts"]}
    assert pos[by_index[0]] < pos[by_index[2]]
    assert abs(pos[by_index[0]] - pos[by_index[2]]) == 1
    assert abs(pos[by_index[1]] - pos[by_index[3]]) == 1


def test_entries_mapping_shape():
    plan = plan_kv_cache([prompt("p1")],
                         {H1: {"size_bytes": 1000, "prefix_tokens": 100,
                               "model": "local-7b"}},
                         now=NOW)
    assert actions(plan) == ["reuse_resident"]


def test_deterministic_tie_break():
    entries = [entry(H2, size=100, last_used_ts=NOW - 10),
               entry(H1, size=100, last_used_ts=NOW - 10)]
    a = plan_kv_cache([], entries, now=NOW, vram_budget_bytes=0)
    b = plan_kv_cache([], list(reversed(entries)), now=NOW, vram_budget_bytes=0)
    assert [e["entry"] for e in a["eviction_candidates"]] == \
           [e["entry"] for e in b["eviction_candidates"]]


# --- CLI --------------------------------------------------------------------

def test_cli_json_stdin(capsys, monkeypatch):
    payload = {"prompts": [prompt("p1"), prompt("p2")], "entries": [],
               "vram_budget_bytes": 5000, "now": NOW}
    monkeypatch.setattr(sys, "stdin", _Stdin(json.dumps(payload)))
    assert main(["--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["summary"]["tokens_saved"] == 100
    assert out["summary"]["fits"] is True


def test_cli_human_summary(capsys, monkeypatch):
    payload = {"prompts": [prompt("p1")], "entries": [], "now": NOW}
    monkeypatch.setattr(sys, "stdin", _Stdin(json.dumps(payload)))
    assert main([]) == 0
    assert "compute_prefix=1" in capsys.readouterr().out


def test_cli_invalid_input_exit_2_without_echo(capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", _Stdin('{"prompts": "SECRET-xyzzy"'))
    assert main(["--json"]) == 2
    err = capsys.readouterr()
    assert "SECRET-xyzzy" not in err.out + err.err


def test_cli_module_entrypoint():
    payload = json.dumps({"prompts": [prompt("p1")], "entries": [], "now": NOW})
    proc = subprocess.run(
        [sys.executable, "-m", "megacook.kv_cache_flow", "--json"],
        input=payload, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["summary"]["compute_prefix"] == 1


class _Stdin:
    def __init__(self, text):
        self._text = text

    def read(self, *_args):
        return self._text
