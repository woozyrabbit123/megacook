import json
import math

import pytest

from megacook.cache import cache_key
from megacook.cache_sharing import plan_cache_sharing

NOW = 1_700_000_000.0


def h(n):
    return f"{n:064x}"


def entry(n, *, size=100, hits=1, trust="public", **kw):
    return {"hash": h(n), "size_bytes": size, "hits": hits, "trust": trust, **kw}


def peer(node="peer-b", status="healthy", **kw):
    return {"node_id": node, "status": status, **kw}


def plan(entries, peers=None, **kw):
    return plan_cache_sharing(entries, [peer()] if peers is None else peers,
                              now=NOW, **kw)


def test_public_entries_ordered_by_hit_value_hash_and_size_only():
    secret = "PROMPT-SECRET-TEXT"
    out = plan([
        entry(1, size=500, hits=2, value=secret, content=secret),
        entry(2, size=900, hits=9),
        entry(3, size=100, hits=9),
        entry(4, size=100, hits=9),
    ])
    assert [e["hash"] for e in out["shareable"]] == [h(3), h(4), h(2), h(1)]
    assert out["shareable"][0] == {"hash": h(3), "size_bytes": 100,
                                   "hits": 9, "hit_value": 9}
    assert secret not in json.dumps(out)
    assert out["totals"] == {"shareable_entries": 4, "shareable_bytes": 1600,
                             "shareable_hits": 29, "withheld_entries": 0}
    assert out["sync_performed"] is False
    assert out["action"] == "plan_only"


def test_real_cache_key_shape_accepted_and_normalised():
    key = cache_key({"messages": [{"role": "user", "content": "hi"}]},
                    "agent", "public")
    out = plan([{"key": key.upper(), "bytes": 10, "hit_count": 3,
                 "classification": " Public "}])
    assert out["shareable"][0]["hash"] == key


@pytest.mark.parametrize("row,reason", [
    (entry(1, trust="private"), "private"),
    (entry(1, trust="public", local_only=True), "local_only"),
    (entry(1, trust="local-only"), "local_only"),
    (entry(1, trust="public", classification="private"), "private"),
    (entry(1, trust="public", private=True), "private"),
    (entry(1, trust="public", classification="mystery"), "unknown"),
    ({"hash": h(1), "size_bytes": 10, "hits": 5}, "unknown"),
    (entry(1, trust=""), "unknown"),
    (entry(1, trust=None), "unknown"),
    (entry(1, trust="public-ish"), "unknown"),
    (entry(1, expires_at=NOW), "expired"),
    (entry(1, expires_at=NOW - 1), "expired"),
])
def test_private_local_unknown_expired_never_shared(row, reason):
    out = plan([row, entry(2, hits=1)])
    assert [e["hash"] for e in out["shareable"]] == [h(2)]
    assert out["withheld"][reason] == 1
    # Withheld entries are counts only: their hash never appears either.
    assert h(1) not in json.dumps(out)


@pytest.mark.parametrize("row", [
    None, "row", 42, [], {},
    entry(1, size=-1), entry(1, size=math.nan), entry(1, size=math.inf),
    entry(1, size=True), entry(1, size=1.5), entry(1, size="100"),
    entry(1, hits=-1), entry(1, hits=math.nan), entry(1, hits=math.inf),
    entry(1, hits=True), entry(1, hits=2.5), entry(1, hits="9"),
    entry(1, expires_at=math.nan), entry(1, expires_at="soon"),
    {"hash": "not-a-hash-prompt-text", "size_bytes": 1, "hits": 1,
     "trust": "public"},
    {"hash": h(1)[:63], "size_bytes": 1, "hits": 1, "trust": "public"},
    {"hash": "g" * 64, "size_bytes": 1, "hits": 1, "trust": "public"},
    {"size_bytes": 1, "hits": 1, "trust": "public"},
    {"hash": h(1), "hits": 1, "trust": "public"},
    entry(1, local_only="yes"), entry(1, private=1),
    entry(1, size=10 ** 400), entry(1, hits=10 ** 400),
])
def test_corrupt_rows_withheld_and_never_echoed(row):
    out = plan([row, entry(2)])
    assert [e["hash"] for e in out["shareable"]] == [h(2)]
    assert out["withheld"]["corrupt"] == 1
    assert "prompt-text" not in json.dumps(out)


def test_duplicate_hash_private_signal_wins_and_public_merges():
    out = plan([entry(1, hits=5), entry(1, hits=7, trust="private"),
                entry(2, hits=1), entry(2, hits=4), entry(2, hits=2)])
    assert [(e["hash"], e["hits"]) for e in out["shareable"]] == [(h(2), 4)]
    assert out["withheld"]["private"] == 1
    assert out["duplicates_merged"] == 3


def test_duplicate_hash_with_conflicting_size_is_corrupt():
    out = plan([entry(1, size=100), entry(1, size=200), entry(2)])
    assert [e["hash"] for e in out["shareable"]] == [h(2)]
    assert out["withheld"]["corrupt"] == 1


def test_budget_greedy_by_hit_value_skips_oversize_keeps_smaller():
    out = plan([entry(1, size=900, hits=10), entry(2, size=600, hits=9),
                entry(3, size=400, hits=8), entry(4, size=1, hits=7)],
               max_bytes=1000, max_entries=2)
    assert [e["hash"] for e in out["shareable"]] == [h(1), h(4)]
    assert out["withheld"]["over_budget"] == 2
    assert out["totals"]["shareable_bytes"] == 901


def test_only_healthy_peers_get_sync_order_sorted_by_node():
    out = plan([entry(1), entry(2, hits=5)], peers=[
        peer("peer-z"), peer("peer-a"), peer("peer-d", "degraded"),
        peer("peer-x", "down"), peer("peer-u", "unknown"),
        peer("peer-w", "weird"), {"status": "healthy"}, "junk",
        peer("self"), peer("peer-a", "down"),  # duplicate conflict: excluded
    ], self_id="self")
    assert out["eligible_peers"] == ["peer-z"]
    assert out["sync_order"] == [{
        "peer": "peer-z", "hashes": [h(2), h(1)],
        "entries": 2, "total_bytes": 200}]
    excluded = {p["node_id"]: p["status"] for p in out["excluded_peers"]}
    assert excluded == {"peer-a": "conflicting", "peer-d": "degraded",
                        "peer-u": "unknown", "peer-w": "unknown",
                        "peer-x": "down", "self": "self"}
    assert out["corrupt_peers"] == 2


def test_peer_status_derived_from_heartbeat_timestamp():
    out = plan([entry(1)], peers=[
        {"node_id": "fresh", "last_ts": NOW - 5},
        {"node_id": "stale", "last_ts": NOW - 10_000},
        {"node_id": "nan-peer", "last_ts": math.nan},
        {"node_id": "no-ts"},
    ], peer_interval=10, miss_threshold=3, down_threshold=6)
    assert out["eligible_peers"] == ["fresh"]
    excluded = {p["node_id"]: p["status"] for p in out["excluded_peers"]}
    assert excluded == {"nan-peer": "down", "no-ts": "unknown",
                        "stale": "down"}


def test_no_peers_no_sync_but_manifest_still_planned():
    out = plan([entry(1)], peers=[])
    assert out["shareable"] and out["sync_order"] == []
    assert out["eligible_peers"] == []


def test_missing_hits_defaults_zero_and_sorts_last():
    row = entry(1)
    del row["hits"]
    out = plan([row, entry(2, hits=0, size=50)])
    assert [e["hash"] for e in out["shareable"]] == [h(2), h(1)]
    assert out["shareable"][1]["hits"] == 0


@pytest.mark.parametrize("kw", [
    {"now": math.nan}, {"now": math.inf}, {"now": "now"}, {"now": True},
    {"max_bytes": 0}, {"max_bytes": -5}, {"max_bytes": math.nan},
    {"max_bytes": True}, {"max_entries": 1.5}, {"peer_interval": 0},
    {"miss_threshold": -1}, {"down_threshold": math.inf},
])
def test_invalid_plan_parameters_raise(kw):
    kw.setdefault("now", NOW)
    with pytest.raises(ValueError):
        plan_cache_sharing([entry(1)], [peer()], **kw)


@pytest.mark.parametrize("entries,peers", [
    (None, []), ("entries", []), (b"entries", []), ([], None),
    ([], "peers"), ({"hash": h(1)}, []),
])
def test_invalid_containers_raise(entries, peers):
    with pytest.raises(ValueError):
        plan_cache_sharing(entries, peers, now=NOW)


def test_inputs_not_mutated():
    rows = [entry(1, value={"x": 1}), entry(2, hits=3)]
    peers = [peer()]
    snapshot = json.dumps([rows, peers], sort_keys=True)
    plan(rows, peers=peers)
    assert json.dumps([rows, peers], sort_keys=True) == snapshot
