"""Peer model/data transfer scheduling planner (offline, pure, £0)."""
import copy
import hashlib
import json
import math

import pytest

from megacook.transfer_scheduling_flow import (
    TransferSchedulingError,
    plan_transfer_schedule,
)

CHUNK = 100


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def artifact(aid="model-a", size=250, *, private=False, kind="model",
             weight=1.0, verified=(), chunk=CHUNK):
    n = -(-size // chunk)
    row = {
        "id": aid, "kind": kind, "size_bytes": size,
        "sha256": sha(f"whole:{aid}"),
        "chunk_sha256s": [sha(f"{aid}:{i}") for i in range(n)],
        "chunk_size_bytes": chunk,
        "private": private, "weight": weight,
    }
    if verified:
        row["verified_chunks"] = [
            {"index": i, "sha256": row["chunk_sha256s"][i]} for i in verified]
    return row


def peer(pid="peer-a", *, bw=1000, models=("model-a",), **kw):
    row = {"id": pid, "models": list(models),
           "bandwidth_bytes_per_sec": bw,
           "free": True, "paid": False, "metered": False,
           "status": "healthy"}
    row.update(kw)
    return row


def plan(artifacts, peers, **kw):
    kw.setdefault("bandwidth_cap_bytes_per_sec", 10_000)
    return plan_transfer_schedule(artifacts, peers, **kw)


def only(result):
    assert len(result["artifacts"]) == 1
    return result["artifacts"][0]


# --- chunk plan / checksums -------------------------------------------------

def test_chunk_plan_sizes_offsets_checksums():
    art = only(plan([artifact()], [peer()]))
    assert art["status"] == "planned"
    assert [(c["index"], c["offset"], c["size_bytes"]) for c in art["chunks"]] == [
        (0, 0, 100), (1, 100, 100), (2, 200, 50)]
    assert [c["sha256"] for c in art["chunks"]] == artifact()["chunk_sha256s"]
    assert all(c["state"] == "assigned" and c["peer_id"] == "peer-a"
               for c in art["chunks"])
    assert art["remaining_bytes"] == 250 and art["verified_bytes"] == 0


def test_exact_multiple_and_single_chunk():
    art = only(plan([artifact(size=200)], [peer()]))
    assert [c["size_bytes"] for c in art["chunks"]] == [100, 100]
    art = only(plan([artifact(size=1)], [peer()]))
    assert [c["size_bytes"] for c in art["chunks"]] == [1]


def test_global_chunk_size_when_artifact_omits_it():
    row = artifact(size=250, chunk=50)
    del row["chunk_size_bytes"]
    art = only(plan([row], [peer()], chunk_size_bytes=50))
    assert len(art["chunks"]) == 5


@pytest.mark.parametrize("mutate", [
    lambda r: r.pop("sha256"),
    lambda r: r.pop("size_bytes"),
    lambda r: r.pop("chunk_sha256s"),
    lambda r: r.update(sha256="unknown"),
    lambda r: r.update(sha256=sha("x")[:63]),
    lambda r: r.update(size_bytes=0),
    lambda r: r.update(size_bytes=-5),
    lambda r: r.update(size_bytes=250.0),
    lambda r: r.update(size_bytes=True),
    lambda r: r.update(size_bytes="250"),
    lambda r: r.update(chunk_sha256s=r["chunk_sha256s"][:2]),
    lambda r: r.update(chunk_sha256s=r["chunk_sha256s"] + [sha("extra")]),
    lambda r: r["chunk_sha256s"].__setitem__(1, None),
    lambda r: r.update(weight=0),
    lambda r: r.update(weight=math.inf),
    lambda r: r.update(kind="weights"),
    lambda r: r.update(private="yes"),
    lambda r: r.update(trust="secret"),
    lambda r: r.update(private=True, trust="public"),
    lambda r: r.update(surprise=1),
])
def test_unknown_or_malformed_artifact_fails_closed(mutate):
    row = artifact()
    mutate(row)
    with pytest.raises(TransferSchedulingError):
        plan([row], [peer()])


def test_cloud_model_artifact_refused():
    with pytest.raises(TransferSchedulingError):
        plan([artifact(aid="llama:cloud")], [peer(models=["llama:cloud"])])


def test_duplicate_ids_and_unknown_keys_raise():
    with pytest.raises(TransferSchedulingError):
        plan([artifact(), artifact()], [peer()])
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer(), peer()])
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer(bogus=1)])


# --- resume -----------------------------------------------------------------

def test_resume_only_from_verified_chunks():
    art = only(plan([artifact(verified=(0, 2))], [peer()]))
    assert art["verified_bytes"] == 150
    assert art["remaining_bytes"] == 100
    states = {c["index"]: c["state"] for c in art["chunks"]}
    assert states == {0: "verified", 1: "assigned", 2: "verified"}


def test_checksum_mismatch_chunk_is_refetched_not_trusted():
    row = artifact()
    row["verified_chunks"] = [{"index": 0, "sha256": sha("corrupt")},
                              {"index": 1, "sha256": row["chunk_sha256s"][1],
                               "size_bytes": 99}]
    art = only(plan([row], [peer()]))
    assert art["verified_bytes"] == 0
    assert art["remaining_bytes"] == 250
    assert {(r["index"], r["reason"]) for r in art["rejected_resume"]} == {
        (0, "checksum_mismatch"), (1, "size_mismatch")}


def test_bare_index_resume_claim_rejected():
    row = artifact()
    row["verified_chunks"] = [0, 1]  # no checksum proof
    with pytest.raises(TransferSchedulingError):
        plan([row], [peer()])


def test_duplicate_or_out_of_range_verified_chunk_raises():
    row = artifact(verified=(0,))
    row["verified_chunks"].append(dict(row["verified_chunks"][0]))
    with pytest.raises(TransferSchedulingError):
        plan([row], [peer()])
    row = artifact()
    row["verified_chunks"] = [{"index": 3, "sha256": sha("x")}]
    with pytest.raises(TransferSchedulingError):
        plan([row], [peer()])


def test_fully_verified_is_complete_with_zero_eta():
    result = plan([artifact(verified=(0, 1, 2))], [])
    art = only(result)
    assert art["status"] == "complete"
    assert art["eta_seconds"] == 0
    assert result["makespan_seconds"] == 0


# --- £0 / metered / unknown bandwidth ---------------------------------------

@pytest.mark.parametrize("overrides,reason", [
    ({"paid": True}, "paid_or_metered_link"),
    ({"metered": True}, "paid_or_metered_link"),
    ({"free": False}, "not_proven_free"),
    ({"status": "down"}, "peer_down"),
    ({"status": "unknown"}, "peer_unknown_status"),
    ({"bandwidth_bytes_per_sec": 0}, "zero_bandwidth"),
])
def test_ineligible_peers_excluded_and_reported(overrides, reason):
    art = only(plan([artifact()], [peer(**overrides)]))
    assert art["status"] == "deferred"
    assert all(c["peer_id"] is None for c in art["chunks"])


def test_exclusion_reasons_reported():
    result = plan([artifact()], [peer("paid-peer", paid=True),
                                 peer("metered-peer", metered=True)])
    reasons = {p["peer_id"]: p["exclusion_reason"] for p in result["peers"]}
    assert reasons == {"paid-peer": "paid_or_metered_link",
                       "metered-peer": "paid_or_metered_link"}


def test_missing_cost_or_bandwidth_proof_excluded_not_assumed():
    for drop in ("free", "paid", "metered", "bandwidth_bytes_per_sec", "status"):
        row = peer()
        del row[drop]
        result = plan([artifact()], [row])
        assert only(result)["status"] == "deferred", drop
        assert result["peers"][0]["eligible"] is False, drop


@pytest.mark.parametrize("bw", [-1, math.nan, math.inf, "fast", True])
def test_malformed_bandwidth_raises(bw):
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer(bw=bw)])


def test_paid_fast_peer_never_beats_free_slow_peer():
    result = plan([artifact()], [peer("paid", bw=10**9, paid=True),
                                 peer("free", bw=10)])
    assert {c["peer_id"] for c in only(result)["chunks"]} == {"free"}


# --- privacy / trust ----------------------------------------------------------

def test_private_artifact_only_local_or_trusted():
    peers = [peer("fast-untrusted", bw=10**6),
             peer("slow-trusted", bw=10, trusted=True)]
    art = only(plan([artifact(private=True)], peers))
    assert {c["peer_id"] for c in art["chunks"]} == {"slow-trusted"}


def test_private_with_only_untrusted_source_deferred():
    art = only(plan([artifact(private=True)], [peer(bw=10**6)]))
    assert art["status"] == "deferred"
    assert art["reason"] == "no_eligible_source"


def test_private_trust_label_and_local_peer():
    row = artifact()
    row["trust"] = "private"
    del row["private"]
    art = only(plan([row], [peer("lan", local=True,
                                 endpoint="http://127.0.0.1:11434/v1")]))
    assert art["private"] is True and art["status"] == "planned"


def test_local_claim_with_remote_endpoint_raises():
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer(local=True, endpoint="http://example.com:11434/v1")])
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer(local=True, endpoint="http://localhost:11434/v1")])


def test_conflicting_trust_fields_raise():
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer(trust="untrusted", trusted=True)])
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer(trust="local", local=False)])


def test_public_prefers_trusted_at_equal_bandwidth():
    peers = [peer("aaa-untrusted", bw=1000),
             peer("zzz-trusted", bw=1000, trusted=True)]
    art = only(plan([artifact(size=100)], peers))
    assert art["chunks"][0]["peer_id"] == "zzz-trusted"


def test_cloud_model_holding_ignored():
    row = artifact(aid="data-cloud", kind="data")
    result = plan([row], [peer(models=["data-cloud"])])
    assert only(result)["status"] == "deferred"


# --- source selection / partial holdings -------------------------------------

def test_chunks_balanced_by_bandwidth():
    peers = [peer("fast", bw=300), peer("slow", bw=100)]
    art = only(plan([artifact(size=800)], peers))
    by_peer = {}
    for c in art["chunks"]:
        by_peer[c["peer_id"]] = by_peer.get(c["peer_id"], 0) + c["size_bytes"]
    assert by_peer == {"fast": 600, "slow": 200}


def test_partial_holdings_and_missing_chunks():
    p1 = peer("p1", models=[], holdings={"model-a": [0, 1]})
    art = only(plan([artifact()], [p1]))
    assert art["status"] == "partial"
    assert art["missing_chunks"] == [2]
    assert art["eta_seconds"] is None
    assert art["available_eta_seconds"] is not None


def test_peer_without_artifact_not_used():
    art = only(plan([artifact()], [peer(models=["other-model"])]))
    assert art["status"] == "deferred"
    assert art["missing_chunks"] == [0, 1, 2]


def test_holding_index_out_of_range_raises():
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer(models=[], holdings={"model-a": [3]})])


def test_degraded_peer_derated():
    result = plan([artifact(size=100)], [peer(bw=1000, status="degraded")])
    assert result["peers"][0]["effective_bandwidth_bytes_per_sec"] == 500
    assert only(result)["eta_seconds"] == pytest.approx(0.2)


# --- cap sharing / ETA --------------------------------------------------------

def test_bandwidth_cap_shared_by_weight():
    arts = [artifact("model-a", size=1000, weight=3.0),
            artifact("model-b", size=1000, weight=1.0)]
    peers = [peer("p", bw=10**6, models=["model-a", "model-b"])]
    result = plan(arts, peers, bandwidth_cap_bytes_per_sec=400)
    rates = {a["id"]: a["allocated_bytes_per_sec"] for a in result["artifacts"]}
    assert rates == {"model-a": pytest.approx(300), "model-b": pytest.approx(100)}
    assert sum(rates.values()) <= 400 + 1e-9
    etas = {a["id"]: a["eta_seconds"] for a in result["artifacts"]}
    assert etas["model-a"] == pytest.approx(1000 / 300)
    assert result["makespan_seconds"] == pytest.approx(10.0)


def test_idle_transfer_share_redistributed_and_source_cap_respected():
    arts = [artifact("model-a", size=1000), artifact("model-b", size=1000)]
    peers = [peer("pa", bw=100, models=["model-a"]),
             peer("pb", bw=10**6, models=["model-b"])]
    result = plan(arts, peers, bandwidth_cap_bytes_per_sec=1000)
    rates = {a["id"]: a["allocated_bytes_per_sec"] for a in result["artifacts"]}
    # model-a cannot use more than its source's 100 B/s; model-b gets the rest.
    assert rates["model-a"] == pytest.approx(100)
    assert rates["model-b"] == pytest.approx(900)


def test_eta_reflects_peer_bottleneck():
    art = only(plan([artifact(size=1000)], [peer(bw=100)],
                    bandwidth_cap_bytes_per_sec=10**6))
    assert art["allocated_bytes_per_sec"] == pytest.approx(100)
    assert art["eta_seconds"] == pytest.approx(10.0)


@pytest.mark.parametrize("cap", [None, 0, -1, math.nan, math.inf, "fast", True])
def test_unknown_or_bad_cap_fails_closed(cap):
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer()], bandwidth_cap_bytes_per_sec=cap)


def test_kill_switch_plans_nothing():
    result = plan([artifact(verified=(0,))], [peer()], kill_switch_active=True)
    art = only(result)
    assert art["status"] == "deferred" and art["reason"] == "kill_switch_active"
    assert art["verified_bytes"] == 100
    assert all(c["peer_id"] is None for c in art["chunks"])
    assert result["total_allocated_bytes_per_sec"] == 0


def test_destination_space_gate():
    arts = [artifact("model-a", size=1000, weight=2.0),
            artifact("model-b", size=100, weight=1.0)]
    peers = [peer(models=["model-a", "model-b"])]
    result = plan(arts, peers, destination_free_bytes=500)
    by_id = {a["id"]: a for a in result["artifacts"]}
    assert by_id["model-a"]["status"] == "deferred"
    assert by_id["model-a"]["reason"] == "insufficient_destination_space"
    assert by_id["model-b"]["status"] == "planned"


# --- determinism / purity / bounds -------------------------------------------

def test_deterministic_under_input_permutation_and_json():
    arts = [artifact("model-a", size=500), artifact("model-b", size=300)]
    peers = [peer("p1", bw=300, models=["model-a", "model-b"]),
             peer("p2", bw=700, models=["model-a", "model-b"], trusted=True)]
    first = plan(arts, peers)
    second = plan(list(reversed(copy.deepcopy(arts))),
                  list(reversed(copy.deepcopy(peers))))
    assert first == second
    text = json.dumps(first, sort_keys=True, allow_nan=False)
    assert json.loads(text) == first


def test_inputs_not_mutated():
    arts, peers = [artifact(verified=(0,))], [peer()]
    snapshot = copy.deepcopy((arts, peers))
    plan(arts, peers)
    assert (arts, peers) == snapshot


def test_totals_consistent():
    result = plan([artifact(verified=(0,))], [peer()])
    assert result["total_bytes"] == 250
    assert result["verified_bytes"] == 100
    assert result["remaining_bytes"] == 150
    assert result["assigned_bytes"] == 150
    assert result["peers"][0]["assigned_bytes"] == 150


def test_bounds_enforced():
    with pytest.raises(TransferSchedulingError):
        plan([artifact()] * 1001, [peer()])
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer()] * 1001)
    huge = artifact(size=100)
    huge.update(size_bytes=10**9, chunk_size_bytes=1)
    with pytest.raises(TransferSchedulingError):
        plan([huge], [peer()])


def test_error_is_value_error():
    assert issubclass(TransferSchedulingError, ValueError)


def test_status_available_conflicts_raise():
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer(status="degraded", available=False)])
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer(status="down", available=True)])
    row = peer(available=True)
    del row["status"]
    assert only(plan([artifact()], [row]))["status"] == "planned"


def test_model_alias_cannot_bypass_cloud_check_via_kind_data():
    row = artifact(aid="llama:cloud", kind="data")
    row["model"] = row.pop("id")
    with pytest.raises(TransferSchedulingError):
        plan([row], [peer(models=["llama:cloud"])])


def test_duplicate_peer_holdings_raise():
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer(models=["model-a", "model-a"])])


def test_remote_endpoint_credentials_raise():
    with pytest.raises(TransferSchedulingError):
        plan([artifact()], [peer(endpoint="http://user:pass@peer.example:9/v1")])


def test_uppercase_checksum_resume_matches():
    row = artifact()
    row["verified_chunks"] = [
        {"index": 0, "sha256": row["chunk_sha256s"][0].upper()}]
    assert only(plan([row], [peer()]))["verified_bytes"] == 100
