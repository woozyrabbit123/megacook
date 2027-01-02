"""Warm pool: prefix keys, lease checkout, eviction, compaction."""
import pytest

from megacook.warm_pool import WarmPool, compact_context, prefix_cache_key

SECRET = "sk-live-SECRETVALUE-1234567890"


def key(model="local/model", system="be helpful", memory="likes tea"):
    return prefix_cache_key(model, system, memory)


# --- prefix keys -------------------------------------------------------

def test_key_deterministic_and_content_free():
    k1 = prefix_cache_key("m", f"prompt {SECRET}", f"memory {SECRET}")
    k2 = prefix_cache_key("m", f"prompt {SECRET}", f"memory {SECRET}")
    assert k1 == k2 and len(k1) == 64
    assert SECRET not in k1
    int(k1, 16)  # hex only


def test_key_field_boundaries_cannot_be_forged():
    assert prefix_cache_key("ab", "c", "") != prefix_cache_key("a", "bc", "")
    assert prefix_cache_key("m", "sys", "mem") != \
        prefix_cache_key("m", "sysmem", "")
    assert prefix_cache_key("m", "s", "") != prefix_cache_key("m2", "s", "")


def test_key_tools_order_insensitive_but_content_sensitive():
    t1 = [{"name": "a", "x": 1}]
    t2 = [{"x": 1, "name": "a"}]
    assert prefix_cache_key("m", "s", "", t1) == \
        prefix_cache_key("m", "s", "", t2)
    assert prefix_cache_key("m", "s", "", t1) != prefix_cache_key("m", "s")


@pytest.mark.parametrize("args", [
    ("", "s", ""), (None, "s", ""), ("m", None, ""), ("m", "s", 42),
    ("m" * 300, "s", ""), ("m", "x" * (5 * 1024 * 1024), ""),
])
def test_key_rejects_hostile_input(args):
    with pytest.raises(ValueError):
        prefix_cache_key(*args)
    with pytest.raises(ValueError):
        prefix_cache_key("m", "s", "", tools={"not": "a list"})
    with pytest.raises(ValueError):
        prefix_cache_key("m", "s", "", tools=[object()])


# --- pool leases -------------------------------------------------------

def test_checkout_checkin_roundtrip_and_double_checkout_refused():
    pool = WarmPool()
    k = key()
    assert pool.checkout(k) is None  # miss
    assert pool.register(k, "worker-1")
    worker, lease = pool.checkout(k)
    assert worker == "worker-1"
    assert pool.checkout(k) is None  # already leased: never double-hand
    assert not pool.register(k, "worker-2")  # never replace mid-flight
    assert not pool.checkin(k, "wrong-token")
    assert pool.checkout(k) is None  # still leased after bad checkin
    assert pool.checkin(k, lease)
    worker2, lease2 = pool.checkout(k)
    assert worker2 == "worker-1" and lease2 != lease
    assert pool.snapshot()["hits"] == 2


def test_kill_switch_refuses_and_broken_hook_fails_closed():
    on = WarmPool(kill_switch_check=lambda: True)
    assert not on.register(key(), "w")
    assert on.checkout(key()) is None

    def boom():
        raise RuntimeError("cannot tell")

    broken = WarmPool(kill_switch_check=boom)
    assert not broken.register(key(), "w")
    assert broken.checkout(key()) is None
    assert broken.snapshot()["refused_kill_switch"] >= 2


def test_lru_eviction_and_bounded_when_all_leased():
    pool = WarmPool(max_workers=2)
    k1, k2, k3 = key(memory="1"), key(memory="2"), key(memory="3")
    pool.register(k1, "w1")
    pool.register(k2, "w2")
    pool.checkout(k1)  # k1 leased + most recent; k2 is LRU idle
    assert pool.register(k3, "w3")  # evicts k2, keeps leased k1
    assert pool.checkout(k2) is None
    pool.checkout(k3)
    assert not pool.register(key(memory="4"), "w4")  # all leased: bounded
    assert pool.snapshot()["workers"] == 2


def test_idle_ttl_eviction():
    now = [1000.0]
    pool = WarmPool(idle_ttl_seconds=60, clock=lambda: now[0])
    k = key()
    pool.register(k, "w")
    now[0] += 61
    assert pool.checkout(k) is None
    assert pool.snapshot()["evictions"] == 1


def test_drop_and_snapshot_never_leak():
    pool = WarmPool()
    k = prefix_cache_key("m", SECRET, SECRET)
    pool.register(k, object())
    snap = pool.snapshot()
    assert SECRET not in repr(snap) and k not in repr(snap)
    worker, lease = pool.checkout(k)
    assert not pool.drop(k)  # leased
    pool.checkin(k, lease)
    assert pool.drop(k)
    assert pool.checkout(k) is None


@pytest.mark.parametrize("kwargs", [
    {"max_workers": 0}, {"max_workers": True}, {"max_workers": 10 ** 9},
    {"idle_ttl_seconds": 0}, {"idle_ttl_seconds": -5},
    {"idle_ttl_seconds": float("inf")},
])
def test_pool_bounds_validated(kwargs):
    with pytest.raises(ValueError):
        WarmPool(**kwargs)
    pool = WarmPool()
    with pytest.raises(ValueError):
        pool.checkout("not-a-digest")
    with pytest.raises(ValueError):
        pool.register(SECRET, "w")  # raw content is not a key


# --- compaction --------------------------------------------------------

def msgs(n_middle=10, size=200):
    out = [{"role": "system", "content": "sys " + SECRET}]
    out += [{"role": "user" if i % 2 == 0 else "assistant",
             "content": f"turn{i} " + "x" * size} for i in range(n_middle)]
    out.append({"role": "user", "content": "latest question"})
    return out


def test_compact_keeps_head_and_tail_within_budget():
    out, dropped = compact_context(msgs(), budget_bytes=1500)
    assert dropped > 0
    assert out[0]["role"] == "system" and "sys" in out[0]["content"]
    assert out[-1]["content"] == "latest question"
    marker = [m for m in out if "compacted" in str(m["content"])]
    assert len(marker) == 1 and SECRET not in marker[0]["content"]
    import json
    total = sum(len(json.dumps(m, sort_keys=True).encode()) for m in out)
    assert total <= 1500 + 100  # separator slack in this estimate


def test_compact_noop_when_fits_and_none_when_protected_too_big():
    small = msgs(n_middle=1, size=10)
    out, dropped = compact_context(small, budget_bytes=100000)
    assert dropped == 0 and out == small
    huge_head = [{"role": "system", "content": "x" * 5000},
                 {"role": "user", "content": "hi"}]
    assert compact_context(huge_head, budget_bytes=500) is None


@pytest.mark.parametrize("bad", [
    None, [], "text", [{"role": "user"}], [{"content": "x"}],
    [{"role": 7, "content": "x"}], [{"role": "user", "content": object()}],
])
def test_compact_malformed_fails_closed(bad):
    with pytest.raises(ValueError):
        compact_context(bad, budget_bytes=1000)
    with pytest.raises(ValueError):
        compact_context(msgs(), budget_bytes=0)
    with pytest.raises(ValueError):
        compact_context(msgs(), budget_bytes=True)


# --- Cookie router contract -------------------------------------------

def test_key_includes_versions_route_repo():
    base = prefix_cache_key("m", "s", "", tokenizer_version="tok1",
                            context_version="ctx1", compaction_version="c1",
                            route="fast", repo_id="megacook")
    for kw in ({"tokenizer_version": "tok2"}, {"context_version": "ctx2"},
               {"compaction_version": "c2"}, {"route": "slow"},
               {"repo_id": "other"}):
        args = dict(tokenizer_version="tok1", context_version="ctx1",
                    compaction_version="c1", route="fast", repo_id="megacook")
        args.update(kw)
        assert prefix_cache_key("m", "s", "", **args) != base
    with pytest.raises(ValueError):
        prefix_cache_key("m", "s", "", route="x" * 300)


def test_try_checkout_lease_and_cold_fallback():
    from megacook.warm_pool import Lease
    pool = WarmPool()
    k = key()
    assert pool.try_checkout(k, deadline_ms=0) is None  # cold fallback
    pool.register(k, "w1")
    lease = pool.try_checkout(k, deadline_ms=50)
    assert isinstance(lease, Lease) and lease.worker == "w1"
    assert pool.try_checkout(k, deadline_ms=0) is None  # leased
    assert lease.release()
    with pool.try_checkout(k) as lease2:
        assert lease2.worker == "w1"
    assert pool.try_checkout(k) is not None  # released by context manager
    with pytest.raises(ValueError):
        pool.try_checkout(k, deadline_ms=-1)


def test_try_checkout_waits_within_deadline_only():
    import threading, time
    pool = WarmPool()
    k = key()
    pool.register(k, "w1")
    lease = pool.try_checkout(k)
    threading.Timer(0.05, lease.release).start()
    start = time.monotonic()
    lease2 = pool.try_checkout(k, deadline_ms=2000)
    assert lease2 is not None and time.monotonic() - start < 1
    start = time.monotonic()
    assert pool.try_checkout(k, deadline_ms=100) is None
    assert time.monotonic() - start < 0.6  # never blocks past deadline


def test_submit_future_executor_contract():
    from concurrent.futures import Future
    from megacook.warm_pool import WarmPoolRefused
    pool = WarmPool(max_workers=2)
    fut = pool.submit(lambda a, b=0: a + b, 40, b=2)
    assert isinstance(fut, Future) and fut.result(timeout=5) == 42
    pool.shutdown()
    with pytest.raises(WarmPoolRefused):
        pool.submit(lambda: 1).result(timeout=5)
    killed = WarmPool(kill_switch_check=lambda: True)
    with pytest.raises(WarmPoolRefused):
        killed.submit(lambda: 1).result(timeout=5)
    with pytest.raises(ValueError):
        pool.submit("not callable")
