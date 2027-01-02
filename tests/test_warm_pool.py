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


def test_prefix_key_from_raw_equality_hash_stability():
    from dataclasses import FrozenInstanceError
    from megacook.warm_pool import PrefixKey
    kw = dict(tokenizer="tok1", context_version="ctx1",
              compaction_version="c1", route="fast", repo_id="megacook")
    a = PrefixKey.from_raw("m", "sys", "mem", [{"name": "t"}], **kw)
    b = PrefixKey.from_raw("m", "sys", "mem", [{"name": "t"}], **kw)
    assert a == b and hash(a) == hash(b) and a.digest() == b.digest()
    assert a.v == 1 and a.tokenizer_version == "tok1"
    assert {a: 1}[b] == 1  # usable as dict/lock key
    for change in (dict(system_prompt="other"), dict(memory="other"),
                   dict(tools=[{"name": "u"}]), dict(model="m2")):
        args = dict(model="m", system_prompt="sys", memory="mem",
                    tools=[{"name": "t"}])
        args.update(change)
        assert PrefixKey.from_raw(**args, **kw) != a
    for field in ("tokenizer", "context_version", "compaction_version",
                  "route", "repo_id"):
        other = dict(kw, **{field: "changed"})
        assert PrefixKey.from_raw("m", "sys", "mem", [{"name": "t"}],
                                  **other) != a
    with pytest.raises(FrozenInstanceError):
        a.model = "x"
    with pytest.raises(ValueError):
        PrefixKey(system_hash="nope", tools_hash=a.tools_hash,
                  memory_hash=a.memory_hash, model="m")
    with pytest.raises(ValueError):
        PrefixKey.from_raw("m", "s", tokenizer="a", tokenizer_version="b")


def test_prefix_key_never_echoes_secrets():
    from megacook.warm_pool import PrefixKey
    secret = "sk-SECRET-do-not-echo"
    k = PrefixKey.from_raw("m", f"sys {secret}", f"mem {secret}",
                           [{"name": secret}])
    blob = repr(k) + str(k) + k.digest()
    assert secret not in blob
    pool = WarmPool()
    assert pool.warm(k, "w1")
    assert secret not in repr(pool.stats())
    lease = pool.try_checkout(k)
    assert lease is not None and lease.key == k and lease.worker == "w1"
    assert secret not in repr(lease.key)


def test_warm_stats_close_aliases_and_dirty_release():
    from megacook.warm_pool import PrefixKey, WarmPoolRefused
    pool = WarmPool(max_workers=2)
    k = PrefixKey.from_raw("m", "sys", "mem")
    assert pool.warm(k, "dirty-worker")
    assert pool.stats()["workers"] == 1
    lease = pool.try_checkout(k)
    assert lease.worker == "dirty-worker"
    assert pool.release(lease, ok=False)  # dirty: evicted, never reused
    assert pool.stats()["workers"] == 0
    assert pool.stats()["invalidated"] == 1
    assert pool.try_checkout(k) is None  # cold fallback, not the dirty one
    assert not pool.release(lease, ok=False)  # stale lease: no-op
    # clean release still reuses
    assert pool.warm(k, "clean-worker")
    lease2 = pool.try_checkout(k)
    assert pool.release(lease2, ok=True)
    lease3 = pool.try_checkout(k)
    assert lease3.worker == "clean-worker"
    assert lease3.release(ok=False)  # Lease.release honours ok too
    assert pool.try_checkout(k) is None
    pool.close()
    with pytest.raises(WarmPoolRefused):
        pool.submit(lambda: 1).result(timeout=5)


def test_release_rejects_foreign_lease():
    pool, other = WarmPool(), WarmPool()
    k = key()
    pool.register(k, "w1")
    lease = pool.try_checkout(k)
    assert not other.release(lease, ok=False)
    assert pool.try_checkout(k) is None  # still leased, untouched
    assert lease.release()
    with pytest.raises(ValueError):
        pool.release(lease, ok="yes")


def test_prefix_key_from_hashes_router_never_hands_raw():
    from megacook.warm_pool import PrefixKey
    import hashlib
    sh = hashlib.sha256(b"system").hexdigest()
    th = hashlib.sha256(b"tools").hexdigest()
    k = PrefixKey.from_hashes("m", sh, th, tokenizer_version="tok1",
                              context_version="ctx1", compaction_version="c1",
                              route="fast", repo_id="megacook")
    assert k.v == 1 and k.system_hash == sh and k.tools_hash == th
    assert k == PrefixKey(model="m", system_hash=sh, tools_hash=th,
                          tokenizer="tok1", context_version="ctx1",
                          compaction_version="c1", route="fast",
                          repo_id="megacook")
    pool = WarmPool()
    assert pool.warm(k, "w1")
    assert pool.try_checkout(k).worker == "w1"


def test_lease_exit_exception_invalidates_and_close_idempotent():
    pool = WarmPool()
    k = key()
    pool.warm(k, "w1")
    with pytest.raises(RuntimeError):
        with pool.try_checkout(k):
            raise RuntimeError("boom")
    assert pool.try_checkout(k) is None  # dirty worker dropped
    assert pool.stats()["invalidated"] == 1
    pool.warm(k, "w2")
    with pool.try_checkout(k) as lease:
        assert lease.worker == "w2"
    assert pool.try_checkout(k) is not None  # clean exit checks in
    pool.close(); pool.close()  # idempotent
