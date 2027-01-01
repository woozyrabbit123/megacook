"""reload_config must rebuild derived state: provider concurrency slots and cache limits."""
import threading

from megacook.config import DEFAULT_TEMPLATE
from megacook.router import RequestError, Router

BASE_TEXT = DEFAULT_TEMPLATE.read_text()


def lock(p):
    p.chmod(0o444)
    p.parent.chmod(0o555)


def unlock(p):
    p.parent.chmod(0o755)
    if p.exists():
        p.chmod(0o644)


def write_config(path, state_dir, **overrides):
    if path.exists():
        unlock(path)
    text = BASE_TEXT.replace('state_dir = "~/.local/state/megacook"', f'state_dir = "{state_dir}"')
    for old, new in overrides.items():
        assert old in text, old
        text = text.replace(old, new, 1)
    path.write_text(text)
    lock(path)


def response(i):
    return {"body": {"choices": [{"message": {"role": "assistant", "content": f"hi {i}"}}]}}


def test_reload_rebuilds_slots_and_cache_limits(tmp_path, router, cfg):
    # Start from the shipped defaults: opencode-go allows 3 concurrent requests,
    # the response cache allows 256 entries / 8 MiB / 300 s.
    assert router._slots["opencode-go"]._value == 3
    assert router.cache.max_entries == 256
    assert router.cache.max_bytes == 8 * 1024 * 1024
    assert router.cache.ttl == 300

    p = tmp_path / "config.toml"
    state_dir = cfg["server"]["state_dir"]
    write_config(
        p, state_dir,
        **{
            "max_concurrency = 3": "max_concurrency = 1",
            "ttl_seconds = 300": "ttl_seconds = 60",
            "max_entries = 256": "max_entries = 1",
            "max_bytes = 8388608": "max_bytes = 4096",
        },
    )
    assert router.reload_config(str(p)) is True, router.cfg_error

    # Lowered concurrency limit is live: only one request admitted at a time.
    sem = router._slots["opencode-go"]
    assert sem._value == 1
    assert sem.acquire(blocking=False) is True
    assert sem.acquire(blocking=False) is False
    sem.release()

    # Lowered cache limits are live, and shrinking evicts down to the new cap.
    assert router.cache.ttl == 60
    assert router.cache.max_entries == 1
    assert router.cache.max_bytes == 4096
    router.cache.put("a", response(1))
    router.cache.put("b", response(2))
    assert router.cache.snapshot()["entries"] == 1

    # Raise every limit: the new ceiling must take effect without a restart.
    write_config(
        p, state_dir,
        **{
            "max_concurrency = 3": "max_concurrency = 6",
            "ttl_seconds = 300": "ttl_seconds = 120",
            "max_entries = 256": "max_entries = 4",
            "max_bytes = 8388608": "max_bytes = 65536",
        },
    )
    assert router.reload_config(str(p)) is True, router.cfg_error

    sem = router._slots["opencode-go"]
    assert sem._value == 6
    admitted = [sem.acquire(blocking=False) for _ in range(7)]
    assert admitted == [True] * 6 + [False]
    for _ in range(6):
        sem.release()

    assert router.cache.ttl == 120
    assert router.cache.max_entries == 4
    assert router.cache.max_bytes == 65536
    for i in range(4):
        router.cache.put(f"k{i}", response(i))
    assert router.cache.snapshot()["entries"] == 4


def test_reload_leaves_inflight_slot_release_safe(tmp_path, router, cfg):
    """A request already holding the old semaphore must release it without error."""
    p = tmp_path / "config.toml"
    old_slot = router._slots["opencode-go"]
    assert old_slot.acquire(blocking=False) is True  # in-flight request

    write_config(p, cfg["server"]["state_dir"],
                 **{"max_concurrency = 3": "max_concurrency = 1"})
    assert router.reload_config(str(p)) is True, router.cfg_error
    new_slot = router._slots["opencode-go"]
    assert new_slot is not old_slot
    assert new_slot._value == 1

    # Finishing the in-flight request releases the old slot, not the new one,
    # so it can neither block nor over-release the replacement semaphore.
    old_slot.release()
    assert old_slot._value == 3
    assert new_slot._value == 1
    assert new_slot.acquire(blocking=False) is True
    new_slot.release()


def test_concurrent_reload_publishes_consistent_slots(tmp_path, router, cfg):
    """Readers never see a provider spec paired with another generation's slot."""
    p = tmp_path / "config.toml"
    state_dir = cfg["server"]["state_dir"]
    stop = threading.Event()
    errors = []

    def writer():
        try:
            for i in range(30):
                n = 1 if i % 2 == 0 else 6
                write_config(p, state_dir,
                             **{"max_concurrency = 3": f"max_concurrency = {n}"})
                assert router.reload_config(str(p)) is True, router.cfg_error
        except Exception as e:  # pragma: no cover - surfaced by assertion below
            errors.append(e)
        finally:
            stop.set()

    def reader():
        try:
            while not stop.is_set():
                with router._state_lock:
                    spec = router.cfg["providers"]["opencode-go"]
                    slot = router._slots["opencode-go"]
                    assert slot._initial_value == spec["max_concurrency"]
                slot = router._slots.get("opencode-go")
                if slot is not None and slot.acquire(blocking=False):
                    slot.release()
                router.cache.put("x", response(1))
                router.cache.get("x")
        except Exception as e:  # pragma: no cover - surfaced by assertion below
            errors.append(e)

    readers = [threading.Thread(target=reader) for _ in range(3)]
    w = threading.Thread(target=writer)
    for t in readers:
        t.start()
    w.start()
    w.join(timeout=10)
    stop.set()
    for t in readers:
        t.join(timeout=5)
    assert not errors, errors
    assert router._slots["opencode-go"]._value == 6


def test_reload_cannot_admit_on_old_slot_after_snapshot(tmp_path, cfg, store, upstream,
                                                        env, clock):
    """A reload published while a request is between choosing and acquiring its
    slot must not let that request be admitted by the old higher-limit slot."""
    cfg["providers"]["openrouter"]["max_concurrency"] = 3
    cfg["retry"] = {"enabled": False}
    router = Router(cfg, store, transport=upstream.transport, env=env, rand=lambda: 0.5,
                    sleep=clock.advance)
    p = tmp_path / "config.toml"
    write_config(
        p, cfg["server"]["state_dir"],
        **{"[providers.openrouter]": "[providers.openrouter]\nmax_concurrency = 1"},
    )

    entered = threading.Event()
    release = threading.Event()

    def transport(*args, **kwargs):
        entered.set()
        release.wait(5)
        raise RequestError(400, "stop here")

    router.transport = transport

    def call():
        try:
            router.complete({
                "model": "openrouter/recursive/flint-v1.1:free",
                "messages": [{"role": "user", "content": "hi"}],
            })
        except Exception:
            pass

    old_slot = router._slots["openrouter"]
    assert old_slot._value == 3
    t = threading.Thread(target=call)
    with router._state_lock:
        t.start()
        # While the lock is held the request cannot get past slot admission.
        assert not entered.wait(0.2)
        assert old_slot._value == 3
        assert router.reload_config(str(p)) is True, router.cfg_error
        assert old_slot._value == 3
        new_slot = router._slots["openrouter"]
        assert new_slot is not old_slot and new_slot._value == 1
    assert entered.wait(2)
    assert old_slot._value == 3  # old slot never admitted the new request
    assert new_slot._value == 0  # the request holds the new generation's slot
    release.set()
    t.join(timeout=5)


def test_bad_reload_keeps_slots_and_cache_limits(tmp_path, router, cfg):
    p = tmp_path / "config.toml"
    old_slot = router._slots["opencode-go"]
    if p.exists():
        unlock(p)
    p.write_text("not = [toml")
    lock(p)
    assert router.reload_config(str(p)) is False
    assert router._slots["opencode-go"] is old_slot
    assert router._slots["opencode-go"]._value == 3
    assert router.cache.max_entries == 256
    assert router.cache.max_bytes == 8 * 1024 * 1024
    assert router.cache.ttl == 300
