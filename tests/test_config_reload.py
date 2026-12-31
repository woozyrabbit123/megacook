import json
import os
import threading
import time
import urllib.error
import urllib.request

import pytest

from megacook.config import DEFAULT_TEMPLATE, ConfigError
from megacook.router import RequestError
from megacook import server as server_mod
from megacook.server import ConfigWatcher, make_server


def request(model="auto", **kw):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **kw}


BASE_TEXT = DEFAULT_TEMPLATE.read_text()


def lock(p):
    """Make the config file and its directory read-only, as load() requires."""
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
        assert old in text
        text = text.replace(old, new, 1)
    path.write_text(text)
    lock(path)


def test_reload_config_swaps_router_and_store(tmp_path, router, cfg):
    p = tmp_path / "config.toml"
    write_config(p, cfg["server"]["state_dir"],
                 **{"max_attempts_per_task = 6": "max_attempts_per_task = 2"})
    ok = router.reload_config(str(p))
    assert ok is True, router.cfg_error
    assert router.cfg["limits"]["max_attempts_per_task"] == 2
    assert router.store.cfg is router.cfg
    assert router.cfg_error is None
    assert router.config_reloads == 1
    assert router.stats()["config"] == {"reloads": 1, "error": None}


def test_bad_reload_refuses_requests_until_fixed(tmp_path, router, cfg):
    p = tmp_path / "config.toml"
    old_limits = router.cfg["limits"]["max_attempts_per_task"]
    if p.exists():
        unlock(p)
    p.write_text("not = [toml")
    lock(p)
    assert router.reload_config(str(p)) is False
    assert router.cfg_error and "TOMLDecodeError" in router.cfg_error
    assert router.cfg["limits"]["max_attempts_per_task"] == old_limits  # old config kept, not served
    with pytest.raises(RequestError) as e:
        router.complete(request())
    assert e.value.status == 503 and e.value.code == "config_error"
    assert router.stats()["config"]["error"] == router.cfg_error

    write_config(p, cfg["server"]["state_dir"],
                 **{"max_attempts_per_task = 6": "max_attempts_per_task = 2"})
    assert router.reload_config(str(p)) is True
    assert router.cfg_error is None
    assert router.cfg["limits"]["max_attempts_per_task"] == 2
    assert router.config_reloads == 1


def test_missing_config_file_marks_error(tmp_path, router):
    p = tmp_path / "config.toml"
    assert router.reload_config(str(p)) is False
    assert router.cfg_error


def test_watcher_reloads_on_file_change(tmp_path, router, cfg):
    p = tmp_path / "config.toml"
    write_config(p, cfg["server"]["state_dir"])
    router.config_path = str(p)
    watcher = ConfigWatcher(router, str(p), interval=0.02)
    watcher.start()
    try:
        time.sleep(0.05)
        unlock(p)
        p.write_text(p.read_text().replace("max_attempts_per_task = 6", "max_attempts_per_task = 3", 1))
        lock(p)
        deadline = time.time() + 3
        while time.time() < deadline and router.cfg["limits"]["max_attempts_per_task"] != 3:
            time.sleep(0.02)
        assert router.cfg["limits"]["max_attempts_per_task"] == 3
        assert router.config_reloads == 1
    finally:
        watcher.stop_event.set()
        watcher.join(timeout=2)
    assert not watcher.is_alive()


def test_watcher_fingerprint_covers_content_and_mode(tmp_path, router, cfg):
    p = tmp_path / "config.toml"
    write_config(p, cfg["server"]["state_dir"])
    router.config_path = str(p)
    watcher = ConfigWatcher(router, str(p), interval=0.5)
    before = watcher._stat()
    assert isinstance(before[-1], str) and len(before[-1]) == 64  # sha256 hex

    # Same size and restored mtime: only the content digest and ctime tell them apart.
    st = os.stat(p)
    text = p.read_text().replace("max_attempts_per_task = 6", "max_attempts_per_task = 3", 1)
    unlock(p)
    p.write_text(text)
    lock(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    after = watcher._stat()
    assert os.stat(p).st_size == st.st_size
    assert after[-1] != before[-1]

    watcher.check_once()
    assert router.config_reloads == 1
    assert router.cfg["limits"]["max_attempts_per_task"] == 3

    # Mode is part of the fingerprint too, even when the bytes are unchanged.
    sig = watcher._stat()
    os.chmod(p, 0o440)
    after_mode = watcher._stat()
    assert after_mode != sig
    assert after_mode[4] != sig[4]  # st_mode itself is in the tuple


def test_watcher_stat_refuses_fifo_without_blocking(tmp_path, router, cfg):
    fifo = tmp_path / "fifo.toml"
    os.mkfifo(fifo)
    watcher = ConfigWatcher(router, str(fifo), interval=0.5)
    assert watcher._stat() is None


def test_watcher_stat_refuses_oversized_file(tmp_path, router, cfg, monkeypatch):
    p = tmp_path / "config.toml"
    write_config(p, cfg["server"]["state_dir"])
    watcher = ConfigWatcher(router, str(p), interval=0.5)
    monkeypatch.setattr(server_mod, "MAX_WATCH_BYTES", 10)
    assert watcher._stat() is None


def test_watcher_stat_returns_none_when_read_fails(tmp_path, router, cfg):
    p = tmp_path / "config.toml"
    write_config(p, cfg["server"]["state_dir"])
    watcher = ConfigWatcher(router, str(p), interval=0.5)
    assert watcher._stat() is not None
    unlock(p)
    p.unlink()
    assert watcher._stat() is None


def test_watcher_retries_after_transient_unwritable_config(tmp_path, router, cfg):
    """A poll that lands mid-edit (file not yet locked down) must not pin the error."""
    p = tmp_path / "config.toml"
    write_config(p, cfg["server"]["state_dir"])
    router.config_path = str(p)
    watcher = ConfigWatcher(router, str(p), interval=0.02)
    unlock(p)
    p.write_text(p.read_text().replace("max_attempts_per_task = 6", "max_attempts_per_task = 3", 1))
    watcher.check_once()
    assert router.config_reloads == 0
    assert router.cfg_error and "must not be writable" in router.cfg_error
    lock(p)
    watcher.check_once()
    assert router.config_reloads == 1
    assert router.cfg_error is None
    assert router.cfg["limits"]["max_attempts_per_task"] == 3


def test_http_health_and_models_refuse_on_config_error(tmp_path, router, cfg):
    server = make_server(router, port=0)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with opener.open(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        router.cfg_error = "ConfigError: bad"
        status, body = call("/health")
        assert status == 503 and body["status"] == "config_error" and "bad" in body["error"]
        status, body = call("/v1/models")
        assert status == 503 and body["error"]["code"] == "config_error"
        status, body = call("/v1/chat/completions", request())
        assert status == 503 and body["error"]["code"] == "config_error"
        status, body = call("/stats")
        assert status == 200 and body["config"]["error"] == "ConfigError: bad"
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2)
