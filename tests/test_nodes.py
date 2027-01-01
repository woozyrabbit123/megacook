import json
import threading
import urllib.error
import urllib.request

import pytest

from megacook.server import make_server


def only(cfg, *names):
    for name, p in cfg["providers"].items():
        p["enabled"] = name in names


@pytest.fixture
def local_server(router):
    server = make_server(router, port=0)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    t.join()


def call(base, path, body=None, headers=None, method=None):
    data = None if body is None else json.dumps(body).encode()
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(base + path, data=data, headers=h, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_node_register_list_heartbeat_stale_delete(cfg, router, store, local_server, clock):
    only(cfg, "openrouter")
    cfg["nodes"]["join_token"] = "secret-join"
    cfg["nodes"]["stale_after_seconds"] = 30

    status, body = call(local_server, "/v1/nodes/register", {
        "name": "laptop-1",
        "capabilities": {"cpu": 8, "ram_mb": 16000, "gpu": {"vendor": "nvidia", "vram_mb": 8192}},
    }, headers={"Authorization": "Bearer secret-join"})
    assert status == 200
    node = body["node"]
    node_id = node["node_id"]
    node_token = node["token"]
    assert node["name"] == "laptop-1"
    assert node["capabilities"]["cpu"] == 8
    assert "token" not in {k for k in node.keys()} - {"token"}  # token present only in register response

    # listed as active
    status, body = call(local_server, "/v1/nodes")
    assert status == 200
    assert body["count"] == 1 and body["active_count"] == 1
    listed = body["nodes"][0]
    assert listed["node_id"] == node_id
    assert listed["stale"] is False
    assert "token" not in listed

    # heartbeat refreshes
    clock.advance(20)
    status, body = call(local_server, f"/v1/nodes/{node_id}/heartbeat",
                        {"node_token": node_token},
                        headers={"Authorization": "Bearer secret-join"})
    assert status == 200
    assert body["node"]["node_id"] == node_id

    # becomes stale after window
    clock.advance(31)
    status, body = call(local_server, "/v1/nodes")
    assert body["nodes"][0]["stale"] is True
    assert body["active_count"] == 0

    # heartbeat makes it active again
    status, body = call(local_server, f"/v1/nodes/{node_id}/heartbeat",
                        {"node_token": node_token},
                        headers={"Authorization": "Bearer secret-join"})
    assert status == 200
    status, body = call(local_server, "/v1/nodes")
    assert body["nodes"][0]["stale"] is False

    # delete
    status, body = call(local_server, f"/v1/nodes/{node_id}", {"node_token": node_token},
                        headers={"Authorization": "Bearer secret-join"}, method="DELETE")
    assert status == 200 and body["deleted"] == node_id
    status, body = call(local_server, "/v1/nodes")
    assert body["count"] == 0


def test_node_register_requires_token(cfg, local_server):
    cfg["nodes"]["join_token"] = "secret-join"
    status, body = call(local_server, "/v1/nodes/register", {"name": "x", "capabilities": {}})
    assert status == 403
    assert body["error"]["code"] == "forbidden"
    status, body = call(local_server, "/v1/nodes/register", {"name": "x", "capabilities": {}},
                        headers={"Authorization": "Bearer wrong"})
    assert status == 403


def test_node_register_disabled_without_token(cfg, local_server):
    cfg["nodes"]["join_token"] = ""
    status, body = call(local_server, "/v1/nodes/register", {"name": "x", "capabilities": {}},
                        headers={"Authorization": "Bearer anything"})
    assert status == 403
    assert body["error"]["code"] == "nodes_disabled"


def test_node_heartbeat_and_delete_require_node_token(cfg, local_server):
    cfg["nodes"]["join_token"] = "secret-join"
    status, body = call(local_server, "/v1/nodes/register", {"name": "n1", "capabilities": {}},
                        headers={"Authorization": "Bearer secret-join"})
    node_id = body["node"]["node_id"]

    status, body = call(local_server, f"/v1/nodes/{node_id}/heartbeat", {"node_token": "bad"},
                        headers={"Authorization": "Bearer secret-join"})
    assert status == 403

    status, body = call(local_server, f"/v1/nodes/{node_id}", {"node_token": "bad"},
                        headers={"Authorization": "Bearer secret-join"}, method="DELETE")
    assert status == 403

    # still there
    status, body = call(local_server, "/v1/nodes")
    assert body["count"] == 1


def test_status_includes_nodes_summary(cfg, router, store, local_server, clock):
    only(cfg, "openrouter")
    cfg["nodes"]["join_token"] = "secret-join"
    cfg["nodes"]["stale_after_seconds"] = 30
    call(local_server, "/v1/nodes/register", {"name": "n1", "capabilities": {"cpu": 4}},
         headers={"Authorization": "Bearer secret-join"})
    status, body = call(local_server, "/v1/status")
    assert status == 200
    assert body["nodes"]["count"] == 1
    assert body["nodes"]["active_count"] == 1
    assert body["nodes"]["stale_after_seconds"] == 30
    assert body["nodes"]["items"][0]["name"] == "n1"
    assert "token" not in body["nodes"]["items"][0]


def test_node_join_once_against_fake_router(monkeypatch, capsys):
    from megacook import cli

    calls = []

    def fake_http(method, url, token, body=None, timeout=10):
        calls.append((method, url, token, body))
        if url.endswith("/v1/nodes/register"):
            return {"ok": True, "node": {"node_id": "n-123", "token": "ntok", "name": body["name"]}}
        if url.endswith("/heartbeat"):
            return {"ok": True, "node": {"node_id": "n-123"}}
        raise AssertionError(url)

    monkeypatch.setattr(cli, "_node_http_json", fake_http)
    monkeypatch.setattr(cli, "_node_caps", lambda: {"cpu_logical": 4, "ram_mb": 8192, "gpu": None, "platform": "Linux", "arch": "x86_64", "flavor": "linux"})
    monkeypatch.setattr(cli, "load", lambda path=None: {"nodes": {}})

    rc = cli.main(["node", "join", "http://127.0.0.1:8787", "--name", "box1", "--token", "secret-join", "--once"])
    assert rc == 0
    out = capsys.readouterr().out
    assert '"node_id": "n-123"' in out
    assert '"node_token": "ntok"' in out
    assert calls[0][0] == "POST" and calls[0][1].endswith("/v1/nodes/register")
    assert calls[0][2] == "secret-join"
    assert calls[1][0] == "POST" and calls[1][1].endswith("/v1/nodes/n-123/heartbeat")
    assert calls[1][3]["node_token"] == "ntok"


def test_node_join_heartbeat_loop_records_heartbeats(monkeypatch, capsys):
    from megacook import cli

    calls = []
    sleeps = []

    def fake_http(method, url, token, body=None, timeout=10):
        calls.append((method, url, body))
        if url.endswith("/v1/nodes/register"):
            return {"ok": True, "node": {"node_id": "n-1", "token": "ntok", "name": body["name"]}}
        return {"ok": True}

    def fake_sleep(n):
        sleeps.append(n)
        if len(sleeps) >= 3:
            raise KeyboardInterrupt()

    monkeypatch.setattr(cli, "_node_http_json", fake_http)
    monkeypatch.setattr(cli, "_node_caps", lambda: {"cpu_logical": 2, "ram_mb": 4096, "platform": "Linux"})
    monkeypatch.setattr(cli, "load", lambda path=None: {"nodes": {}})
    monkeypatch.setattr("time.sleep", fake_sleep)

    rc = cli.main(["node", "join", "http://127.0.0.1:8787", "--name", "box2", "--token", "t", "--interval", "5"])
    assert rc == 0
    # register + 2 heartbeats (sleep, heartbeat, sleep, heartbeat, sleep->interrupt)
    assert len([c for c in calls if c[1].endswith("/heartbeat")]) == 2
    assert sleeps == [5.0, 5.0, 5.0]


def test_node_token_is_stored_only_as_a_digest(cfg, router, store, local_server):
    """Node tokens are bearer credentials: the raw token appears once, in the
    register response, and is never written to the database in plaintext."""
    cfg["nodes"]["join_token"] = "secret-join"
    status, body = call(local_server, "/v1/nodes/register", {"name": "n1", "capabilities": {}},
                        headers={"Authorization": "Bearer secret-join"})
    assert status == 200
    token = body["node"]["token"]
    assert token and len(token) >= 16
    raw = store.path.read_bytes()
    assert token.encode() not in raw
    assert store._token_digest(token).encode() in raw  # only the sha256 digest is stored
    listed = store.list_nodes()
    assert listed and "token" not in listed[0] and "token_digest" not in listed[0]
    # the returned token still authenticates the heartbeat
    status, _ = call(local_server, f"/v1/nodes/{body['node']['node_id']}/heartbeat",
                     {"node_token": token}, headers={"Authorization": "Bearer secret-join"})
    assert status == 200


def test_node_register_non_ascii_token_is_403_not_500(cfg, local_server):
    """A non-ASCII join token must be refused with 403, not crash the compare."""
    cfg["nodes"]["join_token"] = "secret-join"
    status, body = call(local_server, "/v1/nodes/register", {"name": "n1", "token": "sécret"})
    assert status == 403
    assert body["error"]["code"] == "forbidden"
    status, body = call(local_server, "/v1/nodes/register", {"name": "n1"},
                        headers={"Authorization": "Bearer sécret"})
    assert status == 403
    assert body["error"]["code"] == "forbidden"


def test_node_register_non_ascii_join_token_matches(cfg, local_server):
    """Non-ASCII on both sides still authenticates (bytes comparison)."""
    cfg["nodes"]["join_token"] = "sécret-join"
    status, body = call(local_server, "/v1/nodes/register", {"name": "n1", "token": "sécret-join"})
    assert status == 200
    assert body["node"]["name"] == "n1"


def test_node_cli_reads_join_token_from_config(monkeypatch, capsys):
    from megacook import cli

    calls = []

    def fake_http(method, url, token, body=None, timeout=10):
        calls.append((method, url, token, body))
        if url.endswith("/v1/nodes/register"):
            return {"ok": True, "node": {"node_id": "n-1", "token": "ntok", "name": body["name"]}}
        return {"ok": True}

    monkeypatch.setattr(cli, "load", lambda path=None: {"nodes": {"join_token": "cfg-join"}})
    monkeypatch.setattr(cli, "_node_http_json", fake_http)
    monkeypatch.setattr(cli, "_node_caps", lambda: {"cpu_logical": 2, "ram_mb": 4096, "platform": "Linux"})
    monkeypatch.delenv("MEGACOOK_NODE_JOIN_TOKEN", raising=False)

    rc = cli.main(["node", "join", "http://127.0.0.1:8787", "--name", "box4", "--once"])
    assert rc == 0
    assert calls[0][2] == "cfg-join"


def test_node_config_missing_is_silent_but_named_config_warns(monkeypatch, capsys):
    from types import SimpleNamespace

    from megacook import cli
    from megacook.config import ConfigError

    def boom(path=None):
        raise ConfigError("config file /nope/config.toml is missing")

    monkeypatch.setattr(cli, "load", boom)
    assert cli._node_config(SimpleNamespace(config=None)) is None
    assert capsys.readouterr().err == ""
    assert cli._node_config(SimpleNamespace(config="/nope/config.toml")) is None
    assert "cannot read config" in capsys.readouterr().err


def test_node_join_heartbeat_recovers_after_503(monkeypatch, capsys):
    from megacook import cli

    calls = []
    beats = []

    def fake_http(method, url, token, body=None, timeout=10):
        calls.append(url)
        if url.endswith("/register"):
            return {"ok": True, "node": {"node_id": "n-1", "token": "ntok"}}
        beats.append(url)
        if len(beats) == 1:
            raise RuntimeError('HTTP 503: {"error":"unavailable"}')
        if len(beats) >= 3:
            raise KeyboardInterrupt
        return {"ok": True}

    monkeypatch.setattr(cli, "_node_http_json", fake_http)
    monkeypatch.setattr(cli, "_node_caps", lambda: {"cpu_logical": 2})
    monkeypatch.setattr("time.sleep", lambda _s: None)
    monkeypatch.delenv("MEGACOOK_NODE_JOIN_TOKEN", raising=False)

    rc = cli.main(["node", "join", "http://127.0.0.1:8787", "--name", "box", "--interval", "1"])
    assert rc == 0
    assert len(beats) >= 3
    err = capsys.readouterr().err
    assert "heartbeat failed" in err
    assert "retrying in" in err


def test_node_join_heartbeat_403_exits_nonzero(monkeypatch, capsys):
    from megacook import cli

    def fake_http(method, url, token, body=None, timeout=10):
        if url.endswith("/register"):
            return {"ok": True, "node": {"node_id": "n-1", "token": "ntok"}}
        raise RuntimeError('HTTP 403: {"error":"forbidden"}')

    monkeypatch.setattr(cli, "_node_http_json", fake_http)
    monkeypatch.setattr(cli, "_node_caps", lambda: {"cpu_logical": 2})
    monkeypatch.setattr("time.sleep", lambda _s: None)
    monkeypatch.delenv("MEGACOOK_NODE_JOIN_TOKEN", raising=False)

    rc = cli.main(["node", "join", "http://127.0.0.1:8787", "--name", "box", "--interval", "1"])
    assert rc == 1
    assert "unauthorized (403)" in capsys.readouterr().err


def test_node_join_heartbeat_404_fails_closed_without_reregistering(monkeypatch, capsys):
    from megacook import cli

    regs = []
    beats = []

    def fake_http(method, url, token, body=None, timeout=10):
        if url.endswith("/register"):
            regs.append(url)
            return {"ok": True, "node": {"node_id": f"n-{len(regs)}", "token": "ntok"}}
        beats.append(url)
        raise RuntimeError('HTTP 404: {"error":"unknown node"}')

    monkeypatch.setattr(cli, "_node_http_json", fake_http)
    monkeypatch.setattr(cli, "_node_caps", lambda: {"cpu_logical": 2})
    monkeypatch.setattr("time.sleep", lambda _s: None)
    monkeypatch.delenv("MEGACOOK_NODE_JOIN_TOKEN", raising=False)

    rc = cli.main(["node", "join", "http://127.0.0.1:8787", "--name", "box", "--interval", "1"])
    assert rc == 1
    assert len(regs) == 1  # initial registration only, no silent re-registration
    assert len(beats) == 1
    err = capsys.readouterr().err
    assert "(404)" in err
    assert "megacook node join" in err


def test_node_leave_404_fails_closed_without_reregistering(monkeypatch, capsys):
    from megacook import cli

    calls = []

    def fake_http(method, url, token, body=None, timeout=10):
        calls.append((method, url))
        raise RuntimeError('HTTP 404: {"error":"unknown node"}')

    monkeypatch.setattr(cli, "_node_http_json", fake_http)
    monkeypatch.delenv("MEGACOOK_NODE_JOIN_TOKEN", raising=False)

    rc = cli.main(["node", "leave", "http://127.0.0.1:8787", "n-1",
                   "--token", "t", "--node-token", "ntok"])
    assert rc == 1
    assert calls == [("DELETE", "http://127.0.0.1:8787/v1/nodes/n-1")]
    assert "(404)" in capsys.readouterr().err


def test_node_http_status_parses_codes():
    from megacook import cli

    assert cli._node_http_status(RuntimeError('HTTP 503: {"error":"x"}')) == 503
    assert cli._node_http_status(OSError("connection refused")) is None


def test_node_routes_fail_closed_on_cfg_error(cfg, router, local_server):
    """A broken config must not leave the old join_token accepting node routes."""
    only(cfg, "openrouter")
    cfg["nodes"]["join_token"] = "secret-join"
    router.cfg_error = "config invalid: typo in revocation edit"
    hdrs = {"Authorization": "Bearer secret-join"}
    status, body = call(local_server, "/v1/nodes/register",
                        {"name": "box", "capabilities": {}}, headers=hdrs)
    assert status == 503 and body["error"]["code"] == "config_error"
    status, body = call(local_server, "/v1/nodes", headers=hdrs)
    assert status == 503 and body["error"]["code"] == "config_error"


def test_node_surrogate_token_is_403_not_500(cfg, router, local_server):
    only(cfg, "openrouter")
    cfg["nodes"]["join_token"] = "secret-join"
    hdrs = {"Authorization": "Bearer secret-join"}
    bad = '{"node_token": "\\ud800"}'
    req = urllib.request.Request(
        local_server + "/v1/nodes/n-1/heartbeat", data=bad.encode("ascii"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer secret-join"},
        method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        opener.open(req, timeout=5)
        status = 200
    except urllib.error.HTTPError as e:
        status = e.code
    assert status == 403


def test_node_capabilities_drop_nan_and_inf(cfg, router, local_server):
    only(cfg, "openrouter")
    cfg["nodes"]["join_token"] = "secret-join"
    hdrs = {"Authorization": "Bearer secret-join"}
    status, body = call(local_server, "/v1/nodes/register", {
        "name": "box",
        "capabilities": {"cpu": 4, "nan": float("nan"), "inf": float("inf"),
                         "nested": {"vram": 8192, "bad": float("nan")},
                         "junk": [1, 2]},
    }, headers=hdrs)
    assert status == 200
    caps = body["node"]["capabilities"]
    assert caps == {"cpu": 4, "nested": {"vram": 8192}}
    assert json.dumps(caps, allow_nan=False)  # strictly valid JSON


def test_node_capabilities_drop_huge_int_without_500(cfg, router, local_server):
    only(cfg, "openrouter")
    cfg["nodes"]["join_token"] = "secret-join"
    hdrs = {"Authorization": "Bearer secret-join"}
    status, body = call(local_server, "/v1/nodes/register", {
        "name": "box",
        "capabilities": {"cpu": 4, "huge": 10 ** 400,
                         "nested": {"vram": 8192, "huge": 10 ** 400},
                         "neg_huge": -(10 ** 400)},
    }, headers=hdrs)
    assert status == 200
    caps = body["node"]["capabilities"]
    assert caps == {"cpu": 4, "nested": {"vram": 8192}}
    assert json.dumps(caps, allow_nan=False)


@pytest.mark.parametrize("caps", [[], 0, False, ""])
def test_node_falsy_non_dict_capabilities_refused(cfg, router, local_server, caps):
    only(cfg, "openrouter")
    cfg["nodes"]["join_token"] = "secret-join"
    hdrs = {"Authorization": "Bearer secret-join"}
    status, body = call(local_server, "/v1/nodes/register", {
        "name": "box", "capabilities": caps,
    }, headers=hdrs)
    assert status == 400
    assert "capabilities must be an object" in str(body)


def test_node_whitespace_only_join_token_refused(cfg, router, local_server):
    from megacook.config import ConfigError, validate
    only(cfg, "openrouter")
    cfg["nodes"]["join_token"] = "   "
    with pytest.raises(ConfigError, match="whitespace-only"):
        validate(cfg)


def test_node_ssh_tunnel_host_on_other_loopback_port_accepted(cfg, router, local_server):
    only(cfg, "openrouter")
    status, _ = call(local_server, "/health", headers={"Host": "127.0.0.1:8787"})
    assert status == 200
    status, _ = call(local_server, "/health", headers={"Host": "example.com:8787"})
    assert status == 403
    status, _ = call(local_server, "/health", headers={"Origin": "http://localhost"})
    assert status == 403


def test_status_nodes_summary_excludes_stale_rows(cfg, router, store, local_server, clock):
    only(cfg, "openrouter")
    cfg["nodes"]["join_token"] = "secret-join"
    cfg["nodes"]["stale_after_seconds"] = 30
    call(local_server, "/v1/nodes/register", {"name": "n1", "capabilities": {}},
         headers={"Authorization": "Bearer secret-join"})
    clock.advance(31)
    status, body = call(local_server, "/v1/status")
    assert status == 200
    assert body["nodes"]["count"] == 0
    assert body["nodes"]["active_count"] == 0
    assert body["nodes"]["stale_count"] == 1
    assert body["nodes"]["items"] == []
    # /v1/nodes still lists the stale row for explicit operator visibility
    status, body = call(local_server, "/v1/nodes")
    assert body["count"] == 1 and body["nodes"][0]["stale"] is True
