"""Node registry hardening (issue #374): bounded registrations, planted /
corrupt rows fail closed, surrogate payloads refused, clock-skew timestamps
never read as active-forever. Server-side only; cli.py untouched."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from megacook.server import make_server

try:
    from megacook.store import MAX_NODES, NodeLimitError
except ImportError:  # pre-fix main: let assertions fail, not collection
    MAX_NODES = 128

    class NodeLimitError(Exception):
        pass

JOIN = {"Authorization": "Bearer secret-join"}


@pytest.fixture
def local_server(router):
    server = make_server(router, port=0)
    t = threading.Thread(target=server.serve_forever,
                         kwargs={"poll_interval": 0.01}, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    t.join()


def call(base, path, body=None, headers=None, method=None, raw=None):
    data = raw if raw is not None else (
        None if body is None else json.dumps(body).encode())
    h = {"Content-Type": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(base + path, data=data, headers=h,
                                 method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def register(base, name="box", **kw):
    body = {"name": name, "capabilities": {}}
    body.update(kw)
    return call(base, "/v1/nodes/register", body, headers=JOIN)


# -- bounded registrations ---------------------------------------------------

def fill_registry(store, clock, count=MAX_NODES):
    """Bulk-plant `count` recently-seen rows in one tx (128 register_node
    calls would be 128 fsyncs and dominate the suite's runtime)."""
    with store.tx() as db:
        for i in range(count):
            db.execute(
                "INSERT INTO nodes VALUES(?,?,?,?,?,?,?)",
                (f"id{i}", "box", "d" * 64, None, "{}", clock.now, clock.now))


def test_registration_cap_refuses_new_nodes_when_full_of_active(cfg, store, clock):
    fill_registry(store, clock)
    with pytest.raises(NodeLimitError):
        store.register_node("one-too-many", "same-name", "tok", None, {})
    assert len(store.list_nodes()) == MAX_NODES


def test_registration_cap_prunes_long_stale_rows_to_make_room(cfg, store, clock):
    fill_registry(store, clock)
    clock.advance(3601)  # every row unseen > 1h: prune to make room
    node = store.register_node("fresh", "box", "tok", None, {})
    assert node["node_id"] == "fresh"
    ids = {n["node_id"] for n in store.list_nodes()}
    assert "fresh" in ids and len(ids) <= MAX_NODES


def test_reregister_existing_id_still_works_at_cap(cfg, store, clock):
    fill_registry(store, clock)
    node = store.register_node("id0", "renamed", "tok2", None, {"cpu": 2})
    assert node["name"] == "renamed"
    assert len(store.list_nodes()) == MAX_NODES


def test_register_when_full_is_409_not_500(cfg, router, store, local_server, clock):
    cfg["nodes"]["join_token"] = "secret-join"
    fill_registry(store, clock)
    status, body = register(local_server)
    assert status == 409
    assert body["error"]["code"] == "nodes_full"


# -- planted / corrupt rows fail closed --------------------------------------

def plant(store, node_id, **cols):
    sets = ", ".join(f"{k}=?" for k in cols)
    with store.tx() as db:
        db.execute(f"UPDATE nodes SET {sets} WHERE node_id=?",
                   (*cols.values(), node_id))


def test_future_last_seen_is_stale_not_active_forever(cfg, store, clock):
    store.register_node("id0", "box", "tok", None, {})
    plant(store, "id0", last_seen=clock.now + 10 ** 12)
    (node,) = store.list_nodes()
    assert node["stale"] is True
    json.dumps(node, allow_nan=False)


def test_small_clock_skew_still_active(cfg, store, clock):
    store.register_node("id0", "box", "tok", None, {})
    plant(store, "id0", last_seen=clock.now + 30)  # clock stepped back 30s
    (node,) = store.list_nodes()
    assert node["stale"] is False
    assert node["age_seconds"] == 0.0


@pytest.mark.parametrize("bad", ["not-a-number", "", -5, None])
def test_corrupt_last_seen_is_stale_not_500(cfg, store, bad):
    store.register_node("id0", "box", "tok", None, {})
    if bad is None:
        # last_seen is NOT NULL; a planted NULL needs a schema rewrite, so
        # emulate the value sqlite hands back for other corrupt types.
        plant(store, "id0", last_seen="NULL")
    else:
        plant(store, "id0", last_seen=bad)
    (node,) = store.list_nodes()
    assert node["stale"] is True
    assert isinstance(node["last_seen"], float)
    json.dumps(node, allow_nan=False)


def test_planted_capabilities_and_name_are_bounded(cfg, store):
    store.register_node("id0", "box", "tok", None, {})
    plant(store, "id0",
          name="N" * 100000,
          addr="a" * 100000,
          capabilities='{"x": NaN, "y": Infinity, "big": "' + "A" * 100000 + '"}')
    (node,) = store.list_nodes()
    assert len(node["name"]) <= 64
    assert node["addr"] is None or len(node["addr"]) <= 256
    assert node["capabilities"] == {}
    json.dumps(node, allow_nan=False)  # strict JSON out, never NaN/Infinity


def test_planted_nontext_token_digest_heartbeat_forbidden_not_500(cfg, store):
    store.register_node("id0", "box", "tok", None, {})
    with store.tx() as db:
        db.execute("UPDATE nodes SET token_digest=? WHERE node_id='id0'",
                   (b"\x00\x01blob",))
    node, status = store.heartbeat_node("id0", "tok")
    assert node is None and status == "forbidden"
    assert store.delete_node("id0", "tok") == "forbidden"


def test_list_nodes_bounded_with_planted_rows(cfg, store, clock):
    with store.tx() as db:
        for i in range(600):
            db.execute(
                "INSERT INTO nodes VALUES(?,?,?,?,?,?,?)",
                (f"p{i}", "box", "d" * 64, None, "{}", clock.now, clock.now))
    assert len(store.list_nodes()) <= 512


@pytest.mark.parametrize("stale_after", [float("nan"), float("inf"),
                                         10 ** 400, "x", None, 1e308])
def test_bad_stale_after_never_disables_staleness_or_500s(cfg, store, clock,
                                                          stale_after):
    store.register_node("id0", "box", "tok", None, {})
    clock.advance(100000)  # unseen ~27h: stale under any sane window
    (node,) = store.list_nodes(stale_after=stale_after)
    assert node["stale"] is True


# -- malformed payloads -------------------------------------------------------

def test_surrogate_addr_is_400_not_500(cfg, router, local_server):
    cfg["nodes"]["join_token"] = "secret-join"
    raw = b'{"name": "box", "addr": "\\ud800", "capabilities": {}}'
    status, body = call(local_server, "/v1/nodes/register", headers=JOIN,
                        method="POST", raw=raw)
    assert status == 400


def test_control_char_addr_is_400(cfg, router, local_server):
    cfg["nodes"]["join_token"] = "secret-join"
    status, _ = register(local_server, addr="box\x1b[31mred")
    assert status == 400


def test_surrogate_and_control_capabilities_dropped(cfg, router, local_server):
    cfg["nodes"]["join_token"] = "secret-join"
    raw = (b'{"name": "box", "capabilities": {"cpu": 4, "bad": "\\ud800",'
           b' "\\ud800key": 1, "esc": "a\\u001b[31m"}}')
    status, body = call(local_server, "/v1/nodes/register", headers=JOIN,
                        method="POST", raw=raw)
    assert status == 200
    assert body["node"]["capabilities"] == {"cpu": 4}


def test_capabilities_count_and_size_bounded(cfg, router, local_server):
    cfg["nodes"]["join_token"] = "secret-join"
    caps = {f"k{i}": "v" * 256 for i in range(200)}
    caps["nested"] = {f"n{i}": "w" * 256 for i in range(200)}
    status, body = register(local_server, capabilities=caps)
    assert status == 200
    clean = body["node"]["capabilities"]
    assert len(clean) <= 32
    assert len(json.dumps(clean)) <= 8192


def test_store_register_rejects_nan_caps_and_surrogates(cfg, store):
    with pytest.raises(ValueError):
        store.register_node("a", "box", "tok", None, {"k": float("nan")})
    with pytest.raises(ValueError):
        store.register_node("b", "box", "tok", "\ud800", {})
    with pytest.raises(ValueError):
        store.register_node("c", "box", "tok", None, {"k": "\ud800"})
    assert store.list_nodes() == []


def test_heartbeat_slash_and_huge_node_id_404(cfg, router, local_server):
    cfg["nodes"]["join_token"] = "secret-join"
    status, body = register(local_server)
    assert status == 200
    for bad_id in ("a/b", "x" * 500):
        status, _ = call(local_server, f"/v1/nodes/{bad_id}/heartbeat",
                         {"node_token": "tok"}, headers=JOIN)
        assert status == 404


def test_oversized_node_token_403(cfg, router, local_server):
    cfg["nodes"]["join_token"] = "secret-join"
    status, body = register(local_server)
    node_id = body["node"]["node_id"]
    status, _ = call(local_server, f"/v1/nodes/{node_id}/heartbeat",
                     {"node_token": "t" * 100000}, headers=JOIN)
    assert status == 403


def test_status_survives_planted_node_row(cfg, router, store, local_server,
                                          clock):
    cfg["nodes"]["join_token"] = "secret-join"
    store.register_node("id0", "box", "tok", None, {})
    plant(store, "id0", last_seen="not-a-number",
          capabilities='{"x": NaN}')
    status, body = call(local_server, "/v1/status")
    assert status == 200
    assert body["nodes"]["active_count"] == 0
    assert body["nodes"]["stale_count"] == 1
    status, body = call(local_server, "/v1/nodes")
    assert status == 200
    assert body["nodes"][0]["stale"] is True
    json.dumps(body, allow_nan=False)
