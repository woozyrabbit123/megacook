import json, pathlib, re
from megacook import server

def test_catalogue_shape():
    r=server.routes_report()
    assert r["count"]==len(r["routes"])==11
    assert r["methods"]==["DELETE","GET","POST"]
    keys={(x["method"],x["path"]) for x in r["routes"]}
    assert ("POST","/v1/chat/completions") in keys
    assert ("GET","/health") in keys
    assert len(keys)==11

def test_no_route_drift_from_handler_source():
    src=pathlib.Path(server.__file__).read_text().split("route catalogue")[0]
    for route in server.ROUTES:
        for segment in route["path"].split("<node_id>"):
            if segment.strip("/"):
                assert segment in src, route

def test_report_is_a_copy():
    r=server.routes_report(); r["routes"][0]["path"]="/mutated"
    assert server.ROUTES[0]["path"]=="/health"

def test_cli_routes_json(capsys):
    assert server.main(["routes","--json"])==0
    assert json.loads(capsys.readouterr().out)["count"]==11
    assert server.main([])==0
    assert "/v1/chat/completions" in capsys.readouterr().out

def test_auth_column_matches_handler():
    by={(x["method"],x["path"]):x["auth"] for x in server.ROUTES}
    assert all(a.startswith("loopback Host guard") for a in by.values())
    # GET /v1/nodes does not check the join token in Handler today;
    # the catalogue must not claim otherwise.
    assert by[("GET","/v1/nodes")]=="loopback Host guard"
    assert by[("POST","/v1/nodes/register")].endswith("node join token")
    for key in (("POST","/v1/nodes/<node_id>/heartbeat"),
                ("DELETE","/v1/nodes/<node_id>")):
        assert "node join token + node token" in by[key]

def test_catalogue_covers_every_handler_path_literal():
    src=pathlib.Path(server.__file__).read_text().split("route catalogue")[0]
    literals=set(re.findall(r'path == "(/[^"]*)"',src))
    literal={x["path"] for x in server.ROUTES if "<node_id>" not in x["path"]}
    assert literal==literals  # a new/removed route must update ROUTES
    assert 'path.startswith("/v1/nodes/")' in src
    assert 'path.endswith("/heartbeat")' in src
