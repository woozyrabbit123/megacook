import json
from megacook import secgate

def test_unconfigured_fails_closed_and_names_missing():
    r=secgate.explain(env={})
    assert r["configured"] is False and r["routes"]==[] and r["fail_closed"] is True
    assert r["missing_env"]["cloudflare"]==["CLOUDFLARE_API_TOKEN","CLOUDFLARE_ACCOUNT_ID"]

def test_groq_route_and_no_secret_leak():
    r=secgate.explain(env={"GROQ_API_KEY":"sk-secret-value"})
    assert r["configured"] is True
    assert r["routes"][0]=={"provider":"groq","model":"openai/gpt-oss-120b"}
    assert "sk-secret-value" not in json.dumps(r)
    assert "groq" not in r["missing_env"]

def test_cloudflare_partial_is_not_a_route():
    r=secgate.explain(env={"CLOUDFLARE_API_TOKEN":"tok"})
    assert r["configured"] is False
    assert r["missing_env"]["cloudflare"]==["CLOUDFLARE_ACCOUNT_ID"]
    assert "tok" not in json.dumps(r)

def test_cli_explain_json(monkeypatch,capsys):
    orig=secgate.explain
    monkeypatch.setattr(secgate,"explain",lambda env=None: orig(env={}))
    rc=secgate.main(["explain","--json"])
    data=json.loads(capsys.readouterr().out)
    assert rc==20 and "routes" in data and data["fail_closed"] is True
