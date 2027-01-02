import json, os
import pytest
from megacook import zc

def _dir(tmp_path):
    d=tmp_path/"coord"; d.mkdir()
    rows=[
      {"ts":"2027-01-01T08:00:00Z","bot":"atlas","item":"#1 alpha","status":"claimed","note":"n1","sig":"SECRET"},
      {"ts":"2027-01-01T08:05:00Z","bot":"bigz","item":"#2 beta","status":"claimed","note":"n2"},
      {"ts":"2027-01-01T08:10:00Z","bot":"atlas","item":"#1 alpha","status":"done","note":""},
    ]
    (d/"claims.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n{corrupt\n")
    return d

def test_report_counts_filters_no_sig(tmp_path):
    d=_dir(tmp_path); r=zc.claims_report(str(d))
    assert r["total"]==3 and r["corrupt_lines"]==1
    assert r["counts"]=={"claimed":2,"done":1}
    assert "SECRET" not in json.dumps(r)
    assert r["claims"][0]["item"]=="#1 alpha"  # newest first
    assert zc.claims_report(str(d),holder="bigz")["matched"]==1
    assert zc.claims_report(str(d),status="done")["matched"]==1
    with pytest.raises(zc.Usage): zc.claims_report(str(d),status="bogus")

def test_open_only(tmp_path):
    from datetime import datetime, timezone
    d=_dir(tmp_path)
    now=datetime(2027,1,1,9,0,tzinfo=timezone.utc)
    r=zc.claims_report(str(d),open_only=True,now=now)
    assert [c["item"] for c in r["claims"]]==["#2 beta"] and r["open"]==1

def test_missing_dir_creates_nothing(tmp_path):
    d=tmp_path/"nope"
    assert zc.claims_report(str(d))["total"]==0 and not d.exists()

def test_planted_fields_terminal_safe_no_nested_secret(tmp_path):
    d=tmp_path/"coord"; d.mkdir()
    row={"ts":"2027-01-01T08:00:00Z","bot":"atlas","status":"claimed",
         "item":"#1 \x1b[2Jevil\x07","note":{"sig":"SECRETNOTE"},"sig":"SECRET"}
    (d/"claims.jsonl").write_text(json.dumps(row)+"\n")
    r=zc.claims_report(str(d))
    assert "\x1b" not in r["claims"][0]["item"] and "\x07" not in r["claims"][0]["item"]
    assert "SECRET" not in json.dumps(r) and r["claims"][0]["note"]==""
    assert r["truncated"] is False

def test_symlink_and_bad_limit_fail_as_usage(tmp_path,monkeypatch):
    d=_dir(tmp_path)
    link=tmp_path/"link"; link.mkdir()
    os.symlink(d/"claims.jsonl", link/"claims.jsonl")
    with pytest.raises(zc.Usage): zc.claims_report(str(link))
    assert zc.main(["--dir",str(link),"claims"])==2  # no traceback
    for bad in ("x",None,float("inf"),True):
        with pytest.raises(zc.Usage): zc.claims_report(str(d),limit=bad)
    monkeypatch.setattr(zc,"MAX_CLAIMS_BYTES",10)
    assert zc.claims_report(str(d))["truncated"] is True

def test_cli_claims_json(tmp_path,capsys):
    d=_dir(tmp_path)
    assert zc.main(["--dir",str(d),"claims","--json","--limit","2"])==0
    data=json.loads(capsys.readouterr().out)
    assert data["total"]==3 and len(data["claims"])==2
