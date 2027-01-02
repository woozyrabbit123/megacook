import json
from megacook import opencode_workers as oc

def _write(tmp_path,state):
    (tmp_path/oc.STATE_FILE).write_text(json.dumps(state))

def test_missing_is_never_ran_and_creates_nothing(tmp_path):
    d=tmp_path/"state"
    r=oc.worker_status(str(d),now=1000)
    assert r["present"] is False and r["running"]==0 and not d.exists()

def test_fresh_status_sanitised(tmp_path):
    _write(tmp_path,{"updated":990,"running":2,"in_flight":["j1","j2"],
        "queue_depth":3,"desired":4,"models":["opencode/x"],
        "jobs":{"done":5},"tokens":{"total":9},"secret":"LEAK",
        "by_model":{"opencode/x":{"done":5}}})
    r=oc.worker_status(str(tmp_path),now=1000)
    assert r["valid"] and r["stale"] is False and r["age_seconds"]==10
    assert r["in_flight"]==["j1","j2"] and "LEAK" not in json.dumps(r)

def test_stale_and_corrupt_distinguished(tmp_path):
    _write(tmp_path,{"updated":100,"running":7})
    r=oc.worker_status(str(tmp_path),now=10000)
    assert r["stale"] is True and r["running"]==7
    (tmp_path/oc.STATE_FILE).write_text("{bad")
    r=oc.worker_status(str(tmp_path),now=10000)
    assert r["present"] is True and r["valid"] is False and r["error"]

def test_symlink_refused_and_cli(tmp_path,capsys):
    real=tmp_path/"real.json"; real.write_text("{}")
    (tmp_path/oc.STATE_FILE).symlink_to(real)
    assert oc.worker_status(str(tmp_path))["valid"] is False
    (tmp_path/oc.STATE_FILE).unlink()
    _write(tmp_path,{"updated":9999999999,"running":1,"in_flight":["a"]})
    assert oc.main(["status","--state-dir",str(tmp_path),"--json"])==0
    assert json.loads(capsys.readouterr().out)["running"]==1

def test_future_timestamp_is_stale_not_fresh_forever(tmp_path):
    _write(tmp_path,{"updated":9999999999,"running":3})
    r=oc.worker_status(str(tmp_path),now=1000)
    assert r["stale"] is True and r["age_seconds"] is None

def test_planted_control_chars_stripped(tmp_path):
    _write(tmp_path,{"updated":1000,"in_flight":["\x1b[31mEVIL\x07"],
        "models":["a\x1b]8;;http://x\x07b"],"by_model":{"m\x1b[2J":{"done":1}}})
    r=oc.worker_status(str(tmp_path),now=1000)
    blob=json.dumps(r)
    assert "\\u001b" not in blob and "\\u0007" not in blob
    assert r["in_flight"]==["[31mEVIL"]
