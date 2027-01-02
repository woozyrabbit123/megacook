import json, os
import pytest
from megacook import remote_queue as rq

def _state(tmp_path):
    p = tmp_path/"q.json"; s = rq.QueueStore(str(p))
    s.enqueue("secret prompt text", job_id="a-1")
    s.enqueue("second", job_id="b-2")
    return p

def test_list_offline_excludes_prompt(tmp_path):
    p=_state(tmp_path); d=rq.local_jobs(str(p))
    assert d["counts"]["total"]==2 and d["shown"]==2
    assert "secret prompt" not in json.dumps(d)

def test_filter_limit_and_show(tmp_path):
    p=_state(tmp_path)
    assert rq.local_jobs(str(p), state="done")["matched"]==0
    assert rq.local_jobs(str(p), limit=1)["jobs"][0]["id"]=="b-2"
    assert "prompt" not in rq.local_job(str(p),"a-1")
    assert rq.local_job(str(p),"a-1",include_text=True)["prompt"]=="secret prompt text"
    with pytest.raises(rq.QueueError): rq.local_job(str(p),"nope")
    with pytest.raises(rq.QueueError): rq.local_jobs(str(p),state="bogus")

def test_missing_creates_nothing_and_corrupt_rows_counted(tmp_path):
    p=tmp_path/"missing.json"
    assert rq.local_jobs(str(p))["counts"]["total"]==0 and not p.exists()
    p.write_text(json.dumps({"jobs":[{"id":"x","state":"pending"},42,{"id":"y","state":"weird"}]}))
    d=rq.local_jobs(str(p)); assert d["corrupt_rows"]==2 and d["counts"]["total"]==1
    p.write_text("{nope")
    with pytest.raises(rq.QueueError): rq.local_jobs(str(p))

def test_symlink_refused_and_expired_lease_flagged(tmp_path):
    p=_state(tmp_path); link=tmp_path/"link.json"; link.symlink_to(p)
    with pytest.raises((rq.QueueError,OSError)): rq.local_jobs(str(link))
    p.write_text(json.dumps({"jobs":[{"id":"l","state":"leased","attempts":1,
        "lease":{"node":"n1","lease_until_ts":10}}]}))
    job=rq.local_jobs(str(p),now=20)["jobs"][0]
    assert job["lease_expired"] is True and job["lease_node"]=="n1"

def test_cli_list_show_json(tmp_path,capsys):
    p=_state(tmp_path)
    assert rq.main(["list","--state",str(p),"--json"])==0
    assert json.loads(capsys.readouterr().out)["counts"]["total"]==2
    assert rq.main(["show","--state",str(p),"a-1"])==0
    assert "secret prompt" not in capsys.readouterr().out
