import json, os
import pytest
from megacook.remote_queue import QueueError, QueueStore
class Clock:
    def __init__(self, now=1_800_000_000.0): self.now=now
    def __call__(self): return self.now
    def advance(self,s): self.now+=s
@pytest.fixture
def clock(): return Clock()
def make(tmp_path,clock,**kw):
    kw.setdefault("caps",{"max_active":8,"per_node":{"laptop":4,"rig":4},"per_worker":4})
    kw.setdefault("lease_seconds",100.0)
    return QueueStore(tmp_path/"queue.json",clock=clock,**kw)
def surgery(tmp_path,mut):
    p=tmp_path/"queue.json"; st=json.loads(p.read_text()); mut(st); p.write_text(json.dumps(st))
def leased(st): return next(j for j in st["jobs"] if j.get("lease"))
def strip_legacy(st, until=None):
    r=leased(st)["lease"]
    for k in ("progress","last_progress_ts","last_progress_at","acquired_ts","acquired_at","max_quiet","max_lease_age","lease_deadline","lease_deadline_ts"): r.pop(k,None)
    if until is not None: r["lease_until_ts"]=until

def test_far_future_legacy_finish_fenced(tmp_path,clock):
    s=make(tmp_path,clock,max_lease_age=1000.0); s.enqueue("x")
    lease=s.claim("laptop","laptop-1")["job"]["lease_id"]
    surgery(tmp_path,lambda st: strip_legacy(st,until=clock.now+10*365*86400))
    with pytest.raises(QueueError) as e: s.finish(lease,outcome="done",answer="a")
    assert e.value.http_status==409
    assert s.status()["counts"]["pending"]==1

def test_far_future_legacy_sweep_reclaims_without_heartbeat(tmp_path,clock):
    s=make(tmp_path,clock,max_lease_age=1000.0); s.enqueue("x"); s.claim("laptop","laptop-1")
    surgery(tmp_path,lambda st: strip_legacy(st,until=clock.now+10*365*86400))
    assert s.status()["counts"]["pending"]==1

def test_corrupt_attempts_claim_and_abandon_do_not_wedge(tmp_path,clock):
    s=make(tmp_path,clock); s.enqueue("x")
    lease=s.claim("laptop","laptop-1")["job"]["lease_id"]
    surgery(tmp_path,lambda st: leased(st).update(attempts="many",max_attempts="lots"))
    assert s.abandon(lease)["ok"] is True
    surgery(tmp_path,lambda st: st["jobs"][0].update(attempts="many"))
    assert s.claim("rig","rig-1")["job"] is not None

@pytest.mark.parametrize("bad",["x",[],{},float("inf"),float("nan")])
def test_finish_corrupt_token_variants_400_no_mutation(tmp_path,clock,bad):
    s=make(tmp_path,clock); jid=s.enqueue("x")["job"]["id"]
    lease=s.claim("laptop","laptop-1")["job"]["lease_id"]
    with pytest.raises(QueueError) as e: s.finish(lease,outcome="done",answer="a",tokens_in=bad)
    assert e.value.http_status==400
    job=s.job(jid)["job"]; assert job["state"]=="leased" and job["result"] is None

def test_save_fsyncs_file_and_dir(tmp_path,clock,monkeypatch):
    calls=[]; real=os.fsync
    monkeypatch.setattr(os,"fsync",lambda fd:(calls.append(fd),real(fd))[1])
    s=make(tmp_path,clock); s.enqueue("x")
    assert len(calls)>=2  # temp file + directory
