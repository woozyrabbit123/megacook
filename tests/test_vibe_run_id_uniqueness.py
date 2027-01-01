"""Generated vibe run ids must be unpredictable and must never reuse a run dir.

Regression: the generated id was ``vibe-<second>-<sha1(request)[:6]>`` -- fully
deterministic. Two plans for the same request in the same second (a retry, or
parallel agents) got the same id and the same state-dir run directory, and the
second silently overwrote the first run's artifacts. The 24-bit request hash
also collided across different requests in the same second, and anyone who
knew the request and the second could predict (and pre-plant) the directory.
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from megacook.vibe import VibeError, plan_request
from megacook.vibe import plan as plan_mod

T0 = datetime(2026, 12, 30, 5, 0, 0, tzinfo=timezone.utc)
REQUEST = "Build a habit tracker that saves in the browser"
GENERATED_RE = re.compile(r"^vibe-20261230T050000Z-[0-9a-f]{16}$")

INTAKE_NEEDS_INPUT = {
    "summary": "A habit tracker.",
    "assumptions": [],
    "questions": [{"question": "Must it sync across devices?",
                   "changes_build": True, "why": "Sync changes the architecture."}],
}


class StubClient:
    def __init__(self):
        self.calls = []

    def complete(self, role, model, messages, task_id):
        self.calls.append({"stage": role, "task_id": task_id})
        return json.dumps(INTAKE_NEEDS_INPUT), model


def _plan(cfg, client=None, **kw):
    return plan_request(REQUEST, client or StubClient(), cfg=cfg, now=T0, **kw)


def test_generated_run_ids_differ_for_same_request_and_second(cfg):
    first = _plan(cfg)
    second = _plan(cfg)
    assert GENERATED_RE.match(first["run_id"]), first["run_id"]
    assert GENERATED_RE.match(second["run_id"]), second["run_id"]
    assert first["run_id"] != second["run_id"]
    assert first["out_dir"] != second["out_dir"]
    # The first run's artifacts survive the second run untouched.
    for res in (first, second):
        state = json.loads((Path(res["out_dir"]) / "state.json").read_text())
        assert state["run_id"] == res["run_id"]
        assert REQUEST in (Path(res["out_dir"]) / "00-request.md").read_text()


def test_generated_run_id_is_not_derived_from_the_request(cfg, monkeypatch):
    # Even with the clock frozen, the suffix must come from a CSPRNG, not from
    # the request text: two different requests must not be linkable/predictable
    # from their content, and stubbing the CSPRNG drives the id.
    monkeypatch.setattr(plan_mod.secrets, "token_hex", lambda n: "ab" * n)
    res = _plan(cfg)
    assert res["run_id"] == "vibe-20261230T050000Z-" + "ab" * 8


def test_generated_run_retries_past_a_preplanted_directory(cfg, monkeypatch):
    # A directory (or symlink) already sitting at the first candidate id --
    # planted or a genuine collision -- must not be written into; the run
    # claims a fresh id instead.
    tokens = iter(["00" * 8, "11" * 8])
    monkeypatch.setattr(plan_mod.secrets, "token_hex", lambda n: next(tokens))
    root = Path(cfg["server"]["state_dir"]) / "vibe"
    planted = root / ("vibe-20261230T050000Z-" + "00" * 8)
    planted.mkdir(parents=True)
    (planted / "state.json").write_text('{"run_id": "planted"}\n')
    res = _plan(cfg)
    assert res["run_id"] == "vibe-20261230T050000Z-" + "11" * 8
    assert json.loads((planted / "state.json").read_text()) == {"run_id": "planted"}


def test_explicit_run_id_reuse_fails_closed_before_any_model_call(cfg):
    first = _plan(cfg, run_id="vibe-fixed")
    client = StubClient()
    with pytest.raises(VibeError, match="already exists"):
        _plan(cfg, client, run_id="vibe-fixed")
    assert client.calls == []
    state = json.loads((Path(first["out_dir"]) / "state.json").read_text())
    assert state["run_id"] == "vibe-fixed"


def test_explicit_run_id_symlink_is_not_followed(cfg, tmp_path):
    root = Path(cfg["server"]["state_dir"]) / "vibe"
    root.mkdir(parents=True)
    victim = root / "victim"
    victim.mkdir()
    (root / "vibe-link").symlink_to(victim, target_is_directory=True)
    client = StubClient()
    with pytest.raises(VibeError, match="already exists"):
        _plan(cfg, client, run_id="vibe-link")
    assert client.calls == []
    assert list(victim.iterdir()) == []


def test_explicit_out_root_still_reusable(cfg, tmp_path):
    # --out is an operator-chosen directory: rerunning into it stays allowed.
    out = tmp_path / "demo"
    first = _plan(cfg, out_root=out)
    second = _plan(cfg, out_root=out)
    assert first["out_dir"] == second["out_dir"] == str(out)
    assert first["run_id"] != second["run_id"]
