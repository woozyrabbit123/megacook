import json
import math

import pytest

from megacook.capacity_headroom import headroom, main, render_headroom

FACTS = {
    "memory": {"total_mb": 16384, "effective_total_mb": 16384},
    "cpu": {"logical": 16},
    "keys": {"ready_providers": ["groq"]},
    "gpu": {},
}


def test_headroom_counts_additional_workers():
    out = headroom(FACTS, current_workers=2, peers=[1000.0], now=1005.0)
    assert out["verdict"] == "room"
    assert out["additional_workers"] == out["max_workers"] - 2 > 0
    assert out["healthy_peers"] == 1
    assert "room" in render_headroom(out)


def test_full_when_at_cap():
    cap = headroom(FACTS, current_workers=0)["max_workers"]
    out = headroom(FACTS, current_workers=cap)
    assert out["verdict"] == "full"
    assert out["additional_workers"] == 0


def test_no_ready_provider_blocks():
    facts = {**FACTS, "keys": {"ready_providers": []}}
    out = headroom(facts, current_workers=0)
    assert out["verdict"] == "blocked"
    assert out["additional_workers"] == 0
    assert any("provider" in b for b in out["blockers"])


def test_stale_peers_do_not_add_capacity():
    out = headroom(FACTS, current_workers=0, peers=[0.0, math.nan], now=10_000.0)
    assert out["healthy_peers"] == 0
    assert out["peer_states"] == {"healthy": 0, "degraded": 0, "down": 2, "unknown": 0}


@pytest.mark.parametrize("bad", [-1, 1.5, True, math.nan, "2"])
def test_bad_current_workers_fails_closed(bad):
    with pytest.raises(ValueError):
        headroom(FACTS, current_workers=bad)


def test_cli_json(tmp_path, capsys):
    p = tmp_path / "facts.json"
    p.write_text(json.dumps({"facts": FACTS, "current_workers": 1}))
    assert main([str(p), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "room"


def test_cli_refuses_symlink(tmp_path, capsys):
    target = tmp_path / "facts.json"
    target.write_text(json.dumps({"facts": FACTS, "current_workers": 1}))
    link = tmp_path / "link.json"
    link.symlink_to(target)
    assert main([str(link)]) == 1
    assert "symlink" in capsys.readouterr().err
