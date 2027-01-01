from megacook.vibe.visual_review import targets_report


def test_targets_report_never_leaks_key(tmp_path, monkeypatch):
    env = tmp_path / "env"
    env.write_text("GEMINI_API_KEY=sk-never-print-me\n")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    report = targets_report(env_file=str(env), allow_direct_gemini=True,
                            kill_switch_path=str(tmp_path / "no-kill"))
    assert "sk-never-print-me" not in str(report)
    assert "Authorization" not in str(report)
    assert report["env"] == {"GEMINI_API_KEY": "present"}
    assert any(t["via"] == "direct-gemini" for t in report["targets"])
    assert all("headers" not in t for t in report["targets"])


def test_targets_report_default_router_only_and_refusal(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    report = targets_report(env_file=str(tmp_path / "missing"),
                            kill_switch_path=str(tmp_path / "no-kill"))
    assert report["targets"] and all(t["via"] == "router" for t in report["targets"])
    assert report["env"] == {"GEMINI_API_KEY": "absent"}
    assert report["direct_gemini_refusal"]
    assert report["kill_switch_on"] is False
