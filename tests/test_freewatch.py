"""Tests for the free-model catalogue watch (megacook.freewatch)."""
import json
import tomllib
from pathlib import Path

import pytest

from megacook import config, freewatch
from megacook.config import FREE_IDS, validate
from megacook.opencode_workers import DEFAULT_MODEL_PRIORITY

REPO = Path(__file__).resolve().parent.parent
OR = "recursive/flint-v1.1:free"


# ------------------------------------------------------------------ payloads


def payloads(or_ids=(), nv_ids=(), gem_ids=(), zen_ids=()):
    return {
        "openrouter": {"data": [
            {"id": i, "pricing": {"prompt": "0", "completion": "0"}} for i in or_ids]},
        "nvidia": {"data": [{"id": i, "object": "model"} for i in nv_ids]},
        "gemini": {"models": [
            {"name": "models/" + i, "supportedGenerationMethods": ["generateContent"]}
            for i in gem_ids]},
        "zen": {"data": [
            {"id": i, "type": "chat",
             "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}}
            for i in zen_ids]},
    }


def fake_fetch(data):
    def fetch(name, env=None, timeout=25.0):
        value = data[name]
        if isinstance(value, Exception):
            raise value
        return value
    return fetch


# ---------------------------------------------------------------- extraction


def test_openrouter_needs_free_suffix_valid_shape_and_zero_price():
    payload = {"data": [
        {"id": "a/b:free", "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "a/paid:free", "pricing": {"prompt": "0.1", "completion": "0"}},
        {"id": "~a/latest:free", "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "a/paid-model", "pricing": {"prompt": "1", "completion": "2"}},
        {"id": "a/no-price:free"},
    ]}
    ids, skipped = freewatch._extract_openrouter(payload)
    assert ids == ["a/b:free"]
    assert "pricing is not zero" in skipped["a/paid:free"]
    assert "not a valid openrouter allowlist id" in skipped["~a/latest:free"]
    assert "pricing is not zero" in skipped["a/no-price:free"]
    assert "a/paid-model" not in skipped


def test_nvidia_catalogue_carries_no_pricing_so_every_id_is_a_candidate():
    ids, skipped = freewatch._extract_nvidia({"data": [{"id": "x/y"}, {"id": "z/w"}, {}]})
    assert ids == ["x/y", "z/w"]
    assert skipped == {}


def test_gemini_keeps_generate_content_chat_models_and_drops_non_chat_families():
    payload = {"models": [
        {"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-2.5-flash-preview-tts",
         "supportedGenerationMethods": ["countTokens", "generateContent"]},
        {"name": "models/gemini-embedding-001", "supportedGenerationMethods": ["embedContent"]},
        {"name": "models/gemini-nano-banana-3",
         "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-2.5-pro",
         "supportedGenerationMethods": ["generateContent", "countTokens"]},
    ]}
    ids, skipped = freewatch._extract_gemini(payload)
    assert ids == ["gemini-2.5-flash", "gemini-2.5-pro"]
    assert set(skipped) == {"gemini-2.5-flash-preview-tts", "gemini-nano-banana-3"}


def test_zen_requires_zero_cost_and_chat_type():
    payload = {"data": [
        {"id": "free-chat", "type": "chat",
         "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}},
        {"id": "paid-chat", "type": "chat",
         "cost": {"text": {"input": {"price": 0.2}, "output": {"price": 0}}}},
        {"id": "free-decision", "type": "decision",
         "cost": {"text": {"input": {"price": 0}, "output": {"price": 0}}}},
        {"id": "no-cost", "type": "chat"},
    ]}
    ids, skipped = freewatch._extract_zen(payload)
    assert ids == ["free-chat"]
    assert "not a chat model (type=decision)" in skipped["free-decision"]
    assert "paid-chat" not in skipped and "no-cost" not in skipped


# ----------------------------------------------------------------- allowlist


def test_allowlist_reads_template_free_ids_priority_and_live_config(tmp_path):
    live = tmp_path / "live.toml"
    live.write_text(
        "[providers.openrouter]\n"
        "[[providers.openrouter.models]]\n"
        'id = "live/only:free"\nfree = true\n', encoding="utf-8")
    allowed = freewatch.allowlist(repo_root=REPO, live_config=live)
    assert OR in allowed["openrouter"] and "live/only:free" in allowed["openrouter"]
    assert set(FREE_IDS["nvidia"]) <= allowed["nvidia"]
    assert "gemini-3.5-flash-lite" in allowed["gemini"]
    assert allowed["zen"] == set(DEFAULT_MODEL_PRIORITY)


def test_fetch_source_missing_key_is_a_watch_error_without_network():
    with pytest.raises(freewatch.WatchError, match="NVIDIA_API_KEY"):
        freewatch.fetch_source("nvidia", env={})
    with pytest.raises(freewatch.WatchError, match="GEMINI_API_KEY"):
        freewatch.fetch_source("gemini", env={})


# ------------------------------------------------------------- run + state


def test_first_run_records_baseline_then_proposes_only_appeared(tmp_path):
    baseline = payloads(or_ids=[OR], nv_ids=["nvidia/nemotron-3-ultra-550b-a55b"],
                        gem_ids=["gemini-3.5-flash-lite"], zen_ids=list(DEFAULT_MODEL_PRIORITY))
    r1 = freewatch.run(tmp_path, fetch=fake_fetch(baseline), repo_root=REPO, env={})
    assert r1["first_run"] is True
    assert r1["propose"] == {}
    assert r1["sources"]["openrouter"]["new"] == []
    assert (tmp_path / "state.json").is_file()
    assert (tmp_path / "last-report.txt").is_file()

    r2 = freewatch.run(tmp_path, fetch=fake_fetch(baseline), repo_root=REPO, env={})
    assert r2["first_run"] is False
    assert r2["propose"] == {}

    grown = payloads(or_ids=[OR, "new/model:free"], nv_ids=["nvidia/nemotron-3-ultra-550b-a55b"],
                     gem_ids=["gemini-3.5-flash-lite"], zen_ids=list(DEFAULT_MODEL_PRIORITY))
    r3 = freewatch.run(tmp_path, fetch=fake_fetch(grown), repo_root=REPO, env={})
    assert r3["propose"] == {"openrouter": ["new/model:free"]}
    assert r3["sources"]["openrouter"]["new"] == ["new/model:free"]

    # the id is proposed once: the next run has it in the snapshot
    r4 = freewatch.run(tmp_path, fetch=fake_fetch(grown), repo_root=REPO, env={})
    assert r4["propose"] == {}


def test_failed_fetch_fails_closed_and_keeps_the_previous_snapshot(tmp_path):
    good = payloads(or_ids=[OR], nv_ids=["a/b"], zen_ids=[DEFAULT_MODEL_PRIORITY[0]])
    freewatch.run(tmp_path, fetch=fake_fetch(good), repo_root=REPO, env={})
    bad = payloads(or_ids=[OR], nv_ids=["a/b"], zen_ids=[DEFAULT_MODEL_PRIORITY[0]])
    bad["nvidia"] = freewatch.WatchError("nvidia: catalogue fetch failed (URLError)")
    r = freewatch.run(tmp_path, fetch=fake_fetch(bad), repo_root=REPO, env={})
    assert r["sources"]["nvidia"]["ok"] is False
    assert "nvidia" not in r["propose"]
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["seen"]["nvidia"] == ["a/b"]  # old snapshot kept, not emptied


def test_empty_catalogue_is_refused_and_keeps_the_previous_snapshot(tmp_path):
    good = payloads(or_ids=[OR], nv_ids=["a/b"])
    freewatch.run(tmp_path, fetch=fake_fetch(good), repo_root=REPO, env={})
    empty = payloads(or_ids=[], nv_ids=["a/b"])  # openrouter answers {"data": []}
    r = freewatch.run(tmp_path, fetch=fake_fetch(empty), repo_root=REPO, env={})
    row = r["sources"]["openrouter"]
    assert row["ok"] is False
    assert "no free ids" in row["error"]
    assert "gone" not in row and "catalogue" not in row
    assert "openrouter" not in r["propose"]
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["seen"]["openrouter"] == [OR]  # prior snapshot kept, not overwritten empty


def test_removal_is_detected_for_a_non_empty_catalogue(tmp_path):
    allowed = freewatch.allowlist(repo_root=REPO)
    nv = sorted(allowed["nvidia"])
    zen = sorted(allowed["zen"])
    assert len(nv) >= 2
    good = payloads(nv_ids=nv, zen_ids=zen)
    freewatch.run(tmp_path, fetch=fake_fetch(good), repo_root=REPO, env={})
    state1 = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state1["seen"]["nvidia"] == nv

    shrunk = payloads(nv_ids=nv[:-1], zen_ids=zen)
    r = freewatch.run(tmp_path, fetch=fake_fetch(shrunk), repo_root=REPO, env={})
    row = r["sources"]["nvidia"]
    assert row["ok"] is True
    assert row["gone"] == [nv[-1]]
    state2 = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state2["seen"]["nvidia"] == nv[:-1]


def test_state_is_written_atomically_with_0600_and_corrupt_state_fails_loud(tmp_path):
    data = payloads(or_ids=[OR], nv_ids=["a/b"])
    freewatch.run(tmp_path, fetch=fake_fetch(data), repo_root=REPO, env={})
    state_path = tmp_path / "state.json"
    assert (state_path.stat().st_mode & 0o777) == 0o600
    assert not list(tmp_path.glob(".*.tmp"))
    assert json.loads(state_path.read_text(encoding="utf-8"))["seen"]["openrouter"] == [OR]

    state_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(freewatch.WatchError, match="corrupt"):
        freewatch.run(tmp_path, fetch=fake_fetch(data), repo_root=REPO, env={})

    state_path.write_text(
        json.dumps({"schema": freewatch.SCHEMA, "seen": {"openrouter": "oops"}}),
        encoding="utf-8")
    with pytest.raises(freewatch.WatchError, match="corrupt"):
        freewatch.run(tmp_path, fetch=fake_fetch(data), repo_root=REPO, env={})


def test_failed_atomic_write_leaves_previous_state_intact(tmp_path, monkeypatch):
    data = payloads(or_ids=[OR], nv_ids=["a/b"])
    freewatch.run(tmp_path, fetch=fake_fetch(data), repo_root=REPO, env={})
    before = (tmp_path / "state.json").read_text(encoding="utf-8")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(freewatch.os, "replace", boom)
    with pytest.raises(OSError):
        freewatch.run(tmp_path, fetch=fake_fetch(data), repo_root=REPO, env={})
    assert (tmp_path / "state.json").read_text(encoding="utf-8") == before
    assert not list(tmp_path.glob(".*.tmp"))


def test_report_text_names_unavailable_sources_and_backlog(tmp_path):
    data = payloads(or_ids=[OR], nv_ids=["a/b"], gem_ids=["gemini-3.5-flash-lite"],
                    zen_ids=list(DEFAULT_MODEL_PRIORITY))
    data["gemini"] = freewatch.WatchError("gemini: GEMINI_API_KEY is not set")
    report = freewatch.run(tmp_path, fetch=fake_fetch(data), repo_root=REPO, env={})
    text = freewatch.render_report(report)
    assert "gemini      UNAVAILABLE  gemini: GEMINI_API_KEY is not set" in text
    assert "new (1)" in text and "a/b" in text


# --------------------------------------------------------- proposal edits


def test_render_proposal_adds_valid_config_blocks_for_openrouter_and_gemini():
    edits = freewatch.render_proposal(
        REPO, {"openrouter": ["new/model:free"], "gemini": ["gemini-9.9-flash"]})
    text = edits["megacook/config.toml"]
    cfg = validate(tomllib.loads(text))
    ors = {m["id"]: m for m in cfg["providers"]["openrouter"]["models"]}
    assert "new/model:free" in ors and ors["new/model:free"]["free"] is True
    assert ors["new/model:free"]["enabled"] is False
    assert ors["new/model:free"]["rpm"] == ors[OR]["rpm"]
    gems = [m["id"] for m in cfg["providers"]["gemini"]["models"]]
    assert gems[-1] == "gemini-9.9-flash"
    assert cfg["providers"]["gemini"]["models"][-1]["enabled"] is False


def test_render_proposal_nvidia_touches_free_ids_template_and_pinned_test(monkeypatch):
    new_id = "nvidia/new-model-1"
    edits = freewatch.render_proposal(REPO, {"nvidia": [new_id]})
    assert set(edits) == {"megacook/config.toml", "megacook/config.py",
                          "tests/test_nvidia_provider.py"}
    compile(edits["megacook/config.py"], "config.py", "exec")
    monkeypatch.setitem(config.FREE_IDS, "nvidia",
                        frozenset(set(FREE_IDS["nvidia"]) | {new_id}))
    cfg = validate(tomllib.loads(edits["megacook/config.toml"]))
    nv = [m["id"] for m in cfg["providers"]["nvidia"]["models"]]
    assert nv[-1] == new_id
    test_text = edits["tests/test_nvidia_provider.py"]
    assert f'    "{new_id}",\n)' in test_text


def test_render_proposal_zen_appends_to_the_priority_tuple():
    edits = freewatch.render_proposal(REPO, {"zen": ["brand-new-free"]})
    text = edits["megacook/opencode_workers.py"]
    compile(text, "opencode_workers.py", "exec")
    assert '    "brand-new-free",\n)' in text


# ------------------------------------------------------------------ proposal artifact


def test_write_proposal_writes_text_artifacts_only_and_never_spawns_processes(
        tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("write_proposal must not spawn subprocesses")

    monkeypatch.setattr("subprocess.run", boom)
    monkeypatch.setattr("subprocess.Popen", boom)
    tracked = ("megacook/config.toml", "megacook/config.py",
               "megacook/opencode_workers.py", "tests/test_nvidia_provider.py")
    snapshot = {rel: (REPO / rel).read_text(encoding="utf-8") for rel in tracked}

    out = tmp_path / "proposal"
    report = {"run": "2026-12-30T00:00:00Z",
              "sources": {"openrouter": {"verification": "price_zero"}}}
    md, written = freewatch.write_proposal(
        out, {"openrouter": ["new/model:free"]}, report, repo_root=REPO)
    assert Path(md) == out / "proposal.md"
    assert str(out / "files" / "megacook" / "config.toml") in written

    cfg = validate(tomllib.loads(
        (out / "files" / "megacook" / "config.toml").read_text(encoding="utf-8")))
    rows = {m["id"]: m for m in cfg["providers"]["openrouter"]["models"]}
    assert rows["new/model:free"]["free"] is True
    assert rows["new/model:free"]["enabled"] is False

    body = (out / "proposal.md").read_text(encoding="utf-8")
    assert "new/model:free" in body and "never runs git/gh" in body

    # the repo is untouched: proposals are text files, not repo mutations
    for rel, text in snapshot.items():
        assert (REPO / rel).read_text(encoding="utf-8") == text

    # no auto-push / PR / guard bypass exists any more
    assert not hasattr(freewatch, "open_proposal")
    assert not hasattr(freewatch, "subprocess")
    source = Path(freewatch.__file__).read_text(encoding="utf-8")
    assert "GH_ALLOW_MUTATIONS" not in source
    assert "pr\", \"create" not in source


def test_cli_propose_writes_a_text_artifact_and_never_pushes(tmp_path, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise AssertionError("the CLI must not spawn git/gh")

    monkeypatch.setattr("subprocess.run", boom)
    monkeypatch.setattr("subprocess.Popen", boom)
    fake_report = {
        "run": "2026-12-30T00:00:00Z", "first_run": False, "mode": "appeared",
        "sources": {"openrouter": {
            "ok": True, "verification": "price_zero", "catalogue": 1,
            "allowlisted": 1, "new": ["new/model:free"], "gone": [],
            "skipped": {}, "appeared": ["new/model:free"]}},
        "propose": {"openrouter": ["new/model:free"]},
    }
    monkeypatch.setattr(freewatch, "run", lambda *args, **kwargs: fake_report)
    out = tmp_path / "proposal"
    rc = freewatch.main(["--state-dir", str(tmp_path / "state"),
                         "--proposal-dir", str(out), "--propose"])
    assert rc == 0
    assert (out / "proposal.md").is_file()
    assert (out / "files" / "megacook" / "config.toml").is_file()
    assert "PROPOSAL_WRITTEN" in capsys.readouterr().out


def test_cli_fails_loud_on_corrupt_state(tmp_path, capsys):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "state.json").write_text("{broken", encoding="utf-8")
    rc = freewatch.main(["--state-dir", str(state_dir), "--repo", str(REPO)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "corrupt" in err and "state.json" in err


def test_include_backlog_proposes_the_whole_current_diff(tmp_path):
    data = payloads(or_ids=[OR, "new/model:free"], zen_ids=list(DEFAULT_MODEL_PRIORITY))
    report = freewatch.run(tmp_path, fetch=fake_fetch(data), repo_root=REPO, env={},
                           include_backlog=True)
    assert report["mode"] == "backlog"
    assert report["propose"] == {"openrouter": ["new/model:free"]}
