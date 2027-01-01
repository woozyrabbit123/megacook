"""Tests for freewatch --apply-proposal (reviewable snippet, never live config)."""
import os
import tomllib
from pathlib import Path

import pytest

from megacook import freewatch

REPO = Path(__file__).resolve().parent.parent
REPORT = {"run": "2027-01-01T00:00:00Z", "sources": {
    "openrouter": {"verification": "price_zero"},
    "nvidia": {"verification": "provider_policy"},
    "gemini": {"verification": "unverified"},
    "zen": {"verification": "price_zero"},
}}


def test_apply_writes_disabled_free_only_snippet_and_summary(tmp_path):
    dest = tmp_path / "freewatch-snippet.toml"
    proposals = {"openrouter": ["new/model:free"], "gemini": ["gemini-9.9-flash"],
                 "nvidia": ["nvidia/new-model-1"], "zen": ["brand-new-free"]}
    path, summary = freewatch.apply_proposal(dest, proposals, REPORT, repo_root=REPO)
    assert Path(path) == dest
    assert (dest.stat().st_mode & 0o777) == 0o600
    text = dest.read_text(encoding="utf-8")
    cfg = tomllib.loads(text)
    assert set(cfg) == {"providers"}
    for provider, mid in (("openrouter", "new/model:free"),
                          ("gemini", "gemini-9.9-flash"),
                          ("nvidia", "nvidia/new-model-1")):
        (model,) = cfg["providers"][provider]["models"]
        assert model["id"] == mid
        assert model["free"] is True
        assert model["enabled"] is False
        assert model["rpm"] > 0 and model["daily"] > 0
    # zen is not a config provider: comment-only, never a stanza
    assert "zen" not in cfg["providers"]
    assert "brand-new-free" in text and "DEFAULT_MODEL_PRIORITY" in text
    # warnings a reviewer must see before merging by hand
    assert "enabled = false" in text
    assert "unverified" in text.lower()          # gemini has no pricing evidence
    assert "FREE_IDS" in text                    # nvidia needs the code allowlist too
    assert "never" in text.lower() and "live config" in text.lower()
    # text summary of what would change
    for mid in ("new/model:free", "gemini-9.9-flash", "nvidia/new-model-1",
                "brand-new-free"):
        assert mid in summary
    assert "disabled" in summary
    assert "nothing" in summary.lower() and "live config" in summary.lower()


def test_apply_dedupes_and_sorts_ids(tmp_path):
    dest = tmp_path / "snippet.toml"
    freewatch.apply_proposal(
        dest, {"openrouter": ["b/model:free", "a/model:free", "b/model:free"]},
        REPORT, repo_root=REPO)
    cfg = tomllib.loads(dest.read_text(encoding="utf-8"))
    assert [m["id"] for m in cfg["providers"]["openrouter"]["models"]] == [
        "a/model:free", "b/model:free"]


def test_apply_refuses_overwrite_and_symlinks(tmp_path):
    dest = tmp_path / "snippet.toml"
    dest.write_text("keep me\n", encoding="utf-8")
    with pytest.raises(freewatch.WatchError, match="overwrite|exists"):
        freewatch.apply_proposal(dest, {"openrouter": ["new/model:free"]},
                                 REPORT, repo_root=REPO)
    assert dest.read_text(encoding="utf-8") == "keep me\n"

    target = tmp_path / "target.toml"
    target.write_text("target\n", encoding="utf-8")
    link = tmp_path / "link.toml"
    link.symlink_to(target)
    with pytest.raises(freewatch.WatchError, match="symlink|exists"):
        freewatch.apply_proposal(link, {"openrouter": ["new/model:free"]},
                                 REPORT, repo_root=REPO)
    assert target.read_text(encoding="utf-8") == "target\n"

    dangling = tmp_path / "dangling.toml"
    dangling.symlink_to(tmp_path / "missing.toml")
    with pytest.raises(freewatch.WatchError, match="symlink|exists"):
        freewatch.apply_proposal(dangling, {"openrouter": ["new/model:free"]},
                                 REPORT, repo_root=REPO)
    assert not (tmp_path / "missing.toml").exists()

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    dir_link = tmp_path / "dirlink"
    dir_link.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(freewatch.WatchError, match="symlink"):
        freewatch.apply_proposal(dir_link / "snippet.toml",
                                 {"openrouter": ["new/model:free"]},
                                 REPORT, repo_root=REPO)
    assert not (real_dir / "snippet.toml").exists()


def test_apply_refuses_live_config_and_bad_destinations(tmp_path):
    live = tmp_path / "deployed.toml"
    live.write_text("# live\n", encoding="utf-8")
    with pytest.raises(freewatch.WatchError, match="live config"):
        freewatch.apply_proposal(live, {"openrouter": ["new/model:free"]},
                                 REPORT, repo_root=REPO, live_config=live)
    assert live.read_text(encoding="utf-8") == "# live\n"

    # a file literally named config.toml is refused even if it does not exist yet
    with pytest.raises(freewatch.WatchError, match="config\\.toml|live config"):
        freewatch.apply_proposal(tmp_path / "config.toml",
                                 {"openrouter": ["new/model:free"]},
                                 REPORT, repo_root=REPO)
    assert not (tmp_path / "config.toml").exists()

    with pytest.raises(freewatch.WatchError, match="\\.toml"):
        freewatch.apply_proposal(tmp_path / "snippet.txt",
                                 {"openrouter": ["new/model:free"]},
                                 REPORT, repo_root=REPO)
    with pytest.raises(freewatch.WatchError, match="parent|directory"):
        freewatch.apply_proposal(tmp_path / "nope" / "snippet.toml",
                                 {"openrouter": ["new/model:free"]},
                                 REPORT, repo_root=REPO)


@pytest.mark.parametrize("proposals", [
    {},                                                    # nothing to apply
    {"openrouter": []},
    {"openrouter": ["paid/model"]},                        # not :free
    {"openrouter": ["paid/model:free " ]},                 # whitespace
    {"nous": ["x/y:free"]},                                # paid/unknown provider
    {"gemini": ['gemini-x"\nfree = false']},               # injection attempt
    {"nvidia": ["no-slash"]},
    {"zen": ["bad id"]},
    {"openrouter": "new/model:free"},                      # not a list
])
def test_apply_refuses_paid_unknown_or_malformed_proposals(tmp_path, proposals):
    dest = tmp_path / "snippet.toml"
    with pytest.raises(freewatch.WatchError):
        freewatch.apply_proposal(dest, proposals, REPORT, repo_root=REPO)
    assert not dest.exists() and not os.path.lexists(dest)


def test_cli_apply_proposal_writes_snippet_and_summary(tmp_path, monkeypatch, capsys):
    fake_report = {
        "run": "2027-01-01T00:00:00Z", "first_run": False, "mode": "backlog",
        "sources": {"openrouter": {
            "ok": True, "verification": "price_zero", "catalogue": 1,
            "allowlisted": 1, "new": ["new/model:free"], "gone": [],
            "skipped": {}, "appeared": ["new/model:free"]}},
        "propose": {"openrouter": ["new/model:free"]},
    }
    monkeypatch.setattr(freewatch, "run", lambda *a, **k: fake_report)
    dest = tmp_path / "snippet.toml"
    rc = freewatch.main(["--state-dir", str(tmp_path / "state"), "--backlog",
                         "--apply-proposal", str(dest)])
    assert rc == 0
    assert dest.is_file()
    out = capsys.readouterr().out
    assert "APPLY_SNIPPET_WRITTEN" in out and str(dest) in out
    assert "new/model:free" in out and "disabled" in out


def test_cli_apply_proposal_with_nothing_proposed_writes_nothing(
        tmp_path, monkeypatch, capsys):
    fake_report = {"run": "2027-01-01T00:00:00Z", "sources": {}, "propose": {},
                   "first_run": True, "mode": "appeared"}
    monkeypatch.setattr(freewatch, "run", lambda *a, **k: fake_report)
    dest = tmp_path / "snippet.toml"
    rc = freewatch.main(["--state-dir", str(tmp_path / "state"),
                         "--apply-proposal", str(dest)])
    assert rc == 0
    assert not dest.exists()
    assert "nothing to apply" in capsys.readouterr().out


def test_cli_apply_proposal_refusal_returns_one(tmp_path, monkeypatch, capsys):
    fake_report = {"run": "2027-01-01T00:00:00Z", "sources": {},
                   "propose": {"openrouter": ["paid/model"]},
                   "first_run": False, "mode": "backlog"}
    monkeypatch.setattr(freewatch, "run", lambda *a, **k: fake_report)
    dest = tmp_path / "snippet.toml"
    rc = freewatch.main(["--state-dir", str(tmp_path / "state"),
                         "--apply-proposal", str(dest)])
    assert rc == 1
    assert not dest.exists()
    assert "apply-proposal" in capsys.readouterr().err
