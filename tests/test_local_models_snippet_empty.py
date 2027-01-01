"""#245: discover must never propose an invalid enabled local lane.

When nothing answers, or only cloud-backed models answer,
``megacook local discover --json`` still emits ``proposed_config``.
That snippet must round-trip through TOML + ``normalise_section``
instead of proposing ``enabled = true`` with no endpoints/models,
which config validation rejects.
"""
import json
import tomllib

from megacook.local_models import normalise_section, proposed_snippet

CLOUD_ONLY = [{
    "url": "http://127.0.0.1:11434/v1",
    "models": [],
    "rejected_cloud_models": ["gpt-oss:120b-cloud"],
}]


def _roundtrip(snippet):
    return normalise_section(tomllib.loads(snippet)["local_models"])


def test_snippet_with_no_results_is_valid_and_disabled():
    section = _roundtrip(proposed_snippet([]))
    assert section["enabled"] is False
    assert section["endpoints"] == []
    assert section["models"] == []


def test_snippet_with_only_cloud_models_is_valid_and_disabled():
    snippet = proposed_snippet(CLOUD_ONLY)
    assert "120b-cloud" not in snippet
    section = _roundtrip(snippet)
    assert section["enabled"] is False
    assert section["endpoints"] == []


def test_snippet_with_usable_models_still_enables_lane():
    section = _roundtrip(proposed_snippet([{
        "url": "http://127.0.0.1:8080/v1",
        "models": ["llama3.1:8b"],
        "rejected_cloud_models": [],
    }]))
    assert section["enabled"] is True
    assert section["endpoints"][0]["url"] == "http://127.0.0.1:8080/v1"
    assert section["models"] == ["llama3.1:8b"]


def test_cli_discover_json_empty_proposes_valid_disabled_snippet(
        tmp_path, monkeypatch, capsys):
    from megacook import cli, local_models
    from megacook.config import DEFAULT_TEMPLATE, validate

    with DEFAULT_TEMPLATE.open("rb") as fh:
        cfg = validate(tomllib.load(fh))
    monkeypatch.setattr(cli, "load", lambda path=None: cfg)
    monkeypatch.setattr(local_models, "discover",
                        lambda endpoints, timeout=1.0: [])
    cfg_path = tmp_path / "config.toml"
    rc = cli.main(["--config", str(cfg_path), "local", "discover", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["endpoints"] == []
    assert _roundtrip(payload["proposed_config"])["enabled"] is False
    assert not cfg_path.exists()  # discover never writes config
