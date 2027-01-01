"""Offline model licence / free-use audit (megacook.model_licence).

Fail-closed contract: a model is ``licence-known-free`` (and £0-safe) only
when an operator declaration names a permissive licence, the config free
gate passes, no documented restriction applies, and a supplied freewatch
catalogue does not contradict it.  Everything else is restricted/unknown
and flagged not £0-safe.  The audit edits nothing and echoes no secrets.
"""
import copy
import hashlib
import json
import tomllib
from pathlib import Path

import pytest

from megacook import model_licence as ml
from megacook.quality import QualityStore

REPO = Path(__file__).resolve().parent.parent
OR_ID = "recursive/flint-v1.1:free"
OR2_ID = "example/second:free"
SECRET = "sk-live-SECRETVALUE-1234567890"


def cfg(providers, **extra):
    out = {"providers": providers}
    out.update(extra)
    return out


def prov(models, **kw):
    p = {"enabled": True, "models": models}
    p.update(kw)
    return p


def model(mid, **kw):
    m = {"id": mid, "free": True}
    m.update(kw)
    return m


def rows(report):
    return {r["model"]: r for r in report["models"]}


# ------------------------------------------------------------ template audit

def test_template_enabled_models_are_unknown_and_flagged_not_safe():
    template = tomllib.loads((REPO / "megacook" / "config.toml").read_text())
    report = ml.audit(template)
    by = rows(report)
    # Enabled in the template: openrouter, groq x2, cloudflare, gemini.
    assert set(by) == {
        f"openrouter/{OR_ID}",
        "groq/openai/gpt-oss-20b",
        "groq/openai/gpt-oss-120b",
        "cloudflare/@cf/openai/gpt-oss-20b",
        "gemini/gemini-3.5-flash-lite",
    }
    for row in by.values():
        assert row["classification"] == "unknown"
        assert row["zero_cost_safe"] is False
        assert row["in_use"] is True
    assert report["summary"]["in_use"] == 5
    assert report["summary"]["flagged"] == 5
    assert report["summary"]["licence-known-free"] == 0
    # Disabled trial/subscription lanes are excluded, but counted.
    assert report["summary"]["excluded_disabled"] >= 9
    assert report["replacement_order"] == []
    assert "NOT £0-SAFE" in ml.render_report(report)


def test_include_disabled_shows_restricted_trial_and_subscription_lanes():
    template = tomllib.loads((REPO / "megacook" / "config.toml").read_text())
    report = ml.audit(template, include_disabled=True)
    by = rows(report)
    for key in ("cohere/command-a-03-2025", "nvidia/nvidia/nemotron-3-ultra-550b-a55b",
                "zai/glm-4.7-flash", "opencode-go/hy4-flash"):
        assert by[key]["classification"] == "restricted", key
        assert by[key]["zero_cost_safe"] is False
        assert by[key]["in_use"] is False


# ------------------------------------------------------- known-free promotion

def test_declared_permissive_licence_plus_config_gate_is_known_free():
    c = cfg({"openrouter": prov([model(OR_ID)]),
             "groq": prov([model("openai/gpt-oss-20b")])})
    report = ml.audit(c, licences={
        f"openrouter/{OR_ID}": "Apache-2.0",
        "groq/openai/gpt-oss-20b": {"licence": "MIT License"},
    })
    by = rows(report)
    assert by[f"openrouter/{OR_ID}"]["classification"] == "licence-known-free"
    assert by[f"openrouter/{OR_ID}"]["licence"] == "Apache-2.0"
    assert by[f"openrouter/{OR_ID}"]["zero_cost_safe"] is True
    assert by[f"openrouter/{OR_ID}"]["proven_free"] is True
    assert by["groq/openai/gpt-oss-20b"]["classification"] == "licence-known-free"
    assert report["summary"]["flagged"] == 0
    assert {r["model"] for r in report["replacement_order"]} == set(by)


def test_gemini_unverified_without_declaration_known_free_with_one():
    c = cfg({"gemini": prov([model("gemini-3.5-flash-lite")])})
    plain = rows(ml.audit(c))["gemini/gemini-3.5-flash-lite"]
    assert plain["classification"] == "unknown"
    assert plain["free_evidence"] == "unverified"
    assert plain["proven_free"] is False
    declared = rows(ml.audit(
        c, licences={"gemini/gemini-3.5-flash-lite": "Apache-2.0"})
    )["gemini/gemini-3.5-flash-lite"]
    assert declared["classification"] == "licence-known-free"


def test_spdx_expressions_and_aliases():
    c = cfg({"openrouter": prov([model(OR_ID), model(OR2_ID),
                                 model("example/third:free")])})
    report = ml.audit(c, licences={
        f"openrouter/{OR_ID}": "Apache License 2.0 OR MIT",
        f"openrouter/{OR2_ID}": "MIT AND CC-BY-NC-4.0",
        "openrouter/example/third:free": "Some Custom Licence 1.0",
    })
    by = rows(report)
    assert by[f"openrouter/{OR_ID}"]["classification"] == "licence-known-free"
    assert by[f"openrouter/{OR2_ID}"]["classification"] == "restricted"
    assert by["openrouter/example/third:free"]["classification"] == "unknown"


@pytest.mark.parametrize("licence", [
    "CC BY-NC 4.0", "proprietary", "trial", "non-commercial",
    "research-only", "subscription",
])
def test_restricted_licence_declarations(licence):
    c = cfg({"openrouter": prov([model(OR_ID)])})
    row = rows(ml.audit(c, licences={f"openrouter/{OR_ID}": licence}))[
        f"openrouter/{OR_ID}"]
    assert row["classification"] == "restricted"
    assert row["zero_cost_safe"] is False


# ------------------------------------------------------------- restrictions

@pytest.mark.parametrize("provider,mid", [
    ("cohere", "command-a-03-2025"),          # trial: no production/commercial
    ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"),  # free-trial prototype
    ("zai", "glm-4.7-flash"),                 # terms forbid decision-making
    ("opencode-go", "hy4-flash"),             # flat subscription, not £0
])
def test_documented_provider_terms_trump_a_permissive_declaration(provider, mid):
    c = cfg({provider: prov([model(mid)])})
    row = rows(ml.audit(c, licences={f"{provider}/{mid}": "Apache-2.0"}))[
        f"{provider}/{mid}"]
    assert row["classification"] == "restricted"
    assert row["zero_cost_safe"] is False
    assert row["restrictions"]


def test_training_and_paid_and_class_limited_models_are_restricted():
    c = cfg({
        "openrouter": prov([model("openrouter/free", training=True)],
                           no_personal_context=True),
        "nous": prov([model("upstage/solar-mini-4-5:free")]),
        "groq": prov([model("openai/gpt-oss-20b")],
                     allowed_classes=["code"]),
    })
    report = ml.audit(c, licences={
        "openrouter/openrouter/free": "MIT",
        "nous/upstage/solar-mini-4-5:free": "MIT",
        "groq/openai/gpt-oss-20b": "MIT",
    })
    by = rows(report)
    assert by["openrouter/openrouter/free"]["classification"] == "restricted"
    assert by["nous/upstage/solar-mini-4-5:free"]["classification"] == "restricted"
    assert by["groq/openai/gpt-oss-20b"]["classification"] == "restricted"


def test_paid_looking_or_unlisted_ids_are_restricted_not_known_free():
    c = cfg({
        "openrouter": prov([model("example/paid-model")]),
        "nvidia": prov([model("example/not-allowlisted")]),
        "groq": prov([model("openai/gpt-oss-20b", free=False)]),
    })
    report = ml.audit(c, licences={
        "openrouter/example/paid-model": "Apache-2.0",
        "nvidia/example/not-allowlisted": "Apache-2.0",
        "groq/openai/gpt-oss-20b": "Apache-2.0",
    })
    for row in report["models"]:
        assert row["classification"] == "restricted", row
        assert row["zero_cost_safe"] is False
        assert row["proven_free"] is False


# ---------------------------------------------------------- freewatch compose

def test_supplied_catalogue_contradiction_demotes_declared_model():
    c = cfg({"openrouter": prov([model(OR_ID), model(OR2_ID)])})
    licences = {f"openrouter/{OR_ID}": "Apache-2.0",
                f"openrouter/{OR2_ID}": "Apache-2.0"}
    catalogue = {"openrouter": [OR_ID]}  # second id gone from catalogue
    by = rows(ml.audit(c, licences=licences, catalogue=catalogue))
    assert by[f"openrouter/{OR_ID}"]["classification"] == "licence-known-free"
    assert by[f"openrouter/{OR_ID}"]["free_evidence"] == "catalogue-price-zero"
    gone = by[f"openrouter/{OR2_ID}"]
    assert gone["classification"] == "unknown"
    assert gone["zero_cost_safe"] is False
    assert "catalogue-absent" in gone["reasons"]


def test_zen_configured_and_priority_models():
    c = cfg({}, opencode_workers={"models": ["opencode/big-pickle",
                                             "opencode-go/hy4-flash"]})
    report = ml.audit(c, licences={"zen/big-pickle": "MIT"})
    by = rows(report)
    assert by["zen/big-pickle"]["classification"] == "licence-known-free"
    assert by["zen/big-pickle"]["source"] == "opencode_workers"
    # A metered opencode-go id smuggled into the Zen list is restricted.
    assert by["zen/hy4-flash"]["classification"] == "restricted"

    priority = ml.audit(cfg({}), include_zen_priority=True)
    assert priority["summary"]["in_use"] >= 9
    assert all(r["classification"] == "unknown" for r in priority["models"])


def test_local_models_need_declaration_and_cloud_ids_are_restricted():
    c = cfg({}, local_models={
        "enabled": True,
        "endpoints": [{"url": "http://127.0.0.1:11434/v1",
                       "models": ["qwen-local", "big-cloud"]}],
    })
    by = rows(ml.audit(c, licences={"local/qwen-local": "Apache-2.0",
                                    "local/big-cloud": "Apache-2.0"}))
    assert by["local/qwen-local"]["classification"] == "licence-known-free"
    assert by["local/qwen-local"]["free_evidence"] == "local"
    assert by["local/big-cloud"]["classification"] == "restricted"


# ------------------------------------------------------- replacement ordering

def test_replacement_order_uses_quality_and_declared_candidates(tmp_path):
    c = cfg({"openrouter": prov([model(OR_ID), model(OR2_ID)]),
             "cohere": prov([model("command-a-03-2025")])})
    licences = {
        f"openrouter/{OR_ID}": "Apache-2.0",
        f"openrouter/{OR2_ID}": "Apache-2.0",
        "openrouter/example/candidate:free": "MIT",   # not in use, allowlisted shape
        "cohere/command-r7b-12-2024": "MIT",          # restricted lane: excluded
        "openrouter/example/paid-model": "MIT",       # paid shape: excluded
        "unknownprovider/some-model": "MIT",          # not a provider: excluded
    }
    store = QualityStore(tmp_path / "quality.json", clock=lambda: 1_000_000.0)
    for _ in range(5):
        store.record(f"openrouter/{OR2_ID}", "code", 1.0, ts=1_000_000.0)
        store.record(f"openrouter/{OR_ID}", "code", 0.0, ts=1_000_000.0)
    report = ml.audit(c, licences=licences, quality_store=store,
                      category="code", now=1_000_000.0)
    order = [r["model"] for r in report["replacement_order"]]
    assert order[0] == f"openrouter/{OR2_ID}"       # measured better first
    assert order[1] == f"openrouter/{OR_ID}"
    assert "openrouter/example/candidate:free" in order
    assert not any("cohere" in m or "paid" in m or "unknownprovider" in m
                   for m in order)
    candidate = [r for r in report["replacement_order"]
                 if r["model"].endswith("candidate:free")][0]
    assert candidate["in_use"] is False
    # Flagged rows point at the proven-free replacement order.
    flagged = rows(report)["cohere/command-a-03-2025"]
    assert flagged["replacements"] == order


def test_replacement_order_without_quality_store_is_deterministic():
    c = cfg({"openrouter": prov([model(OR2_ID), model(OR_ID)])})
    licences = {f"openrouter/{OR_ID}": "MIT", f"openrouter/{OR2_ID}": "MIT"}
    first = ml.audit(c, licences=licences)["replacement_order"]
    second = ml.audit(c, licences=licences)["replacement_order"]
    assert first == second
    assert [r["model"] for r in first] == sorted(r["model"] for r in first)


def test_invalid_category_refused():
    with pytest.raises(ml.LicenceError):
        ml.audit(cfg({}), category="not a category!")


# --------------------------------------------------------- secrets / read-only

def test_no_secret_values_anywhere_in_output():
    c = cfg({
        "openrouter": prov(
            [model(OR_ID), model(f"bad id {SECRET}"),
             {"id": "example/x:free", "free": True, "api_key": SECRET}],
            api_key=SECRET, api_key_env="OPENROUTER_API_KEY"),
    })
    licences = {f"openrouter/{OR_ID}": {"licence": "Apache-2.0",
                                        "api_key": SECRET, "source": SECRET}}
    report = ml.audit(c, licences=licences)
    blob = json.dumps(report) + ml.render_report(report)
    assert SECRET not in blob
    # The malformed id is redacted, not echoed.
    assert any(r["id"] == "<invalid>" for r in report["models"])


def test_audit_edits_nothing():
    c = cfg({"openrouter": prov([model(OR_ID)])},
            opencode_workers={"models": ["opencode/big-pickle"]})
    licences = {f"openrouter/{OR_ID}": {"licence": "MIT"}}
    catalogue = {"openrouter": [OR_ID]}
    before = copy.deepcopy((c, licences, catalogue))
    ml.audit(c, licences=licences, catalogue=catalogue)
    assert (c, licences, catalogue) == before


def test_malformed_config_shapes_fail_closed_without_crashing():
    report = ml.audit({"providers": {
        "openrouter": prov([model(OR_ID), model(OR_ID), "junk",
                            {"free": True}]),
        "groq": "junk",
        "gemini": {"enabled": "yes", "models": [model("gemini-x")]},
        "cloudflare": {"enabled": True, "models": "junk"},
    }})
    by = rows(report)
    assert list(by).count(f"openrouter/{OR_ID}") == 1  # duplicate collapsed
    assert "duplicate-model" in by[f"openrouter/{OR_ID}"]["reasons"]
    assert all(r["zero_cost_safe"] is False for r in report["models"])
    assert ml.audit({"providers": "junk"})["summary"]["in_use"] == 0
    assert ml.audit(None)["summary"]["in_use"] == 0
    assert ml.audit("junk")["summary"]["in_use"] == 0


# ------------------------------------------------------------------ loaders

def test_load_licences_forms_and_secret_fields_dropped(tmp_path):
    path = tmp_path / "licences.json"
    path.write_text(json.dumps({
        f"openrouter/{OR_ID}": "Apache-2.0",
        "groq/openai/gpt-oss-20b": {"licence": "MIT", "api_key": SECRET},
    }))
    loaded = ml.load_licences(path)
    assert loaded == {f"openrouter/{OR_ID}": "Apache-2.0",
                      "groq/openai/gpt-oss-20b": "MIT"}
    assert SECRET not in json.dumps(loaded)


@pytest.mark.parametrize("text", [
    "[]", '{"a/b": 3}', '{"a/b": {"licence": 3}}', "not json",
    '{"a/b": "MIT", "a/b": "Apache-2.0"}',  # duplicate key
])
def test_load_licences_rejects_malformed(tmp_path, text):
    path = tmp_path / "licences.json"
    path.write_text(text)
    with pytest.raises(ml.LicenceError) as exc:
        ml.load_licences(path)
    assert SECRET not in str(exc.value)


def test_load_catalogue_accepts_freewatch_state_and_mapping(tmp_path):
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"schema": "megacook.freewatch/1",
                                 "seen": {"openrouter": [OR_ID, 3, "bad id"]}}))
    assert ml.load_catalogue(state) == {"openrouter": [OR_ID]}
    plain = tmp_path / "cat.json"
    plain.write_text(json.dumps({"zen": ["big-pickle"]}))
    assert ml.load_catalogue(plain) == {"zen": ["big-pickle"]}
    plain.write_text(json.dumps({"zen": "big-pickle"}))
    with pytest.raises(ml.LicenceError):
        ml.load_catalogue(plain)


# ----------------------------------------------------------------------- CLI

def _write(path, text):
    path.write_text(text)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cli_json_exit_codes_and_files_unchanged(tmp_path, capsys):
    config = tmp_path / "config.toml"
    digest = _write(config, f"""
[providers.openrouter]
enabled = true
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"
[[providers.openrouter.models]]
id = "{OR_ID}"
free = true
rpm = 20
daily = 50
""")
    licences = tmp_path / "licences.json"
    lic_digest = _write(licences, json.dumps({f"openrouter/{OR_ID}": "MIT"}))

    rc = ml.main(["--config", str(config), "--licences", str(licences),
                  "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["summary"]["licence-known-free"] == 1
    assert hashlib.sha256(config.read_bytes()).hexdigest() == digest
    assert hashlib.sha256(licences.read_bytes()).hexdigest() == lic_digest

    # Without a declaration the same config is flagged: exit 1, text report.
    rc = ml.main(["--config", str(config)])
    text = capsys.readouterr().out
    assert rc == 1
    assert "NOT £0-SAFE" in text and OR_ID in text

    rc = ml.main(["--config", str(tmp_path / "missing.toml")])
    assert rc == 2
    assert SECRET not in capsys.readouterr().err


def test_duplicate_entry_demotes_known_free_and_zen_masquerade_flagged():
    c = cfg({"openrouter": prov([model(OR_ID), model(OR_ID, free=False)]),
             "zen": prov([model("big-pickle")])})
    by = rows(ml.audit(c, licences={f"openrouter/{OR_ID}": "MIT",
                                    "zen/big-pickle": "MIT"}))
    assert by[f"openrouter/{OR_ID}"]["classification"] == "unknown"
    assert by[f"openrouter/{OR_ID}"]["zero_cost_safe"] is False
    assert by["zen/big-pickle"]["classification"] == "unknown"
    assert "zen-not-configured-lane" in by["zen/big-pickle"]["reasons"]


def test_row_cap_truncation_is_counted_not_silent(monkeypatch):
    monkeypatch.setattr(ml, "MAX_ROWS", 2)
    c = cfg({"openrouter": prov([model(f"example/m{i}:free")
                                 for i in range(5)])})
    report = ml.audit(c)
    assert report["summary"]["total_rows"] == 2
    assert report["summary"]["truncated_rows"] == 3
    assert "rows-truncated" in report["warnings"]
