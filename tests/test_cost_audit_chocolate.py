"""Offline £0 cost audit: recorded calls classified against check_free.

The audit composes the store's per-provider ledger (cumulative attempts)
with its per-model usage rows and the config free allowlist.  Every
recorded call lands in exactly one of free / paid-evidence / unknown;
any paid-evidence (or unprovable unknown) call fails the verdict.
Reports carry provider/model ids and counts only -- never keys, URLs,
error text or prompt content.
"""
from __future__ import annotations

import json
import os

from megacook import cost_audit
from megacook.config import DEFAULT_TEMPLATE

OR_FREE = "recursive/flint-v1.1:free"
GROQ_FREE = "openai/gpt-oss-20b"
CANARY = "sk-canary-do-not-print-9876"


def _usage(store, provider, mid, times=1):
    for _ in range(times):
        store.record(provider, mid, True, 0.1, usage={"total_tokens": 3})


class FakeStore:
    def __init__(self, ledger=None, by_model=None, total=None):
        self._ledger = ledger or {}
        self._by_model = by_model or {}
        self._total = (sum(r["requests"] for r in self._by_model.values()
                            if isinstance(r, dict)
                            and isinstance(r.get("requests"), int))
                       if total is None else total)

    def provider_ledger(self):
        return self._ledger

    def usage_summary(self):
        return {"requests": self._total, "by_model": self._by_model}


def test_empty_ledger_passes_with_zero_totals(cfg, store):
    report = cost_audit.audit_costs(cfg, store)
    assert report["ok"] is True and report["verdict"] == "pass"
    assert report["spend_evidence"] is False
    assert report["totals"] == {"calls": 0, "free": 0,
                                 "paid_evidence": 0, "unknown": 0}
    assert report["entries"] == []


def test_free_model_calls_and_free_remainder_pass(cfg, store):
    _usage(store, "openrouter", OR_FREE, times=2)
    # No usage row: counted only in the provider ledger.  Every configured
    # openrouter model is allowlisted free, so the remainder is free too.
    store.record("openrouter", OR_FREE, False, 0.1, "boom")
    _usage(store, "groq", GROQ_FREE)
    report = cost_audit.audit_costs(cfg, store)
    assert report["ok"] is True and report["verdict"] == "pass"
    assert report["totals"] == {"calls": 4, "free": 4,
                                 "paid_evidence": 0, "unknown": 0}
    assert report["ledger_requests"] == 4
    assert report["model_recorded_requests"] == 3
    assert report["unmodelled_requests"] == 1
    remainder = [e for e in report["entries"]
                 if e["source"] == "ledger-remainder"]
    assert remainder == [{"provider": "openrouter", "model": None,
                          "classification": "free", "calls": 1,
                          "source": "ledger-remainder"}]


def test_paid_provider_call_is_spend_evidence_even_with_free_name(cfg, store):
    # Nous ":free" ids billed a paid balance historically; check_free
    # hard-denies the provider, so the recorded call is paid-evidence.
    _usage(store, "nous", "upstage/solar-mini-4-5:free", times=2)
    _usage(store, "groq", GROQ_FREE)
    report = cost_audit.audit_costs(cfg, store)
    assert report["ok"] is False and report["verdict"] == "fail"
    assert report["spend_evidence"] is True
    assert report["totals"] == {"calls": 3, "free": 1,
                                 "paid_evidence": 2, "unknown": 0}
    paid = [e for e in report["entries"]
            if e["classification"] == "paid-evidence"]
    assert paid[0]["provider"] == "nous" and paid[0]["calls"] == 2


def test_unconfigured_paid_shaped_model_is_spend_evidence(cfg, store):
    _usage(store, "openrouter", "openai/gpt-4o")          # no :free suffix
    _usage(store, "zai", "glm-4.7-flashx")                # not allowlisted
    report = cost_audit.audit_costs(cfg, store)
    assert report["verdict"] == "fail" and report["spend_evidence"] is True
    assert report["totals"]["paid_evidence"] == 2
    assert report["totals"]["free"] == 0


def test_unconfigured_free_shaped_model_is_unknown_not_free(cfg, store):
    # A ":free" shape passes check_free but is not in the current config,
    # so the audit cannot prove it was free-configured when called.
    _usage(store, "openrouter", "example/other:free")
    _usage(store, "groq", "some/unconfigured-model")
    _usage(store, "mystery-provider", "whatever")
    report = cost_audit.audit_costs(cfg, store)
    assert report["ok"] is False and report["verdict"] == "fail"
    assert report["spend_evidence"] is False
    assert report["totals"] == {"calls": 3, "free": 0,
                                 "paid_evidence": 0, "unknown": 3}


def test_configured_paid_or_unmarked_model_is_spend_evidence(cfg, store):
    cfg["providers"]["groq"]["models"][0]["paid"] = True
    del cfg["providers"]["groq"]["models"][1]["free"]
    _usage(store, "groq", GROQ_FREE)
    _usage(store, "groq", "openai/gpt-oss-120b")
    report = cost_audit.audit_costs(cfg, store)
    assert report["totals"]["paid_evidence"] == 2
    assert report["verdict"] == "fail"


def test_duplicate_model_spec_worst_case_wins(cfg, store):
    models = cfg["providers"]["groq"]["models"]
    models.append({**models[0], "paid": True})
    _usage(store, "groq", GROQ_FREE)
    report = cost_audit.audit_costs(cfg, store)
    assert report["totals"]["paid_evidence"] == 1
    assert report["totals"]["free"] == 0


def test_mixed_provider_remainder_is_unknown_all_paid_is_evidence(cfg, store):
    # One free + one paid configured model: an unmodelled ledger call
    # could be either, so unknown -- not proven spend.
    cfg["providers"]["groq"]["models"][1]["paid"] = True
    store.record("groq", GROQ_FREE, True, 0.1)
    report = cost_audit.audit_costs(cfg, store)
    assert report["totals"] == {"calls": 1, "free": 0,
                                 "paid_evidence": 0, "unknown": 1}
    # Every configured model paid: the remainder is spend evidence.
    cfg["providers"]["groq"]["models"][0]["paid"] = True
    report = cost_audit.audit_costs(cfg, store)
    assert report["totals"]["paid_evidence"] == 1
    assert report["spend_evidence"] is True


def test_unknown_provider_remainder_and_paid_remainder(cfg, store):
    store.record("mystery-provider", "m", True, 0.1)
    store.record("nous", "x/y:free", True, 0.1)
    report = cost_audit.audit_costs(cfg, store)
    assert report["totals"] == {"calls": 2, "free": 0,
                                 "paid_evidence": 1, "unknown": 1}


def test_usage_rows_beyond_ledger_are_still_classified(cfg):
    # Ledger accounting is best-effort in the store; model rows beyond
    # the ledger total are recorded calls and must not vanish.
    fake = FakeStore(
        ledger={"groq": {"requests": 1, "successes": 1, "failures": 0}},
        by_model={f"groq/{GROQ_FREE}": {"requests": 3},
                  "nous/x/y:free": {"requests": 1}})
    report = cost_audit.audit_costs(cfg, fake)
    assert report["totals"] == {"calls": 4, "free": 3,
                                 "paid_evidence": 1, "unknown": 0}
    assert report["unmodelled_requests"] == 0


def test_opencode_worker_calls_use_worker_model_config(cfg, store):
    cfg["opencode_workers"]["models"] = ["opencode/zen-free-1"]
    _usage(store, "opencode", "zen-free-1", times=2)
    store.record("opencode", "zen-free-1", True, 0.1)  # ledger remainder
    _usage(store, "opencode", "metered-unknown")
    report = cost_audit.audit_costs(cfg, store)
    assert report["totals"] == {"calls": 4, "free": 3,
                                 "paid_evidence": 0, "unknown": 1}


def test_extra_provider_free_and_non_allowlisted_models(cfg, store):
    cfg["extra_providers"] = {
        "ovh": "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"}
    cfg["providers"]["ovh"] = {
        "enabled": True, "anonymous": True,
        "base_url": "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1",
        "models": [{"id": "Mistral-Small-3.2-24B-Instruct-2506",
                    "free": True, "rpm": 2, "daily": 200}]}
    _usage(store, "ovh", "Mistral-Small-3.2-24B-Instruct-2506")
    _usage(store, "ovh", "Some-Paid-Model")
    report = cost_audit.audit_costs(cfg, store)
    assert report["totals"] == {"calls": 2, "free": 1,
                                 "paid_evidence": 1, "unknown": 0}


def test_invalid_counts_and_ids_fail_closed_without_echoing(cfg):
    fake = FakeStore(
        ledger={"groq": {"requests": -5, "successes": 0, "failures": 0},
                f"bad\nprovider{CANARY}": {"requests": 2, "successes": 2,
                                           "failures": 0},
                "nous": {"requests": True, "successes": 0, "failures": 0}},
        by_model={f"groq/{GROQ_FREE}": {"requests": "3"},
                  "no-slash-key": {"requests": 1}},
        total=1)
    report = cost_audit.audit_costs(cfg, fake)
    assert report["ok"] is False and report["verdict"] == "fail"
    assert report["invalid_records"] >= 3
    # Negative/bool/text counts never offset real calls.
    assert report["totals"]["unknown"] == 3
    assert report["totals"]["free"] == 0
    blob = json.dumps(report) + cost_audit.render(report)
    assert CANARY not in blob and "\nprovider" not in blob


def test_report_is_ids_and_counts_only(cfg, store):
    cfg["providers"]["groq"]["api_key_env"] = CANARY
    cfg["providers"]["groq"]["base_url"] = f"https://example.invalid/{CANARY}"
    _usage(store, "nous", "x/y:free")
    report = cost_audit.audit_costs(cfg, store)
    blob = json.dumps(report) + cost_audit.render(report)
    assert CANARY not in blob
    assert "example.invalid" not in blob
    assert "nous" in blob and "x/y:free" in blob


def test_entries_are_capped_but_totals_are_complete(cfg):
    by_model = {f"mystery/model-{i}": {"requests": 1} for i in range(600)}
    report = cost_audit.audit_costs(cfg, FakeStore(by_model=by_model))
    assert report["totals"]["calls"] == 600
    assert report["totals"]["unknown"] == 600
    assert len(report["entries"]) == cost_audit.MAX_ENTRIES
    assert report["entries_truncated"] == 600 - cost_audit.MAX_ENTRIES


def test_cli_json_exit_codes(cfg, store, capsys):
    _usage(store, "groq", GROQ_FREE)
    assert cost_audit.main(["--json"], cfg=cfg, store=store) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "pass" and out["totals"]["free"] == 1

    _usage(store, "nous", "x/y:free")
    assert cost_audit.main(["--json"], cfg=cfg, store=store) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "fail" and out["spend_evidence"] is True
    assert out["totals"]["paid_evidence"] == 1

    assert cost_audit.main([], cfg=cfg, store=store) == 1
    text = capsys.readouterr().out
    assert "fail" in text and "nous" in text


def _locked_config(tmp_path, text):
    d = tmp_path / "cfgdir"
    d.mkdir(mode=0o755)
    p = d / "config.toml"
    p.write_text(text, encoding="utf-8")
    os.chmod(p, 0o444)
    os.chmod(d, 0o555)
    return p


def test_cli_real_config_and_store(cfg, store, tmp_path, capsys):
    _usage(store, "groq", GROQ_FREE)
    text = DEFAULT_TEMPLATE.read_text(encoding="utf-8").replace(
        'state_dir = "~/.local/state/megacook"',
        f'state_dir = "{cfg["server"]["state_dir"]}"')
    assert cfg["server"]["state_dir"] in text
    config_file = _locked_config(tmp_path, text)
    assert cost_audit.main(["--config", str(config_file), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "pass" and out["totals"]["calls"] == 1


def test_cli_missing_ledger_is_inconclusive_and_creates_nothing(
        tmp_path, capsys):
    state = tmp_path / "no-state-here"
    text = DEFAULT_TEMPLATE.read_text(encoding="utf-8").replace(
        'state_dir = "~/.local/state/megacook"', f'state_dir = "{state}"')
    config_file = _locked_config(tmp_path, text)
    assert cost_audit.main(["--config", str(config_file), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "fail" and out["ok"] is False
    assert out["totals"]["calls"] == 0
    assert not state.exists()  # audit never initialises state


def test_cli_bad_config_exit_2_without_echoing_contents(tmp_path, capsys):
    config_file = _locked_config(tmp_path, f"not = [valid\nkey = '{CANARY}'\n")
    assert cost_audit.main(["--config", str(config_file), "--json"]) == 2
    captured = capsys.readouterr()
    assert CANARY not in captured.out + captured.err


def test_rate_limit_only_ledger_row_is_a_recorded_call(cfg):
    # record_rate_limit does not increment requests; a ledger row with
    # 429s but no requests is still evidence of recorded attempts.
    fake = FakeStore(ledger={
        "nous": {"requests": 0, "successes": 0, "failures": 0,
                 "rate_limits": 2},
        "groq": {"requests": 1, "successes": 1, "failures": 0,
                 "rate_limits": 3}})
    report = cost_audit.audit_costs(cfg, fake)
    assert report["totals"]["paid_evidence"] == 2
    assert report["totals"]["calls"] == 5  # 2 nous + 3 groq attempts
    assert report["verdict"] == "fail"


def test_priority_counters_beyond_ledger_are_unknown(cfg):
    class PriorityStore(FakeStore):
        def usage_summary(self):
            out = super().usage_summary()
            out["by_priority"] = {"normal": {"requests": 4}}
            return out

    fake = PriorityStore(
        ledger={"groq": {"requests": 1, "successes": 1, "failures": 0,
                         "rate_limits": 0}},
        by_model={f"groq/{GROQ_FREE}": {"requests": 1}})
    report = cost_audit.audit_costs(cfg, fake)
    assert report["totals"] == {"calls": 4, "free": 1,
                                 "paid_evidence": 0, "unknown": 3}
    assert report["verdict"] == "fail"


def test_wrong_gateway_endpoint_is_spend_evidence(cfg, store):
    # check_free alone would pass this model, but the configured route
    # bypasses the pinned gateway endpoint.
    cfg["providers"]["groq"]["base_url"] = f"https://paid-proxy.invalid/{CANARY}"
    _usage(store, "groq", GROQ_FREE)
    _usage(store, "groq", "some/unconfigured-model")
    report = cost_audit.audit_costs(cfg, store)
    assert report["totals"]["paid_evidence"] == 2
    assert report["totals"]["free"] == 0
    assert CANARY not in json.dumps(report)


def test_cli_corrupt_or_unmarked_ledger_never_passes(cfg, store, tmp_path,
                                                      capsys):
    _usage(store, "groq", GROQ_FREE)
    text = DEFAULT_TEMPLATE.read_text(encoding="utf-8").replace(
        'state_dir = "~/.local/state/megacook"',
        f'state_dir = "{cfg["server"]["state_dir"]}"')
    config_file = _locked_config(tmp_path, text)
    state = tmp_path / "state"
    marker = state / "quota.initialized"
    assert marker.exists()
    marker.unlink()
    # No marker: audit must not adopt/initialise the database itself.
    assert cost_audit.main(["--config", str(config_file), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "fail"
    assert not marker.exists()
    # Garbage database with a marker: Store would create fresh tables
    # and report zero; the audit must refuse instead.
    marker.write_bytes(b"")
    (state / "megacook.sqlite3").write_bytes(b"not a database" * 64)
    assert cost_audit.main(["--config", str(config_file), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "fail" and out["totals"]["calls"] == 0
