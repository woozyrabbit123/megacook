"""doctor must prove £0 mode instead of assuming it.

Each failure mode gets a test: a non-allowlisted configured model, a paid API
key name present in the worker environment (value never printed), an inference
route bypassing the gateway, and the paid-spend field populated (including 0).
Plus the all-pass READY case on a genuinely £0 setup.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from megacook import doctor
from megacook.config import DEFAULT_TEMPLATE

PAID_SECRET = "sk-paid-canary-do-not-print-1234"


def _no_gpu():
    return {"available": False, "tool": None, "reason": "no GPU"}


def _template_text() -> str:
    return DEFAULT_TEMPLATE.read_text(encoding="utf-8")


def _write_config(tmp_path: Path, text: str) -> Path:
    d = tmp_path / "cfgdir"
    d.mkdir(mode=0o755)
    p = d / "config.toml"
    p.write_text(text, encoding="utf-8")
    os.chmod(p, 0o444)
    os.chmod(d, 0o555)
    return p


def _run(tmp_path, config_file=None, env=None, env_file=None):
    return doctor.run_doctor(
        config_file=str(config_file or DEFAULT_TEMPLATE),
        env={"GROQ_API_KEY": "gsk-free-test-value"} if env is None else env,
        env_file=str(env_file or (tmp_path / "missing")),
        gpu_probe=_no_gpu)


def _proof(report, name):
    return next(c for c in report["zero_cost"]["proof"]["checks"] if c["name"] == name)


def test_all_proof_checks_pass_on_genuinely_zero_setup(tmp_path):
    report = _run(tmp_path)
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: READY"
    assert z["ready"] is True and z["ok"] is True
    assert z["proof"]["ok"] is True
    assert [c["name"] for c in z["proof"]["checks"]] == [
        "models_allowlisted", "paid_keys_absent",
        "gateway_routes", "paid_spend_reported"]
    assert all(c["ok"] for c in z["proof"]["checks"])
    assert z["paid_key_names_present"] == []
    # paid-spend field populated even though it is 0
    assert z["paid_spend"] == {"model": None, "spent_today_usd": 0,
                               "spent_lifetime_usd": 0}
    for c in z["proof"]["checks"]:
        row = next(r for r in report["checks"]
                   if r["name"] == f"zero_cost.proof.{c['name']}")
        assert row["status"] == "ok"
    text = doctor.render(report)
    assert "£0 mode: READY" in text
    assert "paid spend: spent_today_usd=0, spent_lifetime_usd=0" in text


def test_non_allowlisted_model_is_not_ready(tmp_path):
    # Swap an enabled provider's free model id for a paid one; a routable free
    # lane (groq) still exists, so the old doctor said READY.
    text = _template_text().replace(
        'id = "recursive/flint-v1.1:free"', 'id = "openai/gpt-4o"', 1)
    assert 'id = "openai/gpt-4o"' in text
    report = _run(tmp_path, _write_config(tmp_path, text))
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: NOT READY"
    assert z["ready"] is False and z["ok"] is False
    assert _proof(report, "models_allowlisted")["ok"] is False
    assert "openrouter/openai/gpt-4o" in z["reason"]
    assert "groq" in z["free_providers_routable"]  # free lane alone is not proof


def test_paid_model_marked_paid_is_not_ready(tmp_path):
    text = _template_text().replace(
        'id = "openai/gpt-oss-20b"\nfree = true',
        'id = "openai/gpt-oss-20b"\nfree = true\npaid = true', 1)
    assert "paid = true" in text
    report = _run(tmp_path, _write_config(tmp_path, text))
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: NOT READY"
    assert _proof(report, "models_allowlisted")["ok"] is False
    assert "marked paid = true" in z["reason"]


def test_paid_key_name_present_is_not_ready_and_value_never_printed(tmp_path):
    report = _run(tmp_path, env={"GROQ_API_KEY": "gsk-free-test-value",
                                 "OPENAI_API_KEY": PAID_SECRET,
                                 "NOUS_API_KEY": PAID_SECRET})
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: NOT READY"
    assert z["ready"] is False
    assert _proof(report, "paid_keys_absent")["ok"] is False
    assert z["paid_key_names_present"] == ["NOUS_API_KEY", "OPENAI_API_KEY"]
    assert "OPENAI_API_KEY" in z["reason"]
    # Names only: the value appears nowhere in JSON or rendered text.
    assert PAID_SECRET not in json.dumps(report)
    assert PAID_SECRET not in doctor.render(report)
    paid_addition = next(a for a in report["additions"] if a["name"] == "paid_key")
    assert paid_addition["status"] == "fail"
    assert "OPENAI_API_KEY" in paid_addition["connected_now"]
    assert PAID_SECRET not in paid_addition["connected_now"]


def test_paid_key_in_env_file_is_not_ready(tmp_path):
    env_file = tmp_path / "env"
    env_file.write_text(f"GROQ_API_KEY=<redacted>\nANTHROPIC_API_KEY=<redacted>\n",
                        encoding="utf-8")
    os.chmod(env_file, 0o600)
    report = _run(tmp_path, env={}, env_file=env_file)
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: NOT READY"
    assert z["paid_key_names_present"] == ["ANTHROPIC_API_KEY"]
    assert PAID_SECRET not in json.dumps(report)
    assert PAID_SECRET not in doctor.render(report)


def test_free_provider_keys_and_non_inference_tokens_do_not_block_ready(tmp_path):
    # Keys referenced by allowlisted free providers (even a disabled one) and
    # non-inference tokens are not paid keys.
    report = _run(tmp_path, env={"GROQ_API_KEY": "x", "NVIDIA_API_KEY": "y",
                                 "CLOUDFLARE_API_TOKEN": "z",
                                 "CLOUDFLARE_ACCOUNT_ID": "acct",
                                 "GH_TOKEN": "t", "MEGACOOK_QUEUE_TOKEN": "q",
                                 "OPENAI_API_KEY": "  "})  # empty does not count
    assert report["zero_cost"]["verdict"] == "£0 mode: READY"
    assert report["zero_cost"]["paid_key_names_present"] == []


def test_gateway_bypass_base_url_is_not_ready(tmp_path):
    text = _template_text().replace(
        'base_url = "https://api.groq.com/openai/v1"',
        'base_url = "https://paid-proxy.example/v1"', 1)
    assert "paid-proxy.example" in text
    report = _run(tmp_path, _write_config(tmp_path, text))
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: NOT READY"
    assert _proof(report, "gateway_routes")["ok"] is False
    assert "groq: base_url is not the pinned gateway endpoint" in z["reason"]
    assert "https://api.groq.com/openai/v1" in z["reason"]


def test_gateway_bypass_env_override_is_not_ready(tmp_path):
    report = _run(tmp_path, env={"GROQ_API_KEY": "x",
                                 "OPENAI_BASE_URL": "https://paid.example/v1"})
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: NOT READY"
    assert _proof(report, "gateway_routes")["ok"] is False
    assert "OPENAI_BASE_URL" in z["reason"]
    assert "paid.example" not in json.dumps(report)  # name only, never the value


def test_gateway_bypass_metered_worker_model_is_not_ready(tmp_path):
    text = _template_text().replace(
        "models = []", 'models = ["opencode-go/muse-ember-1.1"]', 1)
    assert "opencode-go/muse-ember-1.1" in text
    report = _run(tmp_path, _write_config(tmp_path, text))
    z = report["zero_cost"]
    assert z["verdict"] == "£0 mode: NOT READY"
    assert _proof(report, "gateway_routes")["ok"] is False
    assert "opencode_workers model" in z["reason"]


def test_paid_spend_field_populated_in_status_and_stats(router):
    for report in (router.status_report(), router.stats()):
        assert report["paid"] is not None
        assert report["paid"]["model"] is None
        assert report["paid"]["spent_today_usd"] == 0
        assert report["paid"]["spent_lifetime_usd"] == 0


def test_paid_spend_field_reports_real_value_when_tracked(router, store, monkeypatch):
    monkeypatch.setattr(router, "paid_model",
                        lambda: ("nous", {"id": "paid-x"}), raising=False)
    monkeypatch.setattr(store, "paid_spent_since", lambda day: 0.5, raising=False)
    monkeypatch.setattr(store, "paid_spent_total", lambda: 2.25, raising=False)
    for report in (router.status_report(), router.stats()):
        assert report["paid"]["model"] == "nous/paid-x"
        assert report["paid"]["spent_today_usd"] == 0.5
        assert report["paid"]["spent_lifetime_usd"] == 2.25
