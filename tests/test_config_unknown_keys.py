"""Unknown config keys must fail closed, not be silently ignored.

A typo such as ``security.kill_swtich_path``, ``providers.groq.enabeld``
or a whole misspelled ``[securty]`` table currently validates fine: the
operator believes a safeguard/limit is configured while the default
silently applies.  ``validate`` must reject unknown keys at every level
(top, section, provider, model, role, autoscaler adapter) while keeping
genuinely free-form tables (extra provider names, routing preferences,
send-recipient tool patterns, role names) open.
"""
import copy
import tomllib

import pytest

from megacook.config import ConfigError, DEFAULT_TEMPLATE, validate


def raw_template():
    with DEFAULT_TEMPLATE.open("rb") as fh:
        return tomllib.load(fh)


def mutated(mutate):
    cfg = raw_template()
    mutate(cfg)
    return cfg


UNKNOWN_CASES = [
    ("top-level table", lambda c: c.update(securty={"kill_switch_path": "/x"}),
     "securty"),
    ("server", lambda c: c["server"].update(prot=9999), "server.prot"),
    ("ranking", lambda c: c["ranking"].update(half_life_second=1),
     "ranking.half_life_second"),
    ("adaptive", lambda c: c["adaptive"].update(enabeld=False),
     "adaptive.enabeld"),
    ("limits", lambda c: c["limits"].update(max_attempts=1),
     "limits.max_attempts"),
    ("retry", lambda c: c["retry"].update(max_retry=1), "retry.max_retry"),
    ("tool_results", lambda c: c["tool_results"].update(compact_over_char=1),
     "tool_results.compact_over_char"),
    ("prefix_guard", lambda c: c["prefix_guard"].update(enabeld=False),
     "prefix_guard.enabeld"),
    ("structured", lambda c: c["structured"].update(strictt=True),
     "structured.strictt"),
    ("priority", lambda c: c["priority"].update(low_quota_fractoin=0.5),
     "priority.low_quota_fractoin"),
    ("security kill switch typo",
     lambda c: c["security"].update(kill_swtich_path="/elsewhere"),
     "security.kill_swtich_path"),
    ("sendguard", lambda c: c["sendguard"].update(owner_emial="a@b.c"),
     "sendguard.owner_emial"),
    ("routing", lambda c: c["routing"].update(enabeld=False),
     "routing.enabeld"),
    ("cache", lambda c: c["cache"].update(ttl_second=1), "cache.ttl_second"),
    ("autoscaler", lambda c: c["autoscaler"].update(max_worker=1),
     "autoscaler.max_worker"),
    ("autoscaler adapter",
     lambda c: c["autoscaler"]["adapter"].update(pluginn="x:Y"),
     "autoscaler.adapter.pluginn"),
    ("autoscaler adapter action",
     lambda c: c["autoscaler"]["adapter"]["queue_depth"].update(comand="x"),
     "autoscaler.adapter.queue_depth.comand"),
    ("heartbeat", lambda c: c["heartbeat"].update(enabeld=True),
     "heartbeat.enabeld"),
    ("backup", lambda c: c["backup"].update(keepp=1), "backup.keepp"),
    ("health", lambda c: c["health"].update(router_timeout_second=1),
     "health.router_timeout_second"),
    ("alert", lambda c: c["alert"].update(hok="x"), "alert.hok"),
    ("nodes", lambda c: c["nodes"].update(join_tokn="x"), "nodes.join_tokn"),
    ("opencode_workers",
     lambda c: c["opencode_workers"].update(max_concurrancy=1),
     "opencode_workers.max_concurrancy"),
    ("provider enabled typo",
     lambda c: c["providers"]["groq"].update(enabeld=False),
     "providers.groq.enabeld"),
    ("provider base_url typo",
     lambda c: c["providers"]["groq"].update(base_urll="https://x"),
     "providers.groq.base_urll"),
    ("model", lambda c: c["providers"]["groq"]["models"][0].update(rpmm=1),
     "providers.groq.models[0].rpmm"),
    ("role", lambda c: c.update(roles={"coder": {"max_output_token": 5}}),
     "roles.coder.max_output_token"),
    ("local_models", lambda c: c.update(local_models={"enabeld": True}),
     "local_models"),
]


@pytest.mark.parametrize("label,mutate,path", UNKNOWN_CASES,
                         ids=[case[0] for case in UNKNOWN_CASES])
def test_unknown_key_is_rejected(label, mutate, path):
    with pytest.raises(ConfigError) as excinfo:
        validate(mutated(mutate))
    assert "unknown" in str(excinfo.value)
    assert path in str(excinfo.value)


def test_template_still_validates():
    cfg = validate(raw_template())
    assert cfg["server"]["host"] == "127.0.0.1"


def test_validate_is_idempotent():
    # A validated config (defaults filled, local providers synthesised
    # when enabled) must re-validate: synthesised keys are known keys.
    once = validate(raw_template())
    twice = validate(copy.deepcopy(once))
    assert twice["providers"].keys() == once["providers"].keys()


def test_free_form_tables_stay_open():
    def mutate(c):
        c["extra_providers"] = {"my-lane": "https://example.invalid/v1"}
        c["providers"]["my-lane"] = {
            "enabled": False, "anonymous": True,
            "base_url": "https://example.invalid/v1", "models": [],
        }
        c["routing"]["prefer"] = {"some-task": ["groq/model:free"]}
        c["security"]["send_recipient_paths"] = {"MY_TOOL": ["to"]}
        c["roles"] = {"my-role": {"max_output_tokens": 10}}
    validate(mutated(mutate))  # must not raise


def test_unknown_key_message_suggests_close_match():
    cfg = mutated(lambda c: c["security"].update(kill_swtich_path="/x"))
    with pytest.raises(ConfigError, match="kill_switch_path"):
        validate(cfg)


def test_multiple_unknown_keys_all_reported():
    def mutate(c):
        c["server"].update(prot=1)
        c["cache"].update(ttl_second=1)
    with pytest.raises(ConfigError) as excinfo:
        validate(mutated(mutate))
    assert "server.prot" in str(excinfo.value)
    assert "cache.ttl_second" in str(excinfo.value)
