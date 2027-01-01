"""Offline node-join readiness: composition, blockers, names-only secrets.

The module under test must never join, contact a router/provider, or read /
echo a token value.  Presence is by environment-variable *name* only.
"""
import json

import pytest

from megacook import node_join

SECRET = "join-token-value-must-never-appear"
HB_SECRET = "heartbeat-secret-must-never-appear"


def good_facts():
    return {
        "platform": "Linux", "arch": "x86_64", "flavor": "linux",
        "init": "systemd", "container": False, "wsl": False,
        "cpu": {"logical": 8, "physical": 4, "model": "cpu"},
        "memory": {"total_mb": 16384, "effective_total_mb": 16384},
        "gpu": {"vendor": None},
        "keys": {"present": [], "ready_providers": [], "waiting_providers": []},
    }


def good_plan():
    return {
        "min_workers": 1, "max_workers": 4, "worker_mb": 512,
        "reserve_mb": 2048, "caps": {"cpu": 4, "ram": 28},
        "local_model": {"recommended": False, "tier": None},
        "providers_ready": [], "has_ready_provider": False, "notes": [],
    }


def good_doctor():
    return {
        "object": "megacook.doctor", "ok": True,
        "counts": {"ok": 10, "info": 2, "warn": 0, "fail": 0},
        "checks": [{"name": "env.config", "status": "ok", "detail": "fine"}],
        "zero_cost": {"verdict": "£0 mode: READY", "status": "ok", "ready": True},
    }


def good_config():
    return {
        "heartbeat": {
            "enabled": True, "node_id": "laptop-1", "peer_id": "router-1",
            "transport": "file", "secret_env": "MEGACOOK_HEARTBEAT_SECRET",
            "takeover_priority": "secondary", "takeover_command_present": False,
        },
        "nodes": {"stale_after_seconds": 90},
        "join_token_present": False,
    }


def assess(**over):
    kw = dict(
        router_url="http://127.0.0.1:8787",
        node_name="laptop-1",
        env_names={"MEGACOOK_NODE_JOIN_TOKEN", "MEGACOOK_HEARTBEAT_SECRET",
                   "GROQ_API_KEY"},
        env_file_names=set(),
        config=good_config(),
        facts=good_facts(),
        plan=good_plan(),
        doctor=good_doctor(),
    )
    kw.update(over)
    return node_join.assess_join_readiness(**kw)


def step(report, step_id):
    return next(s for s in report["checklist"] if s["id"] == step_id)


# ---------------------------------------------------------------- ready path

def test_ready_report_is_ordered_offline_and_names_only():
    report = assess()
    assert report["ready"] is True
    assert report["verdict"] == "READY"
    assert report["offline"] is True
    assert report["joined"] is False
    assert report["contacted"] is False
    assert report["blockers"] == []
    ids = [s["id"] for s in report["checklist"]]
    assert ids == [
        "platform", "provision_plan", "doctor", "zero_cost", "router_url",
        "node_name", "join_token", "heartbeat", "secgate", "join_command",
    ]
    assert [s["order"] for s in report["checklist"]] == list(range(1, 11))
    # Token presence is name-only, so it is honestly unverified (warn), and
    # the suggested command supplies it via the env name, never inline.
    assert step(report, "join_token")["status"] == "warn"
    assert "MEGACOOK_NODE_JOIN_TOKEN" in step(report, "join_token")["detail"]
    cmd = step(report, "join_command")["detail"]
    assert "megacook node join http://127.0.0.1:8787 --name laptop-1 --once" in cmd
    assert "--token" not in cmd
    assert report["provision"]["plan"]["max_workers"] == 4
    assert report["secgate"]["routes"] == [
        {"provider": "groq", "model": "openai/gpt-oss-120b"},
        {"provider": "groq", "model": "openai/gpt-oss-20b"},
    ]
    json.dumps(report)  # JSON-ready, no exotic values


def test_env_mapping_values_are_never_accessed():
    class ExplodingValues(dict):
        def __getitem__(self, key):
            raise AssertionError(f"value read for {key}")

        def get(self, key, default=None):
            raise AssertionError(f"value read for {key}")

        def items(self):
            raise AssertionError("items() read")

        def values(self):
            raise AssertionError("values() read")

    env = ExplodingValues({
        "MEGACOOK_NODE_JOIN_TOKEN": SECRET,
        "MEGACOOK_HEARTBEAT_SECRET": HB_SECRET,
        "GROQ_API_KEY": "groq-value",
    })
    report = assess(env_names=env)
    assert report["ready"] is True
    blob = json.dumps(report) + node_join.render(report)
    assert SECRET not in blob and HB_SECRET not in blob and "groq-value" not in blob


def test_raw_config_join_token_value_is_never_accessed():
    class ExplodingNodes(dict):
        def __getitem__(self, key):
            if key == "join_token":
                raise AssertionError("join_token value read")
            return super().__getitem__(key)

        def get(self, key, default=None):
            if key == "join_token":
                raise AssertionError("join_token value read")
            return super().get(key, default)

    cfg = good_config()
    cfg["nodes"] = ExplodingNodes({"join_token": SECRET, "stale_after_seconds": 90})
    del cfg["join_token_present"]
    report = assess(env_names={"MEGACOOK_HEARTBEAT_SECRET", "GROQ_API_KEY"},
                    config=cfg)
    assert step(report, "join_token")["status"] == "warn"  # config source counts
    assert SECRET not in json.dumps(report)


# ------------------------------------------------------------------- blockers

def test_missing_join_token_everywhere_blocks():
    report = assess(env_names={"MEGACOOK_HEARTBEAT_SECRET", "GROQ_API_KEY"})
    assert report["ready"] is False
    assert step(report, "join_token")["status"] == "blocked"
    assert [b["id"] for b in report["blockers"]] == ["join_token"]
    assert step(report, "join_command")["status"] == "blocked"


def test_join_token_name_in_env_file_counts():
    report = assess(
        env_names={"MEGACOOK_HEARTBEAT_SECRET", "GROQ_API_KEY"},
        env_file_names={"MEGACOOK_NODE_JOIN_TOKEN"})
    assert report["ready"] is True
    row = next(r for r in report["env"] if r["name"] == "MEGACOOK_NODE_JOIN_TOKEN")
    assert row == {"name": "MEGACOOK_NODE_JOIN_TOKEN", "present": True,
                   "source": "env-file"}


@pytest.mark.parametrize("url", [
    f"http://user:{SECRET}@127.0.0.1:8787",      # credentials in URL
    "http://192.168.1.10:8787",                  # plain http off-loopback
    "http://127.0.0.1:8787/v1",                  # path breaks /v1/nodes join
    "http://127.0.0.1:8787?x=1",
    "http://127.0.0.1:8787#frag",
    "ftp://127.0.0.1:8787",
    "http://127.0.0.1:notaport",
    "http://127.0.0.1:99999",
    "not a url",
    "",
    None,
    8787,
])
def test_bad_router_urls_block_without_echoing(url):
    report = assess(router_url=url)
    assert step(report, "router_url")["status"] == "blocked"
    assert report["router"] is None
    assert SECRET not in json.dumps(report)
    assert SECRET not in node_join.render(report)


@pytest.mark.parametrize("url,expected", [
    ("http://127.0.0.1:8787", "http://127.0.0.1:8787"),
    ("http://localhost:8787/", "http://localhost:8787"),
    ("http://[::1]:8787", "http://[::1]:8787"),
    ("https://router.example.com", "https://router.example.com"),
])
def test_good_router_urls(url, expected):
    report = assess(router_url=url)
    assert step(report, "router_url")["status"] == "ok"
    assert report["router"] == expected


@pytest.mark.parametrize("name", ["", "-bad", "has space", "a" * 65,
                                  "evil\nname", None, 42, SECRET + " x"])
def test_bad_node_names_block_without_echoing(name):
    report = assess(node_name=name)
    assert step(report, "node_name")["status"] == "blocked"
    assert report["name"] is None
    if isinstance(name, str) and name:
        assert name not in json.dumps(report)


def test_non_linux_and_bad_plan_block():
    facts = good_facts()
    facts["platform"] = "Darwin"
    report = assess(facts=facts)
    assert step(report, "platform")["status"] == "blocked"

    for bad in (None, {}, {"max_workers": True}, {"max_workers": 0},
                {"max_workers": float("nan")}, {"max_workers": 10 ** 9},
                {"max_workers": "4"}):
        report = assess(plan=bad)
        assert step(report, "provision_plan")["status"] == "blocked", bad


def test_doctor_failures_classified_and_details_not_copied():
    doc = good_doctor()
    doc["ok"] = False
    doc["counts"] = {"ok": 8, "info": 2, "warn": 0, "fail": 2}
    doc["checks"] = [
        {"name": "env.config", "status": "fail", "detail": f"leak {SECRET}"},
        {"name": "providers.routable", "status": "fail", "detail": SECRET},
    ]
    report = assess(doctor=doc)
    assert step(report, "doctor")["status"] == "blocked"
    assert "env.config" in step(report, "doctor")["detail"]
    assert SECRET not in json.dumps(report)

    # Keyless-but-otherwise-fine: can register, cannot serve -> warn only.
    doc2 = good_doctor()
    doc2["ok"] = False
    doc2["checks"] = [{"name": "providers.routable", "status": "fail",
                       "detail": "no key"}]
    doc2["zero_cost"] = {"verdict": "£0 mode: WARN", "status": "warn",
                         "ready": False}
    report2 = assess(doctor=doc2)
    assert step(report2, "doctor")["status"] == "warn"
    assert step(report2, "zero_cost")["status"] == "warn"
    assert report2["ready"] is True

    # Unknown doctor failure fails closed; missing doctor blocks.
    doc3 = good_doctor()
    doc3["checks"] = [{"name": "something.new", "status": "fail", "detail": "x"}]
    assert step(assess(doctor=doc3), "doctor")["status"] == "blocked"
    assert step(assess(doctor=None), "doctor")["status"] == "blocked"

    doc4 = good_doctor()
    doc4["zero_cost"] = {"verdict": "£0 mode: NOT READY", "status": "fail",
                         "ready": False}
    assert step(assess(doctor=doc4), "zero_cost")["status"] == "blocked"


def test_heartbeat_rules():
    cfg = good_config()
    cfg["heartbeat"]["enabled"] = False
    report = assess(config=cfg, env_names={"MEGACOOK_NODE_JOIN_TOKEN",
                                           "GROQ_API_KEY"})
    assert step(report, "heartbeat")["status"] == "warn"
    assert report["ready"] is True

    # Enabled but the secret env name is absent -> blocker.
    report = assess(env_names={"MEGACOOK_NODE_JOIN_TOKEN", "GROQ_API_KEY"})
    assert step(report, "heartbeat")["status"] == "blocked"

    cfg = good_config()
    cfg["heartbeat"]["peer_id"] = cfg["heartbeat"]["node_id"]
    assert step(assess(config=cfg), "heartbeat")["status"] == "blocked"

    cfg = good_config()
    cfg["heartbeat"]["secret_env"] = "not a name " + SECRET
    report = assess(config=cfg)
    assert step(report, "heartbeat")["status"] == "blocked"
    assert SECRET not in json.dumps(report)

    cfg = good_config()
    cfg["heartbeat"]["takeover_command_present"] = True
    report = assess(config=cfg)
    assert step(report, "heartbeat")["status"] == "warn"
    assert "split" in step(report, "heartbeat")["detail"].lower() or \
        "takeover" in step(report, "heartbeat")["detail"].lower()


def test_secgate_absent_warns_present_ok_and_never_calls():
    report = assess(env_names={"MEGACOOK_NODE_JOIN_TOKEN",
                               "MEGACOOK_HEARTBEAT_SECRET"})
    assert step(report, "secgate")["status"] == "warn"
    assert report["secgate"]["routes"] == []
    assert report["ready"] is True  # advisory gate, not a join blocker


def test_malformed_inputs_never_crash():
    report = node_join.assess_join_readiness(
        router_url=object(), node_name=["x"], env_names="MEGACOOK_NODE_JOIN_TOKEN",
        env_file_names=[1, None, "bad name"], config="nope", facts=[1],
        plan="nope", doctor={"checks": "nope", "counts": []},
        secgate_routes=[("groq",), ("bad provider!", "m"), "junk", None])
    assert report["ready"] is False
    json.dumps(report)
    # A bare string is not a name set (would iterate characters).
    assert step(report, "join_token")["status"] == "blocked"


# ------------------------------------------------------------- file scanners

def test_env_file_names_scanner_discards_values(tmp_path):
    env_file = tmp_path / "env"
    env_file.write_text(
        f"# comment\nMEGACOOK_NODE_JOIN_TOKEN={SECRET}\n"
        f"export GROQ_API_KEY='groq-value'\n\nNOT_A_PAIR\nbad-name=x\n",
        encoding="utf-8")
    names = node_join.env_file_names(env_file)
    assert names == {"MEGACOOK_NODE_JOIN_TOKEN", "GROQ_API_KEY"}
    assert node_join.env_file_names(tmp_path / "missing") == set()


def test_config_summary_scanner_discards_join_token(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        '[heartbeat]\nenabled = true\nnode_id = "laptop-1"\n'
        'peer_id = "router-1"\ntransport = "http"\n'
        'secret_env = "MEGACOOK_HEARTBEAT_SECRET"\n'
        'takeover_command = "do-not-echo-this"\n'
        f'[nodes]\njoin_token = "{SECRET}"\nstale_after_seconds = 45\n',
        encoding="utf-8")
    summary = node_join.config_summary(cfg)
    assert summary["join_token_present"] is True
    assert summary["heartbeat"]["enabled"] is True
    assert summary["heartbeat"]["takeover_command_present"] is True
    assert summary["nodes"]["stale_after_seconds"] == 45
    blob = json.dumps(summary)
    assert SECRET not in blob and "do-not-echo-this" not in blob

    # The shipped template's empty join_token counts as absent.
    empty = tmp_path / "empty.toml"
    empty.write_text('[nodes]\njoin_token = ""\n', encoding="utf-8")
    assert node_join.config_summary(empty)["join_token_present"] is False
    empty_env = tmp_path / "empty-env"
    empty_env.write_text("MEGACOOK_NODE_JOIN_TOKEN=\nGROQ_API_KEY=''\n",
                         encoding="utf-8")
    assert node_join.env_file_names(empty_env) == set()

    # The shipped template scans cleanly (array tables elsewhere are fine)
    # and its empty join_token / disabled heartbeat read as such.
    from megacook.config import DEFAULT_TEMPLATE
    template = node_join.config_summary(DEFAULT_TEMPLATE)
    assert template["unknown"] is False
    assert template["join_token_present"] is False
    assert template["heartbeat"]["enabled"] is False

    dup = tmp_path / "dup.toml"
    dup.write_text("[heartbeat]\nenabled = true\nenabled = false\n",
                   encoding="utf-8")
    assert node_join.config_summary(dup)["unknown"] is True
    assert node_join.config_summary(tmp_path / "missing")["unknown"] is True


# ------------------------------------------------------------------ gatherer

def test_gatherer_passes_names_only_shim_to_doctor():
    seen = {}

    def fake_doctor(config_file=None, env=None, env_file=None):
        seen["env"] = dict(env)
        return good_doctor()

    report = node_join.gather_readiness(
        node_name="laptop-1",
        env_names={"MEGACOOK_NODE_JOIN_TOKEN", "MEGACOOK_HEARTBEAT_SECRET",
                   "GROQ_API_KEY", "HOME"},
        env_passthrough={"HOME": "/home/tester"},
        config=good_config(),
        env_file_names=set(),
        doctor_fn=fake_doctor,
        detect_fn=lambda **kw: good_facts(),
        plan_fn=lambda facts: good_plan(),
    )
    assert report["ready"] is True
    assert seen["env"]["MEGACOOK_NODE_JOIN_TOKEN"] == "present"
    assert seen["env"]["HOME"] == "/home/tester"
    assert SECRET not in json.dumps(seen)


def test_gatherer_survives_doctor_and_detect_failures():
    def boom(**kw):
        raise RuntimeError(f"boom {SECRET}")

    report = node_join.gather_readiness(
        node_name="laptop-1", env_names=set(), config=good_config(),
        env_file_names=set(), doctor_fn=boom, detect_fn=boom,
        plan_fn=lambda facts: good_plan())
    assert report["ready"] is False
    assert SECRET not in json.dumps(report)


# ----------------------------------------------------------------------- CLI

def test_cli_json_and_exit_codes(capsys):
    assert node_join.main(["--json", "--name", "laptop-1"],
                          gather=lambda **kw: assess()) == 0
    out = capsys.readouterr().out
    assert json.loads(out)["ready"] is True

    blocked = assess(env_names=set())
    assert node_join.main(["--name", "laptop-1"],
                          gather=lambda **kw: blocked) == 1
    out = capsys.readouterr().out
    assert "NOT READY" in out and "join_token" in out


def test_cli_refuses_token_flags_without_echoing(capsys):
    for argv in (["--token", SECRET], [f"--token={SECRET}"],
                 ["--node-token", SECRET], ["--bogus", SECRET]):
        with pytest.raises(SystemExit) as exc:
            node_join.main(argv, gather=lambda **kw: assess())
        assert exc.value.code == 2
        captured = capsys.readouterr()
        assert SECRET not in captured.out + captured.err
