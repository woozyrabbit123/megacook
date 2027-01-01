import json

from megacook.provision import UNITS, Installer, main, provision_plan, render_provision_plan


def make(tmp_path, **kw):
    return Installer(tmp_path / "src", home=tmp_path / "home", env={}, **kw)


def test_plan_lists_units_files_commands_writes_nothing(tmp_path):
    installer = make(tmp_path)
    plan = provision_plan(installer)

    assert plan["layout"] == "user"
    assert [u["name"] for u in plan["units"]] == list(UNITS)
    assert all(u["path"].startswith(str(tmp_path / "home")) for u in plan["units"])
    paths = {f["path"] for f in plan["files"]}
    assert str(tmp_path / "home/.config/megacook/config.toml") in paths
    assert str(tmp_path / "home/.config/megacook/env") in paths
    assert ["systemctl", "--user", "daemon-reload"] in plan["commands"]
    assert not (tmp_path / "home").exists()  # plan writes nothing
    assert "megacook-router.service" in render_provision_plan(plan)


def test_plan_no_start_and_system_layout(tmp_path):
    plan = provision_plan(make(tmp_path, no_start=True, system_mode=True))
    assert plan["layout"] == "system"
    assert plan["commands"] == []
    assert any(f["path"] == "/etc/megacook/config.toml" for f in plan["files"])


def test_plan_cli_json(tmp_path, capsys):
    src = tmp_path / "src"
    src.mkdir()
    assert main(["--src", str(src), "--plan", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["units"]
    assert payload["steps"]
