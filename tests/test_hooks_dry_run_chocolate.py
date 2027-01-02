import json
import pytest
from megacook import hooks

def test_plan_argv_names_only_no_values():
    plan=hooks.plan_command(["/bin/echo","hi"],15,env={"TOKEN":"s3cret"},
                            extra={"NOTE":"also-secret"},hide=["TOKEN"])
    assert plan["would_run"] is True and plan["argv"]==["/bin/echo","hi"]
    assert plan["env_names"]==["TOKEN"] and plan["hidden_names"]==["TOKEN"]
    assert "s3cret" not in json.dumps(plan) and "also-secret" not in json.dumps(plan)

def test_plan_shell_and_empty():
    assert hooks.plan_command("echo hi",5)["shell"]=="echo hi"
    assert hooks.plan_command("",5)["would_run"] is False
    assert hooks.plan_command(None,5)["would_run"] is False

def test_plan_validates_like_run_command():
    for bad in (0,-1,float("inf"),"15",True):
        with pytest.raises(ValueError): hooks.plan_command(["x"],bad)
    with pytest.raises(ValueError): hooks.plan_command(["x"],5,hide="TOKEN")
    with pytest.raises(ValueError): hooks.plan_command(["x"],5,env={"A":1})
    with pytest.raises(ValueError): hooks.plan_command(42,5)

def test_dry_run_spawns_nothing(tmp_path,capsys):
    marker=tmp_path/"ran"
    assert hooks.main(["--json","--","/bin/sh","-c",f"touch {marker}"])==0
    assert json.loads(capsys.readouterr().out)["would_run"] is True
    assert not marker.exists()
    assert hooks.main(["--timeout","0","--","echo"])==2

def test_plan_rejects_unspawnable_and_ambiguous_cli(capsys):
    # Popen rejects NULs/empty argv[0] at spawn; plan must not bless them.
    for bad in (["echo","a\x00b"],"echo a\x00b",[""]):
        with pytest.raises(ValueError): hooks.plan_command(bad,5)
    # --shell must not silently discard a positional command.
    assert hooks.main(["--shell","echo shell","echo","pos"])==2
    assert hooks.main(["--shell","","echo","pos"])==2
    # Empty command + inf timeout must not emit invalid JSON / exit 0.
    assert hooks.main(["--json","--timeout","inf"])==2
    assert "Infinity" not in capsys.readouterr().out
