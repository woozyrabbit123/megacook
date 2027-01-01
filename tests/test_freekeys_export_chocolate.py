import json
import pytest
from megacook import freekeys

def test_json_export_covers_guide():
    rows=json.loads(freekeys.export_guide("json"))
    assert [r["provider"] for r in rows]==[g.provider for g in freekeys.FREE_KEY_GUIDE]
    assert all(r["signup"].startswith("https://") for r in rows)

def test_env_template_empty_values():
    out=freekeys.export_guide("env")
    for name in freekeys.env_var_names():
        assert f"\n{name}=\n" in "\n"+out+"\n"
    assert all(not line.split("=",1)[1] for line in out.splitlines()
               if line and not line.startswith("#"))

def test_markdown_and_bad_format():
    out=freekeys.export_guide("markdown")
    assert out.startswith("| Provider |") and "openrouter" in out
    with pytest.raises(ValueError): freekeys.export_guide("yaml")

def test_cli_formats(capsys):
    assert freekeys.main(["--format","env"])==0
    assert "OPENROUTER_API_KEY=" in capsys.readouterr().out
    assert freekeys.main([])==0
    assert "Free keys" in capsys.readouterr().out
