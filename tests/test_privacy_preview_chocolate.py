import json
import pytest
from megacook import privacy

def test_clean_text_passes_unchanged():
    r=privacy.preview_redaction("write a haiku about rain")
    assert r["private"] is False and r["changed"] is False and r["redactions"]==0

def test_email_redacted_and_private():
    r=privacy.preview_redaction("mail me at jane.doe@example.co.uk please")
    assert "jane.doe@example.co.uk" not in r["redacted"]
    assert "[REDACTED]" in r["redacted"] and r["private"] is True

def test_term_redacted_case_insensitive():
    r=privacy.preview_redaction("Project Falcon ships", terms=["falcon"])
    assert "Falcon" not in r["redacted"] and r["changed"] is True

def test_bounds_and_type():
    with pytest.raises(ValueError): privacy.preview_redaction("x"*(privacy.MAX_PREVIEW_CHARS+1))
    with pytest.raises(ValueError): privacy.preview_redaction(None)

def test_cli_json_exit_codes(capsys):
    assert privacy.main(["--json","hello world"])==0
    assert json.loads(capsys.readouterr().out)["private"] is False
    assert privacy.main(["--json","mail a@b-example.com"])==1
    out=capsys.readouterr().out
    assert "a@b-example.com" not in out
