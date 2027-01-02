"""Credential-assignment must recognise real-world credential names.

The guard's keyword was anchored with ``\\b``, so an underscore-prefixed
name (``MYSQL_PASSWORD=...`` -- the normal shape in a ``.env`` / config
context file) never matched: ``_`` and ``P`` are both word characters, so
there is no boundary before ``PASSWORD``.  Quoted JSON keys
(``{"password": "..."}``) also slipped through because the closing quote
sat between the keyword and the colon, and camelCase names
(``dbPassword``) had no boundary at all.  A context pack carrying any of
these reached the seats unscanned, which is exactly the JUDGEMENT.md s3
content the guard exists to refuse.
"""
import pytest

from megacook.consult import guard
from megacook.consult.errors import PolicyRefusal

SECRET_VALUE = "hunter2" + "secret"


@pytest.mark.parametrize("text", [
    f"MYSQL_PASSWORD={SECRET_VALUE}",
    "STRIPE_SECRET_KEY=sk_live_51H7examplevalue",
    "aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    f"MY_API_TOKEN=abcdef123456789",
    f"DB_PASS={SECRET_VALUE}",
    f'{{"password": "{SECRET_VALUE}"}}',
    "{'api_key': 'abcdef123456'}",
    f'{{"dbPassword": "{SECRET_VALUE}"}}',
    "x-api-key: abcdef123456",
    f"db.password: {SECRET_VALUE}",
    f"export APP_CLIENT_SECRET={SECRET_VALUE}",
    "DB_PASSWORD_HASH=$2b$12$abcdefghijklmnopqrstuv",
    "password=password",
])
def test_scan_flags_prefixed_and_quoted_credential_names(text):
    findings = guard.scan(text)
    assert [f.rule for f in findings] == ["credential-assignment"], text


@pytest.mark.parametrize("text", [
    "password_hint = blue",
    "token_count = 12345",
    "secret_santa = bob",
    "passwd_file = /etc/passwd",
    "monkey_password_count = 3",
    "MYSQL_PASSWORD=$MYSQL_PASSWORD",
    "MYSQL_PASSWORD=os.environ['MYSQL_PASSWORD']",
    '{"password": null}',
    '{"api_key": "none"}',
    "password = os.environ['DB_PASS']",
    'docker run -v "$PWD":/src:ro image',
    '{"node_token": node_token}',
    "self.llm_token = llm_token or ''",
    "join_token=<redacted>",
    "retry_pass=tries > 0",
])
def test_scan_still_allows_non_credentials_and_placeholders(text):
    assert guard.scan(text) == [], text


def test_check_text_refuses_env_style_secret_without_echoing_it():
    with pytest.raises(PolicyRefusal) as exc:
        guard.check_text(f"config:\nMYSQL_PASSWORD={SECRET_VALUE}\n")
    assert SECRET_VALUE not in str(exc.value)
    assert "credential-assignment" in str(exc.value)


def test_redact_neutralises_prefixed_and_quoted_credentials():
    text = f'MYSQL_PASSWORD={SECRET_VALUE}\n{{"password": "{SECRET_VALUE}"}}\nkeep me\n'
    out = guard.redact(text)
    assert SECRET_VALUE not in out
    assert "keep me" in out
    assert guard.scan(out) == []
