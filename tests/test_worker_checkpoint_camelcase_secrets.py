"""CamelCase credential keys must not be persisted in checkpoint job specs.

``sanitize_job_spec`` matched snake_case/kebab-case variants but lowercased
keys before matching, so ``accessToken`` became ``accesstoken`` and slipped
past the boundary-anchored regex -- the credential was written to the
on-disk ``<key>.job.json`` spec that exists for crash resume.
"""
import pytest

from megacook.worker_checkpoint import CheckpointStore, sanitize_job_spec


@pytest.mark.parametrize("key", [
    "accessToken",
    "refreshToken",
    "authToken",
    "bearerToken",
    "sessionToken",
    "clientSecret",
    "apiSecret",
    "secretKey",
    "privateKey",
    "credentialsFile",
    "xApiKey",
    "APIKey",
    "accessTOKEN",
    "auth.token",
    "userPassword",
    "setCookie",
    "requestHeaders",
])
def test_sanitize_job_spec_drops_camelcase_credential_keys(key):
    assert sanitize_job_spec({"safe": 1, key: "LEAK"}) == {"safe": 1}


@pytest.mark.parametrize("key", [
    "prompt", "model", "workdir", "secretary", "monkey", "author",
    "sessionId", "maxSteps", "tokenizer",
])
def test_sanitize_job_spec_keeps_benign_camelcase_lookalikes(key):
    assert sanitize_job_spec({key: "keep-me"}) == {key: "keep-me"}


def test_save_job_never_writes_camelcase_credentials_to_disk(tmp_path):
    store = CheckpointStore(tmp_path)
    store.save_job("job-1", {
        "id": "job-1",
        "prompt": "do the thing",
        "accessToken": "CANARY-ACCESS",
        "nested": {"clientSecret": "CANARY-SECRET"},
    })
    raw = store.job_path("job-1").read_text(encoding="utf-8")
    assert "CANARY-ACCESS" not in raw
    assert "CANARY-SECRET" not in raw
    assert "do the thing" in raw
