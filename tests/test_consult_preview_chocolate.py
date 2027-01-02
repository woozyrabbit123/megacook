import json

from megacook.consult_preview import preview_consult


def test_preview_assembles_seats_without_echoing_question():
    out = preview_consult("Should we ship the secret-plan?",
                          "propose:gemini,attack:perplexity",
                          consult_id="c10preview")
    assert out["verdict"] == "ready"
    assert [s["role"] for s in out["seats"]] == ["propose", "attack"]
    assert all(s["prompt_chars"] > 0 and len(s["prompt_sha256"]) == 64
               for s in out["seats"])
    assert "secret-plan" not in json.dumps(out)


def test_secret_in_question_blocks_without_echo():
    out = preview_consult("key is sk-1234567890abcdefghijklmnopqrstuv",
                          "propose:gemini", consult_id="c10preview")
    assert out["verdict"] == "blocked"
    assert out["findings"]
    assert "sk-1234567890" not in json.dumps(out)


def test_oversize_and_unknown_seat_block():
    out = preview_consult("q" * 50000, "propose:gemini",
                          consult_id="c10preview")
    assert out["verdict"] == "blocked"
    out = preview_consult("ship it?", "propose:nosuchseat",
                          consult_id="c10preview")
    assert out["verdict"] == "blocked" and out["blockers"]
