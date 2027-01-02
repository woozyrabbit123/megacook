"""Offline extraction preview for megacook.consult.reader (no tab, no sends)."""
from __future__ import annotations

from megacook.consult import reader

MARKER = "CONSULT-MARKER-SECRET-123"
END = "END-MARKER-SECRET-456"
ANSWER = (
    "MECHANISM: asserts vanish under -O. FALSIFIER: -O still raises. "
    "TEST: python3 -O exits 0. PREDICTION: exit 0. CONFIDENCE: high."
)
BODY = f"prompt echo {MARKER} please answer\nCopy\n{ANSWER}\nExplore more ideas"


def test_preview_full_answer_would_answer_without_leaking_markers_or_prompt():
    res = reader.preview_extraction(BODY, MARKER, END)
    assert res["status"] == "would-answer"
    assert res["slice_found"] is True
    assert res["slice_via"] == "mechanism"  # mirrors slice_js precedence
    assert res["looks_like_answer"] is True
    assert res["labels_present"] == list(reader._LABELS)
    assert res["labels_missing"] == []
    assert res["has_confidence"] is True
    assert "MECHANISM:" in res["excerpt"]
    # No prompt echo, no marker/end-marker leakage anywhere in the result.
    blob = repr(res)
    assert MARKER not in blob and END not in blob
    assert "prompt echo" not in blob


def test_preview_end_marker_takes_precedence_like_slice_js():
    body = f"{ANSWER}\n{END}\nMECHANISM: later short bit"
    res = reader.preview_extraction(body, MARKER, END)
    assert res["slice_via"] == "end-marker"
    assert "later short bit" in res["excerpt"]
    assert "asserts vanish" not in res["excerpt"]


def test_preview_marker_slice_when_no_mechanism_or_end():
    prose = "x" * 150
    res = reader.preview_extraction(f"before {MARKER} {prose}", MARKER)
    assert res["slice_via"] == "marker"
    assert res["status"] == "would-answer"  # long prose passes _looks_like_answer
    assert res["labels_missing"] == list(reader._LABELS)


def test_preview_no_slice_and_empty_and_short():
    assert reader.preview_extraction("nothing here", MARKER)["status"] == "no-slice"
    assert reader.preview_extraction("", MARKER)["status"] == "empty"
    short = reader.preview_extraction(f"{MARKER} hi", MARKER)
    assert short["status"] == "would-wait"
    assert short["looks_like_answer"] is False


def test_preview_empty_marker_never_matches_everywhere():
    # An empty marker must not slice at position 0 and leak the whole body.
    res = reader.preview_extraction("secret prompt text only", "")
    assert res["status"] == "no-slice"
    assert "secret prompt" not in repr(res)


def test_preview_invalid_input_fails_closed():
    for bad in (None, 123, b"bytes", ["x"]):
        res = reader.preview_extraction(bad, MARKER)
        assert res["status"] == "invalid-input"
        assert res["excerpt"] == "" and res["slice_found"] is False
    assert reader.preview_extraction(BODY, "m" * 5000)["status"] == "invalid-input"


def test_preview_bounds_huge_input_and_excerpt():
    huge = ("pad " * 200_000) + MARKER + " " + ANSWER  # >800k chars
    res = reader.preview_extraction(huge, MARKER, max_chars=50)
    assert res["input_truncated"] is True
    assert res["scanned_chars"] <= reader.PREVIEW_MAX_INPUT_CHARS
    assert len(res["excerpt"]) <= 50
    assert res["excerpt_truncated"] is True
    assert res["status"] == "would-answer"  # tail kept: latest answer survives


def test_preview_max_chars_clamped_and_typed():
    assert len(reader.preview_extraction(BODY, MARKER, max_chars=10**9)["excerpt"]) \
        <= reader.PREVIEW_MAX_EXCERPT_CHARS
    assert reader.preview_extraction(BODY, MARKER, max_chars=-5)["excerpt"] == ""
    for bad in ("50", 1.5, True, None):
        try:
            reader.preview_extraction(BODY, MARKER, max_chars=bad)
        except TypeError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"max_chars={bad!r} accepted")


def test_preview_strips_terminal_and_bidi_controls_from_excerpt():
    body = f"{MARKER} \x1b[31mred\x07 alert\u202eevil " + "y" * 140
    res = reader.preview_extraction(body, MARKER)
    assert "\x1b" not in res["excerpt"]
    assert "\x07" not in res["excerpt"]
    assert "\u202e" not in res["excerpt"]


def test_preview_redacts_marker_echoed_inside_answer():
    body = f"MECHANISM: see {MARKER} and {END} " + "z" * 140
    res = reader.preview_extraction(body, MARKER, END)
    # END present -> slice after END; marker before it must not appear either.
    assert MARKER not in repr(res) and END not in repr(res)
    body2 = f"{MARKER} MECHANISM: answer quoting {MARKER} " + "z" * 140
    res2 = reader.preview_extraction(body2, MARKER)
    assert MARKER not in repr(res2)
    assert "[marker]" in res2["excerpt"]


def test_preview_done_signal_and_counts():
    res = reader.preview_extraction(BODY + "\nChatGPT finished responding", MARKER)
    assert res["done_signal"] is True
    assert res["raw_chars"] == len(BODY) + len("\nChatGPT finished responding")
    assert res["cleaned_chars"] >= len(res["excerpt"])
    assert res["line_count"] >= 1
