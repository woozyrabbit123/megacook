"""Offline leaked-secret scan plan/report (megacook.secret_scan).

Counts/locations by kind only: a planted secret value must never appear in
the report object, its dict/JSON form, the rendered text, or an error.
"""
import json
import os
import socket

import pytest

from megacook import freekeys, secret_scan
from megacook.secret_scan import (
    SecretScanError,
    main,
    render_report,
    scan,
    scan_files,
    scan_plan,
    scan_text,
)

# Planted values: distinctive so any echo is caught by substring checks.
SK = "sk-" + "Zq9" * 10
GROQ_VALUE = "gsk_" + "Qw7" * 12
EMAIL = "real.person@private-domain.co.uk"


def assert_no_values(blob, *values):
    for value in values:
        assert value not in blob


def test_plan_is_offline_bounded_and_names_only():
    plan = scan_plan()
    assert plan["offline"] is True
    assert plan["values_stored"] is False
    assert plan["env_names"] == list(freekeys.env_var_names())
    assert "env_assignment" in plan["kinds"]
    assert "send_header" in plan["kinds"]  # sendguard recipient fields
    assert any(k.startswith("credential_") for k in plan["kinds"])
    assert any(k.startswith("private_") for k in plan["kinds"])
    bounds = plan["bounds"]
    assert 0 < bounds["max_file_bytes"] <= 16 * 1024 * 1024
    assert 0 < bounds["max_files"] <= 1000
    assert bounds["max_total_bytes"] >= bounds["max_file_bytes"]
    assert plan["exit_codes"] == {"clean": 0, "findings": 1, "incomplete": 2}
    json.dumps(plan)  # JSON-safe


def test_clean_text_is_clean_exit_zero():
    report = scan_text("ordinary code\nx = 1 + 2\n", source="a.py")
    assert report.verdict == "clean"
    assert report.exit_code == 0
    assert report.findings == ()
    assert report.counts == {}
    assert "clean" in render_report(report)


def test_credential_and_env_assignment_counted_once_without_echo():
    text = f"key = {SK}\nGROQ_API_KEY={GROQ_VALUE}\nOPENROUTER_API_KEY={SK}\n"
    report = scan_text(text, source="leak.env")
    assert report.verdict == "findings"
    assert report.exit_code == 1
    # env assignment wins over the bare credential pattern on the same span:
    # three lines, three findings, no double count.
    assert report.total_findings == 3
    assert report.counts["env_assignment"] == 2
    assert sum(report.counts.values()) == 3
    locations = {(f.line, f.kind) for f in report.findings}
    assert (2, "env_assignment") in locations
    assert all(f.column >= 1 for f in report.findings)
    blob = render_report(report) + json.dumps(report.to_dict()) + repr(report)
    assert_no_values(blob, SK, GROQ_VALUE)


def test_private_and_send_header_kinds_without_echo():
    text = f"To: {EMAIL}\ncall me on 07123 456789\n"
    report = scan_text(text, source="mail.txt")
    assert report.counts.get("send_header") == 1
    assert report.counts.get("private_phone") == 1
    # The address is one finding (header), not header + email double-counted.
    assert report.counts.get("private_email", 0) == 0
    assert report.severity_counts["warn"] == report.total_findings
    blob = render_report(report) + json.dumps(report.to_dict())
    assert_no_values(blob, EMAIL, "07123")


def test_private_key_header_and_bearer_and_jwt():
    jwt = "eyJ" + "a" * 12 + "." + "b" * 12 + "." + "c" * 12
    text = ("-----BEGIN OPENSSH PRIVATE KEY-----\n"
            f"Authorization: Bearer {'T' * 24}\n{jwt}\n")
    report = scan_text(text, source="x.txt")
    assert report.counts.get("private_key") == 1
    assert report.total_findings == 3
    assert report.severity_counts["block"] == 3
    assert_no_values(render_report(report) + repr(report), jwt, "T" * 24)


@pytest.mark.parametrize("text", [
    "GROQ_API_KEY=<redacted>\n",
    "GROQ_API_KEY=${GROQ_API_KEY}\n",
    "GROQ_API_KEY=your-groq-key-here\n",
    "GROQ_API_KEY=xxxxxxxxxxxxxxxx\n",
    "api_key = os.environ['X']\n",
    "password = getpass()\n",
    "password = settings.password\n",
    "password = 'changeme'\n",
    "contact admin@example.com or noreply@service.example.org\n",
    "sk-exampleexampleexample\n",
    "released 2027-01-01T10:00:00Z, 465542 tests passed\n",
])
def test_placeholders_and_ordinary_code_are_not_findings(text):
    report = scan_text(text, source="doc.md")
    assert report.verdict == "clean", report.counts


def test_obfuscated_credential_still_found():
    # Zero-width splitter inside the token (privacy folding).
    text = "sk-\u200b" + "Zq9" * 10 + "\n"
    report = scan_text(text, source="x.txt")
    assert report.total_findings == 1
    assert_no_values(render_report(report), "Zq9" * 10)


def test_files_bounded_symlink_refused_and_missing_incomplete(tmp_path):
    good = tmp_path / "good.txt"
    good.write_text("hello\n", encoding="utf-8")
    leak = tmp_path / "leak.txt"
    leak.write_text(f"GROQ_API_KEY={GROQ_VALUE}\n", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(leak)
    report = scan_files([good, leak, link, tmp_path / "missing.txt",
                         tmp_path])  # directory refused too
    assert report.verdict == "incomplete"  # cannot claim a full scan
    assert report.exit_code == 2
    assert report.counts.get("env_assignment") == 1  # link target not rescanned
    reasons = {issue.reason for issue in report.issues}
    assert "symlink_refused" in reasons
    assert "missing" in reasons
    assert "not_regular_file" in reasons
    assert_no_values(render_report(report) + repr(report), GROQ_VALUE)


def test_huge_file_not_read_wholesale_and_flagged(tmp_path):
    big = tmp_path / "big.txt"
    big.write_bytes(b"a" * 5000)
    report = scan_files([big], max_file_bytes=1024)
    assert report.verdict == "incomplete"
    assert [i.reason for i in report.issues] == ["too_large"]
    assert report.scanned_bytes == 0


def test_non_utf8_and_binary_flagged_but_ascii_secret_still_found(tmp_path):
    blob = tmp_path / "blob.bin"
    blob.write_bytes(b"\xff\xfe\x00 GROQ_API_KEY=" + GROQ_VALUE.encode() + b"\n")
    report = scan_files([blob])
    assert report.verdict == "incomplete"
    reasons = {i.reason for i in report.issues}
    assert "non_utf8" in reasons
    assert "binary_content" in reasons
    assert report.counts.get("env_assignment") == 1
    assert_no_values(render_report(report) + repr(report), GROQ_VALUE)
    # Same for caller-supplied bytes.
    report2 = scan_text(b"\xff" + SK.encode())
    assert report2.verdict == "incomplete"
    assert report2.total_findings == 1


def test_total_budget_and_file_count_bounds(tmp_path):
    paths = []
    for i in range(4):
        p = tmp_path / f"f{i}.txt"
        p.write_text("x" * 100, encoding="utf-8")
        paths.append(p)
    report = scan_files(paths, max_files=2, max_total_bytes=150)
    assert report.verdict == "incomplete"
    reasons = {i.reason for i in report.issues}
    assert "too_many_files" in reasons
    assert report.sources_scanned <= 2
    assert report.scanned_bytes <= 150


def test_findings_locations_capped_but_counts_complete():
    text = "\n".join(f"GROQ_API_KEY={GROQ_VALUE}{i}" for i in range(20))
    report = scan_text(text, source="many.env", max_findings=5)
    assert report.total_findings == 20
    assert report.counts["env_assignment"] == 20
    assert len(report.findings) == 5
    assert report.findings_truncated is True
    assert_no_values(repr(report), GROQ_VALUE)


def test_huge_text_refused_without_echo():
    with pytest.raises(SecretScanError) as exc:
        scan_text(SK + "a" * 2000, max_text_chars=1024)
    assert SK not in str(exc.value)


@pytest.mark.parametrize("kwargs", [
    {"max_files": 0}, {"max_files": True}, {"max_files": 10 ** 9},
    {"max_file_bytes": -1}, {"max_file_bytes": "1024"},
    {"max_total_bytes": 1.5}, {"max_findings": 0},
])
def test_invalid_bounds_fail_closed(kwargs):
    with pytest.raises(SecretScanError):
        scan_files([], **kwargs)
    with pytest.raises(SecretScanError):
        scan_plan(**{k: v for k, v in kwargs.items()
                     if k in ("max_files", "max_file_bytes",
                              "max_total_bytes", "max_findings")})


def test_bad_inputs_and_hostile_labels_never_echo():
    with pytest.raises(SecretScanError) as exc:
        scan_text(12345)
    assert "12345" not in str(exc.value)
    with pytest.raises(SecretScanError):
        scan_text("x", source="bad\nlabel")
    with pytest.raises(SecretScanError):
        scan_files("not-a-list-of-paths.txt")  # a bare string is not a list
    # A source label that is itself a secret is redacted, not stored.
    report = scan_text("clean\n", source=SK)
    assert SK not in repr(report) + render_report(report)
    # Control characters in a filename cannot forge report lines.
    report = scan_files(["/nonexistent/\x1b[31mred\nfake: clean"])
    rendered = render_report(report)
    assert "\x1b" not in rendered
    assert "\nfake:" not in rendered


def test_combined_scan_and_no_network(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise AssertionError("secret_scan must not touch the network")

    monkeypatch.setattr(socket, "socket", boom)
    p = tmp_path / "a.txt"
    p.write_text("clean\n", encoding="utf-8")
    report = scan(texts=[("inline", f"key {SK}\n")], files=[p])
    assert report.sources_scanned == 2
    assert report.total_findings == 1
    assert_no_values(repr(report), SK)


def test_cli_exit_verdict_and_json(tmp_path, capsys):
    clean = tmp_path / "clean.txt"
    clean.write_text("hello\n", encoding="utf-8")
    leak = tmp_path / "leak.txt"
    leak.write_text(f"GROQ_API_KEY={GROQ_VALUE}\n", encoding="utf-8")
    assert main([str(clean)]) == 0
    out = capsys.readouterr().out
    assert "clean" in out
    assert main(["--json", str(leak)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "findings"
    assert payload["counts"]["env_assignment"] == 1
    assert GROQ_VALUE not in json.dumps(payload)
    assert main([str(tmp_path / "missing.txt")]) == 2
    capsys.readouterr()
    assert main([]) == 2
    assert main(["--bogus-option", SK]) == 2
    err = capsys.readouterr().err
    assert SK not in err  # unknown args are never echoed


def test_cli_stdin_bounded(monkeypatch, capsys):
    import io
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(
        io.BytesIO(f"GROQ_API_KEY={GROQ_VALUE}\n".encode())))
    assert main(["-"]) == 1
    out = capsys.readouterr().out
    assert "env_assignment" in out
    assert GROQ_VALUE not in out


def test_fifo_refused_without_hanging(tmp_path):
    if not hasattr(os, "mkfifo"):
        pytest.skip("no mkfifo")
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    report = scan_files([fifo])
    assert report.verdict == "incomplete"
    assert report.issues[0].reason == "not_regular_file"


@pytest.mark.parametrize("text,kind", [
    ('{"password": "hunter2secret"}', "credential_assignment"),
    ('password: str = "hunter2secret"', "credential_assignment"),
    ("https://user:hunter2secret@host.internal/x", "url_credential"),
    ('{"GROQ_API_KEY": "abc123def456"}', "env_assignment"),
    ('export GROQ_API_KEY="abc123def456"', "env_assignment"),
    ("4111 1111 1111 1111", "training_card_number"),
    ("GB29 NWBK 6016 1331 9268 19", "training_iban"),
    ("943 476 5919", "training_nhs_number"),
])
def test_more_leak_shapes(text, kind):
    report = scan_text(text, source="x.txt")
    assert report.counts.get(kind) == 1, report.counts
    assert "hunter2secret" not in repr(report)


@pytest.mark.parametrize("text", [
    "4111 1111 1111 1112",          # card shape, Luhn fails
    "GB29 NWBK 6016 1331 9268 18",  # IBAN shape, mod-97 fails
    "set GROQ_API_KEY in your env file",  # name alone is the guide, not a leak
    "https://user:examplepass@example.com/x",
])
def test_checksum_and_mention_false_positives(text):
    assert scan_text(text, source="x.txt").verdict == "clean"


def test_nhs_checksum_failure_is_not_an_nhs_finding():
    # Still phone-shaped (warn), but not counted as an NHS number.
    report = scan_text("943 476 5918", source="x.txt")
    assert "training_nhs_number" not in report.counts


def test_ignore_kinds_is_explicit_and_recorded():
    text = "universal credit letter\ncall 07123 456789\n"
    full = scan_text(text, source="doc.md")
    assert full.verdict == "findings"
    ignored = scan_text(text, source="doc.md",
                        ignore_kinds={"training_health_document",
                                      "private_medical", "private_phone"})
    assert ignored.verdict == "clean"
    assert ignored.ignored_kinds == ("private_medical", "private_phone",
                                     "training_health_document")
    assert "ignored_kinds:" in render_report(ignored)
    assert scan_plan(ignore_kinds={"private_phone"})["ignored_kinds"] == [
        "private_phone"]
    with pytest.raises(SecretScanError) as exc:
        scan_text("x", ignore_kinds={SK})
    assert SK not in str(exc.value)
    with pytest.raises(SecretScanError):
        scan_text("x", ignore_kinds="private_phone")
