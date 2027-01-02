"""Batch export (#chocolate): JSONL results -> shareable Markdown / CSV.

Offline, local files only. Export must stream (bounded line/row limits),
escape for the target format, and never overwrite or follow a symlink
unless explicitly told to overwrite a regular file.
"""
import csv
import io
import json
import os
import stat

import pytest

from megacook import batch
from megacook.batch import BatchError


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")
    return path


ROWS = [
    {"id": "a|1", "status": "ok", "model": "fake/free-1",
     "result": "# Heading\n\n| pipe | `tick` |\n```\ncode fence\n```\n<script>alert(1)</script>"},
    {"id": 2, "status": "error", "model": None, "result": None,
     "error": "router HTTP 400 (invalid_request)"},
    {"id": "c", "status": "pending", "model": None, "result": ""},
]


def test_export_markdown_preserves_and_escapes(tmp_path):
    src = write_jsonl(tmp_path / "out.jsonl", ROWS)
    dest = tmp_path / "out.md"
    summary = batch.export_batch_results(src, dest)
    assert summary["format"] == "markdown"
    assert summary["rows"] == 3
    assert summary["counts"] == {"ok": 1, "error": 1, "pending": 1}
    assert summary["input"] == str(src) and summary["output"] == str(dest)
    text = dest.read_text(encoding="utf-8")
    # id/status/model preserved; pipe in id is inside a code span, not a table cell
    assert "`a|1`" in text
    assert "Status: `ok`" in text
    assert "Model: `fake/free-1`" in text
    # result preserved verbatim inside a fence longer than its own ``` run,
    # so its heading/table/html cannot break out of the record section
    assert "````text\n# Heading" in text
    assert "<script>alert(1)</script>\n````" in text
    # error row: model/result absence and error text are explicit, not dropped
    assert "## `2`" in text
    assert "router HTTP 400 (invalid_request)" in text
    assert "_(no result)_" in text
    # empty-string result is distinct from a missing (null) result
    assert "## `c`" in text
    assert text.count("_(no result)_") == 1
    # footer counts, private file mode
    assert "3 records" in text and "1 ok" in text
    assert stat.S_IMODE(dest.stat().st_mode) == 0o600


def test_export_csv_preserves_quoting_and_formula_guard(tmp_path):
    rows = [
        {"id": "x,1", "status": "ok", "model": 'm"q',
         "result": 'line1\nline2, "quoted"'},
        {"id": "y", "status": "ok", "model": None, "result": "=2+5+cmd|' /C calc'!A0"},
        {"id": -3, "status": "error", "model": None, "result": None, "error": "@SUM(A1:A9)"},
        {"id": "z", "status": "ok", "model": "m", "result": "  +2+2"},
    ]
    src = write_jsonl(tmp_path / "out.jsonl", rows)
    dest = tmp_path / "out.csv"
    summary = batch.export_batch_results(src, dest)  # format inferred from suffix
    assert summary["format"] == "csv" and summary["rows"] == 4
    parsed = list(csv.reader(io.StringIO(dest.read_text(encoding="utf-8"))))
    assert parsed[0] == ["id", "status", "model", "result", "error"]
    assert parsed[1] == ["x,1", "ok", 'm"q', 'line1\nline2, "quoted"', ""]
    # spreadsheet formula injection is neutralised, content otherwise intact
    assert parsed[2][3] == "'=2+5+cmd|' /C calc'!A0"
    assert parsed[3] == ["-3", "error", "", "", "'@SUM(A1:A9)"]
    assert parsed[4][3] == "'  +2+2"
    assert stat.S_IMODE(dest.stat().st_mode) == 0o600


def test_export_format_inference_and_explicit_override(tmp_path):
    src = write_jsonl(tmp_path / "out.jsonl", ROWS[:1])
    with pytest.raises(BatchError, match="format"):
        batch.export_batch_results(src, tmp_path / "out.txt")
    assert not (tmp_path / "out.txt").exists()
    with pytest.raises(BatchError, match="format"):
        batch.export_batch_results(src, tmp_path / "out.md", format="html")
    # explicit format wins over a non-standard suffix; md is an alias
    dest = tmp_path / "report.txt"
    assert batch.export_batch_results(src, dest, format="md")["format"] == "markdown"
    assert dest.read_text().startswith("# Batch results")
    dest2 = tmp_path / "report.markdown"
    assert batch.export_batch_results(src, dest2)["format"] == "markdown"


def test_export_refuses_overwrite_symlink_and_same_file(tmp_path):
    src = write_jsonl(tmp_path / "out.jsonl", ROWS[:1])
    dest = tmp_path / "out.md"
    dest.write_text("keep me")
    with pytest.raises(BatchError, match="exists|overwrite"):
        batch.export_batch_results(src, dest)
    assert dest.read_text() == "keep me"
    # explicit overwrite of a regular file works
    batch.export_batch_results(src, dest, overwrite=True)
    assert "keep me" not in dest.read_text()
    # a symlink destination is refused even with overwrite, target untouched
    target = tmp_path / "target.md"
    target.write_text("target keep")
    link = tmp_path / "link.md"
    link.symlink_to(target)
    with pytest.raises(BatchError, match="symlink"):
        batch.export_batch_results(src, link, overwrite=True)
    assert target.read_text() == "target keep"
    # dangling symlink too, and never export onto the input itself
    dangling = tmp_path / "dangling.csv"
    dangling.symlink_to(tmp_path / "nope.csv")
    with pytest.raises(BatchError, match="symlink"):
        batch.export_batch_results(src, dangling)
    with pytest.raises(BatchError, match="input|overwrite"):
        batch.export_batch_results(src, src, format="csv", overwrite=True)
    # directory destination / missing input
    with pytest.raises(BatchError):
        batch.export_batch_results(src, tmp_path, format="csv", overwrite=True)
    with pytest.raises(BatchError, match="does not exist|not a file"):
        batch.export_batch_results(tmp_path / "missing.jsonl", tmp_path / "x.md")


def test_export_malformed_rows_fail_without_partial_output(tmp_path):
    dest = tmp_path / "out.md"
    dest.write_text("previous good export")
    cases = [
        '{"id": "a", "status": "ok", "model": "m", "result": "TOPSECRET"}\nnot json\n',
        '{"id": "a", "status": "ok"}\n',                                  # missing fields
        '{"id": true, "status": "ok", "model": null, "result": null}\n',  # bool id
        '{"id": "", "status": "ok", "model": null, "result": null}\n',    # empty id
        '{"id": "a", "status": "", "model": null, "result": null}\n',     # empty status
        '{"id": "a", "status": "ok", "model": 7, "result": null}\n',      # model type
        '{"id": "a", "status": "ok", "model": null, "result": [1]}\n',    # result type
        '["not", "an", "object"]\n',
        '{"id": "a", "status": "ok", "model": null, "result": "\\ud800"}\n',
        '{"id": "a", "status": "ok", "model": null, "result": null}\n'
        '{"id": "a", "status": "ok", "model": null, "result": null}\n',   # duplicate id
        '',                                                                # no rows
        '\n\n',                                                            # only blanks
    ]
    for i, content in enumerate(cases):
        src = tmp_path / f"bad{i}.jsonl"
        src.write_text(content)
        with pytest.raises(BatchError) as exc:
            batch.export_batch_results(src, dest, overwrite=True)
        assert "TOPSECRET" not in str(exc.value)
        # a failed export never clobbers or truncates the destination
        assert dest.read_text() == "previous good export"
    # no stray temp files left behind
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_export_bounded_line_and_row_limits_stream(tmp_path):
    rows = [{"id": i, "status": "ok", "model": "m", "result": "x" * 50}
            for i in range(20)]
    src = write_jsonl(tmp_path / "out.jsonl", rows)
    dest = tmp_path / "out.csv"
    with pytest.raises(BatchError, match="max_rows|too many"):
        batch.export_batch_results(src, dest, max_rows=5)
    assert not dest.exists()
    with pytest.raises(BatchError, match="line.*(large|long|bytes)|max_line"):
        batch.export_batch_results(src, dest, max_line_bytes=64)
    assert not dest.exists()
    for kwargs in ({"max_rows": 0}, {"max_rows": -1}, {"max_line_bytes": 0},
                   {"max_rows": True}):
        with pytest.raises(BatchError):
            batch.export_batch_results(src, dest, **kwargs)
    # within limits it streams fine
    assert batch.export_batch_results(src, dest, max_rows=20)["rows"] == 20


def test_export_nul_and_control_chars_sanitised(tmp_path):
    rows = [{"id": "a\nb`c", "status": "ok", "model": "m\x00d",
             "result": "before\x00after"}]
    src = write_jsonl(tmp_path / "out.jsonl", rows)
    md = tmp_path / "out.md"
    batch.export_batch_results(src, md)
    text = md.read_text(encoding="utf-8")
    assert "\x00" not in text
    # newline/backtick in id cannot break the heading or code span
    heading = next(line for line in text.splitlines() if line.startswith("## "))
    assert "a\\nb" in heading
    csv_dest = tmp_path / "out.csv"
    batch.export_batch_results(src, csv_dest)
    parsed = list(csv.reader(io.StringIO(csv_dest.read_text(encoding="utf-8"))))
    assert parsed[1][0] == "a\nb`c"          # CSV preserves it via quoting
    assert "\x00" not in parsed[1][3]


def test_export_creates_parent_dirs_and_unicode(tmp_path):
    rows = [{"id": "é", "status": "ok", "model": "mødél", "result": "résultat ✓"}]
    src = write_jsonl(tmp_path / "out.jsonl", rows)
    dest = tmp_path / "nested" / "deep" / "out.md"
    batch.export_batch_results(src, dest)
    assert "résultat ✓" in dest.read_text(encoding="utf-8")


def test_export_module_entry_point(tmp_path, capsys):
    src = write_jsonl(tmp_path / "out.jsonl", ROWS)
    dest = tmp_path / "out.csv"
    rc = batch.main(["export", str(src), str(dest)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["rows"] == 3 and summary["format"] == "csv"
    # second run refuses to overwrite, exit 2, reason on stderr
    rc = batch.main(["export", str(src), str(dest)])
    assert rc == 2
    assert "exists" in capsys.readouterr().err
    rc = batch.main(["export", str(src), str(dest), "--overwrite",
                     "--format", "markdown"])
    assert rc == 0
    capsys.readouterr()
    assert dest.read_text().startswith("# Batch results")
    # usage errors are exit 2, not a traceback
    assert batch.main([]) == 2
    assert batch.main(["export"]) == 2
    assert batch.main(["frobnicate"]) == 2
    capsys.readouterr()


def test_export_end_to_end_from_real_batch_run(tmp_path):
    inp = tmp_path / "in.jsonl"
    inp.write_text('{"id": "a", "text": "x"}\n{"id": "b", "text": "y"}\n')
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Say {text}")
    out = tmp_path / "out.jsonl"
    batch.run_records(inp, prompt, out,
                      lambda p, t: (f"answer {p}", "fake/free-1"), concurrency=1)
    dest = tmp_path / "shared.md"
    summary = batch.export_batch_results(out, dest)
    assert summary["counts"] == {"ok": 2}
    text = dest.read_text()
    assert "answer Say x" in text and "answer Say y" in text
    assert os.access(dest, os.R_OK)


def test_export_strict_json_rows_fail_closed(tmp_path):
    # Same strict-JSON bar as parse_records: duplicate keys must not let a
    # second value silently win, NaN/Infinity are not JSON, and deep
    # nesting in an ignored extra field must be a BatchError, never a
    # RecursionError traceback out of the CLI.
    dest = tmp_path / "out.md"
    dest.write_text("previous good export")
    deep = "[" * 5000 + "]" * 5000
    cases = [
        '{"id": "a", "id": "b", "status": "ok", "model": null,'
        ' "result": null}\n',
        '{"id": "a", "status": "ok", "model": null, "result": null,'
        ' "extra": NaN}\n',
        '{"id": "a", "status": "ok", "model": null, "result": null,'
        f' "extra": {deep}}}\n',
    ]
    for i, content in enumerate(cases):
        src = tmp_path / f"strict{i}.jsonl"
        src.write_text(content)
        with pytest.raises(BatchError):
            batch.export_batch_results(src, dest, overwrite=True)
        assert dest.read_text() == "previous good export"


def test_export_limits_have_hard_caps(tmp_path):
    # Raising a cap explicitly is allowed, removing the bound is not:
    # absurd limits fail closed instead of unbounding memory/rows.
    src = write_jsonl(tmp_path / "out.jsonl", ROWS[:1])
    dest = tmp_path / "out.csv"
    for kwargs in ({"max_rows": 10 ** 12},
                   {"max_line_bytes": 10 ** 12}):
        with pytest.raises(BatchError):
            batch.export_batch_results(src, dest, **kwargs)
    assert not dest.exists()


def test_export_unwritable_destination_dir_is_batch_error(tmp_path,
                                                           monkeypatch):
    src = write_jsonl(tmp_path / "out.jsonl", ROWS[:1])

    def refuse(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(batch.tempfile, "mkstemp", refuse)
    with pytest.raises(BatchError):
        batch.export_batch_results(src, tmp_path / "out.md")
    assert not (tmp_path / "out.md").exists()
