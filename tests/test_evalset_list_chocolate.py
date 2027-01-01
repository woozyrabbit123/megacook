"""Tests for evalset list/show summaries (no prompt/oracle/notes leakage)."""
import hashlib
import json

from megacook import evalset
from megacook.evalset import main

SECRET_PROMPT = "SECRET-PROMPT-héllo-🔥-do-not-print"
SECRET_ORACLE = "SECRET-ORACLE-EXPECTED"
SECRET_NOTES = "SECRET-NOTES-do-not-print"
SECRETS = (SECRET_PROMPT, SECRET_ORACLE, SECRET_NOTES)


def tasks():
    return [
        {
            "id": "t-shell",
            "prompt": SECRET_PROMPT,
            "category": "shell",
            "difficulty": "easy",
            "oracle": {"type": "equals", "expected": SECRET_ORACLE},
            "notes": SECRET_NOTES,
        },
        {
            "id": "t-plan",
            "prompt": "Plan it.",
            "category": "planning",
            "difficulty": "hard",
            "oracle": {"type": "contains", "all": ["step"]},
        },
        {
            "id": "t-shell-two",
            "prompt": "Again.",
            "category": "shell",
            "difficulty": "medium",
            "oracle": {"type": "regex", "pattern": "^ok$"},
        },
    ]


def write_set(tmp_path, rows=None):
    path = tmp_path / "set.jsonl"
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in (tasks() if rows is None else rows)),
        encoding="utf-8",
    )
    return path


def assert_no_secrets(capsys):
    captured = capsys.readouterr()
    for secret in SECRETS:
        assert secret not in captured.out
        assert secret not in captured.err
    return captured


def expected_summary(task):
    prompt = task["prompt"]
    return {
        "id": task["id"],
        "category": task["category"],
        "difficulty": task["difficulty"],
        "oracle_type": task["oracle"]["type"],
        "prompt_bytes": len(prompt.encode("utf-8")),
        "prompt_chars": len(prompt),
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }


def test_list_text_keeps_existing_columns_without_leaking(tmp_path, capsys):
    path = write_set(tmp_path)
    assert main(["list", str(path)]) == 0
    captured = assert_no_secrets(capsys)
    # Plain list is byte-for-byte the original four-column format.
    assert captured.out.splitlines() == [
        "t-shell\tshell\teasy\tequals",
        "t-plan\tplanning\thard\tcontains",
        "t-shell-two\tshell\tmedium\tregex",
    ]
    assert captured.err == ""
    exp = expected_summary(tasks()[0])
    assert exp["prompt_bytes"] > exp["prompt_chars"]  # multibyte prompt


def test_list_json_exact_summary_keys(tmp_path, capsys):
    path = write_set(tmp_path)
    assert main(["list", str(path), "--json"]) == 0
    captured = assert_no_secrets(capsys)
    assert json.loads(captured.out) == [expected_summary(t) for t in tasks()]


def test_list_category_filter_text_and_json(tmp_path, capsys):
    path = write_set(tmp_path)
    assert main(["list", str(path), "--category", "shell"]) == 0
    captured = assert_no_secrets(capsys)
    assert [line.split("\t")[0] for line in captured.out.splitlines()] == [
        "t-shell", "t-shell-two",
    ]
    assert main(["list", str(path), "--category", "planning", "--json"]) == 0
    captured = assert_no_secrets(capsys)
    assert json.loads(captured.out) == [expected_summary(tasks()[1])]
    # A valid category with no tasks is an empty success, not an error.
    assert main(["list", str(path), "--category", "refusal", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []


def test_show_text_and_json_without_leaking(tmp_path, capsys):
    path = write_set(tmp_path)
    assert main(["show", str(path), "t-shell"]) == 0
    captured = assert_no_secrets(capsys)
    exp = expected_summary(tasks()[0])
    assert captured.out.splitlines() == [f"{k}={v}" for k, v in exp.items()]

    assert main(["show", str(path), "t-plan", "--json"]) == 0
    captured = assert_no_secrets(capsys)
    assert json.loads(captured.out) == expected_summary(tasks()[1])


def test_unknown_category_fails_cleanly_and_bounded(tmp_path, capsys):
    path = write_set(tmp_path)
    assert main(["list", str(path), "--category", "nope"]) == 1
    captured = assert_no_secrets(capsys)
    assert captured.out == ""
    assert "unknown category" in captured.err

    hostile = "\x1b[31m" + "x" * 5000
    assert main(["list", str(path), "--category", hostile]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "\x1b" not in captured.err
    assert len(captured.err) < 300


def test_unknown_id_fails_cleanly_and_bounded(tmp_path, capsys):
    path = write_set(tmp_path)
    assert main(["show", str(path), "t-missing"]) == 1
    captured = assert_no_secrets(capsys)
    assert captured.out == ""
    assert "unknown task id" in captured.err

    hostile = "\x1b[31m" + "y" * 5000
    assert main(["show", str(path), hostile]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "\x1b" not in captured.err
    assert len(captured.err) < 300


def test_list_output_is_bounded(tmp_path, capsys, monkeypatch):
    assert 0 < evalset.MAX_LIST_TASKS <= 10000
    monkeypatch.setattr(evalset, "MAX_LIST_TASKS", 2)
    path = write_set(tmp_path)
    assert main(["list", str(path), "--json"]) == 1
    captured = assert_no_secrets(capsys)
    assert captured.out == ""  # no partial flood before the error
    assert "too many" in captured.err
    # Filtering under the cap still works.
    assert main(["list", str(path), "--category", "planning"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_unencodable_prompt_fails_cleanly_without_leaking(tmp_path, capsys):
    row = tasks()[1]
    row["prompt"] = "SECRET-SURROGATE-\ud800"
    path = write_set(tmp_path, [row])
    assert main(["list", str(path), "--json"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "SECRET-SURROGATE" not in captured.err
    assert "UTF-8" in captured.err
    assert main(["show", str(path), "t-plan"]) == 1
    assert "SECRET-SURROGATE" not in capsys.readouterr().err
