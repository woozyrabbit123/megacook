import pytest
from megacook.vibe.client import (
    ask_json,
    nonempty_str,
    valid_file_pattern,
    VibeError,
)


class TestNonemptyStr:
    def test_returns_true_for_stripped_string(self):
        assert nonempty_str("  hello  ") is True

    def test_returns_false_for_empty_string(self):
        assert nonempty_str("") is False

    def test_returns_false_for_whitespace_only(self):
        assert nonempty_str("   ") is False

    def test_returns_false_for_non_string(self):
        assert nonempty_str(123) is False
        assert nonempty_str(None) is False


class TestValidFilePattern:
    def test_returns_true_for_simple_relative_path(self):
        assert valid_file_pattern("src/main.py") is True

    def test_returns_true_for_glob_pattern(self):
        assert valid_file_pattern("tests/*.py") is True

    def test_returns_false_for_absolute_path(self):
        assert valid_file_pattern("/usr/local/bin") is False

    def test_returns_false_for_traversal(self):
        assert valid_file_pattern("../secret") is False

    def test_returns_false_for_spaces(self):
        assert valid_file_pattern("src/my file.py") is False

    def test_returns_false_for_empty_string(self):
        assert valid_file_pattern("") is False


class TestAskJsonValidation:
    def test_raises_on_max_rounds_zero(self):
        with pytest.raises(VibeError, match="max_rounds must be >= 1"):
            ask_json(
                stage="spec",
                client=None,
                cfg={},
                build_messages=lambda r: [],
                validate=lambda o: [],
                calls=[],
                task_id="t",
                max_rounds=0,
            )

    def test_raises_on_no_candidates(self):
        def build_messages(r):
            return []
        def validate(o):
            return []
        
        # cfg has no providers, so stage_candidates raises VibeError
        with pytest.raises(VibeError, match="no configured free model available"):
            ask_json(
                stage="spec",
                client=None,
                cfg={"providers": {}},
                build_messages=build_messages,
                validate=validate,
                calls=[],
                task_id="t",
                max_rounds=1,
            )
