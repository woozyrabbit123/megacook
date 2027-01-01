"""The one exact-id exception: openrouter/free as the last free hop."""
import pytest

from megacook.config import ConfigError, check_free


def test_openrouter_free_router_passes_as_marked_free():
    check_free("openrouter", {"id": "openrouter/free", "free": True})


def test_openrouter_free_router_still_needs_free_true():
    with pytest.raises(ConfigError, match="must be explicitly marked free = true"):
        check_free("openrouter", {"id": "openrouter/free", "free": False})
    with pytest.raises(ConfigError, match="must be explicitly marked free = true"):
        check_free("openrouter", {"id": "openrouter/free"})


def test_plain_non_free_openrouter_ids_still_refused():
    with pytest.raises(ConfigError, match="only model ids ending in :free"):
        check_free("openrouter", {"id": "openai/gpt-5", "free": True})


@pytest.mark.parametrize("bad", [
    "openrouter/free/x",
    "openrouter/Free",
    "OPENROUTER/FREE",
    "openrouter/free2",
    " openrouter/free",
    "openrouter/free ",
    "openrouter/fre\u0065\u0301",   # combining mark: not the exact id
    "openrouter/f\u0280ee",         # look-alike letter: not the exact id
])
def test_lookalikes_and_longer_ids_are_refused(bad):
    with pytest.raises(ConfigError):
        check_free("openrouter", {"id": bad, "free": True})


def test_ordinary_free_ids_keep_working():
    check_free("openrouter", {"id": "google/gemma-4-26b-a4b-it:free", "free": True})
    check_free("openrouter", {"id": "prime-intellect/intellect-4:free", "free": True})


def test_exception_does_not_widen_other_suffixes():
    # "openrouter/free:free" still follows the generic vendor/model:free rule
    # (unchanged by this exception); what must not pass are near-miss ids.
    for bad in ("openrouter/free-x", "openrouter/free.x", "openrouter/xfree"):
        with pytest.raises(ConfigError):
            check_free("openrouter", {"id": bad, "free": True})
