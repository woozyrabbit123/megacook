"""£0 wall: a model declaring paid (in any form) is never provably free.

check_free is the shared proof used by config validate(), the router,
quota forecasting, doctor and the eval CLI. It required free = true but
ignored a contradictory paid declaration, and every send-path exclusion
tests ``paid is True`` -- so ``paid = "true"`` / ``paid = 1`` (a TOML
typo for the boolean) was treated as not-paid and routed, while
``free = true`` + ``paid = true`` passed validation and was forecast by
quota as an available £0 lane.
"""
import copy
import tomllib

import pytest

from megacook.config import ConfigError, DEFAULT_TEMPLATE, check_free, validate


@pytest.mark.parametrize("paid", [True, "true", "yes", 1, 1.0, [True], {"x": 1}])
def test_check_free_refuses_any_paid_declaration(paid):
    with pytest.raises(ConfigError, match="paid"):
        check_free("groq", {"id": "llama-x", "free": True, "paid": paid})


def test_check_free_allows_paid_false_or_absent():
    check_free("groq", {"id": "llama-x", "free": True})
    check_free("groq", {"id": "llama-x", "free": True, "paid": False})


@pytest.mark.parametrize("paid", [True, "true", 1])
def test_validate_refuses_paid_model_even_when_marked_free(paid):
    cfg = tomllib.loads(DEFAULT_TEMPLATE.read_text())
    cfg = copy.deepcopy(cfg)
    model = cfg["providers"]["groq"]["models"][0]
    model["free"] = True
    model["paid"] = paid
    with pytest.raises(ConfigError, match="paid"):
        validate(cfg)
