"""Cache-key isolation and opt-out correctness (outside stream recovery).

The router's cache "gate" (trust/task/role/task-id/session/strict/...)
isolates entries, but it was built by joining fields with "|" — so crafted
separator characters in free-form role/task/session values collide across
isolation boundaries and replay another task's cached answer. Separately,
``Cache-Control: no-cache`` / ``max-age=0`` (revalidate / already stale)
were ignored and served straight from cache.
"""
from __future__ import annotations

import pytest

from megacook.cache import cache_opt_out

AGENT = {"X-Megacook-Agent": "iso-agent"}


def request(content="hi", **kw):
    return {"model": "groq/openai/gpt-oss-20b",
            "messages": [{"role": "user", "content": content}], **kw}


@pytest.fixture
def cached(cfg, router):
    cfg["cache"]["enabled"] = True
    router.cfg = cfg
    return router


def test_separator_in_role_and_task_cannot_collide(cached, upstream):
    cached.complete(request(), headers=AGENT, role="a|b", task_id="c")
    cached.complete(request(), headers=AGENT, role="a", task_id="b|c")
    assert len(upstream.calls) == 2


def test_separator_in_task_and_session_cannot_collide(cached, upstream):
    cached.complete(request(), headers=AGENT, task_id="a|b", session="c")
    cached.complete(request(), headers=AGENT, task_id="a", session="b|c")
    assert len(upstream.calls) == 2


def test_same_gate_still_hits(cached, upstream):
    cached.complete(request(), headers=AGENT, role="a|b", task_id="c", session="s|1")
    cached.complete(request(), headers=AGENT, role="a|b", task_id="c", session="s|1")
    assert len(upstream.calls) == 1
    assert cached.last_flags["cache"] == "hit"


@pytest.mark.parametrize("headers", [
    {"Cache-Control": "no-cache"},
    {"Cache-Control": "private, no-cache"},
    {"Cache-Control": "max-age=0"},
    {"Cache-Control": "max-age=00"},
    {"Cache-Control": "s-maxage=0"},
    {"X-Megacook-Cache": "false"},
    {"X-Megacook-Cache": "no-store"},
])
def test_revalidation_opt_outs_bypass_cache(cached, upstream, headers):
    cached.complete(request(), headers=AGENT)
    cached.complete(request(), headers={**AGENT, **headers})
    assert len(upstream.calls) == 2
    # The bypass neither served nor overwrote the stored entry.
    cached.complete(request(), headers=AGENT)
    assert len(upstream.calls) == 2
    assert cached.last_flags["cache"] == "hit"


@pytest.mark.parametrize("headers,expected", [
    ({"Cache-Control": "no-store"}, True),
    ({"Cache-Control": "no-cache"}, True),
    ({"Cache-Control": "max-age=0"}, True),
    # delta-seconds is numeric: any all-zero spelling is still zero, and
    # s-maxage=0 likewise declares a shared-cache entry already stale.
    ({"Cache-Control": "max-age=00"}, True),
    ({"Cache-Control": "max-age=000"}, True),
    ({"Cache-Control": "s-maxage=0"}, True),
    ({"Cache-Control": "s-maxage=00"}, True),
    ({"Cache-Control": "S-MAXAGE=000"}, True),
    ({"Cache-Control": 'max-age="00"'}, True),
    ({"Cache-Control": "max-age = 0"}, True),
    ({"Cache-Control": "max-age=60"}, False),
    ({"Cache-Control": "max-age=01"}, False),
    ({"Cache-Control": "s-maxage=60"}, False),
    ({"Cache-Control": "x-s-maxage=0"}, False),
    ({"Cache-Control": "max-age="}, False),
    ({"Cache-Control": "max-age=-0"}, False),
    ({"Cache-Control": "x-no-cache"}, False),
    ({"Cache-Control": "public"}, False),
    ({"X-Megacook-Cache": "bypass"}, True),
    ({"X-Megacook-Cache": "false"}, True),
    ({"X-Megacook-Cache": "on"}, False),
    (None, False),
])
def test_cache_opt_out_parsing(headers, expected):
    assert cache_opt_out({}, headers) is expected
