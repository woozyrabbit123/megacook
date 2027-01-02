"""Pool sizing/timeout/journal bounds for the opencode worker pool.

``max_concurrency``, ``job_timeout_seconds`` and ``events_max_bytes`` were
the last pool quantities taken from config with a bare ``int()``/``float()``:
a valid config could set a job timeout of ~9e18 s (a hung worker then holds
its claimed job and pool slot effectively forever, and recovery will not
reclaim it while the owner is alive) or an events journal cap of exabytes
(rotation never fires, disk fills).  Direct construction was worse:
negative/NaN/inf/string values crashed the pool or disabled the bound.
The CLI already caps ``--timeout`` at one week for exactly this reason.
"""

import copy
import math
import tomllib

import pytest

from megacook.config import DEFAULT_TEMPLATE, ConfigError, validate
from megacook.opencode_workers import EVENT_LOG_MAX_BYTES, WorkerPool, _EventJournal

WEEK = 7 * 24 * 3600
MAX_EVENTS = 64 * 1024 * 1024


def make_pool(tmp_path, **oc):
    cfg = {"server": {"state_dir": str(tmp_path / "state")},
           "opencode_workers": dict(oc)}
    return WorkerPool(cfg, None, runner=lambda *a, **k: None,
                      discover=lambda b: ["big-pickle"],
                      sleep=lambda s: None, clock=lambda: 1000.0)


@pytest.mark.parametrize("oc", [
    {"max_concurrency": 10 ** 9, "job_timeout_seconds": 10 ** 18,
     "events_max_bytes": 10 ** 18},
    {"max_concurrency": -4, "job_timeout_seconds": math.inf,
     "events_max_bytes": -1},
    {"max_concurrency": "many", "job_timeout_seconds": math.nan,
     "events_max_bytes": "lots"},
    {"max_concurrency": True, "job_timeout_seconds": -30,
     "events_max_bytes": True},
])
def test_pool_quantities_are_finite_and_bounded(tmp_path, oc):
    pool = make_pool(tmp_path, **oc)
    assert 1 <= pool.max_concurrency <= 64
    assert math.isfinite(pool.job_timeout) and 0 < pool.job_timeout <= WEEK
    assert 1024 <= pool.events_max_bytes <= MAX_EVENTS


def test_pool_quantities_within_bounds_are_honoured(tmp_path):
    pool = make_pool(tmp_path, max_concurrency=3, job_timeout_seconds=60,
                     events_max_bytes=2048)
    assert pool.max_concurrency == 3
    assert pool.job_timeout == 60.0
    assert pool.events_max_bytes == 2048


def test_pool_defaults_unchanged(tmp_path):
    pool = make_pool(tmp_path)
    assert pool.max_concurrency == 8
    assert pool.job_timeout == 900.0
    assert pool.events_max_bytes == EVENT_LOG_MAX_BYTES


@pytest.mark.parametrize("bad", [-1, 0, 10 ** 18, "lots", True])
def test_event_journal_cap_is_bounded(tmp_path, bad):
    journal = _EventJournal(tmp_path / "events.log", bad)
    try:
        assert 1 <= journal.max_bytes <= MAX_EVENTS
    finally:
        journal.close()


def _cfg_with(**ow):
    cfg = tomllib.loads(DEFAULT_TEMPLATE.read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("opencode_workers", {}).update(ow)
    return cfg


@pytest.mark.parametrize("ow", [
    {"job_timeout_seconds": WEEK + 1},
    {"job_timeout_seconds": 10 ** 18},
    {"events_max_bytes": MAX_EVENTS + 1},
    {"events_max_bytes": 10 ** 18},
])
def test_config_rejects_unbounded_pool_quantities(ow):
    with pytest.raises(ConfigError):
        validate(_cfg_with(**ow))


def test_config_accepts_bounds_at_the_ceiling():
    cfg = validate(_cfg_with(job_timeout_seconds=WEEK,
                             events_max_bytes=MAX_EVENTS,
                             max_concurrency=64))
    assert cfg["opencode_workers"]["job_timeout_seconds"] == WEEK
