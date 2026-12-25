"""
R23 (elastic cores): ``system.POOL_BORROW_INTERVAL_S`` / ``system.POOL_BORROW_IDLE_S`` are numbers >= 0, checked up
front (``config.configure`` and the start of ``System.run``) instead of inside the pool's ``get()`` in a shard; and
``search.ANNEAL_ELASTIC_CORES=True`` with ``system.POOL_START_METHOD='fork'`` (where pools cannot add workers, so
elastic cores do nothing) gives a warning at the start of the run.
"""
import time

import pytest

from dreamer.configs import config, sys_config, search_config


def _tiny_system_run(tmp_path, monkeypatch):
    """A real System (2F1(-1) log 2, extraction -> analysis -> SA) whose run must stop at the settings check."""
    from dreamer import System, analysis, search, extraction, log
    from dreamer.loading import pFq
    from dreamer.configs import sys_config, logging_config, monitor_config
    monkeypatch.setattr(logging_config, "GENERATE_LOGS", False)
    for knob in ("EXPORT_SEARCH_RESULTS", "EXPORT_CMFS", "EXPORT_ANALYSIS_PRIORITIES"):
        monkeypatch.setattr(sys_config, knob, str(tmp_path / knob))
    monkeypatch.setattr(monitor_config, "RUN_DIR", str(tmp_path / "runs"))
    t0 = time.time()
    with pytest.raises(ValueError) as err:
        System(function_sources=[pFq(log(2), 2, 1, -1)],
               extractor=extraction.extractor.ShardExtractorMod,
               analyzers=[analysis.AnalyzerModV1],
               searcher=search.SimulatedAnnealingMod).run(constants=[log(2)])
    assert time.time() - t0 < 10
    assert not any((tmp_path / k).exists() for k in ("EXPORT_SEARCH_RESULTS", "EXPORT_CMFS",
                                                      "EXPORT_ANALYSIS_PRIORITIES", "runs"))
    return str(err.value)


@pytest.mark.parametrize("knob", ["POOL_BORROW_INTERVAL_S", "POOL_BORROW_IDLE_S"])
@pytest.mark.parametrize("bad", [-1, -0.5, "2", None, True, float("nan")])
def test_configure_rejects_bad_borrow_timing(knob, bad):
    """configure() raises at once, names the knob, the value and what is allowed, and keeps the old value."""
    before = getattr(sys_config, knob)
    with pytest.raises(ValueError) as err:
        config.configure(system={knob: bad})
    msg = str(err.value)
    assert f"system.{knob}" in msg and repr(bad) in msg and ">= 0" in msg
    assert getattr(sys_config, knob) == before


@pytest.mark.parametrize("knob", ["POOL_BORROW_INTERVAL_S", "POOL_BORROW_IDLE_S"])
@pytest.mark.parametrize("good", [0, 0.0, 0.25, 2, 10.0])
def test_configure_accepts_good_borrow_timing(knob, good, monkeypatch):
    """Numbers >= 0 (0 included) are accepted unchanged."""
    monkeypatch.setattr(sys_config, knob, getattr(sys_config, knob))
    config.configure(system={knob: good})
    assert getattr(sys_config, knob) == good


@pytest.mark.parametrize("knob", ["POOL_BORROW_INTERVAL_S", "POOL_BORROW_IDLE_S"])
def test_system_run_fails_fast_on_bad_borrow_timing(knob, tmp_path, monkeypatch):
    """A bad value set directly on the section stops a real System.run before extraction (seconds, no rows)."""
    monkeypatch.setattr(sys_config, knob, -1)
    assert f"system.{knob}" in _tiny_system_run(tmp_path, monkeypatch)


@pytest.mark.parametrize("method, elastic, warned", [
    ("fork", True, True), ("FORK", True, True), ("fork", False, False), ("auto", True, False),
    ("spawn", True, False), ("forkserver", True, False),
])
def test_elastic_with_fork_warns(method, elastic, warned, monkeypatch):
    """Elastic cores under the 'fork' start method (no workers added mid-run) are reported, not silently idle."""
    monkeypatch.setattr(sys_config, "POOL_START_METHOD", method)
    monkeypatch.setattr(search_config, "ANNEAL_ELASTIC_CORES", elastic)
    warnings = config.validate()
    hit = [w for w in warnings if "ANNEAL_ELASTIC_CORES" in w and "POOL_START_METHOD" in w]
    assert bool(hit) == warned
