"""
R84 (tie cap) follow-up: ``search.MICRO_CLIMB_MAX_TIES`` must be an int >= 0 or None, checked up front
(``config.configure`` and the start of ``System.run``); a negative cap used to climb every tie silently.
"""
import time

import pytest

from dreamer.configs import config, search_config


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


@pytest.mark.parametrize("bad, hint", [(-1, ">= 0"), (-50, ">= 0"), (2.5, "int"), ("50", "int"), (True, "int")])
def test_configure_rejects_bad_tie_cap(bad, hint):
    """configure() raises at once, names the knob, the value and what is allowed, and keeps the old value."""
    before = search_config.MICRO_CLIMB_MAX_TIES
    with pytest.raises(ValueError) as err:
        config.configure(search={"MICRO_CLIMB_MAX_TIES": bad})
    msg = str(err.value)
    assert "search.MICRO_CLIMB_MAX_TIES" in msg and repr(bad) in msg and hint in msg
    assert search_config.MICRO_CLIMB_MAX_TIES == before


@pytest.mark.parametrize("good", [0, None, 1, 50])
def test_configure_accepts_good_tie_cap(good, monkeypatch):
    """0 / None (climb every tie) and positive caps are accepted unchanged."""
    monkeypatch.setattr(search_config, "MICRO_CLIMB_MAX_TIES", search_config.MICRO_CLIMB_MAX_TIES)
    config.configure(search={"MICRO_CLIMB_MAX_TIES": good})
    assert search_config.MICRO_CLIMB_MAX_TIES == good


def test_system_run_fails_fast_on_negative_tie_cap(tmp_path, monkeypatch):
    """A negative cap set directly on the section stops a real System.run before extraction (seconds, no rows)."""
    monkeypatch.setattr(search_config, "MICRO_CLIMB_MAX_TIES", -3)
    assert "search.MICRO_CLIMB_MAX_TIES" in _tiny_system_run(tmp_path, monkeypatch)
