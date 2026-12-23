"""
R91 (async micro-climb) and R84 (tie cap): ``search.MICRO_CLIMB_SCHEDULE`` in {'async', 'rounds'} and
``search.MICRO_CLIMB_MAX_TIES`` an int >= 0 or None are checked up front — a bad value fails in ``config.configure``
and at the start of ``System.run``, not after every shard's whole SA (the schedule) and not as a silent "climb every
tie" (a negative cap).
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


@pytest.mark.parametrize("knob, bad, hint", [
    ("MICRO_CLIMB_SCHEDULE", "Async", "'async'"), ("MICRO_CLIMB_SCHEDULE", "round", "'rounds'"),
    ("MICRO_CLIMB_SCHEDULE", None, "'async'"), ("MICRO_CLIMB_SCHEDULE", "", "'rounds'"),
    ("MICRO_CLIMB_MAX_TIES", -1, ">= 0"), ("MICRO_CLIMB_MAX_TIES", 2.5, "int"),
    ("MICRO_CLIMB_MAX_TIES", "50", "int"), ("MICRO_CLIMB_MAX_TIES", True, "int"),
])
def test_configure_rejects_bad_micro_climb_knobs(knob, bad, hint):
    """configure() raises at once, names the knob, the value and what is allowed, and keeps the old value."""
    before = getattr(search_config, knob)
    with pytest.raises(ValueError) as err:
        config.configure(search={knob: bad})
    msg = str(err.value)
    assert f"search.{knob}" in msg and repr(bad) in msg and hint in msg
    assert getattr(search_config, knob) == before


@pytest.mark.parametrize("knob, good", [
    ("MICRO_CLIMB_SCHEDULE", "async"), ("MICRO_CLIMB_SCHEDULE", "rounds"),
    ("MICRO_CLIMB_MAX_TIES", 0), ("MICRO_CLIMB_MAX_TIES", None), ("MICRO_CLIMB_MAX_TIES", 1),
    ("MICRO_CLIMB_MAX_TIES", 50),
])
def test_configure_accepts_good_micro_climb_knobs(knob, good, monkeypatch):
    """Good values are accepted unchanged."""
    monkeypatch.setattr(search_config, knob, getattr(search_config, knob))
    config.configure(search={knob: good})
    assert getattr(search_config, knob) == good


@pytest.mark.parametrize("knob, bad", [("MICRO_CLIMB_SCHEDULE", "Async"), ("MICRO_CLIMB_MAX_TIES", -3)])
def test_system_run_fails_fast_on_bad_micro_climb_knob(knob, bad, tmp_path, monkeypatch):
    """A bad value set directly on the section stops a real System.run before extraction (seconds, no rows)."""
    monkeypatch.setattr(search_config, knob, bad)
    assert f"search.{knob}" in _tiny_system_run(tmp_path, monkeypatch)


def test_schedule_choices_and_fallback_match_the_config():
    """The micro-climb's schedules are the config's choices, and its fallback is the config default ('async')."""
    from dreamer.configs.search import MICRO_CLIMB_SCHEDULE_CHOICES
    from dreamer.search.methods.flatland import discrete_local_max as dlm
    assert tuple(dlm.MICRO_CLIMB_SCHEDULES) == tuple(MICRO_CLIMB_SCHEDULE_CHOICES)
    default = search_config.__dataclass_fields__["MICRO_CLIMB_SCHEDULE"].default
    assert dlm.DEFAULT_MICRO_CLIMB_SCHEDULE == default == "async"
