"""
R85 (search depth): the depth knobs are checked up front — ``identification.REQUIRED_DIGITS_AT`` in {'delta', 'fit'},
``identification.REQUIRED_DIGITS`` an int > 0, ``identification.DEPTH_LADDER`` strictly increasing positive ints, and
the analysis overrides (``analysis.IDENTIFICATION_*``) None or valid. A bad value fails in ``config.configure`` and at
the start of ``System.run``, not task by task inside the identification workers.
"""
import time

import pytest

from dreamer.configs import config, identification_config, analysis_config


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


BAD_IDENTIFICATION = [
    ("REQUIRED_DIGITS_AT", "Delta", "'delta'"), ("REQUIRED_DIGITS_AT", "held_out", "'fit'"),
    ("REQUIRED_DIGITS_AT", None, "'delta'"),
    ("REQUIRED_DIGITS", 0, ">= 1"), ("REQUIRED_DIGITS", -5, ">= 1"), ("REQUIRED_DIGITS", 1000.0, "int"),
    ("REQUIRED_DIGITS", "1000", "int"), ("REQUIRED_DIGITS", None, "int"),
    ("DEPTH_LADDER", (1600, 800), "increasing"), ("DEPTH_LADDER", (800, 800), "increasing"),
    ("DEPTH_LADDER", (), "non-empty"), ("DEPTH_LADDER", (0, 800), "positive"), ("DEPTH_LADDER", 800, "tuple"),
    ("DEPTH_LADDER", (800.0, 1600), "ints"),
]


@pytest.mark.parametrize("knob, bad, hint", BAD_IDENTIFICATION)
def test_configure_rejects_bad_identification_depth_knobs(knob, bad, hint):
    """configure() raises at once, names the knob, the value and what is allowed, and keeps the old value."""
    before = getattr(identification_config, knob)
    with pytest.raises(ValueError) as err:
        config.configure(identification={knob: bad})
    msg = str(err.value)
    assert f"identification.{knob}" in msg and repr(bad) in msg and hint in msg
    assert getattr(identification_config, knob) == before


@pytest.mark.parametrize("knob, bad", [
    ("IDENTIFICATION_REQUIRED_DIGITS_AT", "FIT"), ("IDENTIFICATION_REQUIRED_DIGITS", 0),
    ("IDENTIFICATION_REQUIRED_DIGITS", -1), ("IDENTIFICATION_DEPTH_LADDER", (600, 300)),
    ("IDENTIFICATION_DEPTH_LADDER", ()),
])
def test_configure_rejects_bad_analysis_overrides(knob, bad):
    """The analysis overrides are None or valid; a bad one fails in configure(), not in the analysis stage."""
    before = getattr(analysis_config, knob)
    with pytest.raises(ValueError) as err:
        config.configure(analysis={knob: bad})
    assert f"analysis.{knob}" in str(err.value) and repr(bad) in str(err.value)
    assert getattr(analysis_config, knob) == before


@pytest.mark.parametrize("section, values", [
    ("identification", {"REQUIRED_DIGITS_AT": "fit"}), ("identification", {"REQUIRED_DIGITS_AT": "delta"}),
    ("identification", {"REQUIRED_DIGITS": 1}), ("identification", {"DEPTH_LADDER": (1000, 2000, 4000)}),
    ("identification", {"DEPTH_LADDER": [800]}),
    ("analysis", {"IDENTIFICATION_REQUIRED_DIGITS_AT": None, "IDENTIFICATION_REQUIRED_DIGITS": None,
                  "IDENTIFICATION_DEPTH_LADDER": None}),
    ("analysis", {"IDENTIFICATION_REQUIRED_DIGITS_AT": "fit", "IDENTIFICATION_REQUIRED_DIGITS": 600,
                  "IDENTIFICATION_DEPTH_LADDER": (480, 960)}),
])
def test_configure_accepts_good_depth_values(section, values, monkeypatch):
    """Good values (and None for the analysis overrides) are accepted unchanged."""
    cfg = getattr(config, section)
    for knob in values:
        monkeypatch.setattr(cfg, knob, getattr(cfg, knob))
    config.configure(**{section: values})
    assert all(getattr(cfg, k) == v for k, v in values.items())


@pytest.mark.parametrize("section, knob, bad", [
    ("identification", "REQUIRED_DIGITS_AT", "Delta"), ("identification", "DEPTH_LADDER", (1600, 800)),
    ("identification", "REQUIRED_DIGITS", 0), ("analysis", "IDENTIFICATION_REQUIRED_DIGITS_AT", "fits"),
])
def test_system_run_fails_fast_on_bad_depth_knob(section, knob, bad, tmp_path, monkeypatch):
    """A bad value set directly on the section stops a real System.run before extraction (seconds, no rows)."""
    monkeypatch.setattr(getattr(config, section), knob, bad)
    assert f"{section}.{knob}" in _tiny_system_run(tmp_path, monkeypatch)
