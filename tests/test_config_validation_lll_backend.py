"""
R89 (FLINT identification): ``identification.LLL_BACKEND`` is checked up front — a mistyped backend fails in
``config.configure`` and at the start of ``System.run``, not task by task inside the identification workers.
"""
import time

import pytest

from dreamer.configs import config, identification_config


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


@pytest.mark.parametrize("bad", ["FLINT", "Flint", "fplll", "", None, 1])
def test_configure_rejects_unknown_lll_backend(bad):
    """configure() raises at once, names the knob and the allowed backends, and keeps the old value."""
    before = identification_config.LLL_BACKEND
    with pytest.raises(ValueError) as err:
        config.configure(identification={"LLL_BACKEND": bad})
    msg = str(err.value)
    assert "identification.LLL_BACKEND" in msg and repr(bad) in msg and "'flint'" in msg and "'fpylll'" in msg
    assert identification_config.LLL_BACKEND == before


@pytest.mark.parametrize("good", ["flint", "fpylll"])
def test_configure_accepts_known_lll_backends(good, monkeypatch):
    """Both backends are accepted."""
    monkeypatch.setattr(identification_config, "LLL_BACKEND", identification_config.LLL_BACKEND)
    config.configure(identification={"LLL_BACKEND": good})
    assert identification_config.LLL_BACKEND == good


def test_system_run_fails_fast_on_unknown_lll_backend(tmp_path, monkeypatch):
    """A bad backend set directly on the section stops a real System.run before extraction (seconds, no rows)."""
    monkeypatch.setattr(identification_config, "LLL_BACKEND", "FLINT")
    assert "identification.LLL_BACKEND" in _tiny_system_run(tmp_path, monkeypatch)


def test_lattice_backends_match_the_config_choices():
    """The config's allowed values are the lattice module's backends (one source of truth)."""
    from dreamer.utils.identification.lattice import LLL_BACKENDS, DEFAULT_LLL_BACKEND
    from dreamer.configs.identification import LLL_BACKEND_CHOICES
    assert tuple(LLL_BACKEND_CHOICES) == tuple(LLL_BACKENDS)
    assert identification_config.__dataclass_fields__["LLL_BACKEND"].default == DEFAULT_LLL_BACKEND
