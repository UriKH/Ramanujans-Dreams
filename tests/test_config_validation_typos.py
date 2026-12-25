"""
Audit R102 #10: a mistyped setting fails at once instead of being ignored. ``config.configure`` rejects an unknown
section or field name (with close names as a hint), and ``system.REUSE_POLICY`` plus the result-changing
identification knobs ``ENGINE``, ``RANKING``, ``EIGEN``, ``MODULAR_LCM_FACTORS`` and ``DELTA_DEPTH_FACTOR`` are checked
up front (``configure`` and the start of ``System.run``), not inside the shards.
"""
import ast
import inspect
import time

import pytest

from dreamer.configs import config, identification_config, sys_config


# --- unknown names --------------------------------------------------------------------------------------------------

def test_configure_rejects_unknown_field_and_suggests_the_close_name():
    """A misspelled knob raises, names it, suggests the real one, and changes nothing."""
    before = identification_config.COMMON_FACTOR_SEARCH
    with pytest.raises(ValueError) as err:
        config.configure(identification={"COMMON_FACTOR_SERACH": "off"})
    msg = str(err.value)
    assert "identification.COMMON_FACTOR_SERACH" in msg and "COMMON_FACTOR_SEARCH" in msg.replace(
        "COMMON_FACTOR_SERACH", "")
    assert identification_config.COMMON_FACTOR_SEARCH == before
    assert not hasattr(identification_config, "COMMON_FACTOR_SERACH")


def test_configure_rejects_unknown_field_before_changing_anything(monkeypatch):
    """A typo anywhere in the call leaves every section, also the ones named before it, unchanged."""
    monkeypatch.setattr(sys_config, "REUSE_POLICY", "strict")
    with pytest.raises(ValueError, match=r"search\.DEEP_REWAK"):
        config.configure(system={"REUSE_POLICY": "keep"}, search={"DEEP_REWAK": True})
    assert sys_config.REUSE_POLICY == "strict"
    assert not hasattr(config.search, "DEEP_REWAK")


def test_configure_rejects_unknown_section_and_suggests_the_close_name():
    """A misspelled section raises (it was only logged before) and suggests the real section."""
    before = identification_config.LLL_BACKEND
    with pytest.raises(ValueError) as err:
        config.configure(identifcation={"LLL_BACKEND": "flint"})
    msg = str(err.value)
    assert "identifcation" in msg and "identification" in msg.replace("identifcation", "")
    assert identification_config.LLL_BACKEND == before


@pytest.mark.parametrize("name", ["validate", "configure", "SECTION_ORDER", "_hidden"])
def test_configure_rejects_names_that_are_not_sections(name):
    """Methods and other attributes of the manager are not sections."""
    with pytest.raises(ValueError, match="section"):
        config.configure(**{name: {}})


def test_worker_replay_of_every_exported_field_is_accepted():
    """Pool workers replay ``export_configurations()`` through configure: every exported name is a field."""
    config.configure(**config.export_configurations())


# --- REUSE_POLICY ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["recomputed", "strict ", "", None, 1])
def test_configure_rejects_bad_reuse_policy(bad, monkeypatch):
    """REUSE_POLICY outside 'strict' / 'keep' / 'recompute' fails in configure and keeps the old value."""
    monkeypatch.setattr(sys_config, "REUSE_POLICY", "strict")
    with pytest.raises(ValueError) as err:
        config.configure(system={"REUSE_POLICY": bad})
    msg = str(err.value)
    assert "system.REUSE_POLICY" in msg and "'recompute'" in msg
    assert sys_config.REUSE_POLICY == "strict"


@pytest.mark.parametrize("good", ["strict", "keep", "recompute", "Recompute"])
def test_configure_accepts_reuse_policies(good, monkeypatch):
    """The three policies are accepted; like the consumer (``reuse_policy``), case does not matter."""
    monkeypatch.setattr(sys_config, "REUSE_POLICY", "strict")
    config.configure(system={"REUSE_POLICY": good})
    assert sys_config.REUSE_POLICY == good


def test_reuse_policy_choices_are_the_consumers():
    """The config's allowed policies are the fingerprint module's (one source of truth)."""
    from dreamer.configs.system import REUSE_POLICY_CHOICES
    from dreamer.utils.storage.attribute_fingerprints import REUSE_POLICIES
    assert REUSE_POLICIES is REUSE_POLICY_CHOICES


def test_system_run_fails_fast_on_bad_reuse_policy(tmp_path, monkeypatch):
    """A REUSE_POLICY typo set directly on the section stops a real System.run before extraction (it used to fail
    every shard at planning and exit 0)."""
    from dreamer import System, analysis, search, extraction, log
    from dreamer.loading import pFq
    from dreamer.configs import logging_config, monitor_config
    monkeypatch.setattr(logging_config, "GENERATE_LOGS", False)
    for knob in ("EXPORT_SEARCH_RESULTS", "EXPORT_CMFS", "EXPORT_ANALYSIS_PRIORITIES"):
        monkeypatch.setattr(sys_config, knob, str(tmp_path / knob))
    monkeypatch.setattr(monitor_config, "RUN_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(sys_config, "REUSE_POLICY", "recomputed")
    t0 = time.time()
    with pytest.raises(ValueError, match=r"system\.REUSE_POLICY"):
        System(function_sources=[pFq(log(2), 2, 1, -1)],
               extractor=extraction.extractor.ShardExtractorMod,
               analyzers=[analysis.AnalyzerModV1],
               searcher=search.SimulatedAnnealingMod).run(constants=[log(2)])
    assert time.time() - t0 < 10
    assert not any((tmp_path / k).exists() for k in ("EXPORT_SEARCH_RESULTS", "EXPORT_CMFS",
                                                      "EXPORT_ANALYSIS_PRIORITIES", "runs"))


# --- identification knobs -------------------------------------------------------------------------------------------

_BAD = [
    ("ENGINE", "lll "), ("ENGINE", "LLL"), ("ENGINE", "pslq"), ("ENGINE", None),
    ("RANKING", "levels"), ("RANKING", "Level"), ("RANKING", ""),
    ("EIGEN", "on"), ("EIGEN", True), ("EIGEN", "Auto"),
    ("MODULAR_LCM_FACTORS", "1,2"), ("MODULAR_LCM_FACTORS", 2), ("MODULAR_LCM_FACTORS", (0,)),
    ("MODULAR_LCM_FACTORS", (1.5,)), ("MODULAR_LCM_FACTORS", (True,)), ("MODULAR_LCM_FACTORS", (-1, 2)),
    ("DELTA_DEPTH_FACTOR", 0), ("DELTA_DEPTH_FACTOR", 1), ("DELTA_DEPTH_FACTOR", 0.8),
    ("DELTA_DEPTH_FACTOR", -1.25), ("DELTA_DEPTH_FACTOR", float("nan")), ("DELTA_DEPTH_FACTOR", "1.25"),
    ("DELTA_DEPTH_FACTOR", True),
]

_GOOD = [
    ("ENGINE", "lll"), ("ENGINE", "lirec"),
    ("RANKING", "level"), ("RANKING", "excess"), ("RANKING", "digits"), ("RANKING", "held_out_digits"),
    ("RANKING", "delta"),
    ("EIGEN", "auto"), ("EIGEN", "off"), ("EIGEN", "force"),
    ("MODULAR_LCM_FACTORS", ()), ("MODULAR_LCM_FACTORS", (1, 2)), ("MODULAR_LCM_FACTORS", [1, 2]),
    ("DELTA_DEPTH_FACTOR", 1.25), ("DELTA_DEPTH_FACTOR", 2), ("DELTA_DEPTH_FACTOR", 1.5),
]


@pytest.mark.parametrize("knob, bad", _BAD)
def test_configure_rejects_bad_identification_knob(knob, bad):
    """A bad value fails in configure, names the knob and the value, and keeps the old value."""
    before = getattr(identification_config, knob)
    with pytest.raises(ValueError) as err:
        config.configure(identification={knob: bad})
    assert f"identification.{knob}" in str(err.value)
    assert getattr(identification_config, knob) == before


@pytest.mark.parametrize("knob, good", _GOOD)
def test_configure_accepts_identification_knob(knob, good, monkeypatch):
    """Every value the consumers accept is accepted."""
    monkeypatch.setattr(identification_config, knob, getattr(identification_config, knob))
    config.configure(identification={knob: good})
    assert getattr(identification_config, knob) == good


def test_identification_choices_are_the_consumers():
    """The config's allowed engines / rankings / eigen modes are the ones the pipeline and the eigen attribute use."""
    from dreamer.configs import identification as ic
    from dreamer.utils.identification import pipeline
    from dreamer.utils.storage import trajectory_attributes
    assert pipeline.ENGINES is ic.ENGINE_CHOICES and set(ic.ENGINE_CHOICES) == {"lll", "lirec"}
    assert pipeline.RANKINGS is ic.RANKING_CHOICES
    assert set(ic.RANKING_CHOICES) == {"level", "excess", "digits", "held_out_digits", "delta"}
    assert set(ic.EIGEN_CHOICES) == {"auto", "off", "force"}
    assert "EIGEN_CHOICES" in inspect.getsource(trajectory_attributes)


# --- merge hazard ---------------------------------------------------------------------------------------------------

def test_every_section_class_defines_validate_once():
    """A merge that leaves two ``validate`` methods in one section silently drops the first one's checks."""
    import dreamer.configs as pkg
    import pathlib
    for path in pathlib.Path(pkg.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ClassDef):
                names = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
                assert names.count("validate") <= 1, f"{path.name}:{node.name} defines validate twice"
