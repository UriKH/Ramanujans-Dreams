"""
Generic fail-fast validation of the configuration (``Configurable.validate`` / ``ConfigManager.validate``): a section's
check runs in ``config.configure`` (the bad value is rolled back) and again at the start of ``System.run``, before any
stage. The per-knob checks live in the tests of the PR that owns the knob (``test_config_validation_*.py``).
"""
from dataclasses import dataclass, field
from typing import cast

import pytest

from dreamer.configs import config
from dreamer.configs.configurable import (
    Configurable, require_choice, require_int, require_number, require_increasing_ints,
)
from dreamer.configs.logging import logging_config
from dreamer.system.system import System
from dreamer.utils.schemes.searcher_scheme import SearcherModScheme


@dataclass
class _Toy(Configurable):
    MODE: str = field(default="a", metadata={"description": "toy"})

    def validate(self) -> None:
        require_choice("toy", "MODE", self.MODE, ("a", "b"))


def test_base_validate_accepts_and_has_no_warnings():
    """Every built-in section accepts its defaults; the base class checks nothing."""
    assert all(isinstance(w, str) for w in config.validate())
    Configurable().validate()
    assert Configurable().config_warnings() == []


def test_require_choice_names_knob_value_and_allowed():
    """The message names the knob, the bad value and the allowed values."""
    with pytest.raises(ValueError) as e:
        _Toy(MODE="A").validate()
    msg = str(e.value)
    assert "toy.MODE" in msg and "'A'" in msg and "'a'" in msg and "'b'" in msg
    _Toy(MODE="b").validate()


@pytest.mark.parametrize("value, kw, ok", [
    (3, {}, True), (0, {"minimum": 0}, True), (-1, {"minimum": 0}, False), (None, {"allow_none": True}, True),
    (None, {}, False), (True, {}, False), (2.0, {}, False), ("3", {}, False), (1, {"minimum": 1}, True),
])
def test_require_int(value, kw, ok):
    """Ints only (no bool, float or str), with an optional minimum and an optional None."""
    if ok:
        require_int("s", "K", value, **kw)
    else:
        with pytest.raises(ValueError, match=r"s\.K"):
            require_int("s", "K", value, **kw)


@pytest.mark.parametrize("value, ok", [(0, True), (0.5, True), (3, True), (-0.1, False), ("1", False),
                                       (True, False), (None, False), (float("nan"), False)])
def test_require_number(value, ok):
    """Real numbers ≥ minimum (no bool, str, None or NaN)."""
    if ok:
        require_number("s", "X", value, minimum=0)
    else:
        with pytest.raises(ValueError, match=r"s\.X"):
            require_number("s", "X", value, minimum=0)


@pytest.mark.parametrize("value, ok", [((1000, 2000), True), ((5,), True), ([1, 2], True), ((), False),
                                       ((2000, 1000), False), ((1000, 1000), False), ((0, 10), False),
                                       ((1.5, 3), False), (1000, False), ("12", False)])
def test_require_increasing_ints(value, ok):
    """A non-empty, strictly increasing sequence of positive ints."""
    if ok:
        require_increasing_ints("s", "L", value)
    else:
        with pytest.raises(ValueError, match=r"s\.L"):
            require_increasing_ints("s", "L", value)


def test_configure_rolls_back_a_bad_value(monkeypatch):
    """configure() raises on a bad value of a section and leaves the section as it was."""
    toy = _Toy()
    monkeypatch.setattr(type(config), "toy", toy, raising=False)
    with pytest.raises(ValueError, match=r"toy\.MODE"):
        config.configure(toy={"MODE": "zzz"})
    assert toy.MODE == "a"
    config.configure(toy={"MODE": "b"})
    assert toy.MODE == "b"


def test_system_run_validates_before_any_stage(monkeypatch):
    """System.run raises on a bad value set directly on a section, before loading anything."""
    monkeypatch.setattr(logging_config, "GENERATE_LOGS", False)
    toy = _Toy(MODE="bad")
    monkeypatch.setattr(type(config), "toy", toy, raising=False)
    monkeypatch.setattr(type(config), "SECTION_ORDER", type(config).SECTION_ORDER + ("toy",))
    system = System(function_sources=[], extractor=None, analyzers=[],
                    searcher=cast(type[SearcherModScheme], object))

    def _reached(*_a, **_k):
        raise AssertionError("a stage ran before the configuration was checked")

    monkeypatch.setattr(system, "_System__validate_constants", _reached)
    with pytest.raises(ValueError, match=r"toy\.MODE"):
        system.run(constants=[])


def test_system_run_logs_section_warnings(monkeypatch):
    """Warnings of a section (config_warnings) are logged once at the start of System.run."""
    monkeypatch.setattr(logging_config, "GENERATE_LOGS", False)

    @dataclass
    class _Warn(Configurable):
        def config_warnings(self):
            return ["toy warning"]

    monkeypatch.setattr(type(config), "toy", _Warn(), raising=False)
    monkeypatch.setattr(type(config), "SECTION_ORDER", type(config).SECTION_ORDER + ("toy",))
    assert "toy warning" in config.validate()
    logged = []
    from dreamer.utils import logger as logger_mod
    real_log = logger_mod.Logger.log

    def _log(self, *a, **k):
        logged.append(str(getattr(self, "msg", getattr(self, "message", ""))))
        return real_log(self, *a, **k)

    monkeypatch.setattr(logger_mod.Logger, "log", _log)
    system = System(function_sources=[], extractor=None, analyzers=[],
                    searcher=cast(type[SearcherModScheme], object))

    class _Stop(Exception):
        pass

    def _stop(*_a, **_k):
        raise _Stop()

    monkeypatch.setattr(system, "_System__validate_constants", _stop)
    with pytest.raises(_Stop):
        system.run(constants=[])
    assert any("toy warning" in m for m in logged)


@pytest.mark.parametrize("value, kw, ok", [
    (0.5, {"above": 0, "below": 1}, True), (0, {"above": 0}, False), (1, {"below": 1}, False),
    (1e-9, {"above": 0}, True), (float("inf"), {"above": 0}, True), (float("inf"), {"above": 0, "finite": True}, False),
    (2, {"minimum": 0, "below": 3}, True), (-1, {"minimum": 0, "below": 3}, False),
])
def test_require_number_strict_bounds(value, kw, ok):
    """Optional strict bounds (``above`` < value < ``below``) and ``finite``, also named in the message."""
    if ok:
        require_number("s", "X", value, **kw)
    else:
        with pytest.raises(ValueError, match=r"s\.X"):
            require_number("s", "X", value, **kw)


def test_search_validate_checks_deep_rewalk():
    """``SearchConfig.validate`` (``config.configure``, ``System.run``) also rejects a bad ``DEEP_REWALK*`` value (R96)."""
    from dreamer.configs.search import SearchConfig
    cfg = SearchConfig()
    cfg.DEEP_REWALK_FINALISTS = 1
    with pytest.raises(ValueError, match="DEEP_REWALK_FINALISTS"):
        cfg.validate()
