"""
R87 (SA 'target' schedule): the schedule knobs are checked up front by ``SearchConfig.validate`` (``config.configure``
rolls a bad value back; ``System.run`` checks again before any stage) instead of only inside a shard's SA run — or
not at all (a probability of 1 would divide by ln(1) = 0 in the temperature; a budget of -1 would end every run at
once). ``LEGACY_ANNEAL_SETTINGS`` and the defaults pass.
"""
import pytest

from dreamer.configs import config, search_config
from dreamer.configs.search import LEGACY_ANNEAL_SETTINGS

BAD = [
    ("ANNEAL_SCHEDULE", "exponential"), ("ANNEAL_SCHEDULE", "Target"),
    ("ANNEAL_SCALE_MODE", "triple"), ("ANNEAL_KICK_MODE", "jump"),
    ("ANNEAL_WALK_BUDGET", -1), ("ANNEAL_WALK_BUDGET", 1.5), ("ANNEAL_WALK_BUDGET", None),
    ("ANNEAL_BUDGET_STEPS", 0), ("ANNEAL_BUDGET_STEPS", "150"),
    ("ANNEAL_P0", 0), ("ANNEAL_P0", 1), ("ANNEAL_P0", 1.5), ("ANNEAL_P0", float("nan")), ("ANNEAL_P0", True),
    ("ANNEAL_P_END", 0.0), ("ANNEAL_P_END", 1.0), ("ANNEAL_P_END", -0.01),
    ("ANNEAL_P_POWER", 0), ("ANNEAL_P_POWER", -1), ("ANNEAL_P_POWER", float("inf")),
    ("ANNEAL_TEMP_WINDOW", 0), ("ANNEAL_TEMP_WINDOW", 2.0),
    ("ANNEAL_MAX_DOUBLINGS", -1), ("ANNEAL_KICKS", -1), ("ANNEAL_KICK_MOVES", -1),
    ("ANNEAL_KICK_LO", 0), ("ANNEAL_KICK_LO", -0.25),
    ("ANNEAL_KICK_SCALES", ()), ("ANNEAL_KICK_SCALES", (0, 1)), ("ANNEAL_KICK_SCALES", (1.5, 2)),
    ("ANNEAL_RESERVOIR_SIZE", -1), ("ANNEAL_RESERVOIR_SIZE", 2.0),
    ("ANNEAL_T0", 0), ("ANNEAL_T0", -1.0), ("ANNEAL_T0", float("nan")), ("ANNEAL_T0", float("inf")),
]


@pytest.mark.parametrize("knob, bad", BAD)
def test_configure_rejects_bad_schedule_knob(knob, bad):
    """configure() raises at once, names the knob and the value, and keeps the old value."""
    before = getattr(search_config, knob)
    with pytest.raises(ValueError) as err:
        config.configure(search={knob: bad})
    msg = str(err.value)
    assert f"search.{knob}" in msg and repr(bad) in msg
    assert getattr(search_config, knob) == before


@pytest.mark.parametrize("knob, good", [
    ("ANNEAL_SCHEDULE", "log"), ("ANNEAL_SCHEDULE", "linear"), ("ANNEAL_SCALE_MODE", "double"),
    ("ANNEAL_KICK_MODE", "scale"), ("ANNEAL_WALK_BUDGET", 0), ("ANNEAL_WALK_BUDGET", 2400),
    ("ANNEAL_BUDGET_STEPS", 200), ("ANNEAL_P0", 0.5), ("ANNEAL_P_END", 0.001), ("ANNEAL_P_POWER", 1),
    ("ANNEAL_TEMP_WINDOW", 1), ("ANNEAL_MAX_DOUBLINGS", 0), ("ANNEAL_KICKS", 0), ("ANNEAL_KICK_LO", 1.0),
    ("ANNEAL_KICK_SCALES", (1, 2)), ("ANNEAL_RESERVOIR_SIZE", 10),
])
def test_configure_accepts_good_schedule_knob(knob, good, monkeypatch):
    monkeypatch.setattr(search_config, knob, getattr(search_config, knob))
    config.configure(search={knob: good})
    assert getattr(search_config, knob) == good


def test_defaults_and_legacy_settings_pass(monkeypatch):
    """The defaults pass, and so does the one-call restore of the old schedule."""
    type(search_config)().validate()
    for knob in LEGACY_ANNEAL_SETTINGS:
        monkeypatch.setattr(search_config, knob, getattr(search_config, knob))
    config.configure(search=LEGACY_ANNEAL_SETTINGS)


def test_config_validate_catches_a_value_set_directly(monkeypatch):
    """A bad value set on the section directly (not through configure) fails ``config.validate()``, which
    ``System.run`` calls before any stage (tests/test_config_validation.py)."""
    monkeypatch.setattr(search_config, "ANNEAL_P0", 1.0)
    with pytest.raises(ValueError, match=r"search\.ANNEAL_P0"):
        config.validate()
