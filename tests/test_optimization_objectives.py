"""Tests for the optimization-objective registry (optimization_objectives)."""
import pytest

from dreamer.utils.storage.optimization_objectives import (
    OBJECTIVES,
    Objective,
    get_objective,
    is_valid_objective,
    objective_display_label,
    objective_metric_attribute,
    record_raw_value,
    score_record,
    signed_score,
)


def test_registry():
    """δ and convergence_rate are registered maximised objectives (the default is valid); unknown names raise."""
    from dreamer.configs.system import sys_config
    for name in ("delta", "convergence_rate"):
        assert is_valid_objective(name)
        assert get_objective(name).direction == "max"
    assert is_valid_objective(sys_config.OPTIMIZATION_OBJECTIVE)
    assert not is_valid_objective("not_an_objective")
    with pytest.raises(KeyError, match="Unknown optimization objective"):
        get_objective("not_an_objective")


def test_metric_attribute_and_label():
    """δ is a core column (no extra metric to compute, label δ); other objectives are their own column."""
    assert objective_metric_attribute("delta") is None
    assert objective_metric_attribute("convergence_rate") == "convergence_rate"
    assert objective_display_label("delta") == "δ"
    assert objective_display_label("convergence_rate") == "convergence_rate"


@pytest.fixture
def min_objective():
    """A temporary minimised objective."""
    OBJECTIVES["_tmp_min"] = Objective("_tmp_min", "min")
    yield "_tmp_min"
    del OBJECTIVES["_tmp_min"]


def test_signed_score(min_objective):
    """Scores of a max objective pass through, of a min objective are negated; None propagates."""
    assert signed_score("delta", 1.5) == 1.5
    assert signed_score("delta", None) is None
    assert signed_score(min_objective, 3.0) == -3.0


def test_score_record():
    """A flat row is scored from its δ / metric column; a missing column means "recompute" (None); a present but
    non-finite value is the worst score."""
    assert score_record({"delta": 0.5, "identified": True}, "delta") == (0.5, True)
    assert score_record({"convergence_rate": 0.4, "identified": True}, "convergence_rate") == (0.4, True)
    assert score_record({"delta": 0.1, "identified": True}, "convergence_rate") is None
    assert score_record({"convergence_rate": None, "identified": False}, "convergence_rate") == (float("-inf"), False)
    assert score_record({"delta": float("-inf"), "identified": False}, "delta") == (float("-inf"), False)


def test_min_objective_record_and_raw_value(min_objective):
    """A min objective's record score is negated; ``record_raw_value`` returns the stored value or None."""
    assert score_record({min_objective: 2.0, "identified": True}, min_objective) == (-2.0, True)
    assert record_raw_value({"convergence_rate": 0.4}, "convergence_rate") == 0.4
    assert record_raw_value({}, "convergence_rate") is None
    assert record_raw_value({"convergence_rate": None}, "convergence_rate") is None
