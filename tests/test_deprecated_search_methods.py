"""Small-angle search and gradient ascent are deprecated (paper finalization, user 2026-12-21: "Ignore for now unless
a fix is trivial. Mark as deprecated if no fast fix is feasible."; BEHAVIOR_BUGS #10, #11).

Known defects, kept for the record: small angle moves to a worse neighbour without a tabu list (oscillates) and
ignores the length cap; gradient ascent's doubling rung re-evaluates the same ray, its kick is not orthogonal, and the
forward difference divides by the nominal step.  SA (default), SPSA and the GA are the supported methods.
"""
import pytest

from dreamer.search.searchers.gradient_ascent_mod import GradientAscentMod
from dreamer.search.searchers.small_angle_mod import SmallAngleSearchMod


@pytest.mark.parametrize("mod", [SmallAngleSearchMod, GradientAscentMod])
def test_deprecated_search_modules_warn(mod):
    with pytest.warns(DeprecationWarning, match="deprecated"):
        mod({})
