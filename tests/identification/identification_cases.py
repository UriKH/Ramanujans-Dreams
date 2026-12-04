"""Shared fixtures of the identification tests: real walk columns from ramanujantools.

Case A is the ₃F₂(½)/log 2 shard-5 trajectory of the δ investigation (start (1,−1,−1,−2,−2), direction
(1,0,−1,−3,−1), walk type 1): its column has a near-dependence 17 − 10·c1 + c2 → 0 (532 digits at depth 1000), so a
weak form holds ≈ 535 digits and the strong form (83,−862,115)/(120,−1248,168) ≈ 1814 digits
(`context/investigations/delta_issues/meeting_followup.md`).
"""
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

START_A = (1, -1, -1, -2, -2)
DIR_A = (1, 0, -1, -3, -1)
STRONG_A = ((83, -862, 115), (120, -1248, 168))
WEAK_A = ((13, -2, 0), (19, -3, 0))


def walk_column(start, direction, depth, cmf=None, walk_type=1):
    """
    The column RD identifies on (``_effective_walk_values``), as exact sympy rationals.
    :param start: Start point.
    :param direction: Trajectory direction.
    :param depth: Walk depth.
    :param cmf: ramanujantools CMF (default ₃F₂(½)).
    :param walk_type: RD's walk type (1 = W^{-T}).
    :return: List of sympy Rationals.
    """
    cmf = cmf or rt_pFq(3, 2, sp.Rational(1, 2))
    syms = list(cmf.matrices.keys())

    def pos(t):
        return Position(dict(zip(syms, map(sp.Rational, t))))

    h = TrajectoryAttributesHandler.from_cmf(cmf, pos(direction), pos(start), constant=sp.log(2), walk_type=walk_type)
    col, _ = h._effective_walk_values(depth)
    return [sp.Rational(c) for c in col]
