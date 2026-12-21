"""R59: exact check of a walk's first step — is the start informative, frozen, or a pole?

A walk multiplies its step factors from the start on: type 2 multiplies ``M(n)``, type 1 multiplies ``M(n)^-T``.
At the start (``n = 0``) the factor is taken as its exact limit along the ray, up to a scalar (only the projective
class matters for p/q).  Its rank decides what the walk can read: rank ≥ 2 = informative; rank ≤ 1 = frozen
(every column proportional to one vector, a single rational point).

Cases measured 2026-12-16 (``context/investigations/record_search/pole_start/``):

* Marcovecchio's log 2 ray in 3F2(1/2), start (1,1,1;2,1), direction (7,5,6;2,1): ``M(0)`` is singular (rank 2).
  Type 2 reads it (δ 0.3875, log 2 to 20 digits at depth 20); type 1 is frozen (adj(W)^T rank 1).
* The same ray after RD's type-2 → type-1 conversion (adjoint 3F2(1/2), start (0,0,0,0,1), direction −d):
  ``M(0)`` has a pole in all 9 entries, but the limit of ``M^-T`` is finite with rank 2 — informative.
* 3F2(−1/3) with start (3/2, 0, 1/2, 1/3, 1/4) on the pole wall x1 = 0: direction (2, 1, 1, 1, 3) steps into the pole
  side (``M^-T(0)`` rank 1, frozen); (2, 0, 1, 1, 3) stays inside the wall (rank 3).
"""
import pytest
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq

from dreamer.utils.walk_start import start_factor_rank, start_rank

R = sp.Rational


def _tm(cmf, start, direction):
    axes = list(cmf.matrices.keys())
    return cmf.trajectory_matrix(Position(dict(zip(axes, map(sp.sympify, direction)))),
                                 Position(dict(zip(axes, map(sp.sympify, start)))))


@pytest.fixture(scope="module")
def marcovecchio():
    return _tm(pFq(3, 2, R(1, 2)), (1, 1, 1, 2, 1), (7, 5, 6, 2, 1))


def test_singular_start_is_informative_for_type_2(marcovecchio):
    assert start_factor_rank(marcovecchio, walk_type=2) == 2


def test_singular_start_is_frozen_for_type_1(marcovecchio):
    assert start_factor_rank(marcovecchio, walk_type=1) == 1


def test_pole_of_M_with_a_finite_rank_2_inverse_transpose_is_informative_for_type_1():
    tm = _tm(pFq(3, 2, R(1, 2)), (0, 0, 0, 0, 1), (-7, -5, -6, -2, -1))
    assert start_factor_rank(tm, walk_type=1) == 2


WALL = (R(3, 2), 0, R(1, 2), R(1, 3), R(1, 4))


def test_pole_side_of_a_wall_is_frozen_for_type_1():
    assert start_factor_rank(_tm(pFq(3, 2, R(-1, 3)), WALL, (2, 1, 1, 1, 3)), walk_type=1) == 1


def test_direction_inside_the_wall_keeps_full_rank():
    assert start_factor_rank(_tm(pFq(3, 2, R(-1, 3)), WALL, (2, 0, 1, 1, 3)), walk_type=1) == 3


def test_regular_interior_start_has_full_rank_for_both_types():
    tm = _tm(pFq(3, 2, R(-1, 3)), (R(5, 2), 3, R(3, 2), R(4, 3), R(5, 4)), (1, 1, 1, 1, 1))
    assert start_factor_rank(tm, walk_type=1) == 3
    assert start_factor_rank(tm, walk_type=2) == 3


def test_identically_singular_matrix_has_no_type_1_walk():
    """det M(n) ≡ 0: there is no inverse at any step — rank 0 (nothing to read)."""
    n = sp.Symbol("n")
    assert start_factor_rank(sp.Matrix([[n, 2 * n], [1, 2]]), walk_type=1) == 0


def test_constant_matrix_without_free_symbol():
    assert start_factor_rank(sp.Matrix([[1, 2], [3, 4]]), walk_type=1) == 2
    assert start_factor_rank(sp.Matrix([[1, 2], [2, 4]]), walk_type=2) == 1


def test_rank_one_start_without_a_bad_step_is_frozen():
    """A type-2 start whose finite first factor has rank 1 (no pole, so no bad step) is frozen: every product is
    M(0)·… = [[0, 1], [0, 1]]. start_rank must say so instead of returning the full size."""
    n = sp.Symbol("n")
    m = sp.Matrix([[n, 1], [0, 1]])
    product = sp.eye(2)
    for k in range(6):
        product *= m.subs(n, k)
    assert product == sp.Matrix([[0, 1], [0, 1]])
    assert start_rank(m, 2) == start_factor_rank(m, 2) == 1
