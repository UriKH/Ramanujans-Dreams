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


def test_marcovecchio_singular_start_type_2_informative_type_1_frozen(marcovecchio):
    """M(0) singular: type 2 reads rank 2 (informative), type 1 reads rank 1 (frozen)."""
    assert start_factor_rank(marcovecchio, walk_type=2) == 2
    assert start_factor_rank(marcovecchio, walk_type=1) == 1


def test_pole_of_M_with_a_finite_rank_2_inverse_transpose_is_informative_for_type_1():
    """The converted ray starts on a pole of M, but the limit of M^-T has rank 2: informative."""
    tm = _tm(pFq(3, 2, R(1, 2)), (0, 0, 0, 0, 1), (-7, -5, -6, -2, -1))
    assert start_factor_rank(tm, walk_type=1) == 2


WALL = (R(3, 2), 0, R(1, 2), R(1, 3), R(1, 4))


def test_wall_start_rank_depends_on_the_direction():
    """On the wall x1 = 0: stepping into the pole side is frozen (rank 1), staying inside the wall keeps rank 3."""
    assert start_factor_rank(_tm(pFq(3, 2, R(-1, 3)), WALL, (2, 1, 1, 1, 3)), walk_type=1) == 1
    assert start_factor_rank(_tm(pFq(3, 2, R(-1, 3)), WALL, (2, 0, 1, 1, 3)), walk_type=1) == 3


def test_regular_interior_start_has_full_rank_for_both_types():
    """A regular interior start has full rank 3 for both walk types."""
    tm = _tm(pFq(3, 2, R(-1, 3)), (R(5, 2), 3, R(3, 2), R(4, 3), R(5, 4)), (1, 1, 1, 1, 1))
    assert start_factor_rank(tm, walk_type=1) == 3
    assert start_factor_rank(tm, walk_type=2) == 3


def test_degenerate_matrices():
    """det M(n) ≡ 0 has no type-1 walk (rank 0); a constant matrix is ranked as it is."""
    n = sp.Symbol("n")
    assert start_factor_rank(sp.Matrix([[n, 2 * n], [1, 2]]), walk_type=1) == 0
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


def test_prefix_whose_leading_terms_cancel_is_undecided():
    """Type 2, M(n) = [[1, n], [1/(n−1), n]]: the leading terms of M(0) and M(1) multiply to the zero matrix, while
    the exact product M(ε)M(1+ε) → [[2, 1], [0, −1]] has rank 2.  The product of leading terms cannot see past the
    cancellation, so RD must say "can't tell" (PrefixUndecided), never "frozen" (rank 0) (BEHAVIOR_BUGS #8; the exact
    product is too slow on real CMFs, user 2026-12-22: report "can't tell" instead)."""
    from dreamer.utils.walk_start import PrefixUndecided, walk_prefix
    n = sp.Symbol("n")
    m = sp.Matrix([[1, n], [1 / (n - 1), n]])
    with pytest.raises(PrefixUndecided):
        walk_prefix(m, 2)
    with pytest.raises(PrefixUndecided):
        start_rank(m, 2)                     # the start check then reports nothing / "could not finish"


def test_singular_type_1_walk_is_detected_by_exception_type(monkeypatch):
    """det M(n) ≡ 0 raises the specific ``SingularWalk`` (a ValueError) and start_rank maps that type — not the
    message text — to rank 0; another ValueError whose text happens to contain "≡ 0" is not mistaken for it."""
    from dreamer.utils import walk_start
    n = sp.Symbol("n")
    m = sp.Matrix([[n, 2 * n], [1, 2]])
    with pytest.raises(walk_start.SingularWalk):
        walk_start.walk_prefix(m, 1)
    assert start_rank(m, 1) == 0

    def _other(*_a, **_k):
        raise ValueError("entry x ≡ 0 is not a polynomial")
    monkeypatch.setattr(walk_start, "_walk_prefix_of", _other)
    with pytest.raises(ValueError, match="not a polynomial"):
        start_rank(m, 1)


def test_start_rank_without_bad_steps_skips_the_symbolic_inverse_and_parses_once(monkeypatch):
    """Without a bad step a type-1 start has M(0) finite with det M(0) ≠ 0, so M(0)^-T has full rank: start_rank must
    not build the symbolic M^-T (49–73 s on a ζ(5) 6F5 seed, R75 regression), and it parses the matrix only once."""
    import dreamer.utils.walk_start as ws
    tm = _tm(pFq(3, 2, R(-1, 3)), (R(5, 2), 3, R(3, 2), R(4, 3), R(5, 4)), (1, 1, 1, 1, 1))
    calls = {"inverse": 0, "entries": 0}
    real_inverse, real_entries = ws._inverse_transpose, ws._entries

    def inverse(*a, **k):
        calls["inverse"] += 1
        return real_inverse(*a, **k)

    def entries(*a, **k):
        calls["entries"] += 1
        return real_entries(*a, **k)

    monkeypatch.setattr(ws, "_inverse_transpose", inverse)
    monkeypatch.setattr(ws, "_entries", entries)
    assert start_rank(tm, 1) == 3
    assert calls == {"inverse": 0, "entries": 1}
    calls.update(inverse=0, entries=0)
    assert start_rank(tm, 2) == 3
    assert calls == {"inverse": 0, "entries": 1}
