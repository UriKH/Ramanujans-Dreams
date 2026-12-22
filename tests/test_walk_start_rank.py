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
    not compute M^-T at all (49–73 s on a ζ(5) 6F5 seed, R75 regression), and it parses the matrix only once."""
    import dreamer.utils.walk_start as ws
    tm = _tm(pFq(3, 2, R(-1, 3)), (R(5, 2), 3, R(3, 2), R(4, 3), R(5, 4)), (1, 1, 1, 1, 1))
    calls = {"inverse": 0, "entries": 0}
    real_inverse, real_entries = ws._leading_inverse_transpose, ws._entries

    def inverse(*a, **k):
        calls["inverse"] += 1
        return real_inverse(*a, **k)

    def entries(*a, **k):
        calls["entries"] += 1
        return real_entries(*a, **k)

    monkeypatch.setattr(ws, "_leading_inverse_transpose", inverse)
    monkeypatch.setattr(ws, "_entries", entries)
    assert start_rank(tm, 1) == 3
    assert calls == {"inverse": 0, "entries": 1}
    calls.update(inverse=0, entries=0)
    assert start_rank(tm, 2) == 3
    assert calls == {"inverse": 0, "entries": 1}


# ---------------------------------------------------------------------------
# R75: the leading term of M^-T from fmpq_mat (Laurent inversion), checked against the symbolic reference
# ---------------------------------------------------------------------------

def _ref_inverse_transpose(a, size):
    """The former implementation (Gauss–Jordan over rational functions), kept here as the reference."""
    from dreamer.utils.walk_start import _ONE, _ZERO, _add, _inv, _mul, _neg
    a = [row[:] + [(_ONE if i == j else _ZERO, _ONE) for j in range(size)] for i, row in enumerate(a)]
    for col in range(size):
        pivot = next((r for r in range(col, size) if a[r][col][0] != 0), None)
        if pivot is None:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        scale = _inv(a[col][col])
        a[col] = [_mul(e, scale) for e in a[col]]
        for r in range(size):
            if r != col and a[r][col][0] != 0:
                f = _neg(a[r][col])
                a[r] = [_add(e, _mul(f, p)) for e, p in zip(a[r], a[col])]
    inv = [row[size:] for row in a]
    return [[inv[j][i] for j in range(size)] for i in range(size)]


def _ref_det(a, size):
    """The former determinant (Gaussian elimination over rational functions), kept here as the reference."""
    from dreamer.utils.walk_start import _ONE, _ZERO, _add, _inv, _mul, _neg
    a = [row[:] for row in a]
    det = (_ONE, _ONE)
    for col in range(size):
        pivot = next((r for r in range(col, size) if a[r][col][0] != 0), None)
        if pivot is None:
            return _ZERO, _ONE
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            det = _neg(det)
        det = _mul(det, a[col][col])
        inv = _inv(a[col][col])
        for r in range(col + 1, size):
            if a[r][col][0] != 0:
                f = _neg(_mul(a[r][col], inv))
                a[r] = [_add(e, _mul(f, p)) for e, p in zip(a[r], a[col])]
    return det


def _ref_entries(traj_matrix):
    """The former parser (sympy ``together`` / ``fraction`` / ``Poly`` per entry): reduced entries and raw dens."""
    from dreamer.utils.walk_start import _poly, _reduce
    m = sp.Matrix(traj_matrix)
    free = m.free_symbols
    n = next(iter(free)) if free else None
    rows, raw = [], []
    for i in range(m.rows):
        row = []
        for j in range(m.cols):
            num, den = sp.fraction(sp.together(m[i, j]))
            den_p = _poly(sp.expand(den), n)
            raw.append(den_p)
            row.append(_reduce(_poly(sp.expand(num), n), den_p))
        rows.append(row)
    return rows, m.rows, raw


def _ref_prefix(traj_matrix, walk_type, max_steps=64):
    """The former exact prefix, from the reference parser, determinant and inverse."""
    from flint import fmpq, fmpq_mat
    from dreamer.utils.walk_start import _leading, _nonneg_integer_roots, _shifted
    entries, size, raw = _ref_entries(traj_matrix)
    bad = set()
    for den in raw:
        bad |= _nonneg_integer_roots(den)
    if walk_type == 1:
        det = _ref_det(entries, size)
        if det[0] == 0:
            return "singular"
        bad |= _nonneg_integer_roots(det[0])
    if not bad:
        return None
    k = max(bad) + 1
    if k > max_steps:
        return "too long"
    if walk_type == 1:
        entries = _ref_inverse_transpose(entries, size)
    f = fmpq_mat(size, size, [fmpq(int(i == j)) for i in range(size) for j in range(size)])
    for step in range(k):
        f = f * _leading(_shifted(entries, step), size)
    if all(f[i, j] == 0 for i in range(size) for j in range(size)):
        return "undecided"
    return k, f


def _new_prefix(traj_matrix, walk_type, max_steps=64):
    """``walk_prefix`` with its exceptions mapped to the reference's outcomes."""
    from dreamer.utils.walk_start import PrefixUndecided, SingularWalk, walk_prefix
    try:
        return walk_prefix(traj_matrix, walk_type, max_steps)
    except SingularWalk:
        return "singular"
    except PrefixUndecided:
        return "undecided"
    except ValueError as e:
        assert "beyond the exact prefix limit" in str(e)
        return "too long"


def _ref_factor_rank(traj_matrix, walk_type):
    """The former ``start_factor_rank``."""
    from dreamer.utils.walk_start import _leading
    entries, size, _ = _ref_entries(traj_matrix)
    if walk_type == 1:
        entries = _ref_inverse_transpose(entries, size)
        if entries is None:
            return 0
    return _leading(entries, size).rank()


def test_leading_inverse_transpose_with_a_singular_constant_term():
    """M(n) = [[n, 1], [0, n]]: M(0) = [[0, 1], [0, 0]] is singular and M^-1 = [[1/n, −1/n²], [0, 1/n]], so the
    leading term of M^-T at n = 0 is [[0, 0], [−1, 0]] (order −2); at n = 1 it is the exact (M(1)^-1)^T."""
    from flint import fmpq_mat
    from dreamer.utils.walk_start import _entries, _leading_inverse_transpose
    n = sp.Symbol("n")
    entries, size = _entries(sp.Matrix([[n, 1], [0, n]]))
    assert _leading_inverse_transpose(entries, size, 0) == fmpq_mat(2, 2, [0, 0, -1, 0])
    assert _leading_inverse_transpose(entries, size, 1) == fmpq_mat(2, 2, [1, 0, -1, 1])


def test_type_1_prefix_builds_no_symbolic_inverse(monkeypatch):
    """The type-1 prefix and the first-factor rank take M^-T's leading term from fmpq_mat systems; the Gauss–Jordan
    over rational functions (74 s on the ζ(5) 6F5 pole start, R75) is not run."""
    import dreamer.utils.walk_start as ws

    def _boom(*a, **k):
        raise AssertionError("symbolic inverse built")

    monkeypatch.setattr(ws, "_inverse_transpose", _boom, raising=False)
    tm = _tm(pFq(3, 2, R(1, 2)), (0, 0, 0, 0, 1), (-7, -5, -6, -2, -1))
    k, f = ws.walk_prefix(tm, 1)
    assert k == 1 and f.rank() == 2
    assert start_factor_rank(tm, walk_type=1) == 2


def _random_matrix(rng, size, n):
    """A random rational-function matrix with poles and zeros at small non-negative integers (and so often a
    singular constant term after shifting), or occasionally a singular one."""
    def lin():
        return n - rng.randint(0, 3) if rng.random() < 0.7 else rng.randint(1, 3) * n + rng.randint(-3, 3)

    def entry():
        if rng.random() < 0.2:
            return sp.Integer(0)
        num = sp.Integer(rng.randint(-4, 4) or 1)
        for _ in range(rng.randint(0, 2)):
            num *= lin()
        den = sp.Integer(rng.randint(1, 3))
        for _ in range(rng.randint(0, 2)):
            den *= lin()
        return num / den + (rng.randint(-2, 2) if rng.random() < 0.3 else 0)

    m = sp.Matrix(size, size, lambda i, j: entry())
    if rng.random() < 0.05:
        m[size - 1, :] = 2 * m[0, :]          # det ≡ 0
    return m


def test_random_battery_matches_the_symbolic_reference():
    """200 random 2×2–4×4 rational-function matrices (poles, zeros, singular constant terms, det ≡ 0): the prefix of
    both walk types, the first-factor rank and the bad steps equal the former symbolic implementation exactly."""
    import random
    from dreamer.utils.walk_start import bad_steps
    rng = random.Random(75)
    n = sp.Symbol("n")
    seen_singular_a0 = 0
    for _ in range(200):
        m = _random_matrix(rng, rng.randint(2, 4), n)
        for walk_type in (1, 2):
            assert _new_prefix(m, walk_type) == _ref_prefix(m, walk_type), (m, walk_type)
            assert start_factor_rank(m, walk_type) == _ref_factor_rank(m, walk_type), (m, walk_type)
        steps, singular = bad_steps(m, 1)
        ref = _ref_prefix(m, 1, max_steps=10 ** 9)
        assert singular == (ref == "singular")
        if sp.Matrix(m).subs(n, 0).has(sp.zoo, sp.nan) or sp.Matrix(m).subs(n, 0).det() == 0:
            seen_singular_a0 += 1
    assert seen_singular_a0 > 50, "battery too regular — test is vacuous"


@pytest.mark.parametrize("start, direction, z", [
    ((1, 1, 1, 2, 1), (7, 5, 6, 2, 1), R(1, 2)),                 # Marcovecchio (M(0) singular)
    ((0, 0, 0, 0, 1), (-7, -5, -6, -2, -1), R(1, 2)),            # converted ray: pole, finite M^-T
    ((R(3, 2), 0, R(1, 2), R(1, 3), R(1, 4)), (2, 1, 1, 1, 3), R(-1, 3)),   # far side of a pole wall
    ((R(3, 2), 0, R(1, 2), R(1, 3), R(1, 4)), (2, 0, 1, 1, 3), R(-1, 3)),   # inside the wall
    ((R(5, 2), 3, R(3, 2), R(4, 3), R(5, 4)), (1, 1, 1, 1, 1), R(-1, 3)),   # regular
])
def test_real_3f2_seeds_match_the_symbolic_reference(start, direction, z):
    """The 3F2 seeds of this file: same prefix and first-factor rank as the former implementation, both walk types."""
    tm = _tm(pFq(3, 2, z), start, direction)
    for walk_type in (1, 2):
        assert _new_prefix(tm, walk_type) == _ref_prefix(tm, walk_type)
        assert start_factor_rank(tm, walk_type) == _ref_factor_rank(tm, walk_type)
