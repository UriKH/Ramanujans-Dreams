"""R90 review 2026-12-24, finding 1: the frozen-walk check of a walk with no normalisable column must be cheap.

``_note_no_column`` → ``_frozen_product_rank`` used ``fmpq_mat.rank()`` of the walk product at every depth the
identification asks for: 67 s at depth 1000 and 449 s at depth 2000 on a 4×4 kite product (the walk itself takes
3–5 s; ``context/investigations/search_speed/review/final_numerics/out/rank_cost.log``).  Now:

* the rank ≤ 1 test is exact on integers (each row's denominators cleared, then 2×2 cross products), never
  ``fmpq_mat.rank()``;
* walk type 1 is skipped (rank(F·W⁻ᵀ) = rank F ≥ 2: it can never be frozen there);
* the check runs at most once per depth range of a trajectory: the rank never grows with depth, so a rank ≥ 2 at
  depth d answers every shallower depth, and a frozen walk answers everything.

Labels do not change: ``tests/test_frozen_walk_label.py`` still passes unchanged.
"""
import random

import pytest
import sympy as sp
from flint import fmpq, fmpq_mat
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq
from ramanujantools.flint_core import NumericMatrix

from dreamer.utils.storage import trajectory_attributes as ta
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

R = sp.Rational


class _NoSlowOps(NumericMatrix):
    """A walk product whose ``fmpq_mat.rank()`` and ``inv()`` are forbidden (they took minutes on the kite)."""

    def rank(self):
        raise AssertionError("fmpq_mat.rank() called on the walk product")

    def inv(self):
        raise AssertionError("inverse of the walk product computed")


def _handler(walk_type):
    """A 3F2(½) handler (numeric walk), walk type ``walk_type``; its checkpoints are set by each test."""
    cmf = rt_pFq(3, 2, R(1, 2))
    axes = list(cmf.matrices.keys())
    pos = lambda c: Position({k: sp.sympify(v) for k, v in zip(axes, c)})  # noqa: E731
    return TrajectoryAttributesHandler.from_cmf(cmf, pos((3, 5, 7, -2, -4)), pos((5, 6, 8, 0, -2)),
                                                constant=sp.log(2), walk_type=walk_type)


def _mat(rows):
    return NumericMatrix(fmpq_mat([[fmpq(*e) if isinstance(e, tuple) else fmpq(e) for e in r] for r in rows]))


def _random_rank(rng, n, rank, bits):
    """An n×n rational matrix of the given rank (sum of ``rank`` random outer products), entries ~``bits`` bits."""
    rnd = lambda: fmpq(rng.getrandbits(bits) - rng.getrandbits(bits), rng.getrandbits(bits) + 1)  # noqa: E731
    m = fmpq_mat(n, n)
    for _ in range(rank):
        u = [rnd() for _ in range(n)]
        v = [rnd() for _ in range(n)]
        m = m + fmpq_mat([[u[i] * v[j] for j in range(n)] for i in range(n)])
    return m


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_rank_at_most_one_agrees_with_the_exact_rank(n):
    """The cheap exact test returns the rank when it is ≤ 1 and None otherwise, exactly as ``fmpq_mat.rank()``."""
    rng = random.Random(n)
    cases = [fmpq_mat(n, n)]
    for rank in range(n + 1):
        for bits in (3, 200):
            cases.append(_random_rank(rng, n, rank, bits))
    # zero first row in front of a full-rank matrix (the synthetic trigger of the review) and a single non-zero entry
    full = _random_rank(rng, n, n, 50)
    cases.append(fmpq_mat([[0] * n] + [[full[i, j] for j in range(n)] for i in range(1, n)]))
    single = fmpq_mat(n, n)
    single[n - 1, 0] = fmpq(-7, 3)
    cases.append(single)
    for m in cases:
        want = m.rank()
        assert ta._rank_if_at_most_one(m) == (want if want <= 1 else None)


def test_type_2_check_never_calls_the_rational_rank():
    """Type 2: a rank-1 product is found frozen and a rank-≥2 one is not, without ``fmpq_mat.rank()``."""
    h = _handler(2)
    h._checkpoints[800] = _NoSlowOps(fmpq_mat([[1, 2, 3], [2, 4, 6], [fmpq(1, 2), 1, fmpq(3, 2)]]))
    assert h._frozen_product_rank(800) == 1
    h = _handler(2)
    h._checkpoints[800] = _NoSlowOps(fmpq_mat([[0, 0, 0], [0, 1, 0], [0, 0, fmpq(5, 3)]]))
    assert h._frozen_product_rank(800) is None


def test_type_1_is_skipped_without_an_inverse():
    """Type 1 can never be frozen here (rank(F·W⁻ᵀ) = rank F ≥ 2): no inverse, no rank, None."""
    h = _handler(1)
    h._checkpoints[800] = _NoSlowOps(fmpq_mat([[0, 0, 0], [0, 1, 0], [0, 0, 1]]))
    assert h._frozen_product_rank(800) is None


def test_rank_is_read_once_per_depth_range(monkeypatch):
    """Rank ≥ 2 at depth 800 answers 720 … 799 without a new check; a frozen walk answers every later call.
    Only this handler's products are counted (a frozen walk may probe other starts on its ray, R93)."""
    calls, mine = [], []
    real = ta._rank_if_at_most_one

    def counted(m):
        if any(m is x for x in mine):
            calls.append(1)
        return real(m)

    monkeypatch.setattr(ta, "_rank_if_at_most_one", counted)
    h = _handler(2)
    full = _mat([[0, 0, 0], [0, 1, 0], [0, 0, 1]])
    mine.append(full)
    for d in (720, 760, 799, 800):
        h._checkpoints[d] = full
    assert h._frozen_product_rank(800) is None
    for d in (720, 760, 799, 800):
        assert h._frozen_product_rank(d) is None
    assert len(calls) == 1
    # a deeper depth can still drop the rank (a singular step): it is checked, and then the walk is frozen
    h._checkpoints[1000] = _mat([[0, 0, 0], [0, 0, 0], [0, 0, 1]])
    mine.append(h._checkpoints[1000])
    h._note_no_column(1000)
    assert h._frozen_walk == {"rank": 1, "pole_steps": None, "depth": 1000}
    assert len(calls) == 2
    h._checkpoints[1200] = _mat([[0, 0, 0], [0, 0, 0], [0, 0, 1]])
    mine.append(h._checkpoints[1200])
    for d in (1000, 1200, 800):
        h._note_no_column(d)
    assert len(calls) == 2


def test_new_prefix_resets_the_rank_cache(monkeypatch):
    """An exact prefix restarts the walk (new checkpoints): the cached rank-≥2 depth is forgotten."""
    h = _handler(2)
    h._checkpoints[800] = _mat([[0, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert h._frozen_product_rank(800) is None
    monkeypatch.setattr("dreamer.utils.walk_start.walk_prefix",
                        lambda *a, **k: (1, fmpq_mat([[0, 0, 0], [0, 1, 0], [0, 0, 1]])))
    assert h._try_prefix() is True
    h._checkpoints[800] = _mat([[0, 0, 0], [0, 0, 0], [0, 0, 1]])    # F · W'(800) has rank 1 now
    assert h._frozen_product_rank(800) == 1
