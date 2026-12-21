"""HyperSpaceConditioner: equality detection and the integer basis of the equality subspace (the flat lattice the
MCMC samplers and Flatland walk in)."""
import numpy as np

from dreamer.extraction.samplers.conditioner import HyperSpaceConditioner


def test_extract_constraints_detects_equalities():
    """x >= 0 and x <= 0 together are one equality; y >= 0 stays an inequality."""
    a = np.array([
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
    ])
    e, b = HyperSpaceConditioner(a)._extract_constraints()
    assert e.shape == (2, 2)
    assert b.shape == (1, 2)


def test_integer_basis_spans_the_equality_subspace():
    """No equality -> identity basis; x = y -> the single primitive basis vector ±(1, 1)."""
    basis = HyperSpaceConditioner(np.eye(3))._compute_integer_basis(np.empty((0, 3)))
    assert np.array_equal(basis, np.eye(3, dtype=np.int64))
    basis = HyperSpaceConditioner(np.eye(2))._compute_integer_basis(np.array([[1.0, -1.0]]))
    assert basis.shape == (2, 1)
    assert np.array_equal(np.abs(basis[:, 0]), np.array([1, 1]))


def test_integer_basis_reaches_every_lattice_direction():
    """The basis must span ALL integer solutions of E·v = 0 (index 1), not just a sub-lattice: for E = (3, 1, 1) the
    rational nullspace scaled to integers gives (−1, 3, 0), (−1, 0, 3) — index 3, so (0, 1, −1) is never sampled
    (BEHAVIOR_BUGS #7).  Index 1 ⇔ the gcd of the basis's maximal minors is 1."""
    import itertools
    import math
    import sympy as sp
    for E in ([[3, 1, 1]], [[2, 0, 1, 1], [0, 3, 1, -1]], [[1, -1, 0]]):
        E = np.array(E, dtype=np.float64)
        Z = HyperSpaceConditioner(E)._compute_integer_basis(E)
        d, k = Z.shape
        assert k == d - np.linalg.matrix_rank(E)
        assert not np.any(E @ Z)
        minors = [int(sp.Matrix(Z[list(rows), :]).det()) for rows in itertools.combinations(range(d), k)]
        assert math.gcd(*minors) == 1
