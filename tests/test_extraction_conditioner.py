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
