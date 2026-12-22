"""Closed-form Meijer-G axis determinants (``dreamer.extraction.meijer_g_determinant``).

Same strategy as RT's ``pfq_test.py``: compare the closed form with the actual
``Matrix.det()`` — symbolically where ``det()`` is cheap, and exactly at random
rational points for MG55 / MG66 (where a symbolic ``det()`` does not finish).
"""
import random

import pytest
import sympy as sp
from sympy.abc import z
from ramanujantools.cmf import MeijerG

from dreamer.extraction.meijer_g_determinant import meijer_g_axis_sign, meijer_g_determinant


def _axes(cmf):
    return list(cmf.matrices.keys())


@pytest.mark.timeout(300)
@pytest.mark.parametrize("args", [
    (1, 1, 2, 2, z), (2, 1, 2, 2, -1), (2, 0, 3, 2, 1), (1, 1, 2, 1, z),
])
def test_symbolic_match(args):
    """Closed form equals det() on small Meijer-G CMFs: generic z, p ≠ q, and degree drops (z = ±1 cancels the top
    coefficient)."""
    cmf = MeijerG(*args)
    for axis in _axes(cmf):
        expected = sp.factor(cmf.matrices[axis].det())
        assert sp.simplify(meijer_g_determinant(*args, axis) - expected) == 0, axis


def _generic_point(symbols, rng):
    """Rational point with pairwise-distinct, non-integer-offset coordinates (avoids poles)."""
    primes = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163]
    return {s: sp.Rational(rng.randint(-50, 50), 1) + sp.Rational(1, primes[i]) for i, s in enumerate(symbols)}


@pytest.mark.timeout(300)
@pytest.mark.parametrize("args", [(3, 1, 3, 3, z), (5, 2, 5, 5, 1)])
def test_numeric_match(args):
    """Closed form equals det() exactly at random rational points: MG33 (symbolic z) and MG55 at z = 1 (one degree
    drop; MG66 is the same code path at 4× the cost)."""
    rng = random.Random(7)
    cmf = MeijerG(*args)
    for axis in _axes(cmf):
        M = cmf.matrices[axis]
        closed = meijer_g_determinant(*args, axis)
        symbols = sorted(M.free_symbols | closed.free_symbols, key=str)
        for _ in range(2):
            pt = _generic_point(symbols, rng)
            assert M.subs(pt).det() == closed.subs(pt), (axis, pt)


def test_axis_sign_matches_rt_and_non_axis_rejected():
    """Axis signs follow RT (a_i → −1 if i ≥ n else 1; b_j → 1 if j ≥ m else −1); a non-axis symbol is an error."""
    a0, a3, b0, b4 = sp.symbols("a0 a3 b0 b4")
    assert [meijer_g_axis_sign(2, 5, s) for s in (a0, a3, b0, b4)] == [1, -1, -1, -1]
    assert meijer_g_axis_sign(2, 1, b4) == 1
    with pytest.raises(ValueError):
        meijer_g_determinant(1, 1, 2, 2, z, sp.Symbol("x0"))


@pytest.mark.timeout(300)
def test_meijer_g_hyperplane_extraction_uses_the_closed_form(monkeypatch):
    """Extraction never calls a symbolic det() on a Meijer-G CMF (> 4 min per axis for MG55) and finds the
    zeros/poles a_i = b_j, a_i = b_j + 1 and the rank-reduction wall Σa − Σb = 4 of MG44 at z = 1."""
    from ramanujantools import Matrix, Position
    from dreamer.extraction.extractor import extract_cmf_hyperplanes
    from dreamer.utils.types import CMFData

    def no_det(*args, **kwargs):
        raise AssertionError("symbolic det() called during Meijer-G extraction")
    monkeypatch.setattr(Matrix, "det", no_det)
    cmf = MeijerG(4, 2, 4, 4, 1)
    data = CMFData(cmf, Position({s: 0 for s in _axes(cmf)}), None, False, True, "mg44")
    exprs = {str(h.expr) for h in extract_cmf_hyperplanes(data)}
    assert {"a0 - b0", "a0 - b0 - 1", "a0 + a1 + a2 + a3 - b0 - b1 - b2 - b3 - 4"} <= exprs
