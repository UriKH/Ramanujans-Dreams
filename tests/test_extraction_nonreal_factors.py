"""Shard walls of CMFs whose determinants / denominators have factors with no real zeros (R51).

Eskandari's Catalan CMF E(k, m) has the denominator factors 20(k+m)^2 + 272(k+m) + 925 and 20k^2 + 72k + 65
(both discriminant -16): irreducible over Q, positive everywhere on R^2. Over C they split into linear factors with
non-real coefficients, which the solve-based extraction turned into "hyperplanes" and failed on
(``ValueError: Expression is not linear``). Such a factor never vanishes at a real point, so it is neither a wall nor a
pole: extraction must skip it and keep everything else exactly as before.
"""
import pytest
import sympy as sp
from ramanujantools import Matrix, Position
from ramanujantools.cmf import CMF, pFq

from dreamer.extraction.extractor import extract_cmf_hyperplanes, has_no_real_zeros
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.utils.types import CMFData

k, m = sp.symbols("k m")


# ---------------------------------------------------------------- unit: the real-zero test
@pytest.mark.parametrize("f", [
    20 * k ** 2 + 72 * k + 65,                                   # E, disc -16
    20 * (k + m) ** 2 + 272 * (k + m) + 925,                     # E, positive semidefinite, minimum > 0
    k ** 2 + m ** 2 + 1,
    -(k ** 2) - m ** 2 - 3,                                      # negative definite
])
def test_definite_quadratics_have_no_real_zeros(f):
    assert has_no_real_zeros(sp.expand(f), [k, m])


@pytest.mark.parametrize("f", [
    k ** 2 - 2,                    # real (irrational) zeros
    k ** 2 + m ** 2,               # zero at the origin
    k * m + 1,                     # indefinite
    (k + m) ** 2 + k + 1,          # semidefinite but unbounded below along the null direction
    k + 1,                         # linear
    k ** 4 + 1,                    # degree > 2: not decided, so treated as before (conservative)
    sp.Integer(5),                 # constant: no symbols, never a wall either way
])
def test_other_polynomials_are_not_skipped(f):
    assert not has_no_real_zeros(sp.expand(f), [k, m])


# ---------------------------------------------------------------- extraction
def _coboundary_cmf(q):
    """A flat 2x2 CMF M_s = diag(q(x + e_s) / q(x), 1) (a coboundary, so flat for any q)."""
    def step(s):
        return Matrix([[sp.cancel(q.subs(s, s + 1) / q), 0], [0, 1]])
    return CMF({k: step(k), m: step(m)})


def test_extraction_skips_factors_without_real_zeros():
    q = (k + 1) * (20 * (k + m) ** 2 + 272 * (k + m) + 925)
    data = CMFData(_coboundary_cmf(q), Position({k: 0, m: 0}), None, False, True, "toy")
    exprs = {str(h.expr) for h in extract_cmf_hyperplanes(data)}
    assert exprs == {"k + 1", "k + 2"}


# ---------------------------------------------------------------- regression: unchanged where it worked before
def _old_extract(cmf_data):
    """The solve-based extraction of RD 2a82411 (reference for CMFs it handled)."""
    cmf, shift = cmf_data.cmf, cmf_data.shift
    symbols = list(cmf.matrices.keys())
    hps = set()
    for s in symbols:
        det = pFq.determinant(cmf.p, cmf.q, cmf.z, s)
        hps.update(Hyperplane(lhs - rhs, symbols) for sol in sp.solve(det) for lhs, rhs in sol.items())
        for v in cmf.matrices[s].iter_values():
            if (den := v.as_numer_denom()[1]) == 1:
                continue
            hps.update(Hyperplane(sym - sol, symbols)
                       for sym in den.free_symbols for sol in sp.solve(sp.simplify(den), sym))
    return {str(hp.expr) for hp in hps if hp.apply_shift(shift).is_in_integer_shift()}


@pytest.mark.parametrize("p,q,z", [(2, 1, -1), (3, 2, sp.Rational(-1, 3)), (3, 2, 1)])
def test_pfq_hyperplanes_unchanged(p, q, z):
    cmf = pFq(p, q, z)
    data = CMFData(cmf, Position({s: 0 for s in cmf.matrices}), None, False, True, "pfq")
    assert {str(h.expr) for h in extract_cmf_hyperplanes(data)} == _old_extract(data)
