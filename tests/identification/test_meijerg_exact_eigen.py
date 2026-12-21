"""Exact Poincaré eigenvalues for Meijer-G trajectories (ledger R55).

Why this is sound for any CMF with rational step matrices (not a pFq coincidence): the eigenvalues of M(n) are the roots
of χ(x, n) = det(xI − M(n)) ∈ Q(n)[x], algebraic functions of n; by the Newton–Puiseux theorem every branch is
λ(n) = μ·n^s·(1 + o(1)) with s ∈ Q, and the Newton polygon of χ gives s and μ exactly.  RD's exact path
(``dreamer.utils.identification.eigen``) computes exactly these: the balanced limit (a similarity D⁻¹MD keeps χ, and
roots depend continuously on the coefficients) and the tropical limit are shortcuts for edges of that polygon; the Newton
polygon itself is the general fallback.  ramanujantools' default ``Matrix.sorted_eigenvals()`` computes the same top
edge but only rescales by n^{k·i} with k ≥ 0, so where every branch decays (s < 0) it returns zeros.

Expected values are re-derived here by an independent route: eigenvalues of M(n) at n = 10^30 in mpmath.
User decisions (2026-12-06): Meijer-G equal to the default implementation wherever that one is not degenerate; where every
branch decays, the true leading coefficients μ ("Exact μ"); Meijer-G also in identification.EIGEN = 'auto'; a warning
event for other CMFs whose step matrices are larger than 6, and a knob for their default method.
"""
import os

import mpmath as mp
import pytest
import sympy as sp
from ramanujantools import Matrix, Position
from ramanujantools.cmf import CMF, MeijerG, pFq

from dreamer.configs import config
from dreamer.utils.identification import eigen
from dreamer.utils.logger import Logger
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

SLOW = pytest.mark.skipif(not os.environ.get("RD_RUN_SLOW"), reason="slow (G^{5,2}_{5,5}, ~30 s); set RD_RUN_SLOW=1")
N_SYM = sp.Symbol("n")

GOMPERTZ = MeijerG(0, 2, 2, 1, 1)
G4244 = MeijerG(4, 2, 4, 4, 1)
# L(2, χ₋₃) − ⅔ζ(2) seed of the paper's Table 2 (record-search run L2chi-2_3zeta2_G4244), walk type 1
G4244_START = (-1, 0, 2, sp.Rational(8, 3), 0, 0, 0, sp.Rational(2, 3))
G4244_DIR = (-10, -9, 14, 6, 0, 1, 2, -2)
G55 = MeijerG(5, 2, 5, 5, 1)
G55_START = (1, 1, 0, 0, 2, 0, 0, 0, 0, 0)
G55_SEED_DIR = (11, 12, -16, -17, 10, 0, 1, 2, -1, -2)   # ζ(3), Table 2
G55_DECAY_DIR = (5, 4, -5, -9, 2, 2, 1, -2, -3, 0)       # every branch of M^{-T} decays (λ ≈ μ/n)


def position(cmf, values):
    """
    RT Position from values in ``cmf.matrices`` axis order.
    :param cmf: ramanujantools CMF.
    :param values: Axis values.
    :return: The Position.
    """
    return Position(dict(zip(cmf.matrices.keys(), map(sp.Rational, values))))


def handler(cmf, start, direction, walk_type):
    """
    Attribute handler of one trajectory (as the search builds it).
    :return: TrajectoryAttributesHandler.
    """
    return TrajectoryAttributesHandler.from_cmf(cmf, position(cmf, direction), position(cmf, start),
                                                constant=sp.zeta(3), walk_type=walk_type)


def as_complex(values):
    """Sympy numbers → complex, sorted by modulus descending (ties by real part)."""
    out = [complex(sp.N(v, 40)) for v in values]
    return sorted(out, key=lambda z: (-abs(z), z.real, z.imag))


def assert_same(a, b, rel=1e-20):
    """Two eigenvalue lists agree as multisets (relative to the largest modulus)."""
    a, b = as_complex(a), as_complex(b)
    assert len(a) == len(b), (a, b)
    scale = max(abs(z) for z in a + b) or 1
    for x, y in zip(a, b):
        assert abs(x - y) <= rel * scale + 1e-300, (a, b)


def default_nonzero(h):
    """ramanujantools' default Poincaré eigenvalues of the walked matrix, zero roots removed."""
    return [e for e in h.trajectory_matrix_typed.sorted_eigenvals() if sp.N(sp.Abs(e), 40) != 0]


def _walked_eigs(M, walk_type, n_value, dps):
    """Eigenvalues of the walked matrix at n = n_value (mpmath): of M, or 1/λ for walk type 1."""
    with mp.workdps(dps):
        vals = [[sp.Rational(M[i, j].subs(N_SYM, n_value)) for j in range(M.cols)] for i in range(M.rows)]
        A = mp.matrix([[mp.mpf(v.p) / v.q for v in row] for row in vals])
        return [1 / e if walk_type == 1 else e for e in mp.eig(A)[0]]


def large_n_leading(cmf, start, direction, walk_type, n1=10 ** 30, n2=10 ** 40, dps=160):
    """
    Independent reference: the top branch's exponent s from two large n (|λ(n2)| / |λ(n1)| = (n2/n1)^s), then the
    eigenvalues at n2 divided by n2^s, sorted by modulus.
    :return: (s, values) with values ≈ the leading coefficients μ of the top-slope branches.
    """
    M = cmf.trajectory_matrix(position(cmf, direction), position(cmf, start))
    with mp.workdps(dps):
        top1 = max(abs(e) for e in _walked_eigs(M, walk_type, n1, dps))
        ev2 = _walked_eigs(M, walk_type, n2, dps)
        top2 = max(abs(e) for e in ev2)
        s = int(mp.nint(mp.log(top2 / top1) / mp.log(mp.mpf(n2) / n1)))
        mu = sorted([e / mp.mpf(n2) ** s for e in ev2], key=lambda z: -abs(z))
        return s, [complex(z) for z in mu if abs(z) > mp.mpf(10) ** -10 * abs(mu[0])]


class TestApplicability:
    @pytest.mark.timeout(600)   # the G^{4,2}_{4,4} type-1 trajectory matrix is a symbolic build (~90 s), not the eigenvalues (< 1 s)
    def test_meijer_g_has_an_exact_polynomial(self):
        """Meijer-G now gets the exact Poincaré polynomial (was None: pFq only)."""
        for wt in (1, 2):
            assert eigen.poincare_polynomial(GOMPERTZ, (1, 1, 0), (1, 0, 1), wt) is not None
            assert eigen.poincare_polynomial(G4244, G4244_START, G4244_DIR, wt) is not None

    def test_other_cmfs_keep_the_gate(self):
        """A generic CMF (not pFq / Meijer-G) still gets None from the gated entry point."""
        f = pFq(2, 1, sp.Rational(1, 2))
        generic = CMF(matrices=dict(f.matrices), validate=False)
        assert eigen.poincare_polynomial(generic, (1, 1, 2), (1, 1, 2), 1) is None

    @pytest.mark.timeout(600)   # the G^{4,2}_{4,4} type-1 trajectory matrix is a symbolic build (~90 s), not the eigenvalues (< 1 s)
    def test_identification_uses_meijer_g_eigen_data(self):
        """identification.EIGEN = 'auto' now covers Meijer-G (user: "Attribute + identification")."""
        h = handler(G4244, G4244_START, G4244_DIR, 1)
        assert str(config.identification.EIGEN) == "auto"
        assert h._eigen_info() is not None


class TestEqualsDefault:
    """Where ramanujantools' default is not degenerate, the exact eigenvalues are the same numbers."""

    @pytest.mark.parametrize("start,direction", [((1, 1, 0), (1, 0, 1)), ((1, 1, 0), (2, 1, 1)), ((2, 1, 1), (1, 1, 2)),
                                                 ((1, 1, 0), (1, 1, 0))])
    @pytest.mark.parametrize("walk_type", [1, 2])
    def test_gompertz_rays(self, start, direction, walk_type):
        h = handler(GOMPERTZ, start, direction, walk_type)
        d = default_nonzero(h)
        if not d:
            pytest.skip("default degenerate (every branch decays) — covered by TestDecaying")
        assert_same(h.sorted_eigenvalues(), d)

    @pytest.mark.parametrize("walk_type", [1, 2])
    def test_g4244_seed(self, walk_type):
        h = handler(G4244, G4244_START, G4244_DIR, walk_type)
        d = default_nonzero(h)
        assert d, "this ray is not degenerate for the default method"
        assert_same(h.sorted_eigenvalues(), d)

    @SLOW
    def test_g55_seed(self):
        """ζ(3) Table 2 ray: default 20 s, exact 5 ms — same four eigenvalues (1.38836e23, −1, 5.6e-27 ± 1.3e-26 i)."""
        h = handler(G55, G55_START, G55_SEED_DIR, 1)
        assert_same(h.sorted_eigenvalues(), default_nonzero(h))


class TestDecaying:
    """Every branch decays (λ ≈ μ/n): the default returns zeros; the exact path returns μ (user: "Exact μ")."""

    def test_gompertz_type2(self):
        """Gompertz (1,1,0)/(1,1,0), walk type 2: χ = (x − 1/(n+1))², λ = 1/(n+1) ≈ 1·n^{−1}, so μ = 1 (double)."""
        h = handler(GOMPERTZ, (1, 1, 0), (1, 1, 0), 2)
        assert all(sp.N(e, 30) == 0 for e in h.trajectory_matrix_typed.sorted_eigenvals())
        assert_same(h.sorted_eigenvalues(), [1, 1])

    @SLOW
    def test_g55_decaying_ray(self):
        h = handler(G55, G55_START, G55_DECAY_DIR, 1)
        assert all(sp.N(e, 30) == 0 for e in h.trajectory_matrix_typed.sorted_eigenvals())
        s, mu = large_n_leading(G55, G55_START, G55_DECAY_DIR, 1)
        assert s == -1
        got = as_complex(h.sorted_eigenvalues())
        assert abs(got[0] - mu[0]) <= 1e-8 * abs(mu[0])   # μ(n) = μ + O(1/n), n = 1e40


class TestIndependentReference:
    """The exact eigenvalues equal the leading coefficients read off M(10^30) (no ramanujantools, no RD code)."""

    @pytest.mark.parametrize("walk_type", [1, 2])
    def test_g4244_seed(self, walk_type):
        s, mu = large_n_leading(G4244, G4244_START, G4244_DIR, walk_type)
        got = as_complex(handler(G4244, G4244_START, G4244_DIR, walk_type).sorted_eigenvalues())
        assert abs(got[0] - mu[0]) <= 1e-8 * abs(mu[0])   # μ(n) = μ + O(1/n), n = 1e40


class TestOtherCMFs:
    """CMFs that are neither pFq nor Meijer-G: unchanged up to size 6; above, a warning event and no eigenvalues unless
    the knob ``identification.EIGEN_DEFAULT_FOR_LARGE`` enables ramanujantools' default (symbolic, slow) method."""

    @staticmethod
    def _generic(p, q):
        f = pFq(p, q, sp.Rational(1, 2))
        return CMF(matrices=dict(f.matrices), validate=False)

    @staticmethod
    def _capture(monkeypatch):
        records = []
        monkeypatch.setattr(Logger, "log", lambda self, *a, **k: records.append((self.msg, self.level)))
        return records

    @staticmethod
    def _sentinel(monkeypatch):
        calls = []
        monkeypatch.setattr(Matrix, "sorted_eigenvals", lambda self: calls.append(1) or [sp.Integer(7)])
        return calls

    def test_small_generic_uses_default_without_warning(self, monkeypatch):
        g = self._generic(2, 1)
        calls, records = self._sentinel(monkeypatch), self._capture(monkeypatch)
        h = handler(g, (1, 1, 2), (1, 0, 0), 2)
        assert h.sorted_eigenvalues() == [7] and calls
        assert not [m for m, lv in records if lv == Logger.Levels.warning]

    def test_large_generic_warns_and_skips(self, monkeypatch):
        g = self._generic(7, 6)                                    # 7×7 step matrices
        calls, records = self._sentinel(monkeypatch), self._capture(monkeypatch)
        monkeypatch.setattr(config.identification, "EIGEN_DEFAULT_FOR_LARGE", False)
        h = handler(g, (1,) * 7 + (2,) * 6, (1,) + (0,) * 12, 2)
        assert h.sorted_eigenvalues() == [] and not calls
        warns = [m for m, lv in records if lv == Logger.Levels.warning]
        assert warns and "7" in warns[0] and "EIGEN_DEFAULT_FOR_LARGE" in warns[0]

    def test_large_generic_knob_enables_default(self, monkeypatch):
        g = self._generic(7, 6)
        calls = self._sentinel(monkeypatch)
        monkeypatch.setattr(config.identification, "EIGEN_DEFAULT_FOR_LARGE", True)
        h = handler(g, (1,) * 7 + (2,) * 6, (1,) + (0,) * 12, 2)
        assert h.sorted_eigenvalues() == [7] and calls
