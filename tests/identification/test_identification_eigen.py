"""Exact Poincaré eigenvalue data of pFq trajectories (``dreamer.utils.identification.eigen``; ledger R2 items 2, 14).

The Poincaré polynomial P of the walked step (walk type 2: M, walk type 1: W^{-T}, roots 1/λ) is built exactly in
FLINT (balanced limit → tropical limit → Newton polygon); ``top_tie`` decides exactly whether the top modulus is
attained ≥ 2 times; ``digit_levels`` gives N·log10|λ1/λk| from certified roots.  Expected values come from the
measured prototype ``context/investigations/identify_lll/eigen_ties/`` (README.md, test_exact_ties.py, validate.py,
bench_fast.jsonl) and ``context/investigations/delta_issues/meeting_followup.md`` (check 4), each re-derived here by
an independent route where one exists (eigenvalues of M(10^30) in mpmath).
"""
import math
import os
import time

import mpmath as mp
import pytest
import sympy as sp
from flint import fmpq_poly, fmpz_poly
from ramanujantools import Position
from ramanujantools.cmf import MeijerG, pFq

from dreamer.utils.identification import eigen
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
from identification_cases import DIR_A, START_A

SLOW = pytest.mark.skipif(not os.environ.get("RD_RUN_SLOW"), reason="slow (8F7, ~10 s each); set RD_RUN_SLOW=1")

HALF = sp.Rational(1, 2)
E = 10 ** 30
N_SYM = sp.Symbol("n")

# 3F2(1/2) cells shards (prototype README "Validation"): shard 6 start, its conjugate-pair direction; shard 7 start
SH6_START, SH6_DIR = (1, -3, 1, -1, 3), (1, -7, 1, -4, 1)
SH7_START = (-3, 1, -3, -1, 3)
DIR_B = (4, 0, 0, -4, -1)


def position(cmf, values):
    """
    RT Position of a CMF from values in ``cmf.matrices`` axis order.
    :param cmf: ramanujantools CMF.
    :param values: Axis values.
    :return: The Position.
    """
    return Position(dict(zip(cmf.matrices.keys(), map(sp.Rational, values))))


def f32():
    return pFq(3, 2, HALF)


def prod(*polys):
    """Product of integer polynomials (coefficients low → high) as an fmpq_poly."""
    out = fmpz_poly([1])
    for p in polys:
        out = out * fmpz_poly(p)
    return fmpq_poly(list(out.coeffs()))


def large_n_moduli(cmf, start, direction, walk_type, n_value=10 ** 30, dps=80):
    """
    Independent reference: moduli of the eigenvalues of M(n_value) (mpmath), reciprocals for walk type 1, sorted
    descending and normalised by the largest.  For slope-0 Poincaré eigenvalues these converge to P's roots as O(1/n).
    :return: List of mpf moduli ratios.
    """
    M = cmf.trajectory_matrix(position(cmf, direction), position(cmf, start))
    with mp.workdps(dps):
        vals = [[sp.Rational(M[i, j].subs(N_SYM, n_value)) for j in range(M.cols)] for i in range(M.rows)]
        A = mp.matrix([[mp.mpf(v.p) / v.q for v in row] for row in vals])
        ev = mp.eig(A)[0]
        ms = sorted([abs(1 / e) if walk_type == 1 else abs(e) for e in ev], reverse=True)
        return [m / ms[0] for m in ms]


def poly_moduli(P):
    """Moduli of P's roots with multiplicity, descending, normalised by the largest (certified roots, 128 bits)."""
    import flint
    old = flint.ctx.prec
    try:
        flint.ctx.prec = 128
        rts = fmpz_poly([int(c) for c in P.numer().coeffs()]).complex_roots()
        ms = sorted([abs(c) for c, m in rts for _ in range(m)], key=lambda b: -float(b.mid()))
        return [float((m / ms[0]).mid()) for m in ms]
    finally:
        flint.ctx.prec = old


# ---------------------------------------------------------------------------------------------------------- top_tie
TOY = [  # (polynomial, expected tie, why) — prototype test_exact_ties.py POLYS (13 toy polynomials)
    (prod([1, 0, 1]), True, "conjugate pair ±i"),
    (prod([-2, 0, 1]), True, "±√2 (real, opposite)"),
    (prod([-1, 1], [-1, 1]), True, "double root 1"),
    (prod([-8, 0, 0, 1]), True, "2 and -1±i√3, all modulus 2"),
    (prod([-3, 1], [1, 0, 1]), False, "3 above ±i"),
    (prod([5, -2, 1], [-3, 1]), False, "3 above 1±2i (|.|=√5)"),
    (prod([5, -2, 1], [5, -4, 1]), True, "1±2i and 2±i, all √5"),
    (prod([2, -2, 1], [2, 0, 1]), True, "1±i and ±i√2, all √2 (non-conjugate equal moduli)"),
    (prod([-1, 1], [1, 1], [-1, 2]), True, "±1 above 1/2"),
    (prod([-2, 1], [-1, 1], [-1, 1]), False, "2 above a double root 1 (repeated root not on top)"),
    (prod([-(E + 1), E], [-1, 1]), False, "near tie 1+1e-30 vs 1 (the numeric 1e-8 rule says tie)"),
    (prod([-(E + 1), E], [1, 1]), False, "near tie 1+1e-30 vs -1"),
    (prod([E * E + 1, -2 * E * E, E * E], [-1, 1]), True, "conjugate pair 1±1e-30 i just above 1"),
]


TOY += [
    (fmpq_poly([3]), False, "constant"),
    (fmpq_poly([-2, 1]), False, "linear"),
    (fmpq_poly([0, 0, 1]), False, "x² (only zero roots, stripped)"),
    (fmpq_poly([-1, 2]) * fmpq_poly([1, 2]) ** 3 / 7, True, "(x − ½)(x + ½)³/7: 4F3(½) diagonal, non-integral"),
    (prod([0, 0, 1], [-9, 0, 1]), True, "x²(x − 3)(x + 3): zero roots ignored, ±3 tie"),
]


class TestTopTie:
    def test_known_polynomials(self):
        """Exact verdicts on the prototype's known-case polynomials (near-ties at 1e-30, conjugate and non-conjugate
        equal moduli, repeated roots, rational coefficients, zero roots, trivial degrees)."""
        for P, expected, why in TOY:
            assert eigen.top_tie(P) is expected, why

    def test_precision_is_restored(self):
        """``top_tie`` raises the working precision internally and restores flint.ctx.prec."""
        import flint
        old = flint.ctx.prec
        eigen.top_tie(prod([-(E + 1), E], [-1, 1]))
        assert flint.ctx.prec == old


# ----------------------------------------------------------------------------------------------- poincare_polynomial
class TestApplicability:
    def test_gompertz_meijer_g_has_the_exact_path(self):
        """Gompertz G^{0,2}_{2,1} (1,1,0)/(1,1,0) is a MeijerG CMF: since R55 it gets the exact polynomial too (it was
        None, pFq only), equal to the matrix route."""
        g = MeijerG(0, 2, 2, 1, 1)
        M = g.trajectory_matrix(position(g, (1, 1, 0)), position(g, (1, 1, 0)))
        for wt in (1, 2):
            P = eigen.poincare_polynomial(g, position(g, (1, 1, 0)), position(g, (1, 1, 0)), wt)
            assert P is not None and P == eigen.poincare_polynomial_from_matrix(M, wt)

    def test_inputs_as_positions_sequences_or_a_precomputed_matrix(self):
        """Positions, sequences in axis order and a precomputed RT trajectory matrix give the same P; walk type 3
        is refused."""
        c = f32()
        a = eigen.poincare_polynomial(c, position(c, START_A), position(c, DIR_A), 1)
        assert a == eigen.poincare_polynomial(c, START_A, DIR_A, 1)
        M = c.trajectory_matrix(position(c, DIR_A), position(c, START_A))
        assert eigen.poincare_polynomial(c, START_A, DIR_A, 1, trajectory_matrix=M) == a
        with pytest.raises(ValueError):
            eigen.poincare_polynomial(c, position(c, START_A), position(c, DIR_A), 3)

    def test_gompertz_newton_tropical_and_off_plane(self):
        """Gompertz G^{0,2}_{2,1} (prototype bench_fast): type 1 needs the Newton polygon (χ = (x − 1/(n+1))², tie;
        None above ``max_newton_dim``); type 2 the tropical limit (tie); the off-plane ray (1,0,1) has eigenvalues ~ n
        and ~ 1, no tie for either walk type."""
        g = MeijerG(0, 2, 2, 1, 1)
        M = g.trajectory_matrix(position(g, (1, 1, 0)), position(g, (1, 1, 0)))
        P = eigen.poincare_polynomial_from_matrix(M, 1)
        assert P is not None and eigen.top_tie(P) is True
        assert eigen.poincare_polynomial_from_matrix(M, 1, max_newton_dim=1) is None
        P = eigen.poincare_polynomial_from_matrix(M, 2, max_newton_dim=0)
        assert P is not None and eigen.top_tie(P) is True
        M = g.trajectory_matrix(position(g, (1, 0, 1)), position(g, (1, 1, 0)))
        for wt in (1, 2):
            assert eigen.top_tie(eigen.poincare_polynomial_from_matrix(M, wt)) is False


    def test_nilpotent_step_matrix_raises_clear_error(self):
        """A nilpotent M(n) (charpoly x^d: every eigenvalue ≡ 0) has no Poincaré polynomial: walk type 2 raises a
        clear ValueError (R72 I7; it was a bare ``max()`` of an empty list), walk type 1 the det ≡ 0 error."""
        n = sp.Symbol("n")
        M = sp.Matrix([[0, n], [0, 0]])
        with pytest.raises(ValueError, match="nilpotent"):
            eigen.poincare_polynomial_from_matrix(M, 2)
        with pytest.raises(ZeroDivisionError):
            eigen.poincare_polynomial_from_matrix(M, 1)


class TestKnownCases:
    def test_3f2_shard6_conjugate_pair(self):
        """3F2(½) shard 6 (1,−7,1,−4,1): conjugate top pair for type 2 (moduli 1,1,0.25) → tie; type 1 (1,.25,.25):
        the pair sits below the top → no tie (README, 'Known-case tests')."""
        c = f32()
        P1 = eigen.poincare_polynomial(c, SH6_START, SH6_DIR, 1)
        P2 = eigen.poincare_polynomial(c, SH6_START, SH6_DIR, 2)
        assert eigen.top_tie(P1) is False and eigen.top_tie(P2) is True
        assert poly_moduli(P2) == pytest.approx([1, 1, 0.2514], abs=1e-3)
        assert poly_moduli(P1) == pytest.approx([1, 0.2514, 0.2514], abs=1e-3)

    def test_4f3_diagonal_repeated_roots(self):
        """4F3(½) from (1,1,1,1,2,2,2) along (1,…,1): P = (x−2)(x+2)³ (type 2), reciprocal for type 1; tie for both
        (README; RD's mp.polyroots raises NoConvergence on it)."""
        c = pFq(4, 3, HALF)
        start, direction = (1, 1, 1, 1, 2, 2, 2), (1,) * 7
        P2 = eigen.poincare_polynomial(c, start, direction, 2)
        P1 = eigen.poincare_polynomial(c, start, direction, 1)
        assert P2 / P2.leading_coefficient() == fmpq_poly([-2, 1]) * fmpq_poly([2, 1]) ** 3
        target1 = fmpq_poly([-1, 2]) * fmpq_poly([1, 2]) ** 3
        assert P1 / P1.leading_coefficient() == target1 / target1.leading_coefficient()
        assert eigen.top_tie(P1) is True and eigen.top_tie(P2) is True

    def test_zero_component_directions_match_large_n_eigenvalues(self):
        """Shard 7 along (1,3,1,0,3) and case A (directions with a zero component, where RD's coboundary got the wrong
        degree): exact moduli = eigenvalues of M(10^30) to 1e-20 (independent route); shard 7 has no tie."""
        c = f32()
        for walk_type in (1, 2):
            P = eigen.poincare_polynomial(c, SH7_START, (1, 3, 1, 0, 3), walk_type)
            assert P is not None and P.degree() == 3
            assert eigen.top_tie(P) is False
            ref = large_n_moduli(c, SH7_START, (1, 3, 1, 0, 3), walk_type)
            assert poly_moduli(P) == pytest.approx([float(m) for m in ref], rel=1e-20)
            P = eigen.poincare_polynomial(c, START_A, DIR_A, walk_type)
            ref = large_n_moduli(c, START_A, DIR_A, walk_type)
            assert poly_moduli(P) == pytest.approx([float(m) for m in ref], rel=1e-20)

    def test_agrees_with_rd_numeric_path_where_it_works(self):
        """Shard 6 (no zero components): RD's ``_exact_poincare_eigenvalues`` gives the same moduli."""
        c = f32()
        for walk_type in (1, 2):
            h = TrajectoryAttributesHandler.from_cmf(c, position(c, SH6_DIR), position(c, SH6_START),
                                                     constant=sp.log(2), walk_type=walk_type)
            rd = h._exact_poincare_eigenvalues()
            assert rd is not None
            rd_mod = [float(sp.Abs(e).evalf(30)) for e in rd]
            rd_mod = [m / rd_mod[0] for m in rd_mod]
            P = eigen.poincare_polynomial(c, SH6_START, SH6_DIR, walk_type)
            assert poly_moduli(P) == pytest.approx(rd_mod, rel=1e-12)

    def test_rd_eigenvalues_now_exact_on_case_a(self):
        """Issue 5, fixed: on case A (zero component) RD's coboundary limit gave moduli (1, 0.355, 0.045) while
        M(10^30) and the exact path give (1, 0.296, 0.0156); RD now uses the exact path."""
        c = f32()
        h = TrajectoryAttributesHandler.from_cmf(c, position(c, DIR_A), position(c, START_A),
                                                 constant=sp.log(2), walk_type=1)
        rd = [float(sp.Abs(e).evalf(30)) for e in h.sorted_eigenvalues()]
        exact = poly_moduli(eigen.poincare_polynomial(c, START_A, DIR_A, 1))
        assert exact == pytest.approx([1, 8 / 27, 1 / 64], rel=1e-12)
        assert [m / rd[0] for m in rd] == pytest.approx(exact, rel=1e-12)


# ---------------------------------------------------------------------------------------------------- digit_levels
class TestDigitLevels:
    def test_case_a_and_b(self):
        """Case A at depth 1000: levels 528 / 1806 (= 1000·log10(27/8), 1000·log10 64), matching the weak (535) and
        strong (1814) forms (meeting_followup.md check 4); case B: 434 / 5566 (weak 437, strong 5570); levels scale
        linearly with the depth."""
        c = f32()
        P = eigen.poincare_polynomial(c, START_A, DIR_A, 1)
        levels = eigen.digit_levels(P, 1000)
        assert levels == pytest.approx([1000 * math.log10(27 / 8), 1000 * math.log10(64)], abs=1e-6)
        assert levels[0] == pytest.approx(528, abs=1) and levels[-1] == pytest.approx(1806, abs=1)
        assert eigen.digit_levels(P, 2000) == pytest.approx([2 * v for v in levels])
        levels = eigen.digit_levels(eigen.poincare_polynomial(c, START_A, DIR_B, 1), 1000)
        assert levels[0] == pytest.approx(434, abs=1) and levels[-1] == pytest.approx(5566, abs=1)

    def test_levels_of_known_polynomials(self):
        """Distinct moduli only (four roots of modulus 1 → one level); top ties with lower roots; a 1e-30 near tie is
        a distinct level ≈ 1e-30·N/ln 10; constant / linear polynomials have no level."""
        assert eigen.digit_levels(prod([-4, 1], [1, 0, 1], [-1, 1], [-1, 1]), 10) == pytest.approx([10 * math.log10(4)])
        assert eigen.digit_levels(prod([-4, 0, 1], [1, 0, 1]), 1) == pytest.approx([math.log10(2)])
        assert eigen.digit_levels(prod([5, -2, 1], [5, -4, 1], [-1, 1]), 1) == pytest.approx([0.5 * math.log10(5)])
        levels = eigen.digit_levels(prod([-(E + 1), E], [-1, 1]), 10 ** 30)
        assert len(levels) == 1 and levels[0] == pytest.approx(1 / math.log(10), rel=1e-6)
        assert eigen.digit_levels(fmpq_poly([-2, 1]), 1000) == []
        assert eigen.digit_levels(fmpq_poly([5]), 1000) == []


# ---------------------------------------------------------------------------------------------------------- timing
class TestTiming:
    CASES = [  # (cmf factory, start, direction) — prototype bench_fast: 0.07–4.4 ms end to end
        (f32, SH6_START, SH6_DIR),
        (f32, START_A, DIR_A),
        (lambda: pFq(4, 3, HALF), (1, 1, 1, 1, 2, 2, 2), (1,) * 7),
        (lambda: pFq(4, 3, sp.Rational(1, 4)), [HALF] * 4 + [sp.Rational(3, 2)] * 3, (5, 6, 7, 8, 17, 18, 8)),
    ]

    def test_under_50ms(self):
        """P + top_tie + digit_levels from the RT trajectory matrix (built once outside the timing, as the
        handler holds it): < 50 ms per call and walk type (generous; measured 0.07–4.4 ms)."""
        for factory, start, direction in self.CASES:
            c = factory()
            M = c.trajectory_matrix(position(c, direction), position(c, start))
            for wt in (1, 2):
                best = math.inf
                for _ in range(3):
                    t = time.perf_counter()
                    P = eigen.poincare_polynomial(c, start, direction, wt, trajectory_matrix=M)
                    eigen.top_tie(P)
                    eigen.digit_levels(P, 1000)
                    best = min(best, time.perf_counter() - t)
                assert best < 0.05, (start, direction, wt)


# ------------------------------------------------------------------------------------------------------ big (slow)
F87_START = [5] + [2] * 7 + [4] * 7
F87_DIR = (41, 17, 16, 15, 14, 13, 12, 11, 24, 25, 26, 27, 28, 29, 30)


@SLOW
class TestBigCMF:
    @pytest.mark.timeout(240)
    def test_8f7_ties(self):
        """8F7(1) r03 (ζ(5) seed): tie for walk type 1 (double root of a squared cubic), none for type 2; 8F7(−1)
        along the same direction: tie for both (type 2: top pair ±iμ).  RD's polyroots raised NoConvergence here."""
        c = pFq(8, 7, 1)
        M = c.trajectory_matrix(position(c, F87_DIR), position(c, F87_START))
        P1 = eigen.poincare_polynomial(c, F87_START, F87_DIR, 1, trajectory_matrix=M)
        P2 = eigen.poincare_polynomial(c, F87_START, F87_DIR, 2, trajectory_matrix=M)
        assert eigen.top_tie(P1) is True and eigen.top_tie(P2) is False
        c = pFq(8, 7, -1)
        M = c.trajectory_matrix(position(c, F87_DIR), position(c, F87_START))
        for wt in (1, 2):
            assert eigen.top_tie(eigen.poincare_polynomial(c, F87_START, F87_DIR, wt, trajectory_matrix=M)) is True
