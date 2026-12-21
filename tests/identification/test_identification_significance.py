"""Numerics: significance of an LLL relation against chance (``dreamer.utils.identification.significance``).

A relation c of height H among n numbers holds by chance to about (n−1)·log10 H digits; the excess E over the exact
chance level makes 10^−E the expected number of chance relations as good.  Accept iff K·M·10^−E < α (K: look-elsewhere
over heights, M: lattices searched).  Derivation and verification:
``context/investigations/identify_lll/significance/significance.ipynb``.
"""
import random
import time

import mpmath as mp
import pytest
import sympy as sp

from dreamer.utils.identification import lattice as lt
from dreamer.utils.identification import scoring as sc
from dreamer.utils.identification import significance as sg
from identification_cases import STRONG_A, WEAK_A


class TestLookElsewhere:
    def test_k_value_and_threshold(self):
        """K = n(ψ(H+3/2) − ψ(3/2)) = 166 for n = 6, H = 10^12; E* = log10(K·M/α) = 8.2 per trajectory, 14.2 per run
        of 10^6 lattices (α = 1e−6) — the notebook's numbers."""
        assert sg.look_elsewhere(6, 10 ** 12) == pytest.approx(166, abs=1)
        assert sg.required_excess(6, 10 ** 12, lattices=1, alpha=1e-6) == pytest.approx(8.2, abs=0.05)
        assert sg.required_excess(6, 10 ** 12, lattices=10 ** 6, alpha=1e-6) == pytest.approx(14.2, abs=0.05)


class TestGlobalPrecision:
    """R39: the threshold must not depend on, or change, the caller's global mpmath precision (LIReC leaves it at its
    input precision; a caller may set anything)."""

    @pytest.fixture(autouse=True)
    def _restore_dps(self):
        old = mp.mp.prec
        yield
        mp.mp.prec = old

    def test_independent_of_and_fast_at_any_global_precision(self):
        """Same K at dps 3, 15, 1000; fast at 20 000 (ψ there takes seconds) and the caller's dps left unchanged."""
        values = []
        for dps in (3, 15, 1000):
            mp.mp.dps = dps
            values.append(sg.look_elsewhere(6, 10 ** 6 + dps))
        mp.mp.dps = 15
        assert values == [sg.look_elsewhere(6, 10 ** 6 + d) for d in (3, 15, 1000)]
        mp.mp.dps = 20000
        t0 = time.perf_counter()
        sg.look_elsewhere(6, 10 ** 9 + 7)
        assert time.perf_counter() - t0 < 0.5
        assert mp.mp.dps == 20000


class TestExcess:
    def test_genuine_forms_are_significant(self, column_a):
        """Case A: excess 1794 (strong) and ≈ 527 (weak), as in the notebook."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        lint = sc.scaled_constant(sp.log(2), 4000)
        strong = sg.excess(ic, STRONG_A, lint, 4000)
        weak = sg.excess(ic, WEAK_A, lint, 4000)
        assert strong == pytest.approx(1794, abs=5)               # notebook: E = 1794 on A
        assert weak == pytest.approx(527, abs=10)                 # notebook: E ≈ 527 on A

    def test_chance_relations_are_not(self):
        """LLL on random numbers (no true relation): every relation's excess stays below the per-trajectory bar."""
        rng = random.Random(0)
        bar = sg.required_excess(6, 10 ** 12, lattices=1, alpha=1e-6)
        worst = -1e9
        for _ in range(30):
            col = [sp.Integer(1)] + [sp.Rational(rng.getrandbits(1200), 2 ** 1200) for _ in range(2)]
            ic = sc.IntegerColumn.from_rationals(col)
            lint = sc.scaled_constant(sp.log(2), 400)
            for f in lt.relations(ic, [lint], 400, weight=60):
                worst = max(worst, sg.excess(ic, f, lint, 400))
        assert worst < bar

    def test_wrong_constant_is_not(self, column_a):
        """Target log 3 on a log 2 trajectory: nothing LLL returns is significant."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        lint = sc.scaled_constant(sp.log(3), 2000)
        bar = sg.required_excess(6, 10 ** 12, lattices=1, alpha=1e-6)
        es = [sg.excess(ic, f, lint, 2000) for w in (100, 300) for f in lt.relations(ic, [lint], 2000, weight=w)]
        assert es and max(es) < bar


class TestRegression:
    def test_huge_height_is_finite(self, column_a):
        """Regression: a basis vector with ~200-digit coefficients overflowed H·(H+1) to a float → E = inf."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        lint = sc.scaled_constant(sp.log(2), 1100)
        forms = [f for f in lt.relations(ic, [lint], 1100, weight=1000)
                 if max(abs(x) for x in f[0] + f[1]) > 10 ** 100]
        assert forms
        for f in forms:
            e = sg.excess(ic, f, lint, 1100)
            assert e == e and abs(e) < 1e6
            assert not sg.is_significant(ic, f, lint, 1100, 1, 1e-6)


class TestCapFactor:
    """K evaluated at the candidate's own height undercounts when one lattice is searched at many weights
    (``significance_assumptions/``: 40 weights → 1.9–3.0× nominal).  The cap factor 1 + ln(K(H_cap)/K(1)) restores the
    guarantee for any search pattern at a cost of ≤ ~1 digit (user-approved 2026-11-20)."""

    def test_cap_costs_at_most_about_one_digit(self):
        """The cap factor raises the bar by > 0 and ≤ 1.1 digits for H_cap = 10^700."""
        plain = sg.required_excess(6, 10 ** 3, lattices=10 ** 8, alpha=1e-6)
        capped = sg.required_excess(6, 10 ** 3, lattices=10 ** 8, alpha=1e-6, height_cap=10 ** 700)
        assert 0 < capped - plain <= 1.1

    def test_dependence_excess_of_the_column(self, column_a):
        """The column alone: (17, −10, 1) is a significant dependence of case A (≈ 532 digits)."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        e = sg.dependence_excess(ic, (17, -10, 1))
        assert e > sg.required_excess(3, 17, lattices=10 ** 8, alpha=1e-6, height_cap=10 ** 1000)
        assert sg.dependence_excess(ic, (1, 1, 1)) < 0


def test_excess_from_score_equals_the_direct_excess(column_a):
    """The pipeline's shortcut (excess from the already computed score) equals :func:`significance.excess`."""
    ic = sc.IntegerColumn.from_rationals(column_a)
    lint = sc.scaled_constant(sp.log(2), 4000)
    for form in (STRONG_A, WEAK_A):
        s = sc.form_score(ic, form, lint, 4000, with_delta=False)
        fast = sg.excess_from_score(ic, form, s.digits, s.den_abs, float(sp.log(2)))
        assert fast == pytest.approx(sg.excess(ic, form, lint, 4000), abs=1e-6)
