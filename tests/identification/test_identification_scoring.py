"""Unit + numerics: integer scoring of a form (p, q) on a walk column (``dreamer.utils.identification.scoring``).

Scoring is exact big-integer arithmetic: the column as integers a (common denominator), the constant once as
Lint = round(L·10^P).  Reference values are computed independently with mpmath at a precision far above the form's
accuracy.
"""
import math

import mpmath as mp
import pytest
import sympy as sp

from dreamer.utils.identification import scoring as sc
from identification_cases import STRONG_A, WEAK_A


def _mp_digits(col, form, dps):
    """Correct digits −log10|p·v/q·v − log 2| with mpmath at ``dps`` digits (reference)."""
    p, q = form
    num = sum(sp.Integer(x) * c for x, c in zip(p, col))
    den = sum(sp.Integer(x) * c for x, c in zip(q, col))
    r = sp.Rational(num, den)
    with mp.workdps(dps):
        return float(-mp.log10(abs(mp.mpf(int(r.p)) / int(r.q) - mp.log(2))))


class TestIntegerColumn:
    def test_common_denominator_is_exact(self):
        """Exact integers over one common denominator; an all-zero column is refused."""
        col = [sp.Integer(1), sp.Rational(1, 3), sp.Rational(-5, 6)]
        ic = sc.IntegerColumn.from_rationals(col)
        assert ic.a == [6, 2, -5] and ic.denominator == 6
        with pytest.raises(ValueError):
            sc.IntegerColumn.from_rationals([sp.Integer(0), sp.Integer(0)])


class TestFormDigits:
    def test_matches_mpmath(self, column_a):
        """Integer scoring equals an independent mpmath evaluation to 1e-6 digits: strong ≈ 1814, weak ≈ 535."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        P = 4000
        lint = sc.scaled_constant(sp.log(2), P)
        for form, expected in ((STRONG_A, 1814), (WEAK_A, 535)):
            s = sc.form_score(ic, form, lint, P)
            assert s.resolved
            assert s.digits == pytest.approx(_mp_digits(column_a, form, 5000), abs=1e-6)
            assert s.digits == pytest.approx(expected, abs=3)

    def test_unresolved_below_precision(self, column_a):
        """At P below the form's accuracy the error is the constant's rounding: digits are only a lower bound."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        s = sc.form_score(ic, STRONG_A, sc.scaled_constant(sp.log(2), 1000), 1000)
        assert not s.resolved and s.digits >= 1000 - 1

    def test_zero_denominator_is_none(self):
        """q·v = 0: no score (never a division by zero or a fake δ)."""
        ic = sc.IntegerColumn.from_rationals([sp.Integer(1), sp.Integer(1)])
        assert sc.form_score(ic, ((1, 0), (1, -1)), sc.scaled_constant(sp.log(2), 50), 50) is None


class TestDelta:
    def test_matches_definition(self, column_a):
        """δ = −1 + digits / log10 Q, with Q the reduced denominator of p·v / q·v."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        s = sc.form_score(ic, STRONG_A, sc.scaled_constant(sp.log(2), 4000), 4000)
        p, q = STRONG_A
        r = sp.Rational(sum(sp.Integer(x) * c for x, c in zip(p, column_a)),
                        sum(sp.Integer(x) * c for x, c in zip(q, column_a)))
        expected = -1 + _mp_digits(column_a, STRONG_A, 5000) / math.log10(int(r.q))
        assert s.delta == pytest.approx(expected, abs=1e-9)
        assert s.delta == pytest.approx(-0.2252, abs=2e-3)       # meeting_followup.md, case A strong form


class TestFlintArithmetic:
    """Big-integer work in python-flint (user 2026-12-05: "Always use flint rather than slow python
    implementations!"): exactly the results of the pure-Python formulas, on numbers of ~50k digits."""

    @staticmethod
    def _column(seed, k=3, digits=50_000):
        import random
        rnd = random.Random(seed)
        return sc.IntegerColumn(a=[rnd.randrange(10 ** (digits - 1), 10 ** digits) for _ in range(k)], denominator=1)

    def test_form_score_delta_equals_python_gcd(self):
        """FLINT reduced denominator of p·v/q·v equals Python's gcd on 50k-digit integers."""
        col = self._column(1)
        form = ((3, -7, 11), (5, 2, -9))
        lint = sc.scaled_constant(sp.log(2), 3000)
        s = sc.form_score(col, form, lint, 3000, with_delta=True)
        num, den = col.dot(form[0]), col.dot(form[1])
        assert s.denominator == abs(den // math.gcd(num, den))
        assert isinstance(s.denominator, int)

    def test_form_score_common_factor(self):
        """A large common factor of p·v and q·v (the case the consolidation pass exists for) is found exactly."""
        g = 10 ** 877 + 3
        col = sc.IntegerColumn(a=[g * 7, g * 11, g * 13], denominator=1)
        s = sc.form_score(col, ((1, 0, 0), (0, 1, 1)), sc.scaled_constant(sp.Rational(7, 24), 100), 100,
                          with_delta=True)
        assert s.denominator == 24

    def test_form_converges_equals_python_cross_products(self):
        """FLINT convergence test equals the exact Fraction comparison on 50k-digit columns."""
        from fractions import Fraction
        from dreamer.utils.identification.pipeline import form_converges
        cols = {d: self._column(d) for d in (900, 950, 999, 1000)}
        form = ((1, 2, 3), (4, 5, 6))
        vals = [Fraction(cols[d].dot(form[0]), cols[d].dot(form[1])) for d in sorted(cols)]
        for bound in (sp.Rational(1, 10 ** 3), sp.Rational(1, 10 ** 30)):
            expect = (len(set(vals)) > 1
                      and all(abs(a - b) < Fraction(int(bound.p), int(bound.q)) for a, b in zip(vals, vals[1:])))
            assert form_converges(cols, form, bound) == expect
