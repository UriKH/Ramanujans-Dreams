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
        col = [sp.Integer(1), sp.Rational(1, 3), sp.Rational(-5, 6)]
        ic = sc.IntegerColumn.from_rationals(col)
        assert ic.a == [6, 2, -5] and ic.denominator == 6

    def test_zero_column_raises(self):
        with pytest.raises(ValueError):
            sc.IntegerColumn.from_rationals([sp.Integer(0), sp.Integer(0)])


class TestFormDigits:
    @pytest.mark.parametrize("form", [STRONG_A, WEAK_A])
    def test_matches_mpmath(self, column_a, form):
        ic = sc.IntegerColumn.from_rationals(column_a)
        P = 4000
        s = sc.form_score(ic, form, sc.scaled_constant(sp.log(2), P), P)
        assert s.resolved
        assert s.digits == pytest.approx(_mp_digits(column_a, form, 5000), abs=1e-6)

    def test_strong_and_weak_accuracy(self, column_a):
        """The two forms of case A hold ≈ 1814 and ≈ 535 digits (meeting_followup.md)."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        lint = sc.scaled_constant(sp.log(2), 4000)
        assert sc.form_score(ic, STRONG_A, lint, 4000).digits == pytest.approx(1814, abs=3)
        assert sc.form_score(ic, WEAK_A, lint, 4000).digits == pytest.approx(535, abs=3)

    def test_unresolved_below_precision(self, column_a):
        """At P below the form's accuracy the error is the constant's rounding: digits are only a lower bound."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        s = sc.form_score(ic, STRONG_A, sc.scaled_constant(sp.log(2), 1000), 1000)
        assert not s.resolved and s.digits >= 1000 - 1

    def test_zero_denominator_is_none(self):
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
