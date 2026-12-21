"""Fast ψ₁ / ζ(2, ·) at arguments with denominator 3 (R33 part a).

arb's ``polygamma``, Hurwitz ``zeta`` and ``dirichlet_l`` all use Euler–Maclaurin
for ψ₁(1/3): 1.4 s / 35 MB at 10 000 digits, 62 s / ~1 GB at 50 000
(``context/investigations/big_walk_memory`` §11).  RD evaluates them instead from

    ψ₁(1/3) − ψ₁(2/3) = 18/(π√3) · (S + 4ζ(3)/3),   S = Σ 1/(n³ C(2n,n)) = ½·₄F₃(1,1,1,1; 2,2,3/2; ¼),
    ψ₁(1/3) + ψ₁(2/3) = 4π²/3,

plus the recurrence ψ₁(x + 1) = ψ₁(x) − 1/x² for other residues p/3 + n
(0.06 s / 4 MB at 50 000 digits).  These tests pin the values (against mpmath and
arb's generic routine, at several precisions) and the speed.
"""

import time

import pytest
import sympy as sp
from flint import acb, arb, ctx, fmpq

from dreamer.utils.constants.high_precision import arb_value
from dreamer.utils.constants.rational_polygamma import trigamma_third

R = sp.Rational
ARGS = [R(1, 3), R(2, 3), R(4, 3), R(5, 3), R(13, 3), R(-1, 3), R(-5, 3), R(-22, 3)]


def _agree(a, b):
    d = abs(a - b)
    return float("inf") if d == 0 else float(-sp.log(d / abs(b), 10).evalf(20))


def test_agrees_with_sympy():
    """ψ₁(a) and ζ(2, a) at residues 1/3, 2/3, after the upward (13/3) and downward (−5/3, −22/3) recurrences, and
    the L(2, χ₋₃) combination RD uses as a target, are correct to 1000 digits."""
    exprs = [sp.polygamma(1, a) for a in ARGS] + [sp.zeta(2, a) for a in ARGS if a > 0]   # Hurwitz ζ only for a > 0
    exprs.append((sp.polygamma(1, R(1, 3)) - sp.polygamma(1, R(2, 3))) / 9)
    bad = [e for e in exprs if _agree(arb_value(e, 1000), e.evalf(1030)) < 1000]
    assert bad == []


def test_agrees_with_arb_generic_route():
    """The fast ψ₁(p/3) ball overlaps arb's generic Euler–Maclaurin ball and has full accuracy, at 30 and 3000
    digits."""
    old = ctx.prec
    try:
        for digits in (30, 3000):
            ctx.prec = int(digits * 3.33) + 64
            for a in (R(1, 3), R(2, 3), R(7, 3), R(-4, 3)):
                fast = trigamma_third(int(a.p), int(a.q))
                generic = acb(arb(fmpq(int(a.p), int(a.q)))).polygamma(acb(1)).real
                assert fast.overlaps(generic), (a, digits)
                assert fast.rel_accuracy_bits() >= ctx.prec - 32, (a, digits)
    finally:
        ctx.prec = old


def test_only_denominator_three():
    """trigamma_third rejects a denominator other than 3 and an integer."""
    with pytest.raises(ValueError):
        trigamma_third(1, 4)
    with pytest.raises(ValueError):
        trigamma_third(3, 3)                       # an integer is not p/3


@pytest.mark.timeout(120)
def test_fast_at_high_precision():
    """ψ₁(1/3) and ζ(2, 2/3) at 30 000 digits take the fast route (Euler–Maclaurin ≈ 15 s each)."""
    t = time.perf_counter()
    arb_value(sp.polygamma(1, R(1, 3)), 30_000)
    arb_value(sp.zeta(2, R(2, 3)), 30_000)
    assert time.perf_counter() - t < 2           # fast route ≈ 0.05 s
