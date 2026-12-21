"""The target constant is always evaluated by the faster engine (R32).

Benchmark (``context/investigations/big_walk_memory`` §10): arb is faster than
mpmath (sympy ``evalf``) for every supported constant from 100 digits on
(median 3–10×; equal at 15 digits), except arb's own ``polylog``, which is
17 s at 10 000 digits and > 30 min at 30 000 for Li₃(½) (mpmath 0.4 s / 2.8 s).
RD therefore evaluates Li_s(z) as z·ₛ₊₁Fₛ(1,…,1; 2,…,2; z) with arb (0.05 s /
0.19 s), falling back to arb's ``polylog`` when that ball is not accurate
enough (|z| near 1).  These tests pin that:

  - the polylog route agrees with sympy, also near |z| = 1, and is fast at
    30 000 digits;
  - identification, δ and the form checks never evaluate the target constant
    with ``evalf`` (mpmath) at ≥ 100 digits — they use ``high_precision``.
"""

import time

import pytest
import sympy as sp
from sympy.core.evalf import EvalfMixin

from ramanujantools import Position
from ramanujantools.cmf import pFq

from dreamer.utils.constants.high_precision import arb_value
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler


def _agree(a, b):
    d = abs(a - b)
    return float("inf") if d == 0 else float(-sp.log(d / abs(b), 10).evalf(20))


def test_polylog_agrees_with_sympy():
    """Li_s(z) by the hypergeometric route is correct to 1000 digits: small z, negative z, and z near 1 (where the
    route falls back to arb's polylog)."""
    cases = [(1, sp.Rational(1, 3)), (3, sp.Rational(-1, 2)), (3, sp.Rational(9, 10)), (4, sp.Rational(99, 100))]
    bad = [(s, z) for s, z in cases
           if _agree(arb_value(sp.polylog(s, z), 1000), sp.polylog(s, z).evalf(1030)) < 1000]
    assert bad == []


@pytest.mark.timeout(120)
def test_polylog_is_fast_at_high_precision():
    """Li₃(½) at 30 000 digits takes the hypergeometric route (arb's own polylog: > 30 min)."""
    t = time.perf_counter()
    arb_value(sp.polylog(3, sp.Rational(1, 2)), 30_000)
    assert time.perf_counter() - t < 10          # hypergeometric route ≈ 0.2 s; arb's polylog > 30 min


@pytest.fixture
def no_mpmath_constant(monkeypatch):
    """Fail if an expression containing the target log 2 is evaluated by evalf at ≥ 100 digits.

    (``log`` of a numeric error, e.g. ``-log(err, 10)`` in ``_form_correct_digits``, is not the constant.)"""
    original = EvalfMixin.evalf

    def guarded(self, n=15, *args, **kwargs):
        if n >= 100 and getattr(self, "has", None) and self.has(sp.log(2)):
            raise AssertionError(f"evalf({n}) of {self} — the constant must go through high_precision")
        return original(self, n, *args, **kwargs)
    monkeypatch.setattr(EvalfMixin, "evalf", guarded)
    monkeypatch.setattr(EvalfMixin, "n", guarded)


def _log2_handler(walk_type):
    cmf = pFq(2, 1, -1)
    P = lambda d: Position({sp.Symbol(k): sp.Integer(v) for k, v in d.items()})
    m = cmf.trajectory_matrix(P({"x0": 1, "x1": 2, "y0": 3}), P({"x0": 1, "x1": 1, "y0": 3}))
    return TrajectoryAttributesHandler(m, sp.log(2), walk_depth=500, walk_type=walk_type)


@pytest.mark.parametrize("walk_type", [1, 2])
def test_identification_and_delta_never_use_evalf_for_the_constant(walk_type, no_mpmath_constant):
    """Identification, δ and the form score of a log 2 walk (types 1 and 2) never evaluate the constant with evalf at
    ≥ 100 digits, and still identify (δ in (−1, 1), > 50 correct digits)."""
    h = _log2_handler(walk_type)
    assert h.identified()
    assert -1 < float(h.delta()) < 1
    # the form's digits as the identification pipeline scores them (exact integers, constant via high_precision;
    # the old ``_form_correct_digits`` of the LIReC path is gone on feat/identify-lll)
    from dreamer.utils.identification import scoring as sc
    values, _ = h._effective_walk_values(500)
    ic = sc.IntegerColumn.from_rationals([sp.Rational(v) for v in values])
    form = ([int(x) for x in h.p_vector()], [int(x) for x in h.q_vector()])
    assert sc.form_score(ic, form, sc.scaled_constant(sp.log(2), 2000), 2000).digits > 50
