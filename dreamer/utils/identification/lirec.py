"""
LIReC as a candidate generator of the identification pipeline (``identification.ENGINE = "lirec"``).

It answers the same question as :func:`dreamer.utils.identification.lattice.relations` — "integer forms (p, q) with
p·v / q·v ≈ L holding to about w digits" — by LIReC's ``identify`` on the constant and the column at w digits.  The
user chooses the engine (user 2026-11-30); for a scalar target the pipeline calls LIReC main's way (see
:func:`dreamer.utils.identification.pipeline._identify_lirec`), and its answers pass the pipeline's checks.  LIReC's
PSLQ tolerance is 2^−(τ·prec) (τ = LIReC's ``PRECISION_RATIO``), so a call at w digits returns only relations holding
≥ τ·w digits (:func:`visible_digits`), the smallest-coefficient one; measured, it never beats LLL.
LIReC's PSLQ is bounded by :mod:`dreamer.utils.constants.lirec_pslq_bound` (imported for its side effect).
"""
import math
from typing import List

import mpmath as mp
import sympy as sp

from dreamer.utils.constants import lirec_pslq_bound  # noqa: F401  (bounds LIReC's PSLQ)
from dreamer.utils.constants.high_precision import high_precision
from dreamer.utils.identification.scoring import Form, IntegerColumn
from dreamer.utils.logger import Logger


def relations(column: IntegerColumn, constant: sp.Expr, weight: int) -> List[Form]:
    """
    Candidate forms from LIReC at ``weight`` digits (:func:`_relations`), leaving the caller's global mpmath precision
    as it was: LIReC sets mp.dps to its input precision and never restores it — in ``identify`` (``poly_get``) and
    again when a relation is printed — which slowed everything after it in the process (R39).
    :param column: The column as integers.
    :param constant: Target L.
    :param weight: LIReC's input precision in digits.
    :return: As :func:`_relations`.
    """
    prec = mp.mp.prec
    try:
        return _relations(column, constant, weight)
    finally:
        mp.mp.prec = prec


def visible_digits(weight: int) -> float:
    """
    The fewest digits a relation must hold for a LIReC call at ``weight`` digits to report it: τ·w, τ = LIReC's
    ``PRECISION_RATIO`` (its PSLQ tolerance is 2^−(τ·prec), ``LIReC/lib/pslq_utils.py``).
    :param weight: LIReC's input precision in digits.
    :return: τ·w.
    """
    from LIReC.lib.pslq_utils import PRECISION_RATIO
    return PRECISION_RATIO * weight


def _plain_inputs(column: IntegerColumn, constant: sp.Expr, weight: int) -> list:
    """
    The constant and the column ratios v_i / v_ref as sympy Floats at ``max(weight, 15)`` digits — what LIReC would
    have to parse.
    :param column: The column as integers.
    :param constant: Target L.
    :param weight: Digits.
    :return: [L, v_i / v_ref for i ≠ ref].
    """
    a, k = column.a, column.k
    ref = next(i for i in range(k) if a[i] != 0)
    digits = max(int(weight), 15)
    return [high_precision(sp.sympify(constant), digits)] + \
           [sp.Rational(a[i], a[ref]).evalf(digits) for i in range(k) if i != ref]


def _lirec_inputs(column: IntegerColumn, constant: sp.Expr, weight: int) -> list:
    """
    :func:`_plain_inputs` as the ``PreciseConstant``s LIReC builds from them itself (``LIReC/db/access.py:277``: the
    value, precision = the count of digits in its string, name ``c<i>``), so LIReC skips parsing each ≈ 2000-digit
    string with sympy's ``parse_expr`` (``access.py:270``, ≈ 20% of LIReC's time) and its answers are unchanged (R40).
    :param column: The column as integers.
    :param constant: Target L.
    :param weight: Digits.
    :return: The PreciseConstants, in the same order.
    """
    from LIReC.lib.pslq_utils import PreciseConstant
    return [PreciseConstant(v, len(str(v).replace('.', '').rstrip('0')), f'c{i}')
            for i, v in enumerate(_plain_inputs(column, constant, weight))]


def _relations(column: IntegerColumn, constant: sp.Expr, weight: int) -> List[Form]:
    """
    Candidate forms from LIReC at ``weight`` digits.
    :param column: The column as integers (only ratios matter: forms are homogeneous).
    :param constant: Target L.
    :param weight: LIReC's input precision in digits (the pipeline's weight).
    :return: Integer forms (p, q) in column order, primitive, with q·v > 0; empty when LIReC finds nothing.
    """
    from LIReC.db.access import db
    a, k = column.a, column.k
    ref = next(i for i in range(k) if a[i] != 0)            # the entry LIReC sees as "1"
    others = [i for i in range(k) if i != ref]
    values = _lirec_inputs(column, constant, weight)
    try:
        res = db.identify(values)
    except Exception as exc:  # noqa: BLE001 — LIReC failures are "no candidate"
        Logger(f'LIReC failed: "{exc}"', Logger.Levels.debug).log()
        return []
    syms = sp.symbols(f"c:{k}")[1:]                          # LIReC's names for the non-reference entries
    position = {sp.Integer(1): ref, **{s: i for s, i in zip(syms, others)}}
    out = []
    for r in res or []:
        try:
            r.include_isolated = 0
            expr = sp.nsimplify(str(r).rsplit(" ", 1)[0], rational=True)
            num, den = sp.fraction(sp.together(expr))
            p, q = [sp.Integer(0)] * k, [sp.Integer(0)] * k
            for target, poly in ((p, num), (q, den)):
                for term, coef in sp.expand(poly).as_coefficients_dict().items():
                    if term not in position:
                        raise ValueError(f"non-linear term {term}")
                    target[position[term]] += sp.Rational(coef)
            scale = math.lcm(*(int(sp.Rational(x).q) for x in p + q))
            ints = [int(sp.Rational(x) * scale) for x in p + q]
            g = math.gcd(*ints)
            if g == 0:
                continue
            ints = [x // g for x in ints]
            pi, qi = tuple(ints[:k]), tuple(ints[k:])
            den_v = column.dot(qi)
            if den_v == 0:
                continue
            if den_v < 0:
                pi, qi = tuple(-x for x in pi), tuple(-x for x in qi)
            out.append((pi, qi))
        except Exception as exc:  # noqa: BLE001 — an unparsable LIReC result is skipped
            Logger(f"LIReC result not usable as a form ({exc}): {r}", Logger.Levels.debug).log()
    return out
