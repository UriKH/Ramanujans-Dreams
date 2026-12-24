"""
Exact integer scoring of a form (p, q) on a walk column.

A walk column v of rationals is held as integers a = v·den (common denominator; forms are homogeneous, so p·v/q·v =
p·a/q·a).  The constant is held once as Lint = round(L·10^P).  Then

    |p·a/q·a − L| = |(p·a)·10^P − Lint·(q·a)| / (|q·a|·10^P)  +  O(10^−P),

so the correct digits of a form need only big-integer products and bit lengths — no rationals, no mpmath at
thousands of digits.  The O(10^−P) term is the rounding of Lint (|Lint − L·10^P| ≤ 1): with e = |(p·a)·10^P −
Lint·(q·a)| the true scaled error lies in [e − |q·a|, e + |q·a|].  A score is *resolved* when e ≥ 2|q·a|: then the
true error is within a factor [½, 3/2] of the measured one (digits correct to log10 2 ≈ 0.3).  Otherwise the form holds
to at least about P digits and P must be raised to measure it.

**Stable scores** (R98).  The digits of a resolved score still move with P: by up to 0.3 near e = 2|q·a| (the rounding
of Lint) and in the last float bits elsewhere (|Δ| ≤ 2.9e−11 measured, the rounding of :func:`log10_int`).  A score is
*stable* when e ≥ 10^``STABLE_MARGIN``·|q·a| and its digits are the double nearest to P + log10|q·a| − log10 e
(:func:`stable_digits`): the true value then moves by ≤ 10^−40 with P, far below a double's last bit (≈ 10^−11 at
10^4–10^5 digits), so every P ≥ digits + ``STABLE_MARGIN`` gives the same double (except a value within 10^−34 of a
rounding boundary).

**Arithmetic** (R89).  The column's entries are Python ints (the public interface), mirrored as FLINT ``fmpz``; the
products, sums, divisions and gcds on them run in FLINT (10–30× faster than Python's on numbers of 10^4–10^5 digits)
and are converted back to Python ints — exactly the same integers as the pure-Python formulas
(``tests/identification/test_fmpz_arithmetic.py``).
"""
import math
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import List, Optional, Sequence, Tuple

import sympy as sp
from flint import fmpq, fmpz

from dreamer.utils.constants.high_precision import high_precision

Form = Tuple[Tuple[int, ...], Tuple[int, ...]]

_LOG10_2 = math.log10(2)


def log10_int(x: int) -> float:
    """
    log10 of a positive integer of any size, to double precision, without converting the whole integer to float.
    :param x: Positive integer.
    :return: log10(x).
    """
    b = x.bit_length()
    if b <= 1000:
        return math.log10(x)
    s = b - 64
    return math.log10(x >> s) + s * _LOG10_2


@dataclass(frozen=True)
class IntegerColumn:
    """
    A walk column as integers: ``a = v · denominator`` (exact).
    :ivar a: The integer entries.
    :ivar denominator: The common denominator of the rational column.
    """
    a: List[int]
    denominator: int

    @classmethod
    def from_rationals(cls, column: Sequence) -> "IntegerColumn":
        """
        Exact integer form of a column of rationals.
        :param column: Walk column: sympy Rationals, or FLINT ``fmpq`` / ``fmpz`` / Python ints (the FLINT walk column).
        :raises ValueError: When every entry is 0 (no form is defined).
        :return: The integer column.
        """
        if all(isinstance(c, (fmpq, fmpz, int)) for c in column):      # FLINT column (R89): no sympy round trip
            rats = [c if isinstance(c, fmpq) else fmpq(c) for c in column]
            if not any(rats):
                raise ValueError("walk column is identically zero")
            return cls._from_pq([(r.p, r.q) for r in rats])
        rats = [sp.Rational(c) for c in column]
        if not any(rats):
            raise ValueError("walk column is identically zero")
        return cls._from_pq([(fmpz(int(r.p)), fmpz(int(r.q))) for r in rats])

    @classmethod
    def _from_pq(cls, pq: Sequence) -> "IntegerColumn":
        """
        The integer column of reduced fractions p/q (q > 0), in FLINT: den = lcm(q), a = p·(den / q).
        :param pq: (p, q) per entry as ``fmpz``.
        :return: The integer column (Python ints).
        """
        den = fmpz(1)
        for _, q in pq:
            den = den.lcm(q)
        return cls([int(p * (den // q)) for p, q in pq], int(den))

    @cached_property
    def amax(self) -> int:
        """
        The column's scale (cached).
        :return: The largest |a_i|.
        """
        return max(abs(x) for x in self.a)

    @cached_property
    def log10_norm_ratio(self) -> float:
        """
        The column's norm ratio (cached; used by the significance count).
        :return: log10(‖a‖₂ / max|a|).
        """
        return 0.5 * log10_int(int(sum((x * x for x in self.fmpz_entries), fmpz(0)))) - log10_int(self.amax)

    @cached_property
    def fmpz_entries(self) -> List[fmpz]:
        """
        The entries as FLINT integers (cached; the column's big-integer work runs on these).
        :return: ``[fmpz(a_i)]``.
        """
        return [fmpz(x) for x in self.a]

    @property
    def k(self) -> int:
        """
        The column's length.
        :return: Number of entries.
        """
        return len(self.a)

    def dot(self, coefficients: Sequence[int]) -> int:
        """
        Exact c·a.
        :param coefficients: Integer coefficients (one per entry; extra entries on either side are ignored, as ``zip``).
        :return: The integer c·a (a Python int).
        """
        acc = fmpz(0)
        for c, x in zip(coefficients, self.fmpz_entries):
            c = int(c)
            if c:
                acc += c * x
        return int(acc)


def scaled_constant(constant: sp.Expr, precision: int) -> int:
    """
    round(L·10^P) as an exact integer, from an arb/evalf value with guard digits.
    :param constant: Target constant (sympy expression).
    :param precision: P, decimal digits after the point.
    :return: Lint with |Lint − L·10^P| ≤ 1.
    """
    return lint_from_mpf(high_precision(sp.sympify(constant), int(precision) + 10)._mpf_, int(precision))


def lint_from_mpf(mpf: tuple, precision: int) -> int:
    """
    round(x·10^P) of a binary float (sign, mantissa, exponent, bits), in integer arithmetic.
    :param mpf: ``value._mpf_`` of a sympy Float / mpmath mpf.
    :param precision: P.
    :raises ValueError: When P < 0.
    :return: The rounded integer (exact rounding of the binary value).
    """
    if int(precision) < 0:
        raise ValueError(f"precision must be non-negative, got {precision}")
    sign, man, exp, _ = mpf
    num = fmpz(int(man)) * _pow10_fmpz(int(precision))
    lint = int(num << exp if exp >= 0 else (num + (fmpz(1) << (-exp - 1))) >> (-exp))
    return -lint if sign else lint


@lru_cache(maxsize=64)
def pow10(precision: int) -> int:
    """
    10^P (cached: the same few precisions are used for every candidate of a trajectory).
    :param precision: P.
    :return: 10^P.
    """
    return 10 ** int(precision)


@lru_cache(maxsize=64)
def _pow10_fmpz(precision: int) -> fmpz:
    """
    10^P as a FLINT integer (cached like :func:`pow10`).
    :param precision: P.
    :return: 10^P as an ``fmpz``.
    """
    return fmpz(10) ** int(precision)


@dataclass(frozen=True)
class FormScore:
    """
    Score of a form on one column: correct digits of p·v/q·v, whether the precision resolved them, and (only
    when asked for — it needs a gcd of huge integers) δ and the reduced denominator.
    :ivar digits: Correct digits of p·v/q·v (≤ P when not resolved).
    :ivar delta: δ, or None when not requested or the reduced denominator is 1.
    :ivar resolved: Whether the precision P resolved the error (see the module docstring).
    :ivar denominator: Reduced denominator Q of p·v / q·v (None when δ was not requested).
    :ivar den_abs: |q·a| (unreduced).
    :ivar stable: Whether the digits are independent of P (only when asked for; see the module docstring).
    """
    digits: float
    delta: Optional[float]
    resolved: bool
    denominator: Optional[int]  # reduced denominator Q of p·v / q·v (None when δ was not requested)
    den_abs: int = 0            # |q·a| (unreduced)
    stable: bool = False        # digits independent of P (asked for with ``stable``, see the module docstring)


#: Digits beyond a form's accuracy that a stable score requires (R98): the rounding of Lint then moves the digits by
#: ≤ 10^−40.
STABLE_MARGIN = 40
_STABLE_BITS = math.ceil(STABLE_MARGIN * math.log2(10))


def stable_digits(precision: int, den_abs: int, e: int) -> float:
    """
    P + log10|q·a| − log10 e as the nearest double (160-bit mpmath; mpmath's precision is restored).
    :param precision: P.
    :param den_abs: |q·a| > 0.
    :param e: The scaled error e > 0.
    :return: The digits.
    """
    import mpmath
    with mpmath.workprec(160):
        return float(int(precision) + mpmath.log10(mpmath.mpf(int(den_abs))) - mpmath.log10(mpmath.mpf(int(e))))


def form_score(column: IntegerColumn, form: Form, lint: int, precision: int,
               with_delta: bool = True, stable: bool = False) -> Optional[FormScore]:
    """
    Digits and δ of a form, in exact integer arithmetic.

    δ = −1 + digits / log10 Q with Q the reduced denominator of p·v/q·v (RD's definition |p/q − L| = Q^−(1+δ)).
    :param column: The column as integers.
    :param form: (p, q).
    :param lint: round(L·10^P) (:func:`scaled_constant`).
    :param precision: P.
    :param with_delta: Also compute δ (a gcd of the huge numerator and denominator; skip it while ranking).
    :param stable: Give P-independent digits when e ≥ 10^STABLE_MARGIN·|q·a| (``stable`` True in the score).
    :return: The score; None when q·v = 0.  An unresolved score (``resolved`` False) is a lower bound ≈ P.
        δ is None also when Q = 1.
    """
    p, q = form
    num, den = column.dot(p), column.dot(q)
    if den == 0:
        return None
    # products and gcd of numbers with up to ~10^5 digits in FLINT (asymptotically fast; Python's are 10–30× slower)
    f_num, f_den = fmpz(num), fmpz(den)
    e = int(abs(f_num * _pow10_fmpz(precision) - fmpz(lint) * f_den))
    resolved = e >= 2 * abs(den)
    is_stable = stable and e.bit_length() > abs(den).bit_length() + _STABLE_BITS      # e > 10^40·|q·a|
    if is_stable:
        digits = stable_digits(precision, abs(den), e)
    else:
        digits = float(precision) if e == 0 else precision + log10_int(abs(den)) - log10_int(e)
    if not resolved:
        digits = min(digits, float(precision))
    if not with_delta:
        return FormScore(digits=digits, delta=None, resolved=resolved, denominator=None, den_abs=abs(den),
                         stable=is_stable)
    Q = int(abs(f_den // f_num.gcd(f_den)))
    delta = (-1 + digits / log10_int(Q)) if Q > 1 else None
    return FormScore(digits=digits, delta=delta, resolved=resolved, denominator=Q, den_abs=abs(den), stable=is_stable)
