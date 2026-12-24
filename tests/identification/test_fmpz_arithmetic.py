"""Property tests: identification big-integer arithmetic in python-flint is bit-identical to the pure-Python code (R89
item 2).

Each ``_ref_*`` function below is a verbatim copy of the pure-Python implementation that RD used before R89 (main
c561926).  The production functions now do the same integer arithmetic with FLINT (``fmpz``/``fmpq``); the change must
be a pure arithmetic change, so every output — integers, the floats derived from them, ``None`` — must be EQUAL (``==``,
never approx) on many random inputs: huge (≥ 50 000 digits) and small numbers, negatives, zeros, a single entry,
common factors, exact ties.  Failure modes guarded against: floor-vs-truncation division on negatives, a different
rounding of 10^P scaling, a reduced-vs-unreduced rational giving a different float, a FLINT type leaking out where a
Python ``int`` is expected.
"""
import math
import random
from fractions import Fraction

import mpmath as mp
import pytest
import sympy as sp

from dreamer.utils.identification import lattice as lt
from dreamer.utils.identification import pipeline as pl
from dreamer.utils.identification import scoring as sc
from dreamer.utils.identification import significance as sg

_LOG2_10 = math.log2(10)


# ---------------------------------------------------------------- verbatim references (main c561926) -------------
def _ref_from_rationals(column):
    rats = [sp.Rational(c) for c in column]
    if not any(rats):
        raise ValueError("walk column is identically zero")
    pq = [(int(r.p), int(r.q)) for r in rats]
    den = math.lcm(*(q for _, q in pq))
    return [p * (den // q) for p, q in pq], den


def _ref_dot(a, coefficients):
    return sum(int(c) * x for c, x in zip(coefficients, a))


def _ref_log10_norm_ratio(a):
    return 0.5 * sc.log10_int(sum(x * x for x in a)) - sc.log10_int(max(abs(x) for x in a))


def _ref_lint_from_mpf(mpf, precision):
    if int(precision) < 0:
        raise ValueError(f"precision must be non-negative, got {precision}")
    sign, man, exp, _ = mpf
    num = int(man) * 10 ** int(precision)
    lint = num << exp if exp >= 0 else (num + (1 << (-exp - 1))) >> (-exp)
    return -lint if sign else lint


def _ref_truncate(x, shift):
    return x >> shift if x >= 0 else -((-x) >> shift)


def _ref_lattice_entries(a, lints, precision, weight):
    if precision < weight + 1:
        raise ValueError(f"constant precision {precision} must exceed the weight {weight}")
    lmax = max(abs(x) for x in lints) / 10 ** precision if lints else 0.0
    bits = math.ceil(weight * _LOG2_10 + math.log2(1 + lmax)) + 3
    amax = max(abs(x) for x in a)
    shift = max(0, amax.bit_length() - bits)
    a_t = [_ref_truncate(x, shift) for x in a]
    amax_t = amax >> shift
    p_e = weight + 1
    ten_w = 10 ** weight
    X = [x * ten_w // amax_t for x in a_t]
    LX = []
    for lint in lints:
        lt_ = lint // 10 ** (precision - p_e) if lint >= 0 else -((-lint) // 10 ** (precision - p_e))
        LX.append([x * lt_ * ten_w // (amax_t * 10 ** p_e) for x in a_t])
    return X, LX


def _ref_excess(a, form, lint, precision):
    amax = max(abs(x) for x in a)
    p, q = form
    coeffs = [int(c) for c in list(p) + list(q)]
    e = abs(_ref_dot(a, p) * 10 ** precision - lint * _ref_dot(a, q))
    digits = float(precision) if e == 0 else precision + sc.log10_int(amax) - sc.log10_int(e)
    den = abs(_ref_dot(a, q))
    if den == 0:
        return -math.inf
    digits = min(digits, digits + sc.log10_int(den) - sc.log10_int(amax))
    L = lint / 10 ** precision
    log_xnorm = _ref_log10_norm_ratio(a) + 0.5 * math.log10(1 + L * L)
    return sg.chance_excess(digits, len(coeffs), max(abs(c) for c in coeffs), log_xnorm)


def _ref_walk_correct_digits(b, a):
    ref = next((i for i, x in enumerate(a) if x != 0), None)
    if ref is None or b[ref] == 0:
        return None
    worst = Fraction(0)
    for i in range(len(a)):
        if i == ref or a[i] == 0:
            continue
        deep, shallow = Fraction(a[i], a[ref]), Fraction(b[i], b[ref])
        worst = max(worst, abs((shallow - deep) / deep))
    if worst == 0:
        return None
    return math.floor(sc.log10_int(worst.denominator) - sc.log10_int(worst.numerator))


def _ref_frozen(cols):
    order = sorted(cols)
    ref = cols[order[-1]]
    j = max(range(len(ref)), key=lambda i: abs(ref[i]))
    for d in order[:-1]:
        a = cols[d]
        if any(a[i] * ref[j] != ref[i] * a[j] for i in range(len(ref))):
            return False
    return True


# ---------------------------------------------------------------- random inputs ---------------------------------
def _rint(rng, digits, allow_zero=True):
    """A random signed integer of up to ``digits`` digits (zero with some probability)."""
    if allow_zero and rng.random() < 0.1:
        return 0
    x = rng.randrange(10 ** max(digits - 1, 0), 10 ** digits)
    return -x if rng.random() < 0.5 else x


def _column(rng, k, digits):
    """A random non-zero integer column (some entries zero, signs mixed)."""
    a = [_rint(rng, rng.choice([digits, max(1, digits // 3)])) for _ in range(k)]
    if not any(a):
        a[0] = _rint(rng, digits, allow_zero=False)
    return a


SIZES = [1, 5, 60, 900, 5_000, 52_000]       # decimal digits; the last ≥ 50 000 (heavy kite weights reach 65 000)


def _cases(seed, n):
    rng = random.Random(seed)
    for t in range(n):
        yield rng, rng.choice([1, 2, 3, 4, 6, 8]), SIZES[t % len(SIZES)]


# ---------------------------------------------------------------- tests -----------------------------------------
class TestIntegerColumn:
    def test_from_rationals_equals_reference(self):
        """Random rational columns (sympy Rationals, ints, mixed signs, zeros; numerators/denominators up to 52k
        digits): the same integers a and denominator, as Python ints."""
        for rng, k, digits in _cases(1, 60):
            col = [sp.Rational(_rint(rng, digits), abs(_rint(rng, max(1, digits // 2), allow_zero=False)))
                   for _ in range(k)]
            if not any(col):
                col[0] = sp.Integer(1)
            ic = sc.IntegerColumn.from_rationals(col)
            a, den = _ref_from_rationals(col)
            assert ic.a == a and ic.denominator == den
            assert all(type(x) is int for x in ic.a) and type(ic.denominator) is int

    def test_from_rationals_zero_column_raises(self):
        with pytest.raises(ValueError, match="identically zero"):
            sc.IntegerColumn.from_rationals([sp.Integer(0), sp.Rational(0, 5)])

    def test_dot_equals_reference(self):
        """c·a for coefficients of 1–3000 digits (LLL coefficients grow with the weight), negative and zero
        coefficients, sympy Integers, and the zip truncation of a short coefficient list."""
        for rng, k, digits in _cases(2, 120):
            a = _column(rng, k, digits)
            ic = sc.IntegerColumn(a=a, denominator=1)
            cd = rng.choice([1, 3, 40, 3000])
            c = [_rint(rng, cd) for _ in range(k)]
            assert ic.dot(c) == _ref_dot(a, c) and type(ic.dot(c)) is int
            assert ic.dot([sp.Integer(x) for x in c]) == _ref_dot(a, c)
            assert ic.dot(c[:-1]) == _ref_dot(a, c[:-1])
            assert ic.dot([0] * k) == 0

    def test_log10_norm_ratio_equals_reference(self):
        for rng, k, digits in _cases(3, 60):
            a = _column(rng, k, digits)
            assert sc.IntegerColumn(a=a, denominator=1).log10_norm_ratio == _ref_log10_norm_ratio(a)

    def test_frozen_equals_reference(self):
        """Frozen-walk test: proportional columns (frozen) and perturbed ones, entries up to 52k digits."""
        for rng, k, digits in _cases(4, 40):
            base = _column(rng, k, digits)
            frozen = rng.random() < 0.5
            cols = {}
            for d in (900, 950, 999, 1000):
                f = _rint(rng, 30, allow_zero=False)
                col = [f * x for x in base]
                if not frozen and d == 950:
                    col[rng.randrange(k)] += 1
                cols[d] = col
            ics = {d: sc.IntegerColumn(a=c, denominator=1) for d, c in cols.items()}
            assert pl._frozen(ics) == _ref_frozen(cols)


class TestLint:
    def test_lint_from_mpf_equals_reference(self):
        """round(x·10^P) of binary floats: mantissas of 1–170 000 bits, positive and negative exponents, both signs,
        zero, P from 0 to 52 000 (and the same P twice: the cached 10^P)."""
        rng = random.Random(5)
        for _ in range(150):
            bits = rng.choice([1, 20, 53, 3000, 170_000])
            man = rng.getrandbits(bits) | 1
            exp = rng.randrange(-bits - 200, 200)
            sign = rng.randrange(2)
            P = rng.choice([0, 1, 17, 1000, 52_000])
            mpf = (sign, man, exp, man.bit_length())
            assert sc.lint_from_mpf(mpf, P) == _ref_lint_from_mpf(mpf, P)
            assert sc.lint_from_mpf(mpf, P) == _ref_lint_from_mpf(mpf, P)
            assert type(sc.lint_from_mpf(mpf, P)) is int
        assert sc.lint_from_mpf((0, 0, 0, 0), 100) == 0
        with pytest.raises(ValueError):
            sc.lint_from_mpf((0, 1, 0, 1), -1)

    def test_scaled_constant_known_answer(self):
        """Known answer: round(π·10^60) from mpmath at 100 digits."""
        with mp.workdps(100):
            expect = int(mp.nint(mp.pi * mp.mpf(10) ** 60))
        assert sc.scaled_constant(sp.pi, 60) == expect

    def test_scaled_constant_equals_reference_from_the_same_mpf(self):
        from dreamer.utils.constants.high_precision import high_precision
        for const in (sp.pi, sp.log(2), sp.zeta(3), -sp.Catalan):
            for P in (10, 1000, 20_000):
                mpf = high_precision(sp.sympify(const), P + 10)._mpf_
                assert sc.scaled_constant(const, P) == _ref_lint_from_mpf(mpf, P)


class TestLatticeEntries:
    def test_equals_reference(self):
        """Truncated relation-lattice entries (floor divisions of negative numbers included) for 0–3 constants of
        both signs, weights up to 20 000 and columns up to 52 000 digits."""
        rng = random.Random(6)
        for t in range(80):
            k, digits = rng.choice([2, 3, 4, 6]), SIZES[t % len(SIZES)]
            a = _column(rng, k, digits)
            weight = rng.choice([5, 50, 700, 20_000])
            P = weight + rng.choice([1, 2, 100])
            lints = [_rint(rng, P + rng.choice([-3, 0, 1]), allow_zero=False) for _ in range(rng.randrange(0, 4))]
            got = lt._lattice_entries(sc.IntegerColumn(a=a, denominator=1), lints, P, weight)
            ref = _ref_lattice_entries(a, lints, P, weight)
            assert got == ref
            assert all(type(x) is int for x in got[0]) and all(type(x) is int for r in got[1] for x in r)

    def test_precision_check(self):
        with pytest.raises(ValueError, match="must exceed the weight"):
            lt._lattice_entries(sc.IntegerColumn(a=[1, 2], denominator=1), [3], 10, 10)


class TestSignificance:
    def test_excess_equals_reference(self):
        """E of a form, including exact relations (e = 0) and q·a = 0 (−inf)."""
        rng = random.Random(7)
        for t in range(80):
            k, digits = rng.choice([2, 3, 4]), SIZES[t % len(SIZES)]
            a = _column(rng, k, digits)
            ic = sc.IntegerColumn(a=a, denominator=1)
            form = (tuple(_rint(rng, 3) for _ in range(k)), tuple(_rint(rng, 3) for _ in range(k)))
            P = rng.choice([10, 500, 30_000])
            lint = _rint(rng, P + 1, allow_zero=False)
            assert sg.excess(ic, form, lint, P) == _ref_excess(a, form, lint, P)
        ic = sc.IntegerColumn(a=[2, 3], denominator=1)
        assert sg.excess(ic, ((1, 0), (0, 0)), 10 ** 10, 10) == -math.inf
        assert sg.excess(ic, ((3, 0), (0, 2)), 10 ** 10, 10) == _ref_excess([2, 3], ((3, 0), (0, 2)), 10 ** 10, 10)


class TestWalkCorrectDigits:
    def test_equals_reference(self):
        """The worst relative change of the column ratios: random deep/shallow columns (zeros, negatives, 52k
        digits), perturbations of 1 to 10^-40 relative size, and unchanged columns (None)."""
        rng = random.Random(8)
        for t in range(80):
            k, digits = rng.choice([2, 3, 4, 6]), SIZES[t % len(SIZES)]
            deep = _column(rng, k, digits)
            kind = rng.randrange(3)
            if kind == 0:
                shallow = list(deep)
            elif kind == 1:
                shallow = [x + _rint(rng, max(1, digits - 40)) for x in deep]
            else:
                shallow = _column(rng, k, digits)
            got = pl.walk_correct_digits(sc.IntegerColumn(a=shallow, denominator=1) if any(shallow)
                                         else sc.IntegerColumn(a=[1] * k, denominator=1),
                                         sc.IntegerColumn(a=deep, denominator=1))
            ref = _ref_walk_correct_digits(shallow if any(shallow) else [1] * k, deep)
            assert got == ref
            assert got is None or type(got) is int

    def test_known_answer(self):
        """Known answer: deep (1, 1/3), shallow (1, 1/3 + 10^-50) → worst relative change 3·10^-50 → 49 digits."""
        deep = sc.IntegerColumn.from_rationals([sp.Integer(1), sp.Rational(1, 3)])
        shallow = sc.IntegerColumn.from_rationals([sp.Integer(1), sp.Rational(1, 3) + sp.Rational(1, 10 ** 50)])
        assert pl.walk_correct_digits(shallow, deep) == 49
        assert pl.walk_correct_digits(deep, deep) is None


def _ref_column_relations_ladder(a, weights):
    """Verbatim main c561926 ``column_relations_ladder`` (fpylll, Python-int warm start)."""
    from fpylll import IntegerMatrix, LLL
    k, U = len(a), None
    for w in weights:
        X, _ = _ref_lattice_entries(a, [], w + 1, w)
        B = IntegerMatrix(k, k + 1)
        for i in range(k):
            for j in range(k):
                B[i, j] = (1 if i == j else 0) if U is None else U[i][j]
            B[i, k] = X[i] if U is None else sum(U[i][t] * X[t] for t in range(k))
        LLL.reduction(B)
        U = [[int(B[i, j]) for j in range(k)] for i in range(k)]
        out = []
        for d in U:
            if not any(d):
                continue
            g = math.gcd(*d)
            d = [c // g for c in d]
            if next(c for c in d if c) < 0:
                d = [-c for c in d]
            out.append(tuple(d))
        yield w, out


class TestColumnLadder:
    def test_fpylll_backend_equals_reference(self):
        """The warm-started dependence ladder with the fpylll backend is the old code's output exactly (FLINT only
        computes the warm-start column): random columns with planted near-dependences, weights up to 4000."""
        rng = random.Random(9)
        for _ in range(25):
            k = rng.choice([2, 3, 4, 5])
            digits = rng.choice([200, 2000, 6000])
            a = [_rint(rng, digits, allow_zero=False) for _ in range(k - 1)]
            a.append(sum(rng.randrange(-9, 10) * x for x in a) + _rint(rng, digits // 2))
            weights, w = [], 10.0
            while w < min(digits, 4000):
                weights.append(int(w))
                w *= k / (k - 1) if k > 1 else 2
            ic = sc.IntegerColumn(a=a, denominator=1)
            assert list(lt.column_relations_ladder(ic, weights, backend="fpylll")) == \
                list(_ref_column_relations_ladder(a, weights))

    def test_fmpz_entries_mirror_the_entries(self):
        ic = sc.IntegerColumn(a=[0, -5, 10 ** 60000 + 1], denominator=3)
        assert [int(x) for x in ic.fmpz_entries] == ic.a
