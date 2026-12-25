"""
Significance of an LLL relation against chance.

A form (p, q) is one integer vector c = (p, q) of n = 2k entries and height H = max|c_i| acting on
x = (v, −L·v) / max|v|; it holds to D = −log10|c·x| digits.  If x had no true relation, the values c·x of the
(2H+1)^n / (2ζ(n)) primitive vectors (up to sign) of height ≤ H would spread around 0 with density
1 / (√(2π·H(H+1)/3)·‖x‖₂) (central limit of independent uniform coefficients), so the expected number of chance
relations at least as good is 10^−E with the **excess**

    E = D − n·log10(2H+1) + log10( ζ(n) · √(2π·H(H+1)/3) · ‖x‖₂ )      ≈ D − (n−1)·log10 H.

The same count applies to a dependence d of the column alone (x = v / max|v|, n = k).

Dirichlet's pigeonhole / Minkowski's linear-forms theorem guarantee chance relations reach E ≈ 0; Khintchine–Groshev
says generic x do not do much better.  Summing over heights up to H gives the look-elsewhere factor
K(H) = n·(ψ(H + 3/2) − ψ(3/2)) ≈ n·ln(2H).  Because H is the candidate's own height (chosen after looking) and one
lattice may be searched at many weights, K(H) alone undercounts (measured: 40 weights → 1.9–3.0× the nominal rate);
the cap factor 1 + ln(K(H_cap)/K(1)), H_cap = 10^P, restores the bound for any search pattern at a cost of ≤ ~1 digit
(``context/investigations/identify_lll/significance_assumptions/``).

**Accept iff K(H)·cap·M·10^−E < α**, with M a fixed, conservative bound on the lattices searched in α's scope (a run)
and α the accepted probability of one false identification.  Significance alone is NOT sufficient on real columns
(column dependences, 0/0 forms, vanishing entries, exact relations of finite columns pass it): it is applied together
with the structural checks, the rank safeguard and the held-out check (:mod:`.pipeline`).
"""
import functools
import math
from typing import Optional, Sequence

import mpmath as mp

from flint import fmpz

from dreamer.utils.identification.scoring import Form, IntegerColumn, _pow10_fmpz, log10_int, pow10


def chance_excess(digits: float, n: int, height: int, log10_xnorm: float) -> float:
    """
    Excess E of a relation holding ``digits`` digits, from the counting argument above.
    :param digits: D = −log10|c·x|.
    :param n: Number of coefficients.
    :param height: H = max|c_i| (any size; integer logs, no float overflow).
    :param log10_xnorm: log10 ‖x‖₂ of the scaled vector x.
    :return: E.
    """
    log_spread = 0.5 * (math.log10(2 * math.pi / 3) + log10_int(height) + log10_int(height + 1))
    return digits - n * log10_int(2 * height + 1) + math.log10(float(mp.zeta(n))) + log_spread + log10_xnorm


def _log10_norm(column: IntegerColumn) -> float:
    """
    The column's norm ratio.
    :param column: The column as integers.
    :return: log10(‖a‖₂ / max|a|) (cached on the column).
    """
    return column.log10_norm_ratio


def excess_from_score(column: IntegerColumn, form: Form, approx_digits: float, den_abs: int, constant_value: float,
                      ) -> float:
    """
    The excess of :func:`excess`, from a form's already computed approximant digits (no second big product).

    D = D_r − log10(|q·a| / max|a|) is the lattice-scale count; the evidence is min(D, D_r) (see :func:`excess`).
    :param column: The column as integers.
    :param form: (p, q).
    :param approx_digits: D_r, correct digits of p·v/q·v.
    :param den_abs: |q·a|.
    :param constant_value: L as a float (only its magnitude enters, through ‖x‖₂).
    :return: E (−inf when q·a = 0).
    """
    if den_abs == 0:
        return -math.inf
    shift = log10_int(den_abs) - log10_int(column.amax)
    digits = min(approx_digits - shift, approx_digits)
    coeffs = [int(c) for c in list(form[0]) + list(form[1])]
    log_xnorm = _log10_norm(column) + 0.5 * math.log10(1 + constant_value * constant_value)
    return chance_excess(digits, len(coeffs), max(abs(c) for c in coeffs), log_xnorm)


def excess(column: IntegerColumn, form: Form, lint: int, precision: int) -> float:
    """
    Digits a form holds beyond a chance relation of the same height.
    :param column: The column as integers.
    :param form: (p, q).
    :param lint: round(L·10^P).
    :param precision: P (must be above the form's digits for an exact value; below it E is a lower bound).
    :return: E (larger = more significant; −inf when q·a = 0).
    """
    p, q = form
    coeffs = [int(c) for c in list(p) + list(q)]
    e = int(abs(fmpz(column.dot(p)) * _pow10_fmpz(precision) - fmpz(lint) * column.dot(q)))
    # D = −log10|c·x| with c·x = (p·a − L·q·a)/amax  →  |c·x|·10^P·amax ≈ e.
    digits = float(precision) if e == 0 else precision + log10_int(column.amax) - log10_int(e)
    # The approximant's own digits D_r = D + log10(|q·a|/amax) are lower when q·v is small: a "0/0" form (p, q both
    # along the column's dependences) can make |c·x| tiny while p·v/q·v approximates nothing.  Evidence for an
    # identification is what the approximant holds, so the smaller of the two counts.
    den = abs(column.dot(q))
    if den == 0:
        return -math.inf
    digits = min(digits, digits + log10_int(den) - log10_int(column.amax))
    L = lint / pow10(precision)
    log_xnorm = _log10_norm(column) + 0.5 * math.log10(1 + L * L)
    return chance_excess(digits, len(coeffs), max(abs(c) for c in coeffs), log_xnorm)


def dependence_excess(column: IntegerColumn, d: Sequence[int]) -> float:
    """
    Excess of a dependence d·v ≈ 0 of the column alone (exact integers; inf when d·v = 0 exactly).
    :param column: The column as integers.
    :param d: Integer coefficients.
    :return: E.
    """
    r = abs(column.dot(d))
    if r == 0:
        return math.inf
    digits = log10_int(column.amax) - log10_int(r)
    return chance_excess(digits, len(d), max(abs(int(c)) for c in d), _log10_norm(column))


#: Working precision of K (digits): the result is a float (17 significant digits), so 30 leaves 13 guard digits
#: against cancellation in ψ(H + 3/2) − ψ(3/2).  Fixed, not the caller's global mp.dps, which LIReC leaves at its input
#: precision (thousands of digits — ψ there costs seconds per call) and a caller may set below 15 (R39).
LOOK_ELSEWHERE_DPS = 30


@functools.lru_cache(maxsize=4096)
def look_elsewhere(n: int, height: int) -> float:
    """
    K = n·(ψ(H + 3/2) − ψ(3/2)): expected chance relations with excess ≥ e over all heights ≤ H is ≤ K·10^−e.
    Computed at :data:`LOOK_ELSEWHERE_DPS` digits whatever the global mpmath precision; cached (called per candidate).
    :param n: Number of coefficients (2k for one constant).
    :param height: H.
    :return: K.
    """
    with mp.workdps(LOOK_ELSEWHERE_DPS):
        return float(n * (mp.digamma(mp.mpf(height) + mp.mpf(3) / 2) - mp.digamma(mp.mpf(3) / 2)))


def required_excess(n: int, height: int, lattices: int, alpha: float, height_cap: Optional[int] = None) -> float:
    """
    The excess a relation needs: log10(K(H)·cap·M/α).
    :param n: Number of coefficients.
    :param height: Candidate height H.
    :param lattices: M, a bound on the lattices searched in α's scope.
    :param alpha: Accepted probability of one false identification in that scope.
    :param height_cap: H_cap for the cap factor 1 + ln(K(H_cap)/K(1)) (None: no cap factor).
    :return: E*.
    """
    cap = 1.0 if height_cap is None else 1 + math.log(look_elsewhere(n, height_cap) / look_elsewhere(n, 1))
    return math.log10(look_elsewhere(n, height) * cap * lattices / alpha)


def is_significant(column: IntegerColumn, form: Form, lint: int, precision: int, lattices: int,
                   alpha: float, height_cap: Optional[int] = None) -> bool:
    """
    The acceptance rule K(H)·cap·M·10^−E < α.
    :param column: The column as integers.
    :param form: (p, q).
    :param lint: round(L·10^P).
    :param precision: P.
    :param lattices: M.
    :param alpha: α.
    :param height_cap: H_cap of the cap factor (None: none).
    :return: Whether the form is significant.
    """
    p, q = form
    H = max(abs(int(c)) for c in list(p) + list(q))
    return excess(column, form, lint, precision) > required_excess(len(p) + len(q), H, lattices, alpha, height_cap)
