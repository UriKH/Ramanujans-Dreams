"""
Significance of an LLL relation against chance.

A form (p, q) is one integer vector c = (p, q) of n = 2k entries and height H = max|c_i| acting on
x = (v, −L·v) / max|v|; it holds to D = −log10|c·x| digits.  If x had no true relation, the values c·x of the
(2H+1)^n / (2ζ(n)) primitive vectors (up to sign) of height ≤ H would spread around 0 with density
1 / (√(2π·H(H+1)/3)·‖x‖₂) (central limit of independent uniform coefficients), so the expected number of chance
relations at least as good is 10^−E with the **excess**

    E = D − n·log10(2H+1) + log10( ζ(n) · √(2π·H(H+1)/3) · ‖x‖₂ )      ≈ D − (n−1)·log10 H.

Dirichlet's pigeonhole / Minkowski's linear-forms theorem guarantee chance relations reach E ≈ 0; Khintchine–Groshev
says generic x do not do much better.  Summing over all heights up to H gives the look-elsewhere factor
K = n·(ψ(H + 3/2) − ψ(3/2)) ≈ n·ln(2H) (LLL at several weights on the same lattice adds no new chances).
**Accept iff K·M·10^−E < α**, M = lattices searched (one per trajectory and constant), α = accepted probability of a
false identification.  Verified numerically in ``context/investigations/identify_lll/significance/`` (brute-force count
within 0.04 digits; LLL on random x: slope n−1, best chance E median ≈ 2, max 6.5).

Not caught by this test (genuine, not chance): forms carried by a near-dependence of the column (weak forms; the
window search climbs past them), rational-limit forms from a column dependence (rank safeguard), q·v = 0 / p ∥ q
(structural checks).
"""
import math

import mpmath as mp

from dreamer.utils.identification.scoring import Form, IntegerColumn, log10_int


def excess(column: IntegerColumn, form: Form, lint: int, precision: int) -> float:
    """
    Digits a form holds beyond a chance relation of the same height (E above).
    :param column: The column as integers.
    :param form: (p, q).
    :param lint: round(L·10^P).
    :param precision: P (must be above the form's digits for an exact value; below it E is a lower bound).
    :return: E (larger = more significant).
    """
    p, q = form
    coeffs = [int(c) for c in list(p) + list(q)]
    n = len(coeffs)
    H = max(abs(c) for c in coeffs)
    e = abs(column.dot(p) * 10 ** precision - lint * column.dot(q))
    amax = column.amax
    # D = −log10|c·x| with c·x = (p·a − L·q·a)/amax  →  |c·x|·10^P·amax ≈ e.
    D = float(precision) if e == 0 else precision + log10_int(amax) - log10_int(e)
    L = lint / 10 ** precision
    norm_a = 0.5 * log10_int(sum(x * x for x in column.a))
    log_xnorm = norm_a - log10_int(amax) + 0.5 * math.log10(1 + L * L)
    zeta_n = float(mp.zeta(n))
    # Integer logs: H can have hundreds of digits (H·(H+1) overflows a float).
    log_spread = 0.5 * (math.log10(2 * math.pi / 3) + log10_int(H) + log10_int(H + 1))
    return D - log10_int(2 * H + 1) * n + math.log10(zeta_n) + log_spread + log_xnorm


def look_elsewhere(n: int, height: int) -> float:
    """
    K = n·(ψ(H + 3/2) − ψ(3/2)): expected chance relations with excess ≥ e over all heights ≤ H is ≤ K·10^−e.
    :param n: Number of coefficients (2k for one constant).
    :param height: H, the largest height considered (the candidate's own height).
    :return: K.
    """
    return float(n * (mp.digamma(mp.mpf(height) + 1.5) - mp.digamma(1.5)))


def required_excess(n: int, height: int, lattices: int, alpha: float) -> float:
    """
    The excess a relation needs: log10(K·M/α).
    :param n: Number of coefficients.
    :param height: Candidate height H.
    :param lattices: M, lattices searched in the scope α refers to (e.g. an upper bound on a run's trajectories).
    :param alpha: Accepted probability of one false identification in that scope.
    :return: E*.
    """
    return math.log10(look_elsewhere(n, height) * lattices / alpha)


def is_significant(column: IntegerColumn, form: Form, lint: int, precision: int, lattices: int,
                   alpha: float) -> bool:
    """
    The acceptance rule K·M·10^−E < α.
    :param column: The column as integers.
    :param form: (p, q).
    :param lint: round(L·10^P).
    :param precision: P.
    :param lattices: M.
    :param alpha: α.
    :return: Whether the form is significant.
    """
    p, q = form
    H = max(abs(int(c)) for c in list(p) + list(q))
    return excess(column, form, lint, precision) > required_excess(len(p) + len(q), H, lattices, alpha)
