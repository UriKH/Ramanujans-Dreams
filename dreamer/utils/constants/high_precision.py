"""
High-precision evaluation of constants with FLINT's arb (ball arithmetic).

``sympy``'s ``expr.evalf(digits)`` goes through mpmath, whose special-function
algorithms (and caches) grow roughly quadratically with the precision: ζ(3) to
80 000 digits takes ~7 s and ~2.8 GB, and mpmath keeps that memory for the rest
of the process.  δ needs exactly such precisions on long trajectories (the
estimate p/q can agree with the constant to 10⁵ digits), so every worker
computing δ used to hold gigabytes.  arb computes the same value in ~0.1 s and a
few MB.

:func:`high_precision` converts the constant's sympy expression into an arb
computation, checks that the resulting ball is accurate to the requested
precision (retrying with more guard bits otherwise), and returns a sympy
``Float`` with the **same binary precision** that ``expr.evalf(digits)`` would
produce, so every downstream formula is unchanged.  Anything the converter does
not support falls back to ``expr.evalf(digits)``; above the precision derived from
``search.MAX_CONSTANT_CACHE_MB`` (:func:`fallback_release_digits`) that fallback logs a warning and frees mpmath's caches afterwards
(:func:`release_mpmath_caches`).

Supported nodes: integers, rationals, floats, π, e, γ (Euler), Catalan, the
golden ratio, ``+``, ``×``, powers (integer exponents; rational exponents of
positive bases), ``exp``, ``log``, ``zeta`` (also Hurwitz ``zeta(s, a)``), ``polygamma``, ``Ei``,
``expint`` (E_ν), ``polylog``, ``gamma``,
``Abs``, ``sin``/``cos``/``atan`` and generalized hypergeometric ``hyper``; and (R28) Bessel
``besselj``/``bessely``/``besseli``/``besselk``, ``erf``/``erfc``/``erfi``, ``tan``, ``asin``/``acos``,
hyperbolic and inverse hyperbolic functions, ``airyai``/``airybi``, ``Si``/``Ci``/``Shi``/``Chi``, ``li``,
``fresnels``/``fresnelc``, ``loggamma``, principal ``LambertW``, ``uppergamma``/``lowergamma`` and the complete
``elliptic_k``/``elliptic_e``.  Outside a function's real domain arb returns NaN or a non-real value, which is
rejected, so such inputs still use the fallback.

**Resolved errors** (:func:`resolved_error`).  The constant ``C`` is used rounded
to ``P = dps_to_prec(digits)`` bits (≈ digits·log2(10) + 4; 10 000 digits =
33 223 bits).  ``|estimate − C|`` is then uncertain by ~1–2 units in the last
place (ulp) of ``C`` — ½ ulp rounding the estimate, ½ ulp for a correctly
rounded ``C`` (arb), up to 1 ulp for sympy, whose ``evalf`` rounds twice (at
``P + 4`` bits, then ``P``).  An error that small is noise: the estimate agrees
with the constant beyond ``P`` bits.  The error is therefore trusted only when it
is at least ``2**ERROR_MARGIN_BITS`` ulps (40 bits ≈ 12 digits before the end of
``C``); then its relative uncertainty is ≤ 2**-39 and, since
``δ = −1 − ln(err)/ln(q)``, δ is off by at most 2**-39 / ln(q).  Otherwise the
precision doubles, up to ``search.MAX_CONSTANT_RESOLUTION``.  The old rule
(escalate only on err == 0) took a 1-ulp sympy error as the error and produced
spurious δ on long trajectories.  Verified: ζ(3) at 80 000 digits from an
independent exact-integer series (Amdeberhan–Zeilberger) equals arb's value bit
for bit; 15 other constants agree with sympy bit for bit.
"""

from __future__ import annotations

from functools import lru_cache

import sympy as sp
from mpmath.libmp import dps_to_prec, normalize, round_nearest

from dreamer.utils.logger import Logger

#: Extra working bits above the target precision for the first attempt.
_GUARD_BITS = 64
#: Attempts (doubling the guard bits each time) before falling back to evalf.
_MAX_ATTEMPTS = 4

#: mpmath's ζ(n) cache (one list of Borwein coefficients per precision, never
#: freed) is ≈ this many MB × (digits/1000)²: measured 42 MB at 10 000 digits,
#: 168 MB at 20 000 (R22, ``context/investigations/big_walk_memory``).  It is the
#: largest mpmath cache found; :func:`fallback_release_digits` uses it to turn
#: the per-constant memory budget ``search.MAX_CONSTANT_CACHE_MB`` into digits.
MPMATH_CACHE_MB_PER_KDIGITS_SQUARED = 0.42


def fallback_release_digits(budget_mb=None) -> int:
    """
    Precision (digits) from which the evalf fallback frees mpmath's caches.

    ``digits = 1000·√(budget_mb / 0.42)`` — the precision at which mpmath's
    ζ(n) cache reaches *budget_mb* (50 MB → ~10 900 digits, 20 MB → ~6 900).
    :param budget_mb: Memory budget per constant in MB; ``None`` reads
        ``search.MAX_CONSTANT_CACHE_MB``.  0 means: release after every fallback.
    :raises ValueError: if the budget is not a non-negative number.
    :return: The precision in decimal digits.
    """
    import math

    if budget_mb is None:
        from dreamer.configs import config
        budget_mb = config.search.MAX_CONSTANT_CACHE_MB
    if isinstance(budget_mb, bool) or not isinstance(budget_mb, (int, float)) or not budget_mb >= 0:
        raise ValueError(f"search.MAX_CONSTANT_CACHE_MB must be a non-negative number, got {budget_mb!r}")
    return int(1000 * math.sqrt(budget_mb / MPMATH_CACHE_MB_PER_KDIGITS_SQUARED))


#: Expressions already warned about (one warning per expression per process).
_WARNED_FALLBACKS: set = set()

#: mpmath's module-level memo caches (pure memoisation: clearing them only costs
#: recomputation).  Precomputed tables (``int_cache``, ``small_factorial_cache``,
#: prime sieves) are not touched.
_MPMATH_CACHES = {
    "mpmath.libmp.gammazeta": ("borwein_cache", "zeta_int_cache", "bernoulli_cache",
                               "gamma_taylor_cache", "gamma_stirling_cache"),
    "mpmath.libmp.libelefun": ("cos_sin_cache", "log_int_cache", "log_taylor_cache", "atan_taylor_cache"),
}


def release_mpmath_caches() -> int:
    """
    Clear mpmath's high-precision memo caches (see ``_MPMATH_CACHES``).
    :return: Number of cache entries removed.
    """
    import importlib

    removed = 0
    for module_name, names in _MPMATH_CACHES.items():
        module = importlib.import_module(module_name)
        for name in names:
            cache = getattr(module, name, None)
            if isinstance(cache, dict):
                removed += len(cache)
                cache.clear()
    return removed


def _check_digits(digits) -> None:
    """
    Guardrail: *digits* must be a positive integer.
    :param digits: The precision to check.
    :raises ValueError: If *digits* is not a positive integer (``bool`` is rejected).
    """
    if isinstance(digits, bool) or not isinstance(digits, (int, sp.Integer)) or int(digits) < 1:
        raise ValueError(f"digits must be a positive integer, got {digits!r}")


class Unsupported(Exception):
    """
    The expression contains a node the arb converter does not handle.
    """


def _is_fast_third(a) -> bool:
    """
    *a* is a rational p/3 that :func:`trigamma_third` evaluates (shift within ``MAX_SHIFT``).

    ψ₁(p/3) and ζ(2, p/3) then use the fast hypergeometric route of :mod:`.rational_polygamma` (R33).
    """
    from dreamer.utils.constants.rational_polygamma import MAX_SHIFT
    return bool(a.is_Rational and a.q == 3 and abs(a.p // 3) <= MAX_SHIFT)


def _to_arb(expr: sp.Expr):
    """
    Evaluate a numeric sympy expression with arb at the current ``ctx.prec``, recursively over its tree.
    :param expr: Numeric sympy expression.
    :raises Unsupported: When a node is not supported (or is outside the real domain the converter checks).
    :return: The value as an arb ball (its accuracy is checked by the caller, :func:`arb_value`).
    """
    from flint import arb, fmpq, fmpz

    if expr.is_Integer:
        return arb(fmpz(int(expr)))
    if expr.is_Rational:
        return arb(fmpq(int(expr.p), int(expr.q)))
    if expr.is_Float:
        sign, man, exp, _ = expr._mpf_
        if man == 0:
            return arb(0)
        value = arb(fmpz(int(man))) * arb(2) ** int(exp)     # exact
        return -value if sign else value
    if expr is sp.pi:
        return arb.pi()
    if expr is sp.E:
        return arb.const_e()
    if expr is sp.EulerGamma:
        return arb.const_euler()
    if expr is sp.Catalan:
        return arb.const_catalan()
    if expr is sp.GoldenRatio:
        return (1 + arb(5).sqrt()) / 2

    if expr.is_Add:
        result = arb(0)
        for arg in expr.args:
            result += _to_arb(arg)
        return result
    if expr.is_Mul:
        result = arb(1)
        for arg in expr.args:
            result *= _to_arb(arg)
        return result
    if expr.is_Pow:
        base, exponent = expr.args
        if exponent.is_Integer:
            return _to_arb(base) ** int(exponent)
        b = _to_arb(base)
        if exponent.is_Rational and b > 0:
            return b ** _to_arb(exponent)
        raise Unsupported(f"power {expr}")

    func = expr.func
    args = expr.args
    if func in (sp.zeta, sp.polygamma):
        from dreamer.utils.constants.rational_polygamma import trigamma_third
    if func is sp.exp:
        return _to_arb(args[0]).exp()
    if func is sp.log and len(args) == 1:
        x = _to_arb(args[0])
        if not x > 0:
            raise Unsupported(f"log of a non-positive value {expr}")
        return x.log()
    if func is sp.zeta and len(args) == 1:
        return _to_arb(args[0]).zeta()
    if func is sp.zeta and len(args) == 2:
        if args[0] == 2 and args[1].is_Rational and args[1] > 0 and _is_fast_third(args[1]):
            return trigamma_third(int(args[1].p), int(args[1].q))   # ζ(2, a) = ψ₁(a), a > 0 (R33)
        return _to_arb(args[0]).zeta(_to_arb(args[1]))          # Hurwitz zeta ζ(s, a)
    if func is sp.polygamma:
        m = args[0]
        if m == 1 and _is_fast_third(args[1]):
            return trigamma_third(int(args[1].p), int(args[1].q))   # hypergeometric route (R33)
        if not (m.is_Integer and m >= 0):
            raise Unsupported(f"polygamma of non-integer order {expr}")
        from flint import acb
        value = acb(_to_arb(args[1])).polygamma(acb(int(m)))
        if not value.imag.is_zero():
            raise Unsupported(f"non-real polygamma {expr}")
        return value.real
    if func is sp.expint:
        from flint import acb
        value = acb(_to_arb(args[1])).expint(acb(_to_arb(args[0])))   # E_ν(z)
        if not value.imag.is_zero():
            raise Unsupported(f"non-real expint {expr}")
        return value.real
    if func is sp.Ei:
        return _to_arb(args[0]).ei()
    if func is sp.polylog:
        return _arb_polylog(args[0], args[1])
    if func is sp.gamma:
        return _to_arb(args[0]).gamma()
    if func is sp.Abs:
        return abs(_to_arb(args[0]))
    if func is sp.sin:
        return _to_arb(args[0]).sin()
    if func is sp.cos:
        return _to_arb(args[0]).cos()
    if func is sp.atan:
        return _to_arb(args[0]).atan()
    if func is sp.hyper:
        ap, bq, z = args
        return _to_arb(z).hypgeom([_to_arb(a) for a in ap], [_to_arb(b) for b in bq])
    # R28: more real special functions by arb, so they never reach mpmath (whose caches grow ~digits²).
    # Outside the real domain arb returns NaN (asin(2), acosh(½), Ci(−1), …), which arb_value rejects → fallback.
    if func in _ARB_ONE_ARG and len(args) == 1:
        return getattr(_to_arb(args[0]), _ARB_ONE_ARG[func])()
    if func in _ARB_BESSEL:
        return getattr(_to_arb(args[1]), _ARB_BESSEL[func])(_to_arb(args[0]))   # sympy besselX(ν, x)
    if func is sp.loggamma:
        x = _to_arb(args[0])
        if not x > 0:
            raise Unsupported(f"loggamma of a non-positive value {expr}")
        return x.lgamma()
    if func is sp.LambertW:
        if len(args) == 2 and args[1] != 0:
            raise Unsupported(f"non-principal LambertW branch {expr}")
        return _to_arb(args[0]).lambertw()
    if func is sp.uppergamma:
        return _to_arb(args[1]).gamma_upper(_to_arb(args[0]))                    # Γ(s, x)
    if func is sp.lowergamma:
        return _to_arb(args[1]).gamma_lower(_to_arb(args[0]))                    # γ(s, x)
    if func in (sp.elliptic_k, sp.elliptic_e) and len(args) == 1:                # complete, parameter m
        from flint import acb
        value = getattr(acb(_to_arb(args[0])), "elliptic_k" if func is sp.elliptic_k else "elliptic_e")()
        if not value.imag.is_zero():
            raise Unsupported(f"non-real {expr}")
        return value.real
    raise Unsupported(f"{func.__name__} in {expr}")


#: sympy function → arb method (one real argument).
_ARB_ONE_ARG = {
    sp.erf: "erf", sp.erfc: "erfc", sp.erfi: "erfi",
    sp.tan: "tan", sp.asin: "asin", sp.acos: "acos",
    sp.sinh: "sinh", sp.cosh: "cosh", sp.tanh: "tanh", sp.asinh: "asinh", sp.acosh: "acosh", sp.atanh: "atanh",
    sp.airyai: "airy_ai", sp.airybi: "airy_bi",
    sp.Si: "si", sp.Ci: "ci", sp.Shi: "shi", sp.Chi: "chi", sp.li: "li",
    sp.fresnels: "fresnel_s", sp.fresnelc: "fresnel_c",                       # both normalised (sympy's convention)
}
#: sympy Bessel function besselX(ν, x) → arb method x.bessel_X(ν).
_ARB_BESSEL = {sp.besselj: "bessel_j", sp.bessely: "bessel_y", sp.besseli: "bessel_i", sp.besselk: "bessel_k"}


def _arb_polylog(s_expr: sp.Expr, z_expr: sp.Expr):
    """
    Li_s(z) with arb, by the fastest route that is accurate (R32).

    For an integer order s ≥ 1 and real |z| < 1, Li_s(z) = z·ₛ₊₁Fₛ(1,…,1; 2,…,2; z)
    by arb's hypergeometric series: Li₃(½) at 10 000 / 30 000 digits in 0.05 /
    0.19 s, against 17 s / > 30 min with arb's ``polylog`` and 0.4 / 2.8 s with
    mpmath.  Near |z| = 1 that ball loses accuracy (Li₄(0.99): 546 of 3 400
    bits), so when it is less accurate than the working precision arb's
    ``polylog`` is used instead.  Either result is a rigorous ball; the caller
    (:func:`arb_value`) still checks its accuracy.
    :param s_expr: The order s (sympy).
    :param z_expr: The argument z (sympy).
    :return: Li_s(z) as an arb ball.
    """
    from flint import ctx

    s, z = _to_arb(s_expr), _to_arb(z_expr)
    if s_expr.is_Integer and int(s_expr) >= 1 and abs(z) < 1:
        k = int(s_expr)
        value = z.hypgeom([1] * (k + 1), [2] * k) * z
        if value.is_finite() and value.rel_accuracy_bits() >= ctx.prec - 16:
            return value
    return z.polylog(s)


def _ball_to_float(ball, prec: int) -> sp.Float:
    """
    The ball's midpoint, rounded to *prec* bits, as a sympy ``Float``.
    :param ball: An arb ball.
    :param prec: Binary precision of the result.
    :return: The rounded midpoint.
    """
    man, exp = ball.mid().man_exp()
    man, exp = int(man), int(exp)
    if man == 0:
        return sp.Float._new((0, 0, 0, 0), prec)
    mpf = normalize(int(man < 0), abs(man), exp, abs(man).bit_length(), prec, round_nearest)
    return sp.Float._new(mpf, prec)


def arb_value(expr: sp.Expr, digits: int) -> sp.Float:
    """
    Evaluate *expr* to *digits* decimal digits with arb (no fallback).
    :param expr: Numeric sympy expression.
    :param digits: Decimal digits (positive integer).
    :raises ValueError: if *digits* is not a positive integer.
    :raises Unsupported: the expression cannot be evaluated with arb, or the
        ball did not reach the requested accuracy after doubling the guard bits ``_MAX_ATTEMPTS`` times
        (e.g. the value is 0).
    :return: A ``Float`` with binary precision ``dps_to_prec(digits)`` (the ball's midpoint).
    """
    from flint import ctx

    _check_digits(digits)
    target = dps_to_prec(int(digits))
    expr = sp.sympify(expr)
    old_prec = ctx.prec
    try:
        guard = _GUARD_BITS
        for _ in range(_MAX_ATTEMPTS):
            ctx.prec = target + guard
            ball = _to_arb(expr)
            if ball.is_finite() and ball.rel_accuracy_bits() >= target + 4:
                return _ball_to_float(ball, target)
            guard *= 2
    finally:
        ctx.prec = old_prec
    raise Unsupported(f"arb could not reach {digits} digits for {expr}")


@lru_cache(maxsize=16)
def high_precision(expr: sp.Expr, digits: int) -> sp.Float:
    """
    ``expr.evalf(digits)``, computed with arb whenever possible (otherwise by :func:`_evalf_fallback`).
    Same result type and binary precision as ``expr.evalf(digits)``; values
    agree to the requested precision (verified against sympy at 80 000 digits
    for every ready-made constant).  Cached per process (16 entries, a few
    tens of KB each at 10⁵ digits).
    :param expr: Numeric sympy expression (no free symbols).
    :param digits: Decimal digits (positive integer).
    :raises ValueError: if *digits* is not a positive integer.
    :return: A ``Float`` with binary precision ``dps_to_prec(digits)``.
    """
    _check_digits(digits)
    try:
        return arb_value(expr, digits)
    except Unsupported:
        return _evalf_fallback(expr, int(digits))


def _evalf_fallback(expr: sp.Expr, digits: int) -> sp.Float:
    """
    ``expr.evalf(digits)`` for what arb cannot evaluate; at high precision it frees mpmath's caches afterwards.

    At ``digits >= fallback_release_digits()`` (from ``search.MAX_CONSTANT_CACHE_MB``) it logs a warning (once per
    expression) and frees mpmath's memo caches afterwards; the peak memory of
    the evalf call itself remains (≈ 0.42 MB·(digits/1000)² for ζ(n)).
    :param expr: Numeric sympy expression.
    :param digits: Decimal digits (positive integer).
    :return: ``sp.sympify(expr).evalf(digits)``.
    """
    expr = sp.sympify(expr)
    value = expr.evalf(digits)
    if digits >= fallback_release_digits():
        key = sp.srepr(expr)
        if key not in _WARNED_FALLBACKS:
            _WARNED_FALLBACKS.add(key)
            Logger(
                f"high_precision: arb cannot evaluate {expr}; using the sympy/mpmath evalf fallback at "
                f"{digits} digits (slow, and needs ~(digits/1000)² MB while it runs; mpmath's caches are "
                f"released afterwards)", Logger.Levels.warning,
            ).log()
        release_mpmath_caches()
    return value


#: An error |estimate − C| is trusted only when it exceeds the constant's own
#: rounding (1 ulp of C) by at least this many bits, so δ is accurate to ~12 digits.
ERROR_MARGIN_BITS = 40


def error_is_resolved(err: sp.Expr, reference: sp.Float, margin_bits: int = ERROR_MARGIN_BITS) -> bool:
    """
    Whether ``err = |estimate − reference|`` is a real error, not rounding noise.

    *reference* is the constant rounded to ``reference._prec`` bits, so it is
    within about 1 ulp of the true value (sympy's ``evalf`` rounds twice and can
    be 1 ulp off; arb is correctly rounded).  An ``err`` within a few ulps of
    that — in particular exactly 0 — says nothing about the estimate: the
    estimate agrees with the constant *at least* to the reference's precision.
    Requiring ``err >= 2**margin_bits`` ulps makes the relative uncertainty of
    ``err`` at most ~``2**(1 - margin_bits)``.
    :param err: The computed ``|estimate − reference|``.
    :param reference: The constant as a sympy ``Float`` (its precision defines the ulp).
    :param margin_bits: Required distance, in bits, above one ulp.
    :return: ``True`` if *err* is at least ``2**margin_bits`` ulps of *reference*.
    """
    e = sp.Float(err, reference._prec)._mpf_
    if e[1] == 0:                                    # exactly zero (Float(0) != 0 in sympy)
        return False
    r = reference._mpf_
    if r[1] == 0:
        return True                                  # reference 0: any nonzero error is real
    log2_err = e[2] + e[3]                           # exponent + bit count ~ floor(log2 |err|) + 1
    log2_ulp = r[2] + r[3] - reference._prec         # log2 of one ulp of the reference
    return log2_err - log2_ulp >= margin_bits


def resolved_error(estimate: sp.Expr, constant: sp.Expr, digits: int, max_digits: int):
    """
    ``|estimate − constant|`` at the first precision (doubling from *digits*,
    capped at *max_digits*) where it is a real error (:func:`error_is_resolved`).
    :param estimate: The rational estimate (exact).
    :param constant: The constant's sympy expression.
    :param digits: Starting precision in decimal digits (positive).
    :param max_digits: Precision cap in decimal digits (positive).
    :raises ValueError: if *digits* or *max_digits* is not a positive integer.
    :return: ``(err, digits_used, reference)``; ``err`` is ``None`` when even
        *max_digits* digits cannot resolve it (the estimate agrees with the
        constant beyond *max_digits* digits).
    """
    _check_digits(digits)
    _check_digits(max_digits)
    digits = int(min(digits, max_digits))
    while True:
        reference = high_precision(constant, digits)
        err = sp.Abs(estimate - reference)
        if error_is_resolved(err, reference):
            return err, digits, reference
        if digits >= max_digits:
            return None, digits, reference
        digits = int(min(digits * 2, max_digits))


# Precision of the logarithms below: the results are used as 10–30-digit floats.
LOG_DPS = 30


def log_of_integer(value) -> sp.Float:
    """
    Natural logarithm of an exact integer (any size), as a ``LOG_DPS``-digit ``Float``.

    Computed with mpmath directly: ``sp.log(Integer)`` asks sympy facts about the
    integer (``is_negative`` …), and depending on the process's hash seed the
    assumption system runs a pure-Python primality test on it — minutes for the
    10⁴-digit denominators of long trajectories.
    :param value: An integer (anything ``int()`` accepts), positive.
    :return: ln(value) as a ``LOG_DPS``-digit ``Float``.
    """
    import mpmath as mp
    with mp.workdps(LOG_DPS):
        return sp.Float(mp.log(mp.mpf(int(value))), LOG_DPS)


def delta_from_error(err: sp.Expr, denominator) -> sp.Float:
    """
    δ = −1 − log|err| / log(q) for an error ``err`` (> 0) and an exact denominator ``q``.

    Numeric equivalent of ``-1 - sp.log(err) / sp.log(q)`` without sympy's
    assumption system on the huge integer ``q`` (see :func:`log_of_integer`).
    :param err: The error |estimate − constant| (> 0).
    :param denominator: The exact denominator q of the estimate (q > 1).
    :return: δ as a ``LOG_DPS``-digit ``Float``.
    """
    import mpmath as mp
    with mp.workdps(LOG_DPS):
        log_err = mp.log(mp.mpf(sp.Float(err, LOG_DPS)._mpf_))
        return sp.Float(-1 - log_err / mp.log(mp.mpf(int(denominator))), LOG_DPS)
