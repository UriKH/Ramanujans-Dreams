"""Tests for the arb-based high-precision constant evaluator.

``high_precision(expr, digits)`` replaces ``expr.evalf(digits)`` in the δ code
(mpmath needed GBs for 10⁵-digit constants).  These tests pin that it:

  - agrees with sympy / mpmath to the requested precision for every ready-made
    constant and every arb-converted node (80 000 digits verified once by
    ``scratchpad/verify80k.py``, see roadmap 2026-10-11);
  - returns a ``Float`` with exactly evalf's binary precision;
  - falls back to ``evalf`` for unsupported expressions, values outside the real
    domain and zero values;
  - leaves δ unchanged on a real trajectory, including the precision-escalation
    path, and δ equals the δ of the true error;
  - frees mpmath's caches after a large evalf fallback (R22/R29), with the
    threshold set by ``search.MAX_CONSTANT_CACHE_MB`` (R31);
  - (regression) a handler switching constants does not reuse the previous
    constant's high-precision value.

Sweeps over many expressions run in one test each and report every failing
expression at once (cheaper to collect than one test per expression).
"""

import math

import mpmath
import pytest
import sympy as sp
from mpmath.libmp import gammazeta as _gammazeta

import dreamer.utils.constants.high_precision as hp_mod
from dreamer.utils.constants import ready_made_consts as R
from dreamer.utils.constants.high_precision import (
    Unsupported, arb_value, error_is_resolved, high_precision, resolved_error,
)
from dreamer.utils.logger import Logger

DIGITS = 3000

CONSTANTS = {
    "e": R.e.value_sympy,
    "pi": R.pi.value_sympy,
    "euler_gamma": R.euler_gamma.value_sympy,
    "pi_squared": R.pi_squared.value_sympy,
    "catalan": R.catalan.value_sympy,
    "gompertz": R.gompertz.value_sympy,
    "calegary": R.calegary.value_sympy,
    "zeta2": R.zeta(2).value_sympy,
    "zeta3": R.zeta(3).value_sympy,
    "zeta5": R.zeta(5).value_sympy,
    "log2": R.log(2).value_sympy,
    "sqrt2": R.sqrt(2).value_sympy,
    "pi_cubed": R.power(R.pi, 3).value_sympy,
    "golden": sp.GoldenRatio,
    "mixed": 3 * sp.zeta(3) / 2 - sp.pi ** 2 / 7 + sp.log(3) * sp.sqrt(5),
    "polylog": sp.polylog(3, sp.Rational(1, 2)),
    "gamma_quarter": sp.gamma(sp.Rational(1, 4)),
    "trig": sp.atan(sp.Rational(1, 3)) + sp.cos(1) - sp.sin(2),
    "negative": -sp.exp(2) + sp.Rational(1, 7),
}

_h = sp.Rational(1, 2)
#: Further nodes converted to arb (R28, polygamma / Hurwitz ζ, E_ν) — each its own converter.
ARB_NODES = {
    "besselj": sp.besselj(0, 1), "besselj_half": sp.besselj(_h, 3), "bessely": sp.bessely(1, 2),
    "besseli": sp.besseli(2, sp.Rational(1, 3)), "besselk": sp.besselk(0, 2),
    "erf": sp.erf(_h), "erfc": sp.erfc(2), "erfi": sp.erfi(1),
    "asin": sp.asin(sp.Rational(1, 3)), "acos": sp.acos(sp.Rational(-1, 4)), "tan": sp.tan(2),
    "sinh": sp.sinh(1), "cosh": sp.cosh(2), "tanh": sp.tanh(_h),
    "asinh": sp.asinh(3), "acosh": sp.acosh(2), "atanh": sp.atanh(sp.Rational(1, 5)),
    "lambertw": sp.LambertW(1), "lambertw_neg": sp.LambertW(sp.Rational(-1, 4)),
    "airyai": sp.airyai(1), "airybi": sp.airybi(-1),
    "Si": sp.Si(1), "Ci": sp.Ci(2), "Shi": sp.Shi(1), "Chi": sp.Chi(2), "li": sp.li(2),
    "fresnels": sp.fresnels(1), "fresnelc": sp.fresnelc(2), "loggamma": sp.loggamma(sp.Rational(7, 2)),
    "elliptic_k": sp.elliptic_k(_h), "elliptic_e": sp.elliptic_e(sp.Rational(1, 3)),
    "uppergamma": sp.uppergamma(_h, 3), "lowergamma": sp.lowergamma(sp.Rational(1, 3), 1),
    "mixed": sp.besselj(0, 1) + sp.zeta(5) - sp.erf(1) * sp.pi,
    # generic polygamma / Hurwitz ζ (the fast ψ₁(p/3) route and L(2, χ₋₃) are in test_rational_polygamma.py)
    "digamma": sp.polygamma(0, sp.Rational(2, 5)), "hurwitz3": sp.zeta(3, sp.Rational(3, 4)),
    "expint": sp.expint(1, 1), "gompertz_expint": sp.E * sp.expint(1, 1), "expint3": sp.expint(3, _h),
}
#: 1000 digits: the converters are precision-independent code; the precision handling itself is checked at
#: 3000 digits on CONSTANTS and at 15/200/1000 digits below.  (mpmath's Y_n / K_n / polygamma references are
#: also slow at 3000 digits.)
ARB_NODE_DIGITS = 1000

#: Not supported by arb (→ evalf fallback): no converter, complex values, or outside the real domain.
UNSUPPORTED = [sp.airyaiprime(1), sp.I + 1, sp.log(-2), (-2) ** sp.Rational(1, 3),
               sp.asin(2), sp.acosh(_h), sp.bessely(0, -1), sp.LambertW(-1), sp.elliptic_k(2),
               sp.atanh(2), sp.Ci(-1), sp.LambertW(sp.Rational(-1, 4), -1),
               sp.log(sp.Add(sp.Integer(3), -sp.pi, evaluate=False), evaluate=False)]


def agreeing_digits(a: sp.Float, b: sp.Float) -> float:
    """Relative agreement of two Floats in decimal digits (inf if identical)."""
    diff = abs(a - b)
    if diff == 0:
        return math.inf
    return float(-sp.log(diff / abs(b), 10).evalf(20))


def _disagreements(exprs: dict, digits: int, check_prec: bool = True) -> list:
    """Names whose arb value (no fallback) misses ``digits`` digits or evalf's binary precision."""
    bad = []
    for name, expr in exprs.items():
        try:
            ours = arb_value(expr, digits)
        except Unsupported:
            bad.append(f"{name}: not converted")
            continue
        got = agreeing_digits(ours, expr.evalf(digits + 30))
        if got < digits:
            bad.append(f"{name}: {got:.1f} < {digits} digits")
        elif check_prec and ours._prec != expr.evalf(digits)._prec:
            bad.append(f"{name}: precision {ours._prec} != evalf's")
    return bad


@pytest.mark.timeout(300)
def test_ready_made_constants_agree_with_sympy():
    """Every ready-made constant: arb value correct to 3000 digits with evalf's binary precision."""
    assert _disagreements(CONSTANTS, DIGITS) == []


@pytest.mark.timeout(300)
def test_arb_nodes_agree_with_sympy():
    """Every arb-converted function node (Bessel, erf, Lambert W, polygamma, Hurwitz ζ, E_ν, …) is correct."""
    assert _disagreements(ARB_NODES, ARB_NODE_DIGITS) == []


def test_arb_nodes_agree_at_several_precisions():
    """Low (15), medium (200) and high (1000) precisions: the guard bits suffice at every level."""
    sample = {k: ARB_NODES[k] for k in ("besselj", "erf", "lambertw", "elliptic_k", "Chi", "mixed")}
    bad = [b for digits in (15, 200, 1000) for b in _disagreements(sample, digits, check_prec=False)]
    assert bad == []


def test_known_answers_match_mpmath():
    """Independent mpmath references at 50 and 200 digits (multi-precision rule)."""
    cases = [(sp.zeta(3), lambda: mpmath.zeta(3)), (sp.pi, lambda: mpmath.pi), (sp.Catalan, lambda: mpmath.catalan),
             (sp.EulerGamma, lambda: mpmath.euler), (-sp.E * sp.Ei(-1), lambda: -mpmath.e * mpmath.ei(-1))]
    for digits in (50, 200):
        for expr, reference in cases:
            with mpmath.workdps(digits + 30):
                ref = reference()
                ours = mpmath.mpf(arb_value(expr, digits)._mpf_)
                assert abs(ours - ref) <= abs(ref) * mpmath.mpf(10) ** (-digits), (expr, digits)


def test_cancellation_needs_more_guard_bits():
    """exp(π√163) − 640320³ − 744 ≈ −7.5·10⁻¹³ cancels ~30 digits (> the 64 guard bits of the first attempt):
    the retry loop must still deliver the full 100 digits."""
    expr = sp.Add(sp.exp(sp.pi * sp.sqrt(163)), -640320 ** 3 - 744, evaluate=False)
    with mpmath.workdps(160):
        ref = mpmath.exp(mpmath.pi * mpmath.sqrt(163)) - 640320 ** 3 - 744
    ours = mpmath.mpf(arb_value(expr, 100)._mpf_)
    assert ref < 0 and abs(ours - ref) <= abs(ref) * mpmath.mpf(10) ** -100


def test_exact_inputs_float_zero_and_abs():
    """A Float input is used exactly; an exact zero Float term and an unevaluated Abs of a negative are correct."""
    x = sp.Float("1.25", 50)
    assert arb_value(x * sp.pi, 200) == (sp.Rational(5, 4) * sp.pi).evalf(200)
    assert arb_value(sp.Add(sp.Float(0), sp.pi, evaluate=False), 60) == sp.pi.evalf(60)
    absval = sp.Abs(sp.Add(sp.Integer(3), -sp.pi, evaluate=False), evaluate=False)
    assert agreeing_digits(arb_value(absval, 80), (sp.pi - 3).evalf(110)) >= 80


def test_unsupported_falls_back_to_evalf():
    """Expressions arb cannot evaluate as a real number raise Unsupported, and high_precision returns evalf's value
    (never a wrong real value, e.g. for asin(2) or a log of a negative)."""
    for expr in UNSUPPORTED:
        with pytest.raises(Unsupported):
            arb_value(expr, 50)
        high_precision.cache_clear()
        assert high_precision(expr, 50) == expr.evalf(50), expr


def test_zero_value_falls_back():
    """A ball around 0 has no relative accuracy: arb refuses a non-folded zero; an exact 0 stays 0."""
    assert high_precision(sp.Integer(0), 30) == 0
    zero = sp.Add(sp.zeta(2), -sp.pi ** 2 / 6, evaluate=False)
    with pytest.raises(Unsupported):
        arb_value(zero, 30)


def test_cached_and_flint_precision_restored():
    """Repeated calls hit the cache, and flint's global precision is restored after an evaluation."""
    from flint import ctx

    before = ctx.prec
    high_precision.cache_clear()
    assert high_precision(sp.zeta(3), 500) is high_precision(sp.zeta(3), 500)
    assert ctx.prec == before


def test_digits_guardrails():
    """Non-positive / non-integer precisions are rejected by every entry point; 1 digit is valid; a start precision
    above the cap is clamped to the cap."""
    high_precision.cache_clear()
    for bad in (0, -5, 2.5, True, "10", None):
        for call in (lambda: high_precision(sp.pi, bad), lambda: arb_value(sp.pi, bad),
                     lambda: resolved_error(sp.Rational(22, 7), sp.pi, bad, 100),
                     lambda: resolved_error(sp.Rational(22, 7), sp.pi, 10, bad)):
            with pytest.raises(ValueError):
                call()
    assert arb_value(sp.pi, 1)._prec == sp.pi.evalf(1)._prec
    err, digits, _ = resolved_error(sp.Rational(22, 7), sp.pi, 500, 100)
    assert digits == 100 and err is not None


# ---------------------------------------------------------------------------
# δ precision escalation: rounding noise is never taken as the error
# ---------------------------------------------------------------------------

def _true_error_digits(estimate, constant, digits=5000):
    """-log10 |estimate - constant| with the constant far beyond the agreement."""
    return float(-sp.log(abs(estimate - arb_value(constant, digits)), 10).evalf(15))


class TestErrorResolution:
    def test_zero_and_ulp_level_errors_are_noise(self):
        """Errors at the constant's rounding level (0, 1 ulp, 2³⁰ ulp) are not resolved; 2⁴⁵ ulp is; with a zero
        reference any nonzero error is real."""
        c = high_precision(sp.zeta(3), 100)
        ulp = sp.Float(2, c._prec) ** (c._mpf_[2])          # one unit in the last place
        assert not error_is_resolved(sp.Float(0), c)
        assert not error_is_resolved(abs(ulp), c)
        assert not error_is_resolved(abs(ulp) * 2 ** 30, c)
        assert error_is_resolved(abs(ulp) * 2 ** 45, c)
        zero = sp.Float(0, 100)
        assert error_is_resolved(sp.Float("1e-50", 100), zero)
        assert not error_is_resolved(sp.Float(0, 100), zero)

    def test_escalates_past_the_agreement(self):
        """An estimate agreeing with ζ(3) to ~300 digits: starting at 50 digits the resolution climbs past 300, and
        the error is the true one."""
        estimate = sp.Rational(sp.zeta(3).evalf(300)) + sp.Rational(1, 10 ** 300)
        err, digits, ref = resolved_error(estimate, sp.zeta(3), 50, 10_000)
        assert digits > 300
        true_digits = _true_error_digits(estimate, sp.zeta(3))
        assert abs(float(-sp.log(err, 10).evalf(15)) - true_digits) < 1e-9

    def test_gives_up_at_max(self):
        """Agreement beyond the cap returns no error (never a noise error)."""
        estimate = sp.Rational(sp.zeta(3).evalf(2000))
        err, digits, _ = resolved_error(estimate, sp.zeta(3), 50, 400)
        assert err is None and digits == 400

    def test_old_rule_was_fooled_by_one_ulp(self):
        """Regression (4F3): evalf rounds twice and can be 1 ulp off; the old rule (escalate only on err == 0)
        accepted that ulp as the error."""
        c = sp.zeta(3).evalf(200)
        ulp = sp.Float(2, c._prec) ** (c._mpf_[2])
        estimate = sp.Rational(c) + sp.Rational(abs(ulp))   # agrees to ~200 digits
        assert sp.Abs(estimate - c) != 0                     # old rule: "resolved"
        err, digits, _ = resolved_error(estimate, sp.zeta(3), 200, 10_000)
        assert digits > 200 and err is not None


# ---------------------------------------------------------------------------
# δ on a real trajectory
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def log2_shard():
    """2F1(z=-1) log(2) shard with interior (1, 1, 3) — identifies on most rays."""
    from dreamer.configs import config
    from dreamer.configs.system import sys_config
    from dreamer.extraction.extractor import ShardExtractor
    from dreamer.loading import BaseCMF
    from ramanujantools.cmf import pFq as _rt_pFq

    const = R.log(2)
    old = (config.search.DEFAULT_USES_INV_T, config.extraction.STRATEGY,
           config.extraction.LOAD_SHARD_CACHE, sys_config.EXPORT_CMFS)
    config.search.DEFAULT_USES_INV_T = False
    config.extraction.STRATEGY = "heuristic"
    config.extraction.LOAD_SHARD_CACHE = False
    sys_config.EXPORT_CMFS = None
    try:
        # BaseCMF: a native type-2 walk (a type-2 pFq formatter is converted to type 1, R1).
        shards = ShardExtractor([const], BaseCMF(const, "pFq_2_1_-1", _rt_pFq(2, 1, -1)).to_cmf()).extract()
    finally:
        (config.search.DEFAULT_USES_INV_T, config.extraction.STRATEGY,
         config.extraction.LOAD_SHARD_CACHE, sys_config.EXPORT_CMFS) = old
    for sh in shards:
        if tuple(int(v) for v in sh.get_interior_point().values()) == (1, 1, 3):
            return sh
    raise AssertionError("log(2) shard (1,1,3) not found")


def _handler(shard, direction=(2, 1, 3)):
    from ramanujantools import Position
    from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

    syms = list(shard.cmf.matrices.keys())
    return TrajectoryAttributesHandler.from_cmf(
        shard.cmf, Position(dict(zip(syms, direction))), shard.get_interior_point(), searchable=shard,
    )


@pytest.fixture(autouse=True)
def _walk_type(monkeypatch):
    from dreamer.configs import config
    monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", False)


def _true_delta(h, depth):
    """δ of the handler's identified form at ``depth`` from the true error (constant to 20 000 digits)."""
    (p, q), _ = h._pq_vector()
    col = sp.Matrix(h._effective_walk_values(depth)[0])
    estimate = sp.Abs(sp.Rational(sp.Matrix(p).T.dot(col), sp.Matrix(q).T.dot(col)))
    digits = _true_error_digits(estimate, R.log(2).value_sympy, 20_000)
    return -1 + digits / float(sp.log(estimate.q, 10).evalf(30))


@pytest.mark.timeout(300)
def test_delta_identical_to_evalf_with_escalation(monkeypatch, log2_shard):
    """A 20-digit start precision forces the escalation loop: δ and the final precision equal evalf's."""
    from dreamer.configs import config
    from dreamer.utils.constants import high_precision as hp_module

    evalf_calls = []

    def evalf(expr, digits):
        evalf_calls.append(digits)
        return sp.sympify(expr).evalf(int(digits))

    def delta_with(evaluator):
        # resolved_error (used by delta_sequence) looks the evaluator up in its own module.
        monkeypatch.setattr(hp_module, "high_precision", evaluator)
        h = _handler(log2_shard)
        h._constant = R.log(2).value_sympy
        return h.delta_sequence([h.walk_depth()])[0], h._constant_resolution

    monkeypatch.setattr(config.search, "CONSTANT_NO_DIGITS_HIGH_RES", 20)
    ref, ref_res = delta_with(evalf)
    assert evalf_calls                                      # the reference really used evalf
    high_precision.cache_clear()
    ours, our_res = delta_with(high_precision)
    assert math.isfinite(ref) and ref_res > 20             # the escalation really happened
    assert ours == ref and our_res == ref_res


@pytest.mark.timeout(300)
def test_delta_equals_true_delta(log2_shard):
    """δ at an explicit depth (default precision) and δ at the held-out depth (``delta()``) equal δ computed from
    the true error."""
    h = _handler(log2_shard)
    h._constant = R.log(2).value_sympy
    assert h.delta_sequence([h.walk_depth()])[0] == pytest.approx(_true_delta(h, h.walk_depth()), rel=1e-9)
    delta = h.delta()
    assert math.isfinite(delta)
    assert delta == pytest.approx(_true_delta(h, h.delta_depth()), rel=1e-9)


@pytest.mark.timeout(300)
def test_constant_swap_resets_high_precision_value(log2_shard):
    """Regression: ``compute_for_constant`` with a second constant on the same handler used the first constant's
    high-precision value for δ."""
    c1 = R.log(2).value_sympy
    c2 = 2 * R.log(2).value_sympy            # same p/q family → also identified
    shared = _handler(log2_shard)
    shared.compute_for_constant(c1)
    swapped = shared.compute_for_constant(c2)[0]
    fresh = _handler(log2_shard).compute_for_constant(c2)[0]
    assert math.isfinite(fresh)
    assert swapped == fresh


@pytest.mark.timeout(300)
@pytest.mark.filterwarnings("ignore:.* is deprecated and will be removed in dreamer v2:DeprecationWarning")
def test_legacy_calc_delta_gives_up_beyond_max(monkeypatch, log2_shard):
    """Legacy path: an estimate agreeing with the constant beyond MAX_CONSTANT_RESOLUTION skips the trajectory
    instead of returning a noise δ."""
    import numpy as np
    from ramanujantools import Position
    from dreamer.configs import config

    monkeypatch.setattr(config.search, "CONSTANT_NO_DIGITS_HIGH_RES", 5)
    monkeypatch.setattr(config.search, "MAX_CONSTANT_RESOLUTION", 10)
    monkeypatch.setattr(log2_shard, "use_inv_t", False)
    syms = list(log2_shard.cmf.matrices.keys())
    traj = Position(dict(zip(syms, (2, 1, 3))))
    start = log2_shard.get_interior_point()
    traj_len = float(np.sqrt(sum(float(v) ** 2 for v in traj.values())))
    m = log2_shard.cmf.trajectory_matrix(traj, start)
    assert log2_shard.calc_delta(m, traj, start, R.log(2).value_sympy, traj_len) == (None, None, None)


# ---------------------------------------------------------------------------
# R22/R29/R31 — memory guard of the evalf fallback (mpmath keeps O(digits²) caches)
# ---------------------------------------------------------------------------

#: arb does not convert cot, so this goes through evalf — and its ζ(5) through mpmath.  cot is cheap in mpmath at
#: the ~10 900-digit default threshold; Ai'(1) (used before) cost ~40 s there (mpmath's Γ(1/3) Bernoulli numbers),
#: over CI's 60 s per-test limit.
FALLBACK_EXPR = sp.cot(1) + sp.zeta(5)


class _FakeLogger:
    records = []
    Levels = Logger.Levels

    def __init__(self, msg, level=None):
        type(self).records.append((msg, level))

    def log(self, *args, **kwargs):
        return None


@pytest.fixture
def fallback_logs(monkeypatch):
    """Captured fallback warnings; fresh lru / warned-once state for every test."""
    _FakeLogger.records = []
    monkeypatch.setattr(hp_mod, "Logger", _FakeLogger)
    monkeypatch.setattr(hp_mod, "_WARNED_FALLBACKS", set())
    high_precision.cache_clear()
    yield _FakeLogger.records
    high_precision.cache_clear()


def test_large_fallback_warns_and_releases_mpmath_caches(fallback_logs):
    """R29: an evalf fallback at the release threshold returns evalf's value, warns once, and frees mpmath's ζ
    caches (R22: ζ(5) at ~164 000 digits left ~19.5 GB of Borwein coefficients behind)."""
    digits = hp_mod.fallback_release_digits()
    reference = FALLBACK_EXPR.evalf(digits)
    hp_mod.release_mpmath_caches()
    assert high_precision(FALLBACK_EXPR, digits) == reference
    assert _gammazeta.borwein_cache == {} and _gammazeta.zeta_int_cache == {}
    assert len(fallback_logs) == 1
    msg, level = fallback_logs[0]
    assert level == Logger.Levels.warning and "fallback" in msg and str(digits) in msg


def test_supported_constants_never_use_the_fallback(monkeypatch, fallback_logs):
    """high_precision routes supported constants to arb, never to the mpmath fallback (GBs at 10⁵ digits)."""
    def forbidden(expr, digits):
        raise AssertionError(f"{expr} reached the evalf fallback")
    monkeypatch.setattr(hp_mod, "_evalf_fallback", forbidden)
    for name in ("pi", "zeta3", "log2", "gompertz", "polylog", "gamma_quarter", "mixed", "negative"):
        high_precision(CONSTANTS[name], 200)
    assert fallback_logs == []


def test_cache_budget_sets_the_release_threshold(monkeypatch, fallback_logs):
    """R31: MAX_CONSTANT_CACHE_MB (default 50 MB ≈ 10 900 digits; 20 MB ≈ 6 900; 0 → release always) moves the
    threshold, and a small budget releases after a small fallback."""
    from dreamer.configs import config

    assert config.search.MAX_CONSTANT_CACHE_MB == 50
    assert hp_mod.fallback_release_digits() == hp_mod.fallback_release_digits(50)
    assert 10_850 <= hp_mod.fallback_release_digits(50) <= 10_950
    assert 6_850 <= hp_mod.fallback_release_digits(20) <= 6_950
    assert hp_mod.fallback_release_digits(0) == 0
    monkeypatch.setattr(config.search, "MAX_CONSTANT_CACHE_MB", 0.5)   # ≈ 1 090 digits
    digits = hp_mod.fallback_release_digits() + 10
    assert digits < 1_200
    reference = FALLBACK_EXPR.evalf(digits)
    hp_mod.release_mpmath_caches()
    assert high_precision(FALLBACK_EXPR, digits) == reference
    assert _gammazeta.borwein_cache == {}
    assert len(fallback_logs) == 1


def test_bad_cache_budget_rejected(monkeypatch):
    """A negative, NaN, string or missing budget is a configuration error."""
    from dreamer.configs import config
    for bad in (-1, float("nan"), "50", None):
        monkeypatch.setattr(config.search, "MAX_CONSTANT_CACHE_MB", bad)
        with pytest.raises(ValueError):
            hp_mod.fallback_release_digits()
