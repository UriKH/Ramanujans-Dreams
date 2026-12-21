"""δ of trajectories with huge exact denominators must not stall in sympy's assumption system.

``sp.Abs(Integer)`` and ``sp.log(Integer)`` ask sympy facts about the integer (non-negative,
negative, …); depending on the process's hash seed and cache state the inference reaches
``Integer.is_prime`` and runs a pure-Python primality test on the reduced denominator — ~25 min
for the 27,822-digit denominator below (Zeus run #22, analysis task 257).  Fixed in 4a797a8:
built-in ``abs`` and the mpmath helpers ``log_of_integer`` / ``delta_from_error``.
"""
import os
import subprocess
import sys

import mpmath
import pytest
import sympy as sp

from dreamer.utils.constants.high_precision import delta_from_error, log_of_integer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HUGE_BITS = 3000                     # ≈ 900 digits: no legitimate fact query on the δ paths is this big


@pytest.fixture
def huge_fact_queries(monkeypatch):
    """Record (and refuse) every sympy fact query on a huge exact number; yields the list of offending queries.

    Simulates the stall without waiting for it: ``Integer.is_prime`` is reached only for some hash seeds / cache
    states, but every route to it starts with an uncached fact query (``is_zero``, ``is_extended_nonnegative`` …,
    as ``sp.Abs`` / ``sp.log`` of an Integer do) that goes through ``sympy.core.assumptions._ask`` — looked up as a
    module global by every ``is_<fact>`` property, so patching the module attribute intercepts all of them.  The
    primality test itself is refused too.  Queries are recorded as well as raised because some RD paths (``gcd_slope``)
    swallow exceptions."""
    assumptions = sys.modules["sympy.core.assumptions"]      # ``import sympy.core.assumptions`` yields a function
    import sympy.ntheory.primetest as primetest
    from sympy.core.numbers import Integer
    seen, ask = [], assumptions._ask

    isprime, eval_is_prime = primetest.isprime, Integer._eval_is_prime

    def huge(x):
        if not isinstance(x, (int, sp.Rational)):
            return False
        x = sp.Rational(x)
        return max(abs(x.p), x.q).bit_length() > HUGE_BITS

    def refuse(what):
        seen.append(what)
        raise AssertionError(f"{what} on a huge exact number")

    def guarded_ask(fact, obj):
        return refuse(f"sympy fact query is_{fact}") if huge(obj) else ask(fact, obj)
    monkeypatch.setattr(assumptions, "_ask", guarded_ask)
    monkeypatch.setattr(primetest, "isprime", lambda n: refuse("isprime") if huge(n) else isprime(n))
    monkeypatch.setattr(Integer, "_eval_is_prime",
                        lambda self: refuse("isprime") if huge(self) else eval_is_prime(self))
    sp.core.cache.clear_cache()                               # no fact may come from an earlier test's cache
    yield seen
    sp.core.cache.clear_cache()


def test_guard_catches_the_pre_fix_calls(huge_fact_queries):
    """The simulation is live: ``sp.Abs`` / ``sp.log`` of a huge Integer — the pre-4a797a8 code — trip the guard."""
    q = sp.Integer(3 ** 20_000 + 7)
    for symbolic in (sp.Abs, sp.log):
        with pytest.raises(AssertionError, match="huge exact number"):
            symbolic(q)
    assert abs(q) == q and huge_fact_queries                  # built-in abs asks nothing (recorded: the two above)


def test_huge_integer_logs_are_correct_and_ask_sympy_nothing(huge_fact_queries):
    """log q and δ = −1 − log err / log q of a 27 000-digit q are correct to 25 digits without sympy fact queries."""
    q = sp.Integer(3 ** 56_600 + 7)                           # ≈ 27 000 digits (built in Python: sp.Integer ** may ask is_prime)
    err = sp.Rational(1, 10 ** 5000)
    with mpmath.workdps(60):
        log_q = mpmath.mpf(56_600) * mpmath.log(3)           # + log(1 + 7·3⁻⁵⁶⁶⁰⁰): far below 60 digits
        expected_delta = -1 + 5000 * mpmath.log(10) / log_q
        assert abs(mpmath.mpf(log_of_integer(q)._mpf_) - log_q) < log_q * mpmath.mpf(10) ** -25
        assert abs(mpmath.mpf(delta_from_error(err, q)._mpf_) - expected_delta) < mpmath.mpf(10) ** -25
    assert huge_fact_queries == []


def _pell(n):
    """(x, y) with x + y·√2 = (1 + √2)ⁿ, so |x/y − √2| = 1 / (y·(1 + √2)ⁿ) exactly and gcd(x, y) = 1."""
    r, base = (1, 0), (1, 1)
    while n:
        if n & 1:
            r = (r[0] * base[0] + 2 * r[1] * base[1], r[0] * base[1] + r[1] * base[0])
        base = (base[0] ** 2 + 2 * base[1] ** 2, 2 * base[0] * base[1])
        n >>= 1
    return r


def test_handler_delta_of_huge_reduced_denominator_matches_closed_form(huge_fact_queries):
    """The handler's δ (built-in abs, reduced denominator, signed estimate, delta_from_error) on a 10⁴-digit Pell
    convergent of ±√2, scaled by 10⁵⁰⁰ so the unreduced q·walk is wrong, equals the closed form to 1e-20, and asks
    sympy no fact about the huge numbers (a return to ``sp.Abs`` / ``sp.log`` on them fails here)."""
    from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

    n, k = 26_100, 10 ** 500
    x, y = _pell(n)                                           # y ≈ 10⁹⁹⁹⁰
    with mpmath.workdps(60):
        log_y = mpmath.log(y)
        expected = -1 + (log_y + n * mpmath.log(1 + mpmath.sqrt(2))) / log_y   # −1 − log err / log y
    for sign in (1, -1):                                      # −√2: the estimate must stay signed
        h = TrajectoryAttributesHandler(sp.eye(2), constant=sign * sp.sqrt(2), walk_type=2)
        ok, delta = h._TrajectoryAttributesHandler__compute_delta(
            sp.Matrix([1, 0]), sp.Matrix([0, 1]), [sign * k * x, k * y], sign * sp.sqrt(2))
        assert ok
        with mpmath.workdps(60):
            # err is resolved against a 20 000-digit constant (≈ 20 significant digits of a 10⁻¹⁹⁹⁸⁰ error)
            assert abs(mpmath.mpf(delta._mpf_) - expected) < mpmath.mpf(10) ** -20, (sign, delta)
    assert huge_fact_queries == []


def test_gcd_slope_of_huge_denominators_asks_sympy_nothing(huge_fact_queries, monkeypatch):
    """``gcd_slope`` fits log q̃ₙ of 10³–10⁴-digit denominators (qₙ = 3^(1000·n)) to the exact slope 1000·log 3 without
    sympy fact queries; it swallows exceptions, so the recorded queries are what catches ``sp.log(q)`` here."""
    from types import SimpleNamespace
    from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

    h = TrajectoryAttributesHandler(sp.eye(2), constant=sp.sqrt(2), walk_type=2)
    monkeypatch.setattr(h, "_initial_values", lambda: [1, 0])
    monkeypatch.setattr(h, "_limits", lambda depths: [
        SimpleNamespace(as_rational=lambda d=d: sp.Rational(1, 3 ** (1000 * d))) for d in depths])
    slope = h.gcd_slope(depth=8)
    assert slope is not None and abs(float(slope) - 1000 * float(mpmath.log(3))) < 1e-6
    assert huge_fact_queries == []


# Euler–Gompertz in MeijerG(0,2,2,1,1): start (1,1,0), direction (3,3,-5), dual walk, depth 1000.
SCRIPT = """
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf.meijer_g import MeijerG
from dreamer.configs import config
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
config.configure(search={'DEFAULT_USES_INV_T': True}, identification={'ENGINE': 'lll'})
cmf = MeijerG(0, 2, 2, 1, 1)
keys = list(cmf.matrices.keys())
h = TrajectoryAttributesHandler.from_cmf(
    cmf, Position(dict(zip(keys, (3, 3, -5)))), Position(dict(zip(keys, (1, 1, 0)))),
    constant=sp.E * sp.expint(1, 1), walk_depth=1000, walk_type=1)
print(h.identified(), h.identification_reason().replace(' ', '_'))
"""


@pytest.mark.timeout(300)
@pytest.mark.parametrize("hash_seed", ["0", "5"])
def test_stalled_trajectory_is_fast(hash_seed):
    """The original slow trajectory finishes within 90 s under two hash seeds (5 was the slowest) and is
    unidentified: its exact Poincaré eigenvalues tie at the top (Meijer-G joined the exact path in R55), so it stops
    before LLL as sub-exponential convergence.  (Both engines share this pipeline; seeds 0–7 × both engines were
    swept before R67.)"""
    env = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONPATH=ROOT)
    out = subprocess.run([sys.executable, "-c", SCRIPT], env=env, cwd=ROOT, capture_output=True, text=True,
                         timeout=90)
    identified, reason = out.stdout.split()[-2:]
    assert identified == "False" and reason == "sub-exponential_convergence_(top_eigenvalue_tie)"
