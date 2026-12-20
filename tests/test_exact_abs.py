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


def test_huge_integer_logs_are_correct_and_never_primality_tested(monkeypatch):
    """log q and δ = −1 − log err / log q of a 27 000-digit q are correct to 25 digits without isprime."""
    import sympy.ntheory.primetest as primetest

    def no_isprime(n):
        raise AssertionError("primality test on a huge integer")
    monkeypatch.setattr(primetest, "isprime", no_isprime)
    q = sp.Integer(3 ** 56_600 + 7)                           # ≈ 27 000 digits (built in Python: sp.Integer ** may ask is_prime)
    err = sp.Rational(1, 10 ** 5000)
    with mpmath.workdps(60):
        log_q = mpmath.mpf(56_600) * mpmath.log(3)           # + log(1 + 7·3⁻⁵⁶⁶⁰⁰): far below 60 digits
        expected_delta = -1 + 5000 * mpmath.log(10) / log_q
        assert abs(mpmath.mpf(log_of_integer(q)._mpf_) - log_q) < log_q * mpmath.mpf(10) ** -25
        assert abs(mpmath.mpf(delta_from_error(err, q)._mpf_) - expected_delta) < mpmath.mpf(10) ** -25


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
