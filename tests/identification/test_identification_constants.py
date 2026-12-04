"""Unit + memory: the per-worker constant cache (``dreamer.utils.identification.constants``).

Decision (user, 2026-11-20; ``context/investigations/identify_lll/arb_profile/``): keep each constant once per worker
at the largest precision asked for so far (≈ 0.42 bytes per digit) and derive round(L·10^P) for any lower P by a
binary shift and one multiplication — recomputing costs up to seconds (and GBs for polygamma/Hurwitz).  Goal: minimal
memory without hurting performance; ≤ 100 MB acceptable, 1 GB per process is not → warn when an evaluation grows the
process beyond the budget.
"""
import pytest
import sympy as sp

from dreamer.utils.identification import constants as cc
from dreamer.utils.identification.scoring import scaled_constant
from dreamer.utils.logger import Logger


class _FakeLogger:
    records = []
    Levels = Logger.Levels

    def __init__(self, msg, level=None):
        self.msg, self.level = msg, level

    def log(self, *a, **k):
        _FakeLogger.records.append((self.msg, self.level))


@pytest.fixture
def capture_logs(monkeypatch):
    _FakeLogger.records = []
    monkeypatch.setattr(cc, "Logger", _FakeLogger)
    return _FakeLogger.records


@pytest.fixture
def counting(monkeypatch):
    """Count the high-precision evaluations the cache makes."""
    calls = []
    real = cc.high_precision

    def wrapped(expr, digits):
        calls.append(digits)
        return real.__wrapped__(expr, digits) if hasattr(real, "__wrapped__") else real(expr, digits)

    monkeypatch.setattr(cc, "high_precision", wrapped)
    return calls


class TestExactness:
    @pytest.mark.parametrize("constant", [sp.log(2), sp.pi, sp.Catalan, sp.zeta(3)])
    @pytest.mark.parametrize("P", [50, 999, 3000])
    def test_equals_direct_evaluation(self, constant, P):
        cache = cc.ConstantCache()
        cache.lint(constant, 4000)
        assert cache.lint(constant, P) == scaled_constant(constant, P)


class TestReuse:
    def test_lower_precision_never_reevaluates(self, counting):
        cache = cc.ConstantCache()
        cache.lint(sp.log(2), 2000)
        n = len(counting)
        for P in (100, 1000, 1999, 2000):
            cache.lint(sp.log(2), P)
        assert len(counting) == n

    def test_growth_is_geometric(self, counting):
        """A larger P evaluates once at max(P, growth·Pmax): slowly rising precisions do not re-evaluate each time."""
        cache = cc.ConstantCache(growth=1.5)
        cache.lint(sp.log(2), 1000)
        cache.lint(sp.log(2), 1100)                 # → evaluated at 1500
        cache.lint(sp.log(2), 1400)                 # hit
        assert cache.precision(sp.log(2)) >= 1500
        assert len(counting) == 2

    def test_separate_entries_per_constant(self):
        cache = cc.ConstantCache()
        cache.lint(sp.log(2), 500)
        cache.lint(sp.pi, 700)
        assert cache.precision(sp.log(2)) >= 500 and cache.precision(sp.pi) >= 700


class TestMemory:
    def test_footprint_is_about_half_a_byte_per_digit(self):
        cache = cc.ConstantCache()
        cache.lint(sp.log(2), 60000)
        assert cache.nbytes() < 0.6 * cache.precision(sp.log(2))

    def test_clear_releases(self):
        cache = cc.ConstantCache()
        cache.lint(sp.log(2), 10000)
        cache.clear()
        assert cache.nbytes() == 0

    def test_warns_when_an_evaluation_exceeds_the_budget(self, monkeypatch, capture_logs):
        """An evaluation that grows the process beyond the budget is reported with the constant (e.g. polygamma
        forms of L(2,χ−3), 1.3 GB at 60k digits — use the series form ``calegary`` instead)."""
        rss = iter([100 * 2 ** 20, 900 * 2 ** 20])
        monkeypatch.setattr(cc, "_rss_bytes", lambda: next(rss))
        cache = cc.ConstantCache(memory_budget_bytes=100 * 2 ** 20)
        cache.lint(sp.log(2), 200)
        assert any("memory" in m and "log(2)" in m for m, _ in capture_logs)

    def test_no_warning_within_budget(self, monkeypatch, capture_logs):
        rss = iter([100 * 2 ** 20, 101 * 2 ** 20])
        monkeypatch.setattr(cc, "_rss_bytes", lambda: next(rss))
        cc.ConstantCache(memory_budget_bytes=100 * 2 ** 20).lint(sp.log(2), 200)
        assert capture_logs == []


def test_worker_cache_is_shared():
    """``worker_cache()`` returns one cache per process."""
    assert cc.worker_cache() is cc.worker_cache()
