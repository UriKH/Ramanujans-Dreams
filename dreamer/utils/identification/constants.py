"""
Per-worker cache of target constants at high precision.

Identification needs round(L·10^P) at P up to tens of thousands of digits, with P changing per trajectory.  Measured
(``context/investigations/identify_lll/arb_profile/``): holding L costs ≈ 0.42 bytes per digit (26 KB at 60 000
digits), while re-evaluating costs up to 0.17 s for ordinary constants and seconds to minutes — and gigabytes — for
polygamma / Hurwitz forms.  So each worker keeps **one** binary value per constant, at the largest precision asked for
so far, and derives round(L·10^P) for any lower P by a shift and one multiplication (as fast as a fresh Lint).  A
larger P re-evaluates once at max(P, growth·P_max), so slowly rising precisions do not re-evaluate every time.

Memory goal (user, 2026-11-20): minimise memory without hurting performance; ≤ 100 MB is acceptable, 1 GB per process
is not.  The cache itself stays far below that; what can exceed it is the *evaluation* (arb's polygamma at rational
arguments keeps ≈ 1.3 GB at 60 000 digits, not returned to the OS).  Such evaluations are reported with the constant,
so the run can switch to a series form (e.g. L(2,χ−3) = ``calegary``, the 3F2 form, ≈ 1300× faster at 60 000 digits).
"""
import math
from dataclasses import dataclass
from typing import Dict, Optional

import sympy as sp

from dreamer.utils.constants.high_precision import high_precision
from dreamer.utils.identification.scoring import lint_from_mpf
from dreamer.utils.logger import Logger

#: Guard digits of a stored value beyond the precision it serves (rounding of L·10^P stays exact).
_GUARD_DIGITS = 10


def _rss_bytes() -> Optional[int]:
    """
    Resident memory of this process (for the memory report of an evaluation).
    :return: Resident memory of this process in bytes, or None when psutil is unavailable (or fails).
    """
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except Exception:  # noqa: BLE001 — memory reporting must never break identification
        return None


@dataclass
class _Entry:
    """
    One cached constant value.
    :ivar mpf: The value as a binary float tuple (``_mpf_`` of a sympy Float), with guard digits.
    :ivar digits: The largest P it serves exactly.
    """
    mpf: tuple
    digits: int


class ConstantCache:
    """
    One high-precision value per constant; round(L·10^P) for every P up to the largest evaluated.
    """

    def __init__(self, growth: float = 1.5, memory_budget_bytes: int = 100 * 2 ** 20):
        """
        Creates an empty cache.
        :param growth: When a larger P is needed, evaluate at max(P, growth·P_max).
        :param memory_budget_bytes: Report an evaluation that grows the process by more than this.
        """
        self._growth = growth
        self._budget = memory_budget_bytes
        self._entries: Dict[str, _Entry] = {}

    @staticmethod
    def _key(constant: sp.Expr) -> str:
        """
        Cache key of a constant: the ``srepr`` of its sympy expression.
        :param constant: The constant.
        :return: The key.
        """
        return sp.srepr(sp.sympify(constant))

    def precision(self, constant: sp.Expr) -> int:
        """
        The precision a constant is cached at.
        :param constant: The constant.
        :return: The largest P served without re-evaluating (0 when not cached).
        """
        entry = self._entries.get(self._key(constant))
        return entry.digits if entry else 0

    def lint(self, constant: sp.Expr, precision: int) -> int:
        """
        round(L·10^P), from the cached value when it is precise enough; otherwise the constant is re-evaluated at
        P (first time) or max(P, growth·P_max) and the cached value replaced.
        :param constant: The constant (sympy expression).
        :param precision: P.
        :return: Lint with |Lint − L·10^P| ≤ 1.
        """
        key = self._key(constant)
        entry = self._entries.get(key)
        if entry is None or entry.digits < precision:
            target = precision if entry is None else max(precision, math.ceil(self._growth * entry.digits))
            entry = self._evaluate(constant, target)
            self._entries[key] = entry
        return lint_from_mpf(entry.mpf, int(precision))

    def _evaluate(self, constant: sp.Expr, digits: int) -> _Entry:
        """
        Evaluates a constant at ``digits`` (+ guard digits) and logs a warning when the evaluation grew the process's
        memory by more than the budget.
        :param constant: The constant (sympy expression).
        :param digits: The precision P the entry must serve.
        :return: The new entry.
        """
        before = _rss_bytes()
        value = high_precision(sp.sympify(constant), int(digits) + _GUARD_DIGITS)
        after = _rss_bytes()
        if before is not None and after is not None and after - before > self._budget:
            Logger(
                f"Evaluating the constant {sp.sympify(constant)} at {digits} digits grew this process's memory by "
                f"{(after - before) / 2 ** 20:.0f} MB (budget {self._budget / 2 ** 20:.0f} MB). Memory of such "
                f"evaluations is usually not returned; use a series form of the constant if one exists "
                f"(e.g. L(2,chi_-3) = calegary).",
                Logger.Levels.warning,
            ).log()
        return _Entry(mpf=value._mpf_, digits=int(digits))

    def nbytes(self) -> int:
        """
        Memory held by the cache.
        :return: Approximate bytes held by the cached mantissas.
        """
        return sum((int(e.mpf[1]).bit_length() + 7) // 8 for e in self._entries.values())

    def clear(self) -> None:
        """
        Drop every cached value.
        """
        self._entries.clear()


_WORKER_CACHE: Optional[ConstantCache] = None


def worker_cache() -> ConstantCache:
    """
    The per-process cache.
    :return: This process's constant cache (created on first use).
    """
    global _WORKER_CACHE
    if _WORKER_CACHE is None:
        _WORKER_CACHE = ConstantCache()
    return _WORKER_CACHE
