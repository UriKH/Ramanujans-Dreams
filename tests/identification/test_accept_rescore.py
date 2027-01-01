"""R98: ``_Search.accept`` decides each form once.

The ladder and the window steps return forms again (7–16 % of all accepts, R95 measurement), mostly from an LLL call
at another weight, i.e. another starting precision (hint 2w + 100).  A resolved score's digits used to move with the
precision in the last bits (|Δdigits| ≤ 2.9e−11 measured), so a lookup by form alone was not exact.  ``accept`` now
asks for STABLE scores (``scoring`` module docstring): escalated until e ≥ 10^40·|q·a|, digits the nearest double to
P + log10|q·a| − log10 e — the same for every precision.  The verdict (candidate or rejection) is then stored and
returned (user 2026-12-24: "If this is only a positive change on runtime, great and do it. Make sure we don't lose
anything.").
"""
import math

import mpmath
import pytest
import sympy as sp

from dreamer.utils.identification import pipeline as pl
from dreamer.utils.identification import scoring as sc
from dreamer.utils.identification.constants import worker_cache
from identification_cases import DIR_A, START_A, WEAK_A, walk_column

HINTS = (100, 1000, 2000, 3000, 12345)


@pytest.fixture(scope="module")
def ic():
    return pl.IntegerColumn.from_rationals(walk_column(START_A, DIR_A, 1000))


@pytest.fixture
def scores(monkeypatch):
    """The hints of every scoring call (one per member per scored form)."""
    calls, real = [], pl.score
    monkeypatch.setattr(pl, "score", lambda *a, **k: calls.append(a[3]) or real(*a, **k))
    return calls


def _search(ic):
    return pl._Search(ic, pl._members(sp.log(2)), [], pl.IdentifySettings())


def _joint(form, sign=1):
    p, q = form
    return tuple(sign * x for x in q), (tuple(sign * x for x in p),)


def test_stable_score_is_the_same_double_for_every_hint(ic):
    """A stable score gives bit-identical digits from every starting precision (a plain one moves in the last bits),
    and they equal −log10|p·a/q·a − log 2| to the last bit (mpmath at 3000 digits)."""
    form, dps = WEAK_A, mpmath.mp.dps
    got = {pl.score(ic, form, sp.log(2), h, stable=True).digits for h in HINTS}
    assert len(got) == 1
    with mpmath.workdps(3000):
        ref = float(-mpmath.log10(abs(mpmath.mpf(ic.dot(form[0])) / ic.dot(form[1]) - mpmath.log(2))))
    assert got == {ref}
    s = pl.score(ic, form, sp.log(2), 2000, stable=True)
    assert s.stable and s.resolved
    assert mpmath.mp.dps == dps


def test_stable_needs_the_margin(ic):
    """Stable only when e > 10^40·|q·a|; just resolved is not stable (its digits can move by up to 0.3)."""
    p, q = WEAK_A
    d = pl.score(ic, WEAK_A, sp.log(2), 2000).digits
    P = int(d) + 10                                     # resolved, but < digits + 40
    s = sc.form_score(ic, WEAK_A, worker_cache().lint(sp.log(2), P), P, with_delta=False, stable=True)
    assert s.resolved and not s.stable
    P = int(d) + 60
    s = sc.form_score(ic, WEAK_A, worker_cache().lint(sp.log(2), P), P, with_delta=False, stable=True)
    assert s.stable
    assert sc.STABLE_MARGIN == 40 and sc._STABLE_BITS == math.ceil(40 * math.log2(10))


def test_accepted_form_is_decided_once(ic, scores):
    """A form accepted before (also given as its negative, at another hint) is returned without a second score, and
    equals a fresh accept at any hint, bit for bit."""
    s = _search(ic)
    first = s.accept(_joint(WEAK_A), 2000)
    assert first is not None and len(scores) == 1
    assert s.accept(_joint(WEAK_A, -1), 3000) == first
    assert s.accept(_joint(WEAK_A), 100) == first
    assert len(scores) == 1 and s.seen[first.joint] == first
    assert all(_search(ic).accept(_joint(WEAK_A), h) == first for h in HINTS)


def test_rejected_form_is_decided_once(ic, scores):
    """A form rejected after scoring (the ratio of two column entries: no digits of log 2) is not scored again."""
    s = _search(ic)
    bad = ((1, 0, 0), ((0, 1, 0),))
    assert s.accept(bad, 2000) is None
    assert len(scores) == 1
    assert s.accept(bad, 3000) is None and len(scores) == 1
    assert not s.seen


def test_unstable_score_is_decided_again(ic, monkeypatch):
    """A score that is not stable (escalation bound reached) is not stored: the form is scored at every call, and the
    latest candidate is in ``seen``, as before R98."""
    calls, real = [], pl.score

    def unstable(*a, **k):
        calls.append(a[3])
        out = real(*a, **k)
        return sc.FormScore(digits=out.digits + len(calls) * 1e-9, delta=None, resolved=True, denominator=None,
                            den_abs=out.den_abs, stable=False)
    monkeypatch.setattr(pl, "score", unstable)
    s = _search(ic)
    a = s.accept(_joint(WEAK_A), 2000)
    b = s.accept(_joint(WEAK_A), 3000)
    assert calls == [2000, 3000] and a != b and s.seen[a.joint] == b
