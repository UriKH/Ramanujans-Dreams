"""R98: ``_Search.accept`` does not score a form again that it already accepted at the same starting precision.

The ladder and the window steps return accepted forms again (7–16 % of all accepts, R95 measurement). A re-score at
the SAME starting precision repeats the same computation, so the stored candidate is returned. A re-score at a
DIFFERENT starting precision is still computed: the digits P + log10|q·a| − log10 e depend on P in the last bits
(measured on 3F2(−⅓) rows: |Δdigits| up to 1.5e−11), and ``seen`` keeps the latest score — so the result, and every
stored row, stays exactly as before.
"""
import pytest
import sympy as sp

from dreamer.utils.identification import pipeline as pl
from identification_cases import DIR_A, START_A, WEAK_A, walk_column


@pytest.fixture(scope="module")
def ic():
    return pl.IntegerColumn.from_rationals(walk_column(START_A, DIR_A, 1000))


@pytest.fixture
def scores(monkeypatch):
    """Counts the calls of the scoring (one per member per scored form)."""
    calls, real = [], pl.score
    monkeypatch.setattr(pl, "score", lambda *a, **k: calls.append(a[3]) or real(*a, **k))
    return calls


def _search(ic):
    return pl._Search(ic, pl._members(sp.log(2)), [], pl.IdentifySettings())


def _joint(form, sign=1):
    p, q = form
    return tuple(sign * x for x in q), (tuple(sign * x for x in p),)


def test_same_form_same_precision_is_not_scored_again(ic, scores):
    """The second accept of a form (also as its negative) at the same hint returns the stored candidate unscored."""
    s = _search(ic)
    first = s.accept(_joint(WEAK_A), 2000)
    assert first is not None and scores == [2000]
    again = s.accept(_joint(WEAK_A, -1), 2000)
    assert scores == [2000]
    assert again == first and s.seen[first.joint] == first


def test_other_precision_is_scored_and_latest_score_is_kept(ic, scores):
    """A different hint is scored again; ``seen`` holds the latest score, as a fresh re-score would give."""
    s = _search(ic)
    a = s.accept(_joint(WEAK_A), 2000)
    b = s.accept(_joint(WEAK_A), 3000)
    assert scores == [2000, 3000]
    assert s.seen[a.joint] == b
    back = s.accept(_joint(WEAK_A), 2000)              # stored from the first call, not scored a third time
    assert scores == [2000, 3000]
    assert back == a == _search(ic).accept(_joint(WEAK_A), 2000)
    assert s.seen[a.joint] == a
