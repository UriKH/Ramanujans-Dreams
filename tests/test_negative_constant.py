"""δ of a negative target constant must equal δ of its absolute value — for both identification engines.

Identification finds a *signed* form: p·v/q·v → C, checked against the signed constant.  RD once compared
``|p·v/q·v|`` with the signed constant, so for C < 0 the error was ≈ 2|C| and δ came out ≈ −1 (run-spec row #5,
L(2,χ₋₃) − ⅔ζ(2) < 0).  The rational p·v/q·v for −C is the one for C up to sign — same reduced denominator, same
|error| — so every quantity below must agree exactly between C and −C.

Case: 3F2(½)/log 2, start (1,−1,−1,−2,−2), direction (1,0,−1,−3,−1), walk type 1 (identified by both engines; the
Gompertz paper seed used before is now "low precision identification" under the 1000-digit rule).
"""

import pytest
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer.configs import config
from dreamer.utils.storage.frequency_list import FrequencyList
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

ENGINES = ("lll", "lirec")


@pytest.fixture(params=ENGINES)
def engine(request, monkeypatch):
    monkeypatch.setattr(config.identification, "ENGINE", request.param)
    return request.param


@pytest.fixture
def lll(monkeypatch):
    monkeypatch.setattr(config.identification, "ENGINE", "lll")


def _handler(constant, searchable=None):
    cmf = rt_pFq(3, 2, sp.Rational(1, 2))
    syms = list(cmf.matrices.keys())

    def pos(t):
        return Position(dict(zip(syms, map(sp.Rational, t))))

    return TrajectoryAttributesHandler.from_cmf(cmf, pos((1, 0, -1, -3, -1)), pos((1, -1, -1, -2, -2)),
                                                constant=constant, walk_type=1, searchable=searchable)


class _Shard:
    """The part of a shard the handler uses: one p/q cache shared by all its constants."""

    def __init__(self):
        self.cache = FrequencyList(max_size=100)


def test_negated_constant_has_the_same_delta(engine):
    """Regression (run-spec row #5): −C gets exactly C's δ, held-out depth and δ sequence, for both engines."""
    pos, neg = _handler(sp.log(2)), _handler(-sp.log(2))
    assert pos.identified() and neg.identified()
    assert neg.delta() == pos.delta()
    assert neg.delta_depth() == pos.delta_depth()
    assert neg.delta_sequence([500, 1000]) == pos.delta_sequence([500, 1000])


def test_shard_cache_does_not_match_the_opposite_sign(lll):
    """A form converging to −C, cached by the shard for target −C, must not be reused as a form of C."""
    shard = _Shard()
    neg = _handler(-sp.log(2), searchable=shard)
    assert neg.identified()
    pos = _handler(sp.log(2), searchable=shard)
    assert pos.identified()
    col, _ = pos._effective_walk_values(pos.delta_depth())
    p, q = pos.p_vector(), pos.q_vector()
    assert sp.Rational(sum(int(a) * c for a, c in zip(p, col)), sum(int(b) * c for b, c in zip(q, col))) > 0
    assert pos.delta() == neg.delta()
