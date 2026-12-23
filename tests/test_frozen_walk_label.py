"""R90: a walk that cannot start because its start is a pole, and whose exact limit there is frozen (rank ≤ 1), is
reported as ``frozen walk`` — not as ``walk failed`` ("fmpq division by zero").

User 2026-12-23: "frozen walk labeling is the way to go. change it."  Labels and logs only: δ and identified rows do
not change.  The rays are real well-poised rays of the R89 parity sample
(``context/investigations/r90_fmpq_div_zero``):

* log2 3F2(½) start (2,1,1,2,2), direction (3,5,7,−2,−4), walk type 2: every entry of M(n) has n² in its denominator,
  the exact limit through n = 0 has rank 1 → frozen. From start + direction (5,6,8,0,−2) it is identified,
  δ 0.3706386155 (DEPTH_LADDER (1000,), 200 digits, the 2026-12-15 screening settings).
* log2_3f2_wp#112: start (2,1,1,2,2), direction (−1,8,−9,−9,8): a pole at n = 0 with an informative prefix (rank 2),
  but M(1) is singular and the prefix times M(1) is the zero matrix: the walk has rank 0 → frozen
  ("Could not normalize any walk matrix column" before).
* log2_4f3_wp#66: start (2,1,1,1,2,2,2), direction (−1,0,−1,−1,−1,0,0): the prefix cannot be decided exactly
  (``PrefixUndecided``, "can't tell"): it stays ``walk failed``.
* Type 1: 3F2(−1/3) on the pole wall x1 = 0, direction (2,1,1,1,3): rank-1 prefix (``tests/test_pole_walk.py``).
"""
import pytest
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer.configs import identification_config
from dreamer.utils.identification.pipeline import Reason
from dreamer.utils.storage import trajectory_attributes as ta
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

R = sp.Rational
WALL = (R(3, 2), 0, R(1, 2), R(1, 3), R(1, 4))                 # on the pole wall x1 = 0 of 3F2(-1/3)


@pytest.fixture
def screen(monkeypatch):
    """The 2026-12-15 screening settings the well-poised rows were produced with."""
    monkeypatch.setattr(identification_config, "DEPTH_LADDER", (1000,))
    monkeypatch.setattr(identification_config, "REQUIRED_DIGITS", 200)


@pytest.fixture
def events(monkeypatch):
    """Records the handler's structured events ``(kind, msg, fields)``."""
    got = []

    def event(kind, msg, level=None, **fields):
        got.append((kind, msg, fields))

    monkeypatch.setattr(ta.Logger, "event", staticmethod(event))
    return got


def _handler(p, q, z, start, direction, constant, walk_type):
    cmf = rt_pFq(p, q, R(z))
    axes = list(cmf.matrices.keys())
    pos = lambda c: Position({k: sp.sympify(v) for k, v in zip(axes, c)})  # noqa: E731
    return TrajectoryAttributesHandler.from_cmf(cmf, pos(direction), pos(start), constant=constant,
                                                walk_type=walk_type)


def test_type_2_start_on_a_frozen_pole_is_a_frozen_walk(screen, events):
    """The unshifted well-poised start: ``frozen walk``, one ``frozen_walk`` event naming pole step 0 and rank 1,
    suggesting start + direction."""
    h = _handler(3, 2, R(1, 2), (2, 1, 1, 2, 2), (3, 5, 7, -2, -4), sp.log(2), 2)
    r = h._identification()
    assert r.reason == Reason.FROZEN_WALK
    assert r.delta is None and r.form is None
    frozen = [e for e in events if e[0] == "frozen_walk"]
    assert len(frozen) == 1
    _, msg, fields = frozen[0]
    assert fields["pole_steps"] == [0] and fields["rank"] == 1
    assert "pole" in msg and "rank 1" in msg
    shifted = h._start_point + h._trajectory
    assert [shifted[k] for k in h._start_point] == [5, 6, 8, 0, -2]
    assert fields["suggested_start"] == str(shifted)


def test_shifted_start_is_still_identified_with_the_same_delta(screen, events):
    """Start + direction walks without a pole: identified, δ exactly as before, no frozen event."""
    h = _handler(3, 2, R(1, 2), (5, 6, 8, 0, -2), (3, 5, 7, -2, -4), sp.log(2), 2)
    r = h._identification()
    assert r.reason == Reason.IDENTIFIED
    assert float(r.delta) == 0.3706386155396604
    assert not [e for e in events if e[0] == "frozen_walk"]


def test_rank_0_walk_after_an_informative_prefix_is_a_frozen_walk(screen, events):
    """log2_3f2_wp#112: the prefix has rank 2 but the walk product collapses to rank 0 (M(1) singular): no column can
    be normalised because the walk is frozen."""
    h = _handler(3, 2, R(1, 2), (2, 1, 1, 2, 2), (-1, 8, -9, -9, 8), sp.log(2), 2)
    r = h._identification()
    assert r.reason == Reason.FROZEN_WALK
    frozen = [e for e in events if e[0] == "frozen_walk"]
    assert len(frozen) == 1 and frozen[0][2]["rank"] == 0


def test_undecided_prefix_stays_walk_failed(screen, events):
    """log2_4f3_wp#66: the prefix cannot be decided exactly ("can't tell", never "frozen"): still ``walk failed``."""
    h = _handler(4, 3, R(1, 2), (2, 1, 1, 1, 2, 2, 2), (-1, 0, -1, -1, -1, 0, 0), sp.log(2), 2)
    r = h._identification()
    assert r.reason == Reason.WALK_FAILED
    assert not [e for e in events if e[0] == "frozen_walk"]


def test_type_1_frozen_prefix_is_a_frozen_walk(screen, events):
    """Type 1, far side of a pole wall: rank-1 prefix → ``frozen walk`` with one event."""
    h = _handler(3, 2, R(-1, 3), WALL, (2, 1, 1, 1, 3), sp.pi / sp.sqrt(3), 1)
    r = h._identification()
    assert r.reason == Reason.FROZEN_WALK
    frozen = [e for e in events if e[0] == "frozen_walk"]
    assert len(frozen) == 1 and frozen[0][2]["rank"] == 1 and frozen[0][2]["pole_steps"] == [0]


@pytest.fixture
def warnings_logged(monkeypatch):
    """Records the messages of the handler's plain ``Logger(...).log()`` calls."""
    got = []
    monkeypatch.setattr(ta.Logger, "log", lambda self: got.append(str(self.msg)))
    return got


def test_rank_0_walk_logs_one_frozen_event_and_no_normalise_warning(screen, events, warnings_logged):
    """log2_3f2_wp#112 through the FLINT identification source: one ``frozen_walk`` event for the whole ladder (not one
    per depth), and the plain "Could not normalize" warning is not printed for a frozen walk."""
    h = _handler(3, 2, R(1, 2), (2, 1, 1, 2, 2), (-1, 8, -9, -9, 8), sp.log(2), 2)
    assert h._identification().reason == Reason.FROZEN_WALK
    assert len([e for e in events if e[0] == "frozen_walk"]) == 1
    assert not [m for m in warnings_logged if "Could not normalize" in m]


def test_no_normalisable_column_warns_once(screen, events, warnings_logged, monkeypatch):
    """When no column can be normalised and the walk is not known to be frozen (rank not readable), the warning is
    printed once per trajectory, not once per depth the identification asks for."""
    monkeypatch.setattr(TrajectoryAttributesHandler, "_frozen_product_rank", lambda self, depth: None)
    h = _handler(3, 2, R(1, 2), (2, 1, 1, 2, 2), (-1, 8, -9, -9, 8), sp.log(2), 2)
    assert h._identification().reason == Reason.WALK_FAILED
    assert len([m for m in warnings_logged if "Could not normalize" in m]) == 1
    assert not [e for e in events if e[0] == "frozen_walk"]


def test_frozen_prefix_lists_its_pole_steps_without_a_second_bad_steps_pass(screen, events, monkeypatch):
    """Review 2026-12-23, finding 7: the pole steps in the ``frozen_walk`` event come from the prefix computation
    itself; the bad steps (a symbolic det M(n) for type 1) are not computed a second time outside its time limit."""
    from dreamer.utils import walk_start
    calls = []
    original = walk_start._bad_steps_of

    def counted(*a, **k):
        calls.append(1)
        return original(*a, **k)

    monkeypatch.setattr(walk_start, "_bad_steps_of", counted)
    for args, wt in (((3, 2, R(1, 2), (2, 1, 1, 2, 2), (3, 5, 7, -2, -4), sp.log(2)), 2),
                     ((3, 2, R(-1, 3), WALL, (2, 1, 1, 1, 3), sp.pi / sp.sqrt(3)), 1)):
        h = _handler(*args, wt)
        calls.clear()
        assert h._try_prefix() is False
        assert len(calls) == 1, wt
        assert h._frozen_walk["pole_steps"] == [0]
