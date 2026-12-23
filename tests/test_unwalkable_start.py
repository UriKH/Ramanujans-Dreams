"""R93: a start that cannot be walked is reported once, naming the nearest start on the ray that does walk.

User 2026-12-24: "If we are unable to start from a certain point, we must tell the user via some input (if it's their
input start point)."  Scope narrowed the same day ("yes, limit R93 to the mapping and real gaps"); the map is
``context/investigations/r93_start_points/README.md``.  The gaps closed here:

* R90's ``frozen_walk`` event suggested ``start + direction`` without checking it.  On log2_3f2_wp#112 that start is
  frozen too; the nearest start that walks is ``start + 2·direction``.
* A start whose exact prefix cannot be decided (``PrefixUndecided``) or cannot be built printed only a plain
  "Walk failed at depths …" line, with no event and no suggestion (log2_4f3_wp#66: ``start + direction`` is frozen,
  ``start + 2·direction`` is identified, δ 0.2907).

The start is never moved (labels and logs only): rows, reasons and δ do not change.  Rays as in
``tests/test_frozen_walk_label.py`` (R90).
"""
import pytest
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer.configs import identification_config
from dreamer.utils import walk_start
from dreamer.utils.identification.pipeline import Reason
from dreamer.utils.storage import trajectory_attributes as ta
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

R = sp.Rational
WALL = (R(3, 2), 0, R(1, 2), R(1, 3), R(1, 4))                 # on the pole wall x1 = 0 of 3F2(-1/3)

WP_FROZEN = (3, 2, R(1, 2), (2, 1, 1, 2, 2), (3, 5, 7, -2, -4), sp.log(2), 2)
WP_112 = (3, 2, R(1, 2), (2, 1, 1, 2, 2), (-1, 8, -9, -9, 8), sp.log(2), 2)
WP_66 = (4, 3, R(1, 2), (2, 1, 1, 1, 2, 2, 2), (-1, 0, -1, -1, -1, 0, 0), sp.log(2), 2)
T1_WALL = (3, 2, R(-1, 3), WALL, (2, 1, 1, 1, 3), sp.pi / sp.sqrt(3), 1)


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


@pytest.fixture
def warnings_logged(monkeypatch):
    """Records the messages of the handler's plain ``Logger(...).log()`` calls."""
    got = []
    monkeypatch.setattr(ta.Logger, "log", lambda self: got.append(str(self.msg)))
    return got


def _pos(cmf, coords):
    return Position({k: sp.sympify(v) for k, v in zip(cmf.matrices.keys(), coords)})


def _handler(p, q, z, start, direction, constant, walk_type):
    cmf = rt_pFq(p, q, R(z))
    return TrajectoryAttributesHandler.from_cmf(cmf, _pos(cmf, direction), _pos(cmf, start), constant=constant,
                                                walk_type=walk_type)


def _shifted(start, direction, k):
    return tuple(sp.sympify(a) + k * b for a, b in zip(start, direction))


def _start_events(events):
    return [e for e in events if e[0] in ("frozen_walk", "start_unwalkable")]


def _assert_suggests(fields, msg, case, k):
    start, direction = case[3], case[4]
    want = _shifted(start, direction, k)
    assert fields["suggested_k"] == k
    assert fields["suggested_start"] == str(Position(dict(zip(
        rt_pFq(case[0], case[1], R(case[2])).matrices.keys(), want))))
    assert f"start + {k}·direction" in msg


# --- frozen starts: the suggestion is checked, not just start + direction --------------------------------------

def test_frozen_pole_start_suggests_start_plus_direction_when_it_walks(screen, events):
    """3F2(½) well-poised (type 2): start + direction walks (δ 0.3706), so it is the suggestion (as in R90)."""
    h = _handler(*WP_FROZEN)
    assert h._identification().reason == Reason.FROZEN_WALK
    got = _start_events(events)
    assert len(got) == 1 and got[0][0] == "frozen_walk"
    _assert_suggests(got[0][2], got[0][1], WP_FROZEN, 1)


def test_frozen_walk_whose_next_start_is_frozen_too_suggests_two_steps(screen, events):
    """log2_3f2_wp#112: start and start + direction are both frozen; start + 2·direction walks."""
    h = _handler(*WP_112)
    assert h._identification().reason == Reason.FROZEN_WALK
    got = _start_events(events)
    assert len(got) == 1 and got[0][0] == "frozen_walk"
    _assert_suggests(got[0][2], got[0][1], WP_112, 2)
    assert _handler(*WP_112[:3], _shifted(WP_112[3], WP_112[4], 1), *WP_112[4:])._identification().reason \
        == Reason.FROZEN_WALK


def test_type_1_frozen_wall_start_suggests_one_step(screen, events):
    """Type 1 on the pole wall of 3F2(−1/3): rank-1 prefix; start + direction walks."""
    h = _handler(*T1_WALL)
    assert h._identification().reason == Reason.FROZEN_WALK
    got = _start_events(events)
    assert len(got) == 1 and got[0][0] == "frozen_walk"
    _assert_suggests(got[0][2], got[0][1], T1_WALL, 1)


def test_no_walkable_start_within_the_limit_says_so(screen, events, monkeypatch):
    """With the suggestion limited to one step, #112 has none: the event says so (no suggested start)."""
    monkeypatch.setattr(walk_start, "MAX_SUGGEST_STEPS", 1)
    h = _handler(*WP_112)
    assert h._identification().reason == Reason.FROZEN_WALK
    (kind, msg, fields), = _start_events(events)
    assert fields["suggested_k"] is None and "suggested_start" not in fields
    assert "no start + k·direction with k ≤ 1 walks" in msg


# --- starts that fail without being known frozen: one event, the row unchanged ---------------------------------

def test_undecided_prefix_start_gets_one_event_naming_the_nearest_walkable_start(screen, events, warnings_logged):
    """log2_4f3_wp#66 (type 2): ``PrefixUndecided`` at the start; start + direction is frozen, start + 2·direction is
    identified.  One ``start_unwalkable`` event, the row stays ``walk failed``, no plain "Walk failed" line."""
    h = _handler(*WP_66)
    assert h._identification().reason == Reason.WALK_FAILED
    got = _start_events(events)
    assert len(got) == 1 and got[0][0] == "start_unwalkable"
    kind, msg, fields = got[0]
    assert fields["reason"] == "prefix undecided"
    assert fields["start"] == str(h._start_point) and fields["direction"] == str(h._trajectory)
    _assert_suggests(fields, msg, WP_66, 2)
    assert not [m for m in warnings_logged if "Walk failed" in m]
    r2 = _handler(*WP_66[:3], _shifted(WP_66[3], WP_66[4], 2), *WP_66[4:])._identification()
    assert r2.reason == Reason.IDENTIFIED and float(r2.delta) == pytest.approx(0.2907447109453989, abs=1e-12)


@pytest.mark.parametrize("exc, reason", [
    (walk_start.PrefixUndecided("leading terms cancel"), "prefix undecided"),
    (ValueError("bad step n = 70 is beyond the exact prefix limit 64"), "no exact prefix"),
])
def test_type_1_pole_start_without_a_usable_prefix_gets_one_event(screen, events, warnings_logged, monkeypatch,
                                                                   exc, reason):
    """Type 1 wall start whose exact prefix cannot be built (simulated: ``PrefixUndecided`` / beyond the prefix
    limit): ``walk failed`` with one ``start_unwalkable`` event, suggesting start + direction (it walks)."""
    real = walk_start.walk_prefix
    calls = []

    def fake(traj_matrix, walk_type, *a, **k):
        calls.append(1)
        if len(calls) == 1:                       # the trajectory's own prefix (the probes come after)
            raise exc
        return real(traj_matrix, walk_type, *a, **k)

    monkeypatch.setattr(walk_start, "walk_prefix", fake)
    h = _handler(*T1_WALL)
    assert h._identification().reason == Reason.WALK_FAILED
    got = _start_events(events)
    assert len(got) == 1 and got[0][0] == "start_unwalkable"
    assert got[0][2]["reason"] == reason and got[0][2]["walk_type"] == 1
    _assert_suggests(got[0][2], got[0][1], T1_WALL, 1)
    assert not [m for m in warnings_logged if "Walk failed" in m]


# --- starts that walk: nothing changes --------------------------------------------------------------------------

@pytest.mark.parametrize("case, k, reason", [(WP_FROZEN, 1, Reason.IDENTIFIED), (T1_WALL, 1, Reason.NO_FORM)])
def test_walkable_start_has_no_event_and_no_probe(screen, events, monkeypatch, case, k, reason):
    """A start that walks (both walk types) gets no event and builds no suggestion."""
    monkeypatch.setattr(TrajectoryAttributesHandler, "_nearest_walkable_start",
                        lambda self: pytest.fail("no suggestion for a walkable start"))
    h = _handler(*case[:3], _shifted(case[3], case[4], k), *case[4:])
    assert h._identification().reason == reason
    assert not _start_events(events)


# --- the probe reads the same walk as a handler built at the shifted start ------------------------------------

@pytest.mark.parametrize("case", [WP_112, WP_66, T1_WALL])
def test_probe_on_the_shifted_matrix_agrees_with_a_handler_built_there(screen, events, case):
    """The suggestion probes M(n + k) of the trajectory's own matrix (no new matrix build); a handler built by
    ``from_cmf`` at start + k·direction gives the same walk state for k = 1, 2, 3."""
    h = _handler(*case)
    for k in (1, 2, 3):
        probe = h._probe_handler(k)
        built = _handler(*case[:3], _shifted(case[3], case[4], k), *case[4:])
        built._quiet = True
        assert probe._start_walk_failure() == built._start_walk_failure(), k
        assert sp.simplify(probe._traj - built._traj) == sp.zeros(*built._traj.shape)
    assert not _start_events(events)


def test_informative_pole_start_is_walked_through_without_an_event(events):
    """R61: Marcovecchio's converted log 2 ray (type 1, a pole of M at the start, exact prefix of rank 2) is walked
    from its own start as before, with no event and no suggestion."""
    cmf = rt_pFq(3, 2, R(1, 2))
    h = TrajectoryAttributesHandler.from_cmf(cmf, _pos(cmf, (-7, -5, -6, -2, -1)), _pos(cmf, (0, 0, 0, 0, 1)),
                                             constant=sp.log(2), walk_type=1)
    assert h._start_walk_failure() is None
    assert h._walked_matrix(40) is not None and h._prefix is not None
    assert not _start_events(events)
