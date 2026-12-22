"""R59 + R62 + R65: the given start + seed ray is checked exactly and never moved.

Without ``only_selected`` RD warns and goes on; with ``only_selected=True`` (only the given seeds are searched) a seed
RD cannot walk stops the run before any search, with a printout of what is wrong (R65, ``SelectedSeedError``).

* ``user_start_frozen`` — the walk of the seed ray from the given start is frozen (rank ≤ 1 through its first steps).
* ``shard_side_frozen`` — an ambiguous seed (start AND ray inside a hyperplane, R62): the shard the user's
  ``selected_shard_rays`` entry picks cannot be walked into from the given start (walks along the shard ray are frozen).

Case for the last one: 3F2(−1/3) walked as type 1, start (3/2, 0, 1/2, 1/3, 1/4) on the pole wall x1 = 0, seed
direction (2, 0, 1, 1, 3) with a zero x1 step (inside x1 = 0): the x1 < 0 side walks, the x1 > 0 side is frozen
(``M^-T(0)`` rank 1; measured 2026-12-16, ``context/investigations/record_search/pole_start/``).
"""
import pytest
import sympy as sp
from ramanujantools import Position

from dreamer.configs import config
from dreamer.extraction import extractor as extractor_mod
from dreamer.extraction.extractor import ShardExtractor
from dreamer.loading import pFq
from dreamer.utils.constants.ready_made_consts import zeta
from dreamer.utils.walk_start import SelectedSeedError, StartCheck
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

R = sp.Rational
SHIFT = [R(1, 2), 0, R(1, 2), R(1, 3), R(1, 4)]
START, SEED = (1, 0, 0, 0, 0), (2, 0, 1, 1, 3)            # relative to the shift


@pytest.fixture
def logs(monkeypatch):
    records = []

    class _Logger:
        Levels = extractor_mod.Logger.Levels

        def __init__(self, msg, level=None):
            records.append(("log", msg))

        def log(self):
            return None

        @classmethod
        def event(cls, kind, msg, level=None, **fields):
            records.append((kind, msg, fields))

    monkeypatch.setattr(extractor_mod, "Logger", _Logger)
    return records


def _pos(syms, values):
    return Position({s: sp.sympify(v) for s, v in zip(syms, values)})


def _wall_shards(shard_ray, only_selected=False):
    data = pFq(zeta(3), 3, 2, R(-1, 3), shifts=SHIFT, selected_start_points=[START], only_selected=only_selected,
               selected_trajectories=[SEED], selected_shard_rays=[shard_ray], use_inv_t=True).to_cmf()
    return data, ShardExtractor([zeta(3)], data).extract()


def _abs(data, rel):
    return tuple(sp.Rational(v) + sh for v, sh in zip(rel, data.shift.values()))


def test_frozen_chosen_side_is_kept_with_a_warning_event(logs):
    """Without only_selected the frozen side (x1 > 0) only warns; the start is not moved."""
    data = pFq(zeta(3), 3, 2, R(-1, 3), shifts=SHIFT, use_inv_t=True).to_cmf()
    syms = list(data.cmf.matrices)
    point = dict(zip(syms, _abs(data, START)))
    ShardExtractor([zeta(3)], data)._check_shard_side(point, _pos(syms, (0, 1, 0, 0, 0)))
    ev = [r for r in logs if r[0] == "shard_side_frozen"]
    assert len(ev) == 1
    _, msg, fields = ev[0]
    assert fields["rank"] == 1 and "not moved" in msg


def test_frozen_chosen_side_stops_an_only_selected_run(logs):
    """R65: only the given seeds are searched, so a frozen chosen side stops the run with a printout."""
    with pytest.raises(SelectedSeedError, match="frozen") as err:
        _wall_shards((0, 1, 0, 0, 0), only_selected=True)
    assert "shard ray" in str(err.value) and "only_selected" in str(err.value)
    assert [r[0] for r in logs].count("shard_side_frozen") == 1      # the run monitor still gets the event


def test_walkable_chosen_side_gives_no_warning(logs):
    """The walkable side of the same wall gives one shard and no warning (control)."""
    data, shards = _wall_shards((0, -1, 0, 0, 0), only_selected=True)  # the x1 < 0 side
    assert len(shards) == 1
    assert not [r for r in logs if r[0] in ("shard_side_frozen", "user_start_frozen")]


def test_check_user_start_off_skips_every_check(monkeypatch, logs):
    """CHECK_USER_START = False skips the start checks (no event)."""
    monkeypatch.setattr(config.extraction, "CHECK_USER_START", False)
    _wall_shards((0, 1, 0, 0, 0), only_selected=True)                 # would stop if checked
    assert not [r for r in logs if r[0] == "shard_side_frozen"]


# ---------------------------------------------------------------------------
# The user's own start + seed ray is never moved; RD only warns.
# ---------------------------------------------------------------------------

MARC_START, MARC_TRAJ = (1, 1, 1, 2, 1), (7, 5, 6, 2, 1)       # Marcovecchio's log 2 ray, 3F2(1/2)


def _user_seed_shards(monkeypatch, start, traj, use_inv_t=True, only_selected=False):
    from dreamer.utils.constants.ready_made_consts import log
    data = pFq(log(2), 3, 2, R(1, 2), selected_start_points=[start], only_selected=only_selected,
               selected_trajectories=[traj], use_inv_t=use_inv_t).to_cmf()
    return data, ShardExtractor([log(2)], data).extract()


def _starts(data, shards):
    syms = list(data.cmf.matrices)
    shift = list(data.shift.values())
    return {tuple(s.get_interior_point()[x] - sh for x, sh in zip(syms, shift)) for s in shards}


def test_a_frozen_user_start_is_kept_with_a_warning_event(monkeypatch, logs):
    """Type 1 from Marcovecchio's singular start is frozen (rank 1): without only_selected only warn."""
    from dreamer.utils.constants.ready_made_consts import log
    data = pFq(log(2), 3, 2, R(1, 2), use_inv_t=True).to_cmf()
    syms = list(data.cmf.matrices)
    point = {x: sp.Integer(v) + sh for x, v, sh in zip(syms, MARC_START, data.shift.values())}
    ShardExtractor([log(2)], data)._check_user_start(point, _pos(syms, MARC_TRAJ))
    ev = [r for r in logs if r[0] == "user_start_frozen"]
    assert len(ev) == 1
    _, msg, fields = ev[0]
    assert fields["rank"] == 1 and "not moved" in msg


def test_a_frozen_user_start_stops_an_only_selected_run(monkeypatch, logs):
    """R65: with only_selected=True the frozen user start stops the run before any search, with a printout."""
    with pytest.raises(SelectedSeedError, match="frozen") as err:
        _user_seed_shards(monkeypatch, MARC_START, MARC_TRAJ, only_selected=True)
    assert str(MARC_TRAJ[0]) in str(err.value) and "only_selected" in str(err.value)
    assert [r[0] for r in logs].count("user_start_frozen") == 1


def test_an_unfinished_start_check_warns_but_does_not_stop(monkeypatch, logs):
    """R65: a start check that could not finish (time limit, ...) tells nothing — warn and go on, also with
    only_selected=True."""
    monkeypatch.setattr(ShardExtractor, "_start_check", lambda self, start, traj: None)
    data, shards = _user_seed_shards(monkeypatch, MARC_START, MARC_TRAJ, only_selected=True)
    assert _starts(data, shards) == {MARC_START}
    ev = [r for r in logs if r[0] == "start_check_unfinished"]
    assert len(ev) == 1 and "could not finish" in ev[0][1]


def test_an_unfinished_start_check_is_silent_without_only_selected(monkeypatch, logs):
    from dreamer.utils.constants.ready_made_consts import log
    monkeypatch.setattr(ShardExtractor, "_start_check", lambda self, start, traj: None)
    data = pFq(log(2), 3, 2, R(1, 2), use_inv_t=True).to_cmf()
    syms = list(data.cmf.matrices)
    point = {x: sp.Integer(v) + sh for x, v, sh in zip(syms, MARC_START, data.shift.values())}
    ShardExtractor([log(2)], data)._check_user_start(point, _pos(syms, MARC_TRAJ))
    assert not [r for r in logs if r[0] == "start_check_unfinished"]


def test_an_informative_user_start_on_a_pole_is_walked_without_warning(monkeypatch, logs):
    """The converted Marcovecchio ray (pole of M, M^-T rank 2) is informative and, with R61, walked: no warning."""
    from dreamer.utils.constants.ready_made_consts import log
    start, traj = (0, 0, 0, 0, 1), (-7, -5, -6, -2, -1)
    data = pFq(log(2), 3, 2, R(1, 2), use_inv_t=True).to_cmf()
    syms = list(data.cmf.matrices)
    point = {x: sp.Integer(v) + sh for x, v, sh in zip(syms, start, data.shift.values())}
    extractor = ShardExtractor([log(2)], data)
    got = extractor._start_check(Position(point), _pos(syms, traj))
    assert got.rank == 2
    extractor._check_user_start(point, _pos(syms, traj))
    assert not [r for r in logs if r[0] in ("user_start_frozen",)]


def test_a_good_user_start_gives_no_warning(monkeypatch, logs):
    _user_seed_shards(monkeypatch, MARC_START, MARC_TRAJ, use_inv_t=False,   # type 2: rank 2, RD walks it
                      only_selected=True)
    assert not [r for r in logs if r[0] in ("user_start_frozen",)]


# ---------------------------------------------------------------------------
# R64: the check decides by the exact rank only — no walk of a fixed number of steps.
# ---------------------------------------------------------------------------

def test_the_start_check_never_walks(monkeypatch):
    """Only the exact rank decides; walking N steps is not part of the check (it broke on long exact prefixes)."""
    def no_walk(self, *a, **k):
        raise AssertionError("the start check must not walk")

    monkeypatch.setattr(TrajectoryAttributesHandler, "_walked_matrix", no_walk)
    data = pFq(zeta(3), 3, 2, R(-1, 3), shifts=SHIFT, use_inv_t=True).to_cmf()
    syms = list(data.cmf.matrices)
    got = ShardExtractor([zeta(3)], data)._start_check(Position(dict(zip(syms, _abs(data, START)))),
                                                       _pos(syms, (0, -1, 0, 0, 0)))
    assert got == StartCheck(rank=3)


@pytest.mark.timeout(600)
def test_informative_side_with_a_long_exact_prefix_gives_no_warning(logs):
    """π/√3 5F4 c=½ (job 5037133's moved seed), converted start on x1 = x3 = 0, shard ray (−1,−1,0,−1,−1,0,0,0,1):
    exact prefix of 8 steps, rank 3 — informative.  The old check walked 4 steps and warned falsely (R64)."""
    shifts = [R(1, 2), 0, R(1, 2), 0, R(1, 2), R(1, 2), R(1, 2), 0, R(1, 2)]
    start = (R(1, 2), 0, R(3, 2), 0, R(1, 2), R(17, 2), R(-13, 2), 4, R(3, 2))
    data = pFq(zeta(3), 5, 4, R(-1, 3), shifts=shifts, use_inv_t=True).to_cmf()
    syms = list(data.cmf.matrices)
    point = dict(zip(syms, start))
    ray = _pos(syms, (-1, -1, 0, -1, -1, 0, 0, 0, 1))
    extractor = ShardExtractor([zeta(3)], data)
    assert extractor._start_check(Position(point), ray).rank == 3
    extractor._check_shard_side(point, ray)
    assert not [r for r in logs if r[0] == "shard_side_frozen"]


# ---------------------------------------------------------------------------
# R76: the side is judged by the direction the seed takes into it, not by the shard ray alone.
# ---------------------------------------------------------------------------

def test_side_is_checked_along_seed_plus_shard_ray_not_the_shard_ray_alone(logs):
    """MG55 joint example (examples/joint_delta/run_mg55_half_zeta2_zeta3.py): start and seed lie inside
    Σa − Σb = 4 and the shard ray −a0 picks the side.  The type-1 walk along −a0 alone has rank 1, but the seed nudged
    into that side (seed − a0) has full rank 4, so the shard is walkable and an only_selected run must not stop
    (it ran on b45b9c7 with joint δ ≈ 0.0329; R76)."""
    from dreamer.loading import MeijerG
    from dreamer.utils.constants.ready_made_consts import joint
    shifts = [0, 0, 0, 0, R(1, 2), 0, 0, 0, 0, R(1, 2)]
    start = (1, 1, 0, 0, R(5, 2), 0, 0, 0, 0, R(1, 2))
    const = joint(zeta(2), zeta(3))
    data = MeijerG(const, 5, 2, 5, 5, 1, shifts=shifts,
                   selected_start_points=[tuple(sp.sympify(x) - s for x, s in zip(start, shifts))],
                   selected_trajectories=[(13, 12, -16, -17, 8, 0, 1, 2, -1, -2)],
                   selected_shard_rays=[(-1,) + (0,) * 9], only_selected=True, use_inv_t=True).to_cmf()
    shards = ShardExtractor([const], data).extract()
    assert len(shards) == 1
    assert not [r for r in logs if r[0] == "shard_side_frozen"]
