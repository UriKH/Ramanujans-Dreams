"""R59: touching shards of a start that sits on a pole wall are searched from a walkable start.

Behaviour (user 2026-12-16/17): the exact first-step check (:func:`dreamer.utils.walk_start.start_factor_rank`)
decides — rank ≥ 2 that RD can walk = keep; frozen (rank ≤ 1), or a pole RD cannot walk yet (R61) = the touching
shard gets its own start inside it, with a warning event.  The user's start and seed ray are never moved: where they
are frozen or unwalkable RD only warns.

With ``ON_HYPERPLANE_TRAJECTORY='touching_shards'`` every touching shard used to get the user's wall start as its
start point.  When the wall is a pole of the walked CMF, every direction that steps to the shard's side of the wall
fails at step 0 ("fmpq division by zero"): the shard was searched with all of its walks failing.  The shard is now
moved to a start strictly inside it (``start + k·d`` of a seed-near direction ``d`` inside the shard's cone) and
keeps being searched; shards that ARE walkable from the wall start are unchanged.

Case: 3F2(−1/3) walked as type 1 (W^-T), start (3/2, 0, 1/2, 1/3, 1/4) on x1 = 0, seed direction (2, 0, 1, 1, 3) with
a zero x1 step (inside x1 = 0): the x1 ≤ 0 side walks, the x1 > 0 side fails at once (measured 2026-12-15).
"""
import pytest
import sympy as sp
from ramanujantools import Position

from dreamer.configs import config
from dreamer.extraction import extractor as extractor_mod
from dreamer.extraction.extractor import ShardExtractor
from dreamer.loading import pFq
from dreamer.utils.constants.ready_made_consts import zeta
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
from dreamer.utils.walk_start import StartCheck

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


def _cmf_data(start=START, traj=SEED):
    return pFq(zeta(3), 3, 2, R(-1, 3), shifts=SHIFT, selected_start_points=[start], only_selected=True,
               selected_trajectories=[traj], use_inv_t=True).to_cmf()


def _shards(monkeypatch, move=True, **kw):
    monkeypatch.setattr(config.extraction, "ON_HYPERPLANE_TRAJECTORY", "touching_shards")
    monkeypatch.setattr(config.extraction, "TOUCHING_SHARDS_NEW_START", move)
    cmf_data = _cmf_data(**kw)
    return cmf_data, ShardExtractor([zeta(3)], cmf_data).extract()


def _walkable(cmf, start, traj, depth=5):
    h = TrajectoryAttributesHandler.from_cmf(cmf, traj, start, constant=sp.zeta(3), walk_type=1)
    return h._walked_matrix(depth) is not None


def _pos(syms, values):
    return Position({s: sp.sympify(v) for s, v in zip(syms, values)})


def _abs_start(syms):
    return _pos(syms, [sp.Rational(c) + s for c, s in zip(START, SHIFT)])


def test_premise_one_side_of_the_wall_cannot_be_walked(monkeypatch):
    """The failure this request is about, kept as a guard on the premise of the other tests."""
    cmf_data = _cmf_data()
    syms = list(cmf_data.cmf.matrices)
    base = _abs_start(syms)
    assert _walkable(cmf_data.cmf, base, _pos(syms, (2, -1, 1, 1, 3)))
    assert _walkable(cmf_data.cmf, base, _pos(syms, SEED))
    assert not _walkable(cmf_data.cmf, base, _pos(syms, (2, 1, 1, 1, 3)))


def test_every_touching_shard_is_searched_from_a_walkable_start(monkeypatch):
    cmf_data, shards = _shards(monkeypatch)
    syms = list(cmf_data.cmf.matrices)
    assert len(shards) == 2                                        # both sides of x1 = 0 stay: nothing is dropped
    for s in shards:
        assert _walkable(cmf_data.cmf, s.get_interior_point(), s.selected_trajectory), s.encoding
        assert s.is_valid_trajectory(s.selected_trajectory)


def test_the_unwalkable_side_moves_one_step_along_a_seed_near_direction(monkeypatch):
    cmf_data, shards = _shards(monkeypatch)
    syms = list(cmf_data.cmf.matrices)
    base = _abs_start(syms)
    moved = [s for s in shards if tuple(s.get_interior_point()[x] for x in syms) != tuple(base[x] for x in syms)]
    assert len(moved) == 1
    s = moved[0]
    d = tuple(s.selected_trajectory[x] for x in syms)
    assert d[1] > 0                                                # the x1 > 0 side
    start = tuple(s.get_interior_point()[x] for x in syms)
    k = sp.Rational(start[1], d[1])                                # x1 was 0 on the wall
    assert k == int(k) and 1 <= k <= 3                              # start = wall start + k·d, a few steps at most
    assert start == tuple(base[x] + k * dv for x, dv in zip(syms, d))
    # direction stays near the seed: the seed plus a small interior vector
    assert sum(abs(a - b) for a, b in zip(d, SEED)) <= 12


def test_the_walkable_side_is_unchanged(monkeypatch):
    cmf_data, shards = _shards(monkeypatch)
    syms = list(cmf_data.cmf.matrices)
    base = _abs_start(syms)
    kept = [s for s in shards if tuple(s.get_interior_point()[x] for x in syms) == tuple(base[x] for x in syms)]
    assert len(kept) == 1
    assert tuple(kept[0].selected_trajectory[x] for x in syms) == SEED


def test_the_new_start_is_a_warning_event_with_the_reason(monkeypatch, logs):
    _shards(monkeypatch)
    ev = [r for r in logs if r[0] == "touching_shard_new_start"]
    assert len(ev) == 1
    _, msg, fields = ev[0]
    assert "start" in fields and "direction" in fields and "k" in fields and "wall_start" in fields
    assert fields["reason"] == "frozen" and fields["rank"] == 1     # the x1 > 0 side: M^-T(0) has rank 1
    assert "frozen" in msg


def test_knob_off_restores_the_wall_start_for_every_shard(monkeypatch):
    cmf_data, shards = _shards(monkeypatch, move=False)
    syms = list(cmf_data.cmf.matrices)
    base = _abs_start(syms)
    assert len(shards) == 2
    for s in shards:
        assert tuple(s.get_interior_point()[x] for x in syms) == tuple(base[x] for x in syms)
        assert tuple(s.selected_trajectory[x] for x in syms) == SEED


def test_a_start_that_walks_on_every_side_is_untouched(monkeypatch, logs):
    """When no touching shard has a walkability problem the shards keep the wall start and the seed (regression)."""
    monkeypatch.setattr(ShardExtractor, "_start_check", lambda self, start, traj: StartCheck(rank=3, rd_walks=True))
    cmf_data, shards = _shards(monkeypatch)
    syms = list(cmf_data.cmf.matrices)
    base = _abs_start(syms)
    assert len(shards) == 2
    for s in shards:
        assert tuple(s.get_interior_point()[x] for x in syms) == tuple(base[x] for x in syms)
        assert tuple(s.selected_trajectory[x] for x in syms) == SEED
    assert not [r for r in logs if r[0] == "touching_shard_new_start"]


def test_a_probe_that_cannot_run_keeps_the_wall_start(monkeypatch, logs):
    """``None`` (matrix build over its limit, ...) must not change anything either."""
    monkeypatch.setattr(ShardExtractor, "_start_check", lambda self, start, traj: None)
    cmf_data, shards = _shards(monkeypatch)
    syms = list(cmf_data.cmf.matrices)
    base = _abs_start(syms)
    for s in shards:
        assert tuple(s.get_interior_point()[x] for x in syms) == tuple(base[x] for x in syms)


def test_probe_over_its_time_limit_is_unknown_not_an_error(monkeypatch):
    """A direction whose matrix build outlasts the probe limit gives ``None`` (shards unchanged), not an exception."""
    from dreamer.utils.time_limit import TimeLimitExceeded

    def slow(*a, **k):
        raise TimeLimitExceeded("probe limit")

    monkeypatch.setattr(TrajectoryAttributesHandler, "from_cmf", classmethod(lambda cls, *a, **k: slow()))
    monkeypatch.setattr(config.extraction, "ON_HYPERPLANE_TRAJECTORY", "touching_shards")
    cmf_data = _cmf_data()
    syms = list(cmf_data.cmf.matrices)
    extractor = ShardExtractor([zeta(3)], cmf_data)
    assert extractor._start_check(_abs_start(syms), _pos(syms, SEED)) is None


def test_default_of_the_knob_is_on():
    assert config.extraction.TOUCHING_SHARDS_NEW_START is True


def test_an_informative_pole_rd_cannot_walk_yet_also_gets_a_new_start(monkeypatch, logs):
    """Rank ≥ 2 but RD's walk fails (a pole of M, R61 not in yet): the shard is not wasted — own start, reason 'pole'."""
    real = ShardExtractor._start_check

    def fake(self, start, traj):
        got = real(self, start, traj)
        return None if got is None else StartCheck(rank=max(got.rank, 2), rd_walks=got.rd_walks)

    monkeypatch.setattr(ShardExtractor, "_start_check", fake)
    _shards(monkeypatch)
    ev = [r for r in logs if r[0] == "touching_shard_new_start"]
    assert len(ev) == 1 and ev[0][2]["reason"] == "pole" and "R61" in ev[0][1]


# ---------------------------------------------------------------------------
# The user's own start + seed ray is never moved; RD only warns.
# ---------------------------------------------------------------------------

MARC_START, MARC_TRAJ = (1, 1, 1, 2, 1), (7, 5, 6, 2, 1)       # Marcovecchio's log 2 ray, 3F2(1/2)


def _user_seed_shards(monkeypatch, start, traj, use_inv_t=True):
    from dreamer.utils.constants.ready_made_consts import log
    monkeypatch.setattr(config.extraction, "ON_HYPERPLANE_TRAJECTORY", "touching_shards")
    data = pFq(log(2), 3, 2, R(1, 2), selected_start_points=[start], only_selected=True,
               selected_trajectories=[traj], use_inv_t=use_inv_t).to_cmf()
    return data, ShardExtractor([log(2)], data).extract()


def _starts(data, shards):
    syms = list(data.cmf.matrices)
    shift = list(data.shift.values())
    return {tuple(s.get_interior_point()[x] - sh for x, sh in zip(syms, shift)) for s in shards}


def test_a_frozen_user_start_is_kept_with_a_warning_event(monkeypatch, logs):
    """Type 1 from Marcovecchio's singular start is frozen (rank 1): warn, never move the user's start."""
    data, shards = _user_seed_shards(monkeypatch, MARC_START, MARC_TRAJ)
    assert _starts(data, shards) == {MARC_START}
    ev = [r for r in logs if r[0] == "user_start_frozen"]
    assert len(ev) == 1
    _, msg, fields = ev[0]
    assert fields["rank"] == 1 and "not moved" in msg


def test_an_informative_user_start_on_a_pole_is_walked_without_warning(monkeypatch, logs):
    """The converted Marcovecchio ray (pole of M, M^-T rank 2) is informative and, with R61, walked: no warning."""
    from dreamer.utils.constants.ready_made_consts import log
    start, traj = (0, 0, 0, 0, 1), (-7, -5, -6, -2, -1)
    data = pFq(log(2), 3, 2, R(1, 2), use_inv_t=True).to_cmf()
    syms = list(data.cmf.matrices)
    point = {x: sp.Integer(v) + sh for x, v, sh in zip(syms, start, data.shift.values())}
    extractor = ShardExtractor([log(2)], data)
    got = extractor._start_check(Position(point), _pos(syms, traj))
    assert got.rank == 2 and got.rd_walks
    extractor._check_user_start(point, _pos(syms, traj))
    assert not [r for r in logs if r[0] in ("user_start_frozen", "user_start_unwalkable")]


def test_an_informative_start_rd_cannot_walk_is_kept_with_a_warning_event(monkeypatch, logs):
    """If RD's walk still fails on an informative start (rank ≥ 2), RD warns and keeps the start."""
    monkeypatch.setattr(ShardExtractor, "_start_check", lambda self, start, traj: StartCheck(rank=2, rd_walks=False))
    data, shards = _user_seed_shards(monkeypatch, MARC_START, MARC_TRAJ)
    assert _starts(data, shards) == {MARC_START}
    ev = [r for r in logs if r[0] == "user_start_unwalkable"]
    assert len(ev) == 1 and ev[0][2]["rank"] == 2 and "not moved" in ev[0][1]


def test_a_good_user_start_gives_no_warning(monkeypatch, logs):
    _user_seed_shards(monkeypatch, MARC_START, MARC_TRAJ, use_inv_t=False)   # type 2: rank 2, RD walks it
    assert not [r for r in logs if r[0] in ("user_start_frozen", "user_start_unwalkable")]
