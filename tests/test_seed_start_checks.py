"""R59 + R62: the given start + seed ray is checked exactly and never moved; RD only warns.

* ``user_start_frozen`` — the walk of the seed ray from the given start is frozen (rank ≤ 1 through its first steps).
* ``user_start_unwalkable`` — informative (rank ≥ 2) but RD's walk still fails on it.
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


def _pos(syms, values):
    return Position({s: sp.sympify(v) for s, v in zip(syms, values)})


def _wall_shards(shard_ray):
    data = pFq(zeta(3), 3, 2, R(-1, 3), shifts=SHIFT, selected_start_points=[START], only_selected=True,
               selected_trajectories=[SEED], selected_shard_rays=[shard_ray], use_inv_t=True).to_cmf()
    return data, ShardExtractor([zeta(3)], data).extract()


def _abs(data, rel):
    return tuple(sp.Rational(v) + sh for v, sh in zip(rel, data.shift.values()))


def test_frozen_chosen_side_is_kept_with_a_warning_event(logs):
    """R62: the frozen side picked by the shard ray is kept (start not moved) with one shard_side_frozen warning."""
    data, shards = _wall_shards((0, 1, 0, 0, 0))                      # the x1 > 0 side
    syms = list(data.cmf.matrices)
    assert len(shards) == 1
    assert tuple(shards[0].get_interior_point()[x] for x in syms) == _abs(data, START)   # start not moved
    ev = [r for r in logs if r[0] == "shard_side_frozen"]
    assert len(ev) == 1
    _, msg, fields = ev[0]
    assert fields["rank"] == 1 and "not moved" in msg


def test_walkable_chosen_side_gives_no_warning(logs):
    """The walkable side of the same wall gives one shard and no warning (control)."""
    data, shards = _wall_shards((0, -1, 0, 0, 0))                     # the x1 < 0 side
    assert len(shards) == 1
    assert not [r for r in logs if r[0] in ("shard_side_frozen", "user_start_frozen", "user_start_unwalkable")]


def test_check_user_start_off_skips_every_check(monkeypatch, logs):
    """CHECK_USER_START = False skips the start checks (no event)."""
    monkeypatch.setattr(config.extraction, "CHECK_USER_START", False)
    _wall_shards((0, 1, 0, 0, 0))
    assert not [r for r in logs if r[0] == "shard_side_frozen"]


# ---------------------------------------------------------------------------
# The user's own start + seed ray is never moved; RD only warns.
# ---------------------------------------------------------------------------

MARC_START, MARC_TRAJ = (1, 1, 1, 2, 1), (7, 5, 6, 2, 1)       # Marcovecchio's log 2 ray, 3F2(1/2)


def _user_seed_shards(monkeypatch, start, traj, use_inv_t=True):
    from dreamer.utils.constants.ready_made_consts import log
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
