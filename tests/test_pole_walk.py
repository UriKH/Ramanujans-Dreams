"""R61: RD walks through a pole of the step matrix when the walk's own factor is informative there.

Acceptance (user 2026-12-17: "Everything here should work and be able to regenerate this 0.388 delta"): Marcovecchio's
log 2 ray in 3F2(1/2) — requested as a type-2 walk, start (1,1,1;2,1), direction (7,5,6;2,1), δ 0.3875 natively — goes
through RD's loader (type-2 → type-1 conversion: adjoint start (0,0,0,0,1), direction −d), extraction and trajectory
handler and gives δ ≈ 0.388.

Why it can work: after the conversion ``M(0)`` has a pole in every entry, but the type-1 walk multiplies ``M(n)^-T``,
whose exact limit at ``n = 0`` along the ray is finite with rank 2 (the forced row-ratio form).  RD used to multiply
``M`` first and invert at the end, so it failed ("fmpq division by zero"), and the loader skipped the seed.
Measured 2026-12-16: ``context/investigations/record_search/pole_start/marcovecchio_adjoint_out.txt``.
"""
import pytest
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer.configs import config
from dreamer.extraction.extractor import ShardExtractor
from dreamer.loading import pFq
from dreamer.utils.constants.ready_made_consts import log
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
from dreamer.utils.walk_start import walk_prefix

R = sp.Rational
T2_START, T2_TRAJ = (1, 1, 1, 2, 1), (7, 5, 6, 2, 1)           # Marcovecchio, type 2
T1_START, T1_TRAJ = (0, 0, 0, 0, 1), (-7, -5, -6, -2, -1)      # after the conversion, type 1
RECORD = 0.3875


def _tm(cmf, start, direction):
    axes = list(cmf.matrices.keys())
    return cmf.trajectory_matrix(Position(dict(zip(axes, map(sp.sympify, direction)))),
                                 Position(dict(zip(axes, map(sp.sympify, start)))))


def _pos(cmf, values):
    return Position({s: sp.sympify(v) for s, v in zip(cmf.matrices, values)})


# ---------------------------------------------------------------------------
# The exact prefix
# ---------------------------------------------------------------------------

def test_prefix_of_the_converted_ray_is_one_step_of_rank_2():
    k, f = walk_prefix(_tm(rt_pFq(3, 2, R(1, 2)), T1_START, T1_TRAJ), walk_type=1)
    assert k == 1 and f.rank() == 2


def test_a_regular_ray_has_no_prefix():
    assert walk_prefix(_tm(rt_pFq(3, 2, R(1, 2)), (2, 2, 2, 3, 3), (1, 1, 1, 1, 1)), walk_type=1) is None


def test_a_frozen_ray_has_a_rank_1_prefix():
    wall = (R(3, 2), 0, R(1, 2), R(1, 3), R(1, 4))
    k, f = walk_prefix(_tm(rt_pFq(3, 2, R(-1, 3)), wall, (2, 1, 1, 1, 3)), walk_type=1)
    assert k == 1 and f.rank() == 1


def test_type_2_singular_start_needs_no_prefix():
    """det M(0) = 0 is not a bad step for type 2 (nothing is inverted); the walk runs as it is."""
    assert walk_prefix(_tm(rt_pFq(3, 2, R(1, 2)), T2_START, T2_TRAJ), walk_type=2) is None


# ---------------------------------------------------------------------------
# The handler walks it
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def handler():
    cmf = rt_pFq(3, 2, R(1, 2))
    return TrajectoryAttributesHandler.from_cmf(cmf, _pos(cmf, T1_TRAJ), _pos(cmf, T1_START),
                                                constant=sp.log(2), walk_type=1)


def test_handler_walks_through_the_pole(handler):
    assert handler._walked_matrix(40) is not None


def test_handler_reads_log_2_at_depth_20(handler):
    """The walked column holds −1/log 2 (the row-ratio form) to 20 digits at depth 20."""
    s = handler._walked_matrix(20)
    vals = {sp.N(s[1, j] / s[0, j], 25) for j in range(3) if s[0, j] != 0 and s[1, j] != 0}
    assert any(abs(v + 1 / sp.log(2)) < sp.Float(10) ** -19 for v in vals)


@pytest.mark.timeout(600)
def test_handler_delta_is_the_record(handler):
    assert handler.delta(1000) == pytest.approx(RECORD, abs=0.01)


# ---------------------------------------------------------------------------
# Loader + extraction: the type-2 request end to end
# ---------------------------------------------------------------------------

def _request(**kw):
    return pFq(log(2), 3, 2, R(1, 2), use_inv_t=False, selected_start_points=[T2_START],
               selected_trajectories=[T2_TRAJ], **kw)


def test_loader_keeps_the_converted_seed():
    data = _request().to_cmf()
    shift = list(data.shift.values())
    assert [tuple(v + s for v, s in zip(p, shift)) for p in data.selected_points] == [T1_START]
    assert [tuple(t) for t in data.selected_trajectories] == [T1_TRAJ]


@pytest.mark.timeout(900)
def test_type_2_request_end_to_end_gives_the_record(monkeypatch):
    monkeypatch.setattr(config.extraction, "ON_HYPERPLANE_TRAJECTORY", "touching_shards")
    data = _request(only_selected=True).to_cmf()
    shards = ShardExtractor([log(2)], data).extract()
    assert len(shards) == 1
    shard = shards[0]
    syms = list(data.cmf.matrices)
    assert tuple(shard.get_interior_point()[x] for x in syms) == T1_START      # the given start is kept
    h = TrajectoryAttributesHandler.from_cmf(shard.cmf, shard.selected_trajectory, shard.get_interior_point(),
                                             constant=sp.log(2), searchable=shard)
    assert h.walk_type() == 1
    assert h.delta(1000) == pytest.approx(RECORD, abs=0.01)


def test_a_frozen_walk_still_fails():
    """A rank-1 prefix (the far side of a pole wall) has nothing to read: the walk fails as before."""
    cmf = rt_pFq(3, 2, R(-1, 3))
    wall = (R(3, 2), 0, R(1, 2), R(1, 3), R(1, 4))
    h = TrajectoryAttributesHandler.from_cmf(cmf, _pos(cmf, (2, 1, 1, 1, 3)), _pos(cmf, wall), walk_type=1)
    assert h._walked_matrix(10) is None
    assert h._prefix is None


def test_a_prefix_over_its_time_limit_leaves_the_walk_failing(monkeypatch):
    """The exact prefix is capped (``WALK_PREFIX_SECONDS``): over the limit the walk fails as before, no crash."""
    from dreamer.utils import walk_start
    from dreamer.utils.time_limit import TimeLimitExceeded

    def slow(*a, **k):
        raise TimeLimitExceeded(walk_start.WALK_PREFIX_SECONDS)

    monkeypatch.setattr(walk_start, "walk_prefix", slow)
    cmf = rt_pFq(3, 2, R(1, 2))
    h = TrajectoryAttributesHandler.from_cmf(cmf, _pos(cmf, T1_TRAJ), _pos(cmf, T1_START), walk_type=1)
    assert h._walked_matrix(10) is None


def test_type_2_walk_through_a_pole_uses_the_prefix():
    """Type 2 needs the prefix only at a pole of M: the far side of the wall, walked as type 2, is a pole at n = 0."""
    cmf = rt_pFq(3, 2, R(-1, 3))
    wall = (R(3, 2), 0, R(1, 2), R(1, 3), R(1, 4))
    tm = _tm(cmf, wall, (2, 1, 1, 1, 3))
    got = walk_prefix(tm, walk_type=2)
    assert got is not None and got[0] == 1
    h = TrajectoryAttributesHandler.from_cmf(cmf, _pos(cmf, (2, 1, 1, 1, 3)), _pos(cmf, wall), walk_type=2)
    assert (h._walked_matrix(10) is not None) == (got[1].rank() >= 2)
