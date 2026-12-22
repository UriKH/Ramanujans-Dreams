"""Selected start points on CMF hyperplanes, and seeds whose whole ray lies inside a hyperplane (R62).

* A start point *on* a hyperplane whose trajectory leaves it is unambiguous: its shard is the one the ray lies in past
  the last hyperplane it crosses (usually one step; R61).  The given start is kept.
* When the trajectory also lies inside the hyperplane(s) (start AND ray on a hyperplane), stepping never leaves them,
  so the shard cannot be determined.  A second ray pointing into the intended shard — the per-seed argument
  ``selected_shard_rays`` — picks it, and the seed ray is walked, from the given start, in that shard.  Without one the
  seed is skipped with a ``seed_on_shard_wall`` warning that asks for another seed trajectory; the run goes on (R83).  (User 2026-12-17; this replaces the former
  ``ON_HYPERPLANE_TRAJECTORY`` = 'skip' / 'touching_shards' settings and their 4-hyperplane limit.)
"""
import pytest
import sympy as sp

from dreamer.configs import config
from dreamer.extraction import extractor as extractor_mod
from dreamer.extraction.extractor import ShardExtractor
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.loading import pFq
from dreamer.utils.constants.ready_made_consts import zeta

X0, X1, Y0 = sp.symbols("x0 x1 y0")
SYMS = [X0, X1, Y0]


class _FakeLogger:
    Levels = extractor_mod.Logger.Levels
    records = []

    def __init__(self, msg, level=None):
        type(self).records.append((msg, level))

    def log(self):
        return None

    @classmethod
    def event(cls, kind, msg, level=None, **fields):
        cls.records.append((kind, msg))


@pytest.fixture
def logs(monkeypatch):
    _FakeLogger.records = []
    monkeypatch.setattr(extractor_mod, "Logger", _FakeLogger)
    return _FakeLogger.records


def _extract(monkeypatch, hyperplanes, start, traj, shard_ray=None):
    """Extract the selected shard of a 3-variable CMF with a fixed hyperplane list."""
    return _extract_many(monkeypatch, hyperplanes, [start], [traj], None if shard_ray is None else [shard_ray])


def _extract_many(monkeypatch, hyperplanes, starts, trajs, shard_rays=None):
    """Extract the selected shards of several seeds of a 3-variable CMF with a fixed hyperplane list."""
    cmf_data = pFq(zeta(3), 2, 1, -1, selected_start_points=starts, only_selected=True,
                   selected_trajectories=trajs, selected_shard_rays=shard_rays).to_cmf()
    hps = [Hyperplane(e, SYMS) for e in hyperplanes]
    monkeypatch.setattr(ShardExtractor, "_extract_cmf_hps", lambda self: hps)
    monkeypatch.setattr(config.extraction, "CHECK_USER_START", False)      # fake planes: no real walk check
    return ShardExtractor([zeta(3)], cmf_data).extract()


def _start(shard):
    return tuple(shard.get_interior_point()[x] for x in SYMS)


# Start (0, 2, 3) lies on x0 = 0 and on x1 + y0 - 5 = 0.  Trajectory (0, 1, 1) stays inside
# x0 = 0 (ambiguous) but leaves x1 + y0 = 5 (resolved by stepping: the shard is above it).
PLANES = [X0, X1 + Y0 - 5]
START, TRAJ = (0, 2, 3), (0, 1, 1)


class TestStartOnAPlane:
    def test_start_on_plane_but_leaving_it_is_unambiguous(self, monkeypatch):
        """A start on x0 = 0 whose ray leaves it gets the shard the ray enters; the start is kept."""
        shards = _extract(monkeypatch, PLANES, START, (1, 1, 1))     # leaves x0 = 0
        assert [s.encoding for s in shards] == [(1, 1)]
        assert _start(shards[0]) == START

    def test_a_plane_crossed_at_a_later_step_resolves_past_it(self, monkeypatch):
        """R61: (0,2,3) + n·(1,0,0) meets x0 - 1 = 0 at n = 1 and stays on x0 > 1 after it (a line crosses a plane
        once), so the shard is the one past the crossing; the given start is kept."""
        shards = _extract(monkeypatch, [X0 - 1], (0, 2, 3), (1, 0, 0))
        assert [s.encoding for s in shards] == [(1,)]
        assert _start(shards[0]) == (0, 2, 3)


class TestAmbiguousSeed:
    def test_without_a_shard_ray_the_seed_is_skipped_with_a_warning(self, monkeypatch, logs):
        """R83: an ambiguous seed without a shard ray is skipped (no shard from it, no error) with a
        ``seed_on_shard_wall`` warning naming the wall, the start and the trajectory and asking for another
        trajectory (or a shard ray)."""
        shards = _extract(monkeypatch, PLANES, START, TRAJ)
        assert shards == []
        warned = [msg for kind, msg in logs if kind == "seed_on_shard_wall"]
        assert len(warned) == 1
        msg = warned[0]
        assert "x0" in msg and str(START) in msg and str(TRAJ) in msg
        assert "not treated" in msg and "trajectory" in msg and "selected_shard_rays" in msg

    def test_a_skipped_seed_does_not_stop_the_other_seeds(self, monkeypatch, logs):
        """R83: the other seeds of the run still give their shards."""
        shards = _extract_many(monkeypatch, PLANES, [START, START], [TRAJ, (1, 1, 1)])
        assert [s.encoding for s in shards] == [(1, 1)]
        assert [kind for kind, _ in logs if kind == "seed_on_shard_wall"] == ["seed_on_shard_wall"]

    def test_a_start_on_a_wall_without_trajectory_is_skipped_with_a_warning(self, monkeypatch, logs):
        """R83: a seed with no trajectory whose start lies on a wall cannot pick a side either: skipped with the
        same warning (it was skipped silently before)."""
        cmf_data = pFq(zeta(3), 2, 1, -1, selected_start_points=[START], only_selected=True).to_cmf()
        hps = [Hyperplane(e, SYMS) for e in PLANES]
        monkeypatch.setattr(ShardExtractor, "_extract_cmf_hps", lambda self: hps)
        monkeypatch.setattr(config.extraction, "CHECK_USER_START", False)
        assert ShardExtractor([zeta(3)], cmf_data).extract() == []
        warned = [msg for kind, msg in logs if kind == "seed_on_shard_wall"]
        assert len(warned) == 1 and str(START) in warned[0]

    @pytest.mark.parametrize("ray, encoding", [((1, 0, 0), (1, 1)), ((-1, 0, 0), (-1, 1))])
    def test_the_shard_ray_picks_the_shard(self, monkeypatch, ray, encoding):
        """R62: the shard ray picks the side; the given start and seed ray are kept and walk inside that shard."""
        shards = _extract(monkeypatch, PLANES, START, TRAJ, shard_ray=ray)
        assert [s.encoding for s in shards] == [encoding]
        s = shards[0]
        assert _start(s) == START                                                  # the given start is kept
        assert tuple(s.selected_trajectory[x] for x in SYMS) == TRAJ               # the seed ray is kept
        assert s.is_valid_trajectory(s.selected_trajectory)                        # a face direction of the shard

    def test_a_shard_ray_inside_the_plane_is_rejected(self, monkeypatch):
        """A shard ray that also lies inside the plane cannot pick a side: rejected."""
        with pytest.raises(ValueError, match="selected_shard_rays"):
            _extract(monkeypatch, PLANES, START, TRAJ, shard_ray=(0, 1, 0))       # also inside x0 = 0

    def test_no_limit_on_the_number_of_hyperplanes(self, monkeypatch):
        """Six planes containing the ray (the former limit was 4): the shard ray still picks exactly one shard."""
        planes = [X0, X0 - Y0 + 3, X0 + Y0 - 3, 2 * X0 + Y0 - 3, 3 * X0 - Y0 + 3, X0 + 2 * Y0 - 6]
        shards = _extract(monkeypatch, planes, (0, 2, 3), (0, 1, 0), shard_ray=(1, 0, 0))
        assert len(shards) == 1
        assert _start(shards[0]) == (0, 2, 3)

    def test_shard_ray_is_ignored_when_not_needed(self, monkeypatch):
        """A shard ray given for an unambiguous seed does not override the shard the ray itself enters."""
        shards = _extract(monkeypatch, PLANES, START, (1, 1, 1), shard_ray=(-1, 0, 0))
        assert [s.encoding for s in shards] == [(1, 1)]


@pytest.mark.timeout(600)
class TestMeijerGCaseB:
    """Sheevy's construction lies inside Σa − Σb = 4 of MG55 (z = 1)."""

    def _shards(self, monkeypatch, shard_ray=None):
        from dreamer.loading import MeijerG
        from dreamer.utils.constants.ready_made_consts import joint
        target = joint(zeta(3), zeta(4))
        cmf_data = MeijerG(target, 5, 2, 5, 5, 1,
                           selected_start_points=[(0, 0, 1, 1, 2, 0, 0, 0, 0, 0)],
                           selected_trajectories=[(-16, -17, 11, 12, 10, -2, -1, 0, 1, 2)],
                           selected_shard_rays=None if shard_ray is None else [shard_ray],
                           only_selected=True, use_inv_t=True).to_cmf()
        return ShardExtractor([target], cmf_data).extract()

    def test_shard_ray_on_the_lattice_side(self, monkeypatch):
        """R62 on a real CMF wall: Σa − Σb < 4 (the side holding lattice points) is picked by a ray lowering a0, and
        the seed ray is a valid direction of that shard.  (The missing-shard-ray skip is covered on fake planes.)"""
        shards = self._shards(monkeypatch, shard_ray=(-1, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        assert len(shards) == 1
        assert shards[0].is_valid_trajectory(shards[0].selected_trajectory)

