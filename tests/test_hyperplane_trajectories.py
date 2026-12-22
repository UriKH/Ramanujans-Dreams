"""Selected start points on CMF hyperplanes, and seeds whose whole ray lies inside a hyperplane (R62).

* A start point *on* a hyperplane whose trajectory leaves it is unambiguous: its shard is the one the ray lies in past
  the last hyperplane it crosses (usually one step; R61).  The given start is kept.
* When the trajectory also lies inside the hyperplane(s) (start AND ray on a hyperplane), stepping never leaves them,
  so the shard cannot be determined.  RD never drops such a seed: it asks for a second ray pointing into the intended
  shard — the per-seed argument ``selected_shard_rays`` — and stops before any search when it is missing.  The seed ray
  is walked, from the given start, in the shard the second ray picks.  (User 2026-12-17; this replaces the former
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
    cmf_data = pFq(zeta(3), 2, 1, -1, selected_start_points=[start], only_selected=True,
                   selected_trajectories=[traj],
                   selected_shard_rays=None if shard_ray is None else [shard_ray]).to_cmf()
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
    def test_without_a_shard_ray_rd_stops_and_asks_for_one(self, monkeypatch):
        """R62: an ambiguous seed without a shard ray stops RD with a message naming the plane, start and ray."""
        with pytest.raises(ValueError) as err:
            _extract(monkeypatch, PLANES, START, TRAJ)
        msg = str(err.value)
        assert "selected_shard_rays" in msg and "x0" in msg and str(START) in msg and str(TRAJ) in msg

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
        the seed ray is a valid direction of that shard.  (The missing-shard-ray error is covered on fake planes.)"""
        shards = self._shards(monkeypatch, shard_ray=(-1, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        assert len(shards) == 1
        assert shards[0].is_valid_trajectory(shards[0].selected_trajectory)

