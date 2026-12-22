"""R62: the per-seed ``selected_shard_rays`` argument travels with the seed — formatter → JSON → CMFData → the
type-2 → type-1 conversion (a direction maps like a trajectory: d' = −d) — and is validated like the trajectories."""
import pytest
import sympy as sp

from dreamer.loading import MeijerG, pFq
from dreamer.utils.constants.ready_made_consts import log, zeta

R = sp.Rational


def test_validated_like_the_trajectories():
    """Shard rays need start points and one entry per start point."""
    with pytest.raises(ValueError, match="selected_shard_rays"):
        pFq(zeta(3), 2, 1, -1, selected_start_points=[(1, 1, 1)], selected_trajectories=[(1, 1, 1)],
            selected_shard_rays=[(1, 0, 0), (0, 1, 0)])
    with pytest.raises(ValueError, match="selected_shard_rays"):
        pFq(zeta(3), 2, 1, -1, selected_shard_rays=[(1, 0, 0)])


def test_reaches_cmf_data_with_entries_that_may_be_none():
    """pFq and MeijerG formatters pass the shard rays (None entries kept) to CMFData."""
    data = pFq(zeta(3), 2, 1, -1, selected_start_points=[(1, 1, 1), (2, 2, 2)],
               selected_trajectories=[(1, 1, 1), (1, 1, 2)], selected_shard_rays=[None, (1, 0, 0)],
               use_inv_t=True).to_cmf()
    assert data.selected_shard_rays == [None, (1, 0, 0)]
    data = MeijerG(zeta(3), 1, 1, 1, 1, 1, selected_start_points=[(1, 1)], selected_trajectories=[(1, 1)],
                   selected_shard_rays=[(1, 0)], use_inv_t=True).to_cmf()
    assert data.selected_shard_rays == [(1, 0)]


def test_json_round_trip():
    """Shard rays survive the formatter JSON round trip and enter the formatter hash."""
    f = pFq(zeta(3), 2, 1, -1, selected_start_points=[(1, 1, 1)], selected_trajectories=[(1, 1, 1)],
            selected_shard_rays=[(R(1, 2), 0, -1)], use_inv_t=True)
    back = type(f)._from_json_obj(f._to_json_obj())
    assert back.selected_shard_rays == [(R(1, 2), 0, -1)]
    assert hash(back) == hash(f)


def test_type_2_conversion_maps_the_shard_ray_like_a_direction():
    """The type-2 -> type-1 conversion negates the shard ray like a trajectory (d' = -d)."""
    data = pFq(log(2), 2, 1, R(-1, 2), use_inv_t=False, selected_start_points=[(2, 2, 4)],
               selected_trajectories=[(1, 1, 2)], selected_shard_rays=[(1, 0, -1)]).to_cmf()
    assert data.selected_trajectories == [(-1, -1, -2)]
    assert data.selected_shard_rays == [(-1, 0, 1)]
