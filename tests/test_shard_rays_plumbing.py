"""R62: the per-seed ``selected_shard_rays`` argument travels with the seed — formatter → JSON → CMFData → the
type-2 → type-1 conversion (a direction maps like a trajectory: d' = −d) — and is validated like the trajectories."""
import pytest
import sympy as sp

from dreamer.loading import MeijerG, pFq
from dreamer.loading.funcs.formatter import Formatter
from dreamer.utils.constants.ready_made_consts import log, zeta

R = sp.Rational


def test_length_must_match_the_start_points():
    with pytest.raises(ValueError, match="selected_shard_rays"):
        pFq(zeta(3), 2, 1, -1, selected_start_points=[(1, 1, 1)], selected_trajectories=[(1, 1, 1)],
            selected_shard_rays=[(1, 0, 0), (0, 1, 0)])


def test_requires_start_points():
    with pytest.raises(ValueError, match="selected_shard_rays"):
        pFq(zeta(3), 2, 1, -1, selected_shard_rays=[(1, 0, 0)])


def test_reaches_cmf_data_with_entries_that_may_be_none():
    data = pFq(zeta(3), 2, 1, -1, selected_start_points=[(1, 1, 1), (2, 2, 2)],
               selected_trajectories=[(1, 1, 1), (1, 1, 2)], selected_shard_rays=[None, (1, 0, 0)],
               use_inv_t=True).to_cmf()
    assert data.selected_shard_rays == [None, (1, 0, 0)]


def test_json_round_trip():
    f = pFq(zeta(3), 2, 1, -1, selected_start_points=[(1, 1, 1)], selected_trajectories=[(1, 1, 1)],
            selected_shard_rays=[(R(1, 2), 0, -1)], use_inv_t=True)
    back = type(f)._from_json_obj(f._to_json_obj())
    assert back.selected_shard_rays == [(R(1, 2), 0, -1)]
    assert hash(back) == hash(f)


def test_meijer_g_accepts_it():
    data = MeijerG(zeta(3), 1, 1, 1, 1, 1, selected_start_points=[(1, 1)], selected_trajectories=[(1, 1)],
                   selected_shard_rays=[(1, 0)], use_inv_t=True).to_cmf()
    assert data.selected_shard_rays == [(1, 0)]


def test_type_2_conversion_maps_the_shard_ray_like_a_direction():
    data = pFq(log(2), 2, 1, R(-1, 2), use_inv_t=False, selected_start_points=[(2, 2, 4)],
               selected_trajectories=[(1, 1, 2)], selected_shard_rays=[(1, 0, -1)]).to_cmf()
    assert data.selected_trajectories == [(-1, -1, -2)]
    assert data.selected_shard_rays == [(-1, 0, 1)]
