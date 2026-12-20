"""
Tests for three connected, critical pieces of the search pipeline:

* **Task 1 — config-aware recomputation.**  Trajectory records carry a
  ``config_fingerprint`` of every config knob that influences their Tier-1
  values.  When a re-run changes such a knob (e.g. a deeper walk), the cached
  record must be treated as stale and recomputed rather than silently reused.

* **Task 2 — Small Angle evaluates *all* neighbours.**  The hill-climb must
  probe every in-cone perturbation and re-center on the global best, not stop
  on the first improvement.

* **Task 3 — trajectory length in real shard space.**  Length caps must be
  measured in the shard's real basis (via ``traj_norm`` / ``traj_norm_many``),
  not the flatland LLL basis.
"""

import json

import numpy as np
import pytest
import sympy as sp

from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.extraction.shard import Shard
from dreamer.configs import config
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.search.methods.gradient_ascent.lattice import snap_to_trajectory
from dreamer.search.methods.small_angle import SmallAngleSearch
from dreamer.utils.storage.dtos import TrajectoryDTO
from dreamer.utils.storage import trajectory_attributes as ta
from dreamer.utils.storage.trajectory_attributes import (
    _position_to_tuple,
    derive_trajectory_id,
    tier1_config_fingerprint,
    walk_depth_for,
)

search_config = config.search


# ---------------------------------------------------------------------------
# Fixtures (mirrors test_small_angle_search.py)
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_cmf():
    return rt_pFq(1, 1, sp.Integer(1))


@pytest.fixture
def symbols(simple_cmf):
    return list(simple_cmf.matrices.keys())


@pytest.fixture
def zero_shift(symbols):
    return Position({s: sp.Integer(0) for s in symbols})


@pytest.fixture
def simple_shard(simple_cmf, symbols, zero_shift):
    hps = [Hyperplane(symbols[0], symbols), Hyperplane(symbols[1], symbols)]
    interior = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
    return Shard(simple_cmf, e, hps, [1, 1], zero_shift, interior)


@pytest.fixture
def whole_space_shard(simple_cmf, symbols, zero_shift):
    return Shard(simple_cmf, e, [], [], zero_shift)


# ===========================================================================
# Task 1 — config fingerprint
# ===========================================================================

class TestTier1Fingerprint:
    """``tier1_config_fingerprint`` must change iff a Tier-1-affecting knob does."""

    def test_changes_iff_a_tier1_input_changes(self, monkeypatch):
        """Same inputs → same fingerprint; walk depth and walk type change it; an algorithmic knob (GA learning rate)
        does not.  (Every Tier-1 knob is swept in test_attribute_fingerprints.)"""
        base = tier1_config_fingerprint(100)
        assert tier1_config_fingerprint(100) == base
        assert tier1_config_fingerprint(200) != base
        monkeypatch.setattr(ta.search_config, "GRAD_LR", 12.34)
        assert tier1_config_fingerprint(100) == base
        monkeypatch.setattr(ta.search_config, "DEFAULT_USES_INV_T", True)
        fp_inv = tier1_config_fingerprint(100)
        monkeypatch.setattr(ta.search_config, "DEFAULT_USES_INV_T", False)
        assert tier1_config_fingerprint(100) != fp_inv

    def test_walk_depth_for_uses_config_callable(self, monkeypatch, simple_cmf, symbols):
        """The walk depth of a direction is whatever ``DEPTH_FROM_TRAJECTORY_LEN`` returns."""
        direction = Position({symbols[0]: sp.Integer(3), symbols[1]: sp.Integer(4)})
        monkeypatch.setattr(ta.search_config, "DEPTH_FROM_TRAJECTORY_LEN", lambda L, d: 777)
        assert walk_depth_for(simple_cmf, direction) == 777


class TestDtoFingerprintRoundTrip:
    def test_walk_depth_and_fingerprint_round_trip(self):
        """walk_depth / config_fingerprint survive JSON; a row without them parses with None."""
        dto = TrajectoryDTO(
            trajectory_id="t", cmf_id="c", shard_id="s", constant="e",
            start_point=(0, 0), direction=(1, 2),
            delta=2.0, identified=True,
            walk_depth=321, config_fingerprint="abc123",
        )
        back = TrajectoryDTO.from_dict(json.loads(dto.to_json_line()))
        assert back.walk_depth == 321
        assert back.config_fingerprint == "abc123"
        rec = {
            "trajectory_id": "t", "cmf_id": "c", "shard_id": "s", "constant": "e",
            "start_point": [0, 0], "direction": [1, 2], "delta": 2.0, "identified": True,
        }
        back = TrajectoryDTO.from_dict(rec)
        assert back.walk_depth is None and back.config_fingerprint is None


class TestEvaluatorRespectsFingerprint:
    """``evaluate_in_flatland`` Case A must only short-circuit on a fingerprint match."""

    def _setup(self, shard, symbols):
        method = SmallAngleSearch(shard, e, use_LIReC=False)
        geom = FlatlandGeometry(shard)
        t = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(2)})
        z = geom.to_flatland(t)
        start = shard.get_interior_point()
        start_t = _position_to_tuple(start)
        dir_t = _position_to_tuple(geom.to_real_primitive(z))
        tid = derive_trajectory_id("sid", shard.cmf_name, "", start_t, dir_t)
        fp = tier1_config_fingerprint(walk_depth_for(shard.cmf, geom.to_real_primitive(z)))
        return method, geom, z, start, tid, fp

    def test_matching_fingerprint_short_circuits(self, whole_space_shard, symbols):
        method, geom, z, start, tid, fp = self._setup(whole_space_shard, symbols)
        seen = {tid: {e.name: {"trajectory_id": tid, "constant": e.name,
                               "delta": 2.5, "identified": True,
                               "config_fingerprint": fp}}}
        built = []
        from dreamer.search.methods.small_angle import small_angle_scan as sas
        orig = sas.TrajectoryAttributesHandler.from_cmf
        sas.TrajectoryAttributesHandler.from_cmf = staticmethod(
            lambda *a, **k: built.append(1) or orig(*a, **k))
        try:
            delta, ided = method._evaluate(
                z, geom=geom, start=start, constant=e, cmf_id="", shard_id="sid",
                shard_encoding_str="", sink=lambda x: None,
                seen_trajectories=seen, handler_cache={},
            )
        finally:
            sas.TrajectoryAttributesHandler.from_cmf = staticmethod(orig)
        assert (delta, ided) == (2.5, True)
        assert not built  # short-circuited: no recompute

    def test_stale_fingerprint_forces_recompute(self, whole_space_shard, symbols):
        method, geom, z, start, tid, _ = self._setup(whole_space_shard, symbols)
        # Record stored under a DIFFERENT (stale) config → must not be reused.
        seen = {tid: {e.name: {"trajectory_id": tid, "constant": e.name,
                               "delta": 2.5, "identified": True,
                               "config_fingerprint": "STALE"}}}
        built = []
        from dreamer.search.methods.small_angle import small_angle_scan as sas
        orig = sas.TrajectoryAttributesHandler.from_cmf

        def _spy(*a, **k):
            built.append(1)
            raise RuntimeError("recompute attempted")  # short-circuit the expensive walk

        sas.TrajectoryAttributesHandler.from_cmf = staticmethod(_spy)
        try:
            delta, ided = method._evaluate(
                z, geom=geom, start=start, constant=e, cmf_id="", shard_id="sid",
                shard_encoding_str="", sink=lambda x: None,
                seen_trajectories=seen, handler_cache={},
            )
        finally:
            sas.TrajectoryAttributesHandler.from_cmf = staticmethod(orig)
        assert built, "stale fingerprint must trigger a recompute (Case C)"
        assert delta == float("-inf")  # the spy raised → caught → sentinel


# ===========================================================================
# Task 2 — Small Angle evaluates all neighbours
# ===========================================================================

class TestEvaluatesAllNeighbours:
    def test_best_inside_perturbation_probes_every_neighbour(self, whole_space_shard, symbols):
        """All in-cone perturbations are evaluated and the GLOBAL best is kept,
        even when an earlier neighbour already improved on the centre."""
        method = SmallAngleSearch(whole_space_shard, e, use_LIReC=False)
        geom = FlatlandGeometry(whole_space_shard)
        z = np.array([3, 3], dtype=np.int64)[: geom.d_flat]

        in_cone = [c for c in geom.perturbations(z) if geom.is_inside(c)]
        assert len(in_cone) >= 3  # sanity: multiple neighbours to choose among

        evaluated = []
        # δ increasing with index so the LAST neighbour is the global best — a
        # first-improvement climber would wrongly stop earlier.
        order = {c.tobytes(): i for i, c in enumerate(in_cone)}

        def fake_eval(cand, **ctx):
            evaluated.append(cand.tobytes())
            return float(order.get(cand.tobytes(), -1)), True

        method._evaluate = fake_eval
        ctx = dict(geom=geom)
        best_z, best_score = method._best_inside_perturbation(z, ctx)

        # Every in-cone neighbour was evaluated (no early stop).
        assert set(evaluated) == {c.tobytes() for c in in_cone}
        # The global best (highest δ) was selected.
        assert best_score == max(order.values())
        assert best_z.tobytes() == max(order, key=order.get)


# ===========================================================================
# Task 3 — trajectory length measured in real shard space
# ===========================================================================

class TestShardSpaceNorm:
    def test_traj_norm_many_matches_scalar(self, simple_shard):
        geom = FlatlandGeometry(simple_shard)
        Z = np.array([[2, 0], [1, 1], [3, -2]], dtype=np.int64)[:, : geom.d_flat]
        for norm in ("linf", "l1", "l2"):
            many = geom.traj_norm_many(Z, norm)
            scalar = np.array([geom.traj_norm(z, norm) for z in Z])
            assert np.allclose(many, scalar)

    def test_traj_norm_is_basis_invariant_real_space(self, simple_shard):
        """traj_norm measures the real-space (shard) vector, not the flatland z."""
        geom = FlatlandGeometry(simple_shard)
        z = np.array([1, 1], dtype=np.int64)[: geom.d_flat]
        v = np.array([float(geom.to_real_primitive(z)[s]) for s in geom.symbols])
        assert geom.traj_norm(z, "l2") == pytest.approx(np.linalg.norm(v))

    def test_snap_respects_shard_space_cap(self, simple_shard, whole_space_shard):
        """A snapped direction has shard-space length ≤ the cap; a cap below the shortest primitive ray gives None."""
        geom = FlatlandGeometry(whole_space_shard)
        d = np.array([1.0, 1.0])[: geom.d_flat]
        z = snap_to_trajectory(d, geom, 3.0, "l2")
        assert z is not None
        assert geom.traj_norm(z, "l2") <= 3.0 + 1e-9
        geom_b = FlatlandGeometry(simple_shard)
        assert snap_to_trajectory(np.array([1.0, 1.0])[: geom_b.d_flat], geom_b, 0.5, "l2") is None


# ===========================================================================
# Closed recession cone — the zero direction is never inside (not a trajectory)
# ===========================================================================

class TestZeroDirectionExcluded:
    def test_is_inside_rejects_zero(self, whole_space_shard):
        """The zero direction is never inside (scalar and batched checks); any non-zero one is, in the whole space."""
        geom = FlatlandGeometry(whole_space_shard)
        zero = np.zeros(geom.d_flat, dtype=np.int64)
        nonzero = np.ones(geom.d_flat, dtype=np.int64)
        assert not geom.is_inside(zero)
        assert geom.is_inside(nonzero)
        assert geom.is_inside_many(np.array([zero, nonzero], dtype=np.int64)).tolist() == [False, True]
