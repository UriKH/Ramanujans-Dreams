"""
Tests for HybridSPSASearch (SPSA + Adam macro-navigation + discrete fallback).

Coverage:
  - Lattice min-angle: theta_min = arcsin(1/L^2).
  - SPSA gradient: g = (d+ - d-)/(2 c_k) * Delta sign; None when probes never
    yield an identified, distinct, in-cone pair (drives the discrete fallback).
  - Orthogonal neighbours: 2D +/-1 candidates, cone + norm filtered, zero skipped.
  - Discrete hill-climb: greedily moves to the strictly-best neighbour and
    terminates at the discrete local maximum.
  - Seed selection: ascending L2 norm, first identifier, NoInitialIdentification.
  - End-to-end run: a flat (zero-gradient) landscape stalls macro-navigation and
    falls through to the discrete fallback, terminating cleanly.
"""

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
from dreamer.search.methods.gradient_ascent.spsa_adam_ascent import (
    HybridSPSASearch,
    NoInitialIdentification,
)
import dreamer.search.methods.gradient_ascent.spsa_adam_ascent as spsa
import dreamer.search.methods.flatland.discrete_local_max as dlm

search_config = config.search


@pytest.fixture(autouse=True)
def classic_mode(monkeypatch):
    """These tests cover the original macro loop; it is SPSA_MODE='classic' since the batched mode (R88)."""
    monkeypatch.setattr(search_config, "SPSA_MODE", "classic", raising=False)


# ---------------------------------------------------------------------------
# Fixtures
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
def whole_space_shard(simple_cmf, symbols, zero_shift):
    return Shard(simple_cmf, e, [], [], zero_shift)


@pytest.fixture
def simple_shard(simple_cmf, symbols, zero_shift):
    """Bounded shard: cone x>=0, y>=0 with interior point (1,1)."""
    hps = [Hyperplane(symbols[0], symbols), Hyperplane(symbols[1], symbols)]
    interior = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
    return Shard(simple_cmf, e, hps, [1, 1], zero_shift, interior)


def _ctx(shard, geom):
    return dict(
        geom=geom, shard=shard, start=shard.get_interior_point(),
        constant=e, cmf_id="", shard_id="sid", shard_encoding_str="",
        sink=lambda x: None, seen_trajectories={}, handler_cache={},
    )


# ---------------------------------------------------------------------------
# 1. Lattice min-angle (the "pixel size")
# ---------------------------------------------------------------------------

def test_min_lattice_angle():
    """θ_min = arcsin(1/L²), decreasing in L, with 1/L² clamped to 1 for L < 1."""
    for L in (10.0, 35.0, 50.0):
        assert HybridSPSASearch._min_lattice_angle(L) == pytest.approx(np.arcsin(1.0 / L ** 2))
    assert HybridSPSASearch._min_lattice_angle(50.0) < HybridSPSASearch._min_lattice_angle(10.0)
    assert HybridSPSASearch._min_lattice_angle(0.5) == pytest.approx(np.arcsin(1.0))


# ---------------------------------------------------------------------------
# 2. SPSA gradient
# ---------------------------------------------------------------------------

class TestSpsaGradient:
    def test_returns_none_when_probes_never_identified(self, whole_space_shard, monkeypatch):
        """Every probe non-identified -> no usable difference -> None (=> fallback)."""
        method = HybridSPSASearch(whole_space_shard, e, use_LIReC=False)
        method._rng = np.random.default_rng(0)
        geom = FlatlandGeometry(whole_space_shard)
        monkeypatch.setattr(spsa, "evaluate_in_flatland", lambda z, **kw: (0.5, False))
        monkeypatch.setattr(config.search, "SPSA_PROBE_RETRIES", 3, raising=False)

        d = np.ones(geom.d_flat)
        assert method._spsa_gradient(d, c_k=0.2, eval_ctx=_ctx(whole_space_shard, geom),
                                     geom=geom, max_norm=35.0) is None

    def test_gradient_points_toward_the_optimum_of_a_quadratic_landscape(self, whole_space_shard, monkeypatch):
        """On δ = −(θ − θ*)² (θ the angle of the probe), at u = e₀ every draw's e₁ component has the sign of θ*,
        and the mean over draws is within 50 % of the true slope dδ/dz₁ = 2θ* (a flipped or Δ-less estimate fails)."""
        method = HybridSPSASearch(whole_space_shard, e, use_LIReC=False)
        geom = FlatlandGeometry(whole_space_shard)
        assert geom.d_flat == 2
        d = np.array([1.0, 0.0])
        for target in (0.5, -0.5):
            def fake_eval(z, **kw):
                z = np.asarray(z, dtype=float)
                return -(np.arctan2(z[1], z[0]) - target) ** 2, True
            monkeypatch.setattr(spsa, "evaluate_in_flatland", fake_eval)
            method._rng = np.random.default_rng(7)
            gs = [method._spsa_gradient(d, c_k=0.3, eval_ctx=_ctx(whole_space_shard, geom), geom=geom,
                                        max_norm=35.0) for _ in range(40)]
            g1 = np.array([g[1] for g in gs])
            assert np.all(np.sign(g1) == np.sign(target)), (target, g1)
            assert abs(g1.mean() - 2 * target) < 0.5 * abs(2 * target), (target, g1.mean())


# ---------------------------------------------------------------------------
# 3. Orthogonal neighbours (shared discrete local-max module)
# ---------------------------------------------------------------------------

def test_orthogonal_neighbours(simple_shard, whole_space_shard):
    """±1 neighbours stay in the cone, are never the zero vector, and respect the norm cap."""
    geom = FlatlandGeometry(simple_shard)
    z = np.array([2, 2], dtype=np.int64)[: geom.d_flat]
    for n in dlm.orthogonal_neighbours(z, geom, max_norm=100.0, traj_norm="linf"):
        assert geom.is_inside(n) and int(np.sum(np.abs(n - z))) == 1
    geom = FlatlandGeometry(whole_space_shard)
    z = np.zeros(geom.d_flat, dtype=np.int64); z[0] = 1
    assert all(np.any(n) for n in dlm.orthogonal_neighbours(z, geom, max_norm=100.0, traj_norm="linf"))
    z[0] = 3
    nbrs = dlm.orthogonal_neighbours(z, geom, max_norm=3.0, traj_norm="linf")
    assert nbrs and all(geom.traj_norm(n, "linf") <= 3.0 for n in nbrs)


def test_discrete_hill_climb(whole_space_shard, monkeypatch):
    """The ±1 climb walks 1 → 2 → 3 to the peak of −|z0 − 3| and stops; on a flat landscape it does not move."""
    geom = FlatlandGeometry(whole_space_shard)
    monkeypatch.setattr(dlm, "evaluate_in_flatland", lambda z, **kw: (-abs(float(np.asarray(z)[0]) - 3.0), True))
    start = np.zeros(geom.d_flat, dtype=np.int64); start[0] = 1
    z_final, delta_final = dlm.discrete_hill_climb(
        start, -2.0, geom=geom, eval_ctx=_ctx(whole_space_shard, geom),
        max_norm=100.0, traj_norm="linf", improve_threshold=1e-9, pool=None,
    )
    assert int(z_final[0]) == 3 and delta_final == pytest.approx(0.0)

    monkeypatch.setattr(dlm, "evaluate_in_flatland", lambda z, **kw: (0.5, True))
    start = np.zeros(geom.d_flat, dtype=np.int64); start[0] = 2
    z_final, delta_final = dlm.discrete_hill_climb(
        start, 0.5, geom=geom, eval_ctx=_ctx(whole_space_shard, geom),
        max_norm=100.0, traj_norm="linf", improve_threshold=1e-9, pool=None,
    )
    np.testing.assert_array_equal(z_final, start)
    assert delta_final == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 5. Seed selection
# ---------------------------------------------------------------------------

class TestSeedSelection:
    def test_picks_shortest_identifier_or_raises(self, whole_space_shard, symbols, monkeypatch):
        """The seed is the shortest (L2) reservoir ray that identifies; none identifying raises NoInitialIdentification."""
        from dreamer.extraction.samplers import ShardSamplingOrchestrator
        far = Position({symbols[0]: sp.Integer(5), symbols[1]: sp.Integer(0)})
        near = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(0)})
        monkeypatch.setattr(ShardSamplingOrchestrator, "sample_trajectories", lambda self, n: {far, near})
        evaluated = []

        def fake_eval(z, **kw):
            evaluated.append(np.asarray(z).copy())
            return 1.0, True
        monkeypatch.setattr(spsa, "evaluate_in_flatland", fake_eval)

        geom = FlatlandGeometry(whole_space_shard)
        seed = HybridSPSASearch(whole_space_shard, e, use_LIReC=False)._select_seed(
            geom, _ctx(whole_space_shard, geom), "sid", e)
        assert list(evaluated[0]) == [1, 0] and list(seed) == [1, 0]

        monkeypatch.setattr(spsa, "evaluate_in_flatland", lambda z, **kw: (-1.0, False))
        with pytest.raises(NoInitialIdentification):
            HybridSPSASearch(whole_space_shard, e, use_LIReC=False)._select_seed(
                geom, _ctx(whole_space_shard, geom), "sid", e)


# ---------------------------------------------------------------------------
# 6. End-to-end run: macro stall -> discrete fallback
# ---------------------------------------------------------------------------

class TestEndToEndStallFallback:
    def test_flat_landscape_stalls_then_terminates(self, whole_space_shard, symbols, monkeypatch):
        """A constant-delta (zero-gradient) landscape: SPSA produces a zero Adam
        step (< min_angle) -> stall -> discrete certificate finds no improver -> done."""
        from dreamer.extraction.samplers import ShardSamplingOrchestrator
        method = HybridSPSASearch(whole_space_shard, e, use_LIReC=False)
        const_eval = lambda z, **kw: (0.42, True)
        # The macro phase evaluates via the spsa-module binding; the always-on
        # discrete certificate evaluates via the shared-module binding.
        monkeypatch.setattr(spsa, "evaluate_in_flatland", const_eval)
        monkeypatch.setattr(dlm, "evaluate_in_flatland", const_eval)
        monkeypatch.setattr(ShardSamplingOrchestrator, "sample_trajectories",
                            lambda self, n: {Position({symbols[0]: sp.Integer(1),
                                                       symbols[1]: sp.Integer(0)})})
        monkeypatch.setattr(config.search, "SPSA_MAX_STEPS", 20, raising=False)
        monkeypatch.setattr(config.search, "SPSA_RESERVOIR_SIZE", 1, raising=False)

        method.run(constant=e, cmf_id="", shard_id="t", shard_encoding_str="",
                   sink=lambda x: None, seen_trajectories={})
        assert method.best_delta == pytest.approx(0.42)
        # The discrete certificate ran (constant landscape -> stall -> fallback).
        assert method.used_discrete_fallback is True


def test_update_turns_the_direction_by_the_step_size():
    """The probes perturb the UNIT direction u, so the Adam step must be applied to u too: a step of 0.1 turns the
    direction by ≈ atan(0.1) whatever the seed's length.  Added to the raw seed vector y (|y| = 100) it turned it by
    only ≈ 0.001 rad, and the stall test (step vs. the minimal angle) compared a length with an angle
    (BEHAVIOR_BUGS #9)."""
    from dreamer.search.methods.gradient_ascent.spsa_adam_ascent import HybridSPSASearch
    d = np.array([100.0, 0.0])
    d_new = HybridSPSASearch._apply_step(d, np.array([0.0, 0.1]))
    angle = np.arccos(d @ d_new / (np.linalg.norm(d) * np.linalg.norm(d_new)))
    assert angle == pytest.approx(np.arctan(0.1), rel=1e-9)
