"""
Tests for the batched (parallel) SPSA mode of HybridSPSASearch (``SPSA_MODE='batched'``, R88).

Coverage:
  - Mode switch: 'classic' keeps the old macro loop; an unknown mode raises.
  - Parallel steps: every step walks one batch of ``SPSA_BATCH_SIZE`` rays (perturbation pairs + line-search
    points), not one ray at a time.
  - Accuracy on a smooth landscape: climbs from a far seed to the lattice ray nearest the peak.
  - Resolution doubling: a peak between the seed-length rays is reached on a longer (finer) ray.
  - Unidentified rays are never moved to; the walk budget stops the run; restarts use the stored rows, best first,
    then the reservoir.
"""

import math

import numpy as np
import pytest
import sympy as sp

from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e
from dreamer.configs import config
from dreamer.extraction.samplers import ShardSamplingOrchestrator
from dreamer.extraction.shard import Shard
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.search.methods.gradient_ascent.spsa_adam_ascent import HybridSPSASearch
import dreamer.search.methods.gradient_ascent.spsa_adam_ascent as spsa
import dreamer.search.methods.gradient_ascent.spsa_batched as sb
import dreamer.search.methods.flatland.discrete_local_max as dlm

search_config = config.search


@pytest.fixture
def cmf3():
    """A 3-D CMF (pFq(2, 1, 1)): flatland of the whole space has d_flat = 3."""
    return rt_pFq(2, 1, sp.Integer(1))


@pytest.fixture
def shard3(cmf3):
    syms = list(cmf3.matrices.keys())
    return Shard(cmf3, e, [], [], Position({s: sp.Integer(0) for s in syms}))


class Landscape:
    """δ as a smooth function of the flatland ray angle; records every batch the search asks for."""

    def __init__(self, geom, peak, width=0.6, unidentified=None):
        self.geom = geom
        self.peak = np.asarray(peak, dtype=float) / np.linalg.norm(peak)
        self.width = width
        self.unidentified = unidentified or (lambda u: False)
        self.batches = []
        self.rays = set()

    def score(self, z):
        z = np.asarray(z, dtype=float)
        n = np.linalg.norm(z)
        if n == 0:
            return float("-inf"), False
        u = z / n
        if self.unidentified(u):
            return float("-inf"), False
        ang = math.acos(max(-1.0, min(1.0, float(u @ self.peak))))
        return -(ang / self.width) ** 2, True

    def _key(self, z):
        return tuple(int(x) for x in self.geom.lift_primitive(np.asarray(z, dtype=np.int64)))

    def single(self, z, **kw):
        self.batches.append(1)
        self.rays.add(self._key(z))
        return self.score(z)

    def batch(self, z_list, *, eval_ctx=None, pool=None, valid_fn=None, prefetcher=None, speculate=None):
        self.batches.append(len(z_list))
        for z in z_list:
            self.rays.add(self._key(z))
        return [self.score(z) for z in z_list]


def _install(monkeypatch, land):
    for mod in (spsa, sb, dlm):
        if hasattr(mod, "evaluate_in_flatland"):
            monkeypatch.setattr(mod, "evaluate_in_flatland", land.single)
        if hasattr(mod, "evaluate_batch"):
            monkeypatch.setattr(mod, "evaluate_batch", land.batch)


def _reservoir(monkeypatch, syms, vectors):
    pts = [Position({s: sp.Integer(v) for s, v in zip(syms, vec)}) for vec in vectors]
    monkeypatch.setattr(ShardSamplingOrchestrator, "sample_trajectories", lambda self, n: list(pts))


def _cfg(monkeypatch, **kw):
    base = dict(SPSA_MODE="batched", SPSA_BATCH_SIZE=6, SPSA_WALK_BUDGET=400, SEARCH_MAX_TRAJ_LEN=40.0,
                SEARCH_TRAJ_NORM="l2", GLOBAL_SEED=7)
    base.update(kw)
    for k, v in base.items():
        monkeypatch.setattr(search_config, k, v, raising=False)


def _run(method, seed_rows=None, pool=None):
    method.run(constant=e, cmf_id="", shard_id="sid", shard_encoding_str="", sink=lambda x: None,
               seen_trajectories={}, pool=pool, seed_trajectories=seed_rows)
    return method


def _real(geom, z):
    return [int(x) for x in geom.lift_primitive(np.asarray(z, dtype=np.int64))]


def _angle(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return math.acos(max(-1.0, min(1.0, float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))))


class TestModeSwitch:
    def test_unknown_mode_raises(self, shard3, monkeypatch):
        """A typo in SPSA_MODE must not silently run some default."""
        _cfg(monkeypatch, SPSA_MODE="bached")
        with pytest.raises(ValueError, match="SPSA_MODE"):
            _run(HybridSPSASearch(shard3, e, use_LIReC=False))

    def test_classic_mode_walks_one_ray_at_a_time(self, shard3, cmf3, monkeypatch):
        """'classic' is the old macro loop: its SPSA probes are single evaluations (the batch path is only the
        final ±1 certificate)."""
        geom = FlatlandGeometry(shard3)
        land = Landscape(geom, peak=[1, 1, 1])
        _install(monkeypatch, land)
        _reservoir(monkeypatch, list(cmf3.matrices.keys()), [[5, 0, 1]])
        _cfg(monkeypatch, SPSA_MODE="classic", SPSA_RESERVOIR_SIZE=1, SPSA_MAX_STEPS=5)
        _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        assert land.batches.count(1) >= 3


class TestBatched:
    def test_every_step_walks_a_full_batch(self, shard3, cmf3, monkeypatch):
        """The perturbation pairs and line-search points of a step are walked together: batches of
        SPSA_BATCH_SIZE rays (minus rays that snap onto the same lattice ray), not single walks."""
        geom = FlatlandGeometry(shard3)
        land = Landscape(geom, peak=[1, 2, 2])
        _install(monkeypatch, land)
        _reservoir(monkeypatch, list(cmf3.matrices.keys()), [[6, 0, 1]])
        _cfg(monkeypatch, SPSA_BATCH_SIZE=6, SPSA_WALK_BUDGET=60, SPSA_POLISH=0)   # the search's own batches
        _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        multi = [b for b in land.batches if b > 1]
        assert len(multi) >= 3
        assert max(land.batches) == 6

    def test_climbs_to_the_peak_of_a_smooth_landscape(self, shard3, cmf3, monkeypatch):
        """From a seed ~1 rad away, the search ends within a few lattice pixels of the peak direction."""
        geom = FlatlandGeometry(shard3)
        peak_real = np.array([2.0, 3.0, 4.0])
        land = Landscape(geom, peak=geom.to_flatland(Position(dict(zip(geom.symbols, [2, 3, 4])))))
        _install(monkeypatch, land)
        _reservoir(monkeypatch, list(cmf3.matrices.keys()), [[7, 0, 1]])
        _cfg(monkeypatch, SPSA_WALK_BUDGET=300)
        m = _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        best_real = _real(geom, m.best_trajectory)
        assert _angle(best_real, peak_real) < 0.05
        assert m.best_delta > -0.01

    def test_finer_resolution_reaches_a_peak_between_short_rays(self, shard3, cmf3, monkeypatch):
        """Peak direction (10, 11, 9)/|.|: no ray of length ~3 is near it, so the search must double the length
        (finer angular steps) to get close; it then ends on a ray longer than the seed."""
        geom = FlatlandGeometry(shard3)
        target = geom.to_flatland(Position(dict(zip(geom.symbols, [10, 11, 9]))))
        land = Landscape(geom, peak=target, width=0.05)
        _install(monkeypatch, land)
        _reservoir(monkeypatch, list(cmf3.matrices.keys()), [[1, 1, 1]])
        _cfg(monkeypatch, SPSA_WALK_BUDGET=300)
        m = _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        best_real = _real(geom, m.best_trajectory)
        assert _angle(best_real, [10, 11, 9]) < _angle([1, 1, 1], [10, 11, 9]) / 2
        assert sum(abs(x) for x in best_real) > 3

    def test_never_moves_to_an_unidentified_ray(self, shard3, cmf3, monkeypatch):
        """Rays with a negative first real coordinate do not identify; the peak lies there. The best returned is
        an identified ray."""
        geom = FlatlandGeometry(shard3)
        land = Landscape(geom, peak=[-1, 1, 1],
                         unidentified=lambda u: float((geom.Z_reduced.astype(float) @ u)[0]) < 0)
        _install(monkeypatch, land)
        _reservoir(monkeypatch, list(cmf3.matrices.keys()), [[3, 1, 1]])
        _cfg(monkeypatch, SPSA_WALK_BUDGET=150)
        m = _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        assert math.isfinite(m.best_delta)
        assert land.score(m.best_trajectory)[1] is True

    def test_walk_budget_stops_the_run(self, shard3, cmf3, monkeypatch):
        """Distinct rays walked stay within the budget plus one batch (a step is not cut in half)."""
        geom = FlatlandGeometry(shard3)
        land = Landscape(geom, peak=[1, 2, 2], width=0.02)
        _install(monkeypatch, land)
        _reservoir(monkeypatch, list(cmf3.matrices.keys()),
                   [[7, 0, 1], [0, 7, 1], [1, 0, 7], [5, 5, 1], [1, 5, 5], [5, 1, 5]])
        # polish walks come on top of the budget; written for the 'momentum' update (the default until R88's ridge)
        _cfg(monkeypatch, SPSA_WALK_BUDGET=40, SPSA_BATCH_SIZE=6, SPSA_POLISH=0, SPSA_BATCHED_UPDATE="momentum")
        m = _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        assert len(land.rays) <= 40 + 6 + 2 * geom.d_flat
        assert m.diagnostics["end"] == "walk_budget"

    def test_walk_budget_stops_a_ridge_run(self, shard3, cmf3, monkeypatch):
        """The same budget with the default 'ridge' update: the run's own clock (distinct flatland rays) stays
        within the budget plus one batch plus one ±1 certificate."""
        geom = FlatlandGeometry(shard3)
        land = Landscape(geom, peak=[1, 2, 2], width=0.02)
        _install(monkeypatch, land)
        _reservoir(monkeypatch, list(cmf3.matrices.keys()),
                   [[7, 0, 1], [0, 7, 1], [1, 0, 7], [5, 5, 1], [1, 5, 5], [5, 1, 5]])
        _cfg(monkeypatch, SPSA_WALK_BUDGET=40, SPSA_BATCH_SIZE=6, SPSA_POLISH=0, SPSA_BATCHED_UPDATE="ridge")
        m = _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        assert m.diagnostics["walks"] <= 40 + 6 + 2 * geom.d_flat
        assert m.diagnostics["end"] == "walk_budget"

    @pytest.mark.parametrize("update", ["momentum", "ridge"])
    def test_reservoir_walks_count_on_the_budget_clock(self, update, shard3, cmf3, monkeypatch):
        """Every ray the run walks, the reservoir's restart batches included, is on the walk-budget clock: the
        reported walks equal the distinct rays walked (audit 2026-12-25: reservoir batches were walked outside
        the clock), and the reservoir draws no batch once the budget is used up."""
        geom = FlatlandGeometry(shard3)
        land = Landscape(geom, peak=[1, 2, 2], width=0.02)
        _install(monkeypatch, land)
        _reservoir(monkeypatch, list(cmf3.matrices.keys()),
                   [[7, 0, 1], [0, 7, 1], [1, 0, 7], [5, 5, 1], [1, 5, 5], [5, 1, 5], [3, 1, 1], [1, 3, 1],
                    [1, 1, 3], [4, 1, 2], [2, 1, 4], [1, 4, 2], [2, 4, 1], [4, 2, 1], [1, 2, 4]])
        _cfg(monkeypatch, SPSA_WALK_BUDGET=40, SPSA_BATCH_SIZE=6, SPSA_POLISH=0, SPSA_BATCHED_UPDATE=update)
        m = _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        assert m.diagnostics["walks"] == len(land.rays)
        assert m.diagnostics["end"] == "walk_budget"

    def test_restarts_from_stored_rows_best_first_then_reservoir(self, shard3, cmf3, monkeypatch):
        """Seeds: stored identified rows (best δ first), then the reservoir. With a tiny landscape width every
        seed is its own basin, so the search restarts; the first seed is the best stored row."""
        geom = FlatlandGeometry(shard3)
        land = Landscape(geom, peak=[1, 2, 2], width=0.3)
        _install(monkeypatch, land)
        syms = list(cmf3.matrices.keys())
        _reservoir(monkeypatch, syms, [[7, 0, 1], [0, 7, 1]])
        from dreamer.search.methods.flatland.evaluator import flatland_trajectory_key
        start = ["0", "0", "0"]

        def row(direction, delta):
            z = geom.to_flatland(Position(dict(zip(syms, direction))))
            _, tid, _ = flatland_trajectory_key(z, geom=geom, shard=shard3, start=shard3.get_interior_point(),
                                                shard_id="sid", shard_encoding_str="")
            return tid, {"e": {"direction": direction, "delta": delta, "identified": True, "start_point": start}}

        rows = dict([row([3, 1, 1], -0.9), row([1, 2, 3], -0.1)])
        _cfg(monkeypatch, SPSA_WALK_BUDGET=200)
        m = _run(HybridSPSASearch(shard3, e, use_LIReC=False), seed_rows=rows)
        seeds = m.diagnostics["seeds"]
        assert seeds[0] == [1, 2, 3]
        assert m.diagnostics["restarts"] >= 1


class TestKicks:
    def test_kicks_restart_near_the_best_before_the_next_seed(self, shard3, cmf3, monkeypatch):
        """After a local search, SPSA_KICKS kick batches (one batch each) start local searches from random finer
        realisations of the best ray before the next seed is used; SPSA_KICKS=0 uses seeds only."""
        geom = FlatlandGeometry(shard3)
        syms = list(cmf3.matrices.keys())
        for kicks in (2, 0):
            land = Landscape(geom, peak=[1, 2, 2], width=0.3)
            _install(monkeypatch, land)
            _reservoir(monkeypatch, syms, [[7, 0, 1], [0, 7, 1], [1, 0, 7]])
            _cfg(monkeypatch, SPSA_WALK_BUDGET=0, SPSA_KICKS=kicks, SPSA_BATCH_SIZE=6)
            m = _run(HybridSPSASearch(shard3, e, use_LIReC=False))
            starts = [lm["start"] for lm in m.diagnostics["local_maxima"]]
            if kicks:
                assert m.diagnostics["kicks"] >= 2
                assert starts[:3] == ["seed", "kick", "kick"]
            else:
                assert m.diagnostics["kicks"] == 0
                assert set(starts) == {"seed"}


class TestBasinsAndReservoir:
    def test_second_seed_in_the_same_basin_merges(self, shard3, cmf3, monkeypatch):
        """One smooth peak, several seeds: a later local search reaches a ray an earlier one went through and ends
        there (merged), with no re-climb; SPSA_MERGE_BASINS=False climbs every seed to the end."""
        geom = FlatlandGeometry(shard3)
        syms = list(cmf3.matrices.keys())
        for merge in (True, False):
            land = Landscape(geom, peak=[1, 2, 2], width=0.8)
            _install(monkeypatch, land)
            _reservoir(monkeypatch, syms, [[7, 0, 1], [6, 1, 1], [7, 1, 0], [5, 0, 2]])
            _cfg(monkeypatch, SPSA_WALK_BUDGET=0, SPSA_KICKS=0, SPSA_MERGE_BASINS=merge)
            m = _run(HybridSPSASearch(shard3, e, use_LIReC=False))
            merged = [lm["merged"] for lm in m.diagnostics["local_maxima"]]
            assert len(merged) >= 2
            assert any(merged) is merge

    def test_reservoir_seeds_are_walked_as_one_batch_best_first(self, shard3, cmf3, monkeypatch):
        """Reservoir seeds are evaluated SPSA_BATCH_SIZE at a time in one batch, and the best of them is used first."""
        geom = FlatlandGeometry(shard3)
        syms = list(cmf3.matrices.keys())
        land = Landscape(geom, peak=[1, 2, 2], width=0.3)
        _install(monkeypatch, land)
        vecs = [[7, 0, 1], [0, 7, 1], [1, 0, 7], [1, 2, 2], [5, 1, 1], [1, 5, 1]]
        _reservoir(monkeypatch, syms, vecs)
        _cfg(monkeypatch, SPSA_WALK_BUDGET=30, SPSA_KICKS=0, SPSA_BATCH_SIZE=6)
        m = _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        assert land.batches[0] == 6
        assert m.diagnostics["seeds"][0] == _real(geom, geom.to_flatland(Position(dict(zip(syms, [1, 2, 2])))))


class TestBatchedUpdate:
    """SPSA_BATCHED_UPDATE: how the line-search direction is formed ('momentum' | 'adam' | 'ridge')."""

    def test_unknown_update_raises(self, shard3, monkeypatch):
        _cfg(monkeypatch, SPSA_BATCHED_UPDATE="adma")
        with pytest.raises(ValueError, match="SPSA_BATCHED_UPDATE"):
            _run(HybridSPSASearch(shard3, e, use_LIReC=False))

    @pytest.mark.parametrize("update", ["momentum", "adam", "ridge"])
    def test_every_update_climbs_a_smooth_landscape(self, shard3, cmf3, monkeypatch, update):
        """From a seed ~1 rad away every variant ends within 0.05 rad of the peak direction."""
        geom = FlatlandGeometry(shard3)
        land = Landscape(geom, peak=geom.to_flatland(Position(dict(zip(geom.symbols, [2, 3, 4])))))
        _install(monkeypatch, land)
        _reservoir(monkeypatch, list(cmf3.matrices.keys()), [[7, 0, 1]])
        _cfg(monkeypatch, SPSA_WALK_BUDGET=300, SPSA_BATCHED_UPDATE=update)
        m = _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        assert _angle(_real(geom, m.best_trajectory), [2, 3, 4]) < 0.05

    def test_ridge_is_the_default_update(self):
        """R88 (user 2026-12-25: "make ridge SPSA the default"): the shipped default of SPSA_BATCHED_UPDATE is 'ridge'
        (Zeus 5068966: ridge 20/22 best-δ hits vs SA R87 14/19, at ~2.5x less compute)."""
        from dataclasses import fields
        default = {f.name: f.default for f in fields(type(search_config))}["SPSA_BATCHED_UPDATE"]
        assert default == "ridge"
        assert search_config.SPSA_BATCHED_UPDATE == "ridge"

    def test_default_run_follows_the_ridge(self, shard3, cmf3, monkeypatch):
        """A run that does not set SPSA_BATCHED_UPDATE forms its line-search direction from the ridge of the best
        rays."""
        geom = FlatlandGeometry(shard3)
        land = Landscape(geom, peak=geom.to_flatland(Position(dict(zip(geom.symbols, [2, 3, 4])))))
        _install(monkeypatch, land)
        _reservoir(monkeypatch, list(cmf3.matrices.keys()), [[7, 0, 1]])
        calls = []
        orig = sb.ridge_direction
        monkeypatch.setattr(sb, "ridge_direction", lambda units: calls.append(1) or orig(units))
        _cfg(monkeypatch, SPSA_WALK_BUDGET=120)
        _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        assert calls

    def test_adam_update_goes_through_adam(self, shard3, cmf3, monkeypatch):
        """'adam' feeds the averaged gradient to the Adam optimizer (β1, β2, ε of the classic settings)."""
        from dreamer.search.methods.gradient_ascent import optimizers
        calls = []
        orig = optimizers.Adam.step
        monkeypatch.setattr(optimizers.Adam, "step", lambda self, g: calls.append(1) or orig(self, g))
        geom = FlatlandGeometry(shard3)
        land = Landscape(geom, peak=[1, 2, 2])
        _install(monkeypatch, land)
        _reservoir(monkeypatch, list(cmf3.matrices.keys()), [[7, 0, 1]])
        _cfg(monkeypatch, SPSA_WALK_BUDGET=60, SPSA_BATCHED_UPDATE="adam")
        _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        assert len(calls) >= 2

    def test_ridge_direction_is_the_principal_direction_of_the_best_rays(self):
        """Unit directions spread along one great circle: the ridge direction is that circle's tangent (up to sign);
        fewer than two rays give no direction."""
        from dreamer.search.methods.gradient_ascent.spsa_batched import ridge_direction
        ts = np.linspace(-0.3, 0.3, 7)
        units = [np.array([np.cos(t), np.sin(t), 0.0]) for t in ts]
        v = ridge_direction(units)
        assert abs(abs(v[1]) - 1.0) < 1e-6 and abs(v[2]) < 1e-9
        assert ridge_direction(units[:1]) is None
