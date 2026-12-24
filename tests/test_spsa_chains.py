"""
Tests for the batched-SPSA robustness options (R88 chains study): several chains per shard (``SPSA_CHAINS``), the
2–3-coordinate polish of the final best ray (``SPSA_POLISH``) and the diverse seed order (``SPSA_SEED_ORDER``).

Coverage:
  - Defaults (one chain, no polish, 'best' seed order) reproduce the batched SPSA of feat/r88-spsa aaee3e1 exactly
    (golden diagnostics on a multi-peak landscape).
  - Unknown option values raise.
  - Chains: K chains start from K different seeds, their steps are walked as one batch, the walk budget is shared,
    the best is shared; culling restarts the worst chain.
  - Polish: finds a 2- or 3-coordinate improvement that no ±1 move gives; respects the cone and the length cap;
    its walks are reported.
  - Diverse seed order: farthest-point order of the seed pool (best stored row first).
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


class MultiPeak:
    """δ = max over peaks of (height − (angle / width)²); records every batch the search asks for."""

    def __init__(self, geom, peaks, width=0.25):
        self.geom = geom
        self.peaks = [(np.asarray(p, dtype=float) / np.linalg.norm(p), float(h)) for p, h in peaks]
        self.width = width
        self.batches = []

    def score(self, z):
        z = np.asarray(z, dtype=float)
        n = np.linalg.norm(z)
        if n == 0:
            return float("-inf"), False
        u = z / n
        best = -math.inf
        for p, h in self.peaks:
            ang = math.acos(max(-1.0, min(1.0, float(u @ p))))
            best = max(best, h - (ang / self.width) ** 2)
        return best, True

    def single(self, z, **kw):
        self.batches.append(1)
        return self.score(z)

    def batch(self, z_list, *, eval_ctx=None, pool=None, valid_fn=None, prefetcher=None, speculate=None):
        self.batches.append(len(z_list))
        return [self.score(z) for z in z_list]


PEAKS = [([1, 2, 2], 0.0), ([3, 1, 1], -0.2), ([1, 1, 4], 0.3)]
RESERVOIR = [[7, 0, 1], [0, 7, 1], [1, 0, 7], [5, 1, 1], [1, 5, 1], [1, 1, 5], [2, 3, 1], [3, 2, 2]]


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


def _digest(m):
    """The parts of a run that must not change: best ray and δ, counters, seeds, every local maximum."""
    d = m.diagnostics
    return dict(best=round(float(m.best_delta), 12), best_z=[int(x) for x in m.best_trajectory],
                steps=d["steps"], restarts=d["restarts"], kicks=d["kicks"], walks=d["walks"], end=d["end"],
                seeds=d["seeds"], maxima=[[lm["start"], lm["merged"], round(lm["delta"], 12), lm["walks"]]
                                          for lm in d["local_maxima"]])


#: Scenario name -> config overrides (on top of _cfg's base).
SCENARIOS = {
    "momentum_kicks2": dict(SPSA_BATCHED_UPDATE="momentum", SPSA_KICKS=2, SPSA_WALK_BUDGET=300),
    "ridge_kicks4": dict(SPSA_BATCHED_UPDATE="ridge", SPSA_KICKS=4, SPSA_WALK_BUDGET=300),
    "adam_nomerge": dict(SPSA_BATCHED_UPDATE="adam", SPSA_KICKS=1, SPSA_MERGE_BASINS=False, SPSA_WALK_BUDGET=250),
    "ridge_nobudget": dict(SPSA_BATCHED_UPDATE="ridge", SPSA_KICKS=2, SPSA_WALK_BUDGET=0),
}

#: Digests of feat/r88-spsa aaee3e1 (before the options existed), recorded by running SCENARIOS on that commit.
GOLDEN = {"adam_nomerge": {"best": 0.3,
                  "best_z": [1, 1, 4],
                  "end": "walk_budget",
                  "kicks": 7,
                  "maxima": [["seed", False, 0.3, 34], ["kick", False, 0.3, 55], ["seed", False, -0.2, 88],
                             ["kick", False, 0.3, 99], ["seed", False, -0.2, 119], ["kick", False, 0.3, 123],
                             ["seed", False, -0.0, 152], ["kick", False, 0.3, 164], ["seed", False, 0.3, 181],
                             ["kick", False, 0.3, 196], ["seed", False, 0.3, 215], ["kick", False, 0.3, 216],
                             ["seed", False, 0.3, 235], ["kick", False, 0.3, 238]],
                  "restarts": 7,
                  "seeds": [[1, 1, 5], [5, 1, 1], [3, 2, 2], [7, 0, 1], [2, 3, 1], [1, 5, 1], [1, 0, 7],
                            [0, 7, 1]],
                  "steps": 109,
                  "walks": 250},
 "momentum_kicks2": {"best": 0.3,
                     "best_z": [1, 1, 4],
                     "end": "seeds_exhausted",
                     "kicks": 16,
                     "maxima": [["seed", False, 0.3, 42], ["kick", False, 0.3, 62], ["kick", False, 0.3, 69],
                                ["seed", False, -0.2, 111], ["kick", False, 0.3, 122],
                                ["kick", False, 0.3, 125], ["seed", True, -0.2, 129],
                                ["kick", False, 0.3, 139], ["kick", False, 0.3, 148],
                                ["seed", True, 0.3, 164], ["kick", False, 0.3, 166],
                                ["kick", False, 0.3, 182], ["seed", False, -0.0, 214],
                                ["kick", False, 0.3, 216], ["kick", False, 0.3, 216],
                                ["seed", True, -1.215663244156, 219], ["kick", False, 0.3, 226],
                                ["kick", False, 0.3, 239], ["seed", True, 0.3, 249],
                                ["kick", False, 0.3, 252], ["kick", False, 0.3, 253],
                                ["seed", True, 0.234065859372, 273], ["kick", False, 0.3, 281],
                                ["kick", False, 0.3, 286]],
                     "restarts": 7,
                     "seeds": [[1, 1, 5], [5, 1, 1], [3, 2, 2], [7, 0, 1], [2, 3, 1], [1, 5, 1], [1, 0, 7],
                               [0, 7, 1]],
                     "steps": 87,
                     "walks": 286},
 "ridge_kicks4": {"best": 0.3,
                  "best_z": [5, 5, 20],
                  "end": "seeds_exhausted",
                  "kicks": 32,
                  "maxima": [["seed", False, 0.3, 33], ["kick", False, 0.3, 55], ["kick", False, 0.3, 68],
                             ["kick", False, 0.3, 72], ["kick", False, 0.3, 73], ["seed", False, -0.2, 108],
                             ["kick", False, 0.3, 110], ["kick", False, 0.3, 111], ["kick", False, 0.3, 122],
                             ["kick", False, 0.3, 125], ["seed", True, -0.2, 139], ["kick", False, 0.3, 151],
                             ["kick", False, 0.3, 151], ["kick", False, 0.3, 151], ["kick", False, 0.3, 151],
                             ["seed", True, -0.362163274463, 158], ["kick", False, 0.3, 158],
                             ["kick", False, 0.3, 163], ["kick", False, 0.3, 163], ["kick", False, 0.3, 163],
                             ["seed", True, -0.2, 167], ["kick", False, 0.3, 167],
                             ["kick", True, 0.298539168543, 168], ["kick", False, 0.3, 175],
                             ["kick", False, 0.3, 176], ["seed", False, -0.0, 231], ["kick", False, 0.3, 231],
                             ["kick", False, 0.3, 231], ["kick", False, 0.3, 231], ["kick", False, 0.3, 231],
                             ["seed", True, 0.29810665825, 265], ["kick", False, 0.3, 269],
                             ["kick", False, 0.3, 269], ["kick", False, 0.3, 269], ["kick", False, 0.3, 269],
                             ["seed", True, -0.0, 284], ["kick", False, 0.3, 284], ["kick", False, 0.3, 284],
                             ["kick", False, 0.3, 284], ["kick", False, 0.3, 284]],
                  "restarts": 7,
                  "seeds": [[1, 1, 5], [5, 1, 1], [3, 2, 2], [7, 0, 1], [2, 3, 1], [1, 5, 1], [1, 0, 7],
                            [0, 7, 1]],
                  "steps": 125,
                  "walks": 284},
 "ridge_nobudget": {"best": 0.3,
                    "best_z": [5, 5, 20],
                    "end": "seeds_exhausted",
                    "kicks": 16,
                    "maxima": [["seed", False, 0.3, 33], ["kick", False, 0.3, 55], ["kick", False, 0.3, 68],
                               ["seed", False, -0.2, 101], ["kick", False, 0.3, 104],
                               ["kick", False, 0.3, 119], ["seed", True, -0.2, 147],
                               ["kick", False, 0.3, 150], ["kick", False, 0.3, 157],
                               ["seed", True, -0.362163274463, 163], ["kick", False, 0.3, 164],
                               ["kick", False, 0.3, 174], ["seed", True, 0.234065859372, 181],
                               ["kick", False, 0.3, 182], ["kick", False, 0.3, 183],
                               ["seed", True, -1.215663244156, 187], ["kick", False, 0.3, 187],
                               ["kick", False, 0.3, 187], ["seed", True, 0.137836725537, 192],
                               ["kick", False, 0.3, 192], ["kick", False, 0.3, 192],
                               ["seed", False, -0.0, 234], ["kick", True, 0.298539168543, 235],
                               ["kick", False, 0.3, 241]],
                    "restarts": 7,
                    "seeds": [[1, 1, 5], [5, 1, 1], [3, 2, 2], [7, 0, 1], [2, 3, 1], [1, 5, 1], [1, 0, 7],
                              [0, 7, 1]],
                    "steps": 87,
                    "walks": 241}}


def _scenario(name, shard3, cmf3, monkeypatch, **extra):
    geom = FlatlandGeometry(shard3)
    land = MultiPeak(geom, PEAKS)
    _install(monkeypatch, land)
    _reservoir(monkeypatch, list(cmf3.matrices.keys()), RESERVOIR)
    _cfg(monkeypatch, **{**SCENARIOS[name], **extra})
    return _run(HybridSPSASearch(shard3, e, use_LIReC=False)), land, geom


class TestDefaultsUnchanged:
    @pytest.mark.parametrize("name", sorted(SCENARIOS))
    def test_defaults_reproduce_the_previous_batched_spsa(self, name, shard3, cmf3, monkeypatch):
        """With SPSA_CHAINS=1, SPSA_POLISH=0, SPSA_SEED_ORDER='best' every number of a run is the one the code had
        before the options were added (same rays, same order, same random numbers)."""
        m, _, _ = _scenario(name, shard3, cmf3, monkeypatch)
        assert _digest(m) == GOLDEN[name]


class TestOptionValidation:
    @pytest.mark.parametrize("knob,value,match", [("SPSA_SEED_ORDER", "diverce", "SPSA_SEED_ORDER"),
                                                  ("SPSA_POLISH", 4, "SPSA_POLISH"),
                                                  ("SPSA_CHAINS", 0, "SPSA_CHAINS")])
    def test_unknown_values_raise(self, knob, value, match, shard3, cmf3, monkeypatch):
        """A typo must not silently run the default."""
        with pytest.raises(ValueError, match=match):
            _scenario("momentum_kicks2", shard3, cmf3, monkeypatch, **{knob: value})


class TestChains:
    def test_chains_start_from_different_seeds_and_walk_one_batch(self, shard3, cmf3, monkeypatch):
        """K chains: the first K seeds are K different rays, and a round of the chains' steps is one batch wider
        than a single chain's."""
        m1, land1, _ = _scenario("momentum_kicks2", shard3, cmf3, monkeypatch)
        m3, land3, _ = _scenario("momentum_kicks2", shard3, cmf3, monkeypatch, SPSA_CHAINS=3)
        seeds = m3.diagnostics["seeds"]
        assert len({tuple(s) for s in seeds[:3]}) == 3
        assert [lm["start"] for lm in m3.diagnostics["local_maxima"]].count("seed") >= 3
        assert max(land3.batches) > max(land1.batches)
        assert m3.diagnostics["chains"] == 3

    def test_chains_share_the_walk_budget(self, shard3, cmf3, monkeypatch):
        """The budget is the shard's: K chains together stop at it (plus at most one round of K batches)."""
        m, _, _ = _scenario("momentum_kicks2", shard3, cmf3, monkeypatch, SPSA_CHAINS=3, SPSA_WALK_BUDGET=120)
        assert m.diagnostics["end"] == "walk_budget"
        assert 120 <= m.diagnostics["walks"] <= 120 + 3 * (6 + 6)

    def test_chains_find_the_best_peak(self, shard3, cmf3, monkeypatch):
        """Shared best: the run's best is the best over all chains (here the global peak)."""
        m, _, _ = _scenario("ridge_kicks4", shard3, cmf3, monkeypatch, SPSA_CHAINS=2)
        assert m.best_delta == pytest.approx(0.3)

    def test_cull_restarts_the_worst_chain(self, shard3, cmf3, monkeypatch):
        """SPSA_CHAIN_CULL=n: every n rounds the chain with the lowest current δ (below the best) is stopped and
        restarted from the next start (a kick at the best or the next seed)."""
        m, _, _ = _scenario("momentum_kicks2", shard3, cmf3, monkeypatch, SPSA_CHAINS=3, SPSA_CHAIN_CULL=2)
        assert m.diagnostics["culled"] >= 1
        m0, _, _ = _scenario("momentum_kicks2", shard3, cmf3, monkeypatch, SPSA_CHAINS=3, SPSA_CHAIN_CULL=0)
        assert m0.diagnostics["culled"] == 0


class _Table:
    """δ from an explicit table of flatland vectors (primitive ray keys); every other ray scores *base*."""

    def __init__(self, geom, table, base=-1.0):
        self.geom = geom
        self.table = {tuple(int(x) for x in geom.lift_primitive(np.asarray(k, dtype=np.int64))): v
                      for k, v in table.items()}
        self.base = base
        self.asked = []

    def __call__(self, zs):
        self.asked.append(len(zs))
        return [(self.table.get(tuple(int(x) for x in self.geom.lift_primitive(np.asarray(z, dtype=np.int64))),
                                self.base), True) for z in zs]


class TestPolish:
    def test_moves_count(self):
        """Moves changing 1..k coordinates by ±1 in d = 6: 12, +60 pairs, +160 triples."""
        assert len(sb.polish_moves(6, 1)) == 12
        assert len(sb.polish_moves(6, 2)) == 12 + 60
        assert len(sb.polish_moves(6, 3)) == 12 + 60 + 160

    @pytest.mark.parametrize("order,move", [(2, (1, -1, 0)), (3, (1, -1, -1))])
    def test_finds_a_move_no_single_step_gives(self, order, move, shard3):
        """At a ±1 local maximum, a better ray two (three) coordinates away is found with SPSA_POLISH=2 (3)."""
        geom = FlatlandGeometry(shard3)
        z0 = np.array([5, 6, 7])
        target = tuple(int(a + b) for a, b in zip(z0, move))
        ev = _Table(geom, {tuple(z0): 0.0, target: 0.5})
        z, d, walks = sb.polish(z0, 0.0, evaluate=ev, geom=geom, max_norm=40.0, norm="l2", order=order,
                                double=False, threshold=0.0)
        assert tuple(int(x) for x in z) == target and d == 0.5
        assert walks > 0
        z, d, _ = sb.polish(z0, 0.0, evaluate=_Table(geom, {tuple(z0): 0.0, target: 0.5}), geom=geom,
                            max_norm=40.0, norm="l2", order=order - 1, double=False, threshold=0.0)
        assert d == 0.0

    def test_doubled_resolution(self, shard3):
        """double=True also searches the moves around 2z (a finer ray between z's neighbours)."""
        geom = FlatlandGeometry(shard3)
        z0 = np.array([5, 6, 7])
        target = (11, 12, 13)          # 2z + (1, 0, -1): not a move of z
        ev = _Table(geom, {tuple(z0): 0.0, target: 0.5})
        z, d, _ = sb.polish(z0, 0.0, evaluate=ev, geom=geom, max_norm=40.0, norm="l2", order=2, double=True,
                            threshold=0.0)
        assert d == 0.5

    def test_respects_the_length_cap(self, shard3):
        geom = FlatlandGeometry(shard3)
        z0 = np.array([5, 6, 7])
        asked = []

        def ev(zs):
            asked.extend(zs)
            return [(-1.0, True)] * len(zs)
        sb.polish(z0, 0.0, evaluate=ev, geom=geom, max_norm=float(np.linalg.norm(z0)) + 0.5, norm="l2", order=3,
                  double=True, threshold=0.0)
        # the ray's length (primitive, as orthogonal_neighbours): 2z + m can be a multiple of a short ray
        assert asked and all(geom.traj_norm(z, "l2") <= np.linalg.norm(z0) + 0.5 for z in asked)
        assert any(float(np.linalg.norm(z)) > np.linalg.norm(z0) + 0.5 for z in asked)   # such a multiple was asked

    def test_run_reports_polish_walks(self, shard3, cmf3, monkeypatch):
        m, _, _ = _scenario("momentum_kicks2", shard3, cmf3, monkeypatch, SPSA_POLISH=2)
        assert m.diagnostics["polish_walks"] > 0
        assert m.diagnostics["walks"] >= m.diagnostics["polish_walks"]


class TestDiverseSeeds:
    def test_farthest_point_order(self):
        """First the first candidate (the best stored row), then each next one farthest (in angle) from those
        already chosen."""
        units = [np.array([1.0, 0, 0]), np.array([0.99, 0.141, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
        order = sb.farthest_point_order(units)
        assert order[0] == 0
        assert set(order[1:3]) == {2, 3}
        assert order[3] == 1

    def test_diverse_order_spreads_the_first_seeds(self, shard3, cmf3, monkeypatch):
        """SPSA_SEED_ORDER='diverse': the first seeds of a run are far apart (min pairwise angle larger than with
        'best')."""
        def spread(m):
            s = [np.asarray(v, dtype=float) / np.linalg.norm(v) for v in m.diagnostics["seeds"][:3]]
            return min(math.acos(min(1.0, float(a @ b))) for i, a in enumerate(s) for b in s[i + 1:])
        mb, _, _ = _scenario("momentum_kicks2", shard3, cmf3, monkeypatch, SPSA_KICKS=0, SPSA_CHAINS=3)
        md, _, _ = _scenario("momentum_kicks2", shard3, cmf3, monkeypatch, SPSA_KICKS=0, SPSA_CHAINS=3,
                             SPSA_SEED_ORDER="diverse")
        assert spread(md) > spread(mb)
