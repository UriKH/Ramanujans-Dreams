"""
Tests for the final polish of batched SPSA (``SPSA_POLISH``, R88): steepest ascent of the run's best ray over every
move that changes 1..k flatland coordinates by ±1.

Coverage:
  - Neighbourhood size: 2d single moves, 4·C(d,2) pairs, 8·C(d,3) triples.
  - Finds a 2- or 3-coordinate improvement that no single ±1 move gives (the micro-climb's neighbourhood); a lower
    order does not.
  - Respects the length cap; walks no ray twice.
  - Default: order 3 (user 2026-12-25 "make ridge SPSA the default"; Zeus 5068966 gaps of 3–6e-4 to the best known
    ray were 2–3-coordinate moves); a run reports its polish walks, which count in ``walks``; 0 turns it off.
  - Unknown orders raise.
"""

from dataclasses import fields

import numpy as np
import pytest
import sympy as sp

from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e
from dreamer.configs import config
from dreamer.extraction.shard import Shard
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.search.methods.gradient_ascent.spsa_adam_ascent import HybridSPSASearch
import dreamer.search.methods.gradient_ascent.spsa_batched as sb

from test_spsa_batched import Landscape, _cfg, _install, _reservoir, _run  # noqa: E402  (pytest puts tests/ on sys.path)

search_config = config.search


@pytest.fixture
def cmf3():
    """A 3-D CMF (pFq(2, 1, 1)): flatland of the whole space has d_flat = 3."""
    return rt_pFq(2, 1, sp.Integer(1))


@pytest.fixture
def shard3(cmf3):
    syms = list(cmf3.matrices.keys())
    return Shard(cmf3, e, [], [], Position({s: sp.Integer(0) for s in syms}))


class _Table:
    """δ from an explicit table of flatland vectors (primitive ray keys); every other ray scores *base*."""

    def __init__(self, geom, table, base=-1.0):
        self.geom = geom
        self.table = {self._key(k): v for k, v in table.items()}
        self.base = base
        self.asked = []

    def _key(self, z):
        return tuple(int(x) for x in self.geom.lift_primitive(np.asarray(z, dtype=np.int64)))

    def __call__(self, zs):
        self.asked.extend(self._key(z) for z in zs)
        return [(self.table.get(self._key(z), self.base), True) for z in zs]


class TestPolishFunction:
    def test_moves_count(self):
        """Moves changing 1..k coordinates by ±1 in d = 6: 12, +60 pairs, +160 triples."""
        assert len(sb.polish_moves(6, 1)) == 12
        assert len(sb.polish_moves(6, 2)) == 12 + 60
        assert len(sb.polish_moves(6, 3)) == 12 + 60 + 160

    @pytest.mark.parametrize("order,move", [(2, (1, 1, 0)), (3, (1, -1, -1))])
    def test_finds_a_move_no_single_step_gives(self, order, move, shard3):
        """At a ±1 local maximum, a better ray two (three) coordinates away is found with order 2 (3), not below."""
        geom = FlatlandGeometry(shard3)
        z0 = np.array([5, 6, 7])
        target = tuple(int(a + b) for a, b in zip(z0, move))
        ev = _Table(geom, {tuple(z0): 0.0, target: 0.5})
        z, d, walks = sb.polish(z0, 0.0, evaluate=ev, geom=geom, max_norm=40.0, norm="l2", order=order,
                                threshold=0.0)
        assert tuple(int(x) for x in z) == target and d == 0.5
        assert walks > 0
        _, d, _ = sb.polish(z0, 0.0, evaluate=_Table(geom, {tuple(z0): 0.0, target: 0.5}), geom=geom,
                            max_norm=40.0, norm="l2", order=order - 1, threshold=0.0)
        assert d == 0.0

    def test_respects_the_length_cap_and_walks_no_ray_twice(self, shard3):
        geom = FlatlandGeometry(shard3)
        z0 = np.array([5, 6, 7])
        cap = float(np.linalg.norm(z0)) + 0.5
        ev = _Table(geom, {(6, 6, 7): 0.1, (6, 7, 7): 0.2})
        sb.polish(z0, 0.0, evaluate=ev, geom=geom, max_norm=cap, norm="l2", order=3, threshold=0.0)
        assert ev.asked and len(ev.asked) == len(set(ev.asked))
        assert all(geom.traj_norm(np.asarray(k), "l2") <= cap for k in ev.asked)

    def test_order_zero_is_a_no_op(self, shard3):
        geom = FlatlandGeometry(shard3)
        ev = _Table(geom, {})
        z, d, walks = sb.polish(np.array([5, 6, 7]), 0.25, evaluate=ev, geom=geom, max_norm=40.0, norm="l2",
                                order=0, threshold=0.0)
        assert walks == 0 and not ev.asked and d == 0.25


class TestPolishInTheRun:
    def test_default_order_is_3(self):
        default = {f.name: f.default for f in fields(type(search_config))}["SPSA_POLISH"]
        assert default == 3

    def test_run_reports_polish_walks_and_counts_them(self, shard3, cmf3, monkeypatch):
        geom = FlatlandGeometry(shard3)
        land = Landscape(geom, peak=geom.to_flatland(Position(dict(zip(geom.symbols, [2, 3, 4])))))
        _install(monkeypatch, land)
        _reservoir(monkeypatch, list(cmf3.matrices.keys()), [[7, 0, 1]])
        _cfg(monkeypatch, SPSA_WALK_BUDGET=120, SPSA_POLISH=3)
        m = _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        assert m.diagnostics["polish_walks"] > 0
        assert m.diagnostics["walks"] >= m.diagnostics["polish_walks"]

    def test_zero_turns_it_off(self, shard3, cmf3, monkeypatch):
        geom = FlatlandGeometry(shard3)
        land = Landscape(geom, peak=geom.to_flatland(Position(dict(zip(geom.symbols, [2, 3, 4])))))
        _install(monkeypatch, land)
        _reservoir(monkeypatch, list(cmf3.matrices.keys()), [[7, 0, 1]])
        _cfg(monkeypatch, SPSA_WALK_BUDGET=120, SPSA_POLISH=0)
        m = _run(HybridSPSASearch(shard3, e, use_LIReC=False))
        assert m.diagnostics["polish_walks"] == 0

    def test_unknown_order_raises(self, shard3, monkeypatch):
        _cfg(monkeypatch, SPSA_POLISH=4)
        with pytest.raises(ValueError, match="SPSA_POLISH"):
            _run(HybridSPSASearch(shard3, e, use_LIReC=False))
