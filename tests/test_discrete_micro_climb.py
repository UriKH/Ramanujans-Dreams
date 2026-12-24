"""
Tests for the discrete micro-hill-climb endgame (Phase A + Phase B).

Coverage:
  - ``primitive_ray_key``: scaled copies share the canonical primitive-ray key.
  - ``doublings_to_resolution``: the doubling count is purely geometric —
    ``K = ⌈log2(max_norm/|z|)⌉`` (≥ 1), bounded only by the max-length radius.
  - ``resolution_probe_rays`` (Phase B fan): ``2^j z ± e_i`` re-snapped to
    in-cone, length-capped integer rays, excluding the current center, deduped,
    and pruned against a shared ``visited`` set.
  - ``discrete_micro_climb``:
      * reduces to the Phase-A ±1 certificate when the fan finds no improver.
      * a flat (constant-δ) landscape terminates at the start and fires the
        local-max callback exactly once.
      * Phase B accepts a superior interstitial ray, recenters, re-runs Phase A,
        and stops once the max-length-resolution fan yields no improvement.
      * the recenter loop is bounded by improvement, not a round count.
      * the shared ``visited`` set is populated so repeated work is skipped.
  - ``parallel_micro_climb``:
      * equals the sequential climb per anchor;
      * R84 (micro-climb speed): climbs reaching the same ±1 local maximum run Phase B once
        (``merge_converged``), with the unmerged result, order-independent;
      * R84: a ray shared by several climbs is walked once (shared walk cache).
"""

import math

import numpy as np
import pytest
import sympy as sp

from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.extraction.shard import Shard
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
import dreamer.search.methods.flatland.discrete_local_max as dlm
from dreamer.search.methods.flatland.discrete_local_max import (
    discrete_hill_climb,
    discrete_micro_climb,
    doublings_to_resolution,
    primitive_ray_key,
    resolution_probe_rays,
)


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
# primitive_ray_key
# ---------------------------------------------------------------------------

def test_primitive_ray_key(whole_space_shard):
    """Scaled copies share one gcd-reduced key."""
    geom = FlatlandGeometry(whole_space_shard)  # Z_reduced = I
    z = np.array([2, 3], dtype=np.int64)
    assert primitive_ray_key(z, geom) == primitive_ray_key(2 * z, geom) == (2, 3)
    assert primitive_ray_key(np.array([4, 6]), geom) == (2, 3)


def test_doublings_to_resolution():
    """⌈log2(cap / |center|)⌉ doublings, at least one (also at/over the cap), growing with the cap."""
    assert doublings_to_resolution(1.0, 32.0) == 5
    assert doublings_to_resolution(2.0, 32.0) == 4
    assert doublings_to_resolution(40.0, 35.0) == 1
    assert doublings_to_resolution(0.0, 35.0) == 1
    assert doublings_to_resolution(1.0, 1024.0) == 10


# ---------------------------------------------------------------------------
# resolution_probe_rays (Phase B coarse->finest fan)
# ---------------------------------------------------------------------------

class TestResolutionProbeRays:
    def test_rays_in_cone_distinct_and_exclude_center(self, simple_shard):
        """Probe rays are in the cone, within the cap, distinct, and never the center ray."""
        geom = FlatlandGeometry(simple_shard)
        z = np.array([3, 3], dtype=np.int64)
        rays = resolution_probe_rays(z, geom, max_norm=35.0, traj_norm="l2")

        assert rays, "expected at least one finer-angle ray"
        z_key = primitive_ray_key(z, geom)
        keys = set()
        for ray in rays:
            assert geom.is_inside(ray)                     # cone-safe
            assert geom.traj_norm(ray, "l2") <= 35.0 + 1e-9  # within the cap
            k = primitive_ray_key(ray, geom)
            assert k != z_key                              # never the center itself
            assert k not in keys                           # deduped
            keys.add(k)

    def test_visited_rays_are_pruned(self, simple_shard):
        """A visited ray is not probed again."""
        geom = FlatlandGeometry(simple_shard)
        z = np.array([3, 3], dtype=np.int64)
        rays = resolution_probe_rays(z, geom, max_norm=35.0, traj_norm="l2")
        assert rays

        skip = primitive_ray_key(rays[0], geom)
        rays2 = resolution_probe_rays(z, geom, max_norm=35.0, traj_norm="l2",
                                      visited={skip})
        assert all(primitive_ray_key(r, geom) != skip for r in rays2)


# ---------------------------------------------------------------------------
# discrete_micro_climb
# ---------------------------------------------------------------------------

class TestDiscreteMicroClimb:
    def test_reduces_to_phase_a_when_no_finer_improver(self, whole_space_shard, monkeypatch):
        """When the resolution fan surfaces nothing better, the result matches the
        plain ±1 hill-climb (Phase A) — Phase B is a pure no-op refinement."""
        geom = FlatlandGeometry(whole_space_shard)

        # delta(z) = -|z[0] - 3|: a 1-D ridge peaking at z[0] = 3 (global max delta 0).
        def fake_eval(z, **kw):
            return -abs(float(np.asarray(z)[0]) - 3.0), True
        monkeypatch.setattr(dlm, "evaluate_in_flatland", fake_eval)

        start = np.array([1, 1], dtype=np.int64)
        d0, _ = fake_eval(start)
        ctx = _ctx(whole_space_shard, geom)

        a_z, a_d = discrete_hill_climb(
            start.copy(), d0, geom=geom, eval_ctx=ctx, max_norm=35.0,
            traj_norm="l2", improve_threshold=1e-9,
        )
        m_z, m_d = discrete_micro_climb(
            start.copy(), d0, geom=geom, eval_ctx=ctx, max_norm=35.0,
            traj_norm="l2", improve_threshold=1e-9,
        )
        assert np.array_equal(m_z, a_z)
        assert m_d == pytest.approx(a_d)
        assert int(m_z[0]) == 3  # climbed the ridge to the peak

    def test_flat_landscape_terminates_and_calls_callback(self, whole_space_shard, monkeypatch):
        """A flat landscape: no move, the local-max callback fires once, the start ray is marked visited."""
        geom = FlatlandGeometry(whole_space_shard)
        monkeypatch.setattr(dlm, "evaluate_in_flatland", lambda z, **kw: (0.42, True))

        seen_max, visited = [], set()
        start = np.array([2, 2], dtype=np.int64)
        z_out, d_out = discrete_micro_climb(
            start, 0.42, geom=geom, eval_ctx=_ctx(whole_space_shard, geom),
            max_norm=35.0, traj_norm="l2", improve_threshold=1e-9,
            on_local_max=lambda z, dlt: seen_max.append((z, dlt)), visited=visited,
        )
        assert d_out == pytest.approx(0.42)
        assert np.array_equal(z_out, start)
        assert len(seen_max) == 1  # callback fires exactly once at the end
        assert primitive_ray_key(start, geom) in visited

    def test_phase_b_accepts_superior_ray_and_reclimbs(self, whole_space_shard, monkeypatch):
        """Phase A sits on a plateau; the resolution fan reveals a strictly better ray."""
        geom = FlatlandGeometry(whole_space_shard)
        better = np.array([5, 5], dtype=np.int64)

        def fake_eval(z, **kw):
            return (1.0, True) if np.array_equal(np.asarray(z), better) else (0.0, True)
        monkeypatch.setattr(dlm, "evaluate_in_flatland", fake_eval)

        # First fan surfaces `better`; after recentering, the fan finds nothing new.
        calls = {"n": 0}
        def fake_rays(z, g, max_norm, traj_norm, visited=None):
            calls["n"] += 1
            return [better] if calls["n"] == 1 else []
        monkeypatch.setattr(dlm, "resolution_probe_rays", fake_rays)

        z_out, d_out = discrete_micro_climb(
            np.array([1, 1], dtype=np.int64), 0.0,
            geom=geom, eval_ctx=_ctx(whole_space_shard, geom), max_norm=35.0,
            traj_norm="l2", improve_threshold=1e-9,
        )
        assert d_out == pytest.approx(1.0)
        assert np.array_equal(z_out, better)
        # One accept (recenter) + one empty fan that stops the loop.
        assert calls["n"] == 2

    def test_recenters_through_successive_improvers(self, whole_space_shard, monkeypatch):
        """The recenter loop is bounded by *improvement* (not a round count): it
        walks every successive improver the fan surfaces and stops on a dry fan."""
        geom = FlatlandGeometry(whole_space_shard)
        # Isolated peaks spaced by 2 so Phase-A ±1 climbs never bridge them; each
        # advance must come from a fresh fan.
        ladder = [np.array([2 * (k + 1), 0], dtype=np.int64) for k in range(4)]
        score = {tuple(v): float(i + 1) for i, v in enumerate(ladder)}

        def fake_eval(z, **kw):
            return score.get(tuple(np.asarray(z)), 0.0), True
        monkeypatch.setattr(dlm, "evaluate_in_flatland", fake_eval)

        rounds = {"n": 0}
        def fake_rays(z, g, max_norm, traj_norm, visited=None):
            i = rounds["n"]
            rounds["n"] += 1
            return [ladder[i]] if i < len(ladder) else []
        monkeypatch.setattr(dlm, "resolution_probe_rays", fake_rays)

        z_out, d_out = discrete_micro_climb(
            np.array([1, 1], dtype=np.int64), 0.0,
            geom=geom, eval_ctx=_ctx(whole_space_shard, geom), max_norm=1e9,
            traj_norm="l2", improve_threshold=1e-9,
        )
        # 4 improvers consumed + 1 empty fan that terminates the loop.
        assert rounds["n"] == 5
        assert d_out == pytest.approx(4.0)
        assert np.array_equal(z_out, ladder[-1])


# ---------------------------------------------------------------------------
# parallel_micro_climb — must equal sequential discrete_micro_climb per anchor
# ---------------------------------------------------------------------------

class TestParallelMicroClimbEquivalence:
    """The concurrent (batched-across-ties) climb is a pure scheduling change: for
    every anchor it must return exactly what running :func:`discrete_micro_climb`
    on that anchor alone (with its own fresh ``visited``) returns.  δ is a fixed
    function of the direction here, so the only thing the restructure changes is
    the order evaluations are dispatched — the refined result must be identical."""

    def _fake_eval(self):
        # A ridge in z[0] (peak at 7) with a gentle z[1] tilt (peak at 2): Phase A
        # climbs, Phase B probes finer rays.  Pure function of z ⇒ cache-independent.
        def fake_eval(z, **kw):
            z = np.asarray(z, dtype=float)
            return -abs(z[0] - 7.0) - 0.1 * abs(z[1] - 2.0), True
        return fake_eval

    def test_matches_sequential_per_anchor(self, whole_space_shard, monkeypatch):
        """Each anchor's concurrent result equals climbing it alone (fresh visited) — also for a single anchor."""
        geom = FlatlandGeometry(whole_space_shard)
        fake_eval = self._fake_eval()
        monkeypatch.setattr(dlm, "evaluate_in_flatland", fake_eval)
        ctx = _ctx(whole_space_shard, geom)
        kw = dict(geom=geom, eval_ctx=ctx, max_norm=35.0, traj_norm="l2",
                  improve_threshold=1e-9)

        starts = [np.array([1, 1]), np.array([3, 5]), np.array([9, 1]),
                  np.array([4, 8])]
        starts = [np.asarray(z, dtype=np.int64) for z in starts]

        # Sequential: each anchor climbed independently (fresh visited each).
        sequential = [
            dlm.discrete_micro_climb(z.copy(), fake_eval(z)[0], **kw) for z in starts
        ]

        # Concurrent: all anchors climbed in lockstep, one batch per round.
        anchors = [(z.copy(), fake_eval(z)[0]) for z in starts]
        concurrent = dlm.parallel_micro_climb(anchors, pool=None, **kw)

        assert len(concurrent) == len(sequential)
        for (pz, pd), (sz, sd) in zip(concurrent, sequential):
            assert tuple(int(v) for v in pz) == tuple(int(v) for v in sz)
            assert pd == pytest.approx(sd)
        (pz, pd), = dlm.parallel_micro_climb([anchors[0]], pool=None, **kw)
        assert tuple(int(v) for v in pz) == tuple(int(v) for v in sequential[0][0])


# ---------------------------------------------------------------------------
# R84 (micro-climb speed) item (4): climbs reaching the same ±1 local maximum share one Phase B
# ---------------------------------------------------------------------------

def _ray_landscape(freqs=((5, 1.0), (13, 0.3))):
    """
    A δ that depends only on the primitive ray (as the real evaluator does — it walks the GCD-reduced direction):
    a sum of cosines of the ray angle, with several local maxima, so Phase A climbs and Phase B finds finer improvers.
    :param freqs: ``(frequency, amplitude)`` terms.
    :return: ``z -> δ``.
    """
    def delta(z):
        z = np.asarray(z, dtype=float)
        theta = math.atan2(z[1], z[0])
        return float(sum(a * math.cos(f * theta) for f, a in freqs))
    return delta


class _CountingEval:
    """Fake ``evaluate_neighbours``: a pure function of the ray; counts candidates and Phase-B fan calls."""

    def __init__(self, delta):
        self.delta = delta
        self.candidates = 0

    def __call__(self, zs, ctx, pool=None):
        self.candidates += len(zs)
        return [(self.delta(z), True) for z in zs]


def _climb(anchors_z, geom, ctx, delta, monkeypatch, merge, max_norm=40.0):
    """Run :func:`parallel_micro_climb` with a counting evaluator; return (result, candidates, fan centers)."""
    ev = _CountingEval(delta)
    monkeypatch.setattr(dlm, "evaluate_neighbours", ev)
    fans = []
    real_rays = dlm.resolution_probe_rays

    def counting_rays(z, g, mn, tn, visited=None):
        fans.append(primitive_ray_key(z, g))
        return real_rays(z, g, mn, tn, visited)
    monkeypatch.setattr(dlm, "resolution_probe_rays", counting_rays)
    anchors = [(np.asarray(z, dtype=np.int64), delta(z)) for z in anchors_z]
    out = dlm.parallel_micro_climb(
        anchors, geom=geom, eval_ctx=ctx, max_norm=max_norm, traj_norm="l2",
        improve_threshold=1e-9, pool=None, merge_converged=merge,
    )
    monkeypatch.setattr(dlm, "resolution_probe_rays", real_rays)
    return out, ev.candidates, fans


def _as_tuples(result):
    return [(tuple(int(v) for v in z), d) for z, d in result]


class TestMergeConvergedClimbs:
    """Climbs whose Phase A ends on the same ±1 local maximum (same primitive ray) run Phase B once; the result
    equals the unmerged one for every anchor (user 2026-12-23: "merge ties that climb to the same local maximum, so
    the final probing step runs once for them")."""

    def test_shared_local_max_fanned_once(self, whole_space_shard, monkeypatch):
        """Three anchors next to the same ±1 maximum: unmerged, the maximum's fan is built three times; merged, once —
        with fewer evaluations and the same final (z, δ) for every anchor, each keeping its own peak vector."""
        geom = FlatlandGeometry(whole_space_shard)
        ctx = _ctx(whole_space_shard, geom)
        delta = _ray_landscape(((1, 1.0),))       # single peak at θ = 0: the ray (1, 0)
        # (3, ±1) climb to (3, 0); (6, 1) climbs to (6, 0) — the same ray (1, 0) as a different vector, which its
        # unmerged climb returns (the peak is final), so the merged one must return it too.
        anchors = [(3, 1), (3, -1), (6, 1)]
        plain, n_plain, fans_plain = _climb(anchors, geom, ctx, delta, monkeypatch, merge=False)
        merged, n_merged, fans_merged = _climb(anchors, geom, ctx, delta, monkeypatch, merge=True)
        assert _as_tuples(merged) == _as_tuples(plain)
        assert [z for z, _ in _as_tuples(merged)] == [(3, 0), (3, 0), (6, 0)]
        assert fans_plain.count((1, 0)) == 3
        assert fans_merged.count((1, 0)) == 1
        assert n_merged < n_plain

    @pytest.mark.parametrize("seed", range(6))
    def test_merged_equals_unmerged_on_multimodal_landscape(self, whole_space_shard, monkeypatch, seed):
        """Many random anchors on a landscape with several maxima and finer-resolution improvers (so climbs also
        meet after Phase-B recentering): per anchor the merged result is identical to the unmerged one, no center
        is fanned twice when merging, and merging never evaluates more candidates."""
        geom = FlatlandGeometry(whole_space_shard)
        ctx = _ctx(whole_space_shard, geom)
        rng = np.random.default_rng(seed)
        delta = _ray_landscape(((5, 1.0), (13, 0.3), (29, 0.05)))
        anchors = [tuple(int(v) for v in rng.integers(-9, 10, size=2)) for _ in range(25)]
        anchors = [a for a in anchors if a != (0, 0)]
        plain, n_plain, fans_plain = _climb(anchors, geom, ctx, delta, monkeypatch, merge=False)
        merged, n_merged, fans_merged = _climb(anchors, geom, ctx, delta, monkeypatch, merge=True)
        assert _as_tuples(merged) == _as_tuples(plain)
        assert len(fans_merged) == len(set(fans_merged))
        assert n_merged <= n_plain
        # Order independence: reversing the anchors reverses the results, nothing else.
        rev, _, _ = _climb(anchors[::-1], geom, ctx, delta, monkeypatch, merge=True)
        assert _as_tuples(rev) == _as_tuples(merged)[::-1]

    def test_no_merge_without_shared_maximum(self, whole_space_shard, monkeypatch):
        """Regression: climbs that never meet give exactly the pre-R84 result and evaluation count."""
        geom = FlatlandGeometry(whole_space_shard)
        ctx = _ctx(whole_space_shard, geom)
        delta = _ray_landscape(((4, 1.0),))       # maxima at θ = 0, ±π/2, π
        anchors = [(5, 1), (-1, 5)]               # climb to two different maxima
        plain, n_plain, fans_plain = _climb(anchors, geom, ctx, delta, monkeypatch, merge=False)
        merged, n_merged, fans_merged = _climb(anchors, geom, ctx, delta, monkeypatch, merge=True)
        assert _as_tuples(merged) == _as_tuples(plain)
        assert n_merged == n_plain and fans_merged == fans_plain

    def test_merge_is_default(self):
        """Merging is on by default (it never changes a result)."""
        import inspect
        sig = inspect.signature(dlm.parallel_micro_climb)
        assert sig.parameters["merge_converged"].default is True


# ---------------------------------------------------------------------------
# R84 (micro-climb speed) item (3): no ray is walked twice across the climbs of a shard
# ---------------------------------------------------------------------------

class TestNoDoubleWalks:
    """All climbs of a shard share one walk cache (``seen_trajectories`` + ``handler_cache``) and a batch walks a
    ray shared by several climbs once, so a ray is walked at most once however many climbs reach it."""

    @pytest.mark.parametrize("schedule", ["rounds", "async"])
    def test_each_trajectory_walked_once(self, whole_space_shard, monkeypatch, schedule):
        """Many overlapping climbs through the real batch evaluator (in-process pool, stubbed walk): every
        trajectory id is walked exactly once, although the climbs request many rays repeatedly."""
        from dreamer.search.methods.flatland import parallel_eval as pe
        from dreamer.utils.storage.dtos import TrajectoryDTO
        from dreamer.utils.storage.trajectory_attributes import tier1_config_fingerprint, walk_depth_for

        geom = FlatlandGeometry(whole_space_shard)
        delta = _ray_landscape(((5, 1.0), (13, 0.3)))
        walks = {}

        def fake_pool_walk(args):
            idx, direction, constant, *_ = args
            d = tuple(int(direction[s]) for s in whole_space_shard.cmf.matrices.keys())
            walks[d] = walks.get(d, 0) + 1
            dto = TrajectoryDTO(
                trajectory_id="t", cmf_id="c", shard_id="s", constant=constant.name,
                start_point=(), direction=(), identified=True, delta=delta(d),
                config_fingerprint=tier1_config_fingerprint(walk_depth_for(whole_space_shard.cmf, direction)),
            )
            return idx, ("MATRIX", constant.value_sympy, dto)

        class _Done:
            def __init__(self, value):
                self.value = value

            def ready(self):
                return True

            def get(self, timeout=None):
                return self.value

        class _DummyPool:
            def imap_unordered(self, fn, args, chunksize=1):
                return [fn(a) for a in args]

            def apply_async(self, fn, args):
                return _Done(fn(*args))

        monkeypatch.setattr(pe, "_pool_walk", fake_pool_walk)
        ctx = _ctx(whole_space_shard, geom)
        anchors = [(np.array(z, dtype=np.int64), delta(z)) for z in [(3, 1), (3, -1), (4, 1), (2, 1), (5, 2)]]
        for merge in (False, True):
            walks.clear()
            ctx["seen_trajectories"].clear()
            report = {}
            dlm.parallel_micro_climb(
                anchors, geom=geom, eval_ctx=ctx, max_norm=30.0, traj_norm="l2",
                improve_threshold=1e-9, pool=_DummyPool(), merge_converged=merge, schedule=schedule, report=report,
            )
            assert report["schedule"] == schedule
            assert walks and max(walks.values()) == 1
            assert report["evaluations"] > len(walks)       # rays were requested repeatedly, walked once
