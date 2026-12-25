"""
Tests for SimulatedAnnealingSearch (method + module).

Coverage:
  - Seed selection: ascending L2 norm, first identifier, NoInitialIdentification; the seed
    queue (stored rows best first, then the reservoir; used rays never reseeded)
  - Cooling schedule: linear and log
  - Metropolis: an improvement is always accepted; the stopping rules (Tmin, total steps,
    consecutive failed reseeds)
  - Reseed after max_doublings, with the tabu list cleared
  - SimulatedAnnealingMod orchestration + NoInitialIdentification caught

SA draws from its own seeded RNG (``_rng_py``): tests that need "never accept a worse
move" set ``ANNEAL_T0`` ≈ 0 instead of patching ``random.random``.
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
from dreamer.configs import config
from dreamer.configs.search import LEGACY_ANNEAL_SETTINGS
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.search.methods.annealing.annealing_scan import (
    SimulatedAnnealingSearch,
    NoInitialIdentification,
    _get_temp,
)

search_config = config.search


def _legacy_schedule(monkeypatch):
    """These tests pin the legacy schedule (log cooling on accepted moves, doubling, no kicks): they test its
    rules (ANNEAL_T0 ≈ 0 = never accept a worse move, ANNEAL_MAX_ITERS, ANNEAL_TMIN).  The 'target' schedule is
    tested in test_anneal_target_schedule.py."""
    for knob, value in LEGACY_ANNEAL_SETTINGS.items():
        monkeypatch.setattr(config.search, knob, value, raising=False)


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


# ---------------------------------------------------------------------------
# 1. Cooling schedule
# ---------------------------------------------------------------------------

def test_cooling_schedules():
    """Linear T0/(k+1) and log T0/log(k+1) temperatures, both strictly decreasing in the accepted-move count k."""
    assert _get_temp(2.0, 3, "linear") == pytest.approx(2.0 / 4)
    assert _get_temp(2.0, 3, "log") == pytest.approx(2.0 / math.log(3 + 1))
    for schedule in ("linear", "log"):
        temps = [_get_temp(5.0, k, schedule) for k in range(1, 10)]
        assert all(a > b for a, b in zip(temps, temps[1:])), schedule


# ---------------------------------------------------------------------------
# 2. Seed selection
# ---------------------------------------------------------------------------

class TestSASeedSelection:
    def _make_method(self, shard):
        return SimulatedAnnealingSearch(shard, e, use_LIReC=False)

    def test_picks_shortest_identifier_or_raises(self, whole_space_shard, symbols, monkeypatch):
        """The seed is the shortest (L2) reservoir ray that identifies; none identifying raises NoInitialIdentification."""
        from dreamer.extraction.samplers import ShardSamplingOrchestrator
        import dreamer.search.methods.annealing.annealing_scan as ann

        method = self._make_method(whole_space_shard)
        far = Position({symbols[0]: sp.Integer(5), symbols[1]: sp.Integer(0)})
        near = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(0)})
        monkeypatch.setattr(ShardSamplingOrchestrator, "sample_trajectories", lambda self, n: {far, near})
        evaluated = []

        def fake_eval(z, **kw):
            evaluated.append(np.asarray(z).copy())
            return 1.0, True

        monkeypatch.setattr(ann, "evaluate_in_flatland", fake_eval)
        geom = FlatlandGeometry(whole_space_shard)
        ctx = dict(
            geom=geom, shard=whole_space_shard,
            start=whole_space_shard.get_interior_point(),
            constant=e, cmf_id="", shard_id="sid", shard_encoding_str="",
            sink=lambda x: None, seen_trajectories={}, handler_cache={},
        )
        seed = method._select_seed(geom, ctx, "sid", e, max_traj_len=1_000.0, traj_norm_name="linf")
        assert list(evaluated[0]) == [1, 0]
        assert list(seed) == [1, 0]

        method = self._make_method(whole_space_shard)
        monkeypatch.setattr(ann, "evaluate_in_flatland", lambda z, **kw: (-1.0, False))
        ctx["seen_trajectories"] = {}
        with pytest.raises(NoInitialIdentification):
            method._select_seed(geom, ctx, "sid", e, max_traj_len=1_000.0, traj_norm_name="linf")


class TestSASeedQueue:
    """Seeds come from stored identified rows (best first), then the reservoir;
    rays already used as a seed or accepted position are never reused."""

    @pytest.fixture
    def setup(self, whole_space_shard, symbols, monkeypatch):
        import dreamer.search.methods.annealing.annealing_scan as ann
        from dreamer.extraction.samplers import ShardSamplingOrchestrator

        method = SimulatedAnnealingSearch(whole_space_shard, e, use_LIReC=False)
        geom = FlatlandGeometry(whole_space_shard)
        start = whole_space_shard.get_interior_point()
        ctx = dict(
            geom=geom, shard=whole_space_shard, start=start,
            constant=e, cmf_id="", shard_id="sid", shard_encoding_str="",
            sink=lambda x: None, seen_trajectories={}, handler_cache={},
        )
        reservoir = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(0)})
        monkeypatch.setattr(ShardSamplingOrchestrator, "sample_trajectories",
                            lambda self, n: {reservoir})
        monkeypatch.setattr(ann, "evaluate_in_flatland", lambda z, **kw: (1.0, True))
        start_t = [int(start[s]) for s in geom.symbols]

        def store(direction, delta, identified=True, start_point=None):
            """Add a stored row for *direction* to the context's seen cache."""
            z = np.array(direction, dtype=np.int64)
            tid = method._ray_id(z, ctx)
            ctx["seen_trajectories"][tid] = {e.name: {
                "direction": list(direction), "start_point": start_point or start_t,
                "delta": delta, "identified": identified,
            }}
            return tid

        return method, geom, ctx, store

    def _select(self, method, geom, ctx):
        return list(method._select_seed(geom, ctx, "sid", e, max_traj_len=1_000.0, traj_norm_name="linf"))

    def test_stored_rows_queued_best_first_and_filtered(self, setup):
        """Stored identified rows of this start point are queued best first; unidentified, non-finite and other-start
        rows are not."""
        method, geom, ctx, store = setup
        store([0, 1], 0.2)
        store([1, 1], 0.5)
        store([2, 1], 0.9, identified=False)       # not identified → excluded
        store([1, 2], float("-inf"))               # non-finite score → excluded
        store([3, 1], 0.7, start_point=[9, 9])     # other start point → excluded
        queue = method._stored_seed_candidates(geom, ctx, e)
        assert [list(z) for z in queue] == [[1, 1], [0, 1]]

    def test_reseed_moves_to_next_unused_then_reservoir(self, setup):
        """Each reseed takes the next unused stored row, then the reservoir, then raises when all are used."""
        method, geom, ctx, store = setup
        store([0, 1], 0.2)
        store([1, 1], 0.5)
        method._seed_queue = method._stored_seed_candidates(geom, ctx, e)
        assert self._select(method, geom, ctx) == [1, 1]   # best stored row
        assert self._select(method, geom, ctx) == [0, 1]   # reseed: next stored row
        assert self._select(method, geom, ctx) == [1, 0]   # then the reservoir
        with pytest.raises(NoInitialIdentification):        # all used up
            self._select(method, geom, ctx)

    def test_used_rays_are_not_reseeded(self, setup):
        """A ray SA already explored, or a scaled copy of a used ray, is never a new seed."""
        method, geom, ctx, store = setup
        store([0, 1], 0.2)
        store([1, 1], 0.5)
        method._seed_queue = method._stored_seed_candidates(geom, ctx, e)
        method._used_rays.add(method._ray_id(np.array([1, 1]), ctx))  # explored by SA
        assert self._select(method, geom, ctx) == [0, 1]

        method._used_rays.add(method._ray_id(np.array([1, 0]), ctx))
        method._seed_queue = [np.array([2, 0]), np.array([0, 2]), np.array([1, 2])]
        method._reservoir_queued = True
        assert self._select(method, geom, ctx) == [1, 2]

    def test_rational_start_points_match_exactly(self, setup, symbols):
        """Shifted CMFs have rational start points, stored as strings ('1/2').  The seed
        queue must compare them exactly — not crash on int('1/2'), and not truncate
        1/2 to 0 (which would match rows of a different start point)."""
        method, geom, ctx, store = setup
        ctx["start"] = Position({symbols[0]: sp.Rational(1, 2), symbols[1]: sp.Rational(3, 2)})
        store([0, 1], 0.2, start_point=["1/2", "3/2"])     # this start, as JSON stores it
        store([1, 1], 0.5, start_point=[0, 1])             # the truncated start: another point
        queue = method._stored_seed_candidates(geom, ctx, e)
        assert [list(z) for z in queue] == [[0, 1]]


# ---------------------------------------------------------------------------
# 3. Metropolis acceptance
# ---------------------------------------------------------------------------

class TestMetropolis:
    def test_always_accepts_improvement(self, whole_space_shard, monkeypatch):
        """When new_delta >= cur_delta the move must be accepted."""
        _legacy_schedule(monkeypatch)
        method = SimulatedAnnealingSearch(whole_space_shard, e, use_LIReC=False)
        positions_visited = []

        import dreamer.search.methods.annealing.annealing_scan as ann
        from dreamer.extraction.samplers import ShardSamplingOrchestrator

        # Seed at [1,0] with delta=0.1.
        call_count = [0]

        def fake_eval(z, **kw):
            call_count[0] += 1
            z = np.asarray(z)
            positions_visited.append(z.copy())
            # [1,0] → 0.1; [2,0] → 0.5 (improvement); everything else → 0.0
            if list(z) == [1, 0]:
                return 0.1, True
            if list(z) == [2, 0]:
                return 0.5, True
            return 0.0, True

        monkeypatch.setattr(ann, "evaluate_in_flatland", fake_eval)
        monkeypatch.setattr(
            ShardSamplingOrchestrator,
            "sample_trajectories",
            lambda self, n: {Position({s: sp.Integer(1) if i == 0 else sp.Integer(0)
                                       for i, s in enumerate(whole_space_shard.symbols)})},
        )
        monkeypatch.setattr(config.search, "ANNEAL_MAX_ITERS", 3, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_TMIN", 0.0, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_MAX_DOUBLINGS", 5, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_MAX_TOTAL_STEPS", 10_000, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_MAX_RESEEDS", 100, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_TABU_SIZE", 100, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_RESERVOIR_SIZE", 1, raising=False)
        monkeypatch.setattr(config.search, "SEARCH_MAX_TRAJ_LEN", 1_000.0, raising=False)
        monkeypatch.setattr(config.search, "SEARCH_TRAJ_NORM", "linf", raising=False)

        method.run(
            constant=e,
            cmf_id="",
            shard_id="test",
            shard_encoding_str="",
            sink=lambda x: None,
            seen_trajectories={},
        )
        # [2,0] must appear in visited positions (improvement accepted).
        assert any(list(p) == [2, 0] for p in positions_visited)


# ---------------------------------------------------------------------------
# 6. Stopping conditions
# ---------------------------------------------------------------------------

class TestSAStoppingConditions:
    def _common_patches(self, monkeypatch, whole_space_shard):
        _legacy_schedule(monkeypatch)
        import dreamer.search.methods.annealing.annealing_scan as ann
        from dreamer.extraction.samplers import ShardSamplingOrchestrator

        call_count = [0]

        def fake_eval(z, **kw):
            z = np.asarray(z)
            call_count[0] += 1
            # Seed [1,0] identifies; neighbours have higher delta so they're accepted.
            if list(z[:2]) == [1, 0]: return 0.1, True
            return 0.5, True

        monkeypatch.setattr(ann, "evaluate_in_flatland", fake_eval)
        monkeypatch.setattr(
            ShardSamplingOrchestrator, "sample_trajectories",
            lambda self, n: {Position({s: sp.Integer(1) if i == 0 else sp.Integer(0)
                                       for i, s in enumerate(whole_space_shard.symbols)})},
        )
        # New shared config knobs — set to non-restrictive values so they don't
        # interfere with stopping-condition tests.
        monkeypatch.setattr(config.search, "ANNEAL_MAX_RESEEDS", 100, raising=False)
        monkeypatch.setattr(config.search, "SEARCH_MAX_TRAJ_LEN", 1_000.0, raising=False)
        monkeypatch.setattr(config.search, "SEARCH_TRAJ_NORM", "linf", raising=False)
        return call_count

    def test_stops_when_T_drops_below_Tmin(self, whole_space_shard, monkeypatch):
        """Loop must stop when T falls below ANNEAL_TMIN.

        Set Tmin very high (0.9) so T drops below it after just 1-2 accepted moves.
        With T0=1.0, linear schedule, T after k=1 accepted: T0/2 = 0.5 < 0.9 → stop.
        """
        call_count = self._common_patches(monkeypatch, whole_space_shard)
        method = SimulatedAnnealingSearch(whole_space_shard, e, use_LIReC=False)
        monkeypatch.setattr(config.search, "ANNEAL_T0", 1.0, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_TMIN", 0.49, raising=False)  # T0/2=0.5 > 0.49
        monkeypatch.setattr(config.search, "ANNEAL_SCHEDULE", "linear", raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_MAX_ITERS", 1000, raising=False)  # no iter limit
        monkeypatch.setattr(config.search, "ANNEAL_MAX_DOUBLINGS", 10, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_MAX_TOTAL_STEPS", 10_000, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_TABU_SIZE", 100, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_RESERVOIR_SIZE", 1, raising=False)

        method.run(constant=e, cmf_id="", shard_id="t", shard_encoding_str="",
                   sink=lambda x: None, seen_trajectories={})

        # T after 1 accepted = T0/(1+1) = 0.5 > ANNEAL_TMIN (0.49) → continues.
        # T after 2 accepted = T0/(2+1) = 0.333 < ANNEAL_TMIN (0.49) → stops.
        # So the run should stop very quickly (< 10 accepted moves total).
        # call_count: 1 seed + 1 initial + neighbours per step; just check it terminated.
        assert call_count[0] < 50, (
            f"Run didn't stop on Tmin: {call_count[0]} eval calls (expected < 50)"
        )


# ---------------------------------------------------------------------------
# 7. Total-steps ceiling and tabu-clear-on-reseed
# ---------------------------------------------------------------------------

class TestSAStallFixes:
    def test_total_steps_ceiling_fires(self, whole_space_shard, monkeypatch):
        """ANNEAL_MAX_TOTAL_STEPS must break the loop before it runs forever.

        Scenario: all neighbours always have lower delta and T0 ≈ 0, so
        Metropolis never accepts → iter_left stays at max_iters. Without
        the ceiling the loop would run indefinitely; with it, it must stop.
        """
        _legacy_schedule(monkeypatch)
        import dreamer.search.methods.annealing.annealing_scan as ann
        from dreamer.extraction.samplers import ShardSamplingOrchestrator

        method = SimulatedAnnealingSearch(whole_space_shard, e, use_LIReC=False)
        call_count = [0]

        def fake_eval(z, **kw):
            call_count[0] += 1
            z = np.asarray(z)
            if list(z[:2]) == [1, 0]: return 0.9, True
            return 0.0, True  # neighbours always worse → rejections

        monkeypatch.setattr(ann, "evaluate_in_flatland", fake_eval)
        monkeypatch.setattr(
            ShardSamplingOrchestrator, "sample_trajectories",
            lambda self, n: {Position({s: sp.Integer(1) if i == 0 else sp.Integer(0)
                                       for i, s in enumerate(whole_space_shard.symbols)})},
        )
        # T0 = 1e-12: a worse move is never accepted (SA draws from its own seeded RNG, so patching
        # ``random.random`` would not do this).
        monkeypatch.setattr(config.search, "ANNEAL_T0", 1e-12, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_TMIN", 0.0, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_MAX_ITERS", 1_000, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_MAX_TOTAL_STEPS", 50, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_MAX_DOUBLINGS", 100, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_MAX_RESEEDS", 100, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_TABU_SIZE", 100, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_RESERVOIR_SIZE", 1, raising=False)
        monkeypatch.setattr(config.search, "SEARCH_MAX_TRAJ_LEN", 1_000.0, raising=False)
        monkeypatch.setattr(config.search, "SEARCH_TRAJ_NORM", "linf", raising=False)

        method.run(constant=e, cmf_id="", shard_id="t", shard_encoding_str="",
                   sink=lambda x: None, seen_trajectories={})
        # The ceiling is 50 total steps. iter_left never decrements (no accepts).
        # The loop must have exited via the ceiling, not hung forever.
        # Each step evaluates ~4 neighbours; total evals ≤ 50*4+2 = 202.
        assert call_count[0] <= 250, (
            f"Loop ran {call_count[0]} evals; ceiling should have stopped it sooner."
        )

    def test_tabu_cleared_on_reseed(self, whole_space_shard, monkeypatch):
        """After a reseed the old region's tabu is gone: the new seed's neighbour (1,0), the first seed and so in
        the old tabu, is evaluated again (63919f1: stale tabu blocked the reseeded neighbourhood)."""
        _legacy_schedule(monkeypatch)
        import dreamer.search.methods.annealing.annealing_scan as ann
        from dreamer.extraction.samplers import ShardSamplingOrchestrator

        evaluated, reseeds = [], []

        def fake_eval(z, **kw):
            z = tuple(int(v) for v in np.asarray(z)[:2])
            evaluated.append(z)
            return {(1, 0): 0.5, (1, 1): 0.4}.get(z, 0.0), True   # every move from (1,0) is worse

        monkeypatch.setattr(ann, "evaluate_in_flatland", fake_eval)
        symbols = whole_space_shard.symbols
        monkeypatch.setattr(
            ShardSamplingOrchestrator, "sample_trajectories",
            lambda self, n: [Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(0)}),
                             Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})],
        )
        real_try_reseed = SimulatedAnnealingSearch._try_reseed

        def recording_reseed(self_, *a, **k):
            fresh = real_try_reseed(self_, *a, **k)
            if fresh is not None:
                reseeds.append((len(evaluated), tuple(int(v) for v in fresh[:2])))
            return fresh

        monkeypatch.setattr(SimulatedAnnealingSearch, "_try_reseed", recording_reseed)
        # T0 = 1e-12: a worse move is never accepted (exp(-Δ/T) = 0), so rejections drive doubling and the reseed.
        for knob, value in (("ANNEAL_T0", 1e-12), ("ANNEAL_TMIN", 0.0), ("ANNEAL_MAX_ITERS", 500),
                            ("ANNEAL_MAX_TOTAL_STEPS", 12), ("ANNEAL_MAX_DOUBLINGS", 2),
                            ("ANNEAL_MAX_RESEEDS", 20), ("ANNEAL_TABU_SIZE", 200),
                            ("ANNEAL_RESERVOIR_SIZE", 2), ("SEARCH_MAX_TRAJ_LEN", 1_000.0),
                            ("SEARCH_TRAJ_NORM", "linf")):
            monkeypatch.setattr(config.search, knob, value, raising=False)

        SimulatedAnnealingSearch(whole_space_shard, e, use_LIReC=False).run(
            constant=e, cmf_id="", shard_id="t", shard_encoding_str="",
            sink=lambda x: None, seen_trajectories={})

        assert reseeds and reseeds[0][1] == (1, 1), f"expected a reseed to (1, 1), got {reseeds}"
        after = evaluated[reseeds[0][0]:]
        assert (1, 0) in after, "the old seed (in the old tabu) was not re-evaluated — tabu not cleared on reseed"


# ---------------------------------------------------------------------------
# 8. Seed filtering and reseed cap
# ---------------------------------------------------------------------------

class TestSeedFilter:
    def test_seed_with_no_valid_neighbours_is_skipped(self, whole_space_shard, monkeypatch):
        """_select_seed must skip a trajectory whose entire neighbourhood is outside
        the traj-len cap; only seeds with at least one reachable neighbour are accepted.

        If this filter is missing the algorithm immediately enters the stall cycle
        (no neighbours → double → reseed → repeat → 12-hour hang).
        """
        import dreamer.search.methods.annealing.annealing_scan as ann
        from dreamer.extraction.samplers import ShardSamplingOrchestrator

        method = SimulatedAnnealingSearch(whole_space_shard, e, use_LIReC=False)
        geom = FlatlandGeometry(whole_space_shard)

        evaluated = []

        def fake_eval(z, **kw):
            evaluated.append(np.asarray(z).copy())
            return 1.0, True  # every seed identifies

        monkeypatch.setattr(ann, "evaluate_in_flatland", fake_eval)
        monkeypatch.setattr(
            ShardSamplingOrchestrator, "sample_trajectories",
            lambda self, n: {Position({s: sp.Integer(1) if i == 0 else sp.Integer(0)
                                       for i, s in enumerate(whole_space_shard.symbols)})},
        )

        ctx = dict(
            geom=geom, shard=whole_space_shard,
            start=whole_space_shard.get_interior_point(),
            constant=e, cmf_id="", shard_id="sid", shard_encoding_str="",
            sink=lambda x: None, seen_trajectories={}, handler_cache={},
        )

        # With cap = 0.0, no real-space direction has norm ≤ 0 → all neighbours filtered
        # → the seed should be skipped → NoInitialIdentification.
        with pytest.raises(NoInitialIdentification):
            method._select_seed(geom, ctx, "sid", e, max_traj_len=0.0, traj_norm_name="linf")

        # Confirm evaluate_in_flatland was never called (seed rejected before eval).
        assert evaluated == [], "Seed was evaluated despite having no valid neighbours."

    def test_consecutive_reseed_failures_stop_run(self, whole_space_shard, monkeypatch):
        """After ANNEAL_MAX_RESEEDS consecutive failed reseeds, the run must terminate
        cleanly instead of looping forever calling the expensive PT sampler.
        """
        _legacy_schedule(monkeypatch)
        import dreamer.search.methods.annealing.annealing_scan as ann
        from dreamer.extraction.samplers import ShardSamplingOrchestrator

        reseed_calls = [0]

        # Seed [1,0] identifies (so run starts), but fake_eval returns delta 0.5 for it.
        def fake_eval(z, **kw):
            z = np.asarray(z)
            if list(z[:2]) == [1, 0]:
                return 0.5, True
            return 0.0, True

        monkeypatch.setattr(ann, "evaluate_in_flatland", fake_eval)
        monkeypatch.setattr(
            ShardSamplingOrchestrator, "sample_trajectories",
            lambda self, n: {Position({s: sp.Integer(1) if i == 0 else sp.Integer(0)
                                       for i, s in enumerate(whole_space_shard.symbols)})},
        )


        # Patch _try_reseed to always return None (simulates no valid seed found).

        def always_fail_reseed(self_, geom, eval_ctx, shard_id, constant, max_traj_len, traj_norm_name):
            reseed_calls[0] += 1
            return None

        monkeypatch.setattr(SimulatedAnnealingSearch, "_try_reseed", always_fail_reseed)

        monkeypatch.setattr(config.search, "ANNEAL_T0", 1e-12, raising=False)  # never accept a worse move
        monkeypatch.setattr(config.search, "ANNEAL_TMIN", 0.0, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_MAX_ITERS", 1_000, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_MAX_TOTAL_STEPS", 100_000, raising=False)  # high: reseed cap fires first
        monkeypatch.setattr(config.search, "ANNEAL_MAX_DOUBLINGS", 2, raising=False)  # reseed every 2 rejections
        monkeypatch.setattr(config.search, "ANNEAL_MAX_RESEEDS", 3, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_TABU_SIZE", 200, raising=False)
        monkeypatch.setattr(config.search, "ANNEAL_RESERVOIR_SIZE", 1, raising=False)
        monkeypatch.setattr(config.search, "SEARCH_MAX_TRAJ_LEN", 1_000.0, raising=False)
        monkeypatch.setattr(config.search, "SEARCH_TRAJ_NORM", "linf", raising=False)

        method = SimulatedAnnealingSearch(whole_space_shard, e, use_LIReC=False)
        # Must complete without hanging.
        method.run(constant=e, cmf_id="", shard_id="t", shard_encoding_str="",
                   sink=lambda x: None, seen_trajectories={})

        # _try_reseed must have been called exactly max_reseeds consecutive times.
        assert reseed_calls[0] == 3, (
            f"_try_reseed called {reseed_calls[0]} times; should have stopped at 3 consecutive failures."
        )


# ---------------------------------------------------------------------------
# 9. Module: orchestration + NoInitialIdentification caught
# ---------------------------------------------------------------------------

class TestSimulatedAnnealingMod:
    def test_runs_once_per_identified_constant_and_catches_error(
        self, simple_shard, monkeypatch, tmp_path
    ):
        """Each identified constant of a shard is searched once; a method error (no seed / stall) is caught and the
        others still run; no searchables is a no-op."""
        from dreamer.search.searchers.annealing_mod import SimulatedAnnealingMod
        from dreamer.search.searchers import annealing_mod as mod_module
        from dreamer.configs.system import sys_config
        from dreamer import pi

        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path), raising=False)
        monkeypatch.setattr(sys_config, "NUM_BACKGROUND_WORKERS", 0, raising=False)
        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", (), raising=False)

        run_calls = []

        def fake_run(self_, *, constant, cmf_id, shard_id, shard_encoding_str,
                     sink, seen_trajectories, handler_cache=None,
                     geom=None, start=None, pool=None, stats=None,
                     seed_trajectories=None):
            run_calls.append(constant)
            if constant.name == "pi":
                raise NoInitialIdentification(shard_id, constant)

        monkeypatch.setattr(mod_module.SimulatedAnnealingSearch, "run", fake_run)

        # e succeeds, pi raises NoInitialIdentification.
        priorities = {e: [simple_shard], pi: [simple_shard]}
        searcher = SimulatedAnnealingMod(priorities, use_LIReC=False)
        searcher.execute()

        names = sorted(c.name for c in run_calls)
        assert names == ["e", "pi"]  # both attempted; pi's error swallowed
        SimulatedAnnealingMod({}, use_LIReC=False).execute()  # no searchables: a no-op, no error

    def test_concurrent_seed_prefix_is_measured_after_the_torn_line_is_cut(self, simple_shard, monkeypatch,
                                                                              tmp_path):
        """A concurrent run measures each shard's seed prefix (``seed_upto``) after cutting a torn last line, so a
        retried attempt seeds only from the rows before the first attempt (R102 #15; before, the prefix also covered
        the first attempt's rows written in the torn line's place)."""
        from dreamer.search.searchers import annealing_mod as mod_module
        from dreamer.search.searchers.shard_concurrency import ShardPlan
        from dreamer.configs.system import sys_config
        from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids

        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path), raising=False)
        sid = derive_cmf_and_shard_ids(simple_shard)[1]
        row = '{"trajectory_id": "old", "constant": "e", "delta": 0.1}\n'
        (tmp_path / f"{sid}.jsonl").write_text(row + '{"trajectory_id": "torn", "con')
        monkeypatch.setattr(mod_module, "plan_shards", lambda *a, **k: ShardPlan(2, 1, None))
        jobs = []
        monkeypatch.setattr(mod_module, "run_shards",
                            lambda task, js, plan, **kw: jobs.extend(js) or {s: "ok" for s, _ in js})
        mod_module.SimulatedAnnealingMod({e: [simple_shard]}, use_LIReC=False).execute()
        assert len(jobs) == 1 and jobs[0][1][3] == len(row.encode())
        assert (tmp_path / f"{sid}.jsonl").read_text() == row

    def test_geometry_built_once_per_shard(self, simple_shard, monkeypatch, tmp_path):
        """FlatlandGeometry (LLL/BKZ) is constructed once per shard and reused
        across the shard's identified constants."""
        from dreamer.search.searchers.annealing_mod import SimulatedAnnealingMod
        from dreamer.search.searchers import annealing_mod as mod_module
        from dreamer.configs.system import sys_config
        from dreamer import pi

        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path), raising=False)
        monkeypatch.setattr(sys_config, "NUM_BACKGROUND_WORKERS", 0, raising=False)
        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", (), raising=False)
        # Serial (no pool) so the test spawns no subprocesses.
        monkeypatch.setattr(config.search, "ANNEAL_NUM_EVAL_WORKERS", 0, raising=False)

        construct_count = [0]
        real_geom = mod_module.FlatlandGeometry

        def counting_geom(shard):
            construct_count[0] += 1
            return real_geom(shard)

        monkeypatch.setattr(mod_module, "FlatlandGeometry", counting_geom)

        received = []

        def fake_run(self_, *, constant, cmf_id, shard_id, shard_encoding_str,
                     sink, seen_trajectories, handler_cache=None,
                     geom=None, start=None, pool=None, stats=None,
                     seed_trajectories=None):
            received.append(geom)

        monkeypatch.setattr(mod_module.SimulatedAnnealingSearch, "run", fake_run)

        priorities = {e: [simple_shard], pi: [simple_shard]}
        SimulatedAnnealingMod(priorities, use_LIReC=False).execute()

        assert construct_count[0] == 1
        assert len(received) == 2 and received[0] is received[1] is not None


def test_doubled_direction_maps_exactly_to_real_space(whole_space_shard):
    """SA doubles a stuck direction up to ANNEAL_MAX_DOUBLINGS (50) times; Z_reduced @ z then needs more than 64
    bits on a shard with a large basis.  The map must stay exact: the doubled direction is the same real ray, with the
    same length, as the undoubled one (BEHAVIOR_BUGS #12; int64 used to wrap silently)."""
    geom = FlatlandGeometry(whole_space_shard)
    geom.Z_reduced = np.array([[10**6, 3], [10**6 - 1, 7]], dtype=np.int64)     # a large conditioned basis
    geom.d_flat = 2
    z = np.array([5, -2], dtype=np.int64)
    doubled = z * 2 ** 50
    for norm in ("linf", "l1", "l2"):
        assert geom.traj_norm(doubled, norm) == geom.traj_norm(z, norm)
    assert list(geom.traj_norm_many(np.array([z, doubled]), "l2")) == [geom.traj_norm(z, "l2")] * 2
    assert geom.to_real_primitive(doubled) == geom.to_real_primitive(z)
    assert [int(v) for v in geom.to_real(doubled).values()] == [2 ** 50 * (5 * 10**6 - 6), 2 ** 50 * (5 * 10**6 - 19)]
