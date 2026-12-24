"""
Tests for the measured-Δδ ('target') simulated-annealing schedule (R87).

Coverage:
  - Temperature: ``T = median|Δδ| of the last worsening best-neighbour moves / ln(1/p)``, with ``p`` falling
    geometrically from ``ANNEAL_P0`` to ``ANNEAL_P_END`` over the walk budget; ``ANNEAL_T0`` before any worsening move
  - Resolution step on a stuck direction: ``m·p -> (m+1)·p`` ('next') or ``2·m·p`` ('double')
  - Stop on the new-walk budget (distinct rays evaluated); ``ANNEAL_TMIN`` does not stop a 'target' run
  - Kicks: a stuck run restarts near its best point (``ANNEAL_KICKS`` times) before it reseeds; reproducible
  - Defaults and the legacy settings (``LEGACY_ANNEAL_SETTINGS`` restores the old schedule)
  - Look-ahead predicts the same resolution step as the loop

Tests use ``whole_space_shard`` (pFq(1,1), 2-D, no hyperplanes) and a fake ``evaluate_in_flatland``.
"""

import math

import numpy as np
import pytest
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

import dreamer.search.methods.annealing.annealing_scan as ann
from dreamer import e
from dreamer.configs import config
from dreamer.configs.search import LEGACY_ANNEAL_SETTINGS
from dreamer.extraction.samplers import ShardSamplingOrchestrator
from dreamer.extraction.shard import Shard
from dreamer.search.methods.annealing.annealing_scan import (
    SimulatedAnnealingSearch,
    _next_step_groups,
    _scale_up,
    _target_temp,
)
from dreamer.search.methods.flatland.geometry import FlatlandGeometry

search_config = config.search


@pytest.fixture
def whole_space_shard():
    cmf = rt_pFq(1, 1, sp.Integer(1))
    symbols = list(cmf.matrices.keys())
    return Shard(cmf, e, [], [], Position({s: sp.Integer(0) for s in symbols}))


def _configure(monkeypatch, **knobs):
    """Set search knobs for one test (non-restrictive caps unless overridden)."""
    base = dict(ANNEAL_MAX_TOTAL_STEPS=10_000, ANNEAL_MAX_RESEEDS=100, ANNEAL_TABU_SIZE=70,
                ANNEAL_RESERVOIR_SIZE=1, SEARCH_MAX_TRAJ_LEN=1_000.0, SEARCH_TRAJ_NORM="linf",
                ANNEAL_LOOKAHEAD="off")
    base.update(knobs)
    for k, v in base.items():
        monkeypatch.setattr(search_config, k, v, raising=False)


def _reservoir(monkeypatch, shard, *vectors):
    """The sampler returns these flatland/real vectors (whole-space shard: flatland = real)."""
    symbols = shard.symbols
    monkeypatch.setattr(ShardSamplingOrchestrator, "sample_trajectories",
                        lambda self, n: [Position({symbols[0]: sp.Integer(a), symbols[1]: sp.Integer(b)})
                                         for a, b in vectors])


def _run(shard):
    method = SimulatedAnnealingSearch(shard, e, use_LIReC=False)
    method.run(constant=e, cmf_id="", shard_id="t", shard_encoding_str="", sink=lambda x: None,
               seen_trajectories={})
    return method


def _primitive(z):
    z = [int(v) for v in np.asarray(z)[:2]]
    g = math.gcd(*z) or 1
    return tuple(v // g for v in z)


# ---------------------------------------------------------------------------
# 1. Temperature and resolution step (pure functions)
# ---------------------------------------------------------------------------

class TestTargetTemperature:
    def test_T0_before_any_worsening_move(self):
        """No worsening move seen yet: the temperature is ANNEAL_T0."""
        assert _target_temp([], walks=0, budget=100, p0=0.5, p_end=0.01, window=100, T0=1.0) == 1.0

    def test_median_over_log_of_target_acceptance(self):
        """T = median|Δδ| / ln(1/p): a typical worsening move is accepted with probability p (p0 at the start)."""
        T = _target_temp([0.1, 0.3, 0.2], walks=0, budget=100, p0=0.5, p_end=0.01, window=100, T0=1.0)
        assert T == pytest.approx(0.2 / math.log(2.0))
        assert math.exp(-0.2 / T) == pytest.approx(0.5)

    def test_acceptance_falls_geometrically_over_the_walk_budget(self):
        """p = p0 (p_end/p0)^(walks/budget): halfway it is the geometric mean, at and past the budget p_end."""
        down = [0.2]
        for walks, p in ((50, math.sqrt(0.5 * 0.01)), (100, 0.01), (250, 0.01)):
            T = _target_temp(down, walks=walks, budget=100, p0=0.5, p_end=0.01, window=100, T0=1.0)
            assert math.exp(-0.2 / T) == pytest.approx(p)

    def test_power_keeps_it_hot_longer(self):
        """With power k, p = p0 (p_end/p0)^((walks/budget)^k): the same ends, hotter in between (two-phase)."""
        down = [0.2]
        for walks, p in ((0, 0.9), (50, 0.9 * (0.01 / 0.9) ** (0.5 ** 4)), (100, 0.01)):
            T = _target_temp(down, walks=walks, budget=100, p0=0.9, p_end=0.01, window=100, T0=1.0, power=4)
            assert math.exp(-0.2 / T) == pytest.approx(p)

    def test_window_uses_the_last_moves_only(self):
        """Only the last *window* worsening moves count: the scale follows the current region and resolution."""
        T = _target_temp([5.0, 5.0, 5.0, 0.1, 0.1], walks=0, budget=100, p0=0.5, p_end=0.01, window=2, T0=1.0)
        assert T == pytest.approx(0.1 / math.log(2.0))


class TestScaleUp:
    def test_next_visits_every_resolution(self):
        """'next': m·p -> (m+1)·p, p the primitive vector — resolutions 1, 2, 3, 4 … (not only powers of 2)."""
        z = np.array([1, 3, -2])
        seq = [z]
        for _ in range(3):
            seq.append(_scale_up(seq[-1], "next"))
        assert [list(v) for v in seq] == [[1, 3, -2], [2, 6, -4], [3, 9, -6], [4, 12, -8]]

    def test_double(self):
        """'double' (legacy): m·p -> 2m·p."""
        assert list(_scale_up(np.array([3, 9, -6]), "double")) == [6, 18, -12]

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError):
            _scale_up(np.array([1, 2]), "triple")


# ---------------------------------------------------------------------------
# 2. Run-level behaviour
# ---------------------------------------------------------------------------

class TestWalkBudget:
    def test_stops_on_the_new_walk_budget(self, whole_space_shard, monkeypatch):
        """A 'target' run ends once it has evaluated ANNEAL_WALK_BUDGET distinct rays (the last step may finish its
        neighbourhood), not on accepted moves; ANNEAL_TMIN does not stop it."""
        rays = set()

        def fake_eval(z, **kw):
            rays.add(_primitive(z))
            a, b = (int(v) for v in np.asarray(z)[:2])
            return -abs(a - 3 * b) / (abs(a) + abs(b)), True       # a ridge along (3, 1)

        monkeypatch.setattr(ann, "evaluate_in_flatland", fake_eval)
        _reservoir(monkeypatch, whole_space_shard, (1, 0))
        _configure(monkeypatch, ANNEAL_SCHEDULE="target", ANNEAL_WALK_BUDGET=30, ANNEAL_TMIN=10.0,
                   ANNEAL_MAX_ITERS=1, ANNEAL_KICKS=2, ANNEAL_SCALE_MODE="next", ANNEAL_MAX_DOUBLINGS=3)
        events = []
        monkeypatch.setattr(ann.monitoring, "event", lambda kind, msg, *a, **kw: events.append((kind, kw)))
        method = _run(whole_space_shard)
        end = [kw for kind, kw in events if kind == "sa_end"][-1]
        assert end["reason"] == "walk_budget"
        assert end["walks"] == method.walks_used == len(rays)
        assert 30 <= len(rays) <= 30 + 4          # at most one neighbourhood (2·d_flat) past the budget


    def test_budget_counts_stored_rays_too(self, whole_space_shard, monkeypatch):
        """The clock is distinct rays evaluated, also those served from stored rows (audit finding 21): a re-run
        whose rays are all stored already (a resumed shard) takes the same path, cools the same way and stops at the
        same count, with no new walk. A clock of new walks only would restart the cooling on every resume."""
        def run(stored):
            evaluated, new = [], []

            def fake_eval(z, **kw):
                r = _primitive(z)
                evaluated.append(tuple(int(v) for v in np.asarray(z)[:2]))
                if r not in stored:
                    new.append(r)
                a, b = r
                return -abs(a - 3 * b) / (abs(a) + abs(b)), True

            monkeypatch.setattr(ann, "evaluate_in_flatland", fake_eval)
            return evaluated, new, _run(whole_space_shard).walks_used

        _reservoir(monkeypatch, whole_space_shard, (1, 0))
        _configure(monkeypatch, ANNEAL_SCHEDULE="target", ANNEAL_WALK_BUDGET=40, ANNEAL_KICKS=2,
                   ANNEAL_SCALE_MODE="next", ANNEAL_MAX_DOUBLINGS=3)
        first, first_new, first_walks = run(stored=set())
        again, again_new, again_walks = run(stored={_primitive(z) for z in first})
        assert again == first and again_walks == first_walks >= 40
        assert len(set(first_new)) == first_walks and again_new == []


class TestAutoWalkBudget:
    def test_budget_scales_with_the_neighbourhood(self, whole_space_shard, monkeypatch):
        """ANNEAL_WALK_BUDGET = 0: the budget is ANNEAL_BUDGET_STEPS full neighbourhoods, 2·d_flat walks each
        (kite d_flat 6, 200 steps: 2400), so it scales with the dimension instead of being one number for all CMFs."""
        monkeypatch.setattr(ann, "evaluate_in_flatland", lambda z, **kw: (0.0, True))
        _reservoir(monkeypatch, whole_space_shard, (1, 0))
        _configure(monkeypatch, ANNEAL_SCHEDULE="target", ANNEAL_WALK_BUDGET=0, ANNEAL_BUDGET_STEPS=5,
                   ANNEAL_MAX_TOTAL_STEPS=5)
        method = _run(whole_space_shard)
        assert method.walk_budget == 5 * 2 * FlatlandGeometry(whole_space_shard).d_flat

    def test_explicit_budget_wins(self, whole_space_shard, monkeypatch):
        monkeypatch.setattr(ann, "evaluate_in_flatland", lambda z, **kw: (0.0, True))
        _reservoir(monkeypatch, whole_space_shard, (1, 0))
        _configure(monkeypatch, ANNEAL_SCHEDULE="target", ANNEAL_WALK_BUDGET=77, ANNEAL_BUDGET_STEPS=5,
                   ANNEAL_MAX_TOTAL_STEPS=5)
        assert _run(whole_space_shard).walk_budget == 77


class TestKicks:
    def _stuck_eval(self, evaluated):
        """(2, 1) is a strict local maximum: every other ray is much worse, the more so the further its angle
        (no plateau, so a run gets stuck there; not axis-aligned, so no ±1 neighbour is the same ray)."""
        def fake_eval(z, **kw):
            r = _primitive(z)
            evaluated.append(tuple(int(v) for v in np.asarray(z)[:2]))
            a, b = r
            return (1.0 if r == (2, 1) else -5.0 - (a - 2 * b) ** 2 / (a * a + b * b)), True
        return fake_eval

    def test_kicks_from_best_before_reseed(self, whole_space_shard, monkeypatch):
        """When stuck, the run restarts ANNEAL_KICKS times near its best point ('scale' kicks: best ray at resolution
        1–3 plus random unit moves) before it reseeds; kicks never land on the best ray itself."""
        evaluated, kicks, reseeds = [], [], []
        monkeypatch.setattr(ann, "evaluate_in_flatland", self._stuck_eval(evaluated))
        _reservoir(monkeypatch, whole_space_shard, (2, 1), (1, 2))
        _configure(monkeypatch, ANNEAL_SCHEDULE="target", ANNEAL_WALK_BUDGET=10_000, ANNEAL_MAX_TOTAL_STEPS=40,
                   ANNEAL_P0=1e-9, ANNEAL_P_END=1e-12, ANNEAL_KICKS=2, ANNEAL_KICK_MODE="scale",
                   ANNEAL_KICK_MOVES=2, ANNEAL_KICK_SCALES=(1, 2, 3), ANNEAL_SCALE_MODE="next",
                   ANNEAL_MAX_DOUBLINGS=1)
        real_kick = SimulatedAnnealingSearch._kick_candidate
        real_reseed = SimulatedAnnealingSearch._try_reseed

        def rec_kick(self_, *a, **k):
            z = real_kick(self_, *a, **k)
            kicks.append((len(reseeds), None if z is None else tuple(int(v) for v in z[:2])))
            return z

        def rec_reseed(self_, *a, **k):
            z = real_reseed(self_, *a, **k)
            reseeds.append(None if z is None else tuple(int(v) for v in z[:2]))
            return z

        monkeypatch.setattr(SimulatedAnnealingSearch, "_kick_candidate", rec_kick)
        monkeypatch.setattr(SimulatedAnnealingSearch, "_try_reseed", rec_reseed)
        _run(whole_space_shard)
        assert reseeds, "the run never reseeded"
        assert [n for n, _ in kicks[:2]] == [0, 0], "two kicks must come before the first reseed"
        for _, z in kicks[:2]:
            assert z is not None and _primitive(z) != (2, 1)
            # best ray (2, 1) at resolution s in 1..3 plus 2 unit moves: within L1 distance 2 of s·(2, 1)
            assert min(abs(z[0] - 2 * s) + abs(z[1] - s) for s in (1, 2, 3)) <= 2

    def test_round_kicks_approximate_the_best_direction(self, whole_space_shard, monkeypatch):
        """'round' kicks: round(t·p) for the best primitive p = (2, 1), the length t·|p| uniform in
        [ANNEAL_KICK_LO·|p|, SEARCH_MAX_TRAJ_LEN], plus ANNEAL_KICK_MOVES unit moves — points near the best direction
        at coarser and finer resolutions, within the cap, never the best ray."""
        evaluated, kicks = [], []
        monkeypatch.setattr(ann, "evaluate_in_flatland", self._stuck_eval(evaluated))
        _reservoir(monkeypatch, whole_space_shard, (2, 1), (1, 2))
        _configure(monkeypatch, ANNEAL_SCHEDULE="target", ANNEAL_WALK_BUDGET=10_000, ANNEAL_MAX_TOTAL_STEPS=400,
                   ANNEAL_MAX_RESEEDS=1000, ANNEAL_P0=1e-9, ANNEAL_P_END=1e-12, ANNEAL_KICKS=1000,
                   ANNEAL_KICK_MODE="round", ANNEAL_KICK_LO=0.25, ANNEAL_KICK_MOVES=1, ANNEAL_MAX_DOUBLINGS=1,
                   SEARCH_MAX_TRAJ_LEN=30.0, SEARCH_TRAJ_NORM="linf")
        real_kick = SimulatedAnnealingSearch._kick_candidate

        def rec_kick(self_, *a, **k):
            z = real_kick(self_, *a, **k)
            kicks.append(None if z is None else tuple(int(v) for v in z[:2]))
            return z

        monkeypatch.setattr(SimulatedAnnealingSearch, "_kick_candidate", rec_kick)
        _run(whole_space_shard)
        kicks = [z for z in kicks if z is not None]
        assert len(kicks) >= 20
        for a, b in kicks:
            assert max(abs(a), abs(b)) <= 30 and _primitive((a, b)) != (2, 1)
            assert abs(a - 2 * b) <= 1 + 2            # rounding (≤ 1) plus one unit move (≤ 2)
        sizes = {max(abs(a), abs(b)) for a, b in kicks}
        assert min(sizes) <= 4 and max(sizes) >= 20, f"kicks should span resolutions, got sizes {sorted(sizes)}"

    def test_no_kicks_when_disabled(self, whole_space_shard, monkeypatch):
        """ANNEAL_KICKS = 0: a stuck run reseeds directly."""
        evaluated, kicks = [], []
        monkeypatch.setattr(ann, "evaluate_in_flatland", self._stuck_eval(evaluated))
        _reservoir(monkeypatch, whole_space_shard, (2, 1), (1, 2))
        _configure(monkeypatch, ANNEAL_SCHEDULE="target", ANNEAL_WALK_BUDGET=10_000, ANNEAL_MAX_TOTAL_STEPS=20,
                   ANNEAL_P0=1e-9, ANNEAL_P_END=1e-12, ANNEAL_KICKS=0, ANNEAL_MAX_DOUBLINGS=1)
        monkeypatch.setattr(SimulatedAnnealingSearch, "_kick_candidate",
                            lambda self_, *a, **k: kicks.append(1))
        _run(whole_space_shard)
        assert kicks == []

    def test_reproducible(self, whole_space_shard, monkeypatch):
        """Same GLOBAL_SEED, shard and constant: the same evaluations in the same order (kicks use their own
        seeded stream)."""
        _reservoir(monkeypatch, whole_space_shard, (2, 1), (1, 2))
        _configure(monkeypatch, ANNEAL_SCHEDULE="target", ANNEAL_WALK_BUDGET=10_000, ANNEAL_MAX_TOTAL_STEPS=40,
                   ANNEAL_P0=1e-9, ANNEAL_P_END=1e-12, ANNEAL_KICKS=2, ANNEAL_MAX_DOUBLINGS=1)
        runs = []
        for _ in range(2):
            evaluated = []
            monkeypatch.setattr(ann, "evaluate_in_flatland", self._stuck_eval(evaluated))
            _run(whole_space_shard)
            runs.append(evaluated)
        assert runs[0] == runs[1] and len(runs[0]) > 10


# ---------------------------------------------------------------------------
# 3. Defaults, legacy settings, look-ahead
# ---------------------------------------------------------------------------

def test_defaults_are_the_tuned_schedule():
    """The family-validated schedule is the default (R87, context/investigations/search_speed/r87_sa_schedule/tuning
    and tuning/families)."""
    defaults = type(search_config)()
    assert defaults.ANNEAL_SCHEDULE == "target"
    # The values every family check ran (Zeus 5058472 / 5058494 / 5063345; audit finding 4): p 0.9 -> 0.01, power 4.
    assert (defaults.ANNEAL_P0, defaults.ANNEAL_P_END, defaults.ANNEAL_P_POWER) == (0.9, 0.01, 4.0)
    # Budget: 200 neighbourhoods (auto: 200 · 2 d_flat; kite 2400) — user 2026-12-25: the better results; on the kite
    # 200 >= 150 on every shard checked, better on 3.
    assert (defaults.ANNEAL_WALK_BUDGET, defaults.ANNEAL_BUDGET_STEPS) == (0, 200)
    assert defaults.ANNEAL_SCALE_MODE == "next"
    assert defaults.ANNEAL_MAX_DOUBLINGS == 3
    assert defaults.ANNEAL_KICKS == 2
    assert (defaults.ANNEAL_KICK_MODE, defaults.ANNEAL_KICK_LO, defaults.ANNEAL_KICK_MOVES) == ("round", 0.25, 0)
    assert defaults.ANNEAL_RESERVOIR_SIZE == 200


def test_legacy_settings_restore_the_old_schedule():
    """LEGACY_ANNEAL_SETTINGS = the schedule before R87 (log cooling, 500 accepted moves, doubling, 50 doublings,
    10 reservoir seeds, no kicks)."""
    assert LEGACY_ANNEAL_SETTINGS == dict(ANNEAL_SCHEDULE="log", ANNEAL_T0=1.0, ANNEAL_MAX_ITERS=500,
                                          ANNEAL_SCALE_MODE="double", ANNEAL_MAX_DOUBLINGS=50,
                                          ANNEAL_RESERVOIR_SIZE=10, ANNEAL_KICKS=0)


def test_unknown_schedule_raises(whole_space_shard, monkeypatch):
    monkeypatch.setattr(ann, "evaluate_in_flatland", lambda z, **kw: (0.0, True))
    _reservoir(monkeypatch, whole_space_shard, (1, 0))
    _configure(monkeypatch, ANNEAL_SCHEDULE="exponential")
    with pytest.raises(ValueError):
        _run(whole_space_shard)


def test_lookahead_predicts_the_next_resolution(whole_space_shard, monkeypatch):
    """On rejection the loop goes to the next resolution; the look-ahead's reject group is that point's
    neighbourhood, for both scale modes."""
    geom = FlatlandGeometry(whole_space_shard)
    cur = np.array([2, 6])
    nbs = list(geom.perturbations(cur, reduce=False))
    for mode, nxt in (("next", [3, 9]), ("double", [4, 12])):
        monkeypatch.setattr(search_config, "ANNEAL_SCALE_MODE", mode)
        groups = _next_step_groups(cur, nbs, [cur.tobytes()], geom, 1e9, "linf", doubling_allowed=True)
        expected = {c.tobytes() for c in geom.perturbations(np.array(nxt), reduce=False)}
        tabu = {cur.tobytes()} | {n.tobytes() for n in nbs}
        assert {c.tobytes() for c in groups[-1]} == expected - tabu
