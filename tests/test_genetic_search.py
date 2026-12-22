"""
Tests for GeneticSearch (method + module) and the deprecated legacy GeneticSearchMethod.

Coverage:
  - FlatlandGeometry.perturbations with reduce=False (raw ±1 steps for GA/SA)
  - Population initialisation: all genomes are in-cone (batched mask = scalar check)
  - Crossover: single-point, genes from the parents
  - Mutation: refine mode doubles coords; coarse mode stays bounded; no GCD reduction
  - Repair: out-of-cone genome replaced by a valid one
  - GA loop: elites are not re-evaluated, unchanged early-stop fires
  - Per-constant module orchestration + NoInitialPopulation catch
  - Legacy GeneticSearchMethod (deprecated, still shipped): finds the known best, never
    evaluates an out-of-space trajectory, guardrails, batch retries of invalid individuals
"""

import random
from typing import cast

import numpy as np
import pytest
import sympy as sp
from types import SimpleNamespace

from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.extraction.shard import Shard
from dreamer.configs import config
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
import dreamer.search.methods.genetic as genetic_method_mod
from dreamer.search.methods.genetic import GeneticSearchMethod
from dreamer.search.methods.genetic_search.genetic_scan import (
    GeneticSearch,
    NoInitialPopulation,
    _crossover,
    _mutate,
)

from dreamer.utils.schemes.searchable import Searchable
from dreamer.utils.storage.storage_objects import SearchData, SearchVector

search_config = config.search


# ---------------------------------------------------------------------------
# Fixtures (shared with small_angle tests)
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
# 1. FlatlandGeometry.perturbations with reduce=False
# ---------------------------------------------------------------------------

def test_raw_perturbations_are_unit_steps(whole_space_shard):
    """reduce=False gives 2·d raw neighbours, each differing from z by ±1 in exactly one coordinate (no GCD reduction)."""
    geom = FlatlandGeometry(whole_space_shard)
    z = np.array([4, 6], dtype=np.int64)[: geom.d_flat]
    raw = list(geom.perturbations(z, reduce=False))
    assert len(raw) == 2 * geom.d_flat
    for cand in raw:
        assert np.any(cand) and sum(abs(int(d)) for d in cand - z) == 1


# ---------------------------------------------------------------------------
# 2. Operator tests (_crossover, _mutate)
# ---------------------------------------------------------------------------

def test_crossover_genes_come_from_parents():
    """Children keep the parents' length and take every gene from one of the parents; 1-D parents are copied."""
    z1 = np.array([1, 2, 3], dtype=np.int64)
    z2 = np.array([10, 20, 30], dtype=np.int64)
    rng = random.Random(0)
    for _ in range(20):
        c1, c2 = _crossover(z1, z2, rng)
        assert len(c1) == len(c2) == 3
        for i in range(3):
            assert c1[i] in (z1[i], z2[i]) and c2[i] in (z1[i], z2[i])
    c1, c2 = _crossover(np.array([1], dtype=np.int64), np.array([2], dtype=np.int64), random.Random(0))
    assert list(c1) == [1] and list(c2) == [2]


def test_mutate_modes():
    """Refine mode changes the genome (2z ± 1, never GCD-reduced); coarse mode steps stay within max_step."""
    z = np.array([3, 4], dtype=np.int64)
    assert np.any(_mutate(z, max_step=5, mutation_prob=0.5, refine_prob=1.0,
                          refine_coord_prob=0.0, rng=random.Random(0)) != z)
    rng = random.Random(42)
    for _ in range(50):
        r = _mutate(np.zeros(3, dtype=np.int64), max_step=3, mutation_prob=1.0, refine_prob=0.0,
                    refine_coord_prob=0.0, rng=rng)
        assert all(abs(int(v)) <= 3 for v in r)
    result = _mutate(np.array([6, 0], dtype=np.int64), max_step=1, mutation_prob=0.0, refine_prob=1.0,
                     refine_coord_prob=1.0, rng=random.Random(0))
    assert result[0] in (11, 12, 13)          # 2·6 ± 1, not reduced to a primitive vector


# ---------------------------------------------------------------------------
# 3. Population initialisation
# ---------------------------------------------------------------------------

class TestPopulationInit:
    def test_all_genomes_valid(self, simple_shard):
        """Every genome of the initial population is in the cone and passes ``_valid_genome``."""
        method = GeneticSearch(simple_shard, e, use_LIReC=False)
        geom = FlatlandGeometry(simple_shard)
        pop = method._init_population(geom, pop_size=6, shard_id="t", constant=e)
        assert len(pop) == 6
        assert all(geom.is_inside(z) and method._valid_genome(z, geom) for z in pop)

    def test_raises_when_no_seeds(self, simple_shard, monkeypatch):
        """NoInitialPopulation raised when the sampler returns nothing useful."""
        from dreamer.extraction.samplers import ShardSamplingOrchestrator
        monkeypatch.setattr(ShardSamplingOrchestrator, "sample_trajectories", lambda self, n: set())
        method = GeneticSearch(simple_shard, e, use_LIReC=False)
        with pytest.raises(NoInitialPopulation):
            method._init_population(FlatlandGeometry(simple_shard), pop_size=4, shard_id="sid", constant=e)

    def test_batch_mask_agrees_with_scalar(self, simple_shard):
        """The vectorised validity mask selects exactly the genomes the scalar check accepts (zero genome rejected)."""
        method = GeneticSearch(simple_shard, e, use_LIReC=False)
        geom = FlatlandGeometry(simple_shard)
        Z = np.random.default_rng(0).integers(-40, 40, size=(50, geom.d_flat)).astype(np.int64)
        Z = np.vstack([Z, np.zeros((1, geom.d_flat), dtype=np.int64)])
        assert np.array_equal(method._valid_genomes_mask(Z, geom),
                              np.array([method._valid_genome(z, geom) for z in Z]))


def test_repair(simple_shard):
    """A valid genome is kept; an out-of-cone genome is replaced by an in-cone one."""
    method = GeneticSearch(simple_shard, e, use_LIReC=False)
    geom = FlatlandGeometry(simple_shard)
    z = geom.to_flatland(Position({s: sp.Integer(1) for s in simple_shard.symbols}))
    assert np.array_equal(method._repair(z, geom), z)
    assert geom.is_inside(method._repair(np.array([-1, -1], dtype=np.int64)[: geom.d_flat], geom))


# ---------------------------------------------------------------------------
# 5. GA loop: elites preserved, early-stop
# ---------------------------------------------------------------------------

class TestGALoop:
    def test_elites_not_reevaluated(self, whole_space_shard, monkeypatch):
        """Elite genomes must not be re-evaluated in subsequent generations.

        With pop_size=4, elite_fraction=0.5 → elite_count=2.
        Expected evals: 4 (initial) + 3 gens * 2 children = 10.
        Without elitism every individual would be re-evaluated: 4 + 3*4 = 16.
        """
        eval_count = [0]

        def counting_eval(z, ctx):
            eval_count[0] += 1
            return 0.5

        monkeypatch.setattr(config.search, "GA_GENERATIONS", 3, raising=False)
        monkeypatch.setattr(config.search, "GA_POPULATION_SIZE", 4, raising=False)
        monkeypatch.setattr(config.search, "GA_ELITE_FRACTION", 0.5, raising=False)

        method = GeneticSearch(whole_space_shard, e, use_LIReC=False)
        init_pop = [np.array([i, 0], dtype=np.int64) for i in range(1, 5)]
        monkeypatch.setattr(method, "_init_population",
                            lambda g, ps, sid, c, initial_trajectory=None: init_pop[:ps])
        monkeypatch.setattr(method, "_eval_genome", counting_eval)

        method.run(constant=e, cmf_id="", shard_id="t", shard_encoding_str="",
                   sink=lambda x: None, seen_trajectories={})

        # Elites (2 per gen) are NOT re-evaluated; only children (2 per gen) are.
        # max_unchanged = max(int(0.1*3), 5) = 5 → early-stop won't fire in 3 gens.
        assert eval_count[0] < 16, "Without elitism 16 evals expected — got more?"
        assert eval_count[0] == 10, f"Expected 4+3*2=10 evals, got {eval_count[0]}"

    def test_child_refine_probabilities_come_from_config(self, whole_space_shard, monkeypatch):
        """The first / second child's refine probabilities are GA_CHILD1_REFINE_PROB / GA_CHILD2_REFINE_PROB."""
        import dreamer.search.methods.genetic_search.genetic_scan as gs
        seen = []
        real_mutate = gs._mutate

        def spy(z, **kw):
            seen.append(kw["refine_prob"])
            return real_mutate(z, **kw)

        monkeypatch.setattr(config.search, "GA_GENERATIONS", 1, raising=False)
        monkeypatch.setattr(config.search, "GA_POPULATION_SIZE", 4, raising=False)
        monkeypatch.setattr(config.search, "GA_ELITE_FRACTION", 0.5, raising=False)
        monkeypatch.setattr(config.search, "GA_CHILD1_REFINE_PROB", 0.9, raising=False)
        monkeypatch.setattr(config.search, "GA_CHILD2_REFINE_PROB", 0.1, raising=False)
        monkeypatch.setattr(gs, "_mutate", spy)

        method = GeneticSearch(whole_space_shard, e, use_LIReC=False)
        init_pop = [np.array([i, 0], dtype=np.int64) for i in range(1, 5)]
        monkeypatch.setattr(method, "_init_population",
                            lambda g, ps, sid, c, initial_trajectory=None: init_pop[:ps])
        monkeypatch.setattr(method, "_eval_genome", lambda z, ctx: 0.5)
        method.run(constant=e, cmf_id="", shard_id="t", shard_encoding_str="",
                   sink=lambda x: None, seen_trajectories={})
        assert seen == [0.9, 0.1]

    def test_child_refine_probability_defaults_follow_the_reference(self):
        """Defaults keep the reference asymmetry 0.7 / 0.3."""
        from dreamer.configs.search import SearchConfig
        assert (SearchConfig().GA_CHILD1_REFINE_PROB, SearchConfig().GA_CHILD2_REFINE_PROB) == (0.7, 0.3)

    def test_early_stop_fires_before_all_generations(self, whole_space_shard, monkeypatch):
        """Early-stop must halt the loop well before GA_GENERATIONS iterations."""
        eval_count = [0]

        def constant_eval(z, ctx):
            eval_count[0] += 1
            return 0.5  # constant delta → all generations identical → early stop

        # pop=2, elite=1; each gen evaluates 1 child.
        # max_unchanged = max(int(0.1*100), 5) = 10 → stops after ~11 gens.
        # Full run would need 2 + 100*1 = 102 evals; early stop gives ~2 + 10 = 12.
        monkeypatch.setattr(config.search, "GA_GENERATIONS", 100, raising=False)
        monkeypatch.setattr(config.search, "GA_POPULATION_SIZE", 2, raising=False)
        monkeypatch.setattr(config.search, "GA_ELITE_FRACTION", 0.5, raising=False)

        method = GeneticSearch(whole_space_shard, e, use_LIReC=False)
        init_pop = [np.array([1, 0], dtype=np.int64), np.array([0, 1], dtype=np.int64)]
        monkeypatch.setattr(method, "_init_population",
                            lambda g, ps, sid, c, initial_trajectory=None: init_pop[:ps])
        monkeypatch.setattr(method, "_eval_genome", constant_eval)

        method.run(constant=e, cmf_id="", shard_id="t", shard_encoding_str="",
                   sink=lambda x: None, seen_trajectories={})

        # Without early stop: 2 initial + 100 children = 102.
        # With early stop at unchanged=10: ≤ 2 + 11 = 13 evals.
        assert eval_count[0] <= 15, f"Early stop should fire; got {eval_count[0]} evals (expected ≤15)"
        assert eval_count[0] < 50, f"Loop ran too long ({eval_count[0]} evals); early-stop did not fire"


# ---------------------------------------------------------------------------
# 6. Module: per-constant orchestration + NoInitialPopulation caught
# ---------------------------------------------------------------------------

class TestGeneticSearchModV2:
    def test_runs_once_per_identified_constant_and_catches_error(
        self, simple_shard, monkeypatch, tmp_path
    ):
        """Each identified constant of a shard is searched once; a method error (no seed / stall) is caught and the
        others still run; no searchables is a no-op."""
        from dreamer.search.searchers.genetic_search_mod import GeneticSearchModV2
        from dreamer.search.searchers import genetic_search_mod as mod_module
        from dreamer.configs.system import sys_config
        from dreamer import pi

        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path), raising=False)
        monkeypatch.setattr(sys_config, "NUM_BACKGROUND_WORKERS", 0, raising=False)
        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", (), raising=False)

        run_calls = []

        def fake_run(self_, *, constant, cmf_id, shard_id, shard_encoding_str,
                     sink, seen_trajectories, handler_cache=None,
                     geom=None, start=None, pool=None, stats=None):
            run_calls.append(constant)
            if constant.name == "pi":
                raise NoInitialPopulation(shard_id, constant)

        monkeypatch.setattr(mod_module.GeneticSearch, "run", fake_run)

        # e succeeds, pi raises NoInitialPopulation.
        priorities = {e: [simple_shard], pi: [simple_shard]}
        searcher = GeneticSearchModV2(priorities, use_LIReC=False)
        searcher.execute()

        names = sorted(c.name for c in run_calls)
        assert names == ["e", "pi"]  # both attempted; pi's error swallowed
        GeneticSearchModV2({}, use_LIReC=False).execute()  # no searchables: a no-op, no error

    def test_geometry_built_once_per_shard(self, simple_shard, monkeypatch, tmp_path):
        """The flatland geometry (LLL/BKZ reduction) must be constructed once
        per shard and reused across all of the shard's identified constants —
        not rebuilt per constant."""
        from dreamer.search.searchers.genetic_search_mod import GeneticSearchModV2
        from dreamer.search.searchers import genetic_search_mod as mod_module
        from dreamer.configs.system import sys_config
        from dreamer import pi

        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path), raising=False)
        monkeypatch.setattr(sys_config, "NUM_BACKGROUND_WORKERS", 0, raising=False)
        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", (), raising=False)

        construct_count = [0]
        real_geom = mod_module.FlatlandGeometry

        def counting_geom(shard):
            construct_count[0] += 1
            return real_geom(shard)

        monkeypatch.setattr(mod_module, "FlatlandGeometry", counting_geom)

        received_geoms = []

        def fake_run(self_, *, constant, cmf_id, shard_id, shard_encoding_str,
                     sink, seen_trajectories, handler_cache=None,
                     geom=None, start=None, pool=None, stats=None):
            received_geoms.append(geom)

        monkeypatch.setattr(mod_module.GeneticSearch, "run", fake_run)

        # One shard identified for two constants.
        priorities = {e: [simple_shard], pi: [simple_shard]}
        searcher = GeneticSearchModV2(priorities, use_LIReC=False)
        searcher.execute()

        assert construct_count[0] == 1, (
            f"FlatlandGeometry built {construct_count[0]} times for a 2-constant "
            f"shard; expected exactly 1 (LLL/BKZ once per shard)"
        )
        # Both constants received the *same* geometry object, and it is non-None.
        assert len(received_geoms) == 2
        assert all(g is not None for g in received_geoms)
        assert received_geoms[0] is received_geoms[1]


# ---------------------------------------------------------------------------
# 7. Legacy GeneticSearchMethod (deprecated; tested until removed — tests/test_legacy_deprecation.py)
# ---------------------------------------------------------------------------

_LEGACY = pytest.mark.filterwarnings("ignore:.* is deprecated and will be removed in dreamer v2:DeprecationWarning")


def _configure_ga(
    monkeypatch,
    *,
    generations=1,
    pop_size=4,
    parallel_search=False,
    elite_fraction=0.5,
    mutation_prob=0.0,
    crossover_prob=0.0,
    max_retries=1,
):
    """Patch GA config values used by GeneticSearchMethod for deterministic tests."""
    monkeypatch.setattr(genetic_method_mod.search_config, "GA_GENERATIONS", generations)
    monkeypatch.setattr(genetic_method_mod.search_config, "GA_POPULATION_SIZE", pop_size)
    monkeypatch.setattr(genetic_method_mod.search_config, "PARALLEL_SEARCH", parallel_search)
    monkeypatch.setattr(genetic_method_mod.search_config, "GA_ELITE_FRACTION", elite_fraction)
    monkeypatch.setattr(genetic_method_mod.search_config, "GA_MUTATION_PROB", mutation_prob)
    monkeypatch.setattr(genetic_method_mod.search_config, "GA_CROSSOVER_PROB", crossover_prob)
    monkeypatch.setattr(genetic_method_mod.search_config, "GA_MAX_RETRIES", max_retries)


class DummyCMF:
    """Minimal CMF-like object with two symbols for deterministic tests."""

    def __init__(self):
        self.x, self.y = sp.symbols("x y")
        self.symbols = [self.x, self.y]

    def dim(self):
        """Return dimension expected by sampler interfaces.
        :return: Integer dimension value.
        """
        return 2


class DummySpace:
    """Simple searchable stub returning deterministic deltas for trajectories."""

    def __init__(self):
        self.cmf = DummyCMF()
        self.dim = 2
        self.symbols = list(self.cmf.symbols)
        self.const = SimpleNamespace(name="dummy-const")
        self.cmf_name = "dummy-cmf"

    def get_interior_point(self):
        """Provide a fixed interior start point.
        :return: Origin-like Position for deterministic testing.
        """
        x, y = self.cmf.symbols
        return Position({x: 0, y: 0})

    def in_space(self, _point):
        """Accept all points in this dummy implementation.
        :param _point: Candidate point.
        :return: True always.
        """
        return True

    def is_valid_trajectory(self, _trajectory):
        """Accept all trajectories in this dummy implementation.
        :param _trajectory: Candidate trajectory.
        :return: True always.
        """
        return True

    def compute_trajectory_data(self, traj, start, **_kwargs):
        """Evaluate trajectory with a known-answer style synthetic score.
        :param traj: Trajectory to evaluate.
        :param start: Starting position.
        :return: SearchData with deterministic numeric delta.
        """
        x, y = self.cmf.symbols
        score = float(100 - abs(int(traj[x]) - 2) - abs(int(traj[y]) + 1))
        sd = SearchData(SearchVector(start, traj))
        sd.delta = score
        return sd

    def compute_trajectory_data_from_tup(self, tup, **kwargs):
        """Mirror Searchable tuple API used by parallel pool evaluation.
        :param tup: Pair of (trajectory, start) objects.
        :return: SearchData payload from ``compute_trajectory_data``.
        """
        return self.compute_trajectory_data(*tup, **kwargs)


class NoStartSpace(DummySpace):
    """Dummy space variant that cannot provide an interior start."""

    def get_interior_point(self):
        """Return no start to validate error path.
        :return: None.
        """
        return None


class ConstrainedDummySpace(DummySpace):
    """Dummy space variant enforcing Av <= 0-style non-positive coordinates."""

    def is_valid_trajectory(self, trajectory):
        """Check trajectory is inside the constrained region.
        :param trajectory: Candidate trajectory.
        :return: True when both coordinates are non-positive.
        """
        x, y = self.cmf.symbols
        return int(trajectory[x]) <= 0 and int(trajectory[y]) <= 0

    def compute_trajectory_data(self, traj, start, **_kwargs):
        """Evaluate only constrained trajectories, failing loudly otherwise.
        :param traj: Trajectory to evaluate.
        :param start: Starting position.
        :return: SearchData with deterministic score in constrained region.
        :raises AssertionError: If an out-of-space trajectory is evaluated.
        """
        assert self.is_valid_trajectory(traj), "GA evaluated a trajectory outside A v <= 0"
        x, y = self.cmf.symbols
        score = float(100 - abs(int(traj[x]) + 2) - abs(int(traj[y]) + 1))
        sd = SearchData(SearchVector(start, traj))
        sd.delta = score
        return sd


class ImpossibleConstrainedSpace(DummySpace):
    """Dummy space variant where no trajectory is considered valid."""

    def is_valid_trajectory(self, _trajectory):
        """Reject all trajectories.
        :param _trajectory: Candidate trajectory.
        :return: False always.
        """
        return False


class InvalidDeltaSpace(DummySpace):
    """Dummy space variant producing invalid deltas to exercise retry behavior."""

    def compute_trajectory_data(self, traj, start, **_kwargs):
        """Return SearchData with missing delta to trigger INVALID_DELTA path.
        :param traj: Trajectory to evaluate.
        :param start: Starting position.
        :return: SearchData instance with delta=None.
        """
        sd = SearchData(SearchVector(start, traj))
        sd.delta = None
        return sd


class _StaticSampler:
    """Sampler stub that always yields a predefined set of trajectories."""

    pool = []
    search_space_dim = 2

    def __init__(self, _space):
        """Store space argument for compatibility.
        :param _space: Unused searchable argument.
        :return: None.
        """

    def sample_trajectories(self, _compute_n_samples, exact=False):
        """Return deterministic trajectory candidates.
        :param _compute_n_samples: Ignored sampling callback.
        :param exact: Sampling mode flag forwarded by caller.
        :return: Set of trajectories from the static pool.
        """
        return set(self.pool)


def _patch_static_sampler(monkeypatch, trajectories):
    """Patch GA sampler with deterministic candidates for non-Shard dummy spaces.
    :param monkeypatch: Pytest monkeypatch fixture.
    :param trajectories: Iterable of Position objects to return from sampler.
    :return: None.
    """
    _StaticSampler.pool = list(trajectories)
    monkeypatch.setattr(genetic_method_mod, "ShardSamplingOrchestrator", _StaticSampler)


@_LEGACY
def test_legacy_ga_finds_known_best(monkeypatch):
    """Legacy GA keeps the known optimum (δ = 100 at (2, −1)) as its best trajectory."""
    space = DummySpace()
    x, y = space.cmf.symbols
    target = Position({x: 2, y: -1})
    pool = [
        target,
        Position({x: 1, y: -1}),
        Position({x: 3, y: -1}),
        Position({x: 2, y: -2}),
    ]
    _patch_static_sampler(monkeypatch, pool)
    _configure_ga(
        monkeypatch,
        generations=2,
        pop_size=4,
        parallel_search=False,
        elite_fraction=0.5,
        mutation_prob=0.0,
        crossover_prob=0.0,
        max_retries=0,
    )

    method = GeneticSearchMethod(
        cast(Searchable, cast(object, space)),
        constant=None,
    )

    result = method.search(template_trajectory=Position({x: 1, y: -1}))
    best_delta, best_sv = result.best_delta

    assert best_delta == pytest.approx(100.0)
    assert best_sv is not None
    assert best_sv.trajectory == target


@_LEGACY
def test_legacy_ga_guardrails(monkeypatch):
    """Legacy GA refuses a space without an interior start point and a population smaller than 2."""
    space = NoStartSpace()
    _patch_static_sampler(monkeypatch, [Position({space.cmf.x: 0, space.cmf.y: 0})])
    method = GeneticSearchMethod(cast(Searchable, cast(object, space)), constant=None)
    with pytest.raises(ValueError, match="requires a valid start point"):
        method.search()
    _configure_ga(monkeypatch, pop_size=1)
    with pytest.raises(ValueError, match="pop_size"):
        GeneticSearchMethod(cast(Searchable, cast(object, DummySpace())), constant=None)


@_LEGACY
def test_legacy_ga_never_evaluates_out_of_space_mutations(monkeypatch):
    """Legacy GA repairs mutations that leave A v <= 0 before evaluating them."""
    space = ConstrainedDummySpace()
    x, y = space.cmf.symbols
    valid_pool = [
        Position({x: -1, y: -1}),
        Position({x: -2, y: -1}),
        Position({x: -1, y: -2}),
    ]

    class _FakeSampler:
        search_space_dim = 2

        def __init__(self, _space):
            pass

        def sample_trajectories(self, _compute_n_samples, exact=False):
            assert exact is True
            return set(valid_pool)

    def _always_invalid_mutate(_pos, **_kwargs):
        return Position({x: 4, y: 4})

    monkeypatch.setattr(genetic_method_mod, "ShardSamplingOrchestrator", _FakeSampler)
    monkeypatch.setattr(genetic_method_mod, "_mutate_position", _always_invalid_mutate)
    _configure_ga(
        monkeypatch,
        generations=2,
        pop_size=4,
        mutation_prob=1.0,
        crossover_prob=0.0,
        parallel_search=False,
    )

    method = GeneticSearchMethod(
        cast(Searchable, cast(object, space)),
        constant=None,
    )

    result = method.search(template_trajectory=Position({x: -1, y: -1}))
    assert result
    assert result.best_delta[0] is not None
    assert all(space.is_valid_trajectory(sd.sv.trajectory) for sd in result.values())


@_LEGACY
def test_legacy_ga_resamples_invalid_individuals_in_batches(monkeypatch):
    """Invalid individuals are resampled in one batch per retry round; still-invalid ones are retried in full
    batches until GA_MAX_RETRIES and then keep INVALID_DELTA."""
    space = DummySpace()
    x, y = space.cmf.symbols
    start = space.get_interior_point()
    _patch_static_sampler(monkeypatch, [Position({x: 0, y: 0})])
    _configure_ga(monkeypatch, generations=1, pop_size=3, max_retries=1, parallel_search=False)
    method = GeneticSearchMethod(
        cast(Searchable, cast(object, space)),
        constant=None,
    )

    population = [
        {"trajectory": Position({x: 1, y: 1}), "delta": None, "sd": None},
        {"trajectory": Position({x: 2, y: 2}), "delta": None, "sd": None},
        {"trajectory": Position({x: 3, y: 3}), "delta": None, "sd": None},
    ]

    monkeypatch.setattr(method, "_compute_missing_search_data", lambda _pairs: None)
    sampled_counts = []

    def _sample_batch(*, count, template_pos):
        sampled_counts.append(count)
        del template_pos
        return [
            Position({x: -1, y: -1}),
            Position({x: -2, y: -2}),
            Position({x: -3, y: -3}),
        ][:count]

    monkeypatch.setattr(method, "_sample_valid_trajectories", _sample_batch)

    evaluated = method._evaluate_population(population, start=start, template_pos=Position({x: 0, y: 0}))

    assert sampled_counts == [3]
    assert all(ind["delta"] != genetic_method_mod.INVALID_DELTA for ind in evaluated)

    # Evaluation never yields a valid δ: every retry round resamples the full batch.
    space = InvalidDeltaSpace()
    x, y = space.cmf.symbols
    start = space.get_interior_point()
    _patch_static_sampler(monkeypatch, [Position({x: 0, y: 0})])
    _configure_ga(monkeypatch, generations=1, pop_size=2, max_retries=2, parallel_search=False)
    method = GeneticSearchMethod(
        cast(Searchable, cast(object, space)),
        constant=None,
    )

    population = [
        {"trajectory": Position({x: 1, y: 1}), "delta": None, "sd": None},
        {"trajectory": Position({x: 2, y: 2}), "delta": None, "sd": None},
    ]

    sampled_counts = []

    def _sample_batch(*, count, template_pos):
        sampled_counts.append(count)
        del template_pos
        return [Position({x: -1, y: -1}), Position({x: -2, y: -2})][:count]

    monkeypatch.setattr(method, "_sample_valid_trajectories", _sample_batch)

    evaluated = method._evaluate_population(population, start=start, template_pos=Position({x: 0, y: 0}))

    assert sampled_counts == [2, 2]
    assert all(ind["delta"] == genetic_method_mod.INVALID_DELTA for ind in evaluated)
