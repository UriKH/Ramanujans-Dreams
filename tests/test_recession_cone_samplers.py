"""Recession-cone invariants for the MCMC trajectory samplers.

After the strict->closed change, every production MCMC sampler (Parallel tempering / Discrete)
must harvest directions that are
  * **non-zero** — the origin is never a trajectory, and
  * inside the **closed** recession cone ``A_prime v <= 0`` (non-strict: a ray with
    ``A_i v == 0`` runs parallel to facet ``i`` and is admissible),
  * **primitive** (gcd of components == 1).

These are seed-independent invariants, so the test is robust to the samplers' RNG.
"""
import numpy as np
import pytest

from dreamer.extraction.samplers.parallel_tempering_raycaster import ParallelTemperingSampler
from dreamer.extraction.samplers.discrete_raycaster import DiscreteMCMCSampler

# Cone = { v : A_prime v <= 0 }.  Rows e0,e1,e2 -> the negative orthant (full-dimensional,
# strict interior at e.g. (-1,-1,-1)); its faces are the coordinate planes, so short
# axis-aligned rays such as (-1, 0, 0) are *face-parallel* recession directions.
A_PRIME = np.eye(3, dtype=np.int64)

#: The production samplers ('pt' default, 'discrete'); RawSpaceMCMCSampler is an unconditioned benchmark control.
SAMPLERS = [ParallelTemperingSampler, DiscreteMCMCSampler]


def _gcd(v):
    g = 0
    for x in v:
        x = abs(int(x))
        while x:
            g, x = x, g % x
    return g


@pytest.mark.parametrize("sampler_cls", SAMPLERS, ids=lambda c: c.__name__)
def test_harvest_is_nonzero_primitive_and_in_closed_cone(sampler_cls):
    """Every harvested direction is non-zero, primitive and inside the closed cone A' v <= 0."""
    sampler = sampler_cls(A_PRIME, rng_seed=12345)
    rays = np.asarray(sampler.harvest(40), dtype=np.int64)

    assert rays.shape[0] > 0, "sampler harvested nothing on a fat full-dim cone"
    # non-zero: no harvested direction is the origin
    assert np.all(np.any(rays != 0, axis=1)), "harvested the zero vector"
    # closed cone: A_prime v <= 0 (tolerance for float matmul of the conditioned basis)
    assert np.all(A_PRIME @ rays.T <= 1e-6), "harvested a direction outside the closed cone"
    # primitive
    assert all(_gcd(r) == 1 for r in rays), "harvested a non-primitive direction"


@pytest.mark.parametrize("sampler_cls", SAMPLERS, ids=lambda c: c.__name__)
def test_harvest_meets_the_quota_with_distinct_directions(sampler_cls):
    """A roomy cone (the orthant, norms up to 60: tens of thousands of primitives) fills the quota with DISTINCT
    directions.  The kernel used to dedup only against the previous bank, so re-visited directions took quota slots
    and were removed afterwards: 100 asked → 80 returned (paper finalization, BEHAVIOR_BUGS #6)."""
    rays = np.asarray(sampler_cls(-A_PRIME, max_useful_norm=60.0, rng_seed=7).harvest(100), dtype=np.int64)
    assert len(np.unique(rays, axis=0)) == len(rays) >= 100


def test_bank_membership_is_a_hash_table():
    """The bank check is a hash lookup (O(1) per candidate): with a linear scan a 100,000-direction harvest took
    11 s instead of 0.6 s (PR #47 timing, ``context/investigations/finalize/pr47_perf/``).  Every direction is
    banked once; duplicates are refused, also when their hashes collide in a small table."""
    from dreamer.extraction.samplers.discrete_raycaster import _bank_insert, _bank_table
    assert len(_bank_table(5)) >= 10 and len(_bank_table(5)) & (len(_bank_table(5)) - 1) == 0   # power of two
    harvest = np.zeros((6, 3), dtype=np.int64)
    table = np.full(8, -1, dtype=np.int64)                      # small: collisions are certain
    rows = [(1, 0, 0), (0, 1, 0), (1, 1, 0), (2, 1, 1), (1, 2, 3)]
    count = 0
    for v in rows:
        v = np.array(v, dtype=np.int64)
        assert _bank_insert(harvest, table, count, v)
        harvest[count] = v
        count += 1
    for v in rows:
        assert not _bank_insert(harvest, table, count, np.array(v, dtype=np.int64))
    assert _bank_insert(harvest, table, count, np.array((3, 1, 1), dtype=np.int64))


@pytest.mark.parametrize("sampler_cls", SAMPLERS, ids=lambda c: c.__name__)
def test_int_quota_is_an_upper_bound(sampler_cls):
    """An integer quota is never exceeded (PT used to return up to int(n * 1.05) directions: 105 for n=100)."""
    rays = np.asarray(sampler_cls(-A_PRIME, max_useful_norm=60.0, rng_seed=7).harvest(100), dtype=np.int64)
    assert len(rays) == 100
