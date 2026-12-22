"""Tests for releasing memory that outlives a trajectory task.

sympy's global cache kept the huge rationals of long walks alive after their
handler was dropped (~20 MB per 4F3 L2-128 trajectory, growing until the LRU
filled).  ``release_task_memory`` clears it after heavy tasks only.
"""

import pytest
import sympy as sp
import sympy.core.cache as sc
from ramanujantools import Matrix, Position
from ramanujantools.cmf import pFq
from sympy.abc import n

from dreamer.configs import config
from dreamer.utils import task_memory
from dreamer.utils.task_memory import (
    TRAJECTORY_CACHE_KEEP,
    clear_trajectory_caches,
    release_task_memory,
    releases_task_memory,
)


def _big_rational_cached():
    """Create a large Rational through sympy's cached constructor."""
    sp.Rational(3 ** 20000 + 1, 7 ** 15000)
    return _rational_cache_size() > 0


def _rational_cache_size():
    return sum(f.cache_info().currsize for f in sc.CACHE if "Rational" in getattr(f, "__qualname__", ""))


def test_sympy_cache_cleared_only_after_heavy_tasks(monkeypatch):
    """sympy's cache is cleared after tasks past SYMPY_CACHE_CLEAR_AFTER_SECONDS only; None disables, 0 always."""
    monkeypatch.setattr(config.system, "SYMPY_CACHE_CLEAR_AFTER_SECONDS", 1.0)
    assert _big_rational_cached()
    assert not release_task_memory(0.01)
    assert _rational_cache_size() > 0
    assert release_task_memory(2.0)
    assert _rational_cache_size() == 0
    monkeypatch.setattr(config.system, "SYMPY_CACHE_CLEAR_AFTER_SECONDS", None)
    assert not release_task_memory(100.0)
    monkeypatch.setattr(config.system, "SYMPY_CACHE_CLEAR_AFTER_SECONDS", 0)
    assert release_task_memory(0.0)


def test_worker_tasks_are_wrapped():
    """The real worker tasks release memory on exit (wrapped by releases_task_memory)."""
    from dreamer.post_process.tier3_post_process_mod import _tier3_task
    from dreamer.search.methods.flatland.parallel_eval_worker import _pool_walk
    from dreamer.utils.stage_pool import run_tier1_task

    for fn in (run_tier1_task, _pool_walk, _tier3_task):
        assert hasattr(fn, "__wrapped__"), fn.__name__


# ---------------------------------------------------------------------------
# Per-trajectory ramanujantools caches (2026-10-16)
#
# Matrix._companionization is an lru_cache(128) on an instance method; each Tier-3
# `relation` task left ~3.7 MB in it, so a worker grew 121 -> 607 MB over 150 tasks
# although no other trajectory can ever hit those entries.  The release must
# (a) bound exactly the caches that cannot be hit across trajectories,
# (b) leave caches that ARE shared between trajectories alone, and
# (c) never change a computed value.
# ---------------------------------------------------------------------------

def _companionize(k: int):
    """Companionize a distinct 2x2 matrix (one new ``_companionization`` entry)."""
    return Matrix([[0, 1], [k * n + 1, n + k]])._companionization(n)


@pytest.fixture
def empty_caches():
    """Every per-trajectory cache empty: entries left by earlier tests (e.g. ``Matrix.simplify``) would otherwise be
    counted by ``clear_trajectory_caches``, making the counts depend on the test order."""
    clear_trajectory_caches(keep=0)
    yield
    clear_trajectory_caches(keep=0)


def test_trajectory_caches_bounded_to_keep(empty_caches):
    """Entries up to TRAJECTORY_CACHE_KEEP stay (and still hit); one more clears the cache; keep=0 clears all."""
    for k in range(1, TRAJECTORY_CACHE_KEEP + 1):
        _companionize(k)
    assert clear_trajectory_caches() == 0
    assert Matrix._companionization.cache_info().currsize == TRAJECTORY_CACHE_KEEP
    hits = Matrix._companionization.cache_info().hits
    _companionize(1)
    assert Matrix._companionization.cache_info().hits == hits + 1
    _companionize(TRAJECTORY_CACHE_KEEP + 1)
    assert clear_trajectory_caches() >= 1
    assert Matrix._companionization.cache_info().currsize == 0
    _companionize(1)
    assert clear_trajectory_caches(keep=0) >= 1
    assert Matrix._companionization.cache_info().currsize == 0


def test_results_are_unchanged_by_clearing(empty_caches):
    """Dropping a cache entry only costs a recomputation, never a different value."""
    first = _companionize(3)
    clear_trajectory_caches(keep=0)
    again = _companionize(3)
    assert again is not first                            # really recomputed
    assert again.recurrence == first.recurrence
    assert again.companion == first.companion


# ---------------------------------------------------------------------------
# CMF._calculate_diagonal_matrix (R60, 2026-12-16)
#
# Its key holds the whole trajectory line (start + n·direction), so with RD's
# numeric starts an entry is hit only when the SAME trajectory matrix is rebuilt
# (4F3 worker tasks: 0 hits over 8 distinct trajectories, 100 % on repeats).  On
# 8F7 long directions a task adds ~12 entries of ~2 MB; the lru bound (128) is by
# count, so a search worker kept ~250 MB+ (Zeus job 5032108: ~1 GB per worker).
# ---------------------------------------------------------------------------

def _diag_cmf():
    cmf = pFq(2, 1, -1)
    syms = list(cmf.matrices.keys())
    return cmf, (lambda v: Position(dict(zip(syms, map(sp.Integer, v)))))


@pytest.fixture
def empty_diag_cache():
    from ramanujantools.cmf import CMF
    CMF._calculate_diagonal_matrix.cache_clear()
    yield CMF._calculate_diagonal_matrix
    CMF._calculate_diagonal_matrix.cache_clear()


def test_diagonal_cache_is_bounded_after_a_task(empty_diag_cache):
    """R60: a finished (light) task leaves at most TRAJECTORY_CACHE_KEEP diagonal matrices behind."""
    cmf, P = _diag_cmf()
    start = P([1, 2, 3])
    for d in ([3, 2, 5], [2, 3, 5], [4, 1, 6]):
        cmf.trajectory_matrix(P(d), start)
    assert empty_diag_cache.cache_info().currsize > TRAJECTORY_CACHE_KEEP, "test is vacuous"
    release_task_memory(0.01)
    assert empty_diag_cache.cache_info().currsize <= TRAJECTORY_CACHE_KEEP


def test_trajectory_matrix_unchanged_after_clearing_diagonal_cache(empty_diag_cache):
    """R60: clearing the diagonal-matrix cache never changes a trajectory matrix."""
    cmf, P = _diag_cmf()
    first = cmf.trajectory_matrix(P([3, 2, 5]), P([1, 2, 3]))
    clear_trajectory_caches(keep=0)
    assert empty_diag_cache.cache_info().currsize == 0
    assert cmf.trajectory_matrix(P([3, 2, 5]), P([1, 2, 3])) == first


def test_missing_library_caches_are_skipped(monkeypatch):
    """Other ramanujantools versions may lack a class or method: skip, never fail."""
    monkeypatch.setattr(task_memory, "_PER_TRAJECTORY_CACHES", (
        ("no_such_module_xyz", "Anything", ("m",)),
        ("ramanujantools.matrix", "NoSuchClass", ("m",)),
        ("ramanujantools.matrix", "Matrix", ("no_such_method", "free_symbols")),
    ))
    assert clear_trajectory_caches(keep=0) == 0


def test_decorated_task_bounds_trajectory_caches_on_exit(empty_caches):
    """A releases_task_memory task bounds the per-trajectory caches when it returns or raises, light or not."""
    @releases_task_memory
    def task(fail=False):
        for k in range(1, 2 * TRAJECTORY_CACHE_KEEP):
            _companionize(k)
        if fail:
            raise ValueError("task failed")
        return Matrix._companionization.cache_info().currsize

    assert task() == 2 * TRAJECTORY_CACHE_KEEP - 1          # all held during the task
    assert Matrix._companionization.cache_info().currsize == 0
    with pytest.raises(ValueError):
        task(fail=True)
    assert Matrix._companionization.cache_info().currsize == 0
