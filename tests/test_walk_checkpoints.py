"""Tests for the handler's walk checkpoints (one walk per trajectory).

Tier-1 used to walk the trajectory matrix 2-3 times from 0 (identification, the
convergence limits at 0.9D/0.95D/D (+ the steps before each), δ at D).  The handler now stores the products W(d) and continues
from the deepest stored one.  These tests pin that:

  - every W(d) equals ``Matrix.walk`` from 0 exactly, including continued
    products and depth 0;
  - Tier-1 values (δ, p, q, identified, projection column) and Tier-2 values
    are identical to the old "walk from 0 per request" behaviour (walk type 1
    at D > 1000, walk type 2 at D = 1000);
  - walk cost: an identified trajectory walks once to the fit depth and continues
    to the δ depth 1.25·fit; an unidentified one walks only the fit depth;
  - ``release_walks`` drops the products and the trajectory still computes.
"""

import math

import pytest
import sympy as sp
from sympy.abc import n

from dreamer.configs import config
from dreamer.utils.constants import ready_made_consts as R
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler, build_trajectory_dtos

LOG2 = R.log(2)

TIER2 = (
    ("eigenvalues", "if_identified"), ("spectral_gap", "if_identified"),
    ("gcd_slope", "if_identified"), ("convergence_rate", "if_identified"),
)


@pytest.fixture(scope="module")
def shard():
    """2F1(z=-1) log(2) shard with interior (1, 1, 3)."""
    from dreamer.configs.system import sys_config
    from dreamer.extraction.extractor import ShardExtractor
    from dreamer.loading import BaseCMF
    from ramanujantools.cmf import pFq as _rt_pFq

    old = (config.search.DEFAULT_USES_INV_T, config.extraction.STRATEGY,
           config.extraction.LOAD_SHARD_CACHE, sys_config.EXPORT_CMFS)
    config.search.DEFAULT_USES_INV_T = False
    config.extraction.STRATEGY = "heuristic"
    config.extraction.LOAD_SHARD_CACHE = False
    sys_config.EXPORT_CMFS = None
    try:
        # BaseCMF: a native type-2 walk (a type-2 pFq formatter is converted to type 1, R1).
        shards = ShardExtractor([LOG2], BaseCMF(LOG2, "pFq_2_1_-1", _rt_pFq(2, 1, -1)).to_cmf()).extract()
    finally:
        (config.search.DEFAULT_USES_INV_T, config.extraction.STRATEGY,
         config.extraction.LOAD_SHARD_CACHE, sys_config.EXPORT_CMFS) = old
    for sh in shards:
        if tuple(int(v) for v in sh.get_interior_point().values()) == (1, 1, 3):
            return sh
    raise AssertionError("log(2) shard (1,1,3) not found")


def _handler(shard, direction=(2, 1, 3), depth=None, walk_type=2):
    from ramanujantools import Position

    syms = list(shard.cmf.matrices.keys())
    return TrajectoryAttributesHandler.from_cmf(
        shard.cmf, Position(dict(zip(syms, direction))), shard.get_interior_point(),
        walk_depth=depth, walk_type=walk_type, searchable=shard,
    )


def _old_raw_walks(self, depths):
    """The previous behaviour: every request walks from 0 (reference)."""
    wanted = sorted({int(d) for d in depths})
    return dict(zip(wanted, self._traj.walk({n: 1}, wanted, {n: 0})))


def _dto_values(shard, handler):
    start = shard.get_interior_point()
    (dto,) = build_trajectory_dtos(
        handler, cmf_id="c", shard_id="s", cmf_name="c", shard_encoding_str="e",
        start=start, direction=handler._trajectory, constants=[LOG2], extra_metrics=TIER2,
    )
    row = dto.__dict__.copy()
    return {k: row[k] for k in ("delta", "identified", "p_vector", "q_vector")} | {
        k: v for k, v in (row.get("extra") or {}).items() if k != "fingerprints"
    }


class _CountingWalk:
    """Wraps ``NumericMatrix.walk``; records (start, max iteration) per call."""

    def __init__(self, monkeypatch):
        from ramanujantools.flint_core import NumericMatrix

        self.calls = []
        original = NumericMatrix.walk

        def counted(matrix, trajectory, iterations, start):
            its = [iterations] if isinstance(iterations, int) else list(iterations)
            self.calls.append((int(start[n]), max(its)))
            return original(matrix, trajectory, iterations, start)

        monkeypatch.setattr(NumericMatrix, "walk", staticmethod(counted))

    @property
    def steps(self):
        return sum(m for _, m in self.calls)


# ---------------------------------------------------------------------------
# Exactness of the products
# ---------------------------------------------------------------------------

class TestExactProducts:
    def test_checkpoints_equal_walk_from_zero(self, shard):
        """Every W(d) — reused, continued past the stored depth, and W(0) = I — equals Matrix.walk from 0 exactly."""
        from ramanujantools import Matrix

        h = _handler(shard, depth=300)
        assert h._raw_walks([0])[0] == Matrix.eye(h._traj.rows)
        depths = [0, 1, 7, 150, 151, 299, 300]
        h._raw_walks([150])                       # first a middle depth...
        got = h._raw_walks(depths)                # ...then continue / reuse
        got.update(h._raw_walks([333]))           # ...and continue beyond the stored depth
        ref = _old_raw_walks(h, depths + [333])
        for d in depths + [333]:
            assert got[d] == ref[d], d

    def test_symbolic_fallback_for_extra_symbols(self):
        """A matrix with a symbol besides n cannot be walked numerically: the
        handler falls back to ``Matrix.walk`` (no continuation) — same result."""
        from ramanujantools import Matrix

        k = sp.Symbol("k")
        m = Matrix([[0, -(n ** 2) * k], [1, n + k]])
        h = TrajectoryAttributesHandler(m, walk_depth=20, walk_type=2)
        assert not h._numeric_walk_possible()
        got = h._raw_walks([5, 9])
        ref = m.walk({n: 1}, [5, 9], {n: 0})
        assert got[5] == ref[0] and got[9] == ref[1]
        assert h._raw_walks([9])[9] == ref[1]          # served from the stored result

    def test_walk_from_shard_interior_equals_axis_by_axis_product(self, shard):
        """RD's walk from the extracted shard's interior point equals RT's ``CMF.walk`` and the product of the
        single-axis CMF matrices along the staircase path (exact, depth 20)."""
        from ramanujantools import Matrix, Position

        direction, depth = (2, 1, 3), 20
        cmf, start = shard.cmf, shard.get_interior_point()
        syms = list(cmf.matrices.keys())
        assert [str(s) for s in syms] == ["x0", "x1", "y0"]
        assert shard.in_space(start) and shard.is_valid_trajectory(Position(dict(zip(syms, direction))))

        # Independent reference: no trajectory matrix, only M_x(pos) for unit steps y0^3, x0^2, x1^1 per step
        # (y0 first keeps y0 > x0, x1 on the whole path, off the poles x_i = y0 of M_y0; any order gives the same
        # product by flatness).
        pos = {s: int(start[s]) for s in syms}
        staircase = Matrix.eye(cmf.matrices[syms[0]].rows)
        for _ in range(depth):
            for s, k in ((syms[2], direction[2]), (syms[0], direction[0]), (syms[1], direction[1])):
                for _ in range(k):
                    staircase = staircase * cmf.matrices[s].subs(pos)
                    pos[s] += 1

        rd = _handler(shard, direction=direction, depth=depth)._raw_walks([depth])[depth]
        rt = cmf.walk(Position(dict(zip(syms, direction))), depth, start)
        assert rd == rt == staircase


# ---------------------------------------------------------------------------
# Identical results to the old walk-per-request behaviour
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("walk_type, direction, depth", [(1, (2, 1, 3), 1200), (2, (1, 2, 4), 1000)])
def test_tier1_and_tier2_identical(monkeypatch, shard, walk_type, direction, depth):
    """Tier-1 / Tier-2 values (δ, p, q, identified, metrics) are identical to walking from 0 per request."""
    monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", walk_type == 1)
    new = _dto_values(shard, _handler(shard, direction, depth, walk_type))
    shard.cache.clear() if hasattr(shard.cache, "clear") else None
    monkeypatch.setattr(TrajectoryAttributesHandler, "_raw_walks", _old_raw_walks)
    old = _dto_values(shard, _handler(shard, direction, depth, walk_type))
    assert new.keys() == old.keys()
    for k in new:
        a, b = new[k], old[k]
        if isinstance(a, float) and math.isnan(a):
            assert isinstance(b, float) and math.isnan(b), k
        else:
            assert a == b, (k, a, b)


# ---------------------------------------------------------------------------
# Walk cost
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("depth", [1200])
def test_lll_identified_trajectory_walks_once_to_the_delta_depth(monkeypatch, shard, depth):
    """LLL engine: one walk to the fit depth (800 by default since R85, with the convergence depths on the way), then
    one continuation to the δ depth 1.25·800 = 1000 — never a re-walk.  The handler's own walk depth does not change
    the fit depth."""
    monkeypatch.setattr(config.identification, "ENGINE", "lll")
    counter = _CountingWalk(monkeypatch)
    h = _handler(shard, depth=depth)
    h._constant = LOG2.value_sympy
    assert h.identified()
    assert counter.steps == round(1.25 * 800)
    assert len(counter.calls) == 2


@pytest.mark.parametrize("depth", [1200])
def test_lll_unidentified_trajectory_walks_only_the_fit_depth(monkeypatch, shard, depth):
    """LLL engine: no form at the fit depth (800 by default since R85) → stop (no deeper walk, no δ walk)."""
    monkeypatch.setattr(config.identification, "ENGINE", "lll")
    counter = _CountingWalk(monkeypatch)
    h = _handler(shard, depth=depth)
    h._constant = R.pi.value_sympy                # not this shard's constant
    assert not h.identified()
    assert counter.steps == 800


def test_release_walks(shard):
    """release_walks drops the stored products; δ stays cached and recomputes to the same value."""
    h = _handler(shard, depth=400)
    h._constant = LOG2.value_sympy
    delta = h.delta()
    # walk-derived caches exist (R89: a numeric walk caches its FLINT column, ``effective_walk_flint_<d>``, and no
    # longer a sympy ``walked_<d>`` matrix)
    assert h._checkpoints and any(k.startswith(("walked_", "effective_walk_")) for k in h._utility_cache)
    h.release_walks()
    assert not h._checkpoints and not h._rt_checkpoints
    assert not any(k.startswith(("walked_", "effective_walk_")) for k in h._utility_cache)
    assert h.delta() == delta                     # cached value kept
    h.clear_cache()
    assert h.delta() == delta                     # recomputed from a fresh walk


# ---------------------------------------------------------------------------
# Walk type 1: the inverse transpose is taken in FLINT (exact), not in sympy
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction, depth", [((2, 1, 3), 7), ((1, 2, 4), 400)])
def test_walk_type_1_inverse_transpose_is_exact(shard, monkeypatch, direction, depth):
    """W^{-T} comes from FLINT (sympy's inverse is never called) and equals sympy's ``inv().T`` exactly; sympy's
    inverse cost more than the walk itself on 4F3 (validation: 790 ms vs 328 ms per trajectory)."""
    from ramanujantools import Matrix

    def forbidden(self, *a, **k):
        raise AssertionError("sympy inverse must not be used for a numeric walk")

    h = _handler(shard, direction, depth=depth, walk_type=1)
    with monkeypatch.context() as m:
        m.setattr(Matrix, "inv", forbidden)
        fast = h._walked_matrix(depth)
    ref = h._raw_walks([depth])[depth].inv().T
    assert fast is not None and fast == ref
