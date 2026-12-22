"""Tests for extraction-stage trajectory direction constraints.

Covers the pure helpers (rows / augmentation / strict mask / LP feasibility), the
orchestrator post-filter wiring, and the search-stage ``FlatlandGeometry`` confinement.
See ``context/algorithms/06_trajectory_constraints.md``.
"""

import numpy as np
import sympy as sp
import pytest

from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e
from dreamer.configs import config
from dreamer.extraction.shard import Shard
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.extraction.sampling_orchestrators.shard_sampler_orchestrator import (
    ShardSamplingOrchestrator,
)
from dreamer.extraction.samplers.raycast_sampler import RaycastPipelineSampler
from dreamer.extraction.samplers import constraints as C


pytestmark = pytest.mark.timeout(60)

SYMS5 = list(sp.symbols("x0 x1 x2 y0 y1"))
SYMS2 = list(sp.symbols("x0 x1"))


# ----------------------------------------------------------------------------
# Pure helpers
# ----------------------------------------------------------------------------

def _has_row(rows, target):
    target = np.asarray(target, dtype=np.float64)
    return any(np.allclose(r, target) for r in rows)


def test_constraint_rows_ratio_and_sign_walls():
    """x0:y1 = 12:28 gives the reduced ratio equality 3:7 (both signs) and sign walls; a negative value flips its wall."""
    rows, fixed = C.constraint_rows(SYMS5, {"x0": 12, "y1": 28})
    assert _has_row(rows, [-7, 0, 0, 0, 3])
    assert _has_row(rows, [7, 0, 0, 0, -3])
    assert _has_row(rows, [-1, 0, 0, 0, 0])
    assert _has_row(rows, [0, 0, 0, 0, -1])
    assert fixed == {0: 1, 4: 1}
    _, fixed = C.constraint_rows(SYMS5, {"x0": 12, "y1": -28})
    assert fixed == {0: 1, 4: -1}


def test_constraint_rows_single_and_zero_coordinates():
    """One coordinate gives a sign wall only; a zero value is an equality; an unknown variable raises."""
    rows, fixed = C.constraint_rows(SYMS5, {"x0": 5})
    assert rows.shape == (1, 5) and _has_row(rows, [-1, 0, 0, 0, 0]) and fixed == {0: 1}
    rows, fixed = C.constraint_rows(SYMS5, {"x2": 0})
    assert _has_row(rows, [0, 0, 1, 0, 0]) and _has_row(rows, [0, 0, -1, 0, 0]) and fixed == {2: 0}
    with pytest.raises(ValueError, match="Unknown trajectory-constraint variable"):
        C.resolve_constraint_indices(SYMS5, {"nope": 1})


def test_augment_cone_and_sign_mask():
    """No constraints -> cone unchanged; constraints append rows below the cone (or form it for the whole space);
    the sign mask drops zero and wrong-sign coordinates."""
    A = np.eye(2)
    A_aug, fixed = C.augment_cone(A, SYMS2, None)
    assert A_aug is A and fixed == {}
    A_aug, fixed = C.augment_cone(np.array([[-1.0, 0.0]]), SYMS2, {"x0": 1, "x1": 1})
    assert A_aug.shape[0] > 1 and np.allclose(A_aug[0], [-1.0, 0.0]) and fixed == {0: 1, 1: 1}
    A_aug, _ = C.augment_cone(None, SYMS2, {"x0": 1, "x1": 1})
    assert A_aug is not None and A_aug.shape[1] == 2
    samples = np.array([[1, 1], [-1, -1], [1, 0], [2, 2]])
    assert list(C.fixed_sign_mask(samples, {0: 1, 1: 1})) == [True, False, False, True]
    assert C.fixed_sign_mask(samples, {}).all()


def test_constrained_cone_feasibility():
    """The LP accepts a ratio inside the cone and rejects one whose sign conflicts with the cone."""
    quadrant = np.array([[-1.0, 0.0], [0.0, -1.0]])                     # v0, v1 >= 0
    assert C.constrained_cone_feasible(quadrant, SYMS2, {"x0": 1, "x1": 1})
    assert not C.constrained_cone_feasible(quadrant, SYMS2, {"x0": 1, "x1": -1})
    assert not C.constrained_cone_feasible(np.array([[1.0, 0.0], [0.0, -1.0]]), SYMS2, {"x0": 1, "x1": 1})


def test_zero_constraint_accepts_directions_on_the_cone_boundary():
    """Only ``v_i = 0`` constraints: any non-zero direction of the CLOSED cone on that subspace is valid (a direction
    with A·v ≤ 0 keeps an interior start inside the open shard).  The LP used to demand A·v < 0 on every wall, so it
    dropped a lower-dimensional cone and any cone that meets the subspace only on a face (BEHAVIOR_BUGS #5)."""
    syms3 = list(sp.symbols("x0 x1 x2"))
    slab = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])                  # cone v2 = 0: (0, 1, 0) is valid
    assert C.constrained_cone_feasible(slab, syms3, {"x0": 0})
    half = np.array([[-1.0, 0.0]])                                        # v0 >= 0; on v0 = 0 the ray (0, ±1)
    assert C.constrained_cone_feasible(half, SYMS2, {"x0": 0})
    quadrant = np.array([[-1.0, 0.0], [0.0, -1.0]])                       # v0, v1 >= 0; on v0 = 0 the ray (0, 1)
    assert C.constrained_cone_feasible(quadrant, SYMS2, {"x0": 0})
    pointed = np.array([[-1.0, 1.0], [-1.0, -1.0]])                       # |v1| <= v0: on v0 = 0 only v = 0
    assert not C.constrained_cone_feasible(pointed, SYMS2, {"x0": 0})


# ----------------------------------------------------------------------------
# Orchestrator post-filter wiring
# ----------------------------------------------------------------------------

@pytest.fixture
def cmf_2d():
    return rt_pFq(1, 1, sp.Integer(1))


def test_orchestrator_post_filters_sign_violations(monkeypatch, cmf_2d):
    """With TRAJECTORY_CONSTRAINTS only directions with the required signs survive sampling."""
    symbols = list(cmf_2d.matrices.keys())

    def _fake_harvest(self, _compute_n_samples, exact=False):
        return np.array([[1, 1], [-1, -1], [1, 0], [2, 2]])

    monkeypatch.setattr(RaycastPipelineSampler, "harvest", _fake_harvest)
    monkeypatch.setattr(
        config.extraction, "TRAJECTORY_CONSTRAINTS",
        {str(symbols[0]): 1, str(symbols[1]): 1},
    )

    s0 = symbols[0]
    shard = Shard(cmf_2d, e, [Hyperplane(s0, symbols)], [1],
                  Position({symbols[0]: sp.Integer(0), symbols[1]: sp.Integer(0)}),
                  Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(0)}))
    orch = ShardSamplingOrchestrator(shard, sampling_method="raycast")
    sampled = orch.sample_trajectories(lambda d: d)

    # Only the strictly-positive same-sign directions survive.  sample_trajectories
    # returns a deterministically-ordered list; compare as sets (content, not order).
    assert set(sampled) == {
        Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)}),
        Position({symbols[0]: sp.Integer(2), symbols[1]: sp.Integer(2)}),
    }


# ----------------------------------------------------------------------------
# FlatlandGeometry confinement (search stage) — needs lattice backend (rama env)
# ----------------------------------------------------------------------------

def test_flatland_geometry_confined_to_ratio(monkeypatch, cmf_2d):
    """Flatland search is confined to the ratio line v0 = v1 with the required sign."""
    from dreamer.search.methods.flatland.geometry import FlatlandGeometry

    symbols = list(cmf_2d.matrices.keys())
    monkeypatch.setattr(
        config.extraction, "TRAJECTORY_CONSTRAINTS",
        {str(symbols[0]): 1, str(symbols[1]): 1},
    )
    # Half-space recession cone v0 >= 0 (-v0 <= 0); the ratio v0 = v1 collapses it to 1D.
    A = np.array([[-1.0, 0.0]])
    b = np.array([0.0])
    shard = Shard.from_matrices(
        cmf_2d, e, A, b,
        Position({symbols[0]: sp.Integer(0), symbols[1]: sp.Integer(0)}),
    )
    geom = FlatlandGeometry(shard)

    assert geom.d_flat == 1  # one ratio equality removed one dimension
    # The 1D flatland basis spans the (1,1) ray; +z is in, -z (wrong sign) is out.
    z_in = np.array([1])
    if not geom.is_inside(z_in):
        z_in = np.array([-1])  # basis sign is arbitrary; pick the in-cone orientation
    assert geom.is_inside(z_in)
    assert not geom.is_inside(-z_in)
    v = geom.Z_reduced @ z_in
    assert v[0] == v[1] and v[0] != 0  # exactly on the ratio, non-zero
