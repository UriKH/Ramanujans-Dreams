"""ShardSamplingOrchestrator: turns sampler output into trajectories of the shard."""
import numpy as np
import sympy as sp
import pytest

from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.extraction.shard import Shard
from dreamer.extraction.samplers.raycast_sampler import RaycastPipelineSampler
from dreamer.extraction.samplers.sphere_sampler import PrimitiveSphereSampler
from dreamer.extraction.sampling_orchestrators.shard_sampler_orchestrator import ShardSamplingOrchestrator


pytestmark = pytest.mark.timeout(60)


@pytest.fixture
def cmf_2d():
    return rt_pFq(1, 1, sp.Integer(1))


@pytest.fixture
def symbols(cmf_2d):
    return list(cmf_2d.matrices.keys())


def _position(symbols, values):
    return Position({sym: sp.sympify(v) for sym, v in zip(symbols, values)})


def test_shard_sampler_translates_pipeline_output(monkeypatch, cmf_2d, symbols):
    """Sampler rows become integer Positions per symbol; the quota callable gets the dimension; exact is forwarded."""
    requested = [None]
    seen_exact = []

    def _fake_harvest(self, compute_n_samples, exact=False):
        seen_exact.append(exact)
        requested[0] = compute_n_samples(self.d_orig)
        return np.array([[1.9, -2.2], [3.0, 4.0]])

    monkeypatch.setattr(RaycastPipelineSampler, "harvest", _fake_harvest)

    s0 = symbols[0]
    hps = [Hyperplane(s0, symbols)]
    shard = Shard(cmf_2d, e, hps, [1], _position(symbols, [0, 0]), _position(symbols, [1, 0]))
    # Pin the raycast engine: this test monkeypatches RaycastPipelineSampler.harvest, so it
    # must use that engine regardless of the production default (search_config.SAMPLING_METHOD).
    sampler = ShardSamplingOrchestrator(shard, sampling_method="raycast")

    sampled = sampler.sample_trajectories(lambda d: d * 4)

    assert requested[0] == 8
    # sample_trajectories returns a deterministically-ordered list; this test
    # checks content, not order, so compare as sets.
    assert set(sampled) == {
        Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(-2)}),
        Position({symbols[0]: sp.Integer(3), symbols[1]: sp.Integer(4)}),
    }
    sampler.sample_trajectories(lambda d: d, exact=True)
    assert seen_exact == [False, True]


def test_whole_space_shard_uses_zero_constraint_matrix(monkeypatch, cmf_2d, symbols):
    """A whole-space shard samples with the sphere sampler in the CMF's dimension."""
    observed_dim = [None]

    def _fake_harvest(self, _compute_n_samples, exact=False):
        assert exact is False
        observed_dim[0] = self.d
        return np.array([[1, 0]])

    monkeypatch.setattr(PrimitiveSphereSampler, "harvest", _fake_harvest)

    shard = Shard(cmf_2d, e, [], [], _position(symbols, [0, 0]))
    trajectories = ShardSamplingOrchestrator(shard).sample_trajectories(lambda _d: 1)

    assert observed_dim[0] == 2
    assert len(trajectories) == 1


# ---------------------------------------------------------------------------
# R75 (lazy orthogonality defect): the defect of Z is recorded when the shard's sampler is built
# ---------------------------------------------------------------------------

def _skewed_shard(cmf_3d):
    """A 3D shard on the plane x + 2y + 3z = 0 (an equality pair) with two inequalities: its flatland basis is not
    orthogonal (defect ≈ 1.035)."""
    syms = list(cmf_3d.matrices.keys())
    A = np.array([[1, 2, 3], [-1, -2, -3], [-1, 0, 0], [0, -1, 1]], dtype=np.float64)
    return Shard.from_matrices(cmf_3d, e, A, np.zeros(4), _position(syms, [0, 0, 0]))


@pytest.mark.parametrize("method", ["pt", "discrete"])
def test_orchestrator_records_the_defect_of_the_shards_own_walls(method):
    """The lattice walkers condition the shard's own cone with β_max = 25: the defect of that Z is stored on the
    shard, equal to the direct computation."""
    from dreamer.utils.storage.atlas_writer import _compute_orthogonality_defect

    shard = _skewed_shard(rt_pFq(2, 1, sp.Integer(-1)))
    assert shard.orthogonality_defect is None
    ShardSamplingOrchestrator(shard, sampling_method=method)
    expected = _compute_orthogonality_defect(shard.A)
    assert expected > 1.0
    assert shard.orthogonality_defect == expected


def test_orchestrator_records_no_defect_for_an_augmented_cone_or_the_raycaster(monkeypatch):
    """Trajectory constraints augment the cone (a different Z) and the raycaster uses β_max = 10: neither is the
    stored defect's definition, so nothing is recorded."""
    from dreamer.configs import config

    cmf = rt_pFq(2, 1, sp.Integer(-1))
    shard = _skewed_shard(cmf)
    ShardSamplingOrchestrator(shard, sampling_method="raycast")
    assert shard.orthogonality_defect is None

    monkeypatch.setattr(config.extraction, "TRAJECTORY_CONSTRAINTS", {str(list(cmf.matrices)[0]): 1})
    ShardSamplingOrchestrator(shard, sampling_method="pt")
    assert shard.orthogonality_defect is None


def test_orchestrator_records_defect_one_for_the_whole_space(cmf_2d, symbols):
    """A whole-space shard (Z = identity) has defect 1.0."""
    shard = Shard(cmf_2d, e, [], [], _position(symbols, [0, 0]))
    ShardSamplingOrchestrator(shard, sampling_method="pt")
    assert shard.orthogonality_defect == 1.0
