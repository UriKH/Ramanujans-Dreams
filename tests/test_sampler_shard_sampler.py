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
