"""Raycast sampling pipeline (SAMPLING_METHOD='raycast'): guide rays explore all directions, and the harvest
returns exactly the requested quota without directions longer than MAX_TRAJECTORY_LENGTH."""
import numpy as np
import pytest

from dreamer.extraction.samplers.raycast_sampler import RaycastPipelineSampler
from dreamer.extraction.samplers.raycaster import _guide_rays_mcmc


pytestmark = pytest.mark.timeout(60)


def _assert_directional_exploration(rays: np.ndarray) -> None:
    norms = np.linalg.norm(rays, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)

    # A healthy exploration should avoid collapsing into one narrow direction.
    mean_abs = np.abs(np.mean(rays, axis=0))
    assert np.max(mean_abs) < 0.35

    variances = np.var(rays, axis=0)
    assert float(np.min(variances)) > 0.03


def test_mcmc_guide_rays_are_spread_and_unit_norm():
    """MCMC guide rays are unit vectors spread over all directions (no collapse to one direction)."""
    np.random.seed(0)
    rays = _guide_rays_mcmc(
        d_flat=3,
        B=np.empty((0, 3), dtype=np.float64),
        start_pos=np.array([1.0, 0.0, 0.0]),
        target_rays=160,
        mix_steps=20,
    )

    _assert_directional_exploration(rays)


def test_pipeline_harvest_exact_mode_uses_callable_quota(monkeypatch):
    """exact=True returns exactly the callable quota even when the raycaster yields more."""
    monkeypatch.setattr(
        "dreamer.extraction.samplers.raycast_sampler.HyperSpaceConditioner.process",
        lambda self: (np.eye(3, dtype=np.int64), np.empty((0, 3), dtype=np.float64), np.eye(3, dtype=np.int64)),
    )
    monkeypatch.setattr("dreamer.extraction.samplers.raycast_sampler.RaycastPipelineSampler._verify_uniformity", lambda *args, **kwargs: None)
    monkeypatch.setattr("dreamer.extraction.samplers.raycast_sampler.search_config.MAX_TRAJECTORY_LENGTH", 10000)

    a_prime = np.eye(3, dtype=np.float64)
    sampler = RaycastPipelineSampler(a_prime)


    def _fake_harvest(self, target_rays, R_max, max_per_ray=1):
        rays = np.arange(0, (target_rays + 6) * self.d_orig, dtype=np.int64).reshape(target_rays + 6, self.d_orig)
        return rays

    monkeypatch.setattr("dreamer.extraction.samplers.raycast_sampler.RayCastingSamplingMethod.harvest", _fake_harvest)

    rays = sampler.harvest(lambda d: 11, exact=True)
    assert rays.shape == (11, 3)


def test_pipeline_harvest_filters_vectors_above_max_norm(monkeypatch):
    """Directions longer than MAX_TRAJECTORY_LENGTH are never returned."""
    monkeypatch.setattr(
        "dreamer.extraction.samplers.raycast_sampler.HyperSpaceConditioner.process",
        lambda self: (np.eye(3, dtype=np.int64), np.empty((0, 3), dtype=np.float64), np.eye(3, dtype=np.int64)),
    )
    monkeypatch.setattr("dreamer.extraction.samplers.raycast_sampler.RaycastPipelineSampler._verify_uniformity", lambda *args, **kwargs: None)
    monkeypatch.setattr("dreamer.extraction.samplers.raycast_sampler.RaycastPipelineSampler._calculate_R_max", lambda *args, **kwargs: 0.0)
    monkeypatch.setattr("dreamer.extraction.samplers.raycast_sampler.search_config.MAX_TRAJECTORY_LENGTH", 2)

    a_prime = np.eye(3, dtype=np.float64)
    sampler = RaycastPipelineSampler(a_prime)

    def _fake_harvest(self, target_rays, R_max, max_per_ray=1):
        assert target_rays >= 4
        return np.array(
            [[1, 0, 0], [2, 0, 0], [0, 0, 3], [0, 4, 0]],
            dtype=np.int64,
        )

    monkeypatch.setattr("dreamer.extraction.samplers.raycast_sampler.RayCastingSamplingMethod.harvest", _fake_harvest)

    rays = sampler.harvest(4, exact=True)

    assert rays.shape == (2, 3)
    assert np.all(np.linalg.norm(rays, axis=1) <= 2)

