"""
Sampler of primitive integer points in a ball, used for whole-space (unconstrained) shards.
"""
from dreamer.extraction.utils.fast_gcd import get_gcd_of_array
from dreamer.utils.rand import np
from .sampler import Sampler
from dreamer.utils.logger import Logger

from scipy.special import gamma, zeta
from numba import njit
from typing import Callable


@njit(cache=True)
def check_points(points, R_sq):
    """
    Filters a batch of integer points to the non-zero primitive points inside the ball.
    :param points: ``(n, d)`` integer array.
    :param R_sq: Squared ball radius.
    :return: A boolean mask: ``True`` where ``0 < ||p||^2 <= R_sq`` and ``gcd(p) == 1``.
    """
    n, d = points.shape
    mask = np.zeros(n, dtype=np.bool_)

    for i in range(n):
        norm_sq = 0.0
        for j in range(d):
            norm_sq += points[i, j] * points[i, j]
        if norm_sq > R_sq or norm_sq == 0:
            continue

        if get_gcd_of_array(points[i]) == 1:
            mask[i] = True

    return mask


class PrimitiveSphereSampler(Sampler):
    """
    Samples distinct primitive integer points approximately uniformly in a ``d``-dimensional ball whose radius is sized to
    hold the requested number of primitive points.
    """

    def __init__(self, d, batch_size=100_000, *, seed: int = -1):
        """
        :param d: Dimension of the ball.
        :param batch_size: Number of candidate points drawn per batch.
        :param seed: RNG seed for reproducibility (see :func:`dreamer.utils.rand.derive_seed`);
            ``< 0`` uses OS entropy (nondeterministic).
        """
        super().__init__(d)
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed if seed >= 0 else None)

    def compute_radius(self, n_samples):
        """
        Estimates the radius of a ball holding ``n_samples`` primitive points: the ball volume times the density of
        primitive points ``1/zeta(d)``, with a 20% safety margin, rounded up.
        :param n_samples: Number of primitive points the ball should hold.
        :return: The ball radius.
        """
        # Vol_unit = pi^(d/2) / gamma(d/2 + 1)
        vol_unit_ball = (np.pi ** (self.d / 2.0)) / gamma(self.d / 2.0 + 1.0)
        density = 1.0 / zeta(self.d) if self.d > 1 else 1.0
        R = (n_samples / (vol_unit_ball * density)) ** (1.0 / self.d)
        return np.ceil(R * 1.2)   # make sure to take a big enough buffer

    def harvest(self, compute_n_samples: Callable[[int], int] | int, exact: bool = True):
        """
        Samples distinct primitive integer points in the ball: uniform points of the continuous ball, jittered by
        ``U(-0.5, 0.5)`` per coordinate and rounded, kept when non-zero, inside the ball and primitive.
        :param compute_n_samples: An integer quota, or a callable ``d -> quota`` (no volume scaling: the whole space
            is sampled).
        :param exact: Truncate to the quota (the loop already stops at the quota, so this is a no-op in practice).
        :return: An ``(n_samples, d)`` int64 array of distinct primitive points (empty when the quota is <= 0).
        """
        n_samples = compute_n_samples if type(compute_n_samples) is int else compute_n_samples(self.d)
        if n_samples <= 0:
            return np.empty((0, self.d), dtype=np.int64)
        R = self.compute_radius(n_samples)
        R_sq = R * R

        Logger(
            f"Sampling {n_samples} primitive points in {self.d}D Sphere (R={R:.2f})...", Logger.Levels.debug
        ).log()

        collected = set()

        while len(collected) < n_samples:
            # generate candidates
            raw = self.rng.standard_normal((self.batch_size, self.d))
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            dirs = raw / norms
            u = self.rng.random((self.batch_size, 1))
            radii = R * (u ** (1.0 / self.d))
            continuous_pts = dirs * radii
            noise = self.rng.uniform(-0.5, 0.5, size=(self.batch_size, self.d))
            candidates = np.round(continuous_pts + noise).astype(np.int64)

            # filtering
            mask = check_points(candidates, R_sq)
            valid_batch = candidates[mask]

            # update
            for p in valid_batch:
                collected.add(tuple(p))
                if len(collected) >= n_samples:
                    break
        result = np.array(list(collected))
        if exact and len(result) > n_samples:
            result = result[:n_samples]
        return result
