"""
Abstract base class of the trajectory samplers.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


class Sampler(ABC):
    """Abstract trajectory sampler: harvests primitive integer directions in a ``d``-dimensional sampling space."""

    #: The reduced basis ``Z`` of a sampler whose conditioning defines the shard's stored orthogonality defect (the
    #: lattice walkers, ``β_max = 25``); None for the others (R75).
    defect_basis = None

    def __init__(self, d: int):
        """
        :param d: Dimension of the sampling space (after conditioning, for the cone samplers); it is the argument
            passed to a callable quota.
        """
        self.d = d

    @abstractmethod
    def harvest(self, compute_n_samples: Callable[[int], int] | int, exact: bool = False) -> np.ndarray:
        """
        Sample valid points in the defined space.
        :param compute_n_samples: Number of points to sample as a function of the dimension ``d``, or a direct
            integer quota (how each sampler scales either is described in its own ``harvest``).
        :param exact: If true, use the callable's count as-is (no cone-volume scaling) and aim for exactly that
            quota when possible.
        :return: An ``(n, d_orig)`` integer array of sampled primitive directions.
        """
        raise NotImplementedError()
