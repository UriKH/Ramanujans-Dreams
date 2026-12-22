"""
Abstract interface for sampling trajectories of a searchable space.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, List, TYPE_CHECKING

from ramanujantools import Position

if TYPE_CHECKING:
    from dreamer.utils.schemes.searchable import Searchable


class SamplingOrchestrator(ABC):
    """Abstract trajectory sampler bound to a searchable space."""

    def __init__(self, searchable: "Searchable"):
        """
        :param searchable: The space whose trajectories are sampled.
        """
        self.searchable = searchable

    @abstractmethod
    def sample_trajectories(self, compute_n_samples: Callable[[int], int] | int, *, exact: bool = False) -> List[Position]:
        """
        Sample valid trajectories for the owning searchable.
        :param compute_n_samples: An integer quota, or a callable ``dimension -> quota``.
        :param exact: If true, ask the sampler for exactly the callable's count (no cone-volume scaling).
        :return: The sampled trajectories.
        """
        raise NotImplementedError()
