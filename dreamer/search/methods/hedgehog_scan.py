"""
Hedgehog scan: sample many trajectories of a shard from its interior point(s) and evaluate them all.

``SerialSearcher.sample_pairs`` (sampling only) feeds the hedgehog searcher module and the analysis stage;
``SerialSearcher.search`` (sampling + evaluation) is deprecated.
"""
from dreamer.configs.system import sys_config
from dreamer.utils.multi_processing import create_pool
from dreamer.extraction.samplers import ShardSamplingOrchestrator
from dreamer.utils.schemes.searcher_scheme import SearchMethod
from dreamer.utils.storage.storage_objects import DataManager, SearchVector, SearchData
from dreamer.configs import config
from dreamer.extraction.shard import Shard
from dreamer.utils.deprecation import warn_deprecated

import mpmath as mp
from functools import partial
from typing import Optional, Callable, List, Tuple, cast
from ramanujantools import Position


search_config = config.search


class SerialSearcher(SearchMethod):
    """
    Naive trajectory searcher: samples trajectories of a shard from its start point(s) ("hedgehog" of rays) and
    evaluates every (trajectory, start) pair.
    """

    def __init__(self,
                 space: Shard,
                 constant,  # sympy constant or mp.mpf
                 data_manager: DataManager = None,
                 share_data: bool = True,
                 use_LIReC: bool = True):
        """
        Store the shard and the data manager; parallel evaluation follows ``search_config.PARALLEL_SEARCH``.
        :param space: The searchable to search in.
        :param constant: The constant to look for in the subspace.
        :param data_manager: The data manager to store search results in.
            If no data manager is provided, a new one will be created, and it will not be shared.
        :param share_data: If true, the data manager will be shared between searchables, otherwise it will be cloned.
        :param use_LIReC: Use LIReC to identify constants within the searchable.
        """
        super().__init__(space, constant, use_LIReC, data_manager, share_data)
        self.data_manager = data_manager if data_manager else DataManager(use_LIReC, searchable_space=self.space)
        self.parallel = search_config.PARALLEL_SEARCH

    def search(self,
               starts: Optional[Position | List[Position]] = None,
               find_limit: bool = True,
               find_eigen_values: bool = True,
               find_gcd_slope: bool = True,
               trajectory_generator: Callable[[int], int] = search_config.NUM_TRAJECTORIES_FROM_DIM
               ) -> DataManager:
        """
        Sample trajectories and evaluate every (trajectory, start) pair not yet in the data manager (deprecated; use
        :class:`SearcherModV1`).
        :param starts: Start point(s) within the searchable; defaults to the shard's interior point.
        :param find_limit: If true, compute the limit of the trajectory matrix.
        :param find_eigen_values: If true, compute the eigenvalues of the trajectory matrix.
        :param find_gcd_slope: If true, compute the GCD slope.
        :param trajectory_generator: A function that given the dimension of the searchable,
            returns the number of trajectories to sample.
        :raises ValueError: If no start point is given and the shard has no interior point.
        :return: The data manager containing the search results.
        """
        warn_deprecated("SerialSearcher.search", "SearcherModV1 (SerialSearcher.sample_pairs is not deprecated)")
        if not starts:
            starts = self.space.get_interior_point()
        if starts is None:
            raise ValueError('Search requires at least one valid start point')
        starts_list: List[Position]
        if isinstance(starts, list):
            starts_list = []
            for s in starts:
                starts_list.append(cast(Position, s))
        else:
            starts_list = [cast(Position, starts)]

        trajectories = ShardSamplingOrchestrator(self.space).sample_trajectories(trajectory_generator)

        pairs = [(t, start) for start in starts_list for t in trajectories if
                 SearchVector(start, t) not in self.data_manager]

        if self.parallel:
            results = []
            from dreamer.utils.ui.tqdm_config import SmartTQDM

            with create_pool("legacy search pool") as pool:
                process_data = partial(
                    self.space.compute_trajectory_data_from_tup,
                    use_LIReC=self.use_LIReC,
                    find_limit=find_limit,
                    find_eigen_values=find_eigen_values,
                    find_gcd_slope=find_gcd_slope
                )

                iterator = pool.imap_unordered(process_data, pairs)
                for r in SmartTQDM(
                    iterator, total=len(pairs), desc="Evaluating trajectories", **sys_config.TQDM_CONFIG
                ):
                    results.append(r)

            for res in results:
                if res is not None:
                    res_data = cast(SearchData, res)
                    res_data.gcd_slope = mp.mpf(res_data.gcd_slope) if res_data.gcd_slope else None
                    if isinstance(res_data.delta, str):
                        res_data.delta = mp.mpf(res_data.delta)
                    self.data_manager[res_data.sv] = res_data
        else:
            for t, start in pairs:
                sd = self.space.compute_trajectory_data(
                    t, start,
                    use_LIReC=self.use_LIReC,
                    find_limit=find_limit,
                    find_eigen_values=find_eigen_values,
                    find_gcd_slope=find_gcd_slope
                )
                self.data_manager[sd.sv] = sd
        return self.data_manager

    def sample_pairs(
        self,
        starts: Optional[Position | List[Position]] = None,
        trajectory_generator: Callable[[int], int] = search_config.NUM_TRAJECTORIES_FROM_DIM,
        sampling_method: Optional[str] = None,
    ) -> List[Tuple[Position, Position]]:
        """
        Sample trajectories of the shard and pair them with every start point — no evaluation. Callers (the hedgehog
        searcher module, the analysis stage) build a ``TrajectoryAttributesHandler`` per pair themselves.
        :param starts: Starting point(s) inside the shard; defaults to ``self.space.get_interior_point()``.
        :param trajectory_generator: Callable mapping shard dimension → number of sampled trajectories.
        :param sampling_method: Optional trajectory-sampling engine override (``raycast`` / ``discrete`` / ``pt``)
            forwarded to :class:`ShardSamplingOrchestrator`; ``None`` uses ``search_config.SAMPLING_METHOD``. The
            analysis stage passes ``analysis_config.SAMPLING_METHOD`` so it can use its own engine.
        :raises ValueError: If no start point is given and the shard has no interior point.
        :return: ``(trajectory, start)`` pairs, all trajectories for each start.
        """
        if starts is None:
            starts = self.space.get_interior_point()
        if starts is None:
            raise ValueError("sample_pairs requires at least one valid start point")
        starts_list: List[Position] = starts if isinstance(starts, list) else [starts]
        trajectories = ShardSamplingOrchestrator(
            self.space, sampling_method=sampling_method
        ).sample_trajectories(trajectory_generator)
        return [(t, s) for s in starts_list for t in trajectories]
