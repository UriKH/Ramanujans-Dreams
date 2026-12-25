"""
SimulatedAnnealingMod — search-stage module driving :class:`SimulatedAnnealingSearch`.

For each unique shard (deduplicated by ``shard_id`` across all constants) it
opens a ``worker_pool`` writing ``EXPORT_SEARCH_RESULTS/<shard_id>.jsonl`` and
runs simulated annealing **once per identified constant**, then the micro-climb
finalization and the shard consolidation pass.  A constant for which no seed
identifies is logged and skipped.

Shards are independent searches, so when the cores allow, several run at once,
each in its own process with its own eval pool (``ANNEAL_CONCURRENT_SHARDS``,
see :mod:`shard_concurrency`); every shard's rows are the same as when run one
after another.
"""

import os
from collections import defaultdict
from typing import Dict, List, Optional, Set

from dreamer.search.methods.flatland.evaluator import EvalStats, log_eval_stats
from dreamer.configs import config
from dreamer.utils.lru import make_handler_cache
from dreamer.configs.system import sys_config
from dreamer.configs.logging import logging_config
from dreamer.extraction.shard import Shard
from dreamer.search.methods.annealing import SimulatedAnnealingSearch, NoInitialIdentification
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.search.methods.flatland.parallel_eval import make_shared_eval_pool
from dreamer.utils.constants.constant import Constant
from dreamer.utils.logger import Logger
from dreamer.utils.schemes.module import CatchErrorInModule
from dreamer.utils.schemes.searcher_scheme import SearcherModScheme
from dreamer.search.searchers.micro_climb_finalize import finalize_best_trajectories
from dreamer.search.searchers.shard_concurrency import plan_shards, run_shards
from dreamer.search.searchers.shard_consolidation import consolidate_shard, start_consolidation
from dreamer.search.searchers.deep_rewalk import deep_rewalk_shard, start_deep_rewalk
from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids
from dreamer.utils.ui.tqdm_config import SmartTQDM
from dreamer.utils import monitoring
from dreamer.utils.multi_processing import (
    sink_item_dto,
    load_seed_trajectories,
    load_seen_trajectories_for_search,
    repair_trailing_fragment,
    worker_pool,
    write_jsonl_line,
)

search_config = config.search


class SimulatedAnnealingMod(SearcherModScheme):
    """Search module — per-shard, per-constant simulated annealing."""

    def __init__(self, priorities, use_LIReC: bool = True):
        """
        Register the module with its searchables.
        :param priorities: ``Dict[Constant, List[Shard]]`` — shards that passed
            analysis for each constant.
        :param use_LIReC: Whether to use LIReC for constant identification.
        """
        super().__init__(
            priorities,
            use_LIReC,
            name="SimulatedAnnealing",
            description="Search module — simulated annealing with Tier-1 DTO output",
            version="1.0.0",
        )

    @CatchErrorInModule(fatal=True)
    def execute(self) -> None:
        """
        Run the search over all unique shards — sequentially, or several shard processes at once when
        :func:`plan_shards` allows (failed shards are logged as a warning).
        """
        if not self.searchables:
            return

        os.makedirs(sys_config.EXPORT_SEARCH_RESULTS, exist_ok=True)


        shard_identified: Dict[str, Set[Constant]] = defaultdict(set)
        shard_by_id: Dict[str, Shard] = {}
        for const, shards in self.priorities.items():
            for shard in shards:
                _, shard_id, _ = derive_cmf_and_shard_ids(shard)
                shard_by_id[shard_id] = shard
                shard_identified[shard_id].add(const)

        # Shards are independent searches: run several at once when the cores
        # allow (see shard_concurrency); each shard's result is unchanged.
        plan = plan_shards(
            len(shard_by_id), [len(s.cmf.matrices) for s in shard_by_id.values()],
            requested=search_config.ANNEAL_CONCURRENT_SHARDS,
            workers_per_shard=search_config.ANNEAL_WORKERS_PER_SHARD,
        )
        if plan.concurrent <= 1:
            for shard_id, shard in SmartTQDM(
                shard_by_id.items(),
                desc="Simulated annealing in shards: ",
                **sys_config.TQDM_CONFIG,
            ):
                identified_consts = list(shard_identified[shard_id])
                self._run_shard(shard, identified_consts)
            return

        # Each shard's JSONL size before any attempt: a shard re-run after its process
        # died seeds from that part only (see run_annealing_shard), so it searches as
        # if it had not been interrupted.  A torn last line is cut first: the first
        # attempt cuts it too, so a size measured before the cut would also cover the
        # first attempt's rows (R102 #15).
        def size_now(sid: str) -> int:
            """
            Current size in bytes of a shard's JSONL, after cutting a torn last line.
            :param sid: Shard id.
            :return: The size, 0 when the file is missing.
            """
            path = os.path.join(sys_config.EXPORT_SEARCH_RESULTS, f"{sid}.jsonl")
            repair_trailing_fragment(path)
            return os.path.getsize(path) if os.path.exists(path) else 0
        jobs = [(shard_id, (shard, list(shard_identified[shard_id]), self.use_LIReC, size_now(shard_id)))
                for shard_id, shard in shard_by_id.items()]
        bar = SmartTQDM(total=len(jobs), desc="Simulated annealing in shards: ", **sys_config.TQDM_CONFIG)
        try:
            outcome = run_shards(run_annealing_shard, jobs, plan, label="Simulated annealing",
                                 on_done=lambda _sid: bar.update(1))
        finally:
            bar.close()
        failed = {sid: why for sid, why in outcome.items() if why != "ok"}
        if failed:
            Logger(
                f"Simulated annealing: {len(failed)} of {len(jobs)} shard(s) failed: "
                + "; ".join(f"{sid}: {why}" for sid, why in failed.items()),
                Logger.Levels.warning,
            ).log()

    def _run_shard(
        self,
        shard: Shard,
        identified_consts: List[Constant],
    ) -> None:
        """
        Run SA for each identified constant of a single shard (sequential path).
        :param shard: The shard.
        :param identified_consts: Constants the shard passed analysis for.
        """
        run_annealing_shard(shard, identified_consts, self.use_LIReC)


def run_annealing_shard(shard: Shard, identified_consts: List[Constant], use_LIReC: bool,
                        seed_upto: Optional[int] = None) -> str:
    """
    Run SA for each identified constant of a single shard (whole per-shard pipeline).

    Builds the shard's geometry, eval pool and result writer, runs every
    constant, then the micro-climb finalisation.  Module-level so a shard
    process of a concurrent run (:mod:`shard_concurrency`) executes exactly the
    code the sequential loop runs.

    :param shard: The shard to search.
    :param identified_consts: Constants the shard passed analysis for.
    :param use_LIReC: Whether to use LIReC for identification.
    :param seed_upto: Size in bytes of the shard's JSONL before its first attempt.
        SA seeds come only from that part of the file, so a re-run after a killed
        attempt searches exactly as the uninterrupted run (the attempt's rows still
        serve as cached walks).  ``None``: seed from the whole file (one attempt).
    :return: The shard id (for the concurrent scheduler's bookkeeping).
    """
    cmf_id, shard_id, shard_encoding_str = derive_cmf_and_shard_ids(shard)
    Logger(
        f"Starting Simulated Annealing search on shard {shard_id} (cmf={cmf_id})",
        Logger.Levels.debug,
    ).log()
    output_path = os.path.join(sys_config.EXPORT_SEARCH_RESULTS, f"{shard_id}.jsonl")
    repair_trailing_fragment(output_path)
    seen_trajectories = load_seen_trajectories_for_search(output_path, shard_id)
    seed_rows = (None if seed_upto is None
                 else load_seed_trajectories(output_path, shard_id, seed_upto))
    rewalk_t0 = start_deep_rewalk()           # R96: settings checked; the shard's search clock
    start_consolidation(output_path)          # shard consolidation pass: column files for this shard

    handler_cache = make_handler_cache()

    # Build the flatland geometry (integer nullspace + LLL/BKZ reduction) and
    # interior start ONCE per shard — both are constant-independent.  The
    # persistent per-shard process pool (shard+start handed in once) is reused
    # across every constant and every annealing step for the neighbour walks.
    geom = FlatlandGeometry(shard)
    start = shard.get_interior_point()
    eval_pool, pq_manager = make_shared_eval_pool(
        shard, start, search_config.ANNEAL_NUM_EVAL_WORKERS
    )

    try:
        with Logger.watchdog(
            f"Simulated Annealing shard search (shard {shard_id})",
            logging_config.WATCHDOG_TRAJECTORY_SECONDS,
            detail=lambda: f"shard={shard_id} cmf={cmf_id}",
        ), worker_pool(
            worker_fn=sink_item_dto,
            writer_fn=write_jsonl_line,
            output_path=output_path,
        ) as push:
            for const in identified_consts:
                method = SimulatedAnnealingSearch(shard, const, use_LIReC=use_LIReC)
                stats = EvalStats(seen_trajectories, const.name)
                try:
                    with monitoring.shard(shard_id, const):
                        method.run(
                            constant=const,
                            cmf_id=cmf_id,
                            shard_id=shard_id,
                            shard_encoding_str=shard_encoding_str,
                            sink=push,
                            seen_trajectories=seen_trajectories,
                            handler_cache=handler_cache,
                            stats=stats,
                            geom=geom,
                            start=start,
                            pool=eval_pool,
                            seed_trajectories=seed_rows,
                        )
                except NoInitialIdentification as e:
                    Logger(str(e), Logger.Levels.warning).log()
                    continue
                finally:
                    method.discard_lookahead()    # also when the run raised: the pool serves the whole shard
                    log_eval_stats("Simulated Annealing", shard_id, const.name, stats,
                                   lookahead=getattr(method, "lookahead_stats", None))

        # Assurance endgame on the best-δ trajectory(ies): no-op unless
        # ENABLE_MICRO_HILL_CLIMB.  Runs after the result writer has flushed the
        # JSONL, while geom / start / eval_pool are still alive.
        finalize_best_trajectories(
            shard=shard,
            identified_consts=identified_consts,
            geom=geom,
            start=start,
            eval_pool=eval_pool,
            cmf_id=cmf_id,
            shard_id=shard_id,
            shard_encoding_str=shard_encoding_str,
            output_path=output_path,
        )
        # shard consolidation pass (no-op unless rows recorded columns)
        consolidate_shard(output_path, identified_consts, pool=eval_pool, shard=shard,
                          shard_encoding_str=shard_encoding_str)
        # R96 end-of-shard deep re-walk of the finalists (no-op unless DEEP_REWALK)
        deep_rewalk_shard(shard, identified_consts, output_path, started=rewalk_t0, pool=eval_pool)
    finally:
        if eval_pool is not None:
            eval_pool.close()
            eval_pool.join()
        if pq_manager is not None:
            pq_manager.shutdown()

    Logger(
        f"Finished Simulated Annealing search on shard {shard_id}",
        Logger.Levels.debug,
    ).log()
    return shard_id
