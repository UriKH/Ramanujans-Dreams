"""
HybridSPSAMod — search-stage module driving :class:`HybridSPSASearch`.

Mirrors :class:`GradientAscentMod` (the modern DTO/JSONL pipeline): for each
unique shard (deduplicated by ``shard_id`` across all constants) it opens a
``worker_pool`` writing ``EXPORT_SEARCH_RESULTS/<shard_id>.jsonl`` and runs the
hybrid SPSA ascent **once per identified constant**, then the micro-climb
finalization and the shard consolidation pass.  Independent shards run concurrently, each in its own process with
its own eval pool (``SPSA_CONCURRENT_SHARDS``, ``SPSA_WORKERS_PER_SHARD``; the SA shard concurrency of
``searchers/shard_concurrency.py``) — every shard's rows match a one-after-another run.  A constant whose reservoir
produces no initial identification is logged and skipped; unlike
gradient ascent, the hybrid method never raises a stall (the discrete fallback
always terminates at a well-defined discrete local maximum).
"""

import os
from collections import defaultdict
from typing import Dict, List, Set, Optional

from dreamer.search.methods.flatland.evaluator import EvalStats, log_eval_stats
from dreamer.configs import config
from dreamer.utils.lru import make_handler_cache
from dreamer.configs.system import sys_config
from dreamer.configs.logging import logging_config
from dreamer.extraction.shard import Shard
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.search.methods.flatland.parallel_eval import make_shared_eval_pool
from dreamer.search.methods.gradient_ascent.spsa_adam_ascent import (
    HybridSPSASearch,
    NoInitialIdentification,
)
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
    seed_prefix_size,
    worker_pool,
    write_jsonl_line,
)

search_config = config.search


class HybridSPSAMod(SearcherModScheme):
    """Search module — per-shard, per-constant hybrid SPSA + Adam ascent."""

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
            name="HybridSPSA",
            description="Search module — hybrid SPSA + Adam ascent with discrete fallback",
            version="1.0.0",
        )

    @CatchErrorInModule(fatal=True)
    def execute(self) -> None:
        """Run the search over all unique shards: one after another, or several at once (``SPSA_CONCURRENT_SHARDS``)."""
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

        # Shards are independent searches: run several at once when the cores allow (the SA shard concurrency,
        # searchers/shard_concurrency.py); each shard's result is unchanged.
        plan = plan_shards(
            len(shard_by_id), [len(s.cmf.matrices) for s in shard_by_id.values()],
            requested=search_config.SPSA_CONCURRENT_SHARDS,
            workers_per_shard=search_config.SPSA_WORKERS_PER_SHARD,
        )
        if plan.concurrent <= 1:
            for shard_id, shard in SmartTQDM(
                shard_by_id.items(),
                desc="Hybrid SPSA in shards: ",
                **sys_config.TQDM_CONFIG,
            ):
                run_spsa_shard(shard, list(shard_identified[shard_id]), self.use_LIReC)
            return

        # Each shard's JSONL size before any attempt: a shard re-run after its process died seeds from that part
        # only (see run_spsa_shard), so it searches as if it had not been interrupted.
        jobs = [(shard_id, (shard, list(shard_identified[shard_id]), self.use_LIReC, seed_prefix_size(shard_id)))
                for shard_id, shard in shard_by_id.items()]
        bar = SmartTQDM(total=len(jobs), desc="Hybrid SPSA in shards: ", **sys_config.TQDM_CONFIG)
        try:
            outcome = run_shards(run_spsa_shard, jobs, plan, label="Hybrid SPSA", on_done=lambda _sid: bar.update(1))
        finally:
            bar.close()
        failed = {sid: why for sid, why in outcome.items() if why != "ok"}
        if failed:
            Logger(
                f"Hybrid SPSA: {len(failed)} of {len(jobs)} shard(s) failed: "
                + "; ".join(f"{sid}: {why}" for sid, why in failed.items()),
                Logger.Levels.warning,
            ).log()


def run_spsa_shard(shard: Shard, identified_consts: List[Constant], use_LIReC: bool,
                   seed_upto: Optional[int] = None) -> str:
    """
    Run the hybrid SPSA ascent for each identified constant of a shard, then the micro-climb finalization and the
    consolidation pass. Module-level so a shard process of a concurrent run (:mod:`shard_concurrency`) executes exactly
    the code the sequential loop runs.

    :param shard: The shard.
    :param identified_consts: Constants the shard passed analysis for.
    :param use_LIReC: Whether to use LIReC for identification.
    :param seed_upto: Size in bytes of the shard's JSONL before its first attempt. Batched SPSA takes its stored seeds
        only from that part of the file, so a re-run after a killed attempt searches exactly as the uninterrupted run
        (the attempt's rows still serve as cached walks). ``None``: seed from the whole file (one attempt).
    :return: The shard id (for the concurrent scheduler's bookkeeping).
    """
    cmf_id, shard_id, shard_encoding_str = derive_cmf_and_shard_ids(shard)
    Logger(
        f"Starting Hybrid SPSA search on shard {shard_id} (cmf={cmf_id})",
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

    # Flatland geometry (LLL/BKZ) + interior start built once per shard
    # (constant-independent).  The persistent per-shard process pool walks the
    # step batches; reused across all constants.
    geom = FlatlandGeometry(shard)
    start = shard.get_interior_point()
    eval_pool, pq_manager = make_shared_eval_pool(
        shard, start, search_config.SPSA_NUM_EVAL_WORKERS
    )

    try:
        with Logger.watchdog(
            f"Hybrid SPSA shard search (shard {shard_id})",
            logging_config.WATCHDOG_TRAJECTORY_SECONDS,
            detail=lambda: f"shard={shard_id} cmf={cmf_id}",
        ), worker_pool(
            worker_fn=sink_item_dto,
            writer_fn=write_jsonl_line,
            output_path=output_path,
        ) as push:
            for const in identified_consts:
                method = HybridSPSASearch(shard, const, use_LIReC=use_LIReC)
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
                    log_eval_stats("SPSA + Adam", shard_id, const.name, stats)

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
        f"Finished Hybrid SPSA search on shard {shard_id}",
        Logger.Levels.debug,
    ).log()
    return shard_id
