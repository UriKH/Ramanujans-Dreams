"""
AnalyzerModV1 — analysis-stage module.

For each shard, samples trajectories and records Tier-1 attributes
(``delta``, ``identified``, plus the rest of the ``TrajectoryDTO`` core
fields) as one JSONL line per trajectory.  The trajectory walk is computed
*once* per (trajectory, shard) and evaluated against **all** constants
bound to the shard; the per-constant attributes (``delta``, ``p_vector``,
``q_vector``, ``identified``) are then written as one **flat row per
``(trajectory, constant)`` pair** (one JSONL line each).

**JSONL layout** — one file per shard (no constant subdirectory):
    ``EXPORT_SEARCH_RESULTS/<shard_id>.jsonl`` by default, shared with the
    search stage.  When ``analysis.STORE_TRAJECTORIES_SEPARATELY`` is enabled the
    records are written to a separate per-shard store,
    ``EXPORT_ANALYSIS_RESULTS/<shard_id>.jsonl``, instead; the search stage then
    seeds its cache from that store (see
    ``multi_processing.load_seen_trajectories_for_search``).

**Per-shard deduplication** — each unique shard (by shard_id) is processed
exactly once even if it appears under several constants in the input dict.

**Parallelism** — per-shard planning (JSONL load, trajectory sampling, cache
reuse) runs as one pool task per shard when there are several shards and
several cores, else in the main process; every trajectory that needs a walk
(across *all* shards) is computed on one stage-wide
:class:`~dreamer.utils.stage_pool.StagePool` (the same pool as the planning, when
that ran on one), and the main process is the single writer of the JSONL
(buffered appends).  See :meth:`execute`.

**Analysis threshold** — a shard is kept for constant C if C's
``identified_pct`` meets ``IDENTIFY_THRESHOLD`` and C has a finite best objective score.  The shard is placed in
the output dict under *every* constant for which it passes; a shard that
passes for none of its constants is discarded entirely.
"""

import json
import os
from collections import Counter, defaultdict, deque, namedtuple
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from dreamer.utils.schemes.analysis_scheme import AnalyzerModScheme
from dreamer.utils.ui.tqdm_config import SmartTQDM
from dreamer.utils import monitoring
from dreamer.utils.schemes.searchable import Searchable
from dreamer.utils.logger import Logger
from dreamer.utils.schemes.module import CatchErrorInModule
from dreamer.utils.constants.constant import Constant
from dreamer.configs.system import sys_config
from dreamer.configs import config
from dreamer.configs.analysis import analysis_identification_depth
from dreamer.extraction.shard import Shard
from dreamer.utils.storage.trajectory_attributes import (
    TrajectoryAttributesHandler,
    _position_to_tuple,
    build_trajectory_dtos,
    derive_cmf_and_shard_ids,
    derive_trajectory_id,
    tier1_config_fingerprint,
    walk_depth_for,
)
from dreamer.utils.walk_type import searchable_walk_type
from dreamer.utils.multi_processing import SLIM_VALUE_CHARS, load_seen_trajectories
from dreamer.utils.stage_pool import (
    BufferedJsonlWriter,
    StagePool,
    TaskError,
    Tier1Task,
    resolve_stage_workers,
    run_tier1_task,
    stage_shard,
    total_core_budget,
)
from dreamer.utils.storage.atlas_writer import update_shard_found_constants, update_shard_orthogonality_defects
from dreamer.utils.storage.attribute_fingerprints import tier1_record_fresh
from dreamer.utils.storage.optimization_objectives import score_record
from dreamer.search.methods.hedgehog_scan import SerialSearcher
import math

analysis_config = config.analysis


class AnalyzerModV1(AnalyzerModScheme):
    """Analysis module: filters and ranks shards by Tier-1 trajectory attributes.

    For each unique shard, samples trajectories and computes ``delta`` +
    ``identified`` for every constant in ``shard.consts``.  Records are
    appended to a single per-shard JSONL (shared by the searcher) at
    ``EXPORT_SEARCH_RESULTS/<shard_id>.jsonl`` (``EXPORT_ANALYSIS_RESULTS`` when
    ``analysis.STORE_TRAJECTORIES_SEPARATELY`` is set).

    Shards passing the identified-percentage threshold for at least one
    constant are kept and sorted by the best observed value of the active
    optimisation objective (δ by default); they are placed in the result dict
    under every constant for which they pass.
    """

    def __init__(self, cmf_data: Dict[Constant, List[Searchable]]):
        """
        :param cmf_data: Mapping from each constant to its list of shards.
        """
        super().__init__(
            cmf_data,
            desc='Analysis module — per-trajectory dedup, ranks shards by best delta',
            version='4',
        )

    @CatchErrorInModule(fatal=True)
    def execute(self) -> Dict[Constant, List[Searchable]]:
        """Filter and rank shards for every constant.

        Returns a mapping from constant → shards sorted by the best observed
        value of the active optimisation objective (``system.OPTIMIZATION_OBJECTIVE``
        — δ by default) descending, then by dimension (ascending, as a
        tie-breaker).  Ranking follows the objective, but a shard is kept only when
        its identified percentage meets ``IDENTIFY_THRESHOLD`` — identification is
        a prerequisite we care about regardless of which objective is optimised.

        Runs in three phases so every core is busy while walks are computed:

        1. **Plan**: for every unique shard, load its JSONL once, sample the
           trajectory pairs, reuse fresh cached rows, and queue a Tier-1 task for
           every trajectory that needs a walk (:func:`plan_shard`).  With several
           shards and a multi-worker budget each shard is one task on a
           :class:`~dreamer.utils.stage_pool.StagePool`; otherwise it runs in the
           main process.  Plans are merged in shard order either way, so the walk
           queue — and the JSONL — is identical.
        2. **Compute**: all queued walks — across *all* shards — stream through
           one :class:`~dreamer.utils.stage_pool.StagePool` (the planning pool when
           there was one; one task at a time, dynamic load balancing).  The main process is the single writer: it
           appends each returned row through a buffered writer and folds it into
           the shard's statistics.
        3. **Finish** (main process): per-shard summaries, found-constants
           bookkeeping, the shards' orthogonality defects recorded by their
           samplers (R75), threshold filtering and ranking.

        A shard whose planning fails is skipped with a warning (summarised at the end,
        with what is needed to rerun it); a failed walk is logged and not counted.

        Every walk runs at the analysis stage's identification depth (``analysis.IDENTIFICATION_DEPTH_LADDER`` /
        ``IDENTIFICATION_REQUIRED_DIGITS``, R85; default None = the search's depth, so the search reuses the rows),
        applied by :func:`~dreamer.configs.analysis.analysis_identification_depth`
        around the whole stage (pool workers start inside it) and restored afterwards.

        :return: ``{constant: [shards kept for it, best first]}`` (an empty list when none passed).
        """
        with analysis_identification_depth():
            return self._execute()

    def _execute(self) -> Dict[Constant, List[Searchable]]:
        """
        The body of :meth:`execute` (three phases), run at the analysis identification depth.
        :return: ``{constant: [shards kept for it, best first]}``.
        """
        # Trajectory records normally share the search-results dir so the search
        # stage reuses them directly.  When STORE_TRAJECTORIES_SEPARATELY is set,
        # the analysis stage keeps its own per-shard store under
        # EXPORT_ANALYSIS_RESULTS instead (the search stage still seeds its cache
        # from it — see load_seen_trajectories_for_search).
        out_dir = (
            sys_config.EXPORT_ANALYSIS_RESULTS
            if analysis_config.STORE_TRAJECTORIES_SEPARATELY
            else sys_config.EXPORT_SEARCH_RESULTS
        )
        os.makedirs(out_dir, exist_ok=True)

        result: Dict[Constant, List[Searchable]] = {c: [] for c in self.cmf_data.keys()}

        # Collect the superset of all constants we need to analyse.
        all_constants: Set[Constant] = set(self.cmf_data.keys())

        # cmf_name → {shard_id: [identified constant names]} — populated by
        # _finish_shard, flushed to the shard JSONL after the loop so a constant
        # is recorded as found in a shard only when a trajectory identified it.
        self._found_constants_by_shard: Dict[str, Dict[str, List[str]]] = {}

        # Deduplicate shards — the same Shard object may appear under several
        # constants.  Each unique shard_id is analysed exactly once; ``listing``
        # keeps the (constant, position) order for the per-shard report.
        runs: List[_ShardRun] = []
        run_by_id: Dict[str, _ShardRun] = {}
        listing: List[Tuple[Constant, int, int, _ShardRun]] = []
        for constant, shards in self.cmf_data.items():
            shard_width = int(math.log10(len(shards))) + 1 if shards else 1
            for i, shard in enumerate(shards):
                cmf_id, shard_id, encoding_str = derive_cmf_and_shard_ids(shard)
                run = run_by_id.get(shard_id)
                if run is None:
                    run = _ShardRun(
                        index=len(runs), shard=shard, cmf_id=cmf_id,
                        shard_id=shard_id, encoding_str=encoding_str,
                        jsonl_path=os.path.join(out_dir, f"{shard_id}.jsonl"),
                    )
                    runs.append(run)
                    run_by_id[shard_id] = run
                listing.append((constant, i, shard_width, run))

        # Phase 1 — plan every shard (sampling + cache reuse); Phase 2 — compute
        # every queued walk on one stage-wide pool, the main process being the
        # single writer.  With several shards and several cores the planning runs
        # on the pool too (one task per shard), and Phase 2 reuses that pool, so
        # the workers start once.
        plan_tasks = [_PlanTask.of(run) for run in runs]
        budget = total_core_budget()
        if resolve_stage_workers(min(budget, len(runs))) > 1:
            with StagePool([r.shard for r in runs], workers=budget) as pool:
                tasks = self._merge_plans(runs, pool.imap(_plan_shard_task, plan_tasks))
                if tasks:
                    self._compute_walks(pool, runs, tasks)
        else:
            tasks = self._merge_plans(
                runs, (_plan_safely(run.shard, pt) for run, pt in zip(runs, plan_tasks))
            )
            if tasks:
                with StagePool([r.shard for r in runs], workers=min(budget, len(tasks))) as pool:
                    self._compute_walks(pool, runs, tasks)

        # Phase 3 — per-shard summaries + threshold filtering.
        shard_const_best: Dict[str, Dict[Constant, Optional[float]]] = {
            run.shard_id: self._finish_shard(run) for run in runs
        }
        shard_objects: Dict[str, Shard] = {run.shard_id: run.shard for run in runs}

        self._report(listing, shard_const_best)
        _report_skipped(runs)

        # Persist the actually-found constants into the per-CMF shard JSONL so the
        # cached records (and any no-extractor rerun) reflect only constants that an
        # identified trajectory converged to — not every candidate constant.
        if sys_config.EXPORT_CMFS:
            for cmf_name, found_by_shard in self._found_constants_by_shard.items():
                update_shard_found_constants(
                    sys_config.EXPORT_CMFS, cmf_name, found_by_shard
                )
            # The orthogonality defect is not computed at extraction (R75): the sampler of each shard recorded it
            # while planning (in a pool worker, returned with the plan); fill it into the shard records.
            defects: Dict[str, Dict[str, float]] = defaultdict(dict)
            for run in runs:
                defect = getattr(run.shard, "orthogonality_defect", None)
                if defect is not None:
                    defects[run.shard.cmf_name][run.shard_id] = defect
            for cmf_name, by_shard in defects.items():
                update_shard_orthogonality_defects(sys_config.EXPORT_CMFS, cmf_name, by_shard)

        # Build per-constant priority lists from the analysis results.
        for const in all_constants:
            # Gather (shard, best_delta) pairs where this constant was identified.
            passing: List[Tuple[Shard, float]] = []
            for shard_id, per_const_best in shard_const_best.items():
                bd = per_const_best.get(const)
                if bd is not None:
                    passing.append((shard_objects[shard_id], bd))

            # Best score descending (``bd`` is never None here, so a score of 0.0 ranks as 0.0), then dimension.
            result[const] = [s for s, _ in sorted(passing, key=lambda sb: (-sb[1], sb[0].dim))]

        return result

    # ------------------------------------------------------------------
    # Per-shard phases
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_plans(runs: List["_ShardRun"], plans) -> List[Tier1Task]:
        """Fold per-shard plans into the shard states; return the walk queue.

        :param runs: The stage's shard states, in shard order.
        :param plans: One :class:`_PlanResult` (or :class:`TaskError`) per run, in
            the same order (``StagePool.imap`` delivers in task order).
        :return: Every Tier-1 task to compute, in shard order.
        """
        tasks: List[Tier1Task] = []
        bar = SmartTQDM(plans, total=len(runs), desc='Sampling shards', **sys_config.TQDM_CONFIG)
        for run, plan in zip(runs, bar):
            if not isinstance(plan, TaskError) and plan.orthogonality_defect is not None \
                    and getattr(run.shard, "orthogonality_defect", None) is None:
                run.shard.orthogonality_defect = plan.orthogonality_defect  # planned in a worker (R75)
            reason = (f"planning failed: {plan.message}" if isinstance(plan, TaskError)
                      else plan.skip_reason)
            if reason is not None:
                Logger(f"Skipping shard {run.shard_id}: {reason}", Logger.Levels.warning).log()
                run.skipped = True
                run.skip_reason = reason
                continue
            run.total = plan.reused
            run.identified_count.update(plan.identified_count)
            run.best_score.update(plan.best_score)
            Logger(
                f"Shard {run.shard_id[:24]}…: {plan.reused + len(plan.tasks)} trajectories → "
                f"{plan.reused} reused · {len(plan.tasks)} new",
                Logger.Levels.info,
            ).log()
            tasks.extend(plan.tasks)
        return tasks

    def _compute_walks(self, pool: StagePool, runs: List["_ShardRun"], tasks: List[Tier1Task]) -> None:
        """Phase 2: stream *tasks* through *pool*; write and fold every result.

        Results are taken **as they finish** (``imap_unordered``, R58): one slow trajectory must not keep the
        other workers idle behind it.  A shard's results are held until all its tasks are in, then written
        and folded in task order, so every shard file has the same row order whatever the arrival order.

        :param pool: An open stage pool over ``[r.shard for r in runs]``.
        :param runs: The stage's shard states (indexed by ``task.shard_idx``).
        :param tasks: The merged walk queue.
        """
        with BufferedJsonlWriter() as writer:
            results = pool.imap_unordered(_analysis_walk_task(), tasks)
            # Run-monitor shard level: tasks of all shards stream through one
            # pool, so report shards completed (all their walks absorbed) and
            # the shard of the latest result next to the trajectory count.
            left_per_shard = Counter(t.shard_idx for t in tasks)
            shards_done = sum(1 for r in runs if r.index not in left_per_shard)
            # a result names its task by key (Tier1Result.key / TaskError.key)
            positions: Dict[Any, deque] = defaultdict(deque)
            for i, t in enumerate(tasks):
                positions[t.key].append(i)
            held: Dict[int, Dict[int, Any]] = defaultdict(dict)
            bar = SmartTQDM(results, total=len(tasks), desc='Analyzing trajectories',
                            **sys_config.TQDM_CONFIG)
            node = monitoring.progress()
            for res in bar:
                try:
                    i = positions[res.key].popleft()
                except (AttributeError, IndexError):
                    raise RuntimeError(
                        f"analysis result {type(res).__name__} has no task of its key "
                        f"({getattr(res, 'key', None)!r})") from None
                shard_idx = tasks[i].shard_idx
                held[shard_idx][i] = res
                left_per_shard[shard_idx] -= 1
                if left_per_shard[shard_idx] == 0:
                    run = runs[shard_idx]
                    for j, r in sorted(held.pop(shard_idx).items()):
                        self._absorb_result(run, tasks[j], r, writer)
                    shards_done += 1
                node.metric(shards=f"{shards_done}/{len(runs)}", shard=runs[shard_idx].shard_id[:12])

    @staticmethod
    def _absorb_result(run: "_ShardRun", task: Tier1Task, res, writer: BufferedJsonlWriter) -> None:
        """Write one computed trajectory's rows and fold them into *run*'s stats.

        :param run: The owning shard's analysis state.
        :param task: The task that produced *res* (for error context).
        :param res: :class:`Tier1Result` or :class:`TaskError`.
        :param writer: The stage's single buffered writer.
        """
        if isinstance(res, TaskError):
            Logger(
                f"Handler error — shard {run.shard_id}, "
                f"traj={task.trajectory}, start={task.start}: {res.message}",
                Logger.Levels.warning,
            ).log()
            return
        objective_name = config.system.OPTIMIZATION_OBJECTIVE
        for c, dto in zip(run.shard.consts, res.dtos):
            line = dto.to_json_line()
            writer.write_line(run.jsonl_path, line)
            run.accumulate(json.loads(line), c.name, objective_name)
        run.total += 1

    def _finish_shard(self, run: "_ShardRun") -> Dict[Constant, Optional[float]]:
        """Summarise *run* and return ``{Constant: best_objective_score}``.

        Only constants that passed ``IDENTIFY_THRESHOLD`` (and have a finite best
        score) are included, so the caller can distinguish "failed" from
        "constant not in shard".  A skipped shard (sampling failed) returns ``{}``.
        Also records the constants identified at least once in
        ``self._found_constants_by_shard``.

        :param run: The shard's analysis state after phase 2.
        :return: ``{constant: best score}`` of the passing constants.
        """
        if run.skipped:
            return {}
        shard = run.shard
        total = run.total
        Logger(
            f"Finished analysis on shard {run.shard_id}: {total} trajectories",
            Logger.Levels.debug,
        ).log()

        # User-facing summary: which start point we searched from and how many of the
        # sampled trajectories identified each constant (LIReC).
        start_disp = _position_to_tuple(shard.get_interior_point())
        pct_summary = ", ".join(
            f"{c.name} {100.0 * run.identified_count[c.name] / total:.2f}% "
            f"({run.identified_count[c.name]}/{total})"
            if total else f"{c.name} N/A"
            for c in shard.consts
        )
        Logger(
            f"Shard {run.shard_id} — start point {start_disp}; "
            f"identified trajectories: {pct_summary}",
            Logger.Levels.info,
        ).log()

        # A constant is "found" in this shard iff at least one trajectory identified
        # it (LIReC), independent of the prioritisation threshold — recorded so the
        # shard JSONL only lists genuinely-found constants.
        self._found_constants_by_shard.setdefault(shard.cmf_name, {})[run.shard_id] = [
            c.name for c in shard.consts if run.identified_count[c.name] > 0
        ]

        out: Dict[Constant, Optional[float]] = {}
        for c in shard.consts:
            ident_pct = run.identified_count[c.name] / total if total else 0.0
            if (
                ident_pct >= analysis_config.IDENTIFY_THRESHOLD
                and run.best_score.get(c.name) is not None
            ):
                out[c] = run.best_score[c.name]
        return out

    @staticmethod
    def _report(listing, shard_const_best) -> None:
        """Per-constant, per-shard user report (``PRINT_FOR_EVERY_SEARCHABLE``).

        :param listing: ``(constant, shard position, index width, shard run)`` in input order.
        :param shard_const_best: ``{shard_id: {constant: best score}}`` from :meth:`_finish_shard`.
        """
        current = None
        for constant, i, shard_width, run in listing:
            if constant is not current:
                current = constant
                Logger(
                    Logger.buffer_print(
                        sys_config.LOGGING_BUFFER_SIZE,
                        f'Analyzing for {constant.name}',
                        '=',
                    ),
                    Logger.Levels.message,
                ).log()
            if not analysis_config.PRINT_FOR_EVERY_SEARCHABLE:
                continue
            per_const_best = shard_const_best.get(run.shard_id, {})
            objective_name = config.system.OPTIMIZATION_OBJECTIVE
            for c in run.shard.consts:
                if c in per_const_best:
                    bd = per_const_best[c]
                    bd_str = f'{bd:.4f}' if bd is not None else 'N/A'
                    Logger(
                        f"Shard {i+1:0{shard_width}d} in {run.cmf_id} - searching {c.name}: best {objective_name}={bd_str} [identified: ✅]",
                        Logger.Levels.info,
                    ).log()
                else:
                    Logger(
                        f"Shard {i+1:0{shard_width}d} in {run.cmf_id} - searching {c.name}: {' ':<17} [identified: ❌]",
                        Logger.Levels.info,
                    ).log()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _reusable(rec: Optional[dict], fp: str, objective_name: str) -> bool:
    """A cached per-constant row is reusable when its Tier-1 core is fresh under
    ``REUSE_POLICY`` (:func:`tier1_record_fresh`) *and* it carries the active
    objective's column — ``score_record`` returns ``None`` only when that column
    is absent.

    :param rec: The cached row (``None`` = no row).
    :param fp: The current Tier-1 config fingerprint.
    :param objective_name: The active optimisation objective.
    :return: ``True`` when the row can be reused without a walk.
    """
    return tier1_record_fresh(rec, fp) and score_record(rec, objective_name) is not None


@dataclass
class _ShardRun:
    """Mutable per-shard analysis state shared by the plan / compute / finish phases."""

    index: int
    shard: Shard
    cmf_id: str
    shard_id: str
    encoding_str: str
    jsonl_path: str
    total: int = 0
    skipped: bool = False
    skip_reason: Optional[str] = None
    identified_count: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    best_score: Dict[str, Optional[float]] = field(default_factory=dict)

    def accumulate(self, record: dict, const_name: str, objective_name: str) -> None:
        """Fold one ``(trajectory, constant)`` *record* into the counts + best.

        Only identified rows count: an identified row adds to the identification
        count whatever its score, and its score (the active objective's signed
        score via the shared ``score_record``) updates the best when finite.
        Unidentified rows and rows without the objective column are ignored.

        :param record: One JSONL row (a ``TrajectoryDTO`` as a dict).
        :param const_name: The constant the row belongs to.
        :param objective_name: The active optimisation objective.
        """
        scored = score_record(record, objective_name)
        if scored is None:
            return
        sc, identified_val = scored
        if not identified_val:
            return
        self.identified_count[const_name] += 1
        if math.isfinite(sc):
            cur = self.best_score.get(const_name)
            if cur is None or sc > cur:
                self.best_score[const_name] = sc


# ---------------------------------------------------------------------------
# Phase 1 — per-shard planning (runs in a pool worker or in the main process)
# ---------------------------------------------------------------------------

class _PlanTask(namedtuple("_PlanTask", ["key", "shard_idx", "cmf_id", "shard_id",
                                         "encoding_str", "jsonl_path"])):
    """One shard's planning job (small and picklable; the shard itself reaches a
    worker through the stage pool, addressed by ``shard_idx``)."""

    @classmethod
    def of(cls, run: "_ShardRun") -> "_PlanTask":
        """Build the planning task of *run*.

        :param run: The shard's analysis state.
        :return: Its planning task (keyed by the shard id).
        """
        return cls(run.shard_id, run.index, run.cmf_id, run.shard_id,
                   run.encoding_str, run.jsonl_path)


#: One shard's plan: the walks to compute, plus the statistics of the reused
#: cached rows (``reused`` trajectories, plain-dict counts and best scores).
#: ``skip_reason`` is set when the shard cannot be sampled (no other field used
#: but the last). ``orthogonality_defect`` is the defect the shard's sampler
#: recorded (R75; None when not recorded), returned so a pool worker's value
#: reaches the main process.
_PlanResult = namedtuple("_PlanResult",
                         ["tasks", "reused", "identified_count", "best_score", "skip_reason",
                          "orthogonality_defect"])


def plan_shard(shard: Shard, pt: _PlanTask) -> _PlanResult:
    """Sample *shard*'s trajectories, reuse cached rows, return the walks to compute.

    Loads the shard JSONL once.  A trajectory is reused (no walk) only when
    **every** shard constant has a fresh row — matching ``config_fingerprint`` —
    that carries the active objective's column; its rows are folded into the
    returned statistics.  Every other trajectory becomes one :class:`Tier1Task`
    that walks once and emits one row per shard constant.

    Deterministic: the sampler's seed derives from the shard id and the global
    seed (:func:`dreamer.utils.rand.derive_seed`), so the plan is the same in a
    pool worker and in the main process.  Reads the JSONL only; never writes.

    :param shard: The shard to plan.
    :param pt: Its :class:`_PlanTask`.
    :return: :class:`_PlanResult`.
    """
    Logger(
        f"Starting analysis on shard {pt.shard_id} "
        f"(cmf={pt.cmf_id}, encoding={pt.encoding_str})",
        Logger.Levels.debug,
    ).log()
    seen = load_seen_trajectories(pt.jsonl_path, omit_values_over=SLIM_VALUE_CHARS)

    # Use the first constant just to drive the SerialSearcher for pair sampling
    # (trajectory sampling is constant-independent).
    searcher = SerialSearcher(shard, shard.consts[0], use_LIReC=False)
    try:
        pairs = searcher.sample_pairs(
            trajectory_generator=analysis_config.NUM_TRAJECTORIES_FROM_DIM,
            sampling_method=analysis_config.SAMPLING_METHOD,
        )
    except ValueError as e:
        return _PlanResult([], 0, {}, {}, str(e), getattr(shard, "orthogonality_defect", None))

    # Seed the user-supplied trajectory into the analysis set (first) so its δ is
    # computed and recorded alongside the sampled ones.  It is paired with the
    # shard's interior point, exactly like ``sample_pairs``.  Per-run dedup below
    # avoids walking it twice if the sampler happened to draw the same direction.
    if getattr(shard, "selected_trajectory", None) is not None:
        pairs = [(shard.selected_trajectory, shard.get_interior_point())] + list(pairs)

    objective_name = config.system.OPTIMIZATION_OBJECTIVE
    consts = tuple(shard.consts)
    stats = _ShardRun(index=pt.shard_idx, shard=shard, cmf_id=pt.cmf_id, shard_id=pt.shard_id,
                      encoding_str=pt.encoding_str, jsonl_path=pt.jsonl_path)
    processed_tids: set = set()
    tasks: List[Tier1Task] = []
    for traj, start in pairs:
        start_t = _position_to_tuple(start)
        dir_t = _position_to_tuple(traj)
        tid = derive_trajectory_id(
            pt.shard_id, shard.cmf_name, pt.encoding_str, start_t, dir_t,
        )
        # Skip a trajectory already handled in this run (e.g. the injected
        # seed also drawn by the sampler) — count + write it only once.
        if tid in processed_tids:
            continue
        processed_tids.add(tid)

        current_fp = tier1_config_fingerprint(
            walk_depth_for(shard.cmf, traj), walk_type=searchable_walk_type(shard),
        )
        bucket = seen.get(tid, {})
        # Reuse only when *every* shard constant has a fresh, objective-
        # covered row — else recompute (a changed walk depth / walk type /
        # identification tolerance, or a switched objective column).
        if all(_reusable(bucket.get(c.name), current_fp, objective_name) for c in consts):
            for c in consts:
                stats.accumulate(bucket[c.name], c.name, objective_name)
            stats.total += 1
            continue

        tasks.append(Tier1Task(
            key=tid, shard_idx=pt.shard_idx, trajectory=traj, start=start,
            constants=consts, cmf_id=pt.cmf_id, shard_id=pt.shard_id,
            shard_encoding_str=pt.encoding_str,
        ))
    return _PlanResult(tasks, stats.total, dict(stats.identified_count), dict(stats.best_score), None,
                       getattr(shard, "orthogonality_defect", None))


def _plan_shard_task(pt: _PlanTask):
    """Stage-pool task: :func:`plan_shard` on the pool's shard ``pt.shard_idx``.

    Caps numba's thread count at 1 for the call (restored after): the stage
    already runs one worker per core, and the ``raycast`` sampler's
    ``parallel=True`` kernel would otherwise start a thread per core in every
    worker.  Never raises — a failure comes back as :class:`TaskError`.

    :param pt: The planning task.
    :return: :class:`_PlanResult`, or :class:`TaskError` on failure.
    """
    try:
        import numba
        threads = numba.get_num_threads()
        numba.set_num_threads(1)
    except Exception:  # noqa: BLE001 — numba missing / no threading layer: run as is
        threads = None
    try:
        return _plan_safely(stage_shard(pt.shard_idx), pt)
    finally:
        if threads is not None:
            numba.set_num_threads(threads)


def _plan_safely(shard: Shard, pt: _PlanTask):
    """:func:`plan_shard` that never raises: a failure becomes a :class:`TaskError`,
    so the stage skips that shard (with a warning) instead of aborting.  Planning is
    deterministic, so retrying the same shard would fail the same way; a worker
    *death* is retried by the pool itself (fewer workers, then alone) first.

    :param shard: The shard to plan.
    :param pt: Its planning task.
    :return: :class:`_PlanResult`, or :class:`TaskError` on failure.
    """
    try:
        return plan_shard(shard, pt)
    except Exception as e:  # noqa: BLE001 — one bad shard must not abort the stage
        return TaskError(pt.key, f"{type(e).__name__}: {e}")


def _fmt_point(values) -> str:
    """``(a, b, …)`` of sympy/int values (a 1-tuple keeps its comma)."""
    return "(" + ", ".join(values) + ("," if len(values) == 1 else "") + ")"


def _report_skipped(runs: List["_ShardRun"]) -> None:
    """End-of-stage summary of the skipped shards, with what is needed to rerun each.

    One warning (structured event ``analysis_shards_skipped``, so the run monitor
    keeps it) listing per shard its id, CMF, encoding, reason and start point —
    absolute, and relative to the CMF's shift as the formatters'
    ``selected_start_points`` take it (``only_selected=True`` then extracts only
    that shard; pass its ``selected_trajectories`` too when the shard had one, and a
    ``selected_shard_rays`` entry when that start and trajectory lie inside a hyperplane, R62).
    Nothing is logged when no shard was skipped.

    :param runs: The stage's shard states.
    """
    skipped = [r for r in runs if r.skipped]
    if not skipped:
        return
    entries, lines = [], []
    for run in skipped:
        shard = run.shard
        entry = {"shard_id": run.shard_id, "cmf_name": shard.cmf_name, "encoding": run.encoding_str,
                 "reason": run.skip_reason or "unknown"}
        try:
            interior = shard.get_interior_point()
            entry["start_point"] = [str(interior[s]) for s in shard.symbols]
            entry["selected_start_point"] = [str(interior[s] - shard.shift[s]) for s in shard.symbols]
        except Exception as e:  # noqa: BLE001 — the summary must not fail the stage
            entry["start_point"] = entry["selected_start_point"] = None
            entry["reason"] += f" (start point unavailable: {e})"
        traj = getattr(shard, "selected_trajectory", None)
        if traj is not None:
            entry["selected_trajectory"] = [str(traj[s]) for s in shard.symbols]
        entries.append(entry)
        rerun = ("start point unavailable" if entry["selected_start_point"] is None else
                 f"selected_start_points=[{_fmt_point(entry['selected_start_point'])}]"
                 + (f", selected_trajectories=[{_fmt_point(entry['selected_trajectory'])}]"
                    if "selected_trajectory" in entry else "")
                 + f" (absolute start {_fmt_point(entry['start_point'])})")
        lines.append(f"  - shard {run.shard_id} (cmf {shard.cmf_name}, encoding {run.encoding_str}): "
                     f"{rerun}; reason: {entry['reason']}")
    Logger.event(
        "analysis_shards_skipped",
        f"Analysis skipped {len(skipped)} of {len(runs)} shard(s). To rerun one alone, pass its start "
        f"point to the CMF formatter with only_selected=True:\n" + "\n".join(lines),
        Logger.Levels.warning,
        shards=entries,
    )


def _analysis_walk_task():
    """Stage-pool task callable: one trajectory walk → one Tier-1 row per constant.

    A ``functools.partial`` of :func:`run_tier1_task` bound to this module's
    ``TrajectoryAttributesHandler`` / ``build_trajectory_dtos`` (resolved now, so
    test monkeypatches apply).  It pickles as references into the light
    ``stage_pool`` / ``trajectory_attributes`` modules, so a worker unpickling it
    does **not** import this module (and the samplers / numba behind it).
    """
    import functools
    return functools.partial(
        run_tier1_task,
        handler_cls=TrajectoryAttributesHandler,
        build_dtos=build_trajectory_dtos,
    )
