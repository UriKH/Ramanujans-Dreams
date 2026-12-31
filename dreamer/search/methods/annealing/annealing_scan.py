"""
Simulated Annealing Search — trajectory optimisation with Metropolis acceptance.

The algorithm follows the lab's reference implementation (``annealing.py`` /
``positions.py``; "reference" below), with the R87 schedule as default.  Key design choices:

* Genomes are flatland integer vectors (via :class:`FlatlandGeometry`).
* Neighbours = raw (non-reduced) ±1 unit steps in flatland, filtered by
  ``geom.is_inside`` and excluding the tabu list; SA moves to the best one when it
  is not worse, else with Metropolis probability ``exp(Δ/T)``.
* Temperature (``ANNEAL_SCHEDULE``): ``'target'`` (default, R87) sets T from the
  measured scale of the objective — ``T = median |Δδ| of the recent worsening
  best-neighbour moves / ln(1/p)``, the target acceptance ``p`` of a typical
  worsening move falling from ``ANNEAL_P0`` (0.9) to ``ANNEAL_P_END`` (0.01), shaped
  by ``ANNEAL_P_POWER`` (4: hot for most of the run, cooling at the end), over the
  walk budget, which is also the stop.  The budget counts distinct rays evaluated,
  walked or served from a stored row: an upper bound on the new walks, and the same
  clock whether or not a ray is already stored, so a resumed shard repeats its path.  Legacy ``'log'`` / ``'linear'``: ``T0/ln(k+1)`` / ``T0/(k+1)`` on the
  accepted-move count k (reference), stopping after ``ANNEAL_MAX_ITERS`` moves.
  On the kite the legacy T was ~150× the typical |Δδ|: 97.5 % of worsening moves
  were accepted and SA was a random walk (see :func:`_target_temp`).
* On a rejected step (or with no valid neighbour) the current genome goes to the
  next resolution (no GCD reduce; ``ANNEAL_SCALE_MODE``: ``m·p -> (m+1)·p``, or
  the reference's doubling ``2m·p``); after ``ANNEAL_MAX_DOUBLINGS`` such steps the
  direction is *stuck*.
* A stuck run first *kicks* (``ANNEAL_KICKS`` times): it restarts near its best
  point so far — the lattice point nearest to the best direction at a random
  resolution (iterated local search; :meth:`SimulatedAnnealingSearch._kick_candidate`)
  — and then reseeds (the reference's unreachable "give up" branch, implemented as
  intended).
* Seeds (initial and every reseed) come from one queue: the shard's stored
  identified rows — usually the analysis stage's — best first, then the fresh
  reservoir (``ANNEAL_RESERVOIR_SIZE``).  Rays already used as a seed or accepted
  as a position are skipped, so each reseed lands somewhere new.  On an eval pool
  the candidates behind the one being tried are walked on the other workers and
  committed only at their turn, so the result is that of walking them one by one.
* On reseed or kick the tabu list is fully cleared — the old region's history is
  irrelevant to the new starting point.
* A hard ``ANNEAL_MAX_TOTAL_STEPS`` ceiling prevents infinite stalls from
  tabu-deadlock (all neighbours blocked) combined with low-temperature
  near-zero Metropolis acceptance.
* Output uses the modern ``worker_pool`` sink / Tier-1 DTO pipeline.

``dreamer.configs.search.LEGACY_ANNEAL_SETTINGS`` restores the pre-R87 schedule.
"""

import math
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import sympy as sp
from ramanujantools import Position

from dreamer.configs import config
from dreamer.configs.search import ANNEAL_SCHEDULE_CHOICES
from dreamer.utils.lru import make_handler_cache
from dreamer.extraction.samplers import ShardSamplingOrchestrator
from dreamer.extraction.shard import Shard
from dreamer.search.methods.flatland.evaluator import (
    active_objective,
    evaluate_in_flatland,
    flatland_trajectory_key,
)
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.search.methods.flatland.seed import resolve_injected_seed
from dreamer.search.methods.flatland.parallel_eval import WalkPrefetcher, evaluate_batch
from dreamer.utils.rand import derive_py_random
from dreamer.utils.constants.constant import Constant
from dreamer.utils.logger import Logger
from dreamer.utils import monitoring
from runmon.estimators import ClockEstimator, sa_estimator
from dreamer.utils.schemes.searcher_scheme import SearchMethod
from dreamer.utils.storage.optimization_objectives import score_record
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

search_config = config.search


class NoInitialIdentification(Exception):
    """Raised when no seed candidate (stored row or reservoir trajectory) identifies the constant in a shard."""

    def __init__(self, shard_id: str, constant: Constant):
        """
        Build the message from the shard and the constant.
        :param shard_id: Identifier of the shard in which no seed was found.
        :param constant: The constant for which identification failed.
        """
        self.shard_id = shard_id
        self.constant = constant
        super().__init__(
            f"Simulated Annealing Search: no initial trajectory identified "
            f"'{constant.name}' in shard {shard_id}."
        )


def _get_temp(T0: float, k: int, schedule: str) -> float:
    """
    Cooling schedule (reference ``get_temp``).

    :param T0: Initial temperature.
    :param k: Number of accepted moves so far.
    :param schedule: ``'linear'`` (T0/(k+1)) or ``'log'`` (T0/log(k+1)).
    :return: Current temperature.
    """
    if schedule == "log":
        return T0 / math.log(k + 1) if k > 0 else T0
    return T0 / (k + 1)


#: Valid ``ANNEAL_SCHEDULE`` values: the measured-Δδ schedule (default) and the two legacy cooling laws.
SCHEDULES = ANNEAL_SCHEDULE_CHOICES


def _target_temp(worsening: List[float], *, walks: int, budget: int, p0: float, p_end: float, window: int,
                 T0: float, power: float = 1.0) -> float:
    """
    Temperature of the ``'target'`` schedule (R87): a typical worsening move is accepted with a target probability
    that falls along the walk budget.

    ``T = m / ln(1/p)``, where ``m`` is the median ``|Δδ|`` of the last *window* worsening best-neighbour moves and
    ``p = p0 · (p_end/p0)^(min(1, walks/budget)^power)``, so ``exp(-m/T) = p``; ``power > 1`` keeps the run hot for
    longer and cools it at the end (two phases: explore, then anneal).  The scale ``m`` is measured, not a constant:
    δ differences change with the CMF, the depth and the angular resolution (the legacy ``T0 = 1`` was ~150× the
    kite's typical ``|Δδ|`` and accepted 97.5 % of worsening moves).

    :param worsening: ``|Δδ|`` of the worsening best-neighbour moves seen so far (oldest first).
    :param walks: Distinct rays evaluated so far (the schedule's clock).
    :param budget: The walk budget (``ANNEAL_WALK_BUDGET``).
    :param p0: Target acceptance of a typical worsening move at the start (``ANNEAL_P0``).
    :param p_end: Target acceptance at the end of the budget (``ANNEAL_P_END``).
    :param window: How many of the latest worsening moves set the scale (``ANNEAL_TEMP_WINDOW``).
    :param T0: Temperature before the first worsening move (``ANNEAL_T0``).
    :param power: Shape of the cooling along the budget (``ANNEAL_P_POWER``; 1 = geometric).
    :return: The temperature.
    """
    if not worsening:
        return T0
    m = float(np.median(worsening[-window:]))
    p = p0 * (p_end / p0) ** (min(1.0, walks / max(1, budget)) ** power)
    return max(m, 1e-300) / math.log(1.0 / p)


def _scale_up(z: np.ndarray, mode: str) -> np.ndarray:
    """
    Next resolution of a stuck direction (no GCD reduce, so the ±1 neighbours become finer).

    * ``'next'`` — ``m·p -> (m+1)·p`` (``p`` the primitive flatland vector, ``m`` its multiple): every resolution
      1, 2, 3, … is visited.  R87: on the kite the best ray of shard 32cf, (3, 3, 9, -9, -3, 1), is a ±1 neighbour
      of a resolution-3 point only; doubling (1, 2, 4, 8) never visits it.
    * ``'double'`` — ``m·p -> 2m·p`` (the reference / legacy behaviour).

    :param z: Integer flatland vector.
    :param mode: ``'next'`` or ``'double'`` (``ANNEAL_SCALE_MODE``).
    :raises ValueError: on an unknown mode.
    :return: The scaled vector.
    """
    if mode == "double":
        return z * 2
    if mode == "next":
        g = int(np.gcd.reduce(np.abs(np.asarray(z, dtype=np.int64)))) if np.any(z) else 1
        return (z // g) * (g + 1)
    raise ValueError(f"ANNEAL_SCALE_MODE must be 'next' or 'double', got {mode!r}")


class SimulatedAnnealingSearch(SearchMethod):
    """
    Simulated annealing over the flatland trajectory directions of one shard, for a single constant. Each step
    evaluates all in-cone ±1 neighbours of the current direction, moves to the best one when it is not worse (else
    with Metropolis probability ``exp(Δ/T)``), and doubles the direction on rejection; see the module docstring.
    """

    def __init__(
        self,
        space: Shard,
        constant: Constant,
        use_LIReC: bool = True,
    ):
        """
        Store the shard and the constant; the seed-candidate state is filled per :meth:`run`.
        :param space: The shard to search in.
        :param constant: The (single) constant this search optimises δ for.
        :param use_LIReC: Use LIReC to identify constants within the shard.
        """
        super().__init__(space, constant, use_LIReC)
        self.constant = constant
        # Seed-candidate state (see _select_seed); ``run`` refills it per search.
        self._seed_queue: List[np.ndarray] = []
        self._reservoir_queued = False
        self._used_rays: set = set()

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------

    def search(self, starts=None):
        """
        Standalone entry point — run :meth:`run` with an empty store and collect the emitted items into a list.

        :param starts: Unused; present for :class:`SearchMethod` interface compliance.
        :return: List of emitted ``(None, const_sympy, TrajectoryDTO)`` tuples.
        """
        collected: list = []
        self.run(
            constant=self.constant,
            cmf_id="",
            shard_id=getattr(self.space, "cmf_name", "shard"),
            shard_encoding_str=",".join(str(e) for e in self.space.encoding),
            sink=lambda item: collected.append(item),
            seen_trajectories={},
        )
        return collected

    def run(
        self,
        *,
        constant: Constant,
        cmf_id: str,
        shard_id: str,
        shard_encoding_str: str,
        sink: Callable,
        seen_trajectories: dict,
        handler_cache: Optional[Dict[str, "TrajectoryAttributesHandler"]] = None,
        geom: Optional[FlatlandGeometry] = None,
        start=None,
        pool=None,
        initial_trajectory: Optional[Position] = None,
        stats=None,
        seed_trajectories: Optional[dict] = None,
    ) -> None:
        """
        Run SA for a single constant, emitting Tier-1 DTOs to *sink*.

        Termination conditions (whichever fires first):
        1. ``'target'`` schedule: ``ANNEAL_WALK_BUDGET`` distinct rays evaluated (the step in progress finishes its
           neighbourhood).  Legacy schedules: ``ANNEAL_MAX_ITERS`` accepted moves, or ``T <= ANNEAL_TMIN``.
        2. ``total_steps >= ANNEAL_MAX_TOTAL_STEPS`` — hard ceiling on total
           loop iterations, preventing infinite stalls from tabu-deadlock at
           low temperature.
        3. ``ANNEAL_MAX_RESEEDS`` consecutive reseeds that found no candidate.

        After the run ``self.walks_used`` holds the number of distinct rays it evaluated.

        :param constant: The constant to optimise δ for.
        :param cmf_id: Parent CMF identifier (forwarded to DTOs).
        :param shard_id: Shard identifier (forwarded to DTOs).
        :param shard_encoding_str: Shard encoding string (forwarded to DTOs).
        :param sink: Callable receiving ``(None, const_sympy, dto)`` tuples.
        :param seen_trajectories: Mutable dict of already-evaluated trajectory records.
        :param handler_cache: Optional shared walk-cache (keyed by trajectory_id).
        :param geom: Pre-built :class:`FlatlandGeometry` for the shard (built once
            per shard by the module and shared across constants).  ``None`` builds
            it here (standalone path).
        :param start: Pre-fetched interior start :class:`Position`.  ``None``
            fetches it here.
        :param pool: Optional persistent per-shard :class:`multiprocessing.Pool`;
            each step's neighbour batch is walked across worker processes.  ``None``
            evaluates serially.
        :param initial_trajectory: Optional user-supplied seed direction.  Defaults
            to the shard's ``selected_trajectory``.  When valid (a non-zero recession
            direction) it seeds SA instead of the reservoir (bypassing the
            valid-neighbour guard — the user chose it explicitly; the reseed/stop
            logic handles an immediate stall).  An invalid one falls back to
            reservoir seeding (see :func:`resolve_injected_seed`).
        :param stats: Optional :class:`~dreamer.search.methods.flatland.evaluator.EvalStats`
            counting how evaluations were served (reused / revisited / new …);
            the calling module logs its summary.
        :param seed_trajectories: Stored rows to draw seed candidates from (same shape as
            *seen_trajectories*); ``None`` uses *seen_trajectories*.  A re-run after a
            killed attempt passes the rows from before the first attempt, so it starts
            the same search (see ``annealing_mod.run_annealing_shard``).
        :raises NoInitialIdentification: If no valid initial trajectory is given and no stored row or reservoir seed
            identifies *constant*.
        """
        if handler_cache is None:
            handler_cache = make_handler_cache()

        # Per-(shard, method, constant) reproducible RNG for the Metropolis accept.
        # Same GLOBAL_SEED + shard + constant => identical SA trajectory; different
        # shards/constants get independent streams.  Nondeterministic when
        # GLOBAL_SEED is None.  (Neighbour generation is deterministic; the seed
        # reservoir comes from the already-seeded sampler.)
        self._rng_py = derive_py_random(shard_id, "annealing", constant.name)

        shard: Shard = self.space
        if geom is None:
            geom = FlatlandGeometry(shard)
        if start is None:
            start = shard.get_interior_point()

        eval_ctx = dict(
            geom=geom,
            shard=shard,
            start=start,
            constant=constant,
            cmf_id=cmf_id,
            shard_id=shard_id,
            shard_encoding_str=shard_encoding_str,
            sink=sink,
            seen_trajectories=seen_trajectories,
            handler_cache=handler_cache,
            stats=stats,
        )

        T0 = search_config.ANNEAL_T0
        Tmin = search_config.ANNEAL_TMIN
        schedule = search_config.ANNEAL_SCHEDULE
        if schedule not in SCHEDULES:
            raise ValueError(f"ANNEAL_SCHEDULE must be one of {SCHEDULES}, got {schedule!r}")
        target = schedule == "target"
        max_iters = search_config.ANNEAL_MAX_ITERS
        walk_budget = int(search_config.ANNEAL_WALK_BUDGET or 0)
        if walk_budget <= 0:
            # Auto: ANNEAL_BUDGET_STEPS full neighbourhoods (2·d_flat walks each), so the budget follows the dimension.
            walk_budget = int(search_config.ANNEAL_BUDGET_STEPS) * 2 * int(geom.d_flat)
        #: The walk budget of the last run (for diagnostics and tests).
        self.walk_budget = walk_budget
        p0, p_end = search_config.ANNEAL_P0, search_config.ANNEAL_P_END
        p_power = search_config.ANNEAL_P_POWER
        temp_window = search_config.ANNEAL_TEMP_WINDOW
        scale_mode = search_config.ANNEAL_SCALE_MODE
        max_doublings = search_config.ANNEAL_MAX_DOUBLINGS
        max_kicks = search_config.ANNEAL_KICKS
        max_total_steps = search_config.ANNEAL_MAX_TOTAL_STEPS
        max_reseeds = search_config.ANNEAL_MAX_RESEEDS
        tabu_size = search_config.ANNEAL_TABU_SIZE
        max_traj_len = search_config.SEARCH_MAX_TRAJ_LEN
        traj_norm_name = search_config.SEARCH_TRAJ_NORM
        _scale_up(np.zeros(1, dtype=np.int64), scale_mode)  # validate the mode before any walk

        # Kicks draw from their own stream, so the Metropolis stream is the same with and without kicks.
        self._rng_kick = derive_py_random(shard_id, "annealing_kick", constant.name)
        # Distinct rays (trajectory ids) evaluated by this run — walked or served from a stored row; the
        # 'target' schedule's clock and walk budget (see _evaluate).
        self._queried: set = set()

        # Seed candidates for the initial seed and every reseed (see _select_seed):
        # the shard's stored identified rows (best first), then the reservoir.
        # ``_used_rays`` holds the trajectory ids of seeds already used and of every
        # accepted position, so a reseed always moves to an unexplored candidate.
        self._seed_queue: List[np.ndarray] = self._stored_seed_candidates(
            geom, eval_ctx, constant, rows=seed_trajectories)
        self._reservoir_queued = False
        self._used_rays: set = set()
        self._start_seeding(pool, eval_ctx)
        Logger(
            f"Simulated Annealing: {len(self._seed_queue)} stored identified trajectories "
            f"queued as seed candidates in shard {shard_id} ({constant.name}).",
            Logger.Levels.debug,
        ).log()

        if initial_trajectory is None:
            initial_trajectory = getattr(shard, "selected_trajectory", None)
        cur_z = resolve_injected_seed(
            geom, initial_trajectory, shard_id, constant,
            identify_fn=lambda z: self._evaluate(z, eval_ctx)[1],
        )
        if cur_z is None:
            cur_z = self._select_seed(geom, eval_ctx, shard_id, constant, max_traj_len, traj_norm_name)
        else:
            self._used_rays.add(self._ray_id(cur_z, eval_ctx))
        cur_delta, _ = self._evaluate(cur_z, eval_ctx)
        best_delta = cur_delta
        best_z = cur_z

        T = T0
        accepted_moves = 0
        doubling_count = 0
        kicks_since_reseed = 0
        total_steps = 0
        consecutive_failed_reseeds = 0
        end_reason = None
        started_at = time.time()
        # |Δδ| of the worsening best-neighbour moves seen so far ('target' temperature scale).
        worsening: List[float] = []

        # Tabu: bounded recent-position list (reference update_old_list_neighs).
        old_pos_list: List[bytes] = [cur_z.tobytes()]

        # Optional speculative look-ahead (idle eval workers pre-walk the next
        # step's candidate neighbourhoods; see WalkPrefetcher).  Changes only *when*
        # walks run, never which ones are committed or the decisions taken.
        prefetcher = (
            WalkPrefetcher(pool, eval_ctx)
            if lookahead_enabled(pool, geom.d_flat) else None
        )
        #: Look-ahead counters of the last run (``None`` when disabled) — for
        #: diagnostics and tests.
        self.lookahead_stats = prefetcher.stats if prefetcher is not None else None
        self._prefetcher = prefetcher

        # Run-monitor progress of this shard × constant.  'target' ends on the walk budget; the legacy schedules at
        # the first exhausted budget — accepted moves (max_iters, or the move count at which T reaches Tmin) or the
        # total-step cap (runmon.estimators).
        progress = monitoring.progress()

        def stuck() -> bool:
            """
            The direction is stuck (doubling budget used up): kick from the best point while kicks are left,
            else reseed.  Updates the loop state in place.
            :return: False when the run must end (too many consecutive failed reseeds).
            """
            nonlocal cur_z, cur_delta, old_pos_list, kicks_since_reseed, consecutive_failed_reseeds
            if kicks_since_reseed < max_kicks:
                kick = self._kick_candidate(best_z, geom, eval_ctx, max_traj_len, traj_norm_name)
                if kick is not None:
                    kicks_since_reseed += 1
                    cur_z = kick
                    cur_delta, _ = self._evaluate(cur_z, eval_ctx)
                    old_pos_list = [cur_z.tobytes()]
                    monitoring.event("sa_kick", "annealing kicked from its best point", constant=constant.name)
                    return True
            fresh = self._try_reseed(geom, eval_ctx, shard_id, constant, max_traj_len, traj_norm_name)
            if fresh is not None:
                consecutive_failed_reseeds = 0
                kicks_since_reseed = 0
                cur_z = fresh
                cur_delta, _ = self._evaluate(cur_z, eval_ctx)
                # Full tabu clear on reseed: old region's history is
                # irrelevant to the new starting point and would otherwise
                # block all of its neighbours (tabu deadlock).
                old_pos_list = [cur_z.tobytes()]
                return True
            consecutive_failed_reseeds += 1
            if consecutive_failed_reseeds >= max_reseeds:
                Logger(
                    f"Simulated Annealing: {max_reseeds} consecutive failed reseeds "
                    f"in shard {shard_id} — terminating early.",
                    Logger.Levels.debug,
                ).log()
                return False
            return True

        while (len(self._queried) < walk_budget) if target else (accepted_moves < max_iters and T > Tmin):
            total_steps += 1
            if total_steps > max_total_steps:
                Logger(
                    f"Simulated Annealing: total-step ceiling ({max_total_steps}) reached "
                    f"in shard {shard_id} — terminating early.",
                    Logger.Levels.warning,
                ).log()
                end_reason = "total_steps"
                break
            if target:
                est = ClockEstimator(walks=(len(self._queried), walk_budget), steps=(total_steps, max_total_steps))
            else:
                est = sa_estimator(accepted_moves, total_steps, T0=T0, Tmin=Tmin,
                                   max_iters=max_iters, max_total_steps=max_total_steps,
                                   schedule=schedule)
            progress.estimate(est.fraction(), T=float(T), best=float(best_delta),
                              accepted=accepted_moves, steps=total_steps, walks=len(self._queried),
                              clock=est.dominant())

            # Generate in-cone, non-tabu, within-traj-length neighbours.
            neighbours: List[np.ndarray] = []
            for cand in geom.perturbations(cur_z, reduce=False):
                if not geom.is_inside(cand):
                    continue
                if cand.tobytes() in old_pos_list:
                    continue
                if geom.traj_norm(cand, traj_norm_name) > max_traj_len:
                    continue
                neighbours.append(cand)

            if not neighbours:
                # No valid neighbour: go to the next resolution and continue (reference adaptive scaling).
                if doubling_count >= max_doublings:
                    doubling_count = 0
                    if not stuck():
                        end_reason = "failed_reseeds"
                        break
                else:
                    cur_z = _scale_up(cur_z, scale_mode)  # no GCD reduce
                    doubling_count += 1
                continue

            # Evaluate all neighbours; pick best (reference semantics).
            # Neighbours are already filtered in-cone/non-tabu/within-cap above.
            # With a pool the batch is walked across worker processes; otherwise
            # each neighbour is walked serially in this process.
            self._queried.update(self._ray_id(nb, eval_ctx) for nb in neighbours)
            if pool is not None:
                speculate = (
                    _ranked_next_groups(
                        _next_step_candidates(
                            cur_z, neighbours, old_pos_list, geom, max_traj_len, traj_norm_name,
                            doubling_allowed=doubling_count < max_doublings,
                        ),
                        cur_delta,
                    )
                    if prefetcher is not None else None
                )
                results = evaluate_batch(
                    neighbours, eval_ctx=eval_ctx, pool=pool,
                    prefetcher=prefetcher, speculate=speculate,
                )
                neighbour_deltas = [(d, nb) for (d, _), nb in zip(results, neighbours)]
            else:
                neighbour_deltas = [
                    (evaluate_in_flatland(nb, **eval_ctx)[0], nb) for nb in neighbours
                ]

            neighbour_deltas.sort(key=lambda x: x[0], reverse=True)
            new_delta, new_z = neighbour_deltas[0]

            # Update tabu list with neighbours + current (reference update_old_list_neighs).
            for _, nb in neighbour_deltas:
                old_pos_list.append(nb.tobytes())
            old_pos_list.append(cur_z.tobytes())
            if len(old_pos_list) > tabu_size:
                old_pos_list = old_pos_list[-tabu_size:]

            accepted = False
            if new_delta >= cur_delta:
                accepted = True
            else:
                diff = new_delta - cur_delta
                if math.isfinite(diff):
                    worsening.append(-diff)
                if self._rng_py.random() < math.exp(diff / T):
                    accepted = True

            if accepted:
                cur_z = new_z
                cur_delta = new_delta
                accepted_moves += 1
                self._used_rays.add(self._ray_id(cur_z, eval_ctx))
                doubling_count = 0
                if cur_delta > best_delta:
                    best_delta = cur_delta
                    best_z = cur_z
                if not target:
                    # Temperature decreases only on accepted moves (reference).
                    T = _get_temp(T0, accepted_moves, schedule)
            else:
                # Adaptive scaling on rejection: the next resolution (reference: doubling).
                if doubling_count >= max_doublings:
                    doubling_count = 0
                    if not stuck():
                        end_reason = "failed_reseeds"
                        break
                else:
                    cur_z = _scale_up(cur_z, scale_mode)  # no GCD reduce
                    doubling_count += 1
            if target:
                # After every evaluated step: the measured Δδ scale, cooled along the walk budget.
                T = _target_temp(worsening, walks=len(self._queried), budget=walk_budget,
                                 p0=p0, p_end=p_end, window=temp_window, T0=T0, power=p_power)

        self.discard_lookahead()              # unclaimed speculation: free it in the pool (audit 2026-12-24 #13)
        if end_reason is None:
            if target:
                end_reason = "walk_budget"
            else:
                end_reason = "accepted_moves" if accepted_moves >= max_iters else "temperature"
        self.walks_used = len(self._queried)
        monitoring.event("sa_end", f"annealing ended ({end_reason}) after {total_steps} steps",
                         constant=constant.name, reason=end_reason, steps=total_steps,
                         accepted=accepted_moves, walks=len(self._queried), T=float(T), best=float(best_delta),
                         elapsed=time.time() - started_at)

    def discard_lookahead(self) -> None:
        """
        Discard the speculative walks the last run still holds (:meth:`WalkPrefetcher.discard_all`): none will be
        claimed once the run is over.  ``run`` calls it when it ends normally; the searcher calls it in a ``finally``,
        so a run that raised frees them too (the shard's eval pool serves every constant, the micro-climb and the
        consolidation pass).  Idempotent; no-op without a look-ahead.
        """
        for name in ("_prefetcher", "_seed_prefetcher"):
            prefetcher = getattr(self, name, None)
            if prefetcher is not None:
                prefetcher.discard_all()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _start_seeding(self, pool, eval_ctx: dict) -> None:
        """
        Set up the walking ahead of seed candidates for one run: on a multi-process *pool*, unless
        ``ANNEAL_LOOKAHEAD`` is ``'off'`` (no speculative walks at all).
        :param pool: The eval pool, or ``None``.
        :param eval_ctx: Evaluation context of the run.
        """
        self._seed_pool = pool
        # Its own prefetcher: a walked-ahead candidate is kept until a later reseed asks for it, however many steps
        # later (the step look-ahead drops unclaimed walks after a few steps).
        self._seed_prefetcher = (
            WalkPrefetcher(pool, eval_ctx, max_age=sys.maxsize)
            if lookahead_enabled(pool, 0) else None           # d_flat 0: any pool with more than one worker
        )

    def _seed_ray(self, z: np.ndarray, geom: FlatlandGeometry, eval_ctx: dict, max_traj_len: float,
                  traj_norm_name: str) -> Optional[str]:
        """
        The ray of seed candidate *z* if it may seed the search: non-zero, not used yet, and with at least one
        neighbour inside the cone and the length cap (no walk).
        :param z: Flatland vector.
        :param geom: Flatland geometry of the shard.
        :param eval_ctx: Evaluation context (for the ray id).
        :param max_traj_len: Trajectory-length cap.
        :param traj_norm_name: Norm of the cap.
        :return: The trajectory id, or ``None``.
        """
        if not np.any(z):
            return None
        ray = self._ray_id(z, eval_ctx)
        if ray in self._used_rays:
            return None
        if not any(geom.is_inside(nb) and geom.traj_norm(nb, traj_norm_name) <= max_traj_len
                   for nb in geom.perturbations(z, reduce=False)):
            return None
        return ray

    def _seed_identifies(self, z: np.ndarray, ray: str, geom: FlatlandGeometry, eval_ctx: dict,
                         max_traj_len: float, traj_norm_name: str) -> bool:
        """
        Commit one seed candidate (row, ``seen``, walk-budget clock) while the idle workers walk the candidates
        queued behind it.  A walked-ahead candidate is committed only when its turn comes, so the seed and the rows
        are those of the serial search.
        :param z: The candidate at the head of the queue.
        :param ray: Its trajectory id.
        :param geom: Flatland geometry of the shard.
        :param eval_ctx: Evaluation context.
        :param max_traj_len: Trajectory-length cap.
        :param traj_norm_name: Norm of the cap.
        :return: Whether it identifies the constant.
        """
        prefetcher = getattr(self, "_seed_prefetcher", None)
        if prefetcher is None:
            return self._evaluate(z, eval_ctx)[1]
        steps = getattr(self, "_prefetcher", None)
        if steps is not None and steps.has(ray):
            prefetcher = steps                          # the step look-ahead already walks this ray
        self._queried.add(ray)

        def behind(_partial) -> List[List[np.ndarray]]:
            # At most one candidate per other worker: the walks left over if this one identifies stay bounded.
            groups: List[List[np.ndarray]] = []
            for c in self._seed_queue:
                if len(groups) >= prefetcher.workers - 1:
                    break
                other = self._seed_ray(c, geom, eval_ctx, max_traj_len, traj_norm_name)
                if other is not None and other != ray and not (steps is not None and steps.has(other)):
                    groups.append([c])
            return groups

        return evaluate_batch([z], eval_ctx=eval_ctx, pool=self._seed_pool, prefetcher=prefetcher,
                              speculate=behind if prefetcher is not steps else None)[0][1]

    def _select_seed(
        self,
        geom: FlatlandGeometry,
        eval_ctx: dict,
        shard_id: str,
        constant: Constant,
        max_traj_len: float,
        traj_norm_name: str,
    ) -> np.ndarray:
        """
        Pop the next seed candidate that identifies *and* has at least one valid
        neighbour within the trajectory-length cap.

        Candidates come from ``self._seed_queue`` in order: the shard's stored
        identified rows, best objective first (see :meth:`_stored_seed_candidates`
        — usually the analysis stage's trajectories), then, once those are used
        up, the fresh reservoir (ascending L2 norm).  Candidates whose ray was
        already used as a seed or accepted as a position in this run are skipped,
        so every reseed moves SA to a region it has not explored yet (the sampler
        is deterministic per shard, so re-drawing the reservoir would return the
        same seed).

        A seed whose entire neighbourhood is filtered by the traj-len cap would
        immediately enter the no-neighbours stall loop (doubling → reseed → repeat)
        and can stall a shard for hours.  Skipping such seeds here ensures every
        accepted seed can actually make a step.

        On an eval pool the candidates behind the one being committed are walked on the idle workers
        (:meth:`_seed_identifies`).

        :param geom: Flatland geometry for the current shard.
        :param eval_ctx: Evaluation context dict (forwarded to evaluate_in_flatland).
        :param shard_id: Shard identifier used in the exception message.
        :param constant: The constant to identify.
        :param max_traj_len: Maximum allowed trajectory norm (``SEARCH_MAX_TRAJ_LEN``).
        :param traj_norm_name: Which norm to use (``SEARCH_TRAJ_NORM``).
        :raises NoInitialIdentification: if no remaining candidate identifies
            *constant* while also having a reachable neighbourhood.
        :return: Flatland coordinate vector of the seed trajectory.
        """
        while True:
            if not self._seed_queue and not self._reservoir_queued:
                self._seed_queue = self._reservoir_candidates(geom)
                self._reservoir_queued = True
            if not self._seed_queue:
                raise NoInitialIdentification(shard_id, constant)
            z = self._seed_queue.pop(0)
            ray = self._seed_ray(z, geom, eval_ctx, max_traj_len, traj_norm_name)
            if ray is None:
                continue
            if self._seed_identifies(z, ray, geom, eval_ctx, max_traj_len, traj_norm_name):
                self._used_rays.add(ray)
                return z

    def _reservoir_candidates(self, geom: FlatlandGeometry) -> List[np.ndarray]:
        """
        Draw ``ANNEAL_RESERVOIR_SIZE`` fresh trajectories from the shard sampler.

        :param geom: Flatland geometry for the current shard.
        :return: Their flatland vectors, ascending real-space L2 norm.
        """
        trajectories = ShardSamplingOrchestrator(self.space).sample_trajectories(
            search_config.ANNEAL_RESERVOIR_SIZE
        )
        candidates: List[Tuple[float, Position]] = []
        for t in trajectories:
            norm = float(np.linalg.norm([float(t[s]) for s in geom.symbols]))
            candidates.append((norm, t))
        candidates.sort(key=lambda pair: pair[0])
        return [geom.to_flatland(t) for _, t in candidates]

    def _stored_seed_candidates(
        self, geom: FlatlandGeometry, eval_ctx: dict, constant: Constant, rows: Optional[dict] = None,
    ) -> List[np.ndarray]:
        """
        Seed candidates from the shard's already-stored identified rows.

        The analysis stage writes its trajectories into the same per-shard store,
        so a shard that passed analysis already holds identified trajectories —
        while the fresh reservoir (a handful of samples, often clustered in one
        part of the cone) may hold none.  Rows qualify when they identify
        *constant* with a finite objective score, start at this search's start
        point, and map exactly onto a flatland ray of this shard (same
        trajectory id).  Scoring them reuses the stored row, so it costs no walk.

        :param geom: Flatland geometry for the current shard.
        :param eval_ctx: Evaluation context (``seen_trajectories``, ``start`` …).
        :param constant: The constant being searched.
        :param rows: Rows to draw candidates from; ``None`` = ``eval_ctx["seen_trajectories"]``.
        :return: Flatland vectors, best objective score first (ties by trajectory id).
        """
        start = eval_ctx["start"]
        # Exact rationals: shifted CMFs have start points like 1/2, stored as '1/2'.
        start_t = [sp.Rational(start[s]) for s in geom.symbols]
        objective_name = active_objective()
        scored: List[Tuple[float, str, np.ndarray]] = []
        source = eval_ctx["seen_trajectories"] if rows is None else rows
        for trajectory_id, by_const in source.items():
            rec = by_const.get(constant.name)
            if rec is None or rec.get("direction") is None:
                continue
            if [sp.Rational(c) for c in rec.get("start_point") or []] != start_t:
                continue
            result = score_record(rec, objective_name)
            if result is None:
                continue
            score, identified = result
            if not identified or not math.isfinite(score):
                continue
            z = geom.to_flatland(Position(dict(zip(geom.symbols, rec["direction"]))))
            if not np.any(z) or not geom.is_inside(z) or self._ray_id(z, eval_ctx) != trajectory_id:
                continue
            scored.append((score, trajectory_id, z))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [z for _, _, z in scored]

    def _evaluate(self, z: np.ndarray, eval_ctx: dict) -> Tuple[float, bool]:
        """
        Evaluate one direction and count its ray in ``self._queried`` (the walk-budget clock).
        :param z: Flatland vector.
        :param eval_ctx: Evaluation context (forwarded to :func:`evaluate_in_flatland`).
        :return: ``(score, identified)``.
        """
        queried = getattr(self, "_queried", None)
        if queried is not None:
            queried.add(self._ray_id(z, eval_ctx))
        return evaluate_in_flatland(z, **eval_ctx)

    def _kick_candidate(
        self,
        best_z: np.ndarray,
        geom: FlatlandGeometry,
        eval_ctx: dict,
        max_traj_len: float,
        traj_norm_name: str,
    ) -> Optional[np.ndarray]:
        """
        A kick (iterated local search): a lattice point near the best direction so far at a random resolution, plus
        ``ANNEAL_KICK_MOVES`` random ±1 unit moves; inside the cone, within the length cap and not the best ray
        itself.  Drawn from the run's kick stream (``derive_py_random(shard, 'annealing_kick', constant)``).

        * ``ANNEAL_KICK_MODE='round'`` (default): ``round(t·p)``, ``p`` the best point's primitive flatland vector and
          the length ``t·|p|`` uniform in ``[ANNEAL_KICK_LO·|p|, SEARCH_MAX_TRAJ_LEN]`` — rational approximations of
          the best direction with coarser and finer denominators.
        * ``'scale'``: ``s·p`` with ``s`` from ``ANNEAL_KICK_SCALES`` (finer only; at a long best ray every ``s > 1``
          exceeds the cap).

        Why (R87): on the kite the best rays lie on a narrow diagonal δ-ridge on a wall of the shard cone; ±1 moves
        leave the ridge, so a cool SA stops at the first ridge point it reaches.  Another rational approximation of
        the best direction is another ridge point (e.g. (3, 3, 9, -9, -3, 1), δ 0.1986, = round(0.4 · (7, 7, 23, -23,
        -7, 3)), the ray a cool SA stopped at); the walks a hot SA spent wandering go into these restarts instead.

        :param best_z: Best point so far (flatland vector).
        :param geom: Flatland geometry of the shard.
        :param eval_ctx: Evaluation context (for the ray id).
        :param max_traj_len: Trajectory-length cap (``SEARCH_MAX_TRAJ_LEN``).
        :param traj_norm_name: Norm of the cap (``SEARCH_TRAJ_NORM``).
        :return: The kick point, or ``None`` when 50 draws found none.
        """
        rng = self._rng_kick
        mode = search_config.ANNEAL_KICK_MODE
        if mode not in ("round", "scale"):
            raise ValueError(f"ANNEAL_KICK_MODE must be 'round' or 'scale', got {mode!r}")
        scales = tuple(search_config.ANNEAL_KICK_SCALES)
        lo = float(search_config.ANNEAL_KICK_LO)
        moves = int(search_config.ANNEAL_KICK_MOVES)
        base = np.asarray(best_z, dtype=np.int64)
        base = base // int(np.gcd.reduce(np.abs(base)))
        best_ray = self._ray_id(base, eval_ctx)
        base_norm = geom.traj_norm(base, traj_norm_name)
        for _ in range(50):
            if mode == "round":
                target = rng.uniform(lo * base_norm, max_traj_len)
                z = np.rint(base * (target / base_norm)).astype(np.int64)
            else:
                z = base * rng.choice(scales)
            for _ in range(moves):
                i = rng.randrange(len(z))
                z = z.copy()
                z[i] += rng.choice((-1, 1))
            if (np.any(z) and geom.is_inside(z) and geom.traj_norm(z, traj_norm_name) <= max_traj_len
                    and self._ray_id(z, eval_ctx) != best_ray):
                return z
        return None

    @staticmethod
    def _ray_id(z: np.ndarray, eval_ctx: dict) -> str:
        """
        Trajectory id of the primitive ray of flatland vector *z* (no walk).
        :param z: Flatland vector.
        :param eval_ctx: Evaluation context (``geom``, ``shard``, ``start``, ``shard_id``, ``shard_encoding_str``).
        :return: The trajectory id used as key of the per-shard store.
        """
        _, trajectory_id, _ = flatland_trajectory_key(
            z, geom=eval_ctx["geom"], shard=eval_ctx["shard"], start=eval_ctx["start"],
            shard_id=eval_ctx["shard_id"], shard_encoding_str=eval_ctx["shard_encoding_str"],
        )
        return trajectory_id

    def _try_reseed(
        self,
        geom: FlatlandGeometry,
        eval_ctx: dict,
        shard_id: str,
        constant: Constant,
        max_traj_len: float,
        traj_norm_name: str,
    ) -> Optional[np.ndarray]:
        """
        Attempt to find a fresh seed when the doubling budget is exhausted, and report the outcome as an
        ``sa_reseed`` monitoring event.

        :param geom: Flatland geometry for the current shard.
        :param eval_ctx: Evaluation context dict.
        :param shard_id: Shard identifier.
        :param constant: The constant to identify.
        :param max_traj_len: Maximum allowed trajectory norm.
        :param traj_norm_name: Which norm to use.
        :return: New flatland seed vector, or ``None`` if no identifying trajectory found.
        """
        try:
            fresh = self._select_seed(geom, eval_ctx, shard_id, constant, max_traj_len, traj_norm_name)
        except NoInitialIdentification:
            fresh = None
        monitoring.event("sa_reseed", "annealing " + ("reseeded" if fresh is not None else "found no new seed"),
                         "INFO" if fresh is not None else "WARNING", ok=fresh is not None,
                         constant=constant.name)
        return fresh


# ---------------------------------------------------------------------------
# Speculative look-ahead helpers
# ---------------------------------------------------------------------------

def lookahead_enabled(pool, d_flat: int) -> bool:
    """
    Decide whether simulated annealing should speculate the next step.

    Policy from ``search.ANNEAL_LOOKAHEAD``:

    * ``"off"`` — never.
    * ``"on"`` — whenever a multi-process eval pool exists.
    * ``"auto"`` (default) — when the pool may run more than ``d_flat``
      workers (its *requested* size, not the slow-start size it begins with).
      Speculation only fills idle workers, and workers are idle twice per step:
      beyond the step's ``<= 2·d_flat`` walks, and while the step waits for its
      slowest walk (walk times spread ~7x, so a step takes ~2x its mean walk).
      With ``<= d_flat`` workers a step keeps every worker busy almost to its
      end and there is nothing to fill.

    :param pool: The eval pool (``None`` → serial evaluation → ``False``).
    :param d_flat: Flatland dimension of the shard.
    :raises ValueError: on an unknown ``ANNEAL_LOOKAHEAD`` value.
    :return: Whether to create a :class:`WalkPrefetcher`.
    """
    mode = str(search_config.ANNEAL_LOOKAHEAD).lower()
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"ANNEAL_LOOKAHEAD must be 'auto', 'on' or 'off', got {mode!r}")
    if pool is None:
        return False
    workers = int(getattr(pool, "_requested", 0) or getattr(pool, "_processes", 0) or 0)
    if mode == "off" or workers <= 1:
        return False
    if mode == "on":
        return True
    return workers > int(d_flat)


def _next_step_candidates(
    cur_z: np.ndarray,
    neighbours: List[np.ndarray],
    old_pos_list: List[bytes],
    geom: FlatlandGeometry,
    max_traj_len: float,
    traj_norm_name: str,
    *,
    doubling_allowed: bool,
) -> List[Tuple[int, List[np.ndarray]]]:
    """
    Candidate neighbourhoods of every possible next SA center, keyed by center.

    After this step the center is either one of *neighbours* (the best one, if
    accepted) or ``cur_z`` at its next resolution (on rejection, while doubling is still
    allowed; :func:`_scale_up` with ``ANNEAL_SCALE_MODE``; a kick or reseed is not predicted).  Each candidate's neighbourhood is filtered like the
    real loop (in-cone, within the length cap, not tabu); the predicted tabu list
    is the current one plus this step's neighbours and center.  A mismatch with
    the real next neighbourhood (e.g. tabu truncation) only costs a cache miss.

    :param cur_z: Current center (flatland vector).
    :param neighbours: This step's filtered neighbours of *cur_z*.
    :param old_pos_list: Current tabu list (``bytes`` of flatland vectors).
    :param geom: Flatland geometry of the shard.
    :param max_traj_len: Trajectory-length cap (``SEARCH_MAX_TRAJ_LEN``).
    :param traj_norm_name: Norm used for the cap (``SEARCH_TRAJ_NORM``).
    :param doubling_allowed: Whether a rejection would scale the center up (resolution-step budget not exhausted).
    :return: ``(key, group)`` pairs, neighbours first (``key`` = the
        neighbour's index in *neighbours*), then the doubled center
        (``key = -1``); empty groups are left out.
    """
    tabu = set(old_pos_list)
    tabu.update(nb.tobytes() for nb in neighbours)
    tabu.add(cur_z.tobytes())
    centers = list(enumerate(neighbours))
    if doubling_allowed:
        centers.append((-1, _scale_up(cur_z, search_config.ANNEAL_SCALE_MODE)))
    out: List[Tuple[int, List[np.ndarray]]] = []
    for key, center in centers:
        group = [
            cand for cand in geom.perturbations(center, reduce=False)
            if geom.is_inside(cand)
            and cand.tobytes() not in tabu
            and geom.traj_norm(cand, traj_norm_name) <= max_traj_len
        ]
        if group:
            out.append((key, group))
    return out


def _next_step_groups(
    cur_z: np.ndarray,
    neighbours: List[np.ndarray],
    old_pos_list: List[bytes],
    geom: FlatlandGeometry,
    max_traj_len: float,
    traj_norm_name: str,
    *,
    doubling_allowed: bool,
) -> List[List[np.ndarray]]:
    """
    The groups of :func:`_next_step_candidates`, in the same order, without keys (parameters as there; used by
    tests only).
    :return: The non-empty candidate neighbourhoods.
    """
    return [
        group for _key, group in _next_step_candidates(
            cur_z, neighbours, old_pos_list, geom, max_traj_len, traj_norm_name,
            doubling_allowed=doubling_allowed,
        )
    ]


def _ranked_next_groups(candidates: List[Tuple[int, List[np.ndarray]]], cur_delta: float):
    """
    Return ``f(partial) -> groups``: the candidate neighbourhoods, most likely
    next center first, given this step's results so far.

    SA moves to the best neighbour when it is at least as good as the current
    point (else maybe, by the Metropolis draw), and otherwise doubles the
    current point.  So, with the neighbours known so far:

    1. the best known neighbour;
    2. the doubled center, if that neighbour is worse than the current point
       (a rejection is then likely);
    3. the neighbours not known yet, in order;
    4. the remaining known neighbours, best first;
    5. the doubled center (if not placed yet).

    Only *which walks start first* depends on this; the search does not.

    :param candidates: Output of :func:`_next_step_candidates`.
    :param cur_delta: Objective value of the current center.
    :return: The ranking function; it takes the step's partial results (``partial[k]`` is ``(score, …)`` for
        neighbour ``k`` or ``None`` when not walked yet) and returns the groups in priority order.
    """
    def rank(partial: list) -> List[List[np.ndarray]]:
        """
        Order the candidate groups by how likely their center is the next one (rules 1–5 above).
        :param partial: Results so far, indexed like *neighbours*; ``None`` for unknown ones.
        :return: Candidate groups, most likely first.
        """
        known = [(partial[k][0], k) for k, _g in candidates
                 if k >= 0 and k < len(partial) and partial[k] is not None]
        known.sort(key=lambda x: -x[0])
        groups = dict(candidates)
        order: List[int] = []
        if known:
            order.append(known[0][1])
            if known[0][0] < cur_delta and -1 in groups:
                order.append(-1)
        known_keys = {k for _v, k in known}
        order += [k for k, _g in candidates if k >= 0 and k not in known_keys]
        order += [k for _v, k in known[1:]]
        if -1 in groups and -1 not in order:
            order.append(-1)
        return [groups[k] for k in order]
    return rank
