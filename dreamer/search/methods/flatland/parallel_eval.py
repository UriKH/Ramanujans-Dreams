"""
Shared process-based batch δ-evaluation for the search methods.

The Genetic / Simulated-Annealing / Gradient-Ascent methods all repeatedly need
to evaluate a *batch* of flatland directions (GA population children, SA
neighbours, GD forward-difference probes).  The per-direction cost is the
symbolic walk (``TrajectoryAttributesHandler.from_cmf`` + δ / LIReC) — heavy,
GIL-holding work that a thread pool barely speeds up.  A feasibility benchmark
showed the walk is ~380 ms while pickling the result back is ~0.3% of that, so a
**persistent per-shard process pool** is a large, clean win shared by all the
methods.

Design
------
* The pool is created **once per shard** (the shard + start are constant-
  independent, so they are handed to the workers a single time via the
  ``initializer`` — copy-on-write / one pickle, not per task).
* Each task sends only the small per-walk payload and returns the exact
  ``(None, value_sympy, dto)`` tuple the serial evaluator feeds to the
  ``sink``.  The main process keeps sole ownership of the
  ``seen_trajectories`` / ``handler_cache`` dicts and the file sink, so the
  cross-run dedup semantics are unchanged.

:func:`evaluate_batch` is the single orchestration entry point: it resolves the
cheap cases in the main process (invalid → −∞; Case A — score already cached;
Case B — handler cached this run → serial recompute, no walk) and dispatches only
genuinely-new walks (Case C), de-duplicating directions that share a primitive
ray.  ``pool=None`` evaluates serially in-process.
"""

import collections
import json
import multiprocessing as mp
import os
import time
from multiprocessing import Pool
from multiprocessing.managers import SyncManager
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from dreamer.configs import config
from dreamer.search.methods.flatland.evaluator import (
    active_objective,
    emit_row,
    evaluate_in_flatland,
    flatland_trajectory_id,
    flatland_trajectory_key,
)
from dreamer.utils.logger import Logger
from dreamer.utils.resilient_pool import ResilientPool
from dreamer.utils.storage.attribute_fingerprints import tier1_record_fresh
from dreamer.utils.multi_processing import search_worker_budget
from dreamer.utils.storage.optimization_objectives import score_record

search_config = config.search


# Worker-side entry points live in the light ``parallel_eval_worker`` module so a
# spawned eval worker does not import the flatland geometry / samplers (numba,
# scipy.optimize) just to walk trajectories.  Re-exported here for callers/tests.
from dreamer.search.methods.flatland.parallel_eval_worker import (  # noqa: E402
    _POOL_STATE,
    WalkError,
    _pool_init,
    _pool_walk,
    _walk_death_result,
)


def resolve_eval_workers(cap: Optional[int]) -> int:
    """
    Resolve a ``*_NUM_EVAL_WORKERS`` knob against the global core budget.

    The per-method knobs are interpreted as **optional caps**: ``None`` or
    ``<= 0`` means "use the full search budget"
    (:func:`dreamer.utils.multi_processing.search_worker_budget`), while a
    positive value caps the worker count at ``min(cap, budget)``.  This is what
    lets the eval pools scale to a large machine without per-method tuning while
    still letting a method cap its own pool.

    :param cap: The configured per-method worker cap (knob value).
    :return: Effective worker count (>= 1).
    """
    budget = search_worker_budget()
    if cap is None or cap <= 0:
        return budget
    return max(1, min(cap, budget))


def make_eval_pool(shard, start, workers: int) -> Optional[Pool]:
    """
    Create a shard's **eval pool** (a :class:`ResilientPool` whose workers run :func:`_pool_init` once), or
    ``None`` if disabled.

    :param shard: The shard being searched (handed to workers once).
    :param start: Interior start :class:`Position`.
    :param workers: Per-method worker cap (see :func:`resolve_eval_workers`);
        the effective count is capped by the global core budget.  A resolved
        count ``<= 1`` returns ``None`` (serial in-process evaluation).
    :return: A ready :class:`ResilientPool` (``multiprocessing.Pool``-like API), or ``None``.  In a shard process
        of an elastic concurrent run it borrows the spare cores of finished shards when its queue holds more walks
        than it has workers (:mod:`dreamer.utils.elastic_cores`).
    """
    effective = resolve_eval_workers(workers)
    if effective <= 1:
        return None
    return ResilientPool(
        effective,
        initializer=_pool_init,
        initargs=(config.export_configurations(), shard, start),
        on_death=_walk_death_result,
        max_tasks_per_child=getattr(config.system, "POOL_MAX_TASKS_PER_CHILD", None),
        name="eval pool",
        elastic=True,
    )


def _start_manager() -> SyncManager:
    """
    Start a ``multiprocessing.Manager()`` whose server process exits when its owner dies.
    :return: The started :class:`SyncManager`.
    """
    from dreamer.utils import mp_context
    manager = SyncManager(ctx=mp.get_context())
    manager.start(initializer=mp_context.start_parent_watchdog)
    return manager


def make_shared_eval_pool(shard, start, workers: int):
    """
    Per-shard eval pool with a shared ``(p, q)`` cache log attached.

    Wraps :func:`make_eval_pool`.  When a real (multi-worker) pool will be
    created, a :class:`multiprocessing.Manager` list is attached to
    ``shard.shared_pq_log`` **before** the pool is built, so every worker's
    :class:`~dreamer.utils.storage.frequency_list.FrequencyList` (rebound in
    :func:`_pool_init`) publishes/consumes identified relations through it —
    eliminating redundant LIReC re-identification across the shard's workers.

    The manager owns a server process and must be shut down by the caller
    (alongside ``pool.close()``/``join()``).  When evaluation is serial
    (resolved workers ``<= 1``) no manager is created and ``(None, None)`` is
    returned, leaving the cache process-local.

    :param shard: The shard being searched.
    :param start: Interior start :class:`Position`.
    :param workers: Per-method worker cap (see :func:`resolve_eval_workers`).
    :return: ``(pool_or_None, manager_or_None)``.
    """
    if resolve_eval_workers(workers) <= 1:
        return None, None
    manager = _start_manager()
    shard.shared_pq_log = manager.list()
    pool = make_eval_pool(shard, start, workers)
    if pool is None:  # Defensive: resolution disagreed (shouldn't happen).
        manager.shutdown()
        shard.shared_pq_log = None
        return None, None
    return pool, manager


class WalkPrefetcher:
    """
    Asynchronous speculative walks on an eval pool, using idle workers only.

    A sequential optimiser (simulated annealing) needs the walks of step *k*
    before it can choose step *k + 1*.  A step has at most ``2·d_flat`` walks and
    waits for the slowest one, so workers sit idle twice: those the step does not
    use, and those whose walk finished early (walk times on one shard spread
    ~7x, so a batch takes ~2x its mean walk).  The prefetcher fills both with
    walks a later step is likely to need (the neighbourhoods of the possible
    next centers).  When a later :func:`evaluate_batch` asks for one of them it
    is taken from here — already finished, or still running and awaited —
    instead of being dispatched again.

    Speculative results are parked in memory and **never** sunk / recorded here:
    :func:`evaluate_batch` commits a parked walk exactly like a fresh one, at the
    moment (and in the order) it is requested, so the optimiser's decisions, the
    JSONL rows and the ``seen`` cache are the same as without speculation.
    Speculation that is never requested is discarded — also from the pool
    (:func:`_discard`: ``ResilientPool`` would otherwise keep every unclaimed
    task and its walk payload for the whole shard): when it is evicted, and,
    through :meth:`discard_all`, when the method run ends.

    Capacity: walks are submitted only into **idle** workers — the pool's
    current worker limit minus *every* task in flight (the step's own walks and
    earlier speculation), read live from the pool (``idle_slots()``) — so the
    pool's FIFO queue never holds speculation ahead of a step's own walks.
    Groups are taken in the order given (most likely first) and may be started
    **partially**: every finished walk of the real next neighbourhood shortens
    that step.
    """

    def __init__(self, pool, eval_ctx: dict, *, workers: Optional[int] = None, max_age: int = 2):
        """
        Bind the prefetcher to a pool and an evaluation context.
        :param pool: The per-shard eval pool (its workers hold the shard / start).
        :param eval_ctx: The evaluation context of the run (same dict passed to
            :func:`evaluate_batch`).
        :param workers: Fixed worker count; when given it is used instead of the pool's live idle-slot count
            (test doubles).  Default: read live from the pool.
        :param max_age: Finished, unclaimed results are dropped after this many
            steps (:meth:`next_step` calls) — bounds memory.
        """
        self.pool = pool
        self.ctx = eval_ctx
        self._fixed_workers = int(workers) if workers else None
        self.max_age = max_age
        # tid -> [AsyncResult, generation]
        self._entries: Dict[str, list] = {}
        self._gen = 0
        self.stats = {"submitted": 0, "taken": 0, "dropped": 0}

    @property
    def workers(self) -> int:
        """
        Current worker count of the pool (it can grow or shrink mid-run).
        :return: The fixed count when given, else ``pool._processes`` (at least 1).
        """
        if self._fixed_workers:
            return self._fixed_workers
        return int(getattr(self.pool, "_processes", 1) or 1)

    def outstanding(self) -> int:
        """
        Number of speculative walks submitted and not yet finished.
        :return: The count.
        """
        return sum(1 for res, _gen in self._entries.values() if not res.ready())

    def free_slots(self) -> int:
        """
        Idle workers available for speculation right now.
        :return: ``pool.idle_slots()`` when the pool has it (and no fixed count was given), else workers minus
            outstanding speculation.
        """
        idle = getattr(self.pool, "idle_slots", None)
        if callable(idle) and not self._fixed_workers:
            return int(idle())
        return self.workers - self.outstanding()

    def pending_handles(self) -> list:
        """
        Handles of speculative walks still running (for waiting on any of them).
        :return: Their ``AsyncResult`` handles.
        """
        return [res for res, _gen in self._entries.values() if not res.ready()]

    def has(self, tid: str) -> bool:
        """
        Whether a walk for trajectory *tid* was started (finished or not) and not claimed yet.
        :param tid: Trajectory id.
        :return: ``True`` if it is held here.
        """
        return tid in self._entries

    def claim(self, tid: str):
        """
        Remove the entry for *tid* and return its handle without waiting.

        Claim first, wait later: a claimed walk can no longer be evicted by a
        :meth:`next_step` made before its result is read.

        :param tid: Trajectory id (must be held; see :meth:`has`).
        :raises KeyError: If no walk for *tid* is held.
        :return: The ``AsyncResult`` of the walk (``.get()[1]`` is the payload).
        """
        res, _gen = self._entries.pop(tid)
        self.stats["taken"] += 1
        return res

    def take(self, tid: str):
        """
        Remove and return the walk result for *tid* (blocks until it is done).

        :param tid: Trajectory id (must be held; see :meth:`has`).
        :return: The ``_pool_walk`` payload — ``(None, value_sympy, dto)`` or
            :class:`WalkError`.
        """
        return self.claim(tid).get()[1]

    def next_step(self) -> None:
        """
        Mark the start of a new optimiser step and evict stale results.

        Called once per :func:`evaluate_batch` (after it claimed what it needs),
        so a result survives ``max_age`` steps however often :meth:`speculate`
        refills idle workers within a step.
        """
        self._gen += 1
        self._evict()

    def discard_all(self) -> None:
        """
        Discard every walk still held (finished or not): the optimiser's run is over, so none will be claimed.
        """
        for res, _gen in self._entries.values():
            _discard(res)
        self._entries.clear()

    def speculate(self, groups: Sequence[Sequence]) -> int:
        """
        Start walks of *groups* (in order, most likely first) in idle workers.

        A group's walks are started in order until the idle workers run out; a
        group may be started partially.  Directions already scored (fresh
        ``seen`` row), walk-cached this run, or already started are skipped.

        :param groups: Sequence of direction groups (flatland vectors).
        :return: Number of walks submitted by this call.
        """
        ctx = self.ctx
        constant = ctx["constant"]
        seen = ctx["seen_trajectories"]
        free = self.free_slots()
        submitted = 0
        for group in groups:
            if free <= 0:
                break
            for z in group:
                if free <= 0:
                    break
                direction, tid, fp = flatland_trajectory_key(
                    z, geom=ctx["geom"], shard=ctx["shard"], start=ctx["start"],
                    shard_id=ctx["shard_id"], shard_encoding_str=ctx["shard_encoding_str"],
                )
                rec = seen.get(tid, {}).get(constant.name)
                if tier1_record_fresh(rec, fp):
                    continue
                if tid in ctx["handler_cache"] or tid in self._entries:
                    continue
                args = (0, direction, constant, ctx["cmf_id"], ctx["shard_id"], ctx["shard_encoding_str"])
                self._entries[tid] = [self.pool.apply_async(_pool_walk, (args,)), self._gen]
                submitted += 1
                free -= 1
        self.stats["submitted"] += submitted
        return submitted

    def _evict(self) -> None:
        """Drop finished, unclaimed results older than ``max_age`` steps."""
        stale = [
            tid for tid, (res, gen) in self._entries.items()
            if gen < self._gen - self.max_age and res.ready()
        ]
        for tid in stale:
            _discard(self._entries.pop(tid)[0])
        self.stats["dropped"] += len(stale)
        _discard_row_files(self.ctx, stale)


def _discard_row_files(eval_ctx: dict, tids: Sequence[str]) -> None:
    """
    Remove the shard-consolidation row files of dropped speculative walks: the worker's ``build_trajectory_dtos``
    wrote them, but their rows are never written (audit 2026-12-24 #5; the pass also skips row files without a base
    row).  Only finished walks are dropped, so no worker writes such a file afterwards.
    :param eval_ctx: The evaluation context (its ``shard_id`` and ``constant``).
    :param tids: Trajectory ids of the dropped walks.
    """
    export = config.system.EXPORT_SEARCH_RESULTS
    if not tids or not export or not getattr(config.search, "CONSOLIDATE_SHARD_FORMS", False):
        return
    from dreamer.search.searchers.shard_consolidation import discard_columns
    out = os.path.join(export, f"{eval_ctx['shard_id']}.jsonl")
    for tid in tids:
        discard_columns(out, tid, eval_ctx["constant"].name)


def evaluate_batch(
    z_list: List,
    *,
    eval_ctx: dict,
    pool=None,
    valid_fn: Optional[Callable] = None,
    prefetcher: Optional["WalkPrefetcher"] = None,
    speculate=None,
) -> List[Tuple[float, bool]]:
    """
    Evaluate a batch of flatland directions, optionally via a process *pool*.

    The result equals calling :func:`evaluate_in_flatland` on each direction in
    order: rows are sunk and cached in batch order, and directions sharing a
    primitive ray are walked once.

    :param z_list: Flatland integer direction vectors to evaluate.
    :param eval_ctx: The evaluation context dict (the same kwargs
        :func:`evaluate_in_flatland` takes: ``geom, shard, start, constant,
        cmf_id, shard_id, shard_encoding_str, sink, seen_trajectories,
        handler_cache`` and optional ``stats``).
    :param pool: Optional persistent per-shard eval pool (see :func:`make_eval_pool`).
        ``None`` (or a single-element batch without *prefetcher*) evaluates serially in-process.
    :param valid_fn: Optional ``z -> bool`` predicate; directions for which it
        returns ``False`` get ``(-inf, False)`` without a walk.  ``None`` treats
        every direction as valid.
    :param prefetcher: Optional :class:`WalkPrefetcher` bound to *pool* and this
        *eval_ctx*.  Walks it already started (speculatively, in an earlier call)
        are taken from it instead of being dispatched again; new walks are
        dispatched asynchronously, and while they finish the idle workers are
        refilled with *speculate*.  Results are committed exactly as
        freshly-walked ones, in the same order, after the whole batch is in.
    :param speculate: Directions a *later* call is likely to request (e.g. the
        next annealing step's candidate neighbourhoods), most likely first —
        either a fixed sequence of groups, or a callable
        ``f(partial) -> groups`` that ranks them from this batch's results so
        far (``partial[i]`` is ``(delta, identified)`` for directions already
        known, else ``None``).  Handed to ``prefetcher.speculate`` after this
        batch's own walks are queued and again after each of them finishes; only
        idle workers are used and nothing is committed here.
    :return: List of ``(score, identified)`` (signed objective score, ``-inf`` on failure) aligned with *z_list*.
    """
    n = len(z_list)
    if n == 0:
        return []

    # --- Serial path ---------------------------------------------------
    if pool is None or (n <= 1 and prefetcher is None):
        out: List[Tuple[float, bool]] = []
        for z in z_list:
            if valid_fn is not None and not valid_fn(z):
                out.append((float("-inf"), False))
                if eval_ctx.get("stats") is not None:
                    eval_ctx["stats"].add("outside")
            else:
                out.append(evaluate_in_flatland(z, **eval_ctx))
        return out

    # --- Parallel path -------------------------------------------------
    geom = eval_ctx["geom"]
    shard = eval_ctx["shard"]
    start = eval_ctx["start"]
    constant = eval_ctx["constant"]
    seen: dict = eval_ctx["seen_trajectories"]
    handler_cache: dict = eval_ctx["handler_cache"]
    cmf_id: str = eval_ctx["cmf_id"]
    shard_id: str = eval_ctx["shard_id"]
    shard_encoding_str: str = eval_ctx["shard_encoding_str"]
    stats = eval_ctx.get("stats")
    objective_name = active_objective()

    results: List[Optional[Tuple[float, bool]]] = [None] * n
    # trajectory_id -> (direction, fingerprint, [batch indices]) for the walk group.
    groups: Dict[str, tuple] = {}

    for i, z in enumerate(z_list):
        if valid_fn is not None and not valid_fn(z):
            results[i] = (float("-inf"), False)
            if stats is not None:
                stats.add("outside")
            continue
        direction, tid, fp = flatland_trajectory_key(
            z, geom=geom, shard=shard, start=start,
            shard_id=shard_id, shard_encoding_str=shard_encoding_str,
        )
        rec = seen.get(tid, {}).get(constant.name)
        if tier1_record_fresh(rec, fp):
            cached = score_record(rec, objective_name)
            if cached is not None:  # already scored for this constant
                results[i] = cached
                if stats is not None:
                    stats.scored(tid)
                    stats.note_score(cached[0])
                continue
        if tid in handler_cache:  # walk cached — cheap recompute, no new walk
            results[i] = evaluate_in_flatland(z, **eval_ctx)
            continue
        # Needs a walk — dedupe directions that share a primitive ray.
        grp = groups.get(tid)
        if grp is None:
            groups[tid] = (direction, fp, [i])
        else:
            grp[2].append(i)

    if groups:
        group_items = list(groups.items())          # deterministic (insertion) order
        args = [
            (gi, direction, constant, cmf_id, shard_id, shard_encoding_str)
            for gi, (tid, (direction, fp, idxs)) in enumerate(group_items)
        ]
        # Dynamic load balancing: ``imap_unordered`` with ``chunksize=1`` lets a
        # worker pull the next trajectory the instant it is free, so a few long
        # (deep-walk) trajectories can't stall a statically-assigned ``map`` chunk
        # while other cores idle.  Results are reassembled by group index and then
        # processed in deterministic group order, so the sink / ``seen`` updates and
        # the returned batch values are identical to the old ``pool.map`` path.
        walked: List = [None] * len(group_items)
        if prefetcher is None:
            for gi, res in pool.imap_unordered(_pool_walk, args, chunksize=1):
                walked[gi] = res
        else:
            # Take walks the prefetcher already started; queue the rest first so
            # they are not stuck behind speculation.  Claim the prefetched handles
            # *before* advancing the step (which may evict).
            handles = {}
            for gi, (tid, _grp) in enumerate(group_items):
                if prefetcher.has(tid):
                    handles[gi] = prefetcher.claim(tid)
                else:
                    handles[gi] = pool.apply_async(_pool_walk, (args[gi],))
            prefetcher.next_step()
            partial = list(results)            # ranking view only — never committed
            _speculate(prefetcher, speculate, partial)
            # Collect as walks finish; after each, refill the idle workers with
            # the (re-ranked) speculation.  Commit order is unaffected (below).
            pending = set(range(len(group_items)))
            while pending:
                done = [gi for gi in sorted(pending) if handles[gi].ready()]
                if not done:
                    if _wait_any([handles[gi] for gi in pending] + prefetcher.pending_handles()):
                        _speculate(prefetcher, speculate, partial)
                        continue
                    done = [min(pending)]      # no futures to wait on: block on the oldest
                for gi in done:
                    pending.discard(gi)
                    walked[gi] = handles[gi].get()[1]
                    preview = _preview_score(walked[gi], objective_name)
                    for i in group_items[gi][1][2]:
                        partial[i] = preview
                _speculate(prefetcher, speculate, partial)
        for (tid, (direction, fp, idxs)), res in zip(group_items, walked):
            scored = _commit_walk(eval_ctx, tid, res, len(idxs), objective_name)
            for i in idxs:
                results[i] = scored

    elif prefetcher is not None and speculate:
        # Nothing to walk for this batch (all cached) — still keep the
        # speculation for the next step running.
        prefetcher.next_step()
        _speculate(prefetcher, speculate, list(results))

    return [r if r is not None else (float("-inf"), False) for r in results]



def _commit_walk(eval_ctx: dict, tid: str, res, n_requests: int, objective_name: str) -> Tuple[float, bool]:
    """
    Commit one finished pool walk exactly as the serial evaluator would: sink the row, cache it in ``seen``, count it.

    Shared by :func:`evaluate_batch` and :class:`AsyncRayEvaluator`, so both commit a walk the same way.

    :param eval_ctx: The evaluation context (``sink``, ``seen_trajectories``, ``constant``, ``shard_id``, ``stats``).
    :param tid: Trajectory id of the walk.
    :param res: The :func:`_pool_walk` payload ``(matrix, value_sympy, dto)`` or a :class:`WalkError`.
    :param n_requests: How many requested directions share this walk (counted as ``revisited`` beyond the first,
        or all as ``failed``).
    :param objective_name: The active objective.
    :return: ``(score, identified)``; ``(-inf, False)`` for a failed walk.
    """
    stats = eval_ctx.get("stats")
    if isinstance(res, WalkError):
        Logger(
            f"Parallel walk failed — shard {eval_ctx['shard_id']}, "
            f"trajectory {tid[:8]}…: {res.message}",
            Logger.Levels.warning,
        ).log()
        if stats is not None:
            stats.add("failed", n_requests)
        return float("-inf"), False
    matrix, vsym, dto = res
    if stats is not None:
        stats.walked(tid, cached_walk=False, ok=True)
        stats.add("revisited", n_requests - 1)   # same ray requested again while it was walked
    emit_row(eval_ctx["sink"], tid, (matrix, vsym, dto))
    record = json.loads(dto.to_json_line())
    eval_ctx["seen_trajectories"].setdefault(tid, {})[eval_ctx["constant"].name] = record
    scored = score_record(record, objective_name)
    if scored is None:
        scored = (float("-inf"), bool(dto.identified))
    elif stats is not None:
        stats.note_score(scored[0])
    return scored


class AsyncRayEvaluator:
    """
    Evaluate single directions asynchronously on a shard's walk cache, walking each ray at most once.

    The asynchronous micro-climb (``search.MICRO_CLIMB_SCHEDULE = 'async'``, R91) asks for one climb's candidates
    and goes on with other climbs while the walks run.  :meth:`submit` resolves a direction at once when it can —
    a fresh ``seen`` row (Case A), or a walk cached in ``handler_cache`` / no pool (in-process
    :func:`evaluate_in_flatland`) — and otherwise starts its walk on the pool, **unless the same ray is already
    walking**: then the request joins that walk (in-flight dedup), so two climbs asking for one ray concurrently
    still walk it once.  :meth:`wait` blocks until at least one walk finishes and commits every finished walk
    exactly as :func:`evaluate_batch` does (sink row, ``seen`` cache, stats), once per walk.

    Works with any pool that has ``apply_async`` returning ``ready()`` / ``get()`` handles.  With
    :class:`~dreamer.utils.resilient_pool.ResilientPool` handles it sleeps on their futures (no polling); a worker
    death wakes the wait, and the handle's ``get()`` runs the pool's recovery (resubmission, smaller pool, or the
    ``on_death`` result — a failed walk).  When none of its walks has a future (all in the pool's own queue) it
    blocks on the oldest walk's ``get()``, which also recovers a broken executor.

    **Window.**  At most ``window × workers`` walks are on the pool at once (the pool's ``_window``, default 2, times
    its current worker count ``_processes``, which includes cores an elastic pool borrowed, R23); the others wait in
    a local FIFO and go to the pool, in request order, as walks finish (read again at every top-up, so a pool that
    grows gets more).  The pool's own queue is FIFO and always holds about ``workers`` waiting walks while the local
    FIFO is not empty, so the walks start in the same order as with no window: the schedule, results and rows do not
    change.  It bounds the cost of :meth:`wait` and what a worker death exposes: a death recovers and requeues every
    walk on the pool, and when a death leaves no start marker ``ResilientPool`` blames every task its broken
    executor held (at most workers + 1) and runs a task blamed twice alone — before the start markers it blamed
    every unfinished task, and with the whole frontier on the pool two deaths ran hundreds of walks one by one
    (parallelism review F2).  Elastic pools still see more walks
    queued than workers, which is what makes them borrow.  A pool that tells no worker count gets every walk at once.

    Rows are committed in completion order (by submission order among walks that finish together); the
    micro-climb hands them to a :class:`~dreamer.search.methods.flatland.row_chunks.ChunkedRowSink`, which writes
    them in a timing-independent order (see :func:`~dreamer.search.methods.flatland.discrete_local_max.\
parallel_micro_climb`).

    :param eval_ctx: The evaluation context (same dict :func:`evaluate_batch` takes).
    :param pool: The per-shard eval pool, or ``None`` (every request is evaluated in-process at once).
    :param walk_fn: Pool task function; default :func:`_pool_walk` (looked up at submission).
    """

    def __init__(self, eval_ctx: dict, pool, walk_fn: Optional[Callable] = None):
        self.ctx = eval_ctx
        self.pool = pool
        self._walk_fn = walk_fn
        self._objective = active_objective()
        # tid -> [handle (None while in the local FIFO), submission number, number of requests]
        self._flying: Dict[str, list] = {}
        self._queued: "collections.deque" = collections.deque()   # (tid, task args) not on the pool yet
        self._on_pool = 0
        self._seq = 0
        self.stats = {"submitted": 0, "joined": 0, "immediate": 0}

    def pending(self) -> int:
        """
        Walks started and not yet committed.
        :return: Their number.
        """
        return len(self._flying)

    def key(self, z) -> str:
        """
        The key :meth:`submit` and :meth:`wait` use for direction *z* (its trajectory id), without requesting it.
        :param z: Flatland integer direction (any scaling).
        :return: The trajectory id.
        """
        ctx = self.ctx
        return flatland_trajectory_id(z, geom=ctx["geom"], shard=ctx["shard"], start=ctx["start"],
                                      shard_id=ctx["shard_id"], shard_encoding_str=ctx["shard_encoding_str"])

    def submit(self, z) -> Tuple[str, Optional[Tuple[float, bool]]]:
        """
        Request the score of flatland direction *z*.

        :param z: Flatland integer direction (any scaling).
        :return: ``(trajectory id, result)``: *result* is ``(score, identified)`` when known now, else ``None`` —
            then it arrives later from :meth:`wait` under the same trajectory id.
        """
        ctx = self.ctx
        direction, tid, fp = flatland_trajectory_key(
            z, geom=ctx["geom"], shard=ctx["shard"], start=ctx["start"],
            shard_id=ctx["shard_id"], shard_encoding_str=ctx["shard_encoding_str"],
        )
        flying = self._flying.get(tid)
        if flying is not None:                      # the same ray is walking: join it
            flying[2] += 1
            self.stats["joined"] += 1
            return tid, None
        stats = ctx.get("stats")
        rec = ctx["seen_trajectories"].get(tid, {}).get(ctx["constant"].name)
        if tier1_record_fresh(rec, fp):
            cached = score_record(rec, self._objective)
            if cached is not None:                  # already scored for this constant
                if stats is not None:
                    stats.scored(tid)
                    stats.note_score(cached[0])
                self.stats["immediate"] += 1
                return tid, cached
        if self.pool is None or tid in ctx["handler_cache"]:
            self.stats["immediate"] += 1            # serial, or walk cached: cheap recompute, no new walk
            return tid, evaluate_in_flatland(z, **ctx)
        args = (0, direction, ctx["constant"], ctx["cmf_id"], ctx["shard_id"], ctx["shard_encoding_str"])
        self._flying[tid] = [None, self._seq, 1]
        self._queued.append((tid, args))
        self._seq += 1
        self.stats["submitted"] += 1
        self._top_up()
        return tid, None

    def _window(self) -> Optional[int]:
        """
        How many walks may be on the pool now.
        :return: ``window × workers``, or ``None`` (no limit) when the pool tells no worker count.
        """
        workers = getattr(self.pool, "_processes", None)
        if not isinstance(workers, int):
            return None
        return max(1, int(getattr(self.pool, "_window", 2)) * workers)

    def _top_up(self) -> None:
        """Move walks from the local FIFO to the pool, in request order, up to the window."""
        limit = self._window()
        fn = self._walk_fn or _pool_walk
        while self._queued and (limit is None or self._on_pool < limit):
            tid, args = self._queued.popleft()
            self._flying[tid][0] = self.pool.apply_async(fn, (args,))
            self._on_pool += 1

    def wait(self) -> List[Tuple[str, Tuple[float, bool]]]:
        """
        Block until at least one pending walk finishes; commit and return every finished one.

        :return: ``(trajectory id, (score, identified))`` per committed walk, in submission order; empty when
            nothing is pending.
        """
        if not self._flying:
            return []
        self._top_up()
        ready = self._ready()
        if not ready:
            on_pool = {t: v for t, v in self._flying.items() if v[0] is not None}
            handles = [v[0] for v in on_pool.values()]
            # No future to sleep on: with ResilientPool handles the walks wait in the pool's own queue, maybe behind
            # a broken executor that only get() recovers (review 2026-12-24, N1), so block on the oldest walk's
            # get() below; only handles of other pools (no ``_task``) are polled.
            if not _wait_any(handles) and all(getattr(h, "_task", None) is None for h in handles):
                self._poll(handles)
            ready = self._ready() or [min(on_pool, key=lambda t: on_pool[t][1])]
        out = []
        for tid in sorted(ready, key=lambda t: self._flying[t][1]):
            handle, _seq, n = self._flying[tid]
            res = handle.get()[1]                   # after a worker death: the pool's recovery runs here
            del self._flying[tid]
            self._on_pool -= 1
            out.append((tid, _commit_walk(self.ctx, tid, res, n, self._objective)))
        self._top_up()
        return out

    def _ready(self) -> List[str]:
        """
        Trajectory ids whose walks have finished (never blocks).
        :return: The ids.
        """
        return [tid for tid, v in self._flying.items() if v[0] is not None and v[0].ready()]

    @staticmethod
    def _poll(handles: list, interval: float = 0.005) -> None:
        """
        Wait for any of *handles* when they expose no future (``multiprocessing.Pool`` results, test doubles).
        :param handles: ``ready()`` handles.
        :param interval: Seconds between checks.
        """
        while not any(h.ready() for h in handles):
            wait = getattr(handles[0], "wait", None)
            if callable(wait):
                wait(interval)
            else:
                time.sleep(interval)


def _discard(res) -> None:
    """
    Give up an unclaimed pool result: ``discard()`` when the handle has it (:class:`ResilientPool` results: the pool
    drops the task and its payload), else nothing (other pools: a finished ``multiprocessing.Pool`` result is no longer
    held by its pool).
    :param res: The ``AsyncResult``-like handle.
    """
    discard = getattr(res, "discard", None)
    if callable(discard):
        discard()


def _speculate(prefetcher: "WalkPrefetcher", speculate, partial: list) -> None:
    """
    Hand *speculate* (groups, or ``f(partial) -> groups``) to the prefetcher, if it has idle slots.
    :param prefetcher: The prefetcher.
    :param speculate: Fixed groups, a ranking callable, or ``None``.
    :param partial: The batch's results so far (``None`` for unknown entries), passed to a callable.
    """
    if not speculate or prefetcher.free_slots() <= 0:
        return
    groups = speculate(partial) if callable(speculate) else speculate
    if groups:
        prefetcher.speculate(groups)


def _preview_score(res, objective_name: str) -> Optional[Tuple[float, bool]]:
    """
    Score of a finished walk payload for *ranking* speculation (not committed).
    :param res: A :func:`_pool_walk` payload or :class:`WalkError`.
    :param objective_name: The active objective.
    :return: ``(score, identified)``; ``(-inf, …)`` for a failed walk or a missing objective.
    """
    if isinstance(res, WalkError):
        return (float("-inf"), False)
    dto = res[2]
    scored = score_record(json.loads(dto.to_json_line()), objective_name)
    return scored if scored is not None else (float("-inf"), bool(dto.identified))


def _wait_any(handles: list) -> bool:
    """
    Block until any of *handles* finishes.

    Uses the underlying ``concurrent.futures`` futures of :class:`ResilientPool`
    results.  A future that failed (dead worker) also wakes the wait — its
    handle's ``get()`` then runs the pool's recovery.

    :param handles: ``AsyncResult``-like handles.
    :return: ``True`` after waiting; ``False`` (without waiting) when no handle exposes a future
        (other pools, test doubles); the caller then blocks on one ``get()``.
    """
    from concurrent.futures import FIRST_COMPLETED, wait

    futures = []
    for h in handles:
        fut = getattr(getattr(h, "_task", None), "future", None)
        if fut is not None:
            futures.append(fut)
    if not futures:
        return False
    wait(futures, return_when=FIRST_COMPLETED)
    return True
