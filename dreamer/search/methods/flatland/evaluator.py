"""
Shared flatland trajectory evaluator.

Provides :func:`evaluate_in_flatland` — the walk-reuse logic shared by
SmallAngleSearch, GeneticSearch, SimulatedAnnealingSearch, and the gradient
methods.  It evaluates a flatland integer vector ``z`` for **one constant**,
emits the flat per-``(trajectory, constant)`` :class:`TrajectoryDTO` to a
``sink`` as ``(None, const_sympy, dto)``, and returns ``(score, identified)`` — where ``score`` is the signed
"higher is better" value of the active optimisation objective.
"""

import json
import math
import time
from typing import Callable, Dict, Optional, Tuple

from dreamer.extraction.shard import Shard
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.utils.constants.constant import Constant
from dreamer.utils import monitoring
from dreamer.utils.logger import Logger
from dreamer.utils.storage.optimization_objectives import score_record
from dreamer.utils.storage.trajectory_attributes import (
    TrajectoryAttributesHandler,
    _position_to_tuple,
    build_trajectory_dtos,
    derive_trajectory_id,
    tier1_config_fingerprint,
    walk_depth_for,
)
from dreamer.utils.walk_type import searchable_walk_type
from dreamer.configs import config
from dreamer.utils.storage.attribute_fingerprints import tier1_record_fresh
from dreamer.utils.task_memory import release_task_memory

search_config = config.search


def active_objective() -> str:
    """
    The system-wide optimisation objective the search stage scores against.
    :return: ``config.system.OPTIMIZATION_OBJECTIVE`` (e.g. ``"delta"``).
    """
    return config.system.OPTIMIZATION_OBJECTIVE


def _dto_record(dto) -> dict:
    """
    The flat dict form of *dto* (JSON-native types) for the in-memory cache.
    :param dto: A :class:`TrajectoryDTO`.
    :return: The row as a dict, exactly as it would be stored.
    """
    return json.loads(dto.to_json_line())


def emit_row(sink: Callable, trajectory_id: str, item) -> None:
    """
    Hand one new row to *sink*, with its trajectory id when the sink takes it.

    A sink with a ``keyed(trajectory_id, item)`` method (the micro-climb's
    :class:`~dreamer.search.methods.flatland.row_chunks.ChunkedRowSink`, which orders rows by trajectory) gets the
    id; any other sink is called as ``sink(item)``.

    :param sink: The row sink of the evaluation context.
    :param trajectory_id: Trajectory id of the row.
    :param item: The sink tuple ``(matrix or None, constant sympy, dto)``.
    """
    keyed = getattr(sink, "keyed", None)
    if keyed is not None:
        keyed(trajectory_id, item)
    else:
        sink(item)


def flatland_trajectory_id(z, *, geom: FlatlandGeometry, shard: Shard, start, shard_id: str,
                           shard_encoding_str: str) -> str:
    """
    The trajectory id of flatland direction *z* (the id part of :func:`flatland_trajectory_key`, without the
    fingerprint).

    :param z: Flatland integer vector (any scaling).
    :param geom: Flatland geometry of the shard.
    :param shard: The shard.
    :param start: Start point of the trajectory.
    :param shard_id: Shard identifier.
    :param shard_encoding_str: Shard encoding string.
    :return: The (constant-independent) trajectory id.
    """
    direction = geom.to_real_primitive(z)
    return derive_trajectory_id(
        shard_id, shard.cmf_name, shard_encoding_str, _position_to_tuple(start), _position_to_tuple(direction)
    )


def flatland_trajectory_key(
    z,
    *,
    geom: FlatlandGeometry,
    shard: Shard,
    start,
    shard_id: str,
    shard_encoding_str: str,
) -> Tuple[object, str, str]:
    """
    Compute the cache key for a flatland direction *z* without walking it.

    Centralises the (primitive direction → ``trajectory_id`` + Tier-1
    fingerprint) derivation so the serial :func:`evaluate_in_flatland` and the
    batched parallel evaluators agree exactly on how a trajectory is identified
    and when a cached record is stale.

    :param z: Flatland integer vector (any scaling; it is GCD-reduced first).
    :param geom: Flatland geometry of the shard.
    :param shard: The shard (its CMF, CMF name and walk type enter the id / fingerprint).
    :param start: Start point of the trajectory.
    :param shard_id: Shard identifier.
    :param shard_encoding_str: Shard encoding string.
    :return: ``(direction, trajectory_id, current_fp)`` — the primitive
        real-space direction, its (constant-independent) trajectory id, and the
        current Tier-1 config fingerprint.
    """
    direction = geom.to_real_primitive(z)
    start_t = _position_to_tuple(start)
    dir_t = _position_to_tuple(direction)
    trajectory_id = derive_trajectory_id(
        shard_id, shard.cmf_name, shard_encoding_str, start_t, dir_t
    )
    current_fp = tier1_config_fingerprint(
        walk_depth_for(shard.cmf, direction), walk_type=searchable_walk_type(shard),
    )
    return direction, trajectory_id, current_fp


class EvalStats:
    """
    How a search method's evaluations of one ``(shard, constant)`` were served; also tracks the best score and
    announces improvements as ``new_best`` monitoring events.

    Every evaluation of a direction lands in exactly one bucket:

    * ``reused`` — a fresh stored row from an **earlier run** (or the analysis
      stage) already carries the objective: scored without a walk;
    * ``revisited`` — the row was computed **earlier in this run** (the method
      came back to the same ray, or two directions in one batch share a ray);
    * ``cached_walk`` — no row for this constant yet, but the trajectory's walk
      is still in the handler cache (another constant walked it): only this
      constant's values are computed;
    * ``new`` — a new walk (``stale`` of them replace a stored row whose
      fingerprint no longer matches the configuration);
    * ``failed`` — the walk or its evaluation raised;
    * ``outside`` — the direction left the cone (never walked).
    """

    _FIELDS = ("reused", "revisited", "cached_walk", "new", "stale", "failed", "outside")

    #: A ``new_best`` event needs at least this much gain, or this many seconds
    #: since the last one (so a creeping optimiser does not flood the log).
    BEST_MIN_GAIN = 1e-3
    BEST_MIN_SECONDS = 10.0

    def __init__(self, seen_trajectories: dict, constant_name: str):
        """
        Snapshot which trajectories already have a row for the constant.
        :param seen_trajectories: The method's ``{trajectory_id: {constant: record}}``
            cache **as loaded from the store**, before the method runs — rows present
            now count as ``reused`` later, rows added during the run as ``revisited``.
        :param constant_name: The constant being searched.
        """
        self._stored = {tid for tid, by_const in seen_trajectories.items() if constant_name in by_const}
        self.counts = dict.fromkeys(self._FIELDS, 0)
        self.constant_name = constant_name
        self.best: Optional[float] = None          # best (signed) objective score seen
        self._best_announced: Optional[float] = None
        self._best_announced_at = 0.0

    def note_score(self, score: float) -> None:
        """
        Track the best finite score; announce an improvement as a ``new_best`` event when it gains at least
        ``BEST_MIN_GAIN`` or ``BEST_MIN_SECONDS`` passed since the last announcement (the first is always announced).
        :param score: Signed objective score of one evaluation (``None`` / non-finite are ignored).
        """
        if score is None or not math.isfinite(score) or (self.best is not None and score <= self.best):
            return
        self.best = score
        now = time.time()
        first = self._best_announced is None
        if (first or score - self._best_announced >= self.BEST_MIN_GAIN
                or now - self._best_announced_at >= self.BEST_MIN_SECONDS):
            self._best_announced, self._best_announced_at = score, now
            monitoring.event("new_best", f"{self.constant_name}: new best {active_objective()} = {score:.6g}",
                             constant=self.constant_name, objective=active_objective(), score=score,
                             evaluations=self.total)

    def scored(self, trajectory_id: str) -> None:
        """
        Count an evaluation answered by a fresh row (no walk): ``reused`` when the row was in the store before the
        run, else ``revisited``.
        :param trajectory_id: Id of the trajectory.
        """
        self.counts["reused" if trajectory_id in self._stored else "revisited"] += 1

    def walked(self, trajectory_id: str, *, cached_walk: bool, ok: bool) -> None:
        """
        Count an evaluation that needed a walk (new, or on a cached handler).
        :param trajectory_id: Id of the trajectory (a new walk of a stored one also counts as ``stale``).
        :param cached_walk: Whether the walk came from the handler cache.
        :param ok: Whether the walk and its evaluation succeeded (else counted as ``failed``).
        """
        if not ok:
            self.counts["failed"] += 1
        elif cached_walk:
            self.counts["cached_walk"] += 1
        else:
            self.counts["new"] += 1
            if trajectory_id in self._stored:
                self.counts["stale"] += 1

    def add(self, field: str, n: int = 1) -> None:
        """
        Count *n* evaluations in *field*.
        :param field: One of the counter names (in practice ``revisited`` / ``failed`` / ``outside``).
        :param n: Number of evaluations.
        """
        self.counts[field] += n

    @property
    def total(self) -> int:
        """
        Number of evaluations counted (``stale`` is a subset of ``new`` and is not added again).
        :return: The total count.
        """
        return sum(v for k, v in self.counts.items() if k != "stale")

    def summary(self) -> str:
        """
        One-line summary of the counts.
        :return: ``N evaluations → a reused · b revisited · … · f new`` (zero optional buckets left out).
        """
        c = self.counts
        parts = [f"{c['reused']} reused", f"{c['revisited']} revisited"]
        if c["cached_walk"]:
            parts.append(f"{c['cached_walk']} on a cached walk")
        parts.append(f"{c['new']} new" + (f" ({c['stale']} replacing stale rows)" if c["stale"] else ""))
        if c["failed"]:
            parts.append(f"{c['failed']} failed")
        if c["outside"]:
            parts.append(f"{c['outside']} outside the cone")
        return f"{self.total} evaluations → " + " · ".join(parts)


def log_eval_stats(method: str, shard_id: str, constant_name: str, stats: "EvalStats",
                   lookahead: Optional[dict] = None) -> None:
    """
    Log the per-``(shard, constant)`` reuse summary of a search method and emit it as an ``eval_stats`` event.

    Same vocabulary as the analysis / hedgehog plan lines (``reused`` · ``new``).

    :param method: Human-readable method name (e.g. ``"Simulated Annealing"``).
    :param shard_id: The shard searched.
    :param constant_name: The constant searched.
    :param stats: The counts collected during the run.
    :param lookahead: Optional speculative look-ahead counters
        (``submitted`` / ``taken`` / ``dropped``); reported with the hit rate
        ``taken / submitted`` in the ``eval_stats`` event.
    """
    Logger(
        f"{method} — shard {shard_id[:24]}…, {constant_name}: {stats.summary()}",
        Logger.Levels.info,
    ).log()
    fields = dict(stats.counts, method=method, shard=shard_id, constant=constant_name,
                  evaluations=stats.total, best=stats.best, objective=active_objective())
    if lookahead:
        fields["lookahead"] = dict(lookahead, hit_rate=(lookahead["taken"] / lookahead["submitted"]
                                                        if lookahead.get("submitted") else None))
    monitoring.event("eval_stats", f"{method}: {stats.summary()}", **fields)


def evaluate_in_flatland(
    z,
    *,
    geom: FlatlandGeometry,
    shard: Shard,
    start,
    constant: Constant,
    cmf_id: str,
    shard_id: str,
    shard_encoding_str: str,
    sink: Callable,
    seen_trajectories: dict,
    handler_cache: Dict[str, "TrajectoryAttributesHandler"],
    stats: Optional[EvalStats] = None,
) -> Tuple[float, bool]:
    """
    Compute the objective score / identified for *constant* at flatland *z*.

    Returns ``(score, identified)``, where ``score`` is the **signed** value of
    ``system.OPTIMIZATION_OBJECTIVE`` oriented so *larger is always better*.  For
    the default ``"delta"`` objective ``score`` is exactly δ.

    ``seen_trajectories`` is the nested ``{trajectory_id: {constant: record}}``
    cache; the reuse decision is **per constant**:

    * **Cached** — a fresh (matching-fingerprint) row for this constant already
      carries the objective column → score it, no handler, no walk.
    * **Reuse walk** — a :class:`TrajectoryAttributesHandler` for this
      ``trajectory_id`` is in *handler_cache* (another constant walked it this
      run) → reuse it, compute only this constant.
    * **New** — build the handler, full walk.

    A newly computed row is emitted to *sink* as ``(None, const_sympy, dto)`` and
    stored in *seen_trajectories*; the handler (without its walk products) goes to
    *handler_cache*.  A failed walk scores ``(-inf, False)``.

    Runs single-threaded in the main process (batch parallelism is process-based;
    see :func:`flatland.parallel_eval.evaluate_batch`), so no locking is needed.

    :param z: Flatland integer vector to evaluate.
    :param geom: Flatland geometry of the shard.
    :param shard: The shard (its CMF is walked).
    :param start: Start point of the walk.
    :param constant: The constant to score against.
    :param cmf_id: Parent CMF identifier (written to the DTO).
    :param shard_id: Shard identifier (written to the DTO).
    :param shard_encoding_str: Shard encoding string (written to the DTO).
    :param sink: Callable receiving each new row.
    :param seen_trajectories: ``{trajectory_id: {constant: record}}`` cache; updated in place.
    :param handler_cache: ``{trajectory_id: TrajectoryAttributesHandler}`` walk cache; updated in place.
    :param stats: Optional :class:`EvalStats` to count how the evaluation was served.
    :return: ``(score, identified)``; ``score`` is ``-inf`` when the walk failed or the objective is missing.
    """
    # Always walk the GCD-reduced (primitive) ray: the objective depends on the
    # direction's angle, not its length, so scaled/doubled copies of ``z`` share a
    # ``trajectory_id`` and reuse the cached walk.  The fingerprint guards Tier-1
    # staleness (walk depth / walk type / identification tolerances).
    direction, trajectory_id, current_fp = flatland_trajectory_key(
        z, geom=geom, shard=shard, start=start,
        shard_id=shard_id, shard_encoding_str=shard_encoding_str,
    )

    objective_name = active_objective()
    bucket = seen_trajectories.get(trajectory_id, {})
    seen_record = bucket.get(constant.name)

    # --- Cached: this constant's row is fresh and already scored ---
    if tier1_record_fresh(seen_record, current_fp):
        cached = score_record(seen_record, objective_name)
        if cached is not None:
            if stats is not None:
                stats.scored(trajectory_id)
                stats.note_score(cached[0])
            return cached

    # --- Compute (reusing the cached handler when available) ---
    cached_handler = handler_cache.get(trajectory_id)
    started = time.perf_counter()
    try:
        if cached_handler is not None:
            handler = cached_handler
        else:
            handler = TrajectoryAttributesHandler.from_cmf(
                shard.cmf, direction, start, constant=None, searchable=shard
            )
        dtos = build_trajectory_dtos(
            handler,
            cmf_id=cmf_id,
            shard_id=shard_id,
            cmf_name=shard.cmf_name,
            shard_encoding_str=shard_encoding_str,
            start=start,
            direction=direction,
            constants=[constant],
            # Tier-2 in the same scope as the walk (no second walk / LIReC).
            extra_metrics=tuple(search_config.TIER2_ATTRIBUTES),
        )
    except Exception as exc:
        Logger(
            f"Flatland evaluator handler error — shard {shard_id}, "
            f"direction={direction}, constant={constant.name}: {exc}",
            Logger.Levels.warning,
        ).log()
        if stats is not None:
            stats.walked(trajectory_id, cached_walk=cached_handler is not None, ok=False)
        return float("-inf"), False

    if not dtos:
        if stats is not None:
            stats.walked(trajectory_id, cached_walk=cached_handler is not None, ok=False)
        return float("-inf"), False
    from dreamer.utils.storage.trajectory_attributes import preferred_row
    dto = preferred_row(dtos)
    if stats is not None:
        stats.walked(trajectory_id, cached_walk=cached_handler is not None, ok=True)

    emit_row(sink, trajectory_id, (None, constant.value_sympy, dto))
    # Keep the handler's computed values, not its walk products (megabytes per
    # long trajectory, x HANDLER_CACHE_SIZE); a later constant re-walks.
    handler.release_walks()
    handler_cache[trajectory_id] = handler
    release_task_memory(time.perf_counter() - started)
    record = _dto_record(dto)
    seen_trajectories.setdefault(trajectory_id, {})[constant.name] = record

    scored = score_record(record, objective_name)
    if scored is None:
        return float("-inf"), bool(dto.identified)
    if stats is not None:
        stats.note_score(scored[0])
    return scored
