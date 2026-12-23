"""
Discrete orthogonal-neighbour hill-climb — the lattice local-maximum certificate.

:func:`discrete_hill_climb` ends the gradient-based flatland search methods
(Gradient Ascent, Hybrid SPSA); :func:`discrete_micro_climb` /
:func:`parallel_micro_climb` are the micro-hill-climb finalization run after any
search method (``dreamer.search.searchers.micro_climb_finalize``).  Scores are the
signed active objective (δ by default; "δ" below).  A continuous / stochastic ascent realises each direction through
:func:`snap_to_trajectory`, so its objective ``δ(snap(d))`` is piecewise-constant
on the integer lattice: when the continuous loop stops, the returned trajectory
is only a *true* local maximum **at the lattice resolution** if no minimal integer
move — one coordinate ``±1``, in-cone, within the length cap — yields a strictly
larger δ.

:func:`discrete_hill_climb` provides that certificate: it greedily climbs the
``2·d_flat`` orthogonal neighbours until none strictly improves δ, then declares
the discrete local maximum.  Neighbours are cone-filtered (``A·v ≤ 0``) so invalid
shards are never walked, and the batch is optionally evaluated across a per-shard
process pool.  Running it as the final step of an ascent guarantees the method
returns a genuine ±1 local max — the honest "the resolution is exhausted" stop.

:func:`parallel_micro_climb` runs many climbs together and merges climbs that
reach the same ±1 local maximum, so their Phase B runs once (same result).  Its
``'async'`` schedule (``search.MICRO_CLIMB_SCHEDULE``) advances each climb as soon
as its own walks are back instead of in rounds (same result), and both schedules write
the new rows in the same deterministic chunks (byte-identical shard files).
"""

import math
from typing import Callable, List, Optional, Set, Tuple

import numpy as np

from dreamer.configs.search import MICRO_CLIMB_SCHEDULE_CHOICES
from dreamer.extraction.utils.fast_gcd import reduce_to_primitive
from dreamer.search.methods.flatland.evaluator import evaluate_in_flatland
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.search.methods.flatland.lattice import snap_to_trajectory
from dreamer.search.methods.flatland.parallel_eval import AsyncRayEvaluator, evaluate_batch
from dreamer.search.methods.flatland.row_chunks import ChunkedRowSink


def orthogonal_neighbours(
    z: np.ndarray,
    geom: FlatlandGeometry,
    max_norm: float,
    traj_norm: str,
) -> List[np.ndarray]:
    """
    Return the in-cone, length-capped ``±1`` orthogonal neighbours of ``z``.

    Builds the ``2·d_flat`` candidates (one coordinate ``±1``, a *raw* minimal
    integer step — not GCD-reduced — so the move is the smallest faithful lattice
    step), then keeps only those inside the shard cone (``A·v ≤ 0`` via
    ``is_inside_many``) and within the real-space norm cap, so invalid shards are
    never walked.

    :param z: Current integer flatland trajectory.
    :param geom: Flatland geometry (cone filter + norm).
    :param max_norm: Trajectory norm cap.
    :param traj_norm: Norm used for the length cap (``SEARCH_TRAJ_NORM``).
    :return: List of admissible neighbour vectors (possibly empty).
    """
    z = np.asarray(z, dtype=np.int64)
    d_flat = geom.d_flat
    cands = np.repeat(z[None, :], 2 * d_flat, axis=0)
    for i in range(d_flat):
        cands[2 * i, i] += 1
        cands[2 * i + 1, i] -= 1

    inside = geom.is_inside_many(cands)
    within = geom.traj_norm_many(cands, traj_norm) <= max_norm
    keep = inside & within
    return [cands[j] for j in np.nonzero(keep)[0]]


def evaluate_neighbours(
    neighbours: List[np.ndarray],
    eval_ctx: dict,
    pool=None,
) -> List[Tuple[float, bool]]:
    """
    Evaluate a neighbour batch, optionally across a per-shard process pool.

    :param neighbours: Admissible neighbour vectors.
    :param eval_ctx: Evaluation context for :func:`evaluate_in_flatland`.
    :param pool: Optional persistent per-shard process pool.
    :return: ``(delta, identified)`` per neighbour, in input order.
    """
    if pool is not None and len(neighbours) > 1:
        return evaluate_batch(neighbours, eval_ctx=eval_ctx, pool=pool)
    return [evaluate_in_flatland(z, **eval_ctx) for z in neighbours]


def discrete_hill_climb(
    cur_z: np.ndarray,
    cur_delta: float,
    *,
    geom: FlatlandGeometry,
    eval_ctx: dict,
    max_norm: float,
    traj_norm: str,
    improve_threshold: float,
    pool=None,
    on_local_max: Optional[Callable[[np.ndarray, float], None]] = None,
) -> Tuple[np.ndarray, float]:
    """
    Greedily climb the ``2·d_flat`` minimal integer neighbours until a local max.

    Repeatedly evaluates the in-cone, length-capped orthogonal neighbours of
    ``cur_z`` and moves to the best identified one that beats the current δ by
    more than ``improve_threshold``.  When no neighbour strictly improves, ``cur_z``
    is the true discrete local maximum at the lattice resolution and the climb stops.

    Calling this once at the end of an ascent is the local-maximum *certificate*:
    if the continuous/stochastic phase already sat on a ±1 local max it returns
    immediately (one neighbour sweep); otherwise it climbs the improving moves the
    continuous phase left on the table.

    :param cur_z: Current integer flatland trajectory (must be identified / valid).
    :param cur_delta: δ at ``cur_z``.
    :param geom: Flatland geometry (cone filter + norm).
    :param eval_ctx: Evaluation context for :func:`evaluate_in_flatland`.
    :param max_norm: Trajectory norm cap (the lattice resolution).
    :param traj_norm: Norm used for the length cap (``SEARCH_TRAJ_NORM``).
    :param improve_threshold: Minimum δ gain for a neighbour to count as strictly
        better (a neighbour must beat ``cur_delta`` by more than this to be taken).
    :param pool: Optional per-shard process pool for the neighbour batch.
    :param on_local_max: Optional callback ``(z, delta)`` invoked once when the
        discrete local maximum is reached (for caller-specific logging); not called
        when the climb stops because no admissible neighbour exists.
    :return: ``(z, delta)`` at the discrete local maximum.
    """
    while True:
        neighbours = orthogonal_neighbours(cur_z, geom, max_norm, traj_norm)
        if not neighbours:
            break  # boxed in by the cone / norm cap — current point is maximal.

        results = evaluate_neighbours(neighbours, eval_ctx, pool)

        best_z, best_delta = cur_z, cur_delta
        for z_n, (delta_n, identified_n) in zip(neighbours, results):
            if identified_n and delta_n > best_delta + improve_threshold:
                best_z, best_delta = z_n, delta_n

        if best_delta <= cur_delta + improve_threshold:
            # No strictly-better orthogonal neighbour -> discrete local maximum.
            if on_local_max is not None:
                on_local_max(cur_z, cur_delta)
            break

        cur_z, cur_delta = best_z, best_delta

    return cur_z, cur_delta


def primitive_ray_key(z: np.ndarray, geom: FlatlandGeometry) -> Tuple[int, ...]:
    """
    Canonical identity of the trajectory ``z`` realises: its primitive real ray.

    δ depends only on a trajectory's *ray angle*, so scaled copies (``z`` and
    ``2z``) and any two flatland vectors mapping to the same GCD-reduced real
    direction are the *same* trajectory.  This returns that canonical key — the
    primitive (GCD == 1) real-space direction as an int tuple — so a caller can
    deduplicate work across micro-climbs without re-walking the same ray.

    :param z: Integer flatland coordinate vector.
    :param geom: Flatland geometry (provides the ``Z_reduced`` real mapping).
    :return: Tuple of ints — the primitive real-space ray.
    """
    return tuple(int(x) for x in geom.lift_primitive(z))


def doublings_to_resolution(center_len: float, max_norm: float) -> int:
    """
    Number of angular-resolution-doubling levels to reach the max-length cap.

    The probe ``2^j · center ± e_i`` deviates from ``center`` by an angle
    ``≈ 1/(2^j · |center|)``; the lattice cannot resolve a finer angle than
    ``≈ 1/max_norm`` (the longest representable ray), so doublings beyond
    ``2^j · |center| ≈ max_norm`` buy no new resolution.  This returns that
    ``K = ⌈log2(max_norm / |center|)⌉`` (at least 1, so the max-length resolution
    is always probed once).  The max-length radius *is* the bound — there is no
    separate round-count knob.

    :param center_len: Real shard-space length of the (primitive) center ray.
    :param max_norm: Trajectory length cap (the lattice resolution radius).
    :return: Number of doubling levels ``K ≥ 1``.
    """
    if center_len <= 0.0 or max_norm <= center_len:
        return 1  # already at/over the cap: just the final max-length round.
    return max(1, int(math.ceil(math.log2(max_norm / center_len))))


def resolution_probe_rays(
    z: np.ndarray,
    geom: FlatlandGeometry,
    max_norm: float,
    traj_norm: str,
    visited: Optional[Set[Tuple[int, ...]]] = None,
) -> List[np.ndarray]:
    """
    Phase-B angular-resolution probes for the center ``z`` — the full fan.

    Sweeps the doubling levels ``j = 1 … K`` (``K`` from
    :func:`doublings_to_resolution`, i.e. up to the **max-length resolution**) and,
    for each, treats every ``2^j · z ± e_i`` as a *continuous* directional probe —
    its raw norm may break the length cap, so it is **never** evaluated directly —
    re-snapping it with :func:`snap_to_trajectory` into the primitive, length-capped,
    in-cone integer ray along that finer interstitial angle.  Larger ``j`` probes a
    finer angular offset from ``z``; the last level's probe length reaches /
    exceeds ``max_norm`` and is therefore snapped down to the max-length ray (the
    finest the resolution allows).  ``snap_to_trajectory`` guarantees cone
    membership, the length cap, GCD == 1 primitivity, and rejects the zero vector,
    so every returned ray is a safe, walkable trajectory.

    Returning the whole coarse→finest fan in one list lets the caller evaluate it
    as a **single parallel batch**.  Rays equal to ``z``, duplicates, and — when
    ``visited`` is supplied — rays already explored are dropped, so nothing is
    checked twice.

    :param z: Current integer flatland center (a ±1 local maximum).
    :param geom: Flatland geometry (cone filter + norm + real mapping).
    :param max_norm: Trajectory norm cap (passed straight to ``snap_to_trajectory``).
    :param traj_norm: Norm used for the length cap (``SEARCH_TRAJ_NORM``).
    :param visited: Optional set of primitive-ray keys already evaluated; matching
        rays are skipped (cross-climb deduplication).
    :return: List of distinct, novel, in-cone integer rays spanning the resolutions.
    """
    # Probe from the *primitive* flatland center so the doubling sequence starts at
    # the smallest faithful representation of the ray.
    center = reduce_to_primitive(np.asarray(z, dtype=np.int64))
    center_len = geom.traj_norm(center, traj_norm)
    z_key = primitive_ray_key(center, geom)
    d_flat = geom.d_flat
    K = doublings_to_resolution(center_len, max_norm)

    rays: List[np.ndarray] = []
    seen_keys: Set[Tuple[int, ...]] = set()
    for j in range(1, K + 1):
        base = (float(2 ** j) * center.astype(np.float64))
        for i in range(d_flat):
            for sign in (1, -1):
                probe = base.copy()
                probe[i] += sign
                ray = snap_to_trajectory(probe, geom, max_norm, traj_norm)
                if ray is None:
                    continue
                key = primitive_ray_key(ray, geom)
                if key == z_key:
                    continue  # snapped back onto the current center — no new angle.
                if key in seen_keys:
                    continue  # duplicate probe (a coarser/finer level collided).
                if visited is not None and key in visited:
                    continue  # already explored by an earlier climb — don't redo it.
                seen_keys.add(key)
                rays.append(ray)
    return rays


def discrete_micro_climb(
    cur_z: np.ndarray,
    cur_delta: float,
    *,
    geom: FlatlandGeometry,
    eval_ctx: dict,
    max_norm: float,
    traj_norm: str,
    improve_threshold: float,
    pool=None,
    visited: Optional[Set[Tuple[int, ...]]] = None,
    on_local_max: Optional[Callable[[np.ndarray, float], None]] = None,
) -> Tuple[np.ndarray, float]:
    """
    Discrete micro-hill-climb with angular resolution doubling (Phase A + B).

    The lattice endgame run as the assurance finalization of *any* search method:

    * **Phase A** — :func:`discrete_hill_climb`: greedily climb the ``2·d_flat``
      orthogonal ±1 neighbours to a true ±1 lattice local maximum.
    * **Phase B** — when no ±1 neighbour improves, the peak may sit at a finer
      fractional angle *inside* the current cell, reachable only by a longer (finer)
      lattice ray.  Probe the **whole coarse→finest fan** ``2^j · z ± e_i`` for
      ``j = 1 … K`` — doubling the angular resolution each level **up to the
      max-length resolution** (``K`` from :func:`doublings_to_resolution`; the last
      level's probe is snapped down to the ``SEARCH_MAX_TRAJ_LEN`` ray, the finest
      the cap allows) — and evaluate the whole fan in **one parallel batch**
      (:func:`resolution_probe_rays` + :func:`evaluate_neighbours` over ``pool``).
      If a superior ray is found, recenter on it, re-certify with Phase A, and
      probe again; once the fan up to the max-length resolution yields no
      improvement the resolution is exhausted and the climb stops.

    Doubling continues regardless of whether an intermediate level improved — a
    plateau at a coarse resolution is exactly *why* a finer one is probed — so the
    only stop conditions are (a) the max-length-resolution fan found nothing
    better, or (b) no novel in-cone ray exists.  The angular search is therefore
    bounded by the ``max_norm`` radius, not an arbitrary round count.

    All evaluation flows through :func:`evaluate_in_flatland` / :func:`evaluate_batch`,
    so walks are cached by primitive ray (``eval_ctx['seen_trajectories']``) and
    the same trajectory is never re-walked.  ``visited`` additionally prunes whole
    re-checks across multiple climbs (e.g. several tied best trajectories).

    :param cur_z: Starting integer flatland trajectory (identified / in-cone).
    :param cur_delta: δ at ``cur_z``.
    :param geom: Flatland geometry (cone filter + norm + real mapping).
    :param eval_ctx: Evaluation context for :func:`evaluate_in_flatland`.
    :param max_norm: Trajectory norm cap (the lattice resolution radius).
    :param traj_norm: Norm used for the length cap (``SEARCH_TRAJ_NORM``).
    :param improve_threshold: Minimum δ gain for a move/ray to count as strictly better.
    :param pool: Optional per-shard process pool for the neighbour / fan batches.
    :param visited: Optional set of primitive-ray keys, updated in place with every
        ray this climb evaluates; pass the same set across climbs to avoid
        re-checking shared trajectories.
    :param on_local_max: Optional callback ``(z, delta)`` invoked once when the
        final (resolution-exhausted) local maximum is reached.
    :return: ``(z, delta)`` at the refined discrete local maximum.
    """
    if visited is None:
        visited = set()

    # Phase A: reach a genuine ±1 lattice local maximum first.
    cur_z, cur_delta = discrete_hill_climb(
        cur_z, cur_delta,
        geom=geom, eval_ctx=eval_ctx, max_norm=max_norm,
        traj_norm=traj_norm, improve_threshold=improve_threshold, pool=pool,
    )
    visited.add(primitive_ray_key(cur_z, geom))

    # Phase B: probe the coarse→finest fan (up to the max-length resolution) around
    # the current center in one parallel batch; recenter on any improver and repeat
    # until the finest resolution yields nothing better.
    while True:
        rays = resolution_probe_rays(cur_z, geom, max_norm, traj_norm, visited)
        if not rays:
            break  # no novel in-cone ray up to the resolution — exhausted.

        results = evaluate_neighbours(rays, eval_ctx, pool)  # single parallel batch

        best_z, best_delta = cur_z, cur_delta
        for ray, (delta_n, identified_n) in zip(rays, results):
            visited.add(primitive_ray_key(ray, geom))
            if identified_n and delta_n > best_delta + improve_threshold:
                best_z, best_delta = ray, delta_n

        if best_delta <= cur_delta + improve_threshold:
            break  # max-length-resolution fan found nothing better -> stop.

        # Lock onto the superior ray and re-certify it with a fresh ±1 climb.
        cur_z, cur_delta = discrete_hill_climb(
            best_z, best_delta,
            geom=geom, eval_ctx=eval_ctx, max_norm=max_norm,
            traj_norm=traj_norm, improve_threshold=improve_threshold, pool=pool,
        )
        visited.add(primitive_ray_key(cur_z, geom))

    if on_local_max is not None:
        on_local_max(cur_z, cur_delta)
    return cur_z, cur_delta


# ---------------------------------------------------------------------------
# Concurrent (breadth-first) micro-climb of several anchors
# ---------------------------------------------------------------------------

class _Climb:
    """
    Mutable per-anchor state for :func:`parallel_micro_climb`.

    Advanced one *round* at a time so many climbs can share a single evaluation
    batch.  Mirrors :func:`discrete_micro_climb`: phase ``"A"`` is the greedy ±1
    ascent, phase ``"B"`` the resolution-doubling fan; ``visited`` is per-climb
    (matching the fresh ``visited`` the sequential version gets per anchor) and
    prunes only that climb's Phase-B re-probes.
    """

    __slots__ = ("center", "delta", "phase", "visited", "done", "leader", "merge_key")

    def __init__(self, center: np.ndarray, delta: float):
        """
        Start a climb in phase A at the anchor.
        :param center: Anchor flatland vector.
        :param delta: Score at the anchor.
        """
        self.center = center
        self.delta = delta
        self.phase = "A"
        self.visited: Set[Tuple[int, ...]] = set()
        self.done = False
        # Set when the climb is merged into an earlier climb at the same Phase-B
        # center (see parallel_micro_climb): the index of that climb and the merge key.
        self.leader: Optional[int] = None
        self.merge_key: Optional[Tuple[Tuple[int, ...], float]] = None


def _phase_b_key(c: _Climb) -> Tuple[Tuple[int, ...], float]:
    """
    What a climb's whole future depends on once it enters Phase B: its primitive center and its score.

    The fan (:func:`resolution_probe_rays`) is built from ``reduce_to_primitive(center)`` and every later decision
    compares against ``delta``, so two climbs with the same key make the same moves from here on (proof in
    :func:`parallel_micro_climb`).

    :param c: A climb that has just entered Phase B.
    :return: ``(primitive flatland center as an int tuple, delta)``.
    """
    center = reduce_to_primitive(np.asarray(c.center, dtype=np.int64))
    return tuple(int(v) for v in center), float(c.delta)


def _merged_results(climbs: List[_Climb]) -> List[Tuple[np.ndarray, float]]:
    """
    Final ``(z, delta)`` per climb, resolving merged climbs through their leaders.

    A merged climb ends where its leader ends.  The one exception is a leader that never moved after the merge
    (its final primitive center and score are the merge key): then the climb ends on its *own* center vector,
    which can be a multiple of the leader's (same ray), exactly as its unmerged climb would have stopped there.
    Leader chains have no cycles (the score strictly increases along a climb), and are resolved iteratively with a
    memo (no recursion limit).

    :param climbs: All climbs of :func:`parallel_micro_climb`, every one done.
    :return: ``(z, delta)`` per climb, in input order.
    """
    memo: dict = {}

    def resolve(i: int) -> Tuple[np.ndarray, float]:
        chain = []                             # walk up to a resolved climb or a leader, then resolve back down
        while i not in memo and climbs[i].leader is not None:
            chain.append(i)
            i = climbs[i].leader
        if i not in memo:
            memo[i] = (climbs[i].center, climbs[i].delta)
        out = memo[i]
        for j in reversed(chain):
            lz, ld = out
            lkey = (tuple(int(v) for v in reduce_to_primitive(np.asarray(lz, dtype=np.int64))), float(ld))
            c = climbs[j]
            out = (c.center, c.delta) if lkey == c.merge_key else (lz, ld)
            memo[j] = out
        return out

    return [resolve(i) for i in range(len(climbs))]


def _advance_climb(
    c: _Climb,
    cands: List[np.ndarray],
    results: List[Tuple[float, bool]],
    geom: FlatlandGeometry,
    improve_threshold: float,
) -> None:
    """
    Advance one climb by a single round from its candidates' ``(δ, identified)``.

    Exactly the per-step logic of :func:`discrete_hill_climb` (phase A) and the
    Phase-B body of :func:`discrete_micro_climb` (phase B), applied to one round's
    worth of already-evaluated candidates.  Updates *c* in place.

    :param c: The climb to advance.
    :param cands: The candidates evaluated for it this round (±1 neighbours or the fan).
    :param results: ``(δ, identified)`` per candidate, aligned with *cands*.
    :param geom: Flatland geometry (for primitive-ray keys).
    :param improve_threshold: Minimum δ gain for a move to count as better.
    """
    if c.phase == "A":
        best_z, best_delta = c.center, c.delta
        for z_n, (delta_n, identified_n) in zip(cands, results):
            if identified_n and delta_n > best_delta + improve_threshold:
                best_z, best_delta = z_n, delta_n
        if best_delta > c.delta + improve_threshold:
            c.center, c.delta = best_z, best_delta          # moved; stay in phase A
        else:
            c.visited.add(primitive_ray_key(c.center, geom))  # ±1 local max → phase B
            c.phase = "B"
    else:  # phase "B"
        best_z, best_delta = c.center, c.delta
        for ray, (delta_n, identified_n) in zip(cands, results):
            c.visited.add(primitive_ray_key(ray, geom))
            if identified_n and delta_n > best_delta + improve_threshold:
                best_z, best_delta = ray, delta_n
        if not cands or best_delta <= c.delta + improve_threshold:
            c.done = True                                    # resolution exhausted
        else:
            c.center, c.delta = best_z, best_delta
            c.phase = "A"                                    # re-certify the improver


#: The two micro-climb schedules (``search.MICRO_CLIMB_SCHEDULE``); both give the same result.
MICRO_CLIMB_SCHEDULES = MICRO_CLIMB_SCHEDULE_CHOICES
#: Schedule when ``search.MICRO_CLIMB_SCHEDULE`` is missing (the config default).
DEFAULT_MICRO_CLIMB_SCHEDULE = "async"


def _resolve_schedule(schedule: Optional[str]) -> str:
    """
    The micro-climb schedule to use.
    :param schedule: ``'rounds'``, ``'async'``, or ``None`` for ``search.MICRO_CLIMB_SCHEDULE``.
    :raises ValueError: For any other value.
    :return: The schedule.
    """
    if schedule is None:
        from dreamer.configs import config
        schedule = getattr(config.search, "MICRO_CLIMB_SCHEDULE", DEFAULT_MICRO_CLIMB_SCHEDULE)
    if schedule not in MICRO_CLIMB_SCHEDULES:
        raise ValueError(f"search.MICRO_CLIMB_SCHEDULE must be one of {MICRO_CLIMB_SCHEDULES}, got {schedule!r}")
    return schedule


def make_async_evaluator(eval_ctx: dict, pool) -> AsyncRayEvaluator:
    """
    The single-ray asynchronous evaluator the ``'async'`` schedule uses (a seam for tests and offline replays).
    :param eval_ctx: Evaluation context.
    :param pool: Per-shard eval pool or ``None``.
    :return: An object with ``submit(z) -> (key, result | None)``, ``wait() -> [(key, result)]``, ``pending()`` and
        optionally ``key(z)`` (the key ``submit`` would return; default: the primitive ray key).
    """
    return AsyncRayEvaluator(eval_ctx, pool)


def _candidates(c: _Climb, geom: FlatlandGeometry, max_norm: float, traj_norm: str) -> List[np.ndarray]:
    """
    The rays a climb needs scored for its next step: its ±1 neighbours (phase A) or its resolution fan (phase B).
    :param c: An active climb.
    :param geom: Flatland geometry.
    :param max_norm: Trajectory norm cap.
    :param traj_norm: Norm of the length cap.
    :return: The candidate rays.
    """
    if c.phase == "A":
        return orthogonal_neighbours(c.center, geom, max_norm, traj_norm)
    return resolution_probe_rays(c.center, geom, max_norm, traj_norm, c.visited)


def _candidates_with_unpruned(
    c: _Climb, geom: FlatlandGeometry, max_norm: float, traj_norm: str,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    A climb's candidates (as :func:`_candidates`) and the same list before the ``visited`` pruning.

    Phase A is never pruned.  In phase B the fan is built once without ``visited`` and filtered: this equals
    ``resolution_probe_rays(..., visited)`` ray for ray (a ray in ``visited`` is skipped there before it enters the
    duplicate set, so filtering afterwards drops the same rays and keeps the same first occurrences).

    :param c: An active climb.
    :param geom: Flatland geometry.
    :param max_norm: Trajectory norm cap.
    :param traj_norm: Norm of the length cap.
    :return: ``(candidates, unpruned candidates)``.
    """
    if c.phase == "A":
        cands = orthogonal_neighbours(c.center, geom, max_norm, traj_norm)
        return cands, cands
    full = resolution_probe_rays(c.center, geom, max_norm, traj_norm, None)
    return [r for r in full if primitive_ray_key(r, geom) not in c.visited], full


class _Segment:
    """
    One stretch of the climb graph for the async chunk bookkeeping (:func:`_run_async`).

    An anchor's first Phase A is one segment; every Phase-B key (primitive center, δ) starts another, which runs
    until the next Phase-B entry or the end.  A segment's moves and its unpruned candidate lists are functions of
    where it starts only, so the segment graph does not depend on timing.

    :param d: Virtual round of the segment's first request (shortest path from an anchor; may decrease as more
        entries are seen).
    """

    __slots__ = ("d", "succ", "members")

    def __init__(self, d: int):
        self.d = d
        self.succ: List[Tuple["_Segment", int]] = []      # (next segment, requests in this one before it)
        self.members: List[Tuple[int, List]] = []         # (request offset, keys of its unpruned candidates)


def parallel_micro_climb(
    anchors,
    *,
    geom: FlatlandGeometry,
    eval_ctx: dict,
    max_norm: float,
    traj_norm: str,
    improve_threshold: float,
    pool=None,
    merge_converged: bool = True,
    schedule: Optional[str] = None,
    report: Optional[dict] = None,
) -> List[Tuple[np.ndarray, float]]:
    """
    Micro-climb many anchors concurrently, sharing one walk cache and one eval pool.

    Semantically identical to calling :func:`discrete_micro_climb` on each anchor
    with its own fresh ``visited`` set: every climb's move depends only on its own
    candidates' δ (read from the shared walk cache ``eval_ctx['seen_trajectories']``),
    so interleaving the climbs changes only *scheduling*, not the result.

    **Schedules** (``schedule``, default ``search.MICRO_CLIMB_SCHEDULE``):

    * ``'rounds'`` — each round unions the candidate rays of **all** still-active climbs (their Phase-A ±1
      neighbours or Phase-B fans) into one :func:`evaluate_neighbours` call and waits for all of it, so a shard
      with *N* tied bests dispatches a few ~N×-wider batches instead of *N* thin ones.  A climb whose walks are
      back still waits for the slowest walk of the round (kite walks take 1.5–25 s).
    * ``'async'`` (R91) — each climb takes its next step as soon as its **own** candidates are scored.  The
      candidates are requested one by one from :func:`make_async_evaluator` (an
      :class:`~dreamer.search.methods.flatland.parallel_eval.AsyncRayEvaluator`): cached rays answer at once, new
      ones are queued on the pool, and a ray already walking for another climb is joined, not walked again.
      Whenever walks finish, every climb whose candidates are now complete advances (lowest index first) and
      immediately queues its next candidates, so the pool's queue holds the frontier of every climb.  Each
      climb's sequence of moves is the round schedule's, because a move is a function of the climb's own state
      and its own candidates' δ only.

    In both schedules a ray shared by several climbs is walked once (batch de-duplication / in-flight joining and
    the shared cache).

    **Merging climbs that meet** (``merge_converged``).  Whenever a climb enters Phase B — after its first Phase A
    or after re-certifying a Phase-B improver — at a center whose key ``(primitive center, δ)`` another climb
    already entered Phase B with, it stops and is *merged*: its result is that other climb's (the *leader's*)
    result.  So Phase B runs once per distinct local maximum instead of once per tie that reaches it.  The result
    equals the unmerged one, anchor by anchor:

    1. From Phase-B entry on, a climb's moves depend only on its key and on its ``visited`` set.  The fan is built
       from ``reduce_to_primitive(center)`` (the same rays, in the same order, for both climbs); a move goes to
       a fan ray, then Phase A runs from that same vector; every comparison is against ``δ``.  δ is a function of
       the ray (the evaluator walks the primitive ray and caches the result by trajectory id).
    2. ``visited`` only removes rays from the fan, and a removed ray is never an improver: a climb's ``δ`` only
       increases, and every ray in its ``visited`` scored at most its center δ of that time plus
       ``improve_threshold`` (otherwise the climb would have moved to it or to a better ray).  The fan's first
       strict improver over the running best (the move rule) is therefore the same with or without those rays,
       and an empty fan stops the climb just as a fan without improvers does.  This holds for the rays of either
       climb's ``visited``, since both have the same δ at the merge.
    3. Hence the merged climb would have made exactly the leader's moves from the merge point: it ends where the
       leader ends.  If the leader never moves again, the climb would have stopped at once, on its own center
       vector (it may be a multiple of the leader's, the same ray), which is what it keeps
       (:func:`_merged_results`).

    **The leader without lockstep.**  The leader of a key is the climb that entered Phase B there *first*: in
    ``'rounds'`` the earliest round, then the lowest index; in ``'async'`` the first in time (completions that
    arrive together: lowest index first).  So under ``'async'`` *which* climb leads depends on walk timing — but by
    1–3 the result of every climb is its own unmerged result whoever leads, so the returned list does not depend
    on timing, and the set of rays walked does not either (a leader's and a follower's fans differ only by rays in
    their ``visited`` sets, which are walked already).  A leader may itself merge later into another key; along
    such a chain δ strictly increases (a climb re-enters Phase B only after a strict improvement), so chains end.
    Merging saves Phase-B fan construction and the (cached) evaluations of the merged climbs; it saves no walk.
    ``merge_converged=False`` keeps the unmerged schedule (for tests and comparison).

    **Rows: written in deterministic chunks.**  The new rows (``eval_ctx['sink']``) go through a
    :class:`~dreamer.search.methods.flatland.row_chunks.ChunkedRowSink` and reach the shard JSONL in chunks,
    during the climb, sorted by ``(chunk, trajectory id)`` — so the file is byte-identical from run to run under
    ``'async'``, and identical to the ``'rounds'`` file.  The chunk of a trajectory *x* is its *virtual round*
    ``V(x)``: the first round in which the round schedule requests it.  Under ``'rounds'`` chunk *r* is simply the
    rows of round *r* (a ray first requested in round *r* is walked in round *r*), flushed when the round ends.
    Under ``'async'``, ``V`` is computed without lockstep:

    4. *Segments.*  Cut every climb at its Phase-B entries: an anchor's first Phase A is one segment, and each
       Phase-B key *K* starts one segment that runs until the next Phase-B entry (or the end).  By 1–2 a segment's
       moves, its length and its **unpruned** candidate lists (Phase-A neighbours; the Phase-B fan built without
       ``visited``) are functions of its start only.  Every segment is run by exactly one climb (the key's leader,
       whoever it is), so the segment graph — edges "segment → next key, after *l* requests" — does not depend on
       timing.  ``d(S)`` is the shortest path from an anchor (``d`` = 0 for an anchor's segment), and the round
       schedule requests offset *t* of segment *S* in round ``d(S) + t``: in rounds every live climb makes one
       request per round, and a key's first entrant (its rounds leader) arrives along a shortest path.
    5. *Chunks.*  ``V(x) = min d(S) + t`` over the unpruned lists containing *x*.  That is the round of x's first
       request under ``'rounds'``: a pruned list is a subset (so ``V`` is not later), and a ray pruned from a list
       was requested earlier by the same climb (so it is not earlier either).  ``V`` is a function of the segment
       graph only — timing-independent, and the same merged or unmerged.
    6. *Completeness.*  Let ``F`` be the smallest virtual round a live climb is waiting at.  Every later request
       has virtual round ``> F`` (a new key's segment starts at ``entry + 1``; a shorter path found later starts
       from a climb at ``>= F``), so no ray gets ``V < F`` any more.  Every ray with ``V < F`` was requested already
       (a pruned one by its own climb, earlier), and is committed unless a walk for it is still running.  So the
       chunks ``< min(F, V of the running walks)`` are complete: their rows are written then, and never change.

    The buffer holds the rows of the open chunks only: walks committed by climbs that run ahead of the slowest one.
    Its worst case is every row of the climb (one slow walk at round 0 while every other climb finishes); the
    measured maximum is in ``report['max_buffered_rows']``.  A hard kill loses the buffered rows only (the next
    run walks them again; a restart from the same anchors appends exactly the missing chunks, so the file ends
    byte-identical); an exception writes the buffer in a ``finally`` (complete lines, sorted).  The other users of
    the walk cache (``seen_trajectories``, ``handler_cache``) are updated when a walk commits, not when its row is
    written, and are read by key only, so they do not depend on the write order.

    **Limits of "the same" (parallelism review F5).**  Everything above assumes every walk has the same outcome in
    the runs compared.  Two things can break that, under both schedules and across runs, never inside one run (a
    committed δ is fixed by the ``seen`` cache): (a) the shard's (p, q) form cache is shared live between the eval
    workers, so which cached form a trajectory gets can depend on timing and worker count
    (``shard_concurrency`` module docstring); (b) a *failed* walk (``WalkError``, a worker death's ``on_death``
    result, ``TRAJECTORY_MATRIX_TIMEOUT_SECONDS``) is not cached and is walked again when requested again, and such
    failures can depend on load.  If such a re-walk succeeds, its row keeps the chunk of the ray's first request,
    which may be written already, so the row goes into the next flush: its position in the file then depends on
    timing (under ``'rounds'`` it lands in the round of the re-request).  No timing-independent position exists for
    it, because whether and when the re-walk happens and succeeds is itself timing-dependent; a walk that fails
    every time writes no row and changes nothing.

    :param anchors: iterable of ``(z, delta)`` start points (identified, in-cone).
    :param geom: flatland geometry (cone filter + norm + real mapping).
    :param eval_ctx: evaluation context for :func:`evaluate_neighbours` / :func:`make_async_evaluator`; its ``sink``
        (if any) receives the rows in chunks, ``sink.write_chunk(items)`` when it has one.
    :param max_norm: trajectory norm cap (lattice resolution radius).
    :param traj_norm: norm used for the length cap (``SEARCH_TRAJ_NORM``).
    :param improve_threshold: minimum δ gain for a move/ray to count as better.
    :param pool: optional per-shard process pool for the walks.
    :param merge_converged: merge climbs that enter Phase B at the same center and score (default ``True``;
        never changes the result).
    :param schedule: ``'rounds'`` or ``'async'``; ``None`` (default) reads ``search.MICRO_CLIMB_SCHEDULE``.
        Without a *pool* the round schedule runs (serial walks: nothing to overlap).  Never changes the result.
    :param report: optional dict, filled with ``schedule`` (the one that ran), ``steps`` (climb steps taken), ``evaluations``
        (candidates requested), ``rounds`` (round schedule only), ``merges`` (``{merged climb: leader}``), ``rows``
        (rows written), ``chunks`` / ``chunk_rows`` (flushes and rows per flush) and ``max_buffered_rows``.
    :raises ValueError: For an unknown schedule.
    :return: refined ``(z, delta)`` per anchor, aligned with *anchors*.
    """
    from dreamer.utils import monitoring
    schedule = _resolve_schedule(schedule)
    if pool is None:
        schedule = "rounds"               # serial evaluation: one walk at a time, nothing to overlap
    node = monitoring.progress()          # the caller's "micro-climb shard … " node, if any
    climbs = [_Climb(z, delta) for z, delta in anchors]
    # (primitive center, δ) -> index of the first climb that entered Phase B there.
    phase_b_leaders: dict = {}
    merges: dict = {}
    counts = {"steps": 0, "evaluations": 0, "rounds": 0}

    def step(i: int, cands: List[np.ndarray], results: List[Tuple[float, bool]]) -> bool:
        """Advance climb *i* by one step; return whether it entered Phase B (merging is the caller's)."""
        c = climbs[i]
        was_a = c.phase == "A"
        _advance_climb(c, cands, results, geom, improve_threshold)
        counts["steps"] += 1
        return was_a and c.phase == "B"

    def merge(i: int) -> None:
        """Climb *i* just entered Phase B: merge it into the first climb that entered Phase B with its key."""
        if not merge_converged:
            return
        c = climbs[i]
        key = _phase_b_key(c)
        leader = phase_b_leaders.setdefault(key, i)
        if leader != i:
            c.leader, c.merge_key, c.done = leader, key, True
            merges[i] = leader

    def progress(in_flight: Optional[int] = None) -> None:
        node.set(done=sum(1 for c in climbs if c.done))       # climbs converged / anchors
        node.metric(steps=counts["steps"], active=sum(1 for c in climbs if not c.done),
                    best=max((c.delta for c in climbs), default=None),
                    **({"in_flight": in_flight} if in_flight is not None else {"round": counts["rounds"]}))

    # Rows go through a chunk buffer and are written in (virtual round, trajectory id) order (see "Rows" above).
    chunk_of: dict = {}
    sink = eval_ctx.get("sink")
    chunker = ChunkedRowSink(sink, chunk_of.get) if sink is not None else None
    ctx = dict(eval_ctx, sink=chunker) if chunker is not None else eval_ctx
    try:
        if schedule == "rounds":
            while True:
                batch: List[np.ndarray] = []
                plan: List[Tuple[int, int, List[np.ndarray]]] = []
                for i, c in enumerate(climbs):
                    if c.done:
                        continue
                    cands = _candidates(c, geom, max_norm, traj_norm)
                    plan.append((i, len(batch), cands))
                    batch.extend(cands)
                if not plan:                       # every climb has converged
                    break
                results = evaluate_neighbours(batch, ctx, pool) if batch else []
                counts["evaluations"] += len(batch)
                entered_b = [i for i, start, cands in plan
                             if step(i, cands, results[start:start + len(cands)])]
                for i in entered_b:                # input order: the lowest index leads a same-round tie
                    merge(i)
                counts["rounds"] += 1
                if chunker is not None:
                    chunker.flush_all()            # chunk r = the rows of round r
                progress()
        else:
            evaluator = make_async_evaluator(ctx, pool)
            key_of = getattr(evaluator, "key", None) or (lambda z: primitive_ray_key(z, geom))
            _run_async(climbs, step, merge, progress, counts, geom, max_norm, traj_norm, evaluator,
                       merge_converged=merge_converged, chunker=chunker, chunk_of=chunk_of, key_of=key_of)
    finally:
        if chunker is not None:
            chunker.flush_all()                    # normal end: nothing left; exception: keep the finished walks

    if report is not None:
        report.update(schedule=schedule, merges=dict(merges), **counts)
        report.update(rows=chunker.rows if chunker else 0, chunks=len(chunker.chunk_rows) if chunker else 0,
                      chunk_rows=list(chunker.chunk_rows) if chunker else [],
                      max_buffered_rows=chunker.max_buffered if chunker else 0)
    return _merged_results(climbs)


def _run_async(climbs, step, merge, progress, counts, geom, max_norm, traj_norm, evaluator, *,
               merge_converged: bool = True, chunker: Optional[ChunkedRowSink] = None,
               chunk_of: Optional[dict] = None, key_of=None) -> None:
    """
    The ``'async'`` schedule of :func:`parallel_micro_climb`: every climb steps as soon as its own candidates are in.

    With a *chunker*, it also keeps the chunk (virtual round) of every requested trajectory in *chunk_of* and
    flushes the complete chunks after every batch of finished walks (bookkeeping and proof in
    :func:`parallel_micro_climb`, "Rows").

    :param climbs: The climbs (advanced in place).
    :param step: ``step(i, cands, results) -> entered Phase B`` of :func:`parallel_micro_climb`.
    :param merge: ``merge(i)`` for a climb that just entered Phase B.
    :param progress: ``progress(in_flight)`` monitor update.
    :param counts: Counters (``evaluations`` is updated here).
    :param geom: Flatland geometry.
    :param max_norm: Trajectory norm cap.
    :param traj_norm: Norm of the length cap.
    :param evaluator: ``submit`` / ``wait`` / ``pending`` evaluator (:func:`make_async_evaluator`).
    :param merge_converged: Whether *merge* merges (climbs share Phase-B segments only then).
    :param chunker: Row buffer to flush, or ``None`` (no rows: no bookkeeping).
    :param chunk_of: ``key -> chunk`` map the *chunker* reads (filled here).
    :param key_of: ``z -> key``, the key the evaluator returns for *z* (the trajectory id).
    :raises RuntimeError: If climbs wait for results while the evaluator has nothing pending (a broken evaluator).
    """
    waiting: dict = {}          # evaluator key -> [(climb index, candidate slot)]
    open_steps: dict = {}       # climb index -> [cands, results, number of results still missing]
    track = chunker is not None
    seg: List[_Segment] = [_Segment(0) for _ in climbs]   # each climb's current segment ...
    off: List[int] = [0] * len(climbs)                     # ... and the offset of its current request in it
    segments: dict = {}                                    # Phase-B key -> its segment

    def record(i: int, unpruned: List[np.ndarray]) -> None:
        """Climb *i* requests at virtual round seg.d + off: every unpruned candidate's chunk is at most that."""
        s, o = seg[i], off[i]
        keys = [key_of(z) for z in unpruned]
        s.members.append((o, keys))
        v = s.d + o
        for k in keys:
            if chunk_of.get(k, math.inf) > v:
                chunk_of[k] = v

    def relax(s: _Segment, d: int) -> None:
        """A shorter path reaches segment *s*: lower its start and the chunks it and its successors hold."""
        stack = [(s, d)]
        while stack:
            s, d = stack.pop()
            if d >= s.d:
                continue
            s.d = d
            for o, keys in s.members:
                for k in keys:
                    if chunk_of[k] > d + o:
                        chunk_of[k] = d + o
            stack.extend((nxt, d + length) for nxt, length in s.succ)

    def advance(i: int, cands, results) -> None:
        """Step climb *i*, merge it if it entered Phase B at a known key, and move it along the segment graph."""
        entered_b = step(i, cands, results)
        if entered_b:
            merge(i)
        if not track:
            return
        if not entered_b:
            off[i] += 1
            return
        c = climbs[i]
        key = _phase_b_key(c) if merge_converged else (i, _phase_b_key(c))
        length = off[i] + 1
        entry = seg[i].d + length
        nxt = segments.get(key)
        if nxt is None:                    # first entry at this key: climb i runs its segment
            nxt = segments[key] = _Segment(entry)
            seg[i].succ.append((nxt, length))
            seg[i], off[i] = nxt, 0
        else:                              # merged into the climb that runs it; maybe a shorter path to it
            seg[i].succ.append((nxt, length))
            relax(nxt, entry)

    def launch(i: int) -> None:
        """Request climb *i*'s candidates; advance it at once for as long as they are all known already."""
        while not climbs[i].done:
            if track:
                cands, unpruned = _candidates_with_unpruned(climbs[i], geom, max_norm, traj_norm)
                record(i, unpruned)
            else:
                cands = _candidates(climbs[i], geom, max_norm, traj_norm)
            counts["evaluations"] += len(cands)
            results: list = [None] * len(cands)
            missing = 0
            for k, z in enumerate(cands):
                key, res = evaluator.submit(z)
                if res is None:
                    waiting.setdefault(key, []).append((i, k))
                    missing += 1
                else:
                    results[k] = res
            if missing:
                open_steps[i] = [cands, results, missing]
                return
            advance(i, cands, results)

    def flush() -> None:
        """Write every chunk no live climb and no running walk can still add to."""
        if not track:
            return
        bound = min((seg[i].d + off[i] for i, c in enumerate(climbs) if not c.done), default=math.inf)
        for key in waiting:
            bound = min(bound, chunk_of.get(key, math.inf))
        if bound == math.inf:
            chunker.flush_all()
        else:
            chunker.flush_below(bound)

    for i in range(len(climbs)):
        launch(i)
    flush()
    while open_steps:
        finished = evaluator.wait()
        if not finished and not evaluator.pending():
            raise RuntimeError("micro-climb: climbs wait for walks but the evaluator has none pending")
        ready = []
        for key, res in finished:
            for i, k in waiting.pop(key, ()):
                entry = open_steps[i]
                entry[1][k] = res
                entry[2] -= 1
                if entry[2] == 0:
                    ready.append(i)
        for i in sorted(ready):                # completions that arrive together: lowest index first
            cands, results, _ = open_steps.pop(i)
            advance(i, cands, results)
            launch(i)
        flush()
        progress(evaluator.pending())
