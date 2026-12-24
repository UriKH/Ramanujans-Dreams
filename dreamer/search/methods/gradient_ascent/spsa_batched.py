"""
Batched (parallel) SPSA ascent — ``SPSA_MODE='batched'`` of :class:`HybridSPSASearch` (R88).

Why a second mode
-----------------
The classic loop (``SPSA_MODE='classic'``) walks one ray at a time (two probes, then the new iterate), takes an Adam
step whose first move is ``SPSA_LR`` per coordinate (≈ 1.2 rad in 6-D, a jump to an unrelated direction), and stops at
the first probe/loop/unidentified stall — on the Feynman kite shards after 1–3 steps and 2–90 walks, far below the
δ simulated annealing reaches (``context/investigations/search_speed/r88_spsa``).  It also has one seed only.

The batched mode
----------------
One **step** walks one batch of ``B`` rays (``SPSA_BATCH_SIZE``; 0 = ``2·d_flat``, the width of an SA step) on the
shard's eval pool:

* ``q`` simultaneous-perturbation **pairs** ``u ± c·Δ`` around the current unit direction ``u`` (``Δ`` a random
  ±1 vector of unit norm, ``c = SPSA_PROBE_PIXELS`` lattice pixels); their differences give the averaged SPSA
  gradient ``g = mean((δ⁺ − δ⁻)/(2c)·Δ)`` over the pairs whose both probes identified;
* ``B − 2q`` **line-search** points ``u + r·2^j·pixel·m`` along the search direction ``m`` (a momentum average of the
  normalised gradients, ``SPSA_MOMENTUM``) at geometrically growing radii — the first step has no direction yet and
  spends the whole batch on pairs.

The step then moves to the best identified ray of the batch (probe or line point) if it beats the current δ by more
than ``SPSA_IMPROVE_FALLBACK``; the radius ``r`` grows when the farthest line point won and shrinks otherwise.
Directions are realised by :func:`snap_to_trajectory` with the length cap of the **current** ray (not the global cap),
so the search works at the seed's resolution — short rays are cheap to walk and, on the kite, have the higher δ — and a
*pixel* is the angle of one lattice step at that length, ``1/‖z‖``.  After ``SPSA_PATIENCE`` steps without a gain at the
smallest radius the resolution is doubled (``z → 2z``, finer angular steps, as SA's doubling) while the length stays
within ``SEARCH_MAX_TRAJ_LEN``; at the finest resolution the shared ±1 hill-climb certifies the local maximum and
the search **restarts** from the next seed: the shard's stored identified rows (usually the analysis stage's), best
δ first, then ``SPSA_RESTART_RESERVOIR`` sampler trajectories (shortest first), skipping rays already visited.  The run
ends when ``SPSA_WALK_BUDGET`` distinct rays were walked (checked between steps) or the seeds run out.

Every evaluation goes through :func:`evaluate_batch` / :func:`evaluate_in_flatland` (walk cache, sink, Tier-1 rows),
so revisiting a ray costs no walk and every walked ray is written, exactly as in the other methods.
"""

from dataclasses import dataclass, field
from typing import Callable, Iterator, List, Optional, Tuple

import numpy as np

from dreamer.configs import config
from dreamer.extraction.utils.fast_gcd import reduce_to_primitive
from dreamer.search.methods.flatland.discrete_local_max import orthogonal_neighbours, primitive_ray_key
from dreamer.search.methods.flatland.evaluator import evaluate_in_flatland
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.search.methods.flatland.lattice import snap_to_trajectory
from dreamer.search.methods.flatland.parallel_eval import evaluate_batch
from dreamer.search.methods.gradient_ascent.optimizers import Adam
from dreamer.utils.logger import Logger

search_config = config.search


@dataclass
class BatchedResult:
    """Outcome of :func:`batched_spsa_ascent`."""

    best_z: Optional[np.ndarray] = None
    best_delta: float = float("-inf")
    steps: int = 0
    restarts: int = 0
    walks: int = 0
    kicks: int = 0
    end: str = "seeds_exhausted"
    seeds: List[List[int]] = field(default_factory=list)
    #: One entry per local search: seed δ, δ at its certified local maximum, walks used so far, final length.
    local_maxima: List[dict] = field(default_factory=list)
    #: Chains run side by side (SPSA_CHAINS) and chains stopped by culling (SPSA_CHAIN_CULL).
    chains: int = 1
    culled: int = 0
    #: Distinct rays the final polish (SPSA_POLISH) asked for; they are included in ``walks``.
    polish_walks: int = 0


class _Walks:
    """Distinct primitive rays requested by the run (the walk-budget clock; a revisit is free)."""

    def __init__(self, geom: FlatlandGeometry):
        """
        :param geom: Flatland geometry (primitive-ray keys).
        """
        self.geom = geom
        self.keys = set()

    def add(self, zs) -> None:
        """
        Count the rays of *zs*.
        :param zs: Flatland vectors about to be evaluated.
        """
        for z in zs:
            self.keys.add(primitive_ray_key(z, self.geom))

    def __len__(self) -> int:
        """:return: Number of distinct rays requested so far."""
        return len(self.keys)


def batch_layout(batch_size: int, pairs: int, d_flat: int, have_direction: bool) -> Tuple[int, int]:
    """
    Split one step's batch into perturbation pairs and line-search points.

    :param batch_size: ``SPSA_BATCH_SIZE`` (0 = ``2·d_flat``).
    :param pairs: ``SPSA_PAIRS`` (0 = a quarter of the batch, at least 1).
    :param d_flat: Flatland dimension.
    :param have_direction: Whether a search direction exists (else the whole batch is pairs).
    :return: ``(q, n_line)`` with ``2q + n_line <= B``.
    """
    B = batch_size if batch_size and batch_size > 0 else 2 * d_flat
    B = max(2, int(B))
    if not have_direction:
        return B // 2, 0
    q = pairs if pairs and pairs > 0 else max(1, B // 4)
    q = min(q, B // 2)
    return q, B - 2 * q


def raw_length(geom: FlatlandGeometry, z: np.ndarray, norm: str) -> float:
    """
    Real shard-space length of ``z`` itself, NOT GCD-reduced (``geom.traj_norm`` reduces, so ``2z`` and ``z`` match).
    The resolution of the batched search is the length of the current, possibly doubled, vector.

    :param geom: Flatland geometry.
    :param z: Integer flatland vector.
    :param norm: ``'linf'`` | ``'l1'`` | ``'l2'``.
    :return: The length.
    """
    v = np.asarray(geom.lift(np.asarray(z, dtype=np.int64)), dtype=np.float64)
    if norm == "linf":
        return float(np.max(np.abs(v)))
    if norm == "l1":
        return float(np.sum(np.abs(v)))
    return float(np.linalg.norm(v))


def ridge_direction(units: List[np.ndarray]) -> Optional[np.ndarray]:
    """
    Principal direction of a set of unit ray directions (the best rays found so far): the first principal component
    of the points ``u_i`` around their mean. When the best rays lie along a narrow δ-ridge this is the ridge's
    direction (the sign is arbitrary; the line search goes both ways).

    :param units: Unit flatland directions (at least two needed).
    :return: A unit vector, or ``None`` with fewer than two rays or when they coincide.
    """
    if len(units) < 2:
        return None
    X = np.asarray(units, dtype=np.float64)
    X = X - X.mean(axis=0)
    if float(np.linalg.norm(X)) < 1e-12:
        return None
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    return _unit(vt[0])


#: SPSA_BATCHED_UPDATE values.
BATCHED_UPDATES = ("momentum", "adam", "ridge")

#: SPSA_SEED_ORDER values.
SEED_ORDERS = ("best", "diverse")


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0.0 else v


def batched_spsa_ascent(
    *,
    geom: FlatlandGeometry,
    eval_ctx: dict,
    seeds: Iterator[Tuple[np.ndarray, float]],
    rng: np.random.Generator,
    visited: Optional[set] = None,
    pool=None,
    label: str = "",
    on_step: Optional[Callable[[int, float], None]] = None,
) -> BatchedResult:
    """
    Run the batched SPSA ascent with restarts over *seeds* (see the module docstring).

    :param geom: Flatland geometry of the shard.
    :param eval_ctx: Evaluation context for :func:`evaluate_in_flatland` / :func:`evaluate_batch`.
    :param seeds: Iterator of ``(z, δ)`` identified seed rays, in the order they are to be used; it is advanced
        lazily (a reservoir is only drawn when the stored rows are used up).
    :param rng: Generator for the perturbation vectors.
    :param visited: Primitive-ray keys of seeds and accepted positions, updated in place (the seed iterator reads it
        to skip rays already explored); ``None`` = a private set.
    :param pool: The shard's eval pool (``None``: serial; the batches are the same).
    :param label: ``"shard …, constant …"`` for the log lines.
    :param on_step: Optional callback ``(walks, best δ)`` after every step (progress).
    :return: :class:`BatchedResult` (best ray over all restarts, counters, end reason).
    """
    cfg = search_config
    max_norm = float(cfg.SEARCH_MAX_TRAJ_LEN)
    norm_name = cfg.SEARCH_TRAJ_NORM
    thr = float(cfg.SPSA_IMPROVE_FALLBACK)
    budget = int(cfg.SPSA_WALK_BUDGET)
    probe_px = float(cfg.SPSA_PROBE_PIXELS)
    beta = float(cfg.SPSA_MOMENTUM)
    update = cfg.SPSA_BATCHED_UPDATE
    if update not in BATCHED_UPDATES:
        raise ValueError(f"SPSA_BATCHED_UPDATE must be one of {BATCHED_UPDATES}, got {update!r}")
    n_chains = int(cfg.SPSA_CHAINS)
    if n_chains < 1:
        raise ValueError(f"SPSA_CHAINS must be at least 1, got {n_chains!r}")
    cull_every = max(0, int(cfg.SPSA_CHAIN_CULL))
    polish_order = int(cfg.SPSA_POLISH)
    if polish_order not in POLISH_ORDERS:
        raise ValueError(f"SPSA_POLISH must be one of {POLISH_ORDERS}, got {polish_order!r}")
    ridge_top = max(2, int(cfg.SPSA_RIDGE_TOP))
    top: List[Tuple[float, tuple, np.ndarray]] = []      # (δ, ray key, unit direction) of the best rays so far
    patience = max(1, int(cfg.SPSA_PATIENCE))
    max_steps = int(cfg.SPSA_MAX_STEPS)
    d = geom.d_flat
    walks = _Walks(geom)
    res = BatchedResult(chains=n_chains)
    if visited is None:
        visited = set()

    def evaluate(zs: List[np.ndarray]) -> List[Tuple[float, bool]]:
        walks.add(zs)
        if not zs:
            return []
        if len(zs) == 1:
            return [evaluate_in_flatland(zs[0], **eval_ctx)]
        return evaluate_batch(zs, eval_ctx=eval_ctx, pool=pool)

    def over_budget() -> bool:
        return budget > 0 and len(walks) >= budget

    def note(z: np.ndarray, delta: float) -> None:
        if update == "ridge":
            k = primitive_ray_key(z, geom)
            if all(k != t[1] for t in top) and (len(top) < ridge_top or delta > top[-1][0]):
                top.append((float(delta), k, _unit(np.asarray(z, dtype=np.float64))))
                top.sort(key=lambda t: -t[0])
                del top[ridge_top:]
        if delta > res.best_delta:
            res.best_z, res.best_delta = np.asarray(z, dtype=np.int64), float(delta)

    merge = bool(cfg.SPSA_MERGE_BASINS)
    trodden: set = set()                    # positions of the finished local searches
    paths: dict = {}                        # chain id -> positions of its running local search
    n_kicks = max(0, int(cfg.SPSA_KICKS))
    kick_moves = max(0, int(cfg.SPSA_KICK_MOVES))
    kick_lo = float(cfg.SPSA_KICK_LO)
    state = dict(kicks_left=n_kicks)
    seed_iter = iter(seeds)

    def kick():
        """One kick batch around the best ray: B random realisations at random lengths (coarser and finer rational
        approximations of the best direction). Generator: yields the batch, receives its results, returns the best
        identified ``(z, δ)`` (or ``None``)."""
        p = reduce_to_primitive(np.asarray(res.best_z, dtype=np.int64))
        plen = raw_length(geom, p, norm_name)
        if plen <= 0.0:
            return None
        B = batch_layout(cfg.SPSA_BATCH_SIZE, cfg.SPSA_PAIRS, d, True)
        B = 2 * B[0] + B[1]
        cands, keys = [], set()
        for _ in range(4 * B):
            if len(cands) >= B:
                break
            t = rng.uniform(kick_lo * plen, max_norm) / plen
            zk = np.rint(p.astype(np.float64) * t).astype(np.int64)
            for _m in range(kick_moves):
                zk[rng.integers(d)] += int(rng.choice([-1, 1]))
            if not np.any(zk) or not geom.is_inside(zk) or raw_length(geom, zk, norm_name) > max_norm:
                continue
            k = primitive_ray_key(zk, geom)
            if k in keys or k == primitive_ray_key(p, geom):
                continue
            keys.add(k)
            cands.append(zk)
        out = yield cands
        best = None
        for zk, (dlt, ident) in zip(cands, out):
            if ident and np.isfinite(dlt):
                note(zk, dlt)
                if best is None or dlt > best[1]:
                    best = (zk, float(dlt))
        return best

    def next_start(first: bool):
        """The next local-search start: up to SPSA_KICKS kick batches around the best ray after every local search
        (the count is reset when a local search raised the best δ, and when a seed is drawn), then the next seed.
        A chain's first start is always a seed. ``None`` when the seeds are used up."""
        if not first and res.best_z is not None and state["kicks_left"] > 0:
            state["kicks_left"] -= 1
            res.kicks += 1
            return "kick", None
        try:
            z0, d0 = next(seed_iter)
        except StopIteration:
            return None
        state["kicks_left"] = n_kicks
        return "seed", (z0, d0)

    def chain(cid: int, status: dict, first: bool = True):
        """One chain: local searches from successive starts until the budget or the seeds run out. Generator: every
        ``yield`` hands the driver a list of rays to walk and receives their ``(δ, identified)``. *status* exposes the
        chain's phase and current δ (for culling)."""
        while True:
            status["phase"] = "start"
            st = next_start(first)
            if st is None:
                return
            kind, payload = st
            if kind == "kick":
                k = yield from kick()
                if k is None:
                    continue
                seed_z, seed_delta = k
            else:
                first = False
                seed_z, seed_delta = payload
            if over_budget():
                res.end = "walk_budget"
                return
            if kind == "seed":
                if res.seeds:
                    res.restarts += 1
                res.seeds.append([int(x) for x in geom.lift_primitive(np.asarray(seed_z, dtype=np.int64))])
            best_at_start = res.best_delta
            walks.add([seed_z])
            visited.add(primitive_ray_key(np.asarray(seed_z, dtype=np.int64), geom))
            z = np.asarray(seed_z, dtype=np.int64)
            cur = float(seed_delta)
            note(z, cur)
            status.update(phase="search", cur=cur)
            m: Optional[np.ndarray] = None
            adam = (Adam(d, beta1=cfg.SPSA_BETA1, beta2=cfg.SPSA_BETA2, epsilon=cfg.SPSA_EPSILON)
                    if update == "adam" else None)
            r = 1.0
            stale = 0
            merged = False
            here = {primitive_ray_key(z, geom)}
            paths[cid] = here
            for _ in range(max_steps):
                if over_budget():
                    break
                res.steps += 1
                zf = z.astype(np.float64)
                zlen = float(np.linalg.norm(zf))
                u = zf / zlen
                pixel = 1.0 / zlen
                cap = min(max_norm, raw_length(geom, z, norm_name))
                z_key = primitive_ray_key(z, geom)
                q, n_line = batch_layout(cfg.SPSA_BATCH_SIZE, cfg.SPSA_PAIRS, d, m is not None)

                cands: List[np.ndarray] = []
                index = {}

                def add(v: np.ndarray) -> Optional[int]:
                    zz = snap_to_trajectory(v, geom, cap, norm_name)
                    if zz is None:
                        return None
                    k = primitive_ray_key(zz, geom)
                    if k == z_key:
                        return -1                       # snapped back onto the current ray: δ known
                    if k not in index:
                        index[k] = len(cands)
                        cands.append(zz)
                    return index[k]

                c = probe_px * pixel
                pairs = []
                for _p in range(q):
                    delta_vec = rng.choice(np.array([-1.0, 1.0]), size=d) / np.sqrt(d)
                    pairs.append((delta_vec, add(u + c * delta_vec), add(u - c * delta_vec)))
                lines = []
                both = False
                if m is not None:
                    v = m
                    if update == "ridge":
                        rv = ridge_direction([t[2] for t in top])
                        if rv is not None:
                            v, both = rv, True          # along the ridge of the best rays, both ways
                    for j in range(n_line):
                        if both:
                            sign = 1.0 if j % 2 == 0 else -1.0
                            lines.append(add(u + sign * r * (2.0 ** (j // 2)) * pixel * v))
                        else:
                            lines.append(add(u + r * (2.0 ** j) * pixel * v))

                results = yield cands

                def val(i: Optional[int]) -> Optional[float]:
                    if i is None:
                        return None
                    if i == -1:
                        return cur
                    dlt, ident = results[i]
                    return float(dlt) if ident and np.isfinite(dlt) else None

                g = np.zeros(d)
                n_ok = 0
                for delta_vec, ip, im in pairs:
                    vp, vm = val(ip), val(im)
                    if vp is None or vm is None:
                        continue
                    g += (vp - vm) / (2.0 * c) * delta_vec
                    n_ok += 1
                if n_ok and np.linalg.norm(g) > 0.0:
                    if adam is not None:
                        # Adam on the averaged gradient; only its direction is used, the step length stays the line
                        # search's radii in pixels (1/|z|), so no ~1 rad first jump as in the classic loop.
                        m = _unit(adam.step(g / n_ok))
                    else:
                        gh = _unit(g / n_ok)
                        m = gh if m is None else _unit(beta * m + (1.0 - beta) * gh)

                best_i, best_v = None, cur + thr
                for i, (dlt, ident) in enumerate(results):
                    if ident and np.isfinite(dlt) and dlt > best_v:
                        best_i, best_v = i, float(dlt)
                for i, (dlt, ident) in enumerate(results):
                    if ident and np.isfinite(dlt):
                        note(cands[i], dlt)

                if best_i is not None:
                    z, cur = cands[best_i], best_v
                    status["cur"] = cur
                    key = primitive_ray_key(z, geom)
                    visited.add(key)
                    here.add(key)
                    if merge and (key in trodden or any(key in p for c_id, p in paths.items() if c_id != cid)):
                        merged = True                   # an earlier or running local search went through here
                        break
                    stale = 0
                    if best_i in lines:
                        j = lines.index(best_i)
                        last = len(lines) - 1
                        if update == "ridge" and both:
                            j, last = j // 2, (len(lines) - 1) // 2
                        r = max(1.0, r * 2.0 ** j) * (2.0 if j == last else 1.0)
                    else:
                        r = max(1.0, r / 2.0)
                else:
                    if r > 1.0:
                        r = 1.0
                        continue
                    stale += 1
                    if stale < patience:
                        continue
                    z2 = 2 * z
                    if raw_length(geom, z2, norm_name) <= max_norm:
                        z = z2                          # same ray, finer angular resolution
                        stale = 0
                        continue
                    break
                if on_step is not None:
                    on_step(len(walks), res.best_delta)

            if over_budget():
                res.end = "walk_budget"
                paths.pop(cid, None)
                return
            # ±1 certificate at the finest resolution reached (the shared discrete_hill_climb rule, with its walks on
            # the budget clock), then restart. A search that merged into an earlier one's path skips it (that basin's
            # maximum is already known).
            status["phase"] = "certificate"
            while not merged:
                nbs = orthogonal_neighbours(z, geom, max_norm, norm_name)
                if not nbs:
                    break
                nres = yield nbs
                best_i, best_v = None, cur + thr
                for i, (dlt, ident) in enumerate(nres):
                    if ident and np.isfinite(dlt) and dlt > best_v:
                        best_i, best_v = i, float(dlt)
                if best_i is None:
                    break
                z, cur = nbs[best_i], best_v
                status["cur"] = cur
                visited.add(primitive_ray_key(z, geom))
                here.add(primitive_ray_key(z, geom))
            note(z, cur)
            trodden.update(here)
            paths.pop(cid, None)
            res.local_maxima.append(dict(start=kind, merged=merged, seed_delta=float(seed_delta), delta=float(cur),
                                         walks=len(walks), length=raw_length(geom, z, norm_name), chain=cid))
            if res.best_delta > best_at_start + thr:
                state["kicks_left"] = n_kicks       # the best moved: kick around the new best again
            Logger(f"Batched SPSA local maximum — {label}: δ={cur:.6g} after {len(walks)} walks.",
                   Logger.Levels.debug).log()

    if n_chains == 1:
        # one chain: every batch is walked as soon as it is asked for (the original sequential loop)
        gen = chain(0, {})
        try:
            req = next(gen)
            while True:
                req = gen.send(evaluate(req))
        except StopIteration:
            pass
    else:
        _drive_chains(chain, n_chains, cull_every, evaluate, geom, res, paths, thr)

    if polish_order >= 1 and res.best_z is not None:
        before = len(walks)
        z_pol, d_pol, _ = polish(res.best_z, res.best_delta, evaluate=evaluate, geom=geom, max_norm=max_norm,
                                 norm=norm_name, order=polish_order, double=bool(cfg.SPSA_POLISH_DOUBLE),
                                 threshold=thr, rounds=int(cfg.SPSA_POLISH_ROUNDS))
        note(z_pol, d_pol)
        res.polish_walks = len(walks) - before

    res.walks = len(walks)
    return res


def _drive_chains(chain, n_chains: int, cull_every: int, evaluate, geom: FlatlandGeometry, res: BatchedResult,
                  paths: dict, thr: float) -> None:
    """
    Run *n_chains* chains in lock step: every round collects each running chain's next request, walks their union as
    ONE batch (a ray asked by two chains is walked once), and hands every chain its results. A chain that ends (budget,
    seeds used up) leaves; the run ends when none is left. With ``cull_every = n > 0``, every n rounds the chain with the
    lowest current δ, if it is in a local search and below the best by more than *thr*, is stopped and replaced by a
    new chain that takes the next start (a kick at the best ray while kicks are left, else the next seed).

    :param chain: The chain generator factory ``chain(cid, status, first=True)``.
    :param n_chains: Number of chains (>= 2).
    :param cull_every: Rounds between culls (0 = never).
    :param evaluate: Batch evaluator (counts the walks).
    :param geom: Flatland geometry (ray keys).
    :param res: The run's result (``culled`` is counted).
    :param paths: Running chains' positions (a culled chain's path is dropped).
    :param thr: Improvement threshold.
    """
    running = {}
    next_id = 0

    def launch(first: bool) -> None:
        nonlocal next_id
        status: dict = {}
        gen = chain(next_id, status, first)
        try:
            running[next_id] = [gen, status, next(gen)]
        except StopIteration:
            pass
        next_id += 1

    for _ in range(n_chains):
        launch(True)
    rounds = 0
    while running:
        rounds += 1
        if cull_every and rounds % cull_every == 0 and len(running) > 1:
            searching = [c for c in running if running[c][1].get("phase") == "search"]
            if searching:
                worst = min(searching, key=lambda c: (running[c][1]["cur"], c))
                if running[worst][1]["cur"] < res.best_delta - thr:
                    running.pop(worst)[0].close()
                    paths.pop(worst, None)
                    res.culled += 1
                    launch(False)
        batch, index, maps = [], {}, {}
        for cid, (_, _, req) in running.items():
            idx = []
            for z in req:
                k = primitive_ray_key(z, geom)
                if k not in index:
                    index[k] = len(batch)
                    batch.append(z)
                idx.append(index[k])
            maps[cid] = idx
        out = evaluate(batch)
        for cid in list(running):
            gen = running[cid][0]
            try:
                running[cid][2] = gen.send([out[i] for i in maps[cid]])
            except StopIteration:
                running.pop(cid)


#: SPSA_POLISH values: 0 = off, k = moves changing up to k flatland coordinates by ±1.
POLISH_ORDERS = (0, 1, 2, 3)


def polish_moves(d: int, order: int) -> List[np.ndarray]:
    """
    The integer moves of a polish neighbourhood: every vector of ``{−1, 0, 1}^d`` with 1 to *order* non-zero
    coordinates (``2d`` single moves, ``4·C(d,2)`` pairs, ``8·C(d,3)`` triples).

    :param d: Flatland dimension.
    :param order: Most coordinates changed by one move.
    :return: The moves, fewest coordinates first.
    """
    from itertools import combinations, product
    out = []
    for k in range(1, order + 1):
        for idx in combinations(range(d), k):
            for signs in product((1, -1), repeat=k):
                mv = np.zeros(d, dtype=np.int64)
                mv[list(idx)] = signs
                out.append(mv)
    return out


def polish(z: np.ndarray, delta: float, *, evaluate: Callable[[List[np.ndarray]], List[Tuple[float, bool]]],
           geom: FlatlandGeometry, max_norm: float, norm: str, order: int, double: bool, threshold: float,
           rounds: int = 20) -> Tuple[np.ndarray, float, int]:
    """
    Steepest-ascent polish of a ray in the 1..*order*-coordinate ±1 neighbourhood (``SPSA_POLISH``).

    The ±1 certificate of a local search only tries single-coordinate moves; on the kite the best ray of a basin can
    be a 3-coordinate move away from a certified ±1 maximum (R88: (7,3,7,8,−8,−14) δ 0.1621 → (7,3,6,7,−7,−14) δ
    0.1626). Every round walks the whole neighbourhood of the current vector (and, with *double*, of ``2z``: the finer
    rays between z's neighbours) as one batch, inside the cone and within the length cap, skipping rays already asked
    for, and moves to the best identified ray if it beats the current δ by more than *threshold*; at most *rounds*
    moves.

    :param z: Integer flatland vector to polish.
    :param delta: Its δ.
    :param evaluate: Batch evaluator ``list of z -> list of (δ, identified)``.
    :param geom: Flatland geometry (cone, lengths, ray keys).
    :param max_norm: Length cap (``SEARCH_MAX_TRAJ_LEN``).
    :param norm: Length norm (``SEARCH_TRAJ_NORM``).
    :param order: Most coordinates changed by one move (1–3).
    :param double: Also search the neighbourhood of ``2z``.
    :param threshold: Improvement needed to move.
    :param rounds: Most moves.
    :return: ``(z, δ, distinct rays asked for)``.
    """
    z = np.asarray(z, dtype=np.int64)
    if order < 1:
        return z, float(delta), 0
    moves = np.asarray(polish_moves(geom.d_flat, order), dtype=np.int64)
    asked = {primitive_ray_key(z, geom)}
    n_asked = 0
    for _ in range(max(0, int(rounds))):
        bases = [z, 2 * z] if double else [z]
        cand = np.concatenate([b[None, :] + moves for b in bases])
        keep = geom.is_inside_many(cand) & (geom.traj_norm_many(cand, norm) <= max_norm)
        batch = []
        for v in cand[np.nonzero(keep)[0]]:
            k = primitive_ray_key(v, geom)
            if k not in asked:
                asked.add(k)
                batch.append(v)
        if not batch:
            break
        n_asked += len(batch)
        out = evaluate(batch)
        best_i, best_v = None, float(delta) + threshold
        for i, (dlt, ident) in enumerate(out):
            if ident and np.isfinite(dlt) and dlt > best_v:
                best_i, best_v = i, float(dlt)
        if best_i is None:
            break
        z, delta = batch[best_i], best_v
    return z, float(delta), n_asked


def farthest_point_order(units: List[np.ndarray]) -> List[int]:
    """
    Farthest-point (max–min angle) order of unit directions: the first one, then repeatedly the one whose smallest
    angle to those already taken is largest (ties: lowest index). Used by ``SPSA_SEED_ORDER='diverse'`` so the first
    seeds of a run (and the first starts of several chains) cover the cone instead of one region.

    :param units: Unit vectors (one per candidate), in their preference order.
    :return: Permutation of ``range(len(units))``.
    """
    n = len(units)
    if n == 0:
        return []
    X = np.asarray(units, dtype=np.float64)
    order = [0]
    cos_max = X @ X[0]                       # largest cosine to the chosen set (= smallest angle)
    taken = np.zeros(n, dtype=bool)
    taken[0] = True
    for _ in range(n - 1):
        c = np.where(taken, np.inf, cos_max)
        i = int(np.argmin(c))
        order.append(i)
        taken[i] = True
        cos_max = np.maximum(cos_max, X @ X[i])
    return order
