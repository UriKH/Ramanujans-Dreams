"""
Envelope search — ``SPSA_MODE='envelope'`` of :class:`HybridSPSASearch` (R88 (search optimizer)).

A port of the R88 research optimizer ``run_env3`` (``context/investigations/search_speed/r88_optimizer/mlsl.py``,
final cfg ``grad=1;plateau=3;lastlook=100;lookahead=99;rows=1;min_gain=0.0001;short=3``): a multi-start search over
the ray *angle* that needs no walk budget — it stops by convergence.  Given the same δ values it makes the same
decisions as the research code (``tests/test_spsa_envelope.py`` checks the walk sequence against a frozen research
trace).

The envelope
------------
Every identified walked ray is a sample point (its unit flatland direction and δ).  The *envelope* of a direction
``u`` at window ``w`` is the best δ of the sample within angle ``w`` of ``u``; the ray behind it is ``u``'s *source
ray*.  The search compares directions by their envelope, so a direction is as good as the best ray walked near it.

The algorithm
-------------
1. **Global sample.**  ``ENVELOPE_SAMPLE`` scrambled-Sobol directions inside the cone (inverse normal, normalised,
   ``M u <= 0`` kept), realised as rays at angular resolution ``ENVELOPE_SAMPLE_RES_DEG`` (short and cheap), and
   walked 64 at a time.  With ``ENVELOPE_STORED_ROWS`` the stored identified rows (and the injected seed) are walked
   next; if fewer than two rays identified, ``ENVELOPE_MORE`` more are drawn (up to 10 times).
2. **Start choice (multi-level single linkage).**  Sample points best envelope first (window
   ``ENVELOPE_WINDOW_DEG``); a point is skipped if a better point lies within the critical angle ``r`` (=
   ``ENVELOPE_R_MULT`` × the median nearest-neighbour angle of the sample), if it or its source ray lies within
   ``r`` of an earlier local search's end, or if its source ray names an optimum already found (no walk).  No start
   left: ``ENVELOPE_MORE`` more Sobol points.
3. **Local ascent** from the start ``c`` with step angle ``a`` (from ``ENVELOPE_STEP_DEG``): walk ``c`` and
   ``ENVELOPE_PROBES`` (0 = 2·d) probes at angle ``a`` in random tangent directions, all at resolution
   ``a / ENVELOPE_RHO`` (finer as ``a`` shrinks, down to the finest the length cap allows; envelope window ``a/2``).
   With ``ENVELOPE_GRADIENT`` a least-squares gradient of the envelope from the probes (blended with the last move,
   ``ENVELOPE_MOMENTUM``) gives three line points at ``a, 2a, 4a``, walked as one batch that ``ENVELOPE_LOOKAHEAD``
   fills with the predicted next step's rays (their results are seen only when that step asks for them).  Move to
   the best candidate if it beats ``c`` by more than ``ENVELOPE_IMPROVE`` (``a *= ENVELOPE_GROW``, capped); a gain
   of at most ``ENVELOPE_MIN_GAIN``, or a tie (``ENVELOPE_TIE``) from another ray, is a plateau move (at most
   ``ENVELOPE_PLATEAU`` in a row); otherwise ``a *= ENVELOPE_SHRINK``.  Stop when ``a`` is below the finest
   resolution at ``c`` ('resolution'), when ``c`` enters the basin of an earlier optimum ('basin'), or after
   ``ENVELOPE_MAX_STEPS`` steps.  A search that did not end in a basin polishes the best ray near its end over the
   1..``ENVELOPE_LOCAL_POLISH``-coordinate ±1 moves.  The step's rays sit near the length cap, so short exact rays
   near ``c`` would seldom be walked: each step's batch also gets up to ``ENVELOPE_SHORT_RAYS`` shortest primitive
   rays within angle ``a`` of ``c`` (:func:`short_rays`, research ``short=K``).
4. **Convergence.**  Stop after ``ENVELOPE_QUIET`` local searches in a row that found an optimum but raised the best
   δ by at most ``ENVELOPE_CONV_TOL``, or ``ENVELOPE_BASIN_RUN`` searches in a row that ended in known basins; before
   stopping, ``ENVELOPE_LASTLOOK`` more Sobol points are drawn and the search goes on (only while a last look still
   raised the best).  Safety cap: ``ENVELOPE_MAX_LOCAL`` local searches.  Boender & Rinnooy Kan's estimate of the
   number of optima is reported (diagnostics only).
5. **Final polish** of the best ray over the 1..``ENVELOPE_POLISH``-coordinate ±1 moves.

Every evaluation goes through :func:`evaluate_batch` / :func:`evaluate_in_flatland` (walk cache, sink, Tier-1
rows), so a revisit costs no walk and every walked ray is written, as in the other modes.  Rays are realised inside
the cone and within ``SEARCH_MAX_TRAJ_LEN`` (``SEARCH_TRAJ_NORM``, primitive ray).
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm as _normal
from scipy.stats import qmc

from dreamer.configs import config
from dreamer.search.methods.flatland.discrete_local_max import primitive_ray_key
from dreamer.search.methods.flatland.evaluator import evaluate_in_flatland
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.search.methods.flatland.parallel_eval import evaluate_batch
from dreamer.search.methods.gradient_ascent.spsa_batched import polish_moves
from dreamer.utils.logger import Logger

search_config = config.search

#: Rays per walk call of the global sample and of the stored rows (as the research code).
_CHUNK = 64
#: Largest line-point angle (radians).
_MAX_LINE_ANGLE = math.radians(60)
#: Most moves of a ±1 polish.
_POLISH_ROUNDS = 20


@dataclass
class EnvelopeResult:
    """Outcome of :func:`envelope_search`."""

    best_z: Optional[np.ndarray] = None
    best_delta: float = float("-inf")
    #: Distinct rays asked for (speculative lookahead rays included).
    walks: int = 0
    #: Local searches started.
    starts: int = 0
    #: Local ascent steps over all local searches.
    local_steps: int = 0
    #: Why the run stopped: 'converged' | 'starts_exhausted' | 'max_local' | 'no_starts' | 'no_rays'.
    stop: Optional[str] = None
    #: How the local searches ended: {'resolution' | 'basin' | 'max_steps': count}.
    end_reasons: Dict[str, int] = field(default_factory=dict)
    #: New distinct rays per phase ('sample', 'rows', 'sample_more', 'lastlook', 'probe', 'line', 'local_polish',
    #: 'final_polish').
    phase_walks: Dict[str, int] = field(default_factory=dict)
    #: Distinct optima found (named by their source rays).
    optima: int = 0
    #: Boender & Rinnooy Kan's estimate of the number of optima (None until enough searches).
    boender: Optional[float] = None
    #: Sample points (identified walks recorded, repeats included) after the last Sobol draw.
    sample: int = 0
    #: Last looks drawn.
    lastlooks: int = 0
    #: Stored rows (and injected seed) walked.
    rows: int = 0
    #: Short rays added to the local steps' batches (ENVELOPE_SHORT_RAYS; repeats across steps counted).
    short_rays: int = 0
    #: Moves to a line point (ENVELOPE_GRADIENT), tie moves and tiny-gain moves (ENVELOPE_PLATEAU / ENVELOPE_MIN_GAIN).
    grad_wins: int = 0
    plateau_moves: int = 0
    tiny_moves: int = 0


@dataclass(frozen=True)
class EnvelopeSettings:
    """The ``ENVELOPE_*`` knobs of one run (read once from ``config.search``), angles in radians."""

    n0: int
    more: int
    res_s: float
    eps: float
    r_mult: float
    a0: float
    rho: float
    grow: float
    shrink: float
    k: int
    thr: float
    max_steps: int
    local_polish: int
    quiet: int
    basin_run: int
    conv_tol: float
    max_local: int
    polish: int
    grad: bool
    beta: float
    plateau: int
    tie: float
    lastlook: int
    lookahead: int
    rows: bool
    min_gain: float
    short: int

    @classmethod
    def from_config(cls, cfg, d: int) -> "EnvelopeSettings":
        """
        Read and check the knobs.
        :param cfg: The search section (``config.search``).
        :param d: Flatland dimension (``ENVELOPE_PROBES=0`` means ``2·d``).
        :raises ValueError: When an ``ENVELOPE_*`` knob is out of range (:func:`validate_envelope`).
        :return: The settings.
        """
        from dreamer.configs.search import validate_envelope
        validate_envelope(cfg)
        return cls(
            n0=int(cfg.ENVELOPE_SAMPLE), more=int(cfg.ENVELOPE_MORE),
            res_s=math.radians(float(cfg.ENVELOPE_SAMPLE_RES_DEG)), eps=math.radians(float(cfg.ENVELOPE_WINDOW_DEG)),
            r_mult=float(cfg.ENVELOPE_R_MULT), a0=math.radians(float(cfg.ENVELOPE_STEP_DEG)),
            rho=float(cfg.ENVELOPE_RHO), grow=float(cfg.ENVELOPE_GROW), shrink=float(cfg.ENVELOPE_SHRINK),
            k=int(cfg.ENVELOPE_PROBES) or 2 * d, thr=float(cfg.ENVELOPE_IMPROVE),
            max_steps=int(cfg.ENVELOPE_MAX_STEPS), local_polish=int(cfg.ENVELOPE_LOCAL_POLISH),
            quiet=int(cfg.ENVELOPE_QUIET), basin_run=int(cfg.ENVELOPE_BASIN_RUN),
            conv_tol=float(cfg.ENVELOPE_CONV_TOL), max_local=int(cfg.ENVELOPE_MAX_LOCAL),
            polish=int(cfg.ENVELOPE_POLISH), grad=bool(cfg.ENVELOPE_GRADIENT), beta=float(cfg.ENVELOPE_MOMENTUM),
            plateau=int(cfg.ENVELOPE_PLATEAU), tie=float(cfg.ENVELOPE_TIE), lastlook=int(cfg.ENVELOPE_LASTLOOK),
            lookahead=int(cfg.ENVELOPE_LOOKAHEAD), rows=bool(cfg.ENVELOPE_STORED_ROWS),
            min_gain=float(cfg.ENVELOPE_MIN_GAIN), short=int(cfg.ENVELOPE_SHORT_RAYS),
        )


def _units(Z) -> np.ndarray:
    """
    Normalise vectors to unit length.
    :param Z: A vector or an array of row vectors.
    :return: The unit vector(s), float64.
    """
    Z = np.asarray(Z, dtype=np.float64)
    return Z / np.linalg.norm(Z, axis=-1, keepdims=True)


def _norm_of(v: np.ndarray, norm: str) -> float:
    """
    Length of a real vector in a trajectory norm.
    :param v: Real vector.
    :param norm: ``'linf'`` | ``'l1'`` | ``'l2'``.
    :return: The length.
    """
    if norm == "linf":
        return float(np.max(np.abs(v)))
    if norm == "l1":
        return float(np.sum(np.abs(v)))
    return float(np.linalg.norm(v))


def short_rays(c: np.ndarray, a: float, k: int, smax: float) -> List[np.ndarray]:
    """
    Up to *k* shortest primitive rays within angle *a* of the unit direction *c* (rational approximations of ``c``
    below the snap length; R88 short-ray fix, research ``short=K``). Ladder ``s = 1, 1.08, 1.08², …`` while
    ``s <= smax``: ``rint(c·s)`` divided by the gcd of its flatland entries, first occurrences only, kept if its angle
    to ``c`` is at most ``a``. Not filtered by the cone or the cap here (the walk does that).
    :param c: Unit flatland direction.
    :param a: Largest angle to ``c`` (radians).
    :param k: Most rays (0 = none).
    :param smax: Largest flat scale (the length cap along ``c``).
    :return: The rays, shortest first.
    """
    out, keys = [], set()
    s = 1.0
    ca = math.cos(a)
    while s <= smax and len(out) < k:
        z = np.rint(c * s).astype(np.int64)
        if np.any(z):
            g = int(np.gcd.reduce(np.abs(z)))
            z = z // max(g, 1)
            kk = tuple(int(v) for v in z)
            if kk not in keys:
                keys.add(kk)
                if float(_units(z) @ c) >= ca:
                    out.append(z)
        s *= 1.08
    return out


class _Sample:
    """The identified walked rays (unit direction, δ, flatland vector), in record order, repeats included."""

    def __init__(self, d: int):
        """
        :param d: Flatland dimension.
        """
        self.d = d
        self.U: List[np.ndarray] = []
        self.D: List[float] = []
        self.Z: List[np.ndarray] = []
        self._cache: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def __len__(self) -> int:
        """:return: Number of points."""
        return len(self.U)

    def add(self, z: np.ndarray, delta: float) -> None:
        """
        Record one identified ray.
        :param z: Its flatland vector.
        :param delta: Its δ.
        """
        self.U.append(_units(z))
        self.D.append(delta)
        self.Z.append(np.asarray(z, dtype=np.int64))
        self._cache = None

    def arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """:return: ``(U, D)`` as arrays (cached until the next point)."""
        if self._cache is None:
            self._cache = (np.asarray(self.U), np.asarray(self.D))
        return self._cache


def envelope_search(*, geom: FlatlandGeometry, eval_ctx: dict, rows: List[np.ndarray], seed: int, pool=None,
                    label: str = "") -> EnvelopeResult:
    """
    Run the envelope search (see the module docstring) on one shard and constant.

    :param geom: Flatland geometry of the shard (cone ``M u <= 0``, lifts, lengths).
    :param eval_ctx: Evaluation context of :func:`evaluate_in_flatland` (sink, walk cache, Tier-1 rows).
    :param rows: Flatland vectors walked after the global sample when ``ENVELOPE_STORED_ROWS``: the injected seed and
        the stored identified rows, best first.
    :param seed: Seed of the run's generators (probe directions: ``numpy.random.default_rng(seed)``; Sobol points:
        ``scipy.stats.qmc.Sobol(scramble=True, seed=seed)``), as the research code.
    :param pool: The shard's eval pool (each batch is walked on it), or ``None`` (serial).
    :param label: Text identifying the shard and constant in log messages.
    :raises ValueError: When an ``ENVELOPE_*`` knob is out of range.
    :return: The result; ``best_z`` is ``None`` when no ray identified.
    """
    d = geom.d_flat
    st = EnvelopeSettings.from_config(search_config, d)
    max_norm = float(search_config.SEARCH_MAX_TRAJ_LEN)
    norm_name = search_config.SEARCH_TRAJ_NORM
    M = (np.zeros((0, d)) if geom._M is None else np.asarray(geom._M, dtype=np.float64))
    ZR = np.asarray(geom.Z_reduced, dtype=np.float64)
    rng = np.random.default_rng(seed)
    sob = qmc.Sobol(d, scramble=True, seed=seed)
    sample_pts = _Sample(d)
    best = [-math.inf, None]
    res = EnvelopeResult()
    asked: set = set()
    phase = ["sample"]
    spec_keys: set = set()

    # -- evaluation ---------------------------------------------------------------------------------------------
    def key(z) -> tuple:
        return primitive_ray_key(np.asarray(z, dtype=np.int64), geom)

    def inside(Z) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.int64).reshape(-1, d)
        nz = np.any(Z != 0, axis=1)
        return nz & geom.is_inside_many(Z) & (geom.traj_norm_many(Z, norm_name) <= max_norm)

    def evaluate(Z) -> List[Tuple[float, bool]]:
        """Walk a batch; an unidentified ray scores -inf (as the research oracle)."""
        Z = list(Z)
        if not Z:
            return []
        new = 0
        for z in Z:
            k = key(z)
            if k not in asked:
                asked.add(k)
                new += 1
        res.phase_walks[phase[0]] = res.phase_walks.get(phase[0], 0) + new
        out = ([evaluate_in_flatland(Z[0], **eval_ctx)] if len(Z) == 1
               else evaluate_batch(Z, eval_ctx=eval_ctx, pool=pool))
        return [(float(dl) if ok else -math.inf, bool(ok)) for dl, ok in out]

    def record(Z, out) -> None:
        for z, (dl, ok) in zip(Z, out):
            if ok and math.isfinite(dl):
                sample_pts.add(z, dl)
                if dl > best[0]:
                    best[0], best[1] = dl, np.asarray(z, dtype=np.int64)

    def walk(Z) -> None:
        Z = [np.asarray(z, dtype=np.int64) for z in Z if np.any(z)]
        if not Z:
            return
        Z = [z for z, o in zip(Z, inside(Z)) if o]
        if Z:
            record(Z, evaluate(Z))

    def walk_spec(Z, S) -> None:
        """Walk Z (seen by the method) and the speculative rays S in one batch; S results stay unseen."""
        Z = [np.asarray(z, dtype=np.int64) for z in Z if np.any(z)]
        Z = [z for z, o in zip(Z, inside(Z)) if o] if Z else []
        S = [np.asarray(z, dtype=np.int64) for z in S if np.any(z)]
        S = [z for z, o in zip(S, inside(S)) if o] if S else []
        S = [z for z in S if key(z) not in asked]
        out = evaluate(Z + S) if (Z or S) else []
        if Z:
            record(Z, out[:len(Z)])
        spec_keys.update(key(z) for z in S)

    # -- geometry -----------------------------------------------------------------------------------------------
    def scale_max(u) -> float:
        """Longest flat scale s with the lifted ray s*u within the length cap."""
        return max_norm / _norm_of(ZR @ u, norm_name)

    def snap(u, resolution) -> np.ndarray:
        u = _units(u)
        s = min(1.0 / resolution, scale_max(u))
        z = np.rint(u * s).astype(np.int64)
        while np.any(z) and not inside([z])[0] and s > 1:
            s *= 0.97
            z = np.rint(u * s).astype(np.int64)
        return z

    def env(u, w, arg=False):
        if not len(sample_pts):
            return (-math.inf, None) if arg else -math.inf
        U, D = sample_pts.arrays()
        m = U @ _units(u) >= math.cos(w)
        if not m.any():
            return (-math.inf, None) if arg else -math.inf
        Dm = np.where(m, D, -np.inf)
        j = int(np.argmax(Dm))
        return (float(Dm[j]), U[j]) if arg else float(Dm[j])

    def draw(n) -> np.ndarray:
        got, tries = [], 0
        while sum(len(x) for x in got) < n and tries < 2000:
            P = np.clip(sob.random(1024), 1e-12, 1 - 1e-12)
            U = _units(_normal.ppf(P))
            got.append(U[np.all(U @ M.T <= 1e-12, axis=1)])
            tries += 1
        return np.concatenate(got)[:n] if got else np.zeros((0, d))

    def sample(n) -> None:
        Z = [snap(u, st.res_s) for u in draw(n)]
        for i in range(0, len(Z), _CHUNK):
            walk(Z[i:i + _CHUNK])
        res.sample = len(sample_pts)

    def ray_polish(z, dz, order) -> None:
        """Steepest ascent over the 1..order-coordinate ±1 moves (every candidate recorded, as the research code)."""
        moves = polish_moves(d, order)
        z = np.asarray(z, dtype=np.int64)
        for _ in range(_POLISH_ROUNDS):
            C = [z + s for s in moves]
            C = [c for c, ok in zip(C, inside(C)) if ok]
            if not C:
                break
            out = evaluate(C)
            record(C, out)
            bi = max(range(len(C)), key=lambda i: out[i][0])
            if out[bi][1] and out[bi][0] > dz + st.thr:
                z, dz = C[bi], out[bi][0]
            else:
                break

    def best_near(u):
        U, _ = sample_pts.arrays()
        j = int(np.argmax(U @ _units(u)))
        return sample_pts.Z[j], sample_pts.D[j]

    def src_key(u):
        """Key of the walked ray behind env(u) in the eps window (names an optimum)."""
        _, ray = env(u, st.eps, arg=True)
        if ray is None:
            return None
        U, _ = sample_pts.arrays()
        return key(sample_pts.Z[int(np.argmax(U @ ray))])

    def probes(c, a, T0) -> List[np.ndarray]:
        T = T0 - np.outer(T0 @ c, c)
        T = _units(T)
        return [_units(c + math.tan(a) * t) for t in T]

    def finest_at(u) -> float:
        return 1.0 / scale_max(u)

    # -- one local ascent ---------------------------------------------------------------------------------------
    def local(c, ends, r, known):
        c = _units(c)
        a = st.a0
        reason, n = "max_steps", 0
        m = None                                 # last move direction (tangent), for momentum
        ties = 0
        pre = None                               # (directions, generator state) drawn early by the lookahead
        for n in range(1, st.max_steps + 1):
            finest = finest_at(c)
            if a < finest:
                reason = "resolution"
                break
            if any(float(c @ e_) >= math.cos(r) for e_ in ends) or (n > 1 and src_key(c) in known):
                reason = "basin"
                break
            res.local_steps += 1
            resolution = max(a / st.rho, finest)
            if pre is not None:
                T0, pre = pre[0], None
            else:
                T0 = rng.standard_normal((st.k, d))
            cands = probes(c, a, T0)
            w = a / 2
            phase[0] = "probe"
            Zp = [snap(c, resolution)] + [snap(x, resolution) for x in cands]
            if st.short:
                Zs = short_rays(c, a, st.short, scale_max(c))
                res.short_rays += len(Zs)
                Zp += Zs
            walk(Zp)
            ec, sc = env(c, w, arg=True)
            vals = [env(x, w, arg=True) for x in cands]
            kinds = ["probe"] * len(cands)
            if st.grad and cands:
                # tangent coordinates of the probes, scaled by the step
                Y = np.array([(x / float(x @ c) - c) for x in cands]) / math.tan(a)
                f = np.array([v for v, _ in vals])
                ok = np.isfinite(f)
                gvec = None
                if ok.sum() >= 3 and math.isfinite(ec):
                    A = Y[ok]
                    rhs = f[ok] - ec
                    lam = 1e-6 * max(1.0, float(np.abs(rhs).max()))
                    gvec = np.linalg.solve(A.T @ A + lam * np.eye(d), A.T @ rhs)
                    gvec -= (gvec @ c) * c
                    if np.linalg.norm(gvec) < 1e-12:
                        gvec = None
                if gvec is not None:
                    dirn = _units(gvec)
                    if m is not None:
                        mm = m - (m @ c) * c
                        if np.linalg.norm(mm) > 1e-12:
                            dirn = _units((1 - st.beta) * dirn + st.beta * _units(mm))
                    L = [_units(c + math.tan(min(mult * a, _MAX_LINE_ANGLE)) * dirn) for mult in (1, 2, 4)]
                    phase[0] = "line"
                    S = []
                    if st.lookahead and len(L) < st.lookahead:
                        # predicted outcome of this step: the best probe if one beat c, else stay and shrink
                        fp = [v for v, _ in vals]
                        jp = int(np.argmax(fp)) if fp else -1
                        if jp >= 0 and fp[jp] > ec + st.thr:
                            c2, a2 = cands[jp], min(st.grow * a, st.a0)
                        else:
                            c2, a2 = c, a * st.shrink
                        fin2 = finest_at(c2)
                        state = rng.bit_generator.state
                        pre = (rng.standard_normal((st.k, d)), state)
                        if a2 >= fin2:
                            res2 = max(a2 / st.rho, fin2)
                            S = [snap(c2, res2)] + [snap(x, res2) for x in probes(c2, a2, pre[0])]
                            S = S[:st.lookahead - len(L)]
                    walk_spec([snap(x, resolution) for x in L], S)
                    cands += L
                    vals += [env(x, w, arg=True) for x in L]
                    kinds += ["line"] * len(L)
            if not cands:
                a *= st.shrink
                continue
            fv = [v for v, _ in vals]
            j = int(np.argmax(fv))
            if fv[j] > ec + st.thr and st.min_gain and fv[j] <= ec + st.min_gain:
                if ties < st.plateau:            # tiny gain: a plateau move
                    m = cands[j] - c
                    c = cands[j]
                    a = min(st.grow * a, st.a0)
                    ties += 1
                    res.tiny_moves += 1
                else:
                    a *= st.shrink
            elif fv[j] > ec + st.thr:
                if kinds[j] == "line":
                    res.grad_wins += 1
                m = cands[j] - c
                c = cands[j]
                a = min(st.grow * a, st.a0)
                ties = 0
            else:
                moved = False
                if st.plateau and ties < st.plateau and sc is not None:
                    tj = [i for i, (v, s_) in enumerate(vals)
                          if math.isfinite(v) and abs(v - ec) <= st.tie and s_ is not None
                          and float(s_ @ sc) < 1 - 1e-12]
                    if tj:
                        i = tj[int(np.argmax([fv[i] for i in tj]))]
                        m = cands[i] - c
                        c = cands[i]
                        a = min(st.grow * a, st.a0)
                        ties += 1
                        res.plateau_moves += 1
                        moved = True
                if not moved:
                    a *= st.shrink
        if pre is not None:                      # directions drawn early and never used: give them back
            rng.bit_generator.state = pre[1]
        res.end_reasons[reason] = res.end_reasons.get(reason, 0) + 1
        if st.local_polish and reason != "basin":
            zb, db = best_near(c)
            phase[0] = "local_polish"
            ray_polish(zb, db, st.local_polish)
        return c, env(c, st.eps), reason

    # -- the run ------------------------------------------------------------------------------------------------
    sample(st.n0)
    if st.rows:
        phase[0] = "rows"
        rows = list(rows)
        res.rows = len(rows)
        for i in range(0, len(rows), _CHUNK):
            walk(rows[i:i + _CHUNK])
        tries = 0
        while len(sample_pts) < 2 and tries < 10:
            phase[0] = "sample_more"
            sample(st.more)
            tries += 1
    ends: List[np.ndarray] = []
    used: set = set()
    optima: dict = {}
    quiet, in_basin = 0, 0
    look_best = -math.inf
    while True:
        if res.starts >= st.max_local:
            res.stop = "max_local"
            break
        if quiet >= st.quiet or in_basin >= st.basin_run:
            why = "converged" if quiet >= st.quiet else "starts_exhausted"
            if st.lastlook and best[0] > look_best + st.conv_tol:
                look_best = best[0]
                res.lastlooks += 1
                before = len(sample_pts)
                phase[0] = "lastlook"
                sample(st.lastlook)
                quiet, in_basin = 0, 0
                if len(sample_pts) > before:
                    continue
            res.stop = why
            break
        if len(sample_pts) < 2:
            res.stop = "no_rays"
            break
        U, _ = sample_pts.arrays()
        G = U @ U.T
        np.fill_diagonal(G, -2)
        r = st.r_mult * float(np.median(np.arccos(np.clip(G.max(axis=1), -1, 1))))
        cr = math.cos(r)
        EA = [env(u, st.eps, arg=True) for u in U]
        E = np.array([v for v, _ in EA])
        start = None
        for i in np.argsort(-E):
            if int(i) in used:
                continue
            if np.any((E > E[i]) & (G[i] >= cr)) or any(float(U[i] @ e_) >= cr for e_ in ends):
                continue
            src = EA[i][1]
            if src is not None and any(float(src @ e_) >= cr for e_ in ends):
                continue
            if optima and src_key(U[i]) in optima:
                used.add(int(i))
                continue                         # its envelope comes from a known optimum's ray
            start = int(i)
            break
        if start is None:
            before = len(sample_pts)
            phase[0] = "sample_more"
            sample(st.more)
            if len(sample_pts) == before:
                res.stop = "no_starts"
                break
            continue
        used.add(start)
        res.starts += 1
        b0 = best[0]
        c, ec, reason = local(U[start], ends, r, optima)
        if best[0] > b0 + st.conv_tol:
            quiet, in_basin = 0, 0
        elif reason == "basin":
            in_basin += 1
        else:
            quiet, in_basin = quiet + 1, 0
        k_ = src_key(c)
        if k_ is not None and k_ not in optima:
            optima[k_] = ec
        ends.append(c)
        n_ls, w_ = res.starts, len(optima)
        res.boender = round(w_ * (n_ls - 1) / (n_ls - w_ - 2), 2) if n_ls > w_ + 2 else None
    res.optima = len(optima)
    if st.polish and best[1] is not None:
        phase[0] = "final_polish"
        ray_polish(best[1], best[0], st.polish)
    res.best_z, res.best_delta = best[1], best[0]
    res.walks = len(asked)
    Logger(f"Envelope search — {label}: best δ={res.best_delta:.6g}, {res.walks} walks, {res.starts} local "
           f"searches ({res.local_steps} steps), {res.optima} optima, stop={res.stop}.", Logger.Levels.debug).log()
    return res
