"""Walk-type conversion: a type-2 ray is a type-1 ray of the formal-adjoint CMF.

RD's mathematics is built on **type-1** walks: the inverse transpose ``W^-T`` of the
walked matrix ``W = M(s) M(s+d) ... M(s+(N-1)d)``.  Some CMFs and rays in the literature
are given as **type-2** walks (``W`` itself).  This module converts such a request into
the equivalent type-1 request, so RD searches it with its type-1 machinery.

Why it works.  The dual system ``Z_{n+1} = M_n^{-T} Z_n`` keeps ``Z_n^T Y_n`` constant; it
is the discrete Lagrange adjoint.  So the type-1 walk of the CMF of an operator ``L`` is
the type-2 walk of the CMF of its formal adjoint ``L*`` and vice versa.  For MeijerG and
pFq, ``L*`` (conjugated by ``z``) is again an operator of the same family:

* **MeijerG(m, n, p, q, z)** — ``a' = 1 − a``, ``b' = −b``, ``z' = (−1)^(p+q) z``;
* **pFq(p, q, z)** — ``x' = 1 − x``, ``y' = 2 − y``, ``z' = (−1)^(p+q+1) z``
  (``z' = z`` for p = q + 1; the partner of an odd-p+q MeijerG, or of 1F1, lies at ``−z``);

and every direction flips sign (``d' = −d``), because a parameter that grows along the
ray grows the other way after ``a ↦ 1 − a``.  ``m, n, p, q`` do not change.  The pFq map
equals the route pFq → MeijerG ``G^{1,p}_{p,q+1}(−z | 1−a; 0, 1−b)`` → MeijerG adjoint →
back to pFq (:func:`pfq_adjoint_via_meijer_g`); the tests check both agree.

Both maps are **involutions**: applying the map to a type-1 ray of the adjoint CMF gives
back the type-2 ray, so the same functions also convert type 1 → type 2.

References: exact operator check and derivation in
``context/investigations/pfq_conversion_explainer/`` (``adjoint_check.py``,
``pfq_type_conversion.html``); depth study ``context/investigations/pfq_conversion_depth.md``.
The user's MG44 snippet (``context/snippets/type_conversion.py``) is the same map plus a
gauge shift that sets b0 = 0 (see ``tests/test_walk_type_snippet.py``).

Where it is used.  A ``pFq`` / ``MeijerG`` formatter whose resolved walk type is 2
(``use_inv_t=False``, or ``None`` with the global ``search.DEFAULT_USES_INV_T = False``)
returns from ``to_cmf()`` the **adjoint** CMF walked as type 1
(:func:`convert_type2_request`): converted z, shifts, selected start points and
trajectories, and a :class:`Type2Source` that maps every walked ray back.  Stored rows of
such a CMF carry their type-2 coordinates under ``"type2"``.  Other CMF families have no
map and are walked natively as type 2.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import sympy as sp

#: A point or direction in a CMF's axis order (MeijerG: a's then b's; pFq: x's then y's).
Coords = Tuple[sp.Expr, ...]


class WalkTypeConversionError(ValueError):
    """A converted type-1 ray cannot be walked (frozen through its bad steps, or det M ≡ 0; R61).

    :ivar bad_steps: The steps ``n ≥ 0`` with a pole or a singular matrix.
    :ivar singular: ``True`` when the determinant vanishes at every step.
    """

    def __init__(self, msg: str, bad_steps: Sequence[int] = (), singular: bool = False):
        """
        :param msg: The error message.
        :param bad_steps: The steps ``n ≥ 0`` with a pole or a singular matrix.
        :param singular: ``True`` when the determinant vanishes at every step.
        """
        super().__init__(msg)
        self.bad_steps = list(bad_steps)
        self.singular = singular


# ---------------------------------------------------------------------------
# Parameter maps (pure, exact)
# ---------------------------------------------------------------------------

def _checked(p: int, q: int, start: Sequence, direction: Sequence) -> Tuple[Coords, Coords]:
    """Validate lengths and sympify both vectors.

    :raises ValueError: If a vector does not have ``p + q`` coordinates.
    :return: ``(start, direction)`` as tuples of sympy numbers.
    """
    if len(start) != p + q or len(direction) != p + q:
        raise ValueError(
            f"start and direction must have p + q = {p + q} coordinates, got {len(start)} and {len(direction)}"
        )
    return tuple(sp.sympify(v) for v in start), tuple(sp.sympify(v) for v in direction)


def meijer_g_adjoint(p: int, q: int, z, start: Sequence, direction: Sequence) -> Tuple[sp.Expr, Coords, Coords]:
    """Formal-adjoint ray of a MeijerG(m, n, p, q, z) ray (type 2 ↔ type 1).

    ``a' = 1 − a``, ``b' = −b``, ``d' = −d``, ``z' = (−1)^(p+q) z`` (``m, n`` unchanged).
    The map is an involution.

    :param p: Number of ``a`` parameters (axes ``a0 … a{p−1}``).
    :param q: Number of ``b`` parameters (axes ``b0 … b{q−1}``).
    :param z: The CMF's ``z``.
    :param start: Start point, ``p + q`` coordinates (a's then b's).
    :param direction: Direction, ``p + q`` coordinates.
    :return: ``(z', start', direction')``.
    :raises ValueError: If a vector does not have ``p + q`` coordinates.
    """
    start, direction = _checked(p, q, start, direction)
    new_start = tuple(1 - v for v in start[:p]) + tuple(-v for v in start[p:])
    return (-1) ** (p + q) * sp.sympify(z), new_start, tuple(-v for v in direction)


def pfq_adjoint(p: int, q: int, z, start: Sequence, direction: Sequence) -> Tuple[sp.Expr, Coords, Coords]:
    """Formal-adjoint ray of a pFq(p, q, z) ray (type 2 ↔ type 1), the direct map.

    ``x' = 1 − x``, ``y' = 2 − y``, ``d' = −d``, ``z' = (−1)^(p+q+1) z``.  The map is an
    involution.

    :param p: Number of numerator parameters (axes ``x0 … x{p−1}``).
    :param q: Number of denominator parameters (axes ``y0 … y{q−1}``).
    :param z: The CMF's ``z``.
    :param start: Start point, ``p + q`` coordinates (x's then y's).
    :param direction: Direction, ``p + q`` coordinates.
    :return: ``(z', start', direction')``.
    :raises ValueError: If a vector does not have ``p + q`` coordinates.
    """
    start, direction = _checked(p, q, start, direction)
    new_start = tuple(1 - v for v in start[:p]) + tuple(2 - v for v in start[p:])
    return (-1) ** (p + q + 1) * sp.sympify(z), new_start, tuple(-v for v in direction)


def pfq_to_meijer_g(p: int, q: int, z, start: Sequence, direction: Sequence):
    """pFq ray → the MeijerG ray of ``pFq(a; b; z) ∝ G^{1,p}_{p,q+1}(−z | 1 − a; 0, 1 − b)``.

    :param p: Number of numerator parameters.
    :param q: Number of denominator parameters.
    :param z: The pFq's ``z``.
    :param start: Start point, ``p + q`` coordinates (x's then y's).
    :param direction: Direction, ``p + q`` coordinates.
    :raises ValueError: If a vector does not have ``p + q`` coordinates.
    :return: ``((m, n, P, Q), z_G, start_G, direction_G)`` with ``m = 1, n = P = p, Q = q + 1``;
        the extra ``b0`` axis is fixed at 0 (start and direction).
    """
    start, direction = _checked(p, q, start, direction)
    start_g = tuple(1 - v for v in start[:p]) + (sp.Integer(0),) + tuple(1 - v for v in start[p:])
    direction_g = tuple(-v for v in direction[:p]) + (sp.Integer(0),) + tuple(-v for v in direction[p:])
    return (1, p, p, q + 1), -sp.sympify(z), start_g, direction_g


def meijer_g_to_pfq(params, z_g, start_g: Sequence, direction_g: Sequence):
    """Inverse of :func:`pfq_to_meijer_g`.

    :param params: ``(m, n, P, Q)``; must be ``(1, P, P, Q)``.
    :param z_g: The MeijerG's ``z``.
    :param start_g: Start point, ``P + Q`` coordinates (a's then b's).
    :param direction_g: Direction, ``P + Q`` coordinates.
    :return: ``(p, q, z, start, direction)`` of the pFq ray.
    :raises ValueError: If the MeijerG ray is not of the ``G^{1,p}_{p,q+1}`` form with ``b0 = 0``.
    """
    m, n, big_p, big_q = params
    start_g, direction_g = _checked(big_p, big_q, start_g, direction_g)
    if (m, n) != (1, big_p) or start_g[big_p] != 0 or direction_g[big_p] != 0:
        raise ValueError("not a pFq ray: need G^{1,p}_{p,q+1} with b0 = 0 and db0 = 0")
    p, q = big_p, big_q - 1
    start = tuple(1 - v for v in start_g[:p]) + tuple(1 - v for v in start_g[p + 1:])
    direction = tuple(-v for v in direction_g[:p]) + tuple(-v for v in direction_g[p + 1:])
    return p, q, -sp.sympify(z_g), start, direction


def pfq_adjoint_via_meijer_g(p: int, q: int, z, start: Sequence, direction: Sequence):
    """The mathematician's route: pFq → MeijerG → MeijerG adjoint → back to pFq.

    Equal to :func:`pfq_adjoint` (checked in the tests); kept as the reference derivation.

    :param p: Number of numerator parameters.
    :param q: Number of denominator parameters.
    :param z: The pFq's ``z``.
    :param start: Start point, ``p + q`` coordinates (x's then y's).
    :param direction: Direction, ``p + q`` coordinates.
    :return: ``(z', start', direction')``.
    """
    params, z_g, s_g, d_g = pfq_to_meijer_g(p, q, z, start, direction)
    z_g1, s_g1, d_g1 = meijer_g_adjoint(params[2], params[3], z_g, s_g, d_g)
    _, _, z1, s1, d1 = meijer_g_to_pfq(params, z_g1, s_g1, d_g1)
    return z1, s1, d1


# ---------------------------------------------------------------------------
# Walkability of a converted ray
# ---------------------------------------------------------------------------

def check_type1_walkable(cmf, start: Sequence, direction: Sequence, *, context: str = "") -> None:
    """Raise :class:`WalkTypeConversionError` unless the type-1 walk of the ray can read something.

    The criterion is the exact one of :mod:`dreamer.utils.walk_start` (R59/R61): bad steps (a pole of ``M``, or
    ``det M = 0``) are walked through with the exact prefix ``F`` (each factor ``M^-T`` as its limit along the
    ray); the ray is walkable when ``F`` has rank ≥ 2.  A pole of ``M`` alone is **not** a reason to drop a seed —
    Marcovecchio's log 2 ray (row 17) is such a pole after the conversion and carries δ 0.3875.  Raises when the
    walk is frozen (rank ≤ 1), ``det M ≡ 0``, or the bad steps reach beyond the exact prefix limit.  When the
    prefix cannot be decided cheaply (``PrefixUndecided``, "can't tell") it does not raise: it logs a
    ``type2_seed_undecided`` warning event and the seed is kept.

    :param cmf: A ramanujantools CMF.
    :param start: Start point in the CMF's axis order.
    :param direction: Direction in the CMF's axis order.
    :param context: Text prepended to the error message (e.g. the type-2 seed).
    :raises WalkTypeConversionError: When the type-1 walk of the ray is frozen or cannot be built.
    """
    from ramanujantools import Position
    from dreamer.utils import walk_start

    axes = list(cmf.matrices.keys())
    m = cmf.trajectory_matrix(
        Position(dict(zip(axes, map(sp.sympify, direction)))),
        Position(dict(zip(axes, map(sp.sympify, start)))),
    )
    where = f"{context}: " if context else ""
    ray = f"type-1 start {tuple(start)}, direction {tuple(direction)} in {cmf!r}"
    steps, singular = walk_start.bad_steps(m, 1)
    if singular:
        raise WalkTypeConversionError(
            f"{where}the converted {ray} is singular at every step (det M(n) ≡ 0); it cannot be walked as type 1.",
            steps, True,
        )
    if not steps:
        return
    try:
        _, f = walk_start.walk_prefix(m, 1)
    except walk_start.PrefixUndecided as e:
        from dreamer.utils.logger import Logger
        Logger.event(
            "type2_seed_undecided",
            f"{where}the converted {ray}: {e}. The seed is kept and walked; analysis and identification test it.",
            Logger.Levels.warning, bad_steps=steps)
        return
    except ValueError as e:
        raise WalkTypeConversionError(f"{where}the converted {ray}: {e}.", steps) from None
    if f.rank() < 2:
        raise WalkTypeConversionError(
            f"{where}the converted {ray} is frozen: through its pole or singular step(s) n = {steps} (n = 0 is the "
            f"start) the walk keeps rank {f.rank()}, so every depth gives the same rational point. RD does not move "
            f"a given start — choose another start or trajectory.",
            steps,
        )


# ---------------------------------------------------------------------------
# Provenance: map walked rays back to type 2
# ---------------------------------------------------------------------------

def _jsonable(v):
    """A JSON-safe coordinate: ``int`` for an integer, else the sympy string (e.g. ``"1/2"``)."""
    v = sp.sympify(v)
    return int(v) if v.is_Integer else str(v)


@dataclass(frozen=True)
class Type2Source:
    """The type-2 request a converted (type-1) CMF came from.

    :ivar family: ``"pFq"`` or ``"MeijerG"``.
    :ivar params: ``(p, q)`` for pFq, ``(m, n, p, q)`` for MeijerG.
    :ivar z: The type-2 CMF's ``z`` (the walked CMF has the adjoint ``z'``).
    """

    family: str
    params: Tuple[int, ...]
    z: sp.Expr

    @property
    def _pq(self) -> Tuple[int, int]:
        """``(p, q)``: the last two parameters of either family."""
        return self.params[-2], self.params[-1]

    def _map(self, z, start, direction):
        """Applies the family's adjoint map (:func:`pfq_adjoint` or :func:`meijer_g_adjoint`) to a ray."""
        p, q = self._pq
        fn = pfq_adjoint if self.family == "pFq" else meijer_g_adjoint
        return fn(p, q, z, start, direction)

    @property
    def adjoint_z(self) -> sp.Expr:
        """``z'`` of the walked (type-1) CMF."""
        p, q = self._pq
        return self._map(self.z, (0,) * (p + q), (0,) * (p + q))[0]

    def to_type1(self, start: Sequence, direction: Sequence) -> Tuple[Coords, Coords]:
        """Type-2 ray → the walked type-1 ray.

        :param start: Type-2 start point (CMF axis order).
        :param direction: Type-2 direction.
        :return: ``(start', direction')`` of the type-1 ray.
        """
        _, s, d = self._map(self.z, start, direction)
        return s, d

    def to_type2(self, start: Sequence, direction: Sequence) -> Tuple[Coords, Coords]:
        """Walked type-1 ray → the requested type-2 ray (the inverse; the map is an involution).

        :param start: Type-1 start point of the walked CMF.
        :param direction: Type-1 direction.
        :return: ``(start, direction)`` of the type-2 ray.
        """
        _, s, d = self._map(self.adjoint_z, start, direction)
        return s, d

    def cmf_label(self) -> str:
        """The type-2 CMF, e.g. ``"pFq(2, 1, -1/2)"``."""
        return f"{self.family}({', '.join(str(v) for v in self.params)}, {self.z})"

    def row_entry(self, start: Sequence, direction: Sequence) -> dict:
        """JSON-safe type-2 coordinates of a walked ray, stored in a row under ``"type2"``.

        :param start: Type-1 start point of the walked CMF.
        :param direction: Type-1 direction.
        :return: ``{"cmf": <type-2 CMF label>, "start_point": [...], "direction": [...]}``.
        """
        s, d = self.to_type2(start, direction)
        return {"cmf": self.cmf_label(), "start_point": [_jsonable(v) for v in s],
                "direction": [_jsonable(v) for v in d]}


# ---------------------------------------------------------------------------
# Formatter → CMFData
# ---------------------------------------------------------------------------

def _source_of(formatter) -> Type2Source:
    """
    The :class:`Type2Source` of a ``pFq`` / ``MeijerG`` formatter.
    :raises TypeError: For any other formatter (no conversion map).
    """
    from dreamer.loading.funcs.meijerG_fmt import MeijerG
    from dreamer.loading.funcs.pFq_fmt import pFq

    if isinstance(formatter, MeijerG):
        return Type2Source("MeijerG", (formatter.m, formatter.n, formatter.p, formatter.q), sp.sympify(formatter.z))
    if isinstance(formatter, pFq):
        return Type2Source("pFq", (formatter.p, formatter.q), sp.sympify(formatter.z))
    raise TypeError(f"no walk-type conversion for {type(formatter).__name__}")


def _drop_unwalkable_seeds(data, src: Type2Source, points, trajectories, new_points, new_trajectories, new_shifts,
                           new_shard_rays=None):
    """Check every converted seed that has a trajectory; report and drop the unwalkable ones.

    A seed whose type-1 walk would hit a pole or a singular step is not fatal: it is
    reported with a warning event (``type2_seed_unwalkable``: screen + run monitor) and
    removed, and the run continues with the other seeds and shards of the CMF.  If the
    CMF is ``only_selected`` (only the given seeds are searched), the run stops instead,
    before any search (R65).  Selected points are offsets from the shift, so the walk is
    checked from ``point + shift``.  Seeds without a trajectory are kept unchecked.

    :param data: The converted ``CMFData`` (adjoint CMF).
    :param src: The type-2 source, for labels in the events.
    :param points: The type-2 start points (for the events).
    :param trajectories: The type-2 trajectories (for the events).
    :param new_points: The converted (type-1) start points, offsets from ``new_shifts``.
    :param new_trajectories: The converted trajectories (``None`` entries = no trajectory).
    :param new_shifts: The converted shifts.
    :param new_shard_rays: The converted shard rays, kept aligned with the seeds; ``None`` = not given.
    :return: ``data`` with the walkable seeds only.
    :raises SelectedSeedError: When a seed is unwalkable and the CMF is ``only_selected``.
    """
    from dreamer.utils.logger import Logger
    from dreamer.utils.walk_start import ONLY_SELECTED_HINT, SelectedSeedError

    keep_points, keep_trajectories, keep_rays = [], [], []
    rays = new_shard_rays if new_shard_rays is not None else [None] * len(new_points)
    for pt2, t2, pt1, t1, ray in zip(points, trajectories, new_points, new_trajectories, rays):
        if t1 is not None:
            absolute = tuple(v + sh for v, sh in zip(pt1, new_shifts))
            try:
                check_type1_walkable(data.cmf, absolute, t1,
                                     context=f"type-2 seed {tuple(pt2)} / {tuple(t2)} of {src.cmf_label()}")
            except WalkTypeConversionError as err:
                if data.only_selected:
                    Logger.event("type2_seed_unwalkable", str(err), level=Logger.Levels.warning, cmf=src.cmf_label(),
                                 type2_start=[_jsonable(v) for v in pt2], type2_direction=[_jsonable(v) for v in t2])
                    raise SelectedSeedError(f"{err}\n{ONLY_SELECTED_HINT}") from err
                Logger.event(
                    "type2_seed_unwalkable", f"{err} This seed is skipped; the run continues without it.",
                    level=Logger.Levels.warning, cmf=src.cmf_label(),
                    type2_start=[_jsonable(v) for v in pt2], type2_direction=[_jsonable(v) for v in t2],
                    type1_start=[_jsonable(v) for v in absolute], type1_direction=[_jsonable(v) for v in t1],
                    bad_steps=err.bad_steps, singular=err.singular,
                )
                continue
        keep_points.append(pt1)
        keep_trajectories.append(t1)
        keep_rays.append(ray)
    return dataclasses.replace(data, selected_points=keep_points, selected_trajectories=keep_trajectories,
                               selected_shard_rays=keep_rays if new_shard_rays is not None else None)


def convert_type2_request(formatter):
    """``CMFData`` of the type-1 formal-adjoint CMF of a type-2 ``pFq`` / ``MeijerG`` formatter.

    Converts ``z``, the shifts (``s ↦ −s``: a start is an integer point plus the shift, and
    ``1 − x``, ``2 − y``, ``−b`` keep integer offsets integer), every selected start point,
    every selected trajectory, and every shard ray (R62; a direction, like a trajectory).  Each seed with a
    trajectory is checked with :func:`check_type1_walkable`; an unwalkable seed is reported (warning event) and
    skipped, it does not stop the run — unless the CMF is ``only_selected`` (:func:`_drop_unwalkable_seeds`).
    The result is walked as type 1 (``use_inv_t=True``), has the adjoint CMF's ``cmf_name`` (so it shares shards
    and stored rows with type-1 runs of that CMF), and carries a :class:`Type2Source` in ``type2_source``.

    :param formatter: A ``pFq`` or ``MeijerG`` formatter whose walk type resolves to 2.
    :raises TypeError: If the formatter is not a ``pFq`` or ``MeijerG``.
    :raises SelectedSeedError: If a seed is unwalkable and the CMF is ``only_selected``.
    :return: The converted ``CMFData`` (without unwalkable seeds).
    """
    from dreamer.loading.funcs.meijerG_fmt import MeijerG
    from dreamer.utils.logger import Logger

    src = _source_of(formatter)
    p, q = src._pq
    zero = (0,) * (p + q)

    shifts = formatter.shifts
    shift_values = list(shifts.values()) if hasattr(shifts, "values") else list(shifts)
    new_shifts = [-sp.sympify(s) for s in shift_values]

    points = formatter.selected_start_points
    trajectories = formatter.selected_trajectories
    shard_rays = getattr(formatter, "selected_shard_rays", None)
    new_points = None
    new_trajectories = None
    new_shard_rays = None
    if points:
        pairs = list(zip(points, trajectories if trajectories is not None else [None] * len(points)))
        new_points = [src.to_type1(pt, zero)[0] for pt, _ in pairs]
        if trajectories is not None:
            new_trajectories = [None if t is None else src.to_type1(zero, t)[1] for _, t in pairs]
        if shard_rays is not None:          # a direction, mapped like a trajectory (d' = −d), R62
            new_shard_rays = [None if r is None else src.to_type1(zero, r)[1] for r in shard_rays]

    common = dict(
        shifts=new_shifts, selected_start_points=new_points, only_selected=formatter.only_selected,
        use_inv_t=True, selected_trajectories=new_trajectories, selected_shard_rays=new_shard_rays,
    )
    if isinstance(formatter, MeijerG):
        adjoint = MeijerG(formatter.consts, formatter.m, formatter.n, formatter.p, formatter.q, src.adjoint_z,
                          **common)
    else:
        adjoint = type(formatter)(formatter.consts, formatter.p, formatter.q, src.adjoint_z, **common)
    data = adjoint.to_cmf()

    if new_points and new_trajectories:
        data = _drop_unwalkable_seeds(data, src, points, trajectories, new_points, new_trajectories, new_shifts,
                                      new_shard_rays)
        new_points = data.selected_points

    Logger(
        f"{src.cmf_label()} requested as walk type 2 → walked as type 1 on its formal adjoint "
        f"{type(formatter).__name__}(…, {src.adjoint_z}) ({adjoint.cmf_name}); seeds "
        f"{[tuple(x) for x in points or []]} → {[tuple(x) for x in new_points or []]}",
        Logger.Levels.info,
    ).log()
    return dataclasses.replace(data, type2_source=src)
