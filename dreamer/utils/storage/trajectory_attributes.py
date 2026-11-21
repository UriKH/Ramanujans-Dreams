from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache, cached_property
from typing import Dict, List, Optional, TYPE_CHECKING, Tuple

import sympy as sp
from sympy.abc import n

from LIReC.db.access import db
from dreamer.utils.constants import lirec_pslq_bound  # noqa: F401  (bounds LIReC's PSLQ)
from ramanujantools import LinearRecurrence, Matrix, Limit, linear_recurrence
from dreamer.utils.constants.high_precision import delta_from_error, high_precision, log_of_integer, resolved_error
from dreamer.utils.constants.constant import is_joint_value
from dreamer.utils.logger import Logger
from dreamer.utils.schemes.searchable import Searchable
from dreamer.configs import config

search_config = config.search
identification_config = config.identification

if TYPE_CHECKING:
    from dreamer.utils.storage.dtos import TrajectoryDTO


# ---------------------------------------------------------------------------
# Module-level helpers — stable IDs and position conversion
# ---------------------------------------------------------------------------

def _stable_id(*parts: str, length: int = 16) -> str:
    """SHA-256 of pipe-joined parts, truncated to ``length`` hex chars.

    Deterministic across runs and processes (unlike Python's built-in ``hash``).
    """
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:length]


def _mpc_to_sympy(value) -> sp.Expr:
    """Convert an ``mpmath`` real/complex number to a sympy expression.

    Real values (including ``mpf``) become a :class:`sympy.Float`; complex values
    become ``re + im*I``.  ``mpmath.inf`` maps to :data:`sympy.oo`.  Used to keep
    the coboundary eigenvalue path's return type identical to the symbolic
    ``Matrix.sorted_eigenvals`` it replaces.
    """
    import mpmath as mp

    if value == mp.inf:
        return sp.oo
    if value == -mp.inf:
        return -sp.oo
    im = mp.im(value)
    if im == 0:
        return sp.Float(str(mp.nstr(mp.re(value), 30)))
    return sp.Float(str(mp.nstr(mp.re(value), 30))) + sp.Float(str(mp.nstr(im, 30))) * sp.I


def _position_to_tuple(pos) -> tuple:
    """Convert a ramanujantools.Position (dict-like) to a plain tuple of
    JSON-serializable values.

    Integer coordinates become ``int``; non-integer coordinates (e.g. a
    ``sympy.Rational`` like ``7/2`` arising from a rational shift) become a
    ``str`` that round-trips cleanly through ``sympify``.  Using
    :func:`_pq_to_jsonsafe` here is important: ``int(sympy.Rational(7, 2))``
    returns ``3`` *without raising*, so a naive ``int()`` would silently
    truncate fractional start points to whole numbers.
    """
    return tuple(_pq_to_jsonsafe(v) for v in pos.values())


def _pq_to_jsonsafe(v) -> object:
    """Return ``v`` as ``int`` when it's an integer (sympy or Python),
    otherwise as ``str``.  p/q coefficients from LIReC are usually ints
    but can be ``sympy.Rational`` like ``1/2``; converting fractions to
    ``int`` would either truncate or raise — strings round-trip cleanly
    through ``sympify`` if needed downstream.
    """
    try:
        if getattr(v, "is_Integer", False) or isinstance(v, int):
            return int(v)
    except Exception:
        pass
    return str(v)


def _trajectory_norm(trajectory) -> float:
    """Euclidean norm of a ``Position`` (or any dict-like) used as a
    trajectory direction — mirrors ``np.linalg.norm`` over its values."""
    return math.sqrt(sum(float(v) ** 2 for v in trajectory.values()))


def _serialize_encoding(shard) -> str:
    """Canonical string form of the shard's ±1 sign vector.

    The extractor produces hyperplanes in a canonical sorted order, so
    ``shard.encoding[i]`` unambiguously refers to ``cmf.hyperplanes[i]``.
    Joining the ±1 values with commas gives a deterministic, compact
    label suitable for hashing into ``shard_id`` / ``trajectory_id``.
    Whole-space shards (no encoding) produce a fixed placeholder.
    """
    encoding = getattr(shard, "encoding", None)
    if not encoding:
        return "whole_space"
    return ",".join(str(int(s)) for s in encoding)


def derive_cmf_and_shard_ids(shard) -> tuple[str, str, str]:
    """Return ``(cmf_id, shard_id, shard_encoding_str)`` for *shard*.

    * ``cmf_id`` — the CMF name (unique per CMF in the current system).
    * ``shard_id`` — structural id ``"{cmf_id}__{encoding_hash}"`` where
      ``encoding_hash`` is a stable SHA-256 truncation of
      ``(cmf_id, shard_encoding_str)``.  Embedding the cmf_id literally
      makes shard ids self-describing — any record's shard id discloses
      its parent CMF without a separate lookup, and the filenames written
      by the pipeline can simply be ``{shard_id}.jsonl``.
    * ``shard_encoding_str`` — canonical ±1 sign vector string (see
      :func:`_serialize_encoding`).  Also used as part of trajectory ids
      so the two levels stay consistent.
    """
    cmf_id = shard.cmf_name
    shard_encoding_str = _serialize_encoding(shard)
    encoding_hash = _stable_id(cmf_id, shard_encoding_str)
    shard_id = f"{cmf_id}__{encoding_hash}"
    return cmf_id, shard_id, shard_encoding_str


def walk_depth_for(cmf, direction) -> int:
    """Walk depth a trajectory in *direction* through *cmf* will use.

    Mirrors the default depth resolution inside
    :meth:`TrajectoryAttributesHandler.from_cmf` —
    ``search.DEPTH_FROM_TRAJECTORY_LEN(||direction||, cmf.dim())`` — so callers
    can predict the depth of a (not-yet-built) trajectory cheaply (no walk).
    Used by :func:`tier1_config_fingerprint` to detect when a re-run requests a
    different (e.g. deeper) walk than a cached record was computed with.
    """
    return int(search_config.DEPTH_FROM_TRAJECTORY_LEN(_trajectory_norm(direction), cmf.dim()))


def tier1_config_fingerprint(walk_depth: int) -> str:
    """Stable fingerprint of the config knobs that influence Tier-1 values.

    Two trajectory computations with the same ``trajectory_id`` are
    interchangeable **only** when every configuration input that feeds the
    Tier-1 attributes (``delta``, ``identified``, ``limit``, ``p``/``q``) is
    unchanged.  When any of them differs, a cached record is stale and must be
    recomputed — this is what lets a later run with, e.g., a deeper walk
    (``DEPTH_FROM_TRAJECTORY_LEN``) or a different walk style
    (``DEFAULT_USES_INV_T``) override previously stored values instead of
    silently reusing them.

    The inputs, and the attributes they affect:

    * ``walk_depth`` — the per-trajectory walk depth (passed in; derived from
      ``DEPTH_FROM_TRAJECTORY_LEN`` and the trajectory length).  Affects every
      walk-derived value: ``limit``, ``delta``, ``p``/``q``.
    * ``DEFAULT_USES_INV_T`` (walk type 1 vs 2) — changes the walked matrix, so
      affects all of the above.
    * ``DEPTH_CONVERGENCE_THRESHOLD``, ``LIMIT_DIFF_ERROR_BOUND`` — the
      convergence sanity check inside ``delta``.
    * ``MIN_ESTIMATE_DENOMINATOR`` — the denominator floor in ``delta_sequence``.
    * ``CACHE_ACCEPTANCE_THRESHOLD``, ``IDENTIFY_CHECK_THRESHOLD`` — the LIReC
      identification / cache-acceptance tolerances (``identified``, ``p``/``q``).
    * ``CONSTANT_NO_DIGITS_HIGH_RES`` / ``CONSTANT_NO_DIGITS_LOW_RES`` — the
      precision the target constant is evaluated at for identification and δ.
    * ``MAX_CONSTANT_RESOLUTION`` — the cap of δ's precision escalation (raising
      it can turn a ``-inf`` δ finite).  Added 2026-10-10; flagged by the
      dependency test.

    Deliberately **excluded**: ``IDENTIFY_DEPTH``.  It only changes *where* the
    (depth-independent) p/q relation is identified, with a fallback to the full
    depth on failure, so it never changes the stored Tier-1 values — including it
    would spuriously invalidate every cached record.

    :param walk_depth: The walk depth used (or to be used) for this trajectory.
    :return: A 16-hex-char stable fingerprint string.
    """
    # Delegates to the per-attribute fingerprint machinery: the Tier-1 core is
    # the "tier1" group of attribute_fingerprints.ATTRIBUTE_META (its knobs are
    # checked against the code by tests/test_attribute_fingerprints.py).
    from dreamer.utils.storage.attribute_fingerprints import tier1_fingerprint
    return tier1_fingerprint(walk_depth)


def derive_trajectory_id(
    shard_id: str,
    cmf_name: str,
    shard_encoding_str: str,
    start_tuple,
    direction_tuple,
) -> str:
    """Return a structural trajectory id ``"{shard_id}__{traj_hash}"``.

    The trailing ``traj_hash`` is a stable SHA-256 truncation of
    ``(cmf_name, shard_encoding_str, start, direction)`` — the same data
    that previously formed the entire id, just hashed onto the back of
    the shard id so the result is self-describing (you can recover the
    cmf and shard by rsplitting on ``"__"``).
    """
    traj_hash = _stable_id(
        cmf_name, shard_encoding_str, str(start_tuple), str(direction_tuple),
    )
    return f"{shard_id}__{traj_hash}"


# ---------------------------------------------------------------------------
# DTO factory
# ---------------------------------------------------------------------------

def computed_fingerprints(values: dict, walk_depth: Optional[int]) -> Dict[str, str]:
    """Fingerprints for the attributes present in a computed *values* dict.

    ``<name>_error`` entries are fingerprinted as ``<name>`` (an error under the
    same inputs is a final outcome, not a reason to retry).

    :param values: ``{attr or attr_error: value}`` as returned by
        :func:`compute_attributes`.
    :param walk_depth: The trajectory's walk depth.
    :return: ``{attr: fingerprint}``.
    """
    from dreamer.utils.storage.attribute_fingerprints import attribute_fingerprint
    names = {k[: -len("_error")] if k.endswith("_error") else k for k in values if k != "fingerprints"}
    return {n: attribute_fingerprint(n, walk_depth) for n in sorted(names)}


def attributes_patch(
    handler: "TrajectoryAttributesHandler",
    constant,
    record: dict,
    specs,
    *,
    context: Optional[dict] = None,
) -> dict:
    """Compute *specs* for a stored row, reusing its Tier-1 values (no LIReC).

    The handler (built from the CMF at the row's ``walk_depth``) is seeded with
    the row's δ / identified / p,q / projection column inside the constant's
    scope, so only what the requested attributes genuinely need is computed.

    :param handler: Handler for the row's trajectory (``from_cmf`` at the stored depth).
    :param constant: :class:`Constant` (or sympy expression) of the row.
    :param record: The stored flat row (must carry the Tier-1 fields).
    :param specs: Attribute specs (names or ``(name, predicate)``) to compute.
    :param context: Optional predicate context (shard-level gates).
    :return: Flat patch ``{trajectory_id, constant, <attrs...>, fingerprints}``;
        attributes gated off by their predicate are absent.
    """
    from dreamer.utils.constants.constant import Constant as _Constant
    c_sympy = constant.value_sympy if isinstance(constant, _Constant) else constant
    *_, values = handler.compute_for_constant(
        c_sympy, sync_attributes=tuple(specs), seed=record, context=context,
    )
    patch = {"trajectory_id": record.get("trajectory_id"), "constant": record.get("constant")}
    patch.update(values)
    if values:
        patch["fingerprints"] = computed_fingerprints(values, handler.walk_depth())
    return patch


def preferred_row(dtos):
    """
    The row that represents an evaluated direction in search: the original row unless only a shifted-start row
    (item 8, :func:`build_trajectory_dtos`) is identified — the shifted start lies on the same ray, so its δ scores
    the direction.
    :param dtos: Rows of one (trajectory, constant), original first.
    :return: The chosen row.
    """
    if dtos and not dtos[0].identified:
        for d in dtos[1:]:
            if d.identified:
                return d
    return dtos[0]


@lru_cache(maxsize=1)
def _code_version_cached() -> tuple:
    from dreamer.utils.run_environment import code_version, package_versions
    info = dict(code_version())
    info = {k: info.get(k) for k in ("commit", "dirty") if k in info}
    rt = package_versions().get("ramanujantools")
    if rt is not None:
        info["ramanujantools"] = rt
    return tuple(sorted(info.items()))


def result_code_version() -> dict:
    """Code version stored with every result row: RD git commit + dirty flag, ramanujantools version.

    Read once per process (git is not called per row).  Fields that cannot be read are left out.
    :return: ``{"commit", "dirty", "ramanujantools"}`` (subset).
    """
    return dict(_code_version_cached())


def build_trajectory_dtos(
    handler: "TrajectoryAttributesHandler",
    *,
    cmf_id: str,
    shard_id: str,
    cmf_name: str,
    shard_encoding_str: str,
    start,
    direction,
    constants=None,
    compute_recurrence: bool = False,
    extra_metrics: tuple = (),
) -> "List[TrajectoryDTO]":
    """Build **one** flat :class:`TrajectoryDTO` **per constant** from a handler.

    The unit of a result is a ``(trajectory, constant)`` pair (almost every
    attribute is constant-dependent through identification), so this returns a
    *list* — one row per constant in *constants*.  The trajectory-matrix walk is
    computed **once** and shared across the constants via
    :meth:`TrajectoryAttributesHandler.compute_for_constant` (constant swap, no
    re-walk); the constant-independent columns (start/direction/walk metadata,
    recurrence) are duplicated onto each row.

    Each row's ``delta`` / ``identified`` / ``p_vector`` / ``q_vector`` are the
    Tier-1 scalars for that constant.  The **active optimisation objective**
    (``system.OPTIMIZATION_OBJECTIVE``), when it is not a Tier-1 field like δ, is
    computed synchronously for that constant and stored under its own name in the
    flat ``extra`` (so analysis ranking — which computes no Tier-2 — has it too,
    under the same key Tier-2 would use).

    :param constants: Iterable of :class:`Constant` objects (preferred) or sympy
        expressions.  ``None`` falls back to ``handler.constant()``.
    :param compute_recurrence: Also populate ``recurrence_relation`` / order
        (constant-independent; computed once, duplicated on each row).
    :param extra_metrics: Additional registry attribute names to compute
        synchronously into each row's ``extra`` (per constant).
    :return: One :class:`TrajectoryDTO` per constant, in *constants* order.
    """
    from dreamer.utils.storage.dtos import TrajectoryDTO  # lazy import avoids circular dep
    from dreamer.utils.constants.constant import Constant as _Constant  # local import avoids circular
    from dreamer.utils.storage.optimization_objectives import objective_metric_attribute

    start_t = _position_to_tuple(start)
    dir_t = _position_to_tuple(direction)
    trajectory_id = derive_trajectory_id(
        shard_id, cmf_name, shard_encoding_str, start_t, dir_t,
    )

    if constants is None:
        c_expr = handler.constant()
        constants_list = [c_expr] if c_expr is not None else []
    else:
        constants_list = list(constants)

    # Which registry attributes to compute synchronously into each per-constant
    # row: the active objective (when it is stored as an ``extra`` metric rather
    # than a core field like δ) plus any explicitly-requested extras.
    sync_attrs: list = list(extra_metrics)
    obj_attr = objective_metric_attribute(config.system.OPTIMIZATION_OBJECTIVE)
    if obj_attr is not None and obj_attr not in sync_attrs:
        sync_attrs.append(obj_attr)

    # Recurrence is constant-independent — compute it once, duplicate on each row.
    recurrence_relation = handler.formula_str() if compute_recurrence else None
    recurrence_order = handler.order() if compute_recurrence else None

    walk_type = int(handler.walk_type())
    walk_depth = int(handler.walk_depth())
    fingerprint = tier1_config_fingerprint(handler.walk_depth())

    dtos: List[TrajectoryDTO] = []
    for c in constants_list:
        if isinstance(c, _Constant):
            c_name = c.name
            c_sympy = c.value_sympy
        else:
            c_name = str(c)   # backward-compat: raw sympy expression
            c_sympy = c

        row_attrs = tuple(sync_attrs)
        if is_joint_value(c_sympy):
            # A joint row must carry its frozen forms (reproducibility) and its
            # joint δ, whatever the active objective.
            row_attrs += tuple(a for a in ("joint_forms", "joint_delta") if a not in row_attrs)
        info: dict = {}
        delta, p, q, ided, extra = handler.compute_for_constant(
            c_sympy, sync_attributes=row_attrs, info=info,
        )
        if extra:
            extra["fingerprints"] = computed_fingerprints(extra, walk_depth)

        dtos.append(TrajectoryDTO(
            trajectory_id=trajectory_id,
            cmf_id=cmf_id,
            shard_id=shard_id,
            constant=c_name,
            start_point=start_t,
            direction=dir_t,
            identified=bool(ided),
            delta=float(delta),
            p_vector=tuple(_pq_to_jsonsafe(x) for x in p) if p else None,
            q_vector=tuple(_pq_to_jsonsafe(x) for x in q) if q else None,
            walk_type=walk_type,
            walk_depth=walk_depth,
            config_fingerprint=fingerprint,
            projection_column=handler.projection_column(),
            recurrence_relation=recurrence_relation,
            recurrence_order=recurrence_order,
            identify_reason=info.get("identify_reason"),
            delta_depth=info.get("delta_depth"),
            identify_digits=info.get("identify_digits"),
            identify_excess=info.get("identify_excess"),
            code_version=result_code_version(),
            identify_note=info.get("identify_note"),
            extra=extra,
        ))
        shifted = info.get("shifted_handler")
        if shifted is not None:
            # Item 8: the start shifted one step identified — its own row (own trajectory id), with the original
            # start point kept so the row can be traced back.
            s_start = _position_to_tuple(shifted._start_point)
            s_info: dict = {}
            s_delta, s_p, s_q, s_ided, s_extra = shifted.compute_for_constant(
                c_sympy, sync_attributes=row_attrs, info=s_info)
            if s_extra:
                s_extra["fingerprints"] = computed_fingerprints(s_extra, int(shifted.walk_depth()))
            dtos.append(TrajectoryDTO(
                trajectory_id=derive_trajectory_id(shard_id, cmf_name, shard_encoding_str, s_start, dir_t),
                cmf_id=cmf_id, shard_id=shard_id, constant=c_name, start_point=s_start, direction=dir_t,
                identified=bool(s_ided), delta=float(s_delta),
                p_vector=tuple(_pq_to_jsonsafe(x) for x in s_p) if s_p else None,
                q_vector=tuple(_pq_to_jsonsafe(x) for x in s_q) if s_q else None,
                walk_type=walk_type, walk_depth=int(shifted.walk_depth()),
                config_fingerprint=tier1_config_fingerprint(shifted.walk_depth()),
                projection_column=shifted.projection_column(),
                identify_reason=s_info.get("identify_reason"), delta_depth=s_info.get("delta_depth"),
                identify_digits=s_info.get("identify_digits"), identify_excess=s_info.get("identify_excess"),
                code_version=result_code_version(),
                identify_note=f"start shifted one step from {start_t} (vanishing column entry there)",
                original_start_point=start_t,
                extra=s_extra,
            ))
    return dtos


#: Cache-key prefixes whose values depend **only** on the trajectory matrix
#: (constant-independent) and may therefore be preserved across the constant
#: swaps inside :meth:`TrajectoryAttributesHandler.compute_for_constant`.
#: Every other cached attribute is treated as constant-dependent and cleared on
#: a constant swap.  Being conservative here is a correctness requirement: an
#: attribute wrongly listed as independent would leak one constant's value into
#: the next.  The listed spectral / structural attributes derive purely from
#: ``trajectory_matrix_typed`` (no p/q, no target constant), so they are safe to
#: keep — which spares the (expensive) eigenvalue recompute per constant.
_CONST_INDEPENDENT_CACHE_KEYS: tuple = (
    "sorted_eigenvalues", "eigenvalue_errors", "spectral_gap", "coboundary_rank",
    "linear_recurrence", "companion", "order", "relation", "coeff_degrees",
    "recurrence_coeffs", "formula_str", "asymptotics",
)


class TrajectoryAttributesHandler:
    """
    Lazy-computed container for a recurrence relation extracted from a
    CMF trajectory matrix.

    Nothing is computed at __init__. Each method computes on first call
    and caches the result.
    """

    # ------------------------------------------------------------------
    #  Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        traj_matrix: Matrix,
        constant: Optional[sp.Expr] = None,
        walk_depth: int = 1500,
        walk_type: Optional[int] = None,
        searchable: Optional[Searchable] = None,
        cmf=None,
        trajectory=None,
        start_point=None,
    ):
        """
        Parameters
        ----------
        traj_matrix : ramanujantools.Matrix
            Symbolic d×d trajectory matrix M(n); free parameters (e.g. ``z``)
            must already be substituted for numeric computation.
        constant : sympy.Expr, optional
            The target constant this trajectory approximates (e.g. ``sp.pi``).
            Required for Tier-1 attributes (``delta``, ``limit``, p/q vectors);
            may be ``None`` in worker contexts that only need Tier-2/3 attrs.
        walk_depth : int
            Default number of recurrence steps for walks.
        walk_type : int, optional
            ``1`` → walk uses ``M.inv().T`` (the dual recurrence);
            ``2`` → walk uses ``M`` directly.
            When omitted, resolved from ``search.DEFAULT_USES_INV_T``
            (``True`` → 1, ``False`` → 2).
        searchable : Searchable, optional
            The ``Searchable`` (typically the ``Shard``) this trajectory was
            sampled from.  When provided, its ``cache`` is consulted/updated
            for p/q vectors so repeated identification calls are avoided.
        cmf : optional
            The originating CMF.  Stored only to enable the fast coboundary
            eigenvalue path for ``pFq`` CMFs (see :meth:`sorted_eigenvalues`).
            ``None`` when the handler is built directly from a matrix.
        trajectory, start_point : ramanujantools.Position, optional
            The trajectory direction and start point the matrix was walked
            from.  Required (together with ``cmf``) for the coboundary path.
        """
        self._traj = traj_matrix
        self._cmf = cmf
        self._trajectory = trajectory
        self._start_point = start_point
        self._constant = constant
        self._depth = walk_depth
        self._cache: dict = {}
        if walk_type is None:
            walk_type = 1 if search_config.DEFAULT_USES_INV_T else 2
        self._walk_type = walk_type
        self._searchable = searchable
        self._utility_cache: dict = {}  # separate cache for non-core attributes like p/q vectors
        # Per-instance constant resolution state — avoids the class-level shared-state
        # bug where one trajectory's precision escalation would pollute all subsequent ones.
        self._constant_resolution: int = search_config.CONSTANT_NO_DIGITS_HIGH_RES
        self._high_res_constant: Optional[sp.Expr] = None
        # The walk-matrix column index chosen for p/q projection.  Selected once
        # (during identification) from the first normalisable column and then reused
        # by *every* projection — both the manual delta path and the ``Limit``-based
        # path (``final_projection``) — so they always agree on which column they read.
        # ``None`` until a column has been selected; geometry-only, so it persists
        # across constants (``compute_for_constant`` does not reset it).
        self._projection_column: Optional[int] = None
        # Raw walk products W(d) = M(0)·M(1)···M(d-1) by depth d (exact FLINT
        # matrices; see "Walk checkpoints").  ``_rt_checkpoints`` holds the
        # sympy conversions actually requested.
        self._checkpoints: dict = {}
        self._rt_checkpoints: dict = {}

    @classmethod
    def from_cmf(
        cls,
        cmf,
        trajectory,
        start_point,
        constant: Optional[sp.Expr] = None,
        walk_depth: Optional[int] = None,
        walk_type: Optional[int] = None,
        searchable: Optional[Searchable] = None,
    ) -> "TrajectoryAttributesHandler":
        """Build a handler by computing ``cmf.trajectory_matrix(trajectory, start_point)``.

        ``walk_depth`` defaults to ``search.DEPTH_FROM_TRAJECTORY_LEN(||traj||, cmf.dim())``
        — the same per-trajectory depth ``Searchable.calc_delta`` uses.
        See ``__init__`` for ``constant``, ``walk_type``, ``searchable``.
        """
        tmat = cmf.trajectory_matrix(trajectory, start_point)
        # sp.cancel() intentionally NOT called here: the walk (numerical mpmath) and
        # LIReC identification (numerical p/q) work correctly on the unsimplified form.
        # Simplification is done lazily inside linear_recurrence() — only when symbolic
        # Tier-2 attributes (eigenvalues, kamidelta, …) are actually requested.
        if walk_depth is None:
            walk_depth = search_config.DEPTH_FROM_TRAJECTORY_LEN(
                _trajectory_norm(trajectory), cmf.dim(),
            )
        return cls(
            tmat, constant, walk_depth, walk_type, searchable,
            cmf=cmf, trajectory=trajectory, start_point=start_point,
        )

    # ------------------------------------------------------------------
    #  Cache helpers
    # ------------------------------------------------------------------

    def __get(self, key: str, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def __get_utility(self, key: str, fn):
        if key not in self._utility_cache:
            self._utility_cache[key] = fn()
        return self._utility_cache[key]

    def clear_cache(self):
        """Drop all cached core (Tier-1/2) attribute results."""
        self._cache.clear()

    def clear_utility_cache(self):
        """Drop all cached utility results (walks, p/q vectors)."""
        self._utility_cache.clear()
        self.release_walks()

    # ------------------------------------------------------------------
    #  Walk checkpoints
    # ------------------------------------------------------------------
    #
    # Every walk-based value reads raw products W(d) = M(0)···M(d-1) at a few
    # depths: identification at min(IDENTIFY_DEPTH, D); the convergence check
    # at round(c·D) and round(c·D) - 1 for c in DEPTH_CONVERGENCE_THRESHOLD; δ
    # at D.  Instead of one independent walk per request (2-3 full walks per
    # trajectory before), W(d) is stored per depth and a later depth continues
    # from the deepest stored one: W(d) = W(c) · M(c)···M(d-1) — exact rational
    # arithmetic, so the result equals a walk from 0.
    #
    # A walk also records, for free, every Tier-1 depth that lies on its way
    # (no extra steps, only a matrix copy each), so the convergence check after
    # a depth-D identification needs no walk at all.  An unidentified
    # trajectory walks exactly the identification depth, as before.

    def _tier1_walk_depths(self) -> set:
        """Depths the Tier-1 computation reads W at (see section comment)."""
        depth = int(self._depth)
        id_depth = min(int(search_config.IDENTIFY_DEPTH), depth)
        # the identification depth's digits probe (low-precision LIReC retry)
        depths = {depth, id_depth, self._digits_probe_depth(id_depth)}
        for coef in search_config.DEPTH_CONVERGENCE_THRESHOLD:
            d = round(coef * depth)
            depths.update((d, max(d - 1, 0)))
        return depths

    def _numeric_walk_possible(self) -> bool:
        return self._traj._is_numeric_walk({n: 1}, {n: 0})

    def _extend_checkpoints(self, targets: list) -> None:
        """Make W(d) available for every depth in *targets* (sorted, >= 0)."""
        from ramanujantools import Position
        from ramanujantools.flint_core import NumericMatrix

        if not self._numeric_walk_possible():
            # Symbolic leftovers (not expected for CMF trajectories): one plain
            # walk from 0, no continuation.
            missing = [d for d in targets if d not in self._rt_checkpoints]
            if missing:
                for d, w in zip(missing, self._traj.walk({n: 1}, missing, {n: 0})):
                    self._rt_checkpoints[d] = w
            return
        missing = [d for d in targets if d not in self._checkpoints]
        if not missing:
            return
        if 0 in missing:
            self._checkpoints[0] = NumericMatrix.eye(self._traj.rows)
            missing.remove(0)
            if not missing:
                return
        lo, hi = missing[0], missing[-1]
        base = max((c for c in self._checkpoints if c <= lo), default=0)
        free = {d for d in self._tier1_walk_depths() if base < d <= hi}
        depths = sorted((set(missing) | free) - set(self._checkpoints))
        segment = NumericMatrix.walk(
            self._traj, Position({n: 1}), [d - base for d in depths], Position({n: base}),
        )
        prefix = self._checkpoints.get(base)
        for d, w in zip(depths, segment):
            self._checkpoints[d] = w if prefix is None else prefix * w

    def _raw_walks(self, depths) -> dict:
        """``{d: W(d)}`` (sympy ``Matrix``, before any ``inv().T``) for *depths*.

        Raises whatever the walk raises (e.g. ``ZeroDivisionError`` at a
        singular step); callers handle it as before.
        """
        wanted = sorted({int(d) for d in depths})
        self._extend_checkpoints(wanted)
        out = {}
        for d in wanted:
            if d not in self._rt_checkpoints:
                self._rt_checkpoints[d] = self._checkpoints[d].to_rt()
            out[d] = self._rt_checkpoints[d]
        return out

    def release_walks(self) -> None:
        """Drop every stored walk product and walk-derived cache entry.

        Computed attribute values (δ, p/q, eigenvalues, …) are kept; anything
        that needs a walk again recomputes it.  Call when the handler outlives
        the computation (e.g. kept in an LRU) — walk products of long
        trajectories are megabytes each.
        """
        self._checkpoints.clear()
        self._rt_checkpoints.clear()
        for key in [k for k in self._utility_cache if k.startswith(("walked_", "effective_walk_"))]:
            del self._utility_cache[key]
        pq = self._utility_cache.get("pq_vector")
        if pq is not None and pq[1] is not None:
            self._utility_cache["pq_vector"] = (pq[0], None)   # drop the walk column

    def _trajectory_repr(self) -> str:
        """Human-readable ``start`` / ``direction`` for diagnostic logs.

        Every failure/skip log in this handler appends this so a problematic
        trajectory can be reproduced from the logs.  Falls back to the matrix
        shape when the handler was built directly from a matrix (no CMF /
        trajectory retained).
        """
        if self._start_point is not None and self._trajectory is not None:
            return f"[start={self._start_point}, direction={self._trajectory}]"
        return f"[matrix-only handler, shape={self._traj.shape}]"

    def computed_attributes(self) -> list:
        """:return: Names of the core attributes computed and cached so far."""
        return list(self._cache.keys())

    # ==================================================================
    #  TRAJECTORY MATRIX
    # ==================================================================

    @cached_property
    def trajectory_matrix(self) -> Matrix:
        """Raw d×d symbolic trajectory matrix M(n)."""
        return self._traj

    @cached_property
    def trajectory_matrix_typed(self) -> Matrix:
        """The trajectory matrix used by recurrence-level attributes.

        For ``walk_type == 1`` this is ``M.inv().T`` (the dual recurrence);
        for ``walk_type == 2`` it is ``M`` itself.  Recurrence-level attributes
        (linear_recurrence, companion, eigenvalues, gcd_slope) operate on this.

        IMPORTANT: this must **not** mutate ``self._traj``.  ``trajectory_matrix``
        (raw ``M``) and the walked/limit paths read ``self._traj`` directly and
        rely on it staying raw; an earlier version reassigned
        ``self._traj = self._traj.inv().T`` here, which — depending on which
        attribute was computed first — could double-apply the transform or feed
        an already-inverted matrix into the walk.  Computing the transform into a
        separate cached value avoids that order-dependent corruption.
        """
        if self.walk_type() == 1:
            return self._traj.inv().T
        return self._traj

    def traj_size(self) -> int:
        """Dimension d of the trajectory matrix."""
        return self._traj.shape[0]

    def _walked_matrix(self, depth: int) -> Optional[Matrix]:
        """Walk M to ``depth``, then apply ``inv().T`` when ``walk_type==1``.

        Returns ``None`` when the walk fails (e.g. ZeroDivisionError on a
        degenerate trajectory, or singular product when inv() is needed) —
        matches the broad ``try/except`` in :meth:`Searchable.calc_delta`.
        Downstream methods propagate the ``None`` to skip the trajectory.
        Cached per depth.
        """
        def compute():
            try:
                walked = self._raw_walks([depth])[depth]
                if self.walk_type() == 2:
                    return walked
                numeric = self._checkpoints.get(depth)
                if numeric is not None:
                    # Exact FLINT inverse transpose (fmpq), then one conversion — sympy's inverse of the huge
                    # rational product cost more than the walk itself.
                    from ramanujantools.flint_core import NumericMatrix
                    return NumericMatrix(numeric.inv().transpose()).to_rt()
                return walked.inv().T
            except Exception as e:
                Logger(
                    f'Walk failed at depth {depth}: {e} {self._trajectory_repr()}',
                    Logger.Levels.warning,
                ).log()
                return None
        return self.__get_utility(f"walked_{depth}", compute)

    def _initial_values(self) -> Optional[Matrix]:
        """The ``[[p], [q]]`` initial-values matrix for the ``Limit`` machinery.

        Returns a ``2×d`` matrix whose rows are the identified p/q projection
        vectors, or ``None`` when the trajectory is **not identified** (no p/q).
        Returning ``None`` is the signal that nothing should be computed for this
        trajectory — every ``Limit``-based caller (:meth:`_limits`,
        :meth:`gcd_slope`) treats ``None`` as "skip".  This replaces an earlier
        version that built ``Matrix([None, None])`` (a degenerate ``2×1`` matrix),
        which produced the ``Matrix size mismatch: (1, 1) * (2, 2)`` errors when
        fed to ``Matrix.limit`` as ``initial_values``.
        """
        vectors, _ = self._pq_vector()
        if vectors is None:
            return None
        p, q = vectors
        return Matrix([list(p), list(q)])

    # ==================================================================
    #  LINEAR RECURRENCE  (the core object from ramanujantools)
    # ==================================================================

    def linear_recurrence(self) -> LinearRecurrence:
        """
        The LinearRecurrence object built from the trajectory matrix.

        This is the central object. It wraps the trajectory matrix by:
        1. Calling as_companion() to get the companion matrix
        2. Reading the last column (reversed) to get the relation coefficients
        3. Storing as relation = [a_0(n), a_1(n), ..., a_d(n)]
           where Σ a_i(n) · f(n-i) = 0

        All downstream attributes (recurrence_matrix, kamidelta, asymptotics)
        are methods on this object.
        """
        def _build():
            # sp.cancel() commented out: LinearRecurrence extracts recurrence
            # coefficients correctly from the unsimplified symbolic matrix.
            # Re-enable here if symbolic simplification is needed for Tier-2 attributes.
            # if hasattr(tmat, 'applyfunc'):
            #     tmat = tmat.applyfunc(sp.cancel)
            # elif hasattr(tmat, 'matrix'):
            #     tmat.matrix = tmat.matrix.applyfunc(sp.cancel)
            return LinearRecurrence(self.trajectory_matrix_typed)
        return self.__get("linear_recurrence", _build)

    # ==================================================================
    #  COMPANION MATRIX
    # ==================================================================

    def companion(self) -> Matrix:
        """
        The companion (recurrence) matrix.

        Structure for d=2:
            [[0, c_2(n)],    ← right column: coeff of f(n-2)
             [1, c_1(n)]]    ← right column: coeff of f(n-1)

        All recurrence coefficients live in the LAST column.
        The 0s and 1s in the left columns are structural.
        """
        return self.__get("companion", lambda: self.trajectory_matrix_typed.as_companion())

    # ==================================================================
    #  RECURRENCE FORMULA ATTRIBUTES
    # ==================================================================

    def order(self) -> int:
        """
        Order d of the recurrence.
        d=2 → f(n) depends on f(n-1) and f(n-2).
        """
        return self.__get("order", lambda: self.linear_recurrence().order())

    def relation(self) -> list:
        """
        Raw recurrence relation [a_0(n), a_1(n), ..., a_d(n)].

        These define:  Σ a_i(n) · f(n-i) = 0
        i.e.:  a_0(n)·f(n) + a_1(n)·f(n-1) + ... + a_d(n)·f(n-d) = 0

        Rearranging: f(n) = -[a_1(n)·f(n-1) + ... + a_d(n)·f(n-d)] / a_0(n)
        """
        return self.__get("relation", lambda: self.linear_recurrence().relation)

    def recurrence_coeffs(self) -> list:
        """
        The 'friendly' coefficients [c_1(n), ..., c_d(n)] such that:
            f(n) = c_1(n)·f(n-1) + c_2(n)·f(n-2) + ... + c_d(n)·f(n-d)

        Derived from the last column of the companion matrix (bottom to top).
        """
        def compute():
            C = self.companion()
            d = self.order()
            return [sp.simplify(C[d - i, -1]) for i in range(1, d + 1)]
        return self.__get("recurrence_coeffs", compute)

    def coeff_degrees(self) -> list:
        """
        Polynomial degrees of the relation coefficients.
        Uses LinearRecurrence.degrees() which returns degrees of [a_0, ..., a_d].
        """
        return self.__get("coeff_degrees", lambda: self.linear_recurrence().degrees())

    def formula_str(self) -> str:
        """
        Human-readable recurrence formula.
        Uses LinearRecurrence.__str__() which gives: Σ a_i(n)·p(n-i) = 0
        """
        return self.__get("formula_str", lambda: str(self.linear_recurrence()))

    # ==================================================================
    #  EIGENVALUES
    # ==================================================================

    def sorted_eigenvalues(self) -> list:
        """
        Poincaré eigenvalues of the companion matrix, sorted by |λ| descending.
        Uses Matrix.sorted_eigenvals() which computes eigenvalues of the
        Poincaré characteristic polynomial (the asymptotic limit of the
        charpoly as n→∞).

        For a constant-coefficient recurrence, these are the actual
        characteristic roots. For polynomial coefficients, these are
        the leading-term roots that govern asymptotic growth.

        Fast path: when this handler originates from a ``pFq`` CMF (built via
        :meth:`from_cmf`), the eigenvalues are obtained through a diagonal
        coboundary transform (see :meth:`_pfq_coboundary_eigenvalues`), which
        is ~3x faster than the generic symbolic ``sorted_eigenvals`` at higher
        dimensions.  For every other CMF — or when the coboundary path fails —
        the generic implementation is used.
        """
        def compute() -> list:
            fast = self._pfq_coboundary_eigenvalues()
            if fast is not None:
                return fast
            return self.trajectory_matrix_typed.sorted_eigenvals()
        return self.__get("sorted_eigenvalues", compute)

    def _poincare_polynomial(self, force: bool = False):
        """Exact Poincaré polynomial of the walked step (``dreamer.utils.identification.eigen``), cached.

        Roots are the Poincaré eigenvalues of ``M`` (walk type 2) or of ``M^{-T}`` (walk type 1, reciprocal roots).
        Uses the specialised pFq path (degree-balanced / tropical limit, exact FLINT arithmetic); with ``force`` the
        generic exact path for any rational step matrix.

        :param force: Use the generic path for a non-pFq CMF.
        :return: ``fmpq_poly``, or None when not applicable (non-pFq without ``force``, or only the slow Newton path
            would apply to a large matrix).
        """
        key = "poincare_polynomial_forced" if force else "poincare_polynomial"

        def compute():
            from dreamer.utils.identification import eigen
            try:
                if self._cmf is not None and self._start_point is not None and self._trajectory is not None \
                        and type(self._cmf).__name__ == "pFq":
                    return eigen.poincare_polynomial(self._cmf, self._start_point, self._trajectory,
                                                     self.walk_type(), trajectory_matrix=self._traj)
                if force:
                    return eigen.poincare_polynomial_from_matrix(self._traj, self.walk_type())
            except Exception as exc:  # noqa: BLE001 — eigen data is an accelerator, never a requirement
                Logger(f"Exact Poincaré polynomial failed ({exc!r}). {self._trajectory_repr()}",
                       Logger.Levels.debug).log()
            return None
        return self.__get_utility(key, compute)

    def _eigen_info(self):
        """Exact eigen data for the identification pipeline, per ``identification.EIGEN`` ('auto' | 'off' | 'force').

        :return: :class:`~dreamer.utils.identification.pipeline.EigenInfo` or None.
        """
        mode = str(identification_config.EIGEN)
        if mode == "off":
            return None
        if mode not in ("auto", "force"):
            raise ValueError(f"identification.EIGEN must be 'auto', 'off' or 'force', got {mode!r}")
        P = self._poincare_polynomial(force=(mode == "force"))
        if P is None:
            return None
        from dreamer.utils.identification import eigen, pipeline as pl
        return pl.EigenInfo(top_tie=eigen.top_tie(P), unit_levels=tuple(eigen.digit_levels(P, 1)))

    def _pfq_coboundary_eigenvalues(self) -> Optional[list]:
        r"""Poincaré eigenvalues of a ``pFq`` trajectory from the exact Poincaré polynomial (certified FLINT roots).

        Replaces the earlier coboundary limit with ``sympy.limit`` + ``mpmath.polyroots``, which was wrong on
        directions with a zero component (case A: relative moduli 0.355 / 0.045 instead of 8/27 / 1/64) and failed on
        repeated or ± roots.  For ``walk_type == 1`` the roots are those of ``M^{-T}`` (reciprocals of ``M``'s), as
        the generic path.  Returns the eigenvalues as sympy numbers sorted by |λ| descending (with multiplicity), or
        ``None`` when not applicable, so the caller falls back.
        """
        P = self._poincare_polynomial()
        if P is None:
            return None
        try:
            import mpmath as mp
            from flint import ctx, fmpz_poly
            coeffs = [P[i] for i in range(P.degree() + 1)]
            den = 1
            for c in coeffs:
                den = den * int(c.q) // math.gcd(den, int(c.q))
            Pz = fmpz_poly([int(c.p) * (den // int(c.q)) for c in coeffs])
            old = ctx.prec
            ctx.prec = 200
            try:
                roots = Pz.complex_roots()
            finally:
                ctx.prec = old
            eigs = []
            with mp.workdps(55):
                for r, mult in roots:
                    re = mp.mpf(r.real.mid().str(55, radius=False))
                    im = mp.mpf(r.imag.mid().str(55, radius=False))
                    if re == 0 and im == 0:
                        continue                      # zero root: not a usable Poincaré eigenvalue
                    eigs.extend([_mpc_to_sympy(mp.mpc(re, im))] * int(mult))
            return sorted(eigs, key=lambda e: self._eigenvalue_norm(e), reverse=True)
        except Exception as exc:  # noqa: BLE001 — any failure → generic fallback
            Logger(f"Exact pFq eigenvalues failed ({exc!r}); falling back to sorted_eigenvals. "
                   f"{self._trajectory_repr()}", Logger.Levels.debug).log()
            return None

    @staticmethod
    def _eigenvalue_norm(e, dps: int = 100):
        r"""High-precision norm :math:`|\lambda|` of an eigenvalue, as a sympy ``Float``.

        Computes ``sp.Abs(e)`` **symbolically** first, then evaluates at *dps*
        digits.  This is essential for the small subdominant eigenvalue: a
        Poincaré eigenvalue of the form ``A - B·√k`` (huge rationals ``A``, ``B``
        with ``A ≈ B√k``) catastrophically cancels at the default 15-digit
        precision, and ``evalf(chop=True)`` would zero a legitimately tiny
        magnitude (e.g. ``9.6e-30``).  Working from the exact symbolic form with
        adaptive high precision and **no chop** preserves it; ``sp.Abs`` also
        collapses a real ``x + 0i`` to ``|x|`` without chopping.

        Returned as a high-precision sympy ``Float`` (not a Python ``float``) so
        downstream digit/error computations stay symbolic for maximum accuracy;
        callers convert to ``float`` only where a Python float is needed (sorting,
        dedup) or at the storage boundary.  Returns ``sp.oo`` for a non-finite
        eigenvalue so callers can apply a *true*-zero / finiteness filter.
        """
        try:
            return sp.Abs(e).evalf(dps)
        except (TypeError, ValueError):
            return sp.oo

    @staticmethod
    def _log10(x, dps: int = 50) -> float:
        r"""``log₁₀(x)`` of a positive (high-precision) value, returned as a float.

        Evaluated symbolically at *dps* digits then cast to ``float`` only at the
        end — there is no cancellation in a log of a single positive magnitude, so
        the float result is exact to double precision.
        """
        return float(sp.log(x, 10).evalf(dps))

    def _unique_eigenvalue_pairs(self) -> list:
        r"""All ordered tuples ``(λᵢ, λⱼ, |λᵢ|, |λⱼ|)`` with ``|λᵢ| > |λⱼ|``.

        Operates on the **actual (symbolic) eigenvalues** and takes their norms via
        :meth:`_eigenvalue_norm` (high precision, no chop), so a legitimately tiny
        subdominant eigenvalue is kept rather than rounded/chopped to zero.  Uses a
        **true-zero filter**: only exactly-zero (or non-finite) norms are dropped —
        a ``9.6e-30`` eigenvalue is a valid ``λⱼ``.  Deduplicates by *relative*
        magnitude so equal-|λ| multiplicities don't generate redundant pairs and
        equal-magnitude pairs (convergence rate 0) are excluded.

        The eigenvalues themselves are returned unevaluated (symbolic where the
        generic path produced radicals) so downstream consumers can re-evaluate at
        whatever precision they need; the norms are returned alongside so callers
        need not recompute them.
        """
        unique: list = []   # (eigenvalue, norm[high-precision sympy Float])
        seen: list = []     # float norms, for dedup / ordering only
        for e in self.sorted_eigenvalues():
            norm = self._eigenvalue_norm(e)
            nf = float(norm)
            if not math.isfinite(nf) or nf == 0.0:   # true-zero / finiteness filter
                continue
            if not any(abs(nf - s) <= 1e-12 * max(1.0, nf) for s in seen):
                unique.append((e, norm))
                seen.append(nf)
        pairs = []
        for i, (ei, ni) in enumerate(unique):
            for j, (ej, nj) in enumerate(unique):
                if i == j:
                    continue
                if float(ni) > float(nj) * (1 + 1e-12):   # strictly larger magnitude
                    pairs.append((ei, ej, ni, nj))
        return pairs

    def eigenvalue_errors(self) -> list:
        """
        log|λ₁/λᵢ| for i = 2, ..., d.
        These are the 'error terms' — the log-ratios between the dominant
        eigenvalue and each subdominant one. Used internally by delta_prediction().

        errors[0] = log|λ₁/λ₂|  (primary convergence rate)
        errors[1] = log|λ₁/λ₃|  (if d ≥ 3), etc.

        Norms are taken from the actual (symbolic) eigenvalues at high precision
        (see :meth:`_eigenvalue_norm`), so a tiny subdominant eigenvalue yields a
        large finite error rather than ``zoo``.  A genuinely zero subdominant
        eigenvalue (true-zero) is skipped.
        """
        def compute():
            norms = [self._eigenvalue_norm(e) for e in self.sorted_eigenvalues()]
            if not norms:
                return []
            n0 = norms[0]
            deltas = []
            for ni in norms[1:]:
                nif = float(ni)
                if not math.isfinite(nif) or nif == 0.0:
                    continue
                # high-precision natural log of the (well-separated) norm ratio
                deltas.append(float(sp.log(n0 / ni)))
            return deltas
        return self.__get("eigenvalue_errors", compute)

    def spectral_gap(self) -> Optional[float]:
        """
        |λ₁| − |λ₂| from the Poincaré eigenvalues.
        Large gap → fast convergence, small gap → slow/noisy.
        """
        def compute():
            eigs = self.sorted_eigenvalues()
            if len(eigs) >= 2:
                return float(self._eigenvalue_norm(eigs[0]) - self._eigenvalue_norm(eigs[1]))
            return None
        return self.__get("spectral_gap", compute)

    # ==================================================================
    #  WALKING — LIMIT
    # ==================================================================

    def constant(self) -> sp.Expr:
        """The target constant that this trajectory is approximating (e.g., π)."""
        return self._constant

    def walk_type(self) -> int:
        """Return the walk type (1 or 2) for this handler."""
        return self._walk_type

    def walk_depth(self) -> int:
        """Return the walk depth this handler walks the trajectory matrix to."""
        return self._depth

    def projection_column(self) -> Optional[int]:
        """The walk-matrix column index used to project the p/q vectors.

        Tier-1 attribute, persisted on the DTO so a stored result can be
        reconstructed exactly: the same column must be used as the
        ``Limit.final_projection`` to recover the identical p_n / q_n sequence.

        Selected on first walk (see :meth:`_select_projection_column`); this
        triggers that selection if it has not run yet.  It is geometry, chosen
        independently of identification, so it can be set even for an
        unidentified trajectory.  Returns ``None`` only when the walk failed /
        no column was normalisable.
        """
        if self._projection_column is None:
            self._effective_walk_values(self._depth)
        return self._projection_column

    def _select_projection_column(self, walked: sp.Matrix) -> Optional[int]:
        """Pick the walk-matrix column index to project p/q onto.

        Skips columns with a zero top entry (cannot normalise without dividing by
        zero), prefers a column with *no* zero entries (LIReC-friendly), and
        otherwise falls back to the first normalisable column.  Returns the column
        index, or ``None`` when no column is normalisable.
        """
        first_normalizable = None
        for col_ind in range(sp.shape(walked)[1]):
            if walked[0, col_ind].is_zero:
                continue
            col = (walked / walked[0, col_ind]).col(col_ind)
            if first_normalizable is None:
                first_normalizable = col_ind
            if all(not v.is_zero for v in col):
                return col_ind  # no-zero column preferred
        return first_normalizable

    def _effective_walk_values(
        self, depth: Optional[int] = None, walk_matrix: Optional[sp.Matrix] = None,
    ) -> Tuple[Optional[list], Optional[int]]:
        """Return ``(column_values, column_index)`` used for p/q projection.

        The column index is selected **once** (the first time this runs, during
        identification) via :meth:`_select_projection_column` and stored in
        ``self._projection_column``; every later call reuses it so the manual
        delta path and the ``Limit``-based path (which gets ``final_projection =
        e_{column}``) read the *same* column.  This fixes the bug where the
        carefully-chosen normalisable column was known only here while the
        ``Limit`` path silently defaulted to the last column (``e_{-1}``),
        yielding ``zoo`` / ``mpf`` errors when that column was degenerate.

        Pass ``depth`` to walk internally (cached, ``inv().T`` applied after the
        walk for ``walk_type==1``).  ``walk_matrix`` may be an already-transformed
        ``Limit.current`` snapshot — used as-is.

        Returns ``(None, None)`` when the walk fails, no column is normalisable,
        or the chosen column is degenerate at this depth.
        """
        if depth is None and walk_matrix is None:
            Logger(
                'No depth or walk matrix provided for effective walk values. '
                f'This was not supposed to happen. Skipping trajectory... {self._trajectory_repr()}',
                Logger.Levels.exception,
            ).log()
            return None, None

        depth = depth or self._depth

        def compute():
            walked = walk_matrix if walk_matrix is not None else self._walked_matrix(depth)
            if walked is None:
                return None, None

            col_index = self._projection_column
            if col_index is None:
                col_index = self._select_projection_column(walked)
                if col_index is None:
                    Logger(
                        'Could not normalize any walk matrix column. '
                        f'Skipping trajectory... {self._trajectory_repr()}',
                        Logger.Levels.warning,
                    ).log()
                    return None, None
                self._projection_column = col_index

            top = walked[0, col_index]
            if top.is_zero:
                # The established projection column is degenerate at this depth —
                # a legitimate, non-fatal outcome (e.g. a non-converging tail).
                Logger(
                    f'Projection column {col_index} is degenerate at depth {depth}; '
                    f'skipping this depth. {self._trajectory_repr()}',
                    Logger.Levels.debug,
                ).log()
                return None, None

            col = (walked / top).col(col_index)
            return [item for item in col], col_index

        if walk_matrix is not None:
            return compute()
        return self.__get_utility(f"effective_walk_{depth}", compute)

    def _final_projection(self) -> Optional[Matrix]:
        """``final_projection`` (``e_column`` for both p and q) for the ``Limit``.

        Uses the same projection column the manual path selected
        (:meth:`_effective_walk_values`) so ``Limit.as_rational`` reads the
        identical column.  Returns ``None`` (⇒ ramanujantools default, the last
        column) only when no column has been selected yet.

        When the column is already known (selected during identification, or
        seeded from a stored row) it is used directly — no full-depth walk just
        to rediscover it.  Only identified trajectories reach this (``_limits``
        returns early otherwise), and for those the column is non-degenerate at
        the walk depth (δ was computed on it), so the result is unchanged.
        """
        col_index = self._projection_column
        if col_index is None:
            _, col_index = self._effective_walk_values(self._depth)
        if col_index is None:
            return None
        N = self.traj_size()
        return Matrix.hstack(Matrix.e(N, col_index), Matrix.e(N, col_index))

    def _limits(self, depths: list) -> list[Limit]:
        """
        Internal: get Limit objects at specified depths.

        Returns ``[]`` when the trajectory is **not identified** (no p/q vectors)
        or when the walk fails (singular matrix, ZeroDivisionError on degenerate
        trajectories, etc.) — callers must handle this.  Per project policy we do
        not compute ``Limit`` values for an unidentified trajectory: feeding the
        absent p/q as ``initial_values`` is what produced the earlier
        ``Matrix size mismatch`` / ``mpf from zoo`` errors.
        """
        initial_values = self._initial_values()
        if initial_values is None:
            return []  # not identified — nothing to compute
        final_projection = self._final_projection()
        try:
            if isinstance(depths, int):
                depths = [depths]
            # Same Limit objects as ``Matrix.limit`` (current = W(d),
            # previous = W(d-1)), built from the walk checkpoints.
            walks = self._raw_walks(list(depths) + [max(d - 1, 0) for d in depths])
            limits = [
                Limit(walks[d], walks[max(d - 1, 0)], initial_values, final_projection)
                for d in depths
            ]

            if self.walk_type() == 1:
                for i, l in enumerate(limits):
                    limits[i].current = l.current.inv().T
            return limits
        except Exception as e:
            Logger(
                f'_limits walk failed at depths={depths}: {e} {self._trajectory_repr()}',
                Logger.Levels.warning,
            ).log()
            return []

    def limit(self, depth: Optional[int] = None) -> float:
        """
        Numerical estimate of L = lim(n→∞) p_n/q_n.

        Returns ``float('nan')`` when the walk fails — keeps the DTO
        constructible (``float(NaN)`` is a valid float) instead of leaking
        the walk exception to callers.
        """
        depth = depth or self._depth
        def compute() -> float:
            try:
                limits = self._limits([depth])
                if not limits:
                    return float('nan')
                return float(limits[0].as_float())
            except Exception as e:
                Logger(
                    f'limit failed at depth {depth}: {e} {self._trajectory_repr()}',
                    Logger.Levels.warning,
                ).log()
                return float('nan')
        return self.__get(f"limit_{depth}", compute)

    # ==================================================================
    #  DELTA — IRRATIONALITY MEASURE
    # ==================================================================

    def delta(self, depth: Optional[int] = None) -> float:
        """
        Irrationality measure δ at the given depth.
            |p/q − L| = 1 / q^(1+δ)

        For any irrational L: δ ≥ 1 (Dirichlet's theorem).
        Returns ``float('-inf')`` when the walk fails, identification
        fails, or the convergence sanity check fails — the documented
        non-convergence sentinel.
        """
        depth = depth or self._depth
        if is_joint_value(self._constant):
            return float('-inf')   # a joint target is scored by joint_delta, never by LIReC
        def compute() -> float:
            if identification_config.ENGINE == "lll" and depth == self._depth and "seeded_identification" \
                    not in self._utility_cache:
                # The pipeline checked convergence, digits and the held-out column itself; its δ is at the
                # held-out depth (deeper, less noisy).
                try:
                    r = self._lll_identification()
                except Exception as e:
                    Logger(f'LLL identification failed: {e} {self._trajectory_repr()}', Logger.Levels.warning).log()
                    return float('-inf')
                return float(r.delta) if r.form is not None and r.delta is not None else float('-inf')
            try:
                converges, _ = self._convergence_sanity_check(depth)
                if not converges:
                    return float('-inf')
                delta_res = self.delta_sequence([depth])
                if len(delta_res) == 0:
                    return float('-inf')
                return delta_res[0]
            except Exception as e:
                Logger(
                    f'delta failed at depth {depth}: {e} {self._trajectory_repr()}',
                    Logger.Levels.warning,
                ).log()
                return float('-inf')
        return self.__get(f"delta_{depth}", compute)

    def __compute_delta(
            self, p: sp.Matrix, q: sp.Matrix, effective_walk_values: list, constant: sp.Expr
    ) -> Tuple[bool, float | sp.Expr]:
        """
        Computes the delta value for evaluating an approximation using a rational estimator.

        Uses per-instance ``_constant_resolution`` / ``_high_res_constant`` so that
        precision escalation for one trajectory does not affect any other handler.

        :param p: Row vector providing weights for numerator computation.
        :param q: Row vector providing weights for denominator computation.
        :param effective_walk_values: Walk column values used to compute the weighted sum.
        :param constant: The symbolic constant whose approximation is to be validated.
        :returns: ``(success, delta)`` — ``success`` is False and ``delta`` is ``-inf``
            when the approximation fails the denominator guard or precision ceiling.
        """
        walk_col = sp.Matrix(effective_walk_values)
        numerator = p.dot(walk_col)
        denom = q.dot(walk_col)
        # Guard a zero denominator before building the Rational: q·walk == 0 makes
        # sp.Rational(numerator, 0) == zoo, which later raises "cannot create mpf
        # from zoo".  A zero denominator is a legitimate, non-fatal outcome on a
        # degenerate/non-converging step — treat it as a failed estimate.
        if denom == 0:
            Logger(
                f'Zero denominator in delta estimate (q·walk == 0); skipping. '
                f'{self._trajectory_repr()}',
                Logger.Levels.debug,
            ).log()
            return False, float('-inf')
        # Signed: the identified form converges to the signed constant (an |estimate|
        # would be ≈ 2|C| off for C < 0).  Built-in abs() below, not sp.Abs: sympy's
        # assumption system can primality-test a huge denominator (minutes, hash-seed dependent).
        estimated = sp.Rational(numerator, denom)
        denom_int = abs(sp.denom(estimated))

        if denom_int <= search_config.MIN_ESTIMATE_DENOMINATOR:
            Logger(f'Guardrail reached - not good enough approximation. Ignoring trajectory\n'
                   f'Reason: Denominator <= {search_config.MIN_ESTIMATE_DENOMINATOR}',
                   Logger.Levels.debug).log()
            return False, float('-inf')

        # Precision escalation: the error is trusted only once it clearly exceeds
        # the constant's own rounding (see ``error_is_resolved``); until then the
        # estimate agrees with the constant beyond the current resolution, so the
        # resolution doubles.  (Escalating only on err == 0 accepted ±1-ulp
        # rounding noise as the error and produced spurious δ values.)
        err, self._constant_resolution, self._high_res_constant = resolved_error(
            estimated, constant, self._constant_resolution, search_config.MAX_CONSTANT_RESOLUTION,
        )
        if err is None:
            Logger(
                f'Guardrail reached - the estimate agrees with the constant beyond '
                f'MAX_CONSTANT_RESOLUTION={search_config.MAX_CONSTANT_RESOLUTION} digits; '
                f'raise it to compute delta. {self._trajectory_repr()}',
                Logger.Levels.warning,
            ).log()
            return False, float('-inf')
        # Match Searchable.calc_delta: use the integer denominator of the
        # rational estimate for the delta formula, not the raw symbolic q·walk
        # (which can be a fractional Rational).
        return True, delta_from_error(err, denom_int)

    def delta_sequence(self, depth: Optional[int | list] = None) -> list:
        """
        δ values at every step from 1 to depth.
        Shows how the irrationality measure evolves with walk depth.

        Uses Limit.delta(L) at each step.
        """
        depth = depth or self._depth
        if isinstance(depth, int):
            depth = list(range(1, depth + 1))

        def compute():
            # Identification is depth-independent and cached (see _pq_vector); the
            # returned walk column is at the identification depth, so it is NOT used
            # for the δ values here — each requested depth walks its own column.
            vectors, _ = self._pq_vector()
            if vectors is None:
                return []
            p, q = vectors
            p = sp.Matrix(p).T
            q = sp.Matrix(q).T
            deltas = []

            if len(depth) > 1:
                limits = self._limits(depth)
                for l in limits:
                    walk_values, _ = self._effective_walk_values(None, l.current)
                    if walk_values is None:
                        continue
                    success, delta = self.__compute_delta(p, q, walk_values, self.constant())
                    deltas.append(float(delta.evalf(10)) if success else delta)
            else:
                # Single depth: walk the requested depth's column explicitly (the
                # identification walk may have been at a shallower IDENTIFY_DEPTH).
                walk_values, _ = self._effective_walk_values(depth[0])
                if walk_values is None:
                    return []
                success, delta = self.__compute_delta(p, q, walk_values, self.constant())
                deltas.append(float(delta.evalf(10)) if success else delta)
            return deltas
        
        return self.__get(f"delta_seq_{depth}", compute)

    def delta_prediction(self, depth: int = 20) -> Optional[dict]:
        """Predict δ by selecting the eigenvalue pair that best fits the actual delta.

        Algorithm:
          1. Enumerate all pairs (λᵢ, λⱼ) with |λᵢ| > |λⱼ| from the unique
             Poincaré eigenvalues (see :meth:`_unique_eigenvalue_pairs`).
          2. For each pair, compute the kamidelta formula:
             ``predicted = -1 + log(|λᵢ| / |λⱼ|) / gcd_slope(depth)``.
          3. Compare each ``predicted`` to the actual ``self.delta()`` and pick
             the pair with minimum ``|predicted − actual_delta|``.

        Returns a dict ``{"predicted_delta": float, "lambda_1": expr, "lambda_2": expr}``
        where ``lambda_1`` / ``lambda_2`` are the matched dominant / subdominant
        eigenvalues (sympy expressions, evalf'd).
        Returns ``None`` when the actual delta is not finite, no valid pairs exist,
        or ``gcd_slope`` is zero.
        """
        def compute() -> Optional[dict]:
            actual_delta = self.delta()
            if not math.isfinite(actual_delta):
                return None

            pairs = self._unique_eigenvalue_pairs()
            if not pairs:
                return None

            slope = self.gcd_slope(depth)
            try:
                slope_f = float(slope)
            except Exception:
                return None
            if abs(slope_f) < 1e-30:
                return None

            best: Optional[dict] = None
            best_diff = float('inf')
            for lam1, lam2, norm1, norm2 in pairs:
                try:
                    log_ratio = float(sp.log(norm1 / norm2))
                    predicted = float(-1 + log_ratio / slope_f)
                    diff = abs(predicted - actual_delta)
                    if diff < best_diff:
                        best_diff = diff
                        best = {
                            "predicted_delta": predicted,
                            "lambda_1": lam1,
                            "lambda_2": lam2,
                            # high-precision norms (see _eigenvalue_norm), reused by
                            # error_formula_ratio / digits_approximation
                            "norm_1": norm1,
                            "norm_2": norm2,
                        }
                except Exception:
                    continue
            return best

        return self.__get(f"delta_prediction_{depth}", compute)

    def gcd_slope(self, depth: int = 20):
        r"""
        Linear fit slope of ``log(q̃_n) = log(q_n / gcd(p_n, q_n))``.
        This measures how fast the **reduced denominator** of the convergents
        grows, and it is the denominator of the kamidelta formula
        (``δ ≈ -1 + log|λ₁/λ₂| / gcd_slope``).

        IMPORTANT — must use the **same walk as δ**.  ``ramanujantools.Matrix.gcd_slope``
        walks the reduced-denominator sequence starting at ``{n: 1}``, whereas this
        handler identifies p/q and computes δ on the walk starting at ``{n: 0}``
        (see :meth:`_limits` / :meth:`_walked_matrix`) and, for ``walk_type == 1``,
        applies ``inv().T`` to each walked matrix.  Those are *different* integer
        sequences: the identified p/q vectors belong to the ``{n: 0}`` walk, so
        projecting them onto the ``{n: 1}`` walk yields a mismatched fraction with
        far less gcd cancellation and a denominator that grows ~30 % faster.  Using
        the ramanujantools slope therefore drove kamidelta far below the true δ
        (e.g. δ≈0.26 but kamidelta≈-0.03).  We instead fit ``log(q̃_n)`` over the
        **identical** ``Limit`` objects δ uses (:meth:`_limits`), so the eigenvalue
        ratio and the denominator slope refer to the same convergents.

        Used by :meth:`delta_prediction`.  Returns ``None`` for an unidentified
        trajectory (no p/q vectors) or when the walk/fit fails.
        """
        def compute():
            import numpy as np

            if self._initial_values() is None:
                return None  # not identified — nothing to fit
            depths = list(range(1, depth))
            if len(depths) < 2:
                return None
            try:
                # Same walk δ uses (start {n: 0}, walk_type-aware) so the reduced
                # denominator matches the convergents δ / the p/q vectors live on.
                limits = self._limits(depths)
                if not limits:
                    return None
                xs, ys = [], []
                for d, lim in zip(depths, limits):
                    try:
                        q = lim.as_rational().q
                        ys.append(float(log_of_integer(q)))
                        xs.append(d)
                    except Exception:
                        continue  # degenerate step — skip this depth
                if len(xs) < 2:
                    return None
                import mpmath as mp
                slope = np.polyfit(np.asarray(xs, dtype=float),
                                   np.asarray(ys, dtype=float), 1)[0]
                return mp.mpf(float(slope))
            except Exception as e:
                Logger(
                    f'gcd_slope failed at depth {depth}: {e} {self._trajectory_repr()}',
                    Logger.Levels.warning,
                ).log()
                return None
        return self.__get(f"gcd_slope_{depth}", compute)

    # ==================================================================
    #  CONVERGENCE RATE
    # ==================================================================

    def _convergence_sanity_check(self, depth: Optional[int] = None) -> Tuple[bool, List[Limit]]:
        """Check that the estimated limit stabilises across the depths configured
        in ``search.DEPTH_CONVERGENCE_THRESHOLD``.

        Returns ``(converges, limits)`` — ``converges`` is True iff successive
        estimates differ by less than ``search.LIMIT_DIFF_ERROR_BOUND`` **and are
        not all identical**.  The estimates are exact rationals, so identical
        values mean a *frozen* walk: the normalised walk column is the same at
        every depth (e.g. a pFq start that keeps a parameter on non-positive
        integers), the sequence approaches nothing, and LIReC can only fit the
        constant with a rational approximation (δ ≈ 1, constant in depth).  Such
        a trajectory never converges to an irrational limit, so it is rejected.
        """
        depth = depth or self._depth
        # Check identification *before* walking limits — an unidentified trajectory
        # has no p/q, so there is nothing to sanity-check and ``_limits`` would have
        # nothing to project anyway.
        vectors, _ = self._pq_vector(depth)
        if vectors is None:
            return False, []
        p, q = vectors
        p = sp.Matrix(p).T
        q = sp.Matrix(q).T

        limits = self._limits([round(coef * depth) for coef in search_config.DEPTH_CONVERGENCE_THRESHOLD])
        if not limits:
            return False, []

        # extract estimated limit at each depth (each ``limit.current`` is a
        # different walked matrix — they must be used, not the same one).
        floats = []
        for limit in limits:
            walk_col, _ = self._effective_walk_values(depth, limit.current)
            if walk_col is None:
                continue
            values_vec = sp.Matrix(walk_col)
            numerator = p.dot(values_vec)
            denom = q.dot(values_vec)
            if denom == 0:
                continue
            estimated = sp.Rational(numerator, denom)
            floats.append(estimated)

        if len(floats) < 2:
            # Not enough usable estimates to judge convergence.
            return False, limits

        if all(f == floats[0] for f in floats[1:]):
            # Frozen walk: the exact estimate never moves (see docstring).
            Logger(
                f'Frozen walk: the p/q estimate is identical at every checked depth; '
                f'not a converging trajectory. {self._trajectory_repr()}',
                Logger.Levels.debug,
            ).log()
            return False, limits

        # check that the estimated limits are consistent (within error bound)
        diffs = [abs(floats[i] - floats[i-1]) for i in range(1, len(floats))]
        return all(diff < search_config.LIMIT_DIFF_ERROR_BOUND for diff in diffs), limits

    def precision_at(self, depth: Optional[int] = None) -> int:
        # TODO: just compute the error (log())
        """
        Number of correct decimal digits at the given depth.
        Uses Limit.precision() which compares the last two walk steps.
        """
        depth = depth or self._depth
        def compute():
            limits = self._limits([depth])
            if not limits:
                return None
            return limits[0].precision()
        return self.__get(f"precision_{depth}", compute)

    def digits_per_step(self, max_depth: Optional[int] = None) -> list:
        """
        Δd(k) = precision(k) − precision(k-1) for each step k.
        Shows how many new digits each recurrence step contributes.

        Interpretation:
            roughly constant → exponential convergence  (~8 for Gosper N=29)
            growing with k   → factorial convergence    (super-exponential)
            shrinking with k → polynomial convergence   (slow)
        """
        max_depth = max_depth or min(self._depth, 100)
        def compute():
            depths = list(range(1, max_depth + 1))
            limits = self._limits(depths)
            precisions = [lim.precision() for lim in limits]
            return [
                (k + 1, precisions[k] - precisions[k - 1])
                for k in range(1, len(precisions))
                if precisions[k - 1] > 0
            ]
        return self.__get(f"dps_{max_depth}", compute)

    def approximated_digits_per_step(self, prediction_depth: int = 20) -> Optional[float]:
        """Approximated correct digits gained **per step** (eigenvalue-based).

        Formula:  ``-log₁₀(|λ₂ / λ₁|) = log₁₀(|λ₁| / |λ₂|)``

        The asymptotic per-step digit gain implied by the dominant/subdominant
        eigenvalue ratio of the pair matched by :meth:`delta_prediction`.  Computed
        at high precision from the symbolic eigenvalue norms (see
        :meth:`_eigenvalue_norm`).  Returns ``None`` when delta_prediction is
        unavailable (non-identified, no valid eigenvalue pair, or zero gcd_slope).
        """
        def compute() -> Optional[float]:
            pred = self.delta_prediction(prediction_depth)
            if pred is None:
                return None
            n1, n2 = pred["norm_1"], pred["norm_2"]
            if float(n1) == 0.0 or float(n2) == 0.0 or not (float(n2) < float(n1)):
                return None
            return self._log10(n1 / n2)   # = -log10(n2/n1)
        return self.__get(f"approx_dps_{prediction_depth}", compute)

    def convergence_rate(self, prediction_depth: int = 20) -> Optional[float]:
        r"""Length-normalised spectral convergence rate.

        Formula:  ``approximated_digits_per_step / ||trajectory||_2``
                  ``= log10(|λ1| / |λ2|) / ||v||_2``

        The eigenvalue-based digits-per-step gain (see
        :meth:`approximated_digits_per_step`) divided by the Euclidean norm of the
        trajectory direction ``v`` — i.e. correct digits gained per step **per unit
        trajectory length**.  Normalising by ``||v||`` makes the rate comparable
        across trajectories whose direction vectors have different magnitudes (a
        longer direction advances further per recurrence step, so the raw per-step
        gain is not directly comparable).

        Because ``approximated_digits_per_step`` selects its eigenvalue pair via the
        δ-matched :meth:`delta_prediction`, this quantity is identification- and
        constant-dependent (larger ⇒ faster convergence).

        Returns ``None`` when ``approximated_digits_per_step`` is unavailable
        (non-identified, no valid eigenvalue pair, or zero gcd_slope) or when the
        trajectory direction is missing / has zero norm (e.g. a matrix-only
        handler).

        :param prediction_depth: Depth forwarded to
            :meth:`approximated_digits_per_step` (``delta_prediction``'s ``gcd_slope``).
        """
        def compute() -> Optional[float]:
            per_step = self.approximated_digits_per_step(prediction_depth)
            if per_step is None:
                return None
            if self._trajectory is None:
                return None
            norm = _trajectory_norm(self._trajectory)
            if norm == 0:
                return None
            return per_step / norm
        return self.__get(f"convergence_rate_{prediction_depth}", compute)

    def digits_approximation(self, depth: Optional[int] = None, prediction_depth: int = 20) -> Optional[float]:
        """Approximated number of correct digits **at** *depth* (eigenvalue-based).

        Formula:  ``#digits(n) = -n · log₁₀(|λ₂ / λ₁|) = n · approximated_digits_per_step``

        The convergence rate ``approximated_digits_per_step`` extrapolated to the
        walk depth.  Returns ``None`` when delta_prediction is unavailable.

        :param depth: Depth to predict at (defaults to this handler's walk depth).
        :param prediction_depth: Depth passed to :meth:`delta_prediction` for ``gcd_slope``.
        """
        depth = depth or self._depth
        def compute() -> Optional[float]:
            per_step = self.approximated_digits_per_step(prediction_depth)
            if per_step is None:
                return None
            return depth * per_step
        return self.__get(f"digits_approx_{depth}_{prediction_depth}", compute)

    def error_formula_ratio(self, prediction_depth: int = 20) -> Optional[float]:
        """Eigenvalue ratio ``|λ₂ / λ₁|`` of the matched pair (per-step error decay).

        ``err(n) ≈ ratio^n``.  Returns ``None`` when delta_prediction is unavailable.
        """
        def compute() -> Optional[float]:
            pred = self.delta_prediction(prediction_depth)
            if pred is None:
                return None
            n1, n2 = pred["norm_1"], pred["norm_2"]
            if float(n1) == 0.0:
                return None
            return float(n2 / n1)
        return self.__get(f"error_ratio_{prediction_depth}", compute)

    def digits_computed(self, depth: Optional[int] = None) -> Optional[float]:
        r"""Number of **correct** digits of the p/q approximation vs. the constant.

        Formula:  ``#digits = -log₁₀ |p_n/q_n − C|``

        Walk-based and constant-dependent: the *actual* accuracy of the identified
        convergent against the target constant ``C`` (whereas
        :meth:`digits_approximation` *predicts* it from the eigenvalue ratio).  Uses
        the same high-resolution constant the δ computation escalated to, so the
        result is bounded by ``MAX_CONSTANT_RESOLUTION``.  Returns ``None`` when the
        trajectory is not identified / δ is not finite, or when the convergent
        matches the constant exactly within the available precision.
        """
        depth = depth or self._depth
        def compute() -> Optional[float]:
            if not math.isfinite(self.delta(depth)):
                return None
            vectors, _ = self._pq_vector(depth)
            if vectors is None:
                return None
            p, q = vectors
            p = sp.Matrix(p).T
            q = sp.Matrix(q).T
            walk_col, _ = self._effective_walk_values(depth)
            if walk_col is None:
                return None
            wc = sp.Matrix(walk_col)
            denom = q.dot(wc)
            if denom == 0:
                return None
            estimated = sp.Rational(p.dot(wc), denom)
            # delta() has populated _high_res_constant at the escalated precision.
            constant = self._high_res_constant
            if constant is None:
                constant = high_precision(self.constant(), self._constant_resolution)
            err = sp.Abs(estimated - constant)
            if err == 0:
                return None   # exact within available precision
            return -self._log10(err)
        return self.__get(f"digits_computed_{depth}", compute)

    def avg_computed_digits_per_step(self, depth: Optional[int] = None) -> Optional[float]:
        """Average correct digits per step:  ``digits_computed / depth``."""
        depth = depth or self._depth
        def compute() -> Optional[float]:
            dc = self.digits_computed(depth)
            if dc is None:
                return None
            return dc / depth
        return self.__get(f"avg_computed_dps_{depth}", compute)

    # ==================================================================
    #  PENDING IMPLEMENTATIONS  (stubs — user will fill in later)
    # ==================================================================

    def _pq_vector(self, depth: Optional[int] = None) -> Tuple[Tuple[list, list], list] | Tuple[None, None]:
        """Numerator and denominator projection vectors (p, q) such that constant = p·walk / q·walk.

        The (p, q) integer relation is **depth-independent**, so it is identified
        once (via LIReC) at the cheap fixed depth ``search.IDENTIFY_DEPTH`` and then
        cached and reused for the deeper δ / spectral computations.  LIReC — and the
        walk that feeds it (whose convergents are huge rationals that must be
        ``evalf``'d) — get much more expensive at large depth, so this avoids a
        redundant deep identification walk.  If identification fails at that depth
        (a slow-converging trajectory whose convergents are not yet accurate enough
        there), it falls back to the full walk depth, so the result is **identical**
        to identifying at the full depth — only faster in the common case.

        The ``depth`` argument is retained for API compatibility but no longer
        selects the identification depth (that is ``min(IDENTIFY_DEPTH, walk_depth)``);
        callers that need a walk column at a specific depth use
        :meth:`_effective_walk_values` directly.
        """
        def compute():
            if is_joint_value(self.constant()):
                return None, None   # joint targets use joint_forms(), never scalar p/q
            if self.constant() is None:
                # No target constant ⇒ identification cannot run (it needs the
                # constant for LIReC).  Matches ``identified()``'s own None guard
                # and keeps Limit-based utilities (``limit``) from dereferencing
                # ``None`` when called on a constant-less handler (e.g. the
                # ``constant=None`` handler the analyzer builds before injecting
                # constants via ``compute_for_constant``).
                return None, None
            if identification_config.ENGINE == "lll":
                r = self._lll_identification()
                if r.form is None:
                    return None, None
                col, _ = self._effective_walk_values(r.fit_depth)
                return ([sp.Integer(x) for x in r.form[0]], [sp.Integer(x) for x in r.form[1]]), col
            id_depth = min(int(search_config.IDENTIFY_DEPTH), int(self._depth))
            vectors, walk_values = self._identify_at(id_depth)
            if vectors is None and self._depth > id_depth:
                # Cheap identification failed — retry at the full walk depth so a
                # slow-converging trajectory still identifies (result-preserving).
                vectors, walk_values = self._identify_at(self._depth)
            if search_config.IDENTIFY_FORM_SEARCH:
                vectors = self._search_form(vectors)
            return vectors, walk_values

        return self.__get_utility("pq_vector", compute)

    def _lll_identification(self):
        """The LLL pipeline's identification of this trajectory (``dreamer.utils.identification.pipeline``).

        The column source walks every requested depth in one pass and continues from the deepest stored product
        (walk checkpoints), so the convergence depths come with the fit depth's walk and the held-out depth (δ)
        only extends it — and only for trajectories that found a form.  The shard's cached forms are the start of
        the search (P4), never a shortcut; a new form is added to the cache.

        :return: :class:`~dreamer.utils.identification.pipeline.Identification`.
        """
        def compute():
            from dreamer.utils.identification import pipeline as pl
            settings = pl.IdentifySettings(
                required_digits=int(identification_config.REQUIRED_DIGITS),
                depth_ladder=tuple(int(d) for d in identification_config.DEPTH_LADDER),
                delta_depth_factor=float(identification_config.DELTA_DEPTH_FACTOR),
                ladder_weights=tuple(int(w) for w in identification_config.LADDER_WEIGHTS),
                window_margin=int(identification_config.WINDOW_MARGIN),
                max_window_steps=int(identification_config.MAX_WINDOW_STEPS),
                alpha=float(identification_config.ALPHA),
                lattices=int(identification_config.MAX_LATTICES),
                ranking=str(identification_config.RANKING),
                limit_diff_bound=sp.Rational(str(search_config.LIMIT_DIFF_ERROR_BOUND)),
            )

            def source(depths):
                try:
                    self._raw_walks(depths)          # one pass; later depths continue from a checkpoint
                except Exception as e:
                    Logger(f'Walk failed at depths {list(depths)}: {e} {self._trajectory_repr()}',
                           Logger.Levels.warning).log()
                    return {d: None for d in depths}
                out = {}
                for d in depths:
                    col, _ = self._effective_walk_values(d)
                    out[d] = None if col is None else [sp.Rational(c) for c in col]
                return out

            cached = []
            if self._searchable is not None and getattr(self._searchable, "cache", None) is not None:
                values = self._searchable.cache.values() if hasattr(self._searchable.cache, "values") else []
                cached = [f for f in values if isinstance(f, (tuple, list)) and len(f) == 2]
            eigen_info = self._eigen_info()
            r = pl.identify(source, self.constant(), settings, cached_forms=cached, eigen=eigen_info)
            fallback_note = None
            if r.form is None and r.vanishing_entries and not getattr(self, "_no_fallback", False):
                r, fallback_note = self._vanishing_entry_fallback(r, pl, settings, cached, eigen_info)
            if r.reason == pl.Reason.IDENTIFIED and self._searchable is not None:
                self._searchable.cache.append((tuple(sp.Integer(x) for x in r.form[0]),
                                               tuple(sp.Integer(x) for x in r.form[1])))
            if r.form is None and r.vanishing_entries and r.reason != pl.Reason.SHIFTED_START \
                    and not getattr(self, "_no_fallback", False):
                # Item 8 (user): entries are never dropped; alert so the case can be examined (hidden structure?).
                Logger(f'Not identified with a vanishing column entry (entries {r.vanishing_entries} of column '
                       f'{self._projection_column} tend to 0; dependences {r.dependences}; reason {r.reason.value}; '
                       f'{fallback_note}). {self._trajectory_repr()}', Logger.Levels.warning).log()
            elif r.reason not in (pl.Reason.IDENTIFIED, pl.Reason.NO_FORM):
                Logger(f'Not identified: {r.reason.value} (best form {r.best_digits} digits). '
                       f'{self._trajectory_repr()}', Logger.Levels.debug).log()
            return r
        return self.__get_utility("lll_identification", compute)

    def _column_source(self, column: int):
        """A pipeline column source over walk-matrix column ``column`` (same walk and checkpoints)."""
        def source(depths):
            try:
                self._raw_walks(depths)
            except Exception:
                return {d: None for d in depths}
            out = {}
            for d in depths:
                walked = self._walked_matrix(d)
                if walked is None or walked[0, column] == 0:
                    out[d] = None
                    continue
                out[d] = [sp.Rational(c) for c in (walked / walked[0, column]).col(column)]
            return out
        return source

    def _vanishing_entry_fallback(self, r, pl, settings, cached, eigen_info):
        """Item 8 (user, 2026-11-21): retry an unidentified trajectory whose column has a vanishing entry — first on
        the walk's other normalisable columns, then from the start shifted one step along the direction.

        A column that identifies becomes the projection column (p, q, δ stay reproducible from the stored row).  A
        shifted-start identification belongs to another trajectory: it is kept on ``self._shifted_handlers`` and
        stored as its own row with the original start (see :func:`build_trajectory_dtos`).

        :return: ``(identification, note)``.
        """
        fit = settings.depth_ladder[0]
        walked = self._walked_matrix(fit)
        current = self._projection_column
        tried = []
        if walked is not None:
            for j in range(walked.shape[1]):
                if j == current or walked[0, j] == 0:
                    continue
                tried.append(j)
                rj = pl.identify(self._column_source(j), self.constant(), settings, cached_forms=cached,
                                 eigen=eigen_info)
                if rj.form is not None:
                    self._projection_column = j
                    for key in [k for k in self._utility_cache if k.startswith("effective_walk_")]:
                        del self._utility_cache[key]
                    rj.note = (f"identified on column {j}: column {current} has vanishing entries "
                               f"{r.vanishing_entries}")
                    return rj, rj.note
        note = f"other columns {tried or 'none normalisable'} not identified"
        if self._cmf is not None and self._start_point is not None and self._trajectory is not None:
            from ramanujantools import Position
            shifted = Position({k: self._start_point[k] + self._trajectory[k] for k in self._start_point})
            try:
                h2 = TrajectoryAttributesHandler.from_cmf(self._cmf, self._trajectory, shifted,
                                                          constant=self.constant(), walk_type=self.walk_type(),
                                                          walk_depth=self._depth, searchable=self._searchable)
                h2._no_fallback = True
                r2 = h2._lll_identification()
            except Exception as exc:  # noqa: BLE001 — a failed shifted walk leaves the original result
                r2 = None
                note += f"; shifted start {shifted} failed ({exc})"
            if r2 is not None and r2.form is not None:
                if not hasattr(self, "_shifted_handlers"):
                    self._shifted_handlers = {}
                self._shifted_handlers[sp.srepr(sp.sympify(self.constant()))] = h2
                out = pl.Identification(pl.Reason.SHIFTED_START, dependences=r.dependences,
                                        vanishing_entries=r.vanishing_entries, best_digits=r.best_digits,
                                        lattices=r.lattices + r2.lattices,
                                        note=f"{note}; identified from the start shifted one step: {shifted}")
                return out, out.note
            note += f"; shifted start {shifted} not identified"
        return r, note

    def shifted_start_handler(self, constant=None):
        """:return: The handler of the start shifted one step, when only it identified ``constant`` (else None)."""
        c = self.constant() if constant is None else constant
        return getattr(self, "_shifted_handlers", {}).get(sp.srepr(sp.sympify(c)))

    def identification_info(self) -> dict:
        """Provenance of the identification: reason, δ depth, the form's digits and excess (LLL engine).

        :return: ``{"identify_reason", "delta_depth", "identify_digits", "identify_excess"}`` (values may be None).
        """
        seeded = self._utility_cache.get("seeded_identification")
        if seeded is not None:
            return dict(seeded)
        if self._constant is None or is_joint_value(self._constant):
            return {"identify_reason": None, "delta_depth": None, "identify_digits": None, "identify_excess": None,
                    "identify_note": None}
        if identification_config.ENGINE != "lll":
            ided = self.identified()
            return {"identify_reason": "identified" if ided else "not identified",
                    "delta_depth": int(self._depth) if ided else None,
                    "identify_digits": None, "identify_excess": None, "identify_note": None}
        r = self._lll_identification()
        return {"identify_reason": r.reason.value, "delta_depth": r.delta_depth,
                "identify_digits": r.digits_fit if r.form else r.best_digits, "identify_excess": r.excess,
                "identify_note": r.note}

    def identification_reason(self) -> Optional[str]:
        """:return: Why the trajectory is (not) identified (see :meth:`identification_info`)."""
        return self.identification_info()["identify_reason"]

    def delta_depth(self) -> Optional[int]:
        """:return: The depth δ is computed at (LLL engine: the held-out depth; None when not identified)."""
        return self.identification_info()["delta_depth"]

    def _search_form(self, vectors):
        """Refine an identified (p, q) to the fastest-converging form of the walk column (``form_search``).

        Starts from ``vectors`` (LIReC's form or a cached one), or from an LLL ladder when nothing identified the
        trajectory.  The result depends only on the walk column at the walk depth, not on the start form, so it is
        independent of evaluation order.  Skipped for rational targets (any rational L has degenerate forms) and
        for columns with fewer than 3 entries (one form only).  The refined form is added to the shard cache.

        :param vectors: ``(p, q)`` from identification, or None.
        :return: The refined ``(p, q)``, the input when the search does not apply, or None.
        """
        import mpmath as mp
        from dreamer.utils import form_search as fs
        constant = sp.sympify(self.constant())
        if constant.is_rational:
            return vectors
        cols = []
        for fraction in (0.5, 0.9, 0.95, 1.0):     # 0.5: the fit depth (LLL); 0.9 … 1: held out (scoring)
            col, _ = self._effective_walk_values(round(fraction * self._depth))
            if col is None:
                return vectors
            cols.append([sp.Rational(c) for c in col])
        fit_col, cols = cols[0], cols[1:]
        if len(cols[-1]) < 3:
            return vectors
        settings = fs.FormSearchSettings(
            margin_digits=search_config.FORM_SEARCH_MARGIN_DIGITS,
            coef_bound=search_config.FORM_SEARCH_COEF_BOUND,
            max_steps=search_config.FORM_SEARCH_MAX_STEPS,
            significance_digits=search_config.FORM_SEARCH_SIGNIFICANCE_DIGITS,
            equal_rate_top=search_config.FORM_SEARCH_EQUAL_RATE_TOP,
            limit_diff_bound=sp.Rational(str(search_config.LIMIT_DIFF_ERROR_BOUND)),
            min_denominator=search_config.MIN_ESTIMATE_DENOMINATOR,
        )
        # Precision: start low and double only while the best form's accuracy comes close to it, so the constant
        # is never evaluated far beyond the digits the forms actually have (capped at fs.working_dps).
        cap = fs.working_dps(cols[-1])
        dps = min(cap, fs.START_DPS)
        start = None
        if vectors is not None:
            start = (tuple(sp.Rational(x) for x in vectors[0]), tuple(sp.Rational(x) for x in vectors[1]))
        original = start
        while True:
            with mp.workdps(dps):
                L = mp.mpf(high_precision(constant, dps)._mpf_)
                if start is None:
                    start = fs.ladder_start(fit_col, cols, L, settings, top_digits=dps - 300)
                    if start is None:
                        return None
                result = fs.search(fit_col, cols, L, start, settings)
                digits = fs.form_digits(cols[-1], result.form, L)
            if dps >= cap or (digits is not None and digits < dps - fs.PRECISION_HEADROOM):
                break
            start, dps = result.form, min(cap, 2 * dps)
        p, q = list(result.form[0]), list(result.form[1])
        if self._searchable and result.form != original:
            self._searchable.cache.append((tuple(p), tuple(q)))
        return p, q

    def _identify_at(self, depth: int):
        """Identify the (p, q) integer relation from the walk column at ``depth``.

        :return: ``((p, q), walk_values)`` on success; ``(None, walk_values)`` when
            the walk succeeded but no verified relation was found (LIReC error /
            empty / failed the ``IDENTIFY_CHECK_THRESHOLD`` reconstruction check);
            ``(None, None)`` when the walk itself failed.  ``walk_values`` is the
            effective walk column at ``depth``.
        """
        walk_values, _ = self._effective_walk_values(depth)
        if walk_values is None:
            # Walk failed (singular matrix, ZeroDivisionError, …) — no
            # identification possible.  ``identified()`` reads this as False;
            # ``p_vector``/``q_vector`` propagate ``None``.
            return None, None
        low_res_constant = self.constant().evalf(search_config.CONSTANT_NO_DIGITS_LOW_RES)
        walk_col = sp.Matrix(walk_values)

        # If searchable is provided, try to find a cached p/q pair that matches the effective walk values.
        if self._searchable:
            def matcher(v):
                v1, v2 = v
                v1 = sp.Matrix(v1).T
                v2 = sp.Matrix(v2).T
                numerator = v1.dot(walk_col)
                denom = v2.dot(walk_col)
                err = sp.Abs(sp.Rational(numerator, denom) - low_res_constant)
                return sp.N(err, 25) < search_config.CACHE_ACCEPTANCE_THRESHOLD

            if matched := self._searchable.cache.find(matcher):
                # Cache hit: matcher verified this (p, q) reconstructs the
                # constant.  Returning a non-None result is itself the
                # signal that identification succeeded (see ``identified``).
                return matched, walk_values

        # Compute p, q using LIReC (values evaluated at CONSTANT_NO_DIGITS_LOW_RES); a
        # slow-converging walk with fewer correct digits than that is retried with
        # part of its own correct digits (see ``_identify_low_precision``).
        found = self._lirec_relation(walk_values, search_config.CONSTANT_NO_DIGITS_LOW_RES)
        if found is None:
            found = self._identify_low_precision(depth, walk_values)
        if found is None:
            return None, walk_values
        p, q, _ = found

        if self._searchable:
            self._searchable.cache.append((tuple(p), tuple(q)))
        return (p, q), walk_values

    def _lirec_relation(self, walk_values: list, digits: int):
        """LIReC on the constant and the walk column, both evaluated to ``digits`` digits.

        LIReC accepts only relations that hold to its input precision, so ``digits``
        must not exceed the digits the walk column really has.

        :return: ``(p, q, form)`` — ``form`` is the relation as an expression in the
            column symbols ``1, c1, c2, …`` — when LIReC finds a relation that
            reconstructs the constant within ``IDENTIFY_CHECK_THRESHOLD``; else ``None``.
        """
        try:
            res = db.identify([self.constant().evalf(digits)] + [v.evalf(digits) for v in walk_values[1:]])
        except Exception as e:
            Logger(f'Error while identifying constant. LIReC failed with: "{e}"', Logger.Levels.warning).log()
            return None

        # LIReC may also return an empty list when it cannot identify the constant
        if len(res) == 0:
            return None

        # extract p, q from LIReC result
        res = res[0]
        res.include_isolated = 0
        estimated_expr = sp.nsimplify(str(res).rsplit(' ', 1)[0], rational=True)
        numerator, denom = sp.fraction(estimated_expr)
        p_dict = numerator.as_coefficients_dict()
        q_dict = denom.as_coefficients_dict()
        syms = sp.symbols(f'c:{self.traj_size()}')[1:]
        ext_syms = [1] + list(syms)
        # Keep coefficients as sympy Numbers — they can be Rational
        # (e.g. ``1/2``) and ``int(Rational)`` raises.  JSON-safety is
        # handled at the DTO boundary by ``_pq_to_jsonsafe``.
        p = [p_dict[sym] for sym in ext_syms]
        q = [q_dict[sym] for sym in ext_syms]

        estimated = estimated_expr.subs({sym: v for sym, v in zip(ext_syms, list(walk_values))})
        err = abs(sp.N(estimated - self.constant(), 15))   # numeric: no assumption system on huge integers
        if err > search_config.IDENTIFY_CHECK_THRESHOLD:
            # LIReC provided a combination that does not reconstruct the constant
            # to tolerance (spurious relation) — treat as not identified.
            return None
        return p, q, estimated_expr

    def _identify_low_precision(self, depth: int, walk_values: list):
        """Retry LIReC with the digits a slow-converging walk really has.

        A walk with fewer than ``CONSTANT_NO_DIGITS_LOW_RES`` correct digits at
        ``depth`` (e.g. δ ≈ −0.94 at depth 1000: ~190 digits) satisfies its true
        relation only to those digits, so LIReC at the full precision finds nothing.
        LIReC gets ``IDENTIFY_LIREC_DIGITS_FRACTION`` of the walk's correct digits
        ``s``; the relation is accepted only if it also holds on the digits LIReC
        never saw (at least ``IDENTIFY_VERIFY_DIGITS_FRACTION · s`` correct digits)
        and gains digits from the shallower depth to ``depth``.  A spurious relation
        fitted to the lower precision matches the constant only to about that
        precision, and does not improve with depth.

        :return: ``(p, q, form)`` as :meth:`_lirec_relation`, or ``None``.
        """
        digits = self._walk_correct_digits(depth)
        if digits is None or not search_config.IDENTIFY_MIN_DIGITS <= digits < search_config.CONSTANT_NO_DIGITS_LOW_RES:
            return None
        found = self._lirec_relation(walk_values, int(digits * search_config.IDENTIFY_LIREC_DIGITS_FRACTION))
        if found is None:
            return None

        form = found[2]
        shallow_values, _ = self._effective_walk_values(self._digits_probe_depth(depth))
        verified = self._form_correct_digits(form, walk_values)
        earlier = self._form_correct_digits(form, shallow_values) if shallow_values is not None else None
        if (verified < search_config.IDENTIFY_VERIFY_DIGITS_FRACTION * digits
                or earlier is None or not verified > earlier):
            Logger(
                f'Low-precision LIReC relation rejected: {verified:.1f} correct digits at depth {depth} '
                f'({earlier} at the shallower depth), walk has ~{digits}. {self._trajectory_repr()}',
                Logger.Levels.debug,
            ).log()
            return None
        Logger(
            f'Identified at reduced LIReC precision ({int(digits * search_config.IDENTIFY_LIREC_DIGITS_FRACTION)} '
            f'of ~{digits} correct digits at depth {depth}). {self._trajectory_repr()}',
            Logger.Levels.debug,
        ).log()
        return found

    @staticmethod
    def _digits_probe_depth(depth: int) -> int:
        """The shallower depth the walk's correct digits are estimated against.

        The shallowest convergence-check depth, so for the full walk depth it is a
        stored checkpoint (see ``_tier1_walk_depths``).
        """
        return round(min(search_config.DEPTH_CONVERGENCE_THRESHOLD) * depth)

    def _walk_correct_digits(self, depth: int) -> Optional[int]:
        """Estimated correct digits of the normalised walk column at ``depth``.

        The column converges to a limit vector; its agreement with the column at
        :meth:`_digits_probe_depth` bounds the error at ``depth`` from above (the
        shallower column is the less accurate one), so the estimate is conservative.

        :return: the worst entry's relative agreement in digits, or ``None`` when it
            cannot be measured (failed / degenerate walk, or an unchanged column).
        """
        shallow = self._digits_probe_depth(depth)
        if not 0 < shallow < depth:
            return None
        deep_values, _ = self._effective_walk_values(depth)
        shallow_values, _ = self._effective_walk_values(shallow)
        if deep_values is None or shallow_values is None:
            return None
        worst = max(
            (abs(sp.Rational((a - b) / b)) for a, b in zip(shallow_values[1:], deep_values[1:]) if b != 0),
            default=sp.Integer(0),
        )
        if worst == 0:
            return None
        # Numerically, from the exact integers: sympy's exact floor(log(...)) factorises them.
        worst = sp.Rational(worst)
        return math.floor(math.log10(worst.q) - math.log10(worst.p))

    def _form_correct_digits(self, form: sp.Expr, walk_values: list) -> float:
        """Correct digits of the constant reconstructed by ``form`` on ``walk_values``."""
        precision = search_config.CONSTANT_NO_DIGITS_LOW_RES + 50
        syms = [1] + list(sp.symbols(f'c:{self.traj_size()}')[1:])
        estimated = form.subs({sym: v for sym, v in zip(syms, walk_values)})
        if not estimated.is_finite:
            return float('-inf')   # zero denominator on this column
        err = sp.Abs(sp.Float(estimated, precision) - self.constant().evalf(precision))
        return float('inf') if err == 0 else float(-sp.log(err, 10))

    def p_vector(self, depth: Optional[int] = None) -> list:
        """Projection vector p such that p·walk gives the numerator sequence."""
        pq, _ = self._pq_vector(depth or self._depth)
        return pq[0] if pq is not None else None

    def q_vector(self, depth: Optional[int] = None) -> list:
        """Projection vector q such that q·walk gives the denominator sequence."""
        pq, _ = self._pq_vector(depth or self._depth)
        return pq[1] if pq is not None else None

    # ==================================================================
    #  ASYMPTOTICS  (Birkhoff-Trjitzinsky)
    # ==================================================================

    def asymptotics(self, precision=None) -> list:
        """
        Formal asymptotic basis for the recurrence solutions.

        Uses LinearRecurrence.asymptotics() which runs the Birkhoff-Trjitzinsky
        reduction algorithm to find the canonical fundamental matrix.

        Returns a list of sympy expressions — one per solution of the recurrence.
        The last column of the CFM (transposed) gives the asymptotic behavior
        of p_n and q_n.

        These encode the growth rates η (factorial), γ (exponential), β (polynomial)
        from the NeurIPS 2024 paper in symbolic form.
        """
        def compute():
            import random
            rand = random.randint(1, 1_000_000)
            Logger(f'computing asymptotics [id={rand}] ... ').log()
            Logger(f'the linear recurrence [id={rand}] is: {self.linear_recurrence()}').log()
            precision = 5
            result = self.linear_recurrence().asymptotics(precision)
            Logger(f'asymptotics computed for prec = 5 [id={rand}]').log()
            result = self.linear_recurrence().asymptotics(None)
            Logger(f'computation successful [id={rand}]!').log()
            return result

        return self.__get(f"asymptotics_{precision}", compute)

    def identified(self) -> bool:
        """Whether the trajectory both identifies and converges to the target.

        A trajectory is identified iff *all* of:
          1. ``_pq_vector()`` produced numerator/denominator coefficients
             (LIReC succeeded, or a cache hit matched the constant).
          2. The path converges to the target constant (the convergence
             sanity check inside ``delta`` passes).
          3. The resulting ``delta`` is a well-defined finite float.

        All three conditions collapse to a single check:
        ``math.isfinite(self.delta())``.  ``delta`` returns ``float('-inf')``
        whenever any of them fails (walk error, ``_pq_vector`` is ``None``,
        non-converging path, LIReC silent failure).  ``delta`` is cached, so
        asking ``identified`` after ``delta`` is O(1); asking it first
        triggers the same computation that ``delta`` would have anyway.

        Worker handlers without a constant return ``False`` because the
        identification pipeline can't run.
        """
        if self._constant is None:
            return False
        if is_joint_value(self._constant):
            return self.joint_forms() is not None
        return math.isfinite(self.delta())

    def _clear_constant_dependent_cache(self) -> None:
        """Drop every cached value that depends on the target constant.

        Called around a constant swap in :meth:`compute_for_constant`.  Keeps the
        constant-independent spectral / structural attributes (see
        :data:`_CONST_INDEPENDENT_CACHE_KEYS`) so the eigenvalue work is not
        repeated per constant, and always drops the constant-dependent p/q vector.

        This is deliberately broader than clearing only ``"delta"``-keyed entries:
        ``delta_prediction`` / ``gcd_slope`` / ``approximated_digits_per_step`` /
        ``convergence_rate`` / ``limit`` are all constant-dependent (they read the
        identified p/q or match the actual δ) but their cache keys do **not**
        contain ``"delta"``, so a substring clear would leak one constant's value
        into the next.
        """
        self._utility_cache.pop("pq_vector", None)
        self._utility_cache.pop("lll_identification", None)
        self._utility_cache.pop("seeded_identification", None)
        # The high-precision value (and its escalated resolution) belongs to the
        # previous constant — δ for the next one must not compare against it.
        self._high_res_constant = None
        self._constant_resolution = search_config.CONSTANT_NO_DIGITS_HIGH_RES
        for key in list(self._cache.keys()):
            if not key.startswith(_CONST_INDEPENDENT_CACHE_KEYS):
                del self._cache[key]

    def seed_tier1(self, record: dict) -> None:
        """Inject a stored row's Tier-1 values into this handler's caches.

        A stored row keeps δ (float64), ``identified``, the **exact** p/q vectors
        and the projection column, but not the walk.  Seeding lets Tier-2/3
        attributes that only *read* these values (identification gates,
        δ-matched eigenvalue selection, p/q projections) run without re-walking
        to the full depth and without calling LIReC.  Attributes that need the
        walk itself still compute it (once, at the stored depth).

        Must be called inside a constant scope (``compute_for_constant`` does),
        after the constant-dependent cache was cleared.

        :param record: Flat stored row (``delta``, ``identified``, ``p_vector``,
            ``q_vector``, ``projection_column``).
        """
        delta = record.get("delta")
        self._cache[f"delta_{self._depth}"] = float(delta) if delta is not None else float("-inf")
        p, q = record.get("p_vector"), record.get("q_vector")
        if record.get("identified") and p is not None and q is not None:
            pq = ([sp.sympify(x) for x in p], [sp.sympify(x) for x in q])
            # Second element (walk values) is never read by consumers of the seed.
            self._utility_cache["pq_vector"] = (pq, None)
        else:
            self._utility_cache["pq_vector"] = (None, None)
        if record.get("projection_column") is not None:
            self._projection_column = int(record["projection_column"])
        self._utility_cache["seeded_identification"] = {
            k: record.get(k) for k in ("identify_reason", "delta_depth", "identify_digits", "identify_excess",
                                       "identify_note")}
        if is_joint_value(self._constant):
            from dreamer.utils.joint.recognition import JointForms
            raw = record.get("joint_forms")
            self._cache["joint_forms"] = (
                JointForms.from_dict(raw) if record.get("identified") and isinstance(raw, dict) else None
            )

    def compute_for_constant(
        self,
        constant,
        sync_attributes: tuple = (),
        seed: Optional[dict] = None,
        context: Optional[dict] = None,
        info: Optional[dict] = None,
    ) -> tuple:
        """Evaluate delta / p / q / identified (+ optional extra metrics) for *constant*.

        Reuses the cached walk matrices from this handler (the walk is
        constant-independent).  Only the LIReC identification and constant-dependent
        derived values are recomputed.

        When *sync_attributes* is given, those registry attributes are computed
        **within the same constant-set scope** (so eigenvalue-based metrics share
        δ's walk + spectral work in a single pass) and returned as a flat
        ``{attr_name: value}`` dict — this is what makes the per-``(trajectory,
        constant)`` row carry the correct, constant-specific spectral metrics.

        Returns ``(delta, p_vector, q_vector, identified, extra)`` where ``delta``
        is a ``float``, ``extra`` is the (possibly empty) metrics dict, and the
        rest match :meth:`delta` / :meth:`p_vector` / :meth:`q_vector` /
        :meth:`identified`.

        :param seed: Optional stored ``(trajectory, constant)`` row whose Tier-1
            values (δ, identified, p/q, projection column) are injected instead of
            recomputed (see :meth:`seed_tier1`) — no walk is primed and LIReC is
            never called; only what *sync_attributes* genuinely need is computed.
        :param context: Optional predicate context forwarded to
            :func:`compute_attributes` (shard-level gates).
        :param info: Optional dict, filled with :meth:`identification_info` for *constant* (provenance of the row).
        """
        if seed is None:
            # Ensure the walk is cached before swapping the constant (walk is
            # constant-independent, so we prime it here if not already done).
            _ = self._effective_walk_values(self._depth)

        old_constant = self._constant
        self._constant = constant
        self._clear_constant_dependent_cache()

        try:
            if seed is not None:
                self.seed_tier1(seed)
            delta = self.delta()
            p = self.p_vector()
            q = self.q_vector()
            ided = self.identified()
            if info is not None:
                info.update(self.identification_info())
                info["shifted_handler"] = self.shifted_start_handler(constant)
            extra: dict = {}
            if sync_attributes:
                # Local import avoids a module-load cycle with attribute_registry.
                from dreamer.utils.storage.attribute_registry import compute_attributes
                extra = compute_attributes(self, sync_attributes, on_error="store", context=context)
        finally:
            # Restore the previous constant regardless of exceptions, and clear
            # again so subsequent calls see the right constant.
            self._constant = old_constant
            self._clear_constant_dependent_cache()
        return delta, p, q, ided, extra

    # ==================================================================
    #  JOINT δ — common-denominator approximation of a constant set
    # ==================================================================
    #
    # Active when the handler's constant is a joint target (a ``sympy.Tuple``
    # of member values, see ``JointConstant``).  Forms are recognised once
    # (homogeneous PSLQ, verified on a deeper walk), frozen together with
    # their column, and every depth is read through those same forms
    # (never a per-depth readout).  The walk is the δ walk: from {n: 0},
    # with ``inv().T`` after walking for ``walk_type == 1``.  See
    # ``dreamer/utils/joint`` and context/algorithms/03_delta_and_identification.md.

    def _joint_targets(self) -> Optional[Dict[str, sp.Expr]]:
        """``{member label: sympy value}`` for a joint constant, else ``None``.

        Labels are the member constant names (e.g. ``"zeta-3"``) of the
        registered ``JointConstant`` with this value; ``str(value)`` when the
        handler was given a bare ``sympy.Tuple``.
        """
        if not is_joint_value(self._constant):
            return None
        from dreamer.utils.constants.constant import Constant, JointConstant
        for c in Constant.registry.values():
            if isinstance(c, JointConstant) and c.value_sympy == self._constant:
                return c.member_values()
        return {str(v): v for v in self._constant}

    def _oriented_column(self, depth: int, column: int) -> list:
        """Exact column *column* of the oriented walk S_depth (list of ``fmpq``).

        ``walk_type == 1``: S = W^{-T}, whose column j solves Wᵀ x = e_j (no
        full inverse).  ``walk_type == 2``: S = W.  Reuses the walk checkpoints.
        """
        from flint import fmpq, fmpq_mat

        depth = int(depth)
        if self._numeric_walk_possible():
            self._extend_checkpoints([depth])
            W = self._checkpoints[depth]
            d = W.nrows()
            W = fmpq_mat(d, d, [W[i, j] for i in range(d) for j in range(d)])
        else:
            Wsym = self._raw_walks([depth])[depth]
            d = Wsym.rows
            W = fmpq_mat(d, d, [fmpq(int(sp.Rational(x).p), int(sp.Rational(x).q))
                                for x in Wsym])
        if self.walk_type() == 2:
            return [W[i, column] for i in range(d)]
        e = fmpq_mat(d, 1, [fmpq(int(i == column)) for i in range(d)])
        x = W.transpose().solve(e)
        return [x[i, 0] for i in range(d)]

    def _joint_vector(self, forms, depth: int) -> List[int]:
        """Primitive joint vector (q, p_1..p_k) at *depth* — one gcd over the whole vector."""
        from dreamer.utils.joint.approximation import apply_forms, primitive_vector

        names = list(self._joint_targets())
        col = self._oriented_column(depth, forms.column)
        return primitive_vector(apply_forms(col, forms.forms(names)))

    def joint_forms(self):
        """Frozen common-denominator forms for the joint target, or ``None``.

        Tries the shard's cached forms first (``JOINT_REUSE_SHARD_FORMS``) with
        a cheap check on this trajectory's own column; otherwise recognises
        them, trying columns in index order and freezing the first column on
        which **every** member is recognised with proportional denominators.
        ``None`` for a scalar target or when recognition fails (not evidence of
        independence).
        """
        targets = self._joint_targets()
        if targets is None:
            return None

        def compute():
            from dreamer.utils.joint.recognition import forms_hold, recognise_forms

            depth = int(search_config.JOINT_RECOGNITION_DEPTH)
            verify_depth = int(search_config.JOINT_VERIFY_DEPTH)
            dps = int(search_config.JOINT_RECOGNITION_DPS)
            shard_cache = getattr(self._searchable, "joint_forms_cache", None)
            key = tuple(targets)
            try:
                if search_config.JOINT_REUSE_SHARD_FORMS and shard_cache is not None:
                    for cached in shard_cache.get(key, []):
                        if forms_hold(self._oriented_column(depth, cached.column), cached, targets, dps):
                            return cached
                for column in range(self.traj_size()):
                    forms = recognise_forms(
                        self._oriented_column(depth, column),
                        self._oriented_column(verify_depth, column),
                        column, targets, dps, int(search_config.JOINT_PSLQ_MAX_COEFF),
                        found_depth=depth, verify_depth=verify_depth,
                    )
                    if forms is not None:
                        if shard_cache is not None:
                            shard_cache.setdefault(key, []).append(forms)
                        return forms
            except Exception as e:
                Logger(
                    f'joint form recognition failed: {e} {self._trajectory_repr()}',
                    Logger.Levels.warning,
                ).log()
            return None

        return self.__get("joint_forms", compute)

    def joint_delta(self, depth: Optional[int] = None) -> float:
        """Joint δ at *depth* (default: the walk depth); ``-inf`` when unavailable.

            δ_joint(N) = -log(max_i |ξ_i - p_{i,N}/q_N|) / log q_N - 1

        Errors use independent Arb values of the members and the error balls
        must exclude 0.  Numerical evidence, not proof.
        """
        depth = int(depth or self._depth)

        def compute() -> float:
            from dreamer.utils.joint.approximation import score_vector

            forms = self.joint_forms()
            if forms is None:
                return float('-inf')
            try:
                targets = self._joint_targets()
                row = score_vector(depth, self._joint_vector(forms, depth), list(targets.values()))
                return float(row.delta)
            except Exception as e:
                Logger(
                    f'joint_delta failed at depth {depth}: {e} {self._trajectory_repr()}',
                    Logger.Levels.warning,
                ).log()
                return float('-inf')

        return self.__get(f"joint_delta_{depth}", compute)

    def joint_series(self) -> Optional[dict]:
        """Joint δ at the ``JOINT_SERIES_FRACTIONS`` checkpoints of the walk depth.

        :return: JSON-safe dict (depths, δ, per-coordinate E/N, q digits,
            interval scores, LS slope, evidence label), or ``None``.
        """
        def compute():
            from dreamer.utils.joint.approximation import score_vectors

            forms = self.joint_forms()
            if forms is None:
                return None
            depths = sorted({max(1, round(f * self._depth)) for f in search_config.JOINT_SERIES_FRACTIONS})
            try:
                targets = self._joint_targets()
                vectors = {N: self._joint_vector(forms, N) for N in depths}
                return score_vectors(vectors, list(targets.values()), list(targets)).as_dict()
            except Exception as e:
                Logger(
                    f'joint_series failed: {e} {self._trajectory_repr()}',
                    Logger.Levels.warning,
                ).log()
                return None

        return self.__get("joint_series", compute)

    def joint_casoratian(self, depths: Tuple[int, ...] = (20, 50)) -> Optional[dict]:
        """Non-degeneracy check: is det(v_N, …, v_{N+k}) ≠ 0 at each N in *depths*?

        :return: ``{str(N): {"nonzero": bool, "digits": int}}`` or ``None``.
        """
        def compute():
            from dreamer.utils.joint.approximation import casoratian, decimal_digits

            forms = self.joint_forms()
            if forms is None:
                return None
            k1 = len(forms.p_forms) + 1
            out = {}
            for N in depths:
                det = casoratian([self._joint_vector(forms, N + i) for i in range(k1)])
                out[str(N)] = {"nonzero": det != 0, "digits": decimal_digits(det)}
            return out

        return self.__get(f"joint_casoratian_{tuple(depths)}", compute)

    def companion_coboundary_rank(self) -> int:
        """
        Rank of the coboundary matrix of the companion.
        """
        return self.__get("coboundary_rank", lambda:
            self.trajectory_matrix_typed.companion_coboundary_matrix().rank()
        )