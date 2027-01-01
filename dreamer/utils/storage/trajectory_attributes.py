"""
Per-trajectory attributes: :class:`TrajectoryAttributesHandler` (walk, identification, δ, spectral and recurrence
attributes of one CMF trajectory, computed lazily and cached), the stable cmf / shard / trajectory ids, the Tier-1
fingerprint, and :func:`build_trajectory_dtos`, which turns a handler into one stored row per constant.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import os
from functools import cached_property
from typing import Dict, List, Optional, TYPE_CHECKING, Tuple

import sympy as sp
from sympy.abc import n

from ramanujantools import LinearRecurrence, Matrix, Limit
from dreamer.utils.constants.high_precision import delta_from_error, log_of_integer, resolved_error
from dreamer.utils.constants.constant import is_joint_value
from dreamer.utils.logger import Logger
from dreamer.utils.time_limit import TimeLimitExceeded, time_limit
from dreamer.utils.schemes.searchable import Searchable
from dreamer.configs import config
from dreamer.configs.system import sys_config

search_config = config.search
identification_config = config.identification

#: Step matrices larger than this get no default (symbolic) eigenvalues for CMFs without the exact path, unless
#: ``identification.EIGEN_DEFAULT_FOR_LARGE`` is on (user 2026-12-06, R55: "dimension bigger than 6" = matrix size).
LARGE_EIGEN_MATRIX = 6
_LARGE_EIGEN_WARNED: set = set()


def _warn_large_eigen(cmf, size: int, exact_family: bool) -> None:
    """
    Warning event (once per process per CMF family and matrix size) that eigenvalues are skipped for a large step
    matrix without a fast exact method, so the case can be checked (R55).
    :param cmf: The trajectory's CMF (or None).
    :param size: Step-matrix size.
    :param exact_family: True when the CMF is pFq / Meijer-G but the exact path gave no polynomial.
    """
    family = type(cmf).__name__ if cmf is not None else "matrix-only handler"
    key = (family, size)
    if key in _LARGE_EIGEN_WARNED:
        return
    _LARGE_EIGEN_WARNED.add(key)
    why = ("the exact path gave no polynomial" if exact_family
           else "no fast exact method for this CMF family")
    Logger(f"Eigenvalues skipped for a {family} trajectory with {size}x{size} step matrices ({why}; the default "
           f"symbolic method can take hours at this size). Set identification.EIGEN_DEFAULT_FOR_LARGE = True to "
           f"compute them with ramanujantools' default method.", Logger.Levels.warning).log()

if TYPE_CHECKING:
    from dreamer.utils.storage.attribute_fingerprints import Tier1Fingerprint
    from dreamer.utils.storage.dtos import TrajectoryDTO


# ---------------------------------------------------------------------------
# Module-level helpers — stable IDs and position conversion
# ---------------------------------------------------------------------------

def _stable_id(*parts: str, length: int = 16) -> str:
    """
    SHA-256 of the pipe-joined parts, truncated to ``length`` hex chars. Deterministic across runs and processes
    (unlike Python's built-in ``hash``).
    :param parts: Strings to hash.
    :param length: Number of hex characters to keep.
    :return: The id.
    """
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:length]


def _mpc_to_sympy(value) -> sp.Expr:
    """
    Converts an ``mpmath`` real/complex number to a sympy expression (30 significant digits per part).
    Real values (including ``mpf``) become a :class:`sympy.Float`; complex values become ``re + im*I``;
    ``±mpmath.inf`` maps to ``±sympy.oo``. Used by the exact Poincaré eigenvalue path so its return type matches
    the symbolic ``Matrix.sorted_eigenvals``.
    :param value: The mpmath number.
    :return: The sympy number.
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
    """
    Converts a ramanujantools ``Position`` (dict-like) to a plain tuple of JSON-serializable values.
    Integer coordinates become ``int``; non-integer coordinates (e.g. a
    ``sympy.Rational`` like ``7/2`` arising from a rational shift) become a
    ``str`` that round-trips cleanly through ``sympify``.  Using
    :func:`_pq_to_jsonsafe` here is important: ``int(sympy.Rational(7, 2))``
    returns ``3`` *without raising*, so a naive ``int()`` would silently
    truncate fractional start points to whole numbers.
    :param pos: The position.
    :return: Tuple of ints / strings, in the position's key order.
    """
    return tuple(_pq_to_jsonsafe(v) for v in pos.values())


def _pq_to_jsonsafe(v) -> object:
    """
    Returns ``v`` as ``int`` when it is an integer (sympy or Python), otherwise as ``str``. Coordinates and p/q
    coefficients are usually ints but can be ``sympy.Rational`` like ``1/2``; converting fractions to ``int`` would
    either truncate or raise — strings round-trip cleanly through ``sympify``.
    :param v: The value.
    :return: ``int`` or ``str``.
    """
    try:
        if getattr(v, "is_Integer", False) or isinstance(v, int):
            return int(v)
    except Exception:
        pass
    return str(v)


def _trajectory_norm(trajectory) -> float:
    """
    Euclidean norm of a ``Position`` (or any dict-like) used as a trajectory direction.
    :param trajectory: The direction.
    :return: ``sqrt(sum(v**2))`` over its values.
    """
    return math.sqrt(sum(float(v) ** 2 for v in trajectory.values()))


def _serialize_encoding(shard) -> str:
    """
    Canonical string form of the shard's ±1 sign vector.
    The extractor produces hyperplanes in a canonical sorted order, so
    ``shard.encoding[i]`` unambiguously refers to ``cmf.hyperplanes[i]``.
    Joining the ±1 values with commas gives a deterministic, compact
    label suitable for hashing into ``shard_id`` / ``trajectory_id``.
    Whole-space shards (no encoding) produce a fixed placeholder.
    :param shard: The shard (or any object with an ``encoding``).
    :return: Comma-joined signs, or ``"whole_space"``.
    """
    encoding = getattr(shard, "encoding", None)
    if not encoding:
        return "whole_space"
    return ",".join(str(int(s)) for s in encoding)


def _rank_if_at_most_one(mat) -> Optional[int]:
    """
    Exact rank of a rational matrix when it is ≤ 1, without ``fmpq_mat.rank()`` (R90; that took 67 s at depth 1000
    and 449 s at depth 2000 on a 4×4 kite walk product, review 2026-12-24 finding 1).
    Each row is multiplied by the lcm of its denominators (a non-zero row scaling keeps the rank), then the integer
    matrix has rank ≤ 1 iff every 2×2 minor through one non-zero pivot (i0, j0) vanishes:
    a[i][j]·a[i0][j0] = a[i][j0]·a[i0][j] for all i, j (then every row is a multiple of row i0).
    :param mat: A FLINT rational matrix (``fmpq_mat``).
    :return: 0 (zero matrix), 1, or ``None`` when the rank is ≥ 2.
    """
    from flint import fmpz
    rows = []
    for i in range(mat.nrows()):
        entries = [mat[i, j] for j in range(mat.ncols())]
        den = fmpz(1)
        for e in entries:
            den = den.lcm(e.q)
        rows.append([e.p * (den // e.q) for e in entries])
    pivot = next(((i, j) for i, r in enumerate(rows) for j, e in enumerate(r) if e != 0), None)
    if pivot is None:
        return 0
    i0, j0 = pivot
    p, top = rows[i0][j0], rows[i0]
    for r in rows:
        if r is top:
            continue
        c = r[j0]
        if any(e * p != c * t for e, t in zip(r, top)):
            return None
    return 1


class TrajectoryMatrixTimeout(Exception):
    """
    The symbolic trajectory matrix was not built within ``system.TRAJECTORY_MATRIX_TIMEOUT_SECONDS`` (R58).
    An ordinary ``Exception``: every caller (analysis task, search evaluation, post-process, graphing) already
    treats an exception from :meth:`TrajectoryAttributesHandler.from_cmf` as "this trajectory failed" and goes on
    with the next one.  Known cause: ramanujantools' symbolic ``_trajectory_matrix_inner`` blows up on some long
    rays (Meijer-G G^{4,2}_{4,4}, L1 = 64: > 30 min).
    """


def _shard_label(searchable) -> str:
    """
    Best-effort shard id of a searchable for log lines (never raises).
    :param searchable: The searchable (or None).
    :return: Its ``shard_id``, the derived shard id, or ``"unknown shard"``.
    """
    shard_id = getattr(searchable, "shard_id", None)
    if shard_id:
        return str(shard_id)
    try:
        return derive_cmf_and_shard_ids(searchable)[1]
    except Exception:  # noqa: BLE001 — a label only
        return "unknown shard"


def derive_cmf_and_shard_ids(shard) -> tuple[str, str, str]:
    """
    Returns the stable ids of a shard.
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
    :param shard: The shard (needs ``cmf_name`` and ``encoding``).
    :return: ``(cmf_id, shard_id, shard_encoding_str)``.
    """
    cmf_id = shard.cmf_name
    shard_encoding_str = _serialize_encoding(shard)
    encoding_hash = _stable_id(cmf_id, shard_encoding_str)
    shard_id = f"{cmf_id}__{encoding_hash}"
    return cmf_id, shard_id, shard_encoding_str


def walk_depth_for(cmf, direction) -> int:
    """
    Walk depth a trajectory in ``direction`` through ``cmf`` will use.
    Mirrors the default depth resolution inside :meth:`TrajectoryAttributesHandler.from_cmf` —
    ``search.DEPTH_FROM_TRAJECTORY_LEN(||direction||, cmf.dim())`` — so callers can predict the depth of a
    (not-yet-built) trajectory cheaply (no walk), e.g. to compute its fingerprint and detect when a re-run requests a
    different (e.g. deeper) walk than a cached record was computed with.
    :param cmf: The CMF.
    :param direction: The trajectory direction.
    :return: The walk depth.
    """
    return int(search_config.DEPTH_FROM_TRAJECTORY_LEN(_trajectory_norm(direction), cmf.dim()))


def tier1_config_fingerprint(walk_depth: int, walk_type: Optional[int] = None) -> "Tier1Fingerprint":
    """
    Stable fingerprint of the config knobs that influence Tier-1 values.
    Two trajectory computations with the same ``trajectory_id`` are
    interchangeable **only** when every configuration input that feeds the
    Tier-1 attributes (``delta``, ``identified``, ``p``/``q``, ``projection_column``) is
    unchanged.  When any of them differs, a cached record is stale and must be
    recomputed — this is what lets a later run with, e.g., a deeper walk
    (``DEPTH_FROM_TRAJECTORY_LEN``) or a different walk style
    (``DEFAULT_USES_INV_T``) override previously stored values instead of
    silently reusing them.

    The inputs (the full list is ``ATTRIBUTE_META["tier1"]`` in
    :mod:`dreamer.utils.storage.attribute_fingerprints`), among them:

    * ``walk_depth`` — the per-trajectory walk depth (passed in; derived from
      ``DEPTH_FROM_TRAJECTORY_LEN`` and the trajectory length).
    * the walk type (``DEFAULT_USES_INV_T``, or the trajectory's resolved
      ``walk_type``) — changes the walked matrix.
    * ``DEPTH_CONVERGENCE_THRESHOLD``, ``LIMIT_DIFF_ERROR_BOUND`` — the
      convergence check.
    * ``MIN_ESTIMATE_DENOMINATOR`` — the denominator floor of the δ estimate.
    * ``CONSTANT_NO_DIGITS_HIGH_RES`` / ``CONSTANT_NO_DIGITS_LOW_RES`` /
      ``MAX_CONSTANT_RESOLUTION`` — the precision the target constant is
      evaluated at, and the cap of δ's precision escalation.
    * every knob of the ``identification`` section that the pipeline reads, the
      shard-consolidation switch and the joint-target knobs.

    :param walk_depth: The walk depth used (or to be used) for this trajectory.
    :param walk_type: The trajectory's resolved walk type (1 or 2; a per-CMF
        ``use_inv_t`` overrides the global).  ``None`` = the global setting.
    A row identified at a deeper ``DEPTH_LADDER`` / higher ``REQUIRED_DIGITS`` (counted where ``REQUIRED_DIGITS_AT``
    says; all else equal) stays fresh even
    though this hash differs (R85): the returned string carries the depth knobs and the base fingerprint, stored
    in the row as ``tier1_depth`` (see ``attribute_fingerprints.tier1_record_fresh``).

    :return: A 16-hex-char stable fingerprint string (a ``Tier1Fingerprint``).
    """
    # Delegates to the per-attribute fingerprint machinery: the Tier-1 core is
    # the "tier1" group of attribute_fingerprints.ATTRIBUTE_META (its knobs are
    # checked against the code by tests/test_attribute_fingerprints.py).
    from dreamer.utils.storage.attribute_fingerprints import tier1_fingerprint
    return tier1_fingerprint(walk_depth, walk_type=walk_type)


def tier1_row_fresh_in_shard(record: Optional[dict], shard) -> bool:
    """
    Whether a stored row's Tier-1 core (δ, identification) holds under the current settings, for a row of *shard*.
    The search evaluator's rule (:func:`~dreamer.search.methods.flatland.evaluator.flatland_trajectory_key`): the
    fingerprint of the row's direction at its current walk depth and the shard's walk type, checked by
    ``attribute_fingerprints.tier1_record_fresh`` (``REUSE_POLICY``; a row identified deeper stays fresh, R85). A stale
    row (older depth, digit bar, walk type, …) is re-walked when the search meets its ray again; until then its δ is
    not a result of the current settings, so a best (run summary, ``summary.md``, micro-climb band) never uses it
    (R92 item 9).
    :param record: The stored (merged) row, or None.
    :param shard: The shard (its CMF and walk type).
    :return: Whether the row is fresh; False for a row without a direction.
    """
    from dreamer.utils.storage.attribute_fingerprints import tier1_record_fresh
    from dreamer.utils.walk_type import searchable_walk_type
    if not record or not record.get("direction"):
        return False
    direction = dict(enumerate(record["direction"]))
    fp = tier1_config_fingerprint(walk_depth_for(shard.cmf, direction), walk_type=searchable_walk_type(shard))
    return tier1_record_fresh(record, fp)


def fresh_rows(merged: dict, shard) -> dict:
    """
    The rows of one shard that hold under the current Tier-1 settings (:func:`tier1_row_fresh_in_shard`).
    :param merged: ``{trajectory_id: {constant: row}}`` (merged, e.g. ``load_seen_trajectories``).
    :param shard: The shard the rows belong to.
    :return: The same shape without stale rows (a trajectory left with no row is dropped).
    """
    out = {}
    for tid, by_const in merged.items():
        kept = {c: r for c, r in by_const.items() if tier1_row_fresh_in_shard(r, shard)}
        if kept:
            out[tid] = kept
    return out


def derive_trajectory_id(
    shard_id: str,
    cmf_name: str,
    shard_encoding_str: str,
    start_tuple,
    direction_tuple,
) -> str:
    """
    Returns a structural trajectory id ``"{shard_id}__{traj_hash}"``.
    The trailing ``traj_hash`` is a stable SHA-256 truncation of ``(cmf_name, shard_encoding_str, start,
    direction)``, appended to the shard id so the result is self-describing (the cmf and shard are recovered by
    rsplitting on ``"__"``).
    :param shard_id: Id of the trajectory's shard.
    :param cmf_name: Name of the CMF.
    :param shard_encoding_str: Canonical sign-vector string of the shard.
    :param start_tuple: Start point as a JSON-safe tuple.
    :param direction_tuple: Direction as a JSON-safe tuple.
    :return: The trajectory id.
    """
    traj_hash = _stable_id(
        cmf_name, shard_encoding_str, str(start_tuple), str(direction_tuple),
    )
    return f"{shard_id}__{traj_hash}"


# ---------------------------------------------------------------------------
# DTO factory
# ---------------------------------------------------------------------------

def computed_fingerprints(values: dict, walk_depth: Optional[int],
                          walk_type: Optional[int] = None) -> Dict[str, str]:
    """
    Fingerprints for the attributes present in a computed ``values`` dict.
    ``<name>_error`` entries are fingerprinted as ``<name>`` (an error under the
    same inputs is a final outcome, not a reason to retry).

    :param values: ``{attr or attr_error: value}`` as returned by
        :func:`compute_attributes`.
    :param walk_depth: The trajectory's walk depth.
    :param walk_type: The trajectory's resolved walk type (``None`` = global).
    :return: ``{attr: fingerprint}``.
    """
    from dreamer.utils.storage.attribute_fingerprints import attribute_fingerprint
    names = {k[: -len("_error")] if k.endswith("_error") else k for k in values if k != "fingerprints"}
    return {n: attribute_fingerprint(n, walk_depth, walk_type=walk_type) for n in sorted(names)}


def attributes_patch(
    handler: "TrajectoryAttributesHandler",
    constant,
    record: dict,
    specs,
    *,
    context: Optional[dict] = None,
) -> dict:
    """
    Computes attribute specs for a stored row, reusing its Tier-1 values (no identification run).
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
        patch["fingerprints"] = computed_fingerprints(values, handler.walk_depth(), handler.walk_type())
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


def result_code_version() -> dict:
    """
    Code version stored with every result row (see :func:`dreamer.utils.run_environment.result_code_version`).
    :return: Dict with the commit, dirty flag and ramanujantools version.
    """
    from dreamer.utils.run_environment import result_code_version as _rcv
    return _rcv()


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
    """
    Builds **one** flat :class:`TrajectoryDTO` **per constant** from a handler.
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
    under the same key Tier-2 would use). A joint target's row always also carries
    ``joint_forms`` and ``joint_delta``.

    When only the start shifted one step along the direction identified a
    constant (vanishing column entry at the original start), an extra row for the
    shifted start follows that constant's row (own trajectory id,
    ``original_start_point`` set). An identified scalar row is also recorded for
    the shard consolidation pass when search results are exported.

    :param handler: Handler of the trajectory (its walk is shared by all constants).
    :param cmf_id: Id of the CMF.
    :param shard_id: Id of the shard.
    :param cmf_name: Name of the CMF (part of the trajectory id).
    :param shard_encoding_str: Canonical sign-vector string of the shard (part of the trajectory id).
    :param start: Start point (``Position``).
    :param direction: Direction (``Position``).
    :param constants: Iterable of :class:`Constant` objects (preferred) or sympy
        expressions.  ``None`` falls back to ``handler.constant()``.
    :param compute_recurrence: Also populate ``recurrence_relation`` / order
        (constant-independent; computed once, duplicated on each row).
    :param extra_metrics: Additional registry attribute names to compute
        synchronously into each row's ``extra`` (per constant).
    :return: One :class:`TrajectoryDTO` per constant (plus any shifted-start rows), in *constants* order.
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
    type2_source = getattr(getattr(handler, "_searchable", None), "type2_source", None)
    fingerprint = tier1_config_fingerprint(handler.walk_depth(), walk_type=walk_type)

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
        if ided and not is_joint_value(c_sympy) and config.system.EXPORT_SEARCH_RESULTS:
            # shard consolidation pass: this row's columns to the shard's temporary folder (no-op when off)
            from dreamer.search.searchers.shard_consolidation import record_columns
            record_columns(handler, info.get("identification_result"), trajectory_id=trajectory_id,
                           constant_name=c_name,
                           output_path=os.path.join(config.system.EXPORT_SEARCH_RESULTS, f"{shard_id}.jsonl"))
        if extra:
            extra["fingerprints"] = computed_fingerprints(extra, walk_depth, walk_type)
        if type2_source is not None:
            # A converted type-2 request: the ray in the requested (type-2) coordinates.
            extra = dict(extra or {})
            extra["type2"] = type2_source.row_entry(start_t, dir_t)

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
            config_fingerprint=str(fingerprint),
            tier1_depth=fingerprint.depth_record(),
            projection_column=handler.projection_column(),
            recurrence_relation=recurrence_relation,
            recurrence_order=recurrence_order,
            identify_reason=info.get("identify_reason"),
            delta_depth=info.get("delta_depth"),
            identify_digits=info.get("identify_digits"),
            identify_excess=info.get("identify_excess"),
            identify_line_deficit=info.get("identify_line_deficit"),
            measured_digits_per_step=info.get("measured_digits_per_step"),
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
                s_extra["fingerprints"] = computed_fingerprints(s_extra, int(shifted.walk_depth()), walk_type)
            s_fingerprint = tier1_config_fingerprint(shifted.walk_depth(), walk_type=walk_type)
            dtos.append(TrajectoryDTO(
                trajectory_id=derive_trajectory_id(shard_id, cmf_name, shard_encoding_str, s_start, dir_t),
                cmf_id=cmf_id, shard_id=shard_id, constant=c_name, start_point=s_start, direction=dir_t,
                identified=bool(s_ided), delta=float(s_delta),
                p_vector=tuple(_pq_to_jsonsafe(x) for x in s_p) if s_p else None,
                q_vector=tuple(_pq_to_jsonsafe(x) for x in s_q) if s_q else None,
                walk_type=walk_type, walk_depth=int(shifted.walk_depth()),
                config_fingerprint=str(s_fingerprint), tier1_depth=s_fingerprint.depth_record(),
                projection_column=shifted.projection_column(),
                identify_reason=s_info.get("identify_reason"), delta_depth=s_info.get("delta_depth"),
                identify_digits=s_info.get("identify_digits"), identify_excess=s_info.get("identify_excess"),
                identify_line_deficit=s_info.get("identify_line_deficit"),
                measured_digits_per_step=s_info.get("measured_digits_per_step"), code_version=result_code_version(),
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
    Lazily computed attributes of one CMF trajectory: the walk of its trajectory matrix, identification of the target
    constant (p/q forms), δ, spectral (Poincaré eigenvalue) and recurrence attributes, and joint-target attributes.
    Nothing is computed at ``__init__``. Each method computes on first call and caches the result; walk products are
    stored per depth and later depths continue from them (see "Walk checkpoints").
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
        Creates the handler; nothing is computed yet.
        :param traj_matrix: Symbolic d×d trajectory matrix M(n) (ramanujantools ``Matrix``); free parameters (e.g.
            ``z``) must already be substituted for numeric computation.
        :param constant: The target constant this trajectory approximates (e.g. ``sp.pi``, or a ``sympy.Tuple`` for
            a joint target). Required for Tier-1 attributes (``delta``, p/q vectors); may be ``None`` when constants
            are injected later via :meth:`compute_for_constant`.
        :param walk_depth: Default number of recurrence steps for walks.
        :param walk_type: ``1`` → the walk reads ``W^{-T}`` (the dual recurrence, ``M.inv().T``); ``2`` → it reads
            ``W`` directly. When omitted: the per-CMF walk type of ``searchable`` (``use_inv_t``), else
            ``search.DEFAULT_USES_INV_T`` (``True`` → 1, ``False`` → 2); see :mod:`dreamer.utils.walk_type`.
        :param searchable: The ``Searchable`` (typically the ``Shard``) this trajectory was sampled from. When given,
            its form ``cache`` seeds identification and receives new forms, and its joint-forms cache is shared.
        :param cmf: The originating CMF. Enables the exact Poincaré-polynomial eigenvalue path (pFq / Meijer-G) and
            the shifted-start fallback; ``None`` when the handler is built directly from a matrix.
        :param trajectory: The trajectory direction (``Position``) the matrix was built from.
        :param start_point: The start point (``Position``) the matrix was built from.
        """
        self._traj = traj_matrix
        self._cmf = cmf
        self._trajectory = trajectory
        self._start_point = start_point
        self._constant = constant
        self._depth = walk_depth
        self._cache: dict = {}
        if walk_type is None:
            # The searchable's per-CMF walk type (use_inv_t), else the global setting.
            from dreamer.utils.walk_type import searchable_walk_type
            walk_type = searchable_walk_type(searchable)
        self._walk_type = int(walk_type)
        self._searchable = searchable
        self._utility_cache: dict = {}  # separate cache for non-core attributes like p/q vectors
        # Per-instance constant resolution state, so one trajectory's precision escalation never affects another.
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
        # Exact prefix through bad first steps (R61): ``(K, F)`` with F the exact product of the walk's first K
        # factors (M^-T for type 1, M for type 2, each its limit along the ray).  Set only when a numeric walk fails
        # and F is informative (rank ≥ 2); then the checkpoints hold the numeric walk from step K and every reader
        # multiplies F in front of the oriented walk.  See ``dreamer/utils/walk_start.py``.
        self._prefix = None
        self._prefix_tried = False
        # Set when the exact walk is known to be frozen (R90): the start is a pole whose exact limit has rank ≤ 1, or
        # the exact walk product has rank ≤ 1 (no column to normalise).  ``_identification`` then reports
        # ``frozen walk`` instead of ``walk failed``.  ``{"rank", "pole_steps", "depth"}``; see :meth:`_note_frozen`.
        self._frozen_walk = None
        self._no_column_logged = False      # the "Could not normalize" warning is printed once (R90)
        # Why the walk cannot pass its first bad steps when it is not known to be frozen (R93): "prefix undecided",
        # "no exact prefix" (too long / over its time limit) or "singular walk"; set by :meth:`_try_prefix`.
        self._start_failure = None
        self._unwalkable_logged = False     # the ``start_unwalkable`` event is logged once (R93)
        # A quiet handler records but logs no events: the probes behind a suggested start (R93).
        self._quiet = False
        self._prefix_seconds = None         # None = walk_start.WALK_PREFIX_SECONDS
        # Deepest depth whose exact oriented walk product is known to have rank ≥ 2 (so every shallower depth too:
        # the rank never grows with depth); -1 when none.  Reset when an exact prefix restarts the walk.
        self._rank_ge2_depth = -1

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
        """
        Builds a handler by computing ``cmf.trajectory_matrix(trajectory, start_point)``.
        ``walk_depth`` defaults to ``search.DEPTH_FROM_TRAJECTORY_LEN(||traj||, cmf.dim())``
        — the same per-trajectory depth ``Searchable.calc_delta`` uses.

        The matrix build runs under ``system.TRAJECTORY_MATRIX_TIMEOUT_SECONDS`` (default 600 s, R58): a
        trajectory whose symbolic build runs longer is abandoned with a ``trajectory_matrix_timeout`` warning
        event and :class:`TrajectoryMatrixTimeout`, which every caller handles as a failed trajectory.
        :param cmf: The CMF.
        :param trajectory: The trajectory direction (``Position``).
        :param start_point: The start point (``Position``).
        :param constant: The target constant (see ``__init__``).
        :param walk_depth: Walk depth; None for the default above.
        :param walk_type: Walk type (see ``__init__``).
        :param searchable: The searchable the trajectory was sampled from (see ``__init__``).
        :raises TrajectoryMatrixTimeout: When the matrix is not built within the time limit.
        :return: The handler.
        """
        limit = sys_config.TRAJECTORY_MATRIX_TIMEOUT_SECONDS
        try:
            with time_limit(limit):
                tmat = cmf.trajectory_matrix(trajectory, start_point)
        except TimeLimitExceeded:
            msg = (f"trajectory matrix not built within {limit:g} s — trajectory skipped: "
                   f"shard {_shard_label(searchable)}, start={start_point}, direction={trajectory}")
            Logger.event(
                "trajectory_matrix_timeout", msg, Logger.Levels.warning,
                shard=_shard_label(searchable), start=str(start_point), direction=str(trajectory), limit_s=limit,
            )
            raise TrajectoryMatrixTimeout(msg) from None
        # sp.cancel() intentionally NOT called here: the walk and identification work
        # correctly on the unsimplified form, and so does LinearRecurrence.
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
        """
        Returns the core-cache entry ``key``, computing it with ``fn()`` on first use.
        :param key: Cache key.
        :param fn: Zero-argument function computing the value.
        :return: The cached value.
        """
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def __get_utility(self, key: str, fn):
        """
        Returns the utility-cache entry ``key`` (walks, identification, p/q), computing it with ``fn()`` on first use.
        :param key: Cache key.
        :param fn: Zero-argument function computing the value.
        :return: The cached value.
        """
        if key not in self._utility_cache:
            self._utility_cache[key] = fn()
        return self._utility_cache[key]

    def clear_cache(self):
        """Drops all cached core attribute results (δ, spectral, recurrence, ...)."""
        self._cache.clear()

    def clear_utility_cache(self):
        """Drops all cached utility results (walk-derived values, identification, p/q vectors) and the walk products."""
        self._utility_cache.clear()
        self.release_walks()

    # ------------------------------------------------------------------
    #  Walk checkpoints
    # ------------------------------------------------------------------
    #
    # Every walk-based value reads raw products W(d) = M(0)···M(d-1) at a few
    # depths: identification at the pipeline's fit depth (with 0.9N/0.95N/N−1/N); the convergence check
    # at round(c·D) and round(c·D) - 1 for c in DEPTH_CONVERGENCE_THRESHOLD; δ
    # at D.  Instead of one independent walk per request, W(d) is stored per depth and a later depth continues
    # from the deepest stored one: W(d) = W(c) · M(c)···M(d-1) — exact rational
    # arithmetic, so the result equals a walk from 0.
    #
    # A walk also records, for free, every Tier-1 depth that lies on its way
    # (no extra steps, only a matrix copy each), so the convergence check after
    # a depth-D identification needs no walk at all.  An unidentified
    # trajectory walks only the identification depths.

    def _tier1_walk_depths(self) -> set:
        """
        Depths the Tier-1 computation reads W at (see section comment): the walk depth, the identification pipeline's
        first fit depth N with its convergence depths (0.9N, 0.95N, N−1, N), and the convergence-check depths
        ``round(c·D)`` and ``round(c·D) − 1`` for c in ``search.DEPTH_CONVERGENCE_THRESHOLD``.
        :return: Set of depths.
        """
        depth = int(self._depth)
        fit = int(identification_config.DEPTH_LADDER[0])
        depths = {depth, fit, fit - 1, round(0.9 * fit), round(0.95 * fit)}
        for coef in search_config.DEPTH_CONVERGENCE_THRESHOLD:
            d = round(coef * depth)
            depths.update((d, max(d - 1, 0)))
        return depths

    def _numeric_walk_possible(self) -> bool:
        """
        Whether the trajectory matrix can be walked numerically (exact FLINT rationals) from n = 0.
        :return: True for a numeric walk, False when symbolic entries remain.
        """
        # The matrix never changes, and the check walks every entry's free symbols (it ran once per depth in a δ
        # sequence, R79), so it is computed once.
        cached = getattr(self, "_numeric_walk_cached", None)
        if cached is None:
            cached = self._numeric_walk_cached = bool(self._traj._is_numeric_walk({n: 1}, {n: 0}))
        return cached

    def _try_prefix(self) -> bool:
        """
        After a failed numeric walk: builds the exact prefix through the bad first steps (R61), once. On success the
        walk products, the projection column and walk-derived caches are reset so the walk restarts from step K.
        :return: ``True`` when an informative prefix (rank ≥ 2) was set and the walk can be retried; ``False`` when
            there is none (no bad step, frozen, too long, symbolic walk, or the walk already has one).
        """
        if self._prefix_tried or not self._numeric_walk_possible():
            return False
        self._prefix_tried = True
        from dreamer.utils.time_limit import TimeLimitExceeded, time_limit
        from dreamer.utils.walk_start import WALK_PREFIX_SECONDS, PrefixUndecided, SingularWalk, walk_prefix
        limit = WALK_PREFIX_SECONDS if self._prefix_seconds is None else self._prefix_seconds
        steps: list = []         # the bad steps, filled by walk_prefix (not computed again for the log, review 7)
        try:
            with time_limit(limit):
                got = walk_prefix(self._traj, self.walk_type(), steps_out=steps)
        except TimeLimitExceeded:
            self._start_failure = ("no exact prefix", f"the exact walk prefix was not built within {limit:g} s")
            return False
        except PrefixUndecided as e:
            self._start_failure = ("prefix undecided", str(e))
            return False
        except SingularWalk as e:
            self._start_failure = ("singular walk", str(e))
            return False
        except Exception as e:  # noqa: BLE001 — no exact prefix: the walk fails as before
            self._start_failure = ("no exact prefix", str(e))
            return False
        if got is None:
            return False
        rank = got[1].rank()
        if rank < 2:
            self._note_frozen(rank, pole_steps=steps or list(range(got[0])))
            return False
        self._prefix = got
        self._rank_ge2_depth = -1
        self._checkpoints.clear()
        self._rt_checkpoints.clear()
        self._projection_column = None
        for key in [k for k in self._utility_cache if k.startswith(("walked_", "effective_walk_"))]:
            del self._utility_cache[key]
        return True

    def _note_frozen(self, rank: int, pole_steps: Optional[list] = None, depth: Optional[int] = None) -> None:
        """
        Records that the exact walk is frozen (R90) and logs it once, as a ``frozen_walk`` warning event.
        :param rank: Rank of the exact prefix (``pole_steps`` given) or of the exact walk product at ``depth``.
        :param pole_steps: The start's pole / singular steps, when the frozen prefix was found there.
        :param depth: The depth whose walk product has rank ``rank`` (when no column could be normalised).
        """
        if getattr(self, "_frozen_walk", None) is not None:
            return
        self._frozen_walk = {"rank": int(rank), "pole_steps": pole_steps, "depth": depth}
        fields = {"rank": int(rank), "pole_steps": pole_steps, "depth": depth, "walk_type": self.walk_type()}
        if pole_steps is not None:
            what = (f'start on a pole (step(s) n = {pole_steps}); the exact limit through it has rank {rank}: the '
                    f'walk is frozen (every depth gives the same point)')
        else:
            what = (f'the exact walk product has rank {rank} at depth {depth} (a singular step): the walk is frozen '
                    f'and no column can be read')
        if self._quiet:
            return
        hint = 'choose another start or direction'
        if self._start_point is not None and self._trajectory is not None:
            fields.update(start=str(self._start_point), direction=str(self._trajectory))
            hint = self._suggestion(fields)
        Logger.event('frozen_walk', f'{what}; {hint}. {self._trajectory_repr()}', Logger.Levels.warning, **fields)

    def _suggestion(self, fields: dict) -> str:
        """
        The nearest start on this ray that walks (R93), for a warning event: adds ``suggested_k`` (``None`` when there
        is none within ``walk_start.MAX_SUGGEST_STEPS``) and ``suggested_start`` to ``fields``.  The start is never
        moved; this only tells the user where the ray can be walked from.
        :param fields: The event's fields (updated in place).
        :return: The hint sentence for the message.
        """
        from dreamer.utils import walk_start
        got = self._nearest_walkable_start()
        if got is None:
            fields["suggested_k"] = None
            return (f'no start + k·direction with k ≤ {walk_start.MAX_SUGGEST_STEPS} walks; choose another start '
                    f'or direction')
        k, start = got
        fields.update(suggested_k=k, suggested_start=str(start))
        return f'the nearest start on this ray that walks is start + {k}·direction = {start}'

    def _note_unwalkable(self) -> None:
        """
        The walk cannot pass its first bad steps and is not known to be frozen (R93): its exact prefix cannot be
        decided (``PrefixUndecided``), built (too long, over its time limit) or the walk is singular at every step.
        Logs one ``start_unwalkable`` warning event with the reason and the nearest start on the ray that walks; the
        row stays ``walk failed`` and the start is not moved.
        """
        if (self._start_failure is None or self._unwalkable_logged or self._quiet
                or getattr(self, "_frozen_walk", None) is not None):
            return
        self._unwalkable_logged = True
        reason, detail = self._start_failure
        fields = {"reason": reason, "detail": detail, "walk_type": self.walk_type()}
        hint = 'choose another start or direction'
        if self._start_point is not None and self._trajectory is not None:
            fields.update(start=str(self._start_point), direction=str(self._trajectory))
            hint = self._suggestion(fields)
        Logger.event('start_unwalkable', f'the walk cannot start ({reason}: {detail}); the start is not moved; '
                                         f'{hint}. {self._trajectory_repr()}', Logger.Levels.warning, **fields)

    def _start_reported(self) -> bool:
        """:return: Whether a ``frozen_walk`` or ``start_unwalkable`` event already told why this walk fails."""
        return getattr(self, "_frozen_walk", None) is not None or getattr(self, "_unwalkable_logged", False)

    def _probe_handler(self, k: int) -> "TrajectoryAttributesHandler":
        """
        A quiet handler of the same ray from ``start + k·direction`` (R93).  Its matrix is this trajectory's
        ``M(n + k)`` (the step matrix of the ray from ``start + k·direction``, in RT's factored form), so no new
        trajectory-matrix build is needed.
        :param k: Steps along the ray (≥ 1).
        :return: The handler (no events; its exact prefix capped at ``walk_start.SUGGEST_PREFIX_SECONDS``).
        """
        from ramanujantools import Position
        from dreamer.utils import walk_start
        start = Position({s: self._start_point[s] + k * self._trajectory[s] for s in self._start_point})
        probe = TrajectoryAttributesHandler(self._traj.subs({n: n + k}).factor(), walk_depth=self._depth,
                                            walk_type=self.walk_type(), trajectory=self._trajectory,
                                            start_point=start)
        probe._quiet = True
        probe._prefix_seconds = walk_start.SUGGEST_PREFIX_SECONDS
        return probe

    def _start_walk_failure(self) -> Optional[str]:
        """
        Whether this walk can start (R93): a short exact walk (``walk_start.START_PROBE_DEPTH`` steps past the exact
        prefix, if any) through the R61 prefix.
        :return: ``None`` when it walks; else ``"frozen walk"`` (rank ≤ 1 prefix or product), the
            :meth:`_try_prefix` reason, or ``"walk failed"`` (any other failure, e.g. a singular type-1 product).
        """
        from dreamer.utils import walk_start
        if not self._numeric_walk_possible():
            return None
        depth = walk_start.START_PROBE_DEPTH
        try:
            try:
                self._extend_checkpoints([depth])
            except ValueError:
                if self._prefix is None:
                    raise
                depth += self._prefix[0]                    # the prefix is longer than the probe: walk past it
                self._extend_checkpoints([depth])
            w = self._checkpoints[depth]
            if self.walk_type() == 1:
                w.inv()                                     # a singular product: nothing to invert
        except ZeroDivisionError:
            if getattr(self, "_frozen_walk", None) is not None:
                return "frozen walk"
            return self._start_failure[0] if self._start_failure is not None else "walk failed"
        except Exception:  # noqa: BLE001 — any other failure: the walk cannot start
            return "walk failed"
        rank = self._frozen_product_rank(depth)
        if rank is not None:
            self._note_frozen(rank, depth=depth)
            return "frozen walk"
        return None

    def _nearest_walkable_start(self):
        """
        The nearest start ``start + k·direction``, ``1 ≤ k ≤ walk_start.MAX_SUGGEST_STEPS``, from which this ray walks
        (:meth:`_start_walk_failure` of :meth:`_probe_handler`), computed once (R93).
        :return: ``(k, start)``, or ``None`` when no such ``k`` walks (or the ray is not numeric / not known).
        """
        if "nearest_walkable_start" in self._utility_cache:
            return self._utility_cache["nearest_walkable_start"]
        from dreamer.utils import walk_start
        got = None
        if self._start_point is not None and self._trajectory is not None and self._numeric_walk_possible():
            for k in range(1, walk_start.MAX_SUGGEST_STEPS + 1):
                try:
                    probe = self._probe_handler(k)
                    if probe._start_walk_failure() is None:
                        got = (k, probe._start_point)
                        break
                except Exception:  # noqa: BLE001 — a probe that cannot run: try the next k
                    continue
        self._utility_cache["nearest_walkable_start"] = got
        return got

    def _note_no_column(self, depth: Optional[int]) -> None:
        """
        No column of the walk product at ``depth`` can be normalised: a frozen walk when the exact product has rank
        ≤ 1 (:meth:`_frozen_product_rank`, recorded by :meth:`_note_frozen`), otherwise the "Could not normalize"
        warning.  Either is logged once per trajectory, not once per depth the identification asks for.  Shared by
        every reader of the walk column (sympy :meth:`_effective_walk_values`, FLINT :meth:`_flint_walk_column`, the
        type-1 δ path), so all of them report a frozen walk the same way.
        :param depth: The walked depth, or None when the matrix was handed in (no exact product to read).
        """
        if getattr(self, "_frozen_walk", None) is not None:
            return                          # already logged as frozen, and a frozen walk prints no warning
        rank = self._frozen_product_rank(depth) if depth is not None else None
        if rank is not None:
            self._note_frozen(rank, depth=depth)
            return
        if getattr(self, "_frozen_walk", None) is not None or getattr(self, "_no_column_logged", False):
            return
        self._no_column_logged = True
        Logger(f'Could not normalize any walk matrix column. Skipping trajectory... {self._trajectory_repr()}',
               Logger.Levels.warning).log()

    def _frozen_product_rank(self, depth: int) -> Optional[int]:
        """
        Rank of the exact oriented walk product at ``depth`` when it is ≤ 1 (R90). The rank never grows with depth
        (``W(d+1) = W(d)·M(d)``), so such a walk is frozen from ``depth`` on.
        Cheap and exact (review 2026-12-24, finding 1: ``fmpq_mat.rank()`` took 67 s at depth 1000 on a 4×4 kite
        product): the rank ≤ 1 test runs on integers (:func:`_rank_if_at_most_one`), at most once per depth range —
        a rank ≥ 2 at depth d answers every depth ≤ d (``_rank_ge2_depth``).
        Walk type 1 is never frozen here: when W(d) is invertible the oriented product is F·W(d)⁻ᵀ with W(d)⁻ᵀ
        invertible, so its rank is rank F — the full size n ≥ 2 without a prefix (F = I), and ≥ 2 with one
        (:meth:`_try_prefix` keeps only prefixes of rank ≥ 2); when W(d) is singular there is no type-1 product.
        So type 1 returns None without computing the inverse.
        :param depth: A walked depth.
        :return: The rank (0 or 1), or ``None`` when it is ≥ 2 or cannot be read exactly (symbolic walk, no stored
            product, walk type 1).
        """
        if self.walk_type() != 2 or depth <= getattr(self, "_rank_ge2_depth", -1):
            return None
        if not self._numeric_walk_possible() or depth not in self._checkpoints:
            return None
        rank = _rank_if_at_most_one(self._prefixed(self._checkpoints[depth]))
        if rank is None:
            self._rank_ge2_depth = max(getattr(self, "_rank_ge2_depth", -1), depth)
        return rank

    def _retry_with_prefix(self, fn):
        """
        Runs ``fn()``; on a pole / singular step (``ZeroDivisionError``) retries once with the exact prefix (R61).
        :param fn: Zero-argument function walking the trajectory.
        :raises ZeroDivisionError: When the walk fails and no informative prefix exists.
        :return: What ``fn`` returns.
        """
        try:
            return fn()
        except ZeroDivisionError:
            if not self._try_prefix():
                self._note_unwalkable()
                raise
            return fn()

    def _prefixed(self, mat):
        """
        Puts the exact prefix in front of a matrix.
        :param mat: FLINT matrix (oriented walk product or column).
        :return: ``F · mat`` when the walk has an exact prefix (R61), else ``mat``.
        """
        if self._prefix is None:
            return mat
        from ramanujantools.flint_core import NumericMatrix
        return NumericMatrix(self._prefix[1]) * mat

    def _extend_checkpoints(self, targets: list) -> None:
        """
        Makes W(d) available for every depth in ``targets``.
        With an exact prefix ``(K, F)`` (R61) the checkpoints hold the numeric walk from step K,
        ``W'(d) = M(K)···M(d-1)``; readers put ``F`` in front of the oriented walk (:meth:`_prefixed`).
        :param targets: Depths, sorted ascending, each >= 0.
        """
        if not self._numeric_walk_possible():
            # Symbolic leftovers (not expected for CMF trajectories): one plain
            # walk from 0, no continuation.
            missing = [d for d in targets if d not in self._rt_checkpoints]
            if missing:
                for d, w in zip(missing, self._traj.walk({n: 1}, missing, {n: 0})):
                    self._rt_checkpoints[d] = w
            return
        self._retry_with_prefix(lambda: self._extend_numeric(targets))

    def _extend_numeric(self, targets: list) -> None:
        """
        Numeric part of :meth:`_extend_checkpoints` (walk from step 0, or from step K after a prefix). Continues from
        the deepest stored product at or below the first missing depth and also stores every Tier-1 depth passed on
        the way.
        :param targets: Depths, sorted ascending.
        :raises ValueError: When a depth lies below the exact prefix length.
        """
        from ramanujantools import Position
        from ramanujantools.flint_core import NumericMatrix

        first = 0 if self._prefix is None else self._prefix[0]
        missing = [d for d in targets if d not in self._checkpoints]
        if not missing:
            return
        if any(d < first for d in missing):
            raise ValueError(f"depth below the exact prefix length {first} {self._trajectory_repr()}")
        if first in missing:
            self._checkpoints[first] = NumericMatrix.eye(self._traj.rows)
            missing.remove(first)
            if not missing:
                return
        lo, hi = missing[0], missing[-1]
        base = max((c for c in self._checkpoints if c <= lo), default=first)
        free = {d for d in self._tier1_walk_depths() if base < d <= hi}
        depths = sorted((set(missing) | free) - set(self._checkpoints))
        segment = NumericMatrix.walk(
            self._traj, Position({n: 1}), [d - base for d in depths], Position({n: base}),
        )
        prefix = self._checkpoints.get(base)
        for d, w in zip(depths, segment):
            self._checkpoints[d] = w if prefix is None else prefix * w

    def _raw_walks(self, depths) -> dict:
        """
        Raw walk products for several depths (ramanujantools ``Matrix``, before any ``inv().T``). For walk type 2
        the exact prefix, if any, is already in front.
        Raises whatever the walk raises (e.g. ``ZeroDivisionError`` at a singular step); callers handle it.
        :param depths: Depths wanted.
        :return: ``{d: W(d)}``.
        """
        wanted = sorted({int(d) for d in depths})
        self._extend_checkpoints(wanted)
        out = {}
        for d in wanted:
            if d not in self._rt_checkpoints:
                w = self._checkpoints[d]
                if self.walk_type() == 2:
                    w = self._prefixed(w)        # type 1 puts F in front after inverting (_inverse_transpose)
                self._rt_checkpoints[d] = w.to_rt()
            out[d] = self._rt_checkpoints[d]
        return out

    def release_walks(self) -> None:
        """
        Drops every stored walk product and walk-derived cache entry.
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
        """
        Human-readable ``start`` / ``direction`` for diagnostic logs.
        Every failure/skip log in this handler appends this so a problematic trajectory can be reproduced from the
        logs. Falls back to the matrix shape when the handler was built directly from a matrix.
        :return: The description.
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
        """
        The trajectory matrix used by recurrence-level attributes.
        For ``walk_type == 1`` this is ``M.inv().T`` (the dual recurrence); for ``walk_type == 2`` it is ``M`` itself.
        Recurrence-level attributes (linear recurrence, companion, symbolic eigenvalues, coboundary rank) operate on
        this.
        It must **not** mutate ``self._traj``: ``trajectory_matrix`` (raw ``M``) and the walk paths read
        ``self._traj`` directly and rely on it staying raw (reassigning it here made the result depend on which
        attribute was computed first).
        :return: The typed trajectory matrix.
        """
        if self.walk_type() == 1:
            return self._traj.inv().T
        return self._traj

    def traj_size(self) -> int:
        """
        :return: Dimension d of the trajectory matrix.
        """
        return self._traj.shape[0]

    def _walked_matrix(self, depth: int) -> Optional[Matrix]:
        """
        Walks M to ``depth``, then applies ``inv().T`` when ``walk_type == 1``. Cached per depth.
        A failed walk (e.g. ``ZeroDivisionError`` on a degenerate trajectory, or a singular product when the inverse
        is needed) is logged as a warning; downstream methods propagate the ``None`` to skip the trajectory.
        :param depth: Walk depth.
        :return: The oriented walk matrix, or None when the walk fails.
        """
        def compute():
            """Walks and orients; logs and returns None on failure."""
            try:
                walked = self._raw_walks([depth])[depth]
                return walked if self.walk_type() == 2 else self._inverse_transpose(depth, walked)
            except Exception as e:
                Logger(
                    f'Walk failed at depth {depth}: {e} {self._trajectory_repr()}',
                    Logger.Levels.warning,
                ).log()
                return None
        return self.__get_utility(f"walked_{depth}", compute)

    def _inverse_transpose(self, depth: int, walked: Matrix) -> Matrix:
        """``W(depth)^{-T}`` as a ramanujantools ``Matrix`` — exactly ``walked.inv().T``.

        For a numeric walk it inverts the stored FLINT checkpoint (``fmpq_mat``)
        instead of the sympy copy: 1.3–2.3× faster including the conversion back
        (R30, ``context/investigations/big_walk_memory`` §7).  Symbolic walks use
        sympy.  Raises ``ZeroDivisionError`` (FLINT) or sympy's
        ``NonInvertibleMatrixError`` when ``W`` is singular; callers catch both.

        :param depth: Walk depth of *walked*.
        :param walked: ``W(depth)`` as returned by :meth:`_raw_walks`.
        :return: ``W(depth)^{-T}`` (with the exact prefix in front, if any).
        """
        if self._numeric_walk_possible() and depth in self._checkpoints:
            from ramanujantools.flint_core import NumericMatrix

            def compute():
                """Inverts the FLINT checkpoint (with the prefix retry)."""
                self._extend_checkpoints([depth])
                return self._prefixed(NumericMatrix(self._checkpoints[depth].inv().transpose())).to_rt()
            return self._retry_with_prefix(compute)
        return walked.inv().T

    def _type1_raw_column(self, depth: int):
        """Column ``j`` of ``W(depth)^{-T}`` from the FLINT checkpoint (numeric walks, walk type 1).

        Column ``j`` of ``W^{-T}`` is ``x`` with ``Wᵀ x = e_j``.  When the
        projection column is already known (it is chosen once, on the first
        walk) this is **one linear solve** — no inverse; otherwise the FLINT
        inverse is computed once and the column is chosen from it by
        :meth:`_projection_column_rule` (and stored).  Exact rationals
        throughout, so the result equals sympy's ``inv().T`` column bit for bit;
        6–12× faster than the sympy path on 2F1–8F7 (R30).

        :param depth: Walk depth.
        :return: ``(raw column as a list of fmpq, column index)``; ``(None, None)``
            when no column is normalisable.
        :raises ZeroDivisionError: the walk hits a pole or ``W`` is singular.
        """
        return self._retry_with_prefix(lambda: self._type1_raw_column_once(depth))

    def _type1_raw_column_once(self, depth: int):
        """
        One attempt of :meth:`_type1_raw_column` (no prefix retry).
        :param depth: Walk depth.
        :return: ``(raw column, column index)`` or ``(None, None)``.
        """
        from flint import fmpq_mat

        self._extend_checkpoints([depth])
        W = self._checkpoints[depth]
        d = W.nrows()
        col_index = self._projection_column
        if col_index is None:
            S = self._prefixed(W.inv().transpose())
            col_index = self._projection_column_rule([[S[i, j] for i in range(d)] for j in range(d)])
            if col_index is None:
                return None, None
            self._projection_column = col_index
            return [S[i, col_index] for i in range(d)], col_index
        x = self._prefixed(W.transpose().solve(fmpq_mat(d, 1, [int(i == col_index) for i in range(d)])))
        return [x[i, 0] for i in range(d)], col_index

    def _initial_values(self) -> Optional[Matrix]:
        """
        The ``[[p], [q]]`` initial-values matrix for the ``Limit`` machinery.
        ``None`` is the signal that nothing should be computed for this trajectory — every ``Limit``-based caller
        (:meth:`_limits`, :meth:`gcd_slope`) treats it as "skip".
        :return: A ``2×d`` matrix whose rows are the identified p/q projection vectors, or ``None`` when the
            trajectory is not identified.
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
        The ramanujantools ``LinearRecurrence`` built from the typed trajectory matrix (see
        :attr:`trajectory_matrix_typed`), with relation ``[a_0(n), a_1(n), ..., a_d(n)]`` where
        ``Σ a_i(n) · f(n-i) = 0``. The recurrence attributes (order, relation, degrees, formula, asymptotics) read it.
        :return: The linear recurrence.
        """
        def _build():
            """Builds the recurrence from the unsimplified typed matrix."""
            # No sp.cancel() here: LinearRecurrence extracts recurrence coefficients correctly from the
            # unsimplified symbolic matrix.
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
        :return: The companion matrix of the typed trajectory matrix.
        """
        return self.__get("companion", lambda: self.trajectory_matrix_typed.as_companion())

    # ==================================================================
    #  RECURRENCE FORMULA ATTRIBUTES
    # ==================================================================

    def order(self) -> int:
        """
        Order d of the recurrence.
        d=2 → f(n) depends on f(n-1) and f(n-2).
        :return: The order.
        """
        return self.__get("order", lambda: self.linear_recurrence().order())

    def relation(self) -> list:
        """
        Raw recurrence relation [a_0(n), a_1(n), ..., a_d(n)].

        These define:  Σ a_i(n) · f(n-i) = 0
        i.e.:  a_0(n)·f(n) + a_1(n)·f(n-1) + ... + a_d(n)·f(n-d) = 0

        Rearranging: f(n) = -[a_1(n)·f(n-1) + ... + a_d(n)·f(n-d)] / a_0(n)
        :return: The relation coefficients.
        """
        return self.__get("relation", lambda: self.linear_recurrence().relation)

    def recurrence_coeffs(self) -> list:
        """
        The 'friendly' coefficients [c_1(n), ..., c_d(n)] such that:
            f(n) = c_1(n)·f(n-1) + c_2(n)·f(n-2) + ... + c_d(n)·f(n-d)

        Derived from the last column of the companion matrix (bottom to top), each simplified.
        :return: The coefficients.
        """
        def compute():
            """Simplified last-column entries of the companion, bottom to top."""
            C = self.companion()
            d = self.order()
            return [sp.simplify(C[d - i, -1]) for i in range(1, d + 1)]
        return self.__get("recurrence_coeffs", compute)

    def coeff_degrees(self) -> list:
        """
        Polynomial degrees of the relation coefficients.
        :return: ``LinearRecurrence.degrees()``: the degrees of [a_0, ..., a_d].
        """
        return self.__get("coeff_degrees", lambda: self.linear_recurrence().degrees())

    def formula_str(self) -> str:
        """
        Human-readable recurrence formula.
        :return: ``str(LinearRecurrence)``: Σ a_i(n)·p(n-i) = 0.
        """
        return self.__get("formula_str", lambda: str(self.linear_recurrence()))

    # ==================================================================
    #  EIGENVALUES
    # ==================================================================

    def sorted_eigenvalues(self) -> list:
        """
        Poincaré eigenvalues of the walked step (M for walk type 2, M^{-T} for walk type 1), sorted by |λ| descending.
        These are the leading coefficients μ of the eigenvalue branches λ(n) ~ μ·n^s of the top growth class (the
        asymptotic limit of the charpoly as n → ∞), zero roots removed.

        pFq and Meijer-G (:func:`dreamer.utils.identification.eigen.has_exact_path`): the exact Poincaré polynomial
        (:meth:`_exact_poincare_eigenvalues`; Newton–Puiseux, certified FLINT roots) — milliseconds, and the same
        numbers as ramanujantools' default ``Matrix.sorted_eigenvals`` wherever that one is not degenerate (it returns
        zeros when every branch decays; R55).  Other CMFs: the default (symbolic) method, except for step matrices
        larger than :data:`LARGE_EIGEN_MATRIX`, where it can take minutes to hours per trajectory — those get a warning
        event and no eigenvalues unless ``identification.EIGEN_DEFAULT_FOR_LARGE`` is on.
        :return: List of sympy numbers (empty when skipped).
        """
        def compute() -> list:
            """Exact path, else the default method (skipped for large matrices)."""
            from dreamer.utils.identification import eigen
            exact_family = self._cmf is not None and eigen.has_exact_path(self._cmf)
            if exact_family:
                fast = self._exact_poincare_eigenvalues()
                if fast is not None:
                    return fast
            size = self._traj.shape[0]                  # step-matrix size (a property of the matrix itself)
            if size > LARGE_EIGEN_MATRIX and not bool(identification_config.EIGEN_DEFAULT_FOR_LARGE):
                _warn_large_eigen(self._cmf, size, exact_family)
                return []
            return self.trajectory_matrix_typed.sorted_eigenvals()
        return self.__get("sorted_eigenvalues", compute)

    def _poincare_polynomial(self, force: bool = False):
        """
        Exact Poincaré polynomial of the walked step (``dreamer.utils.identification.eigen``), cached. Failures are
        logged at debug level and give None.
        Roots are the Poincaré eigenvalues of ``M`` (walk type 2) or of ``M^{-T}`` (walk type 1, reciprocal roots).
        pFq and Meijer-G use it by default (:func:`~dreamer.utils.identification.eigen.has_exact_path`;
        degree-balanced / tropical limit, exact FLINT arithmetic); with ``force`` also any other rational step matrix.

        :param force: Use the exact path for a CMF of another family too.
        :return: ``fmpq_poly``, or None when not applicable (another family without ``force``, or only the slow Newton
            path would apply to a large matrix).
        """
        key = "poincare_polynomial_forced" if force else "poincare_polynomial"

        def compute():
            """The exact polynomial, or None."""
            from dreamer.utils.identification import eigen
            try:
                if self._cmf is not None and self._start_point is not None and self._trajectory is not None \
                        and eigen.has_exact_path(self._cmf):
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
        """
        Exact eigen data for the identification pipeline, per ``identification.EIGEN`` ('auto' | 'off' | 'force').
        :raises ValueError: When ``identification.EIGEN`` has another value.
        :return: :class:`~dreamer.utils.identification.pipeline.EigenInfo` or None.
        """
        mode = str(identification_config.EIGEN)
        if mode == "off":
            return None
        from dreamer.configs.identification import EIGEN_CHOICES
        if mode not in EIGEN_CHOICES:
            raise ValueError(f"identification.EIGEN must be 'auto', 'off' or 'force', got {mode!r}")
        P = self._poincare_polynomial(force=(mode == "force"))
        if P is None:
            return None
        from dreamer.utils.identification import eigen, pipeline as pl
        return pl.EigenInfo(top_tie=eigen.top_tie(P), unit_levels=tuple(eigen.digit_levels(P, 1)))

    def _exact_poincare_eigenvalues(self) -> Optional[list]:
        r"""
        Poincaré eigenvalues of a pFq / Meijer-G trajectory from the exact Poincaré polynomial (certified FLINT roots
        at 200 bits, zero roots dropped). Exact also on directions with a zero component and on repeated or ± roots.
        For ``walk_type == 1`` the roots are those of ``M^{-T}`` (reciprocals of ``M``'s), as in the generic path.
        :return: The eigenvalues as sympy numbers sorted by |λ| descending (with multiplicity), or ``None`` when not
            applicable or on failure, so the caller falls back.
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
        dedup) or at the storage boundary.
        :param e: The eigenvalue (sympy expression).
        :param dps: Evaluation precision in decimal digits.
        :return: ``|e|`` as a sympy ``Float``; ``sp.oo`` when it cannot be evaluated, so callers can apply a
            finiteness filter.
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
        :param x: Positive value.
        :param dps: Evaluation precision in decimal digits.
        :return: ``log10(x)``.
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
        :return: List of ``(λᵢ, λⱼ, |λᵢ|, |λⱼ|)`` tuples.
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
        :return: List of natural-log ratios (empty without eigenvalues).
        """
        def compute():
            """Natural-log ratios of the dominant norm to each non-zero subdominant norm."""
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
        :return: The gap, or None with fewer than two eigenvalues.
        """
        def compute():
            """Difference of the two largest moduli."""
            eigs = self.sorted_eigenvalues()
            if len(eigs) >= 2:
                return float(self._eigenvalue_norm(eigs[0]) - self._eigenvalue_norm(eigs[1]))
            return None
        return self.__get("spectral_gap", compute)

    # ==================================================================
    #  WALKING — LIMIT
    # ==================================================================

    def constant(self) -> sp.Expr:
        """
        :return: The target constant that this trajectory is approximating (e.g., π), or None.
        """
        return self._constant

    def walk_type(self) -> int:
        """
        :return: The walk type (1 or 2) of this handler.
        """
        return self._walk_type

    def walk_depth(self) -> int:
        """
        :return: The walk depth this handler walks the trajectory matrix to.
        """
        return self._depth

    def projection_column(self) -> Optional[int]:
        """
        The walk-matrix column index used to project the p/q vectors.
        Tier-1 attribute, persisted on the DTO so a stored result can be
        reconstructed exactly: the same column must be used as the
        ``Limit.final_projection`` to recover the identical p_n / q_n sequence.

        Selected on first walk (see :meth:`_select_projection_column`); this
        triggers that selection if it has not run yet.  It is geometry, chosen
        independently of identification, so it can be set even for an
        unidentified trajectory.
        :return: The column index; ``None`` only when the walk failed / no column was normalisable.
        """
        if self._projection_column is None:
            self._effective_walk_values(self._depth)
        return self._projection_column

    def _select_projection_column(self, walked: sp.Matrix) -> Optional[int]:
        """
        Picks the walk-matrix column index to project p/q onto.
        Skips columns with a zero top entry (cannot normalise without dividing by zero), prefers a column with *no*
        zero entries, and otherwise falls back to the first normalisable column.
        :param walked: The (oriented) walk matrix.
        :return: The column index, or ``None`` when no column is normalisable.
        """
        return self._projection_column_rule([list(walked.col(j)) for j in range(sp.shape(walked)[1])])

    @staticmethod
    def _projection_column_rule(columns: list) -> Optional[int]:
        """
        The column rule of :meth:`_select_projection_column` on raw columns.
        Normalising a column by its (non-zero) top entry does not change which
        entries are zero, so the rule needs no division.

        :param columns: Columns as sequences of exact entries (sympy or FLINT ``fmpq``).
        :return: Column index, or ``None`` when every top entry is zero.
        """
        def is_zero(v):
            """Whether an exact entry (sympy or FLINT) is zero."""
            return bool(v.is_zero) if isinstance(v, sp.Basic) else v == 0

        first_normalizable = None
        for j, col in enumerate(columns):
            if is_zero(col[0]):
                continue
            if first_normalizable is None:
                first_normalizable = j
            if not any(is_zero(v) for v in col):
                return j  # no-zero column preferred
        return first_normalizable

    def _effective_walk_values(
        self, depth: Optional[int] = None, walk_matrix: Optional[sp.Matrix] = None,
    ) -> Tuple[Optional[list], Optional[int]]:
        """
        Returns the normalised walk column (divided by its top entry) used for p/q projection, and its index.
        The column index is selected **once** (the first time this runs, during
        identification) via :meth:`_select_projection_column` and stored in
        ``self._projection_column``; every later call reuses it so the manual
        delta path and the ``Limit``-based path (which gets ``final_projection =
        e_{column}``) read the *same* column (the ``Limit`` default, the last
        column, can be degenerate).

        Pass ``depth`` to walk internally (cached; for ``walk_type==1`` the column
        of ``W^{-T}`` comes from the FLINT walk product — one solve once the
        column is known, see :meth:`_type1_raw_column`).  ``walk_matrix`` may be an already-transformed
        ``Limit.current`` snapshot — used as-is.

        :param depth: Walk depth (default: the handler's walk depth when ``walk_matrix`` is None).
        :param walk_matrix: An already-oriented walk matrix to read instead of walking (not cached).
        :return: ``(column_values, column_index)``; ``(None, None)`` when the walk fails, no column is normalisable,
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

        def no_column():
            """Logs that no column is normalisable (:meth:`_note_no_column`); returns ``(None, None)``."""
            self._note_no_column(depth if walk_matrix is None else None)
            return None, None

        def degenerate(col_index):
            """Logs (debug) that the projection column has a zero top entry at this depth; returns ``(None, None)``."""
            # The established projection column is degenerate at this depth —
            # a legitimate, non-fatal outcome (e.g. a non-converging tail).
            Logger(
                f'Projection column {col_index} is degenerate at depth {depth}; '
                f'skipping this depth. {self._trajectory_repr()}',
                Logger.Levels.debug,
            ).log()
            return None, None

        def compute_numeric():
            """The normalised column of a numeric walk, from the FLINT column (:meth:`_flint_walk_column`)."""
            col, col_index = self._flint_walk_column(depth)
            if col is None:
                return None, None
            return [sp.Rational(int(v.p), int(v.q)) for v in col], col_index

        def compute():
            """The normalised column from the oriented walk matrix (or, for a numeric walk, from the FLINT column)."""
            if walk_matrix is None and self._numeric_walk_possible():
                return compute_numeric()
            walked = walk_matrix if walk_matrix is not None else self._walked_matrix(depth)
            if walked is None:
                return None, None

            col_index = self._projection_column
            if col_index is None:
                col_index = self._select_projection_column(walked)
                if col_index is None:
                    return no_column()
                self._projection_column = col_index

            top = walked[0, col_index]
            if top.is_zero:
                return degenerate(col_index)

            return [item / top for item in walked.col(col_index)], col_index

        if walk_matrix is not None:
            return compute()
        return self.__get_utility(f"effective_walk_{depth}", compute)

    def _flint_walk_column(self, depth: int) -> Tuple[Optional[list], Optional[int]]:
        """
        The normalised projection column of a numeric walk as exact FLINT rationals (R89): the values of
        :meth:`_effective_walk_values`, without converting the walk product to sympy (``to_rt``) and back.

        Walk type 1: column ``j`` of ``W^{-T}`` (:meth:`_type1_raw_column`, one solve once the column is known).  Walk
        type 2: column ``j`` of the FLINT checkpoint ``W`` (with the exact prefix in front).  The column index is chosen
        once, by :meth:`_projection_column_rule` on the first depth asked for, exactly as on the sympy matrix.  Cached
        per depth (key ``effective_walk_flint_<depth>``, released with the other walk caches).
        :param depth: Walk depth (the walk must be numeric, :meth:`_numeric_walk_possible`).
        :return: ``(column as a list of fmpq divided by its top entry, column index)``; ``(None, None)`` when the walk
            fails, no column is normalisable, or the chosen column is degenerate at this depth (logged as by
            :meth:`_effective_walk_values`).
        """
        def walk_failed(e):
            """Logs a failed walk (same message as the sympy path); returns ``(None, None)``."""
            Logger(f'Walk failed at depth {depth}: {e} {self._trajectory_repr()}', Logger.Levels.warning).log()
            return None, None

        def type2_raw():
            """Raw column of the oriented (type-2) FLINT walk product and its index; ``(None, None)`` if none fits."""
            self._extend_checkpoints([depth])
            W = self._prefixed(self._checkpoints[depth])
            d = W.nrows()
            col_index = self._projection_column
            if col_index is None:
                col_index = self._projection_column_rule([[W[i, j] for i in range(d)] for j in range(W.ncols())])
                if col_index is None:
                    return None, None
                self._projection_column = col_index
            return [W[i, col_index] for i in range(d)], col_index

        def compute():
            """Walks (or reads the checkpoint), picks the column, normalises it by its top entry."""
            try:
                raw, col_index = self._type1_raw_column(depth) if self.walk_type() == 1 else type2_raw()
            except Exception as e:  # noqa: BLE001 — every walk failure is a logged skip, as in _walked_matrix
                return walk_failed(e)
            if raw is None:
                self._note_no_column(depth)
                return None, None
            top = raw[0]
            if top == 0:
                Logger(f'Projection column {col_index} is degenerate at depth {depth}; '
                       f'skipping this depth. {self._trajectory_repr()}', Logger.Levels.debug).log()
                return None, None
            return [c / top for c in raw], col_index

        return self.__get_utility(f"effective_walk_flint_{depth}", compute)

    def _final_projection(self) -> Optional[Matrix]:
        """
        The ``final_projection`` (``e_column`` for both p and q) for the ``Limit``.
        Uses the same projection column the manual path selected
        (:meth:`_effective_walk_values`) so ``Limit.as_rational`` reads the
        identical column.  Returns ``None`` (⇒ ramanujantools default, the last
        column) only when no column has been selected yet.

        When the column is already known (selected during identification, or
        seeded from a stored row) it is used directly — no full-depth walk just
        to rediscover it.  Only identified trajectories reach this (``_limits``
        returns early otherwise), and for those the column is non-degenerate at
        the walk depth (δ was computed on it), so the result is unchanged.
        :return: The ``d×2`` projection matrix, or None.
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
        Builds ``Limit`` objects (current = oriented W(d), previous = W(d−1)) at the given depths from the walk
        checkpoints, with the identified p/q as initial values and the projection column as final projection.
        No ``Limit`` is computed for an unidentified trajectory (there are no p/q to use as initial values).
        :param depths: Depth or list of depths.
        :return: One ``Limit`` per depth; ``[]`` when the trajectory is not identified or the walk fails (logged).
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
                for i, (d, l) in enumerate(zip(depths, limits)):
                    limits[i].current = self._inverse_transpose(d, l.current)
            return limits
        except Exception as e:
            Logger(
                f'_limits walk failed at depths={depths}: {e} {self._trajectory_repr()}',
                Logger.Levels.warning,
            ).log()
            return []

    def limit(self, depth: Optional[int] = None) -> float:
        """
        Numerical estimate of L = lim(n→∞) p_n/q_n at the given depth.
        :param depth: Walk depth (default: the handler's walk depth).
        :return: The estimate as a float; ``nan`` when the trajectory is not identified or the walk fails.
        """
        depth = depth or self._depth
        def compute() -> float:
            """The first Limit's float value, or nan."""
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
        Irrationality measure δ at the given depth: ``|p/q − L| = 1 / q^(1+δ)`` with q the reduced denominator.
        δ > 0 along the approximants proves L irrational; δ ≈ −1 is no better than an arbitrary fraction.
        At the handler's walk depth (and unless the row was seeded) this is the identification pipeline's δ, taken at
        its held-out depth after the pipeline's own convergence and digit checks. At any other depth: the convergence
        sanity check, then the δ of the identified form at that depth.
        A joint target always gives ``-inf`` (it is scored by :meth:`joint_delta`).
        :param depth: Walk depth (default: the handler's walk depth).
        :return: δ as a float; ``-inf`` (the non-convergence sentinel) when the walk, identification or the
            convergence check fails.
        """
        depth = depth or self._depth
        if is_joint_value(self._constant):
            return float('-inf')   # a joint target is scored by joint_delta
        def compute() -> float:
            """δ from the pipeline (walk depth) or from the convergence check and :meth:`delta_sequence`."""
            if depth == self._depth and "seeded_identification" not in self._utility_cache:
                # The pipeline checked convergence, digits and the held-out column itself; its δ is at the
                # held-out depth (deeper, less noisy).
                try:
                    r = self._identification()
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
        Computes δ of the rational estimate ``(p·walk) / (q·walk)`` against the constant.
        The error is trusted only once it exceeds the constant's own rounding; until then the constant's precision
        doubles, up to ``search.MAX_CONSTANT_RESOLUTION``. Estimates whose reduced denominator is at most
        ``search.MIN_ESTIMATE_DENOMINATOR`` are rejected.
        Uses per-instance ``_constant_resolution`` / ``_high_res_constant`` so that
        precision escalation for one trajectory does not affect any other handler.

        :param p: Row vector providing weights for numerator computation.
        :param q: Row vector providing weights for denominator computation.
        :param effective_walk_values: Walk column values used to compute the weighted sum.
        :param constant: The symbolic constant whose approximation is to be validated.
        :return: ``(success, delta)`` — ``success`` is False and ``delta`` is ``-inf``
            when the denominator is zero or fails the guard, or the precision ceiling is reached.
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
        return self.__delta_of_estimate(estimated, abs(sp.denom(estimated)), constant)

    def __delta_of_estimate(self, estimated: sp.Rational, denom_int: int, constant: sp.Expr) -> Tuple[bool, float | sp.Expr]:
        """
        The part of :meth:`__compute_delta` after the estimate is built: the denominator guard, the precision
        escalation and δ.
        :param estimated: The reduced rational estimate.
        :param denom_int: Its (positive) denominator.
        :param constant: The symbolic constant.
        :return: ``(success, delta)`` as :meth:`__compute_delta`.
        """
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

    def __delta_at_depth_type1(self, p_int: list, q_int: list, depth: int) -> Optional[Tuple[bool, float | sp.Expr]]:
        """
        δ at one depth for a numeric type-1 walk, straight from the FLINT column (R79).

        The estimate ``(p·w)/(q·w)`` does not change when the column ``w`` is divided by its top entry, so it is
        built from the raw column in exact FLINT arithmetic — the same reduced rational, hence the same δ, as
        :meth:`__compute_delta` on the normalised column, without sympy numbers per entry.
        :param p_int: The identified p vector (integers).
        :param q_int: The identified q vector (integers).
        :param depth: Walk depth.
        :return: ``(success, delta)``, or ``None`` when the depth has no usable column (walk failure, no
            normalisable column, degenerate column — the cases :meth:`_effective_walk_values` skips).
        """
        from flint import fmpq
        try:
            raw, col_index = self._type1_raw_column(depth)
        except Exception as e:
            Logger(f'Walk failed at depth {depth}: {e} {self._trajectory_repr()}', Logger.Levels.warning).log()
            return None
        if raw is None:
            self._note_no_column(depth)
            return None
        if raw[0] == 0:
            Logger(f'Projection column {col_index} is degenerate at depth {depth}; skipping this depth. '
                   f'{self._trajectory_repr()}', Logger.Levels.debug).log()
            return None
        num = sum((fmpq(a) * c for a, c in zip(p_int, raw)), fmpq(0))
        den = sum((fmpq(b) * c for b, c in zip(q_int, raw)), fmpq(0))
        if den == 0:
            Logger(f'Zero denominator in delta estimate (q·walk == 0); skipping. {self._trajectory_repr()}',
                   Logger.Levels.debug).log()
            return False, float('-inf')
        est = num / den
        return self.__delta_of_estimate(sp.Rational(int(est.p), int(est.q)), abs(int(est.q)), self.constant())

    def delta_sequence(self, depth: Optional[int | list] = None) -> list:
        """
        δ values of the identified form at several depths, showing how the irrationality measure evolves with walk
        depth. Each value is computed on that depth's own walk column (see ``__compute_delta``).
        :param depth: A depth N (every depth 1..N), or a list of depths; default: the handler's walk depth.
        :return: List of δ floats (``-inf`` for a failed estimate); depths whose column is degenerate are omitted.
            ``[]`` when the trajectory is not identified.
        """
        depth = depth or self._depth
        if isinstance(depth, int):
            depth = list(range(1, depth + 1))

        def compute():
            """δ at each requested depth."""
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
                # One continued walk for all depths, then each depth's projection column straight from its FLINT
                # product (walk type 1: one solve, no sympy inverse) — the same exact values the Limit path read,
                # without building, inverting and converting full matrices per depth (R79).
                if self._initial_values() is None:
                    return []
                ordered = sorted(set(depth))
                try:
                    self._extend_checkpoints(ordered)
                except Exception as e:
                    Logger(f'δ-sequence walk failed at depths up to {ordered[-1]}: {e} {self._trajectory_repr()}',
                           Logger.Levels.warning).log()
                    return []
                fast = self.walk_type() == 1 and self._numeric_walk_possible()
                p_int, q_int = [int(v) for v in p], [int(v) for v in q]
                for d in depth:
                    if fast:
                        got = self.__delta_at_depth_type1(p_int, q_int, d)
                        if got is None:
                            continue
                        success, delta = got
                    else:
                        walk_values, _ = self._effective_walk_values(d)
                        if walk_values is None:
                            continue
                        success, delta = self.__compute_delta(p, q, walk_values, self.constant())
                    deltas.append(float(delta.evalf(10)) if success else delta)
            else:
                # Single depth: walk the requested depth's column explicitly (the
                # identification walk may have been at another depth).
                walk_values, _ = self._effective_walk_values(depth[0])
                if walk_values is None:
                    return []
                success, delta = self.__compute_delta(p, q, walk_values, self.constant())
                deltas.append(float(delta.evalf(10)) if success else delta)
            return deltas
        
        return self.__get(f"delta_seq_{depth}", compute)

    def delta_prediction(self, depth: int = 20) -> Optional[dict]:
        """
        Predicts δ by selecting the eigenvalue pair that best fits the actual delta.
        Algorithm:
          1. Enumerate all pairs (λᵢ, λⱼ) with |λᵢ| > |λⱼ| from the unique
             Poincaré eigenvalues (see :meth:`_unique_eigenvalue_pairs`).
          2. For each pair, compute the kamidelta formula:
             ``predicted = -1 + log(|λᵢ| / |λⱼ|) / gcd_slope(depth)``.
          3. Compare each ``predicted`` to the actual ``self.delta()`` and pick
             the pair with minimum ``|predicted − actual_delta|``.

        :param depth: Depth of the ``gcd_slope`` fit.
        :return: ``{"predicted_delta": float, "lambda_1": expr, "lambda_2": expr, "norm_1": Float, "norm_2": Float}``
            where ``lambda_1`` / ``lambda_2`` are the matched dominant / subdominant eigenvalues and ``norm_*`` their
            high-precision moduli; ``None`` when the actual delta is not finite, no valid pairs exist, or
            ``gcd_slope`` is unavailable or zero.
        """
        def compute() -> Optional[dict]:
            """The best-matching eigenvalue pair."""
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
        (``δ ≈ -1 + log|λ₁/λ₂| / gcd_slope``). Fitted over depths 1..depth−1.

        It must use the **same walk as δ**.  ``ramanujantools.Matrix.gcd_slope``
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

        Used by :meth:`delta_prediction`.
        :param depth: One past the deepest depth of the fit.
        :return: The slope as an ``mpf``; ``None`` for an unidentified trajectory (no p/q vectors) or when the
            walk/fit fails.
        """
        def compute():
            """The least-squares slope of ``log q̃_d`` against d."""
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
        """
        Checks that the estimated limit stabilises across the depths ``round(c·depth)`` for c in
        ``search.DEPTH_CONVERGENCE_THRESHOLD``.
        ``converges`` is True iff at least two estimates are usable, successive
        estimates differ by less than ``search.LIMIT_DIFF_ERROR_BOUND`` **and they are
        not all identical**.  The estimates are exact rationals, so identical
        values mean a *frozen* walk: the normalised walk column is the same at
        every depth (e.g. a pFq start that keeps a parameter on non-positive
        integers), the sequence approaches nothing, and identification can only fit the
        constant with a rational approximation (δ ≈ 1, constant in depth).  Such
        a trajectory never converges to an irrational limit, so it is rejected.
        :param depth: Reference depth (default: the handler's walk depth).
        :return: ``(converges, limits)``; ``(False, [])`` when the trajectory is not identified or the walk fails.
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
        """
        Number of correct decimal digits at the given depth, from ``Limit.precision()`` (which compares the last two
        walk steps).
        :param depth: Walk depth (default: the handler's walk depth).
        :return: The digits, or None when the trajectory is not identified or the walk fails.
        """
        # TODO: just compute the error (log())
        depth = depth or self._depth
        def compute():
            """The first Limit's precision, or None."""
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
        :param max_depth: Deepest step (default: ``min(walk depth, 100)``).
        :return: List of ``(k, Δd(k))`` for k = 2..max_depth, only where precision(k−1) > 0; ``[]`` when not
            identified.
        """
        max_depth = max_depth or min(self._depth, 100)
        def compute():
            """Precision differences between successive depths."""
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
        """
        Approximated correct digits gained **per step** (eigenvalue-based).
        Formula:  ``-log₁₀(|λ₂ / λ₁|) = log₁₀(|λ₁| / |λ₂|)``

        The asymptotic per-step digit gain implied by the dominant/subdominant
        eigenvalue ratio of the pair matched by :meth:`delta_prediction`.  Computed
        at high precision from the symbolic eigenvalue norms (see
        :meth:`_eigenvalue_norm`).
        :param prediction_depth: Depth forwarded to :meth:`delta_prediction` (its ``gcd_slope`` fit).
        :return: The digits per step; ``None`` when delta_prediction is unavailable (non-identified, no valid
            eigenvalue pair, or zero gcd_slope).
        """
        def compute() -> Optional[float]:
            """``log10(|λ₁| / |λ₂|)`` of the matched pair."""
            pred = self.delta_prediction(prediction_depth)
            if pred is None:
                return None
            n1, n2 = pred["norm_1"], pred["norm_2"]
            if float(n1) == 0.0 or float(n2) == 0.0 or not (float(n2) < float(n1)):
                return None
            return self._log10(n1 / n2)   # = -log10(n2/n1)
        return self.__get(f"approx_dps_{prediction_depth}", compute)

    def convergence_rate(self, prediction_depth: int = 20) -> Optional[float]:
        r"""
        Length-normalised spectral convergence rate.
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

        :param prediction_depth: Depth forwarded to
            :meth:`approximated_digits_per_step` (``delta_prediction``'s ``gcd_slope``).
        :return: The rate; ``None`` when ``approximated_digits_per_step`` is unavailable
            (non-identified, no valid eigenvalue pair, or zero gcd_slope) or when the
            trajectory direction is missing / has zero norm (e.g. a matrix-only handler).
        """
        def compute() -> Optional[float]:
            """Digits per step divided by the direction's norm."""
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
        """
        Approximated number of correct digits **at** ``depth`` (eigenvalue-based).
        Formula:  ``#digits(n) = -n · log₁₀(|λ₂ / λ₁|) = n · approximated_digits_per_step``

        The convergence rate ``approximated_digits_per_step`` extrapolated to the
        walk depth.
        :param depth: Depth to predict at (defaults to this handler's walk depth).
        :param prediction_depth: Depth passed to :meth:`delta_prediction` for ``gcd_slope``.
        :return: The digits; ``None`` when delta_prediction is unavailable.
        """
        depth = depth or self._depth
        def compute() -> Optional[float]:
            """Digits per step times the depth."""
            per_step = self.approximated_digits_per_step(prediction_depth)
            if per_step is None:
                return None
            return depth * per_step
        return self.__get(f"digits_approx_{depth}_{prediction_depth}", compute)

    def error_formula_ratio(self, prediction_depth: int = 20) -> Optional[float]:
        """
        Eigenvalue ratio ``|λ₂ / λ₁|`` of the matched pair (per-step error decay, ``err(n) ≈ ratio^n``).
        :param prediction_depth: Depth passed to :meth:`delta_prediction` for ``gcd_slope``.
        :return: The ratio; ``None`` when delta_prediction is unavailable.
        """
        def compute() -> Optional[float]:
            """``|λ₂| / |λ₁|`` of the matched pair."""
            pred = self.delta_prediction(prediction_depth)
            if pred is None:
                return None
            n1, n2 = pred["norm_1"], pred["norm_2"]
            if float(n1) == 0.0:
                return None
            return float(n2 / n1)
        return self.__get(f"error_ratio_{prediction_depth}", compute)

    # ==================================================================
    #  IDENTIFICATION  (p/q forms, provenance, shifted-start fallback)
    # ==================================================================

    def _pq_vector(self, depth: Optional[int] = None) -> Tuple[Tuple[list, list], list] | Tuple[None, None]:
        """
        Numerator and denominator projection vectors (p, q) such that constant = p·walk / q·walk.
        From the identification pipeline (:meth:`_identification`; the engine — LLL or LIReC — only chooses the
        candidate generator).
        :param depth: Ignored (kept for API compatibility).
        :return: ``((p, q), walk column at the fit depth)``, or ``(None, None)`` when the trajectory is not identified
            (see :meth:`identification_reason`), has no constant, or has a joint target.
        """
        def compute():
            """The identified form and its walk column."""
            if is_joint_value(self.constant()):
                return None, None   # joint targets use joint_forms(), never scalar p/q
            if self.constant() is None:
                # No target constant ⇒ identification cannot run.  Matches ``identified()``'s own None guard
                # and keeps Limit-based utilities (``limit``) from dereferencing
                # ``None`` when called on a constant-less handler (e.g. the
                # ``constant=None`` handler the analyzer builds before injecting
                # constants via ``compute_for_constant``).
                return None, None
            r = self._identification()
            if r.form is None:
                return None, None
            col, _ = self._effective_walk_values(r.fit_depth)
            return ([sp.Integer(x) for x in r.form[0]], [sp.Integer(x) for x in r.form[1]]), col

        return self.__get_utility("pq_vector", compute)

    def _identify_settings(self):
        """:return: The pipeline settings from the ``identification`` config section (shared by scalar and joint)."""
        from dreamer.utils.identification import pipeline as pl
        return pl.IdentifySettings(
            required_digits=int(identification_config.REQUIRED_DIGITS),
            required_digits_at=str(identification_config.REQUIRED_DIGITS_AT),
            depth_ladder=tuple(int(d) for d in identification_config.DEPTH_LADDER),
            delta_depth_factor=float(identification_config.DELTA_DEPTH_FACTOR),
            alpha=float(identification_config.ALPHA),
            lattices=int(identification_config.MAX_LATTICES),
            ranking=str(identification_config.RANKING),
            engine=str(identification_config.ENGINE),
            lirec_retry_fraction=float(identification_config.LIREC_RETRY_FRACTION),
            lirec_retry_min_digits=int(identification_config.LIREC_RETRY_MIN_DIGITS),
            limit_diff_bound=sp.Rational(str(search_config.LIMIT_DIFF_ERROR_BOUND)),
            line_margin=(None if identification_config.LINE_MARGIN is None
                         else float(identification_config.LINE_MARGIN)),
            digit_margin=float(identification_config.DIGIT_MARGIN),
            modular_lcm_factors=tuple(int(k) for k in identification_config.MODULAR_LCM_FACTORS),
            common_factor_search=str(identification_config.COMMON_FACTOR_SEARCH),
            common_factor_ladder=bool(identification_config.COMMON_FACTOR_LADDER),
            common_factor_powers=bool(identification_config.COMMON_FACTOR_POWERS),
            lll_backend=str(identification_config.LLL_BACKEND),
        )

    def _identification(self):
        """
        The identification pipeline's result for this trajectory (``dreamer.utils.identification.pipeline``), with
        the candidate generator chosen by ``identification.ENGINE`` (LLL or LIReC; everything else is the same).
        When no form is found and the column has vanishing entries, :meth:`_vanishing_entry_fallback` retries on the
        other columns and from the shifted start. An identified form is appended to the searchable's cache.

        The column source walks every requested depth in one pass and continues from the deepest stored product
        (walk checkpoints), so the convergence depths come with the fit depth's walk and the held-out depth (δ)
        only extends it — and only for trajectories that found a form.  The shard's cached forms are the start of
        the search (P4), never a shortcut; a new form is added to the cache.

        :return: :class:`~dreamer.utils.identification.pipeline.Identification`.
        """
        def compute():
            """Runs the pipeline (and the fallback) once."""
            from dreamer.utils.identification import pipeline as pl
            settings = self._identify_settings()

            def source(depths):
                """Pipeline column source: the normalised projection column at each depth (None where it fails).
                A numeric walk hands the pipeline FLINT rationals straight from the walk product (R89: no sympy
                round trip); a symbolic one sympy Rationals."""
                numeric = self._numeric_walk_possible()
                try:
                    # one pass; later depths continue from a checkpoint
                    if numeric:
                        self._extend_checkpoints(sorted({int(d) for d in depths}))
                    else:
                        self._raw_walks(depths)
                except Exception as e:
                    if not self._start_reported():    # a frozen / unwalkable start was already logged once (R90, R93)
                        Logger(f'Walk failed at depths {list(depths)}: {e} {self._trajectory_repr()}',
                               Logger.Levels.warning).log()
                    return {d: None for d in depths}
                out = {}
                for d in depths:
                    if numeric:
                        out[d], _ = self._flint_walk_column(d)
                    else:
                        col, _ = self._effective_walk_values(d)
                        out[d] = None if col is None else [sp.Rational(c) for c in col]
                return out

            cached = []
            if self._searchable is not None and getattr(self._searchable, "cache", None) is not None:
                values = self._searchable.cache.values() if hasattr(self._searchable.cache, "values") else []
                cached = [f for f in values if isinstance(f, (tuple, list)) and len(f) == 2]
            eigen_info = self._eigen_info()
            r = pl.identify(source, self.constant(), settings, cached_forms=cached, eigen=eigen_info)
            if r.reason == pl.Reason.WALK_FAILED and getattr(self, "_frozen_walk", None) is not None:
                # R90: the walk failed because it is frozen (pole start with a rank ≤ 1 limit, or a rank ≤ 1 product).
                r = dataclasses.replace(r, reason=pl.Reason.FROZEN_WALK)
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
        return self.__get_utility("identification", compute)

    def _column_source(self, column: int):
        """
        A pipeline column source over walk-matrix column ``column`` (same walk and checkpoints).
        :param column: Column index.
        :return: Function ``depths -> {depth: normalised column or None}``.
        """
        def source(depths):
            """The column normalised by its top entry at each depth (None where the walk fails or the top is 0)."""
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
        """
        Retries an unidentified trajectory whose column has a vanishing entry — first on the walk's other normalisable
        columns, then from the start shifted one step along the direction (vanishing entries are never dropped).

        A column that identifies becomes the projection column (p, q, δ stay reproducible from the stored row).  A
        shifted-start identification belongs to another trajectory: it is kept on ``self._shifted_handlers`` and
        stored as its own row with the original start (see :func:`build_trajectory_dtos`).
        :param r: The pipeline's unidentified result on the projection column.
        :param pl: The ``dreamer.utils.identification.pipeline`` module.
        :param settings: Pipeline settings (:meth:`_identify_settings`).
        :param cached: Cached forms of the shard.
        :param eigen_info: Exact eigen data (:meth:`_eigen_info`) or None.
        :return: ``(identification, note)``: the result on another column, a ``SHIFTED_START`` result, or ``r``
            unchanged, with a note on what was tried.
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
                r2 = h2._identification()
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
        """
        :param constant: Target constant (default: the handler's constant).
        :return: The handler of the start shifted one step, when only it identified ``constant`` (else None).
        """
        c = self.constant() if constant is None else constant
        return getattr(self, "_shifted_handlers", {}).get(sp.srepr(sp.sympify(c)))

    def identification_info(self) -> dict:
        """
        Provenance of the identification: reason, δ depth, the form's digits and excess, the held-out line deficit,
        the measured digits per step and a note. A seeded row returns its stored values.

        :return: ``{"identify_reason", "delta_depth", "identify_digits", "identify_excess", "identify_line_deficit",
            "measured_digits_per_step", "identify_note"}`` (values may be None).
        """
        seeded = self._utility_cache.get("seeded_identification")
        if seeded is not None:
            return dict(seeded)
        if self._constant is None:
            return {"identify_reason": None, "delta_depth": None, "identify_digits": None, "identify_excess": None,
                    "identify_line_deficit": None, "measured_digits_per_step": None, "identify_note": None}
        if is_joint_value(self._constant):
            forms = self.joint_forms()
            r = self._utility_cache.get("joint_identification")
            if forms is None or r is None:
                return {"identify_reason": "no form" if forms is None else None, "delta_depth": None,
                        "identify_digits": None, "identify_excess": None, "identify_line_deficit": None,
                        "measured_digits_per_step": None, "identify_note": None}
            return {"identify_reason": r.reason.value, "delta_depth": r.delta_depth, "identify_digits": r.digits_fit,
                    "identify_excess": r.excess, "identify_line_deficit": r.line_deficit,
                    "measured_digits_per_step": r.digits_per_step, "identify_note": f"column {forms.column}"}
        r = self._identification()
        return {"identify_reason": r.reason.value, "delta_depth": r.delta_depth,
                "identify_digits": r.digits_fit if r.form else r.best_digits, "identify_excess": r.excess,
                "identify_line_deficit": r.line_deficit, "measured_digits_per_step": r.digits_per_step,
                "identify_note": r.note}

    def identification_reason(self) -> Optional[str]:
        """:return: Why the trajectory is (not) identified (see :meth:`identification_info`)."""
        return self.identification_info()["identify_reason"]

    def delta_depth(self) -> Optional[int]:
        """
        :return: The depth δ is computed at (the pipeline's held-out depth; None when not identified).
        """
        return self.identification_info()["delta_depth"]

    def p_vector(self, depth: Optional[int] = None) -> list:
        """
        Projection vector p such that p·walk gives the numerator sequence.
        :param depth: Ignored (see :meth:`_pq_vector`).
        :return: p, or None when not identified.
        """
        pq, _ = self._pq_vector(depth or self._depth)
        return pq[0] if pq is not None else None

    def q_vector(self, depth: Optional[int] = None) -> list:
        """
        Projection vector q such that q·walk gives the denominator sequence.
        :param depth: Ignored (see :meth:`_pq_vector`).
        :return: q, or None when not identified.
        """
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
        Currently computes the asymptotics twice (precision 5, then None) with info logs, and returns the second.
        :param precision: Only part of the cache key; not passed to ramanujantools.
        :return: The asymptotic basis.
        """
        def compute():
            """Runs ``LinearRecurrence.asymptotics`` (see above)."""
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
        """
        Whether the trajectory identifies and converges to the target: ``math.isfinite(self.delta())``.
        :meth:`delta` returns ``-inf`` whenever identification found no form, the walk failed or the convergence
        checks failed. ``delta`` is cached, so asking ``identified`` after it is O(1).
        A joint target is identified when :meth:`joint_forms` recognised its forms; a handler without a constant is
        never identified.
        :return: Whether the trajectory is identified.
        """
        if self._constant is None:
            return False
        if is_joint_value(self._constant):
            return self.joint_forms() is not None
        return math.isfinite(self.delta())

    def _clear_constant_dependent_cache(self) -> None:
        """
        Drops every cached value that depends on the target constant, and resets the constant's precision state.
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
        self._utility_cache.pop("identification", None)
        self._utility_cache.pop("seeded_identification", None)
        # The high-precision value (and its escalated resolution) belongs to the
        # previous constant — δ for the next one must not compare against it.
        self._high_res_constant = None
        self._constant_resolution = search_config.CONSTANT_NO_DIGITS_HIGH_RES
        for key in list(self._cache.keys()):
            if not key.startswith(_CONST_INDEPENDENT_CACHE_KEYS):
                del self._cache[key]

    def seed_tier1(self, record: dict) -> None:
        """
        Injects a stored row's Tier-1 values (and its identification provenance, and a joint row's forms) into this
        handler's caches.
        A stored row keeps δ (float64), ``identified``, the **exact** p/q vectors
        and the projection column, but not the walk.  Seeding lets Tier-2/3
        attributes that only *read* these values (identification gates,
        δ-matched eigenvalue selection, p/q projections) run without re-walking
        to the full depth and without running identification.  Attributes that need the
        walk itself still compute it (once, at the stored depth).

        Must be called inside a constant scope (``compute_for_constant`` does),
        after the constant-dependent cache was cleared.

        :param record: Flat stored row (``delta``, ``identified``, ``p_vector``,
            ``q_vector``, ``projection_column``, the ``identify_*`` provenance fields, ``joint_forms``).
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
                                       "identify_line_deficit", "measured_digits_per_step", "identify_note")}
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
        """
        Evaluates delta / p / q / identified (+ optional extra metrics) for ``constant``, then restores the handler's
        previous constant.
        Reuses the cached walk matrices from this handler (the walk is
        constant-independent).  Only identification and constant-dependent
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

        :param constant: The target constant (sympy expression, or a ``sympy.Tuple`` for a joint target).
        :param sync_attributes: Registry attribute specs to compute for this constant (errors are stored, not raised).
        :param seed: Optional stored ``(trajectory, constant)`` row whose Tier-1
            values (δ, identified, p/q, projection column) are injected instead of
            recomputed (see :meth:`seed_tier1`) — no walk is primed and identification
            never runs; only what *sync_attributes* genuinely need is computed.
        :param context: Optional predicate context forwarded to
            :func:`compute_attributes` (shard-level gates).
        :param info: Optional dict, filled with :meth:`identification_info` for *constant* (provenance of the row),
            plus ``shifted_handler`` (see :meth:`shifted_start_handler`) and ``identification_result`` (the pipeline
            result, for the shard consolidation pass).
        :return: ``(delta, p_vector, q_vector, identified, extra)``.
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
                # the pipeline's result for this constant (cleared from the cache below) — the shard consolidation pass
                info["identification_result"] = self._utility_cache.get("identification")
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
        """
        Member values of a joint target.
        Labels are the member constant names (e.g. ``"zeta-3"``) of the
        registered ``JointConstant`` with this value; ``str(value)`` when the
        handler was given a bare ``sympy.Tuple``.
        :return: ``{member label: sympy value}`` for a joint constant, else ``None``.
        """
        if not is_joint_value(self._constant):
            return None
        from dreamer.utils.constants.constant import Constant, JointConstant
        for c in Constant.registry.values():
            if isinstance(c, JointConstant) and c.value_sympy == self._constant:
                return c.member_values()
        return {str(v): v for v in self._constant}

    def _oriented_column(self, depth: int, column: int) -> list:
        """
        Exact column of the oriented walk S_depth.
        ``walk_type == 1``: S = W^{-T}, whose column j solves Wᵀ x = e_j (no
        full inverse).  ``walk_type == 2``: S = W.  Reuses the walk checkpoints.
        :param depth: Walk depth.
        :param column: Column index.
        :return: The column as a list of ``fmpq``.
        """
        from flint import fmpq, fmpq_mat

        depth = int(depth)
        if self._numeric_walk_possible():
            return self._retry_with_prefix(lambda: self._oriented_column_numeric(depth, column))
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

    def _oriented_column_numeric(self, depth: int, column: int) -> list:
        """
        :meth:`_oriented_column` for a numeric walk, with the exact prefix ``F`` in front (R61).
        :param depth: Walk depth.
        :param column: Column index.
        :return: The column as a list of ``fmpq``.
        """
        from flint import fmpq, fmpq_mat

        self._extend_checkpoints([depth])
        W = self._checkpoints[depth]
        d = W.nrows()
        W = fmpq_mat(d, d, [W[i, j] for i in range(d) for j in range(d)])
        if self.walk_type() == 2:
            S = self._prefixed(W)
            return [S[i, column] for i in range(d)]
        e = fmpq_mat(d, 1, [fmpq(int(i == column)) for i in range(d)])
        x = self._prefixed(W.transpose().solve(e))
        return [x[i, 0] for i in range(d)]

    def _joint_vector(self, forms, depth: int) -> List[int]:
        """
        Primitive joint vector (q, p_1..p_k) at ``depth`` — one gcd over the whole vector.
        :param forms: The frozen joint forms (:class:`JointForms`).
        :param depth: Walk depth.
        :return: The integer vector.
        """
        from dreamer.utils.joint.approximation import apply_forms, primitive_vector

        names = list(self._joint_targets())
        col = self._oriented_column(depth, forms.column)
        return primitive_vector(apply_forms(col, forms.forms(names)))

    def joint_forms(self):
        """
        Frozen common-denominator forms for the joint target.
        Tries the shard's cached forms first (``JOINT_REUSE_SHARD_FORMS``) with
        a cheap check on this trajectory's own column; otherwise recognises
        them, trying columns in index order and freezing the first column on
        which **every** member is recognised with proportional denominators.
        New forms are added to the shard's joint-forms cache.
        :return: :class:`JointForms`; ``None`` for a scalar target or when recognition fails (not evidence of
            independence).
        """
        targets = self._joint_targets()
        if targets is None:
            return None

        def compute():
            """Recognises the forms column by column."""
            from dreamer.utils.identification import pipeline as pl
            from dreamer.utils.joint.recognition import JointForms

            names = list(targets)
            shard_cache = getattr(self._searchable, "joint_forms_cache", None)
            key = tuple(targets)
            cached = []
            if search_config.JOINT_REUSE_SHARD_FORMS and shard_cache is not None:
                cached = [(tuple(f.q_form), tuple(tuple(f.p_forms[n]) for n in names))
                          for f in shard_cache.get(key, []) if all(n in f.p_forms for n in names)]
            settings = self._identify_settings()
            try:
                for column in range(self.traj_size()):
                    def source(depths, column=column):
                        """Pipeline column source over the oriented column ``column``."""
                        try:
                            self._raw_walks(depths)
                            return {d: [sp.Rational(int(x.p), int(x.q)) for x in self._oriented_column(d, column)]
                                    for d in depths}
                        except Exception:
                            return {d: None for d in depths}
                    r = pl.identify(source, targets, settings, cached_forms=cached)
                    if r.reason != pl.Reason.IDENTIFIED:
                        continue
                    q, ps = r.joint_form
                    forms = JointForms(
                        column=column, q_form=list(q), p_forms={n: list(p) for n, p in zip(names, ps)},
                        dependencies=[{i: int(c) for i, c in enumerate(d) if c} for d in r.dependences],
                        log10_residuals={n: -float(r.member_digits[n]) for n in names},
                        found_depth=int(r.fit_depth), verify_depth=int(r.delta_depth), dps=0,
                    )
                    self._utility_cache["joint_identification"] = r
                    if shard_cache is not None:
                        shard_cache.setdefault(key, []).append(forms)
                    return forms
            except Exception as e:
                Logger(
                    f'joint identification failed: {e} {self._trajectory_repr()}',
                    Logger.Levels.warning,
                ).log()
            return None

        return self.__get("joint_forms", compute)

    def joint_delta(self, depth: Optional[int] = None) -> float:
        """
        Joint δ at ``depth``:

            δ_joint(N) = -log(max_i |ξ_i - p_{i,N}/q_N|) / log q_N - 1

        Errors use independent Arb values of the members and the error balls
        must exclude 0.  Numerical evidence, not proof.
        :param depth: Walk depth (default: the forms' verify depth, else the walk depth).
        :return: The joint δ; ``-inf`` when unavailable.
        """
        if depth is None:
            forms = self.joint_forms()
            # The pipeline reads δ at the held-out depth (1.25 × the fit depth), stored as ``verify_depth``.
            depth = int(forms.verify_depth) if forms is not None and forms.verify_depth else int(self._depth)
        depth = int(depth)

        def compute() -> float:
            """Scores the joint vector at the depth."""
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
        """
        Joint δ at the ``JOINT_SERIES_FRACTIONS`` checkpoints of the walk depth.
        :return: JSON-safe dict (depths, δ, per-coordinate E/N, q digits,
            interval scores, LS slope, evidence label), or ``None``.
        """
        def compute():
            """Scores the joint vectors at every checkpoint."""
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
        """
        Non-degeneracy check: is det(v_N, …, v_{N+k}) ≠ 0 at each N in ``depths``?
        :param depths: Start depths N.
        :return: ``{str(N): {"nonzero": bool, "digits": int}}`` or ``None``.
        """
        def compute():
            """The Casoratian at every start depth."""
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
        :return: Rank of the companion coboundary matrix of the typed trajectory matrix.
        """
        return self.__get("coboundary_rank", lambda:
            self.trajectory_matrix_typed.companion_coboundary_matrix().rank()
        )