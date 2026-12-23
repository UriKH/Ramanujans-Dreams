"""
Data Transfer Objects (DTOs) for the CMF Atlas pipeline.

DTOs are immutable snapshots of pipeline entities (CMF families, CMFs, shards,
trajectories) intended for incremental storage in JSONL files and eventual
migration into a relational database.

Design rules:
  - All fields are JSON-serializable primitives or collections of primitives.
  - Tuple-typed fields are serialized as JSON arrays; ``from_dict`` converts them
    back to tuples so round-trips are lossless.
  - ``extended_metrics`` on TrajectoryDTO is an intentionally open dict, so
    Tier-2/3 attributes can be added without schema changes.
  - ``frozen=True`` prevents accidental field reassignment; mutable dict fields
    (``extended_metrics``) can still be filled in place by the attribute code.
"""

import json
import dataclasses
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# CMF family
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CmfFamilyDTO:
    """
    Top-level CMF family record (e.g. the whole pFq family).
    :ivar family_id: Family id, e.g. ``"4F3"``.
    :ivar global_family_id: Global family id, e.g. ``"pFq"``.
    :ivar matrix_definitions: Symbol name -> symbolic matrix string.
    :ivar dimensions: Number of CMF variables.
    """
    family_id: str                          # e.g. "4F3"
    global_family_id: str                   # e.g. "pFq"
    matrix_definitions: Dict[str, str]      # symbol name → symbolic matrix str
    dimensions: int

    def to_json_line(self) -> str:
        """
        Serializes this record to a single JSON line for JSONL storage.
        :return: The JSON line (without newline).
        """
        return json.dumps(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "CmfFamilyDTO":
        """
        Reconstructs a ``CmfFamilyDTO`` from a JSON-parsed dict.
        :param d: JSON-parsed record.
        :return: The DTO.
        """
        return cls(
            family_id=d["family_id"],
            global_family_id=d["global_family_id"],
            matrix_definitions=d["matrix_definitions"],
            dimensions=d["dimensions"],
        )


# ---------------------------------------------------------------------------
# CMF instance
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CmfDTO:
    """
    A single CMF instance within a family.
    :ivar cmf_id: Id of the CMF.
    :ivar family_id: Id of its family.
    :ivar cmf_hyperplanes: The CMF's hyperplanes (poles and zeros) as strings.
    :ivar coordinate_shift: Shift of the CMF's coordinates (ints, or strings for rationals).
    :ivar found_constants: Constants found in this CMF so far.
    """
    cmf_id: str
    family_id: str
    cmf_hyperplanes: List[str]
    coordinate_shift: Tuple[int | str, ...]
    found_constants: List[str]

    def to_json_line(self) -> str:
        """
        Serializes this record to a single JSON line for JSONL storage.
        :return: The JSON line (without newline).
        """
        return json.dumps(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "CmfDTO":
        """
        Reconstructs a ``CmfDTO`` from a JSON-parsed dict.
        :param d: JSON-parsed record.
        :return: The DTO.
        """
        return cls(
            cmf_id=d["cmf_id"],
            family_id=d["family_id"],
            cmf_hyperplanes=d["cmf_hyperplanes"],
            coordinate_shift=tuple(d["coordinate_shift"]),
            found_constants=d["found_constants"],
        )


# ---------------------------------------------------------------------------
# Shard
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ShardDTO:
    """
    A convex region of a CMF's integer lattice (Ax < b) cut out by the CMF's hyperplanes.
    :ivar shard_id: Id of the shard.
    :ivar cmf_id: Id of its CMF.
    :ivar shard_encoding: Sign-vector encoding of the shard (one sign per hyperplane).
    :ivar dimensionality: Number of CMF variables (ambient dimension).
    :ivar dimension: Rank of the shard's constraint matrix (number of independent hyperplane normals).
    :ivar found_constants: Constants found in this shard so far.
    :ivar interior_point: A point inside the shard (ints, or strings such as ``"7/2"`` for rationals); optional.
    :ivar orthogonality_defect: Orthogonality defect ``prod ||z_k|| / sqrt(det Z^T Z)`` of the shard's flatland basis
        ``Z`` (the reduced lattice basis of its cone that the samplers walk in, docs/math ch. 3); 1.0 for an
        orthogonal basis and for the whole space. Filled when the shard is first sampled (the analysis stage writes
        it, R75); None until then, or when it could not be computed. Records from before R75 hold the value
        computed at extraction (same definition).
    """
    shard_id: str
    cmf_id: str
    shard_encoding: Tuple[int, ...]         # sign-vector encoding of the shard
    dimensionality: int                     # number of CMF variables (ambient dim)
    dimension: int                          # rank of the constraint matrix A
    found_constants: List[str]
    # --- optional fields (computed lazily or not yet available) ---
    interior_point: Optional[Tuple[int | str, ...]] = None  # str for rational coords (e.g. "7/2")
    orthogonality_defect: Optional[float] = None  # defect of the flatland basis Z; None until first sampled

    def to_json_line(self) -> str:
        """
        Serializes this record to a single JSON line for JSONL storage.
        :return: The JSON line (without newline).
        """
        return json.dumps(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d: dict) -> "ShardDTO":
        """
        Reconstructs a ``ShardDTO`` from a JSON-parsed dict. A missing ``dimension`` (older records) defaults to
        ``dimensionality``.
        :param d: JSON-parsed record.
        :return: The DTO.
        """
        return cls(
            shard_id=d["shard_id"],
            cmf_id=d["cmf_id"],
            shard_encoding=tuple(d["shard_encoding"]),
            dimensionality=d["dimensionality"],
            dimension=d.get("dimension", d["dimensionality"]),  # backward compat
            found_constants=d["found_constants"],
            interior_point=tuple(d["interior_point"]) if d.get("interior_point") is not None else None,
            orthogonality_defect=d.get("orthogonality_defect"),
        )


# ---------------------------------------------------------------------------
# Trajectory
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrajectoryDTO:
    """
    A single **(trajectory, constant)** result — one flat JSONL line.

    The unit of a stored result is a (trajectory, constant) pair, because almost
    every attribute is constant-dependent: identification (-> p/q) is coupled
    to the target constant, and it is identification that selects which eigenvalue
    pair the spectral metrics use.  So each constant a trajectory was evaluated
    against gets its **own** row.  The underlying walk (the trajectory matrix /
    limit) is constant-independent and computed **once** per trajectory — the rows
    for a trajectory's several constants share that walk at compute time and merely
    duplicate the constant-independent columns (``start_point``, ``direction``,
    walk metadata) on disk.

    Layout is a **flat dict** on disk (no nested ``extended_metrics``): the fixed
    *core* fields below plus any number of registry-computed metrics carried in
    ``extra`` and serialised at top level.  ``extra`` keeps the schema open — Tier-2
    workers and user-registered attributes add keys without a schema change — while
    every metric still lands as its own top-level column (DB-migration friendly).

    Composite key: ``(trajectory_id, constant)``.  ``trajectory_id`` is
    constant-independent (identifies the walk) and is shared across a trajectory's
    per-constant rows.  ``extra`` is mutable so Tier-2/3 metrics can be added
    to a frozen DTO without breaking the frozen contract.
    """
    trajectory_id: str
    cmf_id: str
    shard_id: str
    constant: str                             # the constant this row is a result for

    # Raw parameters (tuples instead of Position objects for JSON compatibility)
    start_point: Tuple[int | str, ...]
    direction: Tuple[int | str, ...]

    # Per-constant Tier-1 scalars.
    # ``delta``: irrationality measure δ (``-inf`` = non-converged sentinel).
    # ``identified``: identification found a convergent p/q for this constant.
    # ``p_vector`` / ``q_vector``: identified projection vectors (``None`` = unidentified).
    identified: bool = False
    delta: float = float("-inf")
    p_vector: Optional[Tuple[int | str, ...]] = None
    q_vector: Optional[Tuple[int | str, ...]] = None

    # Walk metadata (constant-independent; duplicated across a trajectory's rows).
    # ``walk_type``: 1 → ``inv().T`` applied after the walk; 2 → walked directly.
    # ``config_fingerprint``: hash of the config knobs that influenced the Tier-1
    #   values, so a later run under a changed config recomputes instead of reusing
    #   a stale row.  ``projection_column``: the walk-matrix column p/q was
    #   projected onto (needed to reproduce the exact p_n/q_n sequence).
    # ``tier1_depth`` (R85): ``{"base_fingerprint", "depth_ladder", "required_digits", "required_digits_at"}`` — the
    #   identification depth knobs the row was identified with and the fingerprint of every other Tier-1 input, so a later run at a
    #   shallower depth / lower digit bar still reuses the row (``attribute_fingerprints.tier1_record_fresh``).
    walk_type: int = 1
    walk_depth: Optional[int] = None
    config_fingerprint: Optional[str] = None
    projection_column: Optional[int] = None
    tier1_depth: Optional[Dict[str, Any]] = None

    # Recurrence (symbolic ``LinearRecurrence``) — optional/heavy; ``None`` unless
    # ``build_trajectory_dto(..., compute_recurrence=True)`` or requested as a
    # Tier-2 attribute.  Constant-independent, duplicated across rows.
    recurrence_relation: Optional[str] = None
    recurrence_order: Optional[int] = None

    # Identification provenance.  ``identify_reason``: why the row is (not)
    # identified (e.g. "identified", "no form", "low precision identification", "not converging",
    # "sub-exponential convergence (top eigenvalue tie)");
    # ``delta_depth``: the depth δ was computed at; ``identify_digits``: the form's correct digits at the fit depth;
    # ``identify_excess``: its digits beyond a chance relation (significance); ``code_version``: commit, dirty flag
    # and ramanujantools version, so the result can be reproduced exactly.
    identify_reason: Optional[str] = None
    delta_depth: Optional[int] = None
    identify_digits: Optional[float] = None
    identify_excess: Optional[float] = None
    # ``identify_line_deficit``: digits the form misses at the delta depth against the line through the origin and its
    # digits at the fit depth (held-out line rule; ≈ 0 genuine, large for a form tuned to the fit depth).
    identify_line_deficit: Optional[float] = None
    # ``measured_digits_per_step`` (R71): the identified form's digit slope between the fit and the δ depth,
    # (D(δ depth) − D(N)) / (δ depth − N) — measured, offset-free; compare with ``approximated_digits_per_step``.
    measured_digits_per_step: Optional[float] = None
    code_version: Optional[Dict[str, Any]] = None
    # ``identify_note``: how identification was reached when not directly (e.g. on another column).
    # ``original_start_point``: set on a row produced from the start shifted one step along the direction (the
    # original start's column had a vanishing entry) — the trajectory the row was derived from.
    identify_note: Optional[str] = None
    original_start_point: Optional[Tuple[int | str, ...]] = None

    # Open, flat extension: registry-computed metrics (gcd_slope, delta_prediction,
    # convergence_rate, eigenvalues, ...) keyed by attribute name.  Serialised at
    # top level (not nested) so each is its own column; mutated in place by workers.
    extra: Dict[str, Any] = field(default_factory=dict, hash=False)

    #: The fixed (non-``extra``) fields, in declaration order — used to partition a
    #: flat JSON dict back into core vs. extension keys on read.
    CORE_FIELDS: ClassVar[Tuple[str, ...]] = (
        "trajectory_id", "cmf_id", "shard_id", "constant",
        "start_point", "direction",
        "identified", "delta", "p_vector", "q_vector",
        "walk_type", "walk_depth", "config_fingerprint", "projection_column", "tier1_depth",
        "recurrence_relation", "recurrence_order",
        "identify_reason", "delta_depth", "identify_digits", "identify_excess", "identify_line_deficit",
        "measured_digits_per_step", "code_version",
        "identify_note", "original_start_point",
    )

    def to_json_line(self) -> str:
        """
        Serializes this record to a single **flat** JSON line for JSONL storage: the core fields followed by the
        ``extra`` metrics at top level (an ``extra`` key equal to a core field name overrides it).
        :return: The JSON line (without newline).
        """
        flat = {k: getattr(self, k) for k in self.CORE_FIELDS}
        flat.update(self.extra)          # metrics at top level, not nested
        return json.dumps(flat)

    @classmethod
    def from_dict(cls, d: dict) -> "TrajectoryDTO":
        """
        Reconstructs a ``TrajectoryDTO`` from a flat JSON-parsed dict.
        Known ``CORE_FIELDS`` are pulled into the dataclass (missing ones get their defaults; a missing or null
        ``delta`` becomes ``-inf``); every other key is treated as an extension metric and collected into ``extra``.
        :param d: Flat JSON-parsed record; must contain ``trajectory_id``.
        :return: The DTO.
        """
        def _restore_vec(raw) -> Optional[tuple]:
            """
            Restores a stored vector.
            :param raw: Stored value.
            :return: ``raw`` as a tuple when it is a list or tuple, else None.
            """
            return tuple(raw) if isinstance(raw, (list, tuple)) else None

        extra = {k: v for k, v in d.items() if k not in cls.CORE_FIELDS}
        return cls(
            trajectory_id=d["trajectory_id"],
            cmf_id=d.get("cmf_id", ""),
            shard_id=d.get("shard_id", ""),
            constant=d.get("constant", ""),
            start_point=tuple(d.get("start_point", ())),
            direction=tuple(d.get("direction", ())),
            identified=bool(d.get("identified", False)),
            delta=float(d["delta"]) if d.get("delta") is not None else float("-inf"),
            p_vector=_restore_vec(d.get("p_vector")),
            q_vector=_restore_vec(d.get("q_vector")),
            walk_type=int(d.get("walk_type", 1)),
            walk_depth=d.get("walk_depth"),
            config_fingerprint=d.get("config_fingerprint"),
            projection_column=d.get("projection_column"),
            tier1_depth=d.get("tier1_depth"),
            recurrence_relation=d.get("recurrence_relation"),
            recurrence_order=d.get("recurrence_order"),
            identify_reason=d.get("identify_reason"),
            delta_depth=d.get("delta_depth"),
            identify_digits=d.get("identify_digits"),
            identify_excess=d.get("identify_excess"),
            identify_line_deficit=d.get("identify_line_deficit"),
            measured_digits_per_step=d.get("measured_digits_per_step"),
            code_version=d.get("code_version"),
            identify_note=d.get("identify_note"),
            original_start_point=_restore_vec(d.get("original_start_point")),
            extra=extra,
        )
