"""
Atlas writer — emits DB-ready DTOs (CmfFamilyDTO, CmfDTO, ShardDTO) as
JSONL files.  This is the single source of truth for the pipeline — no
pickle files are used.

Used by:
  * Loading stage  — writes ``cmfs.jsonl`` + ``cmf_families.jsonl`` (the stage itself writes the per-constant
                     formatter JSON ``<const>/<cmf_name>.json``).
  * Extraction stage — writes ``<cmf>__shards.jsonl`` per CMF and fills ``cmf_hyperplanes``.
  * Analysis stage — adds found constants to the CMF and shard records, and the shards' orthogonality defects
                     (recorded by the samplers, R75).

Writes are idempotent: each file is keyed by the appropriate id field
(``cmf_id`` / ``family_id`` / ``shard_id``) and existing ids are skipped
on rerun.  This matches the trajectory-stage dedup pattern and means we
can safely re-invoke the pipeline without growing the files.

Shard reconstruction (no pickle needed):
  ``load_shards_from_export(export_root, constants)`` reads the formatter
  JSON + shards JSONL and reconstructs live ``Shard`` objects entirely from
  JSON-serialisable data.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Optional, Set

import numpy as np
import sympy as sp
from ramanujantools.cmf import CMF, pFq
from ramanujantools import Position

from dreamer.extraction.shard import Shard
from dreamer.utils.constants.constant import Constant
from dreamer.utils.storage.dtos import CmfDTO, CmfFamilyDTO, ShardDTO
from dreamer.utils.storage.trajectory_attributes import (
    _pq_to_jsonsafe,
    derive_cmf_and_shard_ids,
)
from dreamer.utils.types import CMFData


# ---------------------------------------------------------------------------
# Orthogonality defect helper
# ---------------------------------------------------------------------------

def _hadamard_ratio(Z: np.ndarray) -> Optional[float]:
    """
    Computes the orthogonality defect (Hadamard ratio) ``prod_k ||z_k|| / sqrt(det(Z^T Z))`` of the columns ``z_k``
    of an integer basis matrix ``Z`` (docs/math ch. 3, conditioning). The squared norms and the Gram determinant are
    exact integers (python-flint), so the result is exactly 1.0 for an orthogonal basis and has no round-off from
    large entries; only the final square root is taken in floating point (via logarithms, no overflow).
    :param Z: ``(D, d_flat)`` integer matrix, one basis vector per column.
    :return: The defect (``>= 1``); None when ``Z`` has no columns or its columns are dependent.
    """
    import math
    from flint import fmpz_mat

    Z = np.asarray(Z)
    if Z.ndim != 2 or Z.shape[1] == 0:
        return None
    cols = [[int(v) for v in Z[:, k]] for k in range(Z.shape[1])]
    zt = fmpz_mat(cols)  # rows of Z^T
    gram_det = int((zt * zt.transpose()).det())
    if gram_det <= 0:
        return None
    norms_sq = 1
    for c in cols:
        norms_sq *= sum(v * v for v in c)
    if norms_sq == gram_det:
        return 1.0
    return math.exp(0.5 * (math.log(norms_sq) - math.log(gram_det)))


def _compute_orthogonality_defect(A: Optional[np.ndarray]) -> Optional[float]:
    """
    Computes the orthogonality defect of the shard's flatland basis ``Z`` directly: the reduced integer basis of the
    cone's lattice that :class:`HyperSpaceConditioner` builds and the lattice walkers walk in (docs/math ch. 3), from
    the shard's own cone ``A v <= 0`` with the lattice walkers' settings (``max_beta=25``, ``defect_tolerance=5``);
    run-time trajectory direction constraints are not included. A shard without constraints (whole space, ``Z`` =
    identity) has defect 1.0. The pipeline does not call this (it costs one conditioning per shard): the sampler
    records the defect of the ``Z`` it builds anyway (:func:`record_orthogonality_defect`); this is the reference
    computation for tests and tools.
    :param A: The shard's constraint matrix, one hyperplane normal per row (None or empty for the whole space).
    :return: The defect of ``Z`` (1.0 = orthogonal), or None when the conditioning fails (e.g. a 0-dimensional cone,
        or fpylll missing).
    """
    if A is None or np.asarray(A).size == 0:
        return 1.0
    try:
        from dreamer.extraction.samplers.conditioner import (
            HyperSpaceConditioner, LATTICE_WALKER_DEFECT_TOLERANCE, LATTICE_WALKER_MAX_BETA,
        )
        Z, _, _ = HyperSpaceConditioner(
            np.asarray(A, dtype=np.float64), max_beta=LATTICE_WALKER_MAX_BETA,
            defect_tolerance=LATTICE_WALKER_DEFECT_TOLERANCE,
        ).process()
        return _hadamard_ratio(Z)
    except Exception:
        return None


def record_orthogonality_defect(shard, Z: Optional[np.ndarray]) -> None:
    """
    Records on ``shard`` the orthogonality defect of a flatland basis ``Z`` that a sampler has just built for it,
    unless one is already recorded (R75: the defect costs no extra conditioning). The caller must pass only a
    ``Z`` of the shard's own cone conditioned with the lattice walkers' settings (the definition of the stored
    defect, see :func:`_compute_orthogonality_defect`); ``Z=None`` stands for the whole space (defect 1.0).
    The exact Hadamard ratio of a small integer basis costs microseconds.
    :param shard: The shard (its ``orthogonality_defect`` attribute is set).
    :param Z: The ``(D, d_flat)`` reduced basis, or None for a shard without walls.
    """
    if getattr(shard, "orthogonality_defect", None) is not None:
        return
    shard.orthogonality_defect = 1.0 if Z is None else _hadamard_ratio(Z)


# ---------------------------------------------------------------------------
# DTO builders
# ---------------------------------------------------------------------------

def _family_id_for(cmf: CMF) -> str:
    """
    Returns a stable family identifier for a CMF: ``"{p}F{q}"`` for ``pFq`` instances (so e.g. ``3F2`` and ``4F3``
    are distinct families), the class name for everything else.
    :param cmf: The CMF.
    :return: The family id.
    """
    if isinstance(cmf, pFq):
        return f"{cmf.p}F{cmf.q}"
    return cmf.__class__.__name__


def _global_family_id_for(cmf: CMF) -> str:
    """
    Returns the top-level family bucket of a CMF: its class name (e.g. ``pFq``).
    :param cmf: The CMF.
    :return: The global family id.
    """
    return cmf.__class__.__name__


def build_cmf_family_dto(cmf: CMF) -> CmfFamilyDTO:
    """
    Constructs a ``CmfFamilyDTO`` from a live CMF object.
    Matrix definitions are serialised via ``str(matrix)``, a portable representation that round-trips through
    SymPy.
    :param cmf: The CMF.
    :return: The family DTO.
    """
    matrix_definitions = {
        str(sym): str(matrix) for sym, matrix in cmf.matrices.items()
    }
    return CmfFamilyDTO(
        family_id=_family_id_for(cmf),
        global_family_id=_global_family_id_for(cmf),
        matrix_definitions=matrix_definitions,
        dimensions=len(cmf.matrices),
    )


def build_cmf_dto(
    cmf_data: CMFData,
    constants: Iterable[Constant],
) -> CmfDTO:
    """
    Constructs a ``CmfDTO`` from loaded ``CMFData``.
    The ``cmf_id`` is ``cmf_name`` to stay consistent with the rest of the pipeline (see
    :func:`derive_cmf_and_shard_ids`). ``cmf_hyperplanes`` is left empty here: hyperplanes are only known after
    extraction, which fills them in with :func:`update_cmf_hyperplanes`.
    :param cmf_data: The loaded CMF (CMF object, name and shift).
    :param constants: Constants to record as found (the loading stage passes none).
    :return: The CMF DTO.
    """
    shift = tuple(
        int(v) if isinstance(v, int) or (hasattr(v, "is_Integer") and v.is_Integer)
        else str(v)
        for v in cmf_data.shift.values()
    )
    return CmfDTO(
        cmf_id=cmf_data.cmf_name,
        family_id=_family_id_for(cmf_data.cmf),
        cmf_hyperplanes=[],
        coordinate_shift=shift,
        found_constants=[c.name for c in constants],
    )


def build_shard_dto(
    shard: Shard, found_constants: Optional[List[str]] = None
) -> ShardDTO:
    """
    Constructs a ``ShardDTO`` from a live ``Shard`` instance.

    ``shard_id`` is ``"{cmf_id}__{hash}"`` with a stable SHA-256 truncation of
    the CMF name and the shard's sign-vector encoding (see
    :func:`derive_cmf_and_shard_ids`) — deterministic across runs because the
    extractor orders the hyperplanes canonically.

    ``shard_encoding`` is the **±1 sign vector** the shard was constructed
    with: ``encoding[i] = +1`` means the shard lies above hyperplane *i*,
    ``-1`` means below.  Paired one-to-one with the CMF's hyperplane list
    (stored in ``cmf_hyperplanes`` on the corresponding CmfDTO), which is
    the natural combinatorial label of a shard.

    ``dimension`` is the rank of the constraint matrix ``A`` (the number of independent hyperplane normals);
    ``dimensionality`` when ``A`` is empty or the rank cannot be computed.

    ``orthogonality_defect`` is the defect of the shard's flatland basis ``Z`` (the conditioned lattice the cone
    samplers walk in) when the shard was already sampled, else None: extraction does not condition the cone (R75).
    The sampler records it when it first conditions the shard (:func:`record_orthogonality_defect`) and the analysis
    stage fills it into the record (:func:`update_shard_orthogonality_defects`).

    :param shard: The shard.
    :param found_constants: The constant names to record as *found* in this shard.
        ``None`` (default) uses every constant the shard is searched for
        (``shard.consts``) — appropriate for a self-contained DTO.  The extraction
        stage instead passes ``[]`` (nothing confirmed yet); the analysis stage
        later fills in only the constants an identified trajectory converged to,
        via :func:`update_shard_found_constants`.
    :return: The shard DTO.
    """
    cmf_id, shard_id, _ = derive_cmf_and_shard_ids(shard)

    encoding = tuple(getattr(shard, "encoding", ()) or ())
    dimensionality = len(shard.symbols)
    # Effective dimension: number of independent constraint rows (rank of A).
    dimension = dimensionality
    if shard.A is not None and shard.A.size > 0:
        try:
            dimension = int(np.linalg.matrix_rank(shard.A))
        except Exception:
            pass

    interior_point = None
    if shard.start_coord is not None:
        # Use ``_pq_to_jsonsafe`` (int when integer, else str): a rational shift
        # makes start coordinates like ``7/2``, and ``int(Rational(7, 2))``
        # returns ``3`` *without raising*, so a plain ``int()`` would silently
        # truncate the fraction.  Strings round-trip through ``sympify``.
        interior_point = tuple(_pq_to_jsonsafe(v) for v in shard.start_coord.values())

    orthogonality_defect = getattr(shard, "orthogonality_defect", None)

    return ShardDTO(
        shard_id=shard_id,
        cmf_id=cmf_id,
        shard_encoding=encoding,
        dimensionality=dimensionality,
        dimension=dimension,
        found_constants=(
            [c.name for c in shard.consts]
            if found_constants is None
            else list(found_constants)
        ),
        interior_point=interior_point,
        orthogonality_defect=orthogonality_defect,
    )


# ---------------------------------------------------------------------------
# Idempotent JSONL append
# ---------------------------------------------------------------------------

def _load_existing_ids(path: str, id_field: str) -> Set[str]:
    """
    Returns the set of ``id_field`` values already in a JSONL file.
    Malformed lines are skipped silently, consistent with ``load_seen_trajectories``.
    :param path: Path of the JSONL file.
    :param id_field: Name of the id field.
    :return: The ids present; an empty set when the file is absent.
    """
    seen: Set[str] = set()
    try:
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                value = record.get(id_field)
                if value is not None:
                    seen.add(value)
    except FileNotFoundError:
        pass
    return seen


def append_dtos_jsonl(
    path: str,
    dtos: Iterable,
    id_field: str,
) -> int:
    """
    Appends each DTO's JSON line to a JSONL file, skipping ids already present (in the file or earlier in
    ``dtos``) and DTOs whose id is None.
    :param path: Destination JSONL file. Its parent directory must exist.
    :param dtos: Iterable of dataclass DTOs that expose ``to_json_line()``.
    :param id_field: Field name to dedup on (e.g. ``"cmf_id"``, ``"shard_id"``).
    :return: Number of records actually appended (newcomers only). A torn last line (a write cut by a killed process)
        is cut first, so the first new record is not glued onto it (R102 #15).
    """
    from dreamer.utils.multi_processing import repair_trailing_fragment
    existing = _load_existing_ids(path, id_field)
    written = 0
    repair_trailing_fragment(path)
    with open(path, "a") as f:
        for dto in dtos:
            value = getattr(dto, id_field, None)
            if value is None or value in existing:
                continue
            f.write(dto.to_json_line() + "\n")
            existing.add(value)
            written += 1
    return written


# ---------------------------------------------------------------------------
# High-level helpers used by the stages
# ---------------------------------------------------------------------------

def write_cmf_records(
    root: str,
    cmf_data_list: List[CMFData],
) -> None:
    """
    Writes CmfDTOs and CmfFamilyDTOs into flat JSONL files under ``root``.
    Two files are produced (or extended) at the root level — one file for
    all CMFs across all constants, one for all families:
      * ``cmfs.jsonl``         — one ``CmfDTO`` per CMF (``found_constants``
                                 starts empty; call :func:`update_found_constants`
                                 after analysis to populate it).
      * ``cmf_families.jsonl`` — one ``CmfFamilyDTO`` per distinct family.
    :param root: Export root directory (``sys_config.EXPORT_CMFS``); created when missing.
    :param cmf_data_list: The loaded CMFs.
    """
    os.makedirs(root, exist_ok=True)

    # Write with found_constants=[] — updated after analysis via
    # update_found_constants() once we know which constants were actually found.
    cmf_dtos = [build_cmf_dto(data, []) for data in cmf_data_list]
    family_dtos = [build_cmf_family_dto(data.cmf) for data in cmf_data_list]

    append_dtos_jsonl(os.path.join(root, "cmfs.jsonl"), cmf_dtos, "cmf_id")
    append_dtos_jsonl(os.path.join(root, "cmf_families.jsonl"), family_dtos, "family_id")


def update_found_constants(
    root: str,
    cmf_name: str,
    const_names: List[str],
) -> bool:
    """
    Adds constant names to the ``found_constants`` list (kept sorted) of an existing CmfDTO in
    ``<root>/cmfs.jsonl``. Called after the analysis stage confirms which constants were identified in a CMF.
    Only adds names not already present (idempotent); the file is rewritten only when something changed.
    :param root: Export root directory holding ``cmfs.jsonl``.
    :param cmf_name: ``cmf_id`` of the record to update.
    :param const_names: Constant names to add.
    :return: True if a new name was added, False otherwise (including a missing file or record).
    """
    path = os.path.join(root, "cmfs.jsonl")
    if not os.path.exists(path):
        return False

    with open(path, "r") as f:
        lines = [ln for ln in (line.strip() for line in f) if ln]

    updated = False
    out_lines: List[str] = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            out_lines.append(line)
            continue
        if record.get("cmf_id") == cmf_name:
            existing = set(record.get("found_constants") or [])
            new_consts = [c for c in const_names if c not in existing]
            if new_consts:
                record["found_constants"] = sorted(existing | set(new_consts))
                updated = True
        out_lines.append(json.dumps(record))

    if updated:
        with open(path, "w") as f:
            f.write("\n".join(out_lines) + "\n")
    return updated


def update_shard_found_constants(
    root: str,
    cmf_name: str,
    found_by_shard_id: Dict[str, Iterable[str]],
) -> bool:
    """
    Adds identified constant names to per-shard records in ``<root>/<cmf>__shards.jsonl``.
    The extraction stage writes each shard with ``found_constants=[]``; this is called after analysis to record
    only the constants an identified trajectory actually converged to.
    Additive and idempotent (union with any existing names, kept sorted), so repeated runs and multi-constant runs
    accumulate rather than clobber.
    :param root: Export root directory holding the shard files.
    :param cmf_name: Name of the CMF whose shard file is updated.
    :param found_by_shard_id: ``{shard_id: identified constant names}``.
    :return: True if any record was updated, False otherwise (including a missing file).
    """
    path = shard_records_path(root, cmf_name)
    if not os.path.exists(path):
        return False

    with open(path, "r") as f:
        lines = [ln for ln in (line.strip() for line in f) if ln]

    updated = False
    out_lines: List[str] = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            out_lines.append(line)
            continue
        sid = record.get("shard_id")
        if sid in found_by_shard_id:
            existing = set(record.get("found_constants") or [])
            new_consts = {c for c in found_by_shard_id[sid] if c not in existing}
            if new_consts:
                record["found_constants"] = sorted(existing | new_consts)
                updated = True
        out_lines.append(json.dumps(record))

    if updated:
        with open(path, "w") as f:
            f.write("\n".join(out_lines) + "\n")
    return updated


def update_shard_orthogonality_defects(
    root: str,
    cmf_name: str,
    defect_by_shard_id: Dict[str, float],
) -> bool:
    """
    Fills the ``orthogonality_defect`` of per-shard records in ``<root>/<cmf>__shards.jsonl`` (R75). The extraction
    stage writes it as None; the analysis stage calls this with the defects its samplers recorded. Only a missing
    (None) value is filled: a stored number (records from before R75 computed it at extraction, with the same
    definition) is kept. The file is rewritten only when something changed.
    :param root: Export root directory holding the shard files.
    :param cmf_name: Name of the CMF whose shard file is updated.
    :param defect_by_shard_id: ``{shard_id: defect}``.
    :return: True if any record was updated, False otherwise (including a missing file).
    """
    path = shard_records_path(root, cmf_name)
    if not defect_by_shard_id or not os.path.exists(path):
        return False

    with open(path, "r") as f:
        lines = [ln for ln in (line.strip() for line in f) if ln]

    updated = False
    out_lines: List[str] = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            out_lines.append(line)
            continue
        value = defect_by_shard_id.get(record.get("shard_id"))
        if value is not None and record.get("orthogonality_defect") is None:
            record["orthogonality_defect"] = float(value)
            updated = True
        out_lines.append(json.dumps(record))

    if updated:
        with open(path, "w") as f:
            f.write("\n".join(out_lines) + "\n")
    return updated


def update_cmf_hyperplanes(
    root: str,
    cmf_name: str,
    hyperplanes: Iterable,
) -> bool:
    """
    Fills in ``cmf_hyperplanes`` for an existing CmfDTO record (replacing any previous list).
    The loading stage writes the CMF record with an empty hyperplane list because hyperplanes are only known after
    extraction. This helper reads all records of ``<root>/cmfs.jsonl``, updates the one for ``cmf_name`` and
    rewrites the file (``cmfs.jsonl`` is typically small, so this is cheap).
    :param root: Same root used by :func:`write_cmf_records` (``sys_config.EXPORT_CMFS``).
    :param cmf_name: Identifies the CmfDTO row to update (matches ``cmf_id``).
    :param hyperplanes: Iterable of ``Hyperplane`` objects; each is serialised via ``str(hp.expr)`` (objects
        without ``expr`` via ``str``).
    :return: True if a record was updated, False if no matching cmf_id was found or the file does not exist.
    """
    path = os.path.join(root, "cmfs.jsonl")
    if not os.path.exists(path):
        return False

    serialized = [str(getattr(hp, "expr", hp)) for hp in hyperplanes]

    with open(path, "r") as f:
        lines = [ln for ln in (line.strip() for line in f) if ln]

    updated = False
    out_lines: List[str] = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            out_lines.append(line)
            continue
        if record.get("cmf_id") == cmf_name:
            record["cmf_hyperplanes"] = serialized
            updated = True
        out_lines.append(json.dumps(record))

    if updated:
        with open(path, "w") as f:
            f.write("\n".join(out_lines) + "\n")
    return updated


def shard_records_path(root: str, cmf_name: str) -> str:
    """
    Returns the flat ``<root>/<cmf>__shards.jsonl`` path for a CMF. Characters other than letters, digits, ``-``
    and ``_`` in the name become ``_`` (an empty result becomes ``unknown``). Shared by the writer and reader so
    they can never drift apart.
    :param root: Export root directory.
    :param cmf_name: Name of the CMF.
    :return: The shard-records path.
    """
    safe_cmf = "".join(
        c if c.isalnum() or c in ("-", "_") else "_" for c in str(cmf_name)
    ).strip("_") or "unknown"
    return os.path.join(root, f"{safe_cmf}__shards.jsonl")


def write_shard_records(
    root: str,
    cmf_name: str,
    shards: Iterable[Shard],
    found_constants: Optional[List[str]] = None,
) -> int:
    """
    Writes ShardDTOs for one CMF into ``<root>/<cmf>__shards.jsonl``.
    :param root: Export root directory.
    :param cmf_name: Name of the CMF.
    :param shards: The CMF's shards.
    :param found_constants: Forwarded to :func:`build_shard_dto` for every shard.
        The extraction stage passes ``[]`` (no constant confirmed found until the
        analysis stage identifies one); ``None`` keeps the shard's candidate
        constants.
    :return: The number of new records appended (existing ids are skipped).
    """
    path = shard_records_path(root, cmf_name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    shard_dtos = [build_shard_dto(s, found_constants) for s in shards]
    return append_dtos_jsonl(path, shard_dtos, "shard_id")


def read_shard_records(
    root: str,
    cmf_name: str,
) -> List[ShardDTO]:
    """
    Reads the cached ShardDTOs for one CMF.
    The inverse of :func:`write_shard_records`: lets the extraction stage reload previously-computed shards
    (encoding + interior point) and skip re-running the expensive enumeration. Malformed lines are skipped rather
    than aborting the load.
    :param root: Export root directory.
    :param cmf_name: Name of the CMF.
    :return: The shard DTOs; ``[]`` when there is no file.
    """
    path = shard_records_path(root, cmf_name)
    if not os.path.isfile(path):
        return []
    out: List[ShardDTO] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(ShardDTO.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return out


# ---------------------------------------------------------------------------
# Shard reconstruction from JSONL (no pickle required)
# ---------------------------------------------------------------------------

def reconstruct_shard_from_dto(
    dto: "ShardDTO",
    cmf_data,
    constants: List[Constant],
    hyperplanes: Optional[list] = None,
) -> Optional[Shard]:
    """
    Reconstructs a live ``Shard`` object from a ``ShardDTO`` and its ``CMFData``.
    Hyperplanes are recomputed deterministically from the CMF (same logic as the extraction stage), so no separate
    hyperplane serialisation is needed. They depend only on the CMF, so a caller rebuilding several shards of one
    CMF derives them once and passes them in: the symbolic derivation can take seconds per call on a dense CMF
    (R104: 81 kite shards took ~40 min on Zeus with one derivation each).
    :param dto: Cached shard record.
    :param cmf_data: The CMFData (CMF object + shift) produced by the corresponding formatter's ``.to_cmf()``.
    :param constants: Constants to associate with the reconstructed shard.
    :param hyperplanes: ``extract_cmf_hyperplanes(cmf_data)`` when the caller already has it; None = derive it here.
    :return: The shard, or None when the encoding length does not match the current hyperplane count (stale
        cache from a changed CMF).
    """
    from dreamer.extraction.extractor import extract_cmf_hyperplanes

    hps = hyperplanes if hyperplanes is not None else extract_cmf_hyperplanes(cmf_data)
    if len(hps) != len(dto.shard_encoding):
        return None  # stale — encoding doesn't match current hyperplane set

    encoding = list(dto.shard_encoding)
    interior_point: Optional[Position] = None
    if dto.interior_point is not None:
        symbols = list(cmf_data.cmf.matrices.keys())
        # ``sympify`` (not ``int``): a rational shift makes coordinates like ``"3/2"``
        # (stored as a string by ``_pq_to_jsonsafe``), which ``int()`` cannot parse.
        # Matches the extractor's own DTO reconstruction and ``reconstruct_positions``.
        interior_point = Position(
            {s: sp.sympify(v) for s, v in zip(symbols, dto.interior_point)}
        )

    return Shard.from_cmf_data(
        cmf_data,
        constants,
        hps,
        encoding,
        interior_point,
        hyperplanes_already_shifted=False,
    )


def load_shards_from_export(
    export_root: str,
    constants: List[Constant],
    relevant_cmf_names: Optional[Dict[str, Optional[set]]] = None,
) -> Dict[Constant, List[Shard]]:
    """
    Loads previously-extracted shards from ``export_root`` without pickle.
    For each constant, scans ``<export_root>/<const>/`` for formatter JSON
    files (written by the loading stage as ``<cmf_name>.json``).  For each
    formatter, reconstructs a ``CMFData`` via ``.to_cmf()``, then loads the
    matching ``<cmf>__shards.jsonl`` and reconstructs ``Shard`` objects.

    A shard is included for a constant only when the constant's name appears
    in ``shard_dto.found_constants`` (populated after analysis). Formatters that
    fail to load are skipped with a warning.
    :param export_root: ``sys_config.EXPORT_CMFS`` — contains per-constant formatter JSONs and flat
        ``<cmf>__shards.jsonl`` files.
    :param constants: Constants to load shards for.
    :param relevant_cmf_names: Optional per-constant filter ``{constant name: allowed CMF names}``; a missing
        constant or a None value loads all CMFs under that constant. Mirrors ``__derive_relevant_cmf_names`` in
        ``System``.
    :return: ``{constant: shards}``, only for constants with at least one shard.
    """
    from dreamer.extraction.extractor import extract_cmf_hyperplanes
    from dreamer.loading.funcs.formatter import Formatter
    from dreamer.utils.logger import Logger

    result: Dict[Constant, List[Shard]] = {}

    for const in constants:
        safe_key = "".join(c for c in const.name if c.isalnum() or c in ("-", "_"))
        const_path = os.path.join(export_root, safe_key)
        if not os.path.isdir(const_path):
            continue

        allowed = (relevant_cmf_names or {}).get(const.name)  # None → all CMFs

        shards_for_const: List[Shard] = []

        for fname in sorted(os.listdir(const_path)):
            if not fname.endswith(".json"):
                continue
            cmf_name = os.path.splitext(fname)[0]
            if allowed is not None and cmf_name not in allowed:
                continue

            formatter_path = os.path.join(const_path, fname)
            try:
                with open(formatter_path, "r") as fh:
                    raw = json.load(fh)
                formatter = Formatter.from_json_obj(raw)
                cmf_data = formatter.to_cmf()
            except Exception as exc:
                Logger(
                    f"load_shards_from_export: could not load formatter "
                    f"{formatter_path}: {exc}",
                    Logger.Levels.warning,
                ).log()
                continue

            dtos = read_shard_records(export_root, cmf_data.cmf_name)
            if not dtos:
                continue

            hps = None  # the CMF's hyperplanes, derived once for all its shards (R104)
            for dto in dtos:
                if const.name not in (dto.found_constants or []):
                    continue  # not identified for this constant yet
                if hps is None:
                    hps = extract_cmf_hyperplanes(cmf_data)
                shard = reconstruct_shard_from_dto(dto, cmf_data, [const], hps)
                if shard is not None:
                    shards_for_const.append(shard)

        if shards_for_const:
            result[const] = shards_for_const

    return result
