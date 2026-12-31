"""
Process pools, the per-shard result writer and the JSONL readers of the pipeline.

1. **Core budget and pools**: ``search_worker_budget`` (cores for every pool) and
   ``create_pool`` (a ``ResilientPool`` whose workers replay the parent's config).

2. **Result writer** (``worker_pool``): a context manager yielding a
   ``push(item)`` callable that transforms each item (``worker_fn``) and
   appends it to the shard's JSONL (``writer_fn``) in the calling process.
   Per-item functions plugged into it by the Search stage:
     - ``sink_item_dto``         — unwraps a search sink tuple to its record.
     - ``write_jsonl_line``     — appends one DTO/patch as a JSON line.

3. **Cross-run reuse helpers**: ``load_seen_trajectories`` (and its search-stage
   wrappers ``load_seen_trajectories_for_search`` / ``load_seed_trajectories``)
   read existing JSONL files so the stages can skip already-computed work at the
   trajectory level; ``repair_trailing_fragment`` cuts a half-written last line
   (every JSONL writer calls it before its first append: ``worker_pool``, the
   analysis carry-over, ``BufferedJsonlWriter``, the atlas and consolidation writers).
   ``load_seen_shards`` and ``load_seen_trajectory_ids`` are generic helpers not
   used by the pipeline.
"""

import io
import json
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, Optional


from dreamer.configs import config
from dreamer.configs.system import sys_config


# ---------------------------------------------------------------------------
# Core budget
# ---------------------------------------------------------------------------

def search_worker_budget() -> int:
    """Return the number of cores available to search / analysis pools.

    Single source of truth for sizing every search/eval pool:
    ``sys_config.TOTAL_CORES``, else the cores this run was *allocated* (batch
    scheduler request / affinity mask / machine — see
    :func:`dreamer.utils.allocation.available_cores`).  No core is reserved:
    Tier-2 attributes are computed inside the same pool tasks as Tier-1.

    :return: Worker budget, floored at 1.
    """
    from dreamer.utils.allocation import available_cores
    return available_cores()


# ---------------------------------------------------------------------------
# Config propagation for child processes
# ---------------------------------------------------------------------------

def _init_worker(config_overrides: dict) -> None:
    """Initialise the global config in a freshly-spawned worker process.

    ``mp.Process`` and ``ProcessPoolExecutor`` workers start with a clean
    namespace; calling this at the top of each worker re-applies the same
    config overrides that were active in the parent.

    :param config_overrides: ``config.export_configurations()`` of the parent.
    """
    config.configure(**config_overrides)


def create_process_pool_executor() -> ProcessPoolExecutor:
    """Return a ``ProcessPoolExecutor`` whose workers inherit the current config.

    Sized by :func:`search_worker_budget` — never the executor's default
    ``os.cpu_count()``, which on an unconfined batch node is the whole machine.
    Not used by the pipeline at present.

    :return: The executor.
    """
    from dreamer.utils.mp_context import pool_context
    return ProcessPoolExecutor(
        max_workers=search_worker_budget(),
        mp_context=pool_context(),
        initializer=_init_worker,
        initargs=(config.export_configurations(),),
    )


def create_pool(name: str = "pool"):
    """Return a process pool whose workers inherit the current config.

    A :class:`~dreamer.utils.resilient_pool.ResilientPool` (survives dead
    workers instead of hanging), sized by :func:`search_worker_budget`.  Used by
    the legacy (V1) searchers and shard encoding; the pipeline stages use a
    stage pool (:class:`~dreamer.utils.stage_pool.StagePool`) and the optimisers
    an eval pool (:func:`~dreamer.search.methods.flatland.parallel_eval.make_eval_pool`).

    :param name: Label shown in the pool's recovery warnings.
    :return: The pool (use as a context manager).
    """
    from dreamer.utils.resilient_pool import ResilientPool
    return ResilientPool(
        search_worker_budget(),
        initializer=_init_worker,
        initargs=(config.export_configurations(),),
        max_tasks_per_child=getattr(sys_config, "POOL_MAX_TASKS_PER_CHILD", None),
        name=name,
    )


# ---------------------------------------------------------------------------
# Generic producer → workers → writer pipeline
# ---------------------------------------------------------------------------

def _identity(item: Any) -> Any:
    """
    Default ``worker_fn`` of :func:`worker_pool`.
    :param item: Any item.
    :return: The item unchanged.
    """
    return item


@contextmanager
def worker_pool(
    *,
    worker_fn: Optional[Callable[[Any], Any]],
    writer_fn: Callable[[Any, Any], None],
    output_path: str,
) -> Iterator[Callable[[Any], None]]:
    """Context manager yielding a ``push(item)`` callable that writes results.

    Each pushed item flows ``worker_fn → writer_fn`` on the caller's thread and
    is appended to *output_path*, flushed every ``system.WRITER_BATCH_SIZE``
    records and on exit.  ``push.write_chunk(items)`` writes several items in
    one ``write`` call and flushes (the micro-climb's chunks, R91).  No subprocesses: trajectory work runs in the stage /
    eval pools, and this writer — in the main process — is the only writer of
    the per-shard JSONL.

    Every written record is also reported to the run monitor
    (:func:`dreamer.utils.monitoring.report_result`, best δ per CMF / shard).

    :param worker_fn: Per-item transform (``None`` = identity), e.g.
        :func:`sink_item_dto`.
    :param writer_fn: Per-item sink ``(item, fout)``, e.g. :func:`write_jsonl_line`.
    :param output_path: File to append to (opened once, in append mode; a torn last line is cut first, so the first
        new row is not glued onto it, R102 #15).
    :return: Yields ``push(item)``.
    """
    from dreamer.utils.monitoring import report_result
    effective_worker_fn = worker_fn if worker_fn is not None else _identity
    batch_size = int(config.system.WRITER_BATCH_SIZE)
    repair_trailing_fragment(output_path)
    with open(output_path, "a") as fout:
        pending = 0

        def push(item: Any) -> None:
            """
            Transform, write and report one item; flush every ``batch_size`` items.
            :param item: The pushed item (e.g. a search sink tuple).
            """
            nonlocal pending
            record = effective_worker_fn(item)
            writer_fn(record, fout)
            report_result(record)              # best δ per CMF / shard for the run monitor
            pending += 1
            if pending >= batch_size:
                fout.flush()
                pending = 0

        def write_chunk(items) -> None:
            """
            Write several items as one chunk: their lines in one ``write`` call, then flush, so the chunk reaches the
            file whole (a kill before the call leaves none of it; the loader skips a cut-off last line).
            :param items: The pushed items, in order.
            """
            nonlocal pending
            records = [effective_worker_fn(item) for item in items]
            buf = io.StringIO()
            for record in records:
                writer_fn(record, buf)
            fout.write(buf.getvalue())
            fout.flush()
            pending = 0
            for record in records:
                report_result(record)

        push.write_chunk = write_chunk
        yield push


def sink_item_dto(item):
    """Per-item ``worker_fn`` of the direct-write sinks: unwrap the record.

    Search methods push ``(trajectory_matrix, constant_sympy, dto_or_patch)``
    tuples (Tier-2 attributes are already inside the DTO — they are computed in
    the walk task); the writer only needs the record.

    :param item: A sink tuple, or a bare DTO / patch dict.
    :return: The DTO or patch dict to write.
    """
    if isinstance(item, tuple) and len(item) == 3:
        return item[2]
    return item


#: Structural keys a patch dict may carry for identity / handler reconstruction; a
#: patch with *only* these adds no new metric and is dropped instead of bloating
#: the JSONL with a no-op line.
_PATCH_STRUCTURAL_KEYS = frozenset(
    {"trajectory_id", "constant", "direction", "start_point"}
)


def write_jsonl_line(item, fout) -> None:
    """Per-item writer: serialise *item* as one **flat** JSON line.

    Dicts (patches) go through ``json.dumps``; DTO objects use their
    ``to_json_line()`` method.  The caller's open file handle does the actual
    ``write``.

    A patch carrying only structural keys (``trajectory_id`` / ``constant`` /
    ``direction`` / ``start_point``) has no new metric — silently drop it.  Full
    ``TrajectoryDTO`` objects always go through: that's the base row for a
    ``(trajectory, constant)`` pair.

    :param item: A ``TrajectoryDTO`` (or any object with ``to_json_line()``) or a patch dict.
    :param fout: Open text file to append the line to.
    """
    if isinstance(item, dict):
        if not (set(item.keys()) - _PATCH_STRUCTURAL_KEYS):
            return
        line = json.dumps(item)
    else:
        line = item.to_json_line()
    fout.write(line + "\n")


# ---------------------------------------------------------------------------
# Deduplication helpers
# ---------------------------------------------------------------------------

class Omitted:
    """Stands in for a large stored attribute value dropped on a *slim* load.

    The key stays in the record, so presence / staleness checks
    (``stale_attributes``, the attribute report) behave exactly as with the
    value; only the value itself is not held in memory.  Deliberately **not**
    JSON-serialisable: writing a slim record back to disk raises instead of
    silently replacing the stored value.

    :param size: Length of the omitted value's JSON text (characters).
    """

    __slots__ = ("size",)

    def __init__(self, size: int):
        """
        :param size: Length of the omitted value's JSON text (characters).
        """
        self.size = size

    def __repr__(self) -> str:
        """
        :return: ``<omitted value: N chars>``.
        """
        return f"<omitted value: {self.size} chars>"

    def __eq__(self, other) -> bool:
        """
        Two placeholders are equal when they stand for values of the same size.
        :param other: Object to compare.
        :return: True for an ``Omitted`` of the same size.
        """
        return isinstance(other, Omitted) and other.size == self.size

    __hash__ = None


#: Default ``omit_values_over`` of the stages' slim loads (characters of JSON).
#: Every scalar metric, start / direction and (p, q) vector is far below it;
#: symbolic Tier-3 values (e.g. a recurrence ``relation``: 0.3-2 MB per row,
#: measured 2026-10-15) are far above.
SLIM_VALUE_CHARS = 4096


def _slim(record: dict, limit: int) -> dict:
    """
    Replace values longer than *limit* JSON characters by :class:`Omitted`
    (in place), except Tier-1 core fields, fingerprints and scalars.
    :param record: A flat JSONL record.
    :param limit: Largest JSON length (characters) kept.
    :return: The same record.
    """
    from dreamer.utils.storage.dtos import TrajectoryDTO

    keep = TrajectoryDTO.CORE_FIELDS
    for key, value in record.items():
        if key in keep or key == "fingerprints" or isinstance(value, (int, float, bool)) or value is None:
            continue
        size = len(value) if isinstance(value, str) else len(json.dumps(value))
        if size > limit:
            record[key] = Omitted(size)
    return record


def load_seen_trajectories(
    jsonl_path: str, *, omit_values_over: Optional[int] = None, max_bytes: Optional[int] = None,
) -> Dict[str, Dict[str, dict]]:
    """Read and merge all ``(trajectory, constant)`` rows from a JSONL file.

    Each line is a **flat** record (see :class:`TrajectoryDTO`).  Rows are keyed by
    the composite ``(trajectory_id, constant)`` and folded into a nested
    ``{trajectory_id: {constant: record}}`` map — the natural shape for the reuse
    decision "have I computed this walk, for this constant, under the current
    config?".  Because the schema is flat, merging a patch into its base row is a
    plain last-write-wins ``dict.update`` (no special-cased nested dict).

    :param jsonl_path: The per-shard JSONL.
    :param omit_values_over: *Slim* load: stored values whose JSON text is longer
        than this many characters are replaced by :class:`Omitted` (Tier-1 core
        fields and fingerprints are always kept).  For callers that need only
        Tier-1 values, scalar metrics and *which* attributes exist — a shard
        whose rows carry Tier-3 ``relation`` strings can be ~1 GB on disk, all of
        which a full load keeps in memory.  ``None`` (default) keeps everything.
    :param max_bytes: Read only the complete rows inside the file's first *max_bytes*
        bytes (the file as it was when a shard's search started; see
        :func:`load_seed_trajectories`).  ``None`` reads the whole file.
    :return: The merged map; an empty dict if the file does not exist.
    """
    merged: Dict[str, Dict[str, dict]] = {}
    try:
        with open(jsonl_path, "rb") as f:           # streamed: shard files can be large
            used = 0
            for raw in f:
                if max_bytes is not None:
                    used += len(raw)
                    if used > max_bytes or not raw.endswith(b"\n"):
                        break                       # past the prefix, or an incomplete row
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tid = record.get("trajectory_id")
                const = record.get("constant")
                if tid is None or const is None:
                    continue
                if omit_values_over is not None:
                    _slim(record, omit_values_over)
                bucket = merged.setdefault(tid, {})
                if const not in bucket:
                    bucket[const] = record
                else:
                    base = bucket[const]
                    fps = record.pop("fingerprints", None)
                    base.update(record)            # flat merge, later wins
                    if fps:                        # per-attribute fps: deep merge
                        base.setdefault("fingerprints", {}).update(fps)
    except FileNotFoundError:
        pass
    return merged


def load_seen_trajectories_for_search(output_path: str, shard_id: str) -> Dict[str, dict]:
    """Load the search-stage trajectory cache for one shard, seeding from a
    separate analysis-stage store when configured.

    By default the analysis and search stages share one per-shard JSONL under
    ``EXPORT_SEARCH_RESULTS``, so the search stage transparently reuses the
    records the analyzer already computed.  When
    ``config.analysis.STORE_TRAJECTORIES_SEPARATELY`` is enabled the analyzer
    writes its records to a parallel per-shard file under
    ``sys_config.EXPORT_ANALYSIS_RESULTS`` instead.  To keep cross-stage cache
    reuse, this helper copies any analysis record for *shard_id* that is not yet
    present in the search file **into** the search file, so the search results
    JSONL stays the self-contained record consumed downstream (summary,
    best-delta reporting) while the analysis store remains a separate pristine
    copy.

    Copied records are de-duplicated by ``trajectory_id``, so re-running the
    search stage never appends an analysis record twice.

    :param output_path: ``EXPORT_SEARCH_RESULTS/<shard_id>.jsonl`` path the
        search stage reads and writes.
    :param shard_id: Structural shard id; names the analysis-store file.
    :return: Merged ``{trajectory_id: {constant: record}}`` cache for the shard.
    """
    # Slim: the search reuses Tier-1 values and scalar metrics only; large Tier-3
    # values (e.g. ``relation``) would otherwise stay in memory for the whole search.
    seen = load_seen_trajectories(output_path, omit_values_over=SLIM_VALUE_CHARS)

    if not config.analysis.STORE_TRAJECTORIES_SEPARATELY:
        return seen

    analysis_path = os.path.join(
        sys_config.EXPORT_ANALYSIS_RESULTS, f"{shard_id}.jsonl"
    )
    # Misconfiguration guard: if the analysis store points at the search file
    # there is nothing to carry over.
    if os.path.abspath(analysis_path) == os.path.abspath(output_path):
        return seen

    analysis_seen = load_seen_trajectories(analysis_path)
    # Carry over each (trajectory, constant) row the search file doesn't yet have.
    carryover: list = []
    for tid, by_const in analysis_seen.items():
        for const, rec in by_const.items():
            if const not in seen.get(tid, {}):
                carryover.append(rec)
    if carryover:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        repair_trailing_fragment(output_path)             # not glued onto a torn last line (R102 #15)
        with open(output_path, "a") as fout:
            for rec in carryover:
                fout.write(json.dumps(rec) + "\n")
                seen.setdefault(rec["trajectory_id"], {})[rec["constant"]] = _slim(rec, SLIM_VALUE_CHARS)
    return seen


def seed_prefix_size(shard_id: str) -> int:
    """
    Current size in bytes of a shard's JSONL, after cutting a torn last line: what a concurrent search run records
    before the shard's first attempt, so that a re-run after its process died seeds from that part only
    (:func:`load_seed_trajectories`).  The cut comes first because the first attempt cuts it too; a size measured
    before it would also cover the first attempt's rows (R102 #15).

    :param shard_id: Shard id.
    :return: The size, 0 when the file is missing.
    """
    path = os.path.join(sys_config.EXPORT_SEARCH_RESULTS, f"{shard_id}.jsonl")
    repair_trailing_fragment(path)
    return os.path.getsize(path) if os.path.exists(path) else 0


def load_seed_trajectories(output_path: str, shard_id: str, upto: int) -> Dict[str, dict]:
    """The shard's rows as they were when its search first started (SA seed candidates).

    A shard re-run after its process died must search exactly as if it had not been
    interrupted.  Its JSONL then also holds the rows the killed attempt wrote; using
    those as seed candidates would start a different search.  So seeds come from the
    file's first *upto* bytes (its size recorded before the first attempt) plus, when
    analysis rows are stored separately, the analysis store — the same rows the first
    attempt saw.  All rows still serve as the value cache (a stored walk is not repeated).

    :param output_path: The shard's search JSONL.
    :param shard_id: Structural shard id (names the analysis-store file).
    :param upto: Size of *output_path* in bytes before the first attempt.
    :return: ``{trajectory_id: {constant: record}}`` (slim, as for the search).
    """
    seen = load_seen_trajectories(output_path, omit_values_over=SLIM_VALUE_CHARS, max_bytes=upto)
    if config.analysis.STORE_TRAJECTORIES_SEPARATELY:
        analysis_path = os.path.join(sys_config.EXPORT_ANALYSIS_RESULTS, f"{shard_id}.jsonl")
        if os.path.abspath(analysis_path) != os.path.abspath(output_path):
            for tid, by_const in load_seen_trajectories(analysis_path).items():
                for const, rec in by_const.items():
                    seen.setdefault(tid, {}).setdefault(const, _slim(rec, SLIM_VALUE_CHARS))
    return seen


def repair_trailing_fragment(path: str) -> None:
    """Cut off a half-written last line (a process killed mid-write leaves one).

    Rows end with a newline, so text after the last newline is not a row; the next
    append would otherwise glue a new row onto it.  Complete rows are never touched;
    a cut is logged as a warning.  A missing file is ignored.

    :param path: The JSONL file.
    """
    try:
        with open(path, "rb+") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size == 0:
                return
            f.seek(size - 1)
            if f.read(1) == b"\n":
                return
            pos, chunk = size, 1 << 16
            while pos > 0:                           # find the last newline
                start = max(0, pos - chunk)
                f.seek(start)
                block = f.read(pos - start)
                k = block.rfind(b"\n")
                if k >= 0:
                    keep = start + k + 1
                    break
                pos = start
            else:
                keep = 0
            f.truncate(keep)
    except FileNotFoundError:
        return
    from dreamer.utils.logger import Logger
    Logger(f"{path}: cut off an incomplete last line ({size - keep} bytes, a write interrupted by a "
           f"killed process); all complete rows kept.", Logger.Levels.warning).log()


def load_seen_shards(jsonl_path: str) -> Dict[str, dict]:
    """Read JSONL records keyed by ``shard_id`` (last record wins on collisions).

    Generic helper, not used by the pipeline (the stages reuse work per
    trajectory, see :func:`load_seen_trajectories`); kept for ad-hoc tools that
    need shard-level views of JSONL outputs.

    :param jsonl_path: A JSONL file.
    :return: ``{shard_id: last record}``; an empty dict if the file does not exist.
    """
    merged: Dict[str, dict] = {}
    try:
        with open(jsonl_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    sid = record.get("shard_id")
                    if sid is not None:
                        merged[sid] = record
                except json.JSONDecodeError:
                    continue
    except FileNotFoundError:
        pass
    return merged


def load_seen_trajectory_ids(jsonl_path: str) -> set:
    """Return the set of ``trajectory_id`` values in an existing JSONL file.

    Reads ids directly (independent of the ``constant`` column, unlike
    :func:`load_seen_trajectories`).  Not used by the pipeline at present.

    :param jsonl_path: A JSONL file.
    :return: The ids; an empty set if the file does not exist.
    """
    ids: set = set()
    try:
        with open(jsonl_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tid = record.get("trajectory_id")
                if tid is not None:
                    ids.add(tid)
    except FileNotFoundError:
        pass
    return ids
