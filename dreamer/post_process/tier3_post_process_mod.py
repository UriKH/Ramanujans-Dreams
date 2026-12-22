"""
Tier3PostProcessModV1 — post-process stage.

Runs once, after the Search stage finishes, in three independent sub-stages:

1. **Tier-3 attributes** (when ``post_process.TIER3_ATTRIBUTES`` is not empty): for every
   constant in the search priorities, scans its per-shard JSONL files and computes the
   configured Tier-3 attributes (e.g. ``asymptotics``, ``kamidelta``) for any trajectory
   that lacks them (or has them stale).  Results are appended as patch records; the
   merge-on-read reader transparently folds them into the base records on the next load.
2. **Form verification** (R36, when ``post_process.VERIFY_FORMS``): walks the best-δ row of
   every distinct identified form deeper and records ``verified`` (see
   :mod:`dreamer.post_process.verify_forms`).
3. **Graphs** (when any ``config.graph`` output is enabled): :class:`dreamer.graphing.Grapher`.

The Tier-3 attribute sub-stage works as follows.

Process model:

  Plan (main process, cheap)
    For every prioritised shard JSONL:
      1. Merge existing records once (so we know which Tier-3 attrs are present).
      2. For each (trajectory, constant) row missing some Tier-3 attrs (and not
         pre-skipped by a top-N gate), queue a small ``Tier3Task``: the row's stored
         seed fields (start / direction, depth, Tier-1 values), the constant, the
         attribute specs to compute and the gate context.

  Compute (one stage-wide ``StagePool``)
    The CMF lookup is handed to every worker once.  ``_tier3_task`` rebuilds
    the trajectory at the row's own walk depth, seeds the handler with the
    row's Tier-1 values and computes only the missing / stale attributes
    (``attributes_patch``); tasks from all shards share the pool
    (one task at a time → dynamic load balancing over every core).

  Write (main process — single writer)
    Each returned patch is appended through a ``BufferedJsonlWriter`` with
    ``write_jsonl_line`` (structural-only patches are dropped).

The Tier-3 sub-stage short-circuits when ``post_process.TIER3_ATTRIBUTES`` is
empty — no JSONL is read for it, no subprocesses created.
"""

import os
from collections import defaultdict, namedtuple
from typing import Dict, List, Optional, Set, Tuple

import sympy as sp

from dreamer.configs import config
from dreamer.configs.system import sys_config
from dreamer.utils.constants.constant import Constant
from dreamer.utils.logger import Logger
from dreamer.utils.multi_processing import (
    SLIM_VALUE_CHARS,
    load_seen_trajectories,
    write_jsonl_line,
)
from dreamer.utils.stage_pool import (
    BufferedJsonlWriter,
    StagePool,
    TaskError,
    stage_extra,
    total_core_budget,
)
from dreamer.utils.schemes.module import CatchErrorInModule
from dreamer.utils.schemes.post_process_scheme import PostProcessModScheme
from dreamer.utils.schemes.searchable import Searchable
from dreamer.utils.storage import Formats
from dreamer.utils.storage.attribute_registry import attribute_name, compute_attributes
from dreamer.utils.storage.handler_reconstruction import (
    build_cmf_lookup_from_priorities,
    reconstruct_positions,
)
from dreamer.utils.storage.predicate_specs import (
    TopNSelector,
    iter_top_n_selectors,
    parse_predicate_spec,
)
from dreamer.utils.storage.record_metrics import METRIC_EXTRACTORS
from dreamer.utils.storage.attribute_fingerprints import stale_attributes
from dreamer.utils.storage.trajectory_attributes import (
    TrajectoryAttributesHandler,
    attributes_patch,
    derive_cmf_and_shard_ids,
)
from dreamer.utils.ui.tqdm_config import SmartTQDM
from dreamer.utils.task_memory import releases_task_memory

post_process_config = config.post_process


#: One Tier-3 unit of work: a stored ``(trajectory, constant)`` row missing a
#: Tier-3 attribute.  Carries only small, picklable data — the CMF itself is
#: resolved inside the worker from the stage's ``cmf_lookup``.
Tier3Task = namedtuple(
    "Tier3Task", ["jsonl_path", "cmf_name", "record", "constant", "specs", "context"],
)

#: Stored-row fields a Tier-3 worker needs (positions + the Tier-1 seed).
_SEED_FIELDS = (
    "trajectory_id", "constant", "start_point", "direction", "walk_depth", "walk_type",
    "delta", "identified", "p_vector", "q_vector", "projection_column",
)


#: One R36 self-check: the best-δ row of one (shard, constant, form).
VerifyTask = namedtuple("VerifyTask", ["jsonl_path", "cmf_name", "record", "constant"])

#: Stored-row fields the self-check needs.
_VERIFY_FIELDS = (
    "trajectory_id", "constant", "start_point", "direction", "walk_type", "delta", "identified", "p_vector",
    "q_vector", "projection_column", "delta_depth", "identify_digits",
)


@releases_task_memory
def _verify_task(task: "VerifyTask"):
    """Stage-pool task: walk one identified row deeper and check its form (R36, :func:`verify_row`).

    The walk depth is ``delta_depth * VERIFY_DEPTH_FACTOR + 1``, in the row's own walk type; the CMF comes from
    the stage's ``cmf_lookup``.

    :param task: The row to verify.
    :return: The patch, or :class:`TaskError`.
    """
    from dreamer.post_process.verify_forms import verify_row
    try:
        cmf = stage_extra("cmf_lookup", {})[task.cmf_name]
        start, direction = reconstruct_positions(cmf, task.record)
        depth = int(task.record["delta_depth"] * post_process_config.VERIFY_DEPTH_FACTOR) + 1
        handler = TrajectoryAttributesHandler.from_cmf(cmf, direction, start, walk_depth=depth,
                                                       walk_type=task.record.get("walk_type"))
        return verify_row(handler, task.record, task.constant, post_process_config.VERIFY_DEPTH_FACTOR,
                          post_process_config.VERIFY_MARGIN_DIGITS)
    except Exception as e:  # noqa: BLE001 — one bad row must not abort the stage
        return TaskError(task.record.get("trajectory_id"), str(e))


@releases_task_memory
def _tier3_task(task: "Tier3Task"):
    """Stage-pool task: compute the stale Tier-3 attributes of one stored row.

    Rebuilds the trajectory from the CMF at the row's **own** walk depth and
    seeds the handler with the row's Tier-1 values (``attributes_patch``), so the
    Tier-3 attributes see the same δ / p,q / depth as Tier-1 — no LIReC, and no
    walk beyond what the attributes themselves need.

    :param task: The row and the attribute specs to compute.
    :return: The patch dict (values + fingerprints), or :class:`TaskError`.
    """
    try:
        cmf = stage_extra("cmf_lookup", {})[task.cmf_name]
        start, direction = reconstruct_positions(cmf, task.record)
        # The row's own walk type (a per-CMF use_inv_t may differ from the global).
        handler = TrajectoryAttributesHandler.from_cmf(
            cmf, direction, start, walk_depth=task.record.get("walk_depth"),
            walk_type=task.record.get("walk_type"),
        )
        return attributes_patch(handler, task.constant, task.record, task.specs, context=task.context)
    except Exception as e:  # noqa: BLE001 — one bad row must not abort the stage
        return TaskError(task.record.get("trajectory_id"), str(e))


# ---------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------

class Tier3PostProcessModV1(PostProcessModScheme):
    """Default post-process implementation — patches existing JSONL files
    with Tier-3 attributes and form-verification results, then draws the graphs.

    See module docstring for the full data flow.
    """

    def __init__(
        self,
        priorities: Dict[Constant, List[Searchable]],
    ):
        """
        :param priorities: Search-stage priorities; provides the in-memory
            CMF lookup keyed by ``cmf_name``.
        """
        super().__init__(
            priorities,
            description='Tier-3 post-process — fills expensive attributes via patch records',
            version='1.0.0',
        )
        self._cmf_lookup: Dict[str, object] = self._build_cmf_lookup(priorities)
        self._shard_lookup: Dict[Tuple[str, str], Tuple[Searchable, Constant]] = (
            self._build_shard_lookup(priorities)
        )

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    @CatchErrorInModule(with_trace=sys_config.MODULE_ERROR_SHOW_TRACE, fatal=False)
    def execute(self) -> None:
        """
        Runs the enabled sub-stages in order: Tier-3 attributes, form verification (R36), graphs. An error is
        logged and does not stop the run (non-fatal module).
        """
        # Three independent sub-stages: Tier-3 attribute computation, form
        # verification and graphing.  Each can be enabled alone (e.g. graphs over
        # already-computed JSONL with no new attributes).  Compute first so graphs
        # see fresh metrics.
        if post_process_config.TIER3_ATTRIBUTES:
            self._compute_attributes_stage()
        if post_process_config.VERIFY_FORMS:
            self._verify_forms_stage()
        self._graphing_stage()

    def _compute_attributes_stage(self) -> None:
        """Tier-3 sub-stage: rank (top-N gates), plan one task per row missing an attribute, compute on one pool,
        append the patches (main process is the single writer)."""
        Logger(
            Logger.buffer_print(
                sys_config.LOGGING_BUFFER_SIZE,
                'Post-process: Tier-3 attributes',
                '=',
            ),
            Logger.Levels.message,
        ).log()


        shard_paths = self._shard_paths()
        if not shard_paths:
            return

        # Phase 1 — ranking.  Precompute, for every "top N … in shard|cmf"
        # selector referenced in the config, the set of trajectory ids that
        # qualify.  Reads only stored JSONL metric values (no re-walk); skipped
        # entirely when no top-N selector is configured.
        selectors = iter_top_n_selectors(post_process_config.TIER3_ATTRIBUTES)
        top_n_sets = self._compute_top_n_sets(selectors) if selectors else {}

        # Phase 2 — plan (main process, cheap): one task per (trajectory,
        # constant) row missing a Tier-3 attribute that can actually be computed,
        # across *all* prioritised shards.
        tasks: List[Tier3Task] = []
        for shard_jsonl in shard_paths:
            planned = self._plan_jsonl(shard_jsonl, top_n_sets)
            Logger(
                f"Tier-3 {os.path.basename(shard_jsonl)[:28]}…: {len(planned)} rows to (re)compute",
                Logger.Levels.info,
            ).log()
            tasks.extend(planned)
        if not tasks:
            return

        # Phase 3 — compute on one stage-wide pool (the CMF lookup is handed to the
        # workers once); the main process is the single writer of the patches.
        workers = min(total_core_budget(), len(tasks))
        with StagePool(workers=workers, extra={"cmf_lookup": self._cmf_lookup}) as pool, \
                BufferedJsonlWriter() as writer:
            results = pool.imap(_tier3_task, tasks)
            for task, res in zip(
                tasks,
                SmartTQDM(results, total=len(tasks), desc='Tier-3 trajectories: ',
                          **sys_config.TQDM_CONFIG),
            ):
                if isinstance(res, TaskError):
                    Logger(
                        f"Tier-3 handler error for trajectory {str(task.record.get('trajectory_id'))[:8]}…: "
                        f"{res.message}",
                        Logger.Levels.warning,
                    ).log()
                    continue
                write_jsonl_line(res, writer.sink(task.jsonl_path))

    def _shard_paths(self) -> List[str]:
        """The JSONL files of the shards that survived analysis (each shard once; missing files skipped).

        :return: Paths, possibly empty.
        """
        dir_path = sys_config.EXPORT_SEARCH_RESULTS
        if not os.path.isdir(dir_path):
            Logger(
                f"No search results directory at {dir_path}; skipping post-process.",
                Logger.Levels.warning,
            ).log()
            return []

        # Restrict to shards that survived analysis (i.e. live in
        # ``self.priorities``).  Extraction may have produced JSONLs for
        # shards that didn't pass the identification threshold, but Tier-3
        # attributes on those are wasted work — we only want to spend the
        # compute budget on shards downstream stages actually care about.
        # Duplicate shards (same id under multiple constants) are scanned
        # once; the JSONL records carry per-constant attributes so all
        # constants are still covered.
        shard_paths: List[str] = []
        seen_ids: set = set()
        suffix = '.' + Formats.JSONL.value
        for shards in self.priorities.values():
            for shard in shards:
                try:
                    _, shard_id, _ = derive_cmf_and_shard_ids(shard)
                except Exception as e:
                    Logger(
                        f"Skipping shard with unresolvable id during post-process: {e}",
                        Logger.Levels.warning,
                    ).log()
                    continue
                if shard_id in seen_ids:
                    continue
                seen_ids.add(shard_id)
                path = os.path.join(dir_path, shard_id + suffix)
                if not os.path.isfile(path):
                    # Analyzer didn't write a JSONL for this shard — nothing
                    # to patch.  Quiet skip (a missing file isn't an error).
                    continue
                shard_paths.append(path)

        return shard_paths

    def _verify_forms_stage(self) -> None:
        """R36: deep-walk self-check of every distinct identified form (see :mod:`dreamer.post_process.verify_forms`).

        One task per (shard, constant, form), on the form's best-δ row; each result is a patch (``verified`` and its
        numbers); a failure is also a ``form_verification_failed`` warning event.  Nothing is deleted.
        """
        from dreamer.post_process.verify_forms import failure_message, rows_to_verify
        Logger(Logger.buffer_print(sys_config.LOGGING_BUFFER_SIZE, 'Post-process: form verification', '='),
               Logger.Levels.message).log()
        tasks: List[VerifyTask] = []
        for path in self._shard_paths():
            merged = load_seen_trajectories(path, omit_values_over=SLIM_VALUE_CHARS)
            for record in rows_to_verify(merged or {}):
                if record.get("cmf_id") not in self._cmf_lookup:
                    continue
                tasks.append(VerifyTask(path, record.get("cmf_id"), {k: record.get(k) for k in _VERIFY_FIELDS},
                                        self._constant_sympy(record)))
        if not tasks:
            return
        failed = 0
        workers = min(total_core_budget(), len(tasks))
        with StagePool(workers=workers, extra={"cmf_lookup": self._cmf_lookup}) as pool, \
                BufferedJsonlWriter() as writer:
            for task, res in zip(tasks, SmartTQDM(pool.imap(_verify_task, tasks), total=len(tasks),
                                                  desc='Verifying forms: ', **sys_config.TQDM_CONFIG)):
                if isinstance(res, TaskError):
                    Logger(f"Form verification error for trajectory {str(task.record.get('trajectory_id'))[:8]}…: "
                           f"{res.message}", Logger.Levels.warning).log()
                    continue
                write_jsonl_line(res, writer.sink(task.jsonl_path))
                msg = failure_message(task.record, res)
                if msg is not None:
                    failed += 1
                    Logger.event("form_verification_failed", msg, Logger.Levels.warning,
                                 trajectory_id=task.record.get("trajectory_id"), constant=task.record.get("constant"),
                                 verify_depth=res.get("verify_depth"), verify_digits=res.get("verify_digits"),
                                 verify_expected_digits=res.get("verify_expected_digits"))
        Logger(f"Form verification: {len(tasks) - failed} of {len(tasks)} forms passed.",
               Logger.Levels.info if not failed else Logger.Levels.warning).log()

    def _graphing_stage(self) -> None:
        """Run the configured post-process graphs (no-op when none enabled)."""
        if not config.graph.any_enabled():
            return
        # Imported lazily so matplotlib is only loaded when graphing is on.
        from dreamer.graphing import Grapher
        Grapher(self.priorities).generate()

    # ------------------------------------------------------------------
    # Per-file planning
    # ------------------------------------------------------------------

    def _plan_jsonl(
        self,
        jsonl_path: str,
        top_n_sets: Optional[Dict[str, Set[str]]] = None,
    ) -> List["Tier3Task"]:
        """Return one :class:`Tier3Task` per row of *jsonl_path* that is missing a
        Tier-3 attribute *that can actually be computed*.

        Reads the shard JSONL once.  Rows whose CMF cannot be resolved are logged
        and skipped.  Rows whose only-missing attributes are all gated off by a
        ``top N … in shard|cmf`` selector (this trajectory is not in the
        qualifying set) are **pre-skipped** — context alone settles them, so no
        handler is ever built for the (usually large) non-selected majority.

        :param jsonl_path: The shard's per-trajectory JSONL.
        :param top_n_sets: Phase-1 ``{selector.key: {trajectory_id}}`` membership.
        :return: Tasks for this shard (empty when everything is covered).
        """
        # Slim: planning needs which attributes exist (+ fingerprints) and the
        # Tier-1 seed fields, not stored Tier-3 values (MBs per row for `relation`).
        merged = load_seen_trajectories(jsonl_path, omit_values_over=SLIM_VALUE_CHARS)
        if not merged:
            return []
        top_n_sets = top_n_sets or {}
        specs = tuple(post_process_config.TIER3_ATTRIBUTES)
        names = [attribute_name(s) for s in specs]
        resolved_specs = self._resolved_specs()

        tasks: List[Tier3Task] = []
        # One item per (trajectory, constant) row that is missing a Tier-3 attr.
        for by_const in merged.values():
            for record in by_const.values():
                tid = record.get("trajectory_id")
                # Missing or stale (per-attribute fingerprint, REUSE_POLICY).
                missing = set(stale_attributes(
                    record, names, record.get("walk_depth"), record.get("walk_type"),
                ))
                if not missing:
                    continue
                # Cheap pre-skip: if every missing attribute is gated off for this
                # trajectory by a top-N selector, nothing will be computed.
                # Handler-only / unconditional specs always survive here (they need
                # the handler to decide).
                if not self._survives_top_n(missing, tid, top_n_sets, resolved_specs):
                    continue

                cmf_name = record.get("cmf_id")
                if cmf_name not in self._cmf_lookup:
                    Logger(
                        f"Tier-3 skip: no CMF found for cmf_id={cmf_name!r} "
                        f"(trajectory {tid[:8]}…)",
                        Logger.Levels.warning,
                    ).log()
                    continue

                tasks.append(Tier3Task(
                    jsonl_path=jsonl_path,
                    cmf_name=cmf_name,
                    record={k: record.get(k) for k in _SEED_FIELDS},
                    constant=self._constant_sympy(record),
                    specs=tuple(sp_ for sp_ in specs if attribute_name(sp_) in missing),
                    context=self._build_context(tid, top_n_sets, resolved_specs),
                ))
        return tasks

    def _constant_sympy(self, record: dict):
        """Resolve the sympy constant of a stored row.

        Prefers the typed constant from the shard lookup (the row's own constant,
        matched by ``(shard_id, constant)`` name); falls back to the constant
        registered under the row's ``constant`` name, then to parsing that string (populated by the searcher) so post-process
        can run standalone — without it, attributes that need the limit
        (``delta_sequence``) silently error out.

        :param record: The stored row.
        :return: The constant's sympy value, or ``None`` when it cannot be resolved.
        """
        shard_entry = self._shard_lookup.get((record.get("shard_id"), record.get("constant")))
        constant = shard_entry[1] if shard_entry is not None else None
        if constant is not None:
            return constant.value_sympy
        const_str = record.get("constant")
        if const_str and Constant.is_registered(const_str):
            return Constant.get_constant(const_str).value_sympy
        if const_str:
            try:
                return sp.sympify(const_str)
            except (sp.SympifyError, SyntaxError, TypeError):
                return None
        return None

    # ------------------------------------------------------------------
    # Ranking (Phase 1) + predicate context
    # ------------------------------------------------------------------

    @staticmethod
    def _resolved_specs() -> List[Tuple[str, object]]:
        """Resolve each configured Tier-3 spec to ``(attr_name, predicate)``.

        ``predicate`` is ``None`` for an unconditional (bare-string) attribute,
        a :class:`TopNSelector` for a shard/CMF gate, or another callable for a
        handler-only predicate.  Resolution failures are treated as ``None`` so
        the worker (not the producer) surfaces a misconfigured predicate.

        :return: ``[(attribute name, predicate or None), ...]`` in config order.
        """
        out: List[Tuple[str, object]] = []
        for spec in post_process_config.TIER3_ATTRIBUTES:
            if isinstance(spec, str):
                out.append((spec, None))
                continue
            name, pred_ref = spec
            try:
                out.append((name, parse_predicate_spec(pred_ref)))
            except (KeyError, ValueError, TypeError):
                out.append((name, None))
        return out

    @staticmethod
    def _survives_top_n(
        missing: Set[str],
        tid: str,
        top_n_sets: Dict[str, Set[str]],
        resolved_specs: List[Tuple[str, object]],
    ) -> bool:
        """Return True if at least one *missing* attribute can still be computed
        for ``tid`` after applying the context-only top-N gates.

        :param missing: Names of the row's missing / stale attributes.
        :param tid: The trajectory id.
        :param top_n_sets: Phase-1 ``{selector.key: {trajectory_id}}`` membership.
        :param resolved_specs: :meth:`_resolved_specs`.
        :return: ``False`` only when every missing attribute is gated off by a top-N selector.
        """
        for name, predicate in resolved_specs:
            if name not in missing:
                continue
            if isinstance(predicate, TopNSelector):
                if tid in top_n_sets.get(predicate.key, set()):
                    return True
            else:
                # Unconditional or handler-only predicate — can't decide here.
                return True
        return False

    @staticmethod
    def _build_context(
        tid: str,
        top_n_sets: Dict[str, Set[str]],
        resolved_specs: List[Tuple[str, object]],
    ) -> dict:
        """Build the per-trajectory predicate context for the worker.

        Only carries the membership the worker needs: for each referenced
        top-N selector, a singleton ``{tid}`` when the trajectory qualifies
        else an empty set — so the (possibly large) full id-set is never
        shipped to subprocesses.

        :param tid: The trajectory id.
        :param top_n_sets: Phase-1 ``{selector.key: {trajectory_id}}`` membership.
        :param resolved_specs: :meth:`_resolved_specs`.
        :return: ``{"trajectory_id": tid, "top_n_sets": {selector.key: {tid} or set()}}``.
        """
        per_selector: Dict[str, Set[str]] = {}
        for _name, predicate in resolved_specs:
            if isinstance(predicate, TopNSelector):
                qualifies = tid in top_n_sets.get(predicate.key, set())
                per_selector[predicate.key] = {tid} if qualifies else set()
        return {"trajectory_id": tid, "top_n_sets": per_selector}

    def _compute_top_n_sets(
        self,
        selectors: List[TopNSelector],
    ) -> Dict[str, Set[str]]:
        """Phase-1 ranking: ``{selector.key: {trajectory_id}}`` over the
        configured top-N selectors.

        Rankings are computed per ``(constant, CMF)`` group (the metric for
        ``delta`` is per-constant), reading only stored JSONL values via
        :data:`record_metrics.METRIC_EXTRACTORS`.  A ``shard``-scoped selector
        ranks within each shard; a ``cmf``-scoped one pools every shard of the
        CMF.  Qualifying ids are unioned across constants, so a trajectory that
        is top-N under any searched constant passes the gate.  Peak memory is
        bounded to one CMF's records (loaded, ranked, then discarded).

        :param selectors: The configured top-N selectors.
        :return: ``{selector.key: {trajectory_id}}``.
        """
        sets: Dict[str, Set[str]] = {sel.key: set() for sel in selectors}
        shard_scope = [s for s in selectors if s.scope == "shard"]
        cmf_scope = [s for s in selectors if s.scope == "cmf"]
        suffix = '.' + Formats.JSONL.value
        dir_path = sys_config.EXPORT_SEARCH_RESULTS

        for constant, shards in self.priorities.items():
            const_name = getattr(constant, "name", None)
            by_cmf: Dict[str, List[str]] = defaultdict(list)
            for shard in shards:
                try:
                    cmf_id, shard_id, _ = derive_cmf_and_shard_ids(shard)
                except Exception:
                    continue
                path = os.path.join(dir_path, shard_id + suffix)
                if os.path.isfile(path):
                    by_cmf[cmf_id].append(path)

            for paths in by_cmf.values():
                shard_records = {
                    p: load_seen_trajectories(p, omit_values_over=SLIM_VALUE_CHARS) for p in paths
                }
                for sel in shard_scope:
                    for recs in shard_records.values():
                        self._rank_into(sets[sel.key], recs, sel, const_name)
                if cmf_scope:
                    pooled: Dict[str, dict] = {}
                    for recs in shard_records.values():
                        pooled.update(recs)
                    for sel in cmf_scope:
                        self._rank_into(sets[sel.key], pooled, sel, const_name)
        return sets

    @staticmethod
    def _rank_into(
        target: Set[str],
        records: Dict[str, dict],
        selector: TopNSelector,
        const_name: Optional[str],
    ) -> None:
        """Rank *records* by the selector's metric and add the top-N ids to *target*.

        *records* is the nested ``{trajectory_id: {constant: row}}`` map; ranking is
        per *const_name*, so each trajectory contributes its row for that constant.
        Rows without the metric are left out; an unknown metric adds nothing.

        :param target: The set the qualifying trajectory ids are added to.
        :param records: ``{trajectory_id: {constant: row}}``.
        :param selector: The top-N selector (metric, ``n``, highest or lowest first).
        :param const_name: The constant to rank under.
        """
        extractor = METRIC_EXTRACTORS.get(selector.metric)
        if extractor is None:
            return
        scored: List[Tuple[float, str]] = []
        for tid, by_const in records.items():
            rec = by_const.get(const_name)
            if rec is None:
                continue
            value = extractor(rec, const_name)
            if value is None:
                continue
            scored.append((value, tid))
        if not scored:
            return
        scored.sort(key=lambda vt: vt[0], reverse=selector.highest)
        for _value, tid in scored[: selector.n]:
            target.add(tid)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_cmf_lookup(
        priorities: Dict[Constant, List[Searchable]],
    ) -> Dict[str, object]:
        """Return ``{cmf_name: CMF}`` from in-memory priorities (disk fallback).

        Thin wrapper over the shared
        :func:`dreamer.utils.storage.handler_reconstruction.build_cmf_lookup_from_priorities`.

        :param priorities: The search-stage priorities.
        :return: ``{cmf_name: CMF}``.
        """
        return build_cmf_lookup_from_priorities(priorities)

    @staticmethod
    def _build_shard_lookup(
        priorities: Dict[Constant, List[Searchable]],
    ) -> Dict[Tuple[str, str], Tuple[Searchable, Constant]]:
        """Return ``{(shard_id, constant name): (shard, constant)}`` from in-memory priorities.

        Empty when post-process runs standalone (no priorities); callers must
        tolerate a missing entry and fall back to ``constant=None,
        searchable=None`` (acceptable since Tier-3 attrs don't require them).
        A shard listed under several constants has one entry per constant (its
        JSONL holds rows of each, keyed by the constant's name).

        :param priorities: The search-stage priorities.
        :return: ``{(shard_id, constant name): (shard, constant)}``.
        """
        lookup: Dict[Tuple[str, str], Tuple[Searchable, Constant]] = {}
        for constant, shards in priorities.items():
            for shard in shards:
                try:
                    _, sid, _ = derive_cmf_and_shard_ids(shard)
                except Exception:
                    continue
                lookup.setdefault((sid, constant.name), (shard, constant))
        return lookup

    @staticmethod
    def _reconstruct_positions(cmf, record: dict):
        """Rebuild ``(start, direction)`` ``Position`` objects from JSONL fields.

        Thin wrapper over the shared
        :func:`dreamer.utils.storage.handler_reconstruction.reconstruct_positions` (currently unused here: the
        tasks call it directly).

        :param cmf: The row's CMF.
        :param record: The stored row.
        :return: ``(start, direction)``.
        """
        return reconstruct_positions(cmf, record)
