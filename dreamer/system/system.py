"""
:class:`System`: runs the RD pipeline loading -> extraction -> analysis -> search -> post-process for a set of
constants, wiring the configured stage modules together and writing the exports configured in ``config.system``.
"""
from collections import defaultdict
from ramanujantools.cmf import CMF
from functools import partial
from typing import List, Dict, Optional, Type, Union, Set, Any, Iterable
from itertools import combinations
import os
import json as _json
import math

from dreamer.utils.schemes.searchable import Searchable
from dreamer.utils.schemes.analysis_scheme import AnalyzerModScheme
from dreamer.utils.schemes.db_scheme import DBModScheme
from dreamer.loading.funcs.formatter import Formatter
from dreamer.utils.schemes.searcher_scheme import SearcherModScheme
from dreamer.utils.schemes.post_process_scheme import PostProcessModScheme
from dreamer.utils.schemes.extraction_scheme import ExtractionModScheme
from dreamer.utils.storage import Importer, Formats
from dreamer.utils.storage.atlas_writer import (
    load_shards_from_export,
    update_found_constants,
    write_cmf_records,
    read_shard_records,
    reconstruct_shard_from_dto
)
from dreamer.utils.storage.summary import write_summary
from dreamer.utils.storage.optimization_objectives import (
    objective_display_label,
    record_raw_value,
    score_record,
)
from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids, tier1_row_fresh_in_shard
from dreamer.utils.multi_processing import SLIM_VALUE_CHARS, load_seen_trajectories
from dreamer.utils.types import CMFData
from dreamer.utils.logger import Logger
from dreamer.utils.constants.constant import Constant
from dreamer.configs.system import sys_config
from dreamer.configs.analysis import analysis_identification_depth

constant_type = Union[Constant, str]


class System:
    """
    Runs the pipeline with the given stage modules: loads the CMFs for the run's constants, extracts their shards,
    analyses and prioritises them, searches the prioritised shards, post-processes the results and writes a run
    summary. Each stage's output feeds the next; exports go to the directories in ``config.system``.
    """

    def __init__(self,
                 *,
                 function_sources: List[DBModScheme | str | Formatter],
                 extractor: Optional[Type[ExtractionModScheme]] = None,
                 analyzers: Optional[List[Type[AnalyzerModScheme] | partial[AnalyzerModScheme] | str | Searchable]] = None,
                 searcher: Type[SearcherModScheme] | partial[SearcherModScheme],
                 post_processor: Optional[Type[PostProcessModScheme] | partial[PostProcessModScheme]] = None):
        """
        Build a runnable system from a combination of stage modules.
        :param function_sources: The CMF sources: ``DBModScheme`` instances, ``Formatter`` objects, or paths (str) of
            exported CMF files (the parent directory name is the constant).
        :param extractor: Optional ``ExtractionModScheme`` type that extracts the shards of the loaded CMFs. Without
            it, shards are reloaded from ``system.EXPORT_CMFS`` (when that directory exists), else the analysis gets
            no shards.
        :param analyzers: Optional list of ``AnalyzerModScheme`` types (or ``partial`` of one) that prioritise the
            shards; ``Searchable`` objects or paths of exported searchables may be mixed in and are appended
            unprioritised. If omitted, priorities are loaded from ``system.EXPORT_ANALYSIS_PRIORITIES``.
        :param searcher: ``SearcherModScheme`` type (or ``partial`` of one) that searches the prioritised shards.
        :param post_processor: Optional ``PostProcessModScheme`` type that runs after Search (Tier-3 attributes,
            the form self-check, graphs).  When omitted, the default ``Tier3PostProcessModV1`` runs, so the
            deep-walk self-check of identified forms (``post_process.VERIFY_FORMS``, R36) is on by default; its other
            parts do nothing unless configured.
        :raises ValueError: When ``function_sources`` is not a list, or is empty while an extractor is given.
        """
        if not isinstance(function_sources, list):
            raise ValueError('Inspiration Functions must be contained in a list')

        self.func_srcs = function_sources
        self.extractor = extractor
        self.analyzers = analyzers or []
        self.searcher = searcher
        if post_processor is None:
            from dreamer.post_process import Tier3PostProcessModV1
            post_processor = Tier3PostProcessModV1
        self.post_processor = post_processor
        self._analysis_constants: List[Constant] = []
        self._analysis_relevant_cmf_names: Dict[str, Optional[Set[str]]] = {}

        if not self.func_srcs and self.extractor:
            raise ValueError('Could not preform extraction if no sourced to extract from where provided')

    def run(self, constants: Optional[List[str | Constant] | str | Constant] = None):
        """
        Run the whole pipeline for the given constants, inside the live run monitor (``monitor.ENABLED``). Uses
        ``system.RUN_ID`` when it is set (resuming a ``REUSE_POLICY='recompute'`` run), else draws a fresh one for
        this run only (reset to None afterwards); the run id is logged at the start.
        :param constants: A constant or constant name, or a list of them; when empty or None, the names in
            ``system.CONSTANTS`` are used.
        :raises ValueError: When a constant name is not registered, or a setting is out of range (checked first,
            before any stage: ``config.validate``).
        """
        from dreamer.configs import config as _config
        for warning in _config.validate():
            Logger(warning, Logger.Levels.warning).log()
        Logger.start_run()
        # Run id: REUSE_POLICY='recompute' uses it to ignore earlier runs' rows (it is part of every
        # attribute fingerprint under that policy). A user-set id is kept, so a crashed 'recompute'
        # run resumes by setting the same RUN_ID; a drawn id is cleared after the run, so the next
        # run in this process draws its own.
        import uuid
        drawn = not sys_config.RUN_ID
        if drawn:
            sys_config.RUN_ID = uuid.uuid4().hex[:12]
        Logger(f"RUN_ID {sys_config.RUN_ID} ({'drawn' if drawn else 'set by the user'}; "
               f"REUSE_POLICY={sys_config.REUSE_POLICY!r})", Logger.Levels.info).log()
        try:
            self.__run_monitored(constants)
        finally:
            if drawn:
                sys_config.RUN_ID = None

    def __run_monitored(self, constants: Optional[List[str | Constant] | str | Constant]):
        """
        Validate the constants and run the pipeline inside the live run monitor (body of :meth:`run`).
        :param constants: As in :meth:`run`.
        :raises ValueError: When a constant name is not registered.
        """
        constants: List[Constant] = self.__validate_constants(constants)

        # The live run monitor (monitor.ENABLED): event log, progress, resources,
        # watchdogs, walltime — ended with the right reason however the run ends.
        from dreamer.utils import monitoring
        meta = {
            "constants": [c.name for c in constants],
            "objective": getattr(sys_config, "OPTIMIZATION_OBJECTIVE", None),
            "modules": {
                "extractor": self.__module_name(self.extractor),
                "analyzers": [self.__module_name(a) for a in self.analyzers],
                "searcher": self.__module_name(self.searcher),
                "post_processor": self.__module_name(self.post_processor),
            },
        }
        with monitoring.monitored_run(sys_config.RUN_ID, meta):
            self.__run_pipeline(constants)

    @staticmethod
    def __module_name(module) -> Optional[str]:
        """
        Readable name of a configured module, for the run monitor's metadata.
        :param module: A class, a ``partial`` of a class, a string, or None.
        :return: The class name (the string itself for a string), or None for None.
        """
        if module is None:
            return None
        if isinstance(module, str):
            return module
        target = getattr(module, "func", module)        # functools.partial
        return getattr(target, "__name__", None) or type(target).__name__

    def __run_pipeline(self, constants: List[Constant]):
        """
        The pipeline stages of :meth:`run` (loading → extraction → analysis → search → post-process → summary).
        Stops after the analysis stage, with a warning, when no shard was prioritised for any constant.
        :param constants: The validated constants of the run.
        """
        from dreamer.utils import monitoring

        # ======================================================
        # LOAD STAGE - loading constants (and optional storage)
        # ======================================================
        with monitoring.stage("loading"):
            cmf_data, cmf_formatters = self.__loading_stage(constants)
        relevant_cmf_names = self.__derive_relevant_cmf_names(constants, cmf_data)

        if path := sys_config.EXPORT_CMFS:
            os.makedirs(path, exist_ok=True)

            seen_cmf_ids: set = set()
            all_unique_cmf_data = []

            for const, l in cmf_data.items():
                safe_key = "".join(c for c in const.name if c.isalnum() or c in ('-', '_'))
                const_path = os.path.join(path, safe_key)
                os.makedirs(const_path, exist_ok=True)

                for data in l:
                    # Write formatter JSON so shards can be reconstructed without pickle.
                    formatter = cmf_formatters.get(data.cmf_name)
                    if formatter is not None:
                        fmt_path = os.path.join(const_path, f"{data.cmf_name}.json")
                        with open(fmt_path, "w") as _fh:
                            _fh.write(_json.dumps(formatter.to_json_obj()))

                    if id(data) not in seen_cmf_ids:
                        seen_cmf_ids.add(id(data))
                        all_unique_cmf_data.append(data)

                Logger(
                    f'CMFs for {const.name} exported to {const_path}', Logger.Levels.info
                ).log()

            # DB-ready DTO records: flat cmfs.jsonl / cmf_families.jsonl at root.
            # found_constants written empty here — updated after analysis
            # via update_found_constants() to reflect only actually-found constants.
            write_cmf_records(path, all_unique_cmf_data)

        # print constants and CMFs
        for constant, funcs in cmf_data.items():
            functions = '\n'
            for i, func in enumerate(funcs):
                if func.cmf.__class__ == CMF:
                    functions += f'{i+1}. CMF: {func.cmf_name} with offset {tuple(func.shift.values())}\n'
                else:
                    functions += f'{i+1}. CMF: {repr(func.cmf)} with offset {tuple(func.shift.values())}\n'
            Logger(
                f'Searching for {constant.name} using inspiration functions: {functions}', Logger.Levels.info
            ).log()

        # ====================================================
        # EXTRACTION STAGE - computing shards and saving them
        # ====================================================
        shard_dict = dict()
        if self.extractor:
            with monitoring.stage("extraction"):
                shard_dict = self.extractor(cmf_data).execute()
        elif sys_config.EXPORT_CMFS and os.path.isdir(sys_config.EXPORT_CMFS):
            # Reconstruct shards from JSONL + formatter JSON (no pickle needed).
            shard_dict = load_shards_from_export(
                sys_config.EXPORT_CMFS, constants, relevant_cmf_names
            )
            if not shard_dict:
                Logger(
                    "No pre-extracted shards found in EXPORT_CMFS; skipping extraction.",
                    Logger.Levels.warning,
                ).log()

        # =======================================================
        # ANALYSIS STAGE - analyzes shards and prioritize search
        # =======================================================
        self._analysis_constants = constants
        self._analysis_relevant_cmf_names = relevant_cmf_names
        with monitoring.stage("analysis"):
            priorities = self.__analysis_stage(shard_dict)
        Logger.timer_summary()

        # Update found_constants in cmfs.jsonl for every CMF that was
        # actually identified in the analysis stage.
        if (path := sys_config.EXPORT_CMFS) and priorities:
            seen_updates: set = set()
            for const, shards in priorities.items():
                for shard in shards:
                    cmf_name = getattr(shard, 'cmf_name', None)
                    key = (cmf_name, const.name)
                    if cmf_name and key not in seen_updates:
                        seen_updates.add(key)
                        update_found_constants(path, cmf_name, [const.name])

        # Store priorities to be used in the search stage and future runs.
        # Written as shard-ID JSON (no pickle) so priorities are stable across
        # code changes and reconstructable via load_shards_from_export.
        filtered_priorities = dict()
        bad_run = False
        if path := sys_config.EXPORT_ANALYSIS_PRIORITIES:
            os.makedirs(path, exist_ok=True)

            for const, l in priorities.items():
                if not l:
                    Logger(
                        f'No shards remained after analysis. Run for constant "{const.name}" is stopped.',
                        Logger.Levels.warning
                    ).log()
                    continue

                const_path = os.path.join(path, const.name)
                os.makedirs(const_path, exist_ok=True)
                grouped = self.__group_searchables_by_cmf_name(l)

                for cmf_name, spaces in grouped.items():
                    shard_ids = []
                    for s in spaces:
                        try:
                            _, sid, _ = derive_cmf_and_shard_ids(s)
                            shard_ids.append(sid)
                        except Exception as e:
                            Logger(
                                f'Shard of {cmf_name} left out of the {const.name} priorities: no shard id '
                                f'({type(e).__name__}: {e})',
                                Logger.Levels.warning
                            ).log()
                    record = {"cmf_name": cmf_name, "const_name": const.name, "shard_ids": shard_ids}
                    out_path = os.path.join(const_path, self.__safe_fs_name(cmf_name) + ".json")
                    with open(out_path, "w") as _fh:
                        _fh.write(_json.dumps(record))

                    Logger(
                        f'--- Found {len(shard_ids)} shards containing {const.name} in {cmf_name} ---', Logger.Levels.info
                    ).log()

                Logger(
                    f'Priorities for {const.name} exported to {const_path}', Logger.Levels.info
                ).log()
                filtered_priorities[const] = l

            if not filtered_priorities:
                bad_run = True

        if bad_run or not priorities:
            Logger('No relevant shards found, run stopped', Logger.Levels.warning).log()
            return

        # =======================================================
        # SEARCH STAGE - preform deep search
        # =======================================================
        if len(filtered_priorities) == 0:
            filtered_priorities = priorities
        with monitoring.stage("search"):
            self.__search_stage(filtered_priorities)

        # =======================================================
        # POST-PROCESS STAGE - expensive Tier-3 attributes
        # =======================================================
        # The default post-processor runs the form self-check (VERIFY_FORMS, R36, on by
        # default); Tier-3 attributes and graphs run only when configured.
        if self.post_processor is not None:
            with monitoring.stage("postprocess"):
                self.post_processor(filtered_priorities).execute()

        # =======================================================
        # SUMMARY - write a human-readable summary.md of the run
        # =======================================================
        # Always attempt to write summary.md so the run leaves a self-describing
        # artifact behind, even if earlier stages produced little data.
        # ``this_run_shards`` scopes the summary to the shards *this* pipeline
        # invocation actually touched: extraction sampling is stochastic, so
        # earlier runs may have left orphan JSONLs in the search-results dir
        # with a different shard_encoding hash — without the filter those
        # would silently inflate the shard count above what the extraction
        # stage reports.  Failures here are non-fatal: the data on disk is
        # still intact even if rendering breaks.
        try:
            # Source the "this-run" shard set from ``shard_dict`` (extraction
            # output), not ``priorities`` — the analyzer writes per-shard
            # JSONLs for *every* shard it sampled, including ones that
            # didn't pass the identification threshold and so don't make it
            # into priorities.  We want all of them in the summary.
            this_run_shards: Dict[str, Set[str]] = defaultdict(set)
            shard_by_id: Dict[str, Searchable] = {}
            for const, shards in shard_dict.items():
                for shard in shards:
                    try:
                        _, shard_id, _ = derive_cmf_and_shard_ids(shard)
                    except Exception as _exc:
                        Logger(
                            f"Failed to derive shard id for summary filter: {_exc}",
                            Logger.Levels.warning,
                        ).log()
                        continue
                    this_run_shards[const.name].add(shard_id)
                    shard_by_id[shard_id] = shard
            # Always pass the dict (even if empty) so the summary is scoped
            # to this run's shards only and never shows orphan JSONLs from
            # earlier runs.  An empty dict means "extraction found nothing."
            summary_path = write_summary(
                search_results_root=sys_config.EXPORT_SEARCH_RESULTS,
                export_cmfs_root=sys_config.EXPORT_CMFS,
                this_run_shards=dict(this_run_shards),
                # Only rows that hold under the current Tier-1 settings (R92 item 9).
                row_fresh=lambda sid, rec: sid in shard_by_id and tier1_row_fresh_in_shard(rec, shard_by_id[sid]),
            )
            if summary_path:
                Logger(
                    f"Run summary written to {summary_path}",
                    Logger.Levels.info,
                ).log()
        except Exception as e:
            Logger(
                f"Failed to write run summary: {e}",
                Logger.Levels.warning,
            ).log()

    def __loading_stage(self, constants: List[Constant]):
        """
        Load the CMFs (inspiration functions) of the run's constants from the function sources.

        Formatters may declare multiple constants (``fmt.consts``).  The
        same ``CMFData`` object is added under every constant in that list
        that is also present in the run's *constants* list.  Constants
        declared by a formatter but absent from the run are logged as a
        warning and dropped.

        :param constants: A list of all constants relevant to this run
        :return: Tuple of (cmf_data mapping, formatter mapping).
            ``cmf_data`` maps each constant to the list of its CMFData objects.
            ``cmf_formatters`` maps ``cmf_name → Formatter`` for every
            Formatter-sourced CMF so the export stage can write the formatter
            JSON (the canonical no-pickle shard-reconstruction artefact).
        :raises ValueError: When a function source is not a ``DBModScheme``, ``Formatter`` or str.
        """
        if not self.func_srcs:
            return dict(), dict()

        Logger('Loading CMFs ...', Logger.Levels.info).log()
        modules = []
        cmf_data: Dict[Constant, set] = defaultdict(set)
        cmf_formatters: Dict[str, Formatter] = {}  # cmf_name → Formatter
        constants_set = set(constants)

        for db in self.func_srcs:
            if isinstance(db, DBModScheme):
                modules.append(db)
            elif isinstance(db, str):
                shift_cmf = Importer.imprt(db)
                cmf_data[Constant.get_constant(db.split('/')[-2])].add(shift_cmf[0])
            elif isinstance(db, Formatter):
                cmf = db.to_cmf()
                cmf_formatters[cmf.cmf_name] = db  # record for JSON export
                fmt_consts = [Constant.get_constant(name) for name in db.consts]
                ignored = [c.name for c in fmt_consts if c not in constants_set]
                active = [c for c in fmt_consts if c in constants_set]
                if ignored:
                    Logger(
                        f'Constants ignored for CMF {db.cmf_name}: {ignored}',
                        level=Logger.Levels.warning,
                    ).log()
                for c in active:
                    cmf_data[c].add(cmf)
            else:
                raise ValueError(f'Unknown format: {db} (accepts only str | DBModScheme | Formatter)')

        # If DB were used, aggregate extracted constants
        cmf_data_2 = dict()
        if modules:
            cmf_data_2 = DBModScheme.aggregate(modules, constants, True)
        for const in cmf_data_2.keys():
            cmf_data[const].update(cmf_data_2[const])

        # convert back to dict[Constant, list], filtering to run constants only
        as_list = dict()
        for k, v in cmf_data.items():
            if k not in constants_set:
                Logger(
                    f'constant {k} is not in the search list, its inspiration function(s) will be ignored',
                    level=Logger.Levels.warning
                ).log()
                continue
            as_list[k] = list(v)
        return as_list, cmf_formatters

    def __analysis_stage(
            self,
            cmf_data: Optional[Dict[Constant, List[Searchable]]] = None,
            constants: Optional[List[Constant]] = None,
            relevant_cmf_names: Optional[Dict[str, Optional[Set[str]]]] = None
    ) -> Dict[Constant, List[Searchable]]:
        """
        Run the analysis stage: every analyzer module prioritises the shards, their rankings are merged
        (:meth:`__compact_analysis_results`), and ``Searchable`` / imported entries of ``analyzers`` are appended.
        Without analyzers, priorities are loaded from ``system.EXPORT_ANALYSIS_PRIORITIES``.
        :param cmf_data: Mapping from constants to the shards produced by extraction (or reloaded).
        :param constants: Optional validated constants list. When omitted, uses constants cached by run().
        :param relevant_cmf_names: Optional per-constant CMF-name filters. None per constant means no CMF filter.
        :return: The results of the analysis as a mapping from constant to a list of prioritized searchables.
        :raises TypeError: When an entry of ``analyzers`` has an unknown type.
        """
        if constants is None:
            constants = self._analysis_constants
        if relevant_cmf_names is None:
            relevant_cmf_names = self._analysis_relevant_cmf_names

        if not self.analyzers:
            return self.__import_priorities(constants or [], relevant_cmf_names or dict())

        analyzers: List[Type[AnalyzerModScheme] | partial[AnalyzerModScheme]] = []
        results = defaultdict(set)

        # prepare analyzers
        for analyzer in self.analyzers:
            match analyzer:
                case t if isinstance(t, type) and issubclass(t, AnalyzerModScheme):
                    analyzers.append(analyzer)
                case t if isinstance(t, partial) and isinstance(t.func, type) and issubclass(t.func, AnalyzerModScheme):
                    analyzers.append(analyzer)
                case Searchable():
                    results[analyzer.const].add(analyzer)
                case str():
                    f_data = Importer.imprt(analyzer)
                    for obj in self.__iter_searchables(f_data):
                        results[obj.const].add(obj)
                case _:
                    raise TypeError(f'unknown analyzer type {analyzer}')

        # Every analyzer identifies at the analysis stage's depth (R85; default = the search's), restored after.
        with analysis_identification_depth():
            analyzers_results = [analyzer(cmf_data or dict()).execute() for analyzer in analyzers]
        priorities = self.__compact_analysis_results(analyzers_results) if analyzers_results else {}

        # add unprioritized elements to the end
        for c, l in results.items():
            if c not in priorities:
                priorities[c] = list(l)
            else:
                existing = set(priorities[c])
                priorities[c].extend([space for space in l if space not in existing])
        return priorities

    def __import_priorities(
            self,
            constants: List[Constant],
            relevant_cmf_names: Dict[str, Optional[Set[str]]]
    ) -> Dict[Constant, List[Searchable]]:
        """Load priorities from the shard-ID JSON files written by the analysis stage.

        Expected layout: ``<priorities_root>/<const>/<safe_cmf_name>.json``
        Each JSON file contains ``{"cmf_name": ..., "const_name": ..., "shard_ids": [...]}``.
        Shards are reconstructed via :func:`~dreamer.utils.storage.atlas_writer.load_shards_from_export`
        (formatter JSON + ``<cmf>__shards.jsonl`` in ``EXPORT_CMFS``).

        :param constants: Constants requested for the current run.
        :param relevant_cmf_names: Per-constant set of allowed cmf_name values, or None for all.
        :return: Mapping from constant to ordered shard list.
        """
        # The module, not the function: looked up at call time, as reconstruct_shard_from_dto does (patchable).
        from dreamer.extraction import extractor as extractor_mod

        prio_path = sys_config.EXPORT_ANALYSIS_PRIORITIES
        export_root = sys_config.EXPORT_CMFS

        if not prio_path or not os.path.isdir(prio_path):
            return {}

        priorities: Dict[Constant, List[Searchable]] = {}

        for const in constants:
            const_prio_path = os.path.join(prio_path, const.name)
            if not os.path.isdir(const_prio_path):
                continue

            allowed_cmf_names = relevant_cmf_names.get(const.name)
            allowed_safe = {self.__safe_fs_name(n) for n in allowed_cmf_names} if allowed_cmf_names else None
            spaces: List[Searchable] = []

            for f_name in sorted(os.listdir(const_prio_path)):
                if not f_name.endswith(".json"):
                    continue
                file_path = os.path.join(const_prio_path, f_name)
                try:
                    with open(file_path) as fh:
                        record = _json.load(fh)
                except Exception:
                    continue

                cmf_name = record.get("cmf_name", "")
                shard_ids_wanted = set(record.get("shard_ids", []))
                cmf_stem = os.path.splitext(f_name)[0]
                if allowed_safe is not None and cmf_stem not in (allowed_safe or set()):
                    continue
                if not shard_ids_wanted or not export_root:
                    continue

                # Load CMFData from formatter JSON stored in EXPORT_CMFS/<const>/<cmf>.json.
                safe_key = "".join(c for c in const.name if c.isalnum() or c in ("-", "_"))
                fmt_json_path = os.path.join(export_root, safe_key, f"{cmf_name}.json")
                try:
                    with open(fmt_json_path) as fh:
                        fmt_raw = _json.load(fh)
                    formatter = Formatter.from_json_obj(fmt_raw)
                    cmf_data = formatter.to_cmf()
                except Exception as exc:
                    Logger(
                        f"__import_priorities: could not load formatter for {cmf_name}: {exc}",
                        Logger.Levels.warning,
                    ).log()
                    continue

                dtos = read_shard_records(export_root, cmf_name)
                hps = None  # the CMF's hyperplanes, derived once for all its wanted shards (R104)
                for dto in dtos:
                    if dto.shard_id not in shard_ids_wanted:
                        continue
                    if hps is None:
                        hps = extractor_mod.extract_cmf_hyperplanes(cmf_data)
                    shard = reconstruct_shard_from_dto(dto, cmf_data, [const], hps)
                    if shard is not None:
                        spaces.append(shard)

            if spaces:
                priorities[const] = spaces
        return priorities

    @staticmethod
    def __derive_relevant_cmf_names(
            constants: List[Constant],
            cmf_data: Dict[Constant, List[CMFData]]
    ) -> Dict[str, Optional[Set[str]]]:
        """
        Build per-constant CMF name filters derived from loaded function sources.
        None means all CMFs under that constant are considered relevant.
        :param constants: Constants requested for the current run.
        :param cmf_data: Mapping from constant to loaded CMFData objects.
        :return: Mapping from constant-name string to allowed CMF-name set (or None for no filter).
        """
        filters: Dict[str, Optional[Set[str]]] = {const.name: None for const in constants}
        for const in constants:
            cmfs = cmf_data.get(const, [])
            cmf_names = {data.cmf_name for data in cmfs if data and getattr(data, 'cmf_name', None)}
            if cmf_names:
                filters[const.name] = cmf_names
        return filters

    @staticmethod
    def __iter_searchables(data: Any) -> Iterable[Searchable]:
        """
        Recursively flatten imported payloads into Searchable objects.
        :param data: Imported payload that may contain nested dict/list/set structures.
        :return: Iterator of Searchable instances found in the payload.
        """
        if isinstance(data, Searchable):
            yield data
            return

        if isinstance(data, dict):
            for value in data.values():
                yield from System.__iter_searchables(value)
            return

        if isinstance(data, list | tuple | set):
            for value in data:
                yield from System.__iter_searchables(value)

    @staticmethod
    def __group_searchables_by_cmf_name(searchables: List[Searchable]) -> Dict[str, List[Searchable]]:
        """
        Group searchables by their cmf_name to support per-CMF export.
        :param searchables: Prioritized searchables for a single constant.
        :return: Mapping from cmf_name to the list of matching searchables.
        """
        grouped = defaultdict(list)
        for space in searchables:
            grouped[getattr(space, 'cmf_name', 'UnknownCMF')].append(space)
        return grouped

    @staticmethod
    def __safe_fs_name(name: str) -> str:
        """
        Convert a logical CMF name into a filesystem-safe file stem.
        :param name: Original CMF name.
        :return: Sanitized name containing alphanumerics, '-' and '_' only.
        """
        sanitized = ''.join(c if c.isalnum() or c in ('-', '_') else '_' for c in str(name)).strip('_')
        return sanitized or 'unknown'

    def __search_stage(self, priorities: Dict[Constant, List[Searchable]]):
        """
        Run the search module on the prioritised shards, log the best trajectory per constant (by
        ``system.OPTIMIZATION_OBJECTIVE``, among this run's shards only), and remove an empty temporary
        ``EXPORT_SEARCH_RESULTS`` directory (see ``system.DEFAULT_DIR_SUFFIX``).
        :param priorities: Mapping from each constant to its prioritized shards.
        """
        # Pass the full priorities dict so the searcher can deduplicate shards
        # and compute only the identified constants per shard.
        self.searcher(priorities, sys_config.USE_LIReC).execute()

        # Print best delta for each constant — scoped to *this run's* searched
        # shards so a previous run on a different CMF (same constant) sharing the
        # flat results dir cannot bleed its best delta into this report.
        objective_name = sys_config.OPTIMIZATION_OBJECTIVE
        label = objective_display_label(objective_name)
        for const in priorities.keys():
            run_shards: Dict[str, Searchable] = {
                derive_cmf_and_shard_ids(s)[1]: s for s in priorities.get(const, [])
            }
            message = self.__best_message(const, run_shards, objective_name, label)
            if message is None:
                Logger(
                    f'No trajectory results found for "{const.name}"',
                    Logger.Levels.warning,
                ).log()
                continue
            Logger(message, Logger.Levels.info).log()

        # delete temp directory
        if sys_config.EXPORT_SEARCH_RESULTS.split('.')[-1] == sys_config.DEFAULT_DIR_SUFFIX:
            if os.path.isdir(sys_config.EXPORT_SEARCH_RESULTS):
                try:
                    os.rmdir(sys_config.EXPORT_SEARCH_RESULTS)
                except OSError:
                    pass

    @staticmethod
    def __best_message(const: Constant, shards: Dict[str, Searchable], objective_name: str,
                       label: str) -> Optional[str]:
        """
        The run's "Best <objective>" log message of *const* among this run's shards. With ``search.DEEP_REWALK`` on
        (objective δ), the best is ranked only among the shards' deep re-walk picks, with the pick's shard's search
        best next to it and the shards without a pick listed as not deep-checked
        (:func:`~dreamer.search.searchers.deep_rewalk.run_headline`, user 2026-12-24: "yes", "I agree"); otherwise,
        and when no shard has a deep pick, the message of the search best (:meth:`__best_trajectory_record`).
        :param const: The constant.
        :param shards: ``{shard_id: shard}`` searched for *const* in this run.
        :param objective_name: ``system.OPTIMIZATION_OBJECTIVE``.
        :param label: Its display label.
        :return: The message, or None when no result was found.
        """
        from dreamer.search.searchers import deep_rewalk
        if deep_rewalk.headline_active() and os.path.isdir(sys_config.EXPORT_SEARCH_RESULTS):
            jsonl_ext = '.' + Formats.JSONL.value
            rows = {sid: load_seen_trajectories(os.path.join(sys_config.EXPORT_SEARCH_RESULTS, sid + jsonl_ext),
                                                omit_values_over=SLIM_VALUE_CHARS) for sid in sorted(shards)}
            head = deep_rewalk.run_headline(
                sys_config.EXPORT_SEARCH_RESULTS, rows, const.name,
                row_ok=lambda sid, rec: tier1_row_fresh_in_shard(rec, shards[sid]))
            if head is not None:
                return deep_rewalk.format_headline_log(const.name, label, head)

        best_record, best_value = System.__best_trajectory_record(const, shards, objective_name)
        if best_record is None:
            return None
        # δ is always meaningful (the irrationality measure); when optimising a
        # different objective, report both the objective value and δ.
        extra = ""
        if objective_name != "delta":
            # Records are flat per-(trajectory, constant): δ is the scalar
            # ``delta`` column on this constant's row (not a nested dict).
            # A joint target has no scalar δ (stored as -inf): skip the line.
            delta_val = best_record.get("delta")
            if delta_val is not None and math.isfinite(float(delta_val)):
                extra = f"\n* δ:             {float(delta_val):.6f}"
        return (f'Best {label} for "{const.name}" is {best_value:.6f}\n'
                f'* Trajectory id: {best_record["trajectory_id"]}\n'
                f'* Start:         {tuple(best_record["start_point"])}\n'
                f'* Direction:     {tuple(best_record["direction"])}'
                f'{extra}')

    @staticmethod
    def __best_trajectory_record(const: Constant, shards: Dict[str, Searchable], objective_name: str):
        """
        Return the best record for *const* under *objective_name* among **this
        run's** searched shards, plus that objective's raw (display) value.

        Rows are merged by ``(trajectory_id, constant)`` (later lines win: a re-walked ray's old line never counts)
        and only rows fresh under the current Tier-1 settings count (:func:`tier1_row_fresh_in_shard`): a stored row
        of older settings that this run did not re-walk is not a result of this run (R92 item 9). Only identified rows
        count, as in the micro-climb.

        "Best" is the maximum **signed** objective score (via ``score_record``),
        so it is correct for both "larger is better" and "smaller is better"
        objectives; the returned value is the *raw* (unsigned) objective value for
        display.  Only the JSONL files ``EXPORT_SEARCH_RESULTS/<shard_id>.jsonl``
        for ``shard_id in shard_ids`` are scanned.  ``shard_ids`` must be the set of
        shard ids searched for *const* in the current run (derived from the
        ``priorities`` dict) — the results directory is flat and **persists across
        runs**, so scanning the whole directory would report a stale run's best.

        :param const: The constant whose rows are compared.
        :param shards: ``{shard_id: shard}`` of the shards searched for *const* in this run.
        :param objective_name: Name of the optimisation objective (``system.OPTIMIZATION_OBJECTIVE``).
        :return: ``(record, raw value)``, or ``(None, None)`` when the dir is missing, no listed shard file
            exists, or no record carries a finite objective score for this constant.
        """
        dir_path = sys_config.EXPORT_SEARCH_RESULTS
        if not os.path.isdir(dir_path):
            return None, None

        jsonl_ext = '.' + Formats.JSONL.value
        best_score: float = -float('inf')
        best_record = None

        for shard_id in sorted(shards):
            fpath = os.path.join(dir_path, f"{shard_id}{jsonl_ext}")
            if not os.path.isfile(fpath):
                # Shard produced no JSONL (e.g. no trajectories searched).
                continue
            merged = load_seen_trajectories(fpath, omit_values_over=SLIM_VALUE_CHARS)
            for by_const in merged.values():
                # Rows are per-(trajectory, constant); only this constant's rows.
                record = by_const.get(const.name)
                if record is None or not tier1_row_fresh_in_shard(record, shards[shard_id]):
                    continue
                scored = score_record(record, objective_name)
                if scored is None:
                    continue
                score, identified = scored
                if not identified or not math.isfinite(score):   # identified rows only, as the micro-climb
                    continue
                if score > best_score:
                    best_score = score
                    best_record = record
        if best_record is None:
            return None, None
        return best_record, record_raw_value(best_record, objective_name)

    @staticmethod
    def __stable_shard_key(searchable: Searchable) -> str:
        """
        Deterministic tie-break key of a searchable, independent of ``hash()`` / ``PYTHONHASHSEED``.
        :param searchable: The shard (or other searchable) to key.
        :return: The shard's stable ``shard_id`` when it has one, otherwise its string form.
        """
        try:
            return derive_cmf_and_shard_ids(searchable)[1]
        except (AttributeError, TypeError, ValueError):
            return str(searchable)

    @staticmethod
    def __compact_analysis_results(dicts: List[Dict[Constant, List[Searchable]]]) -> Dict[Constant, List[Searchable]]:
        """
        Merge the priority lists of several analyzers into one consensus order per constant by pairwise wins
        (Copeland): for every pair of shards, the one ranked ahead by more analyzers wins the pair. Shards are
        sorted by number of pair wins (descending), ties by Borda position sum over the rankings (lower first; a
        shard missing from a ranking counts as placed after its last entry), then by the shard's stable id. The
        order is always defined (also when the majority preferences form a cycle) and does not depend on
        ``hash()``. When the majority preferences are acyclic it equals their unique topological order.
        :param dicts: A list of mappings from constant to its prioritized shards (one per analyzer).
        :return: Mapping from constant to its consensus shard order.
        """
        all_keys = set().union(*dicts)
        result = {}

        for key in all_keys:
            lists = [d[key] for d in dicts if key in d]
            searchables = set().union(*lists)
            positions = [{s: idx for idx, s in enumerate(lst)} for lst in lists]

            wins = defaultdict(int)
            for a, b in combinations(searchables, 2):
                a_ahead = sum(1 for pos in positions if pos.get(a, len(pos)) < pos.get(b, len(pos)))
                b_ahead = sum(1 for pos in positions if pos.get(b, len(pos)) < pos.get(a, len(pos)))
                if a_ahead > b_ahead:
                    wins[a] += 1
                elif b_ahead > a_ahead:
                    wins[b] += 1

            borda = {s: sum(pos.get(s, len(pos)) for pos in positions) for s in searchables}
            result[key] = sorted(
                searchables, key=lambda s: (-wins[s], borda[s], System.__stable_shard_key(s))
            )
        return result

    @staticmethod
    def __validate_constants(constants: Optional[List[str | Constant] | str | Constant] = None) -> List[Constant]:
        """
        Turn the requested constants into ``Constant`` objects.
        :param constants: A ``Constant`` or a registered constant name, or a list of them; when empty or None,
            ``system.CONSTANTS`` is used (with a warning).
        :return: A list of Constant objects.
        :raises ValueError: When a constant name is not registered.
        """
        if not constants:
            Logger(
                'No constants provided, searching for all constants in configurations', Logger.Levels.warning
            ).log()
            constants = sys_config.CONSTANTS

        # prepare constants for loading
        if isinstance(constants, str | Constant):
            constants = [constants]
        as_obj = []
        for c in constants:
            if isinstance(c, str):
                if not Constant.is_registered(c):
                    raise ValueError(f'Constant "{c}" is not a registered constant.')
                as_obj.append(Constant.get_constant(c))
            else:
                as_obj.append(c)
        return as_obj
