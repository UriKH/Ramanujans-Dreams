"""
Markdown summary writer.

Reads the JSONL outputs of a completed pipeline run — the per-shard
``<EXPORT_SEARCH_RESULTS>/<shard_id>.jsonl`` trajectory store (flat
directory, one file per shard), plus the optional ``<EXPORT_CMFS>/cmfs.jsonl``
and the ``<EXPORT_CMFS>/<cmf>__shards.jsonl`` shard files — and renders a
single ``summary.md`` describing what the run scanned, what was found,
and where the best trajectories live.

Each JSONL record is a **flat row for one ``(trajectory, constant)`` pair**
(``delta``, ``identified``, etc. are scalar columns; ``constant`` names the
target); a shard's file therefore holds one row per constant per trajectory
and so still covers all constants searched in that shard.

This-run filtering
==================

Past runs may leave orphan JSONL files in the search-results directory
(e.g. extraction sampling discovered a shard last time but not this
time — the file persists because the writer always appends).  Callers
that want the summary to describe **this run only** should pass
``this_run_shards`` (a mapping from constant name to the set of shard
ids the current pipeline knows about).  Files whose shard_id isn't in
that set are silently skipped.  Passing ``None`` (the default)
summarises every file on disk.

Designed to be safe to call after a partial / failed run: missing
directories, empty files, and non-finite deltas are all tolerated and
produce a report that still makes sense.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from datetime import datetime
from typing import Callable, Dict, List, Mapping, Optional, Set, Tuple

from dreamer.utils.multi_processing import SLIM_VALUE_CHARS, load_seen_trajectories
from dreamer.search.searchers.deep_rewalk import fmt_depths, fmt_vector
from dreamer.utils.storage.optimization_objectives import (
    objective_display_label,
    record_raw_value,
    score_record,
)


# ---------------------------------------------------------------------------
# Per-shard / per-cmf aggregation
# ---------------------------------------------------------------------------

class _ShardStats:
    """
    Aggregate trajectory-level statistics of one shard for one constant.
    The "best" trajectory is selected by the active optimisation objective
    (``best_score``, the signed higher-is-better value), while ``best_value`` is
    that objective's raw value for display.  ``positive_delta`` stays a
    δ-specific count (δ is always meaningful — the irrationality measure).
    """

    __slots__ = (
        "shard_id", "cmf_id", "constant", "objective_name", "trajectories",
        "identified", "positive_delta", "best_score", "best_value",
        "best_trajectory_id", "best_start", "best_direction", "interior_point", "stale", "deep",
    )

    def __init__(self, shard_id: str, cmf_id: str, constant: str, objective_name: str):
        """
        Creates empty statistics.
        :param shard_id: Id of the shard.
        :param cmf_id: Id of its CMF.
        :param constant: Name of the constant.
        :param objective_name: The active optimisation objective.
        """
        self.shard_id = shard_id
        self.cmf_id = cmf_id
        self.constant = constant
        self.objective_name = objective_name
        self.trajectories = 0
        self.identified = 0
        self.positive_delta = 0
        self.best_score: Optional[float] = None   # signed objective, for selection
        self.best_value: Optional[float] = None   # raw objective, for display
        self.best_trajectory_id: Optional[str] = None
        self.best_start: Optional[list] = None
        self.best_direction: Optional[list] = None
        # Representative point inside the shard, as stored by the extractor.
        # Filled in from ``ShardDTO.interior_point`` by ``build_summary_markdown``
        # when the shard metadata file is found.
        self.interior_point: Optional[Tuple[int, ...]] = None
        # Rows left out because they do not hold under the current Tier-1 settings (R92 item 9).
        self.stale = 0
        # The shard's deep re-walk pick (R96, ``deep_rewalk.deep_pick``); None when off or not re-walked.
        self.deep: Optional[dict] = None

    @property
    def headline_score(self) -> Optional[float]:
        """The shard's headline score: its deep re-walk pick's mean δ when it has one, else ``best_score``."""
        return self.deep["deep_delta"] if self.deep is not None else self.best_score

    @property
    def headline_value(self) -> Optional[float]:
        """The shard's headline value for display (see :attr:`headline_score`)."""
        return self.deep["deep_delta"] if self.deep is not None else self.best_value

    def add(self, record: dict) -> None:
        """
        Accumulates one flat ``(trajectory, constant)`` record for this constant.
        The best trajectory is chosen by the active objective's finite signed score; the δ-positive count is tracked
        separately (δ is always meaningful).
        :param record: Flat stored row.
        """
        self.trajectories += 1
        if bool(record.get("identified")):
            self.identified += 1

        delta = _finite_float(record.get("delta"))
        if delta is not None and delta > 0:
            self.positive_delta += 1

        # Best trajectory by the active objective's signed score.
        scored = score_record(record, self.objective_name)
        if scored is None:
            return
        score, _identified = scored
        if not math.isfinite(score):
            return
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.best_value = _finite_float(
                record_raw_value(record, self.objective_name)
            )
            self.best_trajectory_id = record.get("trajectory_id")
            self.best_start = record.get("start_point")
            self.best_direction = record.get("direction")


def _finite_float(v) -> Optional[float]:
    """
    Converts a value to a finite float. The pipeline encodes "did not converge" as ``-inf``; that (and any ``NaN`` /
    parse failure) counts as "no data" so it does not poison max/sum stats.
    :param v: The value.
    :return: ``float(v)`` if it is a finite real number, else ``None``.
    """
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


# ---------------------------------------------------------------------------
# CMF metadata sidecar
# ---------------------------------------------------------------------------

def _load_cmf_metadata(export_cmfs_root: Optional[str]) -> Dict[str, dict]:
    """
    Reads the CMF records from the flat ``<root>/cmfs.jsonl``.
    Empty when the file or directory is missing — the summary then shows only the per-shard data with no family /
    shift annotations.
    :param export_cmfs_root: The ``EXPORT_CMFS`` root, or None.
    :return: ``{cmf_id: cmf_dict}``.
    """
    if not export_cmfs_root:
        return {}
    path = os.path.join(export_cmfs_root, "cmfs.jsonl")
    if not os.path.isfile(path):
        return {}
    out: Dict[str, dict] = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            cmf_id = record.get("cmf_id")
            if cmf_id:
                out[cmf_id] = record
    return out


def _load_shard_metadata(
    export_cmfs_root: Optional[str], constant_name: str
) -> Dict[str, dict]:
    """
    Reads the shard records from every ``*__shards.jsonl`` directly in the root, where the extraction stage
    writes them (:func:`dreamer.utils.storage.atlas_writer.shard_records_path`). When that yields nothing, the
    legacy per-constant layout is read: ``<root>/<safe_const>/`` first, then every other subdirectory of the root.
    Missing directories / files degrade silently.
    :param export_cmfs_root: The ``EXPORT_CMFS`` root, or None.
    :param constant_name: Name of the constant whose legacy directory is read first.
    :return: ``{shard_id: shard_dict}``.
    """
    if not export_cmfs_root or not os.path.isdir(export_cmfs_root):
        return {}

    def _read_dir(const_dir: str) -> Dict[str, dict]:
        """
        :param const_dir: Directory to scan.
        :return: ``{shard_id: record}`` from its ``*__shards.jsonl`` files.
        """
        result: Dict[str, dict] = {}
        if not os.path.isdir(const_dir):
            return result
        for fname in sorted(os.listdir(const_dir)):
            if not fname.endswith("__shards.jsonl"):
                continue
            path = os.path.join(const_dir, fname)
            with open(path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    shard_id = record.get("shard_id")
                    if shard_id:
                        result[shard_id] = record
        return result

    out = _read_dir(export_cmfs_root)
    if out:
        return out

    safe_const = "".join(c for c in constant_name if c.isalnum() or c in ("-", "_"))
    out = _read_dir(os.path.join(export_cmfs_root, safe_const))

    if not out:
        # Fallback: search all constant subdirectories.
        for entry in sorted(os.listdir(export_cmfs_root)):
            if entry == safe_const:
                continue
            candidate = _read_dir(os.path.join(export_cmfs_root, entry))
            out.update(candidate)

    return out


# ---------------------------------------------------------------------------
# Walk EXPORT_SEARCH_RESULTS and build the data model
# ---------------------------------------------------------------------------

def _collect_shard_stats(
    search_results_root: str,
    objective_name: str,
    this_run_shards: Optional[Mapping[str, Set[str]]] = None,
    row_fresh: Optional[Callable[[str, dict], bool]] = None,
) -> Dict[str, Dict[str, List[_ShardStats]]]:
    """
    Walks the flat search-results directory and aggregates per-shard stats.
    JSONL files live directly in ``search_results_root`` (one file per
    shard, no constant subdirectory).  Each record is a flat row for one
    ``(trajectory, constant)`` pair, with ``delta`` and ``identified`` as
    scalar columns and ``constant`` naming the target.

    When ``this_run_shards`` is provided it must map constant name to a set
    of shard ids the current run touched.  JSONL files not covered by the
    filter are skipped (orphan protection), and shards of the filter with no
    file get empty statistics.

    :param search_results_root: Directory of per-shard JSONL files.
    :param objective_name: The active optimisation objective.
    :param this_run_shards: Optional ``{constant_name: shard ids}`` of this run.
    :param row_fresh: Optional ``(shard_id, row) -> bool``: whether a merged row holds under the current Tier-1
        settings; rows it rejects are left out of every statistic and counted in ``stale`` (R92 item 9). ``None``:
        every row counts.
    :return: ``{constant_name: {cmf_id: [shard_stats, ...]}}``.
    """
    out: Dict[str, Dict[str, List[_ShardStats]]] = defaultdict(lambda: defaultdict(list))
    if not os.path.isdir(search_results_root):
        return out
    from dreamer.search.searchers.deep_rewalk import deep_pick, headline_active
    deep_on = headline_active()            # R96: the shard's deep re-walk pick stands for the shard

    # Build the allowed-shard-ids superset (union across all constants).
    all_allowed: Optional[Set[str]] = None
    if this_run_shards is not None:
        all_allowed = set()
        for ids in this_run_shards.values():
            all_allowed.update(ids)

    for fname in sorted(os.listdir(search_results_root)):
        if not fname.endswith(".jsonl"):
            continue
        # Skip non-shard files (e.g. summary.md itself, though it's .md).
        shard_id = fname[: -len(".jsonl")]
        if all_allowed is not None and shard_id not in all_allowed:
            continue

        cmf_id = shard_id.rsplit("__", 1)[0] if "__" in shard_id else shard_id
        # merged: {trajectory_id: {constant: flat_record}}
        merged = load_seen_trajectories(
            os.path.join(search_results_root, fname), omit_values_over=SLIM_VALUE_CHARS,
        )
        if not merged:
            continue

        # Determine which constants appear in this shard's rows.
        const_names_in_file: Set[str] = set()
        for by_const in merged.values():
            const_names_in_file.update(by_const.keys())

        # If this_run_shards is given, restrict to its constant keys.
        if this_run_shards is not None:
            const_names_in_file = const_names_in_file & set(this_run_shards.keys())
            # Also include constants for which shard_id is listed even if the
            # JSONL has no row yet for that constant (e.g. analyzed but threshold
            # not met — will be backfilled as empty below).
            for c_name, ids in this_run_shards.items():
                if shard_id in ids:
                    const_names_in_file.add(c_name)

        for const_name in sorted(const_names_in_file):
            if this_run_shards is not None and shard_id not in this_run_shards.get(const_name, set()):
                continue
            stats = _ShardStats(shard_id, cmf_id, const_name, objective_name)
            for by_const in merged.values():
                rec = by_const.get(const_name)
                if rec is None:
                    continue
                if row_fresh is not None and not row_fresh(shard_id, rec):
                    stats.stale += 1
                    continue
                stats.add(rec)
            if deep_on:
                stats.deep = deep_pick(search_results_root, shard_id, const_name, merged,
                                       row_ok=None if row_fresh is None else
                                       (lambda r, _s=shard_id: row_fresh(_s, r)))
            out[const_name][cmf_id].append(stats)

    # Backfill empty rows for extracted-but-not-yet-searched shards.
    if this_run_shards is not None:
        for const_name, allowed in this_run_shards.items():
            seen_ids = {
                s.shard_id
                for shards in out[const_name].values()
                for s in shards
            }
            for shard_id in sorted(allowed):
                if shard_id not in seen_ids:
                    cmf_id = shard_id.rsplit("__", 1)[0] if "__" in shard_id else shard_id
                    out[const_name][cmf_id].append(
                        _ShardStats(shard_id, cmf_id, const_name, objective_name)
                    )

    return out


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def _fmt_metric(value: Optional[float], *, precision: int = 4) -> str:
    """
    :param value: Metric value or None.
    :param precision: Digits after the decimal point.
    :return: The formatted value, or ``"—"`` for missing data.
    """
    if value is None:
        return "—"
    return f"{value:.{precision}f}"


def _fmt_shard_label(shard_id: str, width: int = 18) -> str:
    """
    Trims the shard id to its trailing hash for tabular display.
    :param shard_id: The shard id.
    :param width: Maximum hash characters shown.
    :return: The label in backticks.
    """
    tail = shard_id.rsplit("__", 1)[-1]
    return f"`…{tail[:width]}`"


def _fmt_traj_cell(s: _ShardStats) -> str:
    """
    Renders the per-shard "best trajectory" cell.
    Carries both the start→direction (the math handle the user actually
    reads) and the trajectory id's trailing hash (the handle for
    ``examples/search_data.py show-trajectory``).
    :param s: The shard statistics.
    :return: The cell text, or ``"—"`` without a best trajectory.
    """
    if not s.best_trajectory_id:
        return "—"
    tail = s.best_trajectory_id.rsplit("__", 1)[-1]
    start = list(s.best_start) if s.best_start is not None else "?"
    direction = list(s.best_direction) if s.best_direction is not None else "?"
    return f"`{start}` → `{direction}`  (`…{tail[:18]}`)"


def _rank(shards: List[_ShardStats], deep_mode: bool) -> Tuple[Optional[_ShardStats], List[_ShardStats]]:
    """
    The best shard of a group and the shards left out of the ranking (R96; user 2026-12-24: "I agree").
    :param shards: Shard statistics.
    :param deep_mode: Whether the constant has a deep re-walk pick on any shard: then only shards with a pick are
        ranked (by the pick's mean deep δ), and shards without one are "not deep-checked" (best search δ first).
    :return: ``(best or None, not deep-checked shards)``; without *deep_mode* the search best and ``[]``.
    """
    if not deep_mode:
        return max((s for s in shards if s.best_score is not None), key=lambda s: s.best_score, default=None), []
    head = max((s for s in shards if s.deep is not None), key=lambda s: s.deep["deep_delta"], default=None)
    unchecked = sorted((s for s in shards if s.deep is None and s.best_score is not None),
                       key=lambda s: -s.best_score)
    return head, unchecked


def _fmt_best_bold(best: Optional[_ShardStats], unchecked: List[_ShardStats], deep_mode: bool) -> str:
    """
    The bold "Best" value of a group of shards (see :func:`_rank`). With *deep_mode* the deep re-walk pick with its
    depths and its shard's search best, and the shards not deep-checked (count and best search δ).
    :param best: The best shard, or None.
    :param unchecked: The shards not deep-checked.
    :param deep_mode: See :func:`_rank`.
    :return: The cell text.
    """
    if not deep_mode:
        return f"**{_fmt_metric(best.best_value)}**" if best is not None else "**—**"
    notes = []
    if best is not None:
        notes += [f"deep re-walk pick, mean δ over depths {fmt_depths(best.deep['depths'])}",
                  f"its shard's search best {_fmt_metric(best.best_value)}"]
    if unchecked:
        notes.append(f"not deep-checked: {len(unchecked)} shard(s), best search δ "
                     f"{_fmt_metric(unchecked[0].best_value)}")
    value = _fmt_metric(best.deep["deep_delta"]) if best is not None else "—"
    return f"**{value}**" + (f" ({'; '.join(notes)})" if notes else "")


def _fmt_value_cell(s: _ShardStats, deep_mode: bool) -> str:
    """
    A shard's "Best" table cell: the search best; with *deep_mode* the deep re-walk pick with the search best next
    to it, or the search best marked "not deep-checked".
    :param s: The shard statistics.
    :param deep_mode: See :func:`_rank`.
    :return: The cell text.
    """
    if s.deep is not None:
        return (f"{_fmt_metric(s.deep['deep_delta'])} (deep {fmt_depths(s.deep['depths'])}; "
                f"search {_fmt_metric(s.best_value)})")
    if deep_mode and s.best_value is not None:
        return f"{_fmt_metric(s.best_value)} (not deep-checked)"
    return _fmt_metric(s.best_value)


def _fmt_headline_traj_cell(s: _ShardStats) -> str:
    """
    A shard's "Best trajectory" cell: the deep re-walk pick's ray (and the search best's id when it differs), else
    :func:`_fmt_traj_cell`.
    :param s: The shard statistics.
    :return: The cell text.
    """
    if s.deep is None:
        return _fmt_traj_cell(s)
    row = s.deep["row"]
    tid = str(row.get("trajectory_id") or "")
    start = list(row["start_point"]) if row.get("start_point") is not None else "?"
    direction = list(row["direction"]) if row.get("direction") is not None else "?"
    text = f"`{start}` → `{direction}`  (`…{tid.rsplit('__', 1)[-1][:18]}`)"
    if s.best_trajectory_id and s.best_trajectory_id != tid:
        text += f"; search best `…{s.best_trajectory_id.rsplit('__', 1)[-1][:18]}`"
    return text


def _render_overview(
    data: Dict[str, Dict[str, List[_ShardStats]]],
    label: str,
) -> Tuple[str, Optional[Tuple[str, _ShardStats]]]:
    """
    Renders the top-level per-constant overview table and the overall best trajectory.
    :param data: Result of :func:`_collect_shard_stats`.
    :param label: The objective's display name (``"δ"`` for the default objective).
    :return: ``(markdown, overall_best)`` where ``overall_best`` is ``(constant, shard_stats)`` for the best objective
        score across the whole run, or ``None`` when no finite score was recorded.
    """
    lines = [
        "## Run overview",
        "",
        f"| Constant | CMFs | Shards | Trajectories | Identified | Positive δ | Best {label} |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    overall_best: Optional[Tuple[str, _ShardStats]] = None
    overall_unchecked: Dict[str, List[_ShardStats]] = {}
    # R96: when any shard of the run has a deep re-walk pick, the overall best is ranked among deep picks only.
    run_deep = any(s.deep is not None for c in data.values() for shards in c.values() for s in shards)
    for const_name in sorted(data.keys()):
        cmf_shards = data[const_name]
        n_cmfs = len(cmf_shards)
        all_shards = [s for shards in cmf_shards.values() for s in shards]
        n_shards = len(all_shards)
        n_traj = sum(s.trajectories for s in all_shards)
        n_ident = sum(s.identified for s in all_shards)
        n_pos = sum(s.positive_delta for s in all_shards)
        deep_mode = any(s.deep is not None for s in all_shards)
        best_for_const, unchecked = _rank(all_shards, deep_mode)
        best_str = _fmt_best_bold(best_for_const, unchecked, deep_mode)
        lines.append(
            f"| `{const_name}` | {n_cmfs} | {n_shards} | {n_traj} | "
            f"{n_ident} | {n_pos} | {best_str} |"
        )
        overall_unchecked[const_name] = unchecked
        if best_for_const is not None and (not run_deep or best_for_const.deep is not None) and (
            overall_best is None
            or best_for_const.headline_score > overall_best[1].headline_score
        ):
            overall_best = (const_name, best_for_const)

    if overall_best is None:
        lines += ["", "_No converging trajectory recorded in this run._"]
    elif overall_best[1].deep is not None:
        const, s = overall_best
        dp, row = s.deep, s.deep["row"]
        at = f"; δ at depth {dp['depths'][-1]}: {_fmt_metric(dp['values'][-1])}" if dp["values"] else ""
        un = overall_unchecked.get(const) or []
        lines += [
            "",
            f"**Overall best {label}**: {_fmt_metric(dp['deep_delta'])} (deep re-walk pick: mean δ over depths "
            f"{fmt_depths(dp['depths'])}{at})  ",
            f"- constant: `{const}`  ",
            f"- start point: `{list(row['start_point']) if row.get('start_point') is not None else '?'}`  ",
            f"- direction: `{list(row['direction']) if row.get('direction') is not None else '?'}`  ",
            f"- form: p = `{fmt_vector(row.get('p_vector'))}`, q = `{fmt_vector(row.get('q_vector'))}`  ",
            f"- cmf: `{s.cmf_id}`  ",
            f"- shard: `{s.shard_id}`  ",
            f"- trajectory: `{row.get('trajectory_id')}`  ",
            f"- its shard's search best {label}: {_fmt_metric(s.best_value)} (trajectory `{s.best_trajectory_id}`)"
            + ("  " if un else ""),
        ]
        if un:
            lines.append(f"- not deep-checked: {len(un)} shard(s), best search {label} {_fmt_metric(un[0].best_value)} "
                         f"(shard `{un[0].shard_id}`)")
    else:
        const, s = overall_best
        start = list(s.best_start) if s.best_start is not None else "?"
        direction = list(s.best_direction) if s.best_direction is not None else "?"
        lines += [
            "",
            f"**Overall best {label}**: {_fmt_metric(s.best_value)}  ",
            f"- constant: `{const}`  ",
            f"- start point: `{start}`  ",
            f"- direction: `{direction}`  ",
            f"- cmf: `{s.cmf_id}`  ",
            f"- shard: `{s.shard_id}`  ",
            f"- trajectory: `{s.best_trajectory_id}`",
        ]
    return "\n".join(lines), overall_best


def _fmt_interior_point(pt: Optional[Tuple[int, ...]]) -> str:
    """
    :param pt: A shard's interior point, or None.
    :return: The point formatted for the markdown table, or ``"—"``.
    """
    if pt is None:
        return "—"
    return f"`{list(pt)}`"


def _render_per_constant_section(
    const_name: str,
    cmf_shards: Dict[str, List[_ShardStats]],
    cmf_metadata: Dict[str, dict],
    label: str,
) -> str:
    """
    Renders one constant's section: per CMF a bullet summary and a table of its shards, best objective first.
    :param const_name: Name of the constant.
    :param cmf_shards: ``{cmf_id: shard statistics}`` of the constant.
    :param cmf_metadata: ``{cmf_id: CMF record}`` for family / shift annotations.
    :param label: The objective's display name.
    :return: The markdown section.
    """
    lines = [f"## {const_name}", ""]
    # R96: with a deep re-walk pick on any shard of the constant, only shards with a pick are ranked.
    deep_mode = any(s.deep is not None for shards in cmf_shards.values() for s in shards)
    for cmf_id in sorted(cmf_shards.keys()):
        shards = sorted(
            cmf_shards[cmf_id],
            key=lambda s: (deep_mode and s.deep is None, s.headline_score is None, -(s.headline_score or 0.0)),
        )
        meta = cmf_metadata.get(cmf_id, {})
        family = meta.get("family_id")
        shift = meta.get("coordinate_shift")
        n_traj = sum(s.trajectories for s in shards)
        n_ident = sum(s.identified for s in shards)
        n_pos = sum(s.positive_delta for s in shards)
        best_for_cmf, unchecked = _rank(shards, deep_mode)
        best_str = _fmt_best_bold(best_for_cmf, unchecked, deep_mode)

        lines.append(f"### CMF `{cmf_id}`")
        bullets: List[str] = []
        if family:
            bullets.append(f"- Family: `{family}`")
        if shift is not None:
            bullets.append(f"- Coordinate shift: `{list(shift)}`")
        bullets.append(f"- Shards: **{len(shards)}**")
        bullets.append(
            f"- Trajectories: **{n_traj}**  "
            f"(identified: **{n_ident}**, positive δ: **{n_pos}**)"
        )
        bullets.append(f"- Best {label} within CMF: {best_str}")
        lines += bullets + [""]

        lines += [
            f"| Shard | Start point | Trajectories | Identified | Positive δ | Best {label} | Best trajectory (start → direction) |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for s in shards:
            lines.append(
                f"| {_fmt_shard_label(s.shard_id)} | "
                f"{_fmt_interior_point(s.interior_point)} | "
                f"{s.trajectories} | {s.identified} | {s.positive_delta} | "
                f"{_fmt_value_cell(s, deep_mode)} | {_fmt_headline_traj_cell(s)} |"
            )
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def build_summary_markdown(
    *,
    search_results_root: str,
    export_cmfs_root: Optional[str] = None,
    this_run_shards: Optional[Mapping[str, Set[str]]] = None,
    row_fresh: Optional[Callable[[str, dict], bool]] = None,
) -> str:
    """
    Builds the full ``summary.md`` content for a pipeline run, ranked by ``system.OPTIMIZATION_OBJECTIVE``.
    :param search_results_root: Flat directory of per-shard JSONL files (``sys_config.EXPORT_SEARCH_RESULTS``).
    :param export_cmfs_root: Optional root where CMF and shard DTOs live (``sys_config.EXPORT_CMFS``) — used only
        to annotate rows with family / coordinate-shift info and shard interior points. Missing files are tolerated.
    :param this_run_shards: Optional ``{constant_name: {shard_id, ...}}`` mapping describing which shards the
        *current* pipeline run actually touched. When provided, any JSONL whose shard id is not in the set is treated
        as a stale leftover from a past run and dropped. ``None`` (default) summarises every file on disk.
    :param row_fresh: Optional freshness rule of a row (see :func:`_collect_shard_stats`); rows of other Tier-1
        settings are left out and their number is stated in the header.
    :return: The markdown text.
    """
    from dreamer.configs import config
    objective_name = config.system.OPTIMIZATION_OBJECTIVE
    label = objective_display_label(objective_name)

    data = _collect_shard_stats(search_results_root, objective_name, this_run_shards, row_fresh)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    header = [
        "# Pipeline Summary",
        "",
        f"_Generated: {timestamp}_",
        "",
        f"Search-results root: `{search_results_root}`",
        f"Optimisation objective: `{objective_name}`",
    ]
    if export_cmfs_root:
        header.append(f"CMF-metadata root: `{export_cmfs_root}`")
    if this_run_shards is not None:
        # Unique shard IDs (a shard may appear under multiple constants).
        unique_shards = {sid for ids in this_run_shards.values() for sid in ids}
        header.append(
            f"Scope: this run only ({len(unique_shards)} shard(s) across "
            f"{len(this_run_shards)} constant(s))"
        )
    n_stale = sum(s.stale for cmf_shards in data.values() for shards in cmf_shards.values() for s in shards)
    if n_stale:
        header.append(f"Left out: {n_stale} stored row(s) of other Tier-1 settings (not re-walked in this run)")
    header.append("")

    if not data:
        if this_run_shards is not None:
            header += ["_Extraction produced no shards in this run._", ""]
        else:
            header += [
                "_No per-shard JSONL files were found — nothing to summarise._",
                "",
            ]
        return "\n".join(header)

    # Backfill each shard's interior point from the
    # ``<EXPORT_CMFS>/<cmf>__shards.jsonl`` files (see _load_shard_metadata)
    # so the per-shard table can show where the search started.
    for const_name, cmf_shards in data.items():
        shard_meta = _load_shard_metadata(export_cmfs_root, const_name)
        if not shard_meta:
            continue
        for shards in cmf_shards.values():
            for s in shards:
                rec = shard_meta.get(s.shard_id)
                if not rec:
                    continue
                pt = rec.get("interior_point")
                if pt is not None:
                    try:
                        s.interior_point = tuple(int(v) for v in pt)
                    except (TypeError, ValueError):
                        s.interior_point = tuple(pt)

    overview_md, _overall_best = _render_overview(data, label)

    sections: List[str] = []
    for const_name in sorted(data.keys()):
        cmf_metadata = _load_cmf_metadata(export_cmfs_root)
        sections.append(
            _render_per_constant_section(
                const_name, data[const_name], cmf_metadata, label
            )
        )

    from dreamer.search.searchers.deep_rewalk import render_deep_rewalk_section
    deep = render_deep_rewalk_section(search_results_root, this_run_shards)       # R96; "" when the step was off
    return "\n".join(header + [overview_md, "", "---", ""] + sections + ([deep] if deep else []))


def write_summary(
    *,
    search_results_root: str,
    export_cmfs_root: Optional[str] = None,
    output_path: Optional[str] = None,
    this_run_shards: Optional[Mapping[str, Set[str]]] = None,
    row_fresh: Optional[Callable[[str, dict], bool]] = None,
) -> Optional[str]:
    """
    Renders and writes ``summary.md`` for a pipeline run.
    :param search_results_root: Flat directory of per-shard JSONL files.
    :param export_cmfs_root: Optional ``EXPORT_CMFS`` root (see :func:`build_summary_markdown`).
    :param output_path: Output file; defaults to ``<search_results_root>/summary.md``.
    :param this_run_shards: Optional this-run filter (see :func:`build_summary_markdown`).
    :param row_fresh: Optional freshness rule of a row (see :func:`build_summary_markdown`).
    :return: The path written, or ``None`` when ``search_results_root`` itself is missing (nothing to summarise).
    """
    if not os.path.isdir(search_results_root):
        return None
    if output_path is None:
        output_path = os.path.join(search_results_root, "summary.md")
    content = build_summary_markdown(
        search_results_root=search_results_root,
        export_cmfs_root=export_cmfs_root,
        this_run_shards=this_run_shards,
        row_fresh=row_fresh,
    )
    with open(output_path, "w") as f:
        f.write(content)
    return output_path
