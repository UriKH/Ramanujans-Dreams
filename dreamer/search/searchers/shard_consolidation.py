"""
Shard consolidation pass: every identified trajectory of a shard is offered the shard's distinct forms after the
shard's search (ledger R2).

Why: the shard cache hands the forms found so far to the next trajectory's search as starting candidates, so with
parallel workers a trajectory sees only the forms found before it.  A form found on one trajectory can be the better
choice on another — same convergence level, but its P, Q share a large common factor there (4F3(½) shard 4140: δ
−0.070 alone, +0.152 with a sibling's form whose P, Q share 10^877 at depth 1000) — and LLL, which minimises the
coefficients, does not find it on that trajectory.  The pass makes the result independent of the identification order.

How:

* a searcher calls :func:`start_consolidation` at the start of a shard (creates the folder; the folder of an
  interrupted attempt — a shard retry, a resumed job — is kept, so the rows that attempt walked, cached now and not
  walked again, are still offered the forms: audit 2026-12-24 #6);
* while searching, :func:`record_columns` writes, per identified (trajectory, constant) row, the integer walk columns
  the pipeline used (0.9N, 0.95N, N−1, N and the held-out depth), the settings, the eigen levels and the column's
  dependences (when small; they spare the LLL ladder) to a temporary file
  ``<shard>.jsonl.consolidate/<trajectory>__<constant>.pkl`` — nothing is kept in memory; one file per row, so
  parallel workers never share a file;
* a speculative look-ahead walk that the search drops unclaimed also ran ``build_trajectory_dtos``, so it left a row
  file, but its row is never written: :class:`~dreamer.search.methods.flatland.parallel_eval.WalkPrefetcher` removes
  that file (:func:`discard_columns`), and the pass offers forms only to row files whose (trajectory, constant) has a
  base row (direction, start, fingerprint) in the shard JSONL — no patch line without a base row (audit 2026-12-24
  #5: kite job 5031402 had 2,709 of them in 36 shard files; readers merge such a line into nothing and the
  micro-climb and the summary ignore it, as before);
* after the shard's search, :func:`consolidate_shard` takes the shard's forms from its JSONL, ranked by the best δ any
  row reached with them — all of them by default (``search.CONSOLIDATION_MAX_FORMS`` > 0 caps them) —, and offers
  every row the ones other than its own (its own is already scored: the stored δ) through
  :func:`~dreamer.utils.identification.pipeline.choose_best_delta`: a form enters only if it passes every check an
  LLL candidate passes on that row's own columns (structural, significance — which charges for the coefficient
  size —, required digits, convergence, held-out, line rule); the highest δ wins, and the row is changed only when
  it beats the row's own δ (by more than float rounding) — a row's δ never drops.  A file is used only while its
  row's stored form and δ are still the file's (a row re-walked later without a new file — unidentified, or another
  form — has a stale file, which is skipped).  Rows run on the searcher's
  process pool when it passes one;
* rows reused from an earlier *completed* run (searched again: cached, not walked, no file) are re-walked first —
  through the usual walk path, which writes their files — only when this run found a form that the pass offers and
  no reused row holds (:func:`new_forms`; user 2026-12-25: a form some row holds was already tried by the earlier
  pass), and only the identified, fresh ones with a base row and no shifted start.  A re-walk that raises the row's
  δ is appended as its line (the shard's form cache can lead the walk to the new form itself); otherwise the stored
  row stays and its file is used only if it equals the row (audit 2026-12-24 #6, completed-run case);
* a changed row gets a patch line appended to the shard JSONL (readers merge by (trajectory_id, constant), later
  lines win); the temporary folder is removed.  The pass is a run-monitor task ("consolidation shard …", one step
  per row; rows / forms / changed / failed / rewalked as metrics).

Cost: ~0.5–2 MB per identified row on disk at depths 1000–4000 (columns of 10^4–10^5 digits); per row and offered
form a few big-integer products (FLINT) and, for a form passing the cheap checks, one gcd; no walk, no LLL call when
the dependences were stored — except the re-walks of reused rows, one usual walk each, only when a form is new.  Off with ``search.CONSOLIDATE_SHARD_FORMS = False``.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import shutil
import time
from typing import Collection, Dict, List, Optional, Sequence, Tuple

from dreamer.configs import config
from dreamer.utils.logger import Logger
from dreamer.utils.task_memory import releases_task_memory

#: Dependences larger than this (decimal digits over all entries) are not stored; the pass recomputes them.
MAX_STORED_DEPENDENCE_DIGITS = 100_000
#: A δ gain at or below this is float rounding, not a better form (equivalent forms differ by ~2e-16; π/√3 shard
#: 36d7, 2026-12-05): no patch.
MIN_DELTA_GAIN = 1e-9


def consolidation_dir(output_path: str) -> str:
    """
    The temporary folder of a shard's JSONL file.
    :param output_path: The shard's JSONL path.
    :return: ``output_path + ".consolidate"``.
    """
    return output_path + ".consolidate"


def start_consolidation(output_path: str) -> None:
    """
    Mark a shard as consolidated: create its temporary folder (searchers call this at the start of a shard, when
    ``search.CONSOLIDATE_SHARD_FORMS`` is on).  :func:`record_columns` writes only into an existing folder, so rows
    built outside a shard search (tests, analysis, other callers of ``build_trajectory_dtos``) leave nothing that no
    pass would remove.  A leftover folder of an interrupted attempt is kept: its files belong to rows that attempt
    walked, which this attempt finds cached and does not walk again (no new file), so without them those rows would
    never be offered the shard's forms; a row walked again overwrites its own file, and a file whose row changed is
    skipped by :func:`consolidate_shard`.  (Rows reused from an earlier *completed* run have no file: its pass removed
    the folder; the pass re-walks them when this run found a form none of them holds, :func:`new_forms`.)
    :param output_path: The shard's JSONL path.
    """
    if not getattr(config.search, "CONSOLIDATE_SHARD_FORMS", False) or not output_path:
        return
    os.makedirs(consolidation_dir(output_path), exist_ok=True)


def _safe(name: str) -> str:
    """
    A file-name-safe version of *name* (other characters become ``_``; at most 120 characters).
    :param name: Trajectory id or constant name.
    :return: The safe name.
    """
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))[:120]


def _row_file_name(trajectory_id: str, constant_name: str) -> str:
    """
    The name of a row's file in the shard's temporary folder.
    :param trajectory_id: The row's trajectory id.
    :param constant_name: The row's constant name.
    :return: ``<trajectory>__<constant>.pkl`` (file-name-safe).
    """
    return f"{_safe(trajectory_id)}__{_safe(constant_name)}.pkl"


def discard_columns(output_path: str, trajectory_id: str, constant_name: str) -> None:
    """
    Remove the row file of a walk whose row is never written (a speculative look-ahead walk dropped unclaimed); no-op
    when there is none.
    :param output_path: The shard's JSONL path.
    :param trajectory_id: The walk's trajectory id.
    :param constant_name: The walk's constant name.
    """
    if not output_path:
        return
    try:
        os.remove(os.path.join(consolidation_dir(output_path), _row_file_name(trajectory_id, constant_name)))
    except FileNotFoundError:
        pass


def record_columns(handler, result, *, output_path: str, trajectory_id: str, constant_name: str) -> Optional[str]:
    """
    Write the columns of one identified row to the shard's temporary folder (no-op when the pass is off, the row is
    not identified by the pipeline, or a column is unavailable).
    :param handler: The trajectory's handler, right after its identification (its walks are still stored).
    :param result: The pipeline's :class:`~dreamer.utils.identification.pipeline.Identification` for this constant.
    :param output_path: The shard's JSONL path.
    :param trajectory_id: The row's trajectory id.
    :param constant_name: The row's constant name.
    :return: The file written, or None.
    """
    if not getattr(config.search, "CONSOLIDATE_SHARD_FORMS", False) or not output_path:
        return None
    r = result
    if r is None or r.form is None or r.fit_depth is None or r.delta_depth is None:
        return None
    if not os.path.isdir(consolidation_dir(output_path)):      # no shard search started the pass
        return None
    from dreamer.utils.identification.scoring import IntegerColumn
    settings = handler._identify_settings()
    N, dd = int(r.fit_depth), int(r.delta_depth)
    depths = sorted({round(f * N) for f in settings.convergence_fractions} | {N - 1, N, dd})
    cols = {}
    for d in depths:
        col, _ = handler._effective_walk_values(d)
        if col is None:
            return None
        ic = IntegerColumn.from_rationals(col)
        cols[d] = (list(ic.a), ic.denominator)
    eig = handler._eigen_info()
    deps = [[int(x) for x in d] for d in (r.dependences or [])]
    if sum(len(str(abs(x))) for d in deps for x in d) > MAX_STORED_DEPENDENCE_DIGITS:
        deps = None                                    # too big to store: the pass recomputes them
    rec = {"trajectory_id": trajectory_id, "constant": constant_name, "fit_depth": N,
           "form": [[int(x) for x in r.form[0]], [int(x) for x in r.form[1]]], "delta": r.delta,
           "columns": cols, "settings": settings,
           "unit_levels": tuple(eig.unit_levels) if eig is not None else None,
           "dependences": deps}
    folder = consolidation_dir(output_path)
    if not os.path.isdir(folder):          # no shard search started the pass (see start_consolidation)
        return None
    path = os.path.join(folder, _row_file_name(trajectory_id, constant_name))
    tmp = path + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rec, fh)
    os.replace(tmp, path)
    return path


def _canon(form) -> tuple:
    """
    Canonical form ``(p, q)``: integer tuples with the sign fixed so that the first non-zero entry of ``q + p`` is
    positive (``(p, q)`` and ``(-p, -q)`` are the same form).
    :param form: ``(p, q)`` coefficient sequences.
    :raises TypeError: If a coefficient is not integer-like.
    :raises ValueError: If a coefficient is not integer-like.
    :return: The canonical ``(p, q)``.
    """
    p, q = (tuple(int(x) for x in f) for f in form)
    s = 1 if next((x for x in q + p if x), 1) > 0 else -1
    return tuple(s * x for x in p), tuple(s * x for x in q)


def _load(path: str) -> dict:
    """
    Read one row file written by :func:`record_columns`.
    :param path: The ``.pkl`` file.
    :return: The stored record.
    """
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _stored_rows(output_path: str) -> Dict[tuple, Optional[tuple]]:
    """
    The stored form and δ of every row of the shard JSONL (rows merged by (trajectory_id, constant), later lines
    win), to tell a row file that still describes its row from a stale one.
    :param output_path: The shard's JSONL path.
    :return: (trajectory_id, constant) → (canonical form, δ), or None for a row that is not identified with an
        integer form now.
    """
    rows: Dict[tuple, dict] = {}
    with open(output_path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                                   # a torn last line of a killed run
            if isinstance(r, dict):
                rows.setdefault((r.get("trajectory_id"), r.get("constant")), {}).update(r)
    out: Dict[tuple, Optional[tuple]] = {}
    for key, r in rows.items():
        out[key] = None
        if r.get("identified") and r.get("delta") is not None and r.get("p_vector") and r.get("q_vector"):
            try:
                out[key] = (_canon((r["p_vector"], r["q_vector"])), float(r["delta"]))
            except (TypeError, ValueError):                # a non-integer coefficient: not an LLL form
                pass
    return out


def shard_forms(output_path: str, only: Optional[Collection] = None) -> Dict[str, List[tuple]]:
    """
    The shard's distinct forms per constant, from its JSONL (rows merged by (trajectory_id, constant), later lines
    win), ranked by the best δ any row reached with the form (ties: a fixed order), at most
    ``search.CONSOLIDATION_MAX_FORMS`` per constant (0 or None: all).
    :param output_path: The shard's JSONL path.
    :param only: (trajectory_id, constant) keys: rank the forms of these rows only (None: every row).
    :return: constant name → canonical forms (p, q), best first.
    """
    rows: Dict[tuple, dict] = {}
    with open(output_path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                                   # a torn last line of a killed run
            if isinstance(r, dict):
                # merge (later lines win per column): a patch line without identified / p_vector keeps the row's form
                rows.setdefault((r.get("trajectory_id"), r.get("constant")), {}).update(r)
    best: Dict[str, Dict[tuple, float]] = {}
    for (tid, const), r in rows.items():
        if only is not None and (tid, const) not in only:
            continue
        if not r.get("identified") or r.get("delta") is None or not r.get("p_vector") or not r.get("q_vector"):
            continue
        try:
            form = _canon((r["p_vector"], r["q_vector"]))
        except (TypeError, ValueError):                    # a non-integer coefficient: not an LLL form
            continue
        per = best.setdefault(const, {})
        per[form] = max(per.get(form, -float("inf")), float(r["delta"]))
    limit = getattr(config.search, "CONSOLIDATION_MAX_FORMS", 0) or None
    return {c: sorted(per, key=lambda f: (-per[f], f))[:limit] for c, per in best.items()}


def _consolidate_row(task):
    """
    Pool task: offer one row the shard's other forms; a patch line when the best of them beats the row's own δ.
    A file whose form or δ is not its row's stored one any more (stale: the row changed after the file was written)
    is skipped.
    :param task: ``(row file, {constant name: (forms, value)}, stored)``: *stored* is the row's stored (canonical
        form, δ) from :func:`_stored_rows`, or None (no identified row): the file is used only when it matches.
    :return: The patch dict, None (no change), or :class:`~dreamer.utils.stage_pool.TaskError`.
    """
    from dreamer.utils.identification import pipeline as pl
    from dreamer.utils.identification.scoring import IntegerColumn
    from dreamer.utils.stage_pool import TaskError
    from dreamer.utils.storage.trajectory_attributes import _pq_to_jsonsafe
    path, table, stored = task
    try:
        rec = _load(path)
        entry = table.get(rec["constant"])
        if entry is None or rec.get("delta") is None:
            return None
        forms, value = entry
        own = _canon(rec["form"])
        if stored != (own, float(rec["delta"])):
            return None                                    # stale: the stored row is not the one this file describes
        offered = [f for f in forms if f != own]           # the own form is already scored: its stored δ
        if not offered:
            return None
        cols = {d: IntegerColumn(a=a, denominator=den) for d, (a, den) in rec["columns"].items()}
        eig = (pl.EigenInfo(top_tie=False, unit_levels=tuple(rec["unit_levels"]))
               if rec.get("unit_levels") else None)
        r = pl.choose_best_delta(cols, offered, value, rec["settings"], depth=rec["fit_depth"], eigen=eig,
                                 dependences=rec.get("dependences"), own=own)
        if (r.reason != pl.Reason.IDENTIFIED or r.delta is None or not r.delta > rec["delta"] + MIN_DELTA_GAIN
                or _canon(r.form) == own):
            return None
        p, q = r.form
        return {"trajectory_id": rec["trajectory_id"], "constant": rec["constant"], "identified": True,
                "delta": float(r.delta), "p_vector": [_pq_to_jsonsafe(x) for x in p],
                "q_vector": [_pq_to_jsonsafe(x) for x in q], "identify_digits": r.digits_fit,
                "identify_excess": r.excess, "identify_line_deficit": r.line_deficit,
                "measured_digits_per_step": r.digits_per_step,
                "identify_note": "consolidated: a form found on another trajectory of the shard "
                                 f"(own form δ {rec['delta']:.4f})"}
    except Exception as e:                                  # one bad row must not stop the shard's pass
        return TaskError(os.path.basename(path), f"{type(e).__name__}: {e}")


def _base_row_files(output_path: str) -> set:
    """
    The row-file names of the shard's rows that have a base row in its JSONL: a line with the row's direction, start
    and fingerprint (a patch line alone is not one).
    :param output_path: The shard's JSONL path.
    :return: Their :func:`_row_file_name` names.
    """
    names = set()
    with open(output_path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                                   # a torn last line of a killed run
            if (isinstance(r, dict) and r.get("direction") is not None and r.get("start_point") is not None
                    and r.get("config_fingerprint") is not None):
                names.add(_row_file_name(r.get("trajectory_id"), r.get("constant")))
    return names


def _merged_rows(output_path: str) -> Tuple[Dict[tuple, dict], set]:
    """
    The shard's rows merged by (trajectory_id, constant) (later lines win) and the keys that have a base row.
    :param output_path: The shard's JSONL path.
    :return: ``(rows, based)``: key → merged row, and the keys with a line holding direction, start and fingerprint.
    """
    rows: Dict[tuple, dict] = {}
    based = set()
    with open(output_path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                                   # a torn last line of a killed run
            if not isinstance(r, dict):
                continue
            key = (r.get("trajectory_id"), r.get("constant"))
            rows.setdefault(key, {}).update(r)
            if (r.get("direction") is not None and r.get("start_point") is not None
                    and r.get("config_fingerprint") is not None):
                based.add(key)
    return rows, based


def new_forms(output_path: str, reused: Collection) -> Dict[str, set]:
    """
    The forms the pass offers now that no earlier pass can have offered to the reused rows: per constant, the forms
    of the offer table (:func:`shard_forms` over every row; a constant with one form is offered nothing) that are not
    in the table of the reused rows alone (the rows with no row file in this run: stored by an earlier run).  An
    earlier pass offered the forms of its table to every row it had, so a form a reused row holds and that its table
    selects was already tried on the others (user 2026-12-25: "consolidation should have already tried it if any of
    the trajectories have it").  With ``search.CONSOLIDATION_MAX_FORMS`` > 0 both tables are capped alike: a form
    beyond the reused rows' cap that enters the new table counts as new.
    :param output_path: The shard's JSONL path.
    :param reused: (trajectory_id, constant) keys of the rows with no row file in this run.
    :return: constant name → its new forms (only constants that have one).
    """
    now = shard_forms(output_path)
    before = shard_forms(output_path, only=set(reused))
    out = {}
    for c, forms in now.items():
        if len(forms) > 1:
            fresh = set(forms) - set(before.get(c, ()))
            if fresh:
                out[c] = fresh
    return out


@releases_task_memory
def _rewalk_row(task) -> dict:
    """
    Pool task: walk a reused row again through the usual walk path (the eval worker's: the shard's handler with its
    form cache, :func:`~dreamer.utils.storage.trajectory_attributes.build_trajectory_dtos`), which writes the row's
    file for the pass.  Runs in a worker of the shard's eval pool (the shard from the worker's state) or in this
    process (the task carries the shard).  mp.dps is restored.
    :param task: ``(shard or None, stored row, constant, shard encoding string)``.
    :return: ``{"trajectory_id", "identified", "delta", "line"}`` (``line``: the re-walked row's JSON line), or
        ``{"trajectory_id", "error"}``.
    """
    import mpmath
    shard, row, constant, encoding = task
    dps = mpmath.mp.dps
    handler = None
    tid = row.get("trajectory_id")
    try:
        if shard is None:
            from dreamer.search.methods.flatland.parallel_eval_worker import _POOL_STATE
            shard = _POOL_STATE["shard"]
        from dreamer.utils.storage.handler_reconstruction import reconstruct_positions
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler, build_trajectory_dtos
        start, direction = reconstruct_positions(shard.cmf, row)
        handler = TrajectoryAttributesHandler.from_cmf(shard.cmf, direction, start, constant=None, searchable=shard)
        dtos = build_trajectory_dtos(handler, cmf_id=row.get("cmf_id", ""), shard_id=row.get("shard_id", ""),
                                     cmf_name=shard.cmf_name, shard_encoding_str=encoding, start=start,
                                     direction=direction, constants=[constant],
                                     extra_metrics=tuple(config.search.TIER2_ATTRIBUTES))
        dto = next((d for d in dtos if d.trajectory_id == tid), None)
        if dto is None:
            return {"trajectory_id": tid, "error": "the re-walk gives another trajectory id"}
        return {"trajectory_id": tid, "identified": bool(dto.identified), "delta": float(dto.delta),
                "line": dto.to_json_line()}
    except Exception as e:                                  # one bad row must not stop the shard's pass
        return {"trajectory_id": tid, "error": f"{type(e).__name__}: {e}"[:300]}
    finally:
        if handler is not None:
            try:
                handler.release_walks()
            except Exception:                               # noqa: BLE001 — cleanup only
                pass
        mpmath.mp.dps = dps


def _rewalk_reused_rows(output_path: str, constants: Sequence, shard, shard_encoding_str: str, files: Sequence,
                        pool) -> Tuple[int, int]:
    """
    Re-walk the shard's reused rows when this run found a form none of them holds (:func:`new_forms`), so the pass
    can offer it to them: rows stored by an earlier, completed run are reused without a walk and have no row file.
    Re-walked are the identified rows of a constant with a new form that have a base row, no row file, no shifted
    start (such a row never gets a file) and are fresh under the current Tier-1 settings.  A re-walk whose δ beats
    the stored δ (by more than :data:`MIN_DELTA_GAIN`) is appended as the row's line (user 2026-12-25: keep it when
    δ is higher; the shard's form cache may already lead the walk to the new form); otherwise the stored row stays,
    and its file is used only when it equals the stored row (the usual staleness check).
    :param output_path: The shard's JSONL path.
    :param constants: The shard's constants.
    :param shard: The shard (its CMF, walk type and form cache).
    :param shard_encoding_str: The shard's encoding string (part of the trajectory id).
    :param files: Row-file names of this run (with a base row).
    :param pool: The shard's eval pool (its workers hold the shard), or None (in this process).
    :return: ``(re-walked, raised)``.
    """
    from dreamer.utils.storage.trajectory_attributes import tier1_row_fresh_in_shard
    rows, based = _merged_rows(output_path)
    have = set(files)
    reused = {k for k in rows if _row_file_name(*k) not in have}
    new = new_forms(output_path, reused)
    if not new:
        return 0, 0
    by_name = {getattr(c, "name", str(c)): c for c in constants}
    todo = [r for k, r in sorted(rows.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1])))
            if k in reused and k in based and k[1] in new and k[1] in by_name
            and r.get("identified") and r.get("delta") is not None and r.get("p_vector") and r.get("q_vector")
            and not r.get("original_start_point") and tier1_row_fresh_in_shard(r, shard)]
    if not todo:
        return 0, 0
    shard_name = os.path.basename(output_path)
    Logger(f"Shard consolidation {shard_name}: {sum(len(f) for f in new.values())} new forms; re-walking "
           f"{len(todo)} reused rows", Logger.Levels.info).log()
    tasks = [(None if pool is not None else shard, r, by_name[r["constant"]], shard_encoding_str) for r in todo]
    results = list(pool.imap(_rewalk_row, tasks)) if pool is not None else [_rewalk_row(t) for t in tasks]
    lines = []
    for r, res in zip(todo, results):
        if "error" in res:
            Logger(f"Shard consolidation {shard_name}: re-walk of {r['trajectory_id']} failed ({res['error']})",
                   Logger.Levels.warning).log()
        elif res["identified"] and res["delta"] > float(r["delta"]) + MIN_DELTA_GAIN:
            line = json.loads(res["line"])
            line["consolidation_rewalk"] = (f"re-walked at the shard's consolidation (a new shard form); "
                                            f"stored δ {float(r['delta']):.4f}")
            lines.append(json.dumps(line))
    if lines:
        from dreamer.utils.multi_processing import repair_trailing_fragment
        repair_trailing_fragment(output_path)              # not glued onto a torn last line (R102 #15)
        with open(output_path, "a") as fh:
            for line in lines:
                fh.write(line + "\n")
    return len(todo), len(lines)


def consolidate_shard(output_path: str, constants: Sequence, pool=None, *, shard=None,
                      shard_encoding_str: Optional[str] = None, rewalk_on_pool: bool = True) -> int:
    """
    Offer every identified row of the shard that has a base row in its JSONL the shard's best-δ forms (see the module
    docstring), append a patch line for every row whose δ improves, and remove the temporary folder.  Given the
    shard, rows reused from an earlier completed run are first re-walked when this run found a form none of them
    holds (:func:`_rewalk_reused_rows`).
    :param output_path: The shard's JSONL path.
    :param constants: The shard's constants (:class:`Constant`), to resolve the rows' constant names.
    :param pool: The searcher's process pool (anything with ``imap(fn, tasks)``: the per-shard eval pool or the
        stage pool); None runs the rows in this process.
    :param shard: The shard (None: no re-walk of reused rows).
    :param shard_encoding_str: The shard's encoding string (with *shard*).
    :param rewalk_on_pool: Re-walk on *pool* (an eval pool, whose workers hold the shard); False: in this process
        (a stage pool).
    :return: The number of rows changed.
    """
    folder = consolidation_dir(output_path)
    if not os.path.isdir(folder):
        return 0
    from dreamer.utils.stage_pool import TaskError
    changed = 0
    try:
        t0 = time.time()
        files = sorted(f for f in os.listdir(folder) if f.endswith(".pkl"))
        if files:                       # only rows with a base row: a dropped look-ahead walk left a file, no row
            based = _base_row_files(output_path) if os.path.exists(output_path) else set()
            files = [f for f in files if f in based]
        rewalked = raised = 0
        if shard is not None and files:   # rows of a completed earlier run: re-walk them when a form is new
            rewalked, raised = _rewalk_reused_rows(output_path, constants, shard, shard_encoding_str, files,
                                                   pool if rewalk_on_pool else None)
            if rewalked:
                based = _base_row_files(output_path)
                files = sorted(f for f in os.listdir(folder) if f.endswith(".pkl") and f in based)
        forms = shard_forms(output_path) if files and os.path.exists(output_path) else {}
        table = {}
        for c in constants:
            name = getattr(c, "name", str(c))
            if len(forms.get(name, ())) > 1:               # one form only: every row already holds it
                table[name] = (forms[name], c.value_sympy if hasattr(c, "value_sympy") else c)
        if not table:
            return 0
        from dreamer.utils import monitoring
        shard_name = os.path.basename(output_path)
        n_forms = sum(len(f) for f, _ in table.values())
        Logger(f"Shard consolidation {shard_name}: {len(files)} rows ({rewalked} reused rows re-walked, "
               f"{raised} raised by the re-walk), {n_forms} forms offered", Logger.Levels.info).log()
        stored = {f"{_safe(t)}__{_safe(c)}.pkl": v for (t, c), v in _stored_rows(output_path).items()}
        tasks = ((os.path.join(folder, f), table, stored.get(f)) for f in files)
        patches, errors = [], 0
        # a run-monitor task: one step per finished row
        with monitoring.shard(shard_name[:-len(".jsonl")] if shard_name.endswith(".jsonl") else shard_name,
                              total=len(files), label="consolidation") as node:
            node.metric(rows=len(files), forms=n_forms, changed=0, failed=0, rewalked=rewalked)
            results = pool.imap(_consolidate_row, tasks) if pool is not None else map(_consolidate_row, tasks)
            for res in results:
                if isinstance(res, TaskError):
                    errors += 1
                    Logger(f"Shard consolidation {shard_name}: row {res.key} skipped ({res.message})",
                           Logger.Levels.warning).log()
                elif res is not None:
                    patches.append(res)
                node.advance(1)
                node.metric(changed=len(patches), failed=errors)
        if patches:
            patches.sort(key=lambda r: (r["trajectory_id"], r["constant"]))     # same file for any pool order
            from dreamer.utils.multi_processing import repair_trailing_fragment
            repair_trailing_fragment(output_path)          # not glued onto a torn last line (R102 #15)
            with open(output_path, "a") as fh:
                for patch in patches:
                    fh.write(json.dumps(patch) + "\n")
        changed = len(patches)
        Logger(f"Shard consolidation {shard_name}: {changed} rows changed, {errors} failed, {rewalked} reused rows "
               f"re-walked ({raised} raised), {time.time() - t0:.1f} s", Logger.Levels.info).log()
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return changed
