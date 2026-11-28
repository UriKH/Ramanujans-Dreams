"""
Shard consolidation pass: every identified trajectory of a shard is offered the shard's distinct forms after the
shard's search (ledger R2 (w), (y); user 2026-11-26).

Why: the shard cache hands the forms found so far to the next trajectory's search as starting candidates, so with
parallel workers a trajectory sees only the forms found before it.  A form found on one trajectory can be the better
choice on another — same convergence level, but its P, Q share a large common factor there (4F3(½) shard 4140: δ
−0.070 alone, +0.152 with a sibling's form whose P, Q share 10^877 at depth 1000) — and LLL, which minimises the
coefficients, does not find it on that trajectory.  The pass makes the result independent of the identification order.

How:

* a searcher calls :func:`start_consolidation` at the start of a shard (creates the folder);
* while searching, :func:`record_columns` writes, per identified (trajectory, constant) row, the integer walk columns
  the pipeline used (0.9N, 0.95N, N−1, N and the held-out depth), the settings and the eigen levels to a temporary
  file ``<shard>.jsonl.consolidate/<trajectory>__<constant>.pkl`` — nothing is kept in memory (user: "Use a
  temporary file so nothing is stored in memory"); one file per row, so parallel workers never share a file;
* after the shard's search, :func:`consolidate_shard` reads them one at a time and, when the shard holds more than
  one distinct form for a constant, offers all of them to every row through
  :func:`~dreamer.utils.identification.pipeline.rechoose`: a form enters only if it passes every check an LLL
  candidate passes on that row's own columns (structural, significance — which charges for the coefficient size —,
  required digits, convergence, held-out), then the same "level" choice decides.  A changed row gets a patch line
  appended to the shard JSONL (readers merge by (trajectory_id, constant), later lines win); the temporary folder is
  removed.

Cost: a few tens of KB per identified row on disk (two columns of thousands of digits per entry), a millisecond-scale
rescoring per (form, row), no walk and no LLL call.  Off with ``search.CONSOLIDATE_SHARD_FORMS = False``.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import shutil
from typing import Dict, List, Optional, Sequence

from dreamer.configs import config
from dreamer.utils.logger import Logger


def consolidation_dir(output_path: str) -> str:
    """:return: The temporary folder of a shard's JSONL file."""
    return output_path + ".consolidate"


def start_consolidation(output_path: str) -> None:
    """
    Mark a shard as consolidated: create its temporary folder (searchers call this at the start of a shard, when
    ``search.CONSOLIDATE_SHARD_FORMS`` is on).  :func:`record_columns` writes only into an existing folder, so rows
    built outside a shard search (tests, analysis, other callers of ``build_trajectory_dtos``) leave nothing that no
    pass would remove.  A leftover folder of an interrupted run is cleared first.
    :param output_path: The shard's JSONL path.
    """
    if not getattr(config.search, "CONSOLIDATE_SHARD_FORMS", False) or not output_path:
        return
    folder = consolidation_dir(output_path)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder, exist_ok=True)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))[:120]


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
    rec = {"trajectory_id": trajectory_id, "constant": constant_name, "fit_depth": N,
           "form": [[int(x) for x in r.form[0]], [int(x) for x in r.form[1]]], "delta": r.delta,
           "columns": cols, "settings": settings,
           "unit_levels": tuple(eig.unit_levels) if eig is not None else None}
    folder = consolidation_dir(output_path)
    if not os.path.isdir(folder):          # no shard search started the pass (see start_consolidation)
        return None
    path = os.path.join(folder, f"{_safe(trajectory_id)}__{_safe(constant_name)}.pkl")
    tmp = path + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rec, fh)
    os.replace(tmp, path)
    return path


def _canon(form) -> tuple:
    p, q = (tuple(int(x) for x in f) for f in form)
    s = 1 if next((x for x in q + p if x), 1) > 0 else -1
    return tuple(s * x for x in p), tuple(s * x for x in q)


def _load(path: str) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def consolidate_shard(output_path: str, constants: Sequence) -> int:
    """
    Offer every identified row of the shard the shard's distinct forms (see the module docstring), append a patch
    line for every row whose choice changes, and remove the temporary folder.
    :param output_path: The shard's JSONL path.
    :param constants: The shard's constants (:class:`Constant`), to resolve the rows' constant names.
    :return: The number of rows changed.
    """
    folder = consolidation_dir(output_path)
    if not os.path.isdir(folder):
        return 0
    from dreamer.utils.identification import pipeline as pl
    from dreamer.utils.identification.scoring import IntegerColumn
    from dreamer.utils.storage.trajectory_attributes import _pq_to_jsonsafe
    by_name = {getattr(c, "name", str(c)): c for c in constants}
    changed = 0
    try:
        files = sorted(f for f in os.listdir(folder) if f.endswith(".pkl"))
        # distinct forms per constant (only the forms are kept in memory)
        forms: Dict[str, List[tuple]] = {}
        for f in files:
            rec = _load(os.path.join(folder, f))
            fl = forms.setdefault(rec["constant"], [])
            cf = _canon(rec["form"])
            if cf not in fl:
                fl.append(cf)
        patches = []
        for f in files:
            rec = _load(os.path.join(folder, f))
            offered = sorted(forms.get(rec["constant"], []))
            const = by_name.get(rec["constant"])
            if len(offered) <= 1 or const is None:
                continue
            cols = {d: IntegerColumn(a=a, denominator=den) for d, (a, den) in rec["columns"].items()}
            eig = (pl.EigenInfo(top_tie=False, unit_levels=tuple(rec["unit_levels"]))
                   if rec.get("unit_levels") else None)
            value = const.value_sympy if hasattr(const, "value_sympy") else const
            r = pl.rechoose(cols, offered, value, rec["settings"], depth=rec["fit_depth"], eigen=eig)
            if r.reason != pl.Reason.IDENTIFIED or _canon(r.form) == _canon(rec["form"]):
                continue
            p, q = r.form
            patches.append({
                "trajectory_id": rec["trajectory_id"], "constant": rec["constant"], "identified": True,
                "delta": float(r.delta), "p_vector": [_pq_to_jsonsafe(x) for x in p],
                "q_vector": [_pq_to_jsonsafe(x) for x in q], "identify_digits": r.digits_fit,
                "identify_excess": r.excess, "identify_line_deficit": r.line_deficit,
                "identify_note": "consolidated: a form found on another trajectory of the shard "
                                 f"(own form δ {rec['delta']:.4f})"})
        if patches:
            with open(output_path, "a") as fh:
                for patch in patches:
                    fh.write(json.dumps(patch) + "\n")
        changed = len(patches)
        Logger(f"Shard consolidation {os.path.basename(output_path)}: {len(files)} rows, "
               f"{sum(len(v) for v in forms.values())} distinct forms, {changed} rows changed",
               Logger.Levels.debug).log()
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return changed
