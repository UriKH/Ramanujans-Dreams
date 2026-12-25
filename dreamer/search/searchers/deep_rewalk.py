"""
End-of-shard deep re-walk of the finalists (ledger R96; ``search.DEEP_REWALK``, OFF by default).

Why: the shard best is picked by one δ read at the search depth (≈1000), and a single read is noisy (±0.002 with depth,
R92), so the pick is biased high (the winner's curse) and sometimes the wrong ray. Walking the few finalists deeper
with their stored form costs little — no LLL, only the walk — and the mean δ over several depths is a much steadier
score: in the prototype the summed gap to the deep best fell from 0.00384 to 0.00115 (56 kite shards) and from 0.00490
to 0.00092 (8 small-CMF shards), and the reported-δ bias from +0.0007 to +0.0002 (kite).
(``context/investigations/search_speed/r96_deep_rewalk/``.)

How (per shard and constant, after the micro-climb and the consolidation pass; :func:`deep_rewalk_shard`):

* **finalists** — the top ``DEEP_REWALK_FINALISTS`` identified rows by search δ; rows with the same form and the same
  δ (to ``DEEP_REWALK_DUPLICATE_TOL``) count once, keeping the shortest direction (:func:`select_finalists`);
* **gate** — skipped unless at least 2 finalists are within ``DEEP_REWALK_GATE_BAND`` of the best (:func:`passes_gate`);
* **budget** — ``DEEP_REWALK_SHARD_BUDGET`` × the shard's own search time (wall time from the shard's start to the end
  of consolidation), within the whole-run cap ``DEEP_REWALK_RUN_BUDGET`` (:func:`shard_allowance`,
  :func:`run_totals`). The finalists run in parallel on the shard's eval pool, so each gets the budget divided by the
  number of waves ``⌈K / workers⌉``. Before any walk, the first depth's cost is estimated from the shard's mean walk
  (search time × workers / walks); a shard whose budget cannot pay it is skipped;
* **walk** — per finalist a handler seeded with the stored row (``seed_tier1``: form known, no LLL); δ depth by depth
  through ``DEEP_REWALK_DEPTHS``, each depth continuing the previous one's walk. The next depth's cost is predicted
  from the ray's own measured cost so far (cumulative cost ∝ depth^α, ``DEEP_REWALK_COST_EXPONENT``); a depth that
  would pass the ray's budget is not walked, and a measured overrun stops the ray (hard stop) (:func:`walk_ladder`);
* **choice** — the finalist with the highest mean δ over the depths every walked finalist reached
  (:func:`choose_by_mean`); ties keep the search order.

Output: the search rows stay unchanged. Each walked finalist gets a patch line in the shard JSONL (readers merge by
(trajectory_id, constant), later lines win) adding ``deep_delta`` (the mean), ``deep_delta_depths`` and
``deep_delta_values`` (the common depths and its δ there), ``deep_delta_ladder`` (every depth it walked) and
``deep_rewalk_pick`` (True for the chosen one only). The shard's budget record goes to
``EXPORT_SEARCH_RESULTS/deep_rewalk/<shard>.json`` (run id, search and used seconds, the decisions); the run cap and
the summary's "Deep re-walk" section read it. A ``deep_rewalk`` event per (shard, constant) says what was re-walked
or skipped (``reason``) and the budget used; a re-walked one also goes to the run monitor's "deep δ" board.

Headline (user 2026-12-24, "should the run's headline 'Best δ' show the deep re-walk's pick?": "yes"; on ranking
only among deep picks: "I agree"): with the step on, the run's headline best δ — the System's "Best δ" log line,
``summary.md``'s tables and "Overall best" block — is ranked only among the shards' picks (:func:`deep_pick`: the
record's pick, its row's mean deep δ), with the pick's shard's search best next to it; shards without a pick are
listed apart as "not deep-checked" (:func:`run_headline`, :func:`format_headline_log`). No pick: as without the step.

State across attempts (audit finding 7): finalists come from fresh rows only (``fresh_rows``: no stale row, no
orphan patch line without a base row); the shard's search time is the longest recorded for it (a resume is mostly
cached, ≈ 0 s); an earlier ``rewalked`` decision of the same settings and the same finalists is kept (no shallower
re-walk); earlier picks that are not the current pick get ``deep_rewalk_pick: False``. Each deep patch carries
``deep_run_id`` (``system.RUN_ID``) and ``deep_base`` (:func:`deep_stamp`: the row's fingerprint, δ and form when it
was walked). Readers use a row's deep fields only when ``deep_base`` still matches the row (:func:`deep_fields_valid`:
a later Tier-1 recompute or form patch invalidates them) and only from this run's record and patches (records of
another run or attempt are never mixed in). Both are needed: the stamp ties the fields to the measured row, the run
id ties the decision to this run (a stamp alone cannot tell an old run's decision on an unchanged row).

With the setting OFF nothing is read, walked or written. With it ON the rows' deep fields depend on timing (how deep
the budget reached), unlike the search rows.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from dreamer.configs import config
from dreamer.utils.logger import Logger

#: Sub-folder of ``EXPORT_SEARCH_RESULTS`` holding one budget record per shard.
DEEP_REWALK_DIR = "deep_rewalk"


# --------------------------------------------------------------------------------------------- settings / start


def start_deep_rewalk() -> float:
    """
    Called by a searcher at the start of a shard: checks the deep re-walk settings (fail fast, before the search)
    and returns the shard's start time.
    :raises ValueError: For a bad ``DEEP_REWALK*`` setting (:func:`~dreamer.configs.search.validate_deep_rewalk`).
    :return: ``time.monotonic()``.
    """
    from dreamer.configs.search import validate_deep_rewalk
    validate_deep_rewalk(config.search)
    return time.monotonic()


# --------------------------------------------------------------------------------------------- finalists and gate


def _canon_form(row: dict) -> Optional[tuple]:
    """
    The row's form ``(p, q)`` as exact strings with the sign fixed (``(p, q)`` and ``(-p, -q)`` are one form).
    :param row: A stored row.
    :return: The canonical form, or None when it has no p/q vectors.
    """
    p, q = row.get("p_vector"), row.get("q_vector")
    if not p or not q:
        return None
    import sympy as sp
    pv, qv = [sp.sympify(x) for x in p], [sp.sympify(x) for x in q]
    first = next((x for x in qv + pv if x != 0), 1)
    sign = 1 if first > 0 else -1
    return tuple(str(sign * x) for x in pv), tuple(str(sign * x) for x in qv)


def _direction_l2(row: dict) -> float:
    """
    Euclidean length of the row's stored direction (``inf`` when missing or not numeric).
    :param row: A stored row.
    :return: The length.
    """
    try:
        v = [float(x) for x in row.get("direction") or ()]
    except (TypeError, ValueError):
        return math.inf
    return math.sqrt(sum(x * x for x in v)) if v else math.inf


def select_finalists(seen: Mapping[str, Mapping[str, dict]], constant_name: str, k: int,
                     duplicate_tol: float) -> List[dict]:
    """
    The shard's top *k* distinct finalists for one constant.
    Candidates are identified rows with a finite δ and a form; ranked by δ (high first), then shorter direction, then
    trajectory id. A row with the same form as an already kept finalist and a δ within *duplicate_tol* of it is a
    copy (e.g. a permutation-symmetric ray) and takes no slot.
    :param seen: ``{trajectory_id: {constant: row}}`` (merged shard rows).
    :param constant_name: The constant.
    :param k: Number of finalists.
    :param duplicate_tol: δ tolerance of a copy.
    :return: Up to *k* rows, best first.
    """
    cands = []
    for by_const in seen.values():
        row = by_const.get(constant_name)
        if row is None or not row.get("identified"):
            continue
        delta = row.get("delta")
        if not isinstance(delta, (int, float)) or isinstance(delta, bool) or not math.isfinite(delta):
            continue
        form = _canon_form(row)
        if form is None:
            continue
        cands.append((float(delta), _direction_l2(row), str(row.get("trajectory_id", "")), form, row))
    cands.sort(key=lambda c: (-c[0], c[1], c[2]))
    kept: List[tuple] = []
    for delta, _, _, form, row in cands:
        if any(form == f and abs(delta - d) <= duplicate_tol for d, f, _ in kept):
            continue
        kept.append((delta, form, row))
        if len(kept) >= k:
            break
    return [row for _, _, row in kept]


def passes_gate(deltas: Sequence[float], band: float) -> bool:
    """
    The gate: re-walk only when the winner is not clear.
    :param deltas: The finalists' search δ, best first.
    :param band: ``DEEP_REWALK_GATE_BAND``.
    :return: True when at least 2 finalists are within *band* of the best (inclusive, with float slack).
    """
    if len(deltas) < 2:
        return False
    best = deltas[0]
    return sum(1 for d in deltas if d >= best - band - 1e-12) >= 2


# --------------------------------------------------------------------------------------------- budget


def shard_allowance(search_s: float, *, shard_share: float, run_share: float, run_search_s: float,
                    run_used_s: float) -> float:
    """
    The shard's deep re-walk budget in seconds.
    :param search_s: The shard's search time.
    :param shard_share: ``DEEP_REWALK_SHARD_BUDGET``.
    :param run_share: ``DEEP_REWALK_RUN_BUDGET``.
    :param run_search_s: Search time of the run's other shards done so far.
    :param run_used_s: Re-walk time those shards used.
    :return: ``min(shard_share·S, run_share·(S_run + S) − U_run)``, never negative.
    """
    allowed = min(shard_share * search_s, run_share * (run_search_s + search_s) - run_used_s)
    return max(0.0, allowed)


def run_totals(results_dir: str, run_id: Optional[str], exclude_shard: Optional[str] = None) -> Tuple[float, float]:
    """
    Summed search and re-walk seconds of the run's other shards, from their budget records. Concurrent shards may
    not see each other's records yet; the cap then allows at most one shard's share more.
    :param results_dir: ``EXPORT_SEARCH_RESULTS``.
    :param run_id: ``system.RUN_ID`` (records of other runs are ignored).
    :param exclude_shard: The current shard (its old record, of a re-run, is ignored).
    :return: ``(search_seconds, used_seconds)``.
    """
    folder = os.path.join(results_dir, DEEP_REWALK_DIR)
    search = used = 0.0
    if not os.path.isdir(folder):
        return 0.0, 0.0
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json") or name[:-len(".json")] == exclude_shard:
            continue
        try:
            with open(os.path.join(folder, name)) as fh:
                rec = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue                                  # a torn record of a killed process
        if not isinstance(rec, dict) or rec.get("run_id") != run_id:
            continue
        search += float(rec.get("search_seconds") or 0.0)
        used += float(rec.get("used_seconds") or 0.0)
    return search, used


def walk_ladder(step: Callable[[int], Optional[float]], depths: Sequence[int], cap_s: float, alpha: float,
                clock: Callable[[], float] = time.perf_counter, spent: float = 0.0) -> dict:
    """
    Walk one finalist depth by depth within its budget.
    Before each depth after the first, its cost is predicted from the ray's measured walk time so far ``t`` at the
    previous depth ``d``: ``t·((D/d)^α − 1)`` (cumulative cost ∝ depth^α); a depth that would pass *cap_s* is not
    walked (``budget``). After each depth, a measured total past *cap_s* stops the ray (``hard_stop``): one walk
    cannot be interrupted, so a mispredicted depth (up to 3.7× in the prototype) is finished, but nothing follows.
    :param step: ``step(depth) -> δ`` (None or non-finite: the depth failed and the ladder ends, ``failed``).
    :param depths: Ascending depths.
    :param cap_s: The ray's budget in seconds.
    :param alpha: ``DEEP_REWALK_COST_EXPONENT``.
    :param clock: Time source (seconds).
    :param spent: Seconds already used by this ray (its trajectory-matrix build).
    :return: ``{"ladder": [(depth, δ), ...], "used_s", "walk_s", "stop"}``; ``stop`` is ``complete``, ``budget``,
        ``hard_stop`` or ``failed``.
    """
    ladder: List[Tuple[int, float]] = []
    walk_s, used = 0.0, float(spent)
    if used > cap_s:
        return {"ladder": ladder, "used_s": used, "walk_s": walk_s, "stop": "hard_stop"}
    stop = "complete"
    for i, d in enumerate(depths):
        if i > 0:
            predicted = walk_s * ((d / depths[i - 1]) ** alpha - 1.0)
            if used + predicted > cap_s:
                stop = "budget"
                break
        a = clock()
        value = step(d)
        b = clock()
        walk_s += b - a
        used += b - a
        if value is None or not math.isfinite(value):
            stop = "failed"
            break
        ladder.append((int(d), float(value)))
        if used > cap_s and i < len(depths) - 1:
            stop = "hard_stop"
            break
    return {"ladder": ladder, "used_s": used, "walk_s": walk_s, "stop": stop}


def choose_by_mean(results: Sequence[dict]) -> Tuple[Optional[int], List[int], List[Optional[float]]]:
    """
    The choice: highest mean δ over the depths every walked finalist reached (the depths form a common prefix of the
    same ladder); ties keep the first (search order). Finalists that walked no depth take no part.
    :param results: Per finalist (search order) a :func:`walk_ladder` result.
    :return: ``(pick, common_depths, means)``; ``pick`` is None when fewer than 2 finalists walked a depth; ``means``
        has None for finalists that take no part.
    """
    walked = [i for i, r in enumerate(results) if r.get("ladder")]
    means: List[Optional[float]] = [None] * len(results)
    if len(walked) < 2:
        return None, [], means
    common = set(d for d, _ in results[walked[0]]["ladder"])
    for i in walked[1:]:
        common &= set(d for d, _ in results[i]["ladder"])
    depths = sorted(common)
    if not depths:
        return None, [], means
    for i in walked:
        vals = dict(results[i]["ladder"])
        means[i] = sum(vals[d] for d in depths) / len(depths)
    pick = max(walked, key=lambda i: (means[i], -i))
    return pick, depths, means


# --------------------------------------------------------------------------------------------- one ray (pool task)


def _rewalk_ray(task) -> dict:
    """
    Pool task: walk one finalist deeper with its stored form (see :func:`walk_ladder`).
    Runs in a worker of the shard's eval pool (the shard comes from the worker's state) or in this process (the
    task carries the shard). mp.dps is restored.
    :param task: ``(shard or None, row, constant value, depths, cap_s, alpha)``.
    :return: The :func:`walk_ladder` result plus ``trajectory_id`` and ``build_s``, or ``{"error": ...}``.
    """
    import mpmath
    shard, row, value, depths, cap_s, alpha = task
    dps = mpmath.mp.dps
    h = None
    t0 = time.perf_counter()
    try:
        if shard is None:
            from dreamer.search.methods.flatland.parallel_eval_worker import _POOL_STATE
            shard = _POOL_STATE["shard"]
        import sympy as sp
        from dreamer.utils.storage.handler_reconstruction import reconstruct_positions
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
        start, direction = reconstruct_positions(shard.cmf, row)
        h = TrajectoryAttributesHandler.from_cmf(shard.cmf, direction, start, constant=value,
                                                 walk_depth=int(row.get("walk_depth") or depths[0]),
                                                 searchable=shard)
        if row.get("walk_type") is not None and h.walk_type() != int(row["walk_type"]):
            return {"trajectory_id": row.get("trajectory_id"),
                    "error": f"walk type {h.walk_type()} differs from the row's {row['walk_type']}"}
        h.seed_tier1({"delta": row.get("delta"), "identified": True,
                      "p_vector": [sp.sympify(x) for x in row["p_vector"]],
                      "q_vector": [sp.sympify(x) for x in row["q_vector"]],
                      "projection_column": row.get("projection_column")})
        build_s = time.perf_counter() - t0
        prev = [None]

        def step(d):
            """δ at depth *d*, continuing the walk of the previous depth."""
            vals = h.delta_sequence([d, d] if prev[0] is None else [prev[0], d])
            prev[0] = d
            if len(vals) != 2:
                return None
            v = vals[-1]
            return float(v) if isinstance(v, (int, float)) else None

        out = walk_ladder(step, list(depths), cap_s, alpha, spent=build_s)
        out.update(trajectory_id=row.get("trajectory_id"), build_s=build_s)
        return out
    except Exception as exc:                          # one bad ray must not stop the shard
        return {"trajectory_id": row.get("trajectory_id"), "error": f"{type(exc).__name__}: {exc}"[:300]}
    finally:
        if h is not None:
            try:
                h.release_walks()
            except Exception:                         # noqa: BLE001 — cleanup only
                pass
        mpmath.mp.dps = dps


def _pool_workers(pool) -> int:
    """
    Number of workers of the eval pool (1 without a pool).
    :param pool: The pool or None.
    :return: The worker count.
    """
    if pool is None:
        return 1
    n = getattr(pool, "_processes", None)
    return max(1, int(n)) if isinstance(n, int) else 1


# --------------------------------------------------------------------------------------------- one shard


def _rewalk_constant(shard, const, seen: dict, budget_s: float, search_s: float, pool,
                     finalists: Optional[List[dict]] = None) -> dict:
    """
    The deep re-walk of one constant of a shard (finalists, gate, first-depth estimate, walks, choice).
    :param shard: The shard.
    :param const: The :class:`Constant`.
    :param seen: The shard's merged fresh rows.
    :param budget_s: Seconds this constant may use.
    :param search_s: The shard's search time.
    :param pool: The shard's eval pool, or None (walks in this process).
    :param finalists: The finalists, when already chosen (:func:`select_finalists` on *seen*).
    :return: The decision: ``status`` (rewalked / skipped), ``reason``, ``finalists`` (per finalist: trajectory id,
        search δ, deep mean δ, depths walked, stop), ``pick``, ``search_best``, ``changed``, ``depths``,
        ``used_s``; plus ``patches`` (the rows' deep fields) when re-walked.
    """
    cfg = config.search
    name = getattr(const, "name", str(const))
    if finalists is None:
        finalists = select_finalists(seen, name, cfg.DEEP_REWALK_FINALISTS, cfg.DEEP_REWALK_DUPLICATE_TOL)
    info = {"constant": name, "finalists": [{"trajectory_id": r.get("trajectory_id"), "search_delta": r["delta"]}
                                            for r in finalists],
            "search_best": finalists[0].get("trajectory_id") if finalists else None,
            "pick": None, "changed": False, "depths": [], "used_s": 0.0, "budget_s": budget_s}
    if len(finalists) < 2:
        return dict(info, status="skipped", reason="too_few_finalists")
    if not passes_gate([r["delta"] for r in finalists], cfg.DEEP_REWALK_GATE_BAND):
        return dict(info, status="skipped", reason="clear_winner")
    workers = _pool_workers(pool)
    waves = math.ceil(len(finalists) / workers)
    n_walks = max(1, sum(1 for by_const in seen.values() if name in by_const))
    first_estimate = waves * search_s * workers / n_walks
    info["first_depth_estimate_s"] = first_estimate
    if first_estimate > budget_s:
        return dict(info, status="skipped", reason="budget")
    cap_s = budget_s / waves
    value = const.value_sympy if hasattr(const, "value_sympy") else const
    depths, alpha = tuple(cfg.DEEP_REWALK_DEPTHS), cfg.DEEP_REWALK_COST_EXPONENT
    tasks = [(None if pool is not None else shard, r, value, depths, cap_s, alpha) for r in finalists]
    t0 = time.monotonic()
    raw = list(pool.imap(_rewalk_ray, tasks)) if pool is not None else [_rewalk_ray(t) for t in tasks]
    used = time.monotonic() - t0
    results = [r if isinstance(r, dict) else {"error": f"worker result {type(r).__name__}"} for r in raw]
    for r in results:
        if r.get("error"):
            Logger(f"Deep re-walk: finalist {r.get('trajectory_id')} skipped ({r['error']})",
                   Logger.Levels.warning).log()
    pick, common, means = choose_by_mean([r if not r.get("error") else {} for r in results])
    info["used_s"] = used
    for f, r, m in zip(info["finalists"], results, means):
        f.update(deep_delta=m, depths_walked=[d for d, _ in r.get("ladder", ())], stop=r.get("stop", "error"))
    if pick is None:
        return dict(info, status="skipped", reason="too_few_walked")
    run_id = getattr(config.system, "RUN_ID", None)
    patches = []
    for i, (row, r, m) in enumerate(zip(finalists, results, means)):
        if m is None:
            continue
        ladder = dict(r["ladder"])
        patches.append({"trajectory_id": row["trajectory_id"], "constant": name, "deep_run_id": run_id,
                        "deep_base": deep_stamp(row), "deep_delta": m,
                        "deep_delta_depths": common, "deep_delta_values": [ladder[d] for d in common],
                        "deep_delta_ladder": [[d, v] for d, v in r["ladder"]], "deep_rewalk_pick": i == pick})
    return dict(info, status="rewalked", reason=None, pick=finalists[pick].get("trajectory_id"),
                changed=pick != 0, depths=common, patches=patches)


def deep_rewalk_shard(shard, identified_consts: Sequence, output_path: str, *, started: float,
                      pool=None) -> List[dict]:
    """
    The end-of-shard deep re-walk (see the module docstring). No-op unless ``search.DEEP_REWALK``. Call after the
    micro-climb and the consolidation pass, while the eval pool is alive.
    :param shard: The searched shard.
    :param identified_consts: The shard's constants (:class:`Constant`).
    :param output_path: The shard's JSONL (``EXPORT_SEARCH_RESULTS/<shard_id>.jsonl``).
    :param started: The shard's start (:func:`start_deep_rewalk`, ``time.monotonic``).
    :param pool: The shard's eval pool (its workers hold the shard), or None to walk in this process.
    :return: One decision per constant (see :func:`_rewalk_constant`, without the patches); ``[]`` when OFF.
    """
    cfg = config.search
    if not getattr(cfg, "DEEP_REWALK", False):
        return []
    from dreamer.configs.search import validate_deep_rewalk
    from dreamer.search.methods.flatland.evaluator import active_objective
    from dreamer.utils.multi_processing import SLIM_VALUE_CHARS, load_seen_trajectories
    from dreamer.utils.storage import trajectory_attributes as ta
    validate_deep_rewalk(cfg)
    results_dir = os.path.dirname(output_path) or "."
    shard_id = os.path.basename(output_path)
    shard_id = shard_id[:-len(".jsonl")] if shard_id.endswith(".jsonl") else shard_id
    # A resumed / retried shard is mostly cached, so this attempt's time is ≈ 0: the shard's search time is the
    # longest one recorded for it (audit finding 7).
    old = _read_record(results_dir, shard_id) or {}
    search_s = max(0.0, time.monotonic() - started, float(old.get("search_seconds") or 0.0))
    settings = _settings(cfg)
    previous = ({d.get("constant"): d for d in old.get("decisions") or ()}
                if old.get("settings") == settings else {})
    run_id = getattr(config.system, "RUN_ID", None)
    run_search, run_used = run_totals(results_dir, run_id, exclude_shard=shard_id)
    budget = shard_allowance(search_s, shard_share=cfg.DEEP_REWALK_SHARD_BUDGET,
                             run_share=cfg.DEEP_REWALK_RUN_BUDGET, run_search_s=run_search, run_used_s=run_used)
    run_bound = budget < cfg.DEEP_REWALK_SHARD_BUDGET * search_s
    objective = active_objective()
    seen_all = load_seen_trajectories(output_path, omit_values_over=SLIM_VALUE_CHARS) if objective == "delta" else {}
    # Finalists only from rows that hold now: no stale row, no orphan patch line without a base row (audit finding 7).
    seen = ta.fresh_rows(seen_all, shard) if seen_all else {}
    decisions, patches, used = [], [], 0.0
    from dreamer.utils import monitoring
    with monitoring.shard(shard_id, total=len(identified_consts), label="deep re-walk") as node:
        for const in identified_consts:
            left = max(0.0, budget - used)
            if objective != "delta":
                d = {"constant": getattr(const, "name", str(const)), "status": "skipped", "reason": "objective",
                     "finalists": [], "used_s": 0.0, "budget_s": left}
            else:
                name = getattr(const, "name", str(const))
                finalists = select_finalists(seen, name, cfg.DEEP_REWALK_FINALISTS, cfg.DEEP_REWALK_DUPLICATE_TOL)
                prev = previous.get(name)
                if _same_finalists(prev, finalists) and all(deep_fields_valid(r) for r in finalists
                                                            if r.get("deep_delta") is not None):
                    # a resume: keep the earlier (possibly deeper) result, now of this run
                    d = dict(prev, reused=True,
                             patches=[{"trajectory_id": r["trajectory_id"], "constant": name, "deep_run_id": run_id}
                                      for r in finalists if r.get("deep_delta") is not None])
                else:
                    d = _rewalk_constant(shard, const, seen, left, search_s, pool, finalists=finalists)
                    if d["status"] == "skipped" and d["reason"] == "budget" and run_bound:
                        d["reason"] = "run_cap"
                new = d.pop("patches", [])
                patches.extend(new)
                patches.extend(_clear_old_picks(seen_all, name, d.get("pick") if d["status"] == "rewalked" else None,
                                                {p["trajectory_id"] for p in new}))
            used += d["used_s"]
            decisions.append(d)
            _report(shard_id, d, search_s)
            node.advance(1)
    if patches:
        patches.sort(key=lambda p: (p["constant"], p["trajectory_id"]))
        from dreamer.utils.multi_processing import repair_trailing_fragment
        repair_trailing_fragment(output_path)          # not glued onto a torn last line (R102 #15)
        with open(output_path, "a") as fh:
            for p in patches:
                fh.write(json.dumps(p) + "\n")
    _write_record(results_dir, shard_id, {"run_id": run_id, "shard_id": shard_id, "search_seconds": search_s,
                                          "used_seconds": used, "budget_seconds": budget, "settings": settings,
                                          "decisions": decisions})
    return decisions


def _settings(cfg) -> dict:
    """
    The deep re-walk settings a decision depends on (except the budget's timing), JSON-normalised, for the record.
    :param cfg: ``config.search``.
    :return: ``{knob: value}``.
    """
    knobs = ("DEEP_REWALK_FINALISTS", "DEEP_REWALK_GATE_BAND", "DEEP_REWALK_DEPTHS", "DEEP_REWALK_SHARD_BUDGET",
             "DEEP_REWALK_RUN_BUDGET", "DEEP_REWALK_COST_EXPONENT", "DEEP_REWALK_DUPLICATE_TOL")
    return json.loads(json.dumps({k: getattr(cfg, k) for k in knobs}, default=str))


def _same_finalists(prev: Optional[dict], finalists: Sequence[dict]) -> bool:
    """
    Whether an earlier re-walked decision (same settings) covers the same finalists with the same search δ — a
    resumed shard, whose earlier result is kept instead of a shallower re-walk on a budget of ≈ 0.
    :param prev: The earlier decision of the constant, or None.
    :param finalists: The finalists now.
    :return: True when the earlier decision can be reused.
    """
    if not prev or prev.get("status") != "rewalked":
        return False
    then = [(f.get("trajectory_id"), f.get("search_delta")) for f in prev.get("finalists") or ()]
    return then == [(r.get("trajectory_id"), r.get("delta")) for r in finalists]


def _clear_old_picks(seen_all: Mapping[str, Mapping[str, dict]], constant: str, pick: Optional[str],
                     patched: Set[str]) -> List[dict]:
    """
    Patches setting ``deep_rewalk_pick`` False on every earlier pick of *constant* that is not the current pick and
    is not patched now, so at most one row carries True (audit finding 7).
    :param seen_all: The shard's merged rows (all, stale ones too).
    :param constant: The constant's name.
    :param pick: The current pick's trajectory id, or None.
    :param patched: Trajectory ids patched by this decision (their flag is already set).
    :return: The patches.
    """
    out = []
    for tid, by_const in seen_all.items():
        row = by_const.get(constant)
        if row is not None and row.get("deep_rewalk_pick") is True and tid != pick and tid not in patched:
            out.append({"trajectory_id": tid, "constant": constant, "deep_rewalk_pick": False})
    return out


def _report(shard_id: str, d: dict, search_s: float) -> None:
    """
    The ``deep_rewalk`` event of one (shard, constant) decision (run log + run-monitor event log).
    :param shard_id: The shard.
    :param d: The decision.
    :param search_s: The shard's search time.
    """
    share = d["used_s"] / search_s if search_s > 0 else 0.0
    if d["status"] == "rewalked":
        what = (f"re-walked {sum(1 for f in d['finalists'] if f.get('deep_delta') is not None)} finalist(s) to "
                f"depth {d['depths'][-1]}; pick {d['pick']}"
                + (f" (search best was {d['search_best']})" if d["changed"] else " (= search best)"))
    else:
        what = f"skipped ({d['reason']}, {len(d['finalists'])} distinct finalist(s))"
    Logger.event(
        "deep_rewalk",
        f"Deep re-walk: '{d['constant']}' on shard {shard_id} — {what}; used {d['used_s']:.1f} s of "
        f"{d['budget_s']:.1f} s budget ({100 * share:.2f} % of the shard's {search_s:.0f} s search).",
        Logger.Levels.info,
        shard=shard_id, constant=d["constant"], status=d["status"], reason=d.get("reason"),
        finalists=d["finalists"], pick=d.get("pick"), search_best=d.get("search_best"),
        changed=d.get("changed", False), depths=d.get("depths", []), budget_s=d["budget_s"], used_s=d["used_s"],
        search_s=search_s, share=share,
    )
    if d["status"] == "rewalked":
        picked = next((f for f in d["finalists"] if f.get("trajectory_id") == d.get("pick")), None)
        if picked is not None and picked.get("deep_delta") is not None and d["finalists"]:
            from dreamer.utils import monitoring
            monitoring.deep_pick_delta(picked["deep_delta"], shard_id.rsplit("__", 1)[0], shard_id, d["constant"],
                                       depths=list(d.get("depths") or ()),
                                       search_delta=d["finalists"][0]["search_delta"])


def _write_record(results_dir: str, shard_id: str, record: dict) -> str:
    """
    Write the shard's budget record atomically.
    :param results_dir: ``EXPORT_SEARCH_RESULTS``.
    :param shard_id: The shard.
    :param record: The record.
    :return: Its path.
    """
    folder = os.path.join(results_dir, DEEP_REWALK_DIR)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{shard_id}.json")
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(record, fh, default=str)
    os.replace(tmp, path)
    return path


# --------------------------------------------------------------------------------------------- headline best δ


def headline_active() -> bool:
    """
    Whether the run's headline "Best δ" uses the deep picks (user 2026-12-24: "yes"): ``search.DEEP_REWALK`` is on
    and the objective is δ (the re-walk skips other objectives). OFF: every headline is the search best, as before.
    :return: True when on.
    """
    return bool(getattr(config.search, "DEEP_REWALK", False)) and \
        getattr(config.system, "OPTIMIZATION_OBJECTIVE", "delta") == "delta"


def fmt_depths(depths: Sequence[int]) -> str:
    """
    :param depths: Ascending depths.
    :return: ``"1000…4000"`` (``"1000"`` for one depth).
    """
    return str(depths[0]) if len(depths) == 1 else f"{depths[0]}…{depths[-1]}"


def fmt_vector(v) -> str:
    """
    :param v: A stored p or q vector (ints or exact strings).
    :return: ``"[5, 6]"``.
    """
    return "[" + ", ".join(str(x) for x in (v or ())) + "]"


def _read_record(results_dir: str, shard_id: str) -> Optional[dict]:
    """
    :param results_dir: ``EXPORT_SEARCH_RESULTS``.
    :param shard_id: The shard.
    :return: The shard's budget record, or None when missing or torn.
    """
    try:
        with open(os.path.join(results_dir, DEEP_REWALK_DIR, f"{shard_id}.json")) as fh:
            rec = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
    return rec if isinstance(rec, dict) else None


def _finite(v) -> Optional[float]:
    """
    :param v: A value.
    :return: It as a finite float, or None.
    """
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def deep_stamp(row: Mapping) -> dict:
    """
    What a row's deep fields were measured on: its Tier-1 fingerprint, search δ and form (JSON-normalised). Written
    into each deep patch as ``deep_base``; a later recompute or form patch of the row changes it.
    :param row: A stored (merged) row.
    :return: ``{"config_fingerprint", "delta", "p_vector", "q_vector"}``.
    """
    keys = ("config_fingerprint", "delta", "p_vector", "q_vector")
    return json.loads(json.dumps({k: row.get(k) for k in keys}, default=str))


def deep_fields_valid(row: Mapping) -> bool:
    """
    Whether a row's deep fields (``deep_delta``, ``deep_rewalk_pick``, …) belong to the row as it is now: its
    ``deep_base`` equals :func:`deep_stamp` of the row. After a Tier-1 recompute (new fingerprint, δ) or a new form
    the deep fields are of another measurement and are ignored (audit finding 7).
    :param row: A stored (merged) row.
    :return: True when valid; False without deep fields or a stamp.
    """
    base = row.get("deep_base")
    return isinstance(base, dict) and base == deep_stamp(row)


def deep_pick(results_dir: str, shard_id: str, constant: str, seen: Mapping[str, Mapping[str, dict]],
              row_ok: Optional[Callable[[dict], bool]] = None) -> Optional[dict]:
    """
    The shard's deep re-walk pick for one constant, for the headline (none unless :func:`headline_active`).
    The pick is the ``pick`` of the shard's ``rewalked`` decision in its budget record, which must be of this run
    (``system.RUN_ID``); its merged row must carry ``deep_rewalk_pick`` True from that run (``deep_run_id``), have
    valid deep fields (:func:`deep_fields_valid`), be identified, pass *row_ok* and have a finite ``deep_delta``.
    :param results_dir: ``EXPORT_SEARCH_RESULTS``.
    :param shard_id: The shard.
    :param constant: The constant's name.
    :param seen: The shard's merged rows ``{trajectory_id: {constant: row}}``.
    :param row_ok: Optional row filter (e.g. Tier-1 freshness).
    :return: ``{"row", "deep_delta" (the mean), "depths", "values" (δ per depth; may be empty)}``, or None.
    """
    if not headline_active():
        return None
    rec = _read_record(results_dir, shard_id)
    if rec is None or rec.get("run_id") != getattr(config.system, "RUN_ID", None):
        return None
    d = next((d for d in rec.get("decisions") or () if d.get("constant") == constant
              and d.get("status") == "rewalked" and d.get("pick")), None)
    if d is None:
        return None
    row = (seen.get(d["pick"]) or {}).get(constant)
    if row is None or row.get("deep_rewalk_pick") is not True or not row.get("identified"):
        return None
    if row.get("deep_run_id") != rec.get("run_id") or not deep_fields_valid(row):
        return None
    if row_ok is not None and not row_ok(row):
        return None
    deep = _finite(row.get("deep_delta"))
    depths = [int(x) for x in (row.get("deep_delta_depths") or d.get("depths") or ())]
    if deep is None or not depths:
        return None
    values = [float(x) for x in (row.get("deep_delta_values") or ())]
    return {"row": row, "deep_delta": deep, "depths": depths, "values": values if len(values) == len(depths) else []}


def _search_best(seen: Mapping[str, Mapping[str, dict]], constant: str,
                 row_ok: Optional[Callable[[dict], bool]]) -> Optional[dict]:
    """
    :param seen: A shard's merged rows.
    :param constant: The constant's name.
    :param row_ok: Optional row filter.
    :return: The identified row with the highest finite search δ (first in file order on ties), or None.
    """
    best, best_d = None, None
    for by_const in seen.values():
        row = by_const.get(constant)
        if row is None or not row.get("identified") or (row_ok is not None and not row_ok(row)):
            continue
        d = _finite(row.get("delta"))
        if d is not None and (best_d is None or d > best_d):
            best, best_d = row, d
    return best


def run_headline(results_dir: str, shard_rows: Mapping[str, Mapping[str, Mapping[str, dict]]], constant: str,
                 row_ok: Optional[Callable[[str, dict], bool]] = None) -> Optional[dict]:
    """
    The run's headline best δ of one constant, ranked **only among the shards' deep picks** (:func:`deep_pick`) by
    their mean deep δ (ties: the first shard in sorted order). A shard without a pick is not ranked with them (a
    depth-1000 read is another kind of measurement): it is listed in ``unchecked`` with its search best (user
    2026-12-24: "I agree").
    :param results_dir: ``EXPORT_SEARCH_RESULTS``.
    :param shard_rows: ``{shard_id: merged rows}`` of the run's shards.
    :param constant: The constant's name.
    :param row_ok: Optional ``(shard_id, row) -> bool`` filter.
    :return: ``{"shard_id", "row", "delta", "deep" (the pick), "search_best": {"shard_id", "row", "delta"} (the
        pick's shard's search best), "unchecked": [{"shard_id", "row", "delta"}, ...] (best first)}``, or None when
        no shard has a deep pick (the caller then reports the search best, as without the step).
    """
    head, unchecked = None, []
    for sid in sorted(shard_rows):
        ok = None if row_ok is None else (lambda r, _s=sid: row_ok(_s, r))
        sb = _search_best(shard_rows[sid], constant, ok)
        dp = deep_pick(results_dir, sid, constant, shard_rows[sid], ok)
        if dp is None:
            if sb is not None:
                unchecked.append({"shard_id": sid, "row": sb, "delta": float(sb["delta"])})
            continue
        if head is None or dp["deep_delta"] > head["delta"]:
            head = {"shard_id": sid, "row": dp["row"], "delta": dp["deep_delta"], "deep": dp,
                    "search_best": None if sb is None else {"shard_id": sid, "row": sb, "delta": float(sb["delta"])}}
    if head is None:
        return None
    unchecked.sort(key=lambda u: -u["delta"])                 # stable: sorted shard order on ties
    head["unchecked"] = unchecked
    return head


#: Shards without a deep pick named in the log line (the rest are counted).
LOG_UNCHECKED_SHOWN = 5


def format_headline_log(constant: str, label: str, h: dict) -> str:
    """
    The run's "Best δ" log line of one constant from :func:`run_headline`: the deep pick (ray, form, depths, δ at
    the deepest depth), its shard's search best, and the shards not deep-checked (count, the best
    ``LOG_UNCHECKED_SHOWN`` with their search δ).
    :param constant: The constant's name.
    :param label: The objective's display label (``"δ"``).
    :param h: The headline.
    :return: The message.
    """
    row, dp = h["row"], h["deep"]
    lines = [f'Best {label} for "{constant}" is {h["delta"]:.6f} (deep re-walk pick: mean δ over depths '
             f'{fmt_depths(dp["depths"])})',
             f'* Trajectory id: {row["trajectory_id"]}',
             f'* Start:         {tuple(row.get("start_point") or ())}',
             f'* Direction:     {tuple(row.get("direction") or ())}']
    if row.get("p_vector") and row.get("q_vector"):
        lines.append(f'* Form:          p = {fmt_vector(row["p_vector"])}, q = {fmt_vector(row["q_vector"])}')
    if dp["values"]:
        lines.append(f'* δ at depth {dp["depths"][-1]}: {dp["values"][-1]:.6f}')
    sb = h.get("search_best")
    if sb is not None:
        lines.append(f'* Search best δ of its shard: {sb["delta"]:.6f} (trajectory {sb["row"]["trajectory_id"]}, '
                     f'at the search depth)')
    un = h.get("unchecked") or []
    if un:
        shown = ", ".join(f'{u["shard_id"]} {u["delta"]:.6f} (trajectory {u["row"]["trajectory_id"]})'
                          for u in un[:LOG_UNCHECKED_SHOWN])
        more = f", … {len(un) - LOG_UNCHECKED_SHOWN} more" if len(un) > LOG_UNCHECKED_SHOWN else ""
        lines.append(f'* Not deep-checked: {len(un)} shard(s), search δ: {shown}{more}')
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- summary


def render_deep_rewalk_section(search_results_root: str,
                               this_run_shards: Optional[Mapping[str, Set[str]]] = None) -> str:
    """
    The summary's "Deep re-walk of the finalists" section, from the shards' budget records of this run
    (``system.RUN_ID``; records of other runs are left out, audit D4).
    :param search_results_root: ``EXPORT_SEARCH_RESULTS``.
    :param this_run_shards: Optional ``{constant: {shard_id}}`` filter (see the summary).
    :return: Markdown, or ``""`` when no shard has a record.
    """
    folder = os.path.join(search_results_root, DEEP_REWALK_DIR)
    if not os.path.isdir(folder):
        return ""
    allowed = None if this_run_shards is None else {s for ids in this_run_shards.values() for s in ids}
    run_id = getattr(config.system, "RUN_ID", None)
    rows, search, used = [], 0.0, 0.0
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(folder, name)) as fh:
                rec = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue
        sid = rec.get("shard_id", name[:-len(".json")])
        if allowed is not None and sid not in allowed:
            continue
        if not isinstance(rec, dict) or rec.get("run_id") != run_id:
            continue                                  # another run's (or attempt's) decisions: not this run's
        search += float(rec.get("search_seconds") or 0.0)
        used += float(rec.get("used_seconds") or 0.0)
        for d in rec.get("decisions", ()):
            fins = d.get("finalists") or []
            best = fins[0]["search_delta"] if fins else None
            picked = next((f for f in fins if f.get("trajectory_id") == d.get("pick")), None)
            status = d.get("status", "") + (f" ({d['reason']})" if d.get("reason") else "")
            best_txt = "—" if best is None else f"{best:.4f}"
            pick_txt = "—" if picked is None else str(picked["trajectory_id"]).rsplit("__", 1)[-1]
            deep = None if picked is None else picked.get("deep_delta")
            deep_txt = "—" if deep is None else f"{deep:.4f}"
            depth_txt = (d.get("depths") or ["—"])[-1]
            changed_txt = "yes" if d.get("changed") else "no"
            rows.append(f"| `{sid}` | {d.get('constant')} | {status} | {best_txt} | {pick_txt} | {deep_txt} | "
                        f"{depth_txt} | {changed_txt} |")
    if not rows:
        return ""
    share = 100 * used / search if search > 0 else 0.0
    return "\n".join([
        "## Deep re-walk of the finalists (R96)", "",
        f"Re-walk time {used:.1f} s = {share:.2f} % of the shards' {search:.0f} s search. The deep pick is the "
        "finalist with the highest mean δ over the depths walked; the search rows are unchanged.", "",
        "| shard | constant | status | search best δ | deep pick | its mean deep δ | depth | changed |",
        "|---|---|---|---|---|---|---|---|",
        *rows, ""])
