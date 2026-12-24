"""
Universal discrete micro-hill-climb finalization for the search stage.

Every search method (Gradient Ascent, Hybrid SPSA, Simulated Annealing, Genetic,
Small Angle) writes its evaluated trajectories to a per-shard JSONL.  When
``search_config.ENABLE_MICRO_HILL_CLIMB`` is on (the default), each method's per-shard runner
calls :func:`finalize_best_trajectories` once the search has finished and the
JSONL is flushed.  This is a *method-agnostic assurance pass*: it picks the
best-δ trajectory of the shard for each identified constant — and any trajectory
tied with it (score ≥ best − ``MICRO_CLIMB_TIE_BAND``, default 0.01; R94) — and runs the orthogonal ±1 certificate +
angular-resolution-doubling endgame around each, so the reported maximum is a
genuine refined lattice local maximum rather than wherever the macro search
happened to stop.

The pass operates on the *recorded* best trajectories (read back from the flushed
JSONL, which stores each trajectory's ``direction``), maps each back to its
flatland integer vector via :meth:`FlatlandGeometry.to_flatland`, and writes any
refined trajectory it discovers to the same JSONL through its own ``worker_pool``.

The tie set is capped: only the top ``search_config.MICRO_CLIMB_MAX_TIES`` (default 50; 0 = all) distinct
tied rays are climbed, ranked by exact score, then shorter direction, then trajectory id (a total order, so the
capped set does not depend on the JSONL order).  A cut tie set is reported by a ``micro_climb_ties_capped``
event (run log + run-monitor event log): ties, kept, cut, the kept score range and the best score among the
cut ties, so the cap's effect can be watched per shard; nothing is emitted when nothing is cut.  On the kite run (Zeus
job 5031402) plateau shards had up to 1038 ties and 5–9 h micro-climbs, while the three large gains came from
tie sets of 1, 4 and 5.  There is deliberately no minimum-δ gate: every shard is still climbed.

Each climbed tie is refined by an **independent** micro-climb (its own
Phase-B exploration set) so the finalized result is *complete* — every tied
trajectory's basin is explored regardless of the order the ties are visited — and
*reproducible*: since each climb is deterministic and the climbs are order-
independent, the union of refined trajectories does not depend on the
(nondeterministic, parallel) JSONL append order.  A per-constant set of already-
climbed start rays merely avoids re-running an *identical* climb.

The ties are climbed **concurrently** via
:func:`~dreamer.search.methods.flatland.discrete_local_max.parallel_micro_climb`:
each round unions the candidate rays of *all* active climbs into one wide batch, so
the process pool stays saturated across ties (a shard with ``N`` tied bests would
otherwise dispatch ``N`` thin ``2·d_flat``-wide batches, idling most cores).  This
is a pure scheduling change — the per-climb result is identical to a sequential
``discrete_micro_climb`` per anchor — and the shared walk cache
(``seen_trajectories`` + ``handler_cache``) still walks each ray once.  Climbs
that reach the same ±1 local maximum share one Phase B (``merge_converged``,
same result; see :func:`parallel_micro_climb`).

With ``ENABLE_MICRO_HILL_CLIMB = False`` :func:`finalize_best_trajectories`
returns at once and the search output contains only the method's own rows.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Set, Tuple

from dreamer.search.methods.flatland.evaluator import EvalStats, log_eval_stats
from dreamer.configs import config
from dreamer.configs.search import validate_micro_climb_ties
from dreamer.utils.lru import make_handler_cache
from dreamer.search.methods.flatland.discrete_local_max import (
    evaluate_neighbours,
    parallel_micro_climb,
    primitive_ray_key,
)
from dreamer.search.methods.flatland.evaluator import active_objective
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.utils.storage.optimization_objectives import score_record
from dreamer.utils.constants.constant import Constant
from dreamer.utils.logger import Logger
from dreamer.utils import monitoring
from dreamer.utils.multi_processing import (
    sink_item_dto,
    SLIM_VALUE_CHARS,
    load_seen_trajectories,
    worker_pool,
    write_jsonl_line,
)
from dreamer.utils.storage.handler_reconstruction import reconstruct_positions
from dreamer.utils.storage.trajectory_attributes import tier1_row_fresh_in_shard

search_config = config.search

#: Minimum δ gain that counts as a strict improvement during finalization.  Tiny
#: (well below any real δ resolution) so the assurance pass captures any genuine
#: lattice improvement while ignoring floating-point noise.
_IMPROVE_EPS = 1e-9

#: Band of the tie set slightly below the best, so a ray exactly ``band`` below it is still a tie (float noise).
_BAND_EPS = 1e-12


def _tie_rule():
    """
    The tie rule in force, checked (``validate_micro_climb_ties``).

    :return: ``("band", width)`` when ``MICRO_CLIMB_TIE_BAND`` is a number, else ``("round", decimals)``.
    :raises ValueError: On a bad setting.
    """
    validate_micro_climb_ties(search_config)
    band = getattr(search_config, "MICRO_CLIMB_TIE_BAND", 0.01)
    if band is not None:
        return "band", float(band)
    return "round", int(getattr(search_config, "MICRO_CLIMB_TIE_DECIMALS", 2))


def _tie_rule_text() -> str:
    """
    The tie rule for the run log, e.g. ``"within 0.01 of"`` (band) or ``"within 2 dp of"`` (rounding).

    :return: The phrase that precedes "best <objective>=…".
    """
    kind, value = _tie_rule()
    return f"within {value:g} of" if kind == "band" else f"within {value} dp of"


def _is_tie(score: float, max_score: float, rule) -> bool:
    """
    Whether a score is tied with the best under ``rule`` (from :func:`_tie_rule`).

    :param score: A finite score.
    :param max_score: The best score.
    :param rule: ``("band", width)``: ``score >= max_score - width`` (inclusive); ``("round", d)``: the two round to
        the same ``d`` decimals.
    :return: True for a tie.
    """
    kind, value = rule
    if kind == "band":
        return score >= max_score - value - _BAND_EPS
    return round(score, value) == round(max_score, value)


def _best_records_for_constant(
    seen: dict, constant_name: str, objective_name: str,
    is_fresh: Optional[Callable[[dict], bool]] = None,
) -> Tuple[float, List[dict]]:
    """
    Best objective score and the records tied with it (:func:`_tie_rule`).

    Scans the flushed per-shard records for identified trajectories of
    *constant_name* with a finite **signed** objective score (oriented so larger
    is better — see
    :func:`dreamer.utils.storage.optimization_objectives.signed_score`), returning
    the maximum score and every record tied with it: score ≥ max − ``MICRO_CLIMB_TIE_BAND``
    (default 0.01), or, with the band set to None, the same rounding to
    ``MICRO_CLIMB_TIE_DECIMALS`` decimals (so a plurality of near-equal trajectories
    are all refined, not just one).  Ranking follows the active objective, but identification stays
    a hard prerequisite regardless of the objective.

    :param seen: ``{trajectory_id: {constant: record}}`` rows of the shard.
    :param constant_name: The constant.
    :param objective_name: The active objective.
    :param is_fresh: Optional ``row -> bool``: only rows that hold under the current Tier-1 settings qualify (a stale
        row's δ would set the band and take anchor slots; R92 item 9). ``None``: every row.
    :return: ``(max_score, best_records)``, the records ranked by :func:`_tie_rank_key` (best first);
        ``(-inf, [])`` when none qualify.
    """
    candidates: List[Tuple[float, dict]] = []
    for by_const in seen.values():           # seen: {trajectory_id: {constant: record}}
        rec = by_const.get(constant_name)
        if rec is None or (is_fresh is not None and not is_fresh(rec)):
            continue
        # Rank by the active objective via the shared record scorer; identification
        # stays a hard prerequisite (a record only qualifies when identified).
        scored = score_record(rec, objective_name)
        if scored is None:
            continue
        score, identified = scored
        if not identified or not math.isfinite(score):
            continue
        candidates.append((score, rec))

    if not candidates:
        return float("-inf"), []

    max_score = max(s for s, _ in candidates)
    rule = _tie_rule()
    tied = [(s, rec) for s, rec in candidates if _is_tie(s, max_score, rule)]
    # Deterministic rank (the JSONL append order depends on which pool task
    # finished first): see _tie_rank_key.  The tie cap keeps a prefix of it.
    norm = getattr(search_config, "SEARCH_TRAJ_NORM", "l2")
    tied.sort(key=lambda item: _tie_rank_key(item[0], item[1], norm))
    return max_score, [rec for _, rec in tied]


def _record_score(rec: dict, objective_name: str) -> float:
    """
    Signed objective score of a tied best record (``nan`` if it cannot be scored; tied records always can).

    :param rec: A trajectory record.
    :param objective_name: The active objective.
    :return: The score.
    """
    scored = score_record(rec, objective_name)
    return float(scored[0]) if scored is not None else float("nan")


def _report_cut_ties(
    shard_id: str, constant_name: str, objective_name: str, cap: int,
    kept_scores: List[float], cut_scores: List[float],
) -> None:
    """
    Report a tie set cut by ``MICRO_CLIMB_MAX_TIES`` as a ``micro_climb_ties_capped`` event (a run-log line
    and a run-monitor event), so the cap's effect is visible per shard and constant.

    :param shard_id: The shard.
    :param constant_name: The constant.
    :param objective_name: The active objective.
    :param cap: The cap in force.
    :param kept_scores: Scores of the climbed distinct tied rays, best first.
    :param cut_scores: Scores of the distinct tied rays past the cap, best first.
    """
    ties, kept, cut = len(kept_scores) + len(cut_scores), len(kept_scores), len(cut_scores)
    kept_best = kept_scores[0] if kept_scores else None
    kept_worst = kept_scores[-1] if kept_scores else None
    cut_best = cut_scores[0]
    kept_range = f"{kept_best:.6g}..{kept_worst:.6g}" if kept_scores else "none"
    Logger.event(
        "micro_climb_ties_capped",
        f"Micro-climb finalization: '{constant_name}' on shard {shard_id} — {ties} tied ray(s), climbing the top "
        f"{kept} ({objective_name} {kept_range}); {cut} dropped by MICRO_CLIMB_MAX_TIES={cap}, best cut "
        f"{objective_name}={cut_best:.6g} (ranked by exact {objective_name}, then shorter direction, then "
        f"trajectory id).",
        Logger.Levels.info,
        shard=shard_id, constant=constant_name, objective=objective_name, cap=cap,
        ties=ties, kept=kept, cut=cut, kept_best=kept_best, kept_worst=kept_worst, cut_best=cut_best,
    )


def _direction_length(rec: dict, norm: str) -> float:
    """
    Length of a record's stored (primitive, real-space) direction in the search norm.

    :param rec: A trajectory record with a ``direction`` list.
    :param norm: ``'l1'``, ``'l2'`` or ``'linf'`` (``SEARCH_TRAJ_NORM``); anything else is read as ``'l2'``,
        as :meth:`FlatlandGeometry.traj_norm` does.
    :return: The length; ``inf`` when the direction is missing or not numeric (such a row ranks last among equal
        scores).
    """
    try:
        v = [abs(float(x)) for x in rec.get("direction") or ()]
    except (TypeError, ValueError):
        return float("inf")
    if not v:
        return float("inf")
    if norm == "l1":
        return sum(v)
    if norm == "linf":
        return max(v)
    return math.sqrt(sum(x * x for x in v))


def _tie_rank_key(score: float, rec: dict, norm: str) -> Tuple[float, float, str]:
    """
    Sort key of a tied best record: higher exact score, then shorter direction, then trajectory id.

    The ties agree only up to the tie rule (:func:`_tie_rule`); the exact score is the natural first key.  Among equal scores the
    shorter direction goes first: its walk is the cheapest, and its Phase-B fan has the most doubling levels
    (``K = ⌈log2(max_norm / |ray|)⌉``), so it probes the widest range of angular resolutions around the peak.
    The trajectory id (a hash of the trajectory) makes the order total, so the capped set never depends on
    the JSONL order.

    :param score: The record's signed objective score.
    :param rec: The record.
    :param norm: Norm for the length (``SEARCH_TRAJ_NORM``).
    :return: ``(-score, length, trajectory_id)``.
    """
    return -score, _direction_length(rec, norm), str(rec.get("trajectory_id", ""))


def finalize_best_trajectories(
    *,
    shard,
    identified_consts: List[Constant],
    geom: FlatlandGeometry,
    start,
    eval_pool,
    cmf_id: str,
    shard_id: str,
    shard_encoding_str: str,
    output_path: str,
) -> None:
    """
    Run the micro-hill-climb assurance endgame on a shard's best trajectories; refined rows are appended to the
    shard's JSONL.

    No-op unless ``search_config.ENABLE_MICRO_HILL_CLIMB`` is set.  Per constant, the top
    ``search_config.MICRO_CLIMB_MAX_TIES`` distinct tied best rays are climbed.  Must be called
    *after* the search's own ``worker_pool`` has closed (so the JSONL is flushed)
    and while ``eval_pool`` / ``geom`` / ``start`` are still alive.

    :param shard: The searched shard (provides ``shard.cmf`` for direction rebuild).
    :param identified_consts: Constants searched on this shard.
    :param geom: Flatland geometry built once for the shard.
    :param start: Interior start ``Position`` for the shard.
    :param eval_pool: Persistent per-shard evaluation pool (or ``None``).
    :param cmf_id: Structural CMF id.
    :param shard_id: Structural shard id (names the JSONL).
    :param shard_encoding_str: ±1 encoding string for the shard.
    :param output_path: ``EXPORT_SEARCH_RESULTS/<shard_id>.jsonl`` to read + append.
    """
    cfg = search_config
    if not cfg.ENABLE_MICRO_HILL_CLIMB:
        return
    tie_text = _tie_rule_text()  # checks the tie settings before any row is read (fail fast)

    seen = load_seen_trajectories(output_path, omit_values_over=SLIM_VALUE_CHARS)
    if not seen:
        return

    max_norm = cfg.SEARCH_MAX_TRAJ_LEN
    traj_norm = cfg.SEARCH_TRAJ_NORM

    # Shared *walk* cache (built once, reused by every climb): a ray walked by one
    # climb is a cache hit for the next, so nothing is re-walked — but each climb
    # still explores independently (see below), so the result stays complete and
    # order-independent.
    handler_cache = make_handler_cache()
    objective_name = active_objective()

    with worker_pool(
        worker_fn=sink_item_dto,
        writer_fn=write_jsonl_line,
        output_path=output_path,
    ) as push:
        for const in identified_consts:
            max_delta, best_recs = _best_records_for_constant(
                seen, const.name, objective_name,
                is_fresh=lambda rec: tier1_row_fresh_in_shard(rec, shard),
            )
            if not best_recs:
                continue

            # Log the tie multiplicity: the finalization cost scales with the number
            # of trajectories tied (by the tie rule) with the best score, since each
            # is refined by its own micro-climb.  Recorded so a run can be sized /
            # optimised against the real tie count on production shards.
            Logger(
                f"Micro-climb finalization: '{const.name}' on shard {shard_id} — "
                f"{len(best_recs)} trajectory(ies) tied {tie_text} "
                f"best {objective_name}={max_delta:.6g}.",
                Logger.Levels.info,
            ).log()

            stats = EvalStats(seen, const.name)
            eval_ctx = dict(
                geom=geom,
                shard=shard,
                start=start,
                constant=const,
                cmf_id=cmf_id,
                shard_id=shard_id,
                shard_encoding_str=shard_encoding_str,
                sink=push,
                seen_trajectories=seen,
                handler_cache=handler_cache,
                stats=stats,
            )

            # Baseline walk-cache size for this constant, so the log below can report
            # how many *new* trajectories the finalization actually walks (the real
            # compute cost, distinct from the tie count and from cache-hit re-checks).
            walked_before = sum(1 for by_const in seen.values() if const.name in by_const)

            # Collect the distinct start rays of the tied best trajectories, best-ranked
            # first, keeping the top ``MICRO_CLIMB_MAX_TIES`` (0/None: all).  Dedup is
            # per-constant (the same ray identifies different constants differently, so
            # a ray climbed for one must still be climbed for another); a duplicate ray
            # takes no slot of the cap.  Rays past the cap are still rebuilt (cheap) only
            # to count them for the log.
            cap = getattr(cfg, "MICRO_CLIMB_MAX_TIES", 0) or 0
            climbed_centers: Set[Tuple[int, ...]] = set()
            anchor_zs: list = []
            kept_scores: List[float] = []
            cut_scores: List[float] = []
            for rec in best_recs:
                try:
                    _, direction = reconstruct_positions(shard.cmf, rec)
                except Exception as exc:  # malformed record — skip, don't abort.
                    Logger(
                        f"Micro-climb finalization could not rebuild a best "
                        f"trajectory on shard {shard_id} for '{const.name}': {exc}",
                        Logger.Levels.warning,
                    ).log()
                    continue

                z = geom.to_flatland(direction)
                if not geom.is_inside(z):
                    continue  # outside the cone after the round-trip — skip.

                key = primitive_ray_key(z, geom)
                if key in climbed_centers:
                    continue  # identical start ray already collected for this constant.
                climbed_centers.add(key)
                score = _record_score(rec, objective_name)
                if cap > 0 and len(anchor_zs) >= cap:
                    cut_scores.append(score)  # a distinct tied ray past the cap — not climbed.
                    continue
                anchor_zs.append(z)
                kept_scores.append(score)

            if cut_scores:
                _report_cut_ties(shard_id, const.name, objective_name, cap, kept_scores, cut_scores)

            # Anchor every start under the current config (batched cache hits), then
            # micro-climb all identified anchors *concurrently*: each tied trajectory's
            # basin is still explored fully (completeness) — the result is identical to
            # climbing them one by one — but every round unions all active climbs'
            # candidate rays into one wide batch so the process pool stays saturated
            # across ties instead of dispatching 2·d_flat neighbours at a time.
            anchor_scores = (
                evaluate_neighbours(anchor_zs, eval_ctx, eval_pool) if anchor_zs else []
            )
            anchors = [
                (z, score)
                for z, (score, identified) in zip(anchor_zs, anchor_scores)
                if identified and math.isfinite(score)
            ]
            climbed = len(anchors)
            if climbed == 0:
                log_eval_stats("Micro-climb", shard_id, const.name, stats)
                continue

            with monitoring.shard(shard_id, const, total=len(anchors), label="micro-climb"):
                refined = parallel_micro_climb(
                    anchors,
                    geom=geom, eval_ctx=eval_ctx, max_norm=max_norm,
                    traj_norm=traj_norm, improve_threshold=_IMPROVE_EPS, pool=eval_pool,
                    schedule=getattr(cfg, "MICRO_CLIMB_SCHEDULE", None),
                )
            improved_to = max([max_delta] + [d for _, d in refined])
            new_walks = sum(1 for by_const in seen.values() if const.name in by_const) - walked_before
            if improved_to > max_delta + _IMPROVE_EPS:
                Logger(
                    f"Micro-hill-climb finalization improved best {objective_name} for "
                    f"'{const.name}' on shard {shard_id}: "
                    f"{max_delta:.6g} -> {improved_to:.6g} "
                    f"({climbed} best trajectory(ies) refined, {new_walks} new trajectories walked).",
                    Logger.Levels.info,
                ).log()
            else:
                Logger(
                    f"Micro-hill-climb finalization confirmed best {objective_name} for "
                    f"'{const.name}' on shard {shard_id}: {objective_name}={max_delta:.6g} "
                    f"({climbed} tied trajectory(ies) certified, {new_walks} new trajectories walked).",
                    Logger.Levels.debug,
                ).log()
            log_eval_stats("Micro-climb", shard_id, const.name, stats)
