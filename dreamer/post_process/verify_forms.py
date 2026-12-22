"""
Deep-walk self-check of identified forms (R36), run in the post-process stage, on by default
(``post_process.VERIFY_FORMS``).

For every distinct identified form of a shard (per constant) the trajectory with the best δ is walked again to
its δ depth ``d`` and to ``VERIFY_DEPTH_FACTOR`` × ``d``.  Two checks:

1. **Reproduced:** at ``d`` the form holds at least the digits the identification stored at its fit depth
   (``identify_digits``, ``d`` is deeper) minus ``VERIFY_MARGIN_DIGITS`` — catches a wrong or corrupted stored form
   and walk bugs.
2. **On its line:** a genuine form's correct digits grow along a line through the origin (``D(n) ≈ s·n + b``), so
   at ``k·d`` it must hold at least

    ρ·D(d) − (VERIFY_MARGIN_DIGITS + (ρ − 1)·log10 H),   ρ = ⌈k·d⌉ / d  (the depth actually walked)

digits, ``H`` its largest coefficient — the identification's held-out line rule extended to the deeper depth (the
constant offset ``b`` of a genuine form grows with its coefficient size, so the tolerance does too).  A form tuned
to the identification depths, or a bug anywhere before, misses its line.

A failure is reported (a ``form_verification_failed`` warning event) and recorded on the row
(``verified = False`` with the digits found and expected); no result is ever deleted.  Each checked row gets
``verified``, ``verify_depth``, ``verify_digits``, ``verify_digits_at_delta_depth``, ``verify_expected_digits``
and ``verify_delta`` (δ at the deep
depth).  A form already checked (a row of its group carries ``verified``) is not checked again.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import sympy as sp


def _canon(p, q) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """The form ``(p, q)`` up to a common sign (integers; stored rows may hold big integers as strings)."""
    p, q = tuple(int(x) for x in p), tuple(int(x) for x in q)
    s = 1 if next((x for x in q + p if x), 1) > 0 else -1
    return tuple(s * x for x in p), tuple(s * x for x in q)


def joint_forms_not_checked(merged: Dict[str, Dict[str, dict]]) -> set:
    """
    Distinct identified joint forms of one shard, which the self-check does not verify yet (R77; R78 is the check).
    :param merged: The shard's rows, ``{trajectory_id: {constant: row}}`` (merge-on-read).
    :return: Keys ``(constant, form)`` of the identified joint rows (``joint_forms`` set, no ``p_vector``/``q_vector``).
    """
    import json
    out = set()
    for by_const in merged.values():
        for rec in by_const.values():
            if rec.get("identified") and rec.get("joint_forms") and not rec.get("p_vector"):
                out.add((rec.get("constant"), json.dumps(rec["joint_forms"], sort_keys=True, default=str)))
    return out


def rows_to_verify(merged: Dict[str, Dict[str, dict]]) -> List[dict]:
    """
    The rows to check in one shard: for each (constant, form), the identified row with the best δ.
    :param merged: The shard's rows, ``{trajectory_id: {constant: row}}`` (merge-on-read).
    :return: One row per distinct (constant, form) not checked yet.
    """
    best: Dict[tuple, dict] = {}
    checked = set()
    for by_const in merged.values():
        for rec in by_const.values():
            if not rec.get("identified") or not rec.get("p_vector") or not rec.get("q_vector"):
                continue
            if rec.get("delta_depth") is None or rec.get("identify_digits") is None or rec.get("delta") is None:
                continue
            key = (rec.get("constant"), _canon(rec["p_vector"], rec["q_vector"]))
            if rec.get("verified") is not None:
                checked.add(key)
            if key not in best or float(rec["delta"]) > float(best[key]["delta"]):
                best[key] = rec
    return [rec for key, rec in best.items() if key not in checked]


def verify_row(handler, record: dict, constant: sp.Expr, factor: float, margin: float) -> dict:
    """
    Walk one identified row to ``factor`` × its δ depth and check its form against the digit line.
    :param handler: The row's trajectory (``TrajectoryAttributesHandler``), any walk depth.
    :param record: The stored row (form, δ depth, projection column).
    :param constant: The target constant (sympy).
    :param factor: ``k`` (> 1).
    :param margin: Digits a genuine form may miss beyond its coefficient-size offset.
    :return: The patch: ``verified`` and the numbers behind it.
    """
    from dreamer.utils.identification import pipeline as pl
    from dreamer.utils.identification.scoring import IntegerColumn

    d = int(record["delta_depth"])
    deep = int(math.ceil(factor * d))
    p, q = _canon(record["p_vector"], record["q_vector"])
    patch = {"trajectory_id": record["trajectory_id"], "constant": record["constant"], "verify_depth": deep}
    if record.get("projection_column") is not None:
        handler._projection_column = int(record["projection_column"])
    try:
        handler._raw_walks([d, deep])
        cols = {n: handler._effective_walk_values(n)[0] for n in (d, deep)}
    except Exception as e:  # noqa: BLE001 — a walk that fails is a failed check, reported
        cols, patch["verify_note"] = {}, f"walk failed: {type(e).__name__}: {e}"
    if cols.get(d) is None or cols.get(deep) is None:
        patch.update(verified=False, verify_digits=None, verify_expected_digits=None, verify_delta=None)
        patch.setdefault("verify_note", "walk failed")
        return patch
    at_d = pl.reported_score(IntegerColumn.from_rationals(cols[d]), (p, q), constant)
    at_deep = pl.reported_score(IntegerColumn.from_rationals(cols[deep]), (p, q), constant, with_delta=True)
    if at_d is None or at_deep is None:
        patch.update(verified=False, verify_digits=None, verify_expected_digits=None, verify_delta=None,
                     verify_note="q·v = 0")
        return patch
    height = max(abs(x) for x in p + q) or 1
    ratio = deep / d      # the depth actually walked (⌈k·d⌉), not the nominal k: no false part-step shortfall
    expected = ratio * at_d.digits - (margin + (ratio - 1) * math.log10(height))
    reproduced = at_d.digits >= float(record["identify_digits"]) - margin
    if not reproduced:
        patch["verify_note"] = (f"the form holds {at_d.digits:.1f} digits at the δ depth {d}, below the "
                                f"{float(record['identify_digits']):.1f} stored by the identification")
    patch.update(verified=bool(reproduced and at_deep.digits >= expected), verify_digits=float(at_deep.digits),
                 verify_digits_at_delta_depth=float(at_d.digits),
                 verify_expected_digits=float(expected),
                 verify_delta=None if at_deep.delta is None else float(at_deep.delta))
    return patch


def failure_message(record: dict, patch: dict) -> Optional[str]:
    """
    The warning text for a failed check, or None when the check passed.
    :param record: The checked row.
    :param patch: Its :func:`verify_row` patch.
    :return: The message, or None.
    """
    if patch.get("verified"):
        return None
    why = patch.get("verify_note") or (f"{patch['verify_digits']:.1f} correct digits at depth {patch['verify_depth']}, "
                                       f"expected at least {patch['verify_expected_digits']:.1f}")
    return (f"Form verification failed for trajectory {record['trajectory_id'][:8]}… ({record.get('constant')}): "
            f"{why}. The form may be tuned to the identification depths, or a bug produced it; the row is kept "
            f"(verified = False).")
