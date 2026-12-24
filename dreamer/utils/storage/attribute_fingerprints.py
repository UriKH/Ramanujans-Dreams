"""
Per-attribute validity fingerprints and the reuse policy.

Every stored trajectory attribute carries a short fingerprint describing **what
its value depends on**: the config knobs it reads, the per-trajectory walk depth
(when it uses it), the fingerprints of the attributes it is built from, and a
code ``version``.  A stored value is reused only while its fingerprint still
matches the current one, so a config change invalidates **exactly** the
attributes that depend on it — and, transitively, whatever is derived from
them — and nothing else.

Dependency graph
----------------
``ATTRIBUTE_META`` declares, per attribute:

* ``config`` — config knobs read by the attribute's own computation
  (``"<section>.<KNOB>"``), not counting what its dependencies read;
* ``deps`` — attributes (or the ``"tier1"`` core group) it is built from;
* ``uses_depth`` — whether it reads the trajectory's walk depth directly;
* ``version`` — bump when the formula changes in code.

The Tier-1 core (``delta``, ``identified``, ``p_vector``, ``q_vector``,
``projection_column``) is computed together and shares one fingerprint — the
``"tier1"`` group, stored in a row as ``config_fingerprint``.

The declarations are checked against the code by
``tests/test_attribute_fingerprints.py``: a static scan of
``TrajectoryAttributesHandler`` collects every knob (and walk-depth / walk-type
state) each registry attribute reads, transitively, and fails if one is not
covered by the attribute's declaration or its dependencies.  Attributes that are
not declared (e.g. registered at runtime) get a conservative fingerprint over
**every** search / identification / system knob, so they are never reused across a config change.

Rows identified deeper than the current settings (R85)
------------------------------------------------------
A Tier-1 row also stores ``tier1_depth``: the ``identification.DEPTH_LADDER``,
``REQUIRED_DIGITS`` and ``REQUIRED_DIGITS_AT`` it was identified with and a *base*
fingerprint of every other Tier-1 input (walk depth, walk type, other knobs incl.
``DELTA_DEPTH_FACTOR``, version — the run id under ``"recompute"``).  A row whose
``config_fingerprint`` differs is still fresh when its base equals the current
base and its depth knobs dominate the current ones (:func:`depth_dominates`): at
least as many rungs, each rung ≥ the current rung, ``REQUIRED_DIGITS`` ≥ the
current one, an identified row counted at the fit depth or both at the δ depth,
and — for an unidentified row, only with reason ``low precision identification``
— digits counted at least as deep and no stricter digit bar per counted step at
any rung (other unidentified reasons do not improve steadily with depth: strict).  User 2026-12-23: "REQUIRED_DIGITS
should not make rows invalidated if they were computed for a deeper depth than
what will be computed now: bigger delta = more accuracy."  Rows written before
this field existed carry only the hash and are compared strictly.

Reuse policy (``system.REUSE_POLICY``)
--------------------------------------
* ``"strict"`` (default) — reuse a stored value only when its fingerprint
  matches (for the Tier-1 core: or the row was identified deeper, see above);
* ``"keep"`` — reuse any stored value, ignoring fingerprints (fast exploratory
  reruns; values may be stale);
* ``"recompute"`` — ignore values from **earlier runs**.  Implemented by
  folding the run id (``system.RUN_ID``, set by ``System.run``) into every
  fingerprint: rows from previous runs mismatch everywhere, while rows written
  during this run (e.g. a trajectory an optimiser revisits) are reused as usual.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Tuple

from dreamer.configs import config

#: Name of the Tier-1 core group (its fingerprint is a row's ``config_fingerprint``).
TIER1 = "tier1"

#: Attributes computed together as the Tier-1 core (one shared fingerprint).
TIER1_ATTRIBUTES: Tuple[str, ...] = (
    "delta", "identified", "p_vector", "q_vector", "projection_column",
    # Joint targets: recognition of the frozen joint forms *is* identification.
    "joint_forms",
)

#: Tier-1 knobs a stored row may exceed and stay fresh (R85): a deeper ladder / more required digits give a δ read
#: deeper and a form held to more digits.  Every other Tier-1 input must be equal (the base fingerprint).
DEPTH_KNOBS: Tuple[str, ...] = ("identification.DEPTH_LADDER", "identification.REQUIRED_DIGITS",
                                "identification.REQUIRED_DIGITS_AT")

#: Knobs the code reads but which, as far as tested (empirically, e.g. parity runs), do not change any stored value.
#: Each entry needs a justification; the dependency test skips them.
EXEMPT_KNOBS: Dict[str, str] = {
    "identification.LLL_BACKEND": (
        "Implementation choice (R89): FLINT and fpylll reduce with the same LLL parameters (delta 0.99, eta 0.51) and "
        "both return an LLL-reduced basis of the same lattice; the parity runs (context/investigations/search_speed/"
        "r89_parity) found the same identifications and delta on the compared rows (empirical, not a proof: the "
        "bases differ in ~7% of reductions, and the knob's description says a form can change in rare cases), so "
        "rows of either backend are treated as valid. Declaring it would invalidate every stored Tier-1 row for a speed knob."),
}

#: Knobs the code reads, declared in their attribute's ``config`` (so the dependency test sees them), that are left
#: OUT of the hash: changing one does not recompute stored rows (user 2026-12-24, R95: "Do it only on a rerun. We don't
#: want to generally always recompute"). A new value applies to rows computed from now on; rows already stored keep
#: their value until an explicit rerun (``system.REUSE_POLICY = "recompute"``).  For knobs that can only improve a
#: stored result or leave it as it is (more candidates for the same checks), never for knobs that make a stored row
#: wrong.  Shared by every such knob (R95, R97).  Each entry needs a
#: justification.
KEEP_STORED_KNOBS: Dict[str, str] = {
    "identification.COMMON_FACTOR_SEARCH": (
        "R95: 'cells' only adds candidates (every one passes the same checks and level choice); a row stored without "
        "it is a valid identification, possibly with a worse delta, recomputed only on an explicit rerun."),
    "identification.COMMON_FACTOR_LADDER": (
        "R95: the cells' relation-weight ladder (cost only; measured: the same delta on every compared row)."),
    "identification.FORM_CHOICE_DELTA_WINDOW": (
        "R97: the best-delta choice across convergence levels and its tie window only choose among forms that pass the "
        "same checks; a row stored before R97 (fastest level's form) or with another window is a valid identification, "
        "possibly with a worse delta, recomputed only on an explicit rerun (user 2026-12-24, option (b))."),
}

#: Walk type is chosen from this knob when the handler is built (``__init__``),
#: unless the CMF sets its own ``use_inv_t`` (``dreamer.utils.walk_type``).  The
#: fingerprint functions take the trajectory's resolved ``walk_type`` and use it as
#: this knob's value, so a row whose CMF follows the global keeps the fingerprint
#: it always had, and a per-CMF override gets the fingerprint of that walk type.
WALK_TYPE_KNOB = "search.DEFAULT_USES_INV_T"


@dataclass(frozen=True)
class AttributeMeta:
    """
    Dependency declaration of one stored attribute (see module docstring).
    :ivar config: Config knobs (``"<section>.<KNOB>"``) read by the attribute's own computation.
    :ivar deps: Attributes (or ``"tier1"``) it is built from.
    :ivar uses_depth: Whether it reads the trajectory's walk depth directly.
    :ivar version: Code version; bump when the formula changes.
    """

    config: Tuple[str, ...] = ()
    deps: Tuple[str, ...] = ()
    uses_depth: bool = False
    version: int = 1


# v2 on main (2026-11-21, PR #23): walk-type-1 reciprocals at the working precision, not the worker's global mp.dps.
# v3 (R2 issue 5): pFq Poincaré eigenvalues from the exact polynomial (identification.eigen; certified roots, no
# global precision at all); the old coboundary limit was wrong on directions with a zero component (case A: moduli
# 0.355/0.045 instead of 8/27, 1/64).
# v4 (R55, 2026-12-06): Meijer-G Poincaré eigenvalues from the exact polynomial too (the default symbolic method gave
# zeros where every branch decays); other CMFs with step matrices > 6 get none unless EIGEN_DEFAULT_FOR_LARGE.
_SPECTRAL = AttributeMeta(config=(WALK_TYPE_KNOB, "identification.EIGEN_DEFAULT_FOR_LARGE"), version=4)
_RECURRENCE = AttributeMeta(config=(WALK_TYPE_KNOB,))

#: Declared dependencies of every built-in attribute (checked against the code).
ATTRIBUTE_META: Dict[str, AttributeMeta] = {
    # ----- Tier-1 core group -----
    TIER1: AttributeMeta(
        config=(
            WALK_TYPE_KNOB,
            "search.DEPTH_CONVERGENCE_THRESHOLD",
            "search.LIMIT_DIFF_ERROR_BOUND",
            "search.MIN_ESTIMATE_DENOMINATOR",
            "search.CACHE_ACCEPTANCE_THRESHOLD",
            "search.IDENTIFY_CHECK_THRESHOLD",
            "search.CONSTANT_NO_DIGITS_HIGH_RES",
            "search.CONSTANT_NO_DIGITS_LOW_RES",
            "search.MAX_CONSTANT_RESOLUTION",
            # LLL-only identification (added 2026-11-20, R2): engine and its knobs.
            "identification.ENGINE",
            "identification.LIREC_RETRY_FRACTION",
            "identification.LIREC_RETRY_MIN_DIGITS",
            "identification.REQUIRED_DIGITS",
            "identification.REQUIRED_DIGITS_AT",
            "identification.DEPTH_LADDER",
            "identification.DELTA_DEPTH_FACTOR",
            "identification.ALPHA",
            "identification.MAX_LATTICES",
            "identification.RANKING",
            "identification.EIGEN",
            # Held-out line rule margin (2026-11-26: one-sided N → 1.25N, enforced by default).
            "identification.LINE_MARGIN",
            "identification.DIGIT_MARGIN",
            "identification.MODULAR_LCM_FACTORS",
            # Common-factor cells (R95, 2026-12-24); not hashed (KEEP_STORED_KNOBS): stored rows are kept.
            "identification.COMMON_FACTOR_SEARCH",
            "identification.COMMON_FACTOR_LADDER",
            # Best δ across convergence levels (R97, 2026-12-24); not hashed (KEEP_STORED_KNOBS): stored rows are kept.
            "identification.FORM_CHOICE_DELTA_WINDOW",
            # Shard consolidation pass (2026-11-26): a row may take a form found on another trajectory of its shard.
            "search.CONSOLIDATE_SHARD_FORMS",
            # Joint targets: ``identified`` of a joint row is joint-form
            # recognition, a Tier-1 value (added 2026-10-11).
            "search.JOINT_PSLQ_MAX_COEFF",
            "search.JOINT_REUSE_SHARD_FORMS",
        ),
        deps=("traj_size",),
        uses_depth=True,
        # v2 (2026-10-11): δ trusts |estimate − constant| only beyond the
        # constant's rounding (was: any nonzero error) — spurious δ on long
        # trajectories before.
        # v3 (2026-10-31): a frozen walk (p/q estimate identical at every
        # convergence-check depth) is not identified — spurious δ ≈ 1 before.
        # v4 (2026-11-01): a walk with fewer correct digits than
        # CONSTANT_NO_DIGITS_LOW_RES is retried at its own precision — slow-
        # converging trajectories (δ ≈ −0.9…−1) were never identified before.
        # Not bumped (2026-11-02): the estimate p·v/q·v is now compared with the
        # constant signed (was |p·v/q·v|).  Values of positive constants are
        # unchanged, so they stay valid; stored Tier-1 values of a NEGATIVE
        # constant written before this change (δ ≈ −1) are outdated — recompute
        # them with REUSE_POLICY="recompute".
        # v5 (2026-11-20, R2): identification by the LLL pipeline (default engine): the strongest form, held to
        # ≥ IDENTIFY_REQUIRED_DIGITS at the fit depth, δ at IDENTIFY_DELTA_DEPTH_FACTOR × that depth.  Stored δ /
        # p / q change (LIReC often returned a weaker form) → rows of v4 are outdated and recomputed.
        # v6 (2026-11-21, R2): LIReC is a candidate generator of the same pipeline (engines interchangeable); the
        # old LIReC path (low-precision retry, form search) is removed — LIReC-engine rows change.
        # v7 (2026-11-26, R2): LLL weights above every column-dependence level (forms between two levels were missed)
        # and the held-out line rule enforced (one-sided N → 1.25N, 10 digits; forms tuned to N rejected); the
        # "level" choice (fastest convergence level, smallest reduced denominator, one fixed representative) — the
        # form no longer depends on the fit depth; stored forms / δ change on some trajectories.
        # v8 (2026-12-03, R43/R44): column dependences from weights growing by k/(k−1) up to the column's size, kept
        # only when the same vector is significant at 0.9N too (relations of one depth's integers are not dependences;
        # WINDOW_MARGIN / MAX_WINDOW_STEPS removed) — the dependence levels, hence the form search's weights, change.
        # Same version (same branch, 2026-12-03, R44 (d)): the reported p, q are the canonical member modulo the exact
        # column dependences — stored forms change (δ does not).
        # v9 (2026-12-06, R55): identification.EIGEN = 'auto' covers Meijer-G (exact tie stop, LLL rungs per digit
        # level, early window stop) — Meijer-G forms / δ may change; pFq rows are recomputed too (one version for all).
        # Not bumped (R85 scope 4, 2026-12-23): identification.REQUIRED_DIGITS_AT is a new knob of this group (the hash
        # of every row changes once); 'fit' reproduces the earlier behaviour exactly.
        # Not bumped (R95, 2026-12-24): identification.COMMON_FACTOR_SEARCH / COMMON_FACTOR_LADDER are new and left out
        # of the hash (KEEP_STORED_KNOBS): stored rows keep their fingerprint whatever their value.
        # Not bumped (R97, 2026-12-24): the "level" choice stores the best-δ form across convergence levels (was: the
        # fastest level's).  Stored rows stay fresh (user: "Do it only on a rerun"): their form passed every check and
        # differs only where a slower level has a better δ; re-identify them with REUSE_POLICY="recompute".  The new
        # knob FORM_CHOICE_DELTA_WINDOW is left out of the hash (KEEP_STORED_KNOBS).
        version=9,
    ),
    **{name: AttributeMeta(deps=(TIER1,)) for name in TIER1_ATTRIBUTES},
    "traj_size": AttributeMeta(),
    # ----- recurrence (symbolic, constant-independent) -----
    "order": _RECURRENCE,
    "formula": _RECURRENCE,
    "coeff_degrees": _RECURRENCE,
    "relation": _RECURRENCE,
    "recurrence_coeffs": AttributeMeta(config=(WALK_TYPE_KNOB,), deps=("order",)),
    "companion_coboundary_rank": _RECURRENCE,
    # ----- spectral (trajectory matrix only) -----
    "eigenvalues": _SPECTRAL,
    "eigenvalue_errors": AttributeMeta(deps=("eigenvalues",)),
    "spectral_gap": AttributeMeta(deps=("eigenvalues",)),
    # ----- built on the identified p/q and the walk -----
    "gcd_slope": AttributeMeta(deps=(TIER1,)),
    "delta_prediction": AttributeMeta(deps=(TIER1, "eigenvalues", "gcd_slope")),
    "error_formula_ratio": AttributeMeta(deps=("delta_prediction",)),
    "approximated_digits_per_step": AttributeMeta(deps=("delta_prediction",)),
    "digits_approximation": AttributeMeta(deps=("approximated_digits_per_step",), uses_depth=True),
    "convergence_rate": AttributeMeta(deps=("approximated_digits_per_step",)),
    "precision_at": AttributeMeta(deps=(TIER1,), uses_depth=True),
    "delta_sequence": AttributeMeta(deps=(TIER1,), uses_depth=True),
    "digits_per_step": AttributeMeta(deps=(TIER1,), uses_depth=True),
    # ----- joint (common-denominator) δ -----
    "joint_delta": AttributeMeta(deps=("joint_forms",), uses_depth=True),
    "joint_series": AttributeMeta(config=("search.JOINT_SERIES_FRACTIONS",), deps=("joint_forms",),
                                  uses_depth=True),
    "joint_casoratian": AttributeMeta(deps=("joint_forms",)),
}


# ---------------------------------------------------------------------------
# Knob access
# ---------------------------------------------------------------------------

def knob_value(knob: str):
    """
    :param knob: Knob name ``"<section>.<KNOB>"``.
    :return: The knob's current value.
    """
    section, name = knob.split(".", 1)
    return getattr(getattr(config, section), name)


def _canonical(value) -> object:
    """
    JSON-stable representation of a knob value: callables by qualified name, lists/tuples element-wise, floats by
    ``repr``, other non-primitive values by ``repr``.
    :param value: The knob value.
    :return: The representation.
    """
    if callable(value):
        return f"callable:{getattr(value, '__module__', '?')}.{getattr(value, '__qualname__', repr(value))}"
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, float):
        return repr(value)
    return value if isinstance(value, (int, str, bool, type(None))) else repr(value)


def _all_knobs() -> Tuple[str, ...]:
    """
    Every search / identification / system knob — the conservative dependency set of an undeclared attribute.
    :return: Sorted knob names.
    """
    out = []
    for section in ("search", "identification", "system"):
        sec = getattr(config, section)
        out.extend(f"{section}.{k}" for k in vars(sec) if k.isupper())
    return tuple(sorted(out))


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------

def _meta(name: str) -> Optional[AttributeMeta]:
    """
    :param name: Attribute name (or ``"tier1"``).
    :return: Its declaration, or None when undeclared.
    """
    return ATTRIBUTE_META.get(name)


def _knob_value_for(knob: str, walk_type: Optional[int]):
    """
    Knob value, with the walk-type knob replaced by the trajectory's resolved walk type.
    :param knob: Knob name.
    :param walk_type: The trajectory's walk type (1 or 2), or None for the global setting.
    :return: The value (for the walk-type knob: ``walk_type == 1``).
    """
    if knob == WALK_TYPE_KNOB and walk_type is not None:
        return int(walk_type) == 1
    return knob_value(knob)


def attribute_fingerprint(name: str, walk_depth: Optional[int], walk_type: Optional[int] = None) -> str:
    """
    Current validity fingerprint of an attribute for a trajectory:
    ``hash(name, version, own knob values, walk depth if used, fingerprints of deps)``; under ``"recompute"`` the run
    id is included too. Undeclared attributes depend on every search / identification / system knob, the depth and
    the Tier-1 group (version 0).

    :param name: Registry attribute name, or ``"tier1"`` for the core group.
    :param walk_depth: The trajectory's walk depth (``None`` when unknown).
    :param walk_type: The trajectory's resolved walk type (1 or 2), used as the
        value of :data:`WALK_TYPE_KNOB`; ``None`` = the global setting.
    :return: A 16-hex-char fingerprint.
    """
    return _attribute_fingerprint(name, walk_depth, walk_type)


def _attribute_fingerprint(name: str, walk_depth: Optional[int], walk_type: Optional[int],
                           exclude: Tuple[str, ...] = (), label: Optional[str] = None) -> str:
    """
    :func:`attribute_fingerprint`, optionally leaving some of the attribute's own knobs out.
    :param name: Attribute name (or ``"tier1"``).
    :param walk_depth: The trajectory's walk depth.
    :param walk_type: The trajectory's resolved walk type (``None`` = global).
    :param exclude: Own knobs left out of the hash (dependencies are hashed in full).
    :param label: Name hashed in place of *name* (keeps a partial fingerprint apart from the full one).
    :return: A 16-hex-char fingerprint.
    """
    meta = _meta(name)
    if meta is None:
        knobs, deps, uses_depth, version = _all_knobs(), (TIER1,), True, 0
    else:
        knobs, deps, uses_depth, version = meta.config, meta.deps, meta.uses_depth, meta.version
    values = tuple((k, json.dumps(_canonical(_knob_value_for(k, walk_type)), sort_keys=True))
                   for k in sorted(knobs) if k not in exclude and k not in KEEP_STORED_KNOBS)
    if reuse_policy() == "recompute":
        values += (("@run", str(getattr(config.system, "RUN_ID", None))),)
    return _fingerprint_for(
        label or name, version, values,
        int(walk_depth) if (uses_depth and walk_depth is not None) else None,
        tuple(attribute_fingerprint(d, walk_depth, walk_type) for d in deps),
    )


@lru_cache(maxsize=16384)
def _fingerprint_for(name, version, values, depth, dep_fps) -> str:
    """
    Hashes the fingerprint inputs (cached).
    :param name: Attribute name.
    :param version: Its code version.
    :param values: ``((knob, canonical JSON value), ...)``.
    :param depth: Walk depth, or None when not used.
    :param dep_fps: Fingerprints of its dependencies.
    :return: The first 16 hex chars of the SHA-256 of the JSON payload.
    """
    payload = json.dumps([name, version, values, depth, dep_fps])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class Tier1Fingerprint(str):
    """
    The Tier-1 fingerprint (a plain hex ``str``: compares, hashes and serialises as the stored ``config_fingerprint``),
    carrying what :func:`tier1_record_fresh` needs to accept a row identified deeper (R85): the current depth knobs
    and the *base* fingerprint of every other Tier-1 input.
    :ivar base: Tier-1 fingerprint without :data:`DEPTH_KNOBS`.
    :ivar depth_ladder: Current ``identification.DEPTH_LADDER``.
    :ivar required_digits: Current ``identification.REQUIRED_DIGITS``.
    :ivar required_digits_at: Current ``identification.REQUIRED_DIGITS_AT`` ('fit' | 'delta').
    :ivar delta_depth_factor: Current ``identification.DELTA_DEPTH_FACTOR`` (part of the base; needed to compare the
        depths where the digits are counted).
    """

    def __new__(cls, value: str, base: str, depth_ladder: Tuple[int, ...], required_digits: int,
                required_digits_at: str = "fit", delta_depth_factor: float = 1.25):
        obj = super().__new__(cls, value)
        obj.base = base
        obj.depth_ladder = tuple(int(d) for d in depth_ladder)
        obj.required_digits = int(required_digits)
        obj.required_digits_at = str(required_digits_at)
        obj.delta_depth_factor = float(delta_depth_factor)
        return obj

    def __reduce__(self):
        return Tier1Fingerprint, (str(self), self.base, self.depth_ladder, self.required_digits,
                                  self.required_digits_at, self.delta_depth_factor)

    def depth_record(self) -> dict:
        """
        :return: The row's ``tier1_depth`` entry: ``{"base_fingerprint", "depth_ladder", "required_digits",
            "required_digits_at"}``.
        """
        return {"base_fingerprint": self.base, "depth_ladder": list(self.depth_ladder),
                "required_digits": self.required_digits, "required_digits_at": self.required_digits_at}


def tier1_fingerprint(walk_depth: Optional[int], walk_type: Optional[int] = None) -> Tier1Fingerprint:
    """
    Fingerprint of the Tier-1 core group (a row's ``config_fingerprint``), with its depth knobs and base attached.
    :param walk_depth: The trajectory's walk depth.
    :param walk_type: The trajectory's resolved walk type (``None`` = global).
    :return: The fingerprint (a ``str``).
    """
    return Tier1Fingerprint(
        attribute_fingerprint(TIER1, walk_depth, walk_type),
        _attribute_fingerprint(TIER1, walk_depth, walk_type, exclude=DEPTH_KNOBS, label=f"{TIER1}/base"),
        knob_value("identification.DEPTH_LADDER"),
        knob_value("identification.REQUIRED_DIGITS"),
        knob_value("identification.REQUIRED_DIGITS_AT"),
        knob_value("identification.DELTA_DEPTH_FACTOR"),
    )


def fingerprints_for(names: Iterable[str], walk_depth: Optional[int],
                     walk_type: Optional[int] = None) -> Dict[str, str]:
    """
    Fingerprints of several attributes of one trajectory.
    :param names: Attribute names.
    :param walk_depth: The trajectory's walk depth.
    :param walk_type: The trajectory's resolved walk type (``None`` = global).
    :return: ``{name: fingerprint}``.
    """
    return {n: attribute_fingerprint(n, walk_depth, walk_type) for n in names}


# ---------------------------------------------------------------------------
# Reuse decision
# ---------------------------------------------------------------------------

REUSE_POLICIES = ("strict", "keep", "recompute")


def reuse_policy() -> str:
    """
    The active ``system.REUSE_POLICY``, lower-cased.
    :raises ValueError: When it is not one of :data:`REUSE_POLICIES`.
    :return: The policy.
    """
    policy = str(getattr(config.system, "REUSE_POLICY", "strict")).lower()
    if policy not in REUSE_POLICIES:
        raise ValueError(f"REUSE_POLICY must be one of {REUSE_POLICIES}, got {policy!r}")
    return policy


def _counting_depths(ladder, at: str, delta_depth_factor: float) -> Optional[List[int]]:
    """
    The depths at which a ladder's rungs count the required digits (as ``pipeline.required_digits_depth``).
    :param ladder: Fit depths.
    :param at: 'fit' or 'delta'.
    :param delta_depth_factor: ``DELTA_DEPTH_FACTOR``.
    :return: N_i for 'fit', round(factor·N_i) for 'delta'; None for an unknown mode.
    """
    if at == "fit":
        return [int(n) for n in ladder]
    if at == "delta":
        return [round(delta_depth_factor * int(n)) for n in ladder]
    return None


#: ``identification.pipeline.Reason.LOW_PRECISION`` (kept as a string: this module does not import the pipeline): the
#: only unidentified outcome :func:`depth_dominates` covers.
LOW_PRECISION_REASON = "low precision identification"


def depth_dominates(stored: dict, depth_ladder: Tuple[int, ...], required_digits: int, identified: bool,
                    required_digits_at: str = "fit", delta_depth_factor: float = 1.25,
                    identify_reason: Optional[str] = None) -> bool:
    """
    Whether a row identified with the stored depth knobs is at least as accurate as one identified now (R85).

    With current ladder ``N_1 < … < N_k``, bar ``R`` counted at ``C_i`` (``C_i = N_i`` for 'fit', round(f·N_i) for
    'delta', f = ``DELTA_DEPTH_FACTOR``, equal for both since it is in the base) and the row's ``N'``, ``R'``, ``C'``:

    * ``len(N') ≥ k`` and ``N'_i ≥ N_i`` for every ``i ≤ k`` — every current rung has a rung at least as deep, so the
      row's δ (read at f × its fit rung) is read at least as deep;
    * ``R' ≥ R`` — an identified row's form holds at least the digits the current settings ask for;
    * an **identified** row counted at the δ depth says nothing about its digits at the fit depth: under a current
      'fit' bar it is stale (strict).  A row counted at the fit depth satisfies a 'delta' bar, since an identified
      form holds more digits at the δ depth than at N (held-out gain check; the LIReC engine reads δ at N);
    * an **unidentified** row also needs, for every ``i ≤ k``, ``C'_i ≥ C_i`` and ``R' · C_i ≤ R · C'_i`` (its digit bar
      per counted step is not stricter, counted at least as deep): a form's digits grow about linearly with the depth
      minus a fixed offset, so a form holding ``R`` digits at ``C_i`` holds ≥ ``R · C'_i / C_i ≥ R'`` at ``C'_i`` — had
      the current settings identified the trajectory, the row's settings would have too.  Without this, a higher bar
      (or one counted shallower) could hide a form the current settings accept.  This argument covers only the
      reason ``low precision identification`` (no form held the bar): any other unidentified outcome (walk failed,
      e.g. a singular step between the current and the row's depths; frozen walk; held-out check failed; not
      converging; no form; …) does not improve steadily with depth, so such a row (or one without a reason) is
      compared strictly (False here).

    A stored entry without ``required_digits_at`` (written before R85 scope 4) was counted at the fit depth.

    :param stored: The row's ``tier1_depth`` entry.
    :param depth_ladder: Current ``identification.DEPTH_LADDER``.
    :param required_digits: Current ``identification.REQUIRED_DIGITS``.
    :param identified: Whether the row is identified.
    :param required_digits_at: Current ``identification.REQUIRED_DIGITS_AT``.
    :param delta_depth_factor: Current ``identification.DELTA_DEPTH_FACTOR``.
    :param identify_reason: The row's ``identify_reason`` (used only when it is not identified).
    :return: Whether the row dominates (False for a malformed entry, an unknown mode, or an unidentified row whose
        reason is not :data:`LOW_PRECISION_REASON`).
    """
    if not identified and identify_reason != LOW_PRECISION_REASON:
        return False
    try:
        ladder = [int(d) for d in stored["depth_ladder"]]
        digits = int(stored["required_digits"])
        row_at = str(stored.get("required_digits_at", "fit"))
    except (KeyError, TypeError, ValueError, AttributeError):
        return False
    current = [int(d) for d in depth_ladder]
    row_c = _counting_depths(ladder, row_at, delta_depth_factor)
    cur_c = _counting_depths(current, required_digits_at, delta_depth_factor)
    if row_c is None or cur_c is None:
        return False
    if len(ladder) < len(current) or digits < int(required_digits):
        return False
    if any(row_n < cur_n for row_n, cur_n in zip(ladder, current)):
        return False
    if identified:
        return not (row_at == "delta" and required_digits_at == "fit")
    return all(row_ci >= cur_ci and digits * cur_ci <= int(required_digits) * row_ci
               for row_ci, cur_ci in zip(row_c, cur_c))


def tier1_record_fresh(record: Optional[dict], current_fp: str) -> bool:
    """
    Whether a record's Tier-1 core can be reused, given the current Tier-1 fingerprint.
    The single freshness rule for Tier-1 rows (analysis, search, optimisers):
    ``"keep"`` accepts any row that carries a δ; otherwise the stored
    ``config_fingerprint`` must equal *current_fp* (which, under
    ``"recompute"``, embeds the run id — so only this run's rows match), or the row
    was identified deeper (R85): its stored ``tier1_depth`` has the current base
    fingerprint and its depth knobs dominate the current ones (:func:`depth_dominates`).
    The second test needs *current_fp* from :func:`tier1_fingerprint` (a
    :class:`Tier1Fingerprint`); a bare string, or a row without ``tier1_depth``
    (written before 2026-12-23), is compared strictly.
    :param record: The stored row, or None.
    :param current_fp: The current Tier-1 fingerprint.
    :return: Whether the row is fresh.
    """
    if record is None:
        return False
    if reuse_policy() == "keep":
        return "delta" in record
    if record.get("config_fingerprint") == current_fp:
        return True
    stored = record.get("tier1_depth")
    if not isinstance(current_fp, Tier1Fingerprint) or not isinstance(stored, dict):
        return False
    return (stored.get("base_fingerprint") == current_fp.base
            and depth_dominates(stored, current_fp.depth_ladder, current_fp.required_digits,
                                bool(record.get("identified")), current_fp.required_digits_at,
                                current_fp.delta_depth_factor, record.get("identify_reason")))


def tier1_is_fresh(record: Optional[dict], walk_depth: Optional[int],
                   walk_type: Optional[int] = None) -> bool:
    """
    :func:`tier1_record_fresh` for a trajectory of the given walk depth and walk type.
    :param record: The stored row, or None.
    :param walk_depth: The trajectory's walk depth.
    :param walk_type: The trajectory's resolved walk type (``None`` = global).
    :return: Whether the row's Tier-1 core is fresh.
    """
    return tier1_record_fresh(record, tier1_fingerprint(walk_depth, walk_type))


def stale_attributes(record: Optional[dict], names: Iterable[str], walk_depth: Optional[int],
                     walk_type: Optional[int] = None) -> List[str]:
    """
    The attributes of ``names`` that must be (re)computed for a record.
    A value is reusable when present and — under ``"strict"`` — stored with the
    current fingerprint (``record["fingerprints"][name]``).  An error entry
    (``<name>_error``) counts as computed only if its fingerprint matches too.

    :param record: The stored ``(trajectory, constant)`` row, or ``None``.
    :param names: Attribute names wanted.
    :param walk_depth: The trajectory's walk depth.
    :param walk_type: The trajectory's resolved walk type (``None`` = global).
    :return: Names to compute, in the given order.
    """
    names = list(names)
    if record is None:
        return names
    policy = reuse_policy()
    stored = record.get("fingerprints") or {}
    out = []
    for n in names:
        present = n in record or f"{n}_error" in record
        if not present:
            out.append(n)
        elif policy != "keep" and stored.get(n) != attribute_fingerprint(n, walk_depth, walk_type):
            out.append(n)
    return out
