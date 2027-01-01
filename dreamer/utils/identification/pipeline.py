"""
LLL-only identification of one trajectory: the integer form (p, q) with p·v / q·v → L, and its δ.

Flow (decisions of 2026-11-20, ``context/investigations/identify_lll/TODO.md``):

1. **Refuse rational targets** — a rational L admits fake forms that pass every check.
2. **Walk once** to the fit depth N (first rung of the depth ladder, default 1000) with the columns at 0.9N, 0.95N,
   N−1 and N from the same walk (the source decides how to walk; RT walks several depths in one pass).
3. **Frozen walks first** (before any LLL): a column whose direction is identical at every checked depth.  The
   convergence check itself (RD's rule, ``LIMIT_DIFF_ERROR_BOUND``) is applied to each candidate form's ratio at
   0.9N, 0.95N, N−1, N — not to the column, whose direction may converge polynomially or rotate while the form's
   ratio converges.  N−1 next to N catches an exact period of any length.
4. **Column dependences** D (LLL on v alone at weights growing by k/(k−1) up to the column's size,
   :func:`dependence_weights`): kept when the same vector is significant at 0.9N too (:func:`is_column_dependence`
   — relations of one depth's integers are not dependences).  Used by the rank safeguard and the form search's
   weights, and reported (vanishing entries d = e_i).
5. **Form search at N**: the shard's cached forms first (P4: the best-ranked passing one, then window steps above
   it; when that form is certified at the top exact eigen level — :func:`_certified_top_level` — nothing faster exists
   and the ladder below is skipped — under the level ranking the eigen rungs still run, since a slower level may hold
   the best δ (R106 A)); then an LLL ladder (:func:`schedule`) at every weight above what that
   form holds (all of them without one) — the walk's own correct digits, ``required_digits``, one rung at each eigen
   digit level, and one weight above EVERY digit level the column dependences hold (below a level the lattice sees
   those dependences; a form between two levels is visible only just above the lower one) — with no early stop
   except at the top eigen level; the eigen rungs always run (level ranking); then window steps from the best-ranked
   form at weight = its digits + :func:`step_margin` until no better-ranked form appears.  A candidate is accepted
   only if it passes, in order: structural checks (q·v ≠ 0, p ∦ q — by
   construction of :mod:`.lattice`), the rank safeguard (reject only *rational-limit* forms, rank[p; q; D] =
   rank D + 1), and significance (K·cap·M·10^−E < α).  Passing candidates are ranked as in step 7.
6. **Required digits**: the form must hold ≥ ``required_digits`` where ``required_digits_at`` counts them — at N
   ("fit") or at the δ depth round(1.25·N) on the held-out column ("delta", R85; :func:`required_digits_depth`);
   otherwise the next rung of the ladder (the source continues the walk) — unless even a linear extension of its digit
   growth cannot reach them within the ladder.  No form at all → stop (deeper walks never rescued such trajectories); ladder exhausted → unidentified with
   reason "low precision identification" and no p, q or δ.  A held-out failure also continues to the next rung.
7. **Choice, held-out check and δ.**  Default ``ranking="level"`` (scalar target, :func:`_choose_by_level`): every
   candidate is scored at N_δ = 1.25·N, a column it was not fitted to — it must gain digits, hold significantly for
   one fixed vector, pass the line rule (≥ 1.25·D(N) − :func:`line_tolerance` digits there; one-sided) and converge.  A form
   tuned to N fails the line rule and points to the weight of the genuine form it was tuned from (one more LLL there);
   the lattice of all candidates adds short members.  Then, inside each convergence level (digits gained N → N_δ),
   the smallest reduced denominator, the smallest coefficients, as one fixed representative along the
   dependences — so the form does not depend on N; across the levels the best δ at N_δ (R97; a slower level counts
   only if it holds ``required_digits``; the smallest coefficients break only an exact tie).  It must hold
   ``required_digits`` (else deeper).  The other
   rankings (``excess``: digits beyond a chance relation of the same coefficient size; ``digits``;
   ``held_out_digits``; ``delta``) — and joint targets — choose on the fit column first and run the held-out check in
   rank order.  δ is computed at N_δ (deeper δ is less noisy) at a precision above the form's accuracy.

LIReC engine (``engine="lirec"``, scalar target): steps 1–4 and 6 as above, but step 5 is main's LIReC call pattern
and step 7 reads δ on the fit column — see :func:`_identify_lirec` (R42).

What each rule rests on — exact, proved, heuristic (the LLL weight windows: Gaussian heuristic and LLL's approximation
factor), measured, or a user decision — is tabulated in ``docs/ARCHITECTURE.md`` §3 ("What each identification rule
rests on"); the docstrings below say the same for their own rule.

Pure: everything comes from the ``source`` (depths → exact columns) and the constant; no RD handler state.
"""
import dataclasses
import enum
import functools
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import sympy as sp

from dreamer.configs.identification import ENGINE_CHOICES, RANKING_CHOICES
from dreamer.utils.identification import lattice as lt
from dreamer.utils.identification import significance as sg
from dreamer.utils.identification.constants import worker_cache
from dreamer.utils.identification.scoring import Form, FormScore, IntegerColumn, form_score, log10_int, pow10

ColumnSource = Callable[[Sequence[int]], Dict[int, Optional[List[sp.Rational]]]]
JointForm = Tuple[Tuple[int, ...], Tuple[Tuple[int, ...], ...]]     # (q, (p_1, …, p_m))


class Reason(str, enum.Enum):
    """
    Outcome of :func:`identify` (stored with the trajectory).
    """
    IDENTIFIED = "identified"
    RATIONAL_TARGET = "rational target"
    WALK_FAILED = "walk failed"
    FROZEN_WALK = "frozen walk"
    NOT_CONVERGING = "not converging"
    #: Every Poincaré eigenvalue branch has the same leading term (exact top tie, no lower level): the walk can converge
    #: only sub-exponentially (e.g. e^{−c√n}, Birkhoff–Trjitzinsky; Euler–Gompertz, γ), so δ_N → −1 (R55, user
    #: 2026-12-06: "relabel the sign").
    SUBEXPONENTIAL = "sub-exponential convergence (top eigenvalue tie)"
    NO_FORM = "no form"
    LOW_PRECISION = "low precision identification"
    HELD_OUT_FAILED = "held-out check failed"
    SHIFTED_START = "vanishing column entry: identified from the start shifted one step"


@dataclass(frozen=True)
class IdentifySettings:
    """
    Knobs of the pipeline (``search.IDENTIFY_*`` in the config).
    :ivar required_digits: Digits the chosen form must hold where ``required_digits_at`` counts them.
    :ivar depth_ladder: Fit depths tried in order (the walk continues from one to the next).
    :ivar delta_depth_factor: Held-out depth / fit depth (δ is read at the held-out depth).
    :ivar alpha: Accepted probability of one false identification in the scope of ``lattices``.
    :ivar lattices: M, a conservative bound on the lattices searched in α's scope (a run).
    :ivar convergence_fractions: Fractions f of N whose columns (with N−1 and N) enter the convergence check.
    :ivar limit_diff_bound: RD's ``LIMIT_DIFF_ERROR_BOUND`` for the convergence check (rational).
    The other fields are documented at their definitions below.
    """
    required_digits: int = 1000
    depth_ladder: Tuple[int, ...] = (1000, 2000, 4000)
    #: Where ``required_digits`` are counted (R85, user 2026-12-23: "if we meausre delta at 1000 than we should expect
    #: at least 1000 digits"; "I approve you recommendation (read at 1000). [...] this method should be
    #: configurable"): "fit" — at the fit depth N (the behaviour before R85; this dataclass's default) | "delta" — at
    #: the δ depth round(``delta_depth_factor``·N), on the held-out column (the config default).  The LIReC engine reads
    #: δ at N, so there both are N.  See :func:`required_digits_depth`, :func:`fit_depth_bar`.
    required_digits_at: str = "fit"
    delta_depth_factor: float = 1.25
    alpha: float = 1e-6
    lattices: int = 10 ** 8
    #: How accepted candidates are compared: "level" (default; see :func:`_choose_by_level` — scalar targets, a joint
    #: target falls back to "excess") | "excess" | "digits" (fit depth) | "held_out_digits" | "delta".
    ranking: str = "level"
    #: Candidate generator: "lll" (relation lattice at weight 10^w; the flow of the module docstring) | "lirec" (LIReC
    #: ``identify`` at w digits; scalar targets follow :func:`_identify_lirec`, joint targets the LLL flow).
    engine: str = "lll"
    #: LIReC engine (main's retry, unchanged constants): when the call at ``required_digits`` finds nothing, one call at
    #: this fraction of the walk's correct digits (:func:`walk_correct_digits`) — a slow walk's forms hold fewer digits
    #: than that call can see; the form found seeds the next ladder depth.  Only for walks with at least
    #: ``lirec_retry_min_digits`` and fewer than ``required_digits`` correct digits.
    lirec_retry_fraction: float = 0.5
    lirec_retry_min_digits: int = 30
    convergence_fractions: Tuple[float, ...] = (0.9, 0.95)
    limit_diff_bound: sp.Rational = sp.Rational(1, 10 ** 10)
    #: Held-out line rule (user 2026-11-26: "the line should be from N to 1.25N"): reject a form holding fewer than
    #: ``delta_depth_factor``·D(N) − line_margin digits at the held-out depth (a form tuned to the fit depth).  One-sided
    #: (faster-than-linear growth, e.g. 1F1, passes) and fixed in digits (the noise of a genuine form does not grow with
    #: depth: ≤ 3.8 digits, ``context/investigations/identify_lll/line_rule/``).  Default 10 — necessary in production
    #: (user 2026-11-28): with the check off the control set's 3F2(½) shard 13 #2 chose a form with coefficients
    #: 10^471 tuned to N (350 digits missing at 1.25N).  None = report the deficit only.
    line_margin: Optional[float] = 10.0
    #: Noise margin in digits when forms are compared by the "level" choice (convergence level, reduced denominator,
    #: representative): the same 10 digits as the line rule — a genuine form's digits are known to a few digits.
    digit_margin: float = 10.0
    #: Congruence-constrained LLL calls of the "level" choice (scalar target, LLL engine): one call per k with
    #: p·a ≡ q·a ≡ 0 (mod lcm(1, …, k·N)) at the top level's weight — finds same-level forms whose P, Q share that
    #: factor (a much better δ; 4F3(½) shard 4140: −0.07 → +0.15).  () = off — the default (user 2026-11-28: a
    #: heuristic tested on two shards only; ledger R37 studies the general common factor).
    modular_lcm_factors: Tuple[int, ...] = ()
    #: Common-factor search of the "level" choice (scalar target, LLL engine; ledger R95): "off" (default) |
    #: "cells" — one relation LLL inside each common-factor cell measured from the column
    #: (:func:`~dreamer.utils.identification.common_factor.search_cells`), at the same place and weight as the
    #: congruence calls: same-level forms with a large gcd(P, Q), so a smaller reduced denominator and a better δ.
    common_factor_search: str = "off"
    #: The cells' relation-weight ladder (:func:`~dreamer.utils.identification.common_factor.cell_weights`).
    common_factor_ladder: bool = False
    #: Prime-power plateau calls after the "level" choice, with "cells" (R95 ``lampq``,
    #: :func:`~dreamer.utils.identification.common_factor.search_prime_powers`): forms whose P, Q share a deep power of
    #: one small prime; the chosen form is replaced only by one with a higher δ (never lower).
    common_factor_powers: bool = False
    #: LLL backend of every reduction (R89): "flint" (python-flint ``fmpz_mat.lll``) | "fpylll"; None = the lattice
    #: module's default (:data:`~dreamer.utils.identification.lattice.DEFAULT_LLL_BACKEND`).  Same δ, η for both.
    lll_backend: Optional[str] = None


@dataclass(frozen=True)
class EigenInfo:
    """
    Exact Poincaré data of the trajectory (``identification.eigen``; pFq / Meijer-G unless forced).
    ``top_tie``: the top modulus is attained by ≥ 2 roots; with no lower level (``unit_levels`` empty) no form converges
    geometrically: stopped before any LLL.  ``unit_levels``: digit levels per walk step, log10|λ1/λk| for each distinct lower modulus
    (ascending); at depth N a form of level k holds ≈ N·unit_levels[k] digits, the last one ≈ the best form's.
    """
    top_tie: bool
    unit_levels: Tuple[float, ...]

    def levels(self, depth: int) -> List[float]:
        """
        The digit levels at a depth.
        :param depth: The walk depth N.
        :return: N·unit_levels, ascending.
        """
        return [depth * u for u in self.unit_levels]


@dataclass
class Identification:
    """
    Result of :func:`identify` (also of :func:`choose_best_delta`).
    :ivar reason: The outcome.
    :ivar form: The scalar form (p, q) (None for a joint target or when not identified).
    :ivar delta: δ at the held-out depth (on the fit column for the LIReC engine).
    :ivar fit_depth: The depth N the form was fitted at.
    :ivar delta_depth: The depth δ was read at.
    :ivar digits_fit: The form's correct digits at ``fit_depth``.
    :ivar digits_delta: The form's correct digits at ``delta_depth``.
    :ivar excess: The form's excess (digits beyond a chance relation) at the fit depth.
    :ivar dependences: The column dependences found at the last fit depth.
    :ivar vanishing_entries: Indices of column entries that vanish (dependences d = e_i or zero entries).
    """
    reason: Reason
    form: Optional[Form] = None
    delta: Optional[float] = None
    fit_depth: Optional[int] = None
    delta_depth: Optional[int] = None
    digits_fit: Optional[float] = None
    digits_delta: Optional[float] = None
    excess: Optional[float] = None
    best_digits: Optional[float] = None          # best form's digits even when not identified (low precision)
    from_cache: bool = False
    lattices: int = 0                            # candidate-generator calls (LLL reductions / LIReC calls)
    dependences: List[Tuple[int, ...]] = field(default_factory=list)
    vanishing_entries: List[int] = field(default_factory=list)
    note: Optional[str] = None                   # how the result was reached (other column, shifted start, …)
    #: The common-denominator form (q, (p_1, …, p_m)) — for a scalar target m = 1 and ``form`` = (p_1, q).
    joint_form: Optional["JointForm"] = None
    #: Correct digits of each member's form at the fit depth (member name → digits).
    member_digits: Dict[str, float] = field(default_factory=dict)
    #: Held-out line rule: digits the chosen form misses at the held-out depth against the line through the origin and
    #: its digits at N, ``delta_depth_factor``·D(N) − D(held-out) (largest member for a joint target); ≈ 0 for a genuine
    #: form, negative for faster-than-linear growth.
    line_deficit: Optional[float] = None

    @property
    def digits_per_step(self) -> Optional[float]:
        """
        Measured correct digits per step of the identified form (R71): the slope of its digit line between the fit and
        the held-out depth, (D(held) − D(N)) / (held − N).  A genuine form's digits grow as s·n + b, so the slope is s
        with the offset b cancelled (D(N)/N would mix in b/N); compare it with the eigenvalue prediction
        ``approximated_digits_per_step``.
        :return: The slope, or None when there is no form or the two depths coincide.
        """
        if self.form is None and self.joint_form is None:
            return None
        if None in (self.digits_fit, self.digits_delta, self.fit_depth, self.delta_depth):
            return None
        if self.delta_depth == self.fit_depth:
            return None
        return (self.digits_delta - self.digits_fit) / (self.delta_depth - self.fit_depth)


# ---------------------------------------------------------------------------------------------------------------
# helpers

def _max_digits_bound(column: IntegerColumn, form: Form) -> float:
    """
    A precision cap for resolving a form's error: 4·log10 Q + 100 digits, Q ≤ |q·a|, i.e. a form is assumed to hold at
    most (1 + μ)·log10 Q digits with μ = 3 (δ ≤ 3).  This is a convention, not a proved bound: the known upper bounds
    of irrationality measures are larger (μ(π) ≤ 7.10, μ(ζ(3)) ≤ 5.51), so the cap binds only for a form with δ > 3,
    never seen in RD.  Used only to stop precision escalation.
    :param column: The column as integers.
    :param form: (p, q).
    :return: 4·log10 max(|q·a|, 2) + 100 digits.
    """
    return 4 * log10_int(max(abs(column.dot(form[1])), 2)) + 100


def score(column: IntegerColumn, form: Form, constant: sp.Expr, hint: int,
          with_delta: bool = False) -> Optional[FormScore]:
    """
    A form's score at a precision above its accuracy (doubling P from ``hint`` until resolved).
    :param column: The column as integers.
    :param form: (p, q).
    :param constant: Target L.
    :param hint: Starting precision P.
    :param with_delta: Also compute δ (only for the chosen form; a gcd of huge integers).
    :return: The resolved score (or the last one when the escalation bound is reached); None when q·v = 0.
    """
    P, cap = max(int(hint), 50), _max_digits_bound(column, form)
    cache = worker_cache()
    while True:
        s = form_score(column, form, cache.lint(constant, P), P, with_delta=with_delta)
        if s is None or s.resolved or P > cap:
            return s
        P *= 2


def is_rational_limit_form(form: Form, dependences: Sequence[Sequence[int]],
                           column: Optional[IntegerColumn] = None, digits: Optional[float] = None) -> bool:
    """
    Whether p·v/q·v tends to a rational number because of the column's dependences: rank[p; q; D] = rank D + 1.
    Basis: needed for rational targets (exact relations of a rational column pass every other check), which are now
    refused before any LLL; for an irrational L a truly rational-limit form holds ≲ μ·h digits (μ = L's irrationality
    measure, 10^h its coefficients) while significance demands ≥ 2k·h, so it is redundant whenever 2k > μ — measured:
    it never decided an outcome on 275 trajectories (``context/investigations/identify_lll/rank_safeguard/``).  Its
    verdict depends on the dependence set D being right (see :func:`is_column_dependence`).

    With D the dependences (d·v → 0), p and q spanning one dimension beyond D means α·p + β·q ∈ span D for one
    (α, β) ≠ 0, so p·v/q·v → r = −β/α (rational) — PROVIDED the D-part (α·p + β·q)·v is negligible against α·q·v.
    That fails when D is incomplete: a dependence plane of which the finder found only some vectors, with q (and p)
    in the plane too (kite job 5031402 at depth 1000, R92 item 3: D = {(2,−1,0,0)} of the plane u₁^⊥, F = ((4,4,6,3),
    (2,1,2,1)) = 3q − d holds 3061 digits of π and was rejected).  So, given the column and the form's digits, the
    premise is checked on the column: the form is rational-limit only when its ratio is at least as close to r as to L
    (|p·v/q·v − r| ≤ 10^−digits); a ratio holding L to ``digits`` digits and further from r converges to L, not to r.
    When q itself is in span D (α = 0: "q·v → 0, the ratio diverges"), the form is rejected only when it holds no digit
    of L (digits ≤ 0).
    Without the column the structural verdict is returned.  Forms with p, q ∈ span D (extra rank 0, "0/0") are kept:
    they can carry the constant at the next order (3F2 row 27).
    :param form: (p, q).
    :param dependences: Column dependences D.
    :param column: The column the form is scored on (None: structural verdict only).
    :param digits: The form's correct digits of L on ``column`` (needed with ``column``).
    :return: True for a rational-limit form (reject).
    """
    deps = tuple(tuple(int(c) for c in d) for d in dependences)
    rows = [[int(c) for c in form[0]], [int(c) for c in form[1]]] + [list(d) for d in deps]
    if _int_rank(rows) != _deps_rank(deps) + 1:
        return False
    if column is None or digits is None:
        return True
    ab = _limit_combination(rows)
    if ab is None:
        return True
    alpha, beta = ab
    if alpha == 0:
        # q ∈ span D: the structural claim is q·v → 0, a diverging ratio — false when p lies in the same (partly
        # found) dependence plane (kite shard 60dabb8e: q = 15·d, 17 143 digits of π).  A diverging ratio holds no
        # digit of L.
        return digits <= 0
    off = abs(alpha * column.dot(form[0]) + beta * column.dot(form[1]))      # |α|·|q·v|·|p·v/q·v − r|
    den = abs(alpha * column.dot(form[1]))
    if off == 0 or den == 0:
        return True
    return log10_int(off) - log10_int(den) <= -digits


def _limit_combination(rows: Sequence[Sequence[int]]) -> Optional[Tuple[int, int]]:
    """
    (α, β) ≠ (0, 0) with α·p + β·q ∈ span D, from the left kernel of [p; q; D] (exact, FLINT).
    :param rows: [p, q, d_1, …].
    :return: (α, β), or None when no kernel vector involves p or q.
    """
    import flint
    kernel, nullity = flint.fmpz_mat([list(r) for r in rows]).transpose().nullspace()
    for j in range(int(nullity)):
        alpha, beta = int(kernel[0, j]), int(kernel[1, j])
        if alpha or beta:
            g = math.gcd(alpha, beta)
            return alpha // g, beta // g
    return None


def _int_rank(rows: Sequence[Sequence[int]]) -> int:
    """
    Exact rank of an integer matrix (FLINT ``fmpz_mat``; ≈ 37× faster than sympy on these sizes — the rank safeguard
    took 31 % of identification time with sympy, R44 (h)).
    :param rows: The matrix rows (may be empty).
    :return: The rank (0 for no rows).
    """
    import flint
    return int(flint.fmpz_mat([list(r) for r in rows]).rank()) if rows else 0


@functools.lru_cache(maxsize=256)
def _deps_rank(deps: Tuple[Tuple[int, ...], ...]) -> int:
    """
    rank D, cached: the dependences are fixed within one search while every candidate is checked against them.
    :param deps: The dependences as a tuple of tuples (hashable).
    :return: rank D.
    """
    return _int_rank(deps)


def _frozen(ics: Dict[int, IntegerColumn]) -> bool:
    """
    A frozen walk: the column's direction is exactly the same at every checked depth (e.g. a pFq start keeping a
    parameter on a non-positive integer) — it approaches nothing, so it is stopped before any LLL.  Exact: two
    integer columns have the same direction iff a_i·b_j = a_j·b_i for all i, j (it suffices against one entry j).
    :param ics: depth → integer column, for every checked depth.
    :return: True when frozen.
    """
    order = sorted(ics)
    ref = ics[order[-1]]
    j = max(range(ref.k), key=lambda i: abs(ref.a[i]))
    r = ref.fmpz_entries                    # cross products of numbers with up to ~10^5 digits: FLINT
    for d in order[:-1]:
        a = ics[d].fmpz_entries
        if any(a[i] * r[j] != r[i] * a[j] for i in range(ref.k)):
            return False
    return True


def form_converges(cols: Dict[int, Sequence], form: Form, bound: sp.Rational) -> bool:
    """
    RD's convergence check on the form's ratio p·v/q·v at the checked depths (0.9N, 0.95N, N−1, N): consecutive
    values differ by less than ``bound`` and are not all equal.  It is judged on the form, not on the column: a
    column's direction can converge only polynomially or rotate while the form's ratio converges (12 stored
    trajectories with good forms were rejected by a column check).  N−1 next to N catches an exact period of any
    length.  Exact integer arithmetic: |n1/d1 − n2/d2| < b ⇔ |n1·d2 − n2·d1|·b.q < b.p·|d1·d2|.
    :param cols: depth → column (rationals or :class:`IntegerColumn`).
    :param form: (p, q).
    :param bound: ``LIMIT_DIFF_ERROR_BOUND`` (rational).
    :return: Whether the form's ratio converges.
    """
    p, q = form
    bound = sp.Rational(bound)
    bp, bq = int(bound.p), int(bound.q)
    from flint import fmpz        # cross products of numbers with up to ~10^5 digits: FLINT, not Python ints
    vals = []
    for d in sorted(cols):
        ic = cols[d] if isinstance(cols[d], IntegerColumn) else IntegerColumn.from_rationals(cols[d])
        den = ic.dot(q)
        if den == 0:
            return False
        vals.append((fmpz(ic.dot(p)), fmpz(den)))
    if all(n * vals[0][1] == vals[0][0] * dd for n, dd in vals[1:]):
        return False
    bp, bq = fmpz(bp), fmpz(bq)
    return all(abs(n1 * d2 - n2 * d1) * bq < bp * abs(d1 * d2) for (n1, d1), (n2, d2) in zip(vals, vals[1:]))


def dependence_digits(ic: IntegerColumn, deps: Sequence[Sequence[int]]) -> float:
    """
    Digits the column's inexact dependences hold, −log10(|d·v| / max|v|) — the largest.  Up to that many digits the
    column lies on a rational subspace and carries no information about L, so a lattice of lower weight sees only the
    dependences (3F2(½) shard 27: 1282 digits at depth 2000).  Exact dependences (d·v = 0, e.g. a vanishing entry) hide
    nothing and count 0.
    :param ic: The column.
    :param deps: Its dependences.
    :return: Digits (0 without inexact dependences).
    """
    out = 0.0
    for d in deps:
        r = abs(ic.dot(d))
        if r:
            out = max(out, log10_int(ic.amax) - log10_int(r))
    return out


def dependence_levels(ic: IntegerColumn, deps: Sequence[Sequence[int]], gap: float) -> List[float]:
    """
    The distinct digit levels of the column's inexact dependences, ascending; levels closer than ``gap`` to the last
    kept one are merged into it (one LLL weight above a level covers the levels just below it).  The form search puts
    weights above EVERY level, not only the highest: between two levels a form can be visible only there (4F3(½) shard
    3450 at depth 5493: dependences at 1162 and 6032 digits, the form at 2986 — weight 1000 sees the 1162-digit
    dependences, weights above 6032 cannot see the form).
    :param ic: The column.
    :param deps: Its dependences.
    :param gap: Merge distance in digits (the smallest ladder weight).
    :return: Levels in digits (empty without inexact dependences).
    """
    levels = sorted(log10_int(ic.amax) - log10_int(abs(ic.dot(d))) for d in deps if ic.dot(d))
    out: List[float] = []
    for lv in levels:
        if not out or lv - out[-1] >= gap:
            out.append(lv)
    return out


def dependence_weights(ic: IntegerColumn, settings: IdentifySettings, top_level: Optional[float] = None) -> List[int]:
    """
    The weights of the column-dependence finder (R43; ``context/investigations/identify_lll/weights/README.md`` §6):
    w_i = m·(k/(k−1))^i from m = ``digit_margin`` until the first weight above log10 max|a| — or, with exact eigen
    levels (pFq, Meijer-G), above ``top_level`` + m when that is lower: a dependence of the walk d ⟂ u_1, …, u_j holds the level
    ℓ_j, so none holds more than the top level (+ its offset, within the margin); R44 (h), user 2026-12-03 "Every 1%
    counts" (z5-brown-zudilin: the column is 80 000 digits, the top level ≈ 50 700).

    One reduction of the column lattice (k vectors, covolume ≈ 10^w) returns a dependence holding D digits with
    coefficients 10^h only for w ∈ (D_slow + h, k/(k−1)·(D + h)) (Gaussian heuristic, measured for forms in §2): the
    window spans a ratio ≥ k/(k−1) whenever D ≥ D_slow, so one weight of the ladder lies in it, whatever was found
    before — no step rule can miss a level.  Every inexact integer relation has |d·a| ≥ 1, i.e. D ≤ log10 max|a|, so
    no window starts above the last weight.  Heuristic parts: the window edges (Gaussian heuristic, LLL's 2^((k−1)/2)
    approximation ≈ (k−1)/2·0.3 digits).  Column-only reductions cost < 1 ms each at small w.
    :param ic: The column at the fit depth.
    :param settings: Pipeline settings (``digit_margin``).
    :param top_level: The top exact eigen digit level at this depth (None without eigen data).
    :return: Ascending weights (empty for k < 2).
    """
    k = ic.k
    if k < 2:
        return []
    top = log10_int(ic.amax)
    if top_level is not None:
        top = min(top, top_level + settings.digit_margin)
    w, out = max(float(settings.digit_margin), 1.0), []
    while True:
        out.append(int(w))
        if w > top:
            return sorted(set(out))
        w *= k / (k - 1)


def is_column_dependence(ic: IntegerColumn, ic_shallow: IntegerColumn, d: Sequence[int], settings: IdentifySettings,
                         weight: Optional[int] = None) -> bool:
    """
    Whether d is a dependence OF THE COLUMN (R44 (a); user 2026-12-03: "We want the algorithm to be stable").

    A dependence of the walk is a property of the column at every depth past its onset (geometrically: d·v_n/|v_n| ≈
    Σ_{j≥2} c_j (λ_j/λ_1)^n d·u_j; also faster, e.g. an entry ratio ≈ 1/n!, or slower), so the SAME vector holds at the
    shallow depth fN — significantly, and less than at N.  A relation of one depth's integers holds nothing there:
      1. significant at N (the chance count of :mod:`.significance`); an EXACT relation d·a = 0 counts as holding
         log10 max|a| digits — the most an inexact integer relation can hold (|d·a| ≥ 1) — never as infinitely
         significant: every integer column has exact relations of height ≈ max|a|^(1/(k−1)) (4F3(½) shard 690 #0 at
         depth 1000: coefficients 10^1227, log10 max|a| 5324);
      2. exact at both depths (e.g. a vanishing entry d = e_i): structural, kept;  exact at one depth only: an
         identity of that depth's integers, rejected;
      3. otherwise significant at fN by the same rule, and growing (its excess at N above that at fN).  No line through the origin: digits
         growing faster than linearly lie below it at fN (Gompertz G^{0,2}_{2,1}(1) off-plane ray: 2562 digits at N,
         2264 at 0.9N, line 2305).  A genuine dependence barely significant at N may fail at fN: it is then not
         distinguishable from chance at fN, and the rule cannot claim it.
    Without 2–3, k − 1 relations of one depth made the rank safeguard reject every form (11 4F3 trajectories under a
    geometric ladder, 2026-12-03).
    :param ic: The column at N.
    :param ic_shallow: The column at fN, f = min(``convergence_fractions``).
    :param d: The candidate relation.
    :param settings: Pipeline settings.
    :param weight: The lattice weight it came from (the look-elsewhere cap; None: no cap factor).
    :return: True for a dependence of the column.
    """
    H = max(abs(int(c)) for c in d)
    cap = None if weight is None else 10 ** (weight + 1)
    bar = sg.required_excess(len(d), H, settings.lattices, settings.alpha, height_cap=cap)
    r_n, r_s = ic.dot(d), ic_shallow.dot(d)
    if r_n == 0:
        e = sg.chance_excess(log10_int(ic.amax), len(d), H, sg._log10_norm(ic))
        return e > bar and r_s == 0
    if r_s == 0:
        return False
    e_n, e_s = sg.dependence_excess(ic, d), sg.dependence_excess(ic_shallow, d)
    return e_n > bar and e_s > bar and e_n > e_s


def _top_level(eigen: Optional["EigenInfo"], depth: int) -> Optional[float]:
    """
    The top exact eigen digit level at a depth.
    :param eigen: Exact eigen data, or None.
    :param depth: The walk depth N.
    :return: The top level (None without eigen data or levels).
    """
    levels = eigen.levels(depth) if eigen is not None else []
    return levels[-1] if levels else None


def _dependences(ic: IntegerColumn, ic_shallow: IntegerColumn, settings: IdentifySettings,
                 top_level: Optional[float] = None) -> List[Tuple[int, ...]]:
    """
    The column's dependences: LLL on the column alone at every :func:`dependence_weights` (warm-started ladder,
    :func:`~dreamer.utils.identification.lattice.column_relations_ladder`), each relation kept when
    :func:`is_column_dependence`.  A combination of small dependences can hold far more digits than they do (4F3(½)
    shard 2070 at depth 4000: three hold 845 digits, a combination 2396) — the ladder meets its window too.
    :param ic: The column at the fit depth N.
    :param ic_shallow: The column at the shallowest convergence depth.
    :param settings: Pipeline settings.
    :param top_level: The top exact eigen digit level at this depth, if known (caps the ladder).
    :return: The dependences, in the order found.
    """
    out: List[Tuple[int, ...]] = []
    for w, rels in lt.column_relations_ladder(ic, dependence_weights(ic, settings, top_level=top_level),
                                              backend=settings.lll_backend):
        for d in rels:
            if d not in out and is_column_dependence(ic, ic_shallow, d, settings, weight=w):
                out.append(d)
    return out


@dataclass(frozen=True)
class _Member:
    """
    One target constant of a (possibly joint) identification.
    :ivar name: Member name ("L" for a scalar target).
    :ivar expr: Its sympy value.
    :ivar value: Its value as a float (for the norm in the significance count).
    """
    name: str
    expr: sp.Expr
    value: float


@dataclass
class _Candidate:
    """
    An accepted candidate: every member passed the single-constant checks (rule S).
    :ivar joint: The canonical form (q, (p_1, …, p_m)).
    :ivar digits: Weakest member's digits at the fit depth.
    :ivar excess: Weakest member's excess.
    :ivar member_digits: Each member's digits at the fit depth.
    """
    joint: JointForm
    digits: float                                # weakest member's digits at the fit depth
    excess: float                                # weakest member's excess
    member_digits: Tuple[float, ...]

    @property
    def forms(self) -> List[Form]:
        """
        The per-member forms.
        :return: The forms (p_j, q), in member order.
        """
        q, ps = self.joint
        return [(p, q) for p in ps]


def _canonical(joint: JointForm) -> JointForm:
    """
    Integer tuples, primitive over the whole vector, oriented with the first non-zero entry of q positive.
    :param joint: (q, (p_1, …, p_m)).
    :return: The canonical joint form.
    """
    q, ps = joint
    flat = [int(x) for x in q] + [int(x) for p in ps for x in p]
    g = math.gcd(*flat) or 1
    sign = 1 if next((x for x in flat[:len(q)] if x), 1) > 0 else -1
    flat = [sign * x // g for x in flat]
    k = len(q)
    return tuple(flat[:k]), tuple(tuple(flat[k * (j + 1):k * (j + 2)]) for j in range(len(ps)))


class _Search:
    """
    Form search on one column (fit depth): acceptance checks, ladder, window steps — for m ≥ 1 members.
    """

    def __init__(self, ic: IntegerColumn, members: Sequence[_Member], deps, settings: IdentifySettings):
        """
        Starts an empty search.
        :param ic: The column at the fit depth.
        :param members: The target members.
        :param deps: The column's dependences (for the rank safeguard).
        :param settings: Pipeline settings.
        """
        self.ic, self.members, self.deps, self.settings = ic, list(members), deps, settings
        self.m = len(self.members)
        # Rule S: every member is one single-constant test, so M counts (trajectory, member) pairs.
        self.member_lattices = settings.lattices * self.m
        self.lattices = 0
        #: Most window steps — set by :func:`schedule` (one per convergence level and dependence level, plus one); this
        #: default (a k-term recurrence has at most k levels, plus one) serves callers without a schedule.
        self.step_bound = ic.k + 1
        #: Every accepted candidate (the final choice is made after ranking, see :func:`identify`).
        self.seen: Dict[JointForm, _Candidate] = {}
        #: Every weight :meth:`lll` ran (R55): the eigen rungs skip these — same column, same weight, same lattice.
        self.weights_run: set = set()

    def accept(self, joint: JointForm, hint: int) -> Optional[_Candidate]:
        """
        Structural checks → rank safeguard → significance, for EVERY member's form (p_j, q) (rule S: a genuine member
        must not carry a chance one — ``significance/`` §11).  An accepted candidate is recorded in :attr:`seen`.
        :param joint: (q, (p_1, …, p_m)) (canonicalised first).
        :param hint: Starting precision of the scoring (speed only: P doubles until the score is resolved).
        :return: The scored candidate, or None when a check fails.
        """
        joint = _canonical(joint)
        q, ps = joint
        if len(ps) != self.m or self.ic.dot(q) == 0:
            return None
        digits, excess = [], []
        for mem, p in zip(self.members, ps):
            form = (p, q)
            if lt._parallel(p, q):
                return None
            s = score(self.ic, form, mem.expr, hint)
            if s is None or is_rational_limit_form(form, self.deps, column=self.ic, digits=s.digits):
                return None
            e = sg.excess_from_score(self.ic, form, s.digits, s.den_abs, mem.value)
            H = max(abs(int(c)) for c in list(p) + list(q))
            P = max(int(s.digits), 0) + 100
            if e <= sg.required_excess(2 * len(q), H, self.member_lattices, self.settings.alpha, height_cap=pow10(P)):
                return None
            digits.append(s.digits)
            excess.append(e)
        cand = _Candidate(joint, min(digits), min(excess), tuple(digits))
        self.seen[joint] = cand
        return cand

    def _generate(self, weight: int) -> List[JointForm]:
        """
        Candidate forms holding to about ``weight`` digits, from the configured engine (LLL lattice; LIReC for a
        scalar target, homogeneous PSLQ for a joint one).
        :param weight: w.
        :return: Joint forms (q, (p_1, …, p_m)), not yet checked.
        """
        if self.settings.engine == "lirec":
            if self.m == 1:
                from dreamer.utils.identification import lirec
                return [(q, (p,)) for p, q in lirec.relations(self.ic, self.members[0].expr, weight)]
            return self._pslq_joint(weight)
        P = weight + 1
        lints = [worker_cache().lint(mem.expr, P) for mem in self.members]
        if self.m == 1:
            return [(q, (p,)) for p, q in lt.relations(self.ic, lints, P, weight, backend=self.settings.lll_backend)]
        return [(q, tuple(ps)) for q, ps in lt.joint_relations(self.ic, lints, P, weight,
                                                               backend=self.settings.lll_backend)]

    def _pslq_joint(self, weight: int) -> List[JointForm]:
        """
        The LIReC engine's joint generator: the dependency-aware homogeneous PSLQ recognition at ``weight``
        digits (at least 30).  The fit column serves as both the recognition and the verification column.
        :param weight: w.
        :return: At most one joint form; empty when recognition fails or raises.
        """
        from dreamer.configs import config
        from dreamer.utils.joint.recognition import recognise_forms
        try:
            found = recognise_forms(self.ic.a, self.ic.a, 0, {mem.name: mem.expr for mem in self.members},
                                    max(int(weight), 30), int(config.search.JOINT_PSLQ_MAX_COEFF))
        except Exception:  # noqa: BLE001 — a failed recognition is "no candidate"
            return []
        if found is None:
            return []
        return [(tuple(found.q_form), tuple(tuple(found.p_forms[mem.name]) for mem in self.members))]

    def lll(self, weight: int) -> List[_Candidate]:
        """
        One call of the candidate generator at weight w (LLL lattice, or LIReC / PSLQ at w digits), then the checks.
        :param weight: w.
        :return: Accepted candidates.
        """
        self.lattices += 1
        self.weights_run.add(weight)
        return [c for c in (self.accept(f, 2 * weight + 100) for f in self._generate(weight)) if c is not None]

    def lll_modular(self, weight: int, modulus: int) -> List[_Candidate]:
        """
        One congruence-constrained LLL call (:func:`~dreamer.utils.identification.lattice.relations_modular`), then
        the usual checks (scalar target, LLL engine only).
        :param weight: w.
        :param modulus: M.
        :return: Accepted candidates.
        """
        if self.m != 1 or self.settings.engine != "lll":
            return []
        self.lattices += 1
        P = weight + 1
        lints = [worker_cache().lint(self.members[0].expr, P)]
        forms = lt.relations_modular(self.ic, lints, P, weight, modulus, backend=self.settings.lll_backend)
        return [c for c in (self.accept((q, (p,)), 2 * weight + 100) for p, q in forms) if c is not None]

    def rank_key(self, c: _Candidate) -> float:
        """
        How candidates compare on the fit column: by excess when ``ranking`` is "excess", by digits otherwise
        (including the default "level", whose final choice is :func:`_choose_by_level`).
        :param c: A candidate.
        :return: The key (larger is better).
        """
        return c.excess if self.settings.ranking == "excess" else c.digits

    def ladder(self, weights: Sequence[int], above: Optional[float] = None,
               stop_at: Optional[float] = None, skip_run: bool = False) -> Optional[_Candidate]:
        """
        LLL at every weight, with no early stop: a weaker form (lower convergence level, smaller coefficients) can win
        the lower weights while the strong form appears only higher (4F3(½) shard 2070: 389 digits at weight 300, 4527
        at 1000), and how high depends on the column's dependences in ways no stopping rule predicted (CMF test
        2026-11-25).  LLL reductions cost ≈ 0.1 s each.
        :param weights: The weights to try.
        :param above: Skip weights at or below this many digits (a cached form already holds them).
        :param stop_at: Stop once a form holds this many digits (the top eigen level: no form converges faster).
        :param skip_run: Skip weights this search already ran (:attr:`weights_run`): the same weight on the same column
            gives the same lattice and the same candidates, so the repeat cannot change the result (R55).
        :return: The best-ranked accepted candidate seen so far, or None.
        """
        for w in sorted(set(weights)):
            if skip_run and w in self.weights_run:
                continue
            if stop_at is not None and any(c.digits >= stop_at for c in self.seen.values()):
                break
            if above is None or w > above:
                self.lll(w)
        return max(self.seen.values(), key=self.rank_key) if self.seen else None

    def window(self, best: _Candidate, steps: Optional[int] = None, stop_at: Optional[float] = None) -> _Candidate:
        """
        Window steps from the best-ranked form: LLL at weight = its digits + :func:`step_margin`, until no better-ranked
        form appears (at most ``step_bound`` steps).  Starting from the form with the most digits instead can start
        above the genuine form, from a form
        tuned along a dependence (4F3(½) shard 7590 at depth 2000).
        :param best: The best-ranked candidate so far.
        :param steps: The most steps (default :attr:`step_bound`).
        :param stop_at: Stop once the best form holds this many digits (the top eigen level: no form converges faster).
        :return: The best-ranked candidate after the steps.
        """
        for _ in range(steps if steps is not None else self.step_bound):
            if stop_at is not None and best.digits >= stop_at:
                break
            w = max(int(best.digits), 0) + math.ceil(step_margin(self.ic, best.joint, self.settings))
            good = [c for c in self.lll(w)
                    if self.rank_key(c) > self.rank_key(best)]
            if not good:
                break
            best = max(good, key=self.rank_key)
        return best


def schedule(ic: IntegerColumn, ic_shallow: IntegerColumn, deps: Sequence[Sequence[int]], levels: Sequence[float],
             settings: IdentifySettings, depth: Optional[int] = None) -> Tuple[List[int], int]:
    """
    The LLL weights of one fit depth and the window-step bound, derived from the lattice model (R43; user 2026-11-30:
    "should be mathematically derived instead of hard coded: weights in LLL").

    The relation lattice (n = 2k vectors, covolume ≈ 10^w) returns a form with D digits and coefficients 10^h only for
    w ∈ (D_slow + O(h), n/(n−1)·D): above, its residual 10^(w−D) outgrows the chance vectors ≈ 10^(w/n); below, slower
    forms are shorter until their own residual outgrows its coefficients.  Measured on the 114 multi-level forms the CMF
    test sets identify (``context/investigations/identify_lll/weights/``): window end / D 1.06–1.20 against n/(n−1) =
    1.14–1.20, start ≈ the slower level + h + 5 digits.  Hence:
      * the column's own convergence digits (:func:`walk_correct_digits`): the column's direction converges at the
        slowest level ℓ₁, inside the slowest form's window (n·h, n/(n−1)·ℓ₁) — no fixed 30/100/300/1000 ladder;
      * the required digits at N, R (:func:`fit_depth_bar`: R itself, or R scaled from the δ depth to N minus the
        digit margin when they are counted at the δ depth): every form that can be accepted holds D ≥ R at N, so
        R < n/(n−1)·D is inside its window unless a slower form also holds R digits — needed when the column's direction converges polynomially or
        rotates while the form converges (its own digits then say nothing about the forms; big-shard row 86, 3F2
        row 28);
      * one rung per eigen level at its own digits ℓ_k, inside (ℓ_{k−1} + O(h), n/(n−1)·ℓ_k);
      * one weight above every dependence level, lv + ``digit_margin`` (forms between two dependence levels);
      * window steps from the forms found (:func:`step_margin`), at most one per level: (#eigen levels, else k — a
        k-term recurrence has at most k levels) + #dependence levels + 1.
    Measured against the fixed schedule (``weights/derived.py``): the same identifications and forms on the paper
    benchmark (54) and the multi-level set (114); LLL calls −41 % / −55 %, total time −15 % / −21 %.
    :param ic: The column at the fit depth N.
    :param ic_shallow: The column at the shallowest convergence depth.
    :param deps: The column's dependences.
    :param levels: The exact eigen digit levels at N (empty without eigen data).
    :param settings: Pipeline settings (``digit_margin``, the required digits).
    :param depth: The fit depth N (needed when the required digits are counted at the δ depth; None = R itself).
    :return: (weights, window-step bound).
    """
    m = settings.digit_margin
    s = walk_correct_digits(ic_shallow, ic)
    dep_levels = dependence_levels(ic, deps, m)
    bar = settings.required_digits if depth is None else fit_depth_bar(settings, depth)
    weights = [max(int(s), 1) if s else int(m), int(bar)] + [int(lv) for lv in levels] + \
        [int(lv + m) for lv in dep_levels]
    return sorted(set(weights)), (len(levels) if levels else ic.k) + len(dep_levels) + 1


def step_margin(ic: IntegerColumn, joint: JointForm, settings: IdentifySettings) -> float:
    """
    How far above a found form's digits the next faster form becomes the shortest vector (R43, :func:`schedule`): its
    window starts where the found form's residual 10^(w − D)·|q·x| outgrows the faster form's coefficients, ≈ h_r + h
    digits above D, h = log10‖c‖ of the found form (its coefficients; the faster form's are of the same order — measured
    median start − slower level − h ≈ 5 digits), h_r = log10(‖c‖ / |q·x|), x = a / max|a| (the residual's own scale; large
    for 0/0 forms), plus ``digit_margin`` (the digits of a form are known to its noise margin).
    :param ic: The column.
    :param joint: The found form (q, (p_1, …)).
    :param settings: Pipeline settings.
    :return: The margin in digits.
    """
    q, ps = joint
    flat = [int(x) for x in q] + [int(x) for p in ps for x in p]
    h = 0.5 * math.log10(sum(x * x for x in flat))
    dq = abs(ic.dot(q))
    hr = h - (log10_int(dq) - log10_int(ic.amax)) if dq else 0.0
    return h + max(hr, 0.0) + settings.digit_margin


def reported_score(column: IntegerColumn, form: Form, constant: sp.Expr, digits_hint: Optional[float] = None,
                   with_delta: bool = False) -> Optional[FormScore]:
    """
    A form's score for the STORED result, at a precision set by the form alone (R2 (jj); user 2026-12-04: "Ok I think
    we should go with (1)").  :func:`score` starts its precision escalation from the caller's hint (cache acceptance,
    an LLL call, the held-out check use different ones) and the digits move at ≈ 10⁻¹² with the precision — a sequential
    and a concurrent shard search stored different rows.  Here the escalation starts at
    P = 2·(⌊D/100⌋·100 + 100) + 100 from the form's digits D: identical for every path unless D lies within the
    ≈ 10⁻¹² noise of a multiple of 100.
    :param column: The column.
    :param form: (p, q).
    :param constant: Target L.
    :param digits_hint: The form's digits on this column, if known (any path's value; only its hundreds are used).
    :param with_delta: Also compute δ.
    :return: The score, or None when q·v = 0.
    """
    if digits_hint is None:
        s0 = score(column, form, constant, 100)
        if s0 is None:
            return None
        digits_hint = s0.digits
    P = 2 * (math.floor(max(digits_hint, 0.0) / 100) * 100 + 100) + 100
    return score(column, form, constant, P, with_delta=with_delta)


def _reported_fields(best: _Candidate, ic_fit: IntegerColumn, ic_held: IntegerColumn, held_digits: float,
                     members: Sequence[_Member], settings: IdentifySettings) -> Dict[str, object]:
    """
    The stored numbers of a scalar identification, rescored by :func:`reported_score` (path-independent).
    :param best: The chosen candidate.
    :param ic_fit: The column at the fit depth.
    :param ic_held: The column at the held-out depth.
    :param held_digits: The form's digits at the held-out depth (any path's value; hint for the precision).
    :param members: The (single) target member.
    :param settings: Pipeline settings (``delta_depth_factor`` for the line deficit).
    :return: Keyword arguments of :class:`Identification` (digits, δ, excess, line deficit, …).
    """
    mem, form = members[0], best.forms[0]
    s_fit = reported_score(ic_fit, form, mem.expr, best.digits)
    s_held = reported_score(ic_held, form, mem.expr, held_digits, with_delta=True)
    return dict(digits_fit=s_fit.digits, digits_delta=s_held.digits, delta=s_held.delta, best_digits=s_fit.digits,
                member_digits={mem.name: s_fit.digits},
                excess=sg.excess_from_score(ic_fit, form, s_fit.digits, s_fit.den_abs, mem.value),
                line_deficit=line_deficit(s_fit.digits, s_held.digits, settings.delta_depth_factor))


def _certified_top_level(cand: _Candidate, search: "_Search", source: ColumnSource, depth: int,
                         eigen: Optional[EigenInfo], settings: IdentifySettings) -> bool:
    """
    Whether a (cached) candidate is certified to converge at the TOP exact eigen level, so that no faster form exists
    (R2 (hh); user 2026-12-03: "make sure the decision is mathematically sound and will not harm results").

    Proved part (Poincaré–Perron, distinct root moduli |λ₁| > … > |λ_k|): the column is Σ_j c_j y⁽ʲ⁾_n with
    |y⁽ʲ⁾_n| = |λ_j|ⁿ e^{o(n)}, so any form's error is a combination of the components and its digits grow at most at the
    top level log10|λ₁/λ_k| per step — the LLL ladder and rungs cannot return a faster form.  Measured part: the
    candidate's level at finite depth — its per-step digits at the held-out depth (a column it was not fitted to; the
    measure of :func:`_choose_by_level` step 3) must be nearest the top unit level, and the top level must be resolved at N,
    (u_top − u_next)·N ≥ ``digit_margin`` (a genuine form's offset is ≤ 3.8 digits, ``line_rule/``).  Not certified
    without exact eigen data, with a repeated top root, for joint targets, or when the candidate gains no digits.
    ``context/investigations/identify_lll/shard_replay/certified_p4.md``.
    :param cand: The candidate (accepted on the fit column).
    :param search: Its search (members).
    :param source: The column source (the held-out depth is walked here; the walk continues from N).
    :param depth: The fit depth N.
    :param eigen: Exact eigen data, or None.
    :param settings: Pipeline settings.
    :return: True when certified.
    """
    if eigen is None or eigen.top_tie or not eigen.unit_levels or search.m != 1:
        return False
    u = list(eigen.unit_levels)
    if len(u) > 1 and (u[-1] - u[-2]) * depth < settings.digit_margin:
        return False
    d_held = round(settings.delta_depth_factor * depth)
    col = source([d_held]).get(d_held)
    if col is None:
        return False
    s = score(IntegerColumn.from_rationals(col), cand.forms[0], search.members[0].expr,
              int(2 * cand.digits * settings.delta_depth_factor) + 100)
    if s is None or not s.digits > cand.digits:
        return False
    per_step = s.digits / d_held
    return min(range(len(u)), key=lambda k: abs(u[k] - per_step)) == len(u) - 1


REQUIRED_DIGITS_AT = ("fit", "delta")
#: Identification engines and rankings (the config's allowed values, ``identification.ENGINE`` / ``RANKING``).
ENGINES = ENGINE_CHOICES
RANKINGS = RANKING_CHOICES


def required_digits_depth(settings: IdentifySettings, depth: int) -> int:
    """
    The depth at which the required digits are counted for fit depth N (R85 scope 4).
    :param settings: Pipeline settings (``required_digits_at``, ``delta_depth_factor``, ``engine``).
    :param depth: The fit depth N.
    :return: N for "fit" (and for the LIReC engine, which reads δ at N); round(``delta_depth_factor``·N) — the depth
        the held-out column is walked to and δ read at — for "delta".
    """
    if settings.required_digits_at == "fit" or settings.engine == "lirec":
        return int(depth)
    return round(settings.delta_depth_factor * depth)


def fit_depth_bar(settings: IdentifySettings, depth: int) -> float:
    """
    The digits a form must hold at the fit depth N to be a candidate for the required digits (R85 scope 4).

    "fit": ``required_digits`` itself.  "delta": the bar R is counted at the δ depth N_δ (:func:`required_digits_depth`);
    a genuine form's digits run on a line through the origin up to a constant offset of a few digits (the line rule,
    ``line_margin``; ≤ 3.8 digits measured), so a form that will hold R at N_δ holds ≈ R·N/N_δ at N.  The bar is that
    value minus ``digit_margin``: below it the form cannot hold R at N_δ (up to faster-than-linear growth, which the
    next rung then sees), so the held-out walk is skipped and the ladder goes deeper, as in "fit" mode.  The bar only
    decides whether the held-out column is worth walking and where the required-digits LLL weight sits (a form with
    D digits at N lies in the LLL window (…, n/(n−1)·D); R itself is above it when R > n/(n−1)·R·N/N_δ); acceptance
    is decided by the digits at N_δ.
    :param settings: Pipeline settings.
    :param depth: The fit depth N.
    :return: The bar in digits at N.
    """
    counted = required_digits_depth(settings, depth)
    if counted == depth:
        return settings.required_digits
    return max(settings.required_digits * depth / counted - settings.digit_margin, 0.0)


def holds_required(settings: IdentifySettings, digits_fit: float, digits_held: Optional[float]) -> bool:
    """
    Whether a chosen form holds the required digits where they are counted.
    :param settings: Pipeline settings.
    :param digits_fit: Its (weakest member's) digits at the fit depth.
    :param digits_held: Its (weakest member's) digits on the held-out column at the δ depth (None: not measured).
    :return: True when it holds them.
    """
    if settings.required_digits_at == "delta" and settings.engine != "lirec":
        return digits_held is not None and digits_held >= settings.required_digits
    return digits_fit >= settings.required_digits


def _can_reach(winner: _Candidate, search: "_Search", cols, depths, settings: IdentifySettings) -> bool:
    """
    Whether the chosen form can still reach ``required_digits`` within the depth ladder: its digits grow at most
    linearly with depth (each step multiplies the error by a bounded factor; sub-exponential convergence grows
    slower), so the slope between the shallowest checked depth and N, extended to the depth where the deepest rung
    counts the digits (:func:`required_digits_depth`: the deepest fit depth, or its δ depth), is an upper
    estimate — for every member (the weakest decides).  Saves the deeper walks of slow trajectories (e.g.
    Gompertz-class, ≈ 54 digits at 1000).
    :param winner: The chosen (or strongest) candidate.
    :param search: Its search (members).
    :param cols: depth → integer column of the checked depths.
    :param depths: The checked depths, ascending.
    :param settings: Pipeline settings.
    :return: False when even that estimate stays below the required digits, and always at the deepest rung (no deeper
        walk is left: the digits measured there are final, so the reason is ``low precision``).
    """
    shallow, n = depths[0], max(depths)
    if n >= max(settings.depth_ladder):
        return False
    reach = math.inf
    for mem, form, d_n in zip(search.members, winner.forms, winner.member_digits):
        s_low = score(cols[shallow], form, mem.expr, 2 * max(int(d_n), 1) + 100)
        if s_low is None:
            continue
        slope = (d_n - s_low.digits) / (n - shallow)
        last = required_digits_depth(settings, max(settings.depth_ladder))
        reach = min(reach, d_n + max(slope, 0.0) * (last - n))
    return reach >= settings.required_digits


def walk_correct_digits(ic_shallow: IntegerColumn, ic: IntegerColumn) -> Optional[int]:
    """
    The walk's correct digits at N (main's ``_walk_correct_digits``): the worst relative change of the column ratios
    a_i / a_ref (ref = the first non-zero entry) between the shallow depth and N — the shallower column is the less
    accurate one, so this bounds N's error from above.
    :param ic_shallow: The column at the shallow (convergence-check) depth.
    :param ic: The column at N.
    :return: ⌊−log10 (worst relative change)⌋, or None for an unchanged or degenerate column.
    """
    from flint import fmpq                  # exact reduced rationals like Fraction, with FLINT's fast gcd
    a, b = ic.fmpz_entries, ic_shallow.fmpz_entries
    ref = next((i for i, x in enumerate(a) if x != 0), None)
    if ref is None or b[ref] == 0:
        return None
    worst = fmpq(0)
    for i in range(len(a)):
        if i == ref or a[i] == 0:
            continue
        deep, shallow = fmpq(a[i], a[ref]), fmpq(b[i], b[ref])
        worst = max(worst, abs((shallow - deep) / deep))
    if worst == 0:
        return None
    return math.floor(log10_int(int(worst.q)) - log10_int(int(worst.p)))


def line_tolerance(settings: "IdentifySettings", form: Form) -> Optional[float]:
    """
    The largest line deficit a form may have: ``line_margin`` + (``delta_depth_factor`` − 1)·log10 H, H = its largest
    |coefficient| (None when the rule is off).  A genuine form's digits run s·d + b with a constant offset b that grows
    with its coefficient size (b ≲ log10 H), and the deficit of a constant offset is (factor − 1)·b (user 2026-11-28;
    6F5(1) ζ(5): H 10^65.5, deficit 13–15 at N = 500…2000, the same form; tuned forms: 3F2(½) shard 13 H 10^471
    deficit 350 > 128, 4F3(½) shard 7590 H 10^11 deficit ≈ 31 > 13).
    :param settings: Pipeline settings.
    :param form: (p, q).
    :return: The tolerance in digits, or None.
    """
    if settings.line_margin is None:
        return None
    H = max(abs(int(x)) for f in form for x in f)
    return settings.line_margin + (settings.delta_depth_factor - 1) * math.log10(max(H, 1))


def held_settings(settings: "IdentifySettings", depth: int) -> "IdentifySettings":
    """
    The settings for the held-out comparisons at fit depth N, with ``delta_depth_factor`` set to the ratio of the depth
    actually walked, round(factor·N)/N.  The line rule compares D(held) with factor·D(N); when factor·N is not an
    integer the walked depth is up to half a step off, which is a false deficit of half a step's digits (6F5 ζ(5) at
    N = 250: 27 digits, rejected).
    :param settings: Pipeline settings.
    :param depth: The fit depth N.
    :return: ``settings`` with the exact held-out ratio (the same object when factor·N is an integer).
    """
    d_depth = round(settings.delta_depth_factor * depth)
    if d_depth == settings.delta_depth_factor * depth:
        return settings
    return dataclasses.replace(settings, delta_depth_factor=d_depth / depth)


def line_deficit(digits_fit: float, digits_held: float, factor: float) -> float:
    """
    Digits a form misses at the held-out depth against the line through the origin and its digits at the fit depth N:
    factor·D(N) − D(factor·N).  ≈ 0 for a genuine form (digits s·d + b give 0.25·b with a prefactor b of a few
    digits); a form tuned to N misses its tuning (×1.25); faster-than-linear growth gives a negative deficit.
    :param digits_fit: D(N).
    :param digits_held: D at the held-out depth.
    :param factor: Held-out depth / N.
    :return: The deficit (digits).
    """
    return factor * digits_fit - digits_held


@dataclass(frozen=True)
class _Held:
    """
    A candidate on the held-out column (or, for the LIReC engine, on the fit column).
    :ivar digits: Weakest member's digits.
    :ivar delta: δ (scalar target; None when not computed).
    :ivar deficit: Largest member line deficit.
    :ivar log_den: log10 of the reduced denominator of p·v/q·v (scalar target; None when not computed).
    """
    digits: float
    delta: Optional[float]
    deficit: float
    log_den: Optional[float]


def _held_scores(ic_held: IntegerColumn, cand: _Candidate, members: Sequence[_Member],
                 settings: IdentifySettings, with_delta: bool = True) -> Optional[_Held]:
    """
    The held-out gain and significance of one candidate (every member gains digits at the deeper column and holds
    significantly for one fixed vector), WITHOUT the line rule; None when that fails.
    :param ic_held: The column at the held-out depth.
    :param cand: The candidate.
    :param members: The target members.
    :param settings: Pipeline settings (held-out ratio from :func:`held_settings`).
    :param with_delta: Also compute δ and the reduced denominator (a gcd of huge integers); False leaves them None.
    :return: The held-out scores, or None.
    """
    fixed_bar = math.log10(settings.lattices * len(members) / settings.alpha)
    digits, delta, deficit, log_den = [], None, -math.inf, None
    for mem, form, d_fit in zip(members, cand.forms, cand.member_digits):
        s = score(ic_held, form, mem.expr, int(2 * d_fit * settings.delta_depth_factor) + 100,
                  with_delta=with_delta and len(members) == 1)
        if s is None or not s.digits > d_fit:
            return None
        if sg.excess_from_score(ic_held, form, s.digits, s.den_abs, mem.value) <= fixed_bar:
            return None
        deficit = max(deficit, line_deficit(d_fit, s.digits, settings.delta_depth_factor))
        digits.append(s.digits)
        delta = s.delta
        if s.denominator:
            log_den = log10_int(abs(int(s.denominator)))
    return _Held(min(digits), delta, deficit, log_den)


def _held_out(ic_held: IntegerColumn, cand: _Candidate, members: Sequence[_Member], settings: IdentifySettings,
              depth: int):
    """
    The held-out check of one candidate on the deeper column: every member gains digits there and holds
    significantly for one fixed vector (no look-elsewhere).
    Then the line rule: every member's deficit (:func:`line_deficit`) is at most its :func:`line_tolerance`.
    :param ic_held: The column at the held-out depth.
    :param cand: The candidate.
    :param members: The target members.
    :param settings: Pipeline settings (held-out ratio from :func:`held_settings`).
    :param depth: The held-out depth (the depth of the joint δ row).
    :return: ``(digits, delta, deficit)`` — weakest member's digits, δ (scalar δ for m = 1; RD's joint δ otherwise)
        and the largest member deficit — or None when the check fails.
    """
    fixed_bar = math.log10(settings.lattices * len(members) / settings.alpha)
    digits, delta, deficit = [], None, None
    for mem, form, d_fit in zip(members, cand.forms, cand.member_digits):
        s = score(ic_held, form, mem.expr, int(2 * d_fit * settings.delta_depth_factor) + 100,
                  with_delta=len(members) == 1)
        if s is None or not s.digits > d_fit:
            return None
        if sg.excess_from_score(ic_held, form, s.digits, s.den_abs, mem.value) <= fixed_bar:
            return None
        b = line_deficit(d_fit, s.digits, settings.delta_depth_factor)
        deficit = b if deficit is None else max(deficit, b)
        tol = line_tolerance(settings, form)
        if tol is not None and b > tol:
            return None
        digits.append(s.digits)
        delta = s.delta
    if len(members) > 1:
        from dreamer.utils.joint.approximation import primitive_vector, score_vector
        q, ps = cand.joint
        vec = primitive_vector([ic_held.dot(q)] + [ic_held.dot(p) for p in ps])
        try:
            delta = float(score_vector(depth, vec, [mem.expr for mem in members]).delta)
        except Exception:  # noqa: BLE001 — a joint δ that cannot be resolved is "no δ"
            delta = None
    return min(digits), delta, deficit


def _nearest_points(x: Sequence[int], basis: Sequence[Sequence[int]]) -> List[List[int]]:
    """
    x − k·B for k = round(Babai coefficients) + {−1, 0, 1}^r when B has r ≤ 3 vectors; Babai's point only for more.
    :param x: Integer vector.
    :param basis: Linearly independent integer vectors B (may be empty).
    :return: The points (x itself for an empty basis).
    """
    import itertools
    if not basis:
        return [list(x)]
    B = sp.Matrix([list(b) for b in basis])
    c = (B * B.T).inv() * B * sp.Matrix(list(x))
    k0 = [int(sp.floor(v + sp.Rational(1, 2))) for v in c]
    steps = itertools.product((-1, 0, 1), repeat=len(basis)) if len(basis) <= 3 else [(0,) * len(basis)]
    out = []
    for st in steps:
        k = [a + b for a, b in zip(k0, st)]
        out.append([int(x[t]) - sum(kk * b[t] for kk, b in zip(k, basis)) for t in range(len(x))])
    return out


def canonical_mod(x: Sequence[int], basis: Sequence[Sequence[int]], backend: Optional[str] = None) -> List[int]:
    """
    The canonical member of the coset x + Λ, Λ = the integer span of ``basis``: the smallest Euclidean norm (exact CVP on
    an LLL-reduced basis), ties broken by the lexicographically smallest vector (every lattice point at the same exact
    distance is enumerated).  A function of the coset only — any member gives the same output (R44 (d)).
    :param x: Integer vector.
    :param basis: Integer vectors spanning Λ (may be dependent or empty).
    :param backend: LLL backend of the basis reduction (:func:`~dreamer.utils.identification.lattice.lll_reduce`).
    :return: The canonical member.
    """
    x = [int(v) for v in x]
    rows = lt.reduce_rows(basis, backend) if basis else []
    if not rows:
        return x
    from fpylll import GSO, Enumeration, IntegerMatrix
    from fpylll.fplll.enumeration import EnumerationError

    def residual(c):
        """
        x minus the lattice point with coefficients ``c`` in the reduced basis.
        :param c: Integer coefficients.
        :return: The coset member.
        """
        return [x[j] - sum(int(ci) * rows[i][j] for i, ci in enumerate(c)) for j in range(len(x))]

    # an upper bound: the lattice point at the rounded projection coefficients (exact rationals)
    Bs = sp.Matrix(rows)
    c0 = [int(sp.floor(v + sp.Rational(1, 2))) for v in (Bs * Bs.T).inv() * Bs * sp.Matrix(x)]
    best = residual(c0)
    M = GSO.Mat(IntegerMatrix.from_matrix(rows))
    M.update_gso()
    target = M.from_canonical(tuple(float(t) for t in x))
    # enumeration distances leave out x's component orthogonal to Λ (the same for every coset member)
    try:
        nearest = Enumeration(M, nr_solutions=1).enumerate(0, len(rows), float(sum(t * t for t in best)) + 1.0, 0,
                                                           target=target)
        radius = nearest[0][0] * (1 + 1e-9) + 1e-6
        sols = Enumeration(M, nr_solutions=2 ** (len(rows) + 3)).enumerate(0, len(rows), radius, 0, target=target)
    except EnumerationError:
        sols = []
    cands = [residual([round(t) for t in coeffs]) for _, coeffs in sols] + [best]
    n_min = min(sum(t * t for t in r) for r in cands)
    return min(r for r in cands if sum(t * t for t in r) == n_min)


def _exact_canonical(search: "_Search", win: _Candidate, columns: Sequence[IntegerColumn]) -> _Candidate:
    """
    The chosen form moved to the canonical member of its class modulo the EXACT column dependences (d·a = 0 on every
    given column): p and q each by :func:`canonical_mod`, then normalised (primitive, sign) until stable.  Exactly
    equivalent forms have the same ratio p·v/q·v at every depth — same digits, reduced denominator and δ — so the
    checks are unchanged (smaller coefficients only strengthen significance); the report no longer depends on which
    member the candidate pool or the digit margin produced (z3-apery, R44 (d)).  Scalar targets only.
    :param search: The search (dependences, members; the moved form is re-accepted through it).
    :param win: The chosen candidate.
    :param columns: The columns on which a dependence must be exact.
    :return: The canonical candidate, or ``win`` when nothing moves or the moved form is not accepted.
    """
    exact = [list(d) for d in search.deps if all(c.dot(d) == 0 for c in columns)]
    if not exact or search.m != 1:
        return win
    joint = win.joint
    for _ in range(4):
        q, (p,) = joint
        b = search.settings.lll_backend
        nxt = _canonical((tuple(canonical_mod(q, exact, b)), (tuple(canonical_mod(p, exact, b)),)))
        if nxt == joint:
            break
        joint = nxt
    if joint == win.joint:
        return win
    c = search.accept(joint, int(2 * win.digits) + 100)
    return c if c is not None else win


def _choose_by_level(search: "_Search", ics: Dict[int, IntegerColumn], ic_held: IntegerColumn, depth: int,
                     d_depth: int, settings: IdentifySettings,
                     unit_levels: Sequence[float] = ()) -> Optional[Tuple[_Candidate, _Held]]:
    """
    The "level" choice (scalar target): a form that is a property of the trajectory's recurrence, the same at every
    fit depth once it holds the required digits (user 2026-11-26: "only the linear recurrence the trajectory produces
    describes the approximation and not the current depth"; depth scan + prototype,
    ``context/investigations/identify_lll/family/``).  Margins are ``digit_margin`` (10 digits).

    1. **Held-out-guided weights.**  A candidate the line rule rejects (tuned to N) drops back at the held-out depth to
       the digits of the genuine form it was tuned from, so that form holds ≈ D(1.25N)/1.25 at N: LLL at that weight
       − margin (4F3(½) shard 7590: the genuine form hidden behind forms with coefficients ≈ 10^11).
    2. **Family lattice.**  The LLL-reduced basis (plain norm) of all accepted candidates and the dependences lifted to
       (d, 0), (0, d) joins the candidates: short members LLL did not return at this depth.
    3. **Top convergence level.**  Among candidates passing the held-out check, the line rule and the convergence
       check: the digits gained from N to 1.25N; keep the gains within the margin of the largest (one level: the same
       rate, gains differing by prefactor noise only; 4F3(½) shard 4830: 10.3 against 10.0 digits/step — the excess
       ranking chose the slower form at shallow depths).  Measured over the span N → 1.25N, not extrapolated: two
       forms of one level gained 7975.5 and 7967.8 digits·(rate × 1.25N) at depth 8000 but within 2 digits over the span.
       With the exact eigen levels (``unit_levels``, pFq) each candidate is assigned to its nearest level by its digits
       per step at 1.25N instead, so close levels separate at every depth (4F3(½) shard 4140: 3.0363 and 3.0622
       digits/step, 8 digits apart over the span at N = 1000).
    4. **Reduced denominator, then size.**  In the level: the smallest reduced denominator of p·v/q·v at 1.25N (= the
       best δ; user's decision "pick one with better delta at 1.25N") when smaller by more than the margin, else the
       smallest height, then a fixed order.
    LLL once more at the level's digits − margin: the level's small members (a level can hold several forms).
    5. **One fixed representative.**  p and q are each moved to the nearest points of the lattice of the dependences
       the form absorbs (holding ≥ its digits − margin): the smallest reduced denominator (> margin), then the
       smallest Euclidean norm (4F3(1) shard 1838: four trajectories, four equivalent p, q → one form).  Then the
       canonical member modulo the EXACT dependences (:func:`_exact_canonical`): the same form whatever the pool or the
       margin.
    6. **Best δ across the levels** (R97, user 2026-12-24: "We always want to store the form which gives the best
       delta for the ray (provided by the LLL identification process)").  Every slower convergence level of the passing
       candidates that hold the required digits (:func:`holds_required`) gets its own representative by step 4
       (levels: the exact eigen level; else a slower level must hold more than the margin fewer digits on the held-out
       column than the top level, and the levels are clusters of held-out digits — a candidate holding the top level's
       digits there is the top level's form tuned at N, whose gain N → 1.25N is low only because its digits at N are
       inflated: kite cache …ffbd3e5f, a 10^139.5 copy of the 10^3.1 form with 10.8 extra digits at N won by +0.0001,
       gcd noise; ``big_coeff/README.md`` of the study).  The stored form is the representative with the
       highest δ at 1.25N, the smallest coefficients only for an exact tie (:func:`_best_delta_across_levels`; user
       2026-12-24: "Coefficients of 11 digits are completely fine. We need to choose the best delta ones. The LLL
       identification should already remove the 1000s of digits of coefficients forms we want to ignore" — the held-out
       check, line rule and significance do); a slower level's pick then gets step 5 (kept if it still holds the required digits, and compared with the top
       level's representative once more).  A slower level can have the higher δ: a large gcd(P, Q) makes its reduced
       denominator grow more slowly (kite …d4a04: 11.57 against 12.74 digits/step, δ −0.394 against −0.506; genuine
       to depth 8000).  Step 4 stays inside a level: there a smaller-δ form with the smaller denominator never lost δ deep (0 of 141 picks; the δ-first
       picks had coefficients 10^15–10^36 and a shallow advantage decaying as 1/N).  The top level's representative
       is always a choice, so a row's δ never drops; a trajectory with one level is unchanged.
       Study: ``context/investigations/search_speed/r97_form_choice/README.md`` (rule ``LV``).
    7. **Deep prime powers** (R95 ``lampq``, ``common_factor_powers`` with ``"cells"``): one relation LLL per plateau
       end of each deep small-prime power (:func:`~dreamer.utils.identification.common_factor.search_prime_powers`);
       a returned form replaces the choice only with a higher δ at 1.25N and a reduced denominator smaller by more
       than the margin (then step 5 on it), so the stored δ never drops (user 2026-12-25: "delta must never become
       worse").  Study: ``context/investigations/search_speed/r97_form_choice/r95_prime_power/COST.md``.
    :param search: The search at the fit depth (its accepted candidates; more LLL calls run through it).
    :param ics: depth → integer column of the checked depths.
    :param ic_held: The column at the held-out depth.
    :param depth: The fit depth N.
    :param d_depth: The held-out depth.
    :param settings: Pipeline settings (held-out ratio from :func:`held_settings`).
    :param unit_levels: Exact digit levels per step (empty without eigen data).
    :return: The chosen candidate and its held-out scores, or None when no candidate passes.
    """
    members, m_digits = search.members, settings.digit_margin
    factor = settings.delta_depth_factor
    cache: Dict[JointForm, Optional[_Held]] = {}

    def held(c: _Candidate) -> Optional[_Held]:
        """
        Held-out scores of a candidate (memoised).
        :param c: A candidate.
        :return: Its :class:`_Held`, or None when it fails the held-out gain or significance.
        """
        if c.joint not in cache:
            cache[c.joint] = _held_scores(ic_held, c, members, settings)
        return cache[c.joint]

    def passes(c: _Candidate) -> bool:
        """
        Held-out check, line rule (largest member tolerance) and convergence of every member.
        :param c: A candidate.
        :return: True when all pass.
        """
        h = held(c)
        tol = None if h is None else max((line_tolerance(settings, f) for f in c.forms),
                                         key=lambda t: -math.inf if t is None else t)
        return (h is not None and (tol is None or h.deficit <= tol)
                and all(form_converges(ics, f, settings.limit_diff_bound) for f in c.forms))

    def rate(c: _Candidate) -> float:
        """
        Digits gained per step from N to the held-out depth.
        :param c: A candidate that passes the held-out check.
        :return: The rate.
        """
        return (held(c).digits - c.digits) / (d_depth - depth)

    columns = list(ics.values()) + [ic_held]
    # 1. held-out-guided weights
    guided = set()
    for c in list(search.seen.values()):
        h = held(c)
        tol = line_tolerance(settings, c.forms[0])
        if h is not None and h.deficit > (m_digits if tol is None else tol):
            guided.add(int(h.digits / factor - m_digits))
    for w in sorted(guided)[-3:]:
        search.lll(w)
    # 2. family lattice
    q0, (p0,) = next(iter(search.seen.values())).joint
    m = len(p0)
    rows = [list(c.joint[1][0]) + list(c.joint[0]) for c in search.seen.values()]
    rows += [list(d) + [0] * m for d in search.deps] + [[0] * m + list(d) for d in search.deps]
    hint = int(2 * max(c.digits for c in search.seen.values())) + 100
    for v in lt.reduce_rows(rows, search.settings.lll_backend):
        for u in (v, [-x for x in v]):
            if search.accept((tuple(u[m:]), (tuple(u[:m]),)), hint) is not None:
                break
    # 3. top convergence level; one LLL call at the level's own digits − margin returns its small members (4F3(½)
    # shard 690 at depth 8000: two forms of one level, only the larger returned by the other weights)
    def exact_level(c: _Candidate) -> int:
        """
        Index of the exact eigen level nearest the candidate's digits per step at the held-out depth.
        :param c: A candidate that passes the held-out check.
        :return: The level index.
        """
        per_step = held(c).digits / d_depth
        return min(range(len(unit_levels)), key=lambda k: abs(unit_levels[k] - per_step))

    def top_level() -> List[_Candidate]:
        """
        The passing candidates of the top convergence level (by exact level, or by rate within the margin).
        :return: The candidates (empty when none passes).
        """
        pool = [c for c in search.seen.values() if passes(c)]
        if not pool:
            return []
        if unit_levels:
            top_k = max(exact_level(c) for c in pool)
            return [c for c in pool if exact_level(c) == top_k]
        top = max(rate(c) for c in pool)
        return [c for c in pool if (top - rate(c)) * (d_depth - depth) <= m_digits]
    level = top_level()
    if not level:
        return None
    search.lll(int(min(c.digits for c in level) - m_digits))
    level = top_level()
    # congruence-constrained calls at the level's weight: same-level forms whose P, Q share lcm(1, …, kN) (best δ;
    # ledger R2 (z) — the general common-factor structure per CMF is open research, see common_factor/)
    if level and settings.modular_lcm_factors:
        w = int(min(c.digits for c in level) - m_digits)
        for k in settings.modular_lcm_factors:
            search.lll_modular(w, math.lcm(*range(1, int(k * depth) + 1)))
        level = top_level()
    # common-factor cells measured from the column (R95; CMF-independent): same-level forms whose P, Q share a cell's
    # modulus — every form still goes through accept and this level choice
    if level and settings.common_factor_search == "cells":
        from dreamer.utils.identification import common_factor
        if common_factor.search_cells(search, level, int(min(c.digits for c in level) - m_digits), depth):
            level = top_level()
    # small integer combinations (coefficients −1, 0, 1) of the level's reduced basis: LLL returns a basis of the
    # level, not necessarily its member with the smallest coefficients (4F3(½) shard 4830: three forms of one level,
    # 10^7.49 / 10^7.6 / 10^7.71, the smallest missing at some depths)
    basis = lt.reduce_rows([_flat(c) for c in level], search.settings.lll_backend)
    if 1 < len(basis) <= 4:
        import itertools
        hint = int(2 * max(c.digits for c in level)) + 100
        for ks in itertools.product((-1, 0, 1), repeat=len(basis)):
            v = [sum(k * b[t] for k, b in zip(ks, basis)) for t in range(2 * m)]
            if any(v[m:]):
                search.accept((tuple(v[m:]), (tuple(v[:m]),)), hint)
        level = top_level()
    def smallest(cands: Sequence[_Candidate]) -> _Candidate:
        """
        Step 4 for the candidates of one level: the smallest reduced denominator, then size.
        :param cands: The level's candidates (non-empty, all passing).
        :return: The chosen candidate.
        """
        return _smallest(cands, held, m_digits, key=lambda c: (_height(c), _flat(c)))

    def represent(win: _Candidate) -> _Candidate:
        """
        Step 5: one fixed representative along the absorbed dependences, then the canonical member modulo the exact
        ones.
        :param win: The level's step-4 choice.
        :return: The representative.
        """
        absorbed = [list(d) for d in search.deps if _dep_digits(search.ic, d) >= win.digits - m_digits]
        if absorbed:
            basis = lt.reduce_rows(absorbed, search.settings.lll_backend)
            reps = [win]
            for p in _nearest_points(win.joint[1][0], basis):
                for q in _nearest_points(win.joint[0], basis):
                    if not any(q) or (tuple(q), (tuple(p),)) == win.joint:
                        continue
                    c = search.accept((tuple(q), (tuple(p),)), int(2 * win.digits) + 100)
                    if c is not None and abs(c.digits - win.digits) <= m_digits and passes(c):
                        reps.append(c)
            win = _smallest(reps, held, m_digits, key=lambda c: (sum(x * x for x in _flat(c)), _flat(c)))
        return _exact_canonical(search, win, columns)

    def slower_levels(pool: Sequence[_Candidate]) -> List[List[_Candidate]]:
        """
        The candidates of the levels below the top one, grouped by level as step 3 measures it.
        :param pool: Passing candidates outside the top level.
        :return: One list per level (exact level, else clusters of held-out digits from the most down: a new level
            when a candidate holds more than the margin fewer digits than the cluster's first member).
        """
        if unit_levels:
            by_level: Dict[int, List[_Candidate]] = {}
            for c in pool:
                by_level.setdefault(exact_level(c), []).append(c)
            return [by_level[k] for k in sorted(by_level, reverse=True)]
        groups: List[List[_Candidate]] = []
        for c in sorted(pool, key=lambda c: (-held(c).digits, _flat(c))):
            if groups and held(groups[-1][0]).digits - held(c).digits <= m_digits:
                groups[-1].append(c)
            else:
                groups.append([c])
        return groups

    # 4. reduced denominator, then size; 5. one fixed representative
    win = represent(smallest(level))
    # 6. best δ across the levels (R97): step 4 per slower level, step 5 on the pick only (the study's rule LV; step 5
    # on every level would add ≈ 2 s of scoring to a 27 s kite row and changed no pick there)
    top_cands = top_level()
    top = {c.joint for c in top_cands} | {win.joint}
    # a slower level holds fewer digits on the held-out column than the top level, by more than the margin; a candidate
    # holding the top level's digits there is the top level's form tuned at N (its gain N → 1.25N is low only because
    # its digits at N are inflated; kite cache …ffbd3e5f: a 10^139.5 copy of the 10^3.1 form won by gcd noise)
    top_held = min(held(c).digits for c in top_cands + [win])
    pool = [c for c in list(search.seen.values())
            if c.joint not in top and passes(c) and holds_required(settings, c.digits, held(c).digits)
            and (unit_levels or held(c).digits < top_held - m_digits)]
    if pool:
        pick = _best_delta_across_levels([win] + [smallest(g) for g in slower_levels(pool)], held)
        if pick is not win:
            rep = represent(pick)
            if not holds_required(settings, rep.digits, held(rep).digits):
                rep = pick
            win = _best_delta_across_levels([win, rep], held)
    # 7. deep prime powers (R95 lampq, user 2026-12-25: "delta must never become worse"): the stored form is replaced
    # only by a form with a higher δ AND a reduced denominator smaller by more than the margin (a genuine common
    # factor, not gcd noise), after the same checks; otherwise the choice above stands
    if settings.common_factor_search == "cells" and settings.common_factor_powers:
        from dreamer.utils.identification import common_factor

        def beats(c: _Candidate) -> bool:
            hc, hw = held(c), held(win)
            return (hc is not None and hw is not None and None not in (hc.delta, hw.delta, hc.log_den, hw.log_den)
                    and hc.delta > hw.delta and hc.log_den < hw.log_den - m_digits)

        found = common_factor.search_prime_powers(search, win, int(min(c.digits for c in level) - m_digits), depth)
        better = [c for c in found if c.joint != win.joint and passes(c)
                  and holds_required(settings, c.digits, held(c).digits) and beats(c)]
        if better:
            pick = _best_delta_across_levels(better, held)
            rep = represent(pick)
            if (rep is not pick and passes(rep) and holds_required(settings, rep.digits, held(rep).digits)
                    and beats(rep) and held(rep).delta >= held(pick).delta):
                pick = rep
            win = pick
    return win, held(win)


def _best_delta_across_levels(reps: Sequence[_Candidate], held: Callable) -> _Candidate:
    """
    The last step of the "level" choice (R97): the level representative with the highest δ at 1.25N; an exact tie of δ
    goes to the smallest height, then a fixed order.  A representative without a δ is never preferred to one with a δ.
    No δ window (user 2026-12-24: "We need to choose the best delta ones"; δ windows belong to the shard best and the
    micro-climb only).
    :param reps: The level representatives (non-empty; the top level's first).
    :param held: Candidate → held-out scores (``delta``).
    :return: The chosen representative.
    """
    known = [(c, held(c).delta) for c in reps if held(c).delta is not None]
    if not known:
        return reps[0]
    return min(known, key=lambda t: (-t[1], _height(t[0]), _flat(t[0])))[0]


def _faster_level_unresolved(per_step: float, unit_levels: Sequence[float], depth: int, margin: float) -> bool:
    """
    Whether the next faster exact level is too close to the chosen form's level to be resolved at ``depth``: their
    digits differ by less than ``margin`` there (4F3(½) shard 4140 at depth 325: 3.0363 and 3.0622 digits/step, 8
    digits apart; 26 at depth 1000).
    :param per_step: The chosen form's digits per step (at the held-out depth).
    :param unit_levels: Exact digit levels per step, ascending.
    :param depth: The fit depth.
    :param margin: The digit margin.
    :return: True when a faster level is unresolved.
    """
    if not unit_levels:
        return False
    k = min(range(len(unit_levels)), key=lambda i: abs(unit_levels[i] - per_step))
    return k + 1 < len(unit_levels) and (unit_levels[k + 1] - unit_levels[k]) * depth < margin


def choose_best_delta(columns: Dict[int, IntegerColumn], forms: Sequence, constant, settings: IdentifySettings,
                      depth: int, eigen: Optional[EigenInfo] = None,
                      dependences: Optional[Sequence[Sequence[int]]] = None, own: Optional[Sequence] = None
                      ) -> Identification:
    """
    The offered form with the highest δ on one trajectory's stored columns, among those passing every check an LLL
    candidate passes — the shard consolidation pass (user 2026-11-26: "we need to ensure we still pass the checks usual
    LLL results go through"; 2026-12-05, choice A: "Do A" — the highest δ, so a row's δ never drops).  A form enters
    only if, on THESE columns, it passes the structural checks, the rank safeguard and significance at the fit depth
    (which charges for the coefficient size: a form with hundreds of digits cannot hold on a column of a few thousand),
    holds the required digits (at N or at 1.25N, ``required_digits_at``), passes the held-out gain and significance at 1.25N and the line rule, and converges
    (0.9N, 0.95N, N−1, N).  A tuned copy (:func:`_is_tuned_copy`) of the row's own form or of another passing form
    never enters (user 2026-12-31).  Then the highest δ at 1.25N (path-independent :func:`reported_score`), ties to the smallest
    height, then a fixed order.  No walk; no LLL call when ``dependences`` is given.  The cheap checks run first: the
    gcd behind δ only for forms that passed them.  Scalar targets only.
    :param columns: depth → integer column, for the convergence depths, N−1, N and the held-out depth.
    :param forms: Candidate forms (p, q).
    :param constant: Target L.
    :param settings: Pipeline settings (``required_digits``, ``delta_depth_factor``, margins).
    :param depth: The fit depth N.
    :param eigen: Exact levels (pFq, Meijer-G): only caps the dependence ladder when ``dependences`` is None.
    :param dependences: The column's dependences at N as the identification found them (skips the LLL ladder).
    :param own: The row's own form (p, q): only compared with, never returned unless also in ``forms``.
    :raises ValueError: For a joint (mapping) target.
    :return: The identification on these columns (``IDENTIFIED`` with form and δ, or the reason none passed:
        ``LOW_PRECISION`` when only the digits were short, ``HELD_OUT_FAILED`` when a candidate failed another check).
    """
    members = _members(constant)
    if len(members) != 1:
        raise ValueError("choose_best_delta: scalar targets only")
    d_depth = round(settings.delta_depth_factor * depth)
    settings = held_settings(settings, depth)
    depths = sorted({round(f * depth) for f in settings.convergence_fractions} | {depth - 1, depth})
    ics = {d: columns[d] for d in depths}
    ic, ic_held = ics[depth], columns[d_depth]
    deps = ([tuple(int(x) for x in d) for d in dependences] if dependences is not None
            else _dependences(ic, ics[depths[0]], settings, top_level=_top_level(eigen, depth)))
    search = _Search(ic, members, deps, settings)
    for p, q in forms:
        search.accept((tuple(int(x) for x in q), (tuple(int(x) for x in p),)), 2 * settings.required_digits + 100)
    bar = fit_depth_bar(settings, depth)
    ready = [c for c in search.seen.values() if c.digits >= bar]
    if not ready:
        return Identification(Reason.LOW_PRECISION, dependences=deps)
    mem = members[0]
    best = None                                          # (key, candidate, held-out digits)
    # (digits at N, held-out digits, height) of the own form and of every passing form: what a tuned copy is a copy of
    refs: List[Tuple[float, float, int]] = []
    if own is not None:
        mine = _Search(ic, members, deps, settings).accept(
            (tuple(int(x) for x in own[1]), (tuple(int(x) for x in own[0]),)), 2 * settings.required_digits + 100)
        h = None if mine is None else _held_scores(ic_held, mine, members, settings, with_delta=False)
        if h is not None:
            refs.append((mine.digits, h.digits, _height(mine)))
    passed = []                                          # (key, candidate, held-out digits)
    held_failed = False          # a candidate failed a check other than the digits (held-out, line rule, convergence)
    for c in ready:
        h = _held_scores(ic_held, c, members, settings, with_delta=False)
        if h is None:
            held_failed = True
            continue
        if not holds_required(settings, c.digits, h.digits):
            continue
        tol = line_tolerance(settings, c.forms[0])
        if tol is not None and h.deficit > tol:
            held_failed = True
            continue
        if not form_converges(ics, c.forms[0], settings.limit_diff_bound):
            held_failed = True
            continue
        s = reported_score(ic_held, c.forms[0], mem.expr, h.digits, with_delta=True)
        if s is None or s.delta is None:
            held_failed = True
            continue
        passed.append(((-s.delta, _height(c), _flat(c)), c, h.digits))
        refs.append((c.digits, h.digits, _height(c)))
    for key, c, held_digits in sorted(passed, key=lambda item: item[0]):
        if any(_is_tuned_copy((c.digits, held_digits, _height(c)), ref, factor=d_depth / depth,
                              margin=settings.digit_margin) for ref in refs):
            held_failed = True
            continue
        best = (key, c, held_digits)
        break
    if best is None:
        short = settings.required_digits_at == "delta" and not held_failed
        return Identification(Reason.LOW_PRECISION if short else Reason.HELD_OUT_FAILED, dependences=deps)
    _, win, held_digits = best
    win = _exact_canonical(search, win, list(ics.values()) + [ic_held])
    q, ps = win.joint
    return Identification(Reason.IDENTIFIED, form=(ps[0], q), joint_form=win.joint, fit_depth=depth,
                          delta_depth=d_depth, dependences=deps,
                          **_reported_fields(win, ic, ic_held, held_digits, members, settings))


def _is_tuned_copy(form: Tuple[float, float, int], other: Tuple[float, float, int], *, factor: float,
                   margin: float) -> bool:
    """
    Whether a form is another form tuned at N: it holds the other's digits on the held-out column (within ``margin``)
    while its digits at N exceed the other's by more than ``margin`` beyond what the held-out digits explain.  Such
    extra digits are noise of the fit, bought with larger coefficients, not a better approximation (kite …ffbd3e5f:
    10.8 extra digits).  A form with no larger coefficients than the other is never one.
    :param form: The form's (digits at N, held-out digits, height).
    :param other: The other form's (digits at N, held-out digits, height).
    :param factor: Held-out depth / N.
    :param margin: Digit margin.
    :return: Whether the form is a tuned copy of the other.
    """
    (fit, held, height), (other_fit, other_held, other_height) = form, other
    return (height > other_height and abs(held - other_held) <= margin
            and (fit - other_fit) - (held - other_held) / factor > margin)


def _flat(c: _Candidate) -> List[int]:
    """
    The candidate's coefficients as one list: the p's, then q.
    :param c: A candidate.
    :return: The flat integer list.
    """
    q, ps = c.joint
    return [int(x) for p in ps for x in p] + [int(x) for x in q]


def _height(c: _Candidate) -> int:
    """
    The candidate's height.
    :param c: A candidate.
    :return: Its largest |coefficient|.
    """
    return max(abs(x) for x in _flat(c))


def _smallest(cands: Sequence[_Candidate], held: Callable, margin: float, key: Callable) -> _Candidate:
    """
    The smallest reduced denominator when it is smaller by more than ``margin`` digits, else the smallest ``key``
    (among the candidates within ``margin`` of the smallest denominator, when denominators are known and differ).
    :param cands: The candidates (non-empty).
    :param held: Candidate → scores with ``log_den``.
    :param margin: Digit margin.
    :param key: Tie-break key.
    :return: The chosen candidate.
    """
    dens = [held(c).log_den for c in cands]
    if None not in dens and max(dens) - min(dens) > margin:
        cands = [c for c, d in zip(cands, dens) if d <= min(dens) + margin]
    return min(cands, key=key)


def _dep_digits(ic: IntegerColumn, d: Sequence[int]) -> float:
    """
    Digits one dependence holds (inf when exact).
    :param ic: The column.
    :param d: The dependence.
    :return: log10 max|a| − log10 |d·a|.
    """
    r = abs(ic.dot(d))
    return math.inf if r == 0 else log10_int(ic.amax) - log10_int(r)


def _members(constant) -> List[_Member]:
    """
    Scalar target → one member "L"; mapping name → value → one member per entry (a joint target).
    :param constant: A sympy value, or a mapping name → value.
    :return: The members.
    """
    if isinstance(constant, dict) or hasattr(constant, "items"):
        items = list(constant.items())
    else:
        items = [("L", constant)]
    return [_Member(str(n), sp.sympify(e), float(sp.N(sp.sympify(e), 20))) for n, e in items]


# ---------------------------------------------------------------------------------------------------------------

def _choose_at_fit(search: "_Search", ics: Dict[int, IntegerColumn], depth: int,
                   settings: IdentifySettings) -> Optional[Tuple[_Candidate, _Held]]:
    """
    The LIReC engine's choice on the fit column N (no held-out walk; user 2026-12-01: "in LIReC no need to double walk
    to 1.25N"): the steps of :func:`_choose_by_level` that need no deeper column, read at N.
    2. family lattice: the reduced basis of the accepted candidates and the dependences lifted to (d, 0), (0, d);
    4. among the converging candidates within ``digit_margin`` of the most digits (one level at N), the smallest reduced
       denominator of p·v/q·v when smaller by more than the margin, else the smallest height;
    5. one fixed representative: p, q moved to the nearest points of the lattice of the dependences the form absorbs;
       the smallest Euclidean norm among those holding its digits within the margin and converging.
    Without these the best-digits candidate is another representative of the same form (differing by a column
    dependence, δ within 0.002) on 9 of 216 multi-level trajectories (R42 README, arm A0n).
    :param search: The search at the fit depth.
    :param ics: depth → integer column of the checked depths.
    :param depth: The fit depth N.
    :param settings: Pipeline settings.
    :return: The chosen candidate and its scores at N (δ at N), or None when no candidate converges.
    """
    m_digits, ic, mem = settings.digit_margin, ics[depth], search.members[0]

    def converges(c: _Candidate) -> bool:
        """
        Whether every member's form converges (:func:`form_converges`).
        :param c: A candidate.
        :return: True when all converge.
        """
        return all(form_converges(ics, f, settings.limit_diff_bound) for f in c.forms)
    # 2. family lattice
    k = search.ic.k
    rows = [list(c.joint[1][0]) + list(c.joint[0]) for c in search.seen.values()]
    rows += [list(d) + [0] * k for d in search.deps] + [[0] * k + list(d) for d in search.deps]
    hint = int(2 * max(c.digits for c in search.seen.values())) + 100
    for v in lt.reduce_rows(rows, search.settings.lll_backend):
        for u in (v, [-x for x in v]):
            if search.accept((tuple(u[k:]), (tuple(u[:k]),)), hint) is not None:
                break
    scores: Dict[JointForm, _Held] = {}

    def at_n(c: _Candidate) -> _Held:
        """
        The candidate's scores (digits, δ, reduced denominator) at N (memoised).
        :param c: A candidate.
        :return: The scores (deficit 0).
        """
        if c.joint not in scores:
            s = score(ic, c.forms[0], mem.expr, int(2 * c.digits) + 100, with_delta=True)
            scores[c.joint] = _Held(s.digits, s.delta, 0.0,
                                    log10_int(abs(int(s.denominator))) if s.denominator else None)
        return scores[c.joint]
    # 4. one level at N, smallest reduced denominator, then height
    pool = [c for c in search.seen.values() if converges(c)]
    if not pool:
        return None
    top = max(c.digits for c in pool)
    win = _smallest([c for c in pool if top - c.digits <= m_digits], at_n, m_digits,
                    key=lambda c: (_height(c), _flat(c)))
    # 5. one fixed representative
    absorbed = [list(d) for d in search.deps if _dep_digits(search.ic, d) >= win.digits - m_digits]
    if absorbed:
        basis = lt.reduce_rows(absorbed, search.settings.lll_backend)
        reps = [win]
        for p in _nearest_points(win.joint[1][0], basis):
            for q in _nearest_points(win.joint[0], basis):
                if not any(q) or (tuple(q), (tuple(p),)) == win.joint:
                    continue
                c = search.accept((tuple(q), (tuple(p),)), int(2 * win.digits) + 100)
                if c is not None and abs(c.digits - win.digits) <= m_digits and converges(c):
                    reps.append(c)
        win = min(reps, key=lambda c: (sum(x * x for x in _flat(c)), _flat(c)))
    win = _exact_canonical(search, win, list(ics.values()))
    return win, at_n(win)


def _identify_lirec(source: ColumnSource, members: Sequence[_Member], start: list, settings: IdentifySettings,
                    eigen: Optional[EigenInfo]) -> Identification:
    """
    The LIReC engine for a scalar target (R42 "MAINCALLS-G"; user 2026-12-01: "The idea in RAW is to use LIReC in depth
    1000, if we identified and with enough digits - great, otherwise check deeper! Always we want to check convergence
    is correct").  Per depth of the ladder (the same walk, columns, frozen check and dependences as the LLL flow):

    1. the shard's cached forms (and the previous depth's form) are offered to the checks;
    2. LIReC at ``required_digits`` digits — main's call (``CONSTANT_NO_DIGITS_LOW_RES`` = 1000); no LLL weight schedule
       (ladder, eigen rungs, window steps, level-choice calls: measured, they change no LIReC answer and cost time);
    3. nothing found: main's retry at ``lirec_retry_fraction`` × the walk's correct digits s (when
       ``lirec_retry_min_digits`` ≤ s < ``required_digits``): a slow walk's forms hold ≈ s < τ·required digits, invisible
       to step 2; the form found is below the required digits and seeds the next depth (8 identifications measured);
    4. still nothing: the next depth only when the top eigen level at N is below τ·required_digits
       (:func:`lirec.visible_digits`) — a form of the trajectory may then be invisible to step 2 (3F2 shard 81 #0: 615
       digits at 1000, found at 2000); otherwise (or without eigen data) "no form", then RD's vanishing-entry fallback;
    5. a form below ``required_digits`` → the next depth, as in the LLL flow (or "low precision");
    6. the convergence check, then :func:`_choose_at_fit`; δ on the fit column (no walk to 1.25N).
    Measured (``context/investigations/identify_lll/lirec_modes/``, arm A0gnr): paper benchmark 52 identified, all with
    LLL's form; multi-level CMF test 64 (26 = LLL's form); same-load time −9 % / +2 % against main's LIReC.
    :param source: depths → exact walk columns.
    :param members: The single target member.
    :param start: The shard's cached forms as joint forms (q, (p,)).
    :param settings: Pipeline settings.
    :param eigen: Exact Poincaré data, or None.
    :return: The identification (δ and digits on the fit column).
    """
    from dreamer.utils.identification import lirec
    lattices, best_seen = 0, None
    ladder = tuple(settings.depth_ladder)
    for i, depth in enumerate(ladder):
        depths = sorted({round(f * depth) for f in settings.convergence_fractions} | {depth - 1, depth})
        cols = source(depths)
        if any(cols.get(d) is None for d in depths):
            return Identification(Reason.WALK_FAILED, lattices=lattices)
        ics = {d: IntegerColumn.from_rationals(cols[d]) for d in depths}
        if _frozen(ics):
            return Identification(Reason.FROZEN_WALK, lattices=lattices)
        ic = ics[depth]
        deps = _dependences(ic, ics[depths[0]], settings, top_level=_top_level(eigen, depth))
        vanishing = sorted({next(j for j, c in enumerate(d) if c) for d in deps if sum(1 for c in d if c) == 1}
                           | {j for j, c in enumerate(cols[depth]) if c == 0})
        search = _Search(ic, members, deps, settings)
        cached = [c for c in (search.accept(f, 2 * settings.required_digits) for f in start) if c is not None]
        search.lll(settings.required_digits)
        if not search.seen:
            s = walk_correct_digits(ics[depths[0]], ic)
            if s is not None and settings.lirec_retry_min_digits <= s < settings.required_digits:
                search.lll(int(s * settings.lirec_retry_fraction))
        lattices += search.lattices
        if not search.seen:
            levels = eigen.levels(depth) if eigen is not None else []
            if i < len(ladder) - 1 and levels and levels[-1] < lirec.visible_digits(settings.required_digits):
                continue
            return Identification(Reason.NO_FORM, lattices=lattices, dependences=deps, vanishing_entries=vanishing,
                                  best_digits=best_seen)
        most = max(search.seen.values(), key=lambda c: c.digits)
        best_seen = most.digits
        if most.digits < settings.required_digits:
            start = [most.joint]
            if not _can_reach(most, search, ics, depths, settings):
                return Identification(Reason.LOW_PRECISION, lattices=lattices, best_digits=best_seen,
                                      dependences=deps, vanishing_entries=vanishing)
            continue
        choice = _choose_at_fit(search, ics, depth, settings)
        if choice is None:
            return Identification(Reason.NOT_CONVERGING, lattices=lattices, dependences=deps,
                                  vanishing_entries=vanishing, best_digits=best_seen)
        best, h = choice
        if best.digits < settings.required_digits:
            start = [best.joint]
            if not _can_reach(best, search, ics, depths, settings):
                return Identification(Reason.LOW_PRECISION, lattices=lattices, best_digits=best_seen,
                                      dependences=deps, vanishing_entries=vanishing)
            continue
        q, ps = best.joint
        return Identification(Reason.IDENTIFIED, form=(ps[0], q), joint_form=best.joint,
                              member_digits={members[0].name: best.digits}, delta=h.delta, fit_depth=depth,
                              delta_depth=depth, digits_fit=best.digits, digits_delta=h.digits, excess=best.excess,
                              best_digits=best.digits, from_cache=best.joint in [c.joint for c in cached],
                              lattices=lattices, dependences=deps, vanishing_entries=vanishing)
    return Identification(Reason.LOW_PRECISION, lattices=lattices, best_digits=best_seen)


def identify(source: ColumnSource, constant, settings: IdentifySettings,
             cached_forms: Sequence = (), eigen: Optional[EigenInfo] = None) -> Identification:
    """
    Identify one trajectory (see the module docstring for the flow), for one constant or a joint target.
    :param source: depths → exact walk columns (None for a failed walk); may walk several depths at once and
        continue a walk from a stored checkpoint.
    :param constant: Target L (irrational), or a mapping member name → value for a joint target (one common
        denominator q, a numerator p_j per member; every member must pass every check — rule S).
    :param settings: Pipeline settings.
    :param cached_forms: The shard's known forms (P4 start): (p, q) for a scalar target, (q, (p_1, …, p_m)) for a
        joint one; never a shortcut — always followed by window steps.
    :param eigen: Exact Poincaré data when a fast specialised function exists (pFq, Meijer-G): exact tie stop, one LLL
        rung at each digit level (:func:`schedule`), an early stop of the ladder and window search at the top level, and
        the level assignment of :func:`_choose_by_level`.
    :raises ValueError: For an unknown ``engine``, ``ranking``, ``required_digits_at`` or ``common_factor_search``.
    :return: The identification (``form``/``joint_form``/``delta`` only when ``reason`` is ``IDENTIFIED``).
    """
    if settings.engine not in ENGINES:
        raise ValueError(f"unknown identification engine {settings.engine!r} (use 'lll' or 'lirec')")
    if settings.ranking not in RANKINGS:
        raise ValueError(f"unknown ranking {settings.ranking!r}")
    if settings.required_digits_at not in REQUIRED_DIGITS_AT:
        raise ValueError(f"unknown required_digits_at {settings.required_digits_at!r} (use 'fit' or 'delta')")
    from dreamer.utils.identification.common_factor import validate_mode
    validate_mode(settings.common_factor_search, "common_factor_search")
    members = _members(constant)
    if any(mem.expr.is_rational for mem in members):
        return Identification(Reason.RATIONAL_TARGET)
    # The exact tie test stops only when no root lies below the top modulus: with a lower level a form can cancel the
    # top components and converge at the next rate (user 2026-11-28: the paper's 8F7 ζ(5) trajectory has a DOUBLE
    # top root and lower roots, converges, δ −0.221; test sets: 0/35 tied trajectories without a lower level identify).
    # Such a walk may still converge, but only sub-exponentially (R55: Gompertz type 1, χ = (λ − (n+1))², solutions
    # n!·e^{±2√n}, error e^{−4√n}, 54 digits at N = 1000, δ ≈ −0.98 → −1), hence its own reason, not "not converging".
    if eigen is not None and eigen.top_tie and not eigen.unit_levels:
        return Identification(Reason.SUBEXPONENTIAL)
    joint = len(members) > 1
    start = []
    for f in cached_forms:
        if joint:
            q, ps = f
            start.append((tuple(int(x) for x in q), tuple(tuple(int(x) for x in p) for p in ps)))
        else:
            p, q = f
            start.append((tuple(int(x) for x in q), (tuple(int(x) for x in p),)))
    if settings.engine == "lirec" and not joint:
        # The LIReC engine reads δ on the fit column: the δ depth is N, so the digits are counted there in both modes.
        return _identify_lirec(source, members, start, dataclasses.replace(settings, required_digits_at="fit"), eigen)
    lattices, best_seen, last_failure = 0, None, None
    for depth in settings.depth_ladder:
        depths = sorted({round(f * depth) for f in settings.convergence_fractions} | {depth - 1, depth})
        cols = source(depths)
        if any(cols.get(d) is None for d in depths):
            return Identification(Reason.WALK_FAILED, lattices=lattices)
        ics = {d: IntegerColumn.from_rationals(cols[d]) for d in depths}
        if _frozen(ics):
            return Identification(Reason.FROZEN_WALK, lattices=lattices)

        ic = ics[depth]
        deps = _dependences(ic, ics[depths[0]], settings, top_level=_top_level(eigen, depth))
        vanishing = sorted({next(i for i, c in enumerate(d) if c) for d in deps if sum(1 for c in d if c) == 1}
                           | {i for i, c in enumerate(cols[depth]) if c == 0})
        search = _Search(ic, members, deps, settings)

        levels = eigen.levels(depth) if eigen is not None else []
        top = levels[-1] if levels else None
        # The derived schedule (R43): the column's own digits, one rung per eigen level, one weight above every
        # dependence level; window steps from the forms found (:func:`schedule`, :func:`step_margin`).
        weights, search.step_bound = schedule(ic, ics[depths[0]], deps, levels, settings, depth=depth)
        rungs = [int(lv) for lv in levels]
        cached = [c for c in (search.accept(f, 2 * settings.required_digits) for f in start) if c is not None]
        first = max(cached, key=search.rank_key) if cached else None
        # A cached form certified at the top exact eigen level: no form converges faster (Poincaré–Perron), so the
        # ladder above what it holds cannot return a faster one and is skipped (R2 (hh)).  The eigen rungs still run
        # (level ranking): the choice takes the best δ across levels (R97), so a slower level's form must be seen
        # whatever the cache holds (R106 A: a cached top-level form stored δ −0.29 against the slower level's 0).
        certified = first is not None and _certified_top_level(first, search, source, depth, eigen, settings)
        best = search.window(first, stop_at=top) if first is not None else None
        if not certified:
            # The ladder weights above what a cached form already holds (all of them without one), then window steps
            # from the best-ranked form.
            best = search.ladder(weights, above=best.digits if best is not None else None, stop_at=top)
        if settings.ranking == "level":
            # the eigen rungs always run — below what a cached form holds, past the top-level early stop and for a
            # certified form: a weight between two levels is the only one that shows the faster level's form, a
            # slower level's form may hold the best δ (R97), and forms tuned to N can hold more digits than the top
            # level (4F3(½) shard 4140 continued from 325: tuned forms with 2013 digits against the top level's 1990
            # stopped the ladder before the rungs)
            best = search.ladder(rungs, skip_run=True) or best
        best = search.window(best, stop_at=top) if best else None
        lattices += search.lattices

        if best is None:
            return Identification(Reason.NO_FORM, lattices=lattices, dependences=deps, vanishing_entries=vanishing,
                                  best_digits=best_seen)
        bar = fit_depth_bar(settings, depth)
        if settings.ranking == "level" and not joint:
            most = max(search.seen.values(), key=lambda c: c.digits)
            best_seen = most.digits
            if most.digits < bar:
                # No form holds the required digits yet (at N, or the fit-depth bar of the δ depth's digits): deeper
                # (from the strongest form), or "low precision" when even a linear extension cannot reach them —
                # before any held-out walk (Gompertz-class trajectories).
                start = [most.joint]
                if not _can_reach(most, search, ics, depths, settings):
                    return Identification(Reason.LOW_PRECISION, lattices=lattices, best_digits=best_seen,
                                          dependences=deps, vanishing_entries=vanishing)
                continue
            if not any(all(form_converges(ics, f, settings.limit_diff_bound) for f in c.forms)
                       for c in search.seen.values()):
                return Identification(Reason.NOT_CONVERGING, lattices=lattices, dependences=deps,
                                      vanishing_entries=vanishing, best_digits=best_seen)
            d_depth = round(settings.delta_depth_factor * depth)
            held = source([d_depth]).get(d_depth)
            if held is None:
                return Identification(Reason.WALK_FAILED, lattices=lattices)
            n_lll = search.lattices
            ic_held = IntegerColumn.from_rationals(held)
            hs = held_settings(settings, depth)
            choice = _choose_by_level(search, ics, ic_held, depth, d_depth, hs,
                                      eigen.unit_levels if eigen is not None else ())
            lattices += search.lattices - n_lll
            if choice is None:
                last_failure = Reason.HELD_OUT_FAILED     # tuned forms only; the genuine one may hold deeper
                start = [max(search.seen.values(), key=lambda c: c.excess).joint]
                continue
            best, h = choice
            best_seen = max(best_seen, best.digits)
            # A faster exact level within the margin of the chosen form's level at this depth: no LLL weight
            # separates forms that close, so a faster form cannot be excluded.  No deeper walk in production (user
            # 2026-11-26): identified, with a note (lower assurance; verification runs walk deeper).
            note = ("faster eigen level within the margin (unresolved at this depth)"
                    if eigen is not None and _faster_level_unresolved(h.digits / d_depth, eigen.unit_levels, depth,
                                                                      settings.digit_margin) else None)
            if not holds_required(settings, best.digits, h.digits):
                start = [best.joint]
                if not _can_reach(best, search, ics, depths, settings):
                    return Identification(Reason.LOW_PRECISION, lattices=lattices, best_digits=best_seen,
                                          dependences=deps, vanishing_entries=vanishing)
                continue
            q, ps = best.joint
            return Identification(Reason.IDENTIFIED, form=(ps[0], q), joint_form=best.joint, fit_depth=depth,
                                  delta_depth=d_depth, from_cache=best.joint in [c.joint for c in cached],
                                  lattices=lattices, dependences=deps, vanishing_entries=vanishing, note=note,
                                  **_reported_fields(best, ic, ic_held, h.digits, members, hs))
        held_ranking = settings.ranking in ("held_out_digits", "delta")
        fit_key = (lambda c: c.excess) if settings.ranking in ("excess", "level") else (lambda c: c.digits)
        ranked = sorted(search.seen.values(), key=fit_key, reverse=True)
        winner = ranked[0]
        best_seen = winner.digits
        # Choose the form first, then check its accuracy (every member ≥ required digits): a candidate tuned to the
        # fit depth may hold the required digits there while the genuine form does not yet (issue 8).  Counted at the
        # δ depth, the fit-depth bar selects the candidates here and the held-out digits decide below.
        if held_ranking:
            ready = [c for c in ranked if c.digits >= bar]
        else:
            ready = [c for c in ranked if c.digits >= bar] if winner.digits >= bar else []
        if not ready:
            start = [winner.joint]                # next rung: continue from this form (P4)
            if not _can_reach(winner, search, ics, depths, settings):
                return Identification(Reason.LOW_PRECISION, lattices=lattices, best_digits=best_seen,
                                      dependences=deps, vanishing_entries=vanishing)
            continue

        # Convergence of every member's ratio, then the held-out check in rank order; δ is read there.
        converging = [c for c in ready
                      if all(form_converges(ics, f, settings.limit_diff_bound) for f in c.forms)]
        if not converging:
            return Identification(Reason.NOT_CONVERGING, lattices=lattices, dependences=deps,
                                  vanishing_entries=vanishing, best_digits=best_seen)
        d_depth = round(settings.delta_depth_factor * depth)
        held = source([d_depth]).get(d_depth)
        if held is None:
            return Identification(Reason.WALK_FAILED, lattices=lattices)
        ic_held = IntegerColumn.from_rationals(held)
        passed = []
        for c in converging:
            res = _held_out(ic_held, c, members, held_settings(settings, depth), d_depth)
            if res is not None:
                passed.append((res, c))
                if not held_ranking:
                    break                         # rank order decided on the fit column: first that passes
        if not passed:
            # Forms tuned to N fail here; the genuine form may reach the required digits deeper (validation:
            # big-shard rows 147, 256) — continue the ladder instead of stopping.
            last_failure = Reason.HELD_OUT_FAILED
            start = [winner.joint]
            continue
        enough = [t for t in passed if holds_required(settings, t[1].digits, t[0][0])]
        if not enough:
            # Counted at the δ depth: the chosen form (held-out ranking: the one with the most held-out digits) is
            # short there — deeper, or "low precision" when even a linear extension cannot reach them.
            short = max(passed, key=lambda t: t[0][0])[1]
            start = [short.joint]
            if not _can_reach(short, search, ics, depths, settings):
                return Identification(Reason.LOW_PRECISION, lattices=lattices, best_digits=best_seen,
                                      dependences=deps, vanishing_entries=vanishing)
            continue
        passed = enough
        if settings.ranking == "held_out_digits":
            (digits_held, delta, deficit), best = max(passed, key=lambda t: t[0][0])
        elif settings.ranking == "delta":
            (digits_held, delta, deficit), best = max(passed, key=lambda t: -math.inf if t[0][1] is None else t[0][1])
        else:
            (digits_held, delta, deficit), best = passed[0]
        q, ps = best.joint
        return Identification(Reason.IDENTIFIED, form=None if joint else (ps[0], q), joint_form=best.joint,
                              member_digits={mem.name: d for mem, d in zip(members, best.member_digits)},
                              delta=delta, fit_depth=depth, delta_depth=d_depth,
                              digits_fit=best.digits, digits_delta=digits_held, excess=best.excess,
                              best_digits=best.digits, from_cache=best.joint in [c.joint for c in cached],
                              lattices=lattices, dependences=deps, vanishing_entries=vanishing,
                              line_deficit=deficit)
    if last_failure is not None:
        return Identification(last_failure, lattices=lattices, best_digits=best_seen)
    return Identification(Reason.LOW_PRECISION, lattices=lattices, best_digits=best_seen)
