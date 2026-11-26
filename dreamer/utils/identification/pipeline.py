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
4. **Column dependences** D (LLL on v alone, < 1 ms): kept when significant and growing with depth.  Used by the
   rank safeguard and reported (vanishing entries d = e_i).
5. **Form search at N**: the shard's cached forms first (P4: the best-ranked passing one, then window steps above
   it); then an LLL ladder at every weight above what that form holds (all of them without one) — the ladder
   weights, the eigen rungs, and the ladder weights shifted above EVERY digit level the column dependences hold (below a
   level the lattice sees those dependences; a form between two levels is visible only just above the lower one) — with no early stop; then window steps from the best-ranked form at
   weight = its digits + margin until no better-ranked form appears.  A candidate is accepted only if it passes, in order: structural checks (q·v ≠ 0, p ∦ q — by
   construction of :mod:`.lattice`), the rank safeguard (reject only *rational-limit* forms, rank[p; q; D] =
   rank D + 1), and significance (K·cap·M·10^−E < α).  Passing candidates are ranked as in step 7.
6. **Required digits**: the form must hold ≥ ``required_digits`` at N; otherwise the next rung of the ladder (the
   source continues the walk) — unless even a linear extension of its digit growth cannot reach them within the
   ladder.  No form at all → stop (deeper walks never rescued such trajectories); ladder exhausted → unidentified with
   reason "low precision identification" and no p, q or δ.  A held-out failure also continues to the next rung.
7. **Choice, held-out check and δ.**  Candidates are ranked (``ranking``, default by excess E: digits beyond a chance
   relation of the same coefficient size).  Along a column dependence the lattice holds a family of same-rate forms
   (the genuine one plus multiples along the dependence, larger coefficients) whose larger members are tuned to the
   fit depth N: they hold up to hundreds of digits more at N only, and have a worse δ elsewhere (row #24 as a type-1
   ray).  Excess picks the genuine member.  The chosen form must hold ``required_digits`` at N (else deeper); it is
   then scored at N_δ = 1.25·N, a column it was not fitted to: it must gain digits and hold significantly for one fixed
   vector.  δ is computed at N_δ (deeper δ is less noisy) at a precision above the form's accuracy.

Pure: everything comes from the ``source`` (depths → exact columns) and the constant; no RD handler state.
"""
import enum
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import sympy as sp

from dreamer.utils.identification import lattice as lt
from dreamer.utils.identification import significance as sg
from dreamer.utils.identification.constants import worker_cache
from dreamer.utils.identification.scoring import Form, FormScore, IntegerColumn, form_score, log10_int

ColumnSource = Callable[[Sequence[int]], Dict[int, Optional[List[sp.Rational]]]]
JointForm = Tuple[Tuple[int, ...], Tuple[Tuple[int, ...], ...]]     # (q, (p_1, …, p_m))


class Reason(str, enum.Enum):
    """Outcome of :func:`identify` (stored with the trajectory)."""
    IDENTIFIED = "identified"
    RATIONAL_TARGET = "rational target"
    WALK_FAILED = "walk failed"
    FROZEN_WALK = "frozen walk"
    NOT_CONVERGING = "not converging"
    NO_FORM = "no form"
    LOW_PRECISION = "low precision identification"
    HELD_OUT_FAILED = "held-out check failed"
    SHIFTED_START = "vanishing column entry: identified from the start shifted one step"


@dataclass(frozen=True)
class IdentifySettings:
    """Knobs of the pipeline (``search.IDENTIFY_*`` in the config)."""
    required_digits: int = 1000
    depth_ladder: Tuple[int, ...] = (1000, 2000, 4000)
    delta_depth_factor: float = 1.25
    ladder_weights: Tuple[int, ...] = (30, 100, 300, 1000)
    dependence_weights: Tuple[int, ...] = (100, 300)
    #: Window steps search at weight = best digits + margin.  Search efficiency only — acceptance is decided by the
    #: significance rule, so this is not an acceptance threshold.
    window_margin: int = 30
    max_window_steps: int = 10
    alpha: float = 1e-6
    lattices: int = 10 ** 8
    #: How accepted candidates are compared: "excess" | "digits" (fit depth) | "held_out_digits" | "delta".
    ranking: str = "excess"
    #: Candidate generator: "lll" (relation lattice at weight 10^w) | "lirec" (LIReC ``identify`` at w digits).  The
    #: rest of the pipeline is identical for both (interchangeable engines).
    engine: str = "lll"
    convergence_fractions: Tuple[float, ...] = (0.9, 0.95)
    limit_diff_bound: sp.Rational = sp.Rational(1, 10 ** 10)
    #: Held-out line rule (user 2026-11-24): reject a form whose digits over 0.9N, 0.95N, N and 1.25N lie more than this
    #: many digits above a line through the origin (a form tuned to the fit depth).  None = report the surplus only
    #: (the bound is set from the CMF validation test, ``context/investigations/identify_lll/cmf_test/``).
    line_surplus_max: Optional[float] = None


@dataclass(frozen=True)
class EigenInfo:
    """Exact Poincaré data of the trajectory (``identification.eigen``; pFq unless forced).

    ``top_tie``: the top modulus is attained by ≥ 2 roots → the column has no limit (or converges sub-exponentially):
    stopped before any LLL.  ``unit_levels``: digit levels per walk step, log10|λ1/λk| for each distinct lower modulus
    (ascending); at depth N a form of level k holds ≈ N·unit_levels[k] digits, the last one ≈ the best form's.
    """
    top_tie: bool
    unit_levels: Tuple[float, ...]

    def levels(self, depth: int) -> List[float]:
        """:return: The digit levels at ``depth``."""
        return [depth * u for u in self.unit_levels]


@dataclass
class Identification:
    """Result of :func:`identify`."""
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
    #: Held-out line rule: digits of the chosen form above a line through the origin fitted to its digits at 0.9N,
    #: 0.95N, N and 1.25N (weakest member for a joint target); ≈ 0 for a genuine form.
    line_surplus: Optional[float] = None


# ---------------------------------------------------------------------------------------------------------------
# helpers

def _max_digits_bound(column: IntegerColumn, form: Form) -> float:
    """
    A precision above which a form's error must be resolved: digits ≤ (1 + μ)·log10 Q with μ < 3 for the constants
    RD targets (irrationality measures are below 3.6 where known), Q ≤ |q·a|.  Used only to stop precision escalation.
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


def is_rational_limit_form(form: Form, dependences: Sequence[Sequence[int]]) -> bool:
    """
    Whether p·v/q·v tends to a rational number because of the column's dependences: rank[p; q; D] = rank D + 1.

    With D the dependences (d·v → 0), p and q spanning one dimension beyond D means p = a·u + D-part,
    q = b·u + D-part for one vector u, so p·v/q·v → a/b (rational).  Forms with p, q ∈ span D (extra rank 0, "0/0")
    are kept: they can carry the constant at the next order (3F2 row 27).
    :param form: (p, q).
    :param dependences: Column dependences D.
    :return: True for a rational-limit form (reject).
    """
    rank_d = sp.Matrix([list(d) for d in dependences]).rank() if dependences else 0
    rows = [list(form[0]), list(form[1])] + [list(d) for d in dependences]
    return sp.Matrix(rows).rank() == rank_d + 1


def _frozen(ics: Dict[int, IntegerColumn]) -> bool:
    """
    A frozen walk: the column's direction is exactly the same at every checked depth (e.g. a pFq start keeping a
    parameter on a non-positive integer) — it approaches nothing, so it is stopped before any LLL.  Exact: two
    integer columns have the same direction iff a_i·b_j = a_j·b_i for all i, j (it suffices against one entry j).
    :return: True when frozen.
    """
    order = sorted(ics)
    ref = ics[order[-1]]
    j = max(range(ref.k), key=lambda i: abs(ref.a[i]))
    for d in order[:-1]:
        a = ics[d].a
        if any(a[i] * ref.a[j] != ref.a[i] * a[j] for i in range(ref.k)):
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
    vals = []
    for d in sorted(cols):
        ic = cols[d] if isinstance(cols[d], IntegerColumn) else IntegerColumn.from_rationals(cols[d])
        den = ic.dot(q)
        if den == 0:
            return False
        vals.append((ic.dot(p), den))
    if all(n * vals[0][1] == vals[0][0] * dd for n, dd in vals[1:]):
        return False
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


def _dependences(ic: IntegerColumn, ic_shallow: IntegerColumn, settings: IdentifySettings) -> List[Tuple[int, ...]]:
    """
    Significant column dependences that grow with depth (a chance dependence does not): LLL at the
    ``dependence_weights``, then window steps at weight = the strongest dependence's digits + ``window_margin`` until
    no stronger one appears.  A combination of small dependences can hold far more digits and appear only above their
    digits (4F3(½) shard 2070 at depth 4000: three dependences hold 845 digits, a combination of them 2396); the ladder's
    weights must reach past it (:func:`dependence_digits`).
    """
    out: List[Tuple[int, ...]] = []

    def search(w: int) -> None:
        for d in lt.column_relations(ic, w):
            if d in out:
                continue
            e = sg.dependence_excess(ic, d)
            bar = sg.required_excess(len(d), max(abs(c) for c in d), settings.lattices, settings.alpha,
                                     height_cap=10 ** (w + 1))
            if e > bar and e > sg.dependence_excess(ic_shallow, d):
                out.append(d)

    for w in settings.dependence_weights:
        search(w)
    for _ in range(settings.max_window_steps):
        best = dependence_digits(ic, out)
        if best < max(settings.dependence_weights):
            break
        search(int(best) + settings.window_margin)
        if dependence_digits(ic, out) <= best:
            break
    return out


@dataclass(frozen=True)
class _Member:
    """One target constant of a (possibly joint) identification."""
    name: str
    expr: sp.Expr
    value: float


@dataclass
class _Candidate:
    """An accepted candidate: every member passed the single-constant checks (rule S)."""
    joint: JointForm
    digits: float                                # weakest member's digits at the fit depth
    excess: float                                # weakest member's excess
    member_digits: Tuple[float, ...]

    @property
    def forms(self) -> List[Form]:
        """:return: The per-member forms (p_j, q)."""
        q, ps = self.joint
        return [(p, q) for p in ps]


def _canonical(joint: JointForm) -> JointForm:
    """Integer tuples, primitive over the whole vector, oriented with the first non-zero entry of q positive."""
    q, ps = joint
    flat = [int(x) for x in q] + [int(x) for p in ps for x in p]
    g = math.gcd(*flat) or 1
    sign = 1 if next((x for x in flat[:len(q)] if x), 1) > 0 else -1
    flat = [sign * x // g for x in flat]
    k = len(q)
    return tuple(flat[:k]), tuple(tuple(flat[k * (j + 1):k * (j + 2)]) for j in range(len(ps)))


class _Search:
    """Form search on one column (fit depth): acceptance checks, ladder, window steps — for m ≥ 1 members."""

    def __init__(self, ic: IntegerColumn, members: Sequence[_Member], deps, settings: IdentifySettings):
        self.ic, self.members, self.deps, self.settings = ic, list(members), deps, settings
        self.m = len(self.members)
        # Rule S: every member is one single-constant test, so M counts (trajectory, member) pairs.
        self.member_lattices = settings.lattices * self.m
        self.lattices = 0
        #: Every accepted candidate (the final choice is made after ranking, see :func:`identify`).
        self.seen: Dict[JointForm, _Candidate] = {}

    def accept(self, joint: JointForm, hint: int) -> Optional[_Candidate]:
        """
        Structural checks → rank safeguard → significance, for EVERY member's form (p_j, q) (rule S: a genuine member
        must not carry a chance one — ``significance/`` §11).  Returns the scored candidate or None.
        :param joint: (q, (p_1, …, p_m)).
        :param hint: Starting precision of the scoring (speed only: P doubles until the score is resolved).
        """
        joint = _canonical(joint)
        q, ps = joint
        if len(ps) != self.m or self.ic.dot(q) == 0:
            return None
        digits, excess = [], []
        for mem, p in zip(self.members, ps):
            form = (p, q)
            if lt._parallel(p, q) or is_rational_limit_form(form, self.deps):
                return None
            s = score(self.ic, form, mem.expr, hint)
            if s is None:
                return None
            e = sg.excess_from_score(self.ic, form, s.digits, s.den_abs, mem.value)
            H = max(abs(int(c)) for c in list(p) + list(q))
            P = max(int(s.digits), 0) + 100
            if e <= sg.required_excess(2 * len(q), H, self.member_lattices, self.settings.alpha, height_cap=10 ** P):
                return None
            digits.append(s.digits)
            excess.append(e)
        cand = _Candidate(joint, min(digits), min(excess), tuple(digits))
        self.seen[joint] = cand
        return cand

    def _generate(self, weight: int) -> List[JointForm]:
        """Candidate forms holding to about ``weight`` digits, from the configured engine."""
        if self.settings.engine == "lirec":
            if self.m == 1:
                from dreamer.utils.identification import lirec
                return [(q, (p,)) for p, q in lirec.relations(self.ic, self.members[0].expr, weight)]
            return self._pslq_joint(weight)
        P = weight + 1
        lints = [worker_cache().lint(mem.expr, P) for mem in self.members]
        if self.m == 1:
            return [(q, (p,)) for p, q in lt.relations(self.ic, lints, P, weight)]
        return [(q, tuple(ps)) for q, ps in lt.joint_relations(self.ic, lints, P, weight)]

    def _pslq_joint(self, weight: int) -> List[JointForm]:
        """The LIReC engine's joint generator: the dependency-aware homogeneous PSLQ recognition at ``weight``
        digits."""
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
        return [c for c in (self.accept(f, 2 * weight + 100) for f in self._generate(weight)) if c is not None]

    def rank_key(self, c: _Candidate) -> float:
        """How candidates compare on the fit column (``ranking``): excess by default, else digits."""
        return c.excess if self.settings.ranking == "excess" else c.digits

    def ladder(self, weights: Sequence[int], above: Optional[float] = None,
               stop_at: Optional[float] = None) -> Optional[_Candidate]:
        """
        LLL at every weight, with no early stop: a weaker form (lower convergence level, smaller coefficients) can win
        the lower weights while the strong form appears only higher (4F3(½) shard 2070: 389 digits at weight 300, 4527
        at 1000), and how high depends on the column's dependences in ways no stopping rule predicted (CMF test
        2026-11-25).  LLL reductions cost ≈ 0.1 s each.
        :param weights: The weights to try.
        :param above: Skip weights at or below this many digits (a cached form already holds them).
        :param stop_at: Stop once a form holds this many digits (the top eigen level: no form converges faster).
        :return: The best-ranked accepted candidate seen so far, or None.
        """
        for w in sorted(set(weights)):
            if stop_at is not None and any(c.digits >= stop_at for c in self.seen.values()):
                break
            if above is None or w > above:
                self.lll(w)
        return max(self.seen.values(), key=self.rank_key) if self.seen else None

    def window(self, best: _Candidate, steps: Optional[int] = None, stop_at: Optional[float] = None) -> _Candidate:
        """
        Window steps from the best-ranked form: LLL at weight = its digits + margin, until no better-ranked form
        appears.  Starting from the form with the most digits instead can start above the genuine form, from a form
        tuned along a dependence (4F3(½) shard 7590 at depth 2000).
        :param stop_at: Stop once the best form holds this many digits (the top eigen level: no form converges faster).
        """
        for _ in range(steps if steps is not None else self.settings.max_window_steps):
            if stop_at is not None and best.digits >= stop_at:
                break
            good = [c for c in self.lll(max(int(best.digits), 0) + self.settings.window_margin)
                    if self.rank_key(c) > self.rank_key(best)]
            if not good:
                break
            best = max(good, key=self.rank_key)
        return best


def _can_reach(winner: _Candidate, search: "_Search", cols, depths, settings: IdentifySettings) -> bool:
    """
    Whether the chosen form can still reach ``required_digits`` within the depth ladder: its digits grow at most
    linearly with depth (each step multiplies the error by a bounded factor; sub-exponential convergence grows
    slower), so the slope between the shallowest checked depth and N, extended to the deepest rung, is an upper
    estimate — for every member (the weakest decides).  Saves the deeper walks of slow trajectories (e.g.
    Gompertz-class, ≈ 54 digits at 1000).
    :return: False when even that estimate stays below the required digits.
    """
    shallow, n = depths[0], max(depths)
    reach = math.inf
    for mem, form, d_n in zip(search.members, winner.forms, winner.member_digits):
        s_low = score(cols[shallow], form, mem.expr, 2 * max(int(d_n), 1) + 100)
        if s_low is None:
            continue
        slope = (d_n - s_low.digits) / (n - shallow)
        reach = min(reach, d_n + max(slope, 0.0) * (max(settings.depth_ladder) - n))
    return reach >= settings.required_digits


def line_surplus(digits: Dict[int, float]) -> float:
    """
    Digits above a line through the origin: the intercept B of the least-squares line D(d) = s·d + B through a form's
    digits at several depths.  A genuine form's digits grow with depth from ≈ 0 (B ≈ 0 up to slowly varying prefactor
    terms; validation: |B| ≤ 17 for every form with coefficients ≤ 10^6); a form tuned to the fit depth holds a
    constant surplus (B of hundreds to thousands of digits).
    :param digits: depth → correct digits of the form.
    :return: B (digits).
    """
    xs, ys = list(digits), [digits[d] for d in digits]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - slope * mx


def _held_out(ic_held: IntegerColumn, cand: _Candidate, members: Sequence[_Member], settings: IdentifySettings,
              depth: int, line_columns: Optional[Dict[int, IntegerColumn]] = None):
    """
    The held-out check of one candidate on the deeper column: every member gains digits there and holds
    significantly for one fixed vector (no look-elsewhere).
    Then the line rule: the member's digits at the shallower checked depths (``line_columns``: 0.9N, 0.95N, N) and at
    the held-out depth must lie on a line through the origin (:func:`line_surplus`), within ``line_surplus_max``.
    :return: ``(digits, delta, surplus)`` — weakest member's digits, δ (scalar δ for m = 1; RD's joint δ otherwise)
        and the largest member surplus — or None when the check fails.
    """
    fixed_bar = math.log10(settings.lattices * len(members) / settings.alpha)
    digits, delta, surplus = [], None, None
    for mem, form, d_fit in zip(members, cand.forms, cand.member_digits):
        s = score(ic_held, form, mem.expr, int(2 * d_fit * settings.delta_depth_factor) + 100,
                  with_delta=len(members) == 1)
        if s is None or not s.digits > d_fit:
            return None
        if sg.excess_from_score(ic_held, form, s.digits, s.den_abs, mem.value) <= fixed_bar:
            return None
        if line_columns:
            pts = {depth: s.digits}
            for d, ic_d in line_columns.items():
                sd = score(ic_d, form, mem.expr, int(2 * d_fit) + 100)
                if sd is None:
                    return None
                pts[d] = sd.digits
            b = line_surplus(pts)
            surplus = b if surplus is None else max(surplus, b)
            if settings.line_surplus_max is not None and b > settings.line_surplus_max:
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
    return min(digits), delta, surplus


def _members(constant) -> List[_Member]:
    """Scalar target → one member "L"; mapping name → value → one member per entry (a joint target)."""
    if isinstance(constant, dict) or hasattr(constant, "items"):
        items = list(constant.items())
    else:
        items = [("L", constant)]
    return [_Member(str(n), sp.sympify(e), float(sp.N(sp.sympify(e), 20))) for n, e in items]


# ---------------------------------------------------------------------------------------------------------------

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
    :param eigen: Exact Poincaré data when a fast specialised function exists (pFq): exact tie stop, extra LLL rungs at
        0.9 × each digit level above the ladder, and an early stop of the window search at the top level.
    :return: The identification (``form``/``joint_form``/``delta`` only when ``reason`` is ``IDENTIFIED``).
    """
    if settings.engine not in ("lll", "lirec"):
        raise ValueError(f"unknown identification engine {settings.engine!r} (use 'lll' or 'lirec')")
    if settings.ranking not in ("excess", "digits", "held_out_digits", "delta"):
        raise ValueError(f"unknown ranking {settings.ranking!r}")
    members = _members(constant)
    if any(mem.expr.is_rational for mem in members):
        return Identification(Reason.RATIONAL_TARGET)
    if eigen is not None and eigen.top_tie:
        return Identification(Reason.NOT_CONVERGING)
    joint = len(members) > 1
    start = []
    for f in cached_forms:
        if joint:
            q, ps = f
            start.append((tuple(int(x) for x in q), tuple(tuple(int(x) for x in p) for p in ps)))
        else:
            p, q = f
            start.append((tuple(int(x) for x in q), (tuple(int(x) for x in p),)))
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
        deps = _dependences(ic, ics[depths[0]], settings)
        vanishing = sorted({next(i for i, c in enumerate(d) if c) for d in deps if sum(1 for c in d if c) == 1}
                           | {i for i, c in enumerate(cols[depth]) if c == 0})
        search = _Search(ic, members, deps, settings)

        levels = eigen.levels(depth) if eigen is not None else []
        top = levels[-1] if levels else None
        # A form at level ℓ holds ≈ ℓ digits; LLL at a weight slightly below ℓ (0.9ℓ) reaches it when the ladder's
        # weights stay below (3F2 row 128: form at the lower level, 2679 digits).
        rungs = [int(0.9 * lv) for lv in levels if 0.9 * lv > max(settings.ladder_weights)]
        dep_levels = dependence_levels(ic, deps, min(settings.ladder_weights))
        weights = list(settings.ladder_weights) + rungs + [int(lv) + w for lv in dep_levels for w in settings.ladder_weights]
        cached = [c for c in (search.accept(f, 2 * settings.required_digits) for f in start) if c is not None]
        best = search.window(max(cached, key=search.rank_key), stop_at=top) if cached else None
        # The ladder weights above what a cached form already holds (all of them without one), then window steps from
        # the best-ranked form.
        best = search.ladder(weights, above=best.digits if best is not None else None, stop_at=top)
        best = search.window(best, stop_at=top) if best else None
        lattices += search.lattices

        if best is None:
            return Identification(Reason.NO_FORM, lattices=lattices, dependences=deps, vanishing_entries=vanishing,
                                  best_digits=best_seen)
        held_ranking = settings.ranking in ("held_out_digits", "delta")
        fit_key = (lambda c: c.excess) if settings.ranking == "excess" else (lambda c: c.digits)
        ranked = sorted(search.seen.values(), key=fit_key, reverse=True)
        winner = ranked[0]
        best_seen = winner.digits
        # Choose the form first, then check its accuracy (every member ≥ required digits): a candidate tuned to the
        # fit depth may hold the required digits there while the genuine form does not yet (issue 8).
        if held_ranking:
            ready = [c for c in ranked if c.digits >= settings.required_digits]
        else:
            ready = [c for c in ranked if c.digits >= settings.required_digits] if winner.digits >= \
                settings.required_digits else []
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
        line_columns = {d: ics[d] for d in sorted({round(f * depth) for f in settings.convergence_fractions} | {depth})}
        passed = []
        for c in converging:
            res = _held_out(ic_held, c, members, settings, d_depth, line_columns)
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
        if settings.ranking == "held_out_digits":
            (digits_held, delta, surplus), best = max(passed, key=lambda t: t[0][0])
        elif settings.ranking == "delta":
            (digits_held, delta, surplus), best = max(passed, key=lambda t: -math.inf if t[0][1] is None else t[0][1])
        else:
            (digits_held, delta, surplus), best = passed[0]
        q, ps = best.joint
        return Identification(Reason.IDENTIFIED, form=None if joint else (ps[0], q), joint_form=best.joint,
                              member_digits={mem.name: d for mem, d in zip(members, best.member_digits)},
                              delta=delta, fit_depth=depth, delta_depth=d_depth,
                              digits_fit=best.digits, digits_delta=digits_held, excess=best.excess,
                              best_digits=best.digits, from_cache=best.joint in [c.joint for c in cached],
                              lattices=lattices, dependences=deps, vanishing_entries=vanishing,
                              line_surplus=surplus)
    if last_failure is not None:
        return Identification(last_failure, lattices=lattices, best_digits=best_seen)
    return Identification(Reason.LOW_PRECISION, lattices=lattices, best_digits=best_seen)
