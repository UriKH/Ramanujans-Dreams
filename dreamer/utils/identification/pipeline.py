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
5. **Form search at N**: the shard's cached forms first (P4: the passing one with the most digits, then window steps
   above it), else an LLL ladder of weights, then window steps at weight = best digits + margin until no stronger form
   exists.  A candidate is accepted only if it passes, in order: structural checks (q·v ≠ 0, p ∦ q — by
   construction of :mod:`.lattice`), the rank safeguard (reject only *rational-limit* forms, rank[p; q; D] =
   rank D + 1), and significance (K·cap·M·10^−E < α).  Forms are ranked by digits.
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


def _dependences(ic: IntegerColumn, ic_shallow: IntegerColumn, settings: IdentifySettings) -> List[Tuple[int, ...]]:
    """Significant column dependences that grow with depth (a chance dependence does not)."""
    out = []
    for w in settings.dependence_weights:
        for d in lt.column_relations(ic, w):
            if d in out:
                continue
            e = sg.dependence_excess(ic, d)
            bar = sg.required_excess(len(d), max(abs(c) for c in d), settings.lattices, settings.alpha,
                                     height_cap=10 ** (w + 1))
            if e > bar and e > sg.dependence_excess(ic_shallow, d):
                out.append(d)
    return out


@dataclass
class _Candidate:
    form: Form
    digits: float
    excess: float


class _Search:
    """Form search on one column (fit depth): acceptance checks, ladder, window steps."""

    def __init__(self, ic: IntegerColumn, constant: sp.Expr, deps, settings: IdentifySettings):
        self.ic, self.constant, self.deps, self.settings = ic, constant, deps, settings
        self.constant_value = float(sp.N(constant, 20))
        self.lattices = 0
        #: Every accepted candidate (the final choice is made on the held-out column, see :func:`identify`).
        self.seen: Dict[Form, _Candidate] = {}

    def accept(self, form: Form, hint: int) -> Optional[_Candidate]:
        """
        Rank safeguard → significance; returns the scored candidate or None.
        :param form: (p, q).
        :param hint: Starting precision of the scoring (speed only: P doubles until the score is resolved, so the
            constant is evaluated at ≈ 2× the form's digits, never at the column's full size).
        """
        p, q = form
        if self.ic.dot(q) == 0 or lt._parallel(p, q):       # structural checks (any generator)
            return None
        if is_rational_limit_form(form, self.deps):
            return None
        s = score(self.ic, form, self.constant, hint)
        if s is None:
            return None
        e = sg.excess_from_score(self.ic, form, s.digits, s.den_abs, self.constant_value)
        H = max(abs(int(c)) for c in list(form[0]) + list(form[1]))
        P = max(int(s.digits), 0) + 100
        if e <= sg.required_excess(len(form[0]) * 2, H, self.settings.lattices, self.settings.alpha,
                                   height_cap=10 ** P):
            return None
        cand = _Candidate(form, s.digits, e)
        self.seen[form] = cand
        return cand

    def lll(self, weight: int) -> List[_Candidate]:
        """
        One call of the candidate generator at weight w (LLL lattice, or LIReC at w digits), then the checks.
        :param weight: w.
        :return: Accepted candidates.
        """
        self.lattices += 1
        if self.settings.engine == "lirec":
            from dreamer.utils.identification import lirec
            forms = lirec.relations(self.ic, self.constant, weight)
        else:
            P = weight + 1
            forms = lt.relations(self.ic, [worker_cache().lint(self.constant, P)], P, weight)
        return [c for c in (self.accept(f, 2 * weight + 100) for f in forms) if c is not None]

    def ladder(self, extra_weights: Sequence[int] = ()) -> Optional[_Candidate]:
        for w in list(self.settings.ladder_weights) + sorted(extra_weights):
            good = self.lll(w)
            if good:
                return max(good, key=lambda c: c.digits)
        return None

    def window(self, best: _Candidate, steps: Optional[int] = None, stop_at: Optional[float] = None) -> _Candidate:
        """
        Window steps above the best form until no stronger form exists.
        :param stop_at: Stop once the best form holds this many digits (the top eigen level: no form converges faster).
        """
        for _ in range(steps if steps is not None else self.settings.max_window_steps):
            if stop_at is not None and best.digits >= stop_at:
                break
            good = [c for c in self.lll(max(int(best.digits), 0) + self.settings.window_margin)
                    if c.digits > best.digits]
            if not good:
                break
            best = max(good, key=lambda c: c.digits)
        return best


def _can_reach(winner: _Candidate, search: "_Search", cols, depths, settings: IdentifySettings) -> bool:
    """
    Whether the chosen form can still reach ``required_digits`` within the depth ladder: its digits grow at most
    linearly with depth (each step multiplies the error by a bounded factor; sub-exponential convergence grows
    slower), so the slope between the shallowest checked depth and N, extended to the deepest rung, is an upper
    estimate.  Saves the deeper walks of slow trajectories (e.g. Gompertz-class, ≈ 54 digits at 1000).
    :return: False when even that estimate stays below the required digits.
    """
    shallow = depths[0]
    s_low = score(cols[shallow], winner.form, search.constant,
                  2 * max(int(winner.digits), 1) + 100)
    if s_low is None:
        return True
    n = max(depths)
    slope = (winner.digits - s_low.digits) / (n - shallow)
    reach = winner.digits + max(slope, 0.0) * (max(settings.depth_ladder) - n)
    return reach >= settings.required_digits


# ---------------------------------------------------------------------------------------------------------------

def identify(source: ColumnSource, constant: sp.Expr, settings: IdentifySettings,
             cached_forms: Sequence[Form] = (), eigen: Optional[EigenInfo] = None) -> Identification:
    """
    Identify one trajectory (see the module docstring for the flow).
    :param source: depths → exact walk columns (None for a failed walk); may walk several depths at once and
        continue a walk from a stored checkpoint.
    :param constant: Target L (irrational).
    :param settings: Pipeline settings.
    :param cached_forms: The shard's known forms (P4 start); never a shortcut — always followed by window steps.
    :param eigen: Exact Poincaré data when a fast specialised function exists (pFq): exact tie stop, extra LLL rungs at
        0.9 × each digit level above the ladder, and an early stop of the window search at the top level.
    :return: The identification (``form``/``delta`` only when ``reason`` is ``IDENTIFIED``).
    """
    if settings.engine not in ("lll", "lirec"):
        raise ValueError(f"unknown identification engine {settings.engine!r} (use 'lll' or 'lirec')")
    constant = sp.sympify(constant)
    if constant.is_rational:
        return Identification(Reason.RATIONAL_TARGET)
    if eigen is not None and eigen.top_tie:
        return Identification(Reason.NOT_CONVERGING)
    start = [(tuple(int(x) for x in p), tuple(int(x) for x in q)) for p, q in cached_forms]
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
        search = _Search(ic, constant, deps, settings)

        levels = eigen.levels(depth) if eigen is not None else []
        top = levels[-1] if levels else None
        # A form at level ℓ holds ≈ ℓ digits; LLL at a weight slightly below ℓ (0.9ℓ) reaches it when the ladder's
        # weights stay below (3F2 row 128: form at the lower level, 2679 digits).
        rungs = [int(0.9 * lv) for lv in levels if 0.9 * lv > max(settings.ladder_weights)]
        cached = [c for c in (search.accept(f, 2 * settings.required_digits) for f in start) if c is not None]
        if cached:
            best = search.window(max(cached, key=lambda c: c.digits), stop_at=top)
        else:
            best = search.ladder(rungs)
            best = search.window(best, stop_at=top) if best else None
        lattices += search.lattices

        if best is None:
            return Identification(Reason.NO_FORM, lattices=lattices, dependences=deps, vanishing_entries=vanishing,
                                  best_digits=best_seen)
        held_ranking = settings.ranking in ("held_out_digits", "delta")
        if settings.ranking not in ("excess", "digits", "held_out_digits", "delta"):
            raise ValueError(f"unknown ranking {settings.ranking!r}")
        fit_key = (lambda c: c.excess) if settings.ranking == "excess" else (lambda c: c.digits)
        ranked = sorted(search.seen.values(), key=fit_key, reverse=True)
        winner = ranked[0]
        best_seen = winner.digits
        # Choose the form first, then check its accuracy: a candidate tuned to the fit depth may hold the required
        # digits there while the genuine form does not yet (then the walk goes deeper, issue 8).
        if held_ranking:
            ready = [c for c in ranked if c.digits >= settings.required_digits]
        else:
            ready = [c for c in ranked if c.digits >= settings.required_digits] if winner.digits >= \
                settings.required_digits else []
        if not ready:
            start = [winner.form]                 # next rung: continue from this form (P4)
            if not _can_reach(winner, search, ics, depths, settings):
                return Identification(Reason.LOW_PRECISION, lattices=lattices, best_digits=best_seen,
                                      dependences=deps, vanishing_entries=vanishing)
            continue

        # Convergence of the form's ratio, then the held-out check: every candidate in rank order is scored on the
        # deeper column it was not fitted to; it must gain digits there and hold significantly for one fixed vector
        # (no look-elsewhere).  δ is read there.
        converging = [c for c in ready if form_converges(ics, c.form, settings.limit_diff_bound)]
        if not converging:
            return Identification(Reason.NOT_CONVERGING, lattices=lattices, dependences=deps,
                                  vanishing_entries=vanishing, best_digits=best_seen)
        d_depth = round(settings.delta_depth_factor * depth)
        held = source([d_depth]).get(d_depth)
        if held is None:
            return Identification(Reason.WALK_FAILED, lattices=lattices)
        ic_held = IntegerColumn.from_rationals(held)
        fixed_bar = math.log10(settings.lattices / settings.alpha)
        passed = []
        for c in converging:
            s = score(ic_held, c.form, constant, int(2 * c.digits * settings.delta_depth_factor) + 100,
                      with_delta=True)
            if s is None or not s.digits > c.digits:
                continue
            if sg.excess_from_score(ic_held, c.form, s.digits, s.den_abs, search.constant_value) > fixed_bar:
                passed.append((s, c))
                if not held_ranking:
                    break                         # rank order decided on the fit column: first that passes
        if not passed:
            # Forms tuned to N fail here; the genuine form may reach the required digits deeper (validation:
            # big-shard rows 147, 256) — continue the ladder instead of stopping.
            last_failure = Reason.HELD_OUT_FAILED
            start = [winner.form]
            continue
        if settings.ranking == "held_out_digits":
            s, best = max(passed, key=lambda t: t[0].digits)
        elif settings.ranking == "delta":
            s, best = max(passed, key=lambda t: -math.inf if t[0].delta is None else t[0].delta)
        else:
            s, best = passed[0]
        return Identification(Reason.IDENTIFIED, form=best.form, delta=s.delta, fit_depth=depth, delta_depth=d_depth,
                              digits_fit=best.digits, digits_delta=s.digits, excess=best.excess,
                              best_digits=best.digits, from_cache=best.form in [c.form for c in cached],
                              lattices=lattices, dependences=deps, vanishing_entries=vanishing)
    if last_failure is not None:
        return Identification(last_failure, lattices=lattices, best_digits=best_seen)
    return Identification(Reason.LOW_PRECISION, lattices=lattices, best_digits=best_seen)
