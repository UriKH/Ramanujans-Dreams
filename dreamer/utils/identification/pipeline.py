"""
LLL-only identification of one trajectory: the integer form (p, q) with p·v / q·v → L, and its δ.

Flow (decisions of 2026-11-20, ``context/investigations/identify_lll/TODO.md``):

1. **Refuse rational targets** — a rational L admits fake forms that pass every check.
2. **Walk once** to the fit depth N (first rung of the depth ladder, default 1000) with the columns at 0.9N, 0.95N,
   N−1 and N from the same walk (the source decides how to walk; RT walks several depths in one pass).
3. **Convergence first** (cheap, before any LLL): the column's direction must agree at those depths within RD's
   ``LIMIT_DIFF_ERROR_BOUND`` and must not be frozen.  N−1 next to N catches an exact period of any length (a
   rotating column, e.g. a ±iμ top eigenvalue pair).
4. **Column dependences** D (LLL on v alone, < 1 ms): kept when significant and growing with depth.  Used by the
   rank safeguard and reported (vanishing entries d = e_i).
5. **Form search at N**: the shard's cached forms first (P4: the passing one with the most digits, then window steps
   above it), else an LLL ladder of weights, then window steps at weight = best digits + margin until no stronger form
   exists.  A candidate is accepted only if it passes, in order: structural checks (q·v ≠ 0, p ∦ q — by
   construction of :mod:`.lattice`), the rank safeguard (reject only *rational-limit* forms, rank[p; q; D] =
   rank D + 1), and significance (K·cap·M·10^−E < α).  Forms are ranked by digits.
6. **Required digits**: the form must hold ≥ ``required_digits`` at N; otherwise the next rung of the ladder (the
   source continues the walk).  No form at all → stop (deeper walks never rescued such trajectories); ladder exhausted
   → unidentified with reason "low precision identification" and no p, q or δ.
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


@dataclass(frozen=True)
class IdentifySettings:
    """Knobs of the pipeline (``search.IDENTIFY_*`` in the config)."""
    required_digits: int = 1000
    depth_ladder: Tuple[int, ...] = (1000, 2000, 4000)
    delta_depth_factor: float = 1.25
    ladder_weights: Tuple[int, ...] = (100, 300, 1000)
    dependence_weights: Tuple[int, ...] = (100, 300)
    #: Window steps search at weight = best digits + margin.  Search efficiency only — acceptance is decided by the
    #: significance rule, so this is not an acceptance threshold.
    window_margin: int = 30
    max_window_steps: int = 10
    alpha: float = 1e-6
    lattices: int = 10 ** 8
    #: How accepted candidates are compared: "excess" | "digits" (fit depth) | "held_out_digits" | "delta".
    ranking: str = "excess"
    convergence_fractions: Tuple[float, ...] = (0.9, 0.95)
    limit_diff_bound: sp.Rational = sp.Rational(1, 10 ** 10)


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
    lattices: int = 0                            # form-search LLL reductions
    dependences: List[Tuple[int, ...]] = field(default_factory=list)
    vanishing_entries: List[int] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------------------------
# helpers

def _max_digits_bound(column: IntegerColumn, form: Form) -> float:
    """
    A precision above which a form's error must be resolved: digits ≤ (1 + μ)·log10 Q with μ < 3 for the constants
    RD targets (irrationality measures are below 3.6 where known), Q ≤ |q·a|.  Used only to stop precision escalation.
    """
    return 4 * log10_int(max(abs(column.dot(form[1])), 2)) + 100


def score(column: IntegerColumn, form: Form, constant: sp.Expr, hint: int) -> Optional[FormScore]:
    """
    A form's score at a precision above its accuracy (doubling P from ``hint`` until resolved).
    :param column: The column as integers.
    :param form: (p, q).
    :param constant: Target L.
    :param hint: Starting precision P.
    :return: The resolved score (or the last one when the escalation bound is reached); None when q·v = 0.
    """
    P, cap = max(int(hint), 50), _max_digits_bound(column, form)
    cache = worker_cache()
    while True:
        s = form_score(column, form, cache.lint(constant, P), P)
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


def _direction(column: Sequence[sp.Rational], ref: int) -> List[sp.Rational]:
    """The column divided by its entry ``ref`` (projective: the limit is a direction, not a vector)."""
    return [sp.Rational(c) / column[ref] for c in column]


def _convergence(cols: Dict[int, List[sp.Rational]], depth: int, bound: sp.Rational) -> Optional[Reason]:
    """
    :return: None when the column converges; ``FROZEN_WALK`` / ``NOT_CONVERGING`` otherwise.
    """
    deep = cols[depth]
    ref = max(range(len(deep)), key=lambda i: abs(deep[i]))
    if deep[ref] == 0:
        return Reason.NOT_CONVERGING
    dirs = []
    for d in sorted(cols):
        if cols[d][ref] == 0:
            return Reason.NOT_CONVERGING
        dirs.append(_direction(cols[d], ref))
    if all(u == dirs[0] for u in dirs[1:]):
        return Reason.FROZEN_WALK
    for u, w in zip(dirs, dirs[1:]):
        if max(abs(a - b) for a, b in zip(u, w)) >= bound:
            return Reason.NOT_CONVERGING
    return None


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
        if is_rational_limit_form(form, self.deps):
            return None
        s = score(self.ic, form, self.constant, hint)
        if s is None:
            return None
        P = int(s.digits) + 100
        lint = worker_cache().lint(self.constant, P)
        e = sg.excess(self.ic, form, lint, P)
        H = max(abs(int(c)) for c in list(form[0]) + list(form[1]))
        if e <= sg.required_excess(len(form[0]) * 2, H, self.settings.lattices, self.settings.alpha,
                                   height_cap=10 ** P):
            return None
        cand = _Candidate(form, s.digits, e)
        self.seen[form] = cand
        return cand

    def lll(self, weight: int) -> List[_Candidate]:
        self.lattices += 1
        P = weight + 1
        forms = lt.relations(self.ic, [worker_cache().lint(self.constant, P)], P, weight)
        return [c for c in (self.accept(f, 2 * weight + 100) for f in forms) if c is not None]

    def ladder(self) -> Optional[_Candidate]:
        for w in self.settings.ladder_weights:
            good = self.lll(w)
            if good:
                return max(good, key=lambda c: c.digits)
        return None

    def window(self, best: _Candidate, steps: Optional[int] = None) -> _Candidate:
        for _ in range(steps if steps is not None else self.settings.max_window_steps):
            good = [c for c in self.lll(int(best.digits) + self.settings.window_margin) if c.digits > best.digits]
            if not good:
                break
            best = max(good, key=lambda c: c.digits)
        return best


# ---------------------------------------------------------------------------------------------------------------

def identify(source: ColumnSource, constant: sp.Expr, settings: IdentifySettings,
             cached_forms: Sequence[Form] = ()) -> Identification:
    """
    Identify one trajectory (see the module docstring for the flow).
    :param source: depths → exact walk columns (None for a failed walk); may walk several depths at once and
        continue a walk from a stored checkpoint.
    :param constant: Target L (irrational).
    :param settings: Pipeline settings.
    :param cached_forms: The shard's known forms (P4 start); never a shortcut — always followed by window steps.
    :return: The identification (``form``/``delta`` only when ``reason`` is ``IDENTIFIED``).
    """
    constant = sp.sympify(constant)
    if constant.is_rational:
        return Identification(Reason.RATIONAL_TARGET)
    start = [(tuple(int(x) for x in p), tuple(int(x) for x in q)) for p, q in cached_forms]
    lattices, best_seen = 0, None
    for depth in settings.depth_ladder:
        depths = sorted({round(f * depth) for f in settings.convergence_fractions} | {depth - 1, depth})
        cols = source(depths)
        if any(cols.get(d) is None for d in depths):
            return Identification(Reason.WALK_FAILED, lattices=lattices)
        stop = _convergence(cols, depth, settings.limit_diff_bound)
        if stop is not None:
            return Identification(stop, lattices=lattices)

        ic = IntegerColumn.from_rationals(cols[depth])
        deps = _dependences(ic, IntegerColumn.from_rationals(cols[depths[0]]), settings)
        vanishing = sorted({next(i for i, c in enumerate(d) if c) for d in deps if sum(1 for c in d if c) == 1}
                           | {i for i, c in enumerate(cols[depth]) if c == 0})
        search = _Search(ic, constant, deps, settings)

        cached = [c for c in (search.accept(f, 2 * settings.required_digits) for f in start) if c is not None]
        if cached:
            best = search.window(max(cached, key=lambda c: c.digits))
        else:
            best = search.ladder()
            best = search.window(best) if best else None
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
            continue

        # Held-out check: every candidate in rank order is scored on the deeper column it was not fitted to; it
        # must gain digits there and hold significantly for one fixed vector (no look-elsewhere).  δ is read there.
        d_depth = round(settings.delta_depth_factor * depth)
        held = source([d_depth]).get(d_depth)
        if held is None:
            return Identification(Reason.WALK_FAILED, lattices=lattices)
        ic_held = IntegerColumn.from_rationals(held)
        fixed_bar = math.log10(settings.lattices / settings.alpha)
        passed = []
        for c in ready:
            s = score(ic_held, c.form, constant, int(2 * c.digits * settings.delta_depth_factor) + 100)
            if s is None or not s.digits > c.digits:
                continue
            P = int(s.digits) + 100
            if sg.excess(ic_held, c.form, worker_cache().lint(constant, P), P) > fixed_bar:
                passed.append((s, c))
                if not held_ranking:
                    break                         # rank order decided on the fit column: first that passes
        if not passed:
            return Identification(Reason.HELD_OUT_FAILED, lattices=lattices, dependences=deps,
                                  vanishing_entries=vanishing, best_digits=best_seen)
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
    return Identification(Reason.LOW_PRECISION, lattices=lattices, best_digits=best_seen)
