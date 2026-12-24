"""Exact check of a walk's first step: informative, frozen, or a pole (R59).

A walk reads its approximants from the product of its step factors, starting at ``n = 0``:

* **type 2** multiplies ``M(0) M(1) …``;
* **type 1** multiplies ``M(0)^-T M(1)^-T …`` (RD forms ``(M(0) M(1) …)^-T``, the same matrix).

Only the projective class of a factor matters (p/q are ratios), so the first factor is taken as its **exact limit
along the ray**: the lowest-order term of ``M(ε)`` (type 2) or of ``M(ε)^-T`` (type 1) as ``ε → 0``, up to a scalar.
Its **rank** decides what the walk can read:

* rank ≥ 2 — **informative**.  This includes starts where ``det M(0) = 0`` for type 2 (Marcovecchio's log 2 record in
  3F2(1/2), δ 0.3875; one step along the ray drops it to 0.058) and starts on a pole of ``M`` whose ``M^-T`` is finite
  for type 1 (the same ray after RD's type-2 → type-1 conversion).  Such a start must **not** be moved.
* rank ≤ 1 — **frozen**: every column of the walked matrix is proportional to one fixed vector, so the walk returns
  one rational point at every depth.  Examples: type 1 from a start with ``det M(0) = 0``; the far side of a pole wall.

So "the start lies on a pole" or "``det M(0) = 0``" are not the criterion; the rank of the first factor is.  RD's
numeric walk multiplies ``M`` and inverts at the end, which breaks on such steps; there the trajectory handler
walks through them with the exact prefix of :func:`walk_prefix` (R61) and the numeric walk from the step after
the last bad one.

Measurements: ``context/investigations/record_search/pole_start/README.md`` ("Design check", 2026-12-16).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import sympy as sp
from flint import fmpq, fmpq_mat, fmpq_poly

#: A rational function of the step variable, kept reduced: ``(numerator, denominator)``.
_RF = Tuple[fmpq_poly, fmpq_poly]

_ZERO, _ONE, _X = fmpq_poly([]), fmpq_poly([1]), fmpq_poly([0, 1])


class SelectedSeedError(ValueError):
    """A given seed (start + trajectory) RD cannot walk, in a run that searches only the given seeds (R65).

    With ``only_selected=True`` dropping or keeping such a seed would silently change what the user asked for, so the
    run stops before any search; the message says what is wrong and what to give instead.
    """


ONLY_SELECTED_HINT = ("only_selected=True searches only the given seeds, so the run stops here, before any search. "
                      "Give another start, trajectory or shard ray, or run without only_selected.")


class SingularWalk(ValueError):
    """``det M(n) ≡ 0``: a type-1 walk has nothing to invert (its start rank is 0)."""


class PrefixUndecided(ValueError):
    """The exact prefix cannot be decided cheaply: the leading terms of its factors multiply to zero (BEHAVIOR_BUGS #8).

    The product's true limit then sits at a higher order of ``ε``, which the product of leading terms cannot see; the
    full rational-function product is too slow on real CMFs (an 8-step 5×5 prefix ran > 13 min).  RD reports "can't
    tell" (never "frozen"): the start check reports nothing / ``start_check_unfinished``, a converted seed is kept
    with a ``type2_seed_undecided`` warning, and the trajectory handler's walk fails as before (analysis and
    identification test the shard and the trajectory either way).
    """


@dataclass(frozen=True)
class StartCheck:
    """What the first step of a walk can do from its start.

    :ivar rank: Rank of what the walk can read from the start (:func:`start_rank`); ``≥ 2`` informative, ``≤ 1`` frozen.
        The exact rank alone decides (R64): RD walks every informative start through its exact prefix (R61), so no
        walk of a fixed number of steps is part of the check.
    """
    rank: int

    @property
    def frozen(self) -> bool:
        """``True`` when the walk can only return one rational point (rank ≤ 1)."""
        return self.rank <= 1

    @property
    def usable(self) -> bool:
        """``True`` when the start is informative (rank ≥ 2)."""
        return self.rank >= 2


def _poly(expr, n) -> fmpq_poly:
    """
    ``expr`` (a polynomial in ``n`` with rational coefficients) as an ``fmpq_poly``.
    :param expr: A sympy polynomial expression in ``n`` (a constant when ``n`` is None).
    :param n: The step symbol, or None for a constant matrix.
    :return: The polynomial (coefficient of ``n^k`` at index ``k``).
    :raises ValueError: When a coefficient is not a rational number (an unsubstituted parameter).
    """
    coeffs = [expr] if n is None else sp.Poly(expr, n).all_coeffs()[::-1]
    out = []
    for c in coeffs:
        c = sp.nsimplify(c) if not isinstance(c, sp.Rational) else c
        if not isinstance(c, sp.Rational):
            raise ValueError(f"non-rational coefficient {c!r} in the trajectory matrix")
        out.append(fmpq(int(c.p), int(c.q)))
    return fmpq_poly(out)


def _reduce(num: fmpq_poly, den: fmpq_poly) -> _RF:
    """
    Cancel the gcd of a rational function (``0`` becomes ``0/1``).
    :param num: Numerator.
    :param den: Denominator (non-zero).
    :return: The reduced ``(numerator, denominator)``.
    """
    if num == 0:
        return _ZERO, _ONE
    g = num.gcd(den)
    return num // g, den // g


def _add(a: _RF, b: _RF) -> _RF:
    """
    Sum of two rational functions.
    :param a: First summand.
    :param b: Second summand.
    :return: ``a + b``, reduced.
    """
    return _reduce(a[0] * b[1] + b[0] * a[1], a[1] * b[1])


def _mul(a: _RF, b: _RF) -> _RF:
    """
    Product of two rational functions.
    :param a: First factor.
    :param b: Second factor.
    :return: ``a * b``, reduced.
    """
    return _reduce(a[0] * b[0], a[1] * b[1])


def _neg(a: _RF) -> _RF:
    """
    Negation of a rational function.
    :param a: The rational function.
    :return: ``-a``.
    """
    return -a[0], a[1]


def _inv(a: _RF) -> _RF:
    """
    Reciprocal of a non-zero rational function.
    :param a: The rational function (``a ≢ 0``).
    :return: ``1 / a``, reduced.
    """
    return _reduce(a[1], a[0])


class _NotRational(Exception):
    """An expression node the fast parser does not handle (the entry is parsed by sympy instead)."""


def _rf_of(expr, n) -> Tuple[fmpq_poly, fmpq_poly]:
    """
    An expression in ``n`` as an **unreduced** rational function, built bottom-up with python-flint polynomials.
    The trajectory matrices are products of many linear factors; expanding them with sympy took 15 s for a 5×5 6F5
    matrix (R75), the same products in flint take milliseconds. Sums are put over the lcm of their denominators, so
    the denominator keeps every pole the expression shows (what a numeric walk of the unreduced form evaluates).
    :param expr: A sympy expression.
    :param n: The step symbol, or None.
    :return: ``(numerator, denominator)``, not reduced.
    :raises _NotRational: On a node other than a rational number, ``n``, a sum, a product or an integer power.
    """
    if expr.is_Rational:
        return fmpq_poly([fmpq(int(expr.p), int(expr.q))]), _ONE
    if n is not None and expr == n:
        return _X, _ONE
    if expr.is_Mul:
        num, den = _ONE, _ONE
        for arg in expr.args:
            a, b = _rf_of(arg, n)
            num, den = num * a, den * b
        return num, den
    if expr.is_Add:
        num, den = _ZERO, _ONE
        for arg in expr.args:
            a, b = _rf_of(arg, n)
            if b == den:
                num = num + a
                continue
            g = den.gcd(b)
            num, den = num * (b // g) + a * (den // g), den * (b // g)
        return num, den
    if expr.is_Pow and expr.exp.is_Integer:
        a, b = _rf_of(expr.base, n)
        k = int(expr.exp)
        return (a ** k, b ** k) if k >= 0 else (b ** -k, a ** -k)
    raise _NotRational(expr)


def _poly_of(expr, n) -> fmpq_poly:
    """
    A polynomial expression in ``n`` (products of factors, as sympy's ``together`` leaves them) as an
    ``fmpq_poly``, multiplied out by :func:`_rf_of` instead of ``sympy.expand``.
    :param expr: The expression.
    :param n: The step symbol, or None.
    :return: The polynomial.
    :raises _NotRational: When ``expr`` is not a polynomial with rational coefficients built from supported nodes.
    """
    num, den = _rf_of(expr, n)
    if den.degree() != 0:
        raise _NotRational(expr)
    return num * fmpq_poly([1 / den.coeffs()[0]])


def _entries(traj_matrix, raw_denominators: Optional[list] = None) -> Tuple[List[List[_RF]], int]:
    """
    The matrix as reduced rational functions of its step variable (the single free symbol).
    Each entry is split by sympy's ``together`` / ``fraction`` (whose denominator is the raw one below) and its
    numerator and denominator are multiplied out in flint (:func:`_poly_of`; ``sympy.expand`` took 15 s on a 5×5
    6F5 matrix, R75). An entry with another kind of node (a float, an unknown constant) falls back to
    ``expand`` / ``Poly`` (which also raises for a non-rational coefficient).
    :param traj_matrix: The trajectory matrix (sympy, at most one free symbol).
    :param raw_denominators: When given, receives every entry's denominator **before** reduction: a numeric walk
        evaluates the unreduced form, so a removable ``0/0`` is a failing step for it too.
    :raises ValueError: When the matrix has more than one free symbol or a non-rational coefficient.
    :return: ``(rows of reduced rational functions, size)``.
    """
    m = sp.Matrix(traj_matrix)
    free = m.free_symbols
    if len(free) > 1:
        raise ValueError(f"trajectory matrix has several free symbols {free}; substitute the parameters first")
    n = next(iter(free)) if free else None
    rows = []
    for i in range(m.rows):
        row = []
        for j in range(m.cols):
            num, den = sp.fraction(sp.together(m[i, j]))
            try:
                num_p, den_p = _poly_of(num, n), _poly_of(den, n)
            except _NotRational:
                num_p, den_p = _poly(sp.expand(num), n), _poly(sp.expand(den), n)
            if den_p == 0:
                raise ValueError(f"entry ({i}, {j}) of the trajectory matrix has a zero denominator")
            if raw_denominators is not None:
                raw_denominators.append(den_p)
            row.append(_reduce(num_p, den_p))
        rows.append(row)
    return rows, m.rows


def _det(a: List[List[_RF]], size: int) -> _RF:
    """
    ``det A`` over the rational functions: each row is multiplied by the lcm of its denominators, the determinant of
    the polynomial matrix is taken by fraction-free (Bareiss) elimination in flint, and the scale is divided out.
    No rational-function gcd per elimination step (the former Gaussian elimination over rational functions took 6 s
    on a 5×5 6F5 matrix, R75).
    :param a: Square matrix of rational functions.
    :param size: Its size.
    :return: The determinant, reduced (``0/1`` when singular).
    """
    scale = _ONE
    m = []
    for row in a:
        lcm = _ONE
        for _, den in row:
            lcm = lcm * (den // lcm.gcd(den))
        m.append([num * (lcm // den) for num, den in row])
        scale = scale * lcm
    sign, prev = 1, _ONE
    for k in range(size - 1):
        if m[k][k] == 0:
            pivot = next((r for r in range(k + 1, size) if m[r][k] != 0), None)
            if pivot is None:
                return _ZERO, _ONE
            m[k], m[pivot] = m[pivot], m[k]
            sign = -sign
        for i in range(k + 1, size):
            for j in range(k + 1, size):
                m[i][j] = (m[i][j] * m[k][k] - m[i][k] * m[k][j]) // prev
        prev = m[k][k]
    det = m[size - 1][size - 1] if size else _ONE
    return _reduce(det * sign, scale)


def _nonneg_integer_roots(p: fmpq_poly) -> set:
    """
    Integer roots ``n ≥ 0`` of ``p`` (exact, from its linear factors over Q).
    :param p: A polynomial.
    :return: The roots (empty for a zero or constant polynomial).
    """
    if p == 0 or p.degree() <= 0:
        return set()
    out = set()
    for fac, _ in p.factor()[1]:
        if fac.degree() == 1:
            c0, c1 = fac.coeffs()
            r = -c0 / c1
            if r.denom() == 1 and r >= 0:
                out.add(int(r.numer()))
    return out


def _shifted(m: List[List[_RF]], n0: int) -> List[List[_RF]]:
    """
    ``m(ε + n0)``: the rational functions re-centred at step ``n0``.
    :param m: Matrix of rational functions of ``n``.
    :param n0: The step to centre at.
    :return: The matrix as functions of ``ε = n - n0`` (``m`` itself for ``n0 = 0``).
    """
    if not n0:
        return m
    x = fmpq_poly([n0, 1])
    return [[(num(x), den(x)) for num, den in row] for row in m]


def _leading(m: List[List[_RF]], size: int) -> fmpq_mat:
    """
    The lowest-order term of ``m(ε)`` at ``ε = 0`` (the exact limit up to a scalar); all zeros if ``m ≡ 0``.
    Each entry has a Laurent order (order of its numerator minus that of its denominator); only the entries of the
    lowest order survive, with the ratio of their lowest coefficients.
    :param m: Matrix of rational functions of ``ε``.
    :param size: Its size.
    :return: The leading-term matrix.
    """
    orders = {(i, j): _order(e[0]) - _order(e[1]) for i, row in enumerate(m) for j, e in enumerate(row) if e[0] != 0}
    flat = [fmpq(0)] * (size * size)
    if orders:
        low = min(orders.values())
        for (i, j), o in orders.items():
            if o == low:
                num, den = m[i][j]
                flat[i * size + j] = num.coeffs()[_order(num)] / den.coeffs()[_order(den)]
    return fmpq_mat(size, size, flat)


def _series(num: fmpq_poly, den: fmpq_poly, terms: int) -> List[fmpq]:
    """
    The first ``terms`` Taylor coefficients at ``ε = 0`` of ``num / den`` with ``den(0) ≠ 0``.
    :param num: Numerator.
    :param den: Denominator, non-zero at 0.
    :param terms: Number of coefficients.
    :return: ``[c_0, …, c_{terms-1}]``.
    """
    u, v = num.coeffs(), den.coeffs()
    out: List[fmpq] = []
    for k in range(terms):
        acc = u[k] if k < len(u) else fmpq(0)
        for i in range(1, min(k, len(v) - 1) + 1):
            acc -= v[i] * out[k - i]
        out.append(acc / v[0])
    return out


def _leading_inverse_transpose(m: List[List[_RF]], size: int, n0: int, det: Optional[_RF] = None) -> fmpq_mat:
    """
    The lowest-order term of ``M(n0 + ε)^-T`` at ``ε = 0`` (the exact limit up to a scalar), from rational matrices
    only — no rational-function inverse (R75). ``det M`` must not vanish identically.

    Expand ``M(n0 + ε) = ε^-p N(ε)``, ``N(ε) = A_0 + A_1 ε + …`` (``p`` the highest pole order of an entry, so
    ``N`` is analytic; ``A_i`` from the entries' Taylor series). ``N^-1 = ε^-q (B_0 + B_1 ε + …)`` with ``B_0 ≠ 0``
    for some ``q ≥ 0``, and the wanted term is ``B_0^T`` (``M^-1 = ε^(p-q) N^-1 ε^q``; exactly the coefficient
    matrix of the lowest order, as ``_leading`` of the symbolic ``M^-T`` gives it).

    ``q`` and ``B_0`` come from the block lower-triangular Toeplitz systems
    ``T_k Y = E_k``: ``Σ_{i+j=l} A_i Y_j = 0`` for ``l < k`` and ``= I`` for ``l = k`` (unknowns ``Y_0 … Y_k``),
    for ``k = 0, 1, …``. **Claim:** the first solvable ``k`` is ``q``, and every solution has ``Y_0 = B_0``.
    *Proof.* For ``k ≥ q`` the coefficients of ``ε^k N^-1`` (analytic) solve ``T_k``. If ``Y`` solves ``T_k``, the
    polynomial ``Y(ε) = Σ Y_j ε^j`` satisfies ``N Y = ε^k (I + ε R(ε))`` with ``R`` analytic, so
    ``ε^k N^-1 = Y (I + ε R)^-1`` is analytic, i.e. ``k ≥ q``; for ``k = q`` its constant term is ``Y_0 = B_0``.
    ``q`` is at most the order ``s`` of ``ε = 0`` in ``det N`` (``ε^s N^-1 = adj N · ε^s / det N`` is analytic), so
    the loop stops by ``k = s``. With ``A_0`` invertible (every step that is not bad) ``k = 0`` solves:
    ``B_0 = A_0^-1``.
    :param m: Matrix of rational functions of ``n`` (reduced), ``det m ≢ 0``.
    :param size: Its size.
    :param n0: The step.
    :param det: ``det m`` when the caller has it (:func:`_det`; computed here only when ``A_0`` is singular).
    :return: The leading-term matrix of ``M(n0 + ε)^-T``.
    :raises ValueError: When no system is solvable (``det M ≡ 0``).
    """
    x = fmpq_poly([n0, 1])
    parts = {}                              # (i, j) -> (order of the entry at 0, numerator, denominator) with ε removed
    for i, row in enumerate(m):
        for j, (num, den) in enumerate(row):
            if num == 0:
                continue
            num_s, den_s = (num(x), den(x)) if n0 else (num, den)
            a, b = _order(num_s), _order(den_s)
            parts[(i, j)] = (a - b, num_s.right_shift(a), den_s.right_shift(b))
    if not parts:
        raise ValueError("M ≡ 0 has no inverse")
    p = -min(o for o, _, _ in parts.values())
    coeffs: List[fmpq_mat] = []

    def a_matrix(k: int) -> fmpq_mat:
        """``A_k``, the coefficient of ``ε^k`` in ``N(ε) = ε^p M(n0 + ε)``."""
        while len(coeffs) <= k:
            want = max(2 * len(coeffs), 2)
            flat = [[fmpq(0)] * (size * size) for _ in range(want)]
            for (i, j), (o, u, v) in parts.items():
                shift = p + o
                if shift < want:
                    for t, c in enumerate(_series(u, v, want - shift)):
                        flat[shift + t][i * size + j] = c
            coeffs[:] = [fmpq_mat(size, size, f) for f in flat]
        return coeffs[k]

    a0 = a_matrix(0)
    if a0.det() != 0:
        return a0.inv().transpose()
    det_n = det if det is not None else _det(m, size)
    if det_n[0] == 0:
        raise ValueError("det M ≡ 0 has no inverse")
    det_s = (det_n[0](x), det_n[1](x)) if n0 else det_n
    s_bound = _order(det_s[0]) - _order(det_s[1]) + p * size
    for k in range(1, s_bound + 1):
        dim = size * (k + 1)
        aug = fmpq_mat(dim, dim + size)
        for bi in range(k + 1):              # block row bi: Σ_{j ≤ bi} A_{bi-j} Y_j
            for bj in range(bi + 1):
                blk = a_matrix(bi - bj)
                for r in range(size):
                    for c in range(size):
                        aug[bi * size + r, bj * size + c] = blk[r, c]
        for r in range(size):
            aug[k * size + r, dim + r] = 1
        red, rank = aug.rref()
        pivots = []
        for r in range(rank):
            col = next(c for c in range(dim + size) if red[r, c] != 0)
            pivots.append(col)
        if pivots and pivots[-1] >= dim:
            continue                          # inconsistent: q > k
        b0 = fmpq_mat(size, size)
        for r, col in enumerate(pivots):
            if col < size:                    # an unknown of Y_0; free unknowns are 0 (Y_0 does not depend on them)
                for c in range(size):
                    b0[col, c] = red[r, dim + c]
        return b0.transpose()
    raise ValueError(f"no Laurent inverse found up to order {s_bound}")


#: Longest exact prefix :func:`walk_prefix` builds (bad steps further out are not a start problem).
MAX_PREFIX_STEPS = 64

#: Longest the trajectory handler spends building an exact prefix after a failed walk (then the walk fails as before).
WALK_PREFIX_SECONDS = 60

#: Largest ``k`` the handler tries when it names the nearest start ``start + k·direction`` on a ray whose own start
#: cannot be walked (R93).  The start itself is never moved; this is only the suggestion in the warning event.
MAX_SUGGEST_STEPS = 3

#: Depth of the short walk that decides whether a suggested start walks (R93): it passes the exact prefix (when there
#: is one) by this many steps, enough to see a pole, a frozen prefix or a product that collapses at a singular step.
START_PROBE_DEPTH = 20

#: Longest one suggested start may spend on its exact prefix (R93); the trajectory's own prefix keeps
#: :data:`WALK_PREFIX_SECONDS`.
SUGGEST_PREFIX_SECONDS = 10


def bad_steps(traj_matrix, walk_type: int) -> Tuple[List[int], bool]:
    """Steps ``n ≥ 0`` at which RD's numeric walk breaks.

    A pole of an entry (its unreduced denominator vanishes) breaks both walk types; type 1 also breaks where
    ``det M(n) = 0`` (the product is inverted).

    :param traj_matrix: The trajectory matrix ``M(n)``.
    :param walk_type: ``1`` or ``2``.
    :raises ValueError: When the matrix has unsubstituted parameters.
    :return: ``(sorted bad steps, det M ≡ 0)`` (the second item is always False for type 2).
    """
    raw: list = []
    entries, size = _entries(traj_matrix, raw)
    return _bad_steps_of(entries, size, raw, walk_type)


def _bad_steps_of(entries: List[List[_RF]], size: int, raw: list, walk_type: int,
                  det_out: Optional[list] = None) -> Tuple[List[int], bool]:
    """
    :func:`bad_steps` on an already parsed matrix.
    :param entries: The reduced entries (:func:`_entries`).
    :param size: The matrix size.
    :param raw: The unreduced denominators (:func:`_entries` ``raw_denominators``).
    :param walk_type: ``1`` or ``2``.
    :param det_out: When given (type 1), receives ``det M`` (reused by the prefix).
    :return: ``(sorted bad steps, det M ≡ 0)``.
    """
    bad = set()
    for den in raw:
        bad |= _nonneg_integer_roots(den)
    if walk_type == 1:
        det = _det(entries, size)
        if det_out is not None:
            det_out.append(det)
        if det[0] == 0:
            return sorted(bad), True
        bad |= _nonneg_integer_roots(det[0])
    return sorted(bad), False


def walk_prefix(traj_matrix, walk_type: int, max_steps: int = MAX_PREFIX_STEPS,
                steps_out: Optional[list] = None) -> Optional[Tuple[int, fmpq_mat]]:
    """Exact product of a walk's first ``K`` factors, through its bad steps (R61).

    ``K`` = 1 + the last bad step (:func:`bad_steps`).  Each factor — ``M(n)^-T`` for type 1, ``M(n)`` for type 2 —
    is its exact limit at step ``n`` along the ray, up to a scalar (only ratios are read), so a pole of ``M`` whose
    ``M^-T`` is finite costs nothing.  The walk is then ``F · (numeric walk from step K)``.  Its rank tells
    whether anything is left to read: ≥ 2 informative, ≤ 1 frozen.

    :param traj_matrix: The trajectory matrix ``M(n)``.
    :param walk_type: ``1`` or ``2``.
    :param max_steps: Largest ``K`` built.
    :param steps_out: When given, receives the bad steps (:func:`bad_steps`) as soon as they are known, so a caller
        can report them without computing them again (for type 1 that needs a symbolic ``det M(n)``).
    :return: ``(K, F)``, or ``None`` when no step is bad.
    :raises SingularWalk: When ``det M ≡ 0`` for type 1.
    :raises ValueError: When the prefix would be longer than ``max_steps``, or the matrix has unsubstituted parameters.
    :raises PrefixUndecided: When the factors' leading terms multiply to zero ("can't tell", never "frozen").
    """
    raw: list = []
    entries, size = _entries(traj_matrix, raw)
    return _walk_prefix_of(entries, size, raw, walk_type, max_steps, steps_out)


def _walk_prefix_of(entries: List[List[_RF]], size: int, raw: list, walk_type: int,
                    max_steps: int, steps_out: Optional[list] = None) -> Optional[Tuple[int, fmpq_mat]]:
    """
    :func:`walk_prefix` on an already parsed matrix (same return value and exceptions).
    :param entries: The reduced entries (:func:`_entries`).
    :param size: The matrix size.
    :param raw: The unreduced denominators.
    :param walk_type: ``1`` or ``2``.
    :param max_steps: Largest ``K`` built.
    :param steps_out: When given, receives the bad steps.
    :return: ``(K, F)``, or ``None`` when no step is bad.
    """
    det: list = []
    steps, singular = _bad_steps_of(entries, size, raw, walk_type, det)
    if steps_out is not None:
        steps_out.extend(int(s) for s in steps)
    if singular:
        raise SingularWalk("det M(n) ≡ 0: a type-1 walk has nothing to invert")
    if not steps:
        return None
    k = steps[-1] + 1
    if k > max_steps:
        raise ValueError(f"bad step n = {steps[-1]} is beyond the exact prefix limit {max_steps}")
    f = fmpq_mat(size, size, [fmpq(int(i == j)) for i in range(size) for j in range(size)])
    for step in range(k):
        if walk_type == 1:
            f = f * _leading_inverse_transpose(entries, size, step, det[0])
        else:
            f = f * _leading(_shifted(entries, step), size)
    if all(f[i, j] == 0 for i in range(size) for j in range(size)):
        raise PrefixUndecided(f"the leading terms of the first {k} factors cancel; the walk's limit at the start "
                              f"cannot be decided exactly")
    return k, f


def start_rank(traj_matrix, walk_type: int) -> int:
    """Rank of what a walk can read from its start: the exact prefix's rank through its bad steps, or, without bad
    steps, the rank of the exact first factor (:func:`start_factor_rank`; a finite rank-1 ``M(0)`` freezes a type-2
    walk although nothing breaks).

    :param traj_matrix: The trajectory matrix ``M(n)``.
    :param walk_type: ``1`` or ``2``.
    :return: ``≥ 2`` informative, ``≤ 1`` frozen (``0`` when ``det M ≡ 0`` for type 1).
    :raises ValueError: When the last bad step lies beyond :data:`MAX_PREFIX_STEPS`, or the matrix has
        unsubstituted parameters.
    :raises PrefixUndecided: When the prefix's leading terms multiply to zero ("can't tell").
    """
    raw: list = []
    entries, size = _entries(traj_matrix, raw)
    try:
        got = _walk_prefix_of(entries, size, raw, walk_type, MAX_PREFIX_STEPS)
    except SingularWalk:
        return 0
    if got is not None:
        return got[1].rank()
    if walk_type == 1:
        # No bad step: M(0) is finite and det M(0) ≠ 0, so M(0)^-T is finite and invertible (full rank).
        return size
    return _leading_rank(entries, size)


def _order(p: fmpq_poly) -> int:
    """
    Multiplicity of ``ε = 0`` as a root of ``p``.
    :param p: A non-zero polynomial.
    :return: Index of its lowest non-zero coefficient.
    """
    coeffs = p.coeffs()
    return next(i for i, c in enumerate(coeffs) if c != 0)


def _leading_rank(m: List[List[_RF]], size: int) -> int:
    """
    Rank of the lowest-order term of ``m(ε)`` at ``ε = 0`` (the exact limit up to a scalar).
    :param m: Matrix of rational functions of ``ε``.
    :param size: Its size.
    :return: The rank.
    """
    return _leading(m, size).rank()


def start_factor_rank(traj_matrix, walk_type: int) -> int:
    """Rank of a walk's exact first factor at its start (``n = 0``), taken as the limit along the ray.

    :param traj_matrix: The trajectory matrix ``M(n)`` of the ray (one free symbol ``n``, or none), e.g.
        ``cmf.trajectory_matrix(direction, start)``.
    :param walk_type: ``1`` (the walk multiplies ``M^-T``) or ``2`` (it multiplies ``M``).
    :return: ``0`` … size; ``≥ 2`` = informative, ``≤ 1`` = frozen (``0`` also when ``det M ≡ 0`` for type 1).
    :raises ValueError: When the matrix has unsubstituted parameters or non-rational coefficients.
    """
    entries, size = _entries(traj_matrix)
    if walk_type == 1:
        det = _det(entries, size)
        if det[0] == 0:
            return 0
        return _leading_inverse_transpose(entries, size, 0, det).rank()
    return _leading_rank(entries, size)
