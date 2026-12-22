"""
Exact Poincaré eigenvalue data of ``pFq`` and ``MeijerG`` trajectories: the Poincaré polynomial, an exact top-tie test
and the digit levels the eigenvalues predict (ledger R2, items 2 and 14; Meijer-G: R55).

Why the method is sound for any CMF whose step matrices have rational entries in n (so for pFq and Meijer-G alike, not
by coincidence): the eigenvalues of M(n) are the roots of χ(x, n) = det(xI − M(n)) ∈ Q(n)[x], algebraic functions of n.
By the Newton–Puiseux theorem every branch is λ(n) = μ·n^s·(1 + o(1)) with s ∈ Q, and the Newton polygon of χ gives
every s and μ exactly.  The three steps below compute edges of that polygon: the balanced and tropical limits are
similarity transforms (χ unchanged) followed by a limit (roots depend continuously on the coefficients), and the
Newton polygon is the general case.  Families are enabled where the fast steps are measured to apply
(:func:`has_exact_path`); ramanujantools' default ``Matrix.sorted_eigenvals`` computes the same top edge but rescales only
by n^{k·i} with k ≥ 0, so it returns zeros where every branch decays (s < 0) — here the true μ is returned.

M(n) is the step matrix along a trajectory (ramanujantools ``trajectory_matrix``).  Walk type 2 walks
W = M(0)···M(N−1), governed by the eigenvalues λ of M; walk type 1 walks W^{−T}, governed by 1/λ.  The *Poincaré
polynomial* P ∈ Q[x] of the walked step has as roots the dominant (top-slope) leading coefficients μ of the
eigenvalues λ_k(n) ~ μ_k n^s, zero roots removed.

Building P (all arithmetic in FLINT, no ``sympy.limit``, no numeric root finder), cheapest step first:

1. **Balanced limit.**  Choose s with deg M_ij + s(j−i) ≤ 0 for all i, j; then L = lim D⁻¹MD, D = diag(n^{s·i}),
   is read off the leading coefficients.  D⁻¹MD is similar to M for every n, so charpoly(L) = lim charpoly(M(n)) for
   *every* admissible s.  (RD's old coboundary diag(r^i) is one particular s, wrong when a direction has zero
   components.)  Type 2: P = charpoly(L) without zero roots (L nilpotent → step 2).  Type 1: P = reversed
   charpoly(L) (roots 1/λ), valid when det L ≠ 0 (else → step 3).
2. **Tropical limit (type 2).**  s = maximum cycle mean of the degree matrix (Karp), potentials u by Bellman–Ford;
   n^{−s}U⁻¹MU has a finite limit whose charpoly is the slope-s edge of the Newton polygon (x^d → cancellation →
   step 3).
3. **Newton polygon** of charpoly M(n) over Q[n] (Faddeev–LeVerrier).  Exact for any CMF but slow at d ≥ 7 (~250 s
   on 8F7), so it runs only for d ≤ ``max_newton_dim`` (default 6); otherwise no polynomial is returned and the
   caller logs and skips.  It was never needed on a pFq in any measured case.

Deciding a *tie* (the top modulus attained by ≥ 2 roots counted with multiplicity) and ordering the moduli is exact:
FLINT's certified root isolation (``fmpz_poly.complex_roots``) gives exact multiplicities, exactly-real real roots and
disjoint balls; equal moduli are recognised only through exact objects — conjugation, the roots of
gcd(P(x), P(−x)) (pairs x, −x), and the squarefree part S of Π(y − λ_iλ_j), which has every |λ|² as a root.
Precision only orders numbers already known to be distinct, so it affects the run time, never the answer; there is
no tolerance.  Measurement, proof sketch and validation (1084 3F2 verdicts):
``context/investigations/identify_lll/eigen_ties/README.md``.
"""
from fractions import Fraction
from functools import cmp_to_key
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import flint
import sympy as sp
from flint import arb, fmpq, fmpq_mat, fmpq_poly, fmpz_poly

RatFunc = Tuple[fmpq_poly, fmpq_poly]

DEFAULT_MAX_NEWTON_DIM = 6
_BASE_PREC = 64
_MAX_PREC = 1 << 16


# ======================================================================================================== public API
def poincare_polynomial(cmf, start: Union[Mapping, Sequence], direction: Union[Mapping, Sequence], walk_type: int,
                        trajectory_matrix=None,
                        max_newton_dim: int = DEFAULT_MAX_NEWTON_DIM) -> Optional[fmpq_poly]:
    """
    Exact Poincaré polynomial of a ``pFq`` / ``MeijerG`` trajectory's walked step (roots λ for walk type 2, 1/λ for
    walk type 1).
    :param cmf: ramanujantools CMF; ``pFq`` and ``MeijerG`` are supported (:func:`has_exact_path`); other CMFs get
        None (use :func:`poincare_polynomial_from_matrix` explicitly).
    :param start: Start point: an RT Position / mapping axis → value, or values in ``cmf.matrices`` axis order.
    :param direction: Trajectory direction, in the same forms as ``start``.
    :param walk_type: 1 (RD walks W^{−T}) or 2 (W).
    :param trajectory_matrix: The raw RT ``cmf.trajectory_matrix(direction, start)`` if already built (saves its
        build, which costs more than everything here).
    :param max_newton_dim: Largest dimension for which the slow Newton-polygon fallback is run.
    :raises ValueError: When ``walk_type`` is not 1 or 2, or ``start`` / ``direction`` is a sequence of the wrong
        length (:func:`_position`).
    :return: P ∈ Q[x] with P(0) ≠ 0; None when not applicable: another CMF family, entries that are not rational functions
        of n with rational coefficients, or only the Newton fallback applies and the dimension exceeds
        ``max_newton_dim`` (the caller should log this and skip).
    """
    _check_walk_type(walk_type)
    if not has_exact_path(cmf):
        return None
    if trajectory_matrix is None:
        trajectory_matrix = cmf.trajectory_matrix(_position(cmf, direction), _position(cmf, start))
    return poincare_polynomial_from_matrix(trajectory_matrix, walk_type, max_newton_dim)


def poincare_polynomial_from_matrix(matrix, walk_type: int,
                                    max_newton_dim: int = DEFAULT_MAX_NEWTON_DIM) -> Optional[fmpq_poly]:
    """
    Exact Poincaré polynomial of any rational step matrix M(n) (building block of :func:`poincare_polynomial`; the
    CMF-family gate lives there).  Tries the balanced limit, then (type 2) the tropical limit, then the Newton polygon.
    :param matrix: Square sympy / RT matrix whose entries are rational functions of one symbol n.
    :param walk_type: 1 (roots 1/λ of M) or 2 (roots λ).
    :param max_newton_dim: Largest dimension for which the Newton-polygon fallback is run.
    :raises ValueError: When ``walk_type`` is not 1 or 2, or (walk type 2) M(n) is nilpotent, reached on the
        Newton path (:func:`newton_poincare_poly`).
    :raises ZeroDivisionError: Walk type 1 with det M(n) ≡ 0, reached on the Newton path.
    :return: P ∈ Q[x] with P(0) ≠ 0, or None (entries not rational in n, or Newton needed above ``max_newton_dim``).
    """
    _check_walk_type(walk_type)
    try:
        R = matrix_ratfuncs(matrix)
    except ValueError:
        return None
    L = balanced_limit_matrix(R)
    if L is not None:
        cp = L.charpoly()
        if walk_type == 2:
            P = _strip_zero_roots(cp)
            if P.degree() > 0:
                return P
        elif cp.coeffs()[0] != 0:                      # det L ≠ 0: every 1/λ is a slope-0 root
            return fmpq_poly(list(reversed(cp.coeffs())))
    if walk_type == 2:
        P = tropical_limit_poly(R)
        if P is not None:
            return P
    if len(R) > max_newton_dim:
        return None
    return newton_poincare_poly(R, walk_type)


def top_tie(P: fmpq_poly) -> bool:
    """
    Exact: is the largest modulus among P's roots attained by ≥ 2 roots, counted with multiplicity?  Zero roots are
    ignored.  A tie means no geometric convergence of the walk (Poincaré–Perron gives no rate).
    :param P: Polynomial over Q (e.g. from :func:`poincare_polynomial`).
    :return: True on a tie.
    """
    groups = _modulus_groups(P, top_only=True)
    return bool(groups) and groups[0][1] >= 2


def digit_levels(P: fmpq_poly, depth: int) -> List[float]:
    """
    Digits of each eigen level at a depth: N·log10|λ1/λk| for every distinct modulus |λk| below the top modulus |λ1|,
    in descending |λk| (so ascending digits).  The last (deepest) level predicts the best form's accuracy (case A:
    1806 vs 1814 digits at N = 1000).  Moduli are grouped exactly and the logs taken from certified roots.  With a
    top tie (:func:`top_tie`) the levels predict no geometric rate.
    :param P: Polynomial over Q; zero roots are ignored.
    :param depth: Walk depth N.
    :return: The levels; empty when P has fewer than two distinct nonzero moduli.
    """
    groups = _modulus_groups(P, top_only=False)
    if len(groups) < 2:
        return []
    old = flint.ctx.prec
    try:
        flint.ctx.prec = 128
        top = groups[0][0]
        return [float((depth * (top / m).log() / arb(10).log()).mid()) for m, _ in groups[1:]]
    finally:
        flint.ctx.prec = old


# ======================================================================================================= conversion
def matrix_ratfuncs(matrix) -> List[List[RatFunc]]:
    """
    Entries of a matrix in one symbol n as reduced exact rational functions (num, den) of fmpq_poly.
    :param matrix: Square sympy / RT matrix.
    :raises ValueError: When an entry is not a rational function with rational coefficients of a single symbol.
    :return: Rows of (numerator, denominator) pairs; zero entries have numerator 0.
    """
    symbols = set().union(*(sp.sympify(e).free_symbols for e in matrix))
    if len(symbols) > 1:
        raise ValueError(f"step matrix has more than one free symbol: {symbols}")
    n = symbols.pop() if symbols else sp.Symbol("n")
    cache: Dict = {}
    return [[_reduce(*_to_ratfunc(sp.sympify(matrix[i, j]), n, cache)) for j in range(matrix.cols)]
            for i in range(matrix.rows)]


def _to_ratfunc(expr, n, cache) -> RatFunc:
    """
    sympy expression → (num, den), by walking the expression tree (no sympy expansion; not reduced).
    :param expr: The sympy expression.
    :param n: The symbol of the rational function.
    :param cache: Memo of sub-expressions already converted (shared over a matrix).
    :raises ValueError: When a node is not a rational number, n, a sum, a product or an integer power.
    :return: The pair (numerator, denominator) of ``fmpq_poly``.
    """
    if expr in cache:
        return cache[expr]
    if expr.is_Rational:
        out = (fmpq_poly([fmpq(int(expr.p), int(expr.q))]), fmpq_poly([1]))
    elif expr == n:
        out = (fmpq_poly([0, 1]), fmpq_poly([1]))
    elif expr.is_Add:
        num, den = fmpq_poly([0]), fmpq_poly([1])
        for a in expr.args:
            an, ad = _to_ratfunc(a, n, cache)
            if ad == den:
                num = num + an
            else:
                g = den.gcd(ad)
                num, den = num * (ad / g) + an * (den / g), den * (ad / g)
        out = (num, den)
    elif expr.is_Mul:
        num, den = fmpq_poly([1]), fmpq_poly([1])
        for a in expr.args:
            an, ad = _to_ratfunc(a, n, cache)
            num, den = num * an, den * ad
        out = (num, den)
    elif expr.is_Pow and expr.exp.is_Integer:
        bn, bd = _to_ratfunc(expr.base, n, cache)
        e = int(expr.exp)
        out = (bn ** e, bd ** e) if e >= 0 else (bd ** (-e), bn ** (-e))
    else:
        raise ValueError(f"not a rational function of {n} over Q: {expr}")
    cache[expr] = out
    return out


def _reduce(num: fmpq_poly, den: fmpq_poly) -> RatFunc:
    """
    Cancels the gcd of a rational function's numerator and denominator.
    :param num: The numerator.
    :param den: The denominator.
    :raises ValueError: When the denominator is zero.
    :return: The reduced pair (num, den).
    """
    if den.is_zero():
        raise ValueError("zero denominator")
    g = num.gcd(den)
    if not g.is_one() and not g.is_zero():
        num, den = num / g, den / g
    return num, den


def _deg_lc(f: RatFunc) -> Tuple[Optional[int], fmpq]:
    """
    (degree, leading coefficient) of a rational function at n = ∞; (None, 0) for 0.
    :param f: The rational function (num, den).
    :return: The pair (deg num − deg den, lc num / lc den).
    """
    num, den = f
    if num.is_zero():
        return None, fmpq(0)
    return num.degree() - den.degree(), num.leading_coefficient() / den.leading_coefficient()


# =================================================================================================== limit matrices
def balanced_limit_matrix(R: List[List[RatFunc]]) -> Optional[fmpq_mat]:
    """
    L = lim D⁻¹ M D with D = diag(n^{s·i}) and s read off the entry degrees (deg M_ij + s(j−i) ≤ 0 for all i, j).
    :param R: Step matrix as rational functions (:func:`matrix_ratfuncs`).
    :return: L (charpoly(L) = lim charpoly M(n)), or None when no s gives a finite limit.
    """
    d = len(R)
    lo, hi = None, None
    for i in range(d):
        for j in range(d):
            dg, _ = _deg_lc(R[i][j])
            if dg is None:
                continue
            if i == j and dg > 0:
                return None
            if j > i:
                b = Fraction(-dg, j - i)
                hi = b if hi is None else min(hi, b)
            elif j < i:
                b = Fraction(dg, i - j)
                lo = b if lo is None else max(lo, b)
    s = lo if lo is not None else (hi if hi is not None else Fraction(0))
    if hi is not None and s > hi:
        return None
    L = fmpq_mat(d, d)
    for i in range(d):
        for j in range(d):
            dg, lc = _deg_lc(R[i][j])
            if dg is not None and dg + s * (j - i) == 0:
                L[i, j] = lc
    return L


def tropical_limit_poly(R: List[List[RatFunc]]) -> Optional[fmpq_poly]:
    """
    Top-slope edge polynomial of the Newton polygon of charpoly M(n), from leading terms only (walk type 2).
    s = maximum cycle mean of W_ij = deg M_ij (Karp); u = shortest-path potentials for s − W_ij (Bellman–Ford, no
    negative cycle by the choice of s); then n^{−s}U⁻¹MU → L with L_ij = lc(M_ij) where deg M_ij − s + u_j − u_i = 0.
    :param R: Step matrix as rational functions.
    :return: charpoly(L) without zero roots, or None (no cycle, or charpoly(L) = x^d: a cancellation, use Newton).
    """
    d = len(R)
    W = [[_deg_lc(R[i][j])[0] for j in range(d)] for i in range(d)]
    # Karp: Dk[k][v] = max weight of a k-edge walk ending at v (any start)
    Dk: List[List[Optional[int]]] = [[0] * d] + [[None] * d for _ in range(d)]
    for k in range(1, d + 1):
        for v in range(d):
            cands = [Dk[k - 1][u] + W[u][v] for u in range(d) if Dk[k - 1][u] is not None and W[u][v] is not None]
            Dk[k][v] = max(cands) if cands else None
    s = None
    for v in range(d):
        if Dk[d][v] is None:
            continue
        m = min(Fraction(Dk[d][v] - Dk[k][v], d - k) for k in range(d) if Dk[k][v] is not None)
        s = m if s is None or m > s else s
    if s is None:
        return None
    u = [Fraction(0)] * d
    for _ in range(d + 1):
        changed = False
        for i in range(d):
            for j in range(d):
                if W[i][j] is not None and u[i] + s - W[i][j] < u[j]:
                    u[j] = u[i] + s - W[i][j]
                    changed = True
        if not changed:
            break
    L = fmpq_mat(d, d)
    for i in range(d):
        for j in range(d):
            if W[i][j] is not None and W[i][j] - s + u[j] - u[i] == 0:
                L[i, j] = _deg_lc(R[i][j])[1]
    P = _strip_zero_roots(L.charpoly())
    return P if P.degree() > 0 else None


# ===================================================================================================== Newton polygon
def newton_poincare_poly(R: List[List[RatFunc]], walk_type: int) -> fmpq_poly:
    """
    Dominant Poincaré polynomial from the full Newton polygon of charpoly M(n) over Q[n] (any CMF; slow at d ≥ 7).
    :param R: Step matrix as rational functions.
    :param walk_type: 1 (roots 1/λ) or 2 (roots λ).
    :raises ZeroDivisionError: Walk type 1 with det M(n) ≡ 0.
    :raises ValueError: Walk type 2 with M(n) nilpotent (charpoly x^d, every eigenvalue ≡ 0).
    :return: Monic P ∈ Q[x], P(0) ≠ 0.
    """
    D = fmpq_poly([1])
    for row in R:
        for num, den in row:
            if not num.is_zero():
                D = D * (den / D.gcd(den))
    zero = fmpq_poly([0])
    A = [[num * (D / den) if not num.is_zero() else zero for num, den in row] for row in R]   # A = D·M polynomial
    c = _charpoly_over_qn(A)
    d = len(c) - 1
    dl = [_deg_lc((ci, fmpq_poly([1]))) for ci in c]
    if walk_type == 1:                                  # charpoly of A^{-1}: coefficients c_{d−i} / c_d
        dd, ld = dl[d]
        if dd is None:
            raise ZeroDivisionError("det M(n) is identically 0")
        dl = [(None, fmpq(0)) if dl[d - i][0] is None else (dl[d - i][0] - dd, dl[d - i][1] / ld)
              for i in range(d + 1)]
    P = _newton_top_edge(dl)
    # undo A = D·M: type 2 λ_M = λ_A / D, type 1 1/λ_M = D / λ_A → μ scaled by lc(D)^{±1}
    lcD = D.leading_coefficient()
    scale = lcD if walk_type == 2 else 1 / lcD
    P = fmpq_poly([a * scale ** k for k, a in enumerate(P.coeffs())])
    return P / P.leading_coefficient()


def _charpoly_over_qn(A: List[List[fmpq_poly]]) -> List[fmpq_poly]:
    """
    Faddeev–LeVerrier over Q[n]: [c_0 = 1, c_1, …, c_d] with charpoly = Σ c_i x^{d−i}.
    :param A: Square matrix of polynomials in n.
    :return: The coefficients c_0 … c_d.
    """
    d = len(A)
    zero = fmpq_poly([0])
    Mk = [[fmpq_poly([1]) if i == j else zero for j in range(d)] for i in range(d)]
    c = [fmpq_poly([1])]
    for k in range(1, d + 1):
        AM = [[sum((A[i][m] * Mk[m][j] for m in range(d) if not A[i][m].is_zero() and not Mk[m][j].is_zero()),
                   zero) for j in range(d)] for i in range(d)]
        ck = -sum((AM[i][i] for i in range(d)), zero) / k
        c.append(ck)
        if k < d:
            Mk = [[AM[i][j] + ck if i == j else AM[i][j] for j in range(d)] for i in range(d)]
    return c


def _newton_top_edge(dl: List[Tuple[Optional[int], fmpq]]) -> fmpq_poly:
    """
    Edge polynomial of the dominant slope s* = max_{i≥1} deg c_i / i (eigenvalues ~ μ n^{s*}), zero roots
    removed.
    :param dl: [(deg, lc)] of c_0..c_d (``(None, 0)`` for a zero coefficient).
    :raises ValueError: When c_1 … c_d are all ≡ 0 (charpoly x^d: M(n) is nilpotent, every eigenvalue ≡ 0, so
        there is no dominant slope and no Poincaré polynomial).
    :return: The edge polynomial in μ.
    """
    d = len(dl) - 1
    pts = [(i, dg) for i, (dg, _) in enumerate(dl) if dg is not None and i >= 1]
    if not pts:
        raise ValueError("charpoly of M(n) is x^d (M(n) is nilpotent): every eigenvalue is 0, no Poincaré polynomial")
    s = max(Fraction(dg, i) for i, dg in pts)
    coeffs = [fmpq(0)] * (d + 1)                        # coeffs[k] = coefficient of μ^k
    coeffs[d] = dl[0][1]
    for i, dg in pts:
        if Fraction(dg, i) == s:
            coeffs[d - i] = dl[i][1]
    return _strip_zero_roots(fmpq_poly(coeffs))


# ===================================================================================================== modulus groups
def _modulus_groups(P: fmpq_poly, top_only: bool) -> List[Tuple[arb, int]]:
    """
    Roots of P grouped by exactly equal modulus, in strictly descending modulus.
    :param P: Polynomial over Q (zero roots are ignored).
    :param top_only: Resolve only the top group (cheaper; the rest of the list is then not returned).
    :return: [(modulus ball, number of roots with multiplicity)]; only the first entry when ``top_only``.
    """
    Pz = _integer_poly(_strip_zero_roots(P))
    if Pz.degree() <= 0:
        return []
    old = flint.ctx.prec
    try:
        return _resolve_groups(Pz, top_only)
    finally:
        flint.ctx.prec = old


def _resolve_groups(Pz: fmpz_poly, top_only: bool) -> List[Tuple[arb, int]]:
    """
    Exact grouping: union roots equal in modulus by conjugation and by ±x pairs (exact), raise precision while
    groups' modulus balls overlap, then settle remaining overlaps through S (equal |λ|² ⇔ same root of S).
    Sets ``flint.ctx.prec`` (the caller restores it).
    :param Pz: Integer polynomial without zero roots.
    :param top_only: Resolve only the top group.
    :raises RuntimeError: When the precision would exceed ``_MAX_PREC``.
    :return: As :func:`_modulus_groups`.
    """
    neg = fmpz_poly([(-1) ** k * int(v) for k, v in enumerate(Pz.coeffs())])
    g = Pz.gcd(neg)                                     # roots x of P with −x also a root
    prec = _BASE_PREC
    while True:
        flint.ctx.prec = prec
        rts = Pz.complex_roots()
        groups = _exact_unions(rts, g)
        if groups is not None:
            clusters = _clusters(rts, groups)
            todo = clusters[:1] if top_only else clusters
            if all(len(cl) == 1 for cl in todo):
                return _summaries(rts, [cl[0] for cl in todo])
            if prec >= 4 * _BASE_PREC:                  # overlaps that persist: settle them exactly through S
                out = []
                for cl in todo:
                    out.extend(_split_cluster_by_s(Pz, cl, rts) if len(cl) > 1 else _summaries(rts, cl))
                return out[:1] if top_only else out
        prec *= 2
        if prec > _MAX_PREC:
            raise RuntimeError("precision escalation did not terminate")


def _exact_unions(rts, g: fmpz_poly) -> Optional[List[List[int]]]:
    """
    Groups of root indices joined by exact equalities of modulus (λ̄ and −x), or None if the balls are too wide
    to tell which isolating ball holds λ̄ or −x (raise precision).
    :param rts: P's isolated roots, ``[(ball, multiplicity)]``.
    :param g: gcd(P(x), P(−x)), whose roots x have −x also a root.
    :return: Lists of root indices (a union-find partition), or None.
    """
    k = len(rts)
    parent = list(range(k))

    def find(a):
        """
        Union-find root of index ``a`` (with path halving).
        :param a: A root index.
        :return: The representative index.
        """
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def unique_hit(ball):
        """
        The index of the only root ball that overlaps ``ball``.
        :param ball: A complex ball.
        :return: The index, or None when no ball or several balls overlap it.
        """
        hits = [j for j, (c, _) in enumerate(rts) if c.overlaps(ball)]
        return hits[0] if len(hits) == 1 else None

    for i, (c, _) in enumerate(rts):
        if not c.imag.is_zero():                        # λ̄ is a root of P: the one ball it meets is λ̄'s
            j = unique_hit(c.conjugate())
            if j is None:
                return None
            parent[find(i)] = find(j)
    if g.degree() > 0:
        for r, _ in g.complex_roots():
            i = unique_hit(r)
            if i is None:
                return None
            if rts[i][0].imag.is_zero():                # real x with −x a root (non-real ± pairs: left to S)
                j = unique_hit(-rts[i][0])
                if j is None:
                    return None
                parent[find(i)] = find(j)
    out: Dict[int, List[int]] = {}
    for i in range(k):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def _clusters(rts, groups: List[List[int]]) -> List[List[List[int]]]:
    """
    Groups whose modulus balls overlap (transitively), in descending modulus; a singleton cluster is a group
    whose modulus is certified distinct from every other group's.
    :param rts: P's isolated roots, ``[(ball, multiplicity)]``.
    :param groups: Groups of root indices of equal modulus (:func:`_exact_unions`).
    :return: Clusters (lists of groups), in descending modulus.
    """
    mods = [(gr, abs(rts[gr[0]][0])) for gr in groups]
    mods = _sorted_desc(mods, lambda t: t[1])
    clusters: List[List[Tuple[List[int], arb]]] = []
    for gr, m in mods:
        if clusters and any(m.overlaps(m2) for _, m2 in clusters[-1]):
            clusters[-1].append((gr, m))
        else:
            clusters.append([(gr, m)])
    # merging by the sorted order alone can miss an overlap with an earlier cluster when balls differ in width
    merged = True
    while merged:
        merged = False
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                if any(m1.overlaps(m2) for _, m1 in clusters[a] for _, m2 in clusters[b]):
                    clusters[a].extend(clusters.pop(b))
                    merged = True
                    break
            if merged:
                break
    clusters = _sorted_desc(clusters, lambda cl: _sorted_desc([m for _, m in cl], lambda m: m)[0])
    return [[gr for gr, _ in cl] for cl in clusters]


def _summaries(rts, groups: List[List[int]]) -> List[Tuple[arb, int]]:
    """
    (modulus ball, root count with multiplicity) of each group.
    :param rts: P's isolated roots, ``[(ball, multiplicity)]``.
    :param groups: Groups of root indices of equal modulus.
    :return: One pair per group, in the given order.
    """
    return [(abs(rts[gr[0]][0]), sum(rts[i][1] for i in gr)) for gr in groups]


def _split_cluster_by_s(Pz: fmpz_poly, cluster: List[List[int]], rts) -> List[Tuple[arb, int]]:
    """
    Exact split of overlapping groups: S = squarefree part of Π(y − λ_iλ_j) over the irreducible factors holding
    the cluster's roots contains every |λ|² = λ·λ̄ of them (λ̄ is a root of λ's own factor).  Raise precision until
    each group's |λ|² meets exactly one root of S; equal S-root ⇔ equal modulus; then order the distinct S-roots.
    :param Pz: The integer polynomial.
    :param cluster: Groups of root indices whose modulus balls overlap.
    :param rts: P's isolated roots at the precision the cluster was found.
    :raises RuntimeError: When the precision would exceed ``_MAX_PREC``.
    :return: [(modulus ball, root count)] per distinct modulus, in descending modulus.
    """
    balls = [rts[i][0] for gr in cluster for i in gr]
    keep = fmpz_poly([1])
    for f, _ in Pz.factor()[1]:
        if any(r.overlaps(b) for r, _ in f.complex_roots() for b in balls):
            keep = keep * f
    S = _modulus_square_poly(keep)
    prec = flint.ctx.prec
    while prec <= _MAX_PREC:
        flint.ctx.prec = prec
        cur = Pz.complex_roots()
        # re-identify each group's representative at this precision (a root ball shrinks inside its old ball)
        reps = []
        for gr in cluster:
            hits = [j for j, (c, _) in enumerate(cur) if c.overlaps(rts[gr[0]][0])]
            reps.append(hits[0] if len(hits) == 1 else None)
        sroots = [c.real for c, _ in S.complex_roots() if c.imag.is_zero() and c.real > 0]
        match = []
        for rep in reps:
            if rep is None:
                match = None
                break
            hits = [j for j, s in enumerate(sroots) if s.overlaps(abs(cur[rep][0]) ** 2)]
            if len(hits) != 1:
                match = None
                break
            match.append(hits[0])
        if match is not None:
            ids = _sorted_desc(sorted(set(match)), lambda j: sroots[j])
            if all(sroots[a].lower() > sroots[b].upper() for a, b in zip(ids, ids[1:])):
                out = []
                for j in ids:
                    count = sum(rts[i][1] for gr, mj in zip(cluster, match) if mj == j for i in gr)
                    out.append((sroots[j].sqrt(), count))
                return out
        prec *= 2
    raise RuntimeError("precision escalation did not terminate")


def _modulus_square_poly(Pz: fmpz_poly) -> fmpz_poly:
    """
    Squarefree part of R(y) = Π_{i,j}(y − λ_iλ_j) over P's roots (with multiplicity), from power sums:
    p_k(R) = p_k(P)².
    :param Pz: Integer polynomial.
    :return: The squarefree integer polynomial S.
    """
    co = [fmpq(int(v)) for v in reversed(Pz.coeffs())]
    co = [v / co[0] for v in co]
    d = len(co) - 1
    K = d * d
    p = [fmpq(0)] * (K + 1)
    for k in range(1, K + 1):                           # Newton's identities: power sums of P
        acc = -k * co[k] if k <= d else fmpq(0)
        for i in range(1, min(k, d + 1)):
            acc -= co[i] * p[k - i]
        p[k] = acc
    q = [v * v for v in p]
    c = [fmpq(1)] + [fmpq(0)] * K                       # R from its power sums
    for k in range(1, K + 1):
        acc = q[k]
        for i in range(1, k):
            acc += c[i] * q[k - i]
        c[k] = -acc / k
    Rz = _integer_poly(fmpq_poly(list(reversed(c))))
    S = fmpz_poly([1])
    for f, _ in Rz.factor_squarefree()[1]:
        S = S * f
    return S


# ============================================================================================================ helpers
def _sorted_desc(items: list, ball) -> list:
    """
    Items sorted by descending ball midpoint, compared exactly (a float midpoint cannot order balls that differ
    below double precision, e.g. moduli 1 and 1 + 1e-60).
    :param items: Items to sort.
    :param ball: Item → arb.
    :return: The sorted list.
    """
    def cmp(a, b):
        """
        Compares two items by their balls' midpoints, larger first.
        :param a: An item.
        :param b: An item.
        :return: −1, 0 or 1.
        """
        ma, mb = ball(a).mid(), ball(b).mid()
        return -1 if ma > mb else (1 if ma < mb else 0)
    return sorted(items, key=cmp_to_key(cmp))


def _strip_zero_roots(P: fmpq_poly) -> fmpq_poly:
    """
    P / x^k with k the multiplicity of the root 0.
    :param P: Polynomial over Q.
    :return: P without zero roots.
    """
    c = P.coeffs()
    k = next((i for i, v in enumerate(c) if v != 0), len(c))
    return fmpq_poly(c[k:])


def _integer_poly(P: fmpq_poly) -> fmpz_poly:
    """
    Integer polynomial with the same roots (the numerator of P).
    :param P: Polynomial over Q.
    :return: The integer polynomial.
    """
    return fmpz_poly([int(v) for v in P.numer().coeffs()])


def _check_walk_type(walk_type: int) -> None:
    """
    Guardrail for the walk type.
    :param walk_type: The walk type.
    :raises ValueError: When it is not 1 or 2.
    """
    if walk_type not in (1, 2):
        raise ValueError(f"walk_type must be 1 or 2, got {walk_type!r}")


def has_exact_path(cmf) -> bool:
    """
    Whether RD computes this CMF's Poincaré eigenvalues with the exact path by default (``identification.EIGEN = 'auto'``
    and ``TrajectoryAttributesHandler.sorted_eigenvalues``): pFq and Meijer-G (R55, 2026-12-06).  The method itself is
    valid for any rational step matrix (module docstring); other families are left to the caller.
    :param cmf: ramanujantools CMF.
    :return: True for pFq and MeijerG.
    """
    try:
        from ramanujantools.cmf import MeijerG, pFq
    except ImportError:                                 # pragma: no cover - ramanujantools is a dependency
        return False
    return isinstance(cmf, (pFq, MeijerG))



def _position(cmf, values):
    """
    RT Position from a mapping (kept as is if already a Position) or from values in ``cmf.matrices`` axis order.
    :param cmf: ramanujantools CMF (its axes order the values).
    :param values: A mapping axis → value, or a sequence of values.
    :raises ValueError: When a sequence's length differs from the number of axes.
    :return: The Position.
    """
    from ramanujantools import Position
    if isinstance(values, Mapping):
        return values if isinstance(values, Position) else Position(dict(values))
    axes = list(cmf.matrices.keys())
    if len(values) != len(axes):
        raise ValueError(f"expected {len(axes)} coordinates, got {len(values)}")
    return Position({a: sp.Rational(v) for a, v in zip(axes, values)})


__all__ = ["poincare_polynomial", "poincare_polynomial_from_matrix", "has_exact_path", "top_tie", "digit_levels",
           "balanced_limit_matrix", "tropical_limit_poly", "newton_poincare_poly", "matrix_ratfuncs",
           "DEFAULT_MAX_NEWTON_DIM"]
