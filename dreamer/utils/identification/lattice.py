"""
LLL relation lattices of a walk column, built from integers truncated to what the weight needs.

For constants L_1 … L_m and a column x = a / max|a| (k entries) the unknowns are u = (q, p_1, …, p_m) ∈ Z^{(m+1)k}
and the residuals are r_j = p_j·x − L_j·q·x.  The basis rows are the unit vectors of u, each extended by
round(10^w · ∂r_j/∂u) for every j.  A vector of the reduced basis is short only if its coefficients are small *and*
every residual is below ≈ 10^−w, i.e. the forms p_j/q hold to about w digits — LLL at weight w returns the relations
that hold beyond w (and chance relations near w; see :mod:`.significance`).  m = 1 is the usual form (p, q).

**Truncation.**  An entry needs only absolute accuracy ≈ 1 unit (rounding already costs that).  With a and max|a|
truncated to their leading b bits, |a_t/amax_t − a/amax| ≤ 2^{2−b}, so the entry error is ≤ 10^w·(1 + max|L|)·2^{2−b}
≤ ½ for b = ⌈w·log2 10 + log2(1 + max|L|)⌉ + 3; the constant is needed to P_e = w + 1 digits (error ≤ 10^{w−P_e}).
So building and reducing the lattice costs the same whatever the column's size.

**LLL backend** (R89).  Every reduction goes through :func:`lll_reduce`: python-flint's ``fmpz_mat.lll()`` (FLINT's
``fmpz_lll``) or fpylll's ``LLL.reduction`` (fplll's wrapper), chosen by ``identification.LLL_BACKEND``.  Both use the
same LLL parameters, δ = :data:`LLL_DELTA` = 0.99 and η = :data:`LLL_ETA` = 0.51 (fpylll's defaults, which RD always
used), so both return a (0.99, 0.51)-LLL-reduced basis of the same lattice; the bases themselves may differ (an LLL
basis is not unique).  The default is fpylll: FLINT's LLL is ≈ 4× faster with python-flint 0.9 (FLINT 3.6), but slower
with python-flint 0.8 (FLINT 3.3, as on Zeus), and it changed 11 of 24 000 rows in the parity run
(``context/investigations/search_speed/r89_parity``).
"""
import math
from typing import List, Optional, Sequence, Tuple

from flint import fmpz

from dreamer.configs.identification import LLL_BACKEND_CHOICES

from dreamer.utils.identification.scoring import Form, IntegerColumn, _pow10_fmpz, pow10

_LOG2_10 = math.log2(10)

JointForm = Tuple[Tuple[int, ...], List[Tuple[int, ...]]]       # (q, [p_1, …, p_m])

#: The LLL backends of :func:`lll_reduce` (the allowed values of ``identification.LLL_BACKEND``).
LLL_BACKENDS = LLL_BACKEND_CHOICES
#: Backend used when a caller passes ``backend=None`` (keep equal to ``identification.LLL_BACKEND``'s default).
DEFAULT_LLL_BACKEND = "fpylll"
#: Lovász parameter δ of every reduction (fpylll's default, and FLINT's).
LLL_DELTA = 0.99
#: Size-reduction parameter η of every reduction (fpylll's default, and FLINT's).
LLL_ETA = 0.51


def lll_reduce(rows: Sequence[Sequence[int]], backend: Optional[str] = None) -> List[List[int]]:
    """
    LLL reduction (δ = :data:`LLL_DELTA`, η = :data:`LLL_ETA`) of the integer row basis ``rows``.

    Both backends return a (δ, η)-reduced basis of the lattice spanned by the rows, roughly shortest first, with the
    zero rows of a linearly dependent input first; the two bases may differ (an LLL-reduced basis is not unique).
    :param rows: Integer vectors of one length (Python ints or anything ``int()`` accepts; any size).
    :param backend: ``"flint"`` (python-flint ``fmpz_mat.lll``) or ``"fpylll"``; None = :data:`DEFAULT_LLL_BACKEND`.
    :raises ValueError: For an unknown backend.
    :return: The reduced rows as Python ints (as many rows as given; ``[]`` for no rows).
    """
    backend = DEFAULT_LLL_BACKEND if backend is None else backend
    if backend not in LLL_BACKENDS:
        raise ValueError(f"unknown LLL backend {backend!r} (use one of {LLL_BACKENDS})")
    rows = [[int(x) for x in r] for r in rows]
    if not rows:
        return []
    if backend == "flint":
        from flint import fmpz_mat
        reduced = fmpz_mat(rows).lll(delta=LLL_DELTA, eta=LLL_ETA)
        return [[int(x) for x in r] for r in reduced.tolist()]
    from fpylll import IntegerMatrix, LLL
    B = IntegerMatrix.from_matrix(rows)
    LLL.reduction(B, delta=LLL_DELTA, eta=LLL_ETA)
    return [[int(B[i, j]) for j in range(B.ncols)] for i in range(B.nrows)]


def _truncate(x, shift: int):
    """
    Drop ``shift`` low bits of |x|, keeping the sign (truncation towards zero).
    :param x: An integer (Python ``int`` or FLINT ``fmpz``; the result has the same type).
    :param shift: The number of bits to drop.
    :return: The truncated integer.
    """
    return x >> shift if x >= 0 else -((-x) >> shift)


def _lattice_entries(column: IntegerColumn, lints: Sequence[int], precision: int, weight: int):
    """
    The residual entries round(10^w·x_i) and round(10^w·L_j·x_i) from truncated integers (see the module docstring
    for the bit count; entries are accurate to about one unit).
    :param column: The column as integers.
    :param lints: round(L_j·10^P) per constant (may be empty).
    :param precision: P.
    :param weight: w.
    :raises ValueError: When P ≤ w.
    :return: (X, LX) with X[i] ≈ 10^w·x_i and LX[j][i] ≈ 10^w·L_j·x_i.
    """
    if precision < weight + 1:
        raise ValueError(f"constant precision {precision} must exceed the weight {weight}")
    lmax = max(abs(x) for x in lints) / pow10(precision) if lints else 0.0
    bits = math.ceil(weight * _LOG2_10 + math.log2(1 + lmax)) + 3
    amax = column.amax
    shift = max(0, amax.bit_length() - bits)
    # FLINT floor division (//) and shifts have Python's semantics; results are converted back to Python ints
    a_t = [_truncate(x, shift) for x in column.fmpz_entries]
    amax_t = fmpz(amax) >> shift
    p_e = weight + 1
    ten_w = _pow10_fmpz(weight)
    X = [int(x * ten_w // amax_t) for x in a_t]
    LX = []
    cut, scale = _pow10_fmpz(precision - p_e), amax_t * _pow10_fmpz(p_e)
    for lint in lints:
        lint = fmpz(lint)
        lt = lint // cut if lint >= 0 else -((-lint) // cut)
        LX.append([int(x * lt * ten_w // scale) for x in a_t])
    return X, LX


def _reduce(column: IntegerColumn, lints: Sequence[int], precision: int, weight: int,
            backend: Optional[str] = None) -> List[List[int]]:
    """
    LLL-reduced coefficient vectors u = (q, p_1, …, p_m) of the relation lattice (zero rows dropped).
    :param column: The column as integers.
    :param lints: round(L_j·10^P) per constant.
    :param precision: P.
    :param weight: w.
    :param backend: LLL backend (:func:`lll_reduce`).
    :raises ValueError: When P ≤ w (from :func:`_lattice_entries`).
    :return: Integer vectors (the identity part of each reduced row), in LLL order (roughly shortest first).
    """
    k, m = column.k, len(lints)
    X, LX = _lattice_entries(column, lints, precision, weight)
    dim = (m + 1) * k
    rows = []
    for i in range(k):                      # q_i: −L_j·x_i in every residual j
        r = [0] * (dim + m)
        r[i] = 1
        for j in range(m):
            r[dim + j] = -LX[j][i]
        rows.append(r)
    for j in range(m):                      # p_j,i: x_i in residual j only
        for i in range(k):
            r = [0] * (dim + m)
            r[(j + 1) * k + i] = 1
            r[dim + j] = X[i]
            rows.append(r)
    out = []
    for row in lll_reduce(rows, backend):
        u = row[:dim]
        if any(u):
            out.append(u)
    return out


def _parallel(p: Sequence[int], q: Sequence[int]) -> bool:
    """
    Whether p and q are parallel (all 2×2 minors vanish; true also when either is zero).
    :param p: An integer vector.
    :param q: An integer vector of the same length.
    :return: True if p ∥ q.
    """
    k = len(p)
    return all(p[i] * q[j] - p[j] * q[i] == 0 for i in range(k) for j in range(i + 1, k))


def joint_relations(column: IntegerColumn, lints: Sequence[int], precision: int, weight: int,
                    backend: Optional[str] = None) -> List[JointForm]:
    """
    Common-denominator relations p_j·v ≈ L_j·(q·v) for every j, from one LLL reduction at weight 10^w.

    Returned forms are primitive (gcd 1), oriented so that q·v > 0, and non-degenerate: q·v ≠ 0 and no p_j ∥ q
    (p_j ∥ q would make p_j·v/q·v a rational constant).  They are *candidates*: their digits and significance are
    checked by the caller.
    :param column: The column as integers.
    :param lints: round(L_j·10^P) per constant.
    :param precision: P (must exceed ``weight``).
    :param weight: w, the weight's decimal exponent.
    :param backend: LLL backend (:func:`lll_reduce`; None = the default).
    :raises ValueError: When P ≤ w.
    :return: List of (q, [p_1, …, p_m]).
    """
    k = column.k
    out, seen = [], set()
    for u in _reduce(column, lints, precision, weight, backend):
        g = math.gcd(*u)
        u = [c // g for c in u]
        q = u[:k]
        den = column.dot(q)
        if den == 0:
            continue
        if den < 0:
            u = [-c for c in u]
            q = u[:k]
        ps = [tuple(u[(j + 1) * k:(j + 2) * k]) for j in range(len(lints))]
        if any(_parallel(p, q) for p in ps):
            continue
        key = tuple(u)
        if key not in seen:
            seen.add(key)
            out.append((tuple(q), ps))
    return out


def relations(column: IntegerColumn, lints: Sequence[int], precision: int, weight: int,
              backend: Optional[str] = None) -> List[Form]:
    """
    Single-constant candidate forms (p, q) with p·v/q·v ≈ L, from one LLL reduction (see :func:`joint_relations`).
    :param column: The column as integers.
    :param lints: [round(L·10^P)] (one constant).
    :param precision: P (must exceed ``weight``).
    :param weight: w.
    :param backend: LLL backend (:func:`lll_reduce`; None = the default).
    :raises ValueError: When more than one constant is given, or P ≤ w.
    :return: List of (p, q).
    """
    if len(lints) != 1:
        raise ValueError("relations() takes exactly one constant; use joint_relations() for several")
    return [(ps[0], q) for q, ps in joint_relations(column, lints, precision, weight, backend)]


def column_relations(column: IntegerColumn, weight: int, backend: Optional[str] = None) -> List[Tuple[int, ...]]:
    """
    Dependences d·v ≈ 0 of the column alone, from one LLL reduction of the rows e_i | round(10^w·x_i), x = a/max|a|
    (k × (k+1), well under a millisecond).  Candidates only: the caller keeps the significant ones that also grow
    with depth (:func:`dreamer.utils.identification.significance.dependence_excess`).
    :param column: The column as integers.
    :param weight: w.
    :param backend: LLL backend (:func:`lll_reduce`; None = the default).
    :return: Primitive integer vectors (sign: first non-zero entry positive), in LLL order.
    """
    return next(iter(column_relations_ladder(column, [weight], backend)))[1]


def column_relations_ladder(column: IntegerColumn, weights: Sequence[int], backend: Optional[str] = None):
    """
    :func:`column_relations` at every weight, ascending, each reduction warm-started from the previous one: the rows
    U·(e_i | round(10^w·x_i)), U the previous reduced basis's unimodular part, span the same lattice and are already
    nearly reduced at the next weight (R44 (h): 2.3–2.5× faster on the largest benchmark columns; the relations the
    pipeline accepts are the same — ``context/investigations/identify_lll/weights/README.md`` §9).
    :param column: The column as integers.
    :param weights: Ascending weights.
    :param backend: LLL backend (:func:`lll_reduce`; None = the default).
    :return: Iterator of (w, candidate dependences at w).
    """
    k, U = column.k, None
    for w in weights:
        X, _ = _lattice_entries(column, [], w + 1, w)
        if U is None:
            rows = [[1 if i == j else 0 for j in range(k)] + [X[i]] for i in range(k)]
        else:
            fx = [fmpz(x) for x in X]
            rows = [list(U[i]) + [int(sum((U[i][t] * fx[t] for t in range(k)), fmpz(0)))] for i in range(k)]
        U = [r[:k] for r in lll_reduce(rows, backend)]
        out = []
        for d in U:
            if not any(d):
                continue
            g = math.gcd(*d)
            d = [c // g for c in d]
            if next(c for c in d if c) < 0:
                d = [-c for c in d]
            out.append(tuple(d))
        yield w, out


def reduce_rows(rows: Sequence[Sequence[int]], backend: Optional[str] = None) -> List[List[int]]:
    """
    LLL-reduced basis (plain Euclidean norm) of the integer span of ``rows`` — the rows may be linearly dependent.
    :param rows: Integer vectors of one length.
    :param backend: LLL backend (:func:`lll_reduce`; None = the default).
    :return: The non-zero reduced vectors, shortest first.
    """
    return [r for r in lll_reduce(rows, backend) if any(r)]


def relations_modular(column: IntegerColumn, lints: Sequence[int], precision: int, weight: int, modulus: int,
                      congruence_weight: int = 10 ** 20, backend: Optional[str] = None) -> List[Form]:
    """
    Single-constant candidate forms (p, q) with p·v/q·v ≈ L AND p·a ≡ q·a ≡ 0 (mod ``modulus``), a = the column's
    integers — one LLL reduction (ledger R2 (z), ``context/investigations/identify_lll/common_factor/``).

    The best-δ form of a level can be one whose P = p·a and Q = q·a share a large factor (4F3(½) shard 4140 at depth N:
    lcm(1, …, 2N)), which shrinks the reduced denominator; the plain lattice minimises the coefficients and returns
    another member of the level.  Rows: q_i, p_i (identity part, the relation column 10^w·(p·x − L·q·x) as in
    :func:`joint_relations`, and two congruence columns C·(a_i mod M) for p·a and q·a) plus two rows C·M; a short
    vector has both congruences exact.  C = ``congruence_weight`` only needs to exceed the norms of interest (10^30
    made floating-point LLL fail on 4F3 columns; 10^20 works).
    :param column: The column as integers.
    :param lints: [round(L·10^P)] (one constant).
    :param precision: P (must exceed ``weight``).
    :param weight: w.
    :param modulus: M ≥ 1.
    :param congruence_weight: C.
    :param backend: LLL backend (:func:`lll_reduce`; None = the default).
    :raises ValueError: When more than one constant is given, or P ≤ w.
    :return: List of (p, q) satisfying both congruences, with p, q non-zero and not parallel; unlike
        :func:`joint_relations` they are not made primitive, not oriented (q·v may be negative) and not
        de-duplicated.
    """
    if len(lints) != 1:
        raise ValueError("relations_modular() takes exactly one constant")
    k = column.k
    X, LX = _lattice_entries(column, lints, precision, weight)
    am = [int(x) % modulus for x in column.a]
    dim = 2 * k
    B = [[0] * (dim + 3) for _ in range(dim + 2)]
    for i in range(k):                          # q_i
        B[i][i] = 1
        B[i][dim] = -LX[0][i]
        B[i][dim + 2] = congruence_weight * am[i]
    for i in range(k):                          # p_i
        r = k + i
        B[r][r] = 1
        B[r][dim] = X[i]
        B[r][dim + 1] = congruence_weight * am[i]
    B[dim][dim + 1] = congruence_weight * modulus
    B[dim + 1][dim + 2] = congruence_weight * modulus
    out = []
    for u in lll_reduce(B, backend):
        if u[dim + 1] or u[dim + 2]:
            continue
        q, p = tuple(u[:k]), tuple(u[k:dim])
        if any(q) and any(p) and not _parallel(p, q):
            out.append((p, q))
    return out
