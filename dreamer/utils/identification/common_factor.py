"""
Common-factor cells: same-level forms with a large gcd(P, Q) that the plain relation lattice misses (ledger R95).

Some trajectories have two genuine forms in one convergence level.  The better one has P = p·a and Q = q·a sharing a
large factor g, so its reduced denominator Q/g is much smaller and its δ much higher.  The relation lattice returns
the *short* members of the level, so it finds that form only by chance.  This module measures the common-factor
structure from the walk column a itself — no CMF assumption (unlike ``modular_lcm_factors``, which assumes the pFq
lcm(1..kN)) — and runs one relation LLL inside each structured part of the column.

**Blocks.**  The primes ≤ N/2 form one block lcm(1, …, N/2) plus one block ℓ^e per prime ℓ whose column entries have
positive valuation (e from those valuations; PadicInterpolation's "exceptional small primes").  The primes > N/2 are
grouped, in order, into blocks of about :data:`BLOCK_DIGITS` digits, up to the proved cap below.

**Structure test (Lemma 1).**  a content-free, M a block's modulus, L_M = {v ∈ Z^k : v·a ≡ 0 (mod M)} (index M, since
some entry is a unit modulo every ℓ^e ∥ M).  Under the null "a mod M uniform", the expected number of non-zero
vectors of L_M of norm ≤ B is ≤ ζ(k−1)·V_k·((1 + √k/2)·B)^k / M (k ≥ 3; :func:`chance_log10`).  A reduced vector is
kept when that bound at its norm is below α/T (T = tests in the row: union bound), so the chance of any false
structure per row is ≤ α — the same counting as RD's significance rule.  2 ≤ kept < k is a structured block.
Measured margin (30 rows): kept vectors ≤ 10^−130, rejected ≥ 10^−3.5, the bar 10^−6.9 — α is not a tuned knob.

**Cells.**  Blocks whose kept vectors span the same rational subspace merge into one cell (modulus = their lcm): the
measured counterpart of a cell of PadicInterpolation's valuation profile v_ℓ = f(N/ℓ).

**Λ (Lemma 2).**  B = an integer basis of the cell's vectors (r rows), b = B·a; Λ = {c·B : c·b ≡ 0 (mod M_cell)}
from one r × r kernel LLL (:func:`exact_cell_basis`).  The basis is Λ exactly when some b_i is invertible mod M_cell.
Otherwise (the usual merged-cell case) :func:`kernel_vectors` takes the weighted-LLL branch, which returns the whole
kernel only when 2^{r/2}·λ_r(kernel) < M_cell, and the exact column dependences are then dropped
(:func:`drop_dependences`): the call searches a sublattice of Λ.  That affects recall only: every form (p, q) of the
call has p, q ∈ Λ, so content·M_cell | gcd(P, Q).

**Gate.**  The call is skipped when c* — the level candidate with the smallest reduced denominator at the fit depth N —
already has M_cell | gcd(P*, Q*): the call's guaranteed factor is already in the pool.  c* is chosen at N, while the
level choice compares reduced denominators at the δ depth 1.25·N (with the digit margin), so c* is not always the form
the level choice picks.
Measured: gated = ungated on all 332 identified rows of six sets.

**Prime cap (proved, CMF-independent).**  A level form f passing significance has log10 H_f < D/(2k−1), so
|Q_f| ≤ k·H_f·max|a| and no modulus above 10^{log10(k·max|a|) + D/(2k−1)} can divide Q_f.

**Correctness never depends on any of this**: every returned form still goes through ``_Search.accept`` (structural
checks, rank safeguard, significance) and the level choice (held-out check, line rule, convergence, exact level,
reduced denominator).  The pieces above only decide which extra LLL calls run (cost against recall).  Investigation:
``context/investigations/search_speed/r95_highgcd_forms/README.md`` (part 2, arm ``lampc``): 0 false forms, 0 rows
lowered; 3F2(½) 5/5, 4F3(½) 13/14 known better forms + 9 new, kite 1/1 + 1 new, kite cache rows 28/43 (35 with
consolidation).
"""
import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

from dreamer.configs.identification import COMMON_FACTOR_SEARCH_CHOICES
from dreamer.utils.identification import lattice as lt
from dreamer.utils.identification.scoring import IntegerColumn, log10_int

#: Allowed values of ``identification.COMMON_FACTOR_SEARCH``: "off" | "cells" (this module; the default).
MODES: Tuple[str, ...] = COMMON_FACTOR_SEARCH_CHOICES

#: Digits of one large-prime block (≈ 200: the investigation's value; a block resolves x = N/ℓ to a few %).
BLOCK_DIGITS = 200


def validate_mode(mode: str, name: str = "identification.COMMON_FACTOR_SEARCH") -> None:
    """
    Check a value of the setting.
    :param mode: The value.
    :param name: The setting's name for the message.
    :raises ValueError: When the value is not one of :data:`MODES`.
    """
    if mode not in MODES:
        raise ValueError(f"{name} = {mode!r}: use one of {', '.join(repr(m) for m in MODES)}")


def _log10(x) -> float:
    """
    :param x: An integer (any sign).
    :return: log10 |x|, or −inf for 0.
    """
    x = abs(int(x))
    return log10_int(x) if x else -math.inf


def _zeta(s: float) -> float:
    """
    ζ(s) for s ≥ 2 to about 1e−7 (partial sum to 2000 plus the integral tail).
    :param s: The argument.
    :return: ζ(s).
    """
    return sum(n ** -s for n in range(1, 2000)) + 2000 ** (1 - s) / (s - 1)


@lru_cache(maxsize=64)
def _log10_constant(k: int) -> float:
    """
    :param k: The column length (≥ 3).
    :return: log10(ζ(k−1)·V_k·(1 + √k/2)^k), the norm-free part of Lemma 1's bound.
    """
    log10_vk = (k / 2) * math.log10(math.pi) - math.lgamma(k / 2 + 1) / math.log(10)
    return math.log10(_zeta(k - 1)) + log10_vk + k * math.log10(1 + math.sqrt(k) / 2)


def chance_log10(k: int, log10_norm2: float, M: int) -> float:
    """
    Lemma 1: log10 of the bound ζ(k−1)·V_k·((1 + √k/2)·B)^k / M on the expected number of non-zero vectors of norm ≤ B
    in {v : v·a ≡ 0 (mod M)} under "a mod M uniform".
    :param k: The column length (≥ 3).
    :param log10_norm2: log10 B² (B = the vector's Euclidean norm).
    :param M: The modulus.
    :return: The bound's log10.
    """
    return _log10_constant(k) + k * 0.5 * log10_norm2 - _log10(M)


def kernel_vectors(residues: Sequence[int], M: int) -> List[List[int]]:
    """
    LLL-reduced basis of {v ∈ Z^k : v·r ≡ 0 (mod M)}.  With an entry r_j invertible mod M the basis is explicit
    (e_i − (r_i/r_j mod M)·e_j for i ≠ j, and M·e_j); otherwise the rows (e_i | M·r_i) and (0 | M²) are reduced and
    the rows with last entry 0 kept.
    :param residues: r = a mod M (k entries).
    :param M: The modulus.
    :return: The non-zero reduced vectors.
    """
    from fpylll import IntegerMatrix, LLL
    k = len(residues)
    r = [int(x) % M for x in residues]
    piv = next((j for j in range(k) if math.gcd(r[j], M) == 1), None)
    if piv is not None:
        inv = pow(r[piv], -1, M)
        B = IntegerMatrix(k, k)
        row = 0
        for i in range(k):
            if i == piv:
                continue
            B[row, i] = 1
            B[row, piv] = (-r[i] * inv) % M
            row += 1
        B[k - 1, piv] = M
        LLL.reduction(B)
        vecs = [[int(B[i, j]) for j in range(k)] for i in range(k)]
    else:
        B = IntegerMatrix(k + 1, k + 1)
        for i in range(k):
            B[i, i] = 1
            B[i, k] = M * r[i]
        B[k, k] = M * M
        LLL.reduction(B)
        rows = [[int(B[i, j]) for j in range(k + 1)] for i in range(k + 1)]
        vecs = [x[:k] for x in rows if x[k] == 0]
    return [v for v in vecs if any(v)]


def structure_vectors(residues: Sequence[int], M: int, alpha: float) -> Optional[List[List[int]]]:
    """
    Lemma 1's structure test of one block: the reduced kernel vectors whose chance bound (:func:`chance_log10`) is
    below ``alpha``.
    :param residues: The content-free column modulo M.
    :param M: The block's modulus.
    :param alpha: The per-test level (RD's α / tests in the row).
    :return: The kept vectors when 2 ≤ kept < k (a structured block), else None.  k ≤ 2: None (Λ of rank ≤ 1 cannot
        hold p ∦ q).
    """
    k = len(residues)
    if k < 3:
        return None
    bar = math.log10(alpha)
    if chance_log10(k, 0.0, M) >= bar:         # even a vector of norm 1 could be chance: no vector can pass
        return None
    keep = [v for v in kernel_vectors(residues, M) if chance_log10(k, _log10(sum(x * x for x in v)), M) < bar]
    return keep if 2 <= len(keep) < k else None


def drop_dependences(vecs: Sequence[Sequence[int]], a: Sequence[int]) -> List[List[int]]:
    """
    The vectors with v·a ≠ 0.  A Λ vector with v·a = 0 exactly is a column dependence (RD's rank safeguard and
    representative step handle those); left in, it projects to a zero column entry (R37's branch raised
    ZeroDivisionError there, 5 of 181 rows).
    :param vecs: Integer vectors.
    :param a: The column.
    :return: The vectors that are not exact dependences, in order.
    """
    return [list(v) for v in vecs if sum(int(c) * int(x) for c, x in zip(v, a)) != 0]


@dataclass
class Cell:
    """
    Blocks with one rational Λ span.
    :ivar vecs: The kept vectors of every block of the cell.
    :ivar moduli: The blocks' moduli.
    :ivar parts: The blocks' names ("lcm(1..N/2)", "ℓ^e", "(lo,hi]").
    :ivar x_min: The smallest x = N/ℓ of the cell's blocks (2 for small primes).
    """
    vecs: List[List[int]] = field(default_factory=list)
    moduli: List[int] = field(default_factory=list)
    parts: List[str] = field(default_factory=list)
    x_min: float = 2.0

    @property
    def modulus(self) -> int:
        """
        :return: M_cell, the lcm of the blocks' moduli.
        """
        return math.lcm(*self.moduli) if self.moduli else 1


def span_key(vecs: Sequence[Sequence[int]]) -> Tuple[Tuple, ...]:
    """
    The rational row space of ``vecs`` as a hashable key (reduced row echelon form over Q, FLINT).
    :param vecs: Integer vectors of one length.
    :return: The non-zero rows of the RREF, as tuples of strings.
    """
    from flint import fmpq_mat
    R, rank = fmpq_mat([[int(x) for x in v] for v in vecs]).rref()
    return tuple(tuple(str(R[i, j]) for j in range(R.ncols())) for i in range(rank))


def test_block(af: Sequence, M: int, alpha: float) -> Optional[List[List[int]]]:
    """
    Lemma 1 on one block.
    :param af: The content-free column as FLINT integers.
    :param M: The block's modulus.
    :param alpha: The per-test level.
    :return: :func:`structure_vectors` of the residues.
    """
    from flint import fmpz
    if len(af) < 3 or chance_log10(len(af), 0.0, M) >= math.log10(alpha):     # cannot pass (structure_vectors)
        return None
    Mf = fmpz(M)
    return structure_vectors([int(v % Mf) for v in af], M, alpha)


def merge_cells(a: Sequence[int], tested: Sequence[Tuple[str, int, float, Optional[List[List[int]]]]]) -> List[Cell]:
    """
    Merge the structured blocks into cells by their rational span (exact column dependences dropped first).
    :param a: The content-free column.
    :param tested: (name, modulus, x_min, kept vectors or None) per block.
    :return: The cells, in the order of their first block.
    """
    cells = {}
    for name, M, x, vecs in tested:
        if vecs is None:
            continue
        vecs = drop_dependences(vecs, a)
        if len(vecs) < 2:
            continue
        cell = cells.setdefault(span_key(vecs), Cell())
        cell.vecs += vecs
        cell.moduli.append(M)
        cell.parts.append(name)
        cell.x_min = min(cell.x_min, x)
    return list(cells.values())


def build_cells(a: Sequence[int], blocks: Sequence[Tuple[str, int, float]], alpha: float) -> List[Cell]:
    """
    The structure test on every block (:func:`test_block`) and the merge into cells (:func:`merge_cells`).
    :param a: The content-free column.
    :param blocks: (name, modulus, x_min) per block.
    :param alpha: The per-test level.
    :return: The cells, in the order of their first block.
    """
    from flint import fmpz
    af = [fmpz(int(x)) for x in a]
    return merge_cells(a, [(name, M, x, test_block(af, M, alpha)) for name, M, x in blocks])


def exact_cell_basis(span_vecs: Sequence[Sequence[int]], a: Sequence[int], M: int) -> Optional[List[List[int]]]:
    """
    Lemma 2: a basis of the cell's Λ, or of a sublattice of it.  B = the LLL-reduced integer basis of ``span_vecs``
    (r rows), b = B·a mod M, C = the reduced kernel {c : c·b ≡ 0 (mod M)} (one r × r LLL whatever the size of M),
    Λ = C·B.  C is the whole kernel when some b_i is invertible mod M; otherwise :func:`kernel_vectors`' weighted LLL
    may return a sublattice, and dropping the exact column dependences can remove basis vectors too (recall only).
    :param span_vecs: The cell's kept vectors.
    :param a: The content-free column.
    :param M: M_cell.
    :return: Λ's basis without exact column dependences (every v has v·a ≡ 0 mod M), or None when fewer than 2 remain.
    """
    B = lt.reduce_rows(span_vecs)
    r = len(B)
    if r < 2:
        return None
    b = [sum(int(c) * int(x) for c, x in zip(row, a)) % M for row in B]
    C = lt.reduce_rows(kernel_vectors(b, M))[:r]
    basis = [[sum(c[i] * B[i][j] for i in range(r)) for j in range(len(a))] for c in C]
    basis = drop_dependences([v for v in basis if any(v)], a)
    if any(sum(int(x) * int(y) for x, y in zip(v, a)) % M for v in basis):
        raise AssertionError("cell lattice vector outside {v : v·a ≡ 0 (mod M)}")
    return basis if len(basis) >= 2 else None


def gated(star: Optional[Tuple[int, int]], M: int) -> bool:
    """
    The gate: c* already shares the cell's modulus.
    :param star: (P*, Q*) of c* on the content-free column, or None when no candidate has Q ≠ 0.
    :param M: M_cell.
    :return: True when M | P* and M | Q* (the call is skipped).
    """
    return star is not None and star[0] % M == 0 and star[1] % M == 0


def cell_relations(ic: IntegerColumn, basis: Sequence[Sequence[int]], lints: Sequence[int], precision: int,
                   weight: int, backend: Optional[str] = None) -> List[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    """
    One relation LLL inside Λ: on the projected column b_i = basis_i·a, lifted back (p = Σ p'_i·basis_i).
    :param ic: The fit column.
    :param basis: Λ's basis (exact dependences are dropped here too: they would project to zero entries).
    :param lints: [round(L·10^P)].
    :param backend: LLL backend of the relation LLL (R89, :func:`~dreamer.utils.identification.lattice.relations`).
    :param precision: P.
    :param weight: w.
    :return: Candidate forms (p, q) on the original column (not yet checked); [] when fewer than 2 vectors remain.
    """
    basis = drop_dependences(basis, ic.a)
    if len(basis) < 2:
        return []
    proj = IntegerColumn([sum(int(c) * x for c, x in zip(row, ic.a)) for row in basis], ic.denominator)
    k = len(basis[0])

    def lift(coeffs):
        return tuple(sum(int(c) * int(basis[i][j]) for i, c in enumerate(coeffs)) for j in range(k))
    return [(lift(p), lift(q)) for p, q in lt.relations(proj, lints, precision, weight, backend=backend)]


# ------------------------------------------------------------------------------------------------- blocks of a row
@lru_cache(maxsize=4)
def _primes_upto(n: int) -> Tuple[int, ...]:
    """
    :param n: Bound.
    :return: The primes ≤ n (sieve; cached for the few bounds a worker uses).
    """
    if n < 2:
        return ()
    sieve = bytearray([1]) * (n + 1)
    sieve[0:2] = b"\x00\x00"
    for p in range(2, math.isqrt(n) + 1):
        if sieve[p]:
            sieve[p * p::p] = bytearray(len(range(p * p, n + 1, p)))
    return tuple(i for i in range(n + 1) if sieve[i])


def _top_prime(N: int, cap: float) -> int:
    """
    The largest prime the large-prime blocks reach: the top of the last dyadic window (h·2^i, h·2^{i+1}] (h = N/2)
    whose prime product has at most ``cap`` digits (a window beyond can no longer be shared in full by any level
    form).  Same windows as the investigation's arm.
    :param N: The fit depth.
    :param cap: The prime cap's log10.
    :return: The top (h when even the first window exceeds the cap).
    """
    h = max(N // 2, 2)
    top = h
    for hi, digits in _dyadic_windows(h, cap):
        if digits > cap:
            return top
        top = hi
    return top


def _dyadic_windows(h: int, cap: float):
    """
    The dyadic windows' digit counts, extended (and cached per h) until one exceeds ``cap``.
    :param h: N/2.
    :param cap: The prime cap's log10.
    :return: [(hi, log10 of the window's prime product)], in order, the last one above ``cap``.
    """
    ws = _WINDOWS.setdefault(h, [])
    while not ws or ws[-1][1] <= cap:
        lo = ws[-1][0] if ws else h
        hi = 2 * lo
        primes = _primes_upto(_bound(hi))
        ws.append((hi, sum(math.log10(p) for p in primes if lo < p <= hi)))
    return ws


#: h → [(hi, digits)] of :func:`_dyadic_windows` (a worker sees a few fit depths only).
_WINDOWS: dict = {}


def _bound(n: int) -> int:
    """
    :param n: A bound.
    :return: The next power of 2 ≥ n (so the sieve cache sees a few sizes only).
    """
    return 1 << max(int(n - 1).bit_length(), 1)


@lru_cache(maxsize=64)
def _large_blocks(N: int, top: int, digits: int) -> Tuple[Tuple[str, int, float], ...]:
    """
    Consecutive primes in (N/2, …] grouped into blocks of ≥ ``digits`` digits, as long as a block starts below ``top``.
    :param N: The fit depth.
    :param top: :func:`_top_prime`.
    :param digits: Digits per block.
    :return: (name, modulus, x_min = N/hi) per block.
    """
    from flint import fmpz
    h = max(N // 2, 2)
    out = []
    primes = iter(p for p in _primes_upto(_bound(4 * top + 1000)) if p > h)
    lo = h
    while lo < top:
        M, d, p = fmpz(1), 0.0, lo
        while d < digits:
            p = next(primes)
            M *= p
            d += math.log10(p)
        out.append((f"({lo},{p}]", int(M), N / p))
        lo = p
    return tuple(out)


def small_prime_blocks(a: Sequence[int], N: int, cap: float, alpha_count: List[int]):
    """
    The small-prime parts: lcm(1..N/2), and per prime ℓ ≤ N/2 dividing an entry, the candidate powers ℓ^e for the
    distinct positive valuations e of the entries (capped at ⌊cap/log10 ℓ⌋: a larger power cannot divide a level
    form's Q).  Valuations from gcd(a_i, ℓ^E) (FLINT); zero entries carry no valuation.
    :param a: The content-free column.
    :param N: The fit depth.
    :param cap: The prime cap's log10.
    :param alpha_count: Output: [number of tests] (the power tests are counted here).
    :return: (lcm block, [(ℓ, [e descending])]).
    """
    from flint import fmpz
    h = max(N // 2, 2)
    lcm, primes, prim = _small_primes(h)
    af = [fmpz(int(x)) for x in a]
    vals = {}
    for x in af:
        if x == 0:
            continue
        g = x.gcd(prim)
        if g == 1:
            continue
        for p in primes:
            if g % p:
                continue
            E = int(cap / math.log10(p))
            if E >= 1:
                vals.setdefault(p, set()).add(_valuation(x, p, E))
    powers = [(p, sorted(es, reverse=True)) for p, es in sorted(vals.items())]
    alpha_count[0] += sum(len(es) for _, es in powers)
    return ("lcm(1..N/2)", lcm, 2.0), powers


def _valuation(x, p: int, E: int) -> int:
    """
    min(v_p(x), E) for x ≠ 0: gcd(x, p^e) for e = 32, 64, … up to E (a gcd with a small power costs one reduction of x,
    and the valuations of walk columns are mostly small: Meijer-G ζ(3) entries ≤ 2^52 against a cap of 2^130 000).
    :param x: A non-zero FLINT integer.
    :param p: A prime dividing x.
    :param E: The cap.
    :return: The capped valuation (≥ 1).
    """
    from flint import fmpz
    e = min(32, E)
    while True:
        g = x.gcd(fmpz(p) ** e)
        v = _exponent(g, p)
        if v < e or e == E:
            return v
        e = min(2 * e, E)


def _exponent(power, p: int) -> int:
    """
    e with p^e = ``power`` (an exact power of p ≥ p): from the bit length (p = 2) or log10, checked exactly.
    :param power: The power (FLINT integer).
    :param p: The prime.
    :return: e ≥ 1.
    """
    from flint import fmpz
    if p == 2:
        return int(power.bit_length()) - 1
    e = max(int(round(log10_int(int(power)) / math.log10(p))), 1)
    for d in (0, -1, 1, -2, 2):
        if e + d >= 1 and fmpz(p) ** (e + d) == power:
            return e + d
    raise AssertionError(f"{p}-power expected")


@lru_cache(maxsize=8)
def _small_primes(h: int):
    """
    :param h: N/2.
    :return: (lcm(1..h), the primes ≤ h, their product as FLINT integer) — cached per h.
    """
    from flint import fmpz
    primes = [p for p in _primes_upto(_bound(h)) if p <= h]
    return math.lcm(*range(1, h + 1)), primes, fmpz(math.prod(primes))


# ------------------------------------------------------------------------------------------------- the row's calls
def search_cells(search, level: Sequence, weight: int, depth: int) -> int:
    """
    The common-factor cells of one level choice (``COMMON_FACTOR_SEARCH = "cells"``): blocks → structure tests →
    cells → one relation LLL inside each cell's Λ (or a sublattice of it, see Lemma 2 above) that the gate does not skip; every form goes to
    ``search.accept`` (and so into the level choice's pool).
    :param search: The ``pipeline._Search`` at the fit depth (scalar target, LLL engine).
    :param level: The top-level candidates (c* is the one with the smallest reduced denominator at N).
    :param weight: The level's weight (its digits − the digit margin), as the congruence calls.
    :param depth: The fit depth N.
    :return: The number of relation LLL calls run.
    """
    from dreamer.utils.identification.constants import worker_cache
    if search.m != 1 or search.settings.engine != "lll" or search.ic.k < 3 or not level:
        return 0
    from flint import fmpz
    ic = search.ic
    af = [fmpz(int(x)) for x in ic.a]
    g = fmpz(0)
    for x in af:
        g = g.gcd(x)
    if g > 1:
        af = [x // g for x in af]
    a = [int(x) for x in af]
    k = len(a)
    star, best = None, math.inf
    for c in level:                            # c*: the smallest reduced denominator at N (content-free column)
        q, (p,) = c.joint
        P = sum((fmpz(int(x)) * y for x, y in zip(p, af)), fmpz(0))
        Q = sum((fmpz(int(x)) * y for x, y in zip(q, af)), fmpz(0))
        if Q != 0:
            red = _log10(int(abs(Q))) - _log10(int(P.gcd(Q)))
            if red < best:
                star, best = (P, Q), red
    D = max(c.digits for c in level)
    cap = math.log10(k) + _log10(max(abs(x) for x in a)) + D / (2 * k - 1)
    large = _large_blocks(depth, _top_prime(depth, cap), BLOCK_DIGITS)
    tests = [len(large) + 1]
    lcm_block, powers = small_prime_blocks(a, depth, cap, tests)
    alpha = search.settings.alpha / tests[0]
    tested = [(*lcm_block, test_block(af, lcm_block[1], alpha))]
    for p, es in powers:                       # the largest structured power of each small prime
        for e in es:
            vecs = test_block(af, p ** e, alpha)
            if vecs is not None:
                tested.append((f"{p}^{e}", p ** e, 2.0, vecs))
                break
    tested += [(name, M, x, test_block(af, M, alpha)) for name, M, x in large]
    cells = merge_cells(a, tested)
    expr = search.members[0].expr
    calls = 0
    for cell in cells:
        M = cell.modulus
        if gated(star, M):
            continue
        basis = exact_cell_basis(cell.vecs, a, M)
        if basis is None:
            continue
        for w in cell_weights(weight, len(basis), ladder=search.settings.common_factor_ladder):
            calls += 1
            search.lattices += 1
            P = w + 1
            found = False
            for p, q in cell_relations(ic, basis, [worker_cache().lint(expr, P)], P, w,
                                          backend=search.settings.lll_backend):
                joint = (q, (p,))
                key = _canonical_joint(joint)
                c = search.seen.get(key) or search.accept(joint, 2 * w + 100)   # an accepted form scores the same
                found = found or (c is not None and c.digits >= weight)
            if found:                          # Λ's short level members are visible: a higher weight adds nothing
                break
    return calls


def cell_weights(weight: int, r: int, ladder: bool = False) -> List[int]:
    """
    The weights of one cell call: w_j = 2r·(h_j + 30) for h_j = 20, 80, 320, … (log10 of the largest height a form of
    Λ's level can have and still be among the short vectors of the 2r-dimensional relation lattice at w_j: a vector of
    height H is short there when H ≪ 10^{w_j/2r}, the Gaussian heuristic; 30 digits cover LLL's approximation factor
    and the column's conditioning) while w_j ≤ w/:data:`LADDER_RATIO`, then the level's weight w (always the last).
    The genuine forms of Λ are short integer vectors, so a low weight already isolates them, and the lattice entries
    (≈ 10^w) and the chance vectors (≈ 10^{w/2r}) are far smaller: the relation LLL and the scoring of its output cost a
    fraction of the call at w (thousands to tens of thousands of digits on fast-converging columns).  The rungs stay
    below w/8, so a ladder that runs to the end (no level form in Λ, the usual case) costs a small fraction more than
    the single call.
    :param weight: The level's weight w.
    :param r: Λ's rank.
    :param ladder: False (default) — the level's weight only (``identification.COMMON_FACTOR_LADDER``).  The ladder's
        stop is measured, not proved: a form of the level with a smaller reduced denominator but a larger height than
        the one that stopped it can be invisible at the low weight and returned by the full call (no bound on its
        reduced denominator exists below δ = 1: two forms holding D digits are forced to be the same fraction only when
        Q_red·Q_red' < 10^D/2), so the ladder is off unless asked for (``COMMON_FACTOR_LADDER = True``; the cells
        search itself, ``COMMON_FACTOR_SEARCH = "cells"``, is on by default) (the Zeus ladder on/off check, R99).
    :return: Ascending weights ending with ``weight``.
    """
    if not ladder:
        return [weight]
    out, h = [], 20
    while 2 * r * (h + 30) * LADDER_RATIO <= weight:
        out.append(2 * r * (h + 30))
        h *= 4
    return out + [weight]


#: The rungs of :func:`cell_weights` stay at or below the level's weight / this ratio.
LADDER_RATIO = 8


def _canonical_joint(joint):
    """
    :param joint: (q, (p,)).
    :return: The pipeline's canonical form of it (the key of ``_Search.seen``).
    """
    from dreamer.utils.identification.pipeline import _canonical
    return _canonical(joint)


# ------------------------------------------------------------------------------------- deep prime powers (R95 lampq)
#: Start of a prime's plateau search: ℓ^{e_s} ≥ 10^POWER_START_DIGITS (and e_s above every entry's valuation), so a
#: Lemma-1 structure test there can separate tiny vectors from chance at α.
POWER_START_DIGITS = 60
#: A kernel vector is "tiny" when its log10 norm is at most the start basis's largest + TINY_SLACK: the plateau's
#: vectors and their finite-index sublattices (e.g. {2·w1, w2}), not the next, ≥ thousands of digits longer, vectors.
TINY_SLACK = 2.0


def _norm_log10(v: Sequence[int]) -> float:
    """
    :param v: An integer vector (non-zero).
    :return: log10 of its Euclidean norm.
    """
    return 0.5 * _log10(sum(int(x) * int(x) for x in v))


def prime_power_plateaus(a: Sequence[int], p: int, e_s: int, e_cap: int, alpha: float,
                         project: bool = True) -> List[Tuple[int, List[List[int]]]]:
    """
    The plateau ends of one prime: the exponents e at which the number of tiny vectors of Λ_e = {v : v·a ≡ 0 mod p^e}
    drops, with the tiny basis held up to there.
    1. **Start** at e_s: Lemma 1 on Λ_{e_s} (:func:`chance_log10` < ``alpha``) keeps the tiny basis W (2 ≤ |W| < k),
       else no plateau.
    2. **End of W's plateau, exactly:** every vector of W lies in Λ_e iff e ≤ v_p(gcd(W·a)) (capped at ``e_cap``).
    3. **Next:** the tiny vectors of Λ_{e+1}.  Same count: a finite-index tiny sublattice (e.g. {2·w1, w2}) — continue
       from it without recording; fewer: e is the end of the plateau of |W| tiny vectors (recorded); < 2: stop.
    The tests after the start run on the projected column β = W·a (an r × r kernel instead of k × k) when the start
    basis has a gap — every other reduced vector ≥ 10^(t + k), t the tiny threshold — so every tiny vector of
    Λ_e ⊆ Λ_{e_s} lies in span W (study: same ends and δ as full tests, 63 % less time with step 2).
    :param a: The content-free column.
    :param p: The prime.
    :param e_s: The start exponent.
    :param e_cap: The proved cap (no larger power divides a level form's Q).
    :param alpha: Lemma 1's level of the start test.
    :param project: Allow the projected tests (False: every test k × k; for checks).
    :return: (end, tiny basis there) for each plateau end, ascending; [] without structure.
    """
    from flint import fmpz
    k = len(a)
    if k < 3 or e_s > e_cap:
        return []
    M0 = p ** e_s
    bar = math.log10(alpha)
    if chance_log10(k, 0.0, M0) >= bar:
        return []
    allv = kernel_vectors(a, M0)
    W = [v for v in allv if chance_log10(k, 2 * _norm_log10(v), M0) < bar]
    if not 2 <= len(W) < k:
        return []
    t = max(_norm_log10(v) for v in W) + TINY_SLACK
    base = [list(v) for v in W]
    rest = [v for v in allv if v not in W]
    beta = None
    if project and all(_norm_log10(v) >= t + k for v in rest):
        beta = [sum(int(c) * int(x) for c, x in zip(v, a)) for v in base]

    def tiny(M: int) -> List[List[int]]:
        if beta is None:
            vecs = kernel_vectors(a, M)
        else:
            vecs = [[sum(int(ci) * int(b[j]) for ci, b in zip(c, base)) for j in range(k)]
                    for c in kernel_vectors(beta, M)]
        return [v for v in vecs if any(v) and _norm_log10(v) <= t]

    ends: List[Tuple[int, List[List[int]]]] = []
    while len(W) >= 2:
        g = fmpz(0)
        for v in W:
            g = g.gcd(fmpz(sum(int(c) * int(x) for c, x in zip(v, a))))
        e_end = e_cap if g == 0 else min(_valuation(g, p, e_cap), e_cap)
        if e_end >= e_cap:
            ends.append((e_cap, W))
            break
        W2 = tiny(p ** (e_end + 1))
        if len(W2) < len(W):
            ends.append((e_end, W))
        W = W2
    return ends


def search_prime_powers(search, star, weight: int, depth: int) -> List:
    """
    The deep prime-power calls of one level choice (``COMMON_FACTOR_POWERS``, with ``"cells"``; the study's ``lampq``):
    for 2, 3, 5, 7 and every prime ≤ N/2 dividing an entry, the plateau ends (:func:`prime_power_plateaus`, from e_s
    above every entry's valuation with p^{e_s} ≥ 10^60 to the proved cap), and one relation LLL inside the exact Λ of
    each end (Lemma 2: every form has p^e | gcd(P, Q)), skipped when the stored candidate already shares p^e (the gate).
    :param search: The ``pipeline._Search`` at the fit depth (scalar target, LLL engine).
    :param star: The level choice's form (the gate's c*).
    :param weight: The level's weight (its digits − the digit margin).
    :param depth: The fit depth N.
    :return: The accepted candidates the calls returned (still to be compared by the level choice).
    """
    from flint import fmpz
    from dreamer.utils.identification.constants import worker_cache
    if search.m != 1 or search.settings.engine != "lll" or search.ic.k < 3:
        return []
    ic = search.ic
    af = [fmpz(int(x)) for x in ic.a]
    g = fmpz(0)
    for x in af:
        g = g.gcd(x)
    if g > 1:
        af = [x // g for x in af]
    a = [int(x) for x in af]
    k = len(a)
    q, (p,) = star.joint
    P = sum((fmpz(int(x)) * y for x, y in zip(p, af)), fmpz(0))
    Q = sum((fmpz(int(x)) * y for x, y in zip(q, af)), fmpz(0))
    gate_star = (P, Q) if Q != 0 else None
    cap = math.log10(k) + _log10(max(abs(x) for x in a)) + star.digits / (2 * k - 1)
    _, powers = small_prime_blocks(a, depth, cap, [0])
    vmax = {prime: es[0] for prime, es in powers}
    primes = sorted(set(vmax) | {2, 3, 5, 7})
    alpha = search.settings.alpha / len(primes)
    lint = worker_cache().lint(search.members[0].expr, weight + 1)
    out = []
    for prime in primes:
        e_cap = int(cap / math.log10(prime))
        e_s = max(vmax.get(prime, 0) + 1, math.ceil(POWER_START_DIGITS / math.log10(prime)))
        for e, W in prime_power_plateaus(a, prime, e_s, e_cap, alpha):
            M = prime ** e
            if gated(gate_star, M):
                continue
            basis = exact_cell_basis(W, a, M)
            if basis is None:
                continue
            search.lattices += 1
            for pp, qq in cell_relations(ic, basis, [lint], weight + 1, weight, backend=search.settings.lll_backend):
                joint = (qq, (pp,))
                c = search.seen.get(_canonical_joint(joint)) or search.accept(joint, 2 * weight + 100)
                if c is not None:
                    out.append(c)
    return out
