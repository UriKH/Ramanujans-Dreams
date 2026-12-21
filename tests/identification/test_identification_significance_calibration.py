"""Calibration: the LLL significance rule E > E* = log10(K·M/α) against chance (R2 item 14).

Essential checks distilled from ``context/investigations/identify_lll/significance_assumptions/`` (README there):

* **Null calibration** — random columns (no relation), RD's ladder + window pattern on the pipeline lattice: the
  per-lattice false-acceptance rate at a large level β = α/M stays below β (measured 0.2–0.5 β).
* **Assumption A** (K at the candidate's own height) — an exhaustive searcher over a box sees every height; its
  expected number of own-height acceptances is bounded by β·(1 + ln(K(Hbox)/K(1))) and exceeds the fixed-bound count
  (the a-posteriori cost exists, is at most that factor, ≤ 1 digit for H ≤ 10^700).
* **Assumption A fails for height-shopping searches** — 40 weights on one lattice push the own-height rate to ≈ 2×
  nominal; the cap correction log10(1 + ln(K(Hcap)/K(1))) (≤ 1 digit) restores it.
* **Real columns** (ramanujantools walks, walk type 1): the true target clears the run bar (M = 10^6) by a wide margin;
  wrong targets do not reach even the per-trajectory bar (M = 1) once the structural checks and the rank safeguard
  rank[p; q; D] ≤ rank D + 1 (reject) are applied; without the safeguard a column with a limit dependence gives
  wrong-target forms with E in the hundreds (the safeguard is required, E alone is not a valid test there).

* **Rank safeguard scope** — a column tending to a rational direction (rank D = k − 1) carries its constant in 0/0 forms
  (p, q ∈ span D); the safeguard as specified rejects them (6 of 336 trajectories lost); rejecting only rational-limit
  forms (rank[p; q; D] = rank D + 1) keeps them and still rejects every 1/3 form here.

Runs in < 60 s.  Written by the assumption-testing agent; the helpers ``_rank_reject`` / ``_dependences`` here are
independent re-implementations (the pipeline's own are ``pipeline.is_rational_limit_form`` / ``_dependences``), and
``TestRankSafeguardScope`` also checks the pipeline's refined safeguard directly.
"""
import math
import random

import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from fpylll import IntegerMatrix, LLL
from ramanujantools import Position
from ramanujantools.cmf import pFq

from dreamer.utils.identification import lattice as lt
from dreamer.utils.identification import scoring as sc
from dreamer.utils.identification import significance as sg

ALPHA = 1e-6


# ----------------------------------------------------------------------------------------------- helpers
def _log10_K(n, H):
    return math.log10(sg.look_elsewhere(n, H))


def _s(ic, form, lint, P):
    """Own-height statistic s = E − log10 K(n, H); accepted at β = α/M iff s > log10(1/β)."""
    n = len(form[0]) + len(form[1])
    H = max(abs(int(c)) for c in list(form[0]) + list(form[1]))
    return sg.excess(ic, form, lint, P) - _log10_K(n, H)


def _search(ic, lint, P, ladder=(30, 60, 100, 300), steps=5, margin=30):
    """RD's pattern: LLL ladder, then window (weight = best digits + margin) while the best candidate gains."""
    cands = {}

    def run(w):
        new = []
        for f in lt.relations(ic, [lint], P, w):
            if f not in cands:
                fs = sc.form_score(ic, f, lint, P)
                cands[f] = (_s(ic, f, lint, P), fs.digits if fs else None)
            new.append(f)
        return new

    for w in ladder:
        run(w)
    cur = max((f for f in cands if cands[f][1] is not None), key=lambda f: cands[f][1], default=None)
    for _ in range(steps):
        if cur is None or int(cands[cur][1]) + margin > P - 50:
            break
        new = [f for f in run(int(cands[cur][1]) + margin) if cands[f][1] is not None]
        if not new:
            break
        best = max(new, key=lambda f: cands[f][1])
        if cands[best][1] <= cands[cur][1]:
            break
        cur = best
    return cands


def _random_column(rng, k, digits=600):
    bits = int(digits * 3.33)
    return sc.IntegerColumn.from_rationals(
        [sp.Integer(1)] + [sp.Rational(rng.getrandbits(bits) | 1, rng.getrandbits(bits) | 1) for _ in range(k - 1)])


def _walk(cmf, start, direction, depths):
    """Walk type 1 (W^{-T}); RD's column rule on the deepest matrix; exact zeros dropped."""
    syms = list(cmf.matrices.keys())
    pos = lambda t: Position(dict(zip(syms, map(sp.Rational, t))))
    M = cmf.trajectory_matrix(pos(direction), pos(start))
    n = list(M.free_symbols)[0]
    Ws = [W.inv().T for W in M.walk({n: 1}, list(depths), {n: 0})]
    last, j = Ws[-1], None
    for c in range(last.cols):
        if last[0, c] == 0:
            continue
        j = c if j is None else j
        if all(x != 0 for x in (last / last[0, c]).col(c)):
            j = c
            break
    cols = [[sp.Rational(x) for x in (W / W[0, j]).col(j)] for W in Ws]
    keep = [i for i, x in enumerate(cols[-1]) if x != 0]
    return [sc.IntegerColumn.from_rationals([c[i] for i in keep]) for c in cols]


def _dependences(ic, ic_half, weights=(30, 100, 300)):
    """Integer d with d·v → 0: LLL on the column alone, kept when d holds beyond the weight and gains with depth."""
    k, amax = ic.k, ic.amax
    la, lah = sc.log10_int(amax), sc.log10_int(ic_half.amax)
    dig = lambda c, l, d: math.inf if c.dot(d) == 0 else l - sc.log10_int(abs(c.dot(d)))
    found = []
    for w in weights:
        shift = max(0, amax.bit_length() - int(w * 3.33) - 20)
        at = [(x >> shift) if x >= 0 else -((-x) >> shift) for x in ic.a]
        B = IntegerMatrix(k, k + 1)
        for i in range(k):
            B[i, i] = 1
            B[i, k] = at[i] * 10 ** w // (amax >> shift)
        LLL.reduction(B)
        for i in range(k):
            d = [int(B[i, c]) for c in range(k)]
            if any(d) and dig(ic, la, d) > w + 20 and dig(ic, la, d) > dig(ic_half, lah, d) + 10:
                if sp.Matrix(found + [d]).rank() == len(found) + 1:
                    found.append(d)
    return found


def _rank_reject(form, D):
    """Rank safeguard: p, q add at most one direction to the dependences D → a rational-limit or 0/0 form."""
    return bool(D) and sp.Matrix(D + [list(form[0]), list(form[1])]).rank() <= len(D) + 1


def _lint(L, P):
    """round(L·10^P); L is a callable evaluated at the working precision."""
    with mp.workdps(P + 20):
        return int(mp.nint(L() * mp.mpf(10) ** P))


# ----------------------------------------------------------------------------------------------- null
class TestNullCalibration:
    def test_false_acceptance_below_nominal_at_large_level(self):
        """Random columns (k = 2, n = 4; 500 lattices): P(accept) per lattice at β = 0.1 is ≤ β (measured 0.03 for
        n = 4, 10^5 lattices)."""
        rng = random.Random("calib-2")
        P, N = 500, 500
        hits = 0
        for _ in range(N):
            ic = _random_column(rng, 2)
            lint = rng.randrange(10 ** P // 2, 2 * 10 ** P)
            hits += max(s for s, _ in _search(ic, lint, P).values()) > 1.0
        # nominal 0.1·N; the measured rate (≈ 0.03) makes a count above 0.1·N a calibration failure, not noise.
        assert hits <= 0.1 * N

    def test_dense_weight_ladder_breaks_own_height_k_and_cap_restores_it(self):
        """Assumption A: 40 weights on one lattice probe 40 height bands; with K at the own height the false rate at
        β = 0.1 is ≈ 0.19 (> β; 2·10^4 lattices in the study).  The cap correction log10(1 + ln(K(Hcap)/K(1))) brings it
        back to ≈ 0.03."""
        rng = random.Random("dense")
        P = 500
        ladder = tuple(sorted({int(round(10 * 45 ** (i / 39))) for i in range(40)}))       # 10 … 450
        N, own, capped = 300, 0, 0
        for _ in range(N):
            ic = _random_column(rng, 2)
            cands = _search(ic, rng.randrange(10 ** P // 2, 2 * 10 ** P), P, ladder=ladder)
            S = max(s for s, _ in cands.values())
            c = math.log10(1 + math.log(sg.look_elsewhere(4, 10 ** 160) / sg.look_elsewhere(4, 1)))   # H ≤ 10^w/3
            own += S > 1.0
            capped += S - c > 1.0
        assert own > 0.1 * N
        assert capped <= 0.1 * N

    def test_chance_excess_stays_far_below_run_bar(self):
        """No chance candidate reaches the per-trajectory bar (M = 1): E* ≈ 8 for n = 4."""
        rng = random.Random("bar")
        P = 500
        worst = max(max(s for s, _ in _search(_random_column(rng, 2), rng.randrange(10 ** P), P).values())
                    for _ in range(100))
        assert worst < math.log10(1 / ALPHA)


# ----------------------------------------------------------------------------------------------- assumption A
HB = 8


@pytest.fixture(scope="module")
def box():
    """Primitive c ∈ [−HB, HB]^4 up to sign, and their heights."""
    r = np.arange(-HB, HB + 1)
    C = np.array(np.meshgrid(r, r, r, r, indexing="ij")).reshape(4, -1).T
    C = C[np.any(C != 0, axis=1)]
    C = C[np.gcd.reduce(np.abs(C), axis=1) == 1]
    C = C[C[np.arange(len(C)), np.argmax(C != 0, axis=1)] > 0]
    return C, np.max(np.abs(C), axis=1)


class TestOwnHeightLookElsewhere:
    """Exhaustive search over all primitive c in [−Hb, Hb]^4: the worst case for K at the candidate's own height."""

    HB = HB

    def _excess_all(self, C, H, v, L):
        """RD's E for every c (float64): E = D − n·log10(2H+1) + log10(ζ(n)·√(2πH(H+1)/3)·‖x‖₂), with D the smaller of
        the lattice-scale digits −log10|c·x| and the approximant's own digits (RD counts what p·v/q·v holds)."""
        x = np.array([float(t) for t in v] + [-float(L) * float(t) for t in v]) / max(abs(float(t)) for t in v)
        D = -np.log10(np.abs(C @ x))
        qx = np.abs(C[:, 2:] @ x[:2])                               # |q·v| / max|v|
        with np.errstate(divide="ignore"):
            D = np.minimum(D, D + np.log10(qx))
        return (D - 4 * np.log10(2 * H + 1) + math.log10(float(mp.zeta(4)))
                + 0.5 * np.log10(2 * np.pi * H * (H + 1) / 3) + math.log10(np.linalg.norm(x)))

    def test_own_height_cost_is_bounded(self, box):
        """The float64 excess used here equals RD's ``excess`` on the box's best candidate; then over 300 random
        inputs: mean #(s_own > t) ≤ 10^−t·(1 + ln(K(Hb)/K(1))); mean #(s_fix > t) ≤ 10^−t; and own > fixed."""
        C, H = box
        v = [sp.Integer(1), sp.Rational(123456789012345678901, 98765432109876543211)]
        L = sp.Rational(141421356237309504880, 10 ** 20)          # generic: the best |c·x| stays far above 1e−16
        E = self._excess_all(C, H, v, L)
        i = int(np.argmax(E))
        ic = sc.IntegerColumn.from_rationals(v)
        lint = int(sp.floor(L * 10 ** 60 + sp.Rational(1, 2)))
        form = (tuple(int(t) for t in C[i, :2]), tuple(int(t) for t in C[i, 2:]))
        assert sg.excess(ic, form, lint, 60) == pytest.approx(E[i], abs=1e-6)     # float64 rounding of v
        lk = np.array([0.0] + [_log10_K(4, h) for h in range(1, self.HB + 1)])
        rng = random.Random("box")
        t = 0.0
        own = fix = 0
        Nx = 300
        for _ in range(Nx):
            v = [sp.Integer(1), sp.Rational(rng.randrange(10 ** 19, 10 ** 20), rng.randrange(10 ** 19, 10 ** 20))]
            L = sp.Rational(rng.randrange(5 * 10 ** 19, 2 * 10 ** 20), 10 ** 20)
            E = self._excess_all(C, H, v, L)
            own += int(np.sum(E - lk[H] > t))
            fix += int(np.sum(E - lk[self.HB] > t))
        bound = 10 ** -t * (1 + math.log(sg.look_elsewhere(4, self.HB) / sg.look_elsewhere(4, 1)))
        assert fix / Nx <= 10 ** -t
        assert own / Nx <= bound
        assert own > fix


# ----------------------------------------------------------------------------------------------- real columns
@pytest.fixture(scope="module")
def cols_2f1():
    """2F1(−1), start (1, 1, 3), direction (3, 1, 3): depths 150 (fit) and 300."""
    return _walk(pFq(2, 1, -1), (1, 1, 3), (3, 1, 3), [150, 300])


@pytest.fixture(scope="module")
def cols_4f3():
    """4F3(½) row 0 of form_search/4f3_search2.jsonl: a column with limit dependences; depths 250 and 500."""
    return _walk(pFq(4, 3, sp.Rational(1, 2)), (1, -3, 4, 5, -4, -1, 3), (0, -1, 3, 4, -2, 0, 1), [250, 500])


class TestRealColumns:
    def test_true_target_clears_run_bar(self, cols_2f1):
        """2F1(−1) log 2 column: the true target clears the run bar (M = 10^6) by hundreds of digits."""
        ic = cols_2f1[-1]
        P = 2000
        lint = _lint(lambda: mp.log(2), P)
        best = max(s for s, _ in _search(ic, lint, P).values())
        assert best > math.log10(10 ** 6 / ALPHA) + 100           # margin of hundreds of digits

    def test_wrong_target_not_accepted(self, cols_2f1):
        """log 3, π, ζ(3) on the 2F1(−1) log 2 column: no candidate reaches even the per-trajectory bar."""
        ic = cols_2f1[-1]
        P = 2000
        for name, L in (("log3", lambda: mp.log(3)), ("pi", lambda: mp.pi), ("zeta3", lambda: mp.zeta(3))):
            best = max(s for s, _ in _search(ic, _lint(L, P), P).values())
            assert best < math.log10(1 / ALPHA), name

    def test_rank_safeguard_needed_with_limit_dependence(self, cols_4f3):
        """With limit dependences E alone accepts wrong targets; the rank safeguard rejects every such form."""
        half, ic = cols_4f3
        D = _dependences(ic, half)
        assert D, "this column has a limit dependence"
        P = int(1.3 * sc.log10_int(ic.amax)) + 200
        bar = math.log10(10 ** 6 / ALPHA)
        leaked_before = leaked_after = 0
        for lint in (_lint(lambda: mp.log(3), P), _lint(lambda: mp.pi, P), (10 ** P + 1) // 3):
            for f, (s, _) in _search(ic, lint, P).items():
                if s > bar:
                    leaked_before += 1
                    leaked_after += not _rank_reject(f, D)
        assert leaked_before > 0
        assert leaked_after == 0


def _rank_reject_rational_only(form, D):
    """Refined safeguard (proposal): reject only rational-limit forms, rank[p; q; D] = rank D + 1.

    p, q ∈ span D (rank[p; q; D] = rank D) is a 0/0 form: the constant lives in the subdominant part of the column.
    It is kept and left to the held-out check (fit at d/2, score at d)."""
    return bool(D) and sp.Matrix(D + [list(form[0]), list(form[1])]).rank() == len(D) + 1


@pytest.fixture(scope="module")
def cols_3f2_127():
    """3F2(½) row 127 of pq_cache_order/3f2.jsonl: the column tends to a rational direction (rank D = k − 1)."""
    return _walk(pFq(3, 2, sp.Rational(1, 2)), (1, -3, 1, -1, -4), (1, -2, 2, -2, -6), [500, 1000])


class TestRankSafeguardScope:
    def test_genuine_zero_over_zero_form_is_kept_by_refined_safeguard(self, cols_3f2_127):
        """The known log 2 form (p, q) of row 127 holds ≈ 4234 digits at depth 1000 (E ≈ 4372), with p, q ∈ span D.

        The safeguard rank[p; q; D] ≤ rank D + 1 rejects it (identification lost); the rational-only refinement keeps it.
        """
        half, ic = cols_3f2_127
        D = _dependences(ic, half)
        assert len(D) == ic.k - 1
        form = ((961, -464, 27), (1380, -720, 60))
        P = int(1.3 * sc.log10_int(ic.amax)) + 300
        lint = _lint(lambda: mp.log(2), P)
        assert _s(ic, form, lint, P) > math.log10(10 ** 6 / ALPHA) + 1000
        assert _rank_reject(form, D)
        assert not _rank_reject_rational_only(form, D)

    def test_rational_limit_forms_still_rejected_by_refined_safeguard(self, cols_4f3):
        """Target 1/3 on a column with a limit dependence: every significant form is of rational-limit type."""
        half, ic = cols_4f3
        D = _dependences(ic, half)
        P = int(1.3 * sc.log10_int(ic.amax)) + 200
        bar = math.log10(10 ** 6 / ALPHA)
        leaked = [f for f, (s, _) in _search(ic, (10 ** P + 1) // 3, P).items() if s > bar]
        assert leaked and not any(not _rank_reject_rational_only(f, D) for f in leaked)


def test_pipeline_safeguard_matches_the_refined_rule(cols_3f2_127, cols_4f3):
    """The pipeline's ``is_rational_limit_form`` is the refined rule tested above (same verdict on every candidate)."""
    from dreamer.utils.identification import pipeline as pl
    for half, deep in (cols_3f2_127, cols_4f3):
        D = _dependences(deep, half)
        for L in (lambda: mp.log(2), lambda: mp.mpf(1) / 3):
            lint = _lint(L, 1200)
            for f in lt.relations(deep, [lint], 1200, 300):
                assert pl.is_rational_limit_form(f, [tuple(d) for d in D]) == _rank_reject_rational_only(f, D)
