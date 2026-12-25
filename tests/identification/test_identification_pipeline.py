"""Pipeline: LLL-only identification of one trajectory (``dreamer.utils.identification.pipeline``).

Decisions (user, 2026-11-20; ``context/investigations/identify_lll/TODO.md``):
* fit at depth N (first of the depth ladder 1000 → 2000 → 4000) and require the form to hold ≥ 1000 digits there;
  δ is computed at the held-out depth 1.25·N (deeper δ is less noisy), which also verifies the form on a column it
  was not fitted to;
* no p, q or δ from an approximation below the required digits: deeper, else "low precision identification";
* walk once, check convergence first (0.9N, 0.95N, N−1, N), stop early when the walk does not converge or no form
  exists (the ladder never rescued a trajectory without a form at 1000);
* checks in this order: structural (q·v ≠ 0, p ∦ q) → rank safeguard (reject only rational-limit forms) →
  significance (K·cap·M·10^−E < α) → held-out gain; ranking by digits;
* shard cache (P4): the cached form with the most digits, then ONE window-LLL step above it;
* rational targets are refused.

Most tests are real trajectories on which an earlier version returned a wrong form, a wrong δ or no identification
(each docstring names the shard/row and the bug); the reasons shared by both engines (no form, rational target,
frozen walk, top-eigenvalue tie) are checked in ``test_identification_engines.py``.
"""
import math

import pytest
import sympy as sp

from dreamer.utils.identification import pipeline as pl
from identification_cases import DIR_A, START_A, STRONG_A, WEAK_A, walk_column


def source_for(start, direction, **kw):
    """A column source over a real ramanujantools walk (one walk per requested depth; fine for tests)."""
    cache = {}

    def source(depths):
        out = {}
        for d in depths:
            if d not in cache:
                cache[d] = walk_column(start, direction, d, **kw)
            out[d] = cache[d]
        return out
    source.calls = cache
    return source


@pytest.fixture(scope="module")
def src_a():
    return source_for(START_A, DIR_A)


@pytest.fixture(scope="module")
def cold_a(src_a):
    """Case A identified from scratch with default settings (shared by the tests that compare against it)."""
    return pl.identify(src_a, sp.log(2), pl.IdentifySettings())


def _canon(form):
    p, q = (tuple(int(x) for x in f) for f in form)
    s = 1 if next(x for x in p + q if x) > 0 else -1
    return tuple(s * x for x in p), tuple(s * x for x in q)


def _f4(start, direction):
    """A 4F3(½) column source (the multi-level CMF test set)."""
    from ramanujantools.cmf import pFq as rt_pFq
    return source_for(start, direction, cmf=rt_pFq(4, 3, sp.Rational(1, 2)))


def _eigen_info(start, direction, cmf=None):
    """Exact eigen data of a pFq trajectory (walk type 1), as the handler passes it to ``identify``."""
    from ramanujantools.cmf import pFq as rt_pFq
    from dreamer.utils.identification import eigen
    cmf = cmf or rt_pFq(3, 2, sp.Rational(1, 2))
    P = eigen.poincare_polynomial(cmf, start, direction, 1)
    return pl.EigenInfo(top_tie=eigen.top_tie(P), unit_levels=tuple(eigen.digit_levels(P, 1)))


class TestIdentifies:
    def test_case_a_strong_form_delta_and_line_deficit(self, cold_a):
        """Case A: the strong form (never the 535-digit weak one), fit at 1000, δ −0.2252 at the held-out 1250."""
        r = cold_a
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(STRONG_A) != _canon(WEAK_A)
        assert r.fit_depth == 1000 and r.delta_depth == 1250
        assert r.digits_fit >= 1000 and r.digits_delta > r.digits_fit
        assert r.excess > 1000
        assert r.delta == pytest.approx(-0.2252, abs=3e-3)
        assert r.line_deficit is not None and abs(r.line_deficit) < 5


class TestEarlyStops:
    def test_no_form_does_not_walk_deeper(self):
        """Wrong constant: no form, no δ, and no walk beyond the first ladder depth."""
        src = source_for(START_A, DIR_A)
        r = pl.identify(src, sp.log(3), pl.IdentifySettings())
        assert r.reason == pl.Reason.NO_FORM and r.form is None and r.delta is None
        assert max(src.calls) <= 1000

    def test_non_converging_column(self):
        """A column that rotates (period 2) is never identified; N−1 next to N catches the alternating form ratio."""
        def source(depths):
            return {d: [sp.Integer(1), sp.Integer(1 if d % 2 else -1), sp.Rational(1, 3)] for d in depths}
        r = pl.identify(source, sp.log(2), pl.IdentifySettings())
        assert r.form is None and r.reason in (pl.Reason.NOT_CONVERGING, pl.Reason.NO_FORM)
        cols = {d: [sp.Integer(1), sp.Rational(1 if d % 2 else -1, 7)] for d in (900, 950, 999, 1000)}
        assert not pl.form_converges(cols, ((0, 1), (1, 0)), sp.Rational(1, 10 ** 10))
        steady = {d: [sp.Integer(1), sp.Rational(1, 7) + sp.Rational(1, 10 ** (20 + d))] for d in cols}
        assert pl.form_converges(steady, ((0, 1), (1, 0)), sp.Rational(1, 10 ** 10))

    def test_walk_failure(self):
        """A walk that returns nothing is reported as a walk failure, not as "no form"."""
        r = pl.identify(lambda depths: {d: None for d in depths}, sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.WALK_FAILED


class TestDepthLadder:
    def test_goes_deeper_until_the_required_digits(self):
        """Requiring 2000 digits: the strong form holds ≈ 1814 at 1000, so the fit moves to 2000 (δ at 2500)."""
        src = source_for(START_A, DIR_A)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(required_digits=2000))
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.fit_depth == 2000 and r.delta_depth == 2500 and r.digits_fit >= 2000

    def test_low_precision_identification(self, src_a):
        """Too few digits even at the deepest rung: unidentified, no p/q/δ, the best digits reported."""
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(required_digits=3000, depth_ladder=(1000,)))
        assert r.reason == pl.Reason.LOW_PRECISION
        assert r.form is None and r.delta is None
        assert r.best_digits == pytest.approx(1814, abs=5)


class TestShardCache:
    def test_cache_is_a_start_not_a_shortcut(self, src_a, cold_a):
        """P4: a cached weak form is upgraded to the strong form with one window step (same form and δ as cold);
        a cached strong form is kept."""
        warm = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), cached_forms=[WEAK_A])
        assert _canon(warm.form) == _canon(cold_a.form) == _canon(STRONG_A)
        assert warm.delta == pytest.approx(cold_a.delta, abs=1e-12)
        # column dependence + one window step (+ at most one more step) + the level's own-digits LLL call
        assert warm.lattices <= 4
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), cached_forms=[WEAK_A, STRONG_A])
        assert _canon(r.form) == _canon(STRONG_A) and r.from_cache


class TestRankSafeguard:
    def test_rational_limit_forms_rejected_zero_over_zero_kept(self):
        """rank[p; q; D] = rank D + 1 (ratio → a rational) is rejected; p, q ∈ span D (0/0, can carry the constant,
        3F2 row 27) is kept."""
        D = [(17, -10, 1)]
        assert pl.is_rational_limit_form(((1, 0, 0), (3, 0, 0)), D)
        assert not pl.is_rational_limit_form(STRONG_A, D)
        D2 = [(1, 0, -2), (0, 1, 5)]
        assert not pl.is_rational_limit_form(((2, 3, 11), (1, -1, -7)), D2)      # 2·d1 + 3·d2, d1 − d2
        assert pl.is_rational_limit_form(((4, -1, 5), (2, 0, 10)), [(3, -1, 0)])  # p = u + d, q = 2u
        assert not pl.is_rational_limit_form(((3, -1, 0), (6, -2, 0)), [(3, -1, 0)])

    def test_same_verdicts_as_exact_sympy_ranks(self):
        """R44 (h): the FLINT-rank safeguard gives the sympy-rank verdict on random forms near the dependence span."""
        import random
        rng = random.Random(3)
        for _ in range(100):
            k = rng.choice((3, 4, 6))
            deps = [tuple(rng.randint(-10 ** 9, 10 ** 9) for _ in range(k)) for _ in range(rng.randint(0, k - 1))]
            base = [tuple(rng.randint(-5, 5) for _ in range(k)) for _ in range(2)]
            comb = lambda: tuple(sum(c * d[i] for c, d in zip((rng.randint(-3, 3) for _ in deps), deps))  # noqa: E731
                                 for i in range(k)) if deps else (0,) * k
            u = base[0]
            p = tuple(a * rng.randint(0, 2) + b for a, b in zip(u, comb()))
            q = tuple(a * rng.randint(0, 2) + b for a, b in zip(u if rng.random() < 0.7 else base[1], comb()))
            rank_d = sp.Matrix([list(d) for d in deps]).rank() if deps else 0
            ref = sp.Matrix([list(p), list(q)] + [list(d) for d in deps]).rank() == rank_d + 1
            assert pl.is_rational_limit_form((p, q), deps) is ref


def _incomplete_dependence_column(rational_limit: bool):
    """
    A column like kite job 5031402 rows at depth 1000 (R92 item 3; e.g. start (½,−1,−1,−1,½,1), direction
    (2,−2,−13,0,0,26)): a = X·u₁ + w with the dominant direction u₁ = (1, 2, 1, −6) orthogonal to the form
    F = (p, q) = ((4, 4, 6, 3), (2, 1, 2, 1)) and to d = (2, −1, 0, 0) = 3q − p.  The dependence finder sees only d
    (d·a/max|a| ≈ 10⁻³⁰), not the whole plane u₁^⊥ that p and q also lie in, so rank[p; q; d] = rank d + 1 although
    p·a/q·a = 3 − d·a/q·a tends to L (here π), not to 3.
    :param rational_limit: Build instead a column on which F really tends to 3 (d·w tiny against q·w).
    :return: (IntegerColumn, F, d).
    """
    import mpmath as mp
    from dreamer.utils.identification.scoring import IntegerColumn
    X, x = 10 ** 90, 10 ** 60
    if rational_limit:
        w = (x, 2 * x + 1, 0, 0)                                    # d·w = −1, q·w ≈ 4x: p·w/q·w = 3 + O(1/x)
    else:
        with mp.workdps(150):                                       # d·w = (3 − π)·q·w: p·w/q·w = π to ≈ 60 digits
            y = int(mp.nint(2 * x * (1 / (3 - mp.pi) - 1)))
        w = (x, 0, 0, y)
    u1 = (1, 2, 1, -6)
    ic = IntegerColumn([X * u + v for u, v in zip(u1, w)], 1)
    return ic, ((4, 4, 6, 3), (2, 1, 2, 1)), (2, -1, 0, 0)


class TestRankSafeguardIncompleteDependences:
    """R92 item 3 (2026-12-24): 19 of 100 unidentified kite rows of job 5031402 were 'no form' at fit depth 1000 although
    LLL and LIReC both returned F = ((4,4,6,3), (2,1,2,1)) holding 3061 digits (excess 3054, bar 16) — the rank
    safeguard rejected it because the dependence finder had found only d = (2,−1,0,0) of the plane u₁^⊥ that p and q
    also lie in.  At 100–500 no dependence was significant and at 2000 the whole plane was found: F identified there.
    The safeguard's premise (p·v/q·v → the rational r of the rank decomposition) is checked on the column."""

    def test_structural_verdict_unchanged_without_a_column(self):
        ic, form, d = _incomplete_dependence_column(False)
        assert pl.is_rational_limit_form(form, [d])

    def test_form_converging_to_the_constant_is_not_rational_limit(self):
        ic, form, d = _incomplete_dependence_column(False)
        s = pl.score(ic, form, sp.pi, 200)
        assert s.digits > 55
        assert not pl.is_rational_limit_form(form, [d], column=ic, digits=s.digits)

    def test_form_really_tending_to_a_rational_is_still_rejected(self):
        ic, form, d = _incomplete_dependence_column(True)
        s = pl.score(ic, form, sp.pi, 200)
        assert pl.is_rational_limit_form(form, [d], column=ic, digits=s.digits)

    def test_accept_keeps_the_genuine_form(self):
        """The bug: ``_Search.accept`` returned None for F (identification lost at depth 1000)."""
        ic, (p, q), d = _incomplete_dependence_column(False)
        search = pl._Search(ic, pl._members(sp.pi), [d], pl.IdentifySettings())
        cand = search.accept((q, (p,)), 300)
        assert cand is not None and cand.digits > 55

    def test_accept_still_rejects_a_rational_limit_form(self):
        ic, (p, q), d = _incomplete_dependence_column(True)
        search = pl._Search(ic, pl._members(sp.pi), [d], pl.IdentifySettings())
        assert search.accept((q, (p,)), 300) is None

    def test_denominator_in_span_of_an_incomplete_d_is_kept(self):
        """Kite shard 60dabb8e (4 of the 19 rows): q = (60,−60,0,−45) = 15·d with d = (4,−4,0,−3) the only dependence
        found, so the kernel of [p; q; D] has α = 0 ("q·v → 0, the ratio diverges") — yet p·v/q·v holds π to 17 143
        digits, because p lies in the same dependence plane.  Same column construction as above with q = d."""
        import mpmath as mp
        from dreamer.utils.identification.scoring import IntegerColumn
        X, x = 10 ** 90, 10 ** 60
        u1, d, p = (1, 2, 1, -6), (2, -1, 0, 0), (4, 4, 6, 3)          # d·u1 = p·u1 = 0
        with mp.workdps(150):                                          # p·w = π·d·w with w = (x, 0, 0, y)
            y = int(mp.nint((2 * x * mp.pi - 4 * x) / 3))
        ic = IntegerColumn([X * u + v for u, v in zip(u1, (x, 0, 0, y))], 1)
        form = (p, d)
        s = pl.score(ic, form, sp.pi, 200)
        assert s.digits > 55 and pl.is_rational_limit_form(form, [d])
        assert not pl.is_rational_limit_form(form, [d], column=ic, digits=s.digits)
        assert pl._Search(ic, pl._members(sp.pi), [d], pl.IdentifySettings()).accept((d, (p,)), 300) is not None

    def test_denominator_in_span_d_with_a_diverging_ratio_is_rejected(self):
        """q·v → 0 while p·v does not: the ratio diverges (α = 0, holds no digit of L) — still rejected."""
        from dreamer.utils.identification.scoring import IntegerColumn
        X = 10 ** 90
        ic = IntegerColumn([X * 1 + 3, X * 2 - 1, X * 1, X * -6 + 5], 1)   # d·a = 7 tiny, p = e_0 not ⊥ u1
        form = ((1, 0, 0, 0), (2, -1, 0, 0))
        s = pl.score(ic, form, sp.pi, 200)
        assert pl.is_rational_limit_form(form, [(2, -1, 0, 0)], column=ic, digits=s.digits)


class TestTunedForms:
    """Run-spec row #24 as a walk-type-1 ray (3F2(4), start (1,1,½,1,1), direction (1,1,0,0,0), L(2,χ₋₃) as its 3F2
    series): the column has a dependence 2 + 3·c1 → 0, so coefficients along it are free and the window search reaches
    a form tuned to the fit depth (97-digit coefficients, 1243 digits at 1000 but 860 at 900 and 1194 at 1250; it passes
    significance).  The choice among candidates must be made on the held-out depth the coefficients never saw."""

    L2CHI = sp.Rational(4, 3) / sp.sqrt(3) * sp.hyper(
        (sp.Rational(1, 2),) * 3, (sp.Rational(3, 2),) * 2, sp.Rational(1, 4))

    def test_tuned_form_is_not_chosen_and_ranking_by_digits_would_choose_it(self):
        """Default ranking: identified with small coefficients, gaining on the held-out column.  ``ranking="digits"``
        picks a tuned member (coefficients > 10^20) with a worse δ — why it is not the default."""
        from ramanujantools.cmf import pFq as rt_pFq
        src = source_for((1, 1, sp.Rational(1, 2), 1, 1), (1, 1, 0, 0, 0), cmf=rt_pFq(3, 2, 4))
        r = pl.identify(src, self.L2CHI, pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.digits_delta > r.digits_fit >= 1000
        assert max(abs(int(c)) for c in r.form[0] + r.form[1]) < 10 ** 50
        by_digits = pl.identify(src, self.L2CHI, pl.IdentifySettings(ranking="digits"))
        assert max(abs(int(c)) for c in by_digits.form[0] + by_digits.form[1]) > 10 ** 20
        assert r.delta > by_digits.delta


class TestValidationFindings:
    """Regressions from the validation on the stored trajectories
    (``context/investigations/identify_lll/pipeline_validation/README.md``), 3F2(½)/log 2, walk type 1."""

    @pytest.mark.timeout(120)
    def test_meaningless_cached_form_does_not_crash(self):
        """Row 27's form is 0/0 on row 26 (p, q both in the column's dependence span): it holds −41 digits but the
        lattice-scale excess was large, so the window step ran LLL at a negative weight (OverflowError / hang)."""
        src = source_for((1, -3, 1, -1, 3), (1, -7, 0, -4, 6))
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(), cached_forms=[((9, -1, -4), (15, -6, -3))])
        assert r.reason in set(pl.Reason)

    def test_held_out_failure_does_not_stop_the_ladder(self):
        """Big-shard row 147: the genuine form holds 807 digits at 1000; the trajectory must still identify (deeper)
        with the genuine form instead of stopping on tuned forms that fail the held-out check."""
        r = pl.identify(source_for((-3, 1, -3, -1, 3), (-2, 1, 0, 0, 3)), sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED and _canon(r.form) == _canon(((135, 188, -121), (198, 276, -174)))

    def test_convergence_is_judged_on_the_form(self):
        """3F2 row 28: the column's direction rotates while the form's ratio converges (2468 digits) — it must not be
        rejected before identification."""
        r = pl.identify(source_for((1, -3, 1, -1, 3), (1, -7, 3, -4, 6)), sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED


class TestEigenLevels:
    """pFq only (user: eigenvalues only where a specialised fast function exists): the exact Poincaré polynomial gives
    an exact tie test and the digit levels N·log10|λ1/λk| (``identification.eigen``)."""

    def test_tie_stops_only_without_a_lower_level(self, src_a):
        """A top tie with no lower root: sub-exponential, stopped before any LLL (R55).  A tie with roots below it
        (user 2026-11-28): a form can cancel the top components, so the search runs."""
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), eigen=pl.EigenInfo(top_tie=True, unit_levels=()))
        assert r.reason == pl.Reason.SUBEXPONENTIAL and r.lattices == 0
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), eigen=pl.EigenInfo(top_tie=True, unit_levels=(1.8,)))
        assert r.lattices > 0

    @pytest.mark.timeout(300)
    def test_paper_8f7_zeta5_trajectory(self):
        """8F7(1), ζ(5), the user's paper trajectory (walk type 1): its top eigenvalue 0.9757… is a DOUBLE root with
        lower roots; the tie test stopped it before any LLL call, although it converges (δ −0.221).  Fit at 400 with
        400 required digits (δ −0.2210 there; −0.219 at the production depth 1250).  Cost: the 8F7 trajectory matrix
        (≈ 11 s, shared by the eigen data and the walk)."""
        from ramanujantools.cmf import pFq as rt_pFq
        cmf = rt_pFq(8, 7, 1)
        start, direction = (8, 3, 3, 3, 3, 3, 3, 3, 6, 6, 6, 6, 6, 6, 6), (3, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2)
        info = _eigen_info(start, direction, cmf=cmf)
        assert info.top_tie and info.unit_levels
        r = pl.identify(source_for(start, direction, cmf=cmf), sp.zeta(5),
                        pl.IdentifySettings(depth_ladder=(400,), required_digits=400), eigen=info)
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.delta == pytest.approx(-0.221, abs=0.005)

    def test_early_stop_at_the_top_level(self, src_a, cold_a, monkeypatch):
        """Case A: the top level 1806 predicts the strong form (1814); once reached, no LLL weight above the derived
        schedule's runs (R43) — and the eigen data does not change the form or δ."""
        info = _eigen_info(START_A, DIR_A)
        asked, real = [], pl._Search.lll
        monkeypatch.setattr(pl._Search, "lll", lambda self, w: asked.append(w) or real(self, w))
        fast = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), eigen=info)
        assert _canon(fast.form) == _canon(cold_a.form) and fast.delta == pytest.approx(cold_a.delta, abs=1e-12)
        c = src_a([900, 1000])
        shallow, ic = pl.IntegerColumn.from_rationals(c[900]), pl.IntegerColumn.from_rationals(c[1000])
        s = pl.IdentifySettings()
        weights, _ = pl.schedule(ic, shallow, pl._dependences(ic, shallow, s), info.levels(1000), s)
        assert fast.fit_depth == 1000 and max(asked) <= max(weights)

    def test_eigen_rungs_find_a_form_beyond_the_ladder(self):
        """3F2(½) row 128: levels 2672 / 3889 at depth 1000; its form holds ≈ 2679 digits (lower level), beyond the
        ladder's 1000 — found only by an eigen rung."""
        start, direction = (1, -3, 1, -1, -4), (0, -2, 2, -2, -7)
        r = pl.identify(source_for(start, direction), sp.log(2), pl.IdentifySettings(),
                        eigen=_eigen_info(start, direction))
        assert r.reason == pl.Reason.IDENTIFIED and r.digits_fit > 2000

    @pytest.mark.timeout(900)
    def test_exact_levels_separate_close_rates(self):
        """4F3(½) shard 4140 #1 at N = 1000: exact levels 3.0363 / 3.0622 digits/step differ by ≈ 8 digits over
        N → 1.25N (inside the margin), so the slower 10^7.7 form won at N.  Assigned to its nearest exact level, the
        faster 10^12.4 form wins."""
        from ramanujantools.cmf import pFq as rt_pFq
        start, direction = (-10, -4, -10, -6, -2, -8, -2), (-2, -1, -2, 0, 0, -1, 0)
        src = _f4(start, direction)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(1000,)),
                        eigen=_eigen_info(start, direction, cmf=rt_pFq(4, 3, sp.Rational(1, 2))))
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(F4140_FAST)

    @pytest.mark.timeout(900)
    def test_required_digits_send_close_levels_deeper(self):
        """4F3(½) shard 4140 #1 at depth 325: no form holds 1000 digits there (the faster form is not resolved from
        the slower level) — the digit requirement sends it to 650, where the faster form is found, with no note."""
        from ramanujantools.cmf import pFq as rt_pFq
        start, direction = (-10, -4, -10, -6, -2, -8, -2), (-2, -1, -2, 0, 0, -1, 0)
        r = pl.identify(_f4(start, direction), sp.log(2), pl.IdentifySettings(depth_ladder=(325, 650)),
                        eigen=_eigen_info(start, direction, cmf=rt_pFq(4, 3, sp.Rational(1, 2))))
        assert r.reason == pl.Reason.IDENTIFIED and r.fit_depth == 650
        assert _canon(r.form) == _canon(F4140_FAST)
        assert r.note is None or "faster eigen level" not in r.note

    @pytest.mark.timeout(900)
    def test_rung_between_two_close_levels(self):
        """4F3(½) shard 4830 #2 at depth 118: levels ≈ 1196 and 1250 digits; the faster 10^13 form is visible to LLL
        only at a weight between the two (the 0.9 × level rungs sat below both) — a rung between levels finds it."""
        from ramanujantools.cmf import pFq as rt_pFq
        start, direction = (-4, -10, -4, -8, -6, -2, 2), (-2, -8, 0, -8, -7, 0, 6)
        r = pl.identify(_f4(start, direction), sp.log(2), pl.IdentifySettings(depth_ladder=(118,)),
                        eigen=_eigen_info(start, direction, cmf=rt_pFq(4, 3, sp.Rational(1, 2))))
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(F4830_F13)

    @pytest.mark.timeout(900)
    def test_smallest_member_of_a_level_by_combinations(self):
        """4F3(½) shard 4830 #0 at depth 129: one level holds three forms (10^7.49, 10^7.6, 10^7.71, equal δ); LLL
        returned a larger one.  Small integer combinations of the level's members return the smallest."""
        from ramanujantools.cmf import pFq as rt_pFq
        start, direction = (-4, -10, -4, -8, -6, -2, 2), (-1, -8, -1, -8, -6, 0, 6)
        # congruence calls off: they find a better-δ common-factor member; this test is about the combinations step
        r = pl.identify(_f4(start, direction), sp.log(2),
                        pl.IdentifySettings(depth_ladder=(129,), required_digits=1000, modular_lcm_factors=()),
                        eigen=_eigen_info(start, direction, cmf=rt_pFq(4, 3, sp.Rational(1, 2))))
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(((26294368, 11987522, -6388866, 589725), (-31178560, 30650550, -9427670, 809445)))

    @pytest.mark.timeout(900)
    def test_equivalent_forms_best_delta_and_unresolved_level_note(self):
        """3F2(½) shard 108 #1 at 1000: forms differing by the dependence (−13, 0, 1) hold the same digits but δ −0.43
        (q = (−21,42,15)) vs +0.10 (q = (5,42,13)): the better δ is chosen (user 2026-11-26).  With eigen data the next
        faster level is 5.7 digits away — identified with a "faster eigen level" note (user 2026-11-26)."""
        start, direction = (-1, 1, -1, -2, 3), (-2, 1, -2, -3, 1)
        src = source_for(start, direction)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(((4, 29, 9), (5, 42, 13)))
        assert r.delta > 0.05
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(), eigen=_eigen_info(start, direction))
        assert r.reason == pl.Reason.IDENTIFIED and r.fit_depth == 1000
        assert _canon(r.form) == _canon(((4, 29, 9), (5, 42, 13)))
        assert r.note is not None and "faster eigen level" in r.note

    @pytest.mark.timeout(900)
    def test_common_factor_form_found_without_a_sibling(self):
        """4F3(½) shard 4140 #2 at N = 1000 (R2 (z)): the best-δ form (10^12.4, δ +0.15) has gcd(P, Q) ≈ lcm(1..2N);
        the plain search returns δ −0.07.  Congruence-constrained LLL (off by default) returns it on the trajectory."""
        from ramanujantools.cmf import pFq as rt_pFq
        start, direction = (-10, -4, -10, -6, -2, -8, -2), (-2, -2, -2, -2, -1, -2, 0)
        assert pl.IdentifySettings().modular_lcm_factors == ()      # off by default (user 2026-11-28: a heuristic)
        r = pl.identify(_f4(start, direction), sp.log(2), pl.IdentifySettings(modular_lcm_factors=(1, 2)),
                        eigen=_eigen_info(start, direction, cmf=rt_pFq(4, 3, sp.Rational(1, 2))))
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(F4140_FAST)
        assert r.delta > 0.1


F4140_FAST = ((1748731950000, -1067616735330, 208744794392, -12402655733),
              (2522886912000, -1540245369600, 301155079680, -17893249920))
F4830_F13 = ((6715846148672, -5446381606878, 1419834539902, -110956929873),
             (9688917934080, -7857467735040, 2048388249600, -160077012480))


def planted_scalar_source(L, surplus=0, slope=2):
    """Columns v(d) = (1, √3, w) with (2, −1, 0)·v / (1, 2, 3)·v = L exactly, truncated to slope·d + ``surplus`` digits:
    the planted form holds ≈ slope·d + surplus digits at depth d — on a line through the origin when surplus = 0, and
    ``surplus`` digits above it otherwise (the signature of a form tuned to the fit depth)."""
    import mpmath as mp
    p, q = (2, -1, 0), (1, 2, 3)
    with mp.workdps(12000):
        l, s3 = mp.mpf(sp.N(L, 12000)), mp.sqrt(3)
        w = (l * (q[0] + q[1] * s3) - p[0] - p[1] * s3) / (p[2] - l * q[2])
        exact = [mp.mpf(1), s3, w]

    def source(depths):
        with mp.workdps(12000):
            return {d: [sp.Rational(int(mp.nint(x * 10 ** (slope * d + surplus))), 10 ** (slope * d + surplus))
                        for x in exact]
                    for d in depths}
    return source, (p, q)


class TestLineRule:
    """Held-out line rule (user 2026-11-26, R2 (h)): a genuine form's digits grow along a line through the origin, so
    it holds about 1.25·D(N) digits at 1.25N; the deficit 1.25·D(N) − D(1.25N) is reported, and a form whose deficit
    exceeds ``line_margin`` (one-sided) is rejected (user 2026-11-28: on by default, 10 digits).  Data:
    ``context/investigations/identify_lll/line_rule/``."""

    def test_deficit_formula(self):
        """digits = s·d + B: the deficit is 0.25·B (0 on a line through the origin)."""
        assert pl.line_deficit(2000.0, 2500.0, 1.25) == pytest.approx(0)
        assert pl.line_deficit(2000.0 + 300, 2500.0 + 300, 1.25) == pytest.approx(75)

    def test_line_uses_the_held_out_depth_actually_walked(self):
        """The held-out depth is round(1.25·N); the line must run to that depth, not to 1.25·N.  N = 50 walks 62, not
        62.5: a genuine form gaining 40 digits per step would miss a false 20 digits (> the 10-digit margin) against
        the nominal factor.  Found at N = 250 on the 6F5 ζ(5) trajectory (paper finalization, 2026-12-21)."""
        src, _ = planted_scalar_source(sp.log(2), slope=40)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(50,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.delta_depth == 62 and abs(r.line_deficit) < 5

    def test_measured_digits_per_step_is_the_form_s_digit_slope(self):
        """R71: measured digits per step = (D(held) − D(N)) / (held − N), the slope of the identified form's digit
        line (a constant offset cancels, unlike in D(N)/N).  A planted form gaining 40 digits per step measures 40."""
        src, _ = planted_scalar_source(sp.log(2), slope=40)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(48,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.digits_per_step == pytest.approx(40, abs=0.5)
        assert pl.Identification(pl.Reason.LOW_PRECISION).digits_per_step is None

    def test_planted_offset_is_measured_and_rejected_by_default(self):
        """A planted 300-digit offset: deficit 75 reported with the check off, rejected by default; no offset passes."""
        assert pl.IdentifySettings().line_margin == 10
        src, _ = planted_scalar_source(sp.log(2), surplus=300)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(line_margin=None))
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.line_deficit == pytest.approx(75, abs=5)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings())
        assert r.reason != pl.Reason.IDENTIFIED and r.form is None
        src, _ = planted_scalar_source(sp.log(2), surplus=0)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED and abs(r.line_deficit) < 5

    @pytest.mark.timeout(600)
    def test_tuned_form_with_huge_coefficients_is_rejected(self):
        """3F2(½) shard 13 #2 (control set, 2026-11-28): with the check off, LLL chose a form with coefficients 10^471
        (δ −0.385) that misses 350 digits at 1.25N; the right form is (7,−21,3)/(14,−29,4) (δ −0.585)."""
        r = pl.identify(source_for((2, 2, 2, 1, 1), (3, 3, 3, 1, 3)), sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(((7, -21, 3), (14, -29, 4)))

    @pytest.mark.timeout(600)
    def test_margin_grows_with_the_coefficient_size(self):
        """6F5(1), ζ(5), the user's trajectory (11,…,26) moved one step (walk type 1, user 2026-11-28): one form with
        coefficients 10^65.5 (δ −0.168 at 500–2000) falls a constant 13–15 digits short of the line; the fixed 10-digit
        margin rejected it, the margin 10 + (δ-depth factor − 1)·log10 H passes it.  Fit at 300 (deficit 12.6 > 10)."""
        from ramanujantools.cmf import pFq as rt_pFq
        d = (11, 12, 13, 14, 15, 16, 30, 29, 28, 27, 26)
        start = tuple(a + b for a, b in zip((1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2), d))
        r = pl.identify(source_for(start, d, cmf=rt_pFq(6, 5, 1)), sp.zeta(5), pl.IdentifySettings(depth_ladder=(300,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.line_deficit > 10                       # the old fixed margin would reject it
        assert math.log10(max(abs(x) for f in r.form for x in f)) == pytest.approx(65.5, abs=0.1)
        assert r.delta == pytest.approx(-0.169, abs=0.002)

    @pytest.mark.timeout(300)
    def test_faster_than_linear_growth_passes(self):
        """1F1(1) shard 5 #0 (target e): digits grow like d·log d, 240 digits MORE than the line — must pass."""
        from ramanujantools.cmf import pFq as rt_pFq
        r = pl.identify(source_for((-1, -2), (-1, -2), cmf=rt_pFq(1, 1, 1)), sp.E, pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.line_deficit < -100


class TestCmfTestFindings:
    """Regressions from the CMF validation test (``context/investigations/identify_lll/cmf_test/``, 2026-11-25), walk
    type 1, target log 2."""

    @pytest.mark.timeout(300)
    def test_ladder_continues_past_a_weak_form(self):
        """4F3(½) shard 2070 #1: weight 300 accepts a weak form (389 digits); the strong form (4527 digits, δ ≈ −0.33)
        appears only at weight 1000.  The ladder must not stop at the first accepted form (was: δ −0.94 at 4000)."""
        r = pl.identify(_f4((1, 4, -3, 4, -4, -1, 3), (0, 5, -1, 1, -5, -1, 1)), sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED and r.fit_depth == 1000
        assert r.digits_fit > 4000
        assert r.delta == pytest.approx(-0.333, abs=0.01)

    @pytest.mark.timeout(300)
    def test_weights_reach_past_the_column_dependences(self):
        """3F2(½) shard 27 #0 at 2000: the dependences hold 1282 digits (above the top fixed weight), so the lattice saw
        only them ("no form"); the form (961,−464,27)/(1380,−720,60) holds ≈ 5119 digits."""
        r = pl.identify(source_for((1, -3, 1, -1, -4), (0, -1, 2, -1, -6)), sp.log(2),
                        pl.IdentifySettings(depth_ladder=(2000,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(((961, -464, 27), (1380, -720, 60)))
        assert r.digits_fit > 5000

    @pytest.mark.timeout(600)
    def test_weights_reach_past_hidden_dependences(self):
        """4F3(½) shard 2070 #1 at 4000: a combination of the small dependences holds 2396 digits, visible only at
        weight ≥ 1000; the ladder stopped on the weak form (H ≈ 10^4.9).  Strong form: 18074 digits, δ ≈ −0.33."""
        r = pl.identify(_f4((1, 4, -3, 4, -4, -1, 3), (0, 5, -1, 1, -5, -1, 1)), sp.log(2),
                        pl.IdentifySettings(depth_ladder=(4000,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.digits_fit > 18000
        assert r.delta == pytest.approx(-0.333, abs=0.01)

    @pytest.mark.timeout(600)
    def test_window_starts_from_the_best_ranked_form(self):
        """4F3(½) shard 7590 #2 at 2000: window steps started from the most-digit (tuned, H ≥ 10^337) form and never
        searched above the weaker family, where the genuine form (192,−72,−296,44)/(−768,666,−552,69) (δ −0.729) is."""
        r = pl.identify(_f4((-4, -8, -8, 2, -10, -2, -6), (0, -4, -9, 2, -10, 0, -4)), sp.log(2),
                        pl.IdentifySettings(depth_ladder=(2000,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(F7590)
        assert r.delta == pytest.approx(-0.7287, abs=2e-3)

    @pytest.mark.timeout(1200)
    def test_weights_above_every_dependence_level(self):
        """4F3(½) shard 3450 #4 at 5493: dependences at ≈ 1162 and 6032 digits, the form at 2986; the weights jumped
        from 1000 to 6032 + w and found "no form".  Weights must sit above EVERY dependence level."""
        r = pl.identify(_f4((2, 2, 10, 6, 8, 8, 4), (1, 1, 5, 2, 4, 2, 1)), sp.log(2),
                        pl.IdentifySettings(depth_ladder=(5493,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.digits_fit > 2900
        assert r.delta == pytest.approx(-0.825, abs=0.01)

    # ----- form choice independent of the fit depth (R2 (m), (n); ``context/investigations/identify_lll/family/``)

    @pytest.mark.timeout(900)
    def test_faster_level_wins_at_every_depth(self):
        """4F3(½) shard 4830 #1: the 10^13 form gains ≈ 10.3 digits/step, three 10^7.5 forms ≈ 10.0; the excess ranking
        chose a slower form at shallow depths (δ −0.33 instead of −0.04; "low precision" at 96)."""
        src = _f4((-4, -10, -4, -8, -6, -2, 2), (-2, -8, 0, -7, -7, 0, 7))
        for depth in (96, 192):
            r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(depth,)))
            assert r.reason == pl.Reason.IDENTIFIED, depth
            assert _canon(r.form) == _canon(F4830_F13), depth
            assert r.delta == pytest.approx(-0.04, abs=0.02)

    @pytest.mark.timeout(900)
    def test_form_hidden_behind_tuned_forms_is_found(self):
        """4F3(½) shard 7590 #3 at 1000: LLL returns 10^11 forms tuned to N (the line rule rejects them) and not the
        genuine form; LLL at the weight the held-out digits point to finds it (δ −0.66)."""
        src = _f4((-4, -8, -8, 2, -10, -2, -6), (0, -5, -9, 2, -10, 0, -4))
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(1000,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(F7590)
        assert r.delta == pytest.approx(-0.66, abs=0.01)

    @pytest.mark.timeout(900)
    def test_one_fixed_representative(self):
        """4F3(1) shard 1838, ζ(3) (user 2026-11-26: one fixed representative): two trajectories returned different but
        equivalent p, q; reduced along the dependences they give one form for the shard."""
        from ramanujantools.cmf import pFq as rt_pFq
        for direction in ((4, 6, -3, -6, 3, 1, -1), (4, 7, -3, -6, 3, 1, -1)):
            src = source_for((2, 2, -3, -4, 1, 1, -1), direction, cmf=rt_pFq(4, 3, 1))
            r = pl.identify(src, sp.zeta(3), pl.IdentifySettings())
            assert r.reason == pl.Reason.IDENTIFIED, direction
            assert _canon(r.form) == _canon(((1156, -2865, 913), (960, -2384, 760))), direction

    def test_dependence_levels_and_digits(self):
        """Inexact dependences: distinct digit levels ascending (within ``gap`` merged), the largest as the column's
        dependence digits; exact dependences (d·v = 0) hold no level and count 0."""
        from dreamer.utils.identification.scoring import IntegerColumn
        ic = IntegerColumn.from_rationals([sp.Integer(1), sp.Rational(1, 3) + sp.Rational(1, 10 ** 500),
                                           sp.Rational(1, 7) + sp.Rational(1, 10 ** 2000),
                                           sp.Rational(1, 11) + sp.Rational(1, 10 ** 2010), sp.Integer(0)])
        levels = pl.dependence_levels(ic, [(1, -3, 0, 0, 0), (1, 0, -7, 0, 0), (1, 0, 0, -11, 0), (0, 0, 0, 0, 1)], 30)
        assert len(levels) == 2                     # 2000 and 2010 digits merge (gap 30)
        assert levels[0] == pytest.approx(500 - math.log10(3), abs=1)
        assert levels[1] == pytest.approx(2000 - math.log10(7), abs=1)
        assert pl.dependence_levels(ic, [(0, 0, 0, 0, 1)], 30) == []
        ic = IntegerColumn.from_rationals([sp.Integer(1), sp.Rational(1, 3) + sp.Rational(1, 10 ** 500), sp.Integer(0)])
        assert pl.dependence_digits(ic, [(1, -3, 0)]) == pytest.approx(500 - math.log10(3), abs=1)
        assert pl.dependence_digits(ic, [(0, 0, 1)]) == 0
        assert pl.dependence_digits(ic, []) == 0


F7590 = ((192, -72, -296, 44), (-768, 666, -552, 69))


class TestDerivedSchedule:
    """R43 (user 2026-11-30/12-01): the LLL weights are derived from the column and the forms, not hard coded.  One
    reduction at weight w returns a form with D digits and coefficients 10^h only for w ∈ (D_slow + O(h), n/(n−1)·D)
    (``context/investigations/identify_lll/weights/``)."""

    @pytest.fixture(scope="class")
    def cols(self):
        c = source_for(START_A, DIR_A)([900, 1000])
        return pl.IntegerColumn.from_rationals(c[900]), pl.IntegerColumn.from_rationals(c[1000])

    def test_schedule_from_column_levels_and_dependences(self, cols):
        """First weight = the column's own digits; one rung per eigen level at its digits (not 0.9ℓ or midpoints); a
        rung at every dependence level + margin; step bound one per level."""
        shallow, ic = cols
        s = pl.IdentifySettings()
        weights, _ = pl.schedule(ic, shallow, [], [], s)
        assert weights[0] == pl.walk_correct_digits(shallow, ic)
        weights, _ = pl.schedule(ic, shallow, [], [500.4, 1200.7], s)
        assert 500 in weights and 1200 in weights
        assert int(0.9 * 1200.7) not in weights and int((500.4 + 1200.7) / 2) not in weights
        deps = pl._dependences(ic, shallow, s)
        levels = pl.dependence_levels(ic, deps, s.digit_margin)
        assert levels
        weights, _ = pl.schedule(ic, shallow, deps, [], s)
        assert all(int(lv + s.digit_margin) in weights for lv in levels)
        assert pl.schedule(ic, shallow, deps, [500.4, 1200.7], s)[1] == 2 + len(levels) + 1
        assert pl.schedule(ic, shallow, deps, [], s)[1] == ic.k + len(levels) + 1

    def test_window_step_at_digits_plus_the_derived_margin(self, cols, monkeypatch):
        """The next faster form starts ≈ h + h_r above the found form's digits: the window asks exactly that weight."""
        _, ic = cols
        s = pl.IdentifySettings()
        (p, q) = WEAK_A
        h = 0.5 * math.log10(sum(x * x for x in list(p) + list(q)))
        hr = h - (math.log10(abs(ic.dot(q))) - math.log10(ic.amax))
        assert pl.step_margin(ic, ((q, (p,))), s) == pytest.approx(h + max(hr, 0.0) + s.digit_margin, abs=1e-6)
        search = pl._Search(ic, pl._members(sp.log(2)), [], s)
        best = search.accept((WEAK_A[1], (WEAK_A[0],)), 2000)
        asked = []
        monkeypatch.setattr(pl._Search, "lll", lambda self, w: asked.append(w) or [])
        search.window(best)
        assert asked == [int(best.digits) + math.ceil(pl.step_margin(ic, best.joint, s))]

    def test_accept_cap_is_10_to_the_p_built_once(self, cols, monkeypatch):
        """Review 2026-12-24, finding 4: ``accept`` passes H_cap = 10^P (P = digits + 100) without building the
        number again for every candidate (1.3 ms at P = 50 000), and the candidate is unchanged."""
        _, ic = cols
        s = pl.IdentifySettings()
        joint = (WEAK_A[1], (WEAK_A[0],))
        cold = pl._Search(ic, pl._members(sp.log(2)), [], s).accept(joint, 2000)
        caps, real = [], pl.sg.required_excess
        monkeypatch.setattr(pl.sg, "required_excess",
                            lambda *a, height_cap=None, **k: caps.append(height_cap) or real(*a, height_cap=height_cap,
                                                                                            **k))
        got = [pl._Search(ic, pl._members(sp.log(2)), [], s).accept(joint, 2000) for _ in range(2)]
        assert len(caps) == 2 and caps[0] == 10 ** (max(int(cold.digits), 0) + 100)
        assert caps[0] is caps[1]
        for c in got:
            assert (c.joint, c.digits, c.excess, c.member_digits) == (cold.joint, cold.digits, cold.excess,
                                                                      cold.member_digits)

    def test_identify_runs_the_schedule(self, src_a, monkeypatch):
        """``identify`` runs the derived weights first, in ascending order."""
        s = pl.IdentifySettings()
        asked, real = [], pl._Search.lll
        monkeypatch.setattr(pl._Search, "lll", lambda self, w: asked.append(w) or real(self, w))
        r = pl.identify(src_a, sp.log(2), s)
        assert r.reason == pl.Reason.IDENTIFIED
        c = src_a([900, 1000])
        shallow, ic = pl.IntegerColumn.from_rationals(c[900]), pl.IntegerColumn.from_rationals(c[1000])
        weights, _ = pl.schedule(ic, shallow, pl._dependences(ic, shallow, s), [], s)
        assert asked[:len(weights)] == sorted(weights)


# 4F3(½) trajectories of the multi-level CMF test set (``context/investigations/identify_lll/lirec_modes/ml_tasks.jsonl``),
# walk type 1, target log 2: (start, direction) as (x0..x3, y0..y2).
SHARD_690_0 = ((-3, 1, 4, -3, -1, -5, 3), (-1, 0, 5, -4, -1, -4, 5))
SHARD_1380_0 = ((2, 4, -1, -4, -5, 1, -2), (4, 2, 0, -7, -7, 1, -4))


def _cols_4f3(start, direction, depths):
    c = _f4(start, direction)(list(depths))
    return [pl.IntegerColumn.from_rationals(c[d]) for d in depths]


@pytest.fixture(scope="module")
def cols_690():
    """Shard 690 #0 columns at 0.9N and N = 1000."""
    return _cols_4f3(*SHARD_690_0, (900, 1000))


class TestDependenceFinder:
    """The column-dependence finder (R43 rest, R44 (a)+(c), (h); user 2026-12-03: "We want the algorithm to be
    stable").  A dependence holds ≈ ℓ·n + b digits at EVERY depth; weights growing by k/(k−1) up to log10 max|a| meet
    every window (``context/investigations/identify_lll/weights/README.md`` §6, §9)."""

    def test_weights_grow_by_k_over_k_minus_1_and_stop_above_the_top_eigen_level(self, cols_690):
        """Geometric ratio k/(k−1) up to just past log10 max|a|; with exact eigen levels the ladder is the same list
        cut just above the top level + margin (a walk dependence holds at most the top level's digits)."""
        _, ic = cols_690
        s = pl.IdentifySettings()
        ws = pl.dependence_weights(ic, s)
        r = ic.k / (ic.k - 1)
        assert ws[0] == int(s.digit_margin)
        assert all(b / a <= r * (1 + 1e-9) + 1 / a for a, b in zip(ws, ws[1:]))      # int() rounding only
        top = math.log10(ic.amax)
        assert ws[-1] > top and ws[-2] <= top
        capped = pl.dependence_weights(ic, s, top_level=2709.3)
        assert capped == [w for w in ws if w <= capped[-1]]
        assert capped[-1] > 2709.3 + s.digit_margin >= capped[-2]
        assert pl.dependence_weights(ic, s, top_level=10 ** 9) == ws

    @pytest.mark.timeout(300)
    def test_level_above_a_weak_one_is_found(self):
        """4F3(½) shard 1380 #0 at 1000: dependences hold 299 digits and one ≈ 4155 (an eigen level); the fixed finder
        stepped up only from a ≥ 300-digit dependence and never saw the 4155 level."""
        shallow, ic = _cols_4f3(*SHARD_1380_0, (900, 1000))
        deps = pl._dependences(ic, shallow, pl.IdentifySettings())
        assert any(abs(lv - 4155) < 20 for lv in pl.dependence_levels(ic, deps, 10))

    @pytest.mark.timeout(300)
    def test_exact_relation_of_one_depth_is_not_a_dependence(self, cols_690, monkeypatch):
        """Shard 690 #0: above the column's size LLL returns EXACT relations d·a = 0 (10^1227 coefficients) that hold
        nothing at 0.9N; counted as dependences, the rank safeguard rejected every form (11 trajectories lost)."""
        from dreamer.utils.identification import lattice as lt
        shallow, ic = cols_690
        exact, w = [], math.log10(ic.amax)
        for _ in range(4):
            exact = [d for d in lt.column_relations(ic, int(w)) if ic.dot(d) == 0 and max(map(abs, d)) > 10 ** 10]
            if exact:
                break
            w *= ic.k / (ic.k - 1)
        assert exact, "the lattice returns the column's own exact relations above its size"
        d = exact[0]
        assert shallow.dot(d) != 0
        real = lt.column_relations
        monkeypatch.setattr(lt, "column_relations", lambda column, weight: [d] + real(column, weight))
        assert d not in pl._dependences(ic, shallow, pl.IdentifySettings())

    def test_dependence_criterion(self):
        """Significant at 0.9N too and more at N — not a line through the origin (a faster-than-geometric separation,
        Gompertz off-plane, is genuine); a vanishing entry (d = e_i) stays an exact dependence."""
        s = pl.IdentifySettings()
        big = 10 ** 1000
        ic = pl.IntegerColumn.from_rationals([sp.Integer(big), sp.Integer(3 * big + big // 10 ** 300), sp.Integer(7)])
        faster = pl.IntegerColumn.from_rationals([sp.Integer(big), sp.Integer(3 * big + big // 10 ** 200), sp.Integer(7)])
        nothing = pl.IntegerColumn.from_rationals([sp.Integer(big), sp.Integer(big // 7 + 12345), sp.Integer(7)])
        shrinking = pl.IntegerColumn.from_rationals([sp.Integer(big), sp.Integer(3 * big + big // 10 ** 400), sp.Integer(7)])
        d = (3, -1, 0)
        assert pl.is_column_dependence(ic, faster, d, s)
        assert not pl.is_column_dependence(ic, nothing, d, s)
        assert not pl.is_column_dependence(ic, shrinking, d, s)
        a = [sp.Integer(10 ** 500 + 7), sp.Integer(0), sp.Integer(3 * 10 ** 499 + 11)]
        b = [sp.Integer(10 ** 450 + 3), sp.Integer(0), sp.Integer(3 * 10 ** 449 + 1)]
        ic, shallow = pl.IntegerColumn.from_rationals(a), pl.IntegerColumn.from_rationals(b)
        assert pl.is_column_dependence(ic, shallow, (0, 1, 0), s)
        assert (0, 1, 0) in pl._dependences(ic, shallow, s)

    def test_random_columns_have_no_dependences(self):
        """Unrelated integer columns at N and 0.9N: no relation the lattice returns is accepted (no false dependence)."""
        import random
        rng = random.Random(7)
        s = pl.IdentifySettings()
        for k in (3, 6):
            ic = pl.IntegerColumn.from_rationals([sp.Integer(rng.getrandbits(3000)) for _ in range(k)])
            shallow = pl.IntegerColumn.from_rationals([sp.Integer(rng.getrandbits(2700)) for _ in range(k)])
            assert pl._dependences(ic, shallow, s) == []

    @pytest.mark.timeout(300)
    def test_warm_ladder_returns_the_cold_ladders_relations(self, cols_690):
        """R44 (h): the warm-started ladder accepts every relation the cold one (one reduction per weight) accepts."""
        from dreamer.utils.identification import lattice as lt
        shallow, ic = cols_690
        s = pl.IdentifySettings()
        ws = pl.dependence_weights(ic, s)
        cold = []
        for w in ws:
            for d in lt.column_relations(ic, w):
                if d not in cold and pl.is_column_dependence(ic, shallow, d, s, weight=w):
                    cold.append(d)
        warm = []
        for w, rels in lt.column_relations_ladder(ic, ws):
            for d in rels:
                if d not in warm and pl.is_column_dependence(ic, shallow, d, s, weight=w):
                    warm.append(d)
        assert sorted(warm) == sorted(cold)
        assert sorted(pl._dependences(ic, shallow, s)) == sorted(cold)

    @pytest.mark.timeout(300)
    def test_shard_690_identifies_with_every_dependence_found(self):
        """The trajectory the exact relations broke: identified with the multi-level set's form, δ −0.829."""
        r = pl.identify(_f4(*SHARD_690_0), sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(((2, -3, -3, 1), (-4, 2, -1, 1)))
        assert r.delta == pytest.approx(-0.8292, abs=1e-3)


class TestCanonicalRepresentative:
    """R44 (d): forms differing by EXACT column dependences have the same ratio at every depth, so the reported member
    must depend on the class only: p and q each reduced to the smallest-norm coset member (exact CVP, ties broken
    lexicographically).  Before, the member depended on the candidate pool and the digit margin (z3-apery)."""

    def test_canonical_mod_is_a_class_invariant(self):
        """Every coset member maps to one vector (rank 1 and rank 2 lattices, no longer than the input); ties break
        the same way from both sides; no dependences leave the vector unchanged."""
        d = (0, 1, 12)
        for x in ((351, 444, -38), (292, 369, -36)):
            outs = {tuple(pl.canonical_mod([xi + t * di for xi, di in zip(x, d)], [d])) for t in range(-9, 10)}
            assert outs == {x}
        assert pl.canonical_mod([5, 1, 3], [(0, 2, 0)]) == pl.canonical_mod([5, -1, 3], [(0, 2, 0)]) == [5, -1, 3]
        basis = [(1, 0, 0, 5), (0, 1, 0, 7)]
        x = [2, 3, 1, 0]
        ref = pl.canonical_mod(x, basis)
        for a in range(-3, 4):
            for b in range(-3, 4):
                assert pl.canonical_mod([xi + a * u + b * v for xi, u, v in zip(x, *basis)], basis) == ref
        assert sum(t * t for t in ref) <= sum(t * t for t in x)
        assert pl.canonical_mod([4, -1, 7], []) == [4, -1, 7]

    @pytest.mark.timeout(600)
    def test_apery_form_does_not_depend_on_the_margin(self, monkeypatch):
        """The paper benchmark's ζ(3) Apéry row (4F3(1), walk type 2): the same form (351,444,−38)/(292,369,−36) at
        digit margins 2.5 and 40 (p moved by 7·d and q by 10·d between margins before)."""
        from ramanujantools import Position
        from ramanujantools.cmf import pFq as rt_pFq
        from dreamer.configs import config
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
        cmf = rt_pFq(4, 3, 1)
        keys = list(cmf.matrices.keys())
        for margin in (2.5, 40.0):
            monkeypatch.setattr(config.identification, "DIGIT_MARGIN", margin)
            h = TrajectoryAttributesHandler.from_cmf(cmf, Position(dict(zip(keys, (-1, -1, 1, 1, 0, 0, 0)))),
                                                     Position(dict(zip(keys, (-2, -2, 3, 3, 1, 1, 1)))),
                                                     constant=sp.zeta(3), walk_type=2)
            r = h._identification()
            assert r.reason == pl.Reason.IDENTIFIED, margin
            assert _canon(r.form) == _canon(((351, 444, -38), (292, 369, -36))), margin


class TestCertifiedCacheStart:
    """R2 (hh), R2 (jj): a search starting from a shard-cached form F skips the LLL ladder ONLY when F is certified at
    the top exact eigen level (its digits/step at 1.25N nearest the top level, and the top level resolved at N); the
    stored numbers do not depend on which path scored the form.
    ``context/investigations/identify_lll/shard_replay/certified_p4.md``."""

    @staticmethod
    def _ladder_calls(monkeypatch):
        calls, real = [], pl._Search.ladder
        monkeypatch.setattr(pl._Search, "ladder", lambda self, *a, **k: calls.append(a) or real(self, *a, **k))
        return calls

    def test_certified_top_level_form_skips_the_ladder_with_identical_numbers(self, src_a, monkeypatch):
        """Cached strong form + eigen data: no weight ladder — only the eigen rungs, which the best-δ choice across
        levels needs (R106 A) — fewer lattices, and digits/line deficit/excess/δ identical to the cold search
        (sequential and concurrent shard searches wrote different rows before)."""
        info = _eigen_info(START_A, DIR_A)
        cold = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), eigen=info)
        calls = self._ladder_calls(monkeypatch)
        warm = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), cached_forms=[STRONG_A], eigen=info)
        rungs = [int(lv) for lv in info.levels(pl.IdentifySettings().depth_ladder[0])]
        assert calls == [(rungs,)]
        assert warm.reason == cold.reason == pl.Reason.IDENTIFIED
        assert _canon(warm.form) == _canon(cold.form)
        assert warm.lattices < cold.lattices
        for name in ("digits_fit", "digits_delta", "line_deficit", "excess", "delta"):
            assert getattr(warm, name) == getattr(cold, name), name

    def test_uncertified_cache_runs_the_full_search(self, src_a, monkeypatch):
        """A lower-level cached form (upgraded to the strong form), no eigen data, or an unresolved top level (two
        levels 0.001 digit/step apart): the full ladder runs."""
        info = _eigen_info(START_A, DIR_A)
        top = info.unit_levels[-1]
        close = pl.EigenInfo(top_tie=False, unit_levels=(top - 0.001, top))
        for cached, eig in (([WEAK_A], info), ([STRONG_A], None), ([STRONG_A], close)):
            calls = self._ladder_calls(monkeypatch)
            r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), cached_forms=cached, eigen=eig)
            assert calls
            assert _canon(r.form) == _canon(STRONG_A)
