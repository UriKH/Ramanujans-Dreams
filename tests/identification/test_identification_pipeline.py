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


def _canon(form):
    p, q = (tuple(int(x) for x in f) for f in form)
    s = 1 if next(x for x in p + q if x) > 0 else -1
    return tuple(s * x for x in p), tuple(s * x for x in q)


class TestIdentifies:
    def test_strong_form_and_delta_at_held_out_depth(self, src_a):
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(STRONG_A)
        assert r.fit_depth == 1000 and r.delta_depth == 1250
        assert r.digits_fit >= 1000 and r.digits_delta > r.digits_fit
        assert r.excess > 1000
        assert r.delta == pytest.approx(-0.2252, abs=3e-3)   # δ of the strong form (≈ stable with depth)

    def test_never_returns_the_weak_form(self, src_a):
        """The weak form (535 digits, from the column near-dependence) is below the 1000-digit requirement."""
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings())
        assert _canon(r.form) != _canon(WEAK_A)


class TestEarlyStops:
    def test_wrong_constant_has_no_form(self, src_a):
        r = pl.identify(src_a, sp.log(3), pl.IdentifySettings())
        assert r.reason == pl.Reason.NO_FORM and r.form is None and r.delta is None

    def test_no_form_does_not_walk_deeper(self):
        src = source_for(START_A, DIR_A)
        pl.identify(src, sp.log(3), pl.IdentifySettings())
        assert max(src.calls) <= 1000

    def test_rational_target_is_refused(self, src_a):
        r = pl.identify(src_a, sp.Rational(1, 3), pl.IdentifySettings())
        assert r.reason == pl.Reason.RATIONAL_TARGET and r.form is None

    def test_non_converging_column(self):
        """A column that rotates (period 2) is never identified: convergence is judged on each candidate's ratio."""
        def source(depths):
            return {d: [sp.Integer(1), sp.Integer(1 if d % 2 else -1), sp.Rational(1, 3)] for d in depths}
        r = pl.identify(source, sp.log(2), pl.IdentifySettings())
        assert r.form is None and r.reason in (pl.Reason.NOT_CONVERGING, pl.Reason.NO_FORM)

    def test_form_ratio_with_period_two_does_not_converge(self):
        """N−1 next to N catches an exact period: the ratio of an oscillating column alternates."""
        cols = {d: [sp.Integer(1), sp.Rational(1 if d % 2 else -1, 7)] for d in (900, 950, 999, 1000)}
        assert not pl.form_converges(cols, ((0, 1), (1, 0)), sp.Rational(1, 10 ** 10))
        steady = {d: [sp.Integer(1), sp.Rational(1, 7) + sp.Rational(1, 10 ** (20 + d))] for d in cols}
        assert pl.form_converges(steady, ((0, 1), (1, 0)), sp.Rational(1, 10 ** 10))

    def test_frozen_column(self):
        def source(depths):
            return {d: [sp.Integer(1), sp.Rational(51, 110), sp.Rational(-1, 10)] for d in depths}
        r = pl.identify(source, sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.FROZEN_WALK

    def test_walk_failure(self):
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
        """Too few digits even at the deepest rung: unidentified, no p/q/δ, reason stored."""
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(required_digits=10 ** 5, depth_ladder=(1000,)))
        assert r.reason == pl.Reason.LOW_PRECISION
        assert r.form is None and r.delta is None
        assert r.best_digits == pytest.approx(1814, abs=5)    # reported so the user can change the configuration


class TestShardCache:
    def test_cached_weak_form_is_upgraded_with_one_step(self, src_a):
        """P4: start from the best cached form; one window-LLL step above it finds the strong form."""
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), cached_forms=[WEAK_A])
        assert _canon(r.form) == _canon(STRONG_A)
        # column dependence + one window step (+ at most one more step) + the level's own-digits LLL call (level choice)
        assert r.lattices <= 4

    def test_cached_strong_form_is_kept(self, src_a):
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), cached_forms=[WEAK_A, STRONG_A])
        assert _canon(r.form) == _canon(STRONG_A) and r.from_cache

    def test_cache_does_not_change_the_result(self, src_a):
        cold = pl.identify(src_a, sp.log(2), pl.IdentifySettings())
        warm = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), cached_forms=[WEAK_A])
        assert _canon(cold.form) == _canon(warm.form) and cold.delta == pytest.approx(warm.delta, abs=1e-12)


class TestChecks:
    def test_rational_limit_form_is_rejected(self):
        """rank[p; q; D] = rank D + 1: the form's ratio is a rational number on the limit (here 1/3 exactly)."""
        D = [(17, -10, 1)]
        assert pl.is_rational_limit_form(((1, 0, 0), (3, 0, 0)), D)
        assert not pl.is_rational_limit_form(STRONG_A, D)

    def test_zero_over_zero_form_is_kept(self):
        """p, q ∈ span D (extra rank 0) is NOT rejected: such forms can carry the constant (3F2 row 27)."""
        D = [(1, 0, -2), (0, 1, 5)]
        p = (2, 3, 11)      # 2·d1 + 3·d2
        q = (1, -1, -7)     # d1 − d2
        assert not pl.is_rational_limit_form((p, q), D)


class TestTunedForms:
    """Run-spec row #24 as a walk-type-1 ray (3F2(4), start (1,1,½,1,1), direction (1,1,0,0,0), L(2,χ₋₃) as its 3F2
    series): the column has a dependence 2 + 3·c1 → 0, so coefficients along it are free and the window search reaches
    a form tuned to the fit depth (97-digit coefficients, 1243 digits at 1000 but 860 at 900 and 1194 at 1250; it passes
    significance).  The choice among candidates must be made on the held-out depth the coefficients never saw."""

    L2CHI = sp.Rational(4, 3) / sp.sqrt(3) * sp.hyper(
        (sp.Rational(1, 2),) * 3, (sp.Rational(3, 2),) * 2, sp.Rational(1, 4))

    def test_tuned_form_is_not_chosen_and_the_trajectory_still_identifies(self):
        from ramanujantools.cmf import pFq as rt_pFq
        src = source_for((1, 1, sp.Rational(1, 2), 1, 1), (1, 1, 0, 0, 0), cmf=rt_pFq(3, 2, 4))
        r = pl.identify(src, self.L2CHI, pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.digits_delta > r.digits_fit >= 1000             # gains on the held-out column
        assert max(abs(int(c)) for c in r.form[0] + r.form[1]) < 10 ** 50

    def test_ranking_by_digits_picks_a_tuned_form(self):
        """Documents why ``ranking="excess"`` is the default: by fit digits, a tuned member (large coefficients) wins
        and the δ is worse."""
        from ramanujantools.cmf import pFq as rt_pFq
        src = source_for((1, 1, sp.Rational(1, 2), 1, 1), (1, 1, 0, 0, 0), cmf=rt_pFq(3, 2, 4))
        by_digits = pl.identify(src, self.L2CHI, pl.IdentifySettings(ranking="digits"))
        by_excess = pl.identify(src, self.L2CHI, pl.IdentifySettings())
        # 10^33.9 since the ladder runs every weight (was > 10^50); the excess pick has H ≈ 3
        assert max(abs(int(c)) for c in by_digits.form[0] + by_digits.form[1]) > 10 ** 20
        assert by_excess.delta > by_digits.delta

    def test_unknown_ranking_raises(self, src_a):
        with pytest.raises(ValueError):
            pl.identify(src_a, sp.log(2), pl.IdentifySettings(ranking="bogus"))


class TestValidationFindings:
    """Regressions from the validation on the stored trajectories
    (``context/investigations/identify_lll/pipeline_validation/README.md``), 3F2(½)/log 2, walk type 1."""

    SHARD6 = (1, -3, 1, -1, 3)
    SHARD7 = (-3, 1, -3, -1, 3)
    GENUINE7 = ((135, 188, -121), (198, 276, -174))

    @pytest.mark.timeout(120)
    def test_meaningless_cached_form_does_not_crash(self):
        """Row 27's form is 0/0 on row 26 (p, q both in the column's dependence span): it holds −41 digits but the
        lattice-scale excess was large, so the window step ran LLL at a negative weight (OverflowError / hang)."""
        src = source_for(self.SHARD6, (1, -7, 0, -4, 6))
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(), cached_forms=[((9, -1, -4), (15, -6, -3))])
        assert r.reason in set(pl.Reason)

    def test_held_out_failure_does_not_stop_the_ladder(self):
        """Big-shard row 147: the genuine form holds 807 digits at 1000; the trajectory must still identify (deeper)
        with the genuine form instead of stopping on tuned forms that fail the held-out check."""
        r = pl.identify(source_for(self.SHARD7, (-2, 1, 0, 0, 3)), sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED and _canon(r.form) == _canon(self.GENUINE7)

    @pytest.mark.parametrize("start, direction", [
        ((-3, 1, -3, -1, 3), (-3, 3, -2, -2, 3)),       # big-shard row 86 (form 1134 digits at 1000)
        ((1, -3, 1, -1, 3), (1, -7, 3, -4, 6)),         # 3F2 row 28 (2468 digits)
    ])
    def test_convergence_is_judged_on_the_form(self, start, direction):
        """The column's direction can converge polynomially or rotate while the form's ratio converges: such
        trajectories must not be rejected before identification."""
        r = pl.identify(source_for(start, direction), sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED

    def test_slow_trajectory_is_low_precision_not_no_form(self):
        """Gompertz G^{0,2}_{2,1}(1), start (1,1,0), direction (1,1,0): its form holds ≈ 54 digits at 1000 (below the
        old lowest LLL weight 100) — the reason must say "low precision", so the user knows a form exists."""
        from ramanujantools.cmf.meijer_g import MeijerG
        src = source_for((1, 1, 0), (1, 1, 0), cmf=MeijerG(0, 2, 2, 1, 1))
        r = pl.identify(src, -sp.E * sp.Ei(-1), pl.IdentifySettings())
        assert r.reason == pl.Reason.LOW_PRECISION and r.best_digits is not None and r.best_digits > 40


class TestEigenLevels:
    """pFq only (user: eigenvalues only where a specialised fast function exists): the exact Poincaré polynomial gives
    an exact tie test and the digit levels N·log10|λ1/λk| (``identification.eigen``)."""

    @staticmethod
    def _info(start, direction, cmf=None):
        from ramanujantools.cmf import pFq as rt_pFq
        from dreamer.utils.identification import eigen
        cmf = cmf or rt_pFq(3, 2, sp.Rational(1, 2))
        P = eigen.poincare_polynomial(cmf, start, direction, 1)
        return pl.EigenInfo(top_tie=eigen.top_tie(P), unit_levels=tuple(eigen.digit_levels(P, 1)))

    def test_exact_tie_stops_before_any_lll(self, src_a):
        """A tie with no root below the top modulus (no lower level): no form converges geometrically — stop, reported
        as sub-exponential convergence (R55: such walks may converge, e.g. like e^{−c√n}, but δ_N → −1)."""
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), eigen=pl.EigenInfo(top_tie=True, unit_levels=()))
        assert r.reason == pl.Reason.SUBEXPONENTIAL and r.lattices == 0

    def test_tie_with_a_lower_level_does_not_stop(self, src_a):
        """A tie on the top modulus with roots below it: a form can cancel the top components and converge at the
        next level (user 2026-11-28, "Let's reconsider the tie test") — the search runs."""
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(),
                        eigen=pl.EigenInfo(top_tie=True, unit_levels=(1.8,)))
        assert r.lattices > 0

    @pytest.mark.timeout(1500)
    def test_paper_8f7_zeta5_trajectory(self):
        """8F7(1), ζ(5), the user's trajectory from a paper: start (8,3,3,3,3,3,3,3; 6,…,6), direction
        (3,1,1,1,1,1,1,1; 2,…,2), walk type 1.  Its top eigenvalue 0.9757… is a DOUBLE root, with lower roots
        (0.000139…): the tie test stopped it before any LLL call, although the walk converges (known δ −0.221; LLL
        finds −0.219 at depth 1250)."""
        from ramanujantools.cmf import pFq as rt_pFq
        cmf = rt_pFq(8, 7, 1)
        start, direction = (8, 3, 3, 3, 3, 3, 3, 3, 6, 6, 6, 6, 6, 6, 6), (3, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2)
        info = self._info(start, direction, cmf=cmf)
        assert info.top_tie and info.unit_levels
        r = pl.identify(source_for(start, direction, cmf=cmf), sp.zeta(5), pl.IdentifySettings(depth_ladder=(1000,)),
                        eigen=info)
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.delta == pytest.approx(-0.221, abs=0.005)

    def test_early_stop_at_the_top_level(self, src_a, monkeypatch):
        """Case A: the top level 1806 at depth 1000 predicts the strong form (1814): once it is reached the window
        search stops — no LLL weight above the schedule's (R43: with the derived schedule eigen data no longer saves a
        reduction against the cold run, whose schedule is already minimal; the stop itself is what is tested), same
        form and δ."""
        info = self._info(START_A, DIR_A)
        cold = pl.identify(src_a, sp.log(2), pl.IdentifySettings())
        asked, real = [], pl._Search.lll
        monkeypatch.setattr(pl._Search, "lll", lambda self, w: asked.append(w) or real(self, w))
        fast = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), eigen=info)
        assert _canon(fast.form) == _canon(cold.form) and fast.delta == pytest.approx(cold.delta, abs=1e-12)
        c = src_a([900, 1000])
        shallow, ic = pl.IntegerColumn.from_rationals(c[900]), pl.IntegerColumn.from_rationals(c[1000])
        s = pl.IdentifySettings()
        weights, _ = pl.schedule(ic, shallow, pl._dependences(ic, shallow, s), info.levels(1000), s)
        assert fast.fit_depth == 1000 and max(asked) <= max(weights)

    def test_eigen_rungs_find_a_form_beyond_the_ladder(self):
        """3F2(½) row 128 (start (1,−3,1,−1,−4), direction (0,−2,2,−2,−7)): levels 2672 / 3889 at depth 1000; its form
        holds ≈ 2679 digits (lower level), beyond the ladder's 1000 — found only by a step at 0.9 × that level."""
        start, direction = (1, -3, 1, -1, -4), (0, -2, 2, -2, -7)
        src = source_for(start, direction)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(), eigen=self._info(start, direction))
        assert r.reason == pl.Reason.IDENTIFIED and r.digits_fit > 2000


    @pytest.mark.timeout(900)
    def test_exact_levels_separate_close_rates(self):
        """4F3(½) shard 4140 #1: exact levels 3.0363 and 3.0622 digits/step.  Over N → 1.25N at N = 1000 the two forms
        differ by ≈ 8 digits — inside the 10-digit margin, so the smaller (10^7.7, the slower level) won at N and the
        faster (10^12.4) at 2N and 4N.  With the exact levels each candidate is assigned to its nearest level (digits
        per step at 1.25N): the faster level wins at every depth."""
        from ramanujantools.cmf import pFq as rt_pFq
        cmf = rt_pFq(4, 3, sp.Rational(1, 2))
        start, direction = (-10, -4, -10, -6, -2, -8, -2), (-2, -1, -2, 0, 0, -1, 0)
        fast = ((1748731950000, -1067616735330, 208744794392, -12402655733),
                (2522886912000, -1540245369600, 301155079680, -17893249920))
        src = source_for(start, direction, cmf=cmf)
        info = self._info(start, direction, cmf=cmf)
        for depth in (1000, 2000):
            r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(depth,)), eigen=info)
            assert r.reason == pl.Reason.IDENTIFIED, depth
            assert _canon(r.form) == _canon(fast), depth

    @pytest.mark.timeout(900)
    def test_rung_between_two_close_levels(self):
        """4F3(½) shard 4830 #2 at depth 118 (depth scan 2026-11-26): exact levels 10.1375 and 10.5907 digits/step,
        ≈ 1196 and 1250 digits.  The faster form (coefficients ≈ 10^13) is visible to LLL only at a weight between the
        two: below 1196 the slower forms (≈ 10^7.5) are shorter vectors, above 1250 it cannot be seen.  The rungs at
        0.9 × each level (1076, 1124) both sat below the lower one, so the slower level won at this depth only (the
        faster one at 94, 141 and deeper).  A rung between consecutive levels finds it."""
        from ramanujantools.cmf import pFq as rt_pFq
        cmf = rt_pFq(4, 3, sp.Rational(1, 2))
        start, direction = (-4, -10, -4, -8, -6, -2, 2), (-2, -8, 0, -8, -7, 0, 6)
        F13 = ((6715846148672, -5446381606878, 1419834539902, -110956929873),
               (9688917934080, -7857467735040, 2048388249600, -160077012480))
        src = source_for(start, direction, cmf=cmf)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(118,)),
                        eigen=self._info(start, direction, cmf=cmf))
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(F13)

    @pytest.mark.timeout(900)
    def test_smallest_member_of_a_level_by_combinations(self):
        """4F3(½) shard 4830 #0 at depths 129 and 172 (1.5, 2 × the depth of 1000 digits): one level holds three
        different forms (coefficients 10^7.49, 10^7.6, 10^7.71, equal δ ≈ −0.34); LLL returned the larger ones there and
        the 10^7.49 form elsewhere.  Small integer combinations of the level's members return the smallest."""
        from ramanujantools.cmf import pFq as rt_pFq
        cmf = rt_pFq(4, 3, sp.Rational(1, 2))
        start, direction = (-4, -10, -4, -8, -6, -2, 2), (-1, -8, -1, -8, -6, 0, 6)
        F = ((26294368, 11987522, -6388866, 589725), (-31178560, 30650550, -9427670, 809445))
        src = source_for(start, direction, cmf=cmf)
        info = self._info(start, direction, cmf=cmf)
        for depth in (129, 172):
            # the congruence-constrained calls off: they find a better-δ form here (δ ≈ −0.20, the common-factor
            # member) — this test is about the combinations step among the three equal members
            r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(depth,), required_digits=1000,
                                                                 modular_lcm_factors=()), eigen=info)
            assert r.reason == pl.Reason.IDENTIFIED, depth
            assert _canon(r.form) == _canon(F), depth

    @pytest.mark.timeout(900)
    def test_unresolved_faster_level_is_flagged(self):
        """3F2(½) shard 108 #1 at depth 1000: the next faster exact level is 0.0057 digits/step away (5.7 digits) — no
        LLL weight separates forms that close, so a faster form cannot be excluded.  User 2026-11-26: no deeper walk
        in production — identified at this depth with a note (lower assurance; verification runs walk deeper).  LIReC
        finds no form on this trajectory at all."""
        start, direction = (-1, 1, -1, -2, 3), (-2, 1, -2, -3, 1)
        src = source_for(start, direction)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(), eigen=self._info(start, direction))
        assert r.reason == pl.Reason.IDENTIFIED and r.fit_depth == 1000
        assert _canon(r.form) == _canon(((4, 29, 9), (5, 42, 13)))
        assert r.note is not None and "faster eigen level" in r.note

    @pytest.mark.timeout(900)
    def test_required_digits_send_close_levels_deeper(self):
        """4F3(½) shard 4140 #1 at depth 325: no form holds the required 1000 digits there (the faster form is not
        resolved from the slower level, 8 digits apart) — the digit requirement, not a level rule, sends it deeper; at
        650 the faster form (10^12.4) is found and the levels are resolved (no note)."""
        from ramanujantools.cmf import pFq as rt_pFq
        cmf = rt_pFq(4, 3, sp.Rational(1, 2))
        start, direction = (-10, -4, -10, -6, -2, -8, -2), (-2, -1, -2, 0, 0, -1, 0)
        fast = ((1748731950000, -1067616735330, 208744794392, -12402655733),
                (2522886912000, -1540245369600, 301155079680, -17893249920))
        src = source_for(start, direction, cmf=cmf)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(325, 650)),
                        eigen=self._info(start, direction, cmf=cmf))
        assert r.reason == pl.Reason.IDENTIFIED and r.fit_depth == 650
        assert _canon(r.form) == _canon(fast)
        assert r.note is None or "faster eigen level" not in r.note

    @pytest.mark.timeout(900)
    def test_common_factor_form_found_without_a_sibling(self):
        """4F3(½) shard 4140 #2 at N = 1000 (ledger R2 (z)): the best-δ form (coefficients 10^12.4, δ +0.15) has
        gcd(P, Q) = lcm(1..2N)·10^10.6; the plain search returns a same-level form with gcd 10^8.7 (δ −0.07) and only
        a sibling's form (shard cache / consolidation) brought the better one.  LLL with the congruences p·a ≡ q·a ≡ 0
        mod lcm(1..kN) at the top level returns it on the trajectory itself."""
        from ramanujantools.cmf import pFq as rt_pFq
        cmf = rt_pFq(4, 3, sp.Rational(1, 2))
        start, direction = (-10, -4, -10, -6, -2, -8, -2), (-2, -2, -2, -2, -1, -2, 0)
        better = ((1748731950000, -1067616735330, 208744794392, -12402655733),
                  (2522886912000, -1540245369600, 301155079680, -17893249920))
        src = source_for(start, direction, cmf=cmf)
        assert pl.IdentifySettings().modular_lcm_factors == ()      # off by default (user 2026-11-28: a heuristic)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(modular_lcm_factors=(1, 2)),
                        eigen=self._info(start, direction, cmf=cmf))
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(better)
        assert r.delta > 0.1

    @pytest.mark.timeout(900)
    def test_common_factor_form_on_a_second_shard(self):
        """4F3(½) shard 4830 #3 at N = 1000: plain search δ −0.282; with the congruence calls δ ≈ −0.080 (the form the
        sibling trajectories found)."""
        from ramanujantools.cmf import pFq as rt_pFq
        cmf = rt_pFq(4, 3, sp.Rational(1, 2))
        start, direction = (-4, -10, -4, -8, -6, -2, 2), (-2, -8, -1, -8, -7, 0, 6)
        src = source_for(start, direction, cmf=cmf)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(modular_lcm_factors=(1, 2)),
                        eigen=self._info(start, direction, cmf=cmf))
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.delta == pytest.approx(-0.080, abs=0.01)

def planted_scalar_source(L, surplus=0):
    """Columns v(d) = (1, √3, w) with (2, −1, 0)·v / (1, 2, 3)·v = L exactly, truncated to 2d + ``surplus`` digits: the
    planted form holds ≈ 2d + surplus digits at depth d — on a line through the origin when surplus = 0, and
    ``surplus`` digits above it otherwise (the signature of a form tuned to the fit depth)."""
    import mpmath as mp
    p, q = (2, -1, 0), (1, 2, 3)
    with mp.workdps(12000):
        l, s3 = mp.mpf(sp.N(L, 12000)), mp.sqrt(3)
        w = (l * (q[0] + q[1] * s3) - p[0] - p[1] * s3) / (p[2] - l * q[2])
        exact = [mp.mpf(1), s3, w]

    def source(depths):
        with mp.workdps(12000):
            return {d: [sp.Rational(int(mp.nint(x * 10 ** (2 * d + surplus))), 10 ** (2 * d + surplus)) for x in exact]
                    for d in depths}
    return source, (p, q)


class TestLineRule:
    """Held-out line rule (user 2026-11-26, R2 (h)): "the line should be from N to 1.25N".  A genuine form's digits
    grow along a line through the origin, so it holds about 1.25·D(N) digits at 1.25N; the deficit 1.25·D(N) −
    D(1.25N) is reported for every identification and a form whose deficit exceeds ``line_margin`` (10 digits,
    one-sided) is rejected.  Data (``context/investigations/identify_lll/line_rule/``): genuine forms miss ≤ 3.8 digits
    at any depth; forms tuned to N miss 24 and more; forms converging faster than linearly (1F1, e) hold MORE digits
    than the line (deficit down to −1087) and must pass — so the rule is one-sided and the margin fixed, not relative."""

    def test_deficit_of_a_line_is_zero(self):
        assert pl.line_deficit(2000.0, 2500.0, 1.25) == pytest.approx(0)

    def test_deficit_of_a_constant_offset(self):
        """digits = s·d + B: the deficit is 0.25·B."""
        assert pl.line_deficit(2000.0 + 300, 2500.0 + 300, 1.25) == pytest.approx(75)

    def test_genuine_form_reports_small_deficit(self, src_a):
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.line_deficit is not None and abs(r.line_deficit) < 5

    def test_planted_offset_is_measured_when_report_only(self):
        src, _ = planted_scalar_source(sp.log(2), surplus=300)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(line_margin=None))
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.line_deficit == pytest.approx(75, abs=5)

    def test_line_check_rejects_by_default(self):
        """User 2026-11-28 ("go ahead with the line check"): the check is necessary in production — the control set's
        3F2(½) shard 13 #2 chose a form with coefficients 10^471 tuned to N (350 digits missing at 1.25N) with the check
        off.  Default margin 10 digits."""
        assert pl.IdentifySettings().line_margin == 10
        src, _ = planted_scalar_source(sp.log(2), surplus=300)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings())
        assert r.reason != pl.Reason.IDENTIFIED and r.form is None

    @pytest.mark.timeout(600)
    def test_tuned_form_with_huge_coefficients_is_rejected(self):
        """3F2(½) shard 13 #2 (control set, 2026-11-28): with the check off, LLL chose a form with coefficients 10^471
        (δ −0.385) that misses 350 digits at 1.25N; the form found at 2N and 4N is (7,−21,3)/(14,−29,4) (δ −0.585)."""
        src = source_for((2, 2, 2, 1, 1), (3, 3, 3, 1, 3))
        r = pl.identify(src, sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(((7, -21, 3), (14, -29, 4)))

    @pytest.mark.timeout(1200)
    def test_margin_grows_with_the_coefficient_size(self):
        """6F5(1), target ζ(5), the user's trajectory (11,12,13,14,15,16,30,29,28,27,26) from (1,…,1;2,…,2) moved one
        step along it (the first step is singular), walk type 1 (user 2026-11-28): one form with coefficients 10^65.5
        at N = 500, 1000, 2000 (δ −0.168), whose digits fall a constant 13–15 short of the line at 1.25N — the
        constant offset of a genuine form grows with its coefficient size.  The 10-digit margin rejected it; the margin
        LINE_MARGIN + (δ-depth factor − 1)·log10 H (here 10 + 16.4) passes it, while the tuned forms stay rejected
        (3F2(½) shard 13 #2: H 10^471, deficit 350 > 128)."""
        from ramanujantools.cmf import pFq as rt_pFq
        start = tuple(a + b for a, b in zip((1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2), (11, 12, 13, 14, 15, 16, 30, 29, 28, 27, 26)))
        src = source_for(start, (11, 12, 13, 14, 15, 16, 30, 29, 28, 27, 26), cmf=rt_pFq(6, 5, 1))
        r = pl.identify(src, sp.zeta(5), pl.IdentifySettings(depth_ladder=(500,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert math.log10(max(abs(x) for f in r.form for x in f)) == pytest.approx(65.5, abs=0.1)
        assert r.delta == pytest.approx(-0.168, abs=0.002)

    def test_planted_offset_is_reported_with_the_check_off(self):
        src, _ = planted_scalar_source(sp.log(2), surplus=300)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(line_margin=None))
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.line_deficit == pytest.approx(75, abs=5)

    def test_planted_offset_is_rejected_with_a_margin(self):
        src, _ = planted_scalar_source(sp.log(2), surplus=300)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(line_margin=10))
        assert r.reason != pl.Reason.IDENTIFIED and r.form is None

    def test_no_offset_passes_by_default(self):
        src, _ = planted_scalar_source(sp.log(2), surplus=0)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED and abs(r.line_deficit) < 5

    @pytest.mark.timeout(300)
    def test_faster_than_linear_growth_passes(self):
        """1F1(1) shard 5 #0 (target e, CMF test): digits grow like d·log d, 240 digits MORE than the line at 1.25N."""
        from ramanujantools.cmf import pFq as rt_pFq
        src = source_for((-1, -2), (-1, -2), cmf=rt_pFq(1, 1, 1))
        r = pl.identify(src, sp.E, pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.line_deficit < -100


class TestCmfTestFindings:
    """Regressions from the CMF validation test (``context/investigations/identify_lll/cmf_test/``, 2026-11-25), walk
    type 1, target log 2."""

    @pytest.mark.timeout(300)
    def test_ladder_continues_past_a_weak_form(self):
        """4F3(½) shard 2070 #1: at weight 300 LLL accepts a weak form (389 digits, coefficients ≈ 10^4.9); the strong
        form (4527 digits at 1000, coefficients ≈ 10^6.9, δ ≈ −0.33) appears only at weight 1000.  The ladder must not
        stop at the first accepted form: a form below the required digits only sends the trajectory deeper (it was
        identified at depth 4000 with the weak form, δ −0.94)."""
        from ramanujantools.cmf import pFq as rt_pFq
        src = source_for((1, 4, -3, 4, -4, -1, 3), (0, 5, -1, 1, -5, -1, 1), cmf=rt_pFq(4, 3, sp.Rational(1, 2)))
        r = pl.identify(src, sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED and r.fit_depth == 1000
        assert r.digits_fit > 4000
        assert r.delta == pytest.approx(-0.333, abs=0.01)

    @pytest.mark.timeout(300)
    def test_weights_reach_past_the_column_dependences(self):
        """3F2(½) shard 27 #0: the column's dependences hold 1282 digits at depth 2000 — more than the highest ladder
        weight, so below them the lattice sees only the dependences and found "no form", although the form
        (961,−464,27)/(1380,−720,60) holds ≈ 5119 digits there.  The weights must start above the dependence digits."""
        src = source_for((1, -3, 1, -1, -4), (0, -1, 2, -1, -6))
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(2000,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(((961, -464, 27), (1380, -720, 60)))
        assert r.digits_fit > 5000

    @pytest.mark.timeout(600)
    def test_weights_reach_past_hidden_dependences(self):
        """4F3(½) shard 2070 #1 at depth 4000: the dependence search at weights 100/300 finds three small dependences
        (≈ 845 digits), but a combination of them (coefficients ≈ 10^2.8) holds 2396 digits and shows up only at weight
        ≥ 1000.  With the offset at 845 the ladder stopped on the weak form (1555 digits, H ≈ 10^4.9); the strong form
        (18074 digits, H ≈ 10^6.9, δ ≈ −0.33) is visible only above 2396.  The dependence search must step up like the
        form search."""
        from ramanujantools.cmf import pFq as rt_pFq
        src = source_for((1, 4, -3, 4, -4, -1, 3), (0, 5, -1, 1, -5, -1, 1), cmf=rt_pFq(4, 3, sp.Rational(1, 2)))
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(4000,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.digits_fit > 18000
        assert r.delta == pytest.approx(-0.333, abs=0.01)

    @pytest.mark.timeout(600)
    def test_window_starts_from_the_best_ranked_form(self):
        """4F3(½) shard 7590 #2 at depth 2000: the dependences hold 4390 digits, more than the genuine form
        (192,−72,−296,44)/(−768,666,−552,69) (3807 digits, δ ≈ −0.729).  Weights below them return a weaker family
        (H ≈ 10^1.8, 3383 digits, δ −0.797); weights above return dependence-tuned forms (H ≥ 10^337) with more digits
        but a lower excess.  Window steps started from the form with the most digits (a tuned one) and never searched
        just above the weaker form, where the genuine form appears; they must start from the best-ranked form."""
        from ramanujantools.cmf import pFq as rt_pFq
        src = source_for((-4, -8, -8, 2, -10, -2, -6), (0, -4, -9, 2, -10, 0, -4), cmf=rt_pFq(4, 3, sp.Rational(1, 2)))
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(2000,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(((192, -72, -296, 44), (-768, 666, -552, 69)))
        assert r.delta == pytest.approx(-0.7287, abs=2e-3)

    @pytest.mark.timeout(1200)
    def test_weights_above_every_dependence_level(self):
        """4F3(½) shard 3450 #4 at depth 5493 (depth scan, 2026-11-26): dependences hold ≈ 1162 digits and one,
        (264, −6, −74, −15), holds 6032; the form (492,3580,2161,347)/(936,5186,3054,485) holds 2986.  The weights jumped
        from 1000 (the 1162-digit dependences crowd the lattice) to 6032 + w (the form is invisible) and the search found
        "no form" — the trajectory was identified at shallower depths.  Weights must sit above EVERY dependence level
        (LLL at 1192 finds the form)."""
        from ramanujantools.cmf import pFq as rt_pFq
        src = source_for((2, 2, 10, 6, 8, 8, 4), (1, 1, 5, 2, 4, 2, 1), cmf=rt_pFq(4, 3, sp.Rational(1, 2)))
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(5493,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.digits_fit > 2900
        assert r.delta == pytest.approx(-0.825, abs=0.01)

    # ----- form choice independent of the fit depth (R2 (m), (n); depth scan + prototype 2026-11-26,
    # ``context/investigations/identify_lll/family/``).  The chosen p, q must be a property of the trajectory's
    # recurrence, not of the depth: the same at every fit depth once the form holds the required digits.

    @pytest.mark.timeout(900)
    def test_faster_level_wins_at_every_depth(self):
        """4F3(½) shard 4830 #1: the form with coefficients ≈ 10^13 gains ≈ 10.3 digits/step, three forms with ≈ 10^7.5
        only ≈ 10.0.  The excess ranking traded the rate for the coefficient size and chose a slower form at shallow
        depths (δ −0.33 instead of −0.04; "low precision" at 96).  The fastest convergence level must win at every
        depth."""
        from ramanujantools.cmf import pFq as rt_pFq
        F13 = ((6715846148672, -5446381606878, 1419834539902, -110956929873),
               (9688917934080, -7857467735040, 2048388249600, -160077012480))
        src = source_for((-4, -10, -4, -8, -6, -2, 2), (-2, -8, 0, -7, -7, 0, 7), cmf=rt_pFq(4, 3, sp.Rational(1, 2)))
        for depth in (96, 192, 1000):
            r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(depth,)))
            assert r.reason == pl.Reason.IDENTIFIED, depth
            assert _canon(r.form) == _canon(F13), depth
            assert r.delta == pytest.approx(-0.04, abs=0.02)

    @pytest.mark.timeout(900)
    def test_form_hidden_behind_tuned_forms_is_found(self):
        """4F3(½) shard 7590 #3: at most depths LLL returns forms with coefficients ≈ 10^11 tuned to N along a hidden
        dependence (≈ 26 digits more at N, exactly the genuine form's digits at 1.25N — the line rule rejects them);
        the genuine form (192,−72,−296,44)/(−768,666,−552,69) is not among the candidates.  LLL at the weight the
        held-out digits point to, D(1.25N)/1.25 − margin, finds it — at every depth."""
        from ramanujantools.cmf import pFq as rt_pFq
        F = ((192, -72, -296, 44), (-768, 666, -552, 69))
        src = source_for((-4, -8, -8, 2, -10, -2, -6), (0, -5, -9, 2, -10, 0, -4), cmf=rt_pFq(4, 3, sp.Rational(1, 2)))
        for depth in (752, 1000, 1504):
            r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(depth,)))
            assert r.reason == pl.Reason.IDENTIFIED, depth
            assert _canon(r.form) == _canon(F), depth
            assert r.delta == pytest.approx(-0.66, abs=0.01)

    @pytest.mark.timeout(600)
    def test_smallest_reduced_denominator_among_equivalent_forms(self):
        """3F2(½) shard 108 #1 (user's decision 2026-11-26: "pick one with better delta at 1.25N"): forms differing by
        the column dependence (−13, 0, 1) hold the same digits, but their integers p·v, q·v share very different common
        factors: δ −0.43 for q = (−21,42,15), +0.10 for q = (5,42,13)."""
        src = source_for((-1, 1, -1, -2, 3), (-2, 1, -2, -3, 1))
        r = pl.identify(src, sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(((4, 29, 9), (5, 42, 13)))
        assert r.delta > 0.05

    @pytest.mark.timeout(900)
    def test_one_fixed_representative(self):
        """4F3(1) shard 1838 (target ζ(3); user's decision 2026-11-26: one fixed representative): the four
        trajectories returned four different p, q, all equivalent along the column dependences.  p and q reduced to
        the nearest lattice points of the dependences the form absorbs give one form for the shard."""
        from ramanujantools.cmf import pFq as rt_pFq
        F = ((1156, -2865, 913), (960, -2384, 760))
        for direction in ((4, 6, -3, -6, 3, 1, -1), (4, 7, -3, -6, 3, 1, -1)):
            src = source_for((2, 2, -3, -4, 1, 1, -1), direction, cmf=rt_pFq(4, 3, 1))
            r = pl.identify(src, sp.zeta(3), pl.IdentifySettings())
            assert r.reason == pl.Reason.IDENTIFIED, direction
            assert _canon(r.form) == _canon(F), direction

    @pytest.mark.timeout(1200)
    def test_small_member_of_the_level_is_found(self):
        """4F3(½) shard 690 #1 at depth 8000 (CMF test 2026-11-26, the 4N check): the level holds two different forms,
        (2,−3,−3,1)/(−4,2,−1,1) and (0,8,8,−3)/(−6,9,0,−3), same digits and δ; at this depth LLL returned only the larger
        one (the smaller at N and 2N).  One LLL call at the level's own digits − margin returns the smaller one."""
        from ramanujantools.cmf import pFq as rt_pFq
        src = source_for((-3, 1, 4, -3, -1, -5, 3), (-2, 1, 5, -4, -1, -4, 5), cmf=rt_pFq(4, 3, sp.Rational(1, 2)))
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(depth_ladder=(8000,)))
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(((2, -3, -3, 1), (-4, 2, -1, 1)))

    def test_dependence_levels(self):
        """Distinct digit levels of the inexact dependences, ascending, levels within ``gap`` of the last kept one merged;
        exact dependences hold no level."""
        from dreamer.utils.identification.scoring import IntegerColumn
        ic = IntegerColumn.from_rationals([sp.Integer(1), sp.Rational(1, 3) + sp.Rational(1, 10 ** 500),
                                           sp.Rational(1, 7) + sp.Rational(1, 10 ** 2000),
                                           sp.Rational(1, 11) + sp.Rational(1, 10 ** 2010), sp.Integer(0)])
        levels = pl.dependence_levels(ic, [(1, -3, 0, 0, 0), (1, 0, -7, 0, 0), (1, 0, 0, -11, 0), (0, 0, 0, 0, 1)], 30)
        assert len(levels) == 2                     # 2000 and 2010 digits merge (gap 30)
        assert levels[0] == pytest.approx(500 - math.log10(3), abs=1)
        assert levels[1] == pytest.approx(2000 - math.log10(7), abs=1)
        assert pl.dependence_levels(ic, [(0, 0, 0, 0, 1)], 30) == []

    def test_dependence_digits(self):
        """Digits held by the inexact dependences (the largest); exact ones (d·v = 0) hide nothing and count 0."""
        from dreamer.utils.identification.scoring import IntegerColumn
        ic = IntegerColumn.from_rationals([sp.Integer(1), sp.Rational(1, 3) + sp.Rational(1, 10 ** 500), sp.Integer(0)])
        assert pl.dependence_digits(ic, [(1, -3, 0)]) == pytest.approx(500 - sp.log(3, 10).evalf(), abs=1)
        assert pl.dependence_digits(ic, [(0, 0, 1)]) == 0
        assert pl.dependence_digits(ic, []) == 0


class TestDerivedSchedule:
    """R43 (user 2026-11-30: "should be mathematically derived instead of hard coded: weights in LLL"; 2026-12-01:
    "This seems good! Impelement it").  One reduction at weight w returns a form with D digits and coefficients 10^h only
    for w ∈ (D_slow + O(h), n/(n−1)·D) (lattice model, measured on 114 multi-level forms:
    ``context/investigations/identify_lll/weights/``), so the schedule is read from the column and the forms."""

    @pytest.fixture(scope="class")
    def cols(self):
        src = source_for(START_A, DIR_A)
        c = src([900, 1000])
        return pl.IntegerColumn.from_rationals(c[900]), pl.IntegerColumn.from_rationals(c[1000])

    def test_no_fixed_ladder_weights(self):
        from dreamer.configs import config
        assert not hasattr(pl.IdentifySettings(), "ladder_weights")
        assert not hasattr(config.identification, "LADDER_WEIGHTS")

    def test_first_weight_is_the_columns_own_digits(self, cols):
        """The slowest form's window (n·h, n/(n−1)·ℓ₁) holds ℓ₁ ≈ the column's convergence digits."""
        shallow, ic = cols
        weights, _ = pl.schedule(ic, shallow, [], [], pl.IdentifySettings())
        assert weights[0] == pl.walk_correct_digits(shallow, ic)

    def test_one_rung_per_eigen_level_at_its_digits(self, cols):
        """A level-k form is visible on (ℓ_{k−1} + O(h), n/(n−1)·ℓ_k) ∋ ℓ_k: one rung each (not 0.9ℓ or midpoints)."""
        shallow, ic = cols
        weights, _ = pl.schedule(ic, shallow, [], [500.4, 1200.7], pl.IdentifySettings())
        assert 500 in weights and 1200 in weights
        assert int(0.9 * 1200.7) not in weights and int((500.4 + 1200.7) / 2) not in weights

    def test_dependence_levels_plus_the_margin(self, cols):
        shallow, ic = cols
        s = pl.IdentifySettings()
        deps = pl._dependences(ic, shallow, s)
        levels = pl.dependence_levels(ic, deps, s.digit_margin)
        assert levels
        weights, _ = pl.schedule(ic, shallow, deps, [], s)
        assert all(int(lv + s.digit_margin) in weights for lv in levels)

    def test_step_bound_is_one_per_level(self, cols):
        shallow, ic = cols
        s = pl.IdentifySettings()
        deps = pl._dependences(ic, shallow, s)
        n_dep = len(pl.dependence_levels(ic, deps, s.digit_margin))
        assert pl.schedule(ic, shallow, deps, [500.4, 1200.7], s)[1] == 2 + n_dep + 1
        assert pl.schedule(ic, shallow, deps, [], s)[1] == ic.k + n_dep + 1

    def test_step_margin_from_the_forms_size(self, cols):
        """The next faster form starts ≈ h + h_r above the found form's digits (measured median Δ − h ≈ 5)."""
        _, ic = cols
        s = pl.IdentifySettings()
        (p, q) = WEAK_A
        h = 0.5 * math.log10(sum(x * x for x in list(p) + list(q)))
        hr = h - (math.log10(abs(ic.dot(q))) - math.log10(ic.amax))
        assert pl.step_margin(ic, ((q, (p,))), s) == pytest.approx(h + max(hr, 0.0) + s.digit_margin, abs=1e-6)

    def test_window_steps_at_digits_plus_the_derived_margin(self, cols, monkeypatch):
        _, ic = cols
        s = pl.IdentifySettings()
        search = pl._Search(ic, pl._members(sp.log(2)), [], s)
        best = search.accept((WEAK_A[1], (WEAK_A[0],)), 2000)
        asked = []
        monkeypatch.setattr(pl._Search, "lll", lambda self, w: asked.append(w) or [])
        search.window(best)
        assert asked == [int(best.digits) + math.ceil(pl.step_margin(ic, best.joint, s))]

    def test_identify_runs_the_schedule(self, monkeypatch):
        src = source_for(START_A, DIR_A)
        s = pl.IdentifySettings()
        asked, real = [], pl._Search.lll
        monkeypatch.setattr(pl._Search, "lll", lambda self, w: asked.append(w) or real(self, w))
        r = pl.identify(src, sp.log(2), s)
        assert r.reason == pl.Reason.IDENTIFIED
        c = src([900, 1000])
        shallow, ic = pl.IntegerColumn.from_rationals(c[900]), pl.IntegerColumn.from_rationals(c[1000])
        weights, _ = pl.schedule(ic, shallow, pl._dependences(ic, shallow, s), [], s)
        assert asked[:len(weights)] == sorted(weights)


# 4F3(½) trajectories of the multi-level CMF test set (``context/investigations/identify_lll/lirec_modes/ml_tasks.jsonl``),
# walk type 1, target log 2: (start, direction) as (x0..x3, y0..y2).
SHARD_690_0 = ((-3, 1, 4, -3, -1, -5, 3), (-1, 0, 5, -4, -1, -4, 5))
SHARD_1380_0 = ((2, 4, -1, -4, -5, 1, -2), (4, 2, 0, -7, -7, 1, -4))


def _cols_4f3(start, direction, depths):
    from ramanujantools.cmf import pFq as rt_pFq
    src = source_for(start, direction, cmf=rt_pFq(4, 3, sp.Rational(1, 2)))
    c = src(list(depths))
    return [pl.IntegerColumn.from_rationals(c[d]) for d in depths]


class TestDependenceFinder:
    """The column-dependence finder (R43 rest, R44 (a)+(c); user 2026-12-03: "I would like to fix the fragile and
    hazarduous places you mentioned. We want the algorithm to be stable"; design approved the same day).

    A dependence d of the column satisfies d·v_n/|v_n| ≈ Σ_{j≥2} c_j (λ_j/λ_1)^n d·u_j at EVERY depth n: the same vector
    holds ≈ ℓ·n + b digits (b ≲ its coefficient size).  It is visible to one reduction on (D_slow + h, k/(k−1)·(D + h)),
    so weights growing by k/(k−1) up to log10 max|a| (|d·a| ≥ 1 for an inexact integer relation) meet every window
    (``context/investigations/identify_lll/weights/README.md`` §6)."""

    def test_no_fixed_dependence_weights(self):
        from dreamer.configs import config
        s = pl.IdentifySettings()
        for name in ("dependence_weights", "window_margin", "max_window_steps"):
            assert not hasattr(s, name)
        for name in ("WINDOW_MARGIN", "MAX_WINDOW_STEPS"):
            assert not hasattr(config.identification, name)

    def test_weights_grow_by_k_over_k_minus_1_past_the_column_size(self):
        _, ic = _cols_4f3(*SHARD_690_0, (900, 1000))
        s = pl.IdentifySettings()
        ws = pl.dependence_weights(ic, s)
        r = ic.k / (ic.k - 1)
        assert ws[0] == int(s.digit_margin)
        assert all(b / a <= r * (1 + 1e-9) + 1 / a for a, b in zip(ws, ws[1:]))      # int() rounding only
        top = math.log10(ic.amax)
        assert ws[-1] > top and ws[-2] <= top

    @pytest.mark.timeout(300)
    def test_level_above_a_weak_one_is_found(self):
        """4F3(½) shard 1380 #0 at depth 1000: dependences hold 299 digits and one holds ≈ 4155 (an eigen level).  The
        fixed finder stepped up only from a dependence of ≥ 300 digits, so it never saw the 4155-digit level."""
        shallow, ic = _cols_4f3(*SHARD_1380_0, (900, 1000))
        deps = pl._dependences(ic, shallow, pl.IdentifySettings())
        levels = pl.dependence_levels(ic, deps, 10)
        assert any(abs(lv - 4155) < 20 for lv in levels)

    @pytest.mark.timeout(300)
    def test_exact_relation_of_one_depth_is_not_a_dependence(self, monkeypatch):
        """4F3(½) shard 690 #0 at depth 1000 (log10 max|a| ≈ 5324): above the column's size the lattice returns EXACT
        relations d·a = 0 with coefficients ≈ 10^1227 — identities of the depth-N integers that hold nothing at 0.9N.
        Counted as infinitely significant they became 'dependences', and k − 1 of them made the rank safeguard reject
        every form (11 trajectories lost under a geometric ladder, 2026-12-03)."""
        from dreamer.utils.identification import lattice as lt
        shallow, ic = _cols_4f3(*SHARD_690_0, (900, 1000))
        top = math.log10(ic.amax)
        exact = []
        w = top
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

    def test_a_dependence_is_significant_at_the_shallow_depth_too(self):
        """The same vector must hold significantly at 0.9N as well, and more at N.  Not a line through the origin: a
        column whose entries separate faster than geometrically (Gompertz G^{0,2}_{2,1}(1) off-plane ray: an entry
        ratio ≈ 1/N!, 2562 digits at N, 2264 at 0.9N — below the line's 2305) is a genuine dependence."""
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

    def test_vanishing_entry_stays_a_dependence(self):
        """An entry that is exactly 0 at every depth is a structural exact relation (d = e_i, H = 1): kept."""
        s = pl.IdentifySettings()
        a = [sp.Integer(10 ** 500 + 7), sp.Integer(0), sp.Integer(3 * 10 ** 499 + 11)]
        b = [sp.Integer(10 ** 450 + 3), sp.Integer(0), sp.Integer(3 * 10 ** 449 + 1)]
        ic, shallow = pl.IntegerColumn.from_rationals(a), pl.IntegerColumn.from_rationals(b)
        assert pl.is_column_dependence(ic, shallow, (0, 1, 0), s)
        assert (0, 1, 0) in pl._dependences(ic, shallow, s)

    def test_random_columns_have_no_dependences(self):
        """Unrelated integer columns at N and 0.9N: every relation the lattice returns (exact ones above the columns'
        size included) is chance or specific to one depth."""
        import random
        rng = random.Random(7)
        s = pl.IdentifySettings()
        for k in (3, 4, 6):
            ic = pl.IntegerColumn.from_rationals([sp.Integer(rng.getrandbits(3000)) for _ in range(k)])
            shallow = pl.IntegerColumn.from_rationals([sp.Integer(rng.getrandbits(2700)) for _ in range(k)])
            assert pl._dependences(ic, shallow, s) == []

    @pytest.mark.timeout(300)
    def test_shard_690_identifies_with_every_dependence_found(self):
        """The trajectory the exact relations broke: identified with the multi-level set's form, δ −0.829."""
        from ramanujantools.cmf import pFq as rt_pFq
        src = source_for(*SHARD_690_0, cmf=rt_pFq(4, 3, sp.Rational(1, 2)))
        r = pl.identify(src, sp.log(2), pl.IdentifySettings())
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(((2, -3, -3, 1), (-4, 2, -1, 1)))
        assert r.delta == pytest.approx(-0.8292, abs=1e-3)


class TestCanonicalRepresentative:
    """R44 (d) (user 2026-12-03: "We want the algorithm to be stable"): forms differing by EXACT column dependences
    (d·v = 0 at every depth) have the same ratio p·v/q·v at every depth — same digits, reduced denominator and δ — so the
    reported member must depend on the class only: p and q are each reduced to the smallest-norm member of their coset
    modulo the exact-dependence lattice (exact CVP, ties broken lexicographically).  Before, the member depended on the
    candidate pool and the digit margin (z3-apery, d = (0, 1, 12): p moved by 7·d and q by 10·d between margins 2.5, 10
    and 40, δ identical)."""

    D_APERY = (0, 1, 12)
    CLASS = ((351, 444, -38), (292, 369, -36))

    def test_every_member_of_a_coset_maps_to_one_vector(self):
        d = self.D_APERY
        for x in self.CLASS:
            outs = {tuple(pl.canonical_mod([xi + t * di for xi, di in zip(x, d)], [d])) for t in range(-9, 10)}
            assert outs == {x}

    def test_ties_are_broken_the_same_way_from_both_sides(self):
        """x halfway between two lattice points: both coset members have the same norm; the smaller one is chosen."""
        d = (0, 2, 0)
        assert pl.canonical_mod([5, 1, 3], [d]) == pl.canonical_mod([5, -1, 3], [d]) == [5, -1, 3]

    def test_rank_two_lattice(self):
        basis = [(1, 0, 0, 5), (0, 1, 0, 7)]
        x = [2, 3, 1, 0]
        ref = pl.canonical_mod(x, basis)
        for a in range(-3, 4):
            for b in range(-3, 4):
                y = [xi + a * u + b * v for xi, u, v in zip(x, *basis)]
                assert pl.canonical_mod(y, basis) == ref
        assert sum(t * t for t in ref) <= sum(t * t for t in x)

    def test_no_exact_dependences_leave_the_form(self):
        assert pl.canonical_mod([4, -1, 7], []) == [4, -1, 7]

    @pytest.mark.timeout(600)
    @pytest.mark.parametrize("margin", [2.5, 10.0, 40.0])
    def test_apery_form_does_not_depend_on_the_margin(self, margin, monkeypatch):
        """The paper benchmark's ζ(3) Apéry row (4F3(1), table walk type F = RD walk type 2): one form at every margin."""
        from ramanujantools import Position
        from ramanujantools.cmf import pFq as rt_pFq
        from dreamer.configs import config
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
        monkeypatch.setattr(config.identification, "DIGIT_MARGIN", margin)
        cmf = rt_pFq(4, 3, 1)
        keys = list(cmf.matrices.keys())
        h = TrajectoryAttributesHandler.from_cmf(cmf, Position(dict(zip(keys, (-1, -1, 1, 1, 0, 0, 0)))),
                                                 Position(dict(zip(keys, (-2, -2, 3, 3, 1, 1, 1)))),
                                                 constant=sp.zeta(3), walk_type=2)
        r = h._identification()
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(self.CLASS)


class TestDependenceFinderSpeed:
    """R44 (h) (user 2026-12-03: "Easy optimizations are good and do what you can and find useful. Every 1% counts."):
    the dependence ladder warm-starts each reduction from the previous weight's reduced basis, and with exact eigen
    levels (pFq) stops above the top level — a dependence of the walk holds at most the top level's digits
    (d ⟂ u_1, …, u_j holds ℓ_j).  Same dependences; ``context/investigations/identify_lll/weights/README.md`` §9."""

    def test_ladder_stops_above_the_top_eigen_level(self):
        _, ic = _cols_4f3(*SHARD_690_0, (900, 1000))
        s = pl.IdentifySettings()
        full = pl.dependence_weights(ic, s)
        top = 2709.3
        capped = pl.dependence_weights(ic, s, top_level=top)
        assert capped == [w for w in full if w <= capped[-1]]
        assert capped[-1] > top + s.digit_margin >= capped[-2]
        assert pl.dependence_weights(ic, s, top_level=10 ** 9) == full

    @pytest.mark.timeout(300)
    @pytest.mark.parametrize("traj", [SHARD_690_0, SHARD_1380_0])
    def test_warm_ladder_returns_the_cold_ladders_relations(self, traj):
        """Every relation the cold ladder (one reduction per weight from scratch) accepts, the warm one accepts."""
        from dreamer.utils.identification import lattice as lt
        shallow, ic = _cols_4f3(*traj, (900, 1000))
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

    def test_identify_caps_the_ladder_with_eigen_levels(self, monkeypatch):
        from ramanujantools.cmf import pFq as rt_pFq
        src = source_for(*SHARD_690_0, cmf=rt_pFq(4, 3, sp.Rational(1, 2)))
        seen, real = [], pl.dependence_weights
        monkeypatch.setattr(pl, "dependence_weights",
                            lambda ic, s, top_level=None: seen.append(top_level) or real(ic, s, top_level=top_level))
        eigen = pl.EigenInfo(top_tie=False, unit_levels=(0.9031, 1.2041, 2.7093))
        pl.identify(src, sp.log(2), pl.IdentifySettings(), eigen=eigen)
        assert seen and seen[0] == pytest.approx(2709.3, abs=0.1)


class TestRankSafeguardSpeed:
    """R44 (h) (user 2026-12-03: "Every 1% counts"): the rank safeguard took 31 % of identification time on the
    multi-level set (sympy ranks of big integer matrices, rank D recomputed for every candidate).  Exact integer ranks
    by FLINT give the same verdicts."""

    def test_no_sympy_matrix_in_the_safeguard(self, monkeypatch):
        monkeypatch.setattr(pl.sp, "Matrix", lambda *a, **k: (_ for _ in ()).throw(AssertionError("sympy Matrix")))
        deps = [(3, -1, 0)]
        assert pl.is_rational_limit_form(((4, -1, 5), (2, 0, 10)), deps) is True        # p = u + d, q = 2u
        assert pl.is_rational_limit_form(((3, -1, 0), (6, -2, 0)), deps) is False

    def test_same_verdicts_as_exact_sympy_ranks(self):
        import random
        rng = random.Random(3)
        for _ in range(200):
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


class TestCertifiedCacheStart:
    """R2 (hh) (user 2026-12-03: "I want to go with the optimized way which massively reduces the number of LLL calls
    but I want to make sure the decision is mathematically sound and will not harm results"): a search that starts
    from a shard-cached form F skips the LLL ladder and the eigen rungs ONLY when F is certified at the top exact eigen
    level — by Poincaré–Perron no form converges faster than the top level (distinct root moduli), so those weights
    cannot return a faster form.  Certified = F's per-step digits at the held-out depth 1.25N are nearest the top unit
    level, and the top level is resolved at N ((u_top − u_next)·N ≥ digit_margin).  Anything else → the full search.
    ``context/investigations/identify_lll/shard_replay/certified_p4.md``."""

    @staticmethod
    def _info():
        from ramanujantools.cmf import pFq as rt_pFq
        from dreamer.utils.identification import eigen
        P = eigen.poincare_polynomial(rt_pFq(3, 2, sp.Rational(1, 2)), START_A, DIR_A, 1)
        return pl.EigenInfo(top_tie=eigen.top_tie(P), unit_levels=tuple(eigen.digit_levels(P, 1)))

    @staticmethod
    def _ladder_calls(monkeypatch):
        calls, real = [], pl._Search.ladder
        monkeypatch.setattr(pl._Search, "ladder", lambda self, *a, **k: calls.append(a) or real(self, *a, **k))
        return calls

    def test_certified_top_level_form_skips_the_ladder(self, src_a, monkeypatch):
        info = self._info()
        cold = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), eigen=info)
        calls = self._ladder_calls(monkeypatch)
        warm = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), cached_forms=[STRONG_A], eigen=info)
        assert calls == []
        assert warm.reason == cold.reason == pl.Reason.IDENTIFIED
        assert _canon(warm.form) == _canon(cold.form) and warm.delta == pytest.approx(cold.delta, abs=1e-12)
        assert warm.lattices < cold.lattices

    def test_lower_level_form_runs_the_full_search(self, src_a, monkeypatch):
        calls = self._ladder_calls(monkeypatch)
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), cached_forms=[WEAK_A], eigen=self._info())
        assert calls
        assert _canon(r.form) == _canon(STRONG_A)

    def test_no_eigen_data_runs_the_full_search(self, src_a, monkeypatch):
        calls = self._ladder_calls(monkeypatch)
        pl.identify(src_a, sp.log(2), pl.IdentifySettings(), cached_forms=[STRONG_A], eigen=None)
        assert calls

    def test_unresolved_top_level_runs_the_full_search(self, src_a, monkeypatch):
        """Two levels 1 digit apart at N = 1000 (< digit_margin): no certification."""
        info = self._info()
        top = info.unit_levels[-1]
        close = pl.EigenInfo(top_tie=False, unit_levels=(top - 0.001, top))
        calls = self._ladder_calls(monkeypatch)
        pl.identify(src_a, sp.log(2), pl.IdentifySettings(), cached_forms=[STRONG_A], eigen=close)
        assert calls


class TestReportedScoresDoNotDependOnThePath:
    """R2 (jj) (user 2026-12-04: "Ok I think we should go with (1)"): the stored numbers of an identification (digits at
    N and at the held-out depth, line deficit, excess, δ) must not depend on which path scored the chosen form first
    (cache acceptance vs an LLL call start the precision escalation at different P, and the digits move at ≈ 10⁻¹²) —
    sequential and concurrent shard searches wrote different rows (`test_sa_module_rows_identical_sequential_and_
    concurrent`).  They are rescored for the chosen form at a precision set by the form alone."""

    def test_cache_start_and_cold_search_store_identical_numbers(self, src_a):
        from ramanujantools.cmf import pFq as rt_pFq
        from dreamer.utils.identification import eigen
        P = eigen.poincare_polynomial(rt_pFq(3, 2, sp.Rational(1, 2)), START_A, DIR_A, 1)
        info = pl.EigenInfo(top_tie=eigen.top_tie(P), unit_levels=tuple(eigen.digit_levels(P, 1)))
        cold = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), eigen=info)
        warm = pl.identify(src_a, sp.log(2), pl.IdentifySettings(), cached_forms=[STRONG_A], eigen=info)
        assert _canon(warm.form) == _canon(cold.form)
        for name in ("digits_fit", "digits_delta", "line_deficit", "excess", "delta"):
            assert getattr(warm, name) == getattr(cold, name), name

    def test_score_hint_does_not_change_the_reported_digits(self, src_a):
        c = src_a([1000])[1000]
        ic = pl.IntegerColumn.from_rationals(c)
        a = pl.reported_score(ic, STRONG_A, sp.log(2))
        b = pl.reported_score(ic, STRONG_A, sp.log(2))
        assert a.digits == b.digits and a.digits > 1000
