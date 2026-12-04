"""Contract: LLL and LIReC are the user's choice of engine (user 2026-11-30: "when I meant interchangable I wanted an
option for the user to be able to choose between LLL and LIReC. Logically that doesn't necessarily mean the same
implementation!").

Both share the pipeline's checks (convergence, the depth ladder with the required digits, rank safeguard, significance,
reasons, shard cache, the vanishing-entry fallback).  LLL searches with its weight schedule and reads δ at the held-out
depth 1.25N; LIReC (MAINCALLS-G, R42, scalar targets) is called main's way — at ``required_digits`` digits, then once at
½ × the walk's correct digits — reads δ on the fit column N (user 2026-12-01: "in LIReC no need to double walk to
1.25N"), and walks one ladder depth deeper with no form only when the top eigen level is below what the call can see.
Measured (``context/investigations/identify_lll/lirec_modes/``): LIReC never finds a stronger form than LLL.
"""
import mpmath as mp
import pytest
import sympy as sp

from dreamer.utils.identification import lirec
from dreamer.utils.identification import pipeline as pl
from dreamer.utils.identification import scoring as sc
from identification_cases import DIR_A, START_A, WEAK_A
from test_identification_pipeline import source_for

ENGINES = ("lll", "lirec")


@pytest.fixture(scope="module")
def src_a():
    return source_for(START_A, DIR_A)


class TestLirecGenerator:
    def test_returns_integer_forms_in_column_order(self, column_a):
        """LIReC at 300 digits on case A finds a relation holding beyond 300 digits (the weak form family)."""
        ic = sc.IntegerColumn.from_rationals(column_a)
        forms = lirec.relations(ic, sp.log(2), 300)
        assert forms
        lint = sc.scaled_constant(sp.log(2), 2000)
        assert max(sc.form_score(ic, f, lint, 2000).digits for f in forms) > 300
        for p, q in forms:
            assert len(p) == len(q) == ic.k and all(isinstance(int(x), int) for x in p + q)

    def test_global_precision_is_restored(self, column_a):
        """R39: LIReC's ``poly_get`` sets mp.dps to its input precision and never restores it."""
        old = mp.mp.prec
        try:
            mp.mp.dps = 15
            lirec.relations(sc.IntegerColumn.from_rationals(column_a), sp.log(2), 300)
            assert mp.mp.dps == 15
        finally:
            mp.mp.prec = old

    def test_inputs_skip_lirecs_string_parsing(self, column_a, monkeypatch):
        """R40: LIReC parses every non-PreciseConstant input from its string (sympy ``parse_expr``, ≈ 20% of its time on
        ≈ 2000-digit inputs); RD hands it PreciseConstants, so the parser is never reached."""
        import LIReC.db.access as access

        def forbidden(*a, **k):
            raise AssertionError("LIReC parsed an input string")
        monkeypatch.setattr(access, "parse_expr", forbidden)
        assert lirec.relations(sc.IntegerColumn.from_rationals(column_a), sp.log(2), 300)

    def test_inputs_equal_what_lirec_builds_itself(self, column_a):
        """R40: the PreciseConstants carry the values, precisions and names LIReC builds from plain inputs
        (``LIReC/db/access.py:277``), so its answers are unchanged."""
        from LIReC.db.access import db
        ic = sc.IntegerColumn.from_rationals(column_a)
        old = mp.mp.prec
        try:
            plain = lirec._plain_inputs(ic, sp.log(2), 300)
            precise = lirec._lirec_inputs(ic, sp.log(2), 300)
            assert [str(r) for r in db.identify(plain)] == [str(r) for r in db.identify(precise)]
        finally:
            mp.mp.prec = old

    def test_nothing_for_a_wrong_constant(self, column_a):
        ic = sc.IntegerColumn.from_rationals(column_a)
        lint = sc.scaled_constant(sp.log(3), 2000)
        assert all(sc.form_score(ic, f, lint, 2000).digits < 100 for f in lirec.relations(ic, sp.log(3), 300))


class TestSameBehaviour:
    @pytest.mark.parametrize("engine", ENGINES)
    def test_identified_forms_pass_the_same_checks(self, src_a, engine):
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(engine=engine))
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.digits_fit >= 1000
        if engine == "lll":
            assert r.digits_delta > r.digits_fit and r.delta_depth == round(1.25 * r.fit_depth)
        else:                                     # δ on the fit column (no 1.25N walk)
            assert r.delta_depth == r.fit_depth and r.digits_delta == pytest.approx(r.digits_fit)

    def test_lirec_is_never_stronger_than_lll(self, src_a):
        lll = pl.identify(src_a, sp.log(2), pl.IdentifySettings(engine="lll"))
        lir = pl.identify(src_a, sp.log(2), pl.IdentifySettings(engine="lirec"))
        assert lir.delta <= lll.delta + 1e-9

    @pytest.mark.parametrize("engine", ENGINES)
    def test_same_reasons(self, src_a, engine):
        s = pl.IdentifySettings(engine=engine)
        assert pl.identify(src_a, sp.log(3), s).reason == pl.Reason.NO_FORM
        assert pl.identify(src_a, sp.Rational(1, 3), s).reason == pl.Reason.RATIONAL_TARGET
        frozen = lambda depths: {d: [sp.Integer(1), sp.Rational(51, 110), sp.Rational(-1, 10)] for d in depths}  # noqa
        assert pl.identify(frozen, sp.log(2), s).reason == pl.Reason.FROZEN_WALK
        tie = pl.EigenInfo(top_tie=True, unit_levels=())
        assert pl.identify(src_a, sp.log(2), s, eigen=tie).reason == pl.Reason.NOT_CONVERGING

    @pytest.mark.parametrize("engine", ENGINES)
    def test_slow_form_is_low_precision_for_both(self, engine):
        """Gompertz G^{0,2}_{2,1}(1) (1,1,0)/(1,1,0): ≈ 54 digits at 1000 — "low precision identification"."""
        from ramanujantools.cmf.meijer_g import MeijerG
        src = source_for((1, 1, 0), (1, 1, 0), cmf=MeijerG(0, 2, 2, 1, 1))
        r = pl.identify(src, -sp.E * sp.Ei(-1), pl.IdentifySettings(engine=engine))
        assert r.reason == pl.Reason.LOW_PRECISION

    @pytest.mark.parametrize("engine", ENGINES)
    def test_cache_start_works_for_both(self, src_a, engine):
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(engine=engine), cached_forms=[WEAK_A])
        assert r.reason == pl.Reason.IDENTIFIED and r.digits_fit >= 1000

    def test_unknown_engine_raises(self, src_a):
        with pytest.raises(ValueError):
            pl.identify(src_a, sp.log(2), pl.IdentifySettings(engine="bogus"))


def _recording(monkeypatch):
    """Record the input digits of every LIReC call."""
    weights, real = [], lirec.relations

    def rec(column, constant, weight):
        weights.append(int(weight))
        return real(column, constant, weight)
    monkeypatch.setattr(lirec, "relations", rec)
    return weights


def _counting(source):
    """A column source that records every depth requested."""
    asked = []

    def src(depths):
        asked.extend(depths)
        return source(depths)
    src.asked = asked
    return src


class TestLirecEngineFlow:
    """R42 MAINCALLS-G (user 2026-12-01: "yes, implement MAINCALLS-G")."""

    def test_only_mains_calls(self, src_a, monkeypatch):
        """main's calls only: LIReC at ``required_digits`` digits (option (b): the same 1000 as main's
        CONSTANT_NO_DIGITS_LOW_RES), and the retry at ½ × the walk's correct digits when nothing is found; no LLL weight
        schedule (ladder, eigen rungs, window, level-choice calls).  Case A is slow at depth 1000 (its form holds
        fewer than τ·1000 digits there): call, retry → a seed form → depth 2000, where the 1000-digit call identifies."""
        weights = _recording(monkeypatch)
        s = pl.IdentifySettings(engine="lirec")
        r = pl.identify(src_a, sp.log(2), s)
        assert r.reason == pl.Reason.IDENTIFIED and r.fit_depth == 2000
        n = s.depth_ladder[0]
        shallow = round(min(s.convergence_fractions) * n)
        cols = src_a([shallow, n])
        digits = pl.walk_correct_digits(sc.IntegerColumn.from_rationals(cols[shallow]),
                                        sc.IntegerColumn.from_rationals(cols[n]))
        assert weights == [1000, int(digits * s.lirec_retry_fraction), 1000]

    def test_first_call_follows_required_digits(self, src_a, monkeypatch):
        weights = _recording(monkeypatch)
        pl.identify(src_a, sp.log(2), pl.IdentifySettings(engine="lirec", required_digits=800))
        assert weights[0] == 800

    def test_no_walk_beyond_the_fit_depth(self, src_a):
        """δ on the fit column: no held-out walk to 1.25N."""
        src = _counting(src_a)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(engine="lirec"))
        assert r.reason == pl.Reason.IDENTIFIED
        assert max(src.asked) == r.fit_depth == r.delta_depth

    def test_delta_at_n_matches_the_score_of_the_form(self, src_a):
        r = pl.identify(src_a, sp.log(2), pl.IdentifySettings(engine="lirec"))
        ic = sc.IntegerColumn.from_rationals(src_a([r.fit_depth])[r.fit_depth])
        s = sc.form_score(ic, r.form, sc.scaled_constant(sp.log(2), 4000), 4000)
        assert r.delta == pytest.approx(s.delta, abs=1e-9)

    def test_retry_at_half_the_walk_digits_when_nothing_is_found(self, monkeypatch):
        """main's retry: a slow walk (Gompertz G^{0,2}_{2,1}(1), ≈ 54 digits at 1000) has no relation holding the
        1000-digit call's τ·1000 digits; LIReC is called again at ½ × the walk's correct digits."""
        from ramanujantools.cmf.meijer_g import MeijerG
        weights = _recording(monkeypatch)
        src = source_for((1, 1, 0), (1, 1, 0), cmf=MeijerG(0, 2, 2, 1, 1))
        s = pl.IdentifySettings(engine="lirec")
        r = pl.identify(src, -sp.E * sp.Ei(-1), s)
        assert r.reason == pl.Reason.LOW_PRECISION
        assert weights[0] == 1000
        n = s.depth_ladder[0]
        cols = src([round(min(s.convergence_fractions) * n), n])
        digits = pl.walk_correct_digits(sc.IntegerColumn.from_rationals(cols[round(min(s.convergence_fractions) * n)]),
                                        sc.IntegerColumn.from_rationals(cols[n]))
        assert weights[1] == int(digits * s.lirec_retry_fraction) < 1000

    def test_settings_keep_mains_retry_constants(self):
        s = pl.IdentifySettings()
        assert s.lirec_retry_fraction == 0.5 and s.lirec_retry_min_digits == 30

    def test_deeper_without_a_form_only_when_a_form_can_be_invisible(self, src_a):
        """No form at N: the next ladder depth only when the top eigen level at N is below τ·required_digits (a form
        of the trajectory may hold fewer digits than the call can see; 3F2 81 #0: 615 digits at 1000)."""
        from LIReC.lib.pslq_utils import PRECISION_RATIO as TAU
        s = pl.IdentifySettings(engine="lirec")
        n = s.depth_ladder[0]
        hidden = pl.EigenInfo(top_tie=False, unit_levels=(0.5 * TAU * s.required_digits / n,))
        visible = pl.EigenInfo(top_tie=False, unit_levels=(2.0 * TAU * s.required_digits / n,))
        a, b, c = _counting(src_a), _counting(src_a), _counting(src_a)
        assert pl.identify(a, sp.log(3), s, eigen=hidden).reason == pl.Reason.NO_FORM
        assert pl.identify(b, sp.log(3), s, eigen=visible).reason == pl.Reason.NO_FORM
        assert pl.identify(c, sp.log(3), s).reason == pl.Reason.NO_FORM
        assert max(a.asked) == s.depth_ladder[1]     # at 2·N the top level reaches τ·1000: visible, stop there
        assert max(b.asked) == n and max(c.asked) == n

    def test_lll_flow_unchanged(self, src_a, monkeypatch):
        """The LLL engine still walks to 1.25N for δ."""
        src = _counting(src_a)
        r = pl.identify(src, sp.log(2), pl.IdentifySettings(engine="lll"))
        assert r.delta_depth == round(1.25 * r.fit_depth) and max(src.asked) == r.delta_depth
