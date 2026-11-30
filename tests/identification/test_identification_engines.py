"""Contract: LLL and LIReC are interchangeable candidate generators of ONE pipeline (user, 2026-11-21: "one could
switch lirec and LLL and expect the same behavior").

Both answer the same question — "integer relations that hold to about w digits" — LLL by the relation lattice at
weight 10^w, LIReC by ``identify`` at w digits.  Everything else (convergence, the depth ladder with the required
digits, rank safeguard, significance, ranking, held-out check, δ at the held-out depth, reasons, shard cache) is the
same code, so the engines may differ only in which forms they propose.  Measured (``delta_issues/lll_vs_lirec/``):
LIReC never finds a stronger form than LLL.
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
        assert r.digits_fit >= 1000 and r.digits_delta > r.digits_fit
        assert r.delta_depth == round(1.25 * r.fit_depth)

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
