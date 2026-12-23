"""Where the required digits are counted (R85 scope 4): at the fit depth N or at the δ depth (the held-out column).

User 2026-12-23: "if we meausre delta at 1000 than we should expect at least 1000 digits (1.25 x depth)" and, on the
recommendation to count them at the depth where δ is read: "I approve you recommendation (read at 1000). [...] In
general this method should be configurable so we could try it out."

``IdentifySettings.required_digits_at``:
  * ``"fit"`` — the chosen form must hold ``required_digits`` at the fit depth N (the behaviour before; the pipeline
    dataclass default, so the other pipeline tests keep their meaning);
  * ``"delta"`` — it must hold them at the δ depth round(``delta_depth_factor``·N), measured on the held-out column as
    the pipeline already measures the held-out digits.  The config default (``identification.REQUIRED_DIGITS_AT``).

The planted column (``planted_scalar_source``, slope 2) makes the digits exact: the form holds 2·d digits at depth d, so
with the ladder (400, 800) it holds 800 at N = 400, 1000 at the δ depth 500, 1600 at 800 and 2000 at 1000.
"""
import dataclasses
import math

import pytest
import sympy as sp

from dreamer.utils.identification import pipeline as pl
from dreamer.utils.identification.scoring import IntegerColumn
from test_identification_pipeline import planted_scalar_source

LADDER = (400, 800)


def _settings(mode, digits, **kw):
    return pl.IdentifySettings(required_digits=digits, depth_ladder=LADDER, required_digits_at=mode, **kw)


@pytest.fixture(scope="module")
def planted():
    return planted_scalar_source(sp.log(2))


class TestSetting:
    def test_pipeline_default_is_fit(self):
        """The pure pipeline keeps the old meaning unless told otherwise (the config sets 'delta')."""
        assert pl.IdentifySettings().required_digits_at == "fit"

    def test_unknown_mode_is_refused(self, planted):
        src, _ = planted
        with pytest.raises(ValueError, match="required_digits_at"):
            pl.identify(src, sp.log(2), _settings("somewhere", 900))

    def test_counting_depth(self):
        """'fit' → N; 'delta' → round(factor·N), the depth δ is read at; the LIReC engine reads δ at N, so there
        'delta' is N too."""
        assert pl.required_digits_depth(_settings("fit", 1000), 800) == 800
        assert pl.required_digits_depth(_settings("delta", 1000), 800) == 1000
        assert pl.required_digits_depth(_settings("delta", 1000), 50) == 62
        assert pl.required_digits_depth(_settings("delta", 1000, engine="lirec"), 800) == 800

    def test_fit_depth_bar(self):
        """The digits a form needs at N before its held-out column is worth walking: R in 'fit' mode; in 'delta' mode
        R scaled to N along the line through the origin, minus the digit margin (a genuine form's offset)."""
        assert pl.fit_depth_bar(_settings("fit", 1000), 800) == 1000
        assert pl.fit_depth_bar(_settings("delta", 1000), 800) == pytest.approx(1000 * 800 / 1000 - 10)


class TestLadderStep:
    def test_delta_mode_counts_at_the_delta_depth(self, planted):
        """R = 950: 800 digits at N = 400 (below R) but 1000 at the δ depth 500 → 'fit' goes to 800, 'delta' stops
        at 400 with ≥ 950 digits where δ is read."""
        src, form = planted
        fit = pl.identify(src, sp.log(2), _settings("fit", 950))
        delta = pl.identify(src, sp.log(2), _settings("delta", 950))
        assert fit.reason == delta.reason == pl.Reason.IDENTIFIED
        assert (fit.fit_depth, fit.delta_depth) == (800, 1000) and fit.digits_fit >= 950
        assert (delta.fit_depth, delta.delta_depth) == (400, 500)
        assert delta.digits_fit < 950 <= delta.digits_delta

    def test_too_few_digits_at_the_delta_depth_go_deeper(self, planted):
        """R = 1100: 1000 digits at 500 → the next rung (2000 at 1000)."""
        src, _ = planted
        r = pl.identify(src, sp.log(2), _settings("delta", 1100))
        assert r.reason == pl.Reason.IDENTIFIED and (r.fit_depth, r.delta_depth) == (800, 1000)
        assert r.digits_delta >= 1100

    def test_reach_is_estimated_at_the_deepest_delta_depth(self, planted):
        """R = 1800: the linear estimate reaches 1600 at the last fit depth 800 ('fit': low precision before walking
        deeper) but 2000 at its δ depth 1000 ('delta': identified at 800).  R = 2100 is out of reach in both."""
        src, _ = planted
        assert pl.identify(src, sp.log(2), _settings("fit", 1800)).reason == pl.Reason.LOW_PRECISION
        r = pl.identify(src, sp.log(2), _settings("delta", 1800))
        assert r.reason == pl.Reason.IDENTIFIED and r.fit_depth == 800
        r = pl.identify(src, sp.log(2), _settings("delta", 2100))
        assert r.reason == pl.Reason.LOW_PRECISION and r.form is None and r.delta is None

    @pytest.mark.parametrize("ranking", ["excess", "digits", "held_out_digits", "delta"])
    def test_other_rankings(self, planted, ranking):
        """The other rankings choose on the fit column first; in 'delta' mode the chosen form's held-out digits decide
        the rung."""
        src, _ = planted
        r = pl.identify(src, sp.log(2), _settings("delta", 950, ranking=ranking))
        assert r.reason == pl.Reason.IDENTIFIED and (r.fit_depth, r.delta_depth) == (400, 500)
        r = pl.identify(src, sp.log(2), _settings("delta", 1100, ranking=ranking))
        assert r.reason == pl.Reason.IDENTIFIED and r.fit_depth == 800
        r = pl.identify(src, sp.log(2), _settings("fit", 950, ranking=ranking))
        assert r.reason == pl.Reason.IDENTIFIED and r.fit_depth == 800


class TestLllWeights:
    def test_schedule_uses_the_fit_depth_bar(self, planted):
        """The required-digits LLL weight is the digits an acceptable form holds at N: R in 'fit' mode, the fit-depth
        bar in 'delta' mode (R itself would lie above such a form's LLL window, n/(n−1)·D)."""
        src, _ = planted
        cols = src([360, 400])
        ic, shallow = (IntegerColumn.from_rationals(cols[d]) for d in (400, 360))
        w_fit, _ = pl.schedule(ic, shallow, [], [], _settings("fit", 1000), depth=400)
        w_delta, _ = pl.schedule(ic, shallow, [], [], _settings("delta", 1000), depth=400)
        assert 1000 in w_fit and 1000 not in w_delta
        assert int(1000 * 400 / 500 - 10) in w_delta
        assert pl.schedule(ic, shallow, [], [], _settings("fit", 1000))[0] == w_fit      # depth optional in 'fit'


class TestConsolidation:
    def test_choose_best_delta_counts_where_the_mode_says(self, planted):
        """The shard consolidation pass applies the same bar: a form with 800 digits at N = 400 and 1000 at 500 is
        too short for R = 950 at N, enough at the δ depth."""
        src, (p, q) = planted
        depths = [360, 380, 399, 400, 500]
        cols = {d: IntegerColumn.from_rationals(c) for d, c in src(depths).items()}
        fit = pl.choose_best_delta(cols, [(p, q)], sp.log(2), _settings("fit", 950), depth=400)
        delta = pl.choose_best_delta(cols, [(p, q)], sp.log(2), _settings("delta", 950), depth=400)
        assert fit.reason == pl.Reason.LOW_PRECISION
        assert delta.reason == pl.Reason.IDENTIFIED and delta.delta_depth == 500
        short = pl.choose_best_delta(cols, [(p, q)], sp.log(2), _settings("delta", 1100), depth=400)
        assert short.reason == pl.Reason.LOW_PRECISION and short.form is None


class TestLirecEngine:
    def test_delta_mode_is_fit_mode_for_lirec(self, planted, monkeypatch):
        """The LIReC engine reads δ on the fit column, so its δ depth is N and both modes give the same result."""
        src, _ = planted
        seen = []
        real = pl._identify_lirec

        def spy(source, members, start, settings, eigen):
            seen.append(settings.required_digits_at)
            return real(source, members, start, settings, eigen)
        monkeypatch.setattr(pl, "_identify_lirec", spy)
        s = _settings("delta", 950, engine="lirec")
        a = pl.identify(src, sp.log(2), s)
        b = pl.identify(src, sp.log(2), dataclasses.replace(s, required_digits_at="fit"))
        assert seen == ["fit", "fit"]
        assert (a.reason, a.fit_depth, a.delta) == (b.reason, b.fit_depth, b.delta)


def test_handler_passes_the_config_value(monkeypatch):
    """``identification.REQUIRED_DIGITS_AT`` reaches the pipeline settings."""
    from dreamer.configs import config
    from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
    for mode in ("fit", "delta"):
        monkeypatch.setattr(config.identification, "REQUIRED_DIGITS_AT", mode)
        assert TrajectoryAttributesHandler._identify_settings(None).required_digits_at == mode


class TestReasonLabels:
    """Review 2026-12-23, finding 6: the reason of an unidentified trajectory says why — ``low precision
    identification`` when digits are the reason, ``held-out check failed`` when candidates had the digits but failed a
    held-out check (line rule, convergence, no δ)."""

    @pytest.fixture
    def cols(self, planted):
        src, (p, q) = planted
        depths = [360, 380, 399, 400, 500]
        return {d: IntegerColumn.from_rationals(c) for d, c in src(depths).items()}, (p, q)

    def test_consolidation_rejected_by_the_line_rule_is_held_out_failed(self, cols, monkeypatch):
        """Enough digits at the δ depth (1000 ≥ 950), but the line rule rejects the form."""
        cols, form = cols
        monkeypatch.setattr(pl, "line_tolerance", lambda settings, f: -math.inf)
        r = pl.choose_best_delta(cols, [form], sp.log(2), _settings("delta", 950), depth=400)
        assert r.reason == pl.Reason.HELD_OUT_FAILED and r.form is None

    def test_consolidation_not_converging_is_held_out_failed(self, cols, monkeypatch):
        cols, form = cols
        monkeypatch.setattr(pl, "form_converges", lambda *a, **k: False)
        r = pl.choose_best_delta(cols, [form], sp.log(2), _settings("delta", 950), depth=400)
        assert r.reason == pl.Reason.HELD_OUT_FAILED and r.form is None

    def test_consolidation_short_digits_stay_low_precision(self, cols):
        cols, form = cols
        r = pl.choose_best_delta(cols, [form], sp.log(2), _settings("delta", 1100), depth=400)
        assert r.reason == pl.Reason.LOW_PRECISION

    def test_last_rung_short_at_the_delta_depth_is_low_precision(self, planted, monkeypatch):
        """Rung 400: the held-out check fails (forced) → ``last_failure`` = held-out failed.  Rung 800 (the last): the
        form holds 1600 digits at N, but (forced) only 990 at the δ depth 1000 < R = 1000.  The linear estimate from the
        fit digits (2000 at 1000) must not overrule the digits just measured there: no deeper rung is left, so the
        reason is low precision, not the earlier held-out failure."""
        src, _ = planted
        original = pl._choose_by_level

        def forced(search, ics, ic_held, depth, d_depth, settings, unit_levels=()):
            if depth == 400:
                return None
            out = original(search, ics, ic_held, depth, d_depth, settings, unit_levels)
            if out is None:
                return None
            best, h = out
            return best, dataclasses.replace(h, digits=990.0)

        monkeypatch.setattr(pl, "_choose_by_level", forced)
        r = pl.identify(src, sp.log(2), _settings("delta", 1000))
        assert r.reason == pl.Reason.LOW_PRECISION and r.form is None

    def test_last_rung_reach_does_not_extend_past_the_ladder(self, planted):
        """``_can_reach`` at the deepest rung: no deeper rung is left, so it is False whatever the slope."""
        src, _ = planted
        settings = _settings("delta", 1000)
        depths = [720, 760, 799, 800]
        ics = {d: IntegerColumn.from_rationals(c) for d, c in src(depths).items()}
        search = pl._Search(ics[800], pl._members(sp.log(2)), [], settings)
        _, (p, q) = planted
        cand = search.accept((tuple(int(x) for x in q), (tuple(int(x) for x in p),)), 4000)
        assert cand is not None and cand.digits >= 1500
        assert not pl._can_reach(cand, search, ics, depths, settings)
        shallow = {d: IntegerColumn.from_rationals(c) for d, c in src([360, 380, 399, 400]).items()}
        search_400 = pl._Search(shallow[400], pl._members(sp.log(2)), [], settings)
        cand_400 = search_400.accept((tuple(int(x) for x in q), (tuple(int(x) for x in p),)), 4000)
        assert pl._can_reach(cand_400, search_400, shallow, [360, 380, 399, 400], settings)
