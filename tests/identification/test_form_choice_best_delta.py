"""R97: the form stored per trajectory is the one with the best δ, across convergence levels.

User 2026-12-24: "We always want to store the form which gives the best delta for the ray (provided by the LLL
identification process)."  Study: ``context/investigations/search_speed/r97_form_choice/README.md`` (rule ``LV``).

The "level" choice keeps RD's rule inside each convergence level (smallest reduced denominator at 1.25N, else the
smallest coefficients; in a level that rule never lost δ deep) and then takes the level representative with the
highest δ at 1.25N.  A slower level can have the higher δ: its P, Q share a large common factor, so its reduced
denominator grows more slowly (kite …d4a04: 11.57 against 12.74 digits/step, δ −0.394 against −0.506).  Among the
representatives within ``delta_window`` (``identification.FORM_CHOICE_DELTA_WINDOW``, 0.005) of the best δ the
smallest coefficients win: the only cross-level picks that close were forms with huge coefficients (10^139 against
10^3 for +0.0001) that tie deep.

The planted column below has two levels: form A (entries 3, 4) holds 5 digits per step, its P, Q are coprime and its
denominator grows 7 digits per step (δ ≈ 5/7 − 1 = −0.29); form B (entries 1, 2, which share the factor 10^(4d)) holds
3 digits per step with a denominator of 3 digits per step (δ ≈ 0).
"""
import math
import random
from types import SimpleNamespace

import mpmath as mp
import pytest
import sympy as sp

from dreamer.configs import config
from dreamer.utils.identification import pipeline as pl

FAST = ((0, 0, 1, 1), (0, 0, 1, -1))         # (p, q) of form A (height 1)
SLOW = ((2, -1, 0, 0), (1, 2, 0, 0))         # (p, q) of form B (height 2)


def two_level_source(L, s_fast=5, s_slow=3, kappa=7, seed=1):
    """
    Exact integer columns a(d) = (a1, a2, a3, a4) of size 10^(kappa·d) with two planted forms of different levels.
    Form B: a1 = U·10^(kappa·d − m), a2 = round(θU)·10^(kappa·d − m) with U random of m = s_slow·d digits and
    (2 − θ)/(1 + 2θ) = L: it holds ≈ m digits, gcd(P, Q) ≥ 10^(kappa·d − m), reduced denominator ≈ 10^m.
    Form A: a3 = R random of kappa·d digits, a4 = round(φR) + noise of kappa·d − s_fast·d digits, (1 + φ)/(1 − φ) = L:
    it holds ≈ s_fast·d digits with a reduced denominator ≈ 10^(kappa·d).
    :param L: The target constant.
    :param s_fast: Digits per step of form A.
    :param s_slow: Digits per step of form B.
    :param kappa: Digits per step of the entries.
    :param seed: Seed of the random parts (one stream per depth, so every call returns the same columns).
    :return: The column source (depths → columns).
    """
    def source(depths):
        out = {}
        for d in depths:
            size, m, fast = kappa * d, s_slow * d, s_fast * d
            with mp.workdps(size + 50):
                lv = mp.mpf(sp.N(L, size + 50))
                theta, phi = (2 - lv) / (1 + 2 * lv), (lv - 1) / (lv + 1)
                rnd = random.Random(seed * 100003 + d)
                u = rnd.randrange(10 ** (m - 1), 10 ** m)
                r = rnd.randrange(10 ** (size - 1), 10 ** size)
                col = [u * 10 ** (size - m), int(mp.nint(theta * u)) * 10 ** (size - m), r,
                       int(mp.nint(phi * r)) + rnd.randrange(10 ** (size - fast - 1), 10 ** (size - fast))]
            out[d] = [sp.Integer(x) for x in col]
        return out
    return source


def _settings(**kw):
    kw.setdefault("required_digits", 200)
    return pl.IdentifySettings(depth_ladder=(100,), **kw)


@pytest.fixture(scope="module")
def planted():
    return two_level_source(sp.log(2))


class TestAcrossLevels:
    def test_slower_level_with_the_better_delta_is_stored(self, planted):
        """Form B (3 digits/step, δ ≈ 0) beats form A (5 digits/step, δ ≈ −0.28): before R97 the fastest level won."""
        r = pl.identify(planted, sp.log(2), _settings())
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.form == SLOW and r.delta > -0.01
        assert 290 < r.digits_fit < 310            # B's 3 digits per step at N = 100

    def test_the_fast_form_is_still_a_candidate(self, planted):
        """The other level's form passes every check too (so the choice, not the search, decides)."""
        assert pl.choose_best_delta(
            {d: pl.IntegerColumn.from_rationals(c) for d, c in planted([90, 95, 99, 100, 125]).items()},
            [FAST], sp.log(2), _settings(), 100).delta < -0.25

    def test_a_slower_level_must_hold_the_required_digits(self, planted):
        """R = 350 counted at the fit depth: B holds ≈ 302 at N, so only A is eligible (A holds ≈ 500)."""
        r = pl.identify(planted, sp.log(2), _settings(required_digits=350))
        assert r.reason == pl.Reason.IDENTIFIED and r.form == FAST

    def test_counted_at_the_delta_depth(self, planted):
        """R = 360 at the δ depth 125: B holds ≈ 377 there, so B is eligible and wins; R = 400: only A."""
        r = pl.identify(planted, sp.log(2), _settings(required_digits=360, required_digits_at="delta"))
        assert r.reason == pl.Reason.IDENTIFIED and r.form == SLOW
        r = pl.identify(planted, sp.log(2), _settings(required_digits=400, required_digits_at="delta"))
        assert r.reason == pl.Reason.IDENTIFIED and r.form == FAST

    def test_exact_eigen_levels_group_the_same_way(self, planted):
        """With exact levels (pFq / Meijer-G) each candidate is assigned to its nearest level; B still wins."""
        eigen = pl.EigenInfo(top_tie=False, unit_levels=(3.0, 5.0))
        r = pl.identify(planted, sp.log(2), _settings(), eigen=eigen)
        assert r.reason == pl.Reason.IDENTIFIED and r.form == SLOW

    def test_inside_the_window_the_smallest_coefficients(self, planted):
        """Window 1 (both levels within it): the smallest height wins, A (height 1) against B (height 2), although B's
        δ is higher by ≈ 0.28."""
        r = pl.identify(planted, sp.log(2), _settings(delta_window=1.0))
        assert r.reason == pl.Reason.IDENTIFIED and r.form == FAST


def _rep(joint_q, joint_p, delta):
    """A stand-in for a level representative: a joint form and its held-out δ."""
    return SimpleNamespace(joint=(tuple(joint_q), (tuple(joint_p),))), SimpleNamespace(delta=delta)


class TestWindow:
    """:func:`pipeline._best_delta_across_levels` alone (the last step of the choice)."""

    @staticmethod
    def _choose(pairs, window):
        held = {id(c): h for c, h in pairs}
        return pl._best_delta_across_levels([c for c, _ in pairs], lambda c: held[id(c)], window)

    def test_best_delta_outside_the_window(self):
        small = _rep((1, 1), (1, 2), -0.30)
        big = _rep((10 ** 5, 1), (1, 2), -0.20)
        assert self._choose([small, big], 0.005) is big[0]

    def test_inside_the_window_the_smallest_height(self):
        small = _rep((1, 1), (1, 2), -0.2040)
        big = _rep((10 ** 139, 1), (1, 2), -0.2039)
        assert self._choose([big, small], 0.005) is small[0]

    def test_zero_window_is_plain_best_delta(self):
        small = _rep((1, 1), (1, 2), -0.2040)
        big = _rep((10 ** 139, 1), (1, 2), -0.2039)
        assert self._choose([small, big], 0.0) is big[0]

    def test_no_delta_never_wins(self):
        none = _rep((1, 1), (1, 2), None)
        some = _rep((10 ** 9, 1), (1, 2), -0.9)
        assert self._choose([none, some], 0.005) is some[0]
        assert self._choose([none], 0.005) is none[0]

    def test_equal_height_ties_go_to_the_better_delta(self):
        a = _rep((7, 1), (1, 2), -0.2040)
        b = _rep((7, 2), (1, 2), -0.2030)
        assert self._choose([a, b], 0.005) is b[0]


class TestSetting:
    def test_defaults(self):
        """Pipeline and config default: 0.005 (the study's window)."""
        assert pl.IdentifySettings().delta_window == 0.005
        assert config.identification.FORM_CHOICE_DELTA_WINDOW == 0.005
        assert config.identification.get_configuration_descriptions()["FORM_CHOICE_DELTA_WINDOW"]

    @pytest.mark.parametrize("bad", [-0.001, "0.005", None, True, math.nan, math.inf])
    def test_validation(self, monkeypatch, bad):
        monkeypatch.setattr(config.identification, "FORM_CHOICE_DELTA_WINDOW", bad)
        with pytest.raises(ValueError, match="FORM_CHOICE_DELTA_WINDOW"):
            config.identification.validate()

    @pytest.mark.parametrize("good", [0, 0.0, 0.01, 1])
    def test_valid_values(self, monkeypatch, good):
        monkeypatch.setattr(config.identification, "FORM_CHOICE_DELTA_WINDOW", good)
        config.identification.validate()

    def test_handler_reads_the_knob(self, monkeypatch):
        """The handler's pipeline settings carry the configured window."""
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
        monkeypatch.setattr(config.identification, "FORM_CHOICE_DELTA_WINDOW", 0.02)
        assert TrajectoryAttributesHandler._identify_settings(None).delta_window == 0.02


class TestStoredRows:
    """Rows identified before R97 are not recomputed by a normal run (user 2026-12-24: "Do it only on a rerun. We don't
    want to generally always recompute"; option (b)): the Tier-1 version is unchanged and the window is not hashed
    (``KEEP_STORED_KNOBS``) — only a rerun (``system.REUSE_POLICY = 'recompute'``) re-identifies them."""

    def test_stored_rows_keep_their_fingerprint(self):
        from dataclasses import replace
        from dreamer.utils.storage import attribute_fingerprints as af
        knob = "identification.FORM_CHOICE_DELTA_WINDOW"
        meta = af.ATTRIBUTE_META[af.TIER1]
        assert knob in meta.config
        now = af.tier1_fingerprint(1000)
        old_meta = replace(meta, config=tuple(k for k in meta.config if k != knob))
        with pytest.MonkeyPatch.context() as m:
            m.setitem(af.ATTRIBUTE_META, af.TIER1, old_meta)
            before = af.tier1_fingerprint(1000)
        assert str(now) == str(before) and now.base == before.base

    def test_another_window_keeps_it_too(self, monkeypatch):
        from dreamer.utils.storage import attribute_fingerprints as af
        assert "identification.FORM_CHOICE_DELTA_WINDOW" in af.KEEP_STORED_KNOBS
        now = af.tier1_fingerprint(1000)
        monkeypatch.setattr(config.identification, "FORM_CHOICE_DELTA_WINDOW", 0.01)
        assert str(af.tier1_fingerprint(1000)) == str(now)

    def test_a_rerun_recomputes_them(self, monkeypatch):
        """REUSE_POLICY='recompute' folds the run id in: a row stored by an earlier run is stale."""
        from dreamer.utils.storage import attribute_fingerprints as af
        row = {"config_fingerprint": str(af.tier1_fingerprint(1000)), "delta": -0.5, "identified": True}
        assert af.tier1_is_fresh(row, 1000)
        monkeypatch.setattr(config.system, "REUSE_POLICY", "recompute")
        monkeypatch.setattr(config.system, "RUN_ID", "rerun-r97", raising=False)
        assert not af.tier1_is_fresh(row, 1000)
