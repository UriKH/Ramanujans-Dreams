"""R97: the form stored per trajectory is the one with the best δ, across convergence levels.

User 2026-12-24: "We always want to store the form which gives the best delta for the ray (provided by the LLL
identification process)."  Study: ``context/investigations/search_speed/r97_form_choice/README.md`` (rule ``LV``).

The "level" choice keeps RD's rule inside each convergence level (smallest reduced denominator at 1.25N, else the
smallest coefficients; in a level that rule never lost δ deep) and then takes the level representative with the
highest δ at 1.25N.  A slower level can have the higher δ: its P, Q share a large common factor, so its reduced
denominator grows more slowly (kite …d4a04: 11.57 against 12.74 digits/step, δ −0.394 against −0.506).  The smaller
coefficients break only an exact tie of δ — no δ window (user 2026-12-24: "Coefficients of 11 digits are completely
fine. We need to choose the best delta ones. The LLL identification should already remove the 1000s of digits of
coefficients forms we want to ignore"; the δ windows are for the shard best and the micro-climb only).

The planted column below has two levels: form A (entries 3, 4) holds 5 digits per step, its P, Q are coprime and its
denominator grows 7 digits per step (δ ≈ 5/7 − 1 = −0.29); form B (entries 1, 2, which share the factor 10^(4d)) holds
3 digits per step with a denominator of 3 digits per step (δ ≈ 0).
"""
import dataclasses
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

    def test_the_smaller_coefficients_never_beat_a_better_delta(self, planted):
        """A (height 1, δ ≈ −0.28) against B (height 2, δ ≈ 0): B, however small the coefficients of A."""
        r = pl.identify(planted, sp.log(2), _settings())
        assert r.reason == pl.Reason.IDENTIFIED and r.form == SLOW


class TestCertifiedCache:
    """R106 (certified cache, item A): a cached form certified at the top exact eigen level stops the search only above
    the top level; the eigen rungs below it still run under the "level" ranking, so the stored form is the same with
    or without the shard cache (before: a cached FAST form was certified and stored, δ −0.29, against SLOW, δ ≈ 0)."""

    EIGEN = pl.EigenInfo(top_tie=False, unit_levels=(3.0, 5.0))

    def test_premise_the_cached_fast_form_is_certified(self, planted, monkeypatch):
        calls = []
        orig = pl._certified_top_level
        monkeypatch.setattr(pl, "_certified_top_level", lambda *a, **k: calls.append(orig(*a, **k)) or calls[-1])
        pl.identify(planted, sp.log(2), _settings(), cached_forms=[FAST], eigen=self.EIGEN)
        assert calls == [True]

    @pytest.mark.parametrize("cached", [[FAST], [SLOW]], ids=["cached_A", "cached_B"])  # (an id "slow" would mark it slow)
    def test_cache_does_not_change_the_stored_form(self, planted, cached):
        ref = pl.identify(planted, sp.log(2), _settings(), eigen=self.EIGEN)
        r = pl.identify(planted, sp.log(2), _settings(), cached_forms=cached, eigen=self.EIGEN)
        assert ref.reason == r.reason == pl.Reason.IDENTIFIED
        assert r.form == ref.form == SLOW
        assert r.delta == pytest.approx(ref.delta, abs=1e-12)


def _rep(joint_q, joint_p, delta):
    """A stand-in for a level representative: a joint form and its held-out δ."""
    return SimpleNamespace(joint=(tuple(joint_q), (tuple(joint_p),))), SimpleNamespace(delta=delta)


class TestTieBreak:
    """:func:`pipeline._best_delta_across_levels` alone (the last step of the choice): the best δ; the smaller
    coefficients only for an exact tie."""

    @staticmethod
    def _choose(pairs):
        held = {id(c): h for c, h in pairs}
        return pl._best_delta_across_levels([c for c, _ in pairs], lambda c: held[id(c)])

    def test_best_delta_wins_by_any_amount(self):
        small = _rep((1, 1), (1, 2), -0.2040)
        big = _rep((10 ** 11, 1), (1, 2), -0.2039)
        assert self._choose([small, big]) is big[0]

    def test_4f3_19_like_gap(self):
        """The 4F3(½) #19 pair (seeded cache, cells off): δ −0.11893 at H 10^11.06 against −0.12376 at H 10^10.1 —
        the better δ, not the smaller coefficients."""
        better = _rep((10 ** 11, 1), (1, 2), -0.11893)
        smaller = _rep((10 ** 10, 1), (1, 2), -0.12376)
        assert self._choose([smaller, better]) is better[0]

    def test_exact_tie_goes_to_the_smaller_height(self):
        small = _rep((1, 1), (1, 2), -0.2040)
        big = _rep((10 ** 5, 1), (1, 2), -0.2040)
        assert self._choose([big, small]) is small[0]

    def test_no_delta_never_wins(self):
        none = _rep((1, 1), (1, 2), None)
        some = _rep((10 ** 9, 1), (1, 2), -0.9)
        assert self._choose([none, some]) is some[0]
        assert self._choose([none]) is none[0]


class TestNoWindowKnob:
    def test_the_knob_is_gone(self):
        """No δ window in the form choice: no setting, no pipeline field."""
        assert not hasattr(config.identification, "FORM_CHOICE_DELTA_WINDOW")
        assert "delta_window" not in {f.name for f in dataclasses.fields(pl.IdentifySettings)}
        from dreamer.utils.storage import attribute_fingerprints as af
        assert "identification.FORM_CHOICE_DELTA_WINDOW" not in af.ATTRIBUTE_META[af.TIER1].config
        assert "identification.FORM_CHOICE_DELTA_WINDOW" not in af.KEEP_STORED_KNOBS


class TestRealRow:
    """4F3(½) wp #19 (``context/investigations/search_speed/r97_form_choice/impl/shortcut/``): with the shard cache
    holding main's form (δ −0.11893, H 10^11.06) and the common-factor cells off, the certified-cache path also offers
    a form with δ −0.12376 (H 10^10.1); a 0.005 window stored that one.  The best δ must be kept."""

    def test_4f3_19_keeps_the_better_delta(self, monkeypatch):
        from ramanujantools import Position
        from ramanujantools.cmf import pFq as rt_pFq
        from dreamer.utils.schemes.searchable import FrequencyList
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
        monkeypatch.setattr(config.identification, "COMMON_FACTOR_SEARCH", "off")
        seed = ((7788091, 158631113, 3450944031, 79902122689), (11235840, 228856320, 4978659840, 115274396160))
        cache = FrequencyList(max_size=100)
        cache.append(tuple(tuple(sp.Integer(x) for x in v) for v in seed))
        shard = SimpleNamespace(cache=cache, joint_forms_cache={})
        cmf = rt_pFq(4, 3, sp.Rational(1, 2))
        syms = list(cmf.matrices.keys())
        h = TrajectoryAttributesHandler.from_cmf(
            cmf, Position(dict(zip(syms, map(sp.Integer, (0, 0, 1, 6, 0, -1, -6))))),
            Position(dict(zip(syms, map(sp.Integer, (1, 1, 2, 7, 2, 0, -5))))), constant=sp.log(2), walk_type=2,
            searchable=shard)
        r = h._identification()
        assert r.reason == pl.Reason.IDENTIFIED
        assert r.delta == pytest.approx(-0.118926, abs=2e-4)


class TestStoredRows:
    """Rows identified before R97 are not recomputed by a normal run (user 2026-12-24: "Do it only on a rerun. We don't
    want to generally always recompute"; option (b)): the Tier-1 version is unchanged — only a rerun
    (``system.REUSE_POLICY = 'recompute'``) re-identifies them."""

    def test_tier1_version_not_bumped(self):
        from dreamer.utils.storage import attribute_fingerprints as af
        assert af.ATTRIBUTE_META[af.TIER1].version == 9

    def test_a_rerun_recomputes_them(self, monkeypatch):
        """REUSE_POLICY='recompute' folds the run id in: a row stored by an earlier run is stale."""
        from dreamer.utils.storage import attribute_fingerprints as af
        row = {"config_fingerprint": str(af.tier1_fingerprint(1000)), "delta": -0.5, "identified": True}
        assert af.tier1_is_fresh(row, 1000)
        monkeypatch.setattr(config.system, "REUSE_POLICY", "recompute")
        monkeypatch.setattr(config.system, "RUN_ID", "rerun-r97", raising=False)
        assert not af.tier1_is_fresh(row, 1000)


TOP = ((1, 1, 0, 0), (1, -1, 0, 0))          # (p, q) of the genuine top-level form A
TUNED = ((1, 1, 10 ** 60 + 7, 1), (1, -1, 0, 0))   # A + a column dependence of height 10^60


def tuned_copy_source(L, kappa=7, s_fast=5, extra=15, gcd_mod=7 ** 5, fit=100, held=125, seed=1):
    """
    Exact columns a(d) = (a1, a2, a3, a4) where the tuned copy T = A + d_c of the genuine form A holds ``extra`` more
    digits than A at the fit depth only (kite cache …ffbd3e5f: the 10^3.1 form plus a multiple of a column dependence,
    10.8 extra digits at N, the same digits from 1.25N on, +0.0001 δ from a chance gcd).
    A: P = a1 + a2, Q = a1 − a2, holding ≈ s_fast·d digits.  The dependence d_c = (0, 0, c, 1), c = 10^60 + 7:
    d_c·a = t with t ≈ −(P − LQ)(1 − 10^−extra) at the fit depth (T's error shrinks by 10^extra there) and
    |t| ≈ |P − LQ|·10^−15 elsewhere (T holds A's digits).  At the held-out depth Q is divisible by ``gcd_mod`` and so is
    P + t: T's reduced denominator is smaller, so its δ is higher there — the "gcd noise" of the real row.
    :param L: The target constant.
    :param kappa: Digits per step of the entries.
    :param s_fast: Digits per step of A.
    :param extra: Extra digits of T at the fit depth.
    :param gcd_mod: Common factor planted in T's P, Q at the held-out depth.
    :param fit: The fit depth.
    :param held: The held-out depth.
    :param seed: Seed of the random parts (one stream per depth).
    :return: The column source (depths → columns).
    """
    c = TUNED[0][2]

    def source(depths):
        out = {}
        for d in depths:
            size, fast = kappa * d, s_fast * d
            with mp.workdps(size + 80):
                lv = mp.mpf(sp.N(L, size + 80))
                phi = (lv - 1) / (lv + 1)
                rnd = random.Random(seed * 100003 + d)
                a1 = rnd.randrange(10 ** (size - 1), 10 ** size)
                a2 = int(mp.nint(phi * a1)) + rnd.randrange(10 ** (size - fast - 1), 10 ** (size - fast))
                if d == held:
                    a2 += (a1 - a2) % gcd_mod
                p, q = a1 + a2, a1 - a2
                err = mp.mpf(p) - lv * q
                if d == fit:
                    t = int(mp.nint(-err * (1 - mp.mpf(10) ** -extra)))
                else:
                    t = int(mp.nint(err * mp.mpf(10) ** -15 * rnd.choice((1, -1))))
                    if d == held:
                        t += (-(p + t)) % gcd_mod
                a3 = rnd.randrange(10 ** (size - 61), 10 ** (size - 60))
                out[d] = [sp.Integer(x) for x in (a1, a2, a3, -c * a3 + t)]
        return out
    return source


@pytest.fixture(scope="module")
def tuned():
    return tuned_copy_source(sp.log(2))


class TestTunedCopy:
    """A candidate that holds the top level's digits on the held-out column is the top level's form, tuned at N: its
    gain N → 1.25N is low only because its digits at N are inflated.  It is not a slower level, so it never replaces
    the top level's form by δ (``context/investigations/search_speed/r97_form_choice/big_coeff/README.md``)."""

    def test_premise(self, tuned):
        """T passes every check, holds 15 more digits than A at N and has the higher δ at 1.25N."""
        cols = {d: pl.IntegerColumn.from_rationals(c) for d, c in tuned([90, 95, 99, 100, 125]).items()}
        a = pl.choose_best_delta(cols, [TOP], sp.log(2), _settings(), 100)
        t = pl.choose_best_delta(cols, [TUNED], sp.log(2), _settings(), 100)
        assert a.reason == t.reason == pl.Reason.IDENTIFIED
        assert 14 < t.digits_fit - a.digits_fit < 16
        assert t.delta > a.delta

    def test_the_top_level_form_is_stored(self, tuned):
        r = pl.identify(tuned, sp.log(2), _settings())
        assert r.reason == pl.Reason.IDENTIFIED and r.form == TOP

    def test_also_when_the_cache_offers_the_tuned_copy(self, tuned):
        r = pl.identify(tuned, sp.log(2), _settings(), cached_forms=[TUNED])
        assert r.reason == pl.Reason.IDENTIFIED and r.form == TOP


def _cols(source, depth=100):
    """The columns the consolidation pass stores for a row at fit depth ``depth`` (convergence depths, N−1, N, 1.25N)."""
    depths = sorted({round(f * depth) for f in _settings().convergence_fractions} | {depth - 1, depth,
                                                                                      round(1.25 * depth)})
    return {d: pl.IntegerColumn.from_rationals(c) for d, c in source(depths).items()}


class TestConsolidationTunedCopy:
    """R106 (B): the shard consolidation pass (:func:`pipeline.choose_best_delta`) takes the highest δ among the forms
    that pass the checks and are not a tuned copy (user 2026-12-31: "never tuned copy, it should take the best delta
    form that passes the checks").  A tuned copy holds another form's digits on the held-out column (within the margin)
    while its digits at N exceed that form's by more than the margin."""

    def test_the_tuned_copy_is_not_offered_to_the_top_row(self, tuned):
        r = pl.choose_best_delta(_cols(tuned), [TUNED], sp.log(2), _settings(), 100, own=TOP)
        assert r.reason != pl.Reason.IDENTIFIED and r.form is None

    def test_without_the_own_form_nothing_changes(self, tuned):
        """No own form given (other callers): the plain highest δ, the tuned copy included."""
        r = pl.choose_best_delta(_cols(tuned), [TUNED], sp.log(2), _settings(), 100)
        assert r.reason == pl.Reason.IDENTIFIED and r.form == TUNED

    def test_a_slower_level_with_the_better_delta_is_still_taken(self, planted):
        """Own form A (5 digits/step, δ ≈ −0.28); offered B (3 digits/step, δ ≈ 0) holds far fewer held-out digits."""
        r = pl.choose_best_delta(_cols(planted), [SLOW], sp.log(2), _settings(), 100, own=FAST)
        assert r.reason == pl.Reason.IDENTIFIED and r.form == SLOW and r.delta > -0.01

    def test_consolidate_row_keeps_the_top_form(self, tuned, tmp_path):
        """The pass end to end on one row file: the TOP row offered TUNED gets no patch; offered SLOW-like forms are
        covered above.  Before R106 (B) it was patched to TUNED (δ −0.2852 → −0.2824)."""
        import pickle
        from dreamer.search.searchers import shard_consolidation as sc
        cols = _cols(tuned)
        own = pl.choose_best_delta(cols, [TOP], sp.log(2), _settings(), 100)
        assert own.form == TOP
        rec = {"trajectory_id": "t", "constant": "log2", "fit_depth": 100,
               "form": [list(TOP[0]), list(TOP[1])], "delta": own.delta,
               "columns": {d: (list(c.a), c.denominator) for d, c in cols.items()}, "settings": _settings(),
               "unit_levels": None, "dependences": None}
        path = tmp_path / "t__log2.pkl"
        path.write_bytes(pickle.dumps(rec))
        table = {"log2": ([sc._canon(TUNED), sc._canon(TOP)], sp.log(2))}
        assert sc._consolidate_row((str(path), table, (sc._canon(TOP), float(own.delta)))) is None

    def test_consolidate_row_takes_the_slower_level(self, planted, tmp_path):
        import pickle
        from dreamer.search.searchers import shard_consolidation as sc
        cols = _cols(planted)
        own = pl.choose_best_delta(cols, [FAST], sp.log(2), _settings(), 100)
        rec = {"trajectory_id": "t", "constant": "log2", "fit_depth": 100,
               "form": [list(FAST[0]), list(FAST[1])], "delta": own.delta,
               "columns": {d: (list(c.a), c.denominator) for d, c in cols.items()}, "settings": _settings(),
               "unit_levels": None, "dependences": None}
        path = tmp_path / "t__log2.pkl"
        path.write_bytes(pickle.dumps(rec))
        table = {"log2": ([sc._canon(SLOW), sc._canon(FAST)], sp.log(2))}
        patch = sc._consolidate_row((str(path), table, (sc._canon(FAST), float(own.delta))))
        assert patch is not None and patch["delta"] > -0.01

    def test_a_tuned_copy_of_another_offered_form_is_dropped(self, tuned):
        """No own form to compare with: TUNED and TOP both offered → TOP."""
        r = pl.choose_best_delta(_cols(tuned), [TUNED, TOP], sp.log(2), _settings(), 100)
        assert r.reason == pl.Reason.IDENTIFIED and r.form == TOP


class TestIsTunedCopy:
    """The shape the pass rejects, against another form with 100 digits at N, 125 held-out digits and height 10^3
    (margin 10)."""

    @pytest.mark.parametrize("fit, held, height, expected", [
        (115.0, 125.0, 10 ** 40, True),     # same held-out digits, 15 extra at N, larger coefficients (planted copy)
        (101.7, 125.0, 10 ** 40, False),    # 1.7 extra: noise (the largest seen in stored runs)
        (100.0, 125.0, 10 ** 40, False),    # same digits
        (109.6, 125.0, 10 ** 40, False),    # inflation within the margin
        (116.0, 145.0, 10 ** 40, False),    # holds more held-out digits: a better form, not a copy
        (60.0, 75.0, 10 ** 40, False),      # another level
        (115.0, 125.0, 10 ** 2, False),     # smaller coefficients: extra digits cannot come from tuning
    ])
    def test_shape(self, fit, held, height, expected):
        assert pl._is_tuned_copy((fit, held, height), (100.0, 125.0, 10 ** 3), factor=1.25, margin=10.0) is expected
