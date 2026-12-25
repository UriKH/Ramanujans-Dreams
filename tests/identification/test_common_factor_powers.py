"""R95 ``lampq``: one relation LLL per plateau end of each deep prime power (``identification.COMMON_FACTOR_POWERS``).

User 2026-12-25: "delta must never become worse. If lampq only improves results and when it does it takes a bit more
runtime then adding it is good ... So please do implement it ... Run some tests to ensure it is completely safe for
usage."  Study: ``context/investigations/search_speed/r97_form_choice/r95_prime_power/COST.md`` (plateau ends from a
valuation, tests on the projected column, exact gate; −63 % of the prototype's cost, same δ).

Some forms share a deep power ℓ^e of one small prime (e far above every entry's valuation): kite cache …7c7556 2^91 193
against entries ≤ 2^43 991.  Their tiny kernel vectors W of Λ_e = {v : v·a ≡ 0 mod ℓ^e} persist exactly up to
e = v_ℓ(gcd(W·a)) — the plateau end, read from the walk alone — and one relation LLL inside the exact Λ there returns
the form.  The step runs after the level choice and replaces the stored form only by one with a higher δ and a reduced
denominator smaller by more than the digit margin, so a row's δ never drops.
"""
import random

import pytest
import sympy as sp

from dreamer.configs import config
from dreamer.utils.identification import common_factor as cf
from dreamer.utils.identification import pipeline as pl


class TestSetting:
    def test_default_on_in_the_config_off_in_the_pipeline(self):
        assert config.identification.COMMON_FACTOR_POWERS is True
        assert pl.IdentifySettings().common_factor_powers is False

    @pytest.mark.parametrize("bad", ["yes", 1, None])
    def test_validated(self, monkeypatch, bad):
        monkeypatch.setattr(config.identification, "COMMON_FACTOR_POWERS", bad)
        with pytest.raises((ValueError, TypeError)):
            config.identification.validate()

    def test_stored_rows_kept(self):
        """Like COMMON_FACTOR_SEARCH: a declared Tier-1 input that is not hashed (stored rows only on a rerun)."""
        from dreamer.utils.storage import attribute_fingerprints as af
        assert "identification.COMMON_FACTOR_POWERS" in af.KEEP_STORED_KNOBS
        assert "identification.COMMON_FACTOR_POWERS" in af.ATTRIBUTE_META[af.TIER1].config

    def test_handler_passes_it(self, monkeypatch):
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
        for v in (True, False):
            monkeypatch.setattr(config.identification, "COMMON_FACTOR_POWERS", v)
            assert TrajectoryAttributesHandler._identify_settings(None).common_factor_powers is v


def planted_2adic(E=3000, digits=3000, seed=3):
    """
    A content-free column a (k = 4) with w1 = (1, −1, 1, 0) and w2 = (0, 1, −1, 1) both ≡ 0 mod 2^E and
    v_2(gcd(w1·a, w2·a)) = E exactly; the entries x, y are odd.
    :param E: The plateau end.
    :param digits: Size of the entries.
    :param seed: Random seed.
    :return: (a, E).
    """
    rnd = random.Random(seed)
    x = rnd.randrange(10 ** (digits - 1), 10 ** digits) | 1
    y = rnd.randrange(10 ** (digits - 1), 10 ** digits) | 1
    r1 = rnd.randrange(10 ** 50, 10 ** 51) | 1
    r2 = rnd.randrange(10 ** 50, 10 ** 51) | 1
    z = 2 ** E * r1 - x + y
    u = 2 ** E * r2 - y + z
    return [x, y, z, u], E


#: Past v_2(gcd(W·a)) = E, finite-index sublattices of W (e.g. {2·w1, w2}) stay tiny (≤ 10^(t)): the count of tiny
#: vectors drops — the recorded end — at most ≈ r·TINY_SLACK / log10 2 exponents later (the study's plateau end).
SLACK = int(2 * cf.TINY_SLACK / 0.30103) + 2


class TestPlateaus:
    def test_end_from_the_valuation(self):
        a, E = planted_2adic()
        ends = cf.prime_power_plateaus(a, 2, 200, 20000, 1e-7)
        assert len(ends) == 1
        (e, W), = ends
        assert E <= e <= E + SLACK
        assert len(W) == 2
        assert all(sum(v * x for v, x in zip(w, a)) % 2 ** e == 0 for w in W)
        assert any(sum(v * x for v, x in zip(w, a)) % 2 ** (e + 1) for w in W)

    def test_projected_tests_agree_with_full_ones(self):
        for seed in (5, 6, 8):
            a, E = planted_2adic(seed=seed)
            full = cf.prime_power_plateaus(a, 2, 200, 20000, 1e-7, project=False)
            proj = cf.prime_power_plateaus(a, 2, 200, 20000, 1e-7)
            assert [e for e, _ in full] == [e for e, _ in proj]
            assert E <= proj[0][0] <= E + SLACK

    def test_no_structure_no_plateau(self):
        rnd = random.Random(7)
        a = [rnd.randrange(10 ** 2999, 10 ** 3000) | 1 for _ in range(4)]
        assert cf.prime_power_plateaus(a, 2, 200, 20000, 1e-7) == []

    def test_cap(self):
        """No end above the proved cap: a plateau reaching it ends at the cap."""
        a, E = planted_2adic()
        assert [e for e, _ in cf.prime_power_plateaus(a, 2, 200, E - 100, 1e-7)] == [E - 100]


def _pfq_row(p, q, z, start, direction, constant):
    from ramanujantools import Position
    from ramanujantools.cmf import pFq
    from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
    cmf = pFq(p, q, sp.Rational(z))
    syms = list(cmf.matrices.keys())
    h = TrajectoryAttributesHandler.from_cmf(
        cmf, Position({x: int(v) for x, v in zip(syms, direction)}),
        Position({x: sp.sympify(v) for x, v in zip(syms, start)}), constant=constant, walk_type=2)
    return h._identification()


#: Rows of the study (``r95_prime_power/out/pq_valp_*.jsonl``; δ with `lampc` alone / with `lampq`, deep-checked).
ROWS = {
    "3F2(1/2) #56": ((3, 2, "1/2", ["10", "0", "9", "12", "2"], [9, -1, 8, 10, 1], sp.log(2)), -0.5852, -0.4028),
    "4F3(1/2) #96": ((4, 3, "1/2", ["2", "3", "3", "-2", "1", "0", "5"], [1, 2, 2, -3, -1, -1, 4], sp.log(2)),
                     -0.6016, -0.4770),
    "3F2(-1/3) #11": ((3, 2, "-1/3", ["11/2", "1", "-17/2", "19/2", "-7/2"], [5, 0, -9, 9, -5],
                       sp.pi / sp.sqrt(3)), -0.6875, -0.5866),
}


class TestRealRows:
    """Three CMFs (usual route: RT CMF → handler): the deep-power form is stored with the setting on; off keeps the
    cells-only form; on is never below off."""

    @pytest.mark.parametrize("name", list(ROWS))
    def test_better_delta_and_never_lower(self, monkeypatch, name):
        import mpmath
        args, d_off, d_on = ROWS[name]
        dps = mpmath.mp.dps
        monkeypatch.setattr(config.identification, "COMMON_FACTOR_SEARCH", "cells")
        monkeypatch.setattr(config.identification, "COMMON_FACTOR_POWERS", False)
        off = _pfq_row(*args)
        monkeypatch.setattr(config.identification, "COMMON_FACTOR_POWERS", True)
        on = _pfq_row(*args)
        assert mpmath.mp.dps == dps
        assert off.reason == on.reason == pl.Reason.IDENTIFIED
        assert off.delta == pytest.approx(d_off, abs=2e-3)
        assert on.delta == pytest.approx(d_on, abs=2e-3)
        assert on.delta >= off.delta
