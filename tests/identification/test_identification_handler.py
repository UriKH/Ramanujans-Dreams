"""Integration: the trajectory handler identifies with the LLL pipeline (``identification.ENGINE = "lll"``, default).

LIReC stays available behind the flag (``"lirec"``) for comparison until the user decides to remove it.  Stored rows
carry the identification reason, the δ depth and the code version (commit, dirty flag, ramanujantools version) so a
result can be reproduced exactly.
"""
import json
import pytest
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer.configs import config
from dreamer.utils.storage.dtos import TrajectoryDTO
from dreamer.utils.storage.frequency_list import FrequencyList
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler, build_trajectory_dtos
from identification_cases import DIR_A, START_A, STRONG_A, WEAK_A


class _Shard:
    def __init__(self, forms=()):
        self.cache = FrequencyList(max_size=100)
        for f in forms:
            self.cache.append(f)


def _handler(constant=sp.log(2), searchable=None):
    cmf = rt_pFq(3, 2, sp.Rational(1, 2))
    syms = list(cmf.matrices.keys())

    def pos(t):
        return Position(dict(zip(syms, map(sp.Rational, t))))

    return TrajectoryAttributesHandler.from_cmf(cmf, pos(DIR_A), pos(START_A), constant=constant, walk_type=1,
                                                searchable=searchable)


def _canon(form):
    p, q = (tuple(int(x) for x in f) for f in form)
    s = 1 if next(x for x in p + q if x) > 0 else -1
    return tuple(s * x for x in p), tuple(s * x for x in q)


def test_identification_section_holds_every_lll_knob():
    """All LLL knobs live in their own config section (user, 2026-11-20) with descriptions; defaults lll / level /
    line margin 10."""
    sec = config.identification
    assert sec.ENGINE == "lll" and sec.RANKING == "level" and sec.LINE_MARGIN == 10.0
    for knob in ("ENGINE", "REQUIRED_DIGITS", "DEPTH_LADDER", "DELTA_DEPTH_FACTOR",
                 "ALPHA", "MAX_LATTICES", "RANKING", "LINE_MARGIN", "DIGIT_MARGIN"):
        assert hasattr(sec, knob) and sec.get_configuration_descriptions()[knob]
    assert "identification" in config.SECTION_ORDER


def test_handler_follows_the_section(monkeypatch):
    """The handler reads REQUIRED_DIGITS / REQUIRED_DIGITS_AT (2000 on the ladder 1000, 2000, 4000: case A holds ≈ 1814
    at 1000 and ≈ 2270 at 1250 → counted at the fit depth: fit at 2000, δ at 2500; counted at the δ depth: δ at 1250)
    and LINE_MARGIN (None = report only).  The ladder is set explicitly: the test is about the knobs being read, not
    the defaults."""
    assert _handler()._identify_settings().line_margin == 10.0
    monkeypatch.setattr(config.identification, "LINE_MARGIN", None)
    assert _handler()._identify_settings().line_margin is None
    monkeypatch.setattr(config.identification, "DEPTH_LADDER", (1000, 2000, 4000))
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", 2000)
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS_AT", "fit")
    h = _handler()
    assert h.identified() and h.delta_depth() == 2500
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS_AT", "delta")
    h = _handler()
    assert h.identified() and h.delta_depth() == 1250


class TestLLLEngine:
    def test_strong_form_and_delta_at_1000(self):
        """Case A through the handler at the default search depth (R85: fit 800): strong form, δ −0.2252 at the
        held-out depth 1000 (−0.2255 at 1250 with the old fit depth 1000)."""
        h = _handler()
        assert h.identified()
        assert _canon((h.p_vector(), h.q_vector())) == _canon(STRONG_A)
        assert h.delta() == pytest.approx(-0.2252, abs=1e-3)
        assert h.identification_reason() == "identified"
        assert h.delta_depth() == 1000

    def test_analysis_depth_reaches_the_handler(self, monkeypatch):
        """R85: inside a separate analysis-stage depth (fit 600, an optional setting) the handler fits at 600 and reads
        δ at 750 (−0.2230); after it, the search depth again (δ at 1000)."""
        from dreamer.configs import config
        from dreamer.configs.analysis import analysis_identification_depth
        monkeypatch.setattr(config.analysis, "IDENTIFICATION_DEPTH_LADDER", (600, 1200, 2400))
        monkeypatch.setattr(config.analysis, "IDENTIFICATION_REQUIRED_DIGITS", 600)
        with analysis_identification_depth():
            h = _handler()
            assert h.identified() and _canon((h.p_vector(), h.q_vector())) == _canon(STRONG_A)
            assert h.delta_depth() == 750
            assert h.delta() == pytest.approx(-0.2230, abs=1e-3)
        assert _handler().delta_depth() == 1000

    def test_wrong_constant(self):
        """log 3 on a log 2 trajectory: not identified, δ −inf, no p/q, reason "no form"."""
        h = _handler(constant=sp.log(3))
        assert not h.identified() and h.delta() == float("-inf")
        assert h.p_vector() is None and h.identification_reason() == "no form"

    def test_shard_cache_is_a_start_not_a_shortcut(self):
        """P4: a cached weak form is upgraded to the strong form, and the strong form is added to the cache."""
        shard = _Shard([tuple(map(tuple, WEAK_A))])
        h = _handler(searchable=shard)
        assert _canon((h.p_vector(), h.q_vector())) == _canon(STRONG_A)
        assert any(_canon(f) == _canon(STRONG_A) for f in shard.cache.values())


def test_lirec_engine_behind_the_flag(monkeypatch):
    """LIReC as the engine (R42 MAINCALLS-G: main's calls, δ at the fit depth).  On case A it finds the weak form of the
    column's near-dependence (17, −10, 1), as main's LIReC does — main returns the equivalent representative
    (13, −2, 0)/(19, −3, 0), δ −0.772 at 1000; both converge at ≈ 0.53 digits/step — while LLL finds the strong form
    (δ −0.225).  User 2026-12-01 accepted this (option (a)): LIReC is the fallback; the dependence-residual query of
    the bilinear prototypes (IDEAS_INDEX A21) targets this case.  The ladder (1000, 2000, 4000) and 1000 digits are set
    explicitly (the defaults before R85), so the comparison with main stays at main's depths."""
    monkeypatch.setattr(config.identification, "ENGINE", "lirec")
    monkeypatch.setattr(config.identification, "DEPTH_LADDER", (1000, 2000, 4000))
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", 1000)
    h = _handler()
    assert h.identified() and _canon((h.p_vector(), h.q_vector())) == _canon(((4, -8, 1), (-2, -7, 1)))
    assert h.delta_depth() == 2000 and h.delta() == pytest.approx(-0.7728, abs=3e-3)


class TestStoredRow:
    def test_row_carries_reason_delta_depth_and_code_version(self):
        """Stored rows carry the reason, δ depth, digits, line deficit and code version (reproducibility)."""
        h = _handler()
        (dto,) = build_trajectory_dtos(h, cmf_id="c", shard_id="s", cmf_name="3F2", shard_encoding_str="e",
                                       start=h._start_point, direction=h._trajectory, constants=[sp.log(2)])
        assert dto.identify_reason == "identified" and dto.delta_depth == 1000     # R85: fit 800, δ at 1000
        assert dto.identify_digits > 800
        assert dto.identify_line_deficit is not None and abs(dto.identify_line_deficit) < 20
        # R71: the digit slope between the fit depth (800) and the δ depth; a genuine form's line ≈ D(N)/N
        assert dto.measured_digits_per_step == pytest.approx(dto.identify_digits / 800, rel=0.05)
        assert TrajectoryDTO.from_dict(json.loads(dto.to_json_line())).measured_digits_per_step == \
            dto.measured_digits_per_step
        assert "ramanujantools" in dto.code_version
        assert {"commit", "dirty"} <= set(dto.code_version) or dto.code_version.get("commit") is None
        line = dto.to_json_line()
        assert '"identify_reason"' in line and '"code_version"' in line

    def test_tier1_fingerprint_version_bumped(self):
        """Stored δ changes with the LLL engine → old rows must be recomputed (Tier-1 v5)."""
        from dreamer.utils.storage.attribute_fingerprints import ATTRIBUTE_META, TIER1
        meta = ATTRIBUTE_META[TIER1]
        assert meta.version >= 5
        for knob in ("identification.ENGINE", "identification.REQUIRED_DIGITS", "identification.DEPTH_LADDER",
                     "identification.LINE_MARGIN",
                     "identification.DELTA_DEPTH_FACTOR", "identification.ALPHA", "identification.MAX_LATTICES"):
            assert knob in meta.config


def test_negated_constant_has_the_same_delta():
    """LLL engine: −L is identified by (−p, q) with the same δ (the earlier negative-constant fix, now for LLL)."""
    plus, minus = _handler(), _handler(constant=-sp.log(2))
    assert plus.identified() and minus.identified()
    assert minus.delta() == pytest.approx(plus.delta(), abs=1e-12)


class TestEigenSwitch:
    """``identification.EIGEN``: 'auto' (default) uses eigenvalues only for CMFs with a specialised function (pFq);
    'off' never; 'force' computes them for any CMF (generic exact path)."""

    @staticmethod
    def _count(monkeypatch):
        from dreamer.utils.identification import eigen
        calls = {"pfq": 0, "generic": 0}
        real_pfq, real_gen = eigen.poincare_polynomial, eigen.poincare_polynomial_from_matrix

        def pfq(*a, **k):
            calls["pfq"] += 1
            return real_pfq(*a, **k)

        def gen(*a, **k):
            calls["generic"] += 1
            return real_gen(*a, **k)

        monkeypatch.setattr(eigen, "poincare_polynomial", pfq)
        monkeypatch.setattr(eigen, "poincare_polynomial_from_matrix", gen)
        return calls

    @staticmethod
    def _gompertz():
        from ramanujantools.cmf.meijer_g import MeijerG
        cmf = MeijerG(0, 2, 2, 1, 1)
        keys = list(cmf.matrices.keys())
        return TrajectoryAttributesHandler.from_cmf(cmf, Position(dict(zip(keys, (1, 1, 0)))),
                                                    Position(dict(zip(keys, (1, 1, 0)))),
                                                    constant=-sp.E * sp.Ei(-1), walk_type=1)

    def test_auto_covers_pfq_and_meijer_g(self, monkeypatch):
        """'auto' computes the exact polynomial for pFq and, since R55, for Meijer-G (the gated entry point)."""
        calls = self._count(monkeypatch)
        assert config.identification.EIGEN == "auto"
        _handler().identified()
        assert calls["pfq"] == 1                      # (the exact path builds on the generic matrix routine)
        calls.update(pfq=0, generic=0)
        h = self._gompertz()
        h.identified()
        assert calls["pfq"] == 1
        assert h.identification_reason() == "sub-exponential convergence (top eigenvalue tie)"

    def test_off(self, monkeypatch):
        """'off' never computes eigen data."""
        calls = self._count(monkeypatch)
        monkeypatch.setattr(config.identification, "EIGEN", "off")
        _handler().identified()
        assert calls == {"pfq": 0, "generic": 0}

    def test_force_runs_for_meijer_g(self, monkeypatch):
        """Gompertz (1,1,0)/(1,1,0) has an exact eigenvalue tie (χ = (λ − (n+1))²): stopped before LLL as
        sub-exponential convergence (R55; it converges like e^{−4√n}, δ_N → −1)."""
        calls = self._count(monkeypatch)
        monkeypatch.setattr(config.identification, "EIGEN", "force")
        h = self._gompertz()
        assert not h.identified() and calls["pfq"] + calls["generic"] >= 1
        assert h.identification_reason() == "sub-exponential convergence (top eigenvalue tie)"


class TestVanishingEntryFallback:
    """Item 8 (user, 2026-11-21): a trajectory that is not identified and has a vanishing column entry is retried on
    the walk's other columns, then from the start shifted one step along the direction.  A shifted-start result is its
    own row, with the original start point stored separately."""

    @staticmethod
    def _fail_first(monkeypatch, n_fail):
        """Make the first ``n_fail`` pipeline runs report "no form" with a vanishing entry (mechanics test)."""
        from dreamer.utils.identification import pipeline as pl
        real = pl.identify
        state = {"calls": 0}

        def fake(source, constant, settings, cached_forms=(), eigen=None):
            state["calls"] += 1
            if state["calls"] <= n_fail:
                return pl.Identification(pl.Reason.NO_FORM, vanishing_entries=[1])
            return real(source, constant, settings, cached_forms=cached_forms, eigen=eigen)

        monkeypatch.setattr(pl, "identify", fake)
        return state

    def test_other_column_retry(self, monkeypatch):
        """A failed column with a vanishing entry is retried on another column; δ reproducible from that column."""
        state = self._fail_first(monkeypatch, 1)
        h = _handler()
        assert h.identified() and state["calls"] >= 2
        info = h.identification_info()
        assert "column" in (info["identify_note"] or "")
        col, _ = h._effective_walk_values(h.delta_depth())       # δ reproducible from the stored column
        p, q = h.p_vector(), h.q_vector()
        r = sp.Rational(sum(int(a) * c for a, c in zip(p, col)), sum(int(b) * c for b, c in zip(q, col)))
        assert abs(sp.N(r - sp.log(2), 1200)) < sp.Float(10) ** -1000

    def test_shifted_start_is_its_own_row(self, monkeypatch):
        """Every column fails on the original start; the start shifted by one step identifies."""
        k = _handler().traj_size()
        self._fail_first(monkeypatch, k)                          # original: every column fails
        h = _handler()
        rows = build_trajectory_dtos(h, cmf_id="c", shard_id="s", cmf_name="3F2", shard_encoding_str="e",
                                     start=h._start_point, direction=h._trajectory, constants=[sp.log(2)])
        assert len(rows) == 2
        orig, shifted = rows
        assert not orig.identified and "start" in orig.identify_reason
        assert shifted.identified and shifted.original_start_point == orig.start_point
        assert tuple(sp.Rational(a) + sp.Rational(b) for a, b in zip(orig.start_point, orig.direction)) == \
            tuple(sp.Rational(x) for x in shifted.start_point)
        assert shifted.trajectory_id != orig.trajectory_id

    def test_shifted_start_row_fingerprints_use_the_trajectory_walk_type(self, monkeypatch):
        """A type-1 trajectory under a type-2 global setting: the shifted-start row's Tier-1 and attribute
        fingerprints are those of its own walk type (as on the original row), not of the global setting."""
        from dreamer.utils.storage.trajectory_attributes import computed_fingerprints, tier1_config_fingerprint
        monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", False)    # global: type 2
        k = _handler().traj_size()
        self._fail_first(monkeypatch, k)
        h = _handler()                                                     # the trajectory itself: type 1
        rows = build_trajectory_dtos(h, cmf_id="c", shard_id="s", cmf_name="3F2", shard_encoding_str="e",
                                     start=h._start_point, direction=h._trajectory, constants=[sp.log(2)],
                                     extra_metrics=("gcd_slope",))
        assert len(rows) == 2
        orig, shifted = rows
        assert shifted.walk_type == orig.walk_type == 1
        assert shifted.config_fingerprint == tier1_config_fingerprint(shifted.walk_depth, walk_type=1)
        assert shifted.config_fingerprint != tier1_config_fingerprint(shifted.walk_depth)
        assert shifted.extra["fingerprints"] == computed_fingerprints(shifted.extra, shifted.walk_depth, 1)

    def test_real_vanishing_ray_tries_everything_then_alerts(self, monkeypatch):
        """Gompertz off-plane ray (−1,0,−1) from (1,1,0) (an entry → 0, the ray converges to a rational): not identified;
        other columns and the shifted start fail too → a warning naming the trajectory ("direction") and the entries."""
        from ramanujantools.cmf.meijer_g import MeijerG
        from dreamer.utils.storage import trajectory_attributes as ta
        records = []

        class _Log:
            Levels = ta.Logger.Levels

            def __init__(self, msg, level=None):
                self.msg, self.level = msg, level

            def log(self, *a, **k):
                records.append((self.msg, self.level))

        monkeypatch.setattr(ta, "Logger", _Log)
        cmf = MeijerG(0, 2, 2, 1, 1)
        keys = list(cmf.matrices.keys())
        h = TrajectoryAttributesHandler.from_cmf(cmf, Position(dict(zip(keys, (-1, 0, -1)))),
                                                 Position(dict(zip(keys, (1, 1, 0)))), constant=-sp.E * sp.Ei(-1),
                                                 walk_type=1)
        assert not h.identified()
        alerts = [m for m, lvl in records if lvl == ta.Logger.Levels.warning and "vanishing" in m]
        assert alerts and "other columns" in alerts[0] and "shifted" in alerts[0]
        assert "direction" in alerts[0] and "entr" in alerts[0]


def test_search_prefers_the_identified_row():
    """Search keeps one row per evaluated direction: the identified one (a shifted-start row) when the original start
    is not identified; otherwise the original."""
    from types import SimpleNamespace as R
    from dreamer.utils.storage.trajectory_attributes import preferred_row
    orig, shifted = R(identified=False, delta=float("-inf")), R(identified=True, delta=-0.3)
    assert preferred_row([orig, shifted]) is shifted
    both = R(identified=True, delta=-0.5)
    assert preferred_row([both, shifted]) is both
    assert preferred_row([orig]) is orig
