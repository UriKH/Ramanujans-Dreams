"""
R94 (micro-climb tie set by a δ band): the micro-climb climbs the shard's best ray and every ray "tied" with it.

Before R94 a tie was a ray whose score rounds to the same 2 decimals as the best.  That has rounding boundaries: a
best of 0.3451 and a ray at 0.3449 are 0.0002 apart but not tied, while 0.3449 and 0.3351 are tied; a single ray's δ
wobbles by ±0.001–0.002 with the read depth, so the tie set jumped (20 vs 4 rays on one 2F1 shard).  Now a tie is
a ray with ``score ≥ best − MICRO_CLIMB_TIE_BAND`` (default 0.01, still capped by ``MICRO_CLIMB_MAX_TIES``); the old
rule stays selectable with ``MICRO_CLIMB_TIE_BAND = None`` and ``MICRO_CLIMB_TIE_DECIMALS`` (2 = the old rule, 3 = the
3-decimal variant).  Bad values fail fast, before any stage runs.

Coverage: defaults; band membership at the rounding boundary; band 0; the old rule (2 and 3 decimals) selectable;
the band-0.01 set contains the 2-dp set, before and after the cap (property, random scores); fail-fast validation
(``validate_micro_climb_ties``, ``finalize_best_trajectories`` and ``System.run``); the run-log line names the rule.
"""
import json
import random
import time

import pytest

from dreamer.configs import config, search_config
import dreamer.search.searchers.micro_climb_finalize as fin
from dreamer.search.searchers.micro_climb_finalize import _best_records_for_constant


def validate_micro_climb_ties(cfg):
    """The check under test (imported here so a missing function fails each test, not the collection)."""
    from dreamer.configs.search import validate_micro_climb_ties as check
    return check(cfg)


def _rec(tid, direction, delta, const="e"):
    return {"trajectory_id": tid, "constant": const, "start_point": [0, 0], "direction": list(direction),
            "delta": delta, "identified": True, "config_fingerprint": "fp"}


def _seen(*recs):
    out = {}
    for r in recs:
        out.setdefault(r["trajectory_id"], {})[r["constant"]] = r
    return out


def _ties(seen):
    return [r["trajectory_id"] for r in _best_records_for_constant(seen, "e", "delta")[1]]


@pytest.fixture
def rule(monkeypatch):
    """Set the tie rule for one test (restored afterwards)."""
    def _set(band, decimals=2):
        monkeypatch.setattr(search_config, "MICRO_CLIMB_TIE_BAND", band, raising=False)
        monkeypatch.setattr(search_config, "MICRO_CLIMB_TIE_DECIMALS", decimals, raising=False)
    return _set


# The user's example (2026-12-24): 0.3451 vs 0.3449 vs 0.354, around the 0.345 rounding boundary.
BOUNDARY = _seen(_rec("best", (1, 1), 0.3451), _rec("near", (1, 2), 0.3449), _rec("mid", (2, 1), 0.3401),
                 _rec("edge", (2, 3), 0.33511), _rec("far", (3, 1), 0.3350), _rec("low", (3, 2), 0.30))


class TestDefaults:
    def test_default_band_is_0_01_and_decimals_2(self):
        """Shipped defaults: band 0.01 (R94, 2026-12-24); the old rule's decimals stay 2."""
        assert search_config.MICRO_CLIMB_TIE_BAND == 0.01
        assert search_config.MICRO_CLIMB_TIE_DECIMALS == 2

    def test_default_rule_is_the_band(self):
        """With the defaults, 0.3449 is tied with a best of 0.3451 (2-dp rounding split them: 0.34 vs 0.35)."""
        assert _ties(BOUNDARY) == ["best", "near", "mid", "edge"]


class TestBand:
    def test_band_keeps_rays_within_width(self, rule):
        """score ≥ best − band, inclusive; nothing below."""
        rule(0.01)
        assert _ties(BOUNDARY) == ["best", "near", "mid", "edge"]
        rule(0.005)
        assert _ties(BOUNDARY) == ["best", "near", "mid"]
        rule(0.001)
        assert _ties(BOUNDARY) == ["best", "near"]

    def test_band_is_inclusive_at_the_edge(self, rule):
        """A ray exactly ``band`` below the best is a tie (no float drop-out at the edge)."""
        rule(0.01)
        seen = _seen(_rec("a", (1, 1), 0.3), _rec("b", (1, 2), 0.29), _rec("c", (2, 1), 0.2899))
        assert _ties(seen) == ["a", "b"]

    def test_band_zero_keeps_only_equal_scores(self, rule):
        """Band 0: only rays with exactly the best score."""
        rule(0.0)
        seen = _seen(_rec("a", (1, 1), 0.3), _rec("b", (1, 2), 0.3), _rec("c", (2, 1), 0.2999999))
        assert sorted(_ties(seen)) == ["a", "b"]

    def test_band_on_negative_scores(self, rule):
        """Negative δ (the kite plateaus, δ ≈ −0.11): same band, no sign issue."""
        rule(0.01)
        seen = _seen(_rec("a", (1, 1), -0.1068), _rec("b", (1, 2), -0.1160), _rec("c", (2, 1), -0.1169))
        assert _ties(seen) == ["a", "b"]


class TestOldRuleSelectable:
    def test_two_decimals(self, rule):
        """MICRO_CLIMB_TIE_BAND = None, decimals 2: the rule before R94 (0.3451 rounds to 0.35; 0.3449 to 0.34)."""
        rule(None, 2)
        assert _ties(BOUNDARY) == ["best"]
        seen = _seen(_rec("a", (3, 1), 0.204), _rec("b", (1, 3), 0.196), _rec("c", (1, 1), 0.101))
        assert _ties(seen) == ["a", "b"]

    def test_three_decimals(self, rule):
        """Decimals 3 (the user's variant): 0.3451 and 0.3449 both round to 0.345, 0.3401 does not."""
        rule(None, 3)
        assert _ties(BOUNDARY) == ["best", "near"]
        seen = _seen(_rec("a", (1, 1), 0.3454), _rec("b", (1, 2), 0.3456))
        assert _ties(seen) == ["b"]          # 0.3456 → 0.346, 0.3454 → 0.345: still a boundary, 10x narrower


class TestBandContainsTwoDecimals:
    """The 2-dp bucket of the best lies inside [best − 0.01, best], so band 0.01 never drops a 2-dp tie; with the same
    rank and cap the capped band set starts with the capped 2-dp set (a prefix of one order)."""

    @pytest.mark.parametrize("seed", range(20))
    def test_superset_before_and_after_cap(self, rule, monkeypatch, seed):
        rng = random.Random(seed)
        recs = [_rec(f"t{k:03d}", (k + 1, 1), rng.uniform(-0.2, 0.4) if k % 3 else rng.uniform(0.33, 0.36))
                for k in range(120)]
        seen = _seen(*recs)
        rule(None, 2)
        old = _ties(seen)
        rule(0.01)
        new = _ties(seen)
        assert set(old) <= set(new)
        assert new[:len(old)] == old
        for cap in (1, 5, 50):
            assert set(old[:cap]) <= set(new[:cap])


class TestValidation:
    @pytest.mark.parametrize("knob, bad, hint", [
        ("MICRO_CLIMB_TIE_BAND", -0.01, ">= 0"), ("MICRO_CLIMB_TIE_BAND", float("nan"), "finite"),
        ("MICRO_CLIMB_TIE_BAND", float("inf"), "finite"), ("MICRO_CLIMB_TIE_BAND", "0.01", "number"),
        ("MICRO_CLIMB_TIE_BAND", True, "number"),
        ("MICRO_CLIMB_TIE_DECIMALS", -1, ">= 0"), ("MICRO_CLIMB_TIE_DECIMALS", 2.0, "int"),
        ("MICRO_CLIMB_TIE_DECIMALS", None, "int"), ("MICRO_CLIMB_TIE_DECIMALS", True, "int"),
    ])
    def test_rejects_bad_values(self, monkeypatch, knob, bad, hint):
        """The error names the knob, the bad value and what is allowed."""
        monkeypatch.setattr(search_config, knob, bad, raising=False)
        with pytest.raises(ValueError) as err:
            validate_micro_climb_ties(search_config)
        msg = str(err.value)
        assert f"search.{knob}" in msg and repr(bad) in msg and hint in msg

    @pytest.mark.parametrize("band, decimals", [(0.01, 2), (0, 2), (0.005, 0), (None, 2), (None, 3), (1, 5)])
    def test_accepts_good_values(self, rule, band, decimals):
        rule(band, decimals)
        validate_micro_climb_ties(search_config)

    def test_finalize_rejects_bad_band_before_reading(self, monkeypatch, tmp_path):
        """finalize_best_trajectories checks the rule before it touches the shard's rows."""
        monkeypatch.setattr(search_config, "ENABLE_MICRO_HILL_CLIMB", True, raising=False)
        monkeypatch.setattr(search_config, "MICRO_CLIMB_TIE_BAND", -1.0, raising=False)
        with pytest.raises(ValueError, match="MICRO_CLIMB_TIE_BAND"):
            fin.finalize_best_trajectories(shard=None, identified_consts=[], geom=None, start=None, eval_pool=None,
                                           cmf_id="", shard_id="sid", shard_encoding_str="",
                                           output_path=str(tmp_path / "missing.jsonl"))

    def test_system_run_fails_fast(self, tmp_path, monkeypatch):
        """A bad band stops a real System.run before extraction: seconds, no output written."""
        from dreamer import System, analysis, search, extraction, log
        from dreamer.loading import pFq
        from dreamer.configs import sys_config, logging_config, monitor_config
        monkeypatch.setattr(logging_config, "GENERATE_LOGS", False)
        for knob in ("EXPORT_SEARCH_RESULTS", "EXPORT_CMFS", "EXPORT_ANALYSIS_PRIORITIES"):
            monkeypatch.setattr(sys_config, knob, str(tmp_path / knob))
        monkeypatch.setattr(monitor_config, "RUN_DIR", str(tmp_path / "runs"))
        monkeypatch.setattr(search_config, "MICRO_CLIMB_TIE_BAND", -0.5, raising=False)
        t0 = time.time()
        with pytest.raises(ValueError, match="search.MICRO_CLIMB_TIE_BAND"):
            System(function_sources=[pFq(log(2), 2, 1, -1)],
                   extractor=extraction.extractor.ShardExtractorMod,
                   analyzers=[analysis.AnalyzerModV1],
                   searcher=search.SimulatedAnnealingMod).run(constants=[log(2)])
        assert time.time() - t0 < 10
        assert not any((tmp_path / k).exists() for k in ("EXPORT_SEARCH_RESULTS", "EXPORT_CMFS",
                                                          "EXPORT_ANALYSIS_PRIORITIES", "runs"))


class TestRuleDescription:
    def test_describes_band_and_rounding(self, rule):
        """The run-log line says which rule picked the ties."""
        rule(0.01)
        assert fin._tie_rule_text() == "within 0.01 of"
        rule(None, 3)
        assert fin._tie_rule_text() == "within 3 dp of"
