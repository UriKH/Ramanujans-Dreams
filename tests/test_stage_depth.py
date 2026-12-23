"""R85 (walk depth per stage): the search identifies at fit depth 800 (δ at 1000); the analysis stage uses the same
depth by default, and has its own optional setting.

User 2026-12-23: "We can use D=800 so the actual depth walked is 1000 and not 1250 (x1.25 multiplier). For analysis we
can reduce it further (add a configuration for that) to about 600. The real search in which we want to find the maximum
delta must use accurate delta as much as possible to be correct." Then, the same day: "I think analysis should be
changed too to 800 to mimic the search stage. [...] This way the search can still use analysis rows."

Pinned here:

  - the defaults: ``identification.DEPTH_LADDER`` (800, 1600, 3200) with ``REQUIRED_DIGITS`` 1000 counted at the δ depth
    (``REQUIRED_DIGITS_AT`` 'delta', δ at 1.25 × 800 = 1000; R85 scope 4, user 2026-12-23: "I approve you
    recommendation (read at 1000)"); ``analysis.IDENTIFICATION_DEPTH_LADDER``, ``IDENTIFICATION_REQUIRED_DIGITS`` and
    ``IDENTIFICATION_REQUIRED_DIGITS_AT`` are ``None`` (= the search's values), so by default the analysis walks at the
    search depth and the search reuses its rows;
  - :func:`analysis_identification_depth` sets the identification knobs to the analysis values inside and restores
    them on exit — also after an exception and when nested — so nothing leaks into the search stage; ``None`` keeps
    the identification value; invalid values are refused before anything changes;
  - the Tier-1 fingerprint follows the depth in force, so rows written at a separate, shallower analysis depth are
    recomputed (not reused) by the search, rows written deeper are reused (R85 scope 3, user 2026-12-23: "bigger delta =
    more accuracy"), and rows are shared when both stages use the same depth (the default);
  - the analysis stage runs at its depth in the main process, in pool workers, and for any analyzer module the System
    runs; the search stage then runs at its own depth.

Integration tests walk a real 2F1(−1) log 2 shard at shallow test depths (analysis fit 160, search fit 200, 0.15
required digits per step) so they stay fast; the defaults themselves are checked separately.
"""

import json

import pytest

from dreamer import log
from dreamer.configs import config
from dreamer.configs.analysis import analysis_identification_depth
from dreamer.configs.system import sys_config
from dreamer.utils.storage.attribute_fingerprints import tier1_fingerprint
from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids

LOG2 = log(2)

#: Shallow test depths (fit depth, required digits): search δ at 250, analysis δ at 200.
SEARCH_LADDER, SEARCH_DIGITS = (200,), 30
ANALYSIS_LADDER, ANALYSIS_DIGITS = (160,), 24

#: A separate analysis depth (the setting is optional; the default is None = the search's depth).
SEPARATE_LADDER, SEPARATE_DIGITS = (600, 1200, 2400), 600


def _analysis_default(knob):
    """The dataclass default of an analysis knob (what a run gets when the user sets nothing)."""
    from dreamer.configs.analysis import AnalysisConfig
    return AnalysisConfig.__dataclass_fields__[knob].default


@pytest.fixture
def separate_depth(monkeypatch):
    """The analysis stage set to its own depth (600, 1200, 2400) / 600."""
    monkeypatch.setattr(config.analysis, "IDENTIFICATION_DEPTH_LADDER", SEPARATE_LADDER)
    monkeypatch.setattr(config.analysis, "IDENTIFICATION_REQUIRED_DIGITS", SEPARATE_DIGITS)


def _twelve(_dim):
    """Trajectories per shard (module-level so it pickles into spawned pool workers)."""
    return 12


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

class TestDefaults:
    def test_search_fit_depth_800_delta_at_1000(self):
        """Search (identification section): fit 800 → δ at 1.25 × 800 = 1000; 1000 required digits counted there."""
        ic = config.identification
        assert tuple(ic.DEPTH_LADDER) == (800, 1600, 3200)
        assert ic.REQUIRED_DIGITS == 1000 and ic.REQUIRED_DIGITS_AT == "delta"
        assert ic.DELTA_DEPTH_FACTOR == 1.25
        assert round(ic.DELTA_DEPTH_FACTOR * ic.DEPTH_LADDER[0]) == 1000

    def test_analysis_defaults_inherit_the_search_depth(self):
        """Analysis section: both knobs default to None (= the search's ladder and digits; user 2026-12-23 "analysis
        should be changed too to 800 to mimic the search stage"), the separate setting stays, described."""
        ac = config.analysis
        assert _analysis_default("IDENTIFICATION_DEPTH_LADDER") is None
        assert _analysis_default("IDENTIFICATION_REQUIRED_DIGITS") is None
        assert _analysis_default("IDENTIFICATION_REQUIRED_DIGITS_AT") is None
        assert ac.IDENTIFICATION_DEPTH_LADDER is None and ac.IDENTIFICATION_REQUIRED_DIGITS is None
        assert ac.IDENTIFICATION_REQUIRED_DIGITS_AT is None
        desc = ac.get_configuration_descriptions()
        assert desc["IDENTIFICATION_DEPTH_LADDER"] and desc["IDENTIFICATION_REQUIRED_DIGITS"]
        assert desc["IDENTIFICATION_REQUIRED_DIGITS_AT"]

    def test_default_analysis_walks_at_the_search_depth(self):
        """With the defaults the analysis context changes nothing: fit 800, δ at 1000, 1000 digits at the δ depth."""
        ic = config.identification
        with analysis_identification_depth():
            assert tuple(ic.DEPTH_LADDER) == (800, 1600, 3200) and ic.REQUIRED_DIGITS == 1000
            assert ic.REQUIRED_DIGITS_AT == "delta"
            assert round(ic.DELTA_DEPTH_FACTOR * ic.DEPTH_LADDER[0]) == 1000

    def test_search_keeps_one_required_digit_per_step_where_counted(self):
        """Same scaling as before R85 (1000 digits at depth 1000), now at the depth δ is read: 1000 digits at
        round(1.25 × 800) = 1000 (user 2026-12-23: "ensuring we have 1000 digits to work with for now")."""
        ic = config.identification
        assert ic.REQUIRED_DIGITS / round(ic.DELTA_DEPTH_FACTOR * ic.DEPTH_LADDER[0]) == 1.0


# ---------------------------------------------------------------------------
# The context manager (no leak between stages)
# ---------------------------------------------------------------------------

class TestAnalysisDepthContext:
    def test_applies_inside_and_restores_after(self, separate_depth):
        """Inside: the analysis values; after: the search values, unchanged."""
        ic = config.identification
        before = (tuple(ic.DEPTH_LADDER), ic.REQUIRED_DIGITS)
        with analysis_identification_depth():
            assert tuple(ic.DEPTH_LADDER) == (600, 1200, 2400) and ic.REQUIRED_DIGITS == 600
        assert (tuple(ic.DEPTH_LADDER), ic.REQUIRED_DIGITS) == before

    def test_restores_after_an_exception(self, separate_depth):
        """A failing analysis must not leave the search on the analysis depth."""
        ic = config.identification
        before = (tuple(ic.DEPTH_LADDER), ic.REQUIRED_DIGITS)
        with pytest.raises(RuntimeError):
            with analysis_identification_depth():
                raise RuntimeError("analysis failed")
        assert (tuple(ic.DEPTH_LADDER), ic.REQUIRED_DIGITS) == before

    def test_nested_restores_the_outer_values(self, separate_depth):
        """Nesting (System wraps every analyzer, AnalyzerModV1 wraps itself) is harmless."""
        ic = config.identification
        before = (tuple(ic.DEPTH_LADDER), ic.REQUIRED_DIGITS)
        with analysis_identification_depth():
            with analysis_identification_depth():
                assert ic.REQUIRED_DIGITS == 600
            assert tuple(ic.DEPTH_LADDER) == (600, 1200, 2400) and ic.REQUIRED_DIGITS == 600
        assert (tuple(ic.DEPTH_LADDER), ic.REQUIRED_DIGITS) == before

    def test_none_keeps_the_identification_values(self, monkeypatch):
        """``None`` = the analysis identifies at the search depth (each knob separately)."""
        ic, ac = config.identification, config.analysis
        monkeypatch.setattr(ac, "IDENTIFICATION_DEPTH_LADDER", None)
        monkeypatch.setattr(ac, "IDENTIFICATION_REQUIRED_DIGITS", None)
        monkeypatch.setattr(ac, "IDENTIFICATION_REQUIRED_DIGITS_AT", None)
        with analysis_identification_depth():
            assert tuple(ic.DEPTH_LADDER) == (800, 1600, 3200) and ic.REQUIRED_DIGITS == 1000
            assert ic.REQUIRED_DIGITS_AT == "delta"
        monkeypatch.setattr(ac, "IDENTIFICATION_REQUIRED_DIGITS", 300)
        with analysis_identification_depth():
            assert tuple(ic.DEPTH_LADDER) == (800, 1600, 3200) and ic.REQUIRED_DIGITS == 300
        monkeypatch.setattr(ac, "IDENTIFICATION_REQUIRED_DIGITS_AT", "fit")
        with analysis_identification_depth():
            assert ic.REQUIRED_DIGITS_AT == "fit" and ic.REQUIRED_DIGITS == 300
        assert ic.REQUIRED_DIGITS_AT == "delta"                  # restored

    def test_values_are_normalised(self, monkeypatch):
        """A list ladder becomes a tuple of ints (so the fingerprint is the same as for the equal tuple)."""
        monkeypatch.setattr(config.analysis, "IDENTIFICATION_DEPTH_LADDER", [300, 600])
        with analysis_identification_depth():
            assert config.identification.DEPTH_LADDER == (300, 600)

    @pytest.mark.parametrize("ladder, digits", [
        ((), 600),                 # empty ladder
        ((600, 600), 600),         # not increasing
        ((1200, 600), 600),        # decreasing
        ((0, 600), 600),           # non-positive depth
        ((600, 1200), 0),          # non-positive digits
        ((600, 1200), -5),
    ])
    def test_invalid_values_refused_before_any_change(self, monkeypatch, ladder, digits):
        """Edge cases: an invalid analysis ladder / digit count raises ValueError and changes nothing."""
        ic = config.identification
        before = (tuple(ic.DEPTH_LADDER), ic.REQUIRED_DIGITS)
        monkeypatch.setattr(config.analysis, "IDENTIFICATION_DEPTH_LADDER", ladder)
        monkeypatch.setattr(config.analysis, "IDENTIFICATION_REQUIRED_DIGITS", digits)
        with pytest.raises(ValueError):
            with analysis_identification_depth():
                pass
        assert (tuple(ic.DEPTH_LADDER), ic.REQUIRED_DIGITS) == before

    def test_invalid_mode_refused_before_any_change(self, monkeypatch):
        """Only 'fit' / 'delta' (or None = inherit) are accepted for the analysis mode."""
        ic = config.identification
        before = (tuple(ic.DEPTH_LADDER), ic.REQUIRED_DIGITS, ic.REQUIRED_DIGITS_AT)
        monkeypatch.setattr(config.analysis, "IDENTIFICATION_REQUIRED_DIGITS_AT", "deep")
        with pytest.raises(ValueError):
            with analysis_identification_depth():
                pass
        assert (tuple(ic.DEPTH_LADDER), ic.REQUIRED_DIGITS, ic.REQUIRED_DIGITS_AT) == before


# ---------------------------------------------------------------------------
# Fingerprints follow the depth in force
# ---------------------------------------------------------------------------

class TestFingerprints:
    def test_analysis_rows_have_another_tier1_fingerprint(self, separate_depth):
        """With a separate analysis depth, a row written inside the analysis context mismatches the search's
        fingerprint (recomputed, not reused)."""
        search_fp = tier1_fingerprint(1000)
        with analysis_identification_depth():
            analysis_fp = tier1_fingerprint(1000)
        assert analysis_fp != search_fp
        assert tier1_fingerprint(1000) == search_fp        # no leak

    def test_fingerprint_is_that_of_the_effective_knobs(self, monkeypatch, separate_depth):
        """Inside the context the fingerprint equals the one of identification knobs set to the analysis values."""
        with analysis_identification_depth():
            inside = tier1_fingerprint(1000)
        monkeypatch.setattr(config.identification, "DEPTH_LADDER", (600, 1200, 2400))
        monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", 600)
        assert tier1_fingerprint(1000) == inside

    @pytest.mark.parametrize("knob, value", [
        ("IDENTIFICATION_DEPTH_LADDER", (500, 1000, 2000)),
        ("IDENTIFICATION_REQUIRED_DIGITS", 500),
        ("IDENTIFICATION_REQUIRED_DIGITS_AT", "fit"),
    ])
    def test_each_analysis_knob_changes_the_analysis_fingerprint(self, monkeypatch, separate_depth, knob, value):
        """Changing either analysis knob changes the fingerprint of analysis rows (a rerun recomputes them)."""
        with analysis_identification_depth():
            before = tier1_fingerprint(1000)
        monkeypatch.setattr(config.analysis, knob, value)
        with analysis_identification_depth():
            assert tier1_fingerprint(1000) != before

    def test_default_depth_shares_the_fingerprint(self):
        """Defaults (analysis knobs None) → the analysis writes rows with the search's fingerprint (shared cache)."""
        with analysis_identification_depth():
            inside = tier1_fingerprint(1000)
        assert inside == tier1_fingerprint(1000)


# ---------------------------------------------------------------------------
# Integration: analysis and search stages on a real shard
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def shard():
    """The 2F1(−1) log 2 shard with interior point (1, 1, 3) (as in test_attribute_reuse_pipeline)."""
    from dreamer.extraction.extractor import ShardExtractor
    from dreamer.loading import BaseCMF
    from ramanujantools.cmf import pFq as _rt_pFq

    old = (config.search.DEFAULT_USES_INV_T, config.extraction.STRATEGY,
           config.extraction.LOAD_SHARD_CACHE, sys_config.EXPORT_CMFS)
    config.search.DEFAULT_USES_INV_T = False
    config.extraction.STRATEGY = "heuristic"
    config.extraction.LOAD_SHARD_CACHE = False
    sys_config.EXPORT_CMFS = None
    try:
        shards = ShardExtractor([LOG2], BaseCMF(LOG2, "pFq_2_1_-1", _rt_pFq(2, 1, -1)).to_cmf()).extract()
    finally:
        (config.search.DEFAULT_USES_INV_T, config.extraction.STRATEGY,
         config.extraction.LOAD_SHARD_CACHE, sys_config.EXPORT_CMFS) = old
    for sh in shards:
        if tuple(int(v) for v in sh.get_interior_point().values()) == (1, 1, 3):
            return sh
    raise AssertionError("log(2) shard (1,1,3) not found")


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Isolated store, small sampling, serial pools, shallow per-stage depths."""
    monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", False)
    monkeypatch.setattr(config.search, "NUM_TRAJECTORIES_FROM_DIM", _twelve)
    monkeypatch.setattr(config.analysis, "NUM_TRAJECTORIES_FROM_DIM", _twelve)
    monkeypatch.setattr(config.analysis, "STORE_TRAJECTORIES_SEPARATELY", False)
    monkeypatch.setattr(config.analysis, "IDENTIFY_THRESHOLD", -1)
    monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
    monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys_config, "EXPORT_CMFS", None)
    monkeypatch.setattr(sys_config, "REUSE_POLICY", "strict")
    monkeypatch.setattr(sys_config, "STAGE_POOL_WORKERS", 1)
    monkeypatch.setattr(sys_config, "TOTAL_CORES", 1)
    monkeypatch.setattr(config.identification, "DEPTH_LADDER", SEARCH_LADDER)
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", SEARCH_DIGITS)
    monkeypatch.setattr(config.analysis, "IDENTIFICATION_DEPTH_LADDER", ANALYSIS_LADDER)
    monkeypatch.setattr(config.analysis, "IDENTIFICATION_REQUIRED_DIGITS", ANALYSIS_DIGITS)
    return tmp_path


@pytest.fixture
def env_defaults(env, monkeypatch):
    """As *env*, but the analysis knobs at their defaults (only the search depth is set, shallow)."""
    for knob in ("IDENTIFICATION_DEPTH_LADDER", "IDENTIFICATION_REQUIRED_DIGITS", "IDENTIFICATION_REQUIRED_DIGITS_AT"):
        monkeypatch.setattr(config.analysis, knob, _analysis_default(knob))
    return env


def _rows(tmp_path, shard):
    _, shard_id, _ = derive_cmf_and_shard_ids(shard)
    path = tmp_path / f"{shard_id}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _analyse(shard):
    from dreamer.analysis.analyzers.serial_scan.analyzer_mod import AnalyzerModV1
    return AnalyzerModV1({LOG2: [shard]}).execute()


def _search(shard):
    from dreamer.search.searchers.hedgehog_scan_mod import SearcherModV1
    SearcherModV1({LOG2: [shard]}, use_LIReC=True).execute()


def _delta_depths(rows):
    return {r["delta_depth"] for r in rows if r.get("identified") and "delta" in r}


@pytest.mark.timeout(600)
class TestStagesUseTheirOwnDepth:
    def test_analysis_rows_at_analysis_depth_then_config_restored(self, shard, env):
        """AnalyzerModV1 writes identified rows with δ at 1.25 × 160 = 200 and leaves the search knobs untouched."""
        _analyse(shard)
        assert _delta_depths(_rows(env, shard)) == {200}
        assert tuple(config.identification.DEPTH_LADDER) == SEARCH_LADDER
        assert config.identification.REQUIRED_DIGITS == SEARCH_DIGITS

    def test_search_recomputes_analysis_rows_at_its_depth(self, shard, env):
        """Search after analysis: every trajectory the analysis wrote and the search sampled gets a new row with δ at
        1.25 × 200 = 250; no search row is a reused analysis-depth row."""
        _analyse(shard)
        n_analysis = len(_rows(env, shard))
        analysis_ids = {r["trajectory_id"] for r in _rows(env, shard) if r.get("identified")}
        _search(shard)
        search_rows = [r for r in _rows(env, shard)[n_analysis:] if "delta" in r]
        assert search_rows and _delta_depths(search_rows) == {250}
        recomputed = analysis_ids & {r["trajectory_id"] for r in search_rows}
        assert recomputed, "search sampled none of the analysis trajectories (test needs an overlap)"

    def test_default_analysis_rows_are_reused_by_search(self, shard, env_defaults):
        """Defaults: the analysis walks at the search depth (δ at 1.25 × 200 = 250), its rows carry the search's
        Tier-1 fingerprint, and the search reuses every analysis row it samples (no new row for those trajectories)."""
        _analyse(shard)
        rows = _rows(env_defaults, shard)
        analysis_ids = {r["trajectory_id"] for r in rows if r.get("identified")}
        assert analysis_ids and _delta_depths(rows) == {250}
        _search(shard)
        new_ids = {r["trajectory_id"] for r in _rows(env_defaults, shard)[len(rows):] if "delta" in r}
        assert not (analysis_ids & new_ids), "search recomputed rows the analysis wrote at the default depth"

    def test_same_depth_rows_are_reused_by_search(self, shard, env, monkeypatch):
        """Explicit None (each knob) → analysis rows carry the search fingerprint and the search reuses them."""
        monkeypatch.setattr(config.analysis, "IDENTIFICATION_DEPTH_LADDER", None)
        monkeypatch.setattr(config.analysis, "IDENTIFICATION_REQUIRED_DIGITS", None)
        _analyse(shard)
        rows = _rows(env, shard)
        analysis_ids = {r["trajectory_id"] for r in rows if r.get("identified")}
        assert _delta_depths(rows) == {250}
        _search(shard)
        new_ids = {r["trajectory_id"] for r in _rows(env, shard)[len(rows):] if "delta" in r}
        assert not (analysis_ids & new_ids), "search recomputed rows the analysis wrote at the same depth"

    def test_deeper_analysis_rows_are_reused_by_search(self, shard, env, monkeypatch):
        """R85 scope 3: analysis deeper than the search (fit 240 / 36 digits vs 200 / 30, same digits per step) →
        its rows record their knobs, stay fresh for the search and are reused (δ at 300, no new row for them)."""
        monkeypatch.setattr(config.analysis, "IDENTIFICATION_DEPTH_LADDER", (240,))
        monkeypatch.setattr(config.analysis, "IDENTIFICATION_REQUIRED_DIGITS", 36)
        _analyse(shard)
        rows = _rows(env, shard)
        analysis_ids = {r["trajectory_id"] for r in rows if "delta" in r}
        assert analysis_ids and _delta_depths(rows) == {300}
        assert all(r["tier1_depth"]["depth_ladder"] == [240] and r["tier1_depth"]["required_digits"] == 36
                   and r["tier1_depth"]["required_digits_at"] == "delta" for r in rows if "delta" in r)
        _search(shard)
        new_ids = {r["trajectory_id"] for r in _rows(env, shard)[len(rows):] if "delta" in r}
        assert not (analysis_ids & new_ids), "search recomputed rows the analysis wrote deeper than the search"

    def test_pool_workers_walk_at_the_analysis_depth(self, shard, env, monkeypatch):
        """With a real 2-process stage pool the workers get the analysis depth (config re-applied in workers)."""
        monkeypatch.setattr(sys_config, "STAGE_POOL_WORKERS", 2)
        monkeypatch.setattr(sys_config, "TOTAL_CORES", 2)
        _analyse(shard)
        assert _delta_depths(_rows(env, shard)) == {200}
        assert tuple(config.identification.DEPTH_LADDER) == SEARCH_LADDER


def test_system_runs_every_analyzer_at_the_analysis_depth(monkeypatch, separate_depth):
    """The System's analysis stage applies the analysis depth to any analyzer module (not only AnalyzerModV1), and
    restores the search depth afterwards."""
    from typing import cast
    from dreamer.system.system import System
    from dreamer.utils.schemes.analysis_scheme import AnalyzerModScheme
    from dreamer.utils.schemes.searcher_scheme import SearcherModScheme

    seen = []

    class _Recorder(AnalyzerModScheme):
        def execute(self):
            seen.append((tuple(config.identification.DEPTH_LADDER), config.identification.REQUIRED_DIGITS))
            return {}

    class _NoSearch:
        def __init__(self, *args, **kwargs):
            pass

        def execute(self):
            return None

    system = System(function_sources=[], extractor=None, analyzers=[_Recorder],
                    searcher=cast(type[SearcherModScheme], _NoSearch))
    before = (tuple(config.identification.DEPTH_LADDER), config.identification.REQUIRED_DIGITS)
    system._System__analysis_stage({}, constants=[], relevant_cmf_names={})
    assert seen == [((600, 1200, 2400), 600)]
    assert (tuple(config.identification.DEPTH_LADDER), config.identification.REQUIRED_DIGITS) == before
