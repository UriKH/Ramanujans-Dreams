"""Analysis Phase 1 (per-shard planning) runs on the stage pool — R48 (analysis parallel sampling).

Phase 1 of :meth:`AnalyzerModV1.execute` loads each shard's JSONL, samples its
trajectories and checks the cache.  It used to run serially in the main process
(Zeus 2026-12-04: 12,598 7-D shards, 1 core busy, 127 idle).  These tests pin:

  - with several shards and a multi-process pool, the planning runs as pool tasks;
  - the parallel run writes exactly the serial run's rows, in the same order, and
    returns the same shard ranking (fresh and fully-cached reruns alike);
  - a rerun of fully-cached shards computes no walks;
  - a single shard (or a 1-core budget) still plans in-process, without a pool;
  - a shard whose planning fails is skipped and summarised with a start point that reruns it.

Pool tests use a real 2-process pool; config callables must be module-level so
they pickle into spawned workers.
"""

import pytest

from dreamer import log
from dreamer.configs import config
from dreamer.configs.system import sys_config
from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids

LOG2 = log(2)
N_SHARDS = 3


def _six(_dim):
    """Trajectories per shard (module-level so it pickles into workers)."""
    return 6


@pytest.fixture(scope="module")
def shards():
    """A few real shards of 2F1(-1) (log 2), sorted by shard id for stability."""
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
        found = ShardExtractor([LOG2], BaseCMF(LOG2, "pFq_2_1_-1", _rt_pFq(2, 1, -1)).to_cmf()).extract()
    finally:
        (config.search.DEFAULT_USES_INV_T, config.extraction.STRATEGY,
         config.extraction.LOAD_SHARD_CACHE, sys_config.EXPORT_CMFS) = old
    found = sorted(found, key=lambda s: derive_cmf_and_shard_ids(s)[1])
    assert len(found) >= N_SHARDS, f"need {N_SHARDS} shards, extraction gave {len(found)}"
    return found[:N_SHARDS]


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", False)
    monkeypatch.setattr(config.analysis, "NUM_TRAJECTORIES_FROM_DIM", _six)
    monkeypatch.setattr(config.analysis, "STORE_TRAJECTORIES_SEPARATELY", False)
    monkeypatch.setattr(config.analysis, "IDENTIFY_THRESHOLD", -1)
    monkeypatch.setattr(sys_config, "EXPORT_CMFS", None)
    monkeypatch.setattr(sys_config, "REUSE_POLICY", "strict")
    # Real walks and identifications at fit depth 200 (not the production ladder): these tests compare the parallel
    # and serial paths, not δ values.
    monkeypatch.setattr(config.identification, "DEPTH_LADDER", (200,))
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", 30)
    # The analysis stage identifies at the depth set above (R85: its own depth knobs None = the identification's).
    monkeypatch.setattr(config.analysis, "IDENTIFICATION_DEPTH_LADDER", None)
    monkeypatch.setattr(config.analysis, "IDENTIFICATION_REQUIRED_DIGITS", None)


def _workers(monkeypatch, n):
    monkeypatch.setattr(sys_config, "STAGE_POOL_WORKERS", n)
    monkeypatch.setattr(sys_config, "TOTAL_CORES", n)


def _analyse(shards, out_dir, monkeypatch):
    from dreamer.analysis.analyzers.serial_scan.analyzer_mod import AnalyzerModV1
    monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(out_dir))
    result = AnalyzerModV1({LOG2: list(shards)}).execute()
    return {c.name: [derive_cmf_and_shard_ids(s)[1] for s in v] for c, v in result.items()}


def _files(out_dir, shards):
    """Shard id → exact file text (empty when absent)."""
    out = {}
    for s in shards:
        p = out_dir / f"{derive_cmf_and_shard_ids(s)[1]}.jsonl"
        out[p.name] = p.read_text() if p.exists() else ""
    return out


class _ImapSpy:
    """Wraps ``StagePool`` to record the task functions given to ``imap`` / ``imap_unordered``."""

    def __init__(self, monkeypatch):
        import dreamer.analysis.analyzers.serial_scan.analyzer_mod as am
        self.calls = []   # (function name, number of tasks)
        real = am.StagePool
        spy = self

        class Spy(real):
            def imap(self, fn, tasks):
                tasks = list(tasks)
                name = getattr(getattr(fn, "func", fn), "__name__", repr(fn))
                spy.calls.append((name, len(tasks)))
                return super().imap(fn, tasks)

            def imap_unordered(self, fn, tasks):      # the walks (R58: results taken as they finish)
                tasks = list(tasks)
                name = getattr(getattr(fn, "func", fn), "__name__", repr(fn))
                spy.calls.append((name, len(tasks)))
                return super().imap_unordered(fn, tasks)

        monkeypatch.setattr(am, "StagePool", Spy)

    def names(self):
        return [n for n, _ in self.calls]


class TestParallelPlanning:
    def test_parallel_matches_serial(self, shards, env, tmp_path, monkeypatch, caplog):
        """With a 2-worker pool the planning runs as one pool task per shard and writes the serial run's rows, in the
        same order, with the same ranking — fresh and on a fully-cached rerun (which computes no walks)."""
        import logging
        caplog.set_level(logging.INFO)
        serial_dir, par_dir = tmp_path / "serial", tmp_path / "parallel"

        _workers(monkeypatch, 1)
        serial = _analyse(shards, serial_dir, monkeypatch)
        serial_files = _files(serial_dir, shards)
        assert all(serial_files.values()), "analysis wrote no rows — test is vacuous"
        assert serial[LOG2.name], "no shard ranked — test is vacuous"

        _workers(monkeypatch, 2)
        spy = _ImapSpy(monkeypatch)
        parallel = _analyse(shards, par_dir, monkeypatch)
        plan_calls = [(n, k) for n, k in spy.calls if n != "run_tier1_task"]
        assert plan_calls == [("_plan_shard_task", N_SHARDS)], spy.calls
        assert any(n == "run_tier1_task" for n in spy.names()), "no walks were computed"
        assert _files(par_dir, shards) == serial_files
        assert parallel == serial

        # Rerun over the fully cached store: nothing new, same ranking (the reused
        # rows' statistics come back from the workers).
        spy = _ImapSpy(monkeypatch)
        rerun = _analyse(shards, par_dir, monkeypatch)
        assert _files(par_dir, shards) == serial_files
        assert rerun == serial
        assert "run_tier1_task" not in spy.names(), "a cached rerun must compute no walks"
        assert _skip_summaries(caplog) == []          # nothing skipped ⇒ no skipped-shards summary

    def test_partially_cached_matches_serial(self, shards, env, tmp_path, monkeypatch):
        """Cached rows of one shard + fresh walks of the others merge like the serial path."""
        serial_dir, par_dir = tmp_path / "serial", tmp_path / "parallel"
        _workers(monkeypatch, 1)
        _analyse(shards[:1], serial_dir, monkeypatch)
        _analyse(shards[:1], par_dir, monkeypatch)

        serial = _analyse(shards, serial_dir, monkeypatch)
        _workers(monkeypatch, 2)
        parallel = _analyse(shards, par_dir, monkeypatch)
        assert _files(par_dir, shards) == _files(serial_dir, shards)
        assert parallel == serial

    def test_one_shard_plans_without_a_pool(self, shards, env, tmp_path, monkeypatch):
        """One shard gains nothing from a pool: a cached rerun creates none."""
        import dreamer.analysis.analyzers.serial_scan.analyzer_mod as am
        _workers(monkeypatch, 2)
        _analyse(shards[:1], tmp_path, monkeypatch)

        def _no_pool(*a, **k):
            raise AssertionError("no pool for a single fully-cached shard")

        monkeypatch.setattr(am, "StagePool", _no_pool)
        _analyse(shards[:1], tmp_path, monkeypatch)


# ---------------------------------------------------------------------------
# Skipped shards: warning + end-of-stage summary to rerun them exactly
# ---------------------------------------------------------------------------

def _broken(shard):
    """A copy of *shard* whose planning fails (no constants ⇒ ``consts[0]`` raises),
    in the main process and in a spawned worker alike."""
    import copy
    bad = copy.copy(shard)
    bad.consts = []
    return bad


def _skip_summaries(caplog):
    return [r for r in caplog.records if getattr(r, "event", None) == "analysis_shards_skipped"]


class TestSkippedShards:
    def test_failing_shard_is_skipped_and_summarised(self, shards, env, tmp_path, monkeypatch, caplog):
        """A shard whose planning fails in a pool worker is skipped; the other shards are analysed; one summary names
        the skipped shard with the start point to rerun it alone (relative to the shift)."""
        import logging
        _workers(monkeypatch, 2)
        bad = _broken(shards[1])
        mixed = [shards[0], bad, shards[2]]
        caplog.set_level(logging.INFO)

        _analyse(mixed, tmp_path, monkeypatch)

        files = _files(tmp_path, mixed)
        bad_id = derive_cmf_and_shard_ids(bad)[1]
        assert files[f"{bad_id}.jsonl"] == ""
        assert all(text for name, text in files.items() if name != f"{bad_id}.jsonl")

        summaries = _skip_summaries(caplog)
        assert len(summaries) == 1
        rec = summaries[0]
        assert rec.levelname == "WARNING"
        [entry] = rec.fields["shards"]
        assert entry["shard_id"] == bad_id
        assert entry["cmf_name"] == bad.cmf_name
        assert entry["reason"]
        interior = bad.get_interior_point()
        expected_rel = [str(interior[s] - bad.shift[s]) for s in bad.symbols]
        assert entry["selected_start_point"] == expected_rel
        assert entry["start_point"] == [str(interior[s]) for s in bad.symbols]
        assert bad_id in rec.getMessage() and "only_selected=True" in rec.getMessage()

    def test_summary_start_point_reruns_the_same_shard(self, env, tmp_path, monkeypatch, caplog):
        """The printed recipe works on a *shifted* CMF: ``selected_start_points=[<summary
        point>]`` with ``only_selected=True`` extracts exactly the skipped shard."""
        import logging
        import sympy as sp
        from dreamer.extraction.extractor import ShardExtractor
        from dreamer.loading import BaseCMF
        from ramanujantools.cmf import pFq as _rt_pFq

        shifts = [sp.Rational(1, 2), 0, 0]
        monkeypatch.setattr(config.extraction, "STRATEGY", "heuristic")
        monkeypatch.setattr(config.extraction, "LOAD_SHARD_CACHE", False)

        def extract(**kw):
            cmf = BaseCMF(LOG2, "pFq_2_1_-1", _rt_pFq(2, 1, -1), shifts=shifts, **kw).to_cmf()
            return ShardExtractor([LOG2], cmf).extract()

        target = sorted(extract(), key=lambda s: derive_cmf_and_shard_ids(s)[1])[0]
        assert any(target.shift[s] != 0 for s in target.symbols), "shift not applied — test is vacuous"

        _workers(monkeypatch, 1)
        caplog.set_level(logging.INFO)
        _analyse([_broken(target)], tmp_path, monkeypatch)   # planning fails ⇒ nothing is walked
        [entry] = _skip_summaries(caplog)[0].fields["shards"]
        assert entry["selected_start_point"] != entry["start_point"]

        point = tuple(sp.sympify(x) for x in entry["selected_start_point"])
        rerun = extract(selected_start_points=[point], only_selected=True)
        assert [derive_cmf_and_shard_ids(s)[1] for s in rerun] == [entry["shard_id"]]


def test_ranking_puts_a_best_score_of_zero_above_negative_scores(tmp_path, monkeypatch):
    """Shards are ranked by best score, descending: a best score of exactly 0.0 ranks above −0.5 (``-(0.0 or -inf)``
    used to treat 0.0 as missing and rank it last)."""
    from types import SimpleNamespace
    from dreamer.analysis.analyzers.serial_scan import analyzer_mod as am
    from dreamer.utils.stage_pool import TaskError

    zero, neg = (SimpleNamespace(cmf_name="c", encoding=e, dim=3, consts=[LOG2]) for e in ((1, 1, 1), (1, -1, 1)))
    best = {derive_cmf_and_shard_ids(zero)[1]: {LOG2: 0.0}, derive_cmf_and_shard_ids(neg)[1]: {LOG2: -0.5}}
    monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys_config, "EXPORT_CMFS", None)
    monkeypatch.setattr(config.analysis, "STORE_TRAJECTORIES_SEPARATELY", False)
    monkeypatch.setattr(am, "total_core_budget", lambda: 1)
    monkeypatch.setattr(am, "_plan_safely", lambda shard, pt: TaskError(pt.key, "not planned in this test"))
    mod = am.AnalyzerModV1({LOG2: [neg, zero]})
    monkeypatch.setattr(mod, "_finish_shard", lambda run: best[run.shard_id])
    assert mod.execute()[LOG2] == [zero, neg]


# ---------------------------------------------------------------------------
# R75 (lazy orthogonality defect): filled into the shard records by the analysis stage
# ---------------------------------------------------------------------------

class TestLazyOrthogonalityDefect:
    @pytest.mark.parametrize("workers", [1, 2])
    def test_analysis_fills_the_defect_into_the_shard_records(self, shards, env, tmp_path, monkeypatch, workers):
        """Extraction writes ``orthogonality_defect=None``; the analysis stage records the defect of the sampler's
        flatland basis (from the pool workers too) and persists it, equal to the direct computation."""
        from dreamer.utils.storage.atlas_writer import (
            _compute_orthogonality_defect, read_shard_records, write_shard_records,
        )
        cmf_name = shards[0].cmf_name
        export = tmp_path / "cmfs"
        for s in shards:
            s.orthogonality_defect = None
        write_shard_records(str(export), cmf_name, shards, found_constants=[])
        assert all(d.orthogonality_defect is None for d in read_shard_records(str(export), cmf_name))

        _workers(monkeypatch, workers)
        monkeypatch.setattr(sys_config, "EXPORT_CMFS", str(export))
        _analyse(shards, tmp_path / "out", monkeypatch)

        stored = {d.shard_id: d.orthogonality_defect for d in read_shard_records(str(export), cmf_name)}
        expected = {derive_cmf_and_shard_ids(s)[1]: _compute_orthogonality_defect(s.A) for s in shards}
        assert None not in expected.values()
        assert stored == expected


def test_update_shard_orthogonality_defects_fills_only_missing_values(tmp_path):
    """A stored numeric defect (older records computed it at extraction) is kept; a None is filled; other shards and
    unknown ids are untouched."""
    import json
    from dreamer.utils.storage.atlas_writer import (
        read_shard_records, shard_records_path, update_shard_orthogonality_defects,
    )
    path = shard_records_path(str(tmp_path), "c")
    rows = [dict(shard_id=f"c__{i}", cmf_id="c", shard_encoding=[1], dimensionality=2, dimension=1,
                 found_constants=[], interior_point=None, orthogonality_defect=v)
            for i, v in enumerate([None, 1.5, None])]
    with open(path, "w") as f:
        f.write("\n".join(json.dumps(r) for r in rows) + "\n")
    assert update_shard_orthogonality_defects(str(tmp_path), "c", {"c__0": 1.25, "c__1": 9.0, "zz": 2.0})
    assert [d.orthogonality_defect for d in read_shard_records(str(tmp_path), "c")] == [1.25, 1.5, None]
    assert not update_shard_orthogonality_defects(str(tmp_path), "c", {"c__0": 3.0})
    assert not update_shard_orthogonality_defects(str(tmp_path / "missing"), "c", {"c__0": 3.0})
