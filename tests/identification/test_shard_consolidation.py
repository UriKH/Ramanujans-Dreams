"""Shard consolidation pass (ledger R2 (w), (y); user 2026-11-26: "implement consolidation pass. Use a temporary file
so nothing is stored in memory. ... we need to ensure we still pass the checks usual LLL results go through").

Every identified trajectory of a shard is offered the shard's distinct forms after the shard's search; a form enters
the choice only if it passes every check an LLL candidate passes on THIS trajectory's columns (structural,
significance, required digits, convergence, held-out), and the same "level" choice decides.  The result then no
longer depends on the order the trajectories were identified in (with the shard cache, a trajectory saw only the forms
found before it).  Data: ``context/investigations/identify_lll/cmf_test/cache_check.py`` (4F3(½) shard 4140 #2: δ
−0.070 alone, +0.152 with the form of #4, whose P, Q share a factor 10^877 at depth 1000).
"""
import json
import os

import pytest
import sympy as sp

from dreamer.utils.identification import pipeline as pl
from dreamer.utils.identification.scoring import IntegerColumn

from identification_cases import walk_column
from test_identification_pipeline import _canon

START = (-10, -4, -10, -6, -2, -8, -2)
DIR_2 = (-2, -2, -2, -2, -1, -2, 0)          # shard 4140 #2
DIR_4 = (-2, -2, -2, -2, -1, -2, -2)         # shard 4140 #4
COLD = ((2518800, -1339930, 738464, -68841), (15120000, -7705200, 1282880, -68120))
BETTER = ((1748731950000, -1067616735330, 208744794392, -12402655733),
          (2522886912000, -1540245369600, 301155079680, -17893249920))


def _cmf():
    from ramanujantools.cmf import pFq as rt_pFq
    return rt_pFq(4, 3, sp.Rational(1, 2))


def _columns(direction, depth=1000):
    settings = pl.IdentifySettings()
    depths = sorted({round(f * depth) for f in settings.convergence_fractions} | {depth - 1, depth,
                                                                                  round(1.25 * depth)})
    return {d: IntegerColumn.from_rationals(walk_column(START, direction, d, cmf=_cmf())) for d in depths}


class TestRechoose:
    @pytest.mark.timeout(600)
    def test_shard_form_with_the_better_choice_wins(self):
        cols = _columns(DIR_2)
        r = pl.rechoose(cols, [COLD, BETTER], sp.log(2), pl.IdentifySettings(), depth=1000)
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.form) == _canon(BETTER)
        assert r.delta > 0.1

    @pytest.mark.timeout(600)
    def test_order_of_the_offered_forms_does_not_matter(self):
        cols = _columns(DIR_2)
        a = pl.rechoose(cols, [COLD, BETTER], sp.log(2), pl.IdentifySettings(), depth=1000)
        b = pl.rechoose(cols, [BETTER, COLD], sp.log(2), pl.IdentifySettings(), depth=1000)
        assert _canon(a.form) == _canon(b.form) and a.delta == pytest.approx(b.delta, abs=1e-12)

    @pytest.mark.timeout(600)
    def test_a_form_failing_the_checks_on_this_trajectory_is_not_used(self):
        """A form with coefficients of hundreds of digits cannot hold significantly on a column of ≈ 4200 digits (the
        significance rule charges for the coefficient size); it is never chosen, whatever its source."""
        huge = (tuple(x + 10 ** 300 * (i == 0) for i, x in enumerate(COLD[0])), COLD[1])
        cols = _columns(DIR_2)
        r = pl.rechoose(cols, [huge, COLD], sp.log(2), pl.IdentifySettings(), depth=1000)
        assert _canon(r.form) == _canon(COLD)
        r = pl.rechoose(cols, [huge], sp.log(2), pl.IdentifySettings(), depth=1000)
        assert r.reason != pl.Reason.IDENTIFIED and r.form is None


class TestConsolidateShard:
    @pytest.mark.timeout(900)
    def test_end_to_end(self, tmp_path, monkeypatch):
        """Two trajectories of shard 4140 identified separately (#2 finds the 10^7.2 form alone, #4 the 10^12.4 one):
        the rows record their columns in a temporary folder; the pass appends a patch row for #2 with the better form;
        the merged rows hold it; the temporary folder is removed."""
        from ramanujantools import Position
        from dreamer.configs import config
        from dreamer.search.searchers import shard_consolidation as sc
        from dreamer.utils.constants import ready_made_consts as R
        from dreamer.utils.storage.importer import Importer
        from dreamer.utils.multi_processing import write_jsonl_line
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler, build_trajectory_dtos
        monkeypatch.setattr(config.system, "EXPORT_SEARCH_RESULTS", str(tmp_path))
        monkeypatch.setattr(config.search, "CONSOLIDATE_SHARD_FORMS", True)
        # the congruence-constrained calls off: with them #2 finds the better form by itself (nothing to consolidate)
        monkeypatch.setattr(config.identification, "MODULAR_LCM_FACTORS", ())
        cmf = _cmf()
        keys = list(cmf.matrices.keys())
        const = R.log(2)
        shard_id = "shard-test"
        out = os.path.join(str(tmp_path), f"{shard_id}.jsonl")
        sc.start_consolidation(out)                 # what a searcher does at the start of a shard
        with open(out, "w") as fh:
            for direction in (DIR_2, DIR_4):
                d_pos, s_pos = Position(dict(zip(keys, direction))), Position(dict(zip(keys, START)))
                h = TrajectoryAttributesHandler.from_cmf(cmf, d_pos, s_pos, constant=const.value_sympy, walk_type=1)
                for dto in build_trajectory_dtos(h, cmf_id="cmf", shard_id=shard_id, cmf_name="4f3",
                                                 shard_encoding_str="enc", start=s_pos, direction=d_pos,
                                                 constants=[const]):
                    write_jsonl_line(dto, fh)
        assert os.path.isdir(sc.consolidation_dir(out))
        changed = sc.consolidate_shard(out, [const])
        assert changed == 1
        rows = Importer._read_jsonl(out, merge=True)
        by_dir = {tuple(int(x) for x in r["direction"]): r for r in rows}
        r2 = by_dir[DIR_2]
        assert _canon((tuple(int(x) for x in r2["p_vector"]), tuple(int(x) for x in r2["q_vector"]))) == _canon(BETTER)
        assert r2["delta"] > 0.1 and "consolidated" in (r2.get("identify_note") or "")
        assert not os.path.exists(sc.consolidation_dir(out))

    @pytest.mark.timeout(300)
    def test_rows_built_outside_a_search_leave_no_files(self, tmp_path, monkeypatch):
        """Only a shard whose search started the pass (:func:`start_consolidation`) records columns: rows built
        elsewhere (tests, analysis, any other caller of ``build_trajectory_dtos``) must not leave a temporary folder
        that no pass will remove (found 2026-11-28: ``search_results.tempdir/*.jsonl.consolidate``)."""
        from ramanujantools import Position
        from dreamer.configs import config
        from dreamer.search.searchers import shard_consolidation as sc
        from dreamer.utils.constants import ready_made_consts as R
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler, build_trajectory_dtos
        monkeypatch.setattr(config.system, "EXPORT_SEARCH_RESULTS", str(tmp_path))
        monkeypatch.setattr(config.search, "CONSOLIDATE_SHARD_FORMS", True)
        cmf = _cmf()
        keys = list(cmf.matrices.keys())
        d_pos, s_pos = Position(dict(zip(keys, DIR_2))), Position(dict(zip(keys, START)))
        h = TrajectoryAttributesHandler.from_cmf(cmf, d_pos, s_pos, constant=R.log(2).value_sympy, walk_type=1)
        dtos = build_trajectory_dtos(h, cmf_id="cmf", shard_id="no-search", cmf_name="4f3", shard_encoding_str="enc",
                                     start=s_pos, direction=d_pos, constants=[R.log(2)])
        assert dtos[0].identified
        assert os.listdir(str(tmp_path)) == []
