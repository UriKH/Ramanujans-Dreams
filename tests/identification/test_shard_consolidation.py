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
import pickle
import shutil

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


class TestChooseBestDelta:
    """Choice A (user 2026-12-05: "Do A"): among the offered forms that pass every check on THIS trajectory's columns,
    the one with the highest δ at the held-out depth."""

    @pytest.mark.timeout(600)
    def test_shard_form_with_the_better_delta_wins_in_any_order(self):
        """Shard 4140 #2: the sibling's form (δ +0.15) beats its own (δ −0.07), whatever the order offered."""
        cols = _columns(DIR_2)
        a = pl.choose_best_delta(cols, [COLD, BETTER], sp.log(2), pl.IdentifySettings(), depth=1000)
        assert a.reason == pl.Reason.IDENTIFIED
        assert _canon(a.form) == _canon(BETTER)
        assert a.delta > 0.1
        b = pl.choose_best_delta(cols, [BETTER, COLD], sp.log(2), pl.IdentifySettings(), depth=1000)
        assert _canon(a.form) == _canon(b.form) and a.delta == pytest.approx(b.delta, abs=1e-12)

    @pytest.mark.timeout(600)
    def test_a_form_failing_the_checks_on_this_trajectory_is_not_used(self):
        """A form with coefficients of hundreds of digits cannot hold significantly on a column of ≈ 4200 digits (the
        significance rule charges for the coefficient size); it is never chosen, whatever its source."""
        huge = (tuple(x + 10 ** 300 * (i == 0) for i, x in enumerate(COLD[0])), COLD[1])
        cols = _columns(DIR_2)
        r = pl.choose_best_delta(cols, [huge, COLD], sp.log(2), pl.IdentifySettings(), depth=1000)
        assert _canon(r.form) == _canon(COLD)
        r = pl.choose_best_delta(cols, [huge], sp.log(2), pl.IdentifySettings(), depth=1000)
        assert r.reason != pl.Reason.IDENTIFIED and r.form is None

    @pytest.mark.timeout(600)
    def test_given_dependences_give_the_same_choice(self):
        """The identification's dependences, stored with the row, replace the LLL recomputation (user 2026-12-05:
        "you can store the dependences if these are not too big")."""
        cols = _columns(DIR_2)
        s = pl.IdentifySettings()
        depths = sorted({round(f * 1000) for f in s.convergence_fractions} | {999, 1000})
        deps = pl._dependences(cols[1000], cols[depths[0]], s)
        a = pl.choose_best_delta(cols, [COLD, BETTER], sp.log(2), s, depth=1000)
        b = pl.choose_best_delta(cols, [COLD, BETTER], sp.log(2), s, depth=1000, dependences=deps)
        assert _canon(a.form) == _canon(b.form) and a.delta == b.delta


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
        # the congruence-constrained calls and the common-factor cells off: with them #2 finds the better form by
        # itself (nothing to consolidate)
        monkeypatch.setattr(config.identification, "MODULAR_LCM_FACTORS", ())
        monkeypatch.setattr(config.identification, "COMMON_FACTOR_SEARCH", "off")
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


# ----------------------------------------------------------------------------------------------------------------
# R50 (consolidation pass cost), user 2026-12-05: never a lower δ, parallel rows, the 10 best-δ forms, stored
# dependences, the row's own form not re-scored.

def _build_shard(folder):
    """The two rows of shard 4140 (#2 alone finds COLD, #4 finds BETTER), recorded as a shard search does."""
    from ramanujantools import Position
    from dreamer.configs import config
    from dreamer.search.searchers import shard_consolidation as sc
    from dreamer.utils.constants import ready_made_consts as R
    from dreamer.utils.multi_processing import write_jsonl_line
    from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler, build_trajectory_dtos
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config.system, "EXPORT_SEARCH_RESULTS", str(folder))
        mp.setattr(config.search, "CONSOLIDATE_SHARD_FORMS", True)
        mp.setattr(config.identification, "MODULAR_LCM_FACTORS", ())
        mp.setattr(config.identification, "COMMON_FACTOR_SEARCH", "off")      # else each row finds the form itself
        cmf = _cmf()
        keys = list(cmf.matrices.keys())
        const = R.log(2)
        out = os.path.join(str(folder), "shard-test.jsonl")
        sc.start_consolidation(out)
        with open(out, "w") as fh:
            for direction in (DIR_2, DIR_4):
                d_pos, s_pos = Position(dict(zip(keys, direction))), Position(dict(zip(keys, START)))
                h = TrajectoryAttributesHandler.from_cmf(cmf, d_pos, s_pos, constant=const.value_sympy, walk_type=1)
                for dto in build_trajectory_dtos(h, cmf_id="cmf", shard_id="shard-test", cmf_name="4f3",
                                                 shard_encoding_str="enc", start=s_pos, direction=d_pos,
                                                 constants=[const]):
                    write_jsonl_line(dto, fh)
    return out, const


@pytest.fixture(scope="module")
def built_shard(tmp_path_factory):
    folder = tmp_path_factory.mktemp("shard4140")
    out, const = _build_shard(folder)
    return folder, out, const


@pytest.fixture
def shard_copy(built_shard, tmp_path):
    """A fresh copy of the built shard (JSONL + row files) per test."""
    folder, out, const = built_shard
    dst = tmp_path / "copy"
    shutil.copytree(folder, dst)
    return str(dst / os.path.basename(out)), const


def _row_files(out):
    from dreamer.search.searchers import shard_consolidation as sc
    d = sc.consolidation_dir(out)
    return {f: os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".pkl")}


def _read(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _set_delta(out, path, rec, delta):
    """Give a row a new δ in its row file and in the shard JSONL (a later line), so the file still matches its row."""
    rec["delta"] = delta
    with open(path, "wb") as fh:
        pickle.dump(rec, fh)
    with open(out, "a") as fh:
        fh.write(json.dumps({"trajectory_id": rec["trajectory_id"], "constant": rec["constant"], "delta": delta}) + "\n")


def _patches(out):
    rows = []
    for line in open(out):
        r = json.loads(line)
        if "consolidated" in str(r.get("identify_note") or ""):
            rows.append(r)
    return rows


class TestNeverLowerDelta:
    @pytest.mark.timeout(900)
    def test_a_form_with_a_lower_delta_never_replaces_the_rows_form(self, shard_copy):
        """#2's own δ raised above what BETTER reaches there (0.152): the pass must keep #2's form."""
        from dreamer.search.searchers import shard_consolidation as sc
        out, const = shard_copy
        for path in _row_files(out).values():
            rec = _read(path)
            if _canon(rec["form"]) == _canon(COLD):
                _set_delta(out, path, rec, 0.5)
        assert sc.consolidate_shard(out, [const]) == 0
        assert _patches(out) == []

    @pytest.mark.timeout(900)
    def test_float_noise_is_not_a_gain(self, shard_copy):
        """Equivalent forms reach the same δ up to float rounding (2e-16 seen on π/√3 shard 36d7): no patch for that."""
        from dreamer.search.searchers import shard_consolidation as sc
        from dreamer.utils.identification.scoring import IntegerColumn
        out, const = shard_copy
        for path in _row_files(out).values():
            rec = _read(path)
            if _canon(rec["form"]) == _canon(COLD):
                cols = {d: IntegerColumn(a=a, denominator=den) for d, (a, den) in rec["columns"].items()}
                r = pl.choose_best_delta(cols, [BETTER], const.value_sympy, rec["settings"], depth=rec["fit_depth"])
                _set_delta(out, path, rec, r.delta - 2e-16)
        assert sc.consolidate_shard(out, [const]) == 0


class TestStoredDependences:
    @pytest.mark.timeout(900)
    def test_row_file_holds_the_identifications_dependences(self, shard_copy):
        """Stored dependences equal the recomputation on the stored columns (same depth, same settings)."""
        from dreamer.utils.identification.scoring import IntegerColumn
        out, _ = shard_copy
        for path in _row_files(out).values():
            rec = _read(path)
            assert "dependences" in rec and rec["dependences"] is not None
            cols = {d: IntegerColumn(a=a, denominator=den) for d, (a, den) in rec["columns"].items()}
            N, s = rec["fit_depth"], rec["settings"]
            shallow = min(round(f * N) for f in s.convergence_fractions)
            unit = rec.get("unit_levels")
            top = None if not unit else pl._top_level(pl.EigenInfo(top_tie=False, unit_levels=tuple(unit)), N)
            assert [tuple(d) for d in rec["dependences"]] == pl._dependences(cols[N], cols[shallow], s, top_level=top)


class TestOfferedForms:
    def test_best_delta_forms_capped_and_ranked(self, tmp_path, monkeypatch):
        """Forms ranked by the best δ any row of the shard reached with them, at most CONSOLIDATION_MAX_FORMS; later
        lines of the JSONL win (patches)."""
        from dreamer.configs import config
        from dreamer.search.searchers import shard_consolidation as sc
        out = tmp_path / "s.jsonl"
        rows = []
        for i in range(15):          # form i reached δ i/100 on row t{i}
            rows.append({"trajectory_id": f"t{i}", "constant": "c", "identified": True, "delta": i / 100,
                         "p_vector": [1, i + 1], "q_vector": [1, i + 2]})
        rows.append({"trajectory_id": "t99", "constant": "c", "identified": True, "delta": 0.99,
                     "p_vector": [1, 1], "q_vector": [1, 2]})     # form 0 also reached 0.99 elsewhere
        rows.append({"trajectory_id": "t14", "constant": "c", "identified": False, "delta": None})  # later line wins
        rows.append({"trajectory_id": "u", "constant": "d", "identified": True, "delta": 0.1,
                     "p_vector": [1, 7], "q_vector": [1, 9]})
        out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        monkeypatch.setattr(config.search, "CONSOLIDATION_MAX_FORMS", 10)
        forms = sc.shard_forms(str(out))
        assert set(forms) == {"c", "d"}
        assert forms["c"][0] == ((1, 1), (1, 2))                         # best δ 0.99
        assert forms["c"][1:] == [((1, i + 1), (1, i + 2)) for i in range(13, 4, -1)]   # t14 dropped
        assert len(forms["c"]) == 10 and forms["d"] == [((1, 7), (1, 9))]

    @pytest.mark.timeout(900)
    def test_own_form_is_not_offered_again(self, shard_copy, monkeypatch):
        """The row's own form is already scored (its stored δ): only the other forms are rescored."""
        from dreamer.search.searchers import shard_consolidation as sc
        out, const = shard_copy
        offered = []
        real = pl.choose_best_delta

        def spy(cols, forms, *a, **k):
            offered.append([_canon(f) for f in forms])
            return real(cols, forms, *a, **k)
        monkeypatch.setattr(pl, "choose_best_delta", spy)
        sc.consolidate_shard(out, [const])
        assert sorted(offered) == sorted([[_canon(BETTER)], [_canon(COLD)]])


class TestParallel:
    @pytest.mark.timeout(900)
    def test_pool_gives_the_same_patches_as_serial(self, built_shard, tmp_path):
        """The pass in a worker pool writes exactly the serial pass's patches and removes its temporary folder."""
        from dreamer.search.searchers import shard_consolidation as sc
        from dreamer.utils.resilient_pool import ResilientPool
        folder, out, const = built_shard
        results = []
        for name, use_pool in (("serial", False), ("pool", True)):
            dst = tmp_path / name
            shutil.copytree(folder, dst)
            o = str(dst / os.path.basename(out))
            if use_pool:
                pool = ResilientPool(2, name="consolidation test pool")
                try:
                    n = sc.consolidate_shard(o, [const], pool=pool)
                finally:
                    pool.close()
                    pool.join()
            else:
                n = sc.consolidate_shard(o, [const])
            results.append((n, sorted(json.dumps(p, sort_keys=True) for p in _patches(o))))
            assert not os.path.exists(sc.consolidation_dir(o))
        assert results[0] == results[1] and results[0][0] == 1


# ----------------------------------------------------------------------------------------------------------------
# Audit 2026-12-24 finding #5 (C1), ledger R102: a speculative look-ahead walk that SA never claims runs
# ``build_trajectory_dtos`` in a worker, so it leaves a row file, but its row is never written; the pass then appended
# patch lines with no base row (kite job 5031402: 2,709 such lines in 36 shard files).

class TestOrphanRowFiles:
    @pytest.mark.timeout(900)
    def test_row_file_without_a_base_row_gets_no_patch(self, shard_copy):
        """A row file whose (trajectory, constant) has no base row in the shard JSONL (a dropped look-ahead walk: here
        #2's columns under another trajectory id) is offered no form and gets no patch line; the real #2 row still gets
        its patch.  An orphan patch line already in the file (written by the pass before this fix) is read as before:
        it holds no base row either, and the merged rows still load."""
        from dreamer.search.searchers import shard_consolidation as sc
        from dreamer.utils.storage.importer import Importer
        out, const = shard_copy
        cold = next(p for p in _row_files(out).values() if _canon(_read(p)["form"]) == _canon(COLD))
        orphans = ("shard-test__dropped", "shard-test__old_orphan")
        for tid in orphans:
            rec = _read(cold)
            rec["trajectory_id"] = tid
            with open(os.path.join(sc.consolidation_dir(out), f"{sc._safe(tid)}__{sc._safe(rec['constant'])}.pkl"),
                      "wb") as fh:
                pickle.dump(rec, fh)
        with open(out, "a") as fh:                  # an old orphan patch line: no direction, start or fingerprint
            fh.write(json.dumps({"trajectory_id": orphans[1], "constant": const.name, "identified": True,
                                 "delta": 0.15, "p_vector": list(BETTER[0]), "q_vector": list(BETTER[1]),
                                 "identify_note": "consolidated: a form found on another trajectory of the shard"})
                     + "\n")
        assert sc.consolidate_shard(out, [const]) == 1
        patched = [r["trajectory_id"] for r in _patches(out)]
        assert patched.count(orphans[1]) == 1 and orphans[0] not in patched     # only the old line, no new one
        rows = Importer._read_jsonl(out, merge=True)
        r2 = next(r for r in rows if r.get("direction") and tuple(int(x) for x in r["direction"]) == DIR_2)
        assert _canon((tuple(int(x) for x in r2["p_vector"]), tuple(int(x) for x in r2["q_vector"]))) == _canon(BETTER)
        assert not os.path.exists(sc.consolidation_dir(out))


class TestDefaults:
    def test_on_by_default_all_forms_with_an_off_knob(self, tmp_path, monkeypatch):
        """User 2026-12-05: on by default with a knob to turn it off ("By default turn on ... add a knob"); no cap on
        the offered forms by default ("No cap — set the default to 0")."""
        from dreamer.configs import config
        from dreamer.search.searchers import shard_consolidation as sc
        assert config.search.CONSOLIDATE_SHARD_FORMS is True
        assert config.search.CONSOLIDATION_MAX_FORMS == 0
        rows = tmp_path / "rows.jsonl"
        rows.write_text("\n".join(json.dumps({"trajectory_id": f"t{i}", "constant": "c", "identified": True,
                                              "delta": i / 100, "p_vector": [1, i + 1], "q_vector": [1, i + 2]})
                                  for i in range(25)) + "\n")
        assert len(sc.shard_forms(str(rows))["c"]) == 25
        out = str(tmp_path / "s.jsonl")
        monkeypatch.setattr(config.search, "CONSOLIDATE_SHARD_FORMS", False)
        sc.start_consolidation(out)
        assert not os.path.exists(sc.consolidation_dir(out))
        assert sc.consolidate_shard(out, []) == 0


class TestMonitor:
    @pytest.mark.timeout(900)
    def test_pass_is_a_monitor_task(self, shard_copy, monkeypatch):
        """User 2026-12-05: "add the monitor task too" — a "consolidation shard …" node with one step per row,
        and its counts in the shard_end event."""
        from runmon import events as ev
        from runmon.progress import TaskNode
        from dreamer.search.searchers import shard_consolidation as sc
        from dreamer.utils import monitoring
        out, const = shard_copy
        steps = []
        real = TaskNode.advance

        def spy(self, n=1):
            steps.append(n)
            real(self, n)
        monkeypatch.setattr(TaskNode, "advance", spy)
        run_dir = monitoring.start_run("consolidation")
        try:
            with monitoring.stage("search"):
                assert sc.consolidate_shard(out, [const]) == 1
        finally:
            monitoring.end_run()
        ends = [e for e in ev.iter_events(os.path.join(run_dir, "events.jsonl"))
                if e["kind"] == "shard_end" and e["f"].get("label") == "consolidation"]
        assert len(ends) == 1 and ends[0]["f"]["status"] == "done"
        assert ends[0]["f"]["metrics"]["changed"] == 1 and ends[0]["f"]["metrics"]["rows"] == 2
        assert sum(steps) == 2


# ----------------------------------------------------------------------------------------------------------------
# Audit 2026-12-24 finding #6 (A3/D11), ledger R102: start_consolidation wiped the folder at every attempt, so after a
# shard retry or a resumed job the rows walked in the earlier attempt (cached now, not walked again: no new file) were
# never offered the shard's forms — the consolidated δ depended on whether the shard was interrupted.

class TestInterruptedAttempt:
    @pytest.mark.timeout(900)
    def test_rows_of_an_interrupted_attempt_are_still_consolidated(self, shard_copy, monkeypatch):
        """Attempt 1 identified both rows (files written) and was killed before its pass; attempt 2 starts the pass
        again and finds both rows cached (no walk, no new file): #2 still gets BETTER, as without the interruption."""
        from dreamer.configs import config
        from dreamer.search.searchers import shard_consolidation as sc
        out, const = shard_copy
        monkeypatch.setattr(config.search, "CONSOLIDATE_SHARD_FORMS", True)
        sc.start_consolidation(out)                 # the retry / resumed job
        assert len(_row_files(out)) == 2
        assert sc.consolidate_shard(out, [const]) == 1
        assert [_canon((tuple(p["p_vector"]), tuple(p["q_vector"]))) for p in _patches(out)] == [_canon(BETTER)]
        assert not os.path.exists(sc.consolidation_dir(out))

    @pytest.mark.timeout(900)
    @pytest.mark.parametrize("change", ["unidentified", "other_form"])
    def test_a_file_is_not_applied_to_a_row_that_changed(self, shard_copy, change):
        """A kept file belongs to the row as it was walked then; when the stored row is different now (re-walked in a
        later attempt: unidentified, or identified with another form, so no new file replaced the old one) the file is
        stale and the row gets no patch from it."""
        from dreamer.search.searchers import shard_consolidation as sc
        out, const = shard_copy
        rows = [json.loads(line) for line in open(out)]
        r2 = next(r for r in rows if tuple(int(x) for x in r["direction"]) == DIR_2)
        newer = dict(r2)
        extra = []
        if change == "unidentified":
            newer.update(identified=False, delta=-1.0, p_vector=None, q_vector=None)
            extra.append(dict(r2, trajectory_id="shard-test__other"))   # keeps COLD a shard form: two forms offered
        else:                                       # same level, another (scaled) form: not the file's form
            newer.update(p_vector=[2 * x for x in COLD[0]], q_vector=[3 * x for x in COLD[1]], delta=-0.2)
        with open(out, "a") as fh:
            for r in [newer] + extra:
                fh.write(json.dumps(r) + "\n")
        assert sc.consolidate_shard(out, [const]) == 0
        assert _patches(out) == []

    @pytest.mark.timeout(900)
    def test_file_matches_its_stored_row(self, shard_copy):
        """The match the staleness check relies on: each file's form and δ equal its stored row's (δ exactly: the
        same float, through JSON)."""
        out, _ = shard_copy
        rows = {r["trajectory_id"]: r for r in map(json.loads, open(out))}
        for path in _row_files(out).values():
            rec = _read(path)
            row = rows[rec["trajectory_id"]]
            assert _canon(rec["form"]) == _canon((row["p_vector"], row["q_vector"]))
            assert rec["delta"] == row["delta"]


# ----------------------------------------------------------------------------------------------------------------
# Audit 2026-12-24 finding #6, remaining case (ledger R102): a shard COMPLETED in an earlier run is searched again; its
# stored rows are reused without a walk, so they have no row file and were never offered the forms the new run finds.
# User 2026-12-25: re-walk only if a new form was discovered which no trajectory of the shard holds ("consolidation
# should have already tried it if any of the trajectories have it"); a re-walk's result is kept when its δ is higher.

def _standin_shard(cache_forms=()):
    """The 4F3(½) CMF as the pass sees the fixture's shard: its CMF and name, walk type 1 (the fixture rows' type) and
    the shard's form cache (the eval pool's (p, q) log holds the forms this run found)."""
    import types
    from dreamer.utils.storage.frequency_list import FrequencyList
    cache = FrequencyList(100)
    for p, q in cache_forms:
        cache.append((tuple(sp.Integer(x) for x in p), tuple(sp.Integer(x) for x in q)))
    return types.SimpleNamespace(cmf=_cmf(), cmf_name="4f3", use_inv_t=True, cache=cache)


@pytest.fixture
def new_run(shard_copy, monkeypatch):
    """The fixture shard under the settings its rows were identified with (so they stay fresh), exported where the
    copy lies (row files of re-walks land in its folder)."""
    from dreamer.configs import config
    out, const = shard_copy
    monkeypatch.setattr(config.system, "EXPORT_SEARCH_RESULTS", os.path.dirname(out))
    monkeypatch.setattr(config.search, "CONSOLIDATE_SHARD_FORMS", True)
    monkeypatch.setattr(config.identification, "MODULAR_LCM_FACTORS", ())
    monkeypatch.setattr(config.identification, "COMMON_FACTOR_SEARCH", "off")
    return out, const


def _reuse(out, form):
    """Make the rows holding *form* rows of an earlier, completed run: their row files are gone (its pass removed
    the folder), the stored rows stay."""
    for path in _row_files(out).values():
        if _canon(_read(path)["form"]) == _canon(form):
            os.remove(path)


def _count_rewalks(monkeypatch):
    """Spy on the pass's re-walk task; returns the list of re-walked trajectory ids."""
    from dreamer.search.searchers import shard_consolidation as sc
    calls, real = [], sc._rewalk_row

    def spy(task):
        calls.append(task[1]["trajectory_id"])
        return real(task)
    monkeypatch.setattr(sc, "_rewalk_row", spy)
    return calls


def _merged(out, direction):
    from dreamer.utils.storage.importer import Importer
    rows = Importer._read_jsonl(out, merge=True)
    return next(r for r in rows if r.get("direction") and tuple(int(x) for x in r["direction"]) == direction)


def _form_of(row):
    return _canon((tuple(int(x) for x in row["p_vector"]), tuple(int(x) for x in row["q_vector"])))


def _consolidate(out, const, cache_forms=()):
    from dreamer.search.searchers import shard_consolidation as sc
    return sc.consolidate_shard(out, [const], shard=_standin_shard(cache_forms), shard_encoding_str="enc")


class TestReusedRowsOfACompletedRun:
    @pytest.mark.timeout(900)
    @pytest.mark.parametrize("cache", ["empty", "holds_new_form"])
    def test_reused_row_is_rewalked_and_gets_the_new_form(self, new_run, monkeypatch, cache):
        """#2 (COLD) is stored by an earlier completed run; this run finds BETTER on #4, a form no stored reused row
        holds: #2 is re-walked (once) and ends with BETTER — from the offer (the re-walk reproduces COLD), or from the
        re-walk itself when the shard's form cache already holds BETTER (its higher δ is kept)."""
        out, const = new_run
        _reuse(out, COLD)
        walks = _count_rewalks(monkeypatch)
        _consolidate(out, const, [BETTER] if cache == "holds_new_form" else ())
        assert len(walks) == 1
        r2 = _merged(out, DIR_2)
        assert _form_of(r2) == _canon(BETTER) and r2["delta"] > 0.1
        lines = [json.loads(line) for line in open(out)]
        via = [r for r in lines if r["trajectory_id"] == r2["trajectory_id"]
               and ("consolidation_rewalk" in r or "consolidated" in str(r.get("identify_note") or ""))]
        assert len(via) == 1 and ("consolidation_rewalk" in via[0]) == (cache == "holds_new_form")

    @pytest.mark.timeout(900)
    def test_no_rewalk_when_every_new_form_is_held_by_a_stored_row(self, new_run, monkeypatch):
        """Both rows are reused (COLD and BETTER stored); this run's only row holds COLD (#2's columns under another
        trajectory): no form is new, so nothing is re-walked (the earlier pass already offered COLD and BETTER)."""
        out, const = new_run
        cold = next(p for p in _row_files(out).values() if _canon(_read(p)["form"]) == _canon(COLD))
        rec = _read(cold)
        rows = [json.loads(line) for line in open(out)]
        base = dict(next(r for r in rows if r["trajectory_id"] == rec["trajectory_id"]),
                    trajectory_id="shard-test__new")
        _reuse(out, COLD)
        _reuse(out, BETTER)
        rec["trajectory_id"] = "shard-test__new"
        with open(os.path.join(os.path.dirname(cold), f"shard-test__new__{rec['constant']}.pkl"), "wb") as fh:
            pickle.dump(rec, fh)
        with open(out, "a") as fh:
            fh.write(json.dumps(base) + "\n")
        walks = _count_rewalks(monkeypatch)
        _consolidate(out, const)
        assert walks == []

    @pytest.mark.timeout(900)
    def test_a_later_pass_rewalks_nothing(self, new_run, monkeypatch):
        """After the pass that re-walked #2, a later run that walks #4 again (BETTER, now held by both stored rows)
        re-walks nothing."""
        from dreamer.search.searchers import shard_consolidation as sc
        out, const = new_run
        _reuse(out, COLD)
        better = next(p for p in _row_files(out).values() if _canon(_read(p)["form"]) == _canon(BETTER))
        saved = open(better, "rb").read()
        walks = _count_rewalks(monkeypatch)
        _consolidate(out, const)
        assert len(walks) == 1
        sc.start_consolidation(out)                 # the later run
        with open(better, "wb") as fh:
            fh.write(saved)
        _consolidate(out, const)
        assert len(walks) == 1

    @pytest.mark.timeout(900)
    def test_a_rewalk_with_a_lower_delta_never_lowers_the_row(self, new_run, monkeypatch):
        """#2's stored δ is 0.5 (above what its re-walk, COLD at −0.07, and BETTER, 0.15, reach): the re-walk runs (a
        new form exists) but the row keeps its form and δ, and no line is written for it."""
        out, const = new_run
        _reuse(out, COLD)
        rows = [json.loads(line) for line in open(out)]
        r2 = next(r for r in rows if tuple(int(x) for x in r["direction"]) == DIR_2)
        with open(out, "a") as fh:
            fh.write(json.dumps({"trajectory_id": r2["trajectory_id"], "constant": r2["constant"],
                                 "delta": 0.5}) + "\n")
        n_lines = sum(1 for _ in open(out))
        walks = _count_rewalks(monkeypatch)
        _consolidate(out, const)
        assert len(walks) == 1
        m = _merged(out, DIR_2)
        assert _form_of(m) == _canon(COLD) and m["delta"] == 0.5
        assert sum(1 for _ in open(out)) == n_lines


class TestNewForms:
    def test_new_forms_against_the_offered_selection(self, tmp_path, monkeypatch):
        """NEW = the forms the pass offers now that the earlier pass could not have offered: the table (best-δ forms,
        capped by CONSOLIDATION_MAX_FORMS) of all rows minus the table of the reused rows alone."""
        from dreamer.configs import config
        from dreamer.search.searchers import shard_consolidation as sc
        out = tmp_path / "s.jsonl"

        def write(rows):
            out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

        def row(tid, delta, form):
            return {"trajectory_id": tid, "constant": "c", "identified": True, "delta": delta,
                    "p_vector": [1, form], "q_vector": [1, form + 1]}
        reused = {("a", "c"), ("b", "c")}
        write([row("a", 0.9, 1), row("b", 0.1, 2), row("new", 0.5, 2)])
        assert sc.new_forms(str(out), reused) == {}                       # form 2 is held by b
        write([row("a", 0.9, 1), row("b", 0.1, 2), row("new", 0.5, 3)])
        assert sc.new_forms(str(out), reused) == {"c": {((1, 3), (1, 4))}}
        monkeypatch.setattr(config.search, "CONSOLIDATION_MAX_FORMS", 2)
        write([row("a", 0.9, 1), row("b", 0.1, 2), row("new", 0.05, 3)])
        assert sc.new_forms(str(out), reused) == {}                       # form 3 is not offered (cap 2: forms 1, 2)
        write([row("a", 0.9, 1), row("b", 0.1, 2), row("new", 0.5, 3)])
        assert sc.new_forms(str(out), reused) == {"c": {((1, 3), (1, 4))}}   # offered now (cap 2: forms 1, 3)
        monkeypatch.setattr(config.search, "CONSOLIDATION_MAX_FORMS", 1)
        assert sc.new_forms(str(out), reused) == {}                       # one form offered: no offer at all

    @pytest.mark.timeout(900)
    def test_rewalk_on_the_eval_pool_takes_the_workers_shard(self, new_run, monkeypatch):
        """On the shard's eval pool the task carries no shard: the worker's (``_POOL_STATE``) is used; the result is
        the in-process one."""
        from dreamer.search.methods.flatland.parallel_eval_worker import _POOL_STATE
        from dreamer.search.searchers import shard_consolidation as sc
        out, const = new_run
        _reuse(out, COLD)
        monkeypatch.setitem(_POOL_STATE, "shard", _standin_shard())
        tasks = []

        class InlineEvalPool:                       # a worker of the eval pool, in this process
            def imap(self, fn, items):
                for t in items:
                    tasks.append(t)
                    yield fn(t)
        sc.consolidate_shard(out, [const], pool=InlineEvalPool(), shard=_standin_shard(), shard_encoding_str="enc")
        assert [t[0] for t in tasks if len(t) == 4 and isinstance(t[1], dict)] == [None]     # the re-walk task
        r2 = _merged(out, DIR_2)
        assert _form_of(r2) == _canon(BETTER) and r2["delta"] > 0.1
