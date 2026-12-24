"""End-of-shard deep re-walk of the finalists (ledger R96; user 2026-12-24: "yes please do it, it sounds like a
possible improvement which shouldn't be expensive").

After a shard's micro-climb and consolidation, the top ``DEEP_REWALK_FINALISTS`` distinct finalists (identical δ and
form count once) are re-walked deeper with their stored form (no LLL), unless the winner is clear (fewer than 2
within ``DEEP_REWALK_GATE_BAND`` of the best). The shard best is chosen by the mean δ over the depths walked; the
search row stays unchanged and the deep result is recorded alongside it. The budget is a share of the shard's own
search time, predicted per ray from its measured cost (cumulative cost ∝ depth^α), with a hard stop on measured time
and a whole-run cap. Prototype and measurements: ``context/investigations/search_speed/r96_deep_rewalk/``.

Coverage:
  - the gate; de-duplication of finalists; the per-ray budget stop (prediction and hard stop); the run cap;
  - the choice by mean δ over the common depths;
  - settings validation; OFF by default with byte-identical rows;
  - end to end on a small CMF (2F1 log 2 shards) through the usual route.
"""
import json
import math
import os
import time

import mpmath
import pytest
import sympy as sp

from dreamer.configs import config
from dreamer.configs.search import validate_deep_rewalk
from dreamer.search.searchers import deep_rewalk as dr


def _row(tid, delta, p=(1, 2), q=(3, 4), direction=(1, 0), const="log(2)", **extra):
    """One flat stored (trajectory, constant) row."""
    return {"trajectory_id": tid, "constant": const, "identified": True, "delta": delta,
            "p_vector": list(p), "q_vector": list(q), "direction": list(direction), "start_point": [0, 0],
            "projection_column": 0, "walk_depth": 1000, **extra}


def _seen(*rows):
    """``{trajectory_id: {constant: row}}``."""
    out = {}
    for r in rows:
        out.setdefault(r["trajectory_id"], {})[r["constant"]] = r
    return out


@pytest.fixture(autouse=True)
def _run_id(monkeypatch):
    """This run's id: deep re-walk records and patches of another run are ignored."""
    from dreamer.configs.system import sys_config
    monkeypatch.setattr(sys_config, "RUN_ID", "run1")


class FakeClock:
    """A clock that advances only when a fake walk step says so."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


# --------------------------------------------------------------------------------------------- gate


class TestGate:
    def test_two_within_the_band_pass(self):
        assert dr.passes_gate([0.500, 0.4951, 0.30], band=0.005)

    def test_band_edge_is_inclusive(self):
        assert dr.passes_gate([0.5, 0.495], band=0.005)

    def test_clear_winner_is_skipped(self):
        assert not dr.passes_gate([0.500, 0.494, 0.40], band=0.005)

    def test_one_finalist_is_skipped(self):
        assert not dr.passes_gate([0.5], band=0.005)
        assert not dr.passes_gate([], band=0.005)


# --------------------------------------------------------------------------------------------- finalists


class TestFinalists:
    def test_permutation_copies_count_once(self):
        """The 8F7 seed shard: the top 4 rays are permutation copies with identical δ and form; counted once."""
        copies = [_row(f"t{i}", 0.31, direction=(i + 1, 1)) for i in range(4)]
        other = _row("u", 0.30, p=(5, 6), q=(7, 8))
        got = dr.select_finalists(_seen(*copies, other), "log(2)", k=5, duplicate_tol=1e-12)
        assert len(got) == 2
        assert got[0]["delta"] == 0.31 and got[1]["trajectory_id"] == "u"

    def test_copy_kept_is_the_shortest_direction(self):
        rows = [_row("long", 0.31, direction=(5, 5)), _row("short", 0.31, direction=(1, 1))]
        got = dr.select_finalists(_seen(*rows), "log(2)", k=5, duplicate_tol=1e-12)
        assert [r["trajectory_id"] for r in got] == ["short"]

    def test_same_delta_other_form_is_distinct(self):
        rows = [_row("a", 0.31), _row("b", 0.31, p=(9, 9), q=(1, 1))]
        assert len(dr.select_finalists(_seen(*rows), "log(2)", k=5, duplicate_tol=1e-12)) == 2

    def test_negated_form_is_the_same_form(self):
        rows = [_row("a", 0.31, p=(1, 2), q=(3, 4)), _row("b", 0.31, p=(-1, -2), q=(-3, -4), direction=(2, 1))]
        assert len(dr.select_finalists(_seen(*rows), "log(2)", k=5, duplicate_tol=1e-12)) == 1

    def test_top_k_after_dedup_best_first(self):
        rows = [_row(f"t{i}", 0.3 - 0.001 * i, p=(i, 1), q=(1, i + 1)) for i in range(8)]
        rows += [_row("dup", 0.3, p=(0, 1), q=(1, 1), direction=(3, 2))]          # copy of t0: no slot
        got = dr.select_finalists(_seen(*rows), "log(2)", k=5, duplicate_tol=1e-12)
        assert [r["trajectory_id"] for r in got] == ["t0", "t1", "t2", "t3", "t4"]

    def test_unidentified_nonfinite_and_other_constants_ignored(self):
        rows = [_row("a", 0.3), _row("b", 0.4, identified=False), _row("c", float("-inf"), p=(5, 5)),
                _row("d", 0.5, const="pi"), _row("e", None, p=(7, 7))]
        got = dr.select_finalists(_seen(*rows), "log(2)", k=5, duplicate_tol=1e-12)
        assert [r["trajectory_id"] for r in got] == ["a"]


# --------------------------------------------------------------------------------------------- budget stop


def _fake_step(clock, costs, deltas):
    """A walk step that costs ``costs[d]`` seconds of the fake clock and reads ``deltas[d]``."""
    def step(d):
        clock.t += costs[d]
        return deltas[d]
    return step


class TestLadderBudget:
    DEPTHS = (1000, 2000, 4000)

    def test_walks_every_depth_within_the_cap(self):
        clock = FakeClock()
        costs = {1000: 1.0, 2000: 1.7, 4000: 4.5}
        step = _fake_step(clock, costs, {d: 0.1 for d in costs})
        out = dr.walk_ladder(step, self.DEPTHS, cap_s=100.0, alpha=1.4, clock=clock)
        assert [d for d, _ in out["ladder"]] == [1000, 2000, 4000]
        assert out["stop"] == "complete"
        assert out["used_s"] == pytest.approx(7.2)

    def test_prediction_stops_before_a_step_that_would_pass_the_cap(self):
        """Cost to 1000 is 1 s; with α = 1.4 the next step 1000 → 2000 is predicted 1·(2^1.4 − 1) ≈ 1.64 s."""
        clock = FakeClock()
        costs = {1000: 1.0, 2000: 1.64, 4000: 4.3}
        step = _fake_step(clock, costs, {d: 0.1 for d in costs})
        out = dr.walk_ladder(step, self.DEPTHS, cap_s=2.5, alpha=1.4, clock=clock)
        assert [d for d, _ in out["ladder"]] == [1000]
        assert out["stop"] == "budget"
        assert out["used_s"] == pytest.approx(1.0)

    def test_hard_stop_on_measured_time_after_a_mispredicted_step(self):
        """The step to 2000 is predicted ≈ 1.64 s (fits a 3 s cap) but takes 3.7× that: stop, no further step."""
        clock = FakeClock()
        costs = {1000: 1.0, 2000: 6.0, 4000: 1.0}
        step = _fake_step(clock, costs, {d: 0.1 for d in costs})
        out = dr.walk_ladder(step, self.DEPTHS, cap_s=3.0, alpha=1.4, clock=clock)
        assert [d for d, _ in out["ladder"]] == [1000, 2000]
        assert out["stop"] == "hard_stop"

    def test_time_already_spent_counts(self):
        """The trajectory-matrix build (``spent``) is part of the ray's cost; past the cap nothing is walked."""
        clock = FakeClock()
        step = _fake_step(clock, {1000: 1.0, 2000: 1.0, 4000: 1.0}, {1000: 0.1, 2000: 0.1, 4000: 0.1})
        out = dr.walk_ladder(step, self.DEPTHS, cap_s=2.0, alpha=1.4, clock=clock, spent=2.5)
        assert out["ladder"] == [] and out["stop"] == "hard_stop"

    def test_failed_depth_ends_the_ladder(self):
        clock = FakeClock()
        step = _fake_step(clock, {1000: 1.0, 2000: 1.0, 4000: 1.0}, {1000: 0.1, 2000: float("-inf"), 4000: 0.1})
        out = dr.walk_ladder(step, self.DEPTHS, cap_s=100.0, alpha=1.4, clock=clock)
        assert [d for d, _ in out["ladder"]] == [1000] and out["stop"] == "failed"


# --------------------------------------------------------------------------------------------- run cap


class TestRunCap:
    def test_shard_share_when_the_run_has_room(self):
        assert dr.shard_allowance(1000.0, shard_share=0.01, run_share=0.01, run_search_s=0.0,
                                  run_used_s=0.0) == pytest.approx(10.0)

    def test_run_cap_binds_after_earlier_overshoot(self):
        """Earlier shards used 15 s of 1000 s search (1.5 % > 1 %): the run has 0.01·2000 − 15 = 5 s left."""
        assert dr.shard_allowance(1000.0, shard_share=0.01, run_share=0.01, run_search_s=1000.0,
                                  run_used_s=15.0) == pytest.approx(5.0)

    def test_run_cap_never_negative(self):
        assert dr.shard_allowance(100.0, shard_share=0.01, run_share=0.01, run_search_s=1000.0,
                                  run_used_s=100.0) == 0.0

    def test_run_totals_read_this_runs_other_shards_only(self, tmp_path):
        folder = tmp_path / dr.DEEP_REWALK_DIR
        folder.mkdir()
        for name, run, s, u in (("a", "run1", 100.0, 1.0), ("b", "run1", 50.0, 2.0), ("c", "old", 9e9, 9e9),
                                ("me", "run1", 7.0, 7.0)):
            (folder / f"{name}.json").write_text(json.dumps(
                {"run_id": run, "shard_id": name, "search_seconds": s, "used_seconds": u}))
        (folder / "torn.json").write_text("{not json")
        assert dr.run_totals(str(tmp_path), "run1", exclude_shard="me") == (150.0, 3.0)


# --------------------------------------------------------------------------------------------- choice


class TestChoice:
    def test_mean_over_common_depths_picks_the_deeper_better_ray(self):
        """Ray 0 is the search best (one read high at 1000); ray 1 is better on average over the walked depths."""
        results = [
            {"ladder": [(1000, 0.305), (2000, 0.300), (4000, 0.298)]},
            {"ladder": [(1000, 0.303), (2000, 0.303), (4000, 0.304)]},
        ]
        pick, depths, means = dr.choose_by_mean(results)
        assert pick == 1 and depths == [1000, 2000, 4000]
        assert means[1] == pytest.approx(0.30333333)

    def test_common_depths_only(self):
        results = [{"ladder": [(1000, 0.30), (2000, 0.29)]}, {"ladder": [(1000, 0.295)]}]
        pick, depths, means = dr.choose_by_mean(results)
        assert depths == [1000] and pick == 0

    def test_tie_keeps_the_search_order(self):
        results = [{"ladder": [(1000, 0.3)]}, {"ladder": [(1000, 0.3)]}]
        assert dr.choose_by_mean(results)[0] == 0

    def test_too_few_walked_rays_no_choice(self):
        assert dr.choose_by_mean([{"ladder": [(1000, 0.3)]}, {"ladder": []}])[0] is None


# --------------------------------------------------------------------------------------------- settings


class TestSettings:
    def test_off_by_default_with_the_approved_rule(self):
        from dreamer.configs.search import SearchConfig
        c = SearchConfig()
        assert c.DEEP_REWALK is False
        assert c.DEEP_REWALK_FINALISTS == 5
        assert c.DEEP_REWALK_GATE_BAND == 0.005
        assert c.DEEP_REWALK_DEPTHS == (1000, 1250, 1600, 2000, 2500, 3200, 4000)
        assert c.DEEP_REWALK_SHARD_BUDGET == 0.01
        assert c.DEEP_REWALK_RUN_BUDGET == 0.01
        assert c.DEEP_REWALK_COST_EXPONENT == 1.4
        assert c.DEEP_REWALK_DUPLICATE_TOL == 1e-12
        validate_deep_rewalk(c)

    @pytest.mark.parametrize("name, value", [
        ("DEEP_REWALK", 1),
        ("DEEP_REWALK_FINALISTS", 1),
        ("DEEP_REWALK_FINALISTS", 2.0),
        ("DEEP_REWALK_GATE_BAND", -0.1),
        ("DEEP_REWALK_GATE_BAND", float("nan")),
        ("DEEP_REWALK_DEPTHS", ()),
        ("DEEP_REWALK_DEPTHS", (1000, 1000)),
        ("DEEP_REWALK_DEPTHS", (2000, 1000)),
        ("DEEP_REWALK_DEPTHS", (0, 1000)),
        ("DEEP_REWALK_DEPTHS", (1000.5, 2000)),
        ("DEEP_REWALK_SHARD_BUDGET", 0),
        ("DEEP_REWALK_SHARD_BUDGET", 1.5),
        ("DEEP_REWALK_RUN_BUDGET", -0.01),
        ("DEEP_REWALK_RUN_BUDGET", "1%"),
        ("DEEP_REWALK_COST_EXPONENT", 0.5),
        ("DEEP_REWALK_COST_EXPONENT", float("inf")),
        ("DEEP_REWALK_DUPLICATE_TOL", -1e-12),
    ])
    def test_bad_values_fail_fast_naming_the_knob(self, name, value):
        from dreamer.configs.search import SearchConfig
        c = SearchConfig()
        setattr(c, name, value)
        with pytest.raises(ValueError, match=f"search.{name}"):
            validate_deep_rewalk(c)

    def test_shard_start_checks_the_settings(self, monkeypatch):
        monkeypatch.setattr(config.search, "DEEP_REWALK_FINALISTS", 0)
        with pytest.raises(ValueError, match="DEEP_REWALK_FINALISTS"):
            dr.start_deep_rewalk()


# --------------------------------------------------------------------------------------------- OFF


class TestOff:
    def test_off_touches_nothing(self, tmp_path, monkeypatch):
        path = tmp_path / "s.jsonl"
        text = "".join(json.dumps(_row(f"t{i}", 0.3 + 1e-4 * i, p=(i, 1))) + "\n" for i in range(3))
        path.write_text(text)
        assert config.search.DEEP_REWALK is False
        out = dr.deep_rewalk_shard(None, [], str(path), started=0.0)
        assert out == []
        assert path.read_text() == text
        assert not (tmp_path / dr.DEEP_REWALK_DIR).exists()


# --------------------------------------------------------------------------------------------- summary


class TestSummary:
    def _record(self, tmp_path, shard_id, run_id="run1"):
        folder = tmp_path / dr.DEEP_REWALK_DIR
        folder.mkdir(exist_ok=True)
        rec = {"run_id": run_id, "shard_id": shard_id, "search_seconds": 1000.0, "used_seconds": 5.0,
               "decisions": [{"constant": "log-2", "status": "rewalked", "reason": None, "pick": f"{shard_id}__b",
                              "search_best": f"{shard_id}__a", "changed": True, "depths": [1000, 2000, 4000],
                              "finalists": [{"trajectory_id": f"{shard_id}__a", "search_delta": 0.3051,
                                             "deep_delta": 0.3001},
                                            {"trajectory_id": f"{shard_id}__b", "search_delta": 0.3030,
                                             "deep_delta": 0.3033}]},
                             {"constant": "pi", "status": "skipped", "reason": "clear_winner", "finalists": [
                                 {"trajectory_id": f"{shard_id}__c", "search_delta": 0.2}]}]}
        (folder / f"{shard_id}.json").write_text(json.dumps(rec))

    def test_section_lists_picks_and_skips_and_the_share(self, tmp_path):
        self._record(tmp_path, "s1")
        md = dr.render_deep_rewalk_section(str(tmp_path))
        assert "Deep re-walk of the finalists" in md
        assert "| `s1` | log-2 | rewalked | 0.3051 | b | 0.3033 | 4000 | yes |" in md
        assert "| `s1` | pi | skipped (clear_winner) | 0.2000 | — | — | — | no |" in md
        assert "0.50 %" in md

    def test_this_run_filter_and_off(self, tmp_path):
        assert dr.render_deep_rewalk_section(str(tmp_path)) == ""
        self._record(tmp_path, "old")
        assert dr.render_deep_rewalk_section(str(tmp_path), {"log-2": {"new"}}) == ""

    def test_records_of_another_run_are_left_out(self, tmp_path):
        """Audit D4: a record written by another run (or attempt) is not this run's decision."""
        self._record(tmp_path, "s1", run_id="an-older-run")
        assert dr.render_deep_rewalk_section(str(tmp_path)) == ""

    def test_summary_markdown_has_the_section(self, tmp_path):
        from dreamer.utils.storage.summary import build_summary_markdown
        (tmp_path / "s1.jsonl").write_text(json.dumps(_row("s1__a", 0.3051, const="log-2")) + "\n")
        self._record(tmp_path, "s1")
        assert "Deep re-walk of the finalists" in build_summary_markdown(search_results_root=str(tmp_path))


# --------------------------------------------------------------------------------------------- end to end


def _log2_shards(monkeypatch):
    """The 2F1 log 2 CMF's shards through the usual route (formatter → ShardExtractor)."""
    from dreamer import log
    from dreamer.configs.system import sys_config
    from dreamer.extraction.extractor import ShardExtractor
    from dreamer.loading import pFq
    monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", False)
    monkeypatch.setattr(config.extraction, "STRATEGY", "heuristic")
    monkeypatch.setattr(config.extraction, "IGNORE_DUPLICATE_SEARCHABLES", True)
    monkeypatch.setattr(config.extraction, "LOAD_SHARD_CACHE", False)
    monkeypatch.setattr(sys_config, "EXPORT_CMFS", None)
    l2 = log(2)
    return l2, ShardExtractor([l2], pFq(l2, 2, 1, -1).to_cmf()).extract()


def _merged(path):
    from dreamer.utils.multi_processing import load_seen_trajectories
    return load_seen_trajectories(str(path))


@pytest.mark.timeout(600)
def test_end_to_end_small_cmf(tmp_path, monkeypatch):
    """Simulated annealing on a 2F1 log 2 shard without the step, OFF and ON (generous budget, wide gate). OFF
    gives byte-identical shard files to a run without the step and writes no budget record. ON appends only deep
    fields to the finalists' rows (every search field unchanged), marks one pick, writes the shard's budget record,
    emits one ``deep_rewalk`` event per (shard, constant), and leaves mp.dps unchanged."""
    import dreamer.search.searchers.annealing_mod as am
    from dreamer.configs.system import sys_config
    from dreamer.search.searchers.annealing_mod import SimulatedAnnealingMod
    from dreamer.utils.logger import Logger

    monkeypatch.setattr(config.identification, "DEPTH_LADDER", (200,))
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", 30)
    monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
    monkeypatch.setattr(config.search, "ANNEAL_MAX_ITERS", 6)
    monkeypatch.setattr(config.search, "ANNEAL_MAX_TOTAL_STEPS", 20)
    monkeypatch.setattr(config.search, "ENABLE_MICRO_HILL_CLIMB", True)
    monkeypatch.setattr(config.search, "ANNEAL_CONCURRENT_SHARDS", 1)
    monkeypatch.setattr(config.analysis, "STORE_TRAJECTORIES_SEPARATELY", False)
    monkeypatch.setattr(sys_config, "TOTAL_CORES", 2)
    monkeypatch.setattr(sys_config, "RUN_ID", "r96-test")
    events = []
    real_event = Logger.event

    def capture(kind, msg, level=None, **fields):
        if kind == "deep_rewalk":
            events.append(fields)
        return real_event(kind, msg, level, **fields)
    monkeypatch.setattr(Logger, "event", staticmethod(capture))

    texts = {}
    real_hook = am.deep_rewalk_shard
    for mode in ("none", "off", "on"):
        out = tmp_path / mode
        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(out))
        monkeypatch.setattr(am, "deep_rewalk_shard", (lambda *a, **k: []) if mode == "none" else real_hook)
        if mode == "on":
            monkeypatch.setattr(config.search, "DEEP_REWALK", True)
            monkeypatch.setattr(config.search, "DEEP_REWALK_DEPTHS", (200, 260, 340))
            monkeypatch.setattr(config.search, "DEEP_REWALK_GATE_BAND", 10.0)
            monkeypatch.setattr(config.search, "DEEP_REWALK_SHARD_BUDGET", 1.0)
            monkeypatch.setattr(config.search, "DEEP_REWALK_RUN_BUDGET", 1.0)
        l2, shards = _log2_shards(monkeypatch)
        dps = mpmath.mp.dps
        SimulatedAnnealingMod({l2: shards[:1]}, use_LIReC=True).execute()
        assert mpmath.mp.dps == dps
        texts[mode] = {p.name: p for p in sorted(out.glob("*.jsonl"))}

    assert texts["off"], "no shard file written — test is vacuous"
    assert {n: p.read_bytes() for n, p in texts["off"].items()} == {n: p.read_bytes() for n, p in texts["none"].items()}
    assert not (tmp_path / "off" / dr.DEEP_REWALK_DIR).exists()
    for name, off_path in texts["off"].items():
        off_rows, on_rows = _merged(off_path), _merged(texts["on"][name])
        assert set(off_rows) == set(on_rows)
        deep_rows = []
        for tid, by_const in on_rows.items():
            for const, row in by_const.items():
                base = {k: v for k, v in row.items() if not k.startswith("deep_")}
                assert base == off_rows[tid][const]                         # the search row is unchanged
                assert not any(k.startswith("deep_") for k in off_rows[tid][const])
                if "deep_delta" in row:
                    deep_rows.append(row)
        assert len(events) == 1, events
        ev = events[0]
        assert ev["status"] == "rewalked", ev
        assert {"shard", "constant", "budget_s", "used_s", "search_s", "finalists"} <= set(ev)
        assert 2 <= len(deep_rows) <= 5
        assert sum(1 for r in deep_rows if r.get("deep_rewalk_pick")) == 1
        for r in deep_rows:
            assert r["deep_delta_depths"] and r["deep_delta_depths"][0] == 200
            assert math.isfinite(r["deep_delta"])
            assert r["deep_delta"] == pytest.approx(sum(r["deep_delta_values"]) / len(r["deep_delta_values"]))
        side = json.loads((tmp_path / "on" / dr.DEEP_REWALK_DIR / f"{name[:-len('.jsonl')]}.json").read_text())
        assert side["run_id"] == "r96-test" and side["search_seconds"] > 0
        assert side["used_seconds"] >= 0

        # The same step in this process (no pool) on a copy of the OFF file reads the same deep δ.
        import shutil
        import time
        solo = tmp_path / "solo"
        solo.mkdir()
        shutil.copy(off_path, solo / name)
        l2, shards = _log2_shards(monkeypatch)
        decisions = dr.deep_rewalk_shard(shards[0], [l2], str(solo / name), started=time.monotonic() - 100.0)
        assert decisions and decisions[0]["status"] == "rewalked"
        solo_rows = _merged(solo / name)
        for r in deep_rows:
            twin = solo_rows[r["trajectory_id"]][r["constant"]]
            assert twin["deep_delta_values"] == r["deep_delta_values"]


# --------------------------------------------------------------------------------------------- headline best δ


class TestHeadline:
    """The run's headline "Best δ" shows the shard's deep pick (user 2026-12-24, on "should the run's headline 'Best δ'
    show the deep re-walk's pick?": "yes"), with the search best kept next to it; it ranks only deep picks, shards
    without one are listed apart as "not deep-checked" (user 2026-12-24: "I agree"); OFF or no pick: unchanged."""

    C = "log-2"

    def _write(self, tmp_path, *, patches=True, record=True, other_delta=0.3020):
        rows = [_row("s1__a", 0.3051, p=(1, 2), q=(3, 4), direction=(1, 0), const=self.C),
                _row("s1__b", 0.3030, p=(5, 6), q=(7, 8), direction=(2, 1), const=self.C)]
        if patches:
            rows += [{"trajectory_id": "s1__a", "constant": self.C, "deep_delta": 0.3001,
                      "deep_delta_depths": [1000, 2000, 4000], "deep_delta_values": [0.3051, 0.2990, 0.2962],
                      "deep_delta_ladder": [[1000, 0.3051], [2000, 0.2990], [4000, 0.2962]],
                      "deep_rewalk_pick": False, "deep_run_id": "run1", "deep_base": dr.deep_stamp(rows[0])},
                     {"trajectory_id": "s1__b", "constant": self.C, "deep_delta": 0.3033,
                      "deep_delta_depths": [1000, 2000, 4000], "deep_delta_values": [0.3030, 0.3033, 0.3036],
                      "deep_delta_ladder": [[1000, 0.3030], [2000, 0.3033], [4000, 0.3036]],
                      "deep_rewalk_pick": True, "deep_run_id": "run1", "deep_base": dr.deep_stamp(rows[1])}]
        (tmp_path / "s1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (tmp_path / "s2.jsonl").write_text(json.dumps(_row("s2__c", other_delta, direction=(1, 1), const=self.C))
                                           + "\n")
        if record:
            TestSummary()._record(tmp_path, "s1")

    @pytest.fixture
    def on(self, monkeypatch):
        monkeypatch.setattr(config.search, "DEEP_REWALK", True)

    def test_deep_pick_from_the_record_and_the_row(self, tmp_path, on):
        from dreamer.utils.multi_processing import load_seen_trajectories
        self._write(tmp_path)
        pick = dr.deep_pick(str(tmp_path), "s1", self.C, load_seen_trajectories(str(tmp_path / "s1.jsonl")))
        assert pick["row"]["trajectory_id"] == "s1__b"
        assert pick["deep_delta"] == pytest.approx(0.3033)
        assert pick["depths"] == [1000, 2000, 4000] and pick["values"][-1] == pytest.approx(0.3036)

    def test_no_pick_when_off_skipped_missing_or_not_fresh(self, tmp_path, monkeypatch):
        from dreamer.utils.multi_processing import load_seen_trajectories
        self._write(tmp_path)
        seen = load_seen_trajectories(str(tmp_path / "s1.jsonl"))
        assert dr.deep_pick(str(tmp_path), "s1", self.C, seen) is None              # OFF
        monkeypatch.setattr(config.search, "DEEP_REWALK", True)
        assert dr.deep_pick(str(tmp_path), "s1", "pi", seen) is None                # skipped (clear winner)
        assert dr.deep_pick(str(tmp_path), "s2", self.C, seen) is None              # no record
        assert dr.deep_pick(str(tmp_path), "s1", self.C, seen,
                            row_ok=lambda r: r["trajectory_id"] != "s1__b") is None  # pick row not fresh

    def test_run_headline_takes_the_deep_pick_and_keeps_the_search_best(self, tmp_path, on):
        from dreamer.utils.multi_processing import load_seen_trajectories
        self._write(tmp_path)
        rows = {s: load_seen_trajectories(str(tmp_path / f"{s}.jsonl")) for s in ("s1", "s2")}
        h = dr.run_headline(str(tmp_path), rows, self.C)
        assert h["shard_id"] == "s1" and h["row"]["trajectory_id"] == "s1__b"
        assert h["delta"] == pytest.approx(0.3033) and h["deep"] is not None
        assert h["search_best"]["row"]["trajectory_id"] == "s1__a"
        assert h["search_best"]["delta"] == pytest.approx(0.3051)
        assert [(u["shard_id"], u["delta"]) for u in h["unchecked"]] == [("s2", pytest.approx(0.3020))]

    def test_run_headline_ranks_only_deep_picks(self, tmp_path, on):
        """A shard without a pick never wins, even with a higher search δ: it is listed as not deep-checked."""
        from dreamer.utils.multi_processing import load_seen_trajectories
        self._write(tmp_path, other_delta=0.3040)
        rows = {s: load_seen_trajectories(str(tmp_path / f"{s}.jsonl")) for s in ("s1", "s2")}
        h = dr.run_headline(str(tmp_path), rows, self.C)
        assert h["shard_id"] == "s1" and h["delta"] == pytest.approx(0.3033)
        assert [(u["shard_id"], u["delta"]) for u in h["unchecked"]] == [("s2", pytest.approx(0.3040))]

    def test_run_headline_none_without_any_pick(self, tmp_path, on):
        from dreamer.utils.multi_processing import load_seen_trajectories
        self._write(tmp_path, patches=False, record=False)
        rows = {s: load_seen_trajectories(str(tmp_path / f"{s}.jsonl")) for s in ("s1", "s2")}
        assert dr.run_headline(str(tmp_path), rows, self.C) is None

    def test_log_message_names_the_pick_its_depths_form_and_the_search_best(self, tmp_path, on):
        from dreamer.utils.multi_processing import load_seen_trajectories
        self._write(tmp_path)
        rows = {s: load_seen_trajectories(str(tmp_path / f"{s}.jsonl")) for s in ("s1", "s2")}
        msg = dr.format_headline_log(self.C, "δ", dr.run_headline(str(tmp_path), rows, self.C))
        assert msg.startswith(f'Best δ for "{self.C}" is 0.303300 (deep re-walk pick: mean δ over depths 1000…4000)')
        assert "s1__b" in msg and "(2, 1)" in msg and "p = [5, 6], q = [7, 8]" in msg
        assert "δ at depth 4000: 0.303600" in msg
        assert "Search best δ of its shard: 0.305100" in msg and "s1__a" in msg
        assert "* Not deep-checked: 1 shard(s), search δ: s2 0.302000 (trajectory s2__c)" in msg

    @staticmethod
    def _md(tmp_path):
        from dreamer.utils.storage.summary import build_summary_markdown
        md = build_summary_markdown(search_results_root=str(tmp_path))
        return "\n".join(l for l in md.splitlines() if not l.startswith("_Generated:"))

    def test_summary_off_is_unchanged_by_the_deep_fields(self, tmp_path):
        self._write(tmp_path, patches=False)
        before = self._md(tmp_path)
        self._write(tmp_path)
        assert self._md(tmp_path) == before
        assert "**0.3051** |" in before

    def test_summary_on_reports_the_deep_pick_next_to_the_search_best(self, tmp_path, on):
        self._write(tmp_path)
        md = self._md(tmp_path)
        assert ("| `log-2` | 2 | 2 | 3 | 3 | 3 | **0.3033** (deep re-walk pick, mean δ over depths 1000…4000; "
                "its shard's search best 0.3051; not deep-checked: 1 shard(s), best search δ 0.3020) |") in md
        assert "**Overall best δ**: 0.3033 (deep re-walk pick: mean δ over depths 1000…4000; δ at depth 4000: 0.3036)" in md
        assert "- form: p = `[5, 6]`, q = `[7, 8]`" in md
        assert "- trajectory: `s1__b`" in md
        assert "- its shard's search best δ: 0.3051 (trajectory `s1__a`)" in md
        assert "- not deep-checked: 1 shard(s), best search δ 0.3020 (shard `s2`)" in md
        assert ("- Best δ within CMF: **0.3033** (deep re-walk pick, mean δ over depths 1000…4000; "
                "its shard's search best 0.3051)") in md
        assert "- Best δ within CMF: **—** (not deep-checked: 1 shard(s), best search δ 0.3020)" in md
        assert "| 0.3033 (deep 1000…4000; search 0.3051) | `[0, 0]` → `[2, 1]`" in md
        assert "| 0.3020 (not deep-checked) | `[0, 0]` → `[1, 1]`" in md

    def test_summary_on_a_higher_unchecked_shard_does_not_win(self, tmp_path, on):
        self._write(tmp_path, other_delta=0.3040)
        md = self._md(tmp_path)
        assert "**Overall best δ**: 0.3033 (deep re-walk pick" in md
        assert "not deep-checked: 1 shard(s), best search δ 0.3040" in md

    def test_summary_on_without_picks_is_unchanged(self, tmp_path, monkeypatch):
        self._write(tmp_path, patches=False, record=False)
        before = self._md(tmp_path)
        monkeypatch.setattr(config.search, "DEEP_REWALK", True)
        assert self._md(tmp_path) == before

    def test_monitor_board_gets_the_deep_pick(self, monkeypatch):
        from dreamer.utils import monitoring
        got = []
        monkeypatch.setattr(monitoring, "deep_pick_delta", lambda *a, **k: got.append((a, k)))
        d = {"constant": self.C, "status": "rewalked", "reason": None, "pick": "cmf__s1__b",
             "search_best": "cmf__s1__a", "changed": True, "depths": [1000, 2000, 4000], "used_s": 1.0,
             "budget_s": 5.0, "finalists": [{"trajectory_id": "cmf__s1__a", "search_delta": 0.3051,
                                             "deep_delta": 0.3001},
                                            {"trajectory_id": "cmf__s1__b", "search_delta": 0.3030,
                                             "deep_delta": 0.3033}]}
        dr._report("cmf__s1", d, 100.0)
        dr._report("cmf__s1", dict(d, status="skipped", reason="clear_winner", pick=None), 100.0)
        assert len(got) == 1
        a, k = got[0]
        assert a[:4] == (0.3033, "cmf", "cmf__s1", self.C) and k == {"depths": [1000, 2000, 4000],
                                                                     "search_delta": 0.3051}


class TestSystemHeadlineLine:
    """The System's "Best δ" log line (``__best_message``): OFF exactly as before; ON the deep pick."""

    class _C:
        name = "log-2"

    def _msg(self, tmp_path, monkeypatch):
        from dreamer.configs.system import sys_config
        from dreamer.system import system as sysmod
        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
        monkeypatch.setattr(sysmod, "tier1_row_fresh_in_shard", lambda rec, shard: True)
        return sysmod.System._System__best_message(self._C(), {"s1": object(), "s2": object()}, "delta", "δ")

    def test_off_is_the_old_line(self, tmp_path, monkeypatch):
        TestHeadline()._write(tmp_path)
        assert self._msg(tmp_path, monkeypatch) == (
            'Best δ for "log-2" is 0.305100\n* Trajectory id: s1__a\n* Start:         (0, 0)\n'
            '* Direction:     (1, 0)')

    def test_on_reports_the_deep_pick(self, tmp_path, monkeypatch):
        TestHeadline()._write(tmp_path)
        monkeypatch.setattr(config.search, "DEEP_REWALK", True)
        msg = self._msg(tmp_path, monkeypatch)
        assert msg.startswith('Best δ for "log-2" is 0.303300 (deep re-walk pick')
        assert "Search best δ of its shard: 0.305100" in msg and "Not deep-checked: 1 shard(s)" in msg


# --------------------------------------------------------------------------------------------- audit finding 7


class _Const:
    name = "log-2"
    value_sympy = sp.log(2)


class TestShardRewalkState:
    """Audit finding 7 (``context/investigations/audit_pre_r99/README.md`` row 7; D3 / C10 / A6): finalists come
    from fresh rows only (stale rows and orphan patch lines without a base row are not finalists); a resumed shard
    (search time ≈ 0) keeps the shard's search seconds and does not overwrite a deeper result; at most one row of a
    constant carries ``deep_rewalk_pick`` True."""

    C = "log-2"

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path, monkeypatch):
        from dreamer.configs.system import sys_config
        from dreamer.utils.storage import trajectory_attributes as ta
        monkeypatch.setattr(config.search, "DEEP_REWALK", True)
        monkeypatch.setattr(config.search, "DEEP_REWALK_FINALISTS", 2)
        monkeypatch.setattr(config.search, "DEEP_REWALK_DEPTHS", (1000, 2000, 4000))
        monkeypatch.setattr(config.search, "DEEP_REWALK_SHARD_BUDGET", 1.0)
        monkeypatch.setattr(config.search, "DEEP_REWALK_RUN_BUDGET", 1.0)
        monkeypatch.setattr(sys_config, "RUN_ID", "run-a")
        # fresh = has a direction (a base row) and is not marked stale
        monkeypatch.setattr(ta, "tier1_row_fresh_in_shard",
                            lambda rec, shard: bool(rec and rec.get("direction")) and not rec.get("stale"))
        self.walked, self.scores, self.depths_reached = [], {}, 3
        self.path = tmp_path / "cmf__s1.jsonl"

        def fake_ray(task):
            _shard, row, _value, depths, _cap, _alpha = task
            self.walked.append(row["trajectory_id"])
            score = self.scores.get(row["trajectory_id"], row["delta"])
            return {"trajectory_id": row["trajectory_id"], "build_s": 0.0, "used_s": 0.0, "walk_s": 0.0,
                    "stop": "complete", "ladder": [(d, score) for d in depths[:self.depths_reached]]}
        monkeypatch.setattr(dr, "_rewalk_ray", fake_ray)

    def _append(self, *rows):
        with open(self.path, "a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")

    def _filler(self):
        """Fresh unidentified rows: the shard's walk count, so the first-depth estimate fits the budget."""
        self._append(*[dict(_row(f"cmf__s1__u{i}", None, const=self.C, direction=(i + 3, 1)), identified=False)
                       for i in range(20)])

    def _run(self, search_s):
        return dr.deep_rewalk_shard(object(), [_Const()], str(self.path), started=time.monotonic() - search_s)

    def _rows(self):
        return {tid: bc[self.C] for tid, bc in _merged(self.path).items() if self.C in bc}

    def test_patches_are_not_glued_onto_a_torn_last_line(self):
        """A torn last line (a killed earlier run) is cut before the deep re-walk appends its patch lines (R102 #15)."""
        self._filler()
        self._append(_row("cmf__s1__a", 0.310, const=self.C, direction=(1, 0)),
                     _row("cmf__s1__b", 0.309, const=self.C, p=(5, 6), direction=(2, 1)))
        with open(self.path, "a") as fh:
            fh.write('{"trajectory_id": "cmf__s1__torn", "con')               # no newline: a cut write
        (d,) = self._run(1000.0)
        assert d["status"] == "rewalked"
        lines = self.path.read_text().splitlines()
        assert all(json.loads(line) for line in lines)                            # every line is one JSON row
        assert any("deep_delta" in json.loads(line) for line in lines)

    def test_stale_and_orphan_rows_are_not_finalists(self):
        self._filler()
        self._append(dict(_row("cmf__s1__stale", 0.40, const=self.C, direction=(9, 1)), stale=True),
                     {"trajectory_id": "cmf__s1__orphan", "constant": self.C, "identified": True, "delta": 0.39,
                      "p_vector": [1, 1], "q_vector": [1, 2]},                        # consolidation patch, no base
                     _row("cmf__s1__a", 0.310, const=self.C, direction=(1, 0)),
                     _row("cmf__s1__b", 0.309, const=self.C, p=(5, 6), direction=(2, 1)))
        (d,) = self._run(1000.0)
        assert d["status"] == "rewalked"
        assert sorted(self.walked) == ["cmf__s1__a", "cmf__s1__b"]

    def test_resume_keeps_the_search_seconds_and_the_deeper_result(self):
        self._filler()
        self._append(_row("cmf__s1__a", 0.310, const=self.C, direction=(1, 0)),
                     _row("cmf__s1__b", 0.309, const=self.C, p=(5, 6), direction=(2, 1)))
        (d1,) = self._run(1000.0)
        assert d1["status"] == "rewalked" and d1["depths"] == [1000, 2000, 4000]
        self.walked.clear()
        self.depths_reached = 1                                      # a resume could only walk the first depth
        (d2,) = self._run(0.01)
        assert d2["status"] == "rewalked" and d2["depths"] == [1000, 2000, 4000]
        assert self.walked == []                                     # same finalists and settings: nothing re-walked
        rows = self._rows()
        assert rows["cmf__s1__a"]["deep_delta_depths"] == [1000, 2000, 4000]
        rec = json.loads((self.path.parent / dr.DEEP_REWALK_DIR / "cmf__s1.json").read_text())
        assert rec["search_seconds"] >= 1000.0

    def test_resume_with_new_finalists_has_the_shards_budget(self):
        self._filler()
        self._append(_row("cmf__s1__a", 0.310, const=self.C, direction=(1, 0)),
                     _row("cmf__s1__b", 0.309, const=self.C, p=(5, 6), direction=(2, 1)))
        self._run(1000.0)
        self._append(_row("cmf__s1__c", 0.3095, const=self.C, p=(7, 8), direction=(3, 2)))
        (d2,) = self._run(0.01)
        assert d2["budget_s"] >= 1000.0 * 0.99                        # the shard's search share, not of ≈ 0 s
        assert d2["status"] == "rewalked"

    def test_one_pick_per_constant(self):
        self._filler()
        self._append(_row("cmf__s1__a", 0.310, const=self.C, direction=(1, 0)),
                     _row("cmf__s1__b", 0.309, const=self.C, p=(5, 6), direction=(2, 1)))
        (d1,) = self._run(1000.0)
        assert d1["pick"] == "cmf__s1__a"
        self._append(_row("cmf__s1__c", 0.320, const=self.C, p=(7, 8), direction=(3, 2)),
                     _row("cmf__s1__d", 0.318, const=self.C, p=(9, 8), direction=(3, 1)))
        (d2,) = self._run(1000.0)
        assert d2["pick"] == "cmf__s1__c"
        picks = [tid for tid, r in self._rows().items() if r.get("deep_rewalk_pick") is True]
        assert picks == ["cmf__s1__c"]

    def test_a_skipped_shard_keeps_no_old_pick(self):
        self._filler()
        self._append(_row("cmf__s1__a", 0.310, const=self.C, direction=(1, 0)),
                     _row("cmf__s1__b", 0.309, const=self.C, p=(5, 6), direction=(2, 1)))
        self._run(1000.0)
        self._append(_row("cmf__s1__c", 0.400, const=self.C, p=(7, 8), direction=(3, 2)))   # now a clear winner
        (d2,) = self._run(1000.0)
        assert d2["status"] == "skipped" and d2["reason"] == "clear_winner"
        assert not any(r.get("deep_rewalk_pick") is True for r in self._rows().values())


class TestDeepFieldsBelongToTheirRowAndRun:
    """Audit finding 7, rest (R102, user: "Fix all bugs"): the deep fields of a row are shown only for the row they
    were measured on — not after a later Tier-1 recompute or a form patch of that row — and only for this run's
    decision (records and patches carry the run id)."""

    C = "log-2"

    @pytest.fixture(autouse=True)
    def on(self, monkeypatch):
        monkeypatch.setattr(config.search, "DEEP_REWALK", True)

    def _seen(self, tmp_path, *extra):
        from dreamer.utils.multi_processing import load_seen_trajectories
        TestHeadline()._write(tmp_path)
        if extra:
            with open(tmp_path / "s1.jsonl", "a") as fh:
                for r in extra:
                    fh.write(json.dumps(r) + "\n")
        return load_seen_trajectories(str(tmp_path / "s1.jsonl"))

    def test_valid_as_written(self, tmp_path):
        seen = self._seen(tmp_path)
        assert dr.deep_fields_valid(seen["s1__b"][self.C])
        assert dr.deep_pick(str(tmp_path), "s1", self.C, seen)["row"]["trajectory_id"] == "s1__b"

    def test_a_recompute_of_the_row_invalidates_its_deep_fields(self, tmp_path):
        recomputed = _row("s1__b", 0.3029, p=(5, 6), q=(7, 8), direction=(2, 1), const=self.C,
                          config_fingerprint="a-newer-setting")
        seen = self._seen(tmp_path, recomputed)
        assert not dr.deep_fields_valid(seen["s1__b"][self.C])
        assert dr.deep_pick(str(tmp_path), "s1", self.C, seen) is None

    def test_a_new_form_on_the_row_invalidates_its_deep_fields(self, tmp_path):
        form_patch = {"trajectory_id": "s1__b", "constant": self.C, "p_vector": [10, 12], "q_vector": [14, 16],
                      "delta": 0.3031}
        seen = self._seen(tmp_path, form_patch)
        assert not dr.deep_fields_valid(seen["s1__b"][self.C])
        assert dr.deep_pick(str(tmp_path), "s1", self.C, seen) is None

    def test_a_record_of_another_run_gives_no_pick(self, tmp_path, monkeypatch):
        from dreamer.configs.system import sys_config
        seen = self._seen(tmp_path)
        monkeypatch.setattr(sys_config, "RUN_ID", "a-later-run")
        assert dr.deep_pick(str(tmp_path), "s1", self.C, seen) is None

    def test_a_patch_of_another_run_gives_no_pick(self, tmp_path):
        seen = self._seen(tmp_path, {"trajectory_id": "s1__b", "constant": self.C, "deep_run_id": "other"})
        assert dr.deep_pick(str(tmp_path), "s1", self.C, seen) is None


class TestShardWritesStampAndRunId(TestShardRewalkState):
    """The shard step writes the stamp and the run id; a resume in a new run re-stamps the kept decision."""

    test_stale_and_orphan_rows_are_not_finalists = None
    test_resume_keeps_the_search_seconds_and_the_deeper_result = None
    test_resume_with_new_finalists_has_the_shards_budget = None
    test_one_pick_per_constant = None
    test_a_skipped_shard_keeps_no_old_pick = None

    def _two(self):
        self._filler()
        self._append(_row("cmf__s1__a", 0.310, const=self.C, direction=(1, 0)),
                     _row("cmf__s1__b", 0.309, const=self.C, p=(5, 6), direction=(2, 1)))

    def test_patches_carry_the_stamp_and_the_run_id(self):
        self._two()
        self._run(1000.0)
        rows = self._rows()
        for tid in ("cmf__s1__a", "cmf__s1__b"):
            assert rows[tid]["deep_run_id"] == "run-a" and dr.deep_fields_valid(rows[tid])

    def test_a_resume_in_a_new_run_keeps_the_pick_for_that_run(self, monkeypatch):
        from dreamer.configs.system import sys_config
        self._two()
        self._run(1000.0)
        monkeypatch.setattr(sys_config, "RUN_ID", "run-b")
        self.walked.clear()
        (d,) = self._run(0.01)
        assert self.walked == [] and d["status"] == "rewalked"
        from dreamer.utils.multi_processing import load_seen_trajectories
        pick = dr.deep_pick(str(self.path.parent), "cmf__s1", self.C, load_seen_trajectories(str(self.path)))
        assert pick is not None and pick["row"]["trajectory_id"] == "cmf__s1__a"

    def test_a_recomputed_finalist_is_walked_again(self):
        self._two()
        self._run(1000.0)
        self._append(_row("cmf__s1__a", 0.310, const=self.C, direction=(1, 0), p=(3, 3),
                          config_fingerprint="a-newer-setting"))
        self.walked.clear()
        self._run(0.01)
        assert sorted(self.walked) == ["cmf__s1__a", "cmf__s1__b"]
