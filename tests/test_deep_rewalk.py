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
