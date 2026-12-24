"""R92 item (9) (stale best δ): rows that do not hold under the current Tier-1 settings never count as a best.

A shard's JSONL keeps rows across runs. A row written under other Tier-1 settings (another depth, digit bar, walk type
or identification tolerance; ``attribute_fingerprints.tier1_record_fresh``) is stale: the search re-walks it when it
meets the ray again (a new line, same trajectory id, later line wins) and leaves it otherwise. Found on the
zeus_shard_test smoke run (2026-12-24): the run summary reported δ 0.406075, the old line of a ray the run had re-walked
to 0.403418. Reproduced on 2F1(−1) log 2 (``context/investigations/r92_findings/item9_repro.py``): analysis at fit 200,
search at fit 240, summary 0.158169 (old line, δ at 250) vs 0.147440 for the same ray now (δ at 300).

Pinned here:

  - :func:`tier1_row_fresh_in_shard` — the shared rule (the search evaluator's: the row's ray in this shard, current
    depth and walk type);
  - the System "Best δ" line reads the merged rows (a superseded line never counts) and only fresh ones;
  - ``summary.md`` (per-shard best and counts) uses only fresh rows when given the freshness rule;
  - the micro-climb tie band and anchors come from fresh rows only, so a stale δ cannot set the band.
"""

import json

import numpy as np
import pytest
import sympy as sp

from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e
from dreamer.configs import config
from dreamer.configs.system import sys_config
from dreamer.extraction.shard import Shard
from dreamer.utils.storage.trajectory_attributes import (
    tier1_config_fingerprint,
    tier1_row_fresh_in_shard,
    walk_depth_for,
)
from dreamer.utils.walk_type import searchable_walk_type


@pytest.fixture
def shard():
    """Whole-space shard of 1F1(1) for e (as in test_micro_climb_finalize)."""
    cmf = rt_pFq(1, 1, sp.Integer(1))
    zero = Position({s: sp.Integer(0) for s in cmf.matrices.keys()})
    return Shard(cmf, e, [], [], zero)


def fresh_fp(shard, direction):
    """The current Tier-1 fingerprint of *direction* in *shard* (what a walk now would store)."""
    return str(tier1_config_fingerprint(walk_depth_for(shard.cmf, dict(enumerate(direction))),
                                        walk_type=searchable_walk_type(shard)))


def row(shard, tid, direction, delta, fresh=True, identified=True):
    return {"trajectory_id": tid, "constant": "e", "start_point": [0, 0], "direction": list(direction),
            "delta": delta, "identified": identified,
            "config_fingerprint": fresh_fp(shard, direction) if fresh else "an_older_setting"}


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


@pytest.fixture(autouse=True)
def strict(monkeypatch):
    monkeypatch.setattr(sys_config, "REUSE_POLICY", "strict")


class TestFreshRule:
    def test_current_fingerprint_is_fresh(self, shard):
        assert tier1_row_fresh_in_shard(row(shard, "a", (3, 1), 0.2), shard)

    def test_other_fingerprint_is_stale(self, shard):
        assert not tier1_row_fresh_in_shard(row(shard, "a", (3, 1), 0.2, fresh=False), shard)

    def test_row_without_direction_is_stale(self, shard):
        r = row(shard, "a", (3, 1), 0.2)
        del r["direction"]
        assert not tier1_row_fresh_in_shard(r, shard)

    def test_keep_policy_accepts_any_row_with_delta(self, shard, monkeypatch):
        monkeypatch.setattr(sys_config, "REUSE_POLICY", "keep")
        assert tier1_row_fresh_in_shard(row(shard, "a", (3, 1), 0.2, fresh=False), shard)


class _ConstE:
    name = "e"


def best_record(tmp_path, monkeypatch, shard, rows):
    from dreamer.system.system import System
    from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids
    monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
    _, sid, _ = derive_cmf_and_shard_ids(shard)
    write(tmp_path / f"{sid}.jsonl", rows)
    return System._System__best_trajectory_record(_ConstE(), {sid: shard}, "delta")


class TestSystemBestLine:
    def test_superseded_line_does_not_count(self, tmp_path, monkeypatch, shard):
        """The same ray re-walked now (later line, lower δ) is the ray's value; its old line is not a best."""
        rows = [row(shard, "a", (3, 1), 0.406075), row(shard, "b", (1, 3), 0.39),
                row(shard, "a", (3, 1), 0.403418)]
        rec, value = best_record(tmp_path, monkeypatch, shard, rows)
        assert rec["trajectory_id"] == "a" and value == pytest.approx(0.403418)

    def test_stale_row_left_out(self, tmp_path, monkeypatch, shard):
        """A row of older settings the run never re-walked (higher δ) is not this run's best."""
        rows = [row(shard, "old", (2, 1), 0.9, fresh=False), row(shard, "b", (1, 3), 0.39)]
        rec, value = best_record(tmp_path, monkeypatch, shard, rows)
        assert rec["trajectory_id"] == "b" and value == pytest.approx(0.39)

    def test_only_stale_rows_give_none(self, tmp_path, monkeypatch, shard):
        rows = [row(shard, "old", (2, 1), 0.9, fresh=False)]
        assert best_record(tmp_path, monkeypatch, shard, rows) == (None, None)


class TestSummaryMarkdown:
    def test_best_and_counts_from_fresh_rows(self, tmp_path, shard):
        from dreamer.utils.storage.summary import _collect_shard_stats
        from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids
        _, sid, _ = derive_cmf_and_shard_ids(shard)
        write(tmp_path / f"{sid}.jsonl", [row(shard, "old", (2, 1), 0.9, fresh=False), row(shard, "b", (1, 3), 0.39)])
        data = _collect_shard_stats(str(tmp_path), "delta", {"e": {sid}},
                                    row_fresh=lambda shard_id, rec: tier1_row_fresh_in_shard(rec, shard))
        (stats,) = [s for shards in data["e"].values() for s in shards]
        assert stats.best_trajectory_id == "b" and stats.best_value == pytest.approx(0.39)
        assert stats.trajectories == 1 and stats.stale == 1


class TestMicroClimbBand:
    def test_band_from_fresh_rows(self, shard):
        from dreamer.search.searchers.micro_climb_finalize import _best_records_for_constant
        rows = [row(shard, "old", (2, 1), 0.5, fresh=False), row(shard, "a", (3, 1), 0.204),
                row(shard, "b", (1, 3), 0.196), row(shard, "c", (1, 1), 0.10)]
        seen = {r["trajectory_id"]: {"e": r} for r in rows}
        best, tied = _best_records_for_constant(seen, "e", "delta",
                                                is_fresh=lambda r: tier1_row_fresh_in_shard(r, shard))
        assert best == pytest.approx(0.204)
        assert sorted(t["trajectory_id"] for t in tied) == ["a", "b"]

    def test_finalize_climbs_fresh_best_not_stale(self, shard, tmp_path, monkeypatch):
        """A stale row with a higher δ neither sets the band nor becomes an anchor; the fresh tied best rays do."""
        import dreamer.search.searchers.micro_climb_finalize as fin
        from dreamer.search.methods.flatland.discrete_local_max import primitive_ray_key
        from dreamer.search.methods.flatland.geometry import FlatlandGeometry
        monkeypatch.setattr(config.search, "ENABLE_MICRO_HILL_CLIMB", True, raising=False)
        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", [], raising=False)
        path = tmp_path / "shard.jsonl"
        write(path, [row(shard, "old", (2, 1), 0.5, fresh=False), row(shard, "a", (3, 1), 0.204),
                     row(shard, "b", (1, 3), 0.196), row(shard, "c", (1, 1), 0.10)])
        monkeypatch.setattr(fin, "evaluate_neighbours", lambda zs, ctx, pool: [(0.20, True) for _ in zs])
        climbed = []

        def fake_parallel(anchors, **kw):
            climbed.extend(primitive_ray_key(z, kw["geom"]) for z, _ in anchors)
            return [(np.asarray(z), d) for z, d in anchors]
        monkeypatch.setattr(fin, "parallel_micro_climb", fake_parallel)
        fin.finalize_best_trajectories(
            shard=shard, identified_consts=[e], geom=FlatlandGeometry(shard),
            start=shard.get_interior_point(), eval_pool=None,
            cmf_id="", shard_id="sid", shard_encoding_str="", output_path=str(path),
        )
        assert sorted(climbed) == [(1, 3), (3, 1)]
