"""
Tests for the universal micro-hill-climb finalization (search-stage assurance).

Coverage:
  - ``_best_records_for_constant``: picks the max-δ record(s), including every
    trajectory tied with it to two decimal places; ignores unidentified /
    non-finite / other-constant records.
  - ``finalize_best_trajectories``:
      * no-op (never touches disk) when ENABLE_MICRO_HILL_CLIMB is off.
      * climbs each *distinct* tied-best trajectory once, dedups trajectories
        sharing a primitive ray (no double work), and skips non-best ones.
      * R84 (micro-climb speed): ties ranked by score, then length, then id; only
        the top ``MICRO_CLIMB_MAX_TIES`` distinct rays are climbed (0 = all, default 50); a cut tie set is
        reported as a ``micro_climb_ties_capped`` event (ties / kept / cut, kept δ range, best cut δ).
"""

import json

import numpy as np
import pytest
import sympy as sp

from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e
from dreamer.extraction.shard import Shard
from dreamer.configs import config
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.search.methods.flatland.discrete_local_max import primitive_ray_key
import dreamer.search.searchers.micro_climb_finalize as fin
from dreamer.search.searchers.micro_climb_finalize import (
    _best_records_for_constant,
    finalize_best_trajectories,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_cmf():
    return rt_pFq(1, 1, sp.Integer(1))


@pytest.fixture
def symbols(simple_cmf):
    return list(simple_cmf.matrices.keys())


@pytest.fixture
def whole_space_shard(simple_cmf, symbols):
    zero_shift = Position({s: sp.Integer(0) for s in symbols})
    return Shard(simple_cmf, e, [], [], zero_shift)


def _fresh_fp(direction):
    """Current Tier-1 fingerprint of *direction* in the whole-space 1F1(1) shard (stale rows never qualify; R92 item 9)."""
    from dreamer.utils.storage.trajectory_attributes import tier1_config_fingerprint, walk_depth_for
    from dreamer.utils.walk_type import searchable_walk_type
    cmf = rt_pFq(1, 1, sp.Integer(1))
    shard = Shard(cmf, e, [], [], Position({s: sp.Integer(0) for s in cmf.matrices.keys()}))
    return str(tier1_config_fingerprint(walk_depth_for(cmf, dict(enumerate(direction))),
                                        walk_type=searchable_walk_type(shard)))


def _rec(tid, direction, delta, identified=True, const="e", **extra):
    # One flat per-(trajectory, constant) row; metrics are top-level columns.
    return {
        "trajectory_id": tid,
        "constant": const,
        "start_point": [0, 0],
        "direction": list(direction),
        "delta": delta,
        "identified": identified,
        "config_fingerprint": _fresh_fp(direction),
        **extra,
    }


def _seen(*recs):
    """Nest flat records into the ``{trajectory_id: {constant: record}}`` shape."""
    out = {}
    for r in recs:
        out.setdefault(r["trajectory_id"], {})[r["constant"]] = r
    return out


# ---------------------------------------------------------------------------
# _best_records_for_constant
# ---------------------------------------------------------------------------

class TestBestRecordsForConstant:
    def test_selects_ties_within_two_decimals(self):
        """The best rows are those tied with the maximum at two decimals; unidentified rows and other constants are
        ignored; no rows → (−∞, [])."""
        seen = _seen(
            _rec("a", (3, 1), 0.204),   # max
            _rec("b", (1, 3), 0.196),   # ties at 0.20
            _rec("c", (1, 1), 0.101),   # 0.10 — not tied
            _rec("d", (2, 1), 0.5, identified=False),     # not identified
            _rec("f", (1, 2), 0.4, const="pi"),           # other constant
        )
        max_delta, best = _best_records_for_constant(seen, "e", "delta")
        assert max_delta == pytest.approx(0.204)
        assert {r["trajectory_id"] for r in best} == {"a", "b"}
        assert _best_records_for_constant({}, "e", "delta") == (float("-inf"), [])

    def test_ranks_by_active_objective(self):
        """Under convergence_rate the row with the worse δ but better rate wins; under δ the higher δ wins."""
        seen = _seen(
            _rec("a", (3, 1), 0.9, convergence_rate=0.10),
            _rec("b", (1, 3), 0.2, convergence_rate=0.50),
        )
        max_score, best = _best_records_for_constant(seen, "e", "convergence_rate")
        assert max_score == pytest.approx(0.50)
        assert [r["trajectory_id"] for r in best] == ["b"]
        max_score, best = _best_records_for_constant(seen, "e", "delta")
        assert max_score == pytest.approx(0.9)
        assert [r["trajectory_id"] for r in best] == ["a"]


# ---------------------------------------------------------------------------
# finalize_best_trajectories
# ---------------------------------------------------------------------------

class TestFinalize:
    def test_noop_when_disabled(self, whole_space_shard, monkeypatch, tmp_path):
        """ENABLE_MICRO_HILL_CLIMB = False: finalization returns at once, reading and climbing nothing."""
        monkeypatch.setattr(config.search, "ENABLE_MICRO_HILL_CLIMB", False, raising=False)

        def boom(*a, **k):
            raise AssertionError("disabled finalization must not climb")
        monkeypatch.setattr(fin, "parallel_micro_climb", boom)

        # Returns immediately without reading the (absent) JSONL or climbing.
        finalize_best_trajectories(
            shard=whole_space_shard, identified_consts=[e],
            geom=FlatlandGeometry(whole_space_shard),
            start=whole_space_shard.get_interior_point(), eval_pool=None,
            cmf_id="", shard_id="sid", shard_encoding_str="",
            output_path=str(tmp_path / "missing.jsonl"),
        )

    def test_climbs_distinct_best_trajectories_with_dedup(
        self, whole_space_shard, symbols, monkeypatch, tmp_path
    ):
        """Each distinct tied-best ray is climbed exactly once; duplicates of a ray and non-best rows are not."""
        geom = FlatlandGeometry(whole_space_shard)  # Z_reduced = I -> z == direction
        monkeypatch.setattr(config.search, "ENABLE_MICRO_HILL_CLIMB", True, raising=False)
        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", [], raising=False)

        # Flushed JSONL: two distinct tied bests (0.20), one duplicate ray of the
        # first best (must NOT be climbed twice), and a non-best record.
        path = tmp_path / "shard.jsonl"
        records = [
            _rec("a", (3, 1), 0.204),   # best
            _rec("b", (1, 3), 0.196),   # tied best, distinct ray
            _rec("a2", (3, 1), 0.20),   # tied best, SAME ray as "a" -> dedup
            _rec("c", (1, 1), 0.10),    # not tied -> skipped
        ]
        with open(path, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        # Anchor evaluation (batched cache hits in production): identified, finite.
        monkeypatch.setattr(
            fin, "evaluate_neighbours", lambda zs, ctx, pool: [(0.20, True) for _ in zs]
        )

        # The concurrent climb receives one anchor per distinct tied-best ray.
        climbed_keys = []
        def fake_parallel(anchors, **kw):
            for z, cur_delta in anchors:
                climbed_keys.append(primitive_ray_key(z, kw["geom"]))
            return [(np.asarray(z), cur_delta) for z, cur_delta in anchors]
        monkeypatch.setattr(fin, "parallel_micro_climb", fake_parallel)

        finalize_best_trajectories(
            shard=whole_space_shard, identified_consts=[e], geom=geom,
            start=whole_space_shard.get_interior_point(), eval_pool=None,
            cmf_id="", shard_id="sid", shard_encoding_str="",
            output_path=str(path),
        )

        # Exactly the two distinct best rays were climbed; the duplicate and the
        # non-best record were not.
        assert sorted(climbed_keys) == [(1, 3), (3, 1)]


# ---------------------------------------------------------------------------
# R84 (micro-climb speed) item (2): tie set capped to the top MICRO_CLIMB_MAX_TIES
# ---------------------------------------------------------------------------

class _CaptureLogger:
    """Stand-in for :class:`Logger` that records every message (the real one is a printing singleton)."""

    Levels = fin.Logger.Levels
    lines: list = []
    events: list = []

    def __init__(self, msg, level=None):
        self.msg = msg

    def log(self):
        _CaptureLogger.lines.append(self.msg)

    @classmethod
    def event(cls, kind, msg, level=None, **fields):
        cls.lines.append(msg)
        cls.events.append((kind, msg, fields))


def _run_finalize(shard, geom, path, monkeypatch):
    """Run the finalization on *path* with a pass-through climb; return the anchors' keys in climb order."""
    monkeypatch.setattr(config.search, "ENABLE_MICRO_HILL_CLIMB", True, raising=False)
    monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", [], raising=False)
    monkeypatch.setattr(fin, "evaluate_neighbours", lambda zs, ctx, pool: [(0.20, True) for _ in zs])
    climbed = []

    def fake_parallel(anchors, **kw):
        climbed.extend(primitive_ray_key(z, kw["geom"]) for z, _ in anchors)
        return [(np.asarray(z), d) for z, d in anchors]
    monkeypatch.setattr(fin, "parallel_micro_climb", fake_parallel)
    _CaptureLogger.lines = []
    _CaptureLogger.events = []
    monkeypatch.setattr(fin, "Logger", _CaptureLogger)
    finalize_best_trajectories(
        shard=shard, identified_consts=[e], geom=geom,
        start=shard.get_interior_point(), eval_pool=None,
        cmf_id="", shard_id="sid", shard_encoding_str="", output_path=str(path),
    )
    return climbed


def _write(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


class TestTieCap:
    """The tie set is ranked deterministically and only its top ``MICRO_CLIMB_MAX_TIES`` distinct rays are climbed
    (user 2026-12-23, R84 (micro-climb speed): "cap the tie set to the top 20 trajectories"; no minimum-δ gate)."""

    def test_default_cap_is_50(self):
        """The shipped default is 50 per shard (user 2026-12-23: "I would rather stick with 50 per shard by
        default")."""
        assert config.search.MICRO_CLIMB_MAX_TIES == 50

    def test_ties_ranked_by_score_then_length_then_id(self, monkeypatch):
        """Order: higher exact score first; equal scores → shorter direction (SEARCH_TRAJ_NORM) first; then
        trajectory id — independent of the order the rows were appended (the JSONL order is nondeterministic)."""
        monkeypatch.setattr(config.search, "SEARCH_TRAJ_NORM", "l1", raising=False)
        recs = [
            _rec("z", (1, 1), 0.200),    # equal score, length 2
            _rec("a", (5, 4), 0.200),    # equal score, length 9
            _rec("m", (2, 1), 0.200),    # equal score, length 3
            _rec("b", (2, 1), 0.200),    # equal score + length as "m" → id decides
            _rec("top", (7, 3), 0.204),  # best score wins regardless of length / id
            _rec("low", (1, 2), 0.196),  # still tied at 2 dp, lowest score → last
        ]
        expected = ["top", "z", "b", "m", "a", "low"]
        for order in (recs, recs[::-1], recs[2:] + recs[:2]):
            _, best = _best_records_for_constant(_seen(*order), "e", "delta")
            assert [r["trajectory_id"] for r in best] == expected

    def test_many_ties_climb_only_top_n(self, whole_space_shard, monkeypatch, tmp_path):
        """30 distinct tied rays, cap 5: exactly the 5 top-ranked distinct rays are climbed, and the log says how
        many tied rays were dropped."""
        monkeypatch.setattr(config.search, "MICRO_CLIMB_MAX_TIES", 5, raising=False)
        monkeypatch.setattr(config.search, "SEARCH_TRAJ_NORM", "l1", raising=False)
        geom = FlatlandGeometry(whole_space_shard)
        # Scores decrease with k (all tie at 2 dp: 0.2000 … 0.2029 → 0.20).
        recs = [_rec(f"t{k:02d}", (k + 1, 1), 0.2029 - 0.0001 * k) for k in range(30)]
        # A duplicate of the best ray must not use a slot of the cap.
        recs.append(_rec("dup", (2, 2), 0.2029))
        path = tmp_path / "shard.jsonl"
        _write(path, recs[::-1])
        climbed = _run_finalize(whole_space_shard, geom, path, monkeypatch)
        assert climbed == [(1, 1), (2, 1), (3, 1), (4, 1), (5, 1)]
        assert any("25 dropped" in line and "MICRO_CLIMB_MAX_TIES=5" in line for line in _CaptureLogger.lines)

    def test_cut_ties_reported_as_event(self, whole_space_shard, monkeypatch, tmp_path):
        """A cut tie set emits one ``micro_climb_ties_capped`` event (run log + run-monitor events) with the tie,
        kept and cut counts, the kept δ range and the best δ among the cut ties, so the cap's effect is visible
        per shard (user 2026-12-23: "I would like to keep an eye on this parameter")."""
        monkeypatch.setattr(config.search, "MICRO_CLIMB_MAX_TIES", 5, raising=False)
        monkeypatch.setattr(config.search, "SEARCH_TRAJ_NORM", "l1", raising=False)
        geom = FlatlandGeometry(whole_space_shard)
        recs = [_rec(f"t{k:02d}", (k + 1, 1), 0.2029 - 0.0001 * k) for k in range(30)]
        recs.append(_rec("dup", (2, 2), 0.2029))
        path = tmp_path / "shard.jsonl"
        _write(path, recs)
        _run_finalize(whole_space_shard, geom, path, monkeypatch)
        capped = [ev for ev in _CaptureLogger.events if ev[0] == "micro_climb_ties_capped"]
        assert len(capped) == 1
        _, msg, f = capped[0]
        assert f["shard"] == "sid" and f["constant"] == "e" and f["objective"] == "delta"
        assert (f["ties"], f["kept"], f["cut"], f["cap"]) == (30, 5, 25, 5)
        assert f["kept_best"] == pytest.approx(0.2029)
        assert f["kept_worst"] == pytest.approx(0.2025)
        assert f["cut_best"] == pytest.approx(0.2024)
        assert "best cut" in msg and "0.2024" in msg

    def test_no_event_when_nothing_cut(self, whole_space_shard, monkeypatch, tmp_path):
        """No ``micro_climb_ties_capped`` event when the tie set fits under the cap, or with no cap."""
        geom = FlatlandGeometry(whole_space_shard)
        recs = [_rec(f"t{k:02d}", (k + 1, 1), 0.2029 - 0.0001 * k) for k in range(30)]
        path = tmp_path / "shard.jsonl"
        _write(path, recs)
        for cap in (30, 0):
            monkeypatch.setattr(config.search, "MICRO_CLIMB_MAX_TIES", cap, raising=False)
            _run_finalize(whole_space_shard, geom, path, monkeypatch)
            assert not [ev for ev in _CaptureLogger.events if ev[0] == "micro_climb_ties_capped"]

    def test_zero_cap_climbs_all(self, whole_space_shard, monkeypatch, tmp_path):
        """MICRO_CLIMB_MAX_TIES = 0 (or None) means no cap: every distinct tied ray is climbed."""
        geom = FlatlandGeometry(whole_space_shard)
        recs = [_rec(f"t{k:02d}", (k + 1, 1), 0.2029 - 0.0001 * k) for k in range(30)]
        path = tmp_path / "shard.jsonl"
        _write(path, recs)
        for cap in (0, None):
            monkeypatch.setattr(config.search, "MICRO_CLIMB_MAX_TIES", cap, raising=False)
            climbed = _run_finalize(whole_space_shard, geom, path, monkeypatch)
            assert len(climbed) == 30

    def test_ties_within_cap_unchanged(self, whole_space_shard, monkeypatch, tmp_path):
        """Regression: with no more distinct tied rays than the cap, every one is climbed (as before R84) and
        nothing is reported as dropped."""
        geom = FlatlandGeometry(whole_space_shard)
        recs = [_rec(f"t{k:02d}", (k + 1, 1), 0.2029 - 0.0001 * k) for k in range(20)]
        path = tmp_path / "shard.jsonl"
        _write(path, recs)
        climbed = _run_finalize(whole_space_shard, geom, path, monkeypatch)
        assert sorted(climbed) == sorted((k + 1, 1) for k in range(20))
        assert not any("dropped" in line for line in _CaptureLogger.lines)

    def test_direction_length_norms_and_bad_rows(self):
        """Edge cases of the length key: each norm of SEARCH_TRAJ_NORM, and a missing / empty / non-numeric direction
        ranks last (inf) instead of raising."""
        rec = {"direction": [3, -4, 0]}
        assert fin._direction_length(rec, "l1") == 7
        assert fin._direction_length(rec, "linf") == 4
        assert fin._direction_length(rec, "l2") == pytest.approx(5.0)
        assert fin._direction_length(rec, "other") == pytest.approx(5.0)   # read as l2, like FlatlandGeometry
        for bad in ({}, {"direction": []}, {"direction": None}, {"direction": ["x", 1]}):
            assert fin._direction_length(bad, "l1") == float("inf")
