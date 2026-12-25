"""Tests for the post-process graphing stage (bumpiness math + Grapher I/O)."""
import json
import math
import os
from types import SimpleNamespace

import numpy as np

from dreamer.configs import config
from dreamer.graphing.bumpiness import (
    angular_distance,
    empirical_semivariogram,
    median_total_variation,
    total_variation,
)
from dreamer.graphing import Grapher
from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids


# ---------------------------------------------------------------------------
# (A) Total variation
# ---------------------------------------------------------------------------

def test_total_variation():
    """TV = Σ|Δδ| over finite values (1+1+2 = 4), NaN when too short; the median over sequences counts usable ones."""
    assert total_variation([1, 2, 1, 3]) == 4.0
    assert total_variation([0, float("-inf"), 0, 5]) == 5.0
    assert math.isnan(total_variation([1])) and math.isnan(total_variation([]))
    assert median_total_variation([[1, 2, 1], [0, 0, 0, 5]]) == (3.5, 2)  # TVs 2, 5
    med, n = median_total_variation([[1], []])
    assert math.isnan(med) and n == 0


# ---------------------------------------------------------------------------
# (B) Semivariogram
# ---------------------------------------------------------------------------

class TestSemivariogram:
    def test_smooth_vs_needle_relative_nugget(self):
        """A δ field smooth in angle has a small relative nugget (< 0.2); pure noise a large one (> 0.6)."""
        n = 80
        angles = np.linspace(0, 1.0, n)
        dirs = [[math.cos(a), math.sin(a)] for a in angles]
        smooth = list(angles)                               # δ smooth in angle
        needle = list(np.random.default_rng(0).normal(size=n))  # δ pure noise

        vs = empirical_semivariogram(dirs, smooth, rng=np.random.default_rng(1))
        vn = empirical_semivariogram(dirs, needle, rng=np.random.default_rng(1))

        assert vs["relative_nugget"] < 0.2
        assert vn["relative_nugget"] > 0.6
        assert vs["relative_nugget"] < vn["relative_nugget"]

    def test_edges_and_reproducibility(self):
        """Angular distance (π/2 for orthogonal, None for a zero vector); degenerate inputs give NaN; subsampled pairs
        are reproducible for a seeded rng."""
        assert abs(angular_distance([1, 0], [0, 1]) - math.pi / 2) < 1e-9
        assert angular_distance([0, 0], [1, 1]) is None
        v = empirical_semivariogram([], [])
        assert v["n_points"] == 0 and math.isnan(v["relative_nugget"])
        v1 = empirical_semivariogram([[1, 0]], [0.5])
        assert v1["n_points"] == 1 and math.isnan(v1["nugget"])
        n = 60
        dirs = [[math.cos(i), math.sin(i)] for i in np.linspace(0, 2, n)]
        deltas = list(np.random.default_rng(2).normal(size=n))
        a = empirical_semivariogram(dirs, deltas, max_pairs=50, rng=np.random.default_rng(7))
        b = empirical_semivariogram(dirs, deltas, max_pairs=50, rng=np.random.default_rng(7))
        assert a["nugget"] == b["nugget"] and a["n_pairs"] == b["n_pairs"]


# ---------------------------------------------------------------------------
# Grapher I/O (histograms + bumpiness table; no CMF object required)
# ---------------------------------------------------------------------------

#: Stand-in CMF: only its dimension enters a row's Tier-1 fingerprint (walk depth from the direction's length).
_CMF = SimpleNamespace(dim=lambda: 2)


def _shard(cmf_name, encoding):
    return SimpleNamespace(cmf_name=cmf_name, encoding=encoding, cmf=_CMF)


def _fresh_fp(cmf, direction):
    """Current Tier-1 fingerprint of *direction* (rows must be fresh to be graphed / ranked; R92 item 9)."""
    from dreamer.utils.storage.trajectory_attributes import tier1_config_fingerprint, walk_depth_for
    from dreamer.utils.walk_type import searchable_walk_type
    return str(tier1_config_fingerprint(walk_depth_for(cmf, dict(enumerate(direction))),
                                        walk_type=searchable_walk_type(None)))


class _Const:
    """Hashable stand-in for a Constant (SimpleNamespace defines __eq__ → unhashable)."""

    def __init__(self, name):
        self.name = name
        self.value_sympy = None


def _write_shard(dir_path, shard_id, records):
    with open(os.path.join(dir_path, shard_id + ".jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _rec(tid, cmf, sid, delta, direction, seq=None):
    # One flat per-(trajectory, constant) row; metrics are top-level columns.
    rec = {
        "trajectory_id": tid, "cmf_id": cmf, "shard_id": sid,
        "constant": "pi",
        "start_point": [0, 0], "direction": list(direction),
        "delta": delta, "identified": True, "config_fingerprint": _fresh_fp(_CMF, direction),
    }
    if seq is not None:
        rec["delta_sequence"] = seq
    return rec


class TestGrapherIO:
    def _setup(self, tmp_path, monkeypatch, **flags):
        monkeypatch.setattr(config.system, "EXPORT_SEARCH_RESULTS", str(tmp_path / "search"))
        monkeypatch.setattr(config.system, "EXPORT_GRAPHS", str(tmp_path / "out"))
        os.makedirs(str(tmp_path / "search"), exist_ok=True)
        for k, v in flags.items():
            monkeypatch.setattr(config.graph, k, v)

    def test_histograms_and_bumpiness_written(self, tmp_path, monkeypatch):
        """Per-shard and whole-CMF δ histograms and the bumpiness table (CSV + MD with its columns) are written."""
        self._setup(tmp_path, monkeypatch,
                    PLOT_DELTA_HISTOGRAMS=True, WRITE_BUMPINESS_TABLE=True,
                    PLOT_BEST_DELTA_SEQUENCE=False)
        search = str(tmp_path / "search")

        cmf = "G"
        shard = _shard(cmf, (1, -1))
        _, sid, enc = derive_cmf_and_shard_ids(shard)
        recs = [
            _rec("a", cmf, sid, 0.2, (1, 0), seq=[0.1, 0.2, 0.15]),
            _rec("b", cmf, sid, 0.6, (0, 1), seq=[0.0, 0.5, 0.5]),
            _rec("c", cmf, sid, 0.4, (1, 1), seq=[0.2, 0.2, 0.2]),
        ]
        _write_shard(search, sid, recs)

        const = _Const("pi")
        Grapher({const: [shard]}).generate()

        out = str(tmp_path / "out")
        files = os.listdir(out)
        # one per-shard hist, one whole-CMF hist, and the bumpiness table.
        assert any(f.startswith("hist_delta_") and "shard_" in f for f in files)
        assert any(f.endswith("__CMF.png") for f in files)
        assert "bumpiness.csv" in files and "bumpiness.md" in files

        with open(os.path.join(out, "bumpiness.csv")) as f:
            content = f.read()
        assert "relative_nugget" in content and "median_delta_seq_TV" in content
        assert cmf in content

    def test_disabled_is_noop(self, tmp_path, monkeypatch):
        """With every graph disabled nothing is written (no output directory)."""
        self._setup(tmp_path, monkeypatch,
                    PLOT_DELTA_HISTOGRAMS=False, WRITE_BUMPINESS_TABLE=False,
                    PLOT_BEST_DELTA_SEQUENCE=False)
        const = _Const("pi")
        Grapher({const: [_shard("G", (1,))]}).generate()
        # No output directory is created when nothing is enabled.
        assert not os.path.isdir(str(tmp_path / "out"))

    def test_post_process_execute_runs_graphing_with_empty_tier3(self, tmp_path, monkeypatch):
        """Tier3PostProcessModV1.execute() runs graphing even when no Tier-3
        attributes are configured (graphing is an independent sub-stage)."""
        from dreamer.post_process.tier3_post_process_mod import Tier3PostProcessModV1

        self._setup(tmp_path, monkeypatch,
                    PLOT_DELTA_HISTOGRAMS=True, WRITE_BUMPINESS_TABLE=True,
                    PLOT_BEST_DELTA_SEQUENCE=False)
        monkeypatch.setattr(config.post_process, "TIER3_ATTRIBUTES", ())  # nothing to compute
        search = str(tmp_path / "search")

        cmf = "H"
        shard = _shard(cmf, (1, -1))
        _, sid, _ = derive_cmf_and_shard_ids(shard)
        _write_shard(search, sid, [
            _rec("a", cmf, sid, 0.2, (1, 0)), _rec("b", cmf, sid, 0.6, (0, 1)),
        ])

        Tier3PostProcessModV1({_Const("pi"): [shard]}).execute()

        files = os.listdir(str(tmp_path / "out"))
        assert "bumpiness.csv" in files
        assert any(f.startswith("hist_delta_") for f in files)


def test_graph_file_names_stay_short_for_big_shards(tmp_path):
    """A 6F5 / 8F7 shard encoding has ~73 signs: the graph file name must stay within the filesystem limit, be
    deterministic, and distinct encodings must get distinct names (R80: 'File name too long' killed the graph stage)."""
    from dreamer.graphing.grapher import _safe
    enc_a = "(" + ", ".join(["1", "-1"] * 37) + ")"
    enc_b = "(" + ", ".join(["-1", "1"] * 37) + ")"
    name_a = f"hist_delta__{_safe('pFq_6_5_1__0_0_0_0_0_0_0_0_0_0_0__4ed4420b6d70c303')}__{_safe('zeta-5')}__shard_{_safe(enc_a)}.png"
    assert len(name_a) <= 200
    assert _safe(enc_a) == _safe(enc_a) and _safe(enc_a) != _safe(enc_b)
    (tmp_path / name_a).write_bytes(b"x")                     # the filesystem accepts it
    assert _safe("short_name") == "short_name"               # short names unchanged
