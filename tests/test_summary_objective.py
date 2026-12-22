"""The markdown summary must rank/report by the active optimisation objective."""
import json

import pytest

from dreamer.configs import config
from dreamer.utils.storage.summary import build_summary_markdown


def _rec(tid, direction, delta, conv_rate, *, const="e"):
    # One flat row per (trajectory, constant): every metric is a top-level column.
    return {
        "trajectory_id": tid,
        "constant": const,
        "start_point": [1, 1],
        "direction": list(direction),
        "delta": delta,
        "identified": True,
        "convergence_rate": conv_rate,
        "config_fingerprint": "fp",
    }


def _write_shard(tmp_path, shard_id, records):
    path = tmp_path / f"{shard_id}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


@pytest.fixture
def shard_dir(tmp_path):
    # Two trajectories: rec A has the higher δ, rec B the higher convergence_rate.
    _write_shard(
        tmp_path, "cmfA__deadbeef",
        [
            _rec("cmfA__deadbeef__aaa", (3, 1), delta=0.9, conv_rate=0.10),
            _rec("cmfA__deadbeef__bbb", (1, 3), delta=0.2, conv_rate=0.50),
        ],
    )
    return tmp_path


def test_summary_reports_and_ranks_by_active_objective(shard_dir, monkeypatch):
    """Under δ the summary reports the best δ (row A, 0.9); under convergence_rate it reports and ranks by it
    (row B, 0.5, direction [1, 3])."""
    monkeypatch.setattr(config.system, "OPTIMIZATION_OBJECTIVE", "delta")
    md = build_summary_markdown(search_results_root=str(shard_dir))
    assert "Best δ" in md and "Optimisation objective: `delta`" in md
    assert "0.9000" in md

    monkeypatch.setattr(config.system, "OPTIMIZATION_OBJECTIVE", "convergence_rate")
    md = build_summary_markdown(search_results_root=str(shard_dir))
    assert "Best convergence_rate" in md and "Optimisation objective: `convergence_rate`" in md
    assert "0.5000" in md
    assert "`[1, 3]`" in md  # rec B's direction is surfaced as the best trajectory
