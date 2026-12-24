"""Best δ per CMF and shard, and concurrent shard processes, in the run monitor (R54).

  - ``report_result``: identified rows with a finite δ reach the board (group = CMF,
    item = ``shard <id> / <constant>``); unidentified rows, the ``-inf`` sentinel,
    NaN and patch dicts do not; only improvements count.
  - ``worker_pool``'s ``push`` reports every row it writes.
  - ``run_shards``: the shard processes' progress nodes appear under the node that
    was current in the main process, the shard processes are listed as one pool,
    and the bests they report reach the main process's board.
"""

import os
import time

import pytest

import runmon
from dreamer.search.searchers import shard_concurrency as sc
from dreamer.utils import monitoring
from dreamer.utils.multi_processing import worker_pool, write_jsonl_line
from dreamer.utils.storage.dtos import TrajectoryDTO


# Needs RD-RunMon with best values and worker progress (RamanujanMachine/RD-RunMon #8–#10);
# CI installs runmon from its main, so these run once those PRs are merged.
pytestmark = pytest.mark.skipif(not hasattr(runmon, "best"), reason="runmon without best values (RD-RunMon #10)")


def _row(delta, shard="s1", identified=True, constant="pi"):
    return TrajectoryDTO(trajectory_id="t", cmf_id="pFq(3,2)", shard_id=shard, constant=constant,
                         start_point=(0, 0), direction=(1, 1), identified=identified, delta=delta)


def _board():
    return {g["group"]: {it["item"]: it["value"] for it in g["items"]} for g in runmon.hub().snapshot()["best"]}


def _wait(pred, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def test_report_result_filters_and_improvements():
    """Only identified rows with a finite δ reach the board, per CMF and shard, keeping the best; off = no-op."""
    monitoring.report_result(_row(0.1))           # no run: nothing, no error
    monitoring.start_run("best")
    try:
        for row in (_row(-0.5), _row(-0.7), _row(0.2, identified=False), _row(float("-inf")),
                    _row(float("nan")), _row(-0.3, shard="s2")):
            monitoring.report_result(row)
        monitoring.report_result({"trajectory_id": "t", "delta": 5.0})        # a patch dict
        runmon.hub().best_tracker.flush(force=True)
        assert _board() == {"pFq(3,2)": {"shard s1 / pi": -0.5, "shard s2 / pi": -0.3}}
    finally:
        monitoring.end_run()


def test_worker_pool_push_reports(tmp_path):
    """Every row written through worker_pool's push reaches the best board."""
    monitoring.start_run("push")
    try:
        with worker_pool(worker_fn=None, writer_fn=write_jsonl_line, output_path=str(tmp_path / "s.jsonl")) as push:
            push(_row(-0.4))
            push(_row(0.05, shard="s9"))
        runmon.hub().best_tracker.flush(force=True)
        assert _board()["pFq(3,2)"] == {"shard s1 / pi": -0.4, "shard s9 / pi": 0.05}
    finally:
        monitoring.end_run()


# module level: shard processes import this module
def task_shard_with_best(sid, release):
    """Report a best δ, then hold the shard open until the test has seen both shards running."""
    with monitoring.shard(sid, "pi") as node:
        node.estimate(0.5, T=0.1)
        monitoring.best_delta(-0.2 if sid == "a" else 0.01, "pFq(3,2)", sid, "pi")
        deadline = time.time() + 120
        while not os.path.exists(release) and time.time() < deadline:
            time.sleep(0.02)
    return sid


@pytest.mark.timeout(300)
def test_run_shards_nodes_pool_and_best(tmp_path):
    """R54: concurrent shard processes appear as nodes under the current stage and as one pool,
    and their best δ reach the main process's board."""
    release = str(tmp_path / "release")
    monitoring.start_run("shards")
    hub = runmon.hub()
    try:
        with monitoring.stage("search"):          # run_shards puts the shard nodes under it
            import threading
            result = {}
            seen = {}

            def watch():
                def both_running():
                    snap = hub.snapshot()
                    st = next(n for n in snap["tasks"] if n["name"] == "search")
                    kids = [c["name"] for c in st.get("children") or [] if c.get("pid") and c["status"] == "running"]
                    pools = [p for p in snap["pools"] if "shard processes" in p["name"]]
                    if len(kids) == 2 and pools and pools[0]["workers"] == 2:
                        seen["kids"], seen["pool"] = sorted(kids), pools[0]
                        return True
                    return False
                _wait(both_running, 120)
                open(release, "w").close()        # let the shards finish (also after a timeout)

            w = threading.Thread(target=watch)
            w.start()
            result.update(sc.run_shards(
                task_shard_with_best, [("a", ("a", release)), ("b", ("b", release))],
                sc.ShardPlan(concurrent=2, workers_per_shard=1, memory_mb_per_shard=None)))
            w.join()
        assert result == {"a": "ok", "b": "ok"}
        assert seen["kids"] == ["shard a / pi", "shard b / pi"]
        assert seen["pool"]["requested"] == 2
        assert _wait(lambda: _board().get("pFq(3,2)") == {"shard a / pi": -0.2, "shard b / pi": 0.01})
        assert not any("shard processes" in p["name"] for p in hub.snapshot()["pools"])
    finally:
        monitoring.end_run()


def test_deep_pick_has_its_own_board_next_to_the_search_best():
    """R96: the deep re-walk pick of a shard goes to a "deep δ" board per CMF (the search δ board is unchanged)."""
    monitoring.deep_pick_delta(0.3, "pFq(3,2)", "s1", "pi", depths=[1000, 4000], search_delta=0.31)   # off: no-op
    monitoring.start_run("deep")
    try:
        monitoring.report_result(_row(0.31))
        monitoring.deep_pick_delta(0.3033, "pFq(3,2)", "s1", "pi", depths=[1000, 2000, 4000], search_delta=0.31)
        runmon.hub().best_tracker.flush(force=True)
        assert _board() == {"pFq(3,2)": {"shard s1 / pi": 0.31},
                            "pFq(3,2) · deep re-walk": {
                                "shard s1 / pi (mean δ over depths 1000…4000; search best δ 0.3100)": 0.3033}}
    finally:
        monitoring.end_run()
