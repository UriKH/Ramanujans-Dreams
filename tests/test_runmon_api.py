"""Contract of the runmon API that RD uses (all calls live in ``dreamer/utils/monitoring.py`` and the SA estimator).

runmon's own behaviour is tested in the RD-RunMon repository; these tests only catch an API change that would break
RD: a renamed function or keyword, or events / status that no longer reach the run directory.
"""
import inspect
import json
import logging
import multiprocessing as mp
import os

import runmon
from runmon.events import JsonlHandler, iter_events, level_value
from runmon.hub import HubConfig

#: Keyword arguments ``monitoring.start_run`` passes to ``runmon.start`` (as hub configuration).
START_KWARGS = dict(
    cores=2, memory_mb=1000.0, sample_s=1.0, heartbeat_s=1.0, timeline_s=1.0, stall_s=60.0, walltime_grace_s=10.0,
    server=False, host="127.0.0.1", port=0, on_watchdog=None, listeners=[], grace_callbacks=[], meta={"a": 1},
)


def test_rd_calls_match_the_runmon_signatures():
    """Every runmon function / keyword RD calls exists with the argument names RD passes."""
    hub_fields = set(inspect.signature(HubConfig).parameters)
    assert set(START_KWARGS) <= hub_fields, sorted(set(START_KWARGS) - hub_fields)
    calls = {
        runmon.start: ((".",), dict(run_id="r")),
        runmon.stop: (("exit",), {}),
        runmon.event: (("kind", "msg", "INFO"), dict(any_field=1)),
        runmon.publish: (({},), {}),
        runmon.task: (("n", 1), dict(kind="stage")),
        runmon.open_task: (("n", 1, "shard"), {}),
        runmon.current_task: ((), {}),
        runmon.active: ((), {}),
        runmon.hub: ((), {}),
        runmon.register_pool: ((object(),), {}),
        runmon.unregister_pool: ((0,), {}),
        runmon.watch: (("label", 1.0), dict(detail=None, repeat=True)),
        runmon.init_worker: (("dir",), dict(on_watchdog=None, parent=1)),
        JsonlHandler: ((runmon.publish, 20), {}),
    }
    for fn, (args, kwargs) in calls.items():
        inspect.signature(fn).bind(*args, **kwargs)
    assert level_value("WARNING") == logging.WARNING
    from runmon.estimators import sa_estimator
    inspect.signature(sa_estimator).bind(0, 10, T0=1.0, Tmin=0.1, max_iters=10, max_total_steps=None, schedule="exp")


def _worker(run_dir, parent):
    runmon.init_worker(run_dir, on_watchdog=None, parent=parent)
    runmon.event("from_worker", "hi", "INFO", x=1)


def test_a_monitored_run_records_what_rd_sends(tmp_path):
    """RD's calls in one short run: its events (with fields), log records, a stage, a worker's event, a pool and a
    watchdog end up in the run directory, and the run is marked stopped."""
    hub = runmon.start(str(tmp_path / "run"), run_id="t", handle_signals=False, **START_KWARGS)
    try:
        assert runmon.active() and runmon.hub() is hub
        runmon.event("rd_kind", "msg", "WARNING", shard=3)
        log = logging.getLogger("rd-runmon-contract")
        log.setLevel(logging.DEBUG)
        handler = JsonlHandler(runmon.publish, level_value("INFO"))
        log.addHandler(handler)
        try:
            log.warning("logged line")
            log.debug("below the level")
        finally:
            log.removeHandler(handler)
        with runmon.task("stage", 2, kind="stage") as node:
            assert runmon.current_task().id == node.id
            assert runmon.open_task("sub", 1, "shard") is not None
            proc = mp.get_context("spawn").Process(target=_worker, args=(hub.run_dir, node.id))
            proc.start()
            proc.join(60)
            assert proc.exitcode == 0
        handle = runmon.register_pool(type("Pool", (), {"_processes": {}})())
        runmon.unregister_pool(handle)
        with runmon.watch("w", 100.0, detail="d"):
            pass
    finally:
        runmon.stop("done")
    assert not runmon.active()
    events = list(iter_events(os.path.join(hub.run_dir, "events.jsonl")))
    by_kind = {e.get("kind"): e for e in events}
    assert by_kind["rd_kind"]["level"] == "WARNING" and by_kind["rd_kind"]["f"]["shard"] == 3
    msgs = [e.get("msg") for e in events]
    assert "logged line" in msgs and "below the level" not in msgs
    assert {"stage_start", "stage_end", "from_worker", "run_end"} <= set(by_kind)
    with open(os.path.join(hub.run_dir, "status.json")) as f:
        assert json.load(f)["run"]["stopped"] is True


def test_runmon_never_imports_dreamer():
    """runmon stays independent of RD (no import cycle)."""
    import subprocess
    import sys
    code = "import sys, runmon, runmon.hub, runmon.events, runmon.estimators; print(any(m.startswith('dreamer') for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"
