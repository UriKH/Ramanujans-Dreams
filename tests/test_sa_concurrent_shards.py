"""Tests for running simulated-annealing shards concurrently (``shard_concurrency``).

Coverage:
  - plan_shards: W = max(D + 1, cores // #shards), K from cores (× oversubscription) and the
    memory check, a fixed K / W, never more than the number of shards, K = 1 → sequential plan.
  - run_shards: every shard runs once with its core / memory share; shard processes
    pass the run directory on to their pools; a shard whose search raises is reported
    and the others finish; a shard whose process dies is restarted at once (re-queued
    at the front, its eval pool starting at one worker) and only it is re-run; one that
    keeps dying is given up after MAX_SHARD_ATTEMPTS, with the cause (exit code); a SIGTERM to one shard process
    (``SystemExit`` there) is that shard's death too, not the end of the run, while a ``SystemExit`` /
    ``KeyboardInterrupt`` of the main process still ends it (R102 #14).
  - End to end: SimulatedAnnealingMod on all shards of a real 2F1 log(2) CMF writes
    byte-identical per-shard JSONL files sequentially and concurrently.
"""

import os
import re

import pytest

from dreamer.configs import config
from dreamer.configs.system import sys_config
from dreamer.search.searchers import shard_concurrency as sc


# ---------------------------------------------------------------------------
# plan_shards
# ---------------------------------------------------------------------------

@pytest.fixture
def cores(monkeypatch):
    """Fix the core budget and the memory check (``fit`` = shards that fit, None = no limit)."""
    def set_cores(n, fit=None, oversubscribe=1.0):
        monkeypatch.setattr(sys_config, "TOTAL_CORES", n)
        monkeypatch.setattr(config.search, "ANNEAL_OVERSUBSCRIBE", oversubscribe)
        monkeypatch.setattr(sc, "_memory_shard_cap", lambda: 10 ** 6 if fit is None else fit)
        monkeypatch.setattr(sc, "_memory_share", lambda k: 1000 // k)
    return set_cores


class TestPlan:
    """Workers per shard W = max(D + 1, cores // #shards); K = min(#shards, cores·oversubscribe // W, memory).

    Measured (investigations/sa_idle_cores): one 5-D shard with 6 workers is as fast as with 9, and does 1.7x more
    work per core than with 18 — so many shards get small pools, and few shards share out all the cores.
    """

    def test_many_shards_small_pools(self, cores):
        """Many shards: W = D + 1 workers each and K = cores·oversubscribe // W shards at a time."""
        cores(128)
        p = sc.plan_shards(3000, [11] * 3000)                      # 6F5-like: D = 11
        assert (p.concurrent, p.workers_per_shard) == (10, 12)     # W = D + 1, K = 128 // 12
        cores(128, oversubscribe=1.25)
        p = sc.plan_shards(3000, [11] * 3000)
        assert (p.concurrent, p.workers_per_shard) == (13, 12)     # 160 // 12

    def test_few_shards_share_all_cores(self, cores):
        """Few shards share all cores (never more shards than exist); the largest dimension sets W's floor."""
        cores(18)
        assert (lambda p: (p.concurrent, p.workers_per_shard))(sc.plan_shards(2, [5, 5])) == (2, 9)
        assert (lambda p: (p.concurrent, p.workers_per_shard))(sc.plan_shards(4, [5] * 4)) == (3, 6)
        assert sc.plan_shards(10, [3, 5, 3]).workers_per_shard == 6
        p = sc.plan_shards(1, [5])
        assert p.concurrent == 1 and p.workers_per_shard == 18
        cores(128)
        p = sc.plan_shards(18, [5] * 18)
        assert (p.concurrent, p.workers_per_shard) == (18, 7)      # W = max(6, 128 // 18)

    def test_memory_caps_k(self, cores, caplog):
        """The memory check lowers K and the log says why and how to override."""
        cores(128, fit=3)
        assert sc.plan_shards(3000, [11] * 3000).concurrent == 3
        assert "3 shard(s) at a time instead of 10" in caplog.text

    def test_overrides_and_sequential(self, cores):
        """A requested K / W overrides the plan (memory split K ways); one shard's worth of cores is sequential."""
        cores(64)
        p = sc.plan_shards(18, [5] * 18, requested=4, workers_per_shard=6)
        assert (p.concurrent, p.workers_per_shard, p.memory_mb_per_shard) == (4, 16, 250)
        cores(12)
        p = sc.plan_shards(18, [11] * 18)                          # W = 12 = all cores
        assert p.concurrent == 1 and p.workers_per_shard == 12 and p.memory_mb_per_shard is None


# ---------------------------------------------------------------------------
# run_shards (module-level tasks: shard processes import this module)
# ---------------------------------------------------------------------------

def task_report(sid, marker_dir):
    """Record the core / memory share this process got."""
    with open(os.path.join(marker_dir, sid), "w") as f:
        f.write(f"{config.system.TOTAL_CORES} {config.system.MEMORY_LIMIT_MB}")
    return sid


def task_raise(sid, marker_dir):
    if sid == "bad":
        raise ValueError("search failed")
    return task_report(sid, marker_dir)


def task_monitor_dir(sid, marker_dir):
    """Record the run directory this shard process would hand to its own pools."""
    from dreamer.utils import monitoring
    with open(os.path.join(marker_dir, sid), "w") as f:
        f.write(str(monitoring.worker_run_dir()))
    return sid


def task_die_once(sid, marker_dir):
    """'flaky' kills its process the first time only; 'poison' every time."""
    flag = os.path.join(marker_dir, f"{sid}.tried")
    if sid == "poison" or (sid == "flaky" and not os.path.exists(flag)):
        open(flag, "w").close()
        os._exit(1)
    return task_report(sid, marker_dir)


def task_log_runs(sid, marker_dir):
    """Log each start (time, pool slow start); 'flaky' dies on its first run, 'poison' on every run."""
    import time
    with open(os.path.join(marker_dir, f"{sid}.runs"), "a") as f:
        f.write(f"{time.time()} {config.system.POOL_SLOW_START}\n")
    runs = sum(1 for _ in open(os.path.join(marker_dir, f"{sid}.runs")))
    if sid == "poison" or (sid == "flaky" and runs == 1):
        os._exit(1)
    time.sleep(0.5)
    return task_report(sid, marker_dir)


def task_sigterm(sid, marker_dir):
    """'victim' gets SIGTERM (alone, e.g. ``kill <shard pid>``) on its first run, 'stubborn' on every run."""
    import signal
    import time
    with open(os.path.join(marker_dir, f"{sid}.runs"), "a") as f:
        f.write(f"{time.time()} {config.system.POOL_SLOW_START}\n")
    runs = sum(1 for _ in open(os.path.join(marker_dir, f"{sid}.runs")))
    if sid == "stubborn" or (sid == "victim" and runs == 1):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(30)                       # interrupted by the SystemExit of the shard's SIGTERM handler
    time.sleep(0.5)
    return task_report(sid, marker_dir)


def _runs(marker_dir, sid):
    path = os.path.join(marker_dir, f"{sid}.runs")
    return [line.split() for line in open(path)] if os.path.exists(path) else []


PLAN = sc.ShardPlan(concurrent=2, workers_per_shard=3, memory_mb_per_shard=777)


class TestRunShards:
    def test_all_run_with_their_share(self, tmp_path):
        """Every shard runs once, in its own process, with its core / memory share."""
        done = []
        jobs = [(s, (s, str(tmp_path))) for s in ("a", "b", "c")]
        out = sc.run_shards(task_report, jobs, PLAN, on_done=done.append)
        assert out == {"a": "ok", "b": "ok", "c": "ok"} and sorted(done) == ["a", "b", "c"]
        assert {open(tmp_path / s).read() for s in "abc"} == {"3 777"}

    def test_shard_processes_report_to_the_run(self, tmp_path, monkeypatch):
        """A shard process joins the parent's run as a worker and passes the run
        directory on to its own eval pool (``worker_run_dir``)."""
        run = tmp_path / "run"
        run.mkdir()
        monkeypatch.setattr("dreamer.utils.monitoring.worker_run_dir", lambda: str(run))
        out = sc.run_shards(task_monitor_dir, [("a", ("a", str(tmp_path)))], PLAN)
        assert out == {"a": "ok"}
        assert open(tmp_path / "a").read() == str(run)

    def test_raising_shard_reported_others_finish(self, tmp_path):
        """A shard whose search raises is reported as failed; the others finish."""
        jobs = [(s, (s, str(tmp_path))) for s in ("a", "bad", "c")]
        out = sc.run_shards(task_raise, jobs, PLAN)
        assert out["a"] == out["c"] == "ok" and out["bad"].startswith("failed: ValueError")

    def test_dead_shard_restarted_at_once_alone_with_small_pool(self, tmp_path):
        """Only the shard whose process died is re-run, at once (before shards queued after it), and its retry's
        eval pool starts at one worker (the first attempt: the configured slow start)."""
        jobs = [(s, (s, str(tmp_path))) for s in ("flaky", "b", "c", "d", "e")]
        out = sc.run_shards(task_log_runs, jobs, PLAN)
        assert all(v == "ok" for v in out.values()), out
        first, retry = _runs(tmp_path, "flaky")
        assert all(len(_runs(tmp_path, s)) == 1 for s in ("b", "c", "d", "e"))
        assert float(retry[0]) < float(_runs(tmp_path, "c")[0][0])
        assert float(retry[0]) < float(_runs(tmp_path, "d")[0][0])
        assert int(first[1]) == int(config.system.POOL_SLOW_START)
        assert int(retry[1]) == 1

    def test_poison_given_up_after_cap_with_cause(self, tmp_path):
        """A shard that keeps dying is given up after MAX_SHARD_ATTEMPTS with its exit code; the others finish."""
        jobs = [(s, (s, str(tmp_path))) for s in ("a", "poison", "c")]
        out = sc.run_shards(task_log_runs, jobs, PLAN)
        assert out["a"] == out["c"] == "ok"
        assert len(_runs(tmp_path, "poison")) == sc.MAX_SHARD_ATTEMPTS
        assert out["poison"].startswith(f"failed: process died {sc.MAX_SHARD_ATTEMPTS} times (")
        # The dead process's exit code is reported (the real cause, not a guess).  Its value is the OS's: the task
        # calls os._exit(1), but under the forkserver start method multiprocessing reports 255 when it cannot read
        # the child's status from the forkserver (popen_forkserver.Popen.poll) — seen on CI, py3.11.
        assert re.search(r"exit code (1|255)\b", out["poison"]), out["poison"]


    def test_sigterm_to_one_shard_is_its_death_not_the_runs(self, tmp_path):
        """A SIGTERM to one shard process ends only that attempt: it is restarted like a dead shard, given up after
        MAX_SHARD_ATTEMPTS with SIGTERM as the cause, and run_shards returns every outcome (before: SystemExit(143)
        escaped run_shards and ended the whole run without a summary)."""
        import time
        jobs = [(s, (s, str(tmp_path))) for s in ("victim", "stubborn", "other")]
        t0 = time.monotonic()
        out = sc.run_shards(task_sigterm, jobs, PLAN)
        assert time.monotonic() - t0 < 25
        assert out["victim"] == out["other"] == "ok", out
        assert len(_runs(tmp_path, "victim")) == 2 and len(_runs(tmp_path, "other")) == 1
        assert len(_runs(tmp_path, "stubborn")) == sc.MAX_SHARD_ATTEMPTS
        assert out["stubborn"].startswith(f"failed: process died {sc.MAX_SHARD_ATTEMPTS} times (")
        assert "SIGTERM" in out["stubborn"], out["stubborn"]

    @pytest.mark.parametrize("signal_exc", [SystemExit(143), KeyboardInterrupt()])
    def test_main_process_exit_still_ends_the_run(self, tmp_path, signal_exc):
        """A SystemExit / KeyboardInterrupt raised in the main process (its own SIGTERM via runmon, Ctrl-C) while a
        shard's result is handled is not taken for a shard's death: it ends run_shards."""
        def on_done(_sid):
            raise signal_exc

        jobs = [(s, (s, str(tmp_path))) for s in ("a", "b")]
        with pytest.raises(type(signal_exc)):
            sc.run_shards(task_report, jobs, PLAN, on_done=on_done)


# ---------------------------------------------------------------------------
# End to end: identical rows sequentially and concurrently
# ---------------------------------------------------------------------------

def _log2_shards(monkeypatch):
    from dreamer import log
    from dreamer.extraction.extractor import ShardExtractor
    from dreamer.loading import pFq

    monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", False)
    monkeypatch.setattr(config.extraction, "STRATEGY", "heuristic")
    monkeypatch.setattr(config.extraction, "IGNORE_DUPLICATE_SEARCHABLES", True)
    monkeypatch.setattr(config.extraction, "LOAD_SHARD_CACHE", False)
    monkeypatch.setattr(sys_config, "EXPORT_CMFS", None)
    l2 = log(2)
    return l2, ShardExtractor([l2], pFq(l2, 2, 1, -1).to_cmf()).extract()


def test_sa_module_rows_identical_sequential_and_concurrent(tmp_path, monkeypatch):
    """SimulatedAnnealingMod writes byte-identical per-shard JSONL files sequentially and with 2 shard processes."""
    from dreamer.search.searchers.annealing_mod import SimulatedAnnealingMod

    # Real walks and identifications at fit depth 200 (not the production ladder): equivalence needs determinism,
    # not production precision.
    monkeypatch.setattr(config.identification, "DEPTH_LADDER", (200,))
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", 30)

    monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
    # A short SA of a fixed shape (6 accepted moves, legacy schedule): R87's 'target' default, even at a 24-ray budget,
    # took 42-60 s here and timed out on CI.  Sequential == concurrent rows does not depend on the schedule (shards are
    # independent); the target schedule's reproducibility is tested in tests/test_anneal_target_schedule.py.
    from dreamer.configs.search import LEGACY_ANNEAL_SETTINGS
    for knob, value in LEGACY_ANNEAL_SETTINGS.items():
        monkeypatch.setattr(config.search, knob, value)
    monkeypatch.setattr(config.search, "ANNEAL_MAX_ITERS", 6)
    monkeypatch.setattr(config.search, "ANNEAL_MAX_TOTAL_STEPS", 20)
    monkeypatch.setattr(config.search, "ENABLE_MICRO_HILL_CLIMB", True)
    monkeypatch.setattr(config.analysis, "STORE_TRAJECTORIES_SEPARATELY", False)
    monkeypatch.setattr(sys_config, "TOTAL_CORES", 4)
    texts = {}
    # Both micro-climb schedules write the micro-climb's rows in deterministic chunks (R91): byte-identical files.
    for mode, k, schedule in (("sequential", 1, "async"), ("concurrent", 2, "async"), ("rounds", 2, "rounds")):
        out = tmp_path / mode
        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(out))
        monkeypatch.setattr(config.search, "ANNEAL_CONCURRENT_SHARDS", k)
        monkeypatch.setattr(config.search, "MICRO_CLIMB_SCHEDULE", schedule)
        l2, shards = _log2_shards(monkeypatch)
        shards = shards[:2]
        SimulatedAnnealingMod({l2: shards}, use_LIReC=True).execute()
        texts[mode] = {p.name: p.read_text() for p in sorted(out.glob("*.jsonl"))}
    assert texts["sequential"], "no shard files written — test is vacuous"
    assert sum(t.count("\n") for t in texts["sequential"].values()) > 10
    assert texts["concurrent"] == texts["sequential"]
    assert texts["rounds"] == texts["sequential"]
