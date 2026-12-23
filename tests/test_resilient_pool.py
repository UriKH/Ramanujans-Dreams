"""Tests for the dead-worker-safe process pool.

Workers are killed with ``SIGKILL`` from inside a task — exactly what the
kernel's out-of-memory killer does — which made ``multiprocessing.Pool`` wait
forever (reproduced 2026-10-10).  These tests pin that the resilient pool:

  - recovers from a one-off death (task re-run, all results correct, order kept)
    and halves its worker count;
  - isolates a task that always kills its worker and returns the ``on_death``
    result for it while every other task completes — no hang;
  - raises ``WorkerDeathError`` for such a task when no ``on_death`` is given;
  - keeps ``imap`` in-flight work bounded and ``apply_async`` / ``ready`` working;
  - plugs into ``StagePool`` (poisoned trajectory → ``TaskError``) and the eval
    pool (dead walk → ``WalkError``).

Each test runs under a hard timeout: a regression shows up as a failure, not a
hung test session.
"""

import os
import signal

import pytest

from dreamer.utils.resilient_pool import ResilientPool, WorkerDeathError, WorkerInitError

pytestmark = pytest.mark.timeout(240)


# ---------------------------------------------------------------------------
# Module-level task functions (picklable for spawned workers)
# ---------------------------------------------------------------------------

def _square(x):
    return x * x


def _die_once(args):
    """Kill the worker the first time it runs for ``x == victim``; succeed after."""
    x, victim, marker = args
    if x == victim and not os.path.exists(marker):
        open(marker, "w").close()
        os.kill(os.getpid(), signal.SIGKILL)
    return x * 10


def _poison(x):
    """Always kill the worker for ``x == 3``."""
    if x == 3:
        os.kill(os.getpid(), signal.SIGKILL)
    return x + 100


# ---------------------------------------------------------------------------
# Unit behaviour
# ---------------------------------------------------------------------------

class TestRecovery:
    def test_one_off_death_is_recovered_in_order(self, tmp_path):
        """A SIGKILLed worker's task is re-run: all results correct, in order, pool halved."""
        marker = str(tmp_path / "died")
        with ResilientPool(4, name="t") as pool:
            out = list(pool.imap(_die_once, [(x, 5, marker) for x in range(12)]))
        assert out == [x * 10 for x in range(12)]
        assert os.path.exists(marker)                 # the death really happened
        assert pool.deaths == 1 and pool._processes == 2   # halved

    def test_poison_task_is_isolated_and_reported(self):
        """A task that always kills its worker gets the on_death result; every other task completes."""
        with ResilientPool(3, on_death=lambda fn, args: ("dead", args[0]), name="t") as pool:
            out = list(pool.imap(_poison, range(8)))
        assert out[3] == ("dead", 3)
        assert [o for i, o in enumerate(out) if i != 3] == [x + 100 for x in range(8) if x != 3]
        assert pool.deaths >= 2

    def test_poison_without_on_death_raises(self):
        """Without on_death a poison task raises WorkerDeathError instead of hanging."""
        with pytest.raises(WorkerDeathError):
            with ResilientPool(2, name="t") as pool:
                list(pool.imap(_poison, range(5)))

    def test_unordered_and_apply_async(self):
        """imap_unordered returns every result; apply_async/ready work and survive a poison task."""
        with ResilientPool(3, on_death=lambda fn, args: -1, name="t") as pool:
            assert sorted(pool.imap_unordered(_square, range(10))) == [x * x for x in range(10)]
            handles = [pool.apply_async(_poison, (x,)) for x in range(6)]
            results = [h.get() for h in handles]
            assert results[3] == -1 and results[0] == 100
            assert all(h.ready() for h in handles)

    def test_imap_window_is_bounded(self):
        """imap pulls only a bounded window of the input (not the whole generator); edge sizes work."""
        with ResilientPool(2, window=2, name="t") as pool:
            consumed = []

            def gen():
                for i in range(50):
                    consumed.append(i)
                    yield i

            it = pool.imap(_square, gen())
            assert next(it) == 0
            assert len(consumed) <= 2 * 2 + 1          # not the whole input
            assert list(it) == [x * x for x in range(1, 50)]
            assert list(pool.imap(_square, [])) == []
            assert list(pool.imap(_square, [3])) == [9]


def _die_n_times(args):
    """Kill the worker the first *deaths* times task ``x`` runs (counted by marker files); sleep briefly else."""
    import time
    x, killers, folder = args
    deaths = killers.get(x, 0)
    if deaths:
        runs = len([f for f in os.listdir(folder) if f.startswith(f"{x}.")])
        if runs < deaths:
            open(os.path.join(folder, f"{x}.{runs}"), "w").close()
            time.sleep(0.1)
            os._exit(1)
    time.sleep(0.05)
    return x


def _run_with_deaths(tmp_path, killers, n=120, queued=True):
    """Run *n* tasks on 4 workers, the ones in *killers* killing their worker that many times; count isolations."""
    folder = str(tmp_path)
    isolated = []
    with ResilientPool(4, on_death=lambda fn, a: -1, name="t") as pool:
        real = pool._run_isolated

        def spy(task):
            isolated.append(task.args[0][0])
            return real(task)
        pool._run_isolated = spy
        args = [(i, killers, folder) for i in range(n)]
        if queued:                                   # the async micro-climb pattern: the whole frontier at once
            out = [h.get() for h in [pool.apply_async(_die_n_times, (a,)) for a in args]]
        else:
            out = list(pool.imap(_die_n_times, args))
        deaths = pool.deaths
    return out, deaths, isolated


class TestBlame:
    """Regression (review 2026-12-23, F2): ``_recover`` ran after ``BrokenProcessPool`` had finished every future,
    so no task looked "running" and *every* unfinished task was blamed; after two deaths the whole backlog (80 of
    120 tasks in the reproducer) ran one by one in fresh processes.  Only the tasks that had started on the broken
    executor may be blamed."""

    def test_two_deaths_large_backlog_isolates_nothing(self, tmp_path):
        """Two different tasks each kill their worker once, all 120 tasks queued: nothing runs alone."""
        out, deaths, isolated = _run_with_deaths(tmp_path, {5: 1, 40: 1})
        assert out == list(range(120)) and deaths == 2
        assert isolated == []

    def test_three_deaths_large_backlog_isolates_nothing(self, tmp_path):
        """Three one-off deaths (the pool halves to 1 worker): still nothing runs alone, every result is right."""
        out, deaths, isolated = _run_with_deaths(tmp_path, {5: 1, 40: 1, 80: 1})
        assert out == list(range(120)) and deaths == 3
        assert isolated == []

    def test_task_dying_twice_is_the_only_one_isolated(self, tmp_path):
        """A task that kills its worker twice is isolated (and succeeds alone); of the backlog only a task that really
        ran on a dead worker at both deaths can be isolated with it (at most the 2 workers of the second death)."""
        out, deaths, isolated = _run_with_deaths(tmp_path, {7: 2})
        assert out == list(range(120)) and deaths == 2
        assert 7 in isolated and len(isolated) <= 2, isolated

    def test_windowed_imap_two_deaths(self, tmp_path):
        """The windowed path (imap) is unchanged: two one-off deaths, nothing isolated, order kept."""
        out, deaths, isolated = _run_with_deaths(tmp_path, {5: 1, 40: 1}, queued=False)
        assert out == list(range(120)) and deaths == 2 and isolated == []


# ---------------------------------------------------------------------------
# Integration with the pipeline pools
# ---------------------------------------------------------------------------

class TestIntegration:
    def test_stage_pool_reports_dead_trajectory_as_task_error(self, monkeypatch):
        """StagePool turns a killed worker into an out-of-memory TaskError for that key only (the 2026-10-10 hang)."""
        from dreamer.configs.system import sys_config
        from dreamer.utils.stage_pool import StagePool, TaskError, Tier1Task

        monkeypatch.setattr(sys_config, "STAGE_POOL_WORKERS", 2)
        monkeypatch.setattr(sys_config, "TOTAL_CORES", 2)
        tasks = [Tier1Task(key=f"k{i}", shard_idx=0, trajectory=i, start=None, constants=(),
                           cmf_id="", shard_id="", shard_encoding_str="") for i in range(5)]
        with StagePool([]) as pool:
            out = list(pool.imap(_stage_poison, tasks))
        assert isinstance(out[3], TaskError) and out[3].key == "k3"
        assert "out of memory" in out[3].message
        assert [o for i, o in enumerate(out) if i != 3] == [0, 1, 2, 4]

    def test_eval_pool_death_result_is_a_failed_walk(self):
        """The eval pool's death result is a WalkError for the right direction index."""
        from dreamer.search.methods.flatland.parallel_eval import WalkError, _walk_death_result

        idx, res = _walk_death_result(None, ((7, "direction", "const", "c", "s", "e"),))
        assert idx == 7 and isinstance(res, WalkError)


def _stage_poison(task):
    if task.trajectory == 3:
        os.kill(os.getpid(), signal.SIGKILL)
    return task.trajectory


# ---------------------------------------------------------------------------
# Start method, initializer failures, peak memory, slow start
# ---------------------------------------------------------------------------

def _bad_init():
    raise RuntimeError("broken initializer")


def _allocate(mb):
    """Touch ``mb`` MB, release it, return the size (peak RSS rises, current falls)."""
    buf = bytearray(mb * 1024 * 1024)
    for i in range(0, len(buf), 4096):
        buf[i] = 1
    del buf
    return mb


class TestStartMethod:
    def test_auto_choice_per_platform(self, monkeypatch):
        """auto = forkserver on Linux (spawn if unavailable), spawn on macOS; independent of the test machine."""
        import multiprocessing as mp
        from dreamer.configs.system import sys_config
        from dreamer.utils import mp_context

        monkeypatch.setattr(sys_config, "POOL_START_METHOD", "auto")
        for platform, available, expected in (
            ("linux", ["fork", "spawn", "forkserver"], "forkserver"),
            ("linux", ["fork", "spawn"], "spawn"),
            ("darwin", ["spawn", "fork", "forkserver"], "spawn"),
        ):
            monkeypatch.setattr(mp_context.sys, "platform", platform)
            monkeypatch.setattr(mp, "get_all_start_methods", lambda a=available: a)
            assert mp_context.start_method() == expected, platform

    def test_explicit_override_and_invalid(self, monkeypatch):
        """An explicit POOL_START_METHOD is used; an unknown one raises."""
        from dreamer.configs.system import sys_config
        from dreamer.utils.mp_context import start_method

        monkeypatch.setattr(sys_config, "POOL_START_METHOD", "spawn")
        assert start_method() == "spawn"
        monkeypatch.setattr(sys_config, "POOL_START_METHOD", "nonsense")
        with pytest.raises(ValueError):
            start_method()

    def test_pool_runs_under_the_non_default_method(self, monkeypatch):
        """The pool works under the dynamic start method this machine does not use by default."""
        from dreamer.configs.system import sys_config
        from dreamer.utils.mp_context import start_method

        method = "forkserver" if start_method() == "spawn" else "spawn"
        monkeypatch.setattr(sys_config, "POOL_START_METHOD", method)
        with ResilientPool(2, name="t") as pool:
            assert pool._executor._mp_context.get_start_method() == method
            assert list(pool.imap(_square, range(6))) == [x * x for x in range(6)]


class TestInitializerFailure:
    def test_initializer_failure_is_not_reported_as_oom(self):
        """A broken worker initializer raises WorkerInitError, not OOM-style retries."""
        with pytest.raises(WorkerInitError, match="broken initializer"):
            with ResilientPool(2, initializer=_bad_init, name="t") as pool:
                list(pool.imap(_square, range(4)))
        assert pool.deaths == 0                      # no OOM-style retries


class TestPeakMemory:
    def test_peak_rss_is_reported_by_workers(self):
        """Workers report peak RSS, so released memory still counts for sizing."""
        with ResilientPool(1, name="t") as pool:
            assert list(pool.imap(_allocate, [200])) == [200]
        assert pool.peak_worker_mb >= 200            # the released 200 MB still counts

    def test_growth_counts_peak_not_current_rss(self, monkeypatch):
        """Workers that peaked at ~1 GB and fell back must not let the pool add
        workers sized by their (small) current RSS."""
        from dreamer.configs.system import sys_config
        from dreamer.utils import memory_budget

        monkeypatch.setattr(sys_config, "MEMORY_AWARE_WORKERS", True)
        monkeypatch.setattr(sys_config, "POOL_SLOW_START", 2)
        monkeypatch.setattr(sys_config, "WORKER_MEMORY_MB", 1)
        monkeypatch.setattr(sys_config, "MEMORY_RESERVE_MB", 0)
        with ResilientPool(8, name="t") as pool:
            assert pool._processes == 2 and pool._requested == 8    # slow start
            pool._GROW_INTERVAL = float("inf")               # no automatic growth while warming
            assert list(pool.imap(_square, range(8))) == [x * x for x in range(8)]   # warm both workers
            assert pool._processes == 2
            pool._GROW_INTERVAL = 0.0
            pool.peak_worker_mb = 1000.0             # as if a task peaked at 1 GB
            pool._completed_since_resize = 100
            # 2 live workers need ~2.5 GB to climb back; 3 GB leaves room for 0 more.
            monkeypatch.setattr(memory_budget, "available_memory_mb", lambda: 3000.0)
            pool._check_memory()
            assert pool._processes == 2 and pool.grows == 0
            monkeypatch.setattr(memory_budget, "available_memory_mb", lambda: 6000.0)
            pool._check_memory()
            assert pool._processes > 2 and pool.grows == 1


def _rendezvous(folder, n, timeout=30.0):
    """Register this worker and wait until ``n`` distinct workers run at once (``timeout`` cap).

    Deterministic concurrency check: a pool running fewer than ``n`` processes in
    parallel never reaches ``n`` registrations, and the caller sees the shortfall.
    """
    import time
    open(os.path.join(folder, str(os.getpid())), "w").close()
    deadline = time.monotonic() + timeout
    while len(os.listdir(folder)) < n and time.monotonic() < deadline:
        time.sleep(0.01)
    return os.getpid(), len(os.listdir(folder))


def _grown_pool(monkeypatch, requested):
    """A pool warmed at 2 workers (slow start, stale idle tokens), then grown in place to ``requested``."""
    from dreamer.configs.system import sys_config
    from dreamer.utils import memory_budget

    monkeypatch.setattr(sys_config, "MEMORY_AWARE_WORKERS", True)
    monkeypatch.setattr(sys_config, "POOL_SLOW_START", 2)
    monkeypatch.setattr(sys_config, "WORKER_MEMORY_MB", 1)
    monkeypatch.setattr(sys_config, "MEMORY_RESERVE_MB", 0)
    monkeypatch.setattr(memory_budget, "available_memory_mb", lambda: 1e6)
    pool = ResilientPool(requested, name="t")
    pool._GROW_INTERVAL = float("inf")
    list(pool.imap(_square, range(40)))          # many completions at 2 workers -> stale tokens
    assert pool._processes == 2
    pool._GROW_INTERVAL = 0.0
    pool._completed_since_resize = 100
    pool._check_memory()
    assert pool._processes == requested
    return pool


class TestWorkerStartAfterGrow:
    """Regression (2026-10-15, fix 6f7d8ac): after an in-place grow the executor started no new
    processes, because idle-semaphore tokens collected during slow start made every submit
    believe a worker was idle.  An 18-worker eval pool ran a whole search on 2 or 11 processes."""

    def test_grown_pool_starts_requested_processes_lazily(self, monkeypatch, tmp_path):
        """After growth, 2 outstanding tasks start no extra processes; ``requested`` outstanding tasks start all of them."""
        requested = 6
        pool = _grown_pool(monkeypatch, requested)
        try:
            before = len(pool._executor._processes)
            two = tmp_path / "two"
            two.mkdir()
            out = [h.get() for h in [pool.apply_async(_rendezvous, (str(two), 2)) for _ in range(2)]]
            assert all(seen == 2 for _, seen in out)
            assert len(pool._executor._processes) == max(before, 2)
            handles = [pool.apply_async(_square, (i,)) for i in range(requested)]
            assert len(pool._executor._processes) == requested
            assert [h.get() for h in handles] == [i * i for i in range(requested)]
        finally:
            pool.close()
            pool.join()

    def test_grown_pool_runs_requested_tasks_at_once(self, monkeypatch, tmp_path):
        """A batch as large as the grown pool runs fully in parallel (all ``requested`` tasks at once)."""
        requested = 6
        pool = _grown_pool(monkeypatch, requested)
        try:
            out = [h.get() for h in [pool.apply_async(_rendezvous, (str(tmp_path), requested, 2.0))
                                     for _ in range(requested)]]
            assert all(seen == requested for _, seen in out), out
        finally:
            pool.close()
            pool.join()

    def test_recycled_workers_are_replaced(self, tmp_path):
        """With ``max_tasks_per_child`` each worker exits after its tasks; the pool must still run
        at full width (CPython replaces an exited worker only when no stale idle token exists)."""
        from dreamer.utils.mp_context import start_method
        if start_method() == "fork":
            pytest.skip("max_tasks_per_child needs spawn/forkserver")
        with ResilientPool(3, max_tasks_per_child=2, name="t") as pool:
            for rnd in range(3):                         # several recycle rounds
                folder = tmp_path / str(rnd)
                folder.mkdir()
                out = [h.get() for h in [pool.apply_async(_rendezvous, (str(folder), 3)) for _ in range(3)]]
                assert all(seen == 3 for _, seen in out), (rnd, out)   # three processes in parallel


class TestShutdownOrder:
    def test_terminate_after_join_does_not_raise(self):
        """``terminate`` after ``close``/``join`` (the executor then sets ``_processes = None``) is a no-op, not an
        AttributeError — e.g. ``__exit__`` on an exception raised after an explicit join."""
        pool = ResilientPool(1, name="t")
        assert pool.apply_async(_square, (3,)).get() == 9
        pool.close()
        pool.join()
        pool.terminate()
