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
    """Run *n* tasks on 4 workers, the ones in *killers* killing their worker that many times; count isolations.

    Memory-driven resizing is off: on a loaded machine a memory shrink could drain the executor while a killer
    dies, an extra death this count does not expect (flaky ``isolated == [7, 12, 13]`` on the integration branch,
    2026-12-24; the stale markers such a drain left are cleared since N7)."""
    from dreamer.configs.system import sys_config
    folder = str(tmp_path)
    isolated = []
    memory_aware = sys_config.MEMORY_AWARE_WORKERS
    sys_config.MEMORY_AWARE_WORKERS = False
    try:
        return _run_with_deaths_unsized(folder, killers, n, queued, isolated)
    finally:
        sys_config.MEMORY_AWARE_WORKERS = memory_aware


def _run_with_deaths_unsized(folder, killers, n, queued, isolated):
    """:func:`_run_with_deaths` with the sizing already fixed."""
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


# ---------------------------------------------------------------------------
# Final concurrency review 2026-12-24 (context/investigations/search_speed/review/final_concurrency/)
# ---------------------------------------------------------------------------

def _in_thread(fn, timeout):
    """Run *fn* in a daemon thread; return ``(finished, result or exception)`` after at most *timeout* seconds
    (a hang fails the test instead of hanging the session)."""
    import threading
    out = {}

    def run():
        try:
            out["r"] = fn()
        except BaseException as exc:          # reported to the test
            out["r"] = exc
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    return not t.is_alive(), out.get("r")


def _sleep_then(args):
    import time
    seconds, value = args
    time.sleep(seconds)
    return value


def _slow_then_die(x):
    """Task 0 kills its worker after 0.5 s; the others sleep 3 s (they fill the executor's slots)."""
    import time
    time.sleep(0.5)
    if x == 0:
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(3)
    return x


def _poll_ready(handles, timeout=20.0):
    """Wait for every handle through ``ready()`` only (what ``AsyncRayEvaluator.wait`` does); then ``get()``."""
    import time
    deadline = time.monotonic() + timeout
    while not all(h.ready() for h in handles):
        if time.monotonic() > deadline:
            return None
        time.sleep(0.005)
    return [h.get() for h in handles]


class TestReadyRecoversBrokenExecutor:
    """Review 2026-12-24, N1: with the small executor queue a task can wait in the pool's own queue (no future);
    ``ready()`` never recovered a broken executor (only ``get()`` did), so a caller that waits through ``ready()``
    alone (``AsyncRayEvaluator.wait``'s fallback) spun for ever."""

    def test_idle_worker_death_then_ready(self):
        """An idle worker dies; the next tasks wait in the pool queue; ``ready()`` alone gets them done."""
        import time
        pool = ResilientPool(2, name="t")
        try:
            assert pool.apply_async(_square, (2,)).get() == 4
            os.kill(next(iter(pool._executor._processes)), signal.SIGKILL)
            deadline = time.monotonic() + 10
            while not pool._executor_broken() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert pool._executor_broken()
            handles = [pool.apply_async(_sleep_then, ((0.05, i),)) for i in range(2)]
            assert all(h._task.future is None for h in handles)       # nothing went to the broken executor
            finished, out = _in_thread(lambda: _poll_ready(handles), 30)
            assert finished and out == [0, 1], out
            assert pool.deaths == 1
        finally:
            pool.terminate()

    def test_other_tasks_fill_the_executor_and_one_dies(self):
        """Other tasks hold every executor slot and one of them kills its worker (every time it runs): the queued
        tasks still finish through ``ready()``; the killer ends as ``on_death``."""
        pool = ResilientPool(2, on_death=_on_death, name="t")
        try:
            assert pool.apply_async(_square, (2,)).get() == 4
            others = [pool.apply_async(_slow_then_die, (i,)) for i in range(3)]   # W + 1 = 3 slots
            handles = [pool.apply_async(_sleep_then, ((0.05, i),)) for i in range(2)]
            assert all(h._task.future is None for h in handles)
            finished, out = _in_thread(lambda: _poll_ready(handles), 40)
            assert finished and out == [0, 1], out
            assert pool.deaths >= 1
            finished, out = _in_thread(lambda: [h.get() for h in others], 40)
            assert finished and out == ["ON_DEATH", 1, 2], out
        finally:
            pool.terminate()


class _KillOnPickle:
    """Pickling this object (when the worker sends the result back) SIGKILLs the worker: a death after the start
    marker was removed."""

    def __reduce__(self):
        os.kill(os.getpid(), signal.SIGKILL)


def _result_kills(x):
    if x == 3:
        return _KillOnPickle()
    import time
    time.sleep(0.05)
    return x


def _die_unless(parent_pid):
    """Unpickled in a worker (not in the parent): SIGKILL it — a death before the start marker exists."""
    if os.getpid() != parent_pid:
        os.kill(os.getpid(), signal.SIGKILL)
    return parent_pid


class _KillOnUnpickle:
    def __init__(self):
        self.parent = os.getpid()

    def __reduce__(self):
        return (_die_unless, (self.parent,))


def _arg_kills(x):
    import time
    time.sleep(0.05)
    return x if isinstance(x, int) else "unpickled"


def _crash_init():
    os._exit(3)                                  # a crash the guarded initializer cannot catch (OOM, segfault)


def _on_death(fn, args):
    return "ON_DEATH"


class TestDeathOutsideTheMarkerWindow:
    """Review 2026-12-24, N2 (regression vs main): ``_recover`` blamed only tasks with a left-over start marker, so
    a task that kills its worker outside the marker window was never blamed, requeued after every death, and looped
    for ever (72 deaths in 30 s in the reproducer).  When the markers name no unfinished task, the tasks that were
    on the broken executor (at most workers + 1) are blamed, as on main."""

    def test_death_while_the_result_is_pickled(self):
        pool = ResilientPool(2, on_death=_on_death, name="t")
        try:
            handles = [pool.apply_async(_result_kills, (i,)) for i in range(6)]
            finished, out = _in_thread(lambda: [h.get() for h in handles], 60)
            assert finished, f"livelock: {pool.deaths} deaths"
            assert out == [0, 1, 2, "ON_DEATH", 4, 5], out
            assert pool.deaths == 2, pool.deaths    # the .done marker names it at both deaths
        finally:
            pool.terminate()

    def test_death_while_the_arguments_are_unpickled(self):
        pool = ResilientPool(2, on_death=_on_death, name="t")
        try:
            args = [0, 1, _KillOnUnpickle(), 3, 4]
            handles = [pool.apply_async(_arg_kills, (a,)) for a in args]
            finished, out = _in_thread(lambda: [h.get() for h in handles], 60)
            assert finished, f"livelock: {pool.deaths} deaths"
            assert out == [0, 1, "ON_DEATH", 3, 4], out
        finally:
            pool.terminate()

    def test_initializer_crash_ends(self):
        """Every worker dies in its initializer: the run ends (every task gets on_death) instead of looping."""
        pool = ResilientPool(2, _crash_init, on_death=_on_death, name="t")
        try:
            handles = [pool.apply_async(_square, (i,)) for i in range(4)]
            finished, out = _in_thread(lambda: [h.get() for h in handles], 120)
            assert finished, f"livelock: {pool.deaths} deaths"
            assert out == ["ON_DEATH"] * 4, out
        finally:
            pool.terminate()

    def test_marker_write_failure_is_recorded_and_not_fatal(self):
        """A marker that cannot be written (ENOSPC / EMFILE on $TMPDIR) does not fail the task; the pool counts it,
        and a poison task is still isolated (the fallback blame)."""
        pool = ResilientPool(2, on_death=_on_death, name="t")
        try:
            os.chmod(pool._mark_dir, 0o500)       # markers cannot be created
            assert [pool.apply_async(_square, (i,)).get() for i in range(3)] == [0, 1, 4]
            assert pool.marker_failures >= 3
            handles = [pool.apply_async(_poison, (i,)) for i in range(5)]
            finished, out = _in_thread(lambda: [h.get() for h in handles], 60)
            assert finished, f"livelock: {pool.deaths} deaths"
            assert out == [100, 101, 102, "ON_DEATH", 104], out
        finally:
            if pool._mark_dir:
                os.chmod(pool._mark_dir, 0o700)
            pool.terminate()

    def test_marked_deaths_still_blame_only_started_tasks(self, tmp_path):
        """F2 stays fixed: deaths inside the marker window blame only the running task (nothing isolated)."""
        out, deaths, isolated = _run_with_deaths(tmp_path, {5: 1, 40: 1})
        assert out == list(range(120)) and deaths == 2 and isolated == []


def _die_once_slowly(marker):
    """Run 0.5 s, then kill the worker the first time (a file *marker* remembers it); return 10 after."""
    import time
    time.sleep(0.5)
    if not os.path.exists(marker):
        open(marker, "w").close()
        os.kill(os.getpid(), signal.SIGKILL)
    return 10


class TestShrinkDrainMarkers:
    """Review 2026-12-24, N7: a worker that dies during a shrink drain left its start marker behind; its task was
    requeued without ``_take_markers``, so a later death blamed it without cause."""

    def test_marker_cleared_after_a_death_in_the_drain(self, tmp_path):
        import time
        marker = str(tmp_path / "died")
        pool = ResilientPool(2, name="t")
        try:
            h = pool.apply_async(_die_once_slowly, (marker,))
            deadline = time.monotonic() + 20
            while not os.listdir(pool._mark_dir) and time.monotonic() < deadline:
                time.sleep(0.01)
            with pool._lock:
                pool._shrink_drain(1, 0.0)       # the task kills its worker while the old executor drains
            assert os.path.exists(marker)
            assert os.listdir(pool._mark_dir) == []
            assert h.get() == 10 and h._task.suspicions == 0
        finally:
            pool.terminate()


class TestBackgroundRefill:
    """Review 2026-12-24, N4: the executor gets at most workers + 1 tasks and more only when the owner calls the
    pool, so a consumer doing serial work between results left workers idle.  The pool now refills the executor
    from its own queue in the background; results and their order are unchanged."""

    def test_tasks_keep_running_while_the_owner_is_busy(self, tmp_path):
        import time
        from dreamer.utils.mp_context import start_method
        if start_method() == "fork":
            pytest.skip("no background thread under fork")
        pool = ResilientPool(2, name="t")
        try:
            [h.get() for h in [pool.apply_async(_square, (i,)) for i in range(2)]]   # workers started
            folder = str(tmp_path)
            handles = [pool.apply_async(_record_start, (folder, i, 0.2)) for i in range(10)]
            time.sleep(1.6)                       # the owner does serial work; 2 workers x 0.2 s -> ~16 slots
            started = len(os.listdir(folder))
            assert [h.get() for h in handles] == list(range(10))
            assert started >= 6, started          # without refill: at most workers + 1 = 3
        finally:
            pool.terminate()


def _record_start(folder, i, seconds):
    import time
    open(os.path.join(folder, str(i)), "w").close()
    time.sleep(seconds)
    return i


class TestRetireVersionGuard:
    """Review 2026-12-24, N8: ``_worker_loop`` copies CPython's worker loop; only versions it was compared with may
    use it (idle give-back is off elsewhere)."""

    def test_versions(self):
        import sys
        from dreamer.utils import resilient_pool as rp
        assert rp._retire_supported((3, 12, 15)) is True
        assert rp._retire_supported((3, 11, 9)) is True
        assert rp._retire_supported((3, 10, 0)) is False
        assert rp._retire_supported((3, 13, 0)) is False
        assert rp._retire_supported((3, 14, 8)) is False
        assert rp._RETIRE_SUPPORTED == rp._retire_supported(tuple(sys.version_info[:3]))


class TestMarkerDirCleanup:
    """Review 2026-12-24, N9: the marker directory of a pool that is never closed is removed (GC or exit)."""

    def test_removed_when_the_pool_is_collected(self):
        import gc
        pool = ResilientPool(1, name="t")
        assert pool.apply_async(_square, (3,)).get() == 9
        path = pool._mark_dir
        ex = pool._executor
        del pool
        gc.collect()
        ex.shutdown(wait=True)
        assert not os.path.exists(path)

    def test_removed_at_interpreter_exit(self, tmp_path):
        import subprocess
        import sys
        code = ("from dreamer.utils.resilient_pool import ResilientPool\n"
                "p = ResilientPool(1, name='t')\n"
                "assert p.apply_async(abs, (-3,)).get() == 3\n"
                "print(p._mark_dir, flush=True)\n")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env)
        assert res.returncode == 0, res.stderr
        path = res.stdout.strip().splitlines()[-1]
        assert path and not os.path.exists(path)


class TestBlameOnlyTheDeadWorker:
    """A task whose result was in transit on a worker the broken executor terminated (SIGTERM) lost its result but
    did not kill anything: not blamed.  A task that returned on the worker that died by itself (result pickling) is
    (coordinator report 2026-12-24: ``isolated == [7, 12, 13]`` under load)."""

    class _P:
        def __init__(self, pid, exitcode):
            self.pid, self.exitcode = pid, exitcode

    def test_died_by_itself(self):
        from dreamer.utils import resilient_pool as rp
        procs = [self._P(1, -signal.SIGKILL), self._P(2, -signal.SIGTERM), self._P(3, 1), self._P(4, -signal.SIGKILL),
                 self._P(5, None)]
        assert rp._died_by_itself(procs, killed={4}) == {1, 3, 5}


# ---------------------------------------------------------------------------
# Audit 2026-12-24 finding #13 (A1), ledger R102: a handle dropped without get() (speculation the search never
# claims) stayed in ``_outstanding`` with its result for the pool's whole life, and every idle_slots() scanned it.
# ---------------------------------------------------------------------------

def _payload(i):
    """A walk-payload stand-in (200 KB)."""
    return b"x" * 200_000


def _touch_after(args):
    """Sleep, then create a file (proof that the task ran)."""
    import time
    seconds, path = args
    time.sleep(seconds)
    open(path, "w").close()
    return path


def _wait_ready(handles, timeout=20.0):
    """Wait until every handle is ready, through ``ready()`` only (no ``get()``: the handles stay unclaimed)."""
    import time
    deadline = time.monotonic() + timeout
    while not all(h.ready() for h in handles):
        assert time.monotonic() < deadline, "tasks did not finish"
        time.sleep(0.005)


class TestDiscard:
    def test_discarded_results_leave_the_pool(self):
        """Finished, discarded handles are no longer held by the pool (reproducer ``repro_outstanding_leak.py``:
        60 of 60 kept, 12 MB); the tasks that were claimed still return their results."""
        with ResilientPool(2, name="t") as pool:
            handles = [pool.apply_async(_payload, (i,)) for i in range(20)]
            for h in handles:
                h.get()                                # finished (get() is what the caller of a claimed one does)
            assert pool._outstanding == {}
            handles = [pool.apply_async(_payload, (i,)) for i in range(20)]
            _wait_ready(handles)
            assert len(pool._outstanding) == 20
            for h in handles[:-1]:
                h.discard()
            assert list(pool._outstanding) == [handles[-1]._task.seq]
            assert len(handles[-1].get()) == 200_000
            assert pool._outstanding == {} and pool.in_flight() == 0 and pool.idle_slots() == pool._processes

    def test_a_queued_discarded_task_never_runs(self, tmp_path):
        """A discarded task the executor has not started is taken out of the queue: it never runs, and the others
        still do."""
        with ResilientPool(1, name="t") as pool:
            busy = pool.apply_async(_touch_after, ((1.0, str(tmp_path / "busy")),))
            queued = [pool.apply_async(_touch_after, ((0.0, str(tmp_path / f"q{i}")),)) for i in range(4)]
            for h in queued[1:]:
                h.discard()
            busy.get()
            queued[0].get()
            assert pool._outstanding == {}
        assert sorted(os.listdir(tmp_path)) == ["busy", "q0"]

    def test_discard_twice_and_after_get_is_harmless(self):
        """discard() is idempotent and a no-op on a handle already resolved."""
        with ResilientPool(1, name="t") as pool:
            h = pool.apply_async(_square, (3,))
            assert h.get() == 9
            h.discard()
            h.discard()
            assert pool._outstanding == {}

    def test_a_discarded_running_task_still_holds_its_worker(self, tmp_path):
        """A discarded task that is already running keeps its worker busy until it finishes: ``in_flight`` /
        ``idle_slots`` count it, so speculation sized by ``idle_slots`` cannot queue ahead of a step's own walks behind
        it; once it finishes the slot is free again."""
        import time
        with ResilientPool(2, name="t") as pool:
            h = pool.apply_async(_touch_after, ((1.5, str(tmp_path / "slow")),))
            deadline = time.monotonic() + 20
            while not (h._task.future is not None and h._task.future.running()):
                assert time.monotonic() < deadline, "task never started"
                time.sleep(0.005)
            h.discard()
            assert pool._outstanding == {}
            assert pool.in_flight() == 1 and pool.idle_slots() == 1
            while pool.idle_slots() != 2:
                assert time.monotonic() < deadline, "the discarded task's slot was never freed"
                time.sleep(0.01)
            assert os.path.exists(tmp_path / "slow")

