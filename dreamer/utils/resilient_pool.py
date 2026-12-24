"""
A process pool that survives dead workers.

Why
---
``multiprocessing.Pool`` silently replaces a worker that dies (e.g. killed by
the out-of-memory killer while walking a large CMF) but **loses the task it was
running**, so ``imap`` / ``AsyncResult.get()`` waits forever — a hang with no
error.  This pool is built on :class:`concurrent.futures.ProcessPoolExecutor`,
which *notices* a dead worker (``BrokenProcessPool``), and recovers:

1. **Restart with fewer workers.**  The executor is rebuilt with half the
   workers (never below 1) — if memory pressure killed the worker, fewer
   concurrent tasks usually fit — and every unfinished task is resubmitted, in
   submission order.  Nothing is lost.
2. **Isolate a poison task.**  Each death marks the tasks that were running as
   suspects — only those: a worker leaves a start marker (a file named after the
   task) while it runs a task, so tasks that were merely queued are not blamed.
   The marker stays until the pool has the result (pickling it is covered).
   A death outside that window (while arguments are unpickled, in the
   initializer, or with no marker written) leaves no marker:
   then every task the executor held (at most ``workers + 1``) is a suspect, so a
   task that kills its worker there is still isolated.  A task suspected twice is run **alone** in a fresh single-worker
   process; if it kills that worker too, it is reported through the caller's
   ``on_death`` hook (e.g. a ``TaskError`` "worker died — probably out of
   memory") and the run continues.  Without ``on_death`` a
   :class:`WorkerDeathError` is raised instead of hanging.
3. **Bounded memory.**  ``imap`` / ``imap_unordered`` keep at most
   ``window × workers`` tasks in flight (``Pool.imap`` queues *every* task up
   front), and ``max_tasks_per_child`` can recycle long-lived workers.
4. **A small executor queue.**  The executor is given at most ``workers + 1``
   tasks at a time; the rest wait in the pool's own queue and are handed over
   whenever the owner waits (``get``, ``ready``, ``imap``).  A task the executor
   holds cannot be taken back (it is marked running once it is in its call
   queue), so a shrink or a worker death concerns at most ``workers + 1`` tasks,
   however many ``apply_async`` queued.  A background thread refills the
   executor as tasks finish (also while the owner does serial work), except under
   ``fork``.

Every recovery is logged as a warning naming the worker count and the task.

The API mirrors the subset of ``multiprocessing.Pool`` the pipeline uses
(``imap``, ``imap_unordered``, ``apply_async(...).get()/.ready()``, ``close``,
``join``, ``terminate``, ``_processes``), so call sites need no other change.
Randomness rules are unchanged (tasks must be deterministic functions of their
arguments — see :mod:`dreamer.utils.rand`).
"""

from __future__ import annotations

import heapq
import os
import sys
import threading
import time
import weakref
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from concurrent.futures import wait as wait_futures
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Callable, Deque, Dict, Iterable, Iterator, List, Optional


#: Set in a worker whose initializer raised (see ``_guarded_init``).
_INIT_ERROR: Optional[str] = None


class WorkerInitError(RuntimeError):
    """The pool's worker initializer raised — a code/config bug, not a lost worker."""


def _guarded_init(initializer, initargs, monitor_dir=None):
    """Run the real initializer; on failure keep the worker alive and remember why.

    ``ProcessPoolExecutor`` reports a failed initializer exactly like a killed
    worker (``BrokenProcessPool``), which would be mistaken for out-of-memory
    and retried.  Instead the first task in this worker raises
    :class:`WorkerInitError` with the original traceback.

    With a run monitor active in the parent, ``monitor_dir`` is its run
    directory: the worker writes its own event file there.

    :param initializer: The pool's real initializer (or None).
    :param initargs: Its arguments.
    :param monitor_dir: Optional run directory of the parent's monitor.
    """
    global _INIT_ERROR
    if monitor_dir:
        try:
            from dreamer.utils.monitoring import init_worker
            init_worker(monitor_dir)
        except Exception:      # monitoring must never stop a worker
            pass
    if initializer is None:
        return
    try:
        initializer(*initargs)
    except BaseException:
        import traceback
        _INIT_ERROR = traceback.format_exc()


#: Suffix of a start marker whose task returned and whose result the pool has not collected yet.
_DONE = ".done"


def _measured_call(fn, args, mark=None):
    """Run ``fn(*args)`` in a worker; return ``(value, peak RSS in MB, seconds)``.

    The peak (``ru_maxrss``: KB on Linux, bytes on macOS) is what sizing
    decisions need — a walk's memory is mostly released after the task, so the
    worker's *current* RSS would hide it.

    While the task runs, the file *mark* exists (created at the start); when the
    task returns or raises it is renamed to ``<mark>.done``, which the pool removes
    once it has the result (``ResilientPool._resolve``), so the window also covers
    pickling and sending the result back.  The marker holds the worker's pid.  After a worker death the files left over
    name the tasks that were really running on the broken executor
    (``ResilientPool._recover``).  A marker that cannot be written (ENOSPC, EMFILE)
    does not fail the task; the fourth item of the result says so.

    :param fn: The task function.
    :param args: Its arguments.
    :param mark: Start-marker path, or ``None``.
    :raises WorkerInitError: When this worker's initializer failed.
    :return: ``(fn(*args), peak RSS of the worker in MB, run time in seconds, marked)``; *marked* is whether the
        marker was written (``None`` without one).
    """
    import resource
    import sys as _sys
    if _INIT_ERROR is not None:
        raise WorkerInitError(f"worker initializer failed:\n{_INIT_ERROR}")
    marked = None
    if mark:
        try:
            with open(mark, "w") as f:
                f.write(str(os.getpid()))       # which worker ran it (see ResilientPool._take_markers)
            marked = True
        except OSError:
            mark = None
            marked = False
    started = time.perf_counter()
    try:
        value = fn(*args)
    finally:
        if mark:
            try:
                os.replace(mark, mark + _DONE)
            except OSError:
                try:
                    os.unlink(mark)
                except OSError:
                    pass
    seconds = time.perf_counter() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / (2**20 if _sys.platform == "darwin" else 1024)
    return value, peak_mb, seconds, marked


def _retire_worker() -> int:
    """
    Executor task that ends the worker which runs it, right after its reply (see :func:`_worker_loop`).
    :return: The worker's pid.
    """
    return os.getpid()


def _worker_loop(call_queue, result_queue, initializer, initargs, max_tasks=None):
    """
    ``concurrent.futures.process._process_worker`` (CPython 3.11+), plus: a :func:`_retire_worker` task makes the
    worker exit after replying, exactly like a worker that reached ``max_tasks_per_child`` (the executor removes it
    cleanly and starts a replacement only below its worker limit).  Lets a pool give back single workers without
    replacing its executor (:meth:`ResilientPool._return_borrowed`).
    :param call_queue: The executor's call queue.
    :param result_queue: The executor's result queue.
    :param initializer: Worker initializer, or ``None``.
    :param initargs: Its arguments.
    :param max_tasks: Tasks before the worker exits (``None`` = never).
    """
    from concurrent.futures import process as cfp
    if initializer is not None:
        try:
            initializer(*initargs)
        except BaseException:
            cfp._base.LOGGER.critical("Exception in initializer:", exc_info=True)
            return
    num_tasks = 0
    exit_pid = None
    while True:
        call_item = call_queue.get(block=True)
        if call_item is None:
            result_queue.put(os.getpid())
            return
        if call_item.fn is _retire_worker:
            exit_pid = os.getpid()
        elif max_tasks is not None:
            num_tasks += 1
            if num_tasks >= max_tasks:
                exit_pid = os.getpid()
        try:
            r = call_item.fn(*call_item.args, **call_item.kwargs)
        except BaseException as e:
            exc = cfp._ExceptionWithTraceback(e, e.__traceback__)
            cfp._sendback_result(result_queue, call_item.work_id, exception=exc, exit_pid=exit_pid)
        else:
            cfp._sendback_result(result_queue, call_item.work_id, result=r, exit_pid=exit_pid)
            del r
        del call_item
        if exit_pid is not None:
            return


#: CPython versions whose ``_process_worker`` :func:`_worker_loop` was compared with, ``[low, high)``: 3.11 and
#: 3.12 (3.12.15 is the rama env and Zeus).  3.14 restructured the module; widen only after comparing the loop.
_RETIRE_VERSIONS = ((3, 11), (3, 13))


def _retire_supported(version=None) -> bool:
    """
    :param version: A ``sys.version_info``-like tuple (default: this interpreter's).
    :return: Whether :func:`_worker_loop` may stand in for this Python's worker loop: a compared CPython version
        (:data:`_RETIRE_VERSIONS`) whose executor internals have the expected names.  Otherwise borrowed workers are
        not retired one by one (no idle give-back; cores go back on close, shrink or death).
    """
    import inspect
    from concurrent.futures import process as cfp
    v = tuple(sys.version_info[:2] if version is None else tuple(version)[:2])
    if not (_RETIRE_VERSIONS[0] <= v < _RETIRE_VERSIONS[1]):
        return False
    try:
        return (hasattr(cfp, "_ExceptionWithTraceback") and hasattr(cfp, "_base")
                and "exit_pid" in inspect.signature(cfp._sendback_result).parameters
                and "max_tasks_per_child" in inspect.signature(ProcessPoolExecutor.__init__).parameters
                and callable(getattr(ProcessPoolExecutor, "_spawn_process", None)))
    except (AttributeError, TypeError, ValueError):
        return False


_RETIRE_SUPPORTED = _retire_supported()


class _RetiringExecutor(ProcessPoolExecutor):
    """``ProcessPoolExecutor`` whose workers run :func:`_worker_loop` (they can be retired one by one)."""

    def _spawn_process(self):
        """Start one worker process running :func:`_worker_loop` (CPython's ``_spawn_process`` otherwise)."""
        p = self._mp_context.Process(
            target=_worker_loop,
            args=(self._call_queue, self._result_queue, self._initializer, self._initargs,
                  self._max_tasks_per_child))
        p.start()
        self._processes[p.pid] = p


def _process_gone(p) -> bool:
    """
    :param p: A ``multiprocessing`` process object.
    :return: Whether it has exited (a not-yet-reaped zombie counts as exited).
    """
    try:
        if p.exitcode is not None:
            return True
    except ValueError:                   # process object closed: it was joined
        return True
    return _pid_gone(p.pid)


def _pid_gone(pid: int) -> bool:
    """
    :param pid: A process id.
    :return: Whether no live process has it (gone, or a zombie).
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    try:
        import psutil
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except ImportError:
        return False
    except Exception:                    # vanished meanwhile
        return True


def await_exit(procs, timeout: float = 5.0, kill_after: float = 5.0) -> List[int]:
    """
    Wait until *procs* have exited; SIGKILL those still alive after *timeout* seconds and wait *kill_after* more.
    :param procs: ``multiprocessing`` process objects.
    :param timeout: Seconds to wait before killing.
    :param kill_after: Seconds to wait after killing.
    :return: Pids that had to be killed.
    """
    procs = list(procs)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not all(_process_gone(p) for p in procs):
        time.sleep(0.02)
    killed = []
    for p in procs:
        if not _process_gone(p):
            try:
                p.kill()
                killed.append(p.pid)
            except Exception:
                pass
    deadline = time.monotonic() + kill_after
    while killed and time.monotonic() < deadline and not all(_process_gone(p) for p in procs):
        time.sleep(0.02)
    return killed


def _died_by_itself(procs, killed) -> set:
    """
    :param procs: The broken executor's worker processes (all exited).
    :param killed: Pids :func:`await_exit` had to SIGKILL.
    :return: Pids of the workers that did not end by the executor's SIGTERM nor by our SIGKILL (OOM-killed,
        crashed, exited) — unknown exit codes count as such.
    """
    import signal
    out = set()
    for p in procs:
        try:
            code = p.exitcode
        except ValueError:               # closed: unknown
            code = None
        if p.pid not in killed and code != -signal.SIGTERM:
            out.add(p.pid)
    return out


def _finished(future) -> bool:
    """
    :param future: An executor future.
    :return: Whether it holds the task's own outcome (a result or the task's exception; not a lost worker).
    """
    return (future.done() and not future.cancelled()
            and not isinstance(future.exception(), BrokenProcessPool))


class WorkerDeathError(RuntimeError):
    """A task kept killing its worker process (likely out of memory)."""


_DEATH_MESSAGE = (
    "worker process died while computing this task, also when run alone "
    "(most likely out of memory)"
)


class _Task:
    """One submitted call and its current executor future."""

    __slots__ = ("fn", "args", "future", "suspicions", "result", "done", "seq", "gen")

    def __init__(self, fn: Callable, args: tuple, seq: int):
        """
        :param fn: The task function.
        :param args: Its arguments.
        :param seq: Submission number (orders resubmission after a recovery).
        """
        self.fn = fn
        self.args = args
        self.future = None
        self.suspicions = 0
        self.result = None
        self.done = False
        self.seq = seq
        self.gen = -1                    # executor generation the current future belongs to


def _remove_tree(path: str) -> None:
    """
    Remove a directory tree, ignoring errors (the marker directory's finalizer).
    :param path: The directory.
    """
    import shutil
    shutil.rmtree(path, ignore_errors=True)


class ResilientResult:
    """``AsyncResult``-like handle returned by :meth:`ResilientPool.apply_async`."""

    def __init__(self, pool: "ResilientPool", task: _Task):
        """
        :param pool: The pool that resolves the task.
        :param task: The submitted task.
        """
        self._pool = pool
        self._task = task

    def ready(self) -> bool:
        """``True`` once the result is available (never blocks; hands queued tasks to the executor)."""
        t = self._task
        if t.done:
            return True
        self._pool._poll()
        return t.done or (t.future is not None and t.future.done())

    def get(self, timeout: Optional[float] = None):
        """
        Wait for and return the result, recovering from dead workers.
        :param timeout: Seconds to wait per attempt (None = no limit); on expiry the executor's ``TimeoutError``
            propagates.
        :return: The task's result (or ``on_death``'s result for a task that kept killing its worker).
        """
        return self._pool._resolve(self._task, timeout)

    def discard(self) -> None:
        """
        Give the result up (speculation the caller will never claim): the pool drops the task and its result, and a
        task not started yet never runs; one already running finishes in its worker and its result is dropped.
        Idempotent; do not call :meth:`get` afterwards.
        """
        self._pool._discard(self._task)


class ResilientPool:
    """
    Process pool with dead-worker recovery and memory-adaptive size (see module docstring).
    Registers itself with the run monitor and logs ``pool_*`` / ``worker_died`` / ``task_*`` events.
    """

    def __init__(
        self,
        processes: int,
        initializer: Optional[Callable] = None,
        initargs: tuple = (),
        *,
        on_death: Optional[Callable[[Callable, tuple], Any]] = None,
        max_tasks_per_child: Optional[int] = None,
        window: int = 2,
        name: str = "pool",
        elastic: bool = False,
    ):
        """
        Start the pool. The worker count is *processes* capped by memory (``memory_worker_cap``); a memory-aware
        pool that can grow starts with at most ``system.POOL_SLOW_START`` workers and grows later.
        :param processes: Requested worker count (the cores; >= 1).
        :param initializer: Optional per-worker initializer.
        :param initargs: Arguments for *initializer*.
        :param on_death: Optional ``f(fn, args) -> result`` producing the result of a
            task that kills its worker even when run alone.  ``None`` raises
            :class:`WorkerDeathError`.
        :param max_tasks_per_child: Recycle each worker after this many tasks
            (``None`` = never; ignored with the ``fork`` start method).  Bounds slow memory growth of long-lived
            workers at the cost of re-spawning (a ``dreamer`` import per new worker).
        :param window: In-flight bound of ``imap`` / ``imap_unordered`` per worker.
        :param name: Label used in the recovery warnings and monitor events.
        :param elastic: Borrow spare cores of the run (:mod:`dreamer.utils.elastic_cores`) when more tasks are queued
            than there are workers; only when this process installed an elastic client (a shard process of an
            elastic concurrent run), otherwise ignored.
        """
        from dreamer.configs import config
        from dreamer.utils.memory_budget import memory_worker_cap
        from dreamer.utils.mp_context import start_method
        from dreamer.utils import elastic_cores
        self._requested = max(1, int(processes))
        self._elastic = elastic_cores.installed() if elastic else None
        #: Cores borrowed from the run's spare budget and not given back (workers beyond ``requested``).
        self.borrowed = 0
        self.borrows = 0
        #: Cores borrowed over the pool's life (kept grants, summed; reported by ``pool_closed``).
        self.borrowed_total = 0
        self._close_logged = False
        self._last_borrow = 0.0
        self._no_borrow_until = 0.0
        self._processes = memory_worker_cap(self._requested)
        # Slow start (memory-aware pools that can grow): measure real per-task
        # peaks with a few workers first, then grow to every core that fits.
        slow = int(getattr(config.system, "POOL_SLOW_START", 0) or 0)
        if (
            slow > 0
            and getattr(config.system, "MEMORY_AWARE_WORKERS", True)
            and start_method() != "fork"
            and self._processes > slow
        ):
            self._processes = slow
        self.peak_worker_mb = 0.0
        self.completed = 0
        self.task_seconds = 0.0       # run time of all finished tasks (worker side)
        self.longest_s = 0.0
        self._slow_count = 0
        self._slow_event_at = 0.0
        self._initializer = initializer
        self._initargs = initargs
        self._on_death = on_death
        self._max_tasks = max_tasks_per_child if max_tasks_per_child else None
        self._window = max(1, int(window))
        self._name = name
        self._seq = 0
        self._outstanding: Dict[int, _Task] = {}
        self._closed = False
        self.deaths = 0
        self.shrinks = 0
        self.grows = 0
        self._last_resize = 0.0
        self._completed_since_resize = 0
        self._submitted_since_check = 0
        #: Reentrant lock over the pool's state: the owner thread and the background thread.
        self._lock = threading.RLock()
        self._heap: List[tuple] = []          # (seq, task): submitted, not yet handed to the executor
        self._in_exec: Dict[int, _Task] = {}  # handed to the current executor and not finished
        self._gen = 0                         # executor generation (bumped when the executor is replaced)
        self._dirty = True                    # an executor future finished since the last prune
        self._broken_seen = False
        self._pumping = False
        self._retiring: List[Any] = []        # futures of _retire_worker tasks (borrowed workers leaving)
        self._low_since: Optional[float] = None
        self._mark_dir = self._make_mark_dir()
        # Remove the marker directory also when the pool is never closed (garbage collection, interpreter exit).
        self._mark_cleanup = (weakref.finalize(self, _remove_tree, self._mark_dir) if self._mark_dir else None)
        self.marker_failures = 0                     # tasks whose start marker could not be written
        self._reporter = elastic_cores.installed()   # a shard process of an elastic run: report worker pids
        self._reported: frozenset = frozenset()
        self._solo: Optional[ProcessPoolExecutor] = None      # the executor of a task run alone (_run_isolated)
        self._retire_ctimes: Dict[int, Optional[float]] = {}  # pid -> start time of the workers when retiring began
        self._wake = threading.Event()               # set when an executor future finishes (background refill)
        self._bg_stop: Optional[threading.Event] = None
        self._executor = self._new_executor(self._processes)
        if self._executor._mp_context.get_start_method() != "fork":
            self._start_background()
        from dreamer.utils import monitoring
        from dreamer.utils.logger import Logger
        self._monitor_handle = monitoring.register_pool(self)
        Logger.event(
            "pool_created",
            f"[{self._name}] {self._processes} worker(s) (requested {self._requested})",
            Logger.Levels.debug if self._processes <= 1 else Logger.Levels.info,
            pool=self._name, workers=self._processes, requested=self._requested,
        )

    def monitor_info(self) -> dict:
        """
        State for the run monitor (read from the monitor thread; plain reads only).
        :return: Name, worker counts, in-flight / completed tasks, deaths, resizes, peak memory, timings, pids.
        """
        procs = getattr(self._executor, "_processes", None) or {}
        return {
            "name": self._name, "workers": self._processes, "requested": self._requested,
            "in_flight": self.in_flight(),
            "completed": self.completed, "deaths": self.deaths, "shrinks": self.shrinks,
            "grows": self.grows, "borrowed": self.borrowed, "peak_mb": round(self.peak_worker_mb, 1),
            "task_seconds": round(self.task_seconds, 1), "longest_s": round(self.longest_s, 1),
            "pids": list(procs), "closed": self._closed,
        }

    def _note_duration(self, task: "_Task", seconds: float) -> None:
        """
        Account a finished task's run time; a task of at least ``monitor.SLOW_TASK_SECONDS`` leaves a ``slow_task``
        event (at most one per minute per pool — the count in between rides on the next one).
        :param task: The finished task.
        :param seconds: Its run time in the worker.
        """
        self.task_seconds += seconds
        self.longest_s = max(self.longest_s, seconds)
        from dreamer.configs import config
        limit = float(getattr(config.monitor, "SLOW_TASK_SECONDS", 0) or 0)
        if limit <= 0 or seconds < limit:
            return
        self._slow_count += 1
        now = time.time()
        if now - self._slow_event_at < 60:
            return
        self._slow_event_at = now
        from dreamer.utils import monitoring
        monitoring.event(
            "slow_task",
            f"[{self._name}] task {task.seq} ran {seconds:.0f}s "
            f"({self._slow_count} task(s) over {limit:.0f}s so far)",
            "WARNING", pool=self._name, task=task.seq, seconds=seconds,
            fn=getattr(task.fn, "__name__", str(task.fn)), slow_total=self._slow_count,
            mean_s=self.task_seconds / max(1, self.completed),
        )

    @staticmethod
    def _make_mark_dir() -> Optional[str]:
        """
        Directory for the workers' start markers (see :func:`_measured_call`).
        :return: Its path, or ``None`` when it cannot be created (then every unfinished task is a suspect).
        """
        import tempfile
        try:
            return tempfile.mkdtemp(prefix="rd-pool-")
        except OSError:
            return None

    def _queued(self) -> int:
        """
        Tasks not finished (pool queue + executor), O(1) — the backlog used by borrowing and the idle return.
        :return: Their number.
        """
        return len(self._heap) + len(self._in_exec)

    def in_flight(self) -> int:
        """
        Tasks submitted and not yet finished (running or queued), also discarded tasks still running: they hold a
        worker until they finish (see :meth:`_discard`).
        :return: Their number.
        """
        live = sum(
            1 for t in list(self._outstanding.values())
            if not t.done and not (t.future is not None and t.future.done())
        )
        return live + sum(
            1 for seq, t in list(self._in_exec.items())
            if seq not in self._outstanding and t.future is not None and not t.future.done()
        )

    def idle_slots(self) -> int:
        """
        Workers that would start a newly submitted task right away.
        :return: Current worker limit minus tasks in flight (never negative).
        """
        return max(0, self._processes - self.in_flight())

    # ------------------------------------------------------------------
    # Executor management
    # ------------------------------------------------------------------

    #: Minimum seconds between two memory-driven resizes.
    _GROW_INTERVAL = 10.0

    def _new_executor(self, workers: int) -> ProcessPoolExecutor:
        """
        Build the underlying executor with the guarded initializer (and the monitor directory).
        :param workers: Worker limit to start with.
        :return: The executor (its call queue sized for the requested count, so the limit can grow in place).
        """
        from dreamer.utils.mp_context import pool_context
        from dreamer.utils.monitoring import worker_run_dir
        kwargs = dict(
            max_workers=workers,
            mp_context=pool_context(),
            initializer=_guarded_init,
            initargs=(self._initializer, tuple(self._initargs or ()), worker_run_dir()),
        )
        can_grow = kwargs["mp_context"].get_start_method() != "fork"
        if self._max_tasks and can_grow:
            kwargs["max_tasks_per_child"] = self._max_tasks
        if not can_grow:
            return ProcessPoolExecutor(**kwargs)
        # ProcessPoolExecutor sizes its call queue once, at construction (max_workers + 1). The limit is later raised
        # in place (_check_memory), so a queue sized for the start-up count would feed one task fewer than the grown
        # pool has workers. Size it for the ceiling, then lower the limit; processes still start lazily.  The pool
        # itself never hands the executor more than ``workers + 1`` tasks (_pump), so the larger queue holds no more.
        kwargs["max_workers"] = max(workers, self._ceiling())
        cls = _RetiringExecutor if self._elastic is not None and _RETIRE_SUPPORTED else ProcessPoolExecutor
        ex = cls(**kwargs)
        ex._max_workers = workers
        return ex

    def _ceiling(self) -> int:
        """
        Most workers this pool may ever have: its requested count plus what an elastic client could lend.
        :return: The count.
        """
        return self._requested + (self._elastic.max_extra if self._elastic is not None else 0)

    def _submit(self, task: _Task) -> None:
        """
        Hand *task* to the executor, top up the worker processes, and check memory every
        ``max(4, 2 x workers)`` submissions.
        :param task: The task.
        :raises BrokenProcessPool: When the executor is broken (the task is not handed over).
        """
        mark = os.path.join(self._mark_dir, str(task.seq)) if self._mark_dir else None
        future = self._executor.submit(_measured_call, task.fn, task.args, mark)
        future.add_done_callback(self._note_done)
        task.future = future
        task.gen = self._gen
        self._in_exec[task.seq] = task
        self._ensure_workers()
        self._report_workers()
        self._submitted_since_check += 1
        if self._submitted_since_check >= max(4, 2 * self._processes):
            self._submitted_since_check = 0
            self._check_memory()

    def _note_done(self, _future) -> None:
        """Executor callback (its manager thread): a future finished, so the next pump prunes, and the background
        thread refills the executor."""
        self._dirty = True
        self._wake.set()

    def _prune(self) -> None:
        """Drop finished tasks from the executor's set (only after a future finished); notice a broken executor."""
        if not self._dirty:
            return
        self._dirty = False
        for seq, t in list(self._in_exec.items()):
            f = t.future
            if f is None or f.done():
                del self._in_exec[seq]
                if f is not None and not f.cancelled() and isinstance(f.exception(), BrokenProcessPool):
                    self._broken_seen = True

    def _executor_broken(self) -> bool:
        """
        :return: Whether the current executor lost a worker (its futures failed with ``BrokenProcessPool``).
        """
        return self._broken_seen or bool(getattr(self._executor, "_broken", False))

    def _pump(self, borrow: bool = False) -> None:
        """Hand queued tasks to the executor, up to ``workers + 1`` unfinished there (call with the lock held).

        Also completes the return of retired workers' cores, notes the backlog for the idle return, and — at a
        wait point (*borrow*) — lets an elastic pool borrow for its backlog.  Does nothing while the executor is
        broken: the next ``get`` recovers.
        :param borrow: Whether the owner is about to wait (``get``, ``ready``): borrowing is decided there, when a
            burst of ``apply_async`` is over, so the first grant sees the whole backlog.
        """
        if self._pumping:
            return
        self._pumping = True
        try:
            self._prune()
            if self._retiring:
                self._advance_retire()
            if self._queued() > self._requested:
                self._low_since = None
            if self._executor_broken():
                return
            if borrow and self._elastic is not None:
                self._maybe_borrow()
            while self._heap and len(self._in_exec) < self._processes + 1:
                _seq, t = heapq.heappop(self._heap)
                try:
                    self._submit(t)
                except (BrokenProcessPool, RuntimeError) as exc:   # broken, or shut down: keep the task queued
                    t.future = None
                    self._in_exec.pop(t.seq, None)
                    heapq.heappush(self._heap, (t.seq, t))
                    if isinstance(exc, BrokenProcessPool):
                        self._broken_seen = True
                    return
            self._report_workers()           # e.g. a replacement for a recycled worker (max_tasks_per_child)
        finally:
            self._pumping = False

    def _poll(self) -> None:
        """A wait point that does not wait (``ready``): pump, borrow if due, and recover a broken executor as ``get``
        does — a task in the pool's own queue has no future that could tell the caller of the death, so without the
        recovery a caller that waits through ``ready()`` alone would wait for ever (review 2026-12-24, N1).  A
        recovery may run a twice-suspected task alone, which blocks until it ends."""
        with self._lock:
            if self._closed and not self._heap:
                return
            self._pump(borrow=not self._closed)
            if self._executor_broken() and self._outstanding:
                self._recover()
                self._pump(borrow=False)

    def _report_workers(self) -> None:
        """In a shard process of an elastic run, tell the run's scheduler this pool's worker pids (on change), so it
        can wait for them (and kill stragglers) when the shard process dies before it reuses the cores."""
        if self._reporter is None:
            return
        pids = frozenset(getattr(self._executor, "_processes", None) or {})
        if self._solo is not None:
            pids |= frozenset(getattr(self._solo, "_processes", None) or {})
        if pids == self._reported:
            return
        self._reported = pids
        self._reporter.note_workers(id(self), pids)

    def _ensure_workers(self) -> None:
        """Start the worker processes the executor should have but did not start.

        ``ProcessPoolExecutor`` starts a worker on ``submit`` (and replaces a
        recycled one, ``max_tasks_per_child``) only when its *idle-worker
        semaphore* is empty.  That semaphore gains one token per completed task
        and loses one only when a submit finds it non-empty, so tokens pile up
        while the pool runs below its limit (slow start).  After the limit is
        raised in place (:meth:`_check_memory`), or after a worker exits by
        recycling, every submit consumes a stale token, believes a worker is
        idle, and starts nothing: measured 2026-10-15, an 18-worker eval pool
        ran on 2 (look-ahead) or 11 processes for a whole search.

        This tops the executor up to ``min(max_workers, outstanding tasks)``
        processes — never more processes than there is work for, so start-up
        stays lazy.  Only with ``spawn`` / ``forkserver`` (``fork`` must not
        start processes once the executor's thread runs).
        """
        ex = self._executor
        if not getattr(ex, "_safe_to_dynamically_spawn_children", False):
            return
        procs = getattr(ex, "_processes", None)
        spawn = getattr(ex, "_spawn_process", None)
        lock = getattr(ex, "_shutdown_lock", None)
        if procs is None or spawn is None or lock is None:
            return                       # unknown executor internals: keep its behaviour
        want = min(int(ex._max_workers), len(self._outstanding))
        if len(procs) >= want:
            return
        with lock:
            if getattr(ex, "_shutdown_thread", False) or getattr(ex, "_broken", False):
                return
            while len(procs) < want:
                spawn()
        wakeup = getattr(ex, "_executor_manager_thread_wakeup", None)
        if wakeup is not None:           # let the manager thread watch the new workers
            wakeup.wakeup()

    def _borrowed_mb(self) -> float:
        """
        Memory that came with the borrowed cores.
        :return: Megabytes (0 without borrowing).
        """
        return self.borrowed * self._elastic.mb_per_core if self._elastic is not None else 0.0

    #: Seconds after a shrink or worker death during which the pool does not borrow.
    _BORROW_COOLDOWN = 10.0

    def _maybe_borrow(self) -> None:
        """Borrow spare cores of the run when more tasks are queued than there are workers (elastic pools only).

        Called where the owner waits (``get`` / ``ready``), so after a burst of ``apply_async`` the first request
        covers the whole backlog (the budget grants up to its fair share at once).
        Asks the run's budget (:mod:`dreamer.utils.elastic_cores`) for up to the backlog (tasks in flight beyond
        the worker limit), at most once per ``system.POOL_BORROW_INTERVAL_S``, only when the pool already runs
        every worker it has (its own share plus what it borrowed: memory-driven growth comes first) and not within
        :attr:`_BORROW_COOLDOWN` seconds of a shrink or worker death.  Memory-aware pools keep only the granted
        workers that fit — each granted core brings ``mb_per_core`` of memory, a worker needs the largest measured
        peak x 1.25 (or ``per_worker_mb()`` before any task finished), and live workers keep room to climb back to
        it — and give the rest back at once.  The worker limit is raised in place, as in :meth:`_check_memory`.
        """
        ex = self._executor
        if self._closed or not getattr(ex, "_safe_to_dynamically_spawn_children", False):
            return
        now = time.time()
        from dreamer.configs import config
        interval = float(getattr(config.system, "POOL_BORROW_INTERVAL_S", 2.0) or 0.0)
        if now < self._no_borrow_until or now - self._last_borrow < interval:
            return
        if (self._retiring or self._processes < self._requested + self.borrowed
                or self._processes >= self._ceiling()):
            return
        backlog = self._queued() - self._processes
        pids = list(getattr(ex, "_processes", {}) or {})
        if backlog <= 0 or len(pids) < self._processes:
            return
        self._last_borrow = now
        got = self._elastic.borrow(min(backlog, self._ceiling() - self._processes))
        if got <= 0:
            return
        keep = got
        if getattr(config.system, "MEMORY_AWARE_WORKERS", True):
            from dreamer.utils.memory_budget import available_memory_mb, per_worker_mb, rss_mb
            reserve = float(getattr(config.system, "MEMORY_RESERVE_MB", 1024))
            current = [rss_mb([p]) for p in pids]
            peak = max([self.peak_worker_mb] + current)
            each = peak * 1.25 if self.peak_worker_mb > 0 else max(per_worker_mb(), peak * 1.25)
            committed = sum(max(0.0, each - r) for r in current)
            avail = available_memory_mb() + (self.borrowed + got) * self._elastic.mb_per_core
            keep = max(0, min(got, int((avail - reserve - committed) // each))) if each > 0 else got
        if keep < got:
            self._elastic.give_back(got - keep)
        if keep <= 0:
            return
        self.borrowed += keep
        self.borrowed_total += keep
        self.borrows += 1
        self._processes += keep
        ex._max_workers = self._processes
        self._ensure_workers()
        self._report_workers()
        from dreamer.utils.logger import Logger
        Logger.event(
            "pool_borrow",
            f"[{self._name}] {backlog} queued task(s) beyond its workers: borrowed {keep} spare core(s) of "
            f"finished shards; now {self._processes} worker(s) ({self.borrowed} borrowed)",
            Logger.Levels.info,
            pool=self._name, workers=self._processes, borrowed=self.borrowed, granted=got, kept=keep,
        )

    def _give_back_all(self) -> None:
        """Give every borrowed core back to the run's budget (pool closing, shrinking or recovering) — call it only
        once the workers that used them are gone."""
        if self._elastic is None:
            return
        self._no_borrow_until = time.time() + self._BORROW_COOLDOWN
        self._retiring = []
        if self.borrowed:
            self._elastic.give_back(self.borrowed)
            self.borrowed = 0

    #: Most seconds between two background ticks (worker-pid reports, idle give-back) when no task finishes.
    _BACKGROUND_TICK_S = 0.25

    def _start_background(self) -> None:
        """Start the pool's daemon thread (not under ``fork``, where a thread would be one more across ``fork`` and
        borrowing is impossible).  It wakes when an executor future finishes (or every ``_BACKGROUND_TICK_S``) and,
        holding the lock (:meth:`_background_tick`):

        * refills the executor from the pool's own queue, so ``workers`` tasks keep running while the owner does
          serial work between results (review 2026-12-24, N4) — the same hand-over as at the owner's wait points, in
          submission order, so results and their order do not change;
        * reports worker pids that changed (e.g. a replacement for a recycled worker; N3);
        * returns borrowed cores of an idle elastic pool (:meth:`_idle_tick`).

        It holds only a weak reference, so it ends with the pool.
        """
        ref = weakref.ref(self)
        stop = self._bg_stop = threading.Event()
        wake = self._wake

        def run() -> None:
            """Tick on every finished future, at least every ``_BACKGROUND_TICK_S`` (a quarter of
            ``POOL_BORROW_IDLE_S`` when smaller, >= 0.05 s)."""
            from dreamer.configs import config
            while True:
                idle = float(getattr(config.system, "POOL_BORROW_IDLE_S", 10.0) or 0.0)
                tick = min(self_tick, max(0.05, idle / 4)) if idle > 0 else self_tick
                wake.wait(tick)
                wake.clear()
                if stop.is_set():
                    return
                pool = ref()
                if pool is None:
                    return
                if pool._lock.acquire(timeout=0.2):      # the owner may hold it (recovery): try again later
                    try:
                        pool._background_tick()
                    except Exception:            # never let the thread die on a transient error
                        pass
                    finally:
                        pool._lock.release()
                del pool

        self_tick = self._BACKGROUND_TICK_S
        threading.Thread(target=run, name=f"{self._name}-background", daemon=True).start()

    def _background_tick(self) -> None:
        """One tick of the background thread (call with the lock held): refill, report pids, idle give-back."""
        if self._closed and not self._heap:
            return
        self._pump(borrow=False)
        self._report_workers()
        if self._elastic is not None and _RETIRE_SUPPORTED:
            self._idle_tick()

    def _idle_tick(self) -> None:
        """Return the borrowed cores once at most ``requested`` tasks were unfinished for ``POOL_BORROW_IDLE_S``
        seconds (call with the lock held; also while the owner does serial work and never calls the pool)."""
        from dreamer.configs import config
        if self._closed or self._elastic is None:
            return
        self._prune()
        if self._retiring:
            self._advance_retire()
        now = time.monotonic()
        if self._queued() > self._requested:
            self._low_since = None
            return
        if self._low_since is None:
            self._low_since = now
            return
        idle = float(getattr(config.system, "POOL_BORROW_IDLE_S", 10.0) or 0.0)
        if (idle <= 0 or self._retiring or self.borrowed <= 0 or now - self._low_since < idle
                or self._executor_broken()):
            return
        self._return_borrowed()

    def _return_borrowed(self) -> None:
        """Lower the worker limit by the borrowed cores and retire that many workers after their current task
        (one :func:`_retire_worker` task each); a core whose worker never started goes back at once, the others
        when their worker has exited (:meth:`_advance_retire`)."""
        from dreamer.configs import config
        idle = getattr(config.system, "POOL_BORROW_IDLE_S", 10.0)
        ex = self._executor
        n = self.borrowed
        target = max(1, self._processes - n)
        lock = getattr(ex, "_shutdown_lock", None)
        if lock is None or getattr(ex, "_processes", None) is None:
            return
        with lock:                       # no worker is started between reading the count and lowering the limit
            ex._max_workers = target
            live = len(ex._processes)
            pids = list(ex._processes)
        from dreamer.utils.elastic_cores import _create_time
        self._retire_ctimes = {pid: _create_time(pid) for pid in pids}   # tells a retired worker from a reused pid
        self._processes = target
        retire = max(0, min(n, live - target))
        futures = []
        for _ in range(retire):
            try:
                futures.append(ex.submit(_retire_worker))
            except Exception:            # broken: the recovery gives every core back
                break
        self._retiring = futures
        back = n - retire
        if back > 0:
            self._elastic.give_back(back)
            self.borrowed -= back
        from dreamer.utils.logger import Logger
        Logger.event(
            "pool_return",
            f"[{self._name}] no backlog for {idle} s: "
            f"returning {n} borrowed core(s) ({retire} worker(s) exit after their current task)",
            Logger.Levels.info, pool=self._name, workers=self._processes, returned=n, retiring=retire,
        )
        if self._retiring:
            self._advance_retire()

    def _advance_retire(self) -> None:
        """Give back the core of every retired worker that has exited (a retire task that failed — broken executor
        — is dropped: the recovery gives back everything).

        A worker has exited when the executor no longer lists it **and** that very process is gone: CPython's
        manager thread pops the worker *before* it joins it, so the pid alone can still name a worker that is
        exiting.  The start time recorded when retiring began tells that worker from a later process that reused
        its pid (:func:`~dreamer.utils.elastic_cores.worker_alive`), so a reused pid never keeps a core.
        """
        from dreamer.utils.elastic_cores import worker_alive
        ex = self._executor
        keep = []
        for f in self._retiring:
            if not f.done():
                keep.append(f)
                continue
            if f.cancelled() or f.exception() is not None:
                continue
            pid = f.result()
            if pid in (getattr(ex, "_processes", None) or {}) or worker_alive(pid, self._retire_ctimes.get(pid)):
                keep.append(f)           # replied, not yet exited
                continue
            if self.borrowed > 0:
                self._elastic.give_back(1)
                self.borrowed -= 1
        self._retiring = keep
        if not keep:
            self._report_workers()

    def _check_memory(self) -> None:
        """Adapt the worker count to memory, in both directions, without overlap.

        Called every few submissions.

        * **Shrink** (half) when available memory fell below the reserve: the
          waiting tasks are taken back, the running ones are **drained** (the old
          executor finishes them and its workers exit) and only then a smaller
          executor starts — never more processes than before, so the shrink
          itself cannot push memory higher.
        * **Grow** toward the requested (core) count once the workers are warm
          (``2 x workers`` tasks completed since the last resize, at least one
          measured): the largest
          worker *peak* RSS any task reached (reported by the workers) x 1.25
          is the per-worker cost; if more such workers fit above the reserve —
          after setting aside what live workers need to climb back to that peak — the executor's worker limit is raised
          **in place** (new processes start on the next submissions, as many as
          there are outstanding tasks — see :meth:`_ensure_workers`; no executor
          replacement, no overlap).  Only possible where workers can be
          started dynamically (``spawn`` / ``forkserver``); with ``fork`` the
          conservative start-up cap stands.  At most one step per
          ``_GROW_INTERVAL`` seconds.
        """
        from dreamer.configs import config
        if not getattr(config.system, "MEMORY_AWARE_WORKERS", True):
            return
        import time
        from dreamer.utils.memory_budget import available_memory_mb, rss_mb
        reserve = float(getattr(config.system, "MEMORY_RESERVE_MB", 1024))
        avail = available_memory_mb() + self._borrowed_mb()
        if avail < reserve and self._processes > 1:
            self.shrinks += 1
            self._shrink_drain(max(1, self._processes // 2), reserve)
            return
        ex = self._executor
        if (
            self._processes >= self._requested + self.borrowed
            or self._retiring
            or not getattr(ex, "_safe_to_dynamically_spawn_children", False)
            or self._completed_since_resize < 2 * self._processes
            or time.time() - self._last_resize < self._GROW_INTERVAL
        ):
            return
        pids = list(getattr(ex, "_processes", {}) or {})
        if len(pids) < self._processes or self.peak_worker_mb <= 0:
            return                       # not all workers started / no measured task yet
        # Per-worker cost = the largest *peak* RSS any task reached (reported by
        # the workers), not the current RSS — walks release most memory after
        # the task, so current RSS would hide the peak and overcommit.
        current = {p: rss_mb([p]) for p in pids}
        per_worker = max(self.peak_worker_mb, max(current.values())) * 1.25
        # Live workers between peaks will climb back to it: keep that room free.
        committed = sum(max(0.0, per_worker - r) for r in current.values())
        room = int((avail - reserve - committed) // per_worker) if per_worker > 0 else 0
        if room < 1:
            return
        from dreamer.utils.logger import Logger
        self.grows += 1
        self._processes = min(self._requested + self.borrowed, self._processes + room)
        ex._max_workers = self._processes
        self._last_resize = time.time()
        self._completed_since_resize = 0
        Logger.event(
            "pool_grow",
            f"[{self._name}] warm workers measure ~{per_worker:.0f} MB each and more fit; "
            f"growing to {self._processes} worker(s)",
            Logger.Levels.info,
            pool=self._name, workers=self._processes, per_worker_mb=round(per_worker),
        )

    def _shrink_drain(self, workers: int, reserve: float) -> None:
        """
        Shrink without ever running more processes than before (see :meth:`_check_memory`): take back what the
        executor has not started, let it finish the rest (at most ``workers + 1`` tasks: the pool hands it no more,
        see :meth:`_pump`), and only once its workers — own and borrowed — have exited give the borrowed cores back
        and start a smaller executor; the waiting tasks go to it.
        :param workers: New worker count.
        :param reserve: The memory reserve (MB), for the log message.
        """
        from dreamer.utils.logger import Logger
        Logger.event(
            "pool_shrink",
            f"[{self._name}] available memory below the {reserve:.0f} MB reserve; "
            f"draining running tasks and shrinking to {workers} worker(s)",
            Logger.Levels.warning,
            pool=self._name, workers=workers, reserve_mb=reserve,
        )
        workers = min(workers, self._requested)
        for t in list(self._in_exec.values()):
            if t.future is not None and not t.future.running() and t.future.cancel():
                del self._in_exec[t.seq]
                t.future = None
                heapq.heappush(self._heap, (t.seq, t))
        old = self._executor
        procs = list((getattr(old, "_processes", None) or {}).values())
        old.shutdown(wait=True)          # running tasks complete; their futures keep the results
        await_exit(procs)
        self._take_markers()             # a worker that died in the drain left one: no blame for its requeued task
        self._give_back_all()            # only now: the workers that used the borrowed cores are gone
        self._processes = workers
        self._gen += 1
        self._in_exec = {}
        self._broken_seen = False
        self._executor = self._new_executor(workers)
        self._last_resize = time.time()
        self._completed_since_resize = 0
        self._report_workers()

    def _clear_marker(self, task: _Task) -> None:
        """
        Remove *task*'s ``.done`` marker once its result is collected (see :func:`_measured_call`).
        :param task: The task.
        """
        if self._mark_dir:
            try:
                os.unlink(os.path.join(self._mark_dir, str(task.seq) + _DONE))
            except OSError:
                pass

    def _note_marker_failure(self, task: _Task) -> None:
        """
        Count a task whose start marker could not be written (it ran normally); the first one per pool logs a
        warning: a death of such a task falls back to blaming every task the executor held.
        :param task: The task.
        """
        self.marker_failures += 1
        if self.marker_failures > 1:
            return
        from dreamer.utils.logger import Logger
        Logger.event(
            "pool_marker_failed",
            f"[{self._name}] task {task.seq} could not write its start marker in {self._mark_dir} (disk full or "
            f"too many open files?); a worker death then blames every task on the executor",
            Logger.Levels.warning, pool=self._name, task=task.seq, mark_dir=self._mark_dir,
        )

    def _take_markers(self) -> Optional[Dict[int, tuple]]:
        """
        Read and clear the start markers (call only when no worker of the executor is alive).
        :return: ``{task seq: (returned, worker pid or None)}`` for the tasks that had started and whose result the
            pool has not collected — *returned* is False while the task was still running, True once it had returned
            (its result was being pickled or sent) — or ``None`` (no marker directory).  The caller keeps only
            unfinished tasks.
        """
        if not self._mark_dir:
            return None
        try:
            names = os.listdir(self._mark_dir)
        except OSError:
            return None
        marks: Dict[int, tuple] = {}
        for name in names:
            path = os.path.join(self._mark_dir, name)
            returned = name.endswith(_DONE)
            try:
                seq = int(name[:-len(_DONE)] if returned else name)
            except ValueError:
                continue
            try:
                with open(path) as f:
                    pid = int(f.read().strip() or "x")
            except (OSError, ValueError):
                pid = None
            marks[seq] = (returned, pid)
            try:
                os.unlink(path)
            except OSError:
                pass
        return marks

    def _recover(self) -> None:
        """A worker died: blame the tasks that were running, restart smaller, and requeue every unfinished task.

        Only tasks whose start marker is left over are suspects: tasks still running on the broken executor, and
        tasks that had returned on a worker that died **by itself** (not one the executor or :func:`await_exit` then
        terminated) — a death while the result was pickled or sent.  A task that had returned on a worker the
        executor terminated only lost its result in transit: it is requeued without blame, like tasks still queued.  (Called after ``BrokenProcessPool``, when the
        executor has already failed every pending future, so the futures cannot tell which tasks were running.)
        When the markers name no unfinished task — a death outside the marker window: while arguments were
        unpickled, in the worker initializer, or with a marker that could not be written —
        every unfinished task the broken executor held is a suspect (at most ``workers + 1``: the small executor
        queue), as before the markers; otherwise such a poison task would be requeued after every death for ever
        (review 2026-12-24, N2).
        Tasks that finished before the death keep their results.  The borrowed cores go back once the broken
        executor's workers are gone.
        """
        from dreamer.utils.logger import Logger

        self.deaths += 1
        broken = self._executor
        procs = list((getattr(broken, "_processes", None) or {}).values())
        broken.shutdown(wait=False, cancel_futures=True)
        killed = set(await_exit(procs))
        marks = self._take_markers()
        unfinished = sorted((t for t in self._outstanding.values()
                             if not t.done and t.future is not None and t.gen == self._gen
                             and not _finished(t.future)), key=lambda t: t.seq)
        started = None
        if marks is not None:
            died = _died_by_itself(procs, killed)
            started = {seq for seq, (returned, pid) in marks.items()
                       if not returned or pid is None or pid in died}
        suspects = unfinished if started is None else [t for t in unfinished if t.seq in started]
        blame = "all" if started is None else "marker"
        if not suspects and unfinished:
            suspects, blame = unfinished, "executor"     # no marker names a task: blame what the executor held
        for t in suspects:
            t.suspicions += 1
        self._give_back_all()            # memory trouble: hold no spare cores
        self._processes = max(1, min(self._processes // 2, self._requested))
        Logger.event(
            "worker_died",
            f"[{self._name}] a worker process died (likely out of memory); restarting "
            f"with {self._processes} worker(s) and resubmitting {len(unfinished) + len(self._heap)} unfinished "
            f"task(s)",
            Logger.Levels.warning,
            pool=self._name, workers=self._processes, unfinished=len(unfinished) + len(self._heap),
            suspects=[t.seq for t in suspects], blame=blame,
        )
        self._gen += 1
        self._in_exec = {}
        self._broken_seen = False
        self._executor = self._new_executor(self._processes)
        for t in unfinished:
            t.future = None
            if t.suspicions >= 2:
                self._run_isolated(t)
            else:
                heapq.heappush(self._heap, (t.seq, t))
        self._report_workers()

    def _run_isolated(self, task: _Task) -> None:
        """
        Run a twice-suspected task alone; a third death marks it as failed.
        :param task: The suspected task.
        :raises WorkerDeathError: When it kills its worker again and the pool has no ``on_death``.
        """
        from dreamer.utils.logger import Logger

        Logger.event(
            "task_isolated",
            f"[{self._name}] task {task.seq} was running at two worker deaths; running it alone",
            Logger.Levels.warning, pool=self._name, task=task.seq,
        )
        solo = self._new_executor(1)
        self._solo = solo
        try:
            future = solo.submit(_measured_call, task.fn, task.args)
            self._report_workers()               # the solo worker is the one most likely to be OOM-killed
            task.result = future.result()[0]
        except BrokenProcessPool:
            Logger.event(
                "task_lost",
                f"[{self._name}] task {task.seq} killed its worker again when run "
                f"alone — giving up on it ({_DEATH_MESSAGE})",
                Logger.Levels.warning, pool=self._name, task=task.seq,
            )
            if self._on_death is None:
                self._outstanding.pop(task.seq, None)
                raise WorkerDeathError(f"[{self._name}] {_DEATH_MESSAGE}")
            task.result = self._on_death(task.fn, task.args)
        finally:
            solo.shutdown(wait=True, cancel_futures=True)
            self._solo = None
            self._report_workers()
        task.done = True
        task.future = None

    def _resolve(self, task: _Task, timeout: Optional[float]):
        """
        Block until *task* has a result, recovering from dead workers.  While waiting it keeps the executor fed:
        it wakes on every finished task of the executor and hands it the next queued one.
        :param task: The task.
        :param timeout: Seconds to wait in all (None = no limit).
        :raises TimeoutError: When *timeout* expired (``concurrent.futures.TimeoutError``).
        :return: Its result.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                if task.done:
                    self._outstanding.pop(task.seq, None)
                    task.future = None
                    return task.result
                f = task.future
                if f is not None and f.done():
                    if task.gen != self._gen and not _finished(f):
                        task.future = None       # lost with an executor already replaced: queue it again
                        heapq.heappush(self._heap, (task.seq, task))
                        continue
                    try:
                        value, peak_mb, seconds, marked = f.result()
                    except BrokenProcessPool:
                        self._recover()
                        continue
                    except BaseException:
                        self._clear_marker(task)     # the task's own exception: it is the caller's
                        raise
                    self._clear_marker(task)
                    if marked is False:
                        self._note_marker_failure(task)
                    task.result = value
                    task.done = True
                    self._in_exec.pop(task.seq, None)
                    self.completed += 1
                    self._note_duration(task, seconds)
                    self._completed_since_resize += 1
                    self.peak_worker_mb = max(self.peak_worker_mb, peak_mb)
                    continue
                self._pump(borrow=True)
                if task.future is not None and task.future.done():
                    continue
                if self._executor_broken():
                    self._recover()
                    continue
                waits = [t.future for t in self._in_exec.values() if t.future is not None]
                waits.extend(self._retiring)
            if deadline is not None and time.monotonic() >= deadline:
                raise FutureTimeoutError()
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if waits:
                wait_futures(waits, timeout=remaining, return_when=FIRST_COMPLETED)
            else:                                # nothing in the executor (cannot normally happen): poll
                time.sleep(0.01)
            self._dirty = True                   # a waiter wakes before the future's done-callback has run

    def _discard(self, task: _Task) -> None:
        """
        Forget *task* (see :meth:`ResilientResult.discard`): remove it from ``_outstanding`` and the pool's queue,
        cancel its future when the executor has not started it, and drop its result.  A running task stays in the
        executor's set until it finishes (the ``workers + 1`` bound of :meth:`_pump` holds) and counts as busy in
        :meth:`in_flight`; it is not requeued after a worker death (only ``_outstanding`` tasks are).  Without this, a handle dropped without ``get()`` kept its
        task and result for the pool's whole life, and :meth:`in_flight` scanned it at every call (audit 2026-12-24
        #13: 60 of 60 kept, 12 MB, in ``repro_outstanding_leak.py``).
        :param task: The task.
        """
        with self._lock:
            if self._outstanding.pop(task.seq, None) is None and task.future is None:
                task.result = None
                return                                   # already resolved or discarded
            if any(seq == task.seq for seq, _t in self._heap):
                self._heap = [e for e in self._heap if e[0] != task.seq]
                heapq.heapify(self._heap)
            f = task.future
            if f is not None:
                if f.cancel():
                    self._in_exec.pop(task.seq, None)
                    task.future = None
                elif f.done():
                    self._clear_marker(task)
                    self._in_exec.pop(task.seq, None)
                    task.future = None
            task.result = None
            task.done = True

    # ------------------------------------------------------------------
    # multiprocessing.Pool-compatible API
    # ------------------------------------------------------------------

    def apply_async(self, fn: Callable, args: tuple = ()) -> ResilientResult:
        """
        Submit ``fn(*args)``.
        :param fn: A picklable function.
        :param args: Its arguments.
        :raises ValueError: When the pool is closed.
        :return: A handle with ``get()`` / ``ready()``.
        """
        with self._lock:
            if self._closed:
                raise ValueError("pool is closed")
            task = _Task(fn, tuple(args), self._seq)
            self._seq += 1
            self._outstanding[task.seq] = task
            heapq.heappush(self._heap, (task.seq, task))
            self._pump()
        return ResilientResult(self, task)

    def imap(self, fn: Callable, iterable: Iterable, chunksize: int = 1) -> Iterator:
        """Ordered results of ``fn(x)``, with a bounded in-flight window.

        ``chunksize`` is ignored (kept for ``multiprocessing.Pool`` compatibility); tasks are dispatched one by
        one (dynamic load balancing).

        :param fn: A picklable function of one argument.
        :param iterable: The inputs (consumed lazily, ``window x workers`` ahead).
        :param chunksize: Ignored.
        :return: Yields the results in input order.
        """
        it = iter(iterable)
        pending: Deque[ResilientResult] = deque()
        exhausted = False
        while True:
            while not exhausted and len(pending) < self._window * self._processes:
                try:
                    x = next(it)
                except StopIteration:
                    exhausted = True
                    break
                pending.append(self.apply_async(fn, (x,)))
            if not pending:
                return
            yield pending.popleft().get()

    def imap_unordered(self, fn: Callable, iterable: Iterable, chunksize: int = 1) -> Iterator:
        """
        Results of ``fn(x)`` as they complete, with a bounded in-flight window.
        :param fn: A picklable function of one argument.
        :param iterable: The inputs (consumed lazily, ``window x workers`` ahead).
        :param chunksize: Ignored.
        :return: Yields the results in completion order.
        """
        from concurrent.futures import FIRST_COMPLETED, wait

        it = iter(iterable)
        pending: List[ResilientResult] = []
        exhausted = False
        while True:
            while not exhausted and len(pending) < self._window * self._processes:
                try:
                    x = next(it)
                except StopIteration:
                    exhausted = True
                    break
                pending.append(self.apply_async(fn, (x,)))
            if not pending:
                return
            ready = [r for r in pending if r.ready()]
            if not ready:
                futures = [r._task.future for r in pending if r._task.future is not None]
                if futures:
                    wait(futures, return_when=FIRST_COMPLETED)
                ready = [r for r in pending if r.ready()] or [pending[0]]
            for r in ready:
                pending.remove(r)
                yield r.get()

    def _retire(self) -> None:
        """Leave the run monitor's pool list (once), stop the background thread, give back borrowed cores (the
        workers are gone by now), withdraw the reported worker pids, and remove the marker directory."""
        if self._bg_stop is not None:
            self._bg_stop.set()
            self._wake.set()
        with self._lock:
            held = self.borrowed
            self._give_back_all()
            self._retiring = []
        if self._reporter is not None and self._reported:
            self._reported = frozenset()
            self._reporter.note_workers(id(self), ())
        if self._mark_cleanup is not None:
            self._mark_cleanup()                 # removes the directory (once)
            self._mark_dir = None
        handle = getattr(self, "_monitor_handle", None)
        if handle is not None:
            self._monitor_handle = None
            from dreamer.utils import monitoring
            monitoring.unregister_pool(handle)
        if not self._close_logged:               # once, also without a run monitor (like pool_created)
            self._close_logged = True
            from dreamer.utils.logger import Logger
            borrowed = (f", {self.borrowed_total} core(s) borrowed in {self.borrows} grant(s), {held} held at close"
                        if self.borrowed_total else "")
            Logger.event(
                "pool_closed",
                f"[{self._name}] closed after {self.completed} task(s), {self.deaths} worker death(s){borrowed}",
                Logger.Levels.debug, pool=self._name, completed=self.completed, deaths=self.deaths,
                shrinks=self.shrinks, grows=self.grows, peak_mb=round(self.peak_worker_mb, 1),
                task_seconds=round(self.task_seconds, 1), longest_s=round(self.longest_s, 1),
                slow_tasks=self._slow_count, borrowed_at_close=held, borrowed_total=self.borrowed_total,
                borrows=self.borrows,
            )

    def close(self) -> None:
        """No new tasks; workers finish what is outstanding."""
        self._closed = True

    def join(self) -> None:
        """Run every outstanding task (also those still in the pool's queue), then wait for the workers to exit
        (after :meth:`close`).  A broken executor is not recovered here: ``get`` on a lost task still does it."""
        while True:
            with self._lock:
                self._pump()
                if self._executor_broken() or not (self._heap or self._in_exec):
                    break
                waits = [t.future for t in self._in_exec.values() if t.future is not None]
            if waits:
                wait_futures(waits, return_when=FIRST_COMPLETED)
            else:
                time.sleep(0.01)
            self._dirty = True
        self._executor.shutdown(wait=True)
        self._retire()

    def terminate(self) -> None:
        """Stop now, discarding outstanding tasks."""
        self._closed = True
        with self._lock:
            self._outstanding.clear()
            self._heap.clear()
            self._in_exec.clear()
            self._retiring = []
        ex = self._executor
        procs = list((getattr(ex, "_processes", None) or {}).values())
        ex.shutdown(wait=False, cancel_futures=True)
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=5)
        self._retire()

    def __enter__(self) -> "ResilientPool":
        """
        :return: The pool.
        """
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        """
        Close and join on a normal exit; terminate when the block raised.
        :param exc_type: Exception type, or None.
        :param exc: The exception, or None.
        :param tb: Its traceback, or None.
        :return: False (exceptions propagate).
        """
        if exc_type is None:
            self.close()
            self.join()
        else:
            self.terminate()
        return False
