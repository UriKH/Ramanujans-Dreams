"""
Run independent shard searches concurrently, one process per shard.

Why
---
A search optimiser handles shards one after another, and one shard's search can
use only a few workers (simulated annealing: ``2·D`` neighbour walks per step).
On a many-core machine most cores idle, and the run takes the **sum** of the
shards' times.  Shards are independent searches — each has its own seed, its own
RNG stream (derived from its ``shard_id``), its own ``(p, q)`` cache and its own
output file — so running ``K`` of them side by side changes no shard's result;
the run then takes about ``ceil(#shards / K)`` shard-times for the same work.

How
---
* ``K`` shard processes (``concurrent.futures`` workers, non-daemonic, so each
  can run its own eval pool).  Each executes the module's own per-shard function
  — the exact code of the sequential loop — with ``system.TOTAL_CORES`` set to
  its share of the cores and ``system.MEMORY_LIMIT_MB`` to its share of the
  memory, so its eval pool sizes itself with the existing machinery.
* Workers per shard ``W = max(D + 1, cores // #shards)`` and
  ``K = min(#shards, cores · ANNEAL_OVERSUBSCRIBE // W, shard processes memory fits)``
  (see :func:`plan_shards`); configured values override the automatic choice.
* Every shard runs in its own one-process executor, so a shard process that
  dies (e.g. killed for memory) takes down only that shard: it is re-queued at the
  front and restarts at once, its eval pool starting at one worker and growing
  with memory; after ``MAX_SHARD_ATTEMPTS`` deaths it is reported as failed, with
  the cause (executor message and exit code / signal).  Other shards are never
  re-run.  A re-run is the same search as an uninterrupted
  run: it seeds only from the rows its JSONL had before the first attempt (size
  recorded by the caller), while the killed attempt's rows serve as cached walks
  and a half-written last line is cut off.  The dead process's eval workers and
  (p, q) Manager exit on their own (``mp_context.start_parent_watchdog``), so the
  run still exits.  With elastic cores the scheduler also waits for them (and
  SIGKILLs stragglers after ``ORPHAN_WAIT_S``) before the attempt's cores are reused.
  A shard whose search *raises* is reported and not retried.
* **Elastic cores** (``ANNEAL_ELASTIC_CORES``, default on): once no shard is
  queued, a finished shard's ``W`` cores go to a spare budget (in a Manager
  process owned by this process, see :mod:`dreamer.utils.elastic_cores`), and the
  eval pools of the shards still running borrow them whenever they have more
  queued walks than workers — the micro-climb's wide batches above all, which
  otherwise ran on ``W`` workers while the freed cores idled (Zeus job 5031402:
  CPU 97 % → 69/40/19/10/5 % over the last 5 h).  All eval workers together never
  exceed ``K × W``; a borrowed core brings its slot's memory per core and is kept
  only if a worker fits; a shard attempt that ends — also killed — returns what it
  held (the key of every attempt is closed here).  Rows are unchanged (only the
  worker count changes; see the caveat below).
* Shard processes report to the run monitor as workers (events, watchdog), and
  their eval pools report to the same run directory.  Progress *nodes* exist only
  in the main process, so the web view shows the shards-finished bar, not each
  shard's own progress.

Caveat on "identical": a shard's rows are the same as in a sequential run as
far as identification is independent of evaluation order.  It is not fully: the
shard's (p, q) form cache is shared live between its eval workers, so which
cached form a trajectory gets can depend on timing (and on the worker count),
also without concurrency.  Seen once on an old code base; under investigation.

Simulated annealing and hybrid SPSA use this (GitHub issue #74 tracks the others).
"""

from __future__ import annotations

import concurrent.futures as cf
import os
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from dreamer.configs import config
from dreamer.utils.logger import Logger

#: Final state of the spare-core budget of the last :func:`run_shards` with elastic cores (``None``: none ran).
LAST_ELASTIC_SNAPSHOT: Optional[dict] = None


@dataclass(frozen=True)
class ShardPlan:
    """
    How a concurrent shard run is laid out.
    :ivar concurrent: Shards run at once (``K``); 1 means sequential.
    :ivar workers_per_shard: ``system.TOTAL_CORES`` given to each shard process.
    :ivar memory_mb_per_shard: ``system.MEMORY_LIMIT_MB`` per shard process; ``None`` = no split.
    """

    concurrent: int                  #: shards run at once (K)
    workers_per_shard: int           #: ``TOTAL_CORES`` given to each shard process
    memory_mb_per_shard: Optional[int]  #: ``MEMORY_LIMIT_MB`` per shard process (None: no split)


def plan_shards(n_shards: int, dims: Sequence[int], *, requested: int = 0,
                workers_per_shard: int = 0) -> ShardPlan:
    """
    Choose how many shards run at once and what each gets.

    Rules (measured on a laptop): one SA shard
    gains little from many workers — a 5-D shard with ``D + 1 = 6`` workers ran as fast
    as with 9, and did 1.7x more work per core than with 18 — so with many shards each
    gets a small pool and more shards run side by side; with few shards the cores are
    shared out among them.

    * workers per shard ``W = max(D + 1, cores // #shards)`` (``D`` = largest CMF
      dimension), at most all cores;
    * ``K = min(#shards, floor(cores · ANNEAL_OVERSUBSCRIBE) // W, shards memory fits)``.

    The memory check counts only what a shard needs to start (its process and one
    worker); each shard's eval pool then sizes itself within its memory share and
    shrinks when memory runs low.

    :param n_shards: Number of shards to search.
    :param dims: CMF dimension ``D`` of each shard.
    :param requested: ``> 0`` fixes ``K`` (``1`` = sequential); ``0`` = automatic.
    :param workers_per_shard: ``> 0`` overrides ``W``.
    :return: The :class:`ShardPlan`; ``concurrent == 1`` means "run sequentially".
    """
    from dreamer.utils.multi_processing import search_worker_budget

    total = max(1, int(search_worker_budget()))
    n_shards = max(1, int(n_shards))
    floor_w = max([int(d) for d in dims] or [1]) + 1
    want = int(workers_per_shard) or max(floor_w, total // n_shards)
    want = max(1, min(want, total))
    if requested and int(requested) > 0:
        k = int(requested)
    else:
        over = max(1.0, float(getattr(config.search, "ANNEAL_OVERSUBSCRIBE", 1.0) or 1.0))
        k_cores = max(1, int(total * over) // want)
        k_memory = _memory_shard_cap()
        k = min(k_cores, k_memory)
        if k_memory < k_cores and n_shards > k_memory:
            Logger(
                f"Concurrent shards: memory fits ~{k_memory} shard process(es) with one worker each, "
                f"so {k_memory} shard(s) at a time instead of {min(k_cores, n_shards)}; set "
                f"ANNEAL_CONCURRENT_SHARDS (and MEMORY_LIMIT_MB) to override.",
                Logger.Levels.info,
            ).log()
    k = max(1, min(k, n_shards))
    if k <= 1:
        return ShardPlan(1, total, None)
    # A fixed K splits all cores; otherwise W, topped up by cores left over (never below W,
    # so oversubscription keeps W workers per shard: K·W > cores).
    workers = max(1, total // k) if requested and int(requested) > 0 else max(want, total // k)
    return ShardPlan(k, workers, _memory_share(k))


def _memory_shard_cap() -> int:
    """
    Shard processes that fit in memory, each with its process and one worker.
    :return: The count (>= 1); unbounded (10**6) when ``MEMORY_AWARE_WORKERS`` is off.
    """
    if not getattr(config.system, "MEMORY_AWARE_WORKERS", True):
        return 10 ** 6
    from dreamer.utils.memory_budget import available_memory_mb, measured_worker_baseline_mb, per_worker_mb
    reserve = float(getattr(config.system, "MEMORY_RESERVE_MB", 1024))
    each = measured_worker_baseline_mb() + per_worker_mb()
    return max(1, int((available_memory_mb() - reserve) // each)) if each > 0 else 10 ** 6


def _memory_share(k: int) -> Optional[int]:
    """
    Each shard process's ``MEMORY_LIMIT_MB``: (budget − reserve) / k.
    :param k: Number of concurrent shard processes.
    :return: Megabytes per shard process (>= 1), or ``None`` when ``MEMORY_AWARE_WORKERS`` is off.
    """
    if not getattr(config.system, "MEMORY_AWARE_WORKERS", True):
        return None
    from dreamer.utils.allocation import allocated_memory_mb
    from dreamer.utils.memory_budget import available_memory_mb
    budget = allocated_memory_mb() or available_memory_mb()
    reserve = float(getattr(config.system, "MEMORY_RESERVE_MB", 1024))
    return max(1, int((float(budget) - reserve) // k))


def _break_reason(exc: BaseException, executor) -> str:
    """
    Why a shard executor broke: the executor's message plus the dead processes'
    exit codes (a negative code is the signal; SIGKILL is typical of the OOM killer).
    :param exc: The ``BrokenProcessPool`` raised by the shard's future.
    :param executor: The shard's one-process executor.
    :return: A ``"; "``-joined description.
    """
    import signal
    parts = [str(exc) or type(exc).__name__]
    cause = exc.__cause__
    if cause is not None:
        parts.append(f"cause: {cause!r}")
    try:                                         # private attribute — best effort only
        codes = sorted({p.exitcode for p in getattr(executor, "_processes", {}).values()
                        if p.exitcode not in (None, 0)})
    except Exception:
        codes = []
    for code in codes:
        if code < 0:
            try:
                name = signal.Signals(-code).name
            except ValueError:
                name = f"signal {-code}"
            hint = " (e.g. out of memory)" if name == "SIGKILL" else ""
            parts.append(f"exit code {code} = {name}{hint}")
        else:
            parts.append(f"exit code {code}")
    return "; ".join(parts)


def _interrupt_reason(exc: BaseException) -> str:
    """
    The cause of a shard attempt that ended with a non-``Exception`` (its process was told to stop, alone).
    :param exc: The shard's exception: ``SystemExit`` (e.g. 143 from :func:`_sigterm_to_system_exit`),
        ``KeyboardInterrupt``, or another ``BaseException``.
    :return: E.g. ``"SystemExit(143) = SIGTERM to the shard process"``.
    """
    import signal
    if isinstance(exc, SystemExit):
        code = exc.code
        if isinstance(code, int) and code > 128:
            try:
                return f"SystemExit({code}) = {signal.Signals(code - 128).name} to the shard process"
            except ValueError:
                pass
        return f"SystemExit({code!r}) in the shard process"
    return f"{type(exc).__name__} in the shard process"


def _sigterm_to_system_exit() -> None:
    """
    In a shard process, turn SIGTERM into ``SystemExit(143)`` in its main thread, so ``finally`` blocks run (the
    micro-climb's chunk flush, pool close, key close) within the grace period of a PBS walltime kill (SIGTERM,
    then SIGKILL ~30 s later); without a handler the process died at once and its buffered rows were lost
    (review 2026-12-24, N6).  The shard's search then ends with that ``SystemExit`` as its exception.

    Only in a child process (the initializer is also called in-process by tests); a process forked from the shard
    (``fork`` start method) that inherits the handler dies of SIGTERM as by default.
    """
    import multiprocessing
    import signal
    if multiprocessing.parent_process() is None:
        return
    pid = os.getpid()

    def on_term(signum, _frame):
        """SIGTERM handler: ``SystemExit`` in the shard process, the default action in an inheriting child."""
        if os.getpid() != pid:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)
            return
        raise SystemExit(128 + signum)

    try:
        signal.signal(signal.SIGTERM, on_term)
    except ValueError:                          # not the main thread: keep the default
        pass


def _shard_process_init(config_overrides: dict, monitor_dir: Optional[str],
                        monitor_parent: Optional[int] = None, elastic: Optional[tuple] = None) -> None:
    """
    Initializer of a shard process: the parent's config (with this process's
    core / memory share), the parent watchdog, SIGTERM as ``SystemExit`` (:func:`_sigterm_to_system_exit`), the
    elastic-cores client, and the run
    monitor as a worker (its events and eval pool shown under the main process's
    node ``monitor_parent``).
    :param config_overrides: ``config.export_configurations()`` of the parent, with this process's shares.
    :param monitor_dir: The run monitor's directory, or ``None`` when monitoring is off.
    :param monitor_parent: Node id of the main process's monitor node.
    :param elastic: ``(budget proxy, attempt key, MB per core, most cores it may borrow)`` for
        :class:`~dreamer.utils.elastic_cores.ElasticClient`, or ``None`` (no borrowing).
    """
    config.configure(**config_overrides)
    from dreamer.utils import mp_context
    mp_context.start_parent_watchdog()          # exit if the run's main process dies
    _sigterm_to_system_exit()
    if elastic is not None:
        from dreamer.utils import elastic_cores
        elastic_cores.install(elastic_cores.ElasticClient(*elastic))
    if monitor_dir:
        try:
            from dreamer.utils import monitoring
            monitoring.init_worker(monitor_dir, parent=monitor_parent)
        except Exception:      # monitoring must never stop a search
            pass


#: Attempts per shard before it is reported as failed (its process died every time).
MAX_SHARD_ATTEMPTS = 2

#: Seconds an ended shard attempt's eval workers get to exit on their own before they are SIGKILLed (elastic runs).
ORPHAN_WAIT_S = 5.0


def run_shards(task: Callable, jobs: Sequence[Tuple[str, tuple]], plan: ShardPlan, *,
               label: str = "shard search",
               on_done: Optional[Callable[[str], None]] = None,
               elastic: Optional[bool] = None) -> Dict[str, str]:
    """
    Run ``task(*args)`` for every ``(shard_id, args)`` in *jobs*, ``plan.concurrent`` at a time.

    Every shard gets its **own** one-process executor, so a shard process that dies
    (e.g. killed for memory) takes down only that shard: it is re-queued at the
    front and restarts as soon as its slot is free, with its eval pool starting at
    one worker (``POOL_SLOW_START = 1``; it grows as memory allows).  After
    :data:`MAX_SHARD_ATTEMPTS` deaths it is reported as failed, with the cause
    (executor message, exit code / signal).  A shard whose search *raises* is
    reported at once (a bug, not a resource problem).  Other shards are never re-run.  A shard whose process was
    stopped alone (``SystemExit`` / ``KeyboardInterrupt`` there, e.g. a SIGTERM to that process) counts as a death
    too; only a ``SystemExit`` / ``KeyboardInterrupt`` of the main process ends the whole run (R102 #14).

    With elastic cores, once no shard is queued the cores of finished shards are lent to the running shards' eval
    pools (see the module docstring and :mod:`dreamer.utils.elastic_cores`); the budget's final state is left in
    :data:`LAST_ELASTIC_SNAPSHOT`.

    :param task: Module-level (picklable) per-shard function.
    :param jobs: ``(shard_id, args)`` pairs, in the order to start them.
    :param plan: From :func:`plan_shards` (``concurrent >= 2``).
    :param label: Name used in log lines.
    :param on_done: Called with each shard id as it finishes (progress).
    :param elastic: Lend the cores of finished shards to running ones; ``None`` = ``search.ANNEAL_ELASTIC_CORES``.
    :return: ``{shard_id: "ok" | "failed: <reason>"}``.
    """
    from collections import deque
    from dreamer.utils import monitoring
    from dreamer.utils.mp_context import pool_context

    overrides = config.export_configurations()
    overrides["system"] = dict(overrides.get("system", {}), TOTAL_CORES=plan.workers_per_shard)
    if plan.memory_mb_per_shard is not None:
        overrides["system"]["MEMORY_LIMIT_MB"] = plan.memory_mb_per_shard
    retry_overrides = dict(overrides, system=dict(overrides["system"], POOL_SLOW_START=1))
    run_dir = monitoring.worker_run_dir()
    parent = monitoring.current_node_id()
    Logger(
        f"{label}: {len(jobs)} shard(s), {plan.concurrent} at a time, "
        f"{plan.workers_per_shard} worker(s) each"
        + (f", {plan.memory_mb_per_shard} MB each" if plan.memory_mb_per_shard else ""),
        Logger.Levels.info,
    ).log()

    outcome: Dict[str, str] = {}
    by_id = dict(jobs)
    attempts: Dict[str, int] = {sid: 0 for sid, _ in jobs}
    deaths: Dict[str, List[str]] = {sid: [] for sid, _ in jobs}
    pending = deque(sid for sid, _ in jobs)
    inflight: Dict[cf.Future, Tuple[str, cf.ProcessPoolExecutor]] = {}
    ctx = pool_context()
    budget = _ElasticBudget(plan, label, getattr(config.search, "ANNEAL_ELASTIC_CORES", True)
                            if elastic is None else elastic)
    keys: Dict[cf.Future, str] = {}

    def finish(sid: str, result: str) -> None:
        """
        Record a shard's outcome and report it to *on_done*.
        :param sid: Shard id.
        :param result: ``"ok"`` or ``"failed: …"``.
        """
        outcome[sid] = result
        if on_done is not None:
            on_done(sid)

    def start(sid: str) -> None:
        """
        Start an attempt of a shard in a new one-process executor (retries use the slow-start overrides).
        :param sid: Shard id.
        """
        attempts[sid] += 1
        key = f"{sid}#{attempts[sid]}"
        initargs = (overrides if attempts[sid] == 1 else retry_overrides, run_dir, parent, budget.client_args(key))
        ex = cf.ProcessPoolExecutor(1, mp_context=ctx, initializer=_shard_process_init, initargs=initargs)
        fut = ex.submit(task, *by_id[sid])
        inflight[fut] = (sid, ex)
        keys[fut] = key

    slots = _ShardSlots(label, plan.concurrent, inflight, outcome, deaths)
    handle = monitoring.register_pool(slots)
    try:
        while pending or inflight:
            while pending and len(inflight) < plan.concurrent:
                start(pending.popleft())
            # Only now, with every queued shard it could start started, may freed slots be lent.
            budget.set_running(len(inflight))
            done, _ = cf.wait(inflight, return_when=cf.FIRST_COMPLETED)
            for fut in done:
                sid, ex = inflight.pop(fut)
                try:
                    # The shard's own exception is *returned* (any BaseException, also the SystemExit of a SIGTERM
                    # sent to that shard process alone); a SystemExit / KeyboardInterrupt of this main process is
                    # *raised* wherever it lands and ends the run as before (R102 #14).
                    exc = fut.exception()
                    if exc is None:
                        finish(sid, "ok")
                        continue
                    if not isinstance(exc, BrokenProcessPool) and isinstance(exc, Exception):
                        Logger(f"{label}: shard {sid} failed: {exc!r}", Logger.Levels.exception).log()
                        finish(sid, f"failed: {exc!r}")    # the search itself raised — report, go on
                        continue
                    why = (_break_reason(exc, ex) if isinstance(exc, BrokenProcessPool)
                           else _interrupt_reason(exc))
                    deaths[sid].append(why)
                    if attempts[sid] < MAX_SHARD_ATTEMPTS:
                        Logger(
                            f"{label}: the process of shard {sid} died ({why}); restarting it now "
                            f"(attempt {attempts[sid] + 1} of {MAX_SHARD_ATTEMPTS}, its pool starts at one "
                            f"worker and grows with memory). Other shards are not affected.",
                            Logger.Levels.warning,
                        ).log()
                        pending.appendleft(sid)
                    else:
                        Logger(f"{label}: shard {sid} killed its process {attempts[sid]} times ({why}) — "
                               f"giving up on it.", Logger.Levels.exception).log()
                        finish(sid, f"failed: process died {attempts[sid]} times ({why})")
                finally:
                    ex.shutdown(wait=True, cancel_futures=True)
                    key = keys.pop(fut)
                    budget.reap(key, sid)        # its eval workers (orphans if it was killed) must be gone first
                    budget.close(key)            # the attempt is over (also if killed): take back its cores
    finally:
        monitoring.unregister_pool(handle)
        for _sid, ex in inflight.values():       # interrupted: do not leave shard processes behind
            ex.shutdown(wait=False, cancel_futures=True)
        budget.finish()
    return outcome


class _ElasticBudget:
    """
    :func:`run_shards`' side of elastic cores: starts the budget server, opens / closes attempt keys, lowers the
    running count.  Any error talking to the server turns elastic cores off for the rest of the run (logged); shard
    processes then stop borrowing on their own (their clients fail safe), so the run goes on as without it.
    """

    def __init__(self, plan: ShardPlan, label: str, enabled: bool):
        """
        Start the budget server when enabled.
        :param plan: The shard plan (``K``, ``W``, memory per shard).
        :param label: Name used in log lines.
        :param enabled: Whether to lend cores at all.
        """
        self.label = label
        self.manager = self.proxy = None
        self.mb_per_core = (float(plan.memory_mb_per_shard) / plan.workers_per_shard
                            if plan.memory_mb_per_shard else 0.0)
        self.max_extra = (plan.concurrent - 1) * plan.workers_per_shard
        self._announced = False
        if not enabled or plan.concurrent < 2:
            return
        try:
            from dreamer.utils.elastic_cores import start_budget_server
            self.manager, self.proxy = start_budget_server(plan.concurrent, plan.workers_per_shard,
                                                           self.mb_per_core)
        except Exception as exc:
            self._fail("could not start the spare-core budget", exc)

    def _fail(self, what: str, exc: BaseException) -> None:
        """
        Turn elastic cores off for the rest of the run.
        :param what: What went wrong.
        :param exc: The error.
        """
        Logger(f"{self.label}: elastic cores off — {what}: {exc!r}; shards keep their own workers.",
               Logger.Levels.warning).log()
        self.proxy = None

    def client_args(self, key: str) -> Optional[tuple]:
        """
        Open *key* and return the shard process's client arguments.
        :param key: The attempt's key.
        :return: ``(proxy, key, mb_per_core, max_extra)``, or ``None`` when elastic cores are off.
        """
        if self.proxy is None:
            return None
        try:
            self.proxy.open(key)
        except Exception as exc:
            self._fail("could not register a shard attempt", exc)
            return None
        return self.proxy, key, self.mb_per_core, self.max_extra

    def set_running(self, running: int) -> None:
        """
        Record the running shard count (after queued shards were started); log when cores first become spare.
        :param running: Running shard processes.
        """
        if self.proxy is None:
            return
        try:
            capacity = self.proxy.set_running(running)
        except Exception as exc:
            self._fail("could not update the running shards", exc)
            return
        if capacity > 0 and not self._announced:
            self._announced = True
            Logger(f"{self.label}: no shard queued; {capacity} core(s) of finished shards are now lent to the "
                   f"eval pools of the {running} running shard(s) when they have queued work.",
                   Logger.Levels.info).log()

    def reap(self, key: Optional[str], sid: str) -> None:
        """
        Wait for the eval workers an ended attempt reported to be gone (at most ``ORPHAN_WAIT_S``), SIGKILL the
        rest — a worker of a killed shard exits through its parent watchdog, which cannot run while the worker
        holds the GIL in a long C call — so its cores are not reused while they still run.
        :param key: The attempt's key.
        :param sid: Shard id (for the log).
        """
        if self.proxy is None or key is None:
            return
        try:
            workers = self.proxy.workers(key)
        except Exception as exc:
            self._fail("could not read a shard attempt's workers", exc)
            return
        if not workers:
            return
        from dreamer.utils.elastic_cores import reap_workers
        killed = reap_workers(workers, ORPHAN_WAIT_S)
        if killed:
            Logger(f"{self.label}: {len(killed)} eval worker(s) of shard {sid} were still running "
                   f"{ORPHAN_WAIT_S:.0f} s after its process ended; killed them before reusing its cores "
                   f"(pids {killed}).", Logger.Levels.warning).log()

    def close(self, key: Optional[str]) -> None:
        """
        End an attempt: reclaim what it still held.
        :param key: The attempt's key.
        """
        if self.proxy is None or key is None:
            return
        try:
            self.proxy.close(key)
        except Exception as exc:
            self._fail("could not close a shard attempt", exc)

    def finish(self) -> None:
        """Record the final state in :data:`LAST_ELASTIC_SNAPSHOT`, log it, and stop the server."""
        global LAST_ELASTIC_SNAPSHOT
        if self.manager is None:
            return
        try:
            if self.proxy is not None:
                snap = self.proxy.snapshot()
                LAST_ELASTIC_SNAPSHOT = snap
                Logger(f"{self.label}: elastic cores — {snap['grants']} grant(s), at most {snap['peak_held']} core(s) "
                       f"lent at once, {snap['reclaimed']} reclaimed from ended shards.", Logger.Levels.info).log()
        except Exception:
            pass
        finally:
            try:
                self.manager.shutdown()
            except Exception:
                pass


class _ShardSlots:
    """
    The running shard processes of :func:`run_shards`, as one pool for the run
    monitor (``monitor_info()``; read from the monitor thread, plain reads only).
    """

    def __init__(self, label: str, concurrent: int, inflight: dict, outcome: dict, deaths: dict):
        """
        Keep references to :func:`run_shards`' live bookkeeping (not copies).
        :param label: Name shown in the monitor.
        :param concurrent: Shards run at once.
        :param inflight: ``{future: (shard_id, executor)}`` of running shards.
        :param outcome: ``{shard_id: result}`` of finished shards.
        :param deaths: ``{shard_id: [reason, …]}`` of process deaths.
        """
        self.label, self.concurrent = label, concurrent
        self._inflight, self._outcome, self._deaths = inflight, outcome, deaths

    def monitor_info(self) -> dict:
        """
        Snapshot for the run monitor.
        :return: Pool description (name, workers, requested, in_flight, completed, deaths, pids).
        """
        pids = []
        for _sid, ex in list(self._inflight.values()):
            pids.extend(getattr(ex, "_processes", None) or {})     # private attribute: best effort
        return {"name": f"{self.label} (shard processes)", "workers": len(self._inflight),
                "requested": self.concurrent, "in_flight": len(self._inflight),
                "completed": len(self._outcome),
                "deaths": sum(len(v) for v in list(self._deaths.values())), "pids": pids}
