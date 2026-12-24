"""
Elastic cores: the cores of finished shards go to the shards still running.

Why
---
A concurrent shard run (:mod:`dreamer.search.searchers.shard_concurrency`) gives
each of ``K`` shard processes ``W`` workers.  While shards are queued, a finished
shard's slot starts the next one.  Once the queue is empty, a finished shard's
``W`` cores used to idle until the run ended: on Zeus job 5031402 (kite CMF, 128
cores, 18 × 7) the CPU fell from 97 % to 69/40/19/10/5 % over the last 5 h, while
the last shards ran micro-climbs on 7 workers each.

How
---
* **One budget, owned by the run's main process.**  :class:`SpareCoreBudget`
  holds the spare capacity ``(K − running) × W`` and what each shard attempt has
  borrowed.  It lives in a :class:`multiprocessing.managers.BaseManager` server
  process started by the main process (:func:`start_budget_server`); every call
  runs there, under one ``threading.Lock``, so a grant is atomic across processes.
* **The scheduler drives the capacity.**  ``run_shards`` lowers ``running`` only
  after it has started every queued shard it can (so a slot a queued shard needs
  is never lent), opens a key per shard attempt before starting it, and closes the
  key when the attempt ends — finished, raised, or its process died (SIGKILL
  included) — which returns whatever it still held.  ``running`` never grows
  (enforced), so the capacity never drops below what is lent.
* **Eval pools borrow.**  A shard process installs an :class:`ElasticClient`
  (:func:`install`); its eval pool (``ResilientPool(elastic=True)``) asks for
  more workers only when its queue holds more tasks than it has workers (the
  micro-climb's wide batch, SA steps wider than the pool, the consolidation pass),
  keeps only the workers that fit in memory (each borrowed core brings its slot's
  memory per core) and gives everything back when it is closed, shrinks, or loses
  a worker — always after the workers that used the cores have exited.  A pool
  whose unfinished tasks stay at or below its own worker count for
  ``system.POOL_BORROW_IDLE_S`` (serial phases) also returns them while open: its
  extra workers exit after their current task.
* **Orphans are waited for.**  Each shard process reports its pools' worker pids
  to the budget; when an attempt ends (its process may have been SIGKILLed),
  ``run_shards`` waits for those workers to be gone (bounded; stragglers, e.g. a
  worker stuck in a GIL-holding C call that cannot run its parent watchdog, are
  SIGKILLed) before it closes the key and reuses the cores.

Why a Manager server and not a shared ``Value`` + ``Lock``: a shard process can
be SIGKILLed at any instant (the OOM killer).  If it held a cross-process lock
(a POSIX semaphore) at that moment, the lock would stay taken for ever and every
other shard would hang.  Here the lock is a thread lock *inside* the server
process, taken and released by the server's own thread whatever happens to the
caller; a caller dying mid-call at worst leaves a grant that nobody uses, which
the scheduler reclaims when it closes that attempt's key.  The server exits when
the main process dies (``start_parent_watchdog``); clients then treat every error
as "no spare cores" (:class:`ElasticClient` never raises), so the worst case of
any failure is today's behaviour (no borrowing), never more workers than cores.

Fairness: one call gets at most ``ceil(free / running)`` cores, so shards that ask
at the same time share; a pool may ask again after ``system.POOL_BORROW_INTERVAL_S``.

Results: borrowing changes only how many workers a shard's eval pool has.  The
optimisers commit walks in a fixed order whatever the worker count (see
``evaluate_batch`` and ``parallel_micro_climb``), so rows are the same as without
it, up to the shard's (p, q) form cache order effect that a different worker
count already has today (see :mod:`~dreamer.search.searchers.shard_concurrency`).
"""

from __future__ import annotations

import math
import os
import threading
from multiprocessing.managers import BaseManager
from typing import Dict, List, Optional, Tuple


class SpareCoreBudget:
    """
    Spare cores of a concurrent shard run and who borrowed them (thread-safe; see the module docstring).

    Invariant: ``Σ held ≤ capacity = (slots − running) × cores_per_slot`` at all times.
    """

    def __init__(self, slots: int, cores_per_slot: int, mb_per_core: float = 0.0):
        """
        Start with every slot running (nothing to lend).
        :param slots: Shards run at once (``K``).
        :param cores_per_slot: Workers of each shard process (``W``).
        :param mb_per_core: Memory that comes with each borrowed core (MB; 0 = no memory accounting).
        :raises ValueError: when *slots* or *cores_per_slot* is below 1.
        """
        if int(slots) < 1 or int(cores_per_slot) < 1:
            raise ValueError(f"slots and cores_per_slot must be >= 1, got {slots}, {cores_per_slot}")
        self._lock = threading.Lock()
        self._slots = int(slots)
        self._per_slot = int(cores_per_slot)
        self._mb_per_core = float(mb_per_core or 0.0)
        self._running = self._slots
        self._held: Dict[str, int] = {}
        self._workers: Dict[str, list] = {}
        self._closed: set = set()
        self._held_total = 0
        self._peak = 0
        self._grants = 0
        self._reclaimed = 0
        self._violations = 0

    def _capacity(self) -> int:
        """
        :return: Spare cores (call with the lock held).
        """
        return (self._slots - self._running) * self._per_slot

    def mb_per_core(self) -> float:
        """
        :return: Memory (MB) that comes with each borrowed core.
        """
        return self._mb_per_core

    def set_running(self, running: int) -> int:
        """
        Record how many shards run now (after the scheduler started every queued shard it could).
        :param running: Running shard processes.
        :raises ValueError: when *running* is larger than before (it would take back lent cores).
        :return: The new capacity.
        """
        running = max(0, int(running))
        with self._lock:
            if running > self._running:
                raise ValueError(f"running shards may not grow ({self._running} -> {running}): "
                                 f"cores already lent would be needed by the new shard")
            self._running = running
            return self._capacity()

    def open(self, key: str) -> None:
        """
        Allow a shard attempt to borrow (called by the scheduler before it starts the attempt).
        :param key: The attempt's key (unique per attempt).
        """
        with self._lock:
            if key not in self._closed:
                self._held.setdefault(key, 0)

    def close(self, key: str) -> int:
        """
        End a shard attempt: take back everything it holds; it can borrow no more.
        :param key: The attempt's key.
        :return: Cores reclaimed (0 when it held none or was closed before).
        """
        with self._lock:
            self._closed.add(key)
            self._workers.pop(key, None)
            n = self._held.pop(key, 0)
            self._held_total -= n
            self._reclaimed += n
            return n

    def acquire(self, key: str, n: int) -> int:
        """
        Borrow up to *n* cores for an open attempt.
        :param key: The attempt's key.
        :param n: Cores wanted.
        :return: Cores granted: ``min(n, free, ceil(free / running))``; 0 for a closed or unknown key.
        """
        n = int(n)
        with self._lock:
            if n <= 0 or key not in self._held:
                return 0
            free = self._capacity() - self._held_total
            if free <= 0:
                return 0
            fair = math.ceil(free / max(1, self._running))
            got = min(n, free, fair)
            self._held[key] += got
            self._held_total += got
            self._grants += 1
            self._peak = max(self._peak, self._held_total)
            if self._held_total > self._capacity():        # cannot happen; counted so tests can prove it
                self._violations += 1
            return got

    def release(self, key: str, n: int) -> int:
        """
        Give back up to *n* cores.
        :param key: The attempt's key.
        :param n: Cores to give back.
        :return: Cores actually given back (never more than the key holds).
        """
        n = int(n)
        with self._lock:
            have = self._held.get(key, 0)
            back = max(0, min(n, have))
            if back:
                self._held[key] = have - back
                self._held_total -= back
            return back

    def set_workers(self, key: str, workers) -> None:
        """
        Record the eval worker processes a shard attempt runs now (its process reports them on change).
        :param key: The attempt's key (ignored when closed or unknown).
        :param workers: ``[(pid, create_time or None), …]``.
        """
        with self._lock:
            if key in self._held:
                self._workers[key] = [(int(p), t) for p, t in workers]

    def workers(self, key: str) -> list:
        """
        :param key: The attempt's key.
        :return: Its last reported ``[(pid, create_time or None), …]`` (empty when none or closed).
        """
        with self._lock:
            return list(self._workers.get(key, ()))

    def snapshot(self) -> dict:
        """
        Current state (for the run monitor, the log and tests).
        :return: ``slots``, ``cores_per_slot``, ``running``, ``capacity``, ``held_total``, ``held`` (per key),
            ``peak_held``, ``grants``, ``reclaimed``, ``violations``.
        """
        with self._lock:
            return {"slots": self._slots, "cores_per_slot": self._per_slot, "running": self._running,
                    "capacity": self._capacity(), "held_total": self._held_total, "held": dict(self._held),
                    "peak_held": self._peak, "grants": self._grants, "reclaimed": self._reclaimed,
                    "violations": self._violations}


class _BudgetManager(BaseManager):
    """Manager whose server process holds the run's :class:`SpareCoreBudget`."""


_BudgetManager.register("SpareCoreBudget", SpareCoreBudget)


def start_budget_server(slots: int, cores_per_slot: int, mb_per_core: float = 0.0) -> Tuple[BaseManager, object]:
    """
    Start the budget server process (it exits when this process dies) and create the budget in it.
    :param slots: Shards run at once (``K``).
    :param cores_per_slot: Workers of each shard process (``W``).
    :param mb_per_core: Memory per borrowed core (MB).
    :return: ``(manager, proxy)``; the proxy is picklable (hand it to the shard processes); shut the manager down
        at the end of the run.
    """
    from dreamer.utils.mp_context import pool_context, start_parent_watchdog
    manager = _BudgetManager(ctx=pool_context())
    manager.start(initializer=start_parent_watchdog)
    return manager, manager.SpareCoreBudget(slots, cores_per_slot, mb_per_core)


#: Seconds a budget call may take before the client gives up and disables itself ("no spare cores").
RPC_TIMEOUT_S = 10.0


def _rpc_loop(budget, calls) -> None:
    """
    The client's call thread: run ``(method name, args, box, done)`` items on *budget* one by one.
    :param budget: The budget (proxy or object).
    :param calls: Queue of items; the result or the exception goes to ``box`` and ``done`` is set.
    """
    while True:
        name, args, box, done = calls.get()
        try:
            box[0] = getattr(budget, name)(*args)
        except BaseException as exc:     # handed to the caller
            box[1] = exc
        done.set()


class ElasticClient:
    """
    A shard process's handle on the budget.  Never raises: any error disables it ("no spare cores").
    Thread-safe (the pool's owner, its background thread and other pools of the process call it).

    Every budget call runs on one daemon thread of the client and is waited for at most ``rpc_timeout`` seconds:
    the pools call it under their lock, and a server that is alive but does not answer (swap thrash, SIGSTOP)
    would otherwise block the owner for ever (review 2026-12-24, N5).  A call that times out disables the client;
    whatever the server may still grant for it is reclaimed when the scheduler closes the key, so the budget's
    bound holds.
    """

    def __init__(self, budget, key: str, mb_per_core: float, max_extra: int, rpc_timeout: float = RPC_TIMEOUT_S):
        """
        :param budget: The budget (server proxy, or a :class:`SpareCoreBudget` in the same process).
        :param key: This shard attempt's key (opened by the scheduler).
        :param mb_per_core: Memory per borrowed core (MB).
        :param max_extra: Most cores this shard could ever borrow (``(K − 1) × W``); sizes the pool's call queue.
        :param rpc_timeout: Seconds a budget call may take (see the class docstring).
        """
        self._budget = budget
        self._rpc_timeout = float(rpc_timeout)
        self._calls = None
        self.key = key
        self.mb_per_core = float(mb_per_core or 0.0)
        self.max_extra = max(0, int(max_extra))
        self.held = 0
        self.enabled = True
        self._lock = threading.RLock()
        self._pools: Dict[int, frozenset] = {}
        self._ctimes: Dict[int, Optional[float]] = {}
        self._sent: Optional[frozenset] = None

    def _call(self, name: str, *args):
        """
        Run ``budget.<name>(*args)`` on the client's call thread and wait at most ``rpc_timeout`` seconds.
        :param name: The budget method.
        :param args: Its arguments.
        :raises TimeoutError: When it did not answer in time.
        :return: Its result (its exception is raised here).
        """
        import queue
        if self._calls is None:
            self._calls = queue.SimpleQueue()
            threading.Thread(target=_rpc_loop, args=(self._budget, self._calls), name="elastic-budget-rpc",
                             daemon=True).start()
        box = [None, None]
        done = threading.Event()
        self._calls.put((name, args, box, done))
        if not done.wait(self._rpc_timeout):
            raise TimeoutError(f"budget call {name} did not answer in {self._rpc_timeout} s")
        if box[1] is not None:
            raise box[1]
        return box[0]

    @property
    def extra_mb(self) -> float:
        """
        :return: Memory (MB) that came with the cores held now.
        """
        return self.held * self.mb_per_core

    def borrow(self, n: int) -> int:
        """
        Ask for up to *n* cores.
        :param n: Cores wanted.
        :return: Cores granted (0 when disabled or on any error).
        """
        with self._lock:
            if not self.enabled or n <= 0:
                return 0
            try:
                got = int(self._call("acquire", self.key, int(n)))
            except Exception:
                self.enabled = False
                return 0
            self.held += got
            return got

    def give_back(self, n: int) -> int:
        """
        Give back up to *n* held cores.
        :param n: Cores to give back.
        :return: Cores given back (on an error the local count is dropped anyway: the scheduler reclaims them).
        """
        with self._lock:
            n = max(0, min(int(n), self.held))
            if n == 0:
                return 0
            self.held -= n
            if not self.enabled:
                return 0
            try:
                return int(self._call("release", self.key, n))
            except Exception:
                self.enabled = False
                return 0

    def note_workers(self, owner: int, pids) -> None:
        """
        Report the worker pids of one pool of this process (all pools' pids go to the budget, on change only).
        :param owner: The pool's id.
        :param pids: Its current worker pids (empty: the pool closed).
        """
        pids = frozenset(int(p) for p in pids)
        with self._lock:
            if pids:
                self._pools[owner] = pids
            else:
                self._pools.pop(owner, None)
            union = frozenset().union(*self._pools.values()) if self._pools else frozenset()
            if not self.enabled or union == self._sent:
                return
            for pid in union - set(self._ctimes):
                self._ctimes[pid] = _create_time(pid)
            for pid in set(self._ctimes) - union:
                del self._ctimes[pid]
            try:
                self._call("set_workers", self.key, [(p, self._ctimes[p]) for p in sorted(union)])
                self._sent = union
            except Exception:
                self.enabled = False

    def give_back_all(self) -> int:
        """
        :return: Cores given back (see :meth:`give_back`).
        """
        return self.give_back(self.held)


def _create_time(pid: int) -> Optional[float]:
    """
    :param pid: A process id.
    :return: Its start time (identifies it against pid reuse), or ``None`` without ``psutil`` / when it is gone.
    """
    try:
        import psutil
        return psutil.Process(pid).create_time()
    except Exception:
        return None


def worker_alive(pid: int, create_time: Optional[float]) -> bool:
    """
    :param pid: A reported worker pid.
    :param create_time: Its start time as reported (``None``: unknown).
    :return: Whether that very process still runs (not a zombie; a reused pid does not count).
    """
    try:
        import psutil
    except ImportError:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    try:
        proc = psutil.Process(pid)
        if create_time is not None and abs(proc.create_time() - create_time) > 0.01:
            return False
        return proc.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def reap_workers(workers, wait_s: float, kill_wait_s: float = 5.0) -> List[int]:
    """
    Wait until the reported *workers* are gone; SIGKILL those still alive after *wait_s* seconds (only when their
    identity is known — never a reused pid) and wait up to *kill_wait_s* more.
    :param workers: ``[(pid, create_time or None), …]``.
    :param wait_s: Seconds to let them exit on their own (their parent watchdog).
    :param kill_wait_s: Seconds to wait after the SIGKILL.
    :return: Pids that were killed.
    """
    import signal
    import time
    workers = list(workers)
    deadline = time.monotonic() + max(0.0, wait_s)
    while time.monotonic() < deadline and any(worker_alive(p, t) for p, t in workers):
        time.sleep(0.05)
    killed = []
    for p, t in workers:
        if t is not None and worker_alive(p, t):
            try:
                os.kill(p, signal.SIGKILL)
                killed.append(p)
            except OSError:
                pass
    deadline = time.monotonic() + max(0.0, kill_wait_s)
    while killed and time.monotonic() < deadline and any(worker_alive(p, t) for p, t in workers):
        time.sleep(0.05)
    return killed


_client: Optional[ElasticClient] = None


def install(client: Optional[ElasticClient]) -> None:
    """
    Install this process's client (the shard process initializer does it).
    :param client: The client, or ``None``.
    """
    global _client
    _client = client


def uninstall() -> None:
    """Remove this process's client."""
    install(None)


def installed() -> Optional[ElasticClient]:
    """
    :return: This process's client, or ``None`` (not a shard process of an elastic run).
    """
    return _client
