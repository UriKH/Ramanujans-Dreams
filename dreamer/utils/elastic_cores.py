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
  a worker.  Pools do not give cores back otherwise (no shrink while busy).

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
import threading
from multiprocessing.managers import BaseManager
from typing import Dict, Optional, Tuple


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


class ElasticClient:
    """
    A shard process's handle on the budget.  Never raises: any error disables it ("no spare cores").
    Used from one thread (the pool's owner).
    """

    def __init__(self, budget, key: str, mb_per_core: float, max_extra: int):
        """
        :param budget: The budget (server proxy, or a :class:`SpareCoreBudget` in the same process).
        :param key: This shard attempt's key (opened by the scheduler).
        :param mb_per_core: Memory per borrowed core (MB).
        :param max_extra: Most cores this shard could ever borrow (``(K − 1) × W``); sizes the pool's call queue.
        """
        self._budget = budget
        self.key = key
        self.mb_per_core = float(mb_per_core or 0.0)
        self.max_extra = max(0, int(max_extra))
        self.held = 0
        self.enabled = True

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
        if not self.enabled or n <= 0:
            return 0
        try:
            got = int(self._budget.acquire(self.key, int(n)))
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
        n = max(0, min(int(n), self.held))
        if n == 0:
            return 0
        self.held -= n
        if not self.enabled:
            return 0
        try:
            return int(self._budget.release(self.key, n))
        except Exception:
            self.enabled = False
            return 0

    def give_back_all(self) -> int:
        """
        :return: Cores given back (see :meth:`give_back`).
        """
        return self.give_back(self.held)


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
