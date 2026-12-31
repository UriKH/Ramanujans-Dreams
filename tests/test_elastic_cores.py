"""Tests for elastic cores (R23 / R84 item 1): spare cores of finished shards go to the running shards' eval pools.

Why: on Zeus job 5031402 (kite CMF, 128 cores, 56 shards, 18 × 7 workers) the CPU fell from 97 % to 69/40/19/10/5 %
in the last 5 h, because the last shards — in long micro-climbs on 7 workers each — could not use the cores of the
shards that had finished.  With elastic cores, once no shard is queued, a finished shard's cores go to a spare budget
(owned by the run's main process) that the running shards' eval pools borrow from when they have queued work.

Coverage:
  - SpareCoreBudget (in process): capacity = (slots − running) × cores per slot; acquire never exceeds it, nor
    the fair share per call; release / close return tokens exactly once; closed and unknown keys get nothing;
    ``running`` may never grow (it would lend cores a starting shard needs); many threads hammering it keep the
    invariant.
  - Budget server (Manager process): the same calls across processes; many processes hammer it with random
    timing while some are SIGKILLed mid-call; the held total never exceeds the capacity (server-side check and an
    independent check from the clients' own hold intervals), killed clients' tokens come back when their keys are
    closed, and the server keeps answering (no deadlock).  It exits when the process that started it dies.
  - ElasticClient: borrows / gives back, never raises — a dead server means "no spare cores".
  - ResilientPool(elastic=True): grows beyond its own share only when its queue holds more tasks than workers,
    never beyond what the budget grants, gives everything back when closed, shrunk, or a worker dies; memory caps
    the growth (granted memory per core is added to the pool's budget); a pool without ``elastic`` never borrows.
  - run_shards end to end (real shard processes, synthetic tasks): after the queue empties a running shard's pool
    grows; busy eval workers of all shards together never exceed K × W (from the tasks' own run intervals and from
    process sampling); a shard SIGKILLed while holding borrowed cores returns them (its restart borrows again) and
    the run finishes; elastic off borrows nothing.
  - Micro-climb (real 2F1 log(2) shard): its wide batches run on the borrowed workers.
  - Rows (real 2F1 log(2) SA run, 3 shards, 2 at a time, micro-climb on): byte-identical with elastic on (and cores
    really lent), off, and sequentially.
  - Parent watchdog: a worker whose parent died before the watchdog started still exits (bug found here).
  - Review 2026-12-23 (``context/investigations/search_speed/review/parallelism/``): a memory shrink gives the
    borrowed cores back only after the old workers exited and runs at most workers + 1 tasks on the old executor
    (F1); the first grant is the fair share (F6); an idle pool returns borrowed cores while open, after its extra
    workers exited (F4); a SIGKILLed shard's key is closed only after its orphaned workers — one stuck in a
    GIL-holding C call — are gone (F3).

The cross-process stress test runs 3 rounds by default; ``RD_ELASTIC_STRESS_ROUNDS=N`` runs N.
"""

from __future__ import annotations

import glob
import math
import multiprocessing as mp
import os
import random
import signal
import threading
import time

import psutil
import pytest

from dreamer.configs import config
from dreamer.configs.system import sys_config
from dreamer.utils import elastic_cores as ec


# ---------------------------------------------------------------------------
# SpareCoreBudget (in process)
# ---------------------------------------------------------------------------

class TestBudget:
    """The token arithmetic: capacity = (slots − running) × cores per slot; Σ held ≤ capacity always."""

    def test_no_spare_while_all_slots_run(self):
        """A new budget lends nothing: every slot is running (the scheduler lowers ``running`` as slots free)."""
        b = ec.SpareCoreBudget(slots=3, cores_per_slot=4)
        b.open("a")
        assert b.acquire("a", 5) == 0
        assert b.snapshot()["capacity"] == 0

    def test_freed_slots_become_capacity_and_fair_share_per_call(self):
        """Two freed slots of 4 cores = 8 spare; one call takes at most ceil(free / running), later calls more."""
        b = ec.SpareCoreBudget(slots=4, cores_per_slot=4)
        for k in ("a", "b"):
            b.open(k)
        b.set_running(2)
        assert b.snapshot()["capacity"] == 8
        assert b.acquire("a", 100) == 4          # fair share: ceil(8 / 2)
        assert b.acquire("b", 1) == 1
        assert b.acquire("a", 100) == 2          # ceil(3 free / 2)
        assert b.acquire("b", 100) == 1          # the last free core
        assert b.acquire("a", 100) == 0
        s = b.snapshot()
        assert s["held_total"] == 8 == s["capacity"] and s["held"] == {"a": 6, "b": 2}
        assert s["violations"] == 0 and s["peak_held"] == 8

    def test_release_and_close_return_tokens_once(self):
        """release returns at most what the key holds; close reclaims the rest and blocks the key for good."""
        b = ec.SpareCoreBudget(slots=2, cores_per_slot=3)
        b.open("a")
        b.set_running(1)
        assert b.acquire("a", 3) == 3
        assert b.release("a", 1) == 1
        assert b.release("a", 10) == 2           # never more than held
        assert b.release("a", 1) == 0
        assert b.acquire("a", 2) == 2
        assert b.close("a") == 2                 # reclaimed
        assert b.close("a") == 0                 # not twice
        assert b.acquire("a", 1) == 0            # a closed key gets nothing (a late call of a dead shard)
        assert b.snapshot()["held_total"] == 0 and b.snapshot()["reclaimed"] == 2

    def test_unknown_key_and_bad_counts(self):
        """A key the scheduler never opened gets nothing; n <= 0 is a no-op."""
        b = ec.SpareCoreBudget(slots=2, cores_per_slot=3)
        b.set_running(0)
        assert b.acquire("ghost", 2) == 0
        b.open("a")
        assert b.acquire("a", 0) == 0 and b.acquire("a", -3) == 0 and b.release("a", -1) == 0

    def test_running_may_not_grow(self):
        """More running shards than before would shrink the capacity below what is lent: refused."""
        b = ec.SpareCoreBudget(slots=3, cores_per_slot=2)
        b.set_running(2)
        b.set_running(2)                         # same count: fine (a dead shard restarted in its own slot)
        with pytest.raises(ValueError):
            b.set_running(3)
        with pytest.raises(ValueError):
            ec.SpareCoreBudget(slots=0, cores_per_slot=2)

    def test_memory_per_core(self):
        """Memory travels with the cores: the scheduler gives each granted core its slot's memory per core."""
        assert ec.SpareCoreBudget(slots=2, cores_per_slot=4, mb_per_core=250.0).mb_per_core() == 250.0

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_threads_hammering_never_exceed(self, seed):
        """16 threads acquire / release / get closed at random; Σ held never exceeds the capacity (checked under
        the budget's lock by the budget itself, and by an observer thread on every snapshot)."""
        rng = random.Random(seed)
        b = ec.SpareCoreBudget(slots=6, cores_per_slot=3)
        keys = [f"k{i}" for i in range(16)]
        for k in keys:
            b.open(k)
        b.set_running(2)                         # 12 spare
        stop = threading.Event()
        bad = []

        def worker(k, r):
            held = 0
            while not stop.is_set():
                if r.random() < 0.6:
                    held += b.acquire(k, r.randint(1, 5))
                else:
                    held -= b.release(k, r.randint(0, held + 1))
                time.sleep(r.random() * 1e-4)

        def observer():
            while not stop.is_set():
                s = b.snapshot()
                if s["held_total"] > s["capacity"] or s["held_total"] != sum(s["held"].values()):
                    bad.append(s)

        threads = [threading.Thread(target=worker, args=(k, random.Random(rng.random()))) for k in keys]
        threads.append(threading.Thread(target=observer))
        for t in threads:
            t.start()
        time.sleep(0.5)
        for k in keys[:5]:                       # "dead" shards: their tokens come back
            b.close(k)
        b.set_running(1)                         # one more slot freed mid-run
        time.sleep(0.5)
        stop.set()
        for t in threads:
            t.join()
        s = b.snapshot()
        assert not bad and s["violations"] == 0 and s["peak_held"] <= s["capacity"]
        assert s["grants"] > 100                 # it was really exercised
        for k in keys[5:]:
            b.close(k)
        assert b.snapshot()["held_total"] == 0


# ---------------------------------------------------------------------------
# Budget server across processes (module-level targets: spawned processes import this module)
# ---------------------------------------------------------------------------

_WAIT, _GO, _STOP = 0, 1, 2     # phases of the stress test, in a RawValue: no lock a SIGKILLed client could keep


def _hammer(proxy, key, phase, seed, log_path):
    """Acquire / release at random while *phase* is ``_GO``, logging each hold interval ``t_got t_released n``.
    Creating the log file tells the test this client is up."""
    r = random.Random(seed)
    held = []
    end = time.time() + 150                      # never outlive a test that died
    with open(log_path, "a", buffering=1) as log:
        while phase.value == _WAIT and time.time() < end:
            time.sleep(0.005)
        while phase.value == _GO and time.time() < end:
            if r.random() < 0.6 or not held:
                got = proxy.acquire(key, r.randint(1, 4))
                if got:
                    held.append((time.time(), got))
            else:
                t0, n = held.pop(r.randrange(len(held)))
                t1 = time.time()                 # before the release: [t0, t1] lies inside the real hold
                proxy.release(key, n)
                log.write(f"{t0} {t1} {n}\n")
            time.sleep(r.random() * 2e-3)
        for t0, n in held:
            t1 = time.time()
            proxy.release(key, n)
            log.write(f"{t0} {t1} {n}\n")


def _max_overlap(intervals):
    """Largest Σ n over intervals alive at one instant (intervals are inner bounds of the real holds)."""
    events = sorted([(t0, n) for t0, _t1, n in intervals] + [(t1, -n) for _t0, t1, n in intervals],
                    key=lambda e: (e[0], e[1]))     # at a tie, releases first
    cur = peak = 0
    for _t, d in events:
        cur += d
        peak = max(peak, cur)
    return peak


@pytest.mark.timeout(180)
@pytest.mark.parametrize("round_", range(int(os.environ.get("RD_ELASTIC_STRESS_ROUNDS", "3"))))
def test_server_stress_with_sigkilled_clients(tmp_path, round_):
    """8 processes hammer the budget server with random timing; 3 are SIGKILLed mid-run (maybe inside a call).
    Σ held never exceeds the capacity (server check and the clients' hold intervals), the killed clients' tokens
    return when their keys are closed, the survivors then borrow again, and the server still answers."""
    manager, proxy = ec.start_budget_server(slots=4, cores_per_slot=3, mb_per_core=0.0)
    procs = {}
    try:
        ctx = mp.get_context("spawn")
        phase = ctx.RawValue("i", _WAIT)
        keys = [f"c{i}" for i in range(8)]
        for k in keys:
            proxy.open(k)
        proxy.set_running(1)                     # 9 spare
        logs = {k: tmp_path / f"{k}.log" for k in keys}
        procs = {k: ctx.Process(target=_hammer, args=(proxy, k, phase, 1000 * round_ + i, str(logs[k])))
                 for i, k in enumerate(keys)}
        for p in procs.values():
            p.start()
        deadline = time.time() + 90
        while not all(path.exists() for path in logs.values()):     # all up, so the kills land mid-hammering
            assert time.time() < deadline, "clients did not start"
            time.sleep(0.01)
        phase.value = _GO
        rng = random.Random(round_)
        victims = rng.sample(keys, 3)
        time.sleep(1.5 + rng.random())
        for k in victims:
            os.kill(procs[k].pid, signal.SIGKILL)
            time.sleep(rng.random() * 0.3)
        for k in victims:
            procs[k].join(30)
            proxy.close(k)                       # what run_shards does once a shard process died
        # the dead clients may have held all 9 cores: only now are the survivors sure to get grants again
        grants_at_close = proxy.snapshot()["grants"]
        samples = []
        deadline = time.time() + 30
        while not samples or (samples[-1]["grants"] <= grants_at_close + 50 and time.time() < deadline):
            time.sleep(0.01)
            samples.append(proxy.snapshot())
        phase.value = _STOP
        for p in procs.values():
            p.join(30)
        assert [procs[k].exitcode for k in keys if k not in victims] == [0] * 5
        assert samples[-1]["grants"] > grants_at_close + 50, samples[-1]
        s = proxy.snapshot()
        assert s["violations"] == 0 and s["peak_held"] <= s["capacity"] == 9
        assert all(x["held_total"] <= x["capacity"] for x in samples)
        assert s["held_total"] == 0, s           # survivors released, victims' tokens reclaimed
        intervals = []
        for path in glob.glob(str(tmp_path / "*.log")):
            for line in open(path):
                parts = line.split()
                if len(parts) == 3:
                    intervals.append((float(parts[0]), float(parts[1]), int(parts[2])))
        assert intervals and _max_overlap(intervals) <= 9
        proxy.open("after")
        assert proxy.acquire("after", 9) == 9    # no deadlock, nothing leaked
    finally:
        for p in procs.values():
            p.kill()
        manager.shutdown()


def _main_that_dies(q):
    """A stand-in for the run's main process: start a budget server, report its pid, then wait to be killed."""
    manager, proxy = ec.start_budget_server(slots=2, cores_per_slot=2)
    proxy.open("x")
    proxy.set_running(1)
    q.put((manager._process.pid, proxy))
    time.sleep(120)


@pytest.mark.timeout(120)
def test_server_exits_with_its_owner_and_clients_fail_safe():
    """When the process that started the server dies (SIGKILL), the server exits, and a client then gets no spare
    cores instead of an exception or a hang."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    owner = ctx.Process(target=_main_that_dies, args=(q,))
    owner.start()
    server_pid, proxy = q.get(timeout=60)
    client = ec.ElasticClient(proxy, "x", mb_per_core=0.0, max_extra=2)
    assert client.borrow(2) == 2
    os.kill(owner.pid, signal.SIGKILL)
    owner.join(10)
    deadline = time.time() + 15
    while psutil.pid_exists(server_pid) and time.time() < deadline:
        try:
            if psutil.Process(server_pid).status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.NoSuchProcess:
            break
        time.sleep(0.2)
    alive = psutil.pid_exists(server_pid) and psutil.Process(server_pid).status() != psutil.STATUS_ZOMBIE
    assert not alive, "budget server outlived its owner"
    t0 = time.time()
    assert client.borrow(2) == 0 and client.give_back_all() == 0
    assert time.time() - t0 < 10
    assert not client.enabled


def _late_watchdog_grandchild():
    """Start the parent watchdog only after 3 s — by then the parent is already dead."""
    time.sleep(3.0)
    from dreamer.utils.mp_context import start_parent_watchdog
    start_parent_watchdog(interval=0.2)
    time.sleep(120)


def _parent_of_late_grandchild(q):
    from dreamer.utils.mp_context import pool_context
    p = pool_context().Process(target=_late_watchdog_grandchild)
    p.start()
    q.put(p.pid)
    time.sleep(120)


@pytest.mark.timeout(120)
def test_watchdog_started_after_parent_died_still_exits():
    """Found by the SIGKILL test below: an eval worker that the pool had just started (to use borrowed cores) was
    still importing when its shard process was killed, so its watchdog started with the dead parent already gone
    and took the new parent (launchd / a subreaper) as "the parent" — it never exited, and kept the run's main
    process from exiting.  The watchdog must know the parent that started it (``multiprocessing.parent_process``)."""
    from dreamer.utils.mp_context import pool_context
    ctx = pool_context()
    q = ctx.Queue()
    parent = ctx.Process(target=_parent_of_late_grandchild, args=(q,))
    parent.start()
    grandchild = q.get(timeout=60)
    time.sleep(0.5)
    os.kill(parent.pid, signal.SIGKILL)
    parent.join(10)
    deadline = time.time() + 20
    def alive():
        try:
            return psutil.Process(grandchild).status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False
    while alive() and time.time() < deadline:
        time.sleep(0.2)
    still = alive()
    if still:
        psutil.Process(grandchild).kill()
    assert not still, "a worker whose parent died before its watchdog started never exits"


class TestClient:
    def test_borrow_give_back_and_memory(self):
        """The client tracks what it holds and the memory that came with it."""
        b = ec.SpareCoreBudget(slots=3, cores_per_slot=2, mb_per_core=100.0)
        b.open("k")
        b.set_running(1)
        c = ec.ElasticClient(b, "k", mb_per_core=100.0, max_extra=4)
        assert c.borrow(3) == 3 and c.held == 3 and c.extra_mb == 300.0
        assert c.give_back(1) == 1 and c.held == 2
        assert c.give_back_all() == 2 and c.held == 0 and b.snapshot()["held_total"] == 0

    def test_errors_mean_no_spare(self):
        """Any error talking to the budget disables the client: it lends nothing and never raises."""
        class Broken:
            def acquire(self, *a):
                raise ConnectionRefusedError
            release = acquire
        c = ec.ElasticClient(Broken(), "k", mb_per_core=0.0, max_extra=4)
        assert c.borrow(2) == 0 and not c.enabled and c.give_back_all() == 0

    def test_install_and_uninstall(self):
        """The shard process installs its client once; pools find it with installed()."""
        b = ec.SpareCoreBudget(slots=2, cores_per_slot=2)
        c = ec.ElasticClient(b, "k", 0.0, 2)
        try:
            ec.install(c)
            assert ec.installed() is c
        finally:
            ec.uninstall()
        assert ec.installed() is None


# ---------------------------------------------------------------------------
# ResilientPool(elastic=True)  (the pytest process plays the shard process)
# ---------------------------------------------------------------------------

def _sleep_pid(seconds):
    time.sleep(seconds)
    return os.getpid()


@pytest.fixture
def elastic_budget(monkeypatch):
    """A budget with 4 spare cores and an installed client; borrowing re-checked on every submit."""
    monkeypatch.setattr(sys_config, "POOL_BORROW_INTERVAL_S", 0.0)
    b = ec.SpareCoreBudget(slots=3, cores_per_slot=2, mb_per_core=50.0)
    b.open("me")
    b.set_running(1)
    c = ec.ElasticClient(b, "me", mb_per_core=50.0, max_extra=4)
    ec.install(c)
    yield b, c
    ec.uninstall()


class TestElasticPool:
    def test_grows_with_backlog_and_gives_back_on_close(self, elastic_budget):
        """2 workers + 4 spare cores and a backlog: the pool grows to 6 and runs on 6 processes; close returns all."""
        from dreamer.utils.resilient_pool import ResilientPool
        b, c = elastic_budget
        pool = ResilientPool(2, elastic=True, name="eval pool")
        try:
            pids = set(pool.imap_unordered(_sleep_pid, [0.3] * 30))
            assert pool._processes == 6 and pool.borrowed == 4 and len(pids) == 6
            assert b.snapshot()["held_total"] == 4
        finally:
            pool.close()
            pool.join()
        assert b.snapshot()["held_total"] == 0 and c.held == 0

    def test_no_backlog_no_borrow(self, elastic_budget):
        """Work that fits the pool's own workers borrows nothing (spare cores stay for shards that need them)."""
        from dreamer.utils.resilient_pool import ResilientPool
        b, _c = elastic_budget
        with ResilientPool(2, elastic=True, name="eval pool") as pool:
            for _ in range(5):
                [r.get() for r in [pool.apply_async(_sleep_pid, (0.05,)) for _ in range(2)]]
            assert pool.borrowed == 0 and pool._processes == 2
        assert b.snapshot()["grants"] == 0

    def test_not_elastic_never_borrows(self, elastic_budget):
        """Only pools created with elastic=True (the eval pools) borrow."""
        from dreamer.utils.resilient_pool import ResilientPool
        b, _c = elastic_budget
        with ResilientPool(2, name="other") as pool:
            list(pool.imap_unordered(_sleep_pid, [0.05] * 20))
            assert pool.borrowed == 0 and pool._processes == 2
        assert b.snapshot()["grants"] == 0

    def test_terminate_gives_back(self, elastic_budget):
        """A terminated pool (the shard's search raised) returns its borrowed cores too."""
        from dreamer.utils.resilient_pool import ResilientPool
        b, _c = elastic_budget
        pool = ResilientPool(2, elastic=True, name="eval pool")
        list(pool.imap_unordered(_sleep_pid, [0.1] * 20))
        assert pool.borrowed > 0
        pool.terminate()
        assert b.snapshot()["held_total"] == 0

    def test_worker_death_gives_back(self, elastic_budget):
        """A worker death halves the pool and returns every borrowed core (memory trouble: do not hold spares)."""
        from dreamer.utils.resilient_pool import ResilientPool
        b, _c = elastic_budget
        with ResilientPool(2, elastic=True, name="eval pool", on_death=lambda fn, a: -1) as pool:
            list(pool.imap_unordered(_sleep_pid, [0.1] * 20))
            assert pool.borrowed > 0
            assert pool.apply_async(os._exit, (1,)).get() == -1
            assert pool.borrowed == 0 and b.snapshot()["held_total"] == 0
            assert len(list(pool.imap_unordered(_sleep_pid, [0.01] * 4))) == 4   # still works

    def test_memory_caps_growth(self, monkeypatch):
        """Memory-aware: borrowed cores bring their memory (300 MB each here) and the pool keeps only the workers
        that fit; the rest go straight back."""
        from dreamer.utils import memory_budget
        from dreamer.utils.resilient_pool import ResilientPool
        monkeypatch.setattr(sys_config, "POOL_BORROW_INTERVAL_S", 0.0)
        monkeypatch.setattr(sys_config, "MEMORY_AWARE_WORKERS", True)
        monkeypatch.setattr(sys_config, "POOL_SLOW_START", 0)
        monkeypatch.setattr(sys_config, "MEMORY_RESERVE_MB", 100)
        # The pool's own share fits exactly its 2 workers of 500 MB (peak 400 MB x 1.25).
        monkeypatch.setattr(memory_budget, "available_memory_mb", lambda: 100.0 + 2 * 500.0)
        monkeypatch.setattr(memory_budget, "per_worker_mb", lambda: 500.0)
        monkeypatch.setattr(memory_budget, "rss_mb", lambda pids: 0.0)
        b = ec.SpareCoreBudget(slots=3, cores_per_slot=2, mb_per_core=300.0)
        b.open("me")
        b.set_running(1)
        ec.install(ec.ElasticClient(b, "me", mb_per_core=300.0, max_extra=4))
        try:
            with ResilientPool(2, elastic=True, name="eval pool") as pool:
                pool.peak_worker_mb = 400.0
                list(pool.imap_unordered(_sleep_pid, [0.1] * 30))
                # 4 granted cores bring 1200 MB: (1100 + 1200 - 100 - 2 x 500 committed) // 500 = 2 workers fit,
                # 2 cores go back; then 2 more bring 600 MB, but 4 live workers need 2000 MB: none fits.
                assert pool.borrowed == 2 and pool._processes == 4
                assert b.snapshot()["held_total"] == 2
            assert b.snapshot()["held_total"] == 0
        finally:
            ec.uninstall()


def _wait_borrowed(pool, handles, n, timeout=30.0):
    """Drive the pool (``ready()`` is a wait point) until it borrowed *n* cores and runs that many processes."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        [h.ready() for h in handles]
        procs = getattr(pool._executor, "_processes", None) or {}
        if pool.borrowed >= n and sum(1 for p in procs if _live(p)) >= pool._processes:
            return
        time.sleep(0.05)
    raise AssertionError(f"pool did not borrow {n} cores (borrowed {pool.borrowed})")


class TestShrinkWithBorrowedCores:
    """Review 2026-12-23, F1: a memory shrink gave the borrowed cores back *before* the old executor's workers (own
    + borrowed) had stopped, and that executor first ran every task of its call queue (sized for the elastic
    ceiling, K×W+1, none cancellable).  Another shard borrowed the returned cores meanwhile: more than K×W live
    workers (R47), and the shrink came late."""

    @pytest.fixture
    def two_shards(self, monkeypatch):
        """K = 3, W = 2 (K×W = 6): shard A (this process) and shard B open, one slot finished (2 spare cores)."""
        monkeypatch.setattr(sys_config, "POOL_BORROW_INTERVAL_S", 0.0)
        monkeypatch.setattr(sys_config, "MEMORY_AWARE_WORKERS", False)
        b = ec.SpareCoreBudget(slots=3, cores_per_slot=2)
        for k in ("A", "B"):
            b.open(k)
        b.set_running(2)
        ec.install(ec.ElasticClient(b, "A", 0.0, max_extra=4))
        yield b
        ec.uninstall()

    def test_cores_come_back_only_after_the_old_workers_exit(self, two_shards):
        """While A shrinks, B keeps borrowing: A's live workers + B's 2 own + B's borrowed never exceed 6."""
        from dreamer.utils.resilient_pool import ResilientPool
        b = two_shards
        pool = ResilientPool(2, name="A", elastic=True)
        try:
            rs = [pool.apply_async(_sleep_pid, (1.0,)) for _ in range(24)]
            _wait_borrowed(pool, rs, 2)
            old_pids = list(pool._executor._processes)
            def drain():                             # as in production: under the pool lock (from _pump)
                with pool._lock:
                    pool._shrink_drain(1, 0.0)
            th = threading.Thread(target=drain)
            th.start()
            b_held, over = 0, []
            while th.is_alive():
                b_held += b.acquire("B", 2)
                new = [] if pool._executor is None else list(getattr(pool._executor, "_processes", None) or {})
                a_live = sum(1 for p in set(old_pids) | set(new) if _live(p))
                if a_live + 2 + b_held > 6:
                    over.append((a_live, b_held))
                time.sleep(0.02)
            th.join()
            assert not over, f"(A live, B borrowed) above K×W = 6: {over[:5]}"
            for _ in range(2):                       # fair share with 2 running shards: 1 core per call
                b_held += b.acquire("B", 2)
            assert b_held == 2                       # the cores did come back, after the drain
            assert sorted(r.get() > 0 for r in rs) == [True] * 24
        finally:
            pool.close()
            pool.join()

    def test_old_executor_runs_only_its_running_tasks(self, two_shards):
        """The old executor runs at most its workers + 1 tasks during the drain (was: up to K×W+1 more)."""
        from dreamer.utils.resilient_pool import ResilientPool
        pool = ResilientPool(2, name="A", elastic=True)
        try:
            rs = [pool.apply_async(_sleep_pid, (0.5,)) for _ in range(30)]
            _wait_borrowed(pool, rs, 2)
            t_end = time.time() + 2.0                # steady state: the executor took all it will take
            while time.time() < t_end:
                [r.ready() for r in rs]
                time.sleep(0.02)
            old_pids = set(pool._executor._processes)
            done_before = sum(1 for r in rs if r._task.done or (r._task.future is not None and r._task.future.done()))
            workers = pool._processes
            with pool._lock:                         # as in production (from _pump)
                pool._shrink_drain(1, 0.0)
            pids = [r.get() for r in rs]
            ran_in_drain = sum(1 for p in pids if p in old_pids) - done_before
            assert ran_in_drain <= workers + 2, (ran_in_drain, workers)   # + 1 queued, + 1 for the count's race
            assert pool._processes == 1 and pool.borrowed == 0
        finally:
            pool.close()
            pool.join()


class TestFirstBorrow:
    """Review 2026-12-23, F6: the backlog was measured at the first submit beyond the workers (1 during a burst), so
    the first grant was 1 core and the pool ramped one grant per interval.  The first grant is now sized by the
    backlog seen when the owner waits, up to the budget's fair share."""

    def test_first_grant_is_the_fair_share(self, elastic_budget, monkeypatch):
        """4 spare cores, one running shard (fair share 4), 30 queued tasks, one grant per minute: it gets 4."""
        from dreamer.utils.resilient_pool import ResilientPool
        monkeypatch.setattr(sys_config, "POOL_BORROW_INTERVAL_S", 60.0)
        b, _c = elastic_budget
        with ResilientPool(2, elastic=True, name="eval pool") as pool:
            rs = [pool.apply_async(_sleep_pid, (0.1,)) for _ in range(30)]
            [r.get() for r in rs]
            assert pool.borrows == 1 and pool.borrowed == 4, (pool.borrows, pool.borrowed)
        assert b.snapshot()["held_total"] == 0


def _live_pool_pids(pool):
    return [p for p in (getattr(pool._executor, "_processes", None) or {}) if _live(p)]


class TestIdleGiveBack:
    """Review 2026-12-23, F4: a pool gave borrowed cores back only when it closed, shrank or lost a worker, so the
    first shard with a backlog kept every spare core idle through its serial phases.  Now a pool whose in-flight
    tasks stay at or below its own worker count for ``system.POOL_BORROW_IDLE_S`` returns them (its extra workers
    exit after their current task), also while nobody calls the pool."""

    def test_default(self):
        assert sys_config.POOL_BORROW_IDLE_S == 10.0

    def test_idle_pool_returns_borrowed_cores_while_open(self, elastic_budget, monkeypatch):
        """After a burst (4 borrowed) and 0.3 s without a backlog the cores go back while the pool stays open, its
        extra workers exit, and the next burst borrows again."""
        from dreamer.utils.resilient_pool import ResilientPool
        monkeypatch.setattr(sys_config, "POOL_BORROW_IDLE_S", 0.3, raising=False)
        b, c = elastic_budget
        pool = ResilientPool(2, elastic=True, name="eval pool")
        try:
            list(pool.imap_unordered(_sleep_pid, [0.1] * 40))
            assert pool.borrows >= 1
            deadline = time.time() + 15
            while time.time() < deadline and (b.snapshot()["held_total"] or len(_live_pool_pids(pool)) > 2):
                time.sleep(0.05)                     # nobody calls the pool meanwhile
            assert b.snapshot()["held_total"] == 0 and c.held == 0 and pool.borrowed == 0
            assert pool._processes == 2 and len(_live_pool_pids(pool)) <= 2
            assert sorted(pool.imap_unordered(_sleep_pid, [0.1] * 40)) and pool.borrowed > 0   # borrows again
        finally:
            pool.close()
            pool.join()
        assert b.snapshot()["held_total"] == 0

    def test_cores_go_back_only_after_the_extra_workers_exit(self, elastic_budget, monkeypatch):
        """Every give-back happens when the pool's live workers already fit the cores it keeps; tasks still
        running meanwhile finish normally."""
        from dreamer.utils.resilient_pool import ResilientPool
        monkeypatch.setattr(sys_config, "POOL_BORROW_IDLE_S", 0.3, raising=False)
        b, c = elastic_budget
        pool = ResilientPool(2, elastic=True, name="eval pool")
        seen = []
        real = c.give_back

        def spy(n):
            seen.append((len(_live_pool_pids(pool)), pool._requested + c.held - n))
            return real(n)
        c.give_back = spy
        try:
            list(pool.imap_unordered(_sleep_pid, [0.1] * 40))
            assert pool.borrowed == 4
            rs = [pool.apply_async(_sleep_pid, (1.0,)) for _ in range(2)]    # 2 <= own workers: idle condition
            time.sleep(2.0)
            assert [r.get() > 0 for r in rs] == [True, True] and pool.deaths == 0
            deadline = time.time() + 15
            while time.time() < deadline and b.snapshot()["held_total"]:
                time.sleep(0.05)
            assert b.snapshot()["held_total"] == 0 and seen
            assert all(live <= keep for live, keep in seen), seen
        finally:
            pool.close()
            pool.join()


# ---------------------------------------------------------------------------
# run_shards end to end with synthetic tasks (module-level: shard processes import this module)
# ---------------------------------------------------------------------------

def _busy(seconds, marker_dir, sid):
    """One eval task: sleep, and record (shard, pid, start, end) in its own file."""
    import uuid
    t0 = time.time()
    time.sleep(seconds)
    with open(os.path.join(marker_dir, f"busy-{uuid.uuid4().hex}"), "w") as f:
        f.write(f"{sid} {os.getpid()} {t0} {time.time()}")
    return os.getpid()


def _watchdog_init(marker_dir):
    """Eval worker initializer: the parent watchdog, and a ``worker-<pid>`` file so the test can count live workers
    whatever the start method (under forkserver they are the fork server's children, not the shard process's)."""
    from dreamer.utils.mp_context import start_parent_watchdog
    start_parent_watchdog(interval=0.2)
    open(os.path.join(marker_dir, f"worker-{os.getpid()}"), "w").close()


def task_elastic(sid, marker_dir, n_tasks, seconds, die_after_borrow=False):
    """A shard search: an elastic eval pool of TOTAL_CORES workers runs *n_tasks* sleeps of *seconds*.
    With *die_after_borrow* the first attempt SIGKILLs its own process once it holds both spare cores."""
    import functools
    from dreamer.utils.resilient_pool import ResilientPool
    first = not os.path.exists(os.path.join(marker_dir, f"{sid}.attempt"))
    with open(os.path.join(marker_dir, f"{sid}.attempt"), "a") as f:
        f.write("x")
    pool = ResilientPool(int(config.system.TOTAL_CORES), initializer=_watchdog_init, initargs=(marker_dir,),
                         elastic=True, name="eval pool")
    peak = 0
    try:
        for _pid in pool.imap_unordered(functools.partial(_busy, marker_dir=marker_dir, sid=sid),
                                        [seconds] * n_tasks):
            peak = max(peak, pool.borrowed)
            if die_after_borrow and first and pool.borrowed >= 2:
                with open(os.path.join(marker_dir, f"{sid}.killed"), "w") as f:
                    f.write(" ".join(str(p) for p in pool.monitor_info()["pids"]))
                os.kill(os.getpid(), signal.SIGKILL)
    finally:
        pool.close()
        pool.join()
    with open(os.path.join(marker_dir, f"{sid}.borrowed"), "a") as f:
        f.write(f"{peak}\n")
    return sid


def _busy_intervals(marker_dir):
    out = []
    for path in glob.glob(os.path.join(marker_dir, "busy-*")):
        sid, pid, t0, t1 = open(path).read().split()
        out.append((sid, int(pid), float(t0), float(t1)))
    return out


def _live(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def _sample_workers(stop, samples, marker_dir):
    """Count the live eval worker processes of all shards (``worker-<pid>`` files) every 20 ms."""
    while not stop.is_set():
        pids = [int(os.path.basename(p)[len("worker-"):]) for p in glob.glob(os.path.join(marker_dir, "worker-*"))]
        samples.append(sum(1 for p in pids if _live(p)))
        time.sleep(0.02)


@pytest.fixture(params=["spawn", "forkserver"])
def fast_borrow(request, monkeypatch):
    """Borrow on every submit, elastic cores on; under both start methods (macOS: spawn, Linux / Zeus: forkserver)."""
    import multiprocessing
    if request.param not in multiprocessing.get_all_start_methods():
        pytest.skip(f"{request.param} not available here")
    monkeypatch.setattr(sys_config, "POOL_START_METHOD", request.param)
    monkeypatch.setattr(sys_config, "POOL_BORROW_INTERVAL_S", 0.0)
    monkeypatch.setattr(config.search, "ANNEAL_ELASTIC_CORES", True)


@pytest.mark.timeout(240)
def test_run_shards_tail_grows_and_never_exceeds_allocation(tmp_path, fast_borrow):
    """K = 2 shards × W = 2 workers; one long shard and three short ones.  Once the short ones are done (queue empty)
    the long shard's pool borrows the free slot's 2 cores; at no instant do more than K × W = 4 eval tasks run, nor
    do more than 4 eval worker processes exist; the budget ends with nothing lent."""
    from dreamer.search.searchers import shard_concurrency as sc
    from dreamer.search.searchers.shard_concurrency import ShardPlan, run_shards
    plan = ShardPlan(concurrent=2, workers_per_shard=2, memory_mb_per_shard=None)
    jobs = [("long", ("long", str(tmp_path), 60, 0.25))] + [
        (f"s{i}", (f"s{i}", str(tmp_path), 4, 0.25)) for i in range(3)]
    stop, samples = threading.Event(), []
    sampler = threading.Thread(target=_sample_workers, args=(stop, samples, str(tmp_path)))
    sampler.start()
    try:
        out = run_shards(task_elastic, jobs, plan)
    finally:
        stop.set()
        sampler.join()
    assert out == {sid: "ok" for sid, _ in jobs}
    busy = _busy_intervals(str(tmp_path))
    assert len(busy) == 60 + 12
    peak = _max_overlap([(t0, t1, 1) for _s, _p, t0, t1 in busy])
    assert peak <= 4, f"{peak} eval tasks ran at once on a 4-core allocation"
    assert samples and 4 >= max(samples) >= 3, max(samples)     # >= 3: the sampler saw the grown pool
    assert int(open(tmp_path / "long.borrowed").read().split()[-1]) == 2
    assert len({p for s, p, *_ in busy if s == "long"}) > 2     # the long shard really ran on more workers
    snap = sc.LAST_ELASTIC_SNAPSHOT
    assert snap["held_total"] == 0 and snap["violations"] == 0 and snap["peak_held"] == 2


@pytest.mark.timeout(240)
def test_run_shards_elastic_off_borrows_nothing(tmp_path, fast_borrow, monkeypatch):
    """ANNEAL_ELASTIC_CORES = False: today's behaviour, every shard keeps its own W workers."""
    from dreamer.search.searchers.shard_concurrency import ShardPlan, run_shards
    monkeypatch.setattr(config.search, "ANNEAL_ELASTIC_CORES", False)
    plan = ShardPlan(concurrent=2, workers_per_shard=2, memory_mb_per_shard=None)
    jobs = [("long", ("long", str(tmp_path), 20, 0.1)), ("s0", ("s0", str(tmp_path), 2, 0.1))]
    assert run_shards(task_elastic, jobs, plan) == {"long": "ok", "s0": "ok"}
    assert open(tmp_path / "long.borrowed").read().split() == ["0"]
    assert len({p for s, p, *_ in _busy_intervals(str(tmp_path)) if s == "long"}) <= 2


@pytest.mark.timeout(240)
def test_sigkilled_shard_returns_its_borrowed_cores(tmp_path, fast_borrow):
    """The long shard borrows the free slot's cores and is then SIGKILLed: its tokens come back (its restart can
    borrow the same 2 cores again — with a leak it could not), its orphaned workers exit, and the run finishes."""
    from dreamer.search.searchers import shard_concurrency as sc
    from dreamer.search.searchers.shard_concurrency import ShardPlan, run_shards
    plan = ShardPlan(concurrent=2, workers_per_shard=2, memory_mb_per_shard=None)
    jobs = [("victim", ("victim", str(tmp_path), 40, 0.2, True)), ("s0", ("s0", str(tmp_path), 2, 0.2))]
    out = run_shards(task_elastic, jobs, plan)
    assert out == {"victim": "ok", "s0": "ok"}
    assert open(tmp_path / "victim.attempt").read() == "xx"
    assert open(tmp_path / "victim.borrowed").read().split() == ["2"]   # the restart borrowed both cores again
    snap = sc.LAST_ELASTIC_SNAPSHOT
    assert snap["held_total"] == 0 and snap["reclaimed"] >= 2 and snap["violations"] == 0
    orphans = [int(p) for p in open(tmp_path / "victim.killed").read().split()]
    deadline = time.time() + 10
    while time.time() < deadline and any(psutil.pid_exists(p) and psutil.Process(p).status() != psutil.STATUS_ZOMBIE
                                         for p in orphans):
        time.sleep(0.2)
    assert not any(psutil.pid_exists(p) and psutil.Process(p).status() != psutil.STATUS_ZOMBIE for p in orphans)


def _hold_the_gil(marker_dir):
    """An eval task stuck in one long C call that holds the GIL (as a long python-flint call can): the worker's
    parent watchdog thread cannot run, so the worker outlives its dead shard process."""
    open(os.path.join(marker_dir, f"stuck-{os.getpid()}"), "w").close()
    return sum(range(10 ** 13))


def _stuck_pids(marker_dir):
    return [int(os.path.basename(p)[len("stuck-"):]) for p in glob.glob(os.path.join(marker_dir, "stuck-*"))]


def task_orphan(sid, marker_dir):
    """Shard "victim", first attempt: start a GIL-holding eval task, then SIGKILL this shard process.  Its second
    attempt records whether that orphaned worker still lives.  Other shards just return."""
    from dreamer.utils.resilient_pool import ResilientPool
    first = not os.path.exists(os.path.join(marker_dir, f"{sid}.attempt"))
    with open(os.path.join(marker_dir, f"{sid}.attempt"), "a") as f:
        f.write("x")
    if sid != "victim":
        return sid
    if first:
        pool = ResilientPool(int(config.system.TOTAL_CORES), initializer=_watchdog_init, initargs=(marker_dir,),
                             elastic=True, name="eval pool")
        pool.apply_async(_hold_the_gil, (marker_dir,))
        deadline = time.time() + 60
        while not _stuck_pids(marker_dir) and time.time() < deadline:
            time.sleep(0.05)
        time.sleep(0.5)                            # well inside the C call
        os.kill(os.getpid(), signal.SIGKILL)
    alive = [p for p in _stuck_pids(marker_dir) if _live(p)]
    with open(os.path.join(marker_dir, f"{sid}.orphans"), "w") as f:
        f.write("alive" if alive else "gone")
    return sid


@pytest.mark.timeout(240)
def test_killed_shard_reclaims_only_after_its_workers_are_gone(tmp_path, fast_borrow, monkeypatch):
    """Review 2026-12-23, F3: a SIGKILLed shard's key was closed (its cores reused, the shard restarted) while its
    orphaned eval workers still ran — a worker in a long GIL-holding C call cannot run its parent watchdog.  The
    scheduler now waits for the dead shard's workers (bounded) and SIGKILLs stragglers before it closes the key."""
    from dreamer.search.searchers import shard_concurrency as sc
    from dreamer.search.searchers.shard_concurrency import ShardPlan, run_shards
    monkeypatch.setattr(sc, "ORPHAN_WAIT_S", 1.0, raising=False)
    plan = ShardPlan(concurrent=2, workers_per_shard=1, memory_mb_per_shard=None)
    jobs = [("victim", ("victim", str(tmp_path))), ("s0", ("s0", str(tmp_path)))]
    try:
        assert run_shards(task_orphan, jobs, plan) == {"victim": "ok", "s0": "ok"}
        assert open(tmp_path / "victim.attempt").read() == "xx"
        assert _stuck_pids(str(tmp_path))
        assert open(tmp_path / "victim.orphans").read() == "gone"
        assert sc.LAST_ELASTIC_SNAPSHOT["held_total"] == 0
    finally:
        for p in _stuck_pids(str(tmp_path)):        # never leave a CPU burner behind (before the fix)
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Real CMF: micro-climb uses the borrowed workers; rows unchanged
# ---------------------------------------------------------------------------

def _log2_setup(monkeypatch):
    from dreamer import log
    from dreamer.extraction.extractor import ShardExtractor
    from dreamer.loading import pFq

    monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", False)
    monkeypatch.setattr(config.extraction, "STRATEGY", "heuristic")
    monkeypatch.setattr(config.extraction, "IGNORE_DUPLICATE_SEARCHABLES", True)
    monkeypatch.setattr(config.extraction, "LOAD_SHARD_CACHE", False)
    monkeypatch.setattr(sys_config, "EXPORT_CMFS", None)
    monkeypatch.setattr(config.identification, "DEPTH_LADDER", (200,))
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", 30)
    monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
    # A short SA of a fixed shape: the legacy schedule stopped after 6 accepted moves (R87's 'target' default runs
    # to its walk budget, ~2x longer here, and its shard timing no longer leaves the last shard alone with queued
    # micro-climb walks on slow CI runners, so nothing is borrowed).  These tests check pools and rows, not the
    # schedule (tests/test_anneal_target_schedule.py).
    from dreamer.configs.search import LEGACY_ANNEAL_SETTINGS
    for knob, value in LEGACY_ANNEAL_SETTINGS.items():
        monkeypatch.setattr(config.search, knob, value)
    monkeypatch.setattr(config.search, "ANNEAL_MAX_ITERS", 6)
    monkeypatch.setattr(config.search, "ANNEAL_MAX_TOTAL_STEPS", 20)
    monkeypatch.setattr(config.search, "ENABLE_MICRO_HILL_CLIMB", True)
    monkeypatch.setattr(config.analysis, "STORE_TRAJECTORIES_SEPARATELY", False)
    l2 = log(2)
    return l2, ShardExtractor([l2], pFq(l2, 2, 1, -1).to_cmf()).extract()


@pytest.mark.timeout(600)
@pytest.mark.parametrize("schedule", [None, "rounds", "async"])
def test_micro_climb_batches_use_borrowed_workers(tmp_path, monkeypatch, schedule):
    """A real micro-climb (2F1 log(2) shard, after a short SA) on an elastic eval pool of 2 workers with 4 spare
    cores: its wide batches borrow, the pool grows beyond 2, and its walks run on more than 2 processes.  With the
    default schedule, and with ``search.MICRO_CLIMB_SCHEDULE`` 'rounds' (batches by ``imap_unordered``) and 'async'
    (R91, walk by walk by ``apply_async``) where that knob exists."""
    from dreamer.search.methods.flatland.geometry import FlatlandGeometry
    from dreamer.search.methods.flatland.parallel_eval import make_shared_eval_pool
    from dreamer.search.searchers.annealing_mod import run_annealing_shard
    from dreamer.search.searchers import micro_climb_finalize as mcf
    from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids

    l2, shards = _log2_setup(monkeypatch)
    monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
    monkeypatch.setattr(sys_config, "TOTAL_CORES", 2)
    monkeypatch.setattr(sys_config, "POOL_BORROW_INTERVAL_S", 0.0)
    if schedule is not None:
        if not hasattr(config.search, "MICRO_CLIMB_SCHEDULE"):
            pytest.skip("no search.MICRO_CLIMB_SCHEDULE (R91) in this tree")
        monkeypatch.setattr(config.search, "MICRO_CLIMB_SCHEDULE", schedule)
    shard = shards[0]
    monkeypatch.setattr(config.search, "ENABLE_MICRO_HILL_CLIMB", False)
    run_annealing_shard(shard, [l2], True)                    # rows to climb from (no elastic client installed)
    monkeypatch.setattr(config.search, "ENABLE_MICRO_HILL_CLIMB", True)
    # several ties -> a wide first batch: round to 0 decimals (R94 config knobs; the module constant before R94)
    if hasattr(config.search, "MICRO_CLIMB_TIE_BAND"):
        monkeypatch.setattr(config.search, "MICRO_CLIMB_TIE_BAND", None)
        monkeypatch.setattr(config.search, "MICRO_CLIMB_TIE_DECIMALS", 0)
    else:
        monkeypatch.setattr(mcf, "_TIE_DECIMALS", 0)

    b = ec.SpareCoreBudget(slots=3, cores_per_slot=2)
    b.open("me")
    b.set_running(1)
    ec.install(ec.ElasticClient(b, "me", 0.0, 4))
    try:
        cmf_id, shard_id, enc = derive_cmf_and_shard_ids(shard)
        start = shard.get_interior_point()
        pool, manager = make_shared_eval_pool(shard, start, 0)
        used = set()
        real_imap = pool.imap_unordered
        real_apply = pool.apply_async

        def spy(fn, it, chunksize=1):
            for res in real_imap(fn, it, chunksize):
                used.update(pool.monitor_info()["pids"])
                yield res

        def spy_apply(fn, args=(), *a, **kw):
            """The asynchronous micro-climb (R91) submits walk by walk."""
            handle = real_apply(fn, args, *a, **kw)
            used.update(pool.monitor_info()["pids"])
            return handle
        pool.imap_unordered = spy
        pool.apply_async = spy_apply
        try:
            mcf.finalize_best_trajectories(
                shard=shard, identified_consts=[l2], geom=FlatlandGeometry(shard), start=start, eval_pool=pool,
                cmf_id=cmf_id, shard_id=shard_id, shard_encoding_str=enc,
                output_path=os.path.join(str(tmp_path), f"{shard_id}.jsonl"))
            assert pool.borrowed > 0 and pool._processes > 2, (pool.borrowed, pool._processes)
            assert len(used) > 2
        finally:
            pool.close()
            pool.join()
            manager.shutdown()
        assert b.snapshot()["held_total"] == 0
    finally:
        ec.uninstall()


@pytest.mark.timeout(900)
def test_rows_identical_elastic_on_off_and_sequential(tmp_path, monkeypatch):
    """SimulatedAnnealingMod on 3 shards of the 2F1 log(2) CMF, 2 at a time (so the last shard runs alone and
    borrows), micro-climb on: byte-identical per-shard JSONL with elastic cores on, off, and one shard after
    another."""
    from dreamer.search.searchers import shard_concurrency as sc
    from dreamer.search.searchers.annealing_mod import SimulatedAnnealingMod

    monkeypatch.setattr(sys_config, "TOTAL_CORES", 4)
    monkeypatch.setattr(sys_config, "POOL_BORROW_INTERVAL_S", 0.0)
    texts, snaps = {}, {}
    for mode, k, elastic in (("sequential", 1, False), ("off", 2, False), ("on", 2, True)):
        out = tmp_path / mode
        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(out))
        monkeypatch.setattr(config.search, "ANNEAL_CONCURRENT_SHARDS", k)
        monkeypatch.setattr(config.search, "ANNEAL_ELASTIC_CORES", elastic)
        l2, shards = _log2_setup(monkeypatch)
        sc.LAST_ELASTIC_SNAPSHOT = None
        SimulatedAnnealingMod({l2: shards[:3]}, use_LIReC=True).execute()
        texts[mode] = {p.name: p.read_text() for p in sorted(out.glob("*.jsonl"))}
        snaps[mode] = sc.LAST_ELASTIC_SNAPSHOT
    assert len(texts["sequential"]) == 3
    assert sum(t.count("\n") for t in texts["sequential"].values()) > 10
    assert texts["off"] == texts["sequential"]
    assert texts["on"] == texts["sequential"]
    assert snaps["off"] is None and snaps["on"]["grants"] > 0, snaps     # "on" really lent cores


# ---------------------------------------------------------------------------
# Final concurrency review 2026-12-24 (context/investigations/search_speed/review/final_concurrency/)
# ---------------------------------------------------------------------------

def _reported_pids(client):
    """Spy on *client*'s worker-pid reports; return the set every reported pid is added to."""
    seen = set()
    real = client.note_workers

    def spy(owner, pids):
        pids = list(pids)
        seen.update(pids)
        return real(owner, pids)
    client.note_workers = spy
    return seen


def _pid_then_die(folder):
    """Record this worker's pid, then SIGKILL it (a poison task)."""
    open(os.path.join(folder, str(os.getpid())), "w").close()
    os.kill(os.getpid(), signal.SIGKILL)


class TestWorkerPidsReported:
    """Review 2026-12-24, N3: the pids orphan reclaim waits for missed a worker that CPython started to replace a
    recycled one (``max_tasks_per_child``) and the solo worker of ``_run_isolated``."""

    @pytest.mark.timeout(120)
    def test_replacement_worker_after_recycling(self, elastic_budget):
        from dreamer.utils.mp_context import start_method
        from dreamer.utils.resilient_pool import ResilientPool
        if start_method() == "fork":
            pytest.skip("max_tasks_per_child needs spawn/forkserver")
        _b, c = elastic_budget
        seen = _reported_pids(c)
        with ResilientPool(1, max_tasks_per_child=1, name="t") as pool:
            pids = [h.get() for h in [pool.apply_async(_sleep_pid, (1.0,)) for _ in range(2)]]
        assert len(set(pids)) == 2 and set(pids) <= seen, (pids, seen)

    @pytest.mark.timeout(120)
    def test_isolated_task_worker(self, elastic_budget, tmp_path):
        from dreamer.utils.resilient_pool import ResilientPool
        _b, c = elastic_budget
        seen = _reported_pids(c)
        with ResilientPool(2, on_death=lambda fn, a: "dead", name="t") as pool:
            assert pool.apply_async(_pid_then_die, (str(tmp_path),)).get() == "dead"
        ran = {int(p) for p in os.listdir(tmp_path)}
        assert len(ran) == 3 and ran <= seen, (ran, seen)     # two pool runs and the solo run


class _HangingBudget:
    """A budget server that is alive but never answers (swap thrash, SIGSTOP)."""

    def __init__(self):
        self.release_all = threading.Event()

    def _hang(self, *args):
        self.release_all.wait(60)
        return 0

    acquire = release = set_workers = _hang


class TestRpcTimeout:
    """Review 2026-12-24, N5: budget calls ran under the pool lock with no timeout; a server that does not answer
    blocked the owner for ever.  A call that times out now means "no spare cores" and disables the client."""

    def test_client_calls_time_out(self):
        b = _HangingBudget()
        c = ec.ElasticClient(b, "me", mb_per_core=50.0, max_extra=4, rpc_timeout=0.3)
        try:
            t0 = time.monotonic()
            assert c.borrow(2) == 0 and not c.enabled
            c.note_workers(1, [os.getpid()])
            assert c.give_back(1) == 0
            assert time.monotonic() - t0 < 3.0
        finally:
            b.release_all.set()

    @pytest.mark.timeout(120)
    def test_pool_does_not_block_on_a_silent_server(self, monkeypatch):
        from dreamer.utils.resilient_pool import ResilientPool
        monkeypatch.setattr(sys_config, "POOL_BORROW_INTERVAL_S", 0.0)
        b = _HangingBudget()
        ec.install(ec.ElasticClient(b, "me", mb_per_core=50.0, max_extra=4, rpc_timeout=0.3))
        try:
            t0 = time.monotonic()
            with ResilientPool(2, elastic=True, name="eval pool") as pool:
                assert sorted(pool.imap_unordered(_sleep_pid, [0.05] * 20))
                assert pool.borrowed == 0
            assert time.monotonic() - t0 < 60
        finally:
            ec.uninstall()
            b.release_all.set()


def _sigterm_shard_task(folder):
    """A shard search: an eval pool runs a task, then the shard waits; its finally blocks leave files behind."""
    from dreamer.utils.resilient_pool import ResilientPool
    try:
        with ResilientPool(1, name="eval pool") as pool:
            worker = pool.apply_async(_sleep_pid, (0.0,)).get()
            with open(os.path.join(folder, "started"), "w") as f:
                f.write(f"{os.getpid()} {worker}")
            time.sleep(60)
    finally:
        open(os.path.join(folder, "finally"), "w").close()


class TestSigtermInShardProcess:
    """Review 2026-12-24, N6: a PBS walltime kill (SIGTERM, then SIGKILL ~30 s later) ran no ``finally`` in a shard
    process (no SIGTERM handler), so the micro-climb's buffered rows were lost.  The shard process maps SIGTERM to
    ``SystemExit``."""

    @pytest.mark.timeout(120)
    def test_finally_blocks_run(self, tmp_path):
        import concurrent.futures as cf
        from dreamer.search.searchers import shard_concurrency as sc
        from dreamer.utils.mp_context import pool_context
        folder = str(tmp_path)
        ex = cf.ProcessPoolExecutor(1, mp_context=pool_context(), initializer=sc._shard_process_init,
                                    initargs=(config.export_configurations(), None))
        try:
            fut = ex.submit(_sigterm_shard_task, folder)
            started = os.path.join(folder, "started")
            deadline = time.monotonic() + 60
            while not os.path.exists(started) and time.monotonic() < deadline:
                time.sleep(0.05)
            time.sleep(0.2)
            shard, worker = (int(x) for x in open(started).read().split())
            os.kill(shard, signal.SIGTERM)
            exc = fut.exception(timeout=30)
            assert isinstance(exc, SystemExit), exc
            assert os.path.exists(os.path.join(folder, "finally"))
            deadline = time.monotonic() + 10
            while _live(worker) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not _live(worker)                  # the eval pool was shut down on the way out
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    def test_not_installed_in_the_main_process(self):
        """The handler is installed only in a child process (the pytest process calls the initializer too)."""
        from dreamer.search.searchers import shard_concurrency as sc
        before = signal.getsignal(signal.SIGTERM)
        sc._shard_process_init(config.export_configurations(), None)
        assert signal.getsignal(signal.SIGTERM) is before


class TestBackgroundThreadAndRetire:
    """Review 2026-12-24, N9: no pool thread under ``fork`` (borrowing is impossible there); a retired worker's pid
    that was reused by another process does not keep its core."""

    def test_no_thread_under_fork(self, elastic_budget, monkeypatch):
        import multiprocessing
        from dreamer.utils.resilient_pool import ResilientPool
        if "fork" not in multiprocessing.get_all_start_methods():
            pytest.skip("no fork here")
        monkeypatch.setattr(sys_config, "POOL_START_METHOD", "fork")
        pool = ResilientPool(2, elastic=True, name="forkpool")
        try:
            assert not [t for t in threading.enumerate() if t.name.startswith("forkpool")]
        finally:
            pool.terminate()

    def test_reused_pid_does_not_keep_the_core(self, elastic_budget):
        from concurrent.futures import Future
        from dreamer.utils.resilient_pool import ResilientPool
        b, c = elastic_budget
        pool = ResilientPool(2, elastic=True, name="eval pool")
        try:
            with pool._lock:
                assert c.borrow(1) == 1
                pool.borrowed = 1
                f = Future()
                f.set_result(os.getpid())            # "the retired worker" — its pid now names a live process
                pool._retiring = [f]
                pool._retire_ctimes = {os.getpid(): ec._create_time(os.getpid())}
                pool._advance_retire()
                assert pool.borrowed == 1            # the very process is alive: keep the core
                pool._retire_ctimes = {os.getpid(): 1.0}
                pool._advance_retire()
                assert pool.borrowed == 0 and c.held == 0   # a reused pid: the retired worker is gone
        finally:
            pool.terminate()


class TestPoolClosedReportsBorrowing:
    """The ``pool_closed`` event reports the borrowed cores: held at close and borrowed over the pool's life."""

    def _closed_fields(self, monkeypatch):
        from dreamer.utils.logger import Logger
        seen = []
        real = Logger.event.__func__

        def spy(cls, kind, msg, level=None, **fields):
            if kind == "pool_closed":
                seen.append(fields)
            return real(cls, kind, msg, level, **fields)
        monkeypatch.setattr(Logger, "event", classmethod(spy))
        return seen

    def test_borrowing_pool(self, elastic_budget, monkeypatch):
        from dreamer.utils.resilient_pool import ResilientPool
        seen = self._closed_fields(monkeypatch)
        pool = ResilientPool(2, elastic=True, name="eval pool")
        list(pool.imap_unordered(_sleep_pid, [0.2] * 30))
        held = pool.borrowed
        assert held > 0 and pool.borrowed_total >= held
        pool.close()
        pool.join()
        assert seen and seen[-1]["borrowed_at_close"] == held
        assert seen[-1]["borrowed_total"] == pool.borrowed_total >= held

    def test_pool_that_never_borrowed(self, monkeypatch):
        from dreamer.utils.resilient_pool import ResilientPool
        seen = self._closed_fields(monkeypatch)
        with ResilientPool(1, name="t") as pool:
            pool.apply_async(_sleep_pid, (0.0,)).get()
        assert seen[-1]["borrowed_at_close"] == 0 and seen[-1]["borrowed_total"] == 0
