"""
Tests for the asynchronous micro-climb schedule (R91).

``parallel_micro_climb(..., schedule="async")`` lets each climb take its next step as soon as its *own* candidates'
walks are back, instead of waiting for the slowest walk of a round.  It must be a pure scheduling change:

  - per anchor the result equals the round schedule (``schedule="rounds"``), on synthetic δ landscapes with random
    walk delays (many seeds, merged and unmerged) and on a real small CMF (log 2 shard of 2F1(−1), real walks);
  - no ray is walked twice — also when two climbs request the same ray while its walk is still running (in-flight
    dedup in :class:`~dreamer.search.methods.flatland.parallel_eval.AsyncRayEvaluator`);
  - merged climbs (R84) give the same result whatever the timing (the merge leader may change, the result not);
  - a worker death and a memory shrink of the resilient eval pool during the climb change nothing;
  - the schedule is chosen by ``search.MICRO_CLIMB_SCHEDULE`` and passed by the finalization.
"""

import functools
import heapq
import math
import os
import random
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import sympy as sp

from dreamer import e, log
from dreamer.configs import config
from dreamer.search.methods.flatland import parallel_eval as pe
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
import dreamer.search.methods.flatland.discrete_local_max as dlm
from dreamer.search.methods.flatland.discrete_local_max import primitive_ray_key

from test_discrete_micro_climb import _ray_landscape  # noqa: E402  (pytest puts tests/ on sys.path)

pytestmark = pytest.mark.timeout(300)


# ---------------------------------------------------------------------------
# Shards
# ---------------------------------------------------------------------------

def _whole_space_shard():
    """1F1(1) on the whole plane (flatland = real space, Z_reduced = I): for synthetic landscapes."""
    from ramanujantools import Position
    from ramanujantools.cmf import pFq as rt_pFq
    from dreamer.extraction.shard import Shard
    cmf = rt_pFq(1, 1, sp.Integer(1))
    syms = list(cmf.matrices.keys())
    return Shard(cmf, e, [], [], Position({s: sp.Integer(0) for s in syms}))


@pytest.fixture
def plane():
    return _whole_space_shard()


# ---------------------------------------------------------------------------
# A simulated eval pool with a virtual clock: random walk delays, W workers, FIFO queue
# ---------------------------------------------------------------------------

class SimulatedRays:
    """
    Virtual-clock stand-in for the shard's eval pool + walk cache, for both schedules.

    A walk of ray *k* takes ``delay(k)`` virtual seconds on one of ``workers`` workers (FIFO queue).  The async
    interface (``submit`` / ``wait`` / ``pending``) is the one ``parallel_micro_climb`` uses through
    ``make_async_evaluator``; :meth:`evaluate_neighbours` is the round schedule's batch call (submit all, wait for
    all).  A ray is walked at most once: later requests hit the cache, requests during its walk join it.

    :param geom: Flatland geometry (rays are keyed by their primitive real ray).
    :param delta: ``z -> δ``; a ray scores ``(δ, True)`` unless ``failed(key)``.
    :param workers: Number of simulated workers.
    :param delay: ``key -> seconds`` (fixed per ray: the same ray takes the same time in both schedules).
    """

    def __init__(self, geom, delta, workers, delay, failed=lambda k: False):
        self.geom, self.delta, self.workers, self.delay, self.failed = geom, delta, workers, delay, failed
        self.now = 0.0
        self.cache = {}          # key -> (δ, identified)
        self.flying = {}         # key -> z (queued or running)
        self.queue = []          # FIFO of keys waiting for a worker
        self.events = []         # heap of (finish time, seq, key)
        self.busy = 0
        self.seq = 0
        self.walks = {}          # key -> number of walks started (must stay 1)
        self.requests = 0
        self.busy_time = 0.0

    # -- shared ----------------------------------------------------------
    def _start_queued(self):
        while self.queue and self.busy < self.workers:
            k = self.queue.pop(0)
            self.busy += 1
            d = self.delay(k)
            self.busy_time += d
            self.seq += 1
            heapq.heappush(self.events, (self.now + d, self.seq, k))

    def _score(self, k, z):
        return (float("-inf"), False) if self.failed(k) else (float(self.delta(z)), True)

    # -- async interface (AsyncRayEvaluator protocol) -----------------------
    def submit(self, z):
        self.requests += 1
        k = primitive_ray_key(z, self.geom)
        if k in self.cache:
            return k, self.cache[k]
        if k not in self.flying:
            self.flying[k] = z
            self.walks[k] = self.walks.get(k, 0) + 1
            self.queue.append(k)
            self._start_queued()
        return k, None

    def pending(self):
        return len(self.flying)

    def wait(self):
        t, _, k = heapq.heappop(self.events)
        self.now = max(self.now, t)
        done = [k]
        while self.events and self.events[0][0] <= self.now:       # everything finishing at the same instant
            done.append(heapq.heappop(self.events)[2])
        out = []
        for k in done:
            self.busy -= 1
            self.cache[k] = self._score(k, self.flying.pop(k))
            out.append((k, self.cache[k]))
        self._start_queued()
        return out

    # -- round interface ---------------------------------------------------
    def evaluate_neighbours(self, zs, ctx=None, pool=None):
        keys = [self.submit(z)[0] for z in zs]
        while any(k not in self.cache for k in keys):
            self.wait()
        return [self.cache[k] for k in keys]


def _run(schedule, anchors_z, geom, delta, monkeypatch, *, merge=True, workers=4, seed=0, max_norm=40.0,
         failed=lambda k: False, report=None):
    """Run one schedule on a fresh simulator; return (result tuples, simulator)."""
    rng = random.Random(seed)
    delays = {}

    def delay(k):                                  # kite-like spread: 1.5–25 s, fixed per ray and seed
        if k not in delays:
            delays[k] = rng.uniform(1.5, 25.0)
        return delays[k]

    sim = SimulatedRays(geom, delta, workers, delay, failed)
    monkeypatch.setattr(dlm, "evaluate_neighbours", sim.evaluate_neighbours)
    monkeypatch.setattr(dlm, "make_async_evaluator", lambda ctx, pool: sim)
    anchors = [(np.asarray(z, dtype=np.int64), float(delta(z))) for z in anchors_z]
    out = dlm.parallel_micro_climb(
        anchors, geom=geom, eval_ctx={}, max_norm=max_norm, traj_norm="l2", improve_threshold=1e-9,
        pool=object(), merge_converged=merge, schedule=schedule, report=report,
    )
    return [(tuple(int(v) for v in z), d) for z, d in out], sim


def _anchors(seed, n=25, span=9):
    rng = np.random.default_rng(seed)
    out = [tuple(int(v) for v in rng.integers(-span, span + 1, size=2)) for _ in range(n)]
    return [a for a in out if a != (0, 0)]


MULTIMODAL = ((5, 1.0), (13, 0.3), (29, 0.05))


# ---------------------------------------------------------------------------
# Config switch
# ---------------------------------------------------------------------------

class TestScheduleSwitch:
    def test_config_knob_exists_and_is_valid(self):
        """``search.MICRO_CLIMB_SCHEDULE`` exists and is one of the two schedules."""
        assert config.search.MICRO_CLIMB_SCHEDULE in ("rounds", "async")

    def test_unknown_schedule_raises(self, plane, monkeypatch):
        """A typo in the schedule is an error, not a silent fallback."""
        geom = FlatlandGeometry(plane)
        with pytest.raises(ValueError, match="MICRO_CLIMB_SCHEDULE"):
            _run("asynch", [(3, 1)], geom, _ray_landscape(), monkeypatch)

    def test_none_reads_the_config(self, plane, monkeypatch):
        """``schedule=None`` uses ``search.MICRO_CLIMB_SCHEDULE`` (reported back in *report*)."""
        geom = FlatlandGeometry(plane)
        for value in ("rounds", "async"):
            monkeypatch.setattr(config.search, "MICRO_CLIMB_SCHEDULE", value)
            rep = {}
            _run(None, [(3, 1), (2, 5)], geom, _ray_landscape(), monkeypatch, report=rep)
            assert rep["schedule"] == value

    def test_serial_evaluation_uses_rounds(self, plane, monkeypatch):
        """Without a pool every walk runs in-process, one at a time: there is nothing to overlap, so ``'async'``
        runs the round schedule (same result; callers that patch ``evaluate_neighbours`` keep working)."""
        geom = FlatlandGeometry(plane)
        delta = _ray_landscape(MULTIMODAL)
        calls = {"n": 0}

        def ev(zs, ctx, pool=None):
            calls["n"] += 1
            return [(delta(z), True) for z in zs]
        monkeypatch.setattr(dlm, "evaluate_neighbours", ev)
        monkeypatch.setattr(dlm, "make_async_evaluator", lambda ctx, pool: pytest.fail("no async without a pool"))
        anchors = [(np.asarray(a, dtype=np.int64), delta(a)) for a in _anchors(4, n=8)]
        rep = {}
        out = dlm.parallel_micro_climb(anchors, geom=geom, eval_ctx={}, max_norm=30.0, traj_norm="l2",
                                       improve_threshold=1e-9, pool=None, schedule="async", report=rep)
        assert rep["schedule"] == "rounds" and calls["n"] > 0 and len(out) == len(anchors)

    def test_finalize_passes_the_configured_schedule(self, monkeypatch):
        """The finalization does not hard-code a schedule: it leaves it to the config (``schedule`` not forced)."""
        import inspect
        import dreamer.search.searchers.micro_climb_finalize as fin
        src = inspect.getsource(fin.finalize_best_trajectories)
        assert "MICRO_CLIMB_SCHEDULE" in src


# ---------------------------------------------------------------------------
# Result identity on synthetic landscapes with random walk delays
# ---------------------------------------------------------------------------

class TestAsyncEqualsRounds:
    @pytest.mark.parametrize("seed", range(40))
    @pytest.mark.parametrize("merge", [True, False])
    def test_identical_results_and_walks(self, plane, monkeypatch, seed, merge):
        """Per anchor the async result equals the round result; both walk exactly the same set of rays, each once."""
        geom = FlatlandGeometry(plane)
        delta = _ray_landscape(MULTIMODAL)
        anchors = _anchors(seed)
        rounds, sim_r = _run("rounds", anchors, geom, delta, monkeypatch, merge=merge, seed=seed)
        asynch, sim_a = _run("async", anchors, geom, delta, monkeypatch, merge=merge, seed=seed, workers=3)
        assert asynch == rounds
        assert set(sim_a.walks) == set(sim_r.walks)
        assert max(sim_a.walks.values()) == 1 and max(sim_r.walks.values()) == 1

    @pytest.mark.parametrize("seed", range(10))
    def test_unidentified_rays(self, plane, monkeypatch, seed):
        """Rays that fail to identify (score −∞) are handled the same way by both schedules."""
        geom = FlatlandGeometry(plane)
        delta = _ray_landscape(MULTIMODAL)
        failed = lambda k: (k[0] * 7 + k[1] * 3) % 5 == 0      # ~20 % of rays fail
        anchors = _anchors(seed)
        rounds, _ = _run("rounds", anchors, geom, delta, monkeypatch, seed=seed, failed=failed)
        asynch, _ = _run("async", anchors, geom, delta, monkeypatch, seed=seed, failed=failed)
        assert asynch == rounds

    def test_equals_sequential_climb_per_anchor(self, plane, monkeypatch):
        """Async equals running :func:`discrete_micro_climb` on each anchor alone."""
        geom = FlatlandGeometry(plane)
        delta = _ray_landscape(MULTIMODAL)
        anchors = _anchors(3, n=12)
        asynch, _ = _run("async", anchors, geom, delta, monkeypatch, seed=3)
        monkeypatch.setattr(dlm, "evaluate_neighbours", lambda zs, c, p=None: [(delta(z), True) for z in zs])
        for (az, ad), a in zip(asynch, anchors):
            sz, sd = dlm.discrete_micro_climb(
                np.asarray(a, dtype=np.int64), delta(a), geom=geom, eval_ctx={}, max_norm=40.0,
                traj_norm="l2", improve_threshold=1e-9)
            assert az == tuple(int(v) for v in sz) and ad == sd

    def test_empty_and_single(self, plane, monkeypatch):
        """No anchors → no result; one anchor → the same as rounds."""
        geom = FlatlandGeometry(plane)
        delta = _ray_landscape(MULTIMODAL)
        assert _run("async", [], geom, delta, monkeypatch)[0] == []
        assert _run("async", [(4, 1)], geom, delta, monkeypatch)[0] == _run("rounds", [(4, 1)], geom, delta,
                                                                            monkeypatch)[0]


# ---------------------------------------------------------------------------
# Merging (R84) without lockstep: the result must not depend on timing
# ---------------------------------------------------------------------------

class TestMergeWithoutLockstep:
    def test_result_independent_of_timing_although_leaders_change(self, plane, monkeypatch):
        """Many delay seeds on the same anchors: identical results every time, while the merge leaders (who reached a
        local maximum first) do change with the timing — so the test really exercises different schedules."""
        geom = FlatlandGeometry(plane)
        delta = _ray_landscape(MULTIMODAL)
        anchors = _anchors(11, n=40)
        expected, _ = _run("rounds", anchors, geom, delta, monkeypatch, seed=0)
        leader_maps = set()
        for seed in range(30):
            rep = {}
            got, _ = _run("async", anchors, geom, delta, monkeypatch, seed=seed, workers=1 + seed % 5, report=rep)
            assert got == expected
            assert rep["merges"]                                   # climbs did meet
            leader_maps.add(tuple(sorted(rep["merges"].items())))
        assert len(leader_maps) > 1

    def test_shared_maximum_fanned_once_async(self, plane, monkeypatch):
        """Three anchors next to one ±1 maximum (R84 example): merged async = unmerged, each keeps its own peak."""
        geom = FlatlandGeometry(plane)
        delta = _ray_landscape(((1, 1.0),))
        anchors = [(3, 1), (3, -1), (6, 1)]
        for seed in range(8):
            rep = {}
            got, _ = _run("async", anchors, geom, delta, monkeypatch, seed=seed, report=rep)
            assert [z for z, _ in got] == [(3, 0), (3, 0), (6, 0)]
            assert len(rep["merges"]) == 2

    @pytest.mark.parametrize("seed", range(10))
    def test_order_independent(self, plane, monkeypatch, seed):
        """Reversing the anchors reverses the results, nothing else."""
        geom = FlatlandGeometry(plane)
        delta = _ray_landscape(MULTIMODAL)
        anchors = _anchors(seed)
        fwd, _ = _run("async", anchors, geom, delta, monkeypatch, seed=seed)
        rev, _ = _run("async", anchors[::-1], geom, delta, monkeypatch, seed=seed + 100)
        assert rev == fwd[::-1]


# ---------------------------------------------------------------------------
# The real AsyncRayEvaluator: in-flight dedup, commit once, same rows as evaluate_batch
# ---------------------------------------------------------------------------

class _Handle:
    """``ResilientResult``-shaped handle over a thread future (``_task.future`` is what the waits use)."""

    class _T:
        def __init__(self, fut):
            self.future = fut

    def __init__(self, fut):
        self._task = self._T(fut)

    def ready(self):
        return self._task.future.done()

    def get(self, timeout=None):
        return self._task.future.result(timeout)


class DelayedInlinePool:
    """
    Eval-pool double: runs the walk function at submission (in the main thread, so real walks stay single-threaded)
    and makes its result ready only after a random delay, so completions arrive out of order.

    :param shard, start: Handed to the real ``_pool_init`` once (as a pool initializer would).
    :param seed: Delay seed.
    :param max_delay: Largest delay in seconds.
    """

    def __init__(self, shard=None, start=None, seed=0, max_delay=0.01, processes=4):
        if shard is not None:
            pe._pool_init(config.export_configurations(), shard, start)
        self._processes = processes
        self._rng = random.Random(seed)
        self._max = max_delay
        self._ex = ThreadPoolExecutor(max_workers=16)
        self.calls = []

    def apply_async(self, fn, args):
        self.calls.append(args[0])
        value = fn(*args)
        d = self._rng.uniform(0, self._max)
        return _Handle(self._ex.submit(lambda: (time.sleep(d), value)[1]))

    def imap_unordered(self, fn, iterable, chunksize=1):
        for a in iterable:
            self.calls.append(a)
            yield fn(a)

    def close(self):
        self._ex.shutdown(wait=True)


def _stub_walk_factory(shard, delta):
    """A picklable-in-spirit ``_pool_walk`` stand-in that scores a direction by *delta* (no real walk)."""
    from dreamer.utils.storage.dtos import TrajectoryDTO
    from dreamer.utils.storage.trajectory_attributes import tier1_config_fingerprint, walk_depth_for

    def walk(args):
        idx, direction, constant, *_ = args
        d = tuple(int(direction[s]) for s in shard.cmf.matrices.keys())
        dto = TrajectoryDTO(
            trajectory_id="t", cmf_id="c", shard_id="s", constant=constant.name,
            start_point=(), direction=d, identified=True, delta=delta(d),
            config_fingerprint=tier1_config_fingerprint(walk_depth_for(shard.cmf, direction)),
        )
        return idx, ("MATRIX", constant.value_sympy, dto)
    return walk


def _ctx(shard, geom, sink):
    from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids
    cmf_id, shard_id, enc = derive_cmf_and_shard_ids(shard)
    return dict(geom=geom, shard=shard, start=shard.get_interior_point(), constant=e,
                cmf_id=cmf_id, shard_id=shard_id, shard_encoding_str=enc, sink=sink.append,
                seen_trajectories={}, handler_cache={})


class _QueuedHandle:
    """A ``ResilientResult`` of a task still in the pool's own queue while the executor is broken: no future, and
    ``ready()`` stays False until ``get()`` runs the recovery (a pool without the #82 ``ready`` fix)."""

    class _T:
        future = None

    def __init__(self, value):
        self._task = self._T()
        self._value = value
        self.gets = 0

    def ready(self):
        return False

    def get(self, timeout=None):
        self.gets += 1
        return self._value


class BrokenQueuePool:
    """Eval-pool double whose executor broke while every walk waits in the pool's queue (review 2026-12-24, N1)."""

    _processes = 2
    _window = 2

    def __init__(self):
        self.handles = []

    def apply_async(self, fn, args):
        h = _QueuedHandle(fn(*args))
        self.handles.append(h)
        return h


class TestAsyncRayEvaluator:
    def test_in_flight_requests_join_one_walk(self, plane, monkeypatch):
        """Two requests of the same ray (also as different vectors: z and 2z) while it is walking: one walk, one
        row, both requests get the result; a later request is a cache hit."""
        geom = FlatlandGeometry(plane)
        delta = _ray_landscape()
        monkeypatch.setattr(pe, "_pool_walk", _stub_walk_factory(plane, delta))
        pool = DelayedInlinePool(max_delay=0.05)
        sink = []
        ctx = _ctx(plane, geom, sink)
        ev = pe.AsyncRayEvaluator(ctx, pool)
        k1, r1 = ev.submit(np.array([3, 1]))
        k2, r2 = ev.submit(np.array([6, 2]))
        k3, r3 = ev.submit(np.array([1, 4]))
        assert r1 is None and r2 is None and r3 is None and k1 == k2 != k3
        assert ev.pending() == 2 and len(pool.calls) == 2
        got = {}
        while ev.pending():
            for k, r in ev.wait():
                assert k not in got
                got[k] = r
        assert got[k1] == (delta((3, 1)), True) and got[k3] == (delta((1, 4)), True)
        assert len(sink) == 2 and len(ctx["seen_trajectories"]) == 2
        k4, r4 = ev.submit(np.array([9, 3]))
        assert k4 == k1 and r4 == got[k1] and len(pool.calls) == 2
        pool.close()

    def test_matches_evaluate_batch(self, plane, monkeypatch):
        """Scores and committed rows equal :func:`evaluate_batch` on the same directions."""
        geom = FlatlandGeometry(plane)
        delta = _ray_landscape(MULTIMODAL)
        monkeypatch.setattr(pe, "_pool_walk", _stub_walk_factory(plane, delta))
        zs = [np.array(z) for z in [(3, 1), (2, 5), (6, 2), (-4, 7), (1, -3), (2, 10)]]
        sink_b = []
        ctx_b = _ctx(plane, geom, sink_b)
        batch = pe.evaluate_batch(zs, eval_ctx=ctx_b, pool=DelayedInlinePool(max_delay=0.0))
        sink_a = []
        ctx_a = _ctx(plane, geom, sink_a)
        pool = DelayedInlinePool(max_delay=0.02, seed=5)
        ev = pe.AsyncRayEvaluator(ctx_a, pool)
        keys, res = [], {}
        for z in zs:
            k, r = ev.submit(z)
            keys.append(k)
            if r is not None:
                res[k] = r
        while ev.pending():
            res.update(dict(ev.wait()))
        assert [res[k] for k in keys] == batch
        assert ctx_a["seen_trajectories"].keys() == ctx_b["seen_trajectories"].keys()
        assert sorted(d.trajectory_id for _, _, d in sink_a) == sorted(d.trajectory_id for _, _, d in sink_b)
        pool.close()

    def test_wait_recovers_when_no_walk_has_a_future(self, plane, monkeypatch):
        """Review 2026-12-24, N1: the pool's executor broke while all walks wait in the pool's own queue (no future;
        ``ready()`` never turns True on a pool without the #82 fix).  ``wait()`` calls ``get()`` on the oldest walk —
        the pool's recovery — instead of polling ``ready()`` for ever."""
        geom = FlatlandGeometry(plane)
        delta = _ray_landscape()
        monkeypatch.setattr(pe, "_pool_walk", _stub_walk_factory(plane, delta))
        pool = BrokenQueuePool()
        ev = pe.AsyncRayEvaluator(_ctx(plane, geom, []), pool)
        k1, _ = ev.submit(np.array([3, 1]))
        k2, _ = ev.submit(np.array([1, 4]))
        out = {}
        t = threading.Thread(target=lambda: out.update(r=ev.wait()), daemon=True)
        t.start()
        t.join(20)
        assert not t.is_alive(), "wait() polled ready() for ever"
        assert out["r"] == [(k1, (delta((3, 1)), True))]          # the oldest walk, through its get()
        assert pool.handles[0].gets == 1
        assert ev.wait() == [(k2, (delta((1, 4)), True))] and ev.pending() == 0

    def test_serial_without_pool(self, plane, monkeypatch):
        """``pool=None``: every request is evaluated in-process at once (nothing pending)."""
        geom = FlatlandGeometry(plane)
        delta = _ray_landscape()
        import dreamer.search.methods.flatland.parallel_eval as pe_mod
        monkeypatch.setattr(pe_mod, "evaluate_in_flatland", lambda z, **kw: (delta(z), True))
        ev = pe.AsyncRayEvaluator(_ctx(plane, geom, []), None)
        k, r = ev.submit(np.array([3, 1]))
        assert r == (delta((3, 1)), True) and ev.pending() == 0

    @pytest.mark.parametrize("seed", range(6))
    def test_climb_through_real_evaluator_walks_each_ray_once(self, plane, monkeypatch, seed):
        """Many overlapping climbs through the real AsyncRayEvaluator with out-of-order completions: the result
        equals the round schedule and every ray is walked exactly once."""
        geom = FlatlandGeometry(plane)
        delta = _ray_landscape(MULTIMODAL)
        walk = _stub_walk_factory(plane, delta)
        walked = []

        def counting_walk(args):
            walked.append(tuple(int(args[1][s]) for s in plane.cmf.matrices.keys()))
            return walk(args)
        monkeypatch.setattr(pe, "_pool_walk", counting_walk)
        anchors = [(np.asarray(z, dtype=np.int64), delta(z)) for z in _anchors(seed, n=12)]
        kw = dict(geom=geom, max_norm=30.0, traj_norm="l2", improve_threshold=1e-9)
        out = {}
        for schedule in ("rounds", "async"):
            walked.clear()
            pool = DelayedInlinePool(seed=seed, max_delay=0.004)
            res = dlm.parallel_micro_climb(anchors, eval_ctx=_ctx(plane, geom, []), pool=pool, schedule=schedule,
                                           **kw)
            pool.close()
            out[schedule] = ([(tuple(int(v) for v in z), d) for z, d in res], sorted(walked))
            assert len(walked) == len(set(walked))
        assert out["async"] == out["rounds"]


# ---------------------------------------------------------------------------
# Real small CMF: log 2 shard of 2F1(−1), real walks and identification
# ---------------------------------------------------------------------------

LOG2 = log(2)


@pytest.fixture
def log2_shard(monkeypatch):
    """The log(2) shard of 2F1(−1) with interior point (1, 1, 3) (d_flat = 3), shallow identification."""
    from dreamer.configs.system import sys_config
    from dreamer.extraction.extractor import ShardExtractor
    from dreamer.loading import BaseCMF
    from ramanujantools.cmf import pFq as _rt_pFq
    monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", False)
    monkeypatch.setattr(config.extraction, "STRATEGY", "heuristic")
    monkeypatch.setattr(config.extraction, "IGNORE_DUPLICATE_SEARCHABLES", True)
    monkeypatch.setattr(config.extraction, "LOAD_SHARD_CACHE", False)
    monkeypatch.setattr(sys_config, "EXPORT_CMFS", None)
    monkeypatch.setattr(config.identification, "DEPTH_LADDER", (200,))
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", 30)
    monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
    for sh in ShardExtractor([LOG2], BaseCMF(LOG2, "pFq_2_1_-1", _rt_pFq(2, 1, -1)).to_cmf()).extract():
        if tuple(int(v) for v in sh.get_interior_point().values()) == (1, 1, 3):
            return sh
    raise AssertionError("expected log(2) shard with interior (1, 1, 3) not found")


def _real_ctx(shard, sink):
    from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids
    cmf_id, shard_id, enc = derive_cmf_and_shard_ids(shard)
    return dict(geom=FlatlandGeometry(shard), shard=shard, start=shard.get_interior_point(), constant=LOG2,
                cmf_id=cmf_id, shard_id=shard_id, shard_encoding_str=enc, sink=sink.append,
                seen_trajectories={}, handler_cache={})


class TestRealCMF:
    def test_log2_async_equals_rounds(self, log2_shard):
        """Real walks (inline, results ready in random order): same refined (z, δ) per anchor and the same rows."""
        anchors_z = [(0, 0, 1), (0, 1, 2), (1, 0, 3), (0, 2, 3), (1, 1, 2), (2, 1, 3)]
        out = {}
        for schedule, seed in (("rounds", 0), ("async", 1), ("async", 2)):
            sink = []
            ctx = _real_ctx(log2_shard, sink)
            geom = ctx["geom"]
            pool = DelayedInlinePool(log2_shard, ctx["start"], seed=seed, max_delay=0.01)
            zs = [np.asarray(z, dtype=np.int64) for z in anchors_z if geom.is_inside(np.asarray(z))]
            scores = dlm.evaluate_neighbours(zs, ctx, pool)
            anchors = [(z, s) for z, (s, ok) in zip(zs, scores) if ok and math.isfinite(s)]
            assert len(anchors) >= 2
            res = dlm.parallel_micro_climb(anchors, geom=geom, eval_ctx=ctx, max_norm=12.0, traj_norm="l1",
                                           improve_threshold=1e-9, pool=pool, schedule=schedule)
            pool.close()
            tids = [d.trajectory_id for _, _, d in sink]
            assert len(tids) == len(set(tids))                       # no ray walked twice
            out[(schedule, seed)] = ([(tuple(int(v) for v in z), d) for z, d in res], sorted(tids))
        assert out[("async", 1)] == out[("rounds", 0)] == out[("async", 2)]


# ---------------------------------------------------------------------------
# Resilient eval pool: worker death and memory shrink during an async climb
# ---------------------------------------------------------------------------

_FREQS = MULTIMODAL


def _landscape_delta(d):
    theta = math.atan2(d[1], d[0])
    return float(sum(a * math.cos(f * theta) for f, a in _FREQS))


def _proc_walk(args, marker=None):
    """Worker-side stand-in for ``_pool_walk`` (module level: picklable for spawned workers).

    Sleeps a pseudo-random time so completions arrive out of order; the first walk of the victim ray kills its
    worker (SIGKILL, as the OOM killer does) when ``marker`` names a file that does not exist yet. ``marker`` is bound
    with :func:`functools.partial` and travels with each task: an environment variable set by the test is not seen by
    workers forked from a ``forkserver`` started earlier in the session (Linux).
    """
    from dreamer.utils.storage.dtos import TrajectoryDTO
    idx, direction, constant, *_ = args
    d = tuple(int(v) for v in direction.values())
    if marker and d == (2, 1) and not os.path.exists(marker):
        open(marker, "w").close()
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(((d[0] * 31 + d[1] * 17) % 7) * 0.01)
    dto = TrajectoryDTO(trajectory_id="t", cmf_id="c", shard_id="s", constant=constant.name, start_point=(),
                        direction=d, identified=True, delta=_landscape_delta(d), config_fingerprint="fp")
    return idx, ("MATRIX", None, dto)


def _fresh_fp(monkeypatch):
    """Rows of the stub walk carry fingerprint 'fp': make the cache treat them as fresh."""
    monkeypatch.setattr(pe, "tier1_record_fresh", lambda rec, fp: rec is not None)
    import dreamer.search.methods.flatland.evaluator as ev_mod
    monkeypatch.setattr(ev_mod, "tier1_record_fresh", lambda rec, fp: rec is not None, raising=False)


def _climb_on_pool(plane, pool, schedule, anchors):
    geom = FlatlandGeometry(plane)
    sink = []
    ctx = _ctx(plane, geom, sink)
    res = dlm.parallel_micro_climb(
        [(np.asarray(z, dtype=np.int64), _landscape_delta(z)) for z in anchors], geom=geom, eval_ctx=ctx,
        max_norm=25.0, traj_norm="l2", improve_threshold=1e-9, pool=pool, schedule=schedule)
    tids = [tuple(d.direction) for _, _, d in sink]           # the stub rows share one trajectory_id
    return [(tuple(int(v) for v in z), d) for z, d in res], tids


class TestResilientPool:
    ANCHORS = [(2, 1), (3, 1), (1, 3), (-2, 5), (4, -1)]

    def _expected(self, plane, monkeypatch):
        monkeypatch.setattr(pe, "_pool_walk", _proc_walk)
        return _climb_on_pool(plane, DelayedInlinePool(max_delay=0.0), "rounds", self.ANCHORS)

    def test_worker_death_during_async_climb(self, plane, monkeypatch, tmp_path):
        """A worker killed during the async climb: the pool recovers, every ray is still walked once (rows), and the
        result equals the round schedule without any death."""
        from dreamer.utils.resilient_pool import ResilientPool
        _fresh_fp(monkeypatch)
        expected, exp_tids = self._expected(plane, monkeypatch)
        marker = str(tmp_path / "died")
        monkeypatch.setattr(pe, "_pool_walk", functools.partial(_proc_walk, marker=marker))
        with ResilientPool(3, on_death=pe._walk_death_result, name="eval pool") as pool:
            got, tids = _climb_on_pool(plane, pool, "async", self.ANCHORS)
            deaths = pool.deaths
        assert os.path.exists(marker) and deaths >= 1
        assert got == expected
        assert len(tids) == len(set(tids)) and sorted(tids) == sorted(exp_tids)

    def test_memory_shrink_during_async_climb(self, plane, monkeypatch):
        """The pool halves itself for memory mid-climb (waiting tasks re-submitted): same result, rows once."""
        from dreamer.utils import memory_budget
        from dreamer.utils.resilient_pool import ResilientPool
        _fresh_fp(monkeypatch)
        expected, exp_tids = self._expected(plane, monkeypatch)
        monkeypatch.setattr(config.system, "MEMORY_AWARE_WORKERS", True)
        monkeypatch.setattr(config.system, "MEMORY_RESERVE_MB", 200)
        monkeypatch.setattr(config.system, "POOL_SLOW_START", 0)
        monkeypatch.setattr(memory_budget, "per_worker_mb", lambda: 1)       # start wide on purpose
        reading = {"calls": 0}

        def available():                     # below the reserve once, after the pool started its climb
            reading["calls"] += 1
            return 100.0 if reading["calls"] == 2 else 10_000.0
        monkeypatch.setattr(memory_budget, "available_memory_mb", available)
        with ResilientPool(4, name="eval pool") as pool:
            assert pool._processes == 4
            reading["calls"] = 0
            got, tids = _climb_on_pool(plane, pool, "async", self.ANCHORS)
            shrinks = pool.shrinks
        assert shrinks >= 1
        assert got == expected
        assert len(tids) == len(set(tids)) and sorted(tids) == sorted(exp_tids)
