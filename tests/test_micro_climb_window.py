"""
Tests for the bounded in-flight window of the async micro-climb's evaluator and the iterative merge resolve
(R91, parallelism review F2 / F8, 2026-12-23).

``AsyncRayEvaluator`` keeps at most ``window × workers`` walks on the pool (the pool's ``_window``, default 2, and
its current worker count, borrowed cores included) and the rest in a local FIFO:

  - the pool sees the walks in the same order as without the window (so the walk schedule, the results and the
    rows do not change), and never more than the window at once; a request for a queued ray joins it;
  - two worker deaths during a deep async frontier blame only the window, not every queued walk (review F2:
    ``ResilientPool`` blames every unfinished task, and runs a task blamed twice alone in a new process);
  - ``_merged_results`` resolves a merge chain longer than the recursion limit (F8).
"""

import functools
import os
import sys
import time

import numpy as np
import pytest

from dreamer.search.methods.flatland import parallel_eval as pe
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
import dreamer.search.methods.flatland.discrete_local_max as dlm

from test_micro_climb_async import _ctx, _whole_space_shard  # noqa: E402
from test_micro_climb_chunks import VirtualClockPool, climb_to_file  # noqa: E402

pytestmark = pytest.mark.timeout(600)


@pytest.fixture
def plane():
    return _whole_space_shard()


class _Handle:
    def __init__(self, value):
        self.value, self.done = value, False

    def ready(self):
        return self.done

    def get(self, timeout=None):
        self.done = True
        return self.value


class RecordingPool:
    """Pool double: records the order of ``apply_async`` calls and the most walks it held unfinished at once."""

    _window = 2

    def __init__(self, processes):
        self._processes = processes
        self.order, self.handles, self.max_open = [], [], 0

    def apply_async(self, fn, args):
        self.order.append(tuple(int(v) for v in args[0][1].values()))
        h = _Handle(fn(*args))
        self.handles.append(h)
        self.max_open = max(self.max_open, sum(1 for x in self.handles if not x.done))
        return h

    def finish_one(self):
        for h in self.handles:                 # the oldest unfinished walk finishes (FIFO pool)
            if not h.done:
                h.done = True
                return


def _stub_walk(args):
    from dreamer.utils.storage.dtos import TrajectoryDTO
    idx, direction, constant, cmf_id, shard_id, enc = args
    d = tuple(int(v) for v in direction.values())
    dto = TrajectoryDTO(trajectory_id=str(d), cmf_id=cmf_id, shard_id=shard_id, constant=constant.name,
                        start_point=(), direction=d, identified=True, delta=float(d[0]), config_fingerprint="fp")
    return idx, ("MATRIX", None, dto)


class TestWindow:
    def test_pool_holds_at_most_the_window_in_submission_order(self, plane, monkeypatch):
        """60 requests on a 3-worker pool: never more than 2 × 3 walks on the pool, the pool sees them in request
        order, a request for a queued ray joins it, and every request gets its result."""
        monkeypatch.setattr(pe, "_pool_walk", _stub_walk)
        geom = FlatlandGeometry(plane)
        pool = RecordingPool(3)
        ev = pe.AsyncRayEvaluator(_ctx(plane, geom, []), pool)
        zs = [np.array([k, 1]) for k in range(1, 61)]
        keys = [ev.submit(z)[0] for z in zs]
        assert len(pool.order) == 6 and ev.pending() == 60
        k2, r2 = ev.submit(np.array([120, 2]))           # = ray (60, 1), still in the local queue: joins
        assert r2 is None and k2 == keys[-1] and ev.pending() == 60
        got = {}
        while ev.pending():
            pool.finish_one()
            for k, r in ev.wait():
                got[k] = r
        assert set(got) == set(keys) and len(pool.order) == 60
        assert pool.order == [(k, 1) for k in range(1, 61)] and pool.max_open <= 6

    def test_window_follows_the_worker_count(self, plane, monkeypatch):
        """The window is read at every top-up: a pool that grows (memory, borrowed cores) gets more walks."""
        monkeypatch.setattr(pe, "_pool_walk", _stub_walk)
        geom = FlatlandGeometry(plane)
        pool = RecordingPool(2)
        ev = pe.AsyncRayEvaluator(_ctx(plane, geom, []), pool)
        for k in range(1, 41):
            ev.submit(np.array([k, 1]))
        assert len(pool.order) == 4
        pool._processes = 5
        pool.finish_one()
        ev.wait()
        assert len(pool.order) == 1 + 10

    def test_pool_without_worker_count_is_unbounded(self, plane, monkeypatch):
        """A pool that tells no worker count (test doubles, replays) gets every walk at once, as before."""
        monkeypatch.setattr(pe, "_pool_walk", _stub_walk)
        geom = FlatlandGeometry(plane)
        pool = RecordingPool(1)
        del pool._processes
        ev = pe.AsyncRayEvaluator(_ctx(plane, geom, []), pool)
        for k in range(1, 21):
            ev.submit(np.array([k, 1]))
        assert len(pool.order) == 20

    @pytest.mark.parametrize("seed,workers", [(0, 2), (3, 4), (8, 7)])
    def test_window_changes_no_timing_result_or_file(self, tmp_path, monkeypatch, seed, workers):
        """Virtual-clock climb with and without the window: the same virtual wall time, result and bytes."""
        out = {}
        for windowed in (False, True):
            if windowed:
                monkeypatch.setattr(VirtualClockPool, "_processes", workers, raising=False)
                monkeypatch.setattr(VirtualClockPool, "_window", 2, raising=False)
            clocks = []
            orig = VirtualClockPool.advance

            def advance(self, orig=orig):
                orig(self)
                clocks.append(self.now)
            monkeypatch.setattr(VirtualClockPool, "advance", advance)
            path = str(tmp_path / f"{windowed}.jsonl")
            res = climb_to_file(path, schedule="async", seed=seed, workers=workers)
            out[windowed] = (res, open(path, "rb").read(), clocks[-1])
            monkeypatch.setattr(VirtualClockPool, "advance", orig)
        assert out[True] == out[False]


# ---------------------------------------------------------------------------
# Two worker deaths with a deep async frontier (review F2)
# ---------------------------------------------------------------------------

def _two_death_walk(args, death_dir):
    """Worker-side walk: rays (5, 1) and (40, 1) each kill their worker once (markers in ``death_dir``).

    ``death_dir`` is bound with :func:`functools.partial` and travels with each task: an environment variable set by
    the test is not seen by workers forked from a ``forkserver`` started earlier in the session (Linux).
    """
    idx, direction, constant, cmf_id, shard_id, enc = args
    d = tuple(int(v) for v in direction.values())
    if d in ((5, 1), (40, 1)):
        flag = os.path.join(death_dir, f"died_{d[0]}")
        if not os.path.exists(flag):
            open(flag, "w").close()
            time.sleep(0.1)
            os._exit(1)
    time.sleep(0.05)
    return _stub_walk(args)


def test_two_worker_deaths_isolate_only_the_window(plane, monkeypatch, tmp_path):
    """120 queued walks on a 4-worker resilient pool, two worker deaths: at most the window (2 × 4) of walks is run
    alone after the second death (not the whole frontier), and every request gets a result."""
    from dreamer.utils.resilient_pool import ResilientPool
    monkeypatch.setattr(pe, "_pool_walk", functools.partial(_two_death_walk, death_dir=str(tmp_path)))
    isolated = []
    orig = ResilientPool._run_isolated

    def counting(self, task):
        isolated.append(task.seq)
        return orig(self, task)
    monkeypatch.setattr(ResilientPool, "_run_isolated", counting)
    geom = FlatlandGeometry(plane)
    with ResilientPool(4, on_death=pe._walk_death_result, name="eval pool") as pool:
        workers = pool._processes
        ev = pe.AsyncRayEvaluator(_ctx(plane, geom, []), pool)
        keys = [ev.submit(np.array([k, 1]))[0] for k in range(1, 121)]
        got = {}
        while ev.pending():
            got.update(dict(ev.wait()))
        deaths = pool.deaths
    assert deaths == 2 and set(got) == set(keys)
    assert len(isolated) <= 2 * workers


# ---------------------------------------------------------------------------
# F8: iterative merge resolve
# ---------------------------------------------------------------------------

def test_merged_results_long_chain_no_recursion_error():
    """A merge chain deeper than the recursion limit resolves (every climb ends where the last leader ends)."""
    n = sys.getrecursionlimit() + 500
    climbs = []
    for i in range(n):
        c = dlm._Climb(np.array([1, 0]), 0.0)
        climbs.append(c)
    for i in range(n - 1):                      # climb i merged into climb i + 1, at a key the leader moved away from
        climbs[i].leader, climbs[i].merge_key = i + 1, ((7, 7), -1.0)
    climbs[-1].center, climbs[-1].delta = np.array([3, 1]), 2.0
    out = dlm._merged_results(climbs)
    assert all(tuple(z) == (3, 1) and d == 2.0 for z, d in out)
