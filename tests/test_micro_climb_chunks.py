"""
Tests for the deterministic chunked writing of the micro-climb's rows (R91, 2026-12-23).

Under ``search.MICRO_CLIMB_SCHEDULE = 'async'`` walks finish in a timing-dependent order.  The micro-climb must
still write a shard JSONL that is **byte-identical from run to run** and equal to the ``'rounds'`` file, while
writing during the climb (in chunks), not only at its end:

  - byte identity of the file under ``'async'`` over many random timings (virtual-clock pool, 40+ seeds), merged and
    unmerged, and equal to the ``'rounds'`` file (rounds with shuffled batch completions);
  - each flush writes whole chunks: a hard kill (SIGKILL) mid-climb leaves a byte prefix of the full file that ends
    on a chunk boundary (no partial or garbled line), and a restart from that file completes it byte-identically;
  - an exception mid-climb flushes what is buffered (``finally``): every line is complete, a restart completes with
    the same result and the same rows;
  - the buffer is bounded: it never holds a row whose chunk is complete, and the complete-chunk bound only rises;
  - real walks (log 2 shard of 2F1(−1)): the rows arrive in the same order under both schedules.
"""

import heapq
import json
import math
import os
import random
import signal
import subprocess
import sys
from contextlib import ExitStack
from unittest import mock

import numpy as np
import pytest
import sympy as sp

from dreamer import e
from dreamer.search.methods.flatland import parallel_eval as pe
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
import dreamer.search.methods.flatland.discrete_local_max as dlm
from dreamer.search.methods.flatland.discrete_local_max import primitive_ray_key

from test_micro_climb_async import (  # noqa: E402  (pytest puts tests/ on sys.path)
    DelayedInlinePool, LOG2, _real_ctx, log2_shard,  # noqa: F401  (log2_shard is a fixture)
)

pytestmark = pytest.mark.timeout(600)

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
FREQS = ((5, 1.0), (13, 0.3), (29, 0.05))
ANCHORS = [(2, 1), (3, 1), (1, 3), (-2, 5), (4, -1), (5, 2), (-3, -4), (1, -6), (6, 1), (-5, 1), (2, 7), (7, -3)]


def landscape(d):
    """Multimodal δ over the ray angle (many climbs meet at the same maxima, so they merge)."""
    theta = math.atan2(d[1], d[0])
    return float(sum(a * math.cos(f * theta) for f, a in FREQS))


def whole_plane_shard():
    """1F1(1) on the whole plane (flatland = real space)."""
    from ramanujantools import Position
    from ramanujantools.cmf import pFq as rt_pFq
    from dreamer.extraction.shard import Shard
    cmf = rt_pFq(1, 1, sp.Integer(1))
    syms = list(cmf.matrices.keys())
    return Shard(cmf, e, [], [], Position({s: sp.Integer(0) for s in syms}))


# ---------------------------------------------------------------------------
# Virtual-clock pool: W workers, FIFO, fixed random duration per ray
# ---------------------------------------------------------------------------

class _VHandle:
    """``ready`` / ``get`` / ``wait`` handle of :class:`VirtualClockPool` (``wait`` advances the clock)."""

    def __init__(self, pool, finish, value):
        self.pool, self.finish, self.value = pool, finish, value

    def ready(self):
        return self.finish <= self.pool.now

    def wait(self, interval=None):
        self.pool.advance()

    def get(self, timeout=None):
        while not self.ready():
            self.pool.advance()
        return self.value


class VirtualClockPool:
    """
    Eval-pool double on a virtual clock: a walk runs at submission (stub, instant in real time) and is *ready* when
    the virtual clock passes its finish time (list scheduling on ``workers`` workers in submission order = FIFO).
    ``imap_unordered`` (round schedule) yields the batch in a random order.

    :param workers: Simulated workers.
    :param seed: Seed of the per-ray durations (1.5–25 s, kite-like) and of the round completion order.
    :param on_advance: Called with the number of clock advances so far (kill / raise hooks).
    """

    def __init__(self, workers, seed, on_advance=None):
        self.now = 0.0
        self._free = [0.0] * workers
        self._finishes = []
        self._rng = random.Random(seed)
        self._dur = {}
        self.advances = 0
        self._on_advance = on_advance

    def _duration(self, key):
        if key not in self._dur:
            self._dur[key] = self._rng.uniform(1.5, 25.0)
        return self._dur[key]

    def apply_async(self, fn, args):
        value = fn(*args)
        key = tuple(sorted((str(k), int(v)) for k, v in args[0][1].items()))
        start = max(self.now, heapq.heappop(self._free))
        finish = start + self._duration(key)
        heapq.heappush(self._free, finish)
        heapq.heappush(self._finishes, finish)
        return _VHandle(self, finish, value)

    def advance(self):
        """Move the clock to the next finish time."""
        while self._finishes and self._finishes[0] <= self.now:
            heapq.heappop(self._finishes)
        if self._finishes:
            self.now = heapq.heappop(self._finishes)
        self.advances += 1
        if self._on_advance is not None:
            self._on_advance(self.advances)

    def imap_unordered(self, fn, iterable, chunksize=1):
        out = [fn(a) for a in iterable]
        self._rng.shuffle(out)
        yield from out

    def close(self):
        pass


# ---------------------------------------------------------------------------
# Stub walks with real trajectory ids, committed through the real code
# ---------------------------------------------------------------------------

def _stub_walk(shard):
    """``_pool_walk`` stand-in: scores the direction by :func:`landscape`; the row carries the real trajectory id."""
    from dreamer.search.methods.flatland.evaluator import _position_to_tuple, derive_trajectory_id
    from dreamer.utils.storage.dtos import TrajectoryDTO
    syms = list(shard.cmf.matrices.keys())
    start = shard.get_interior_point()

    def walk(args):
        idx, direction, constant, cmf_id, shard_id, enc = args
        d = tuple(int(direction[s]) for s in syms)
        tid = derive_trajectory_id(shard_id, shard.cmf_name, enc, _position_to_tuple(start),
                                   _position_to_tuple(direction))
        dto = TrajectoryDTO(trajectory_id=tid, cmf_id=cmf_id, shard_id=shard_id, constant=constant.name,
                            start_point=tuple(int(start[s]) for s in syms), direction=d, identified=True,
                            delta=landscape(d), config_fingerprint="fp")
        return idx, ("MATRIX", constant.value_sympy, dto)
    return walk


def _serial_eval(walk):
    """In-process ``evaluate_in_flatland`` stand-in (single-ray batches, no pool): the stub walk, real commit."""
    from dreamer.search.methods.flatland.evaluator import active_objective, flatland_trajectory_key

    def evaluate(z, **ctx):
        direction, tid, fp = flatland_trajectory_key(
            z, geom=ctx["geom"], shard=ctx["shard"], start=ctx["start"], shard_id=ctx["shard_id"],
            shard_encoding_str=ctx["shard_encoding_str"])
        rec = ctx["seen_trajectories"].get(tid, {}).get(ctx["constant"].name)
        if rec is not None:
            return pe.score_record(rec, active_objective())
        res = walk((0, direction, ctx["constant"], ctx["cmf_id"], ctx["shard_id"], ctx["shard_encoding_str"]))[1]
        return pe._commit_walk(ctx, tid, res, 1, active_objective())
    return evaluate


def _patches(shard):
    """The stub walk everywhere, and rows with fingerprint 'fp' count as fresh."""
    import dreamer.search.methods.flatland.evaluator as ev_mod
    walk = _stub_walk(shard)
    serial = _serial_eval(walk)
    fresh = lambda rec, fp: rec is not None  # noqa: E731
    return [mock.patch.object(pe, "_pool_walk", walk), mock.patch.object(pe, "evaluate_in_flatland", serial),
            mock.patch.object(dlm, "evaluate_in_flatland", serial), mock.patch.object(pe, "tier1_record_fresh", fresh),
            mock.patch.object(ev_mod, "tier1_record_fresh", fresh)]


def climb_to_file(path, *, schedule="async", seed=0, workers=4, merge=True, resume=False, kill_after=None,
                  raise_after=None, anchors=ANCHORS, max_norm=25.0, report=None, flushes=None):
    """
    Micro-climb *anchors* on the whole plane with a virtual-clock pool, rows written to *path* by the real JSONL
    writer (``worker_pool`` + ``write_jsonl_line``), as the finalization does.

    :param path: Shard JSONL (appended to).
    :param resume: Load the walk cache from *path* first (a restart).
    :param kill_after: SIGKILL this process at that clock advance (a hard kill: no ``finally`` runs).
    :param raise_after: Raise ``RuntimeError`` at that clock advance (an exception path).
    :param flushes: Optional list, filled with the file size after every chunk flush.
    :return: Refined ``(z tuple, δ)`` per anchor.
    """
    from dreamer.utils.multi_processing import load_seen_trajectories, sink_item_dto, worker_pool, write_jsonl_line
    from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids
    shard = whole_plane_shard()
    geom = FlatlandGeometry(shard)

    def on_advance(n):
        if kill_after is not None and n >= kill_after:
            os.kill(os.getpid(), signal.SIGKILL)
        if raise_after is not None and n >= raise_after:
            raise RuntimeError("walltime")

    pool = VirtualClockPool(workers, seed, on_advance)
    cmf_id, shard_id, enc = derive_cmf_and_shard_ids(shard)
    seen = load_seen_trajectories(path) if resume else {}
    with ExitStack() as stack:
        for p in _patches(shard):
            stack.enter_context(p)
        with worker_pool(worker_fn=sink_item_dto, writer_fn=write_jsonl_line, output_path=path) as push:
            if flushes is not None:
                inner = push.write_chunk

                def spy(items):
                    inner(items)
                    flushes.append(os.path.getsize(path))
                push.write_chunk = spy
            ctx = dict(geom=geom, shard=shard, start=shard.get_interior_point(), constant=e, cmf_id=cmf_id,
                       shard_id=shard_id, shard_encoding_str=enc, sink=push, seen_trajectories=seen,
                       handler_cache={})
            out = dlm.parallel_micro_climb(
                [(np.asarray(z, dtype=np.int64), landscape(z)) for z in anchors], geom=geom, eval_ctx=ctx,
                max_norm=max_norm, traj_norm="l2", improve_threshold=1e-9, pool=pool, merge_converged=merge,
                schedule=schedule, report=report)
    return [(tuple(int(v) for v in z), d) for z, d in out]


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """The 'rounds' file and result (seed 0), and its chunk boundaries (file sizes after each flush)."""
    path = str(tmp_path_factory.mktemp("ref") / "shard.jsonl")
    flushes, report = [], {}
    res = climb_to_file(path, schedule="rounds", seed=0, flushes=flushes, report=report)
    data = open(path, "rb").read()
    assert data.count(b"\n") > 50, "too few rows: the test would be vacuous"
    return res, data, flushes, report


# ---------------------------------------------------------------------------
# Byte identity
# ---------------------------------------------------------------------------

class TestByteIdentity:
    @pytest.mark.parametrize("seed", range(40))
    def test_async_file_equals_rounds_file(self, tmp_path, reference, seed):
        """Async with random walk timings (40 seeds, 2–8 workers): the same result and the byte-identical file."""
        ref_res, ref_data, _, _ = reference
        path = str(tmp_path / "s.jsonl")
        report = {}
        res = climb_to_file(path, schedule="async", seed=seed, workers=2 + seed % 7, report=report)
        assert report["schedule"] == "async"
        assert res == ref_res
        assert open(path, "rb").read() == ref_data

    @pytest.mark.parametrize("seed", range(5))
    def test_rounds_file_independent_of_batch_completion_order(self, tmp_path, reference, seed):
        """Rounds whose batch walks complete in a shuffled order: the byte-identical file."""
        path = str(tmp_path / "s.jsonl")
        climb_to_file(path, schedule="rounds", seed=100 + seed, workers=3)
        assert open(path, "rb").read() == reference[1]

    @pytest.mark.parametrize("schedule,seed", [("async", 3), ("async", 11), ("rounds", 0)])
    def test_unmerged_file_equals_merged_file(self, tmp_path, reference, schedule, seed):
        """Merging climbs (R84) changes neither the rows nor their order."""
        path = str(tmp_path / "s.jsonl")
        res = climb_to_file(path, schedule=schedule, seed=seed, merge=False)
        assert res == reference[0]
        assert open(path, "rb").read() == reference[1]

    def test_rows_written_during_the_climb(self, tmp_path, reference):
        """Several chunks are flushed (not only one write at the end), one per round under 'rounds'."""
        _, data, flushes, report = reference
        assert len(flushes) >= 5 and flushes[-1] == len(data)
        assert report["chunks"] == len(flushes) and report["rows"] == data.count(b"\n")
        path = str(tmp_path / "s.jsonl")
        aflushes, areport = [], {}
        climb_to_file(path, schedule="async", seed=7, flushes=aflushes, report=areport)
        assert len(aflushes) >= 5
        assert set(aflushes) <= set(flushes)          # async flushes end on round (chunk) boundaries too
        assert areport["rows"] == report["rows"]

    def test_unpruned_fan_filtered_equals_pruned_fan(self):
        """The chunk bookkeeping uses the unpruned fan; filtered by ``visited`` it is exactly the climb's fan."""
        geom = FlatlandGeometry(whole_plane_shard())
        rng = np.random.default_rng(0)
        for _ in range(60):
            z = np.array([int(v) for v in rng.integers(-9, 10, size=2)])
            if not z.any():
                continue
            full = dlm.resolution_probe_rays(z, geom, 30.0, "l2", None)
            visited = {primitive_ray_key(r, geom) for r in full if rng.random() < 0.4}
            pruned = dlm.resolution_probe_rays(z, geom, 30.0, "l2", visited)
            filtered = [r for r in full if primitive_ray_key(r, geom) not in visited]
            assert [tuple(r) for r in filtered] == [tuple(r) for r in pruned]


# ---------------------------------------------------------------------------
# Crashes: hard kill, exception, restart
# ---------------------------------------------------------------------------

def _run_killed(path, seed, kill_after):
    """Run :func:`climb_to_file` in a subprocess that SIGKILLs itself at clock advance *kill_after*."""
    code = (f"import sys; sys.path.insert(0, {TESTS_DIR!r}); import test_micro_climb_chunks as t; "
            f"t.climb_to_file({path!r}, schedule='async', seed={seed}, kill_after={kill_after})")
    proc = subprocess.run([sys.executable, "-c", code], cwd=TESTS_DIR, env=dict(os.environ), capture_output=True,
                          timeout=300)
    return proc


class TestCrash:
    @pytest.mark.parametrize("seed,kill_after", [(1, 60), (2, 90), (5, 120)])
    def test_hard_kill_leaves_whole_chunks_and_restart_completes_identically(self, tmp_path, reference, seed,
                                                                              kill_after):
        """SIGKILL mid-climb: the file is a byte prefix of the full file ending on a chunk boundary; a restart from
        it (other timing) appends exactly the rest — the final file is byte-identical."""
        ref_res, ref_data, flushes, _ = reference
        path = str(tmp_path / "s.jsonl")
        proc = _run_killed(path, seed, kill_after)
        assert proc.returncode == -signal.SIGKILL, proc.stderr.decode()[-3000:]
        data = open(path, "rb").read() if os.path.exists(path) else b""
        assert ref_data.startswith(data)
        assert len(data) in set(flushes) | {0}         # whole chunks only
        assert 0 < len(data) < len(ref_data), "kill point outside the climb — the test would be vacuous"
        res = climb_to_file(path, schedule="async", seed=seed + 50, resume=True)
        assert res == ref_res
        assert open(path, "rb").read() == ref_data

    @pytest.mark.parametrize("raise_after", [60, 100])
    def test_exception_flushes_buffer_and_restart_completes(self, tmp_path, reference, raise_after):
        """An exception mid-climb: the buffered rows are flushed (complete lines, no duplicate); a restart
        completes with the same result and the same rows."""
        ref_res, ref_data, flushes, _ = reference
        path = str(tmp_path / "s.jsonl")
        with pytest.raises(RuntimeError, match="walltime"):
            climb_to_file(path, schedule="async", seed=4, raise_after=raise_after)
        data = open(path, "rb").read()
        assert data.endswith(b"\n") and 0 < len(data) < len(ref_data)
        lines = data.splitlines()
        for line in lines:
            json.loads(line)
        assert len(set(lines)) == len(lines) and set(lines) <= set(ref_data.splitlines())
        whole = max((f for f in flushes if ref_data[:f] == data[:f]), default=0)
        assert whole > 0                                # complete chunks were already on disk before the error
        res = climb_to_file(path, schedule="async", seed=9, resume=True)
        assert res == ref_res
        final = open(path, "rb").read().splitlines()
        assert len(final) == len(set(final)) and sorted(final) == sorted(ref_data.splitlines())


# ---------------------------------------------------------------------------
# Bounded buffer
# ---------------------------------------------------------------------------

class TestBuffer:
    def test_report_and_bound(self, tmp_path, reference):
        """``max_buffered_rows`` is reported and below the total; every row is flushed by the end."""
        path = str(tmp_path / "s.jsonl")
        report = {}
        climb_to_file(path, schedule="async", seed=3, report=report)
        assert 0 < report["max_buffered_rows"] < report["rows"] == reference[3]["rows"]
        assert sum(report["chunk_rows"]) == report["rows"]

    @pytest.mark.parametrize("seed", range(6))
    def test_buffer_holds_only_open_chunks_and_the_bound_only_rises(self, tmp_path, monkeypatch, reference, seed):
        """After every flush no buffered row belongs to a complete chunk (nothing flushable is held), and the
        completed-chunk bound never goes down (each chunk is written once, in order)."""
        from dreamer.search.methods.flatland.row_chunks import ChunkedRowSink
        bounds, inner = [], ChunkedRowSink.flush_below

        def spy(self, bound):
            n = inner(self, bound)
            assert all(self._chunk(tid) >= bound for tid in self._rows)
            assert self.buffered == sum(len(v) for v in self._rows.values())
            bounds.append(bound)
            return n
        monkeypatch.setattr(ChunkedRowSink, "flush_below", spy)
        path = str(tmp_path / "s.jsonl")
        report = {}
        climb_to_file(path, schedule="async", seed=seed, workers=1 + seed, report=report)
        assert bounds and bounds == sorted(bounds)
        assert open(path, "rb").read() == reference[1]

    def test_lockstep_timing(self, tmp_path, monkeypatch, reference):
        """Equal walk durations and unlimited workers: the same file, and the buffer stays well below the total."""
        monkeypatch.setattr(VirtualClockPool, "_duration", lambda self, key: 10.0)
        path = str(tmp_path / "s.jsonl")
        report = {}
        climb_to_file(path, schedule="async", seed=0, workers=10_000, report=report)
        assert open(path, "rb").read() == reference[1]
        assert report["max_buffered_rows"] < report["rows"] / 2

    def test_no_sink_no_buffer(self, monkeypatch):
        """An evaluation context without a sink (replays, synthetic tests): nothing is buffered."""
        shard = whole_plane_shard()
        geom = FlatlandGeometry(shard)

        class Sim:
            def __init__(self):
                self.cache = {}

            def submit(self, z):
                k = primitive_ray_key(z, geom)
                return k, (landscape(z), True)

            def pending(self):
                return 0

            def wait(self):
                return []
        monkeypatch.setattr(dlm, "make_async_evaluator", lambda ctx, pool: Sim())
        report = {}
        out = dlm.parallel_micro_climb([(np.array([2, 1]), landscape((2, 1)))], geom=geom, eval_ctx={},
                                       max_norm=20.0, traj_norm="l2", improve_threshold=1e-9, pool=object(),
                                       schedule="async", report=report)
        assert len(out) == 1 and report["rows"] == 0 and report["max_buffered_rows"] == 0


# ---------------------------------------------------------------------------
# Real walks
# ---------------------------------------------------------------------------

class TestRealCMFOrder:
    def test_log2_rows_in_the_same_order(self, log2_shard):
        """Real walks, results ready in random order: the rows reach the sink in the same order under 'rounds' and
        under 'async' (two timings)."""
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
            del sink[:]
            dlm.parallel_micro_climb(anchors, geom=geom, eval_ctx=ctx, max_norm=12.0, traj_norm="l1",
                                     improve_threshold=1e-9, pool=pool, schedule=schedule)
            pool.close()
            out[(schedule, seed)] = [d.to_json_line() for _, _, d in sink]
        assert len(out[("rounds", 0)]) > 3
        assert out[("async", 1)] == out[("rounds", 0)] == out[("async", 2)]


# ---------------------------------------------------------------------------
# Writer pieces
# ---------------------------------------------------------------------------

class TestWriterPieces:
    def test_write_chunk_is_on_disk_at_once(self, tmp_path):
        """``push.write_chunk`` writes the lines in order and flushes before the writer closes."""
        from dreamer.utils.multi_processing import worker_pool, write_jsonl_line
        path = str(tmp_path / "f.jsonl")
        with worker_pool(worker_fn=None, writer_fn=write_jsonl_line, output_path=path) as push:
            push.write_chunk([{"trajectory_id": "a", "delta": 1}, {"trajectory_id": "b", "delta": 2}])
            assert [json.loads(x)["trajectory_id"] for x in open(path).read().splitlines()] == ["a", "b"]

    def test_chunked_sink_orders_and_writes_through(self):
        """Keyed rows come out by (chunk, id); a row without an id is written through at once; unknown chunks wait
        for ``flush_all``."""
        from dreamer.search.methods.flatland.row_chunks import ChunkedRowSink
        out = []
        chunks = {"b": 0, "a": 1, "c": 0}
        sink = ChunkedRowSink(out.append, chunks.get)
        for tid in ("a", "b", "z", "c"):
            sink.keyed(tid, tid)
        sink("plain")
        assert out == ["plain"]
        assert sink.flush_below(1) == 2 and out == ["plain", "b", "c"]
        assert sink.flush_below(5) == 1 and out[-1] == "a"
        assert sink.flush_all() == 1 and out[-1] == "z"
        assert sink.max_buffered == 4 and sink.buffered == 0 and sink.chunk_rows == [2, 1, 1]
