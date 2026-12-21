"""Tests for the stage-wide process pool and buffered single writer.

Coverage:
  - Core budget / ``STAGE_POOL_WORKERS`` cap resolution (incl. edge values).
  - ``StagePool``: serial and multi-process paths, ordered results, the stage
    context (shards / extra) inside tasks, error isolation, state cleanup.
  - ``BufferedJsonlWriter``: batching (one open per batch), timeout flush,
    multiple files, ``write_jsonl_line`` compatibility, empty edge case.
  - ``run_tier1_task`` known answer: identical rows to a direct serial walk.
  - Stage equivalence: the analyzer, ``SearcherModV1`` and the Tier-3
    post-process write the **same rows** (and the analyzer the same
    priorities) whether their stage pool runs serially or on 2 processes.

The autouse ``serial_stage_pools`` fixture (conftest) pins stage pools to serial;
tests of the multi-process path override ``STAGE_POOL_WORKERS`` explicitly.
"""

import builtins
import json
import os
import time

import pytest
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e
from dreamer.configs.system import sys_config
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.extraction.shard import Shard
from dreamer.utils.multi_processing import write_jsonl_line
from dreamer.utils.stage_pool import (
    BufferedJsonlWriter,
    StagePool,
    TaskError,
    Tier1Result,
    Tier1Task,
    resolve_stage_workers,
    run_tier1_task,
    stage_extra,
    stage_shard,
    total_core_budget,
)
from dreamer.utils.storage.trajectory_attributes import (
    TrajectoryAttributesHandler,
    build_trajectory_dtos,
    derive_cmf_and_shard_ids,
)


# ---------------------------------------------------------------------------
# Module-level task functions (must be picklable for the spawned workers)
# ---------------------------------------------------------------------------

class _FakeShard:
    """Minimal shard stand-in (picklable): a CMF reference, a cache and a label."""

    def __init__(self, label, cmf):
        from dreamer.utils.storage.frequency_list import FrequencyList
        self.label = label
        self.cmf = cmf
        self.cache = FrequencyList(10)


from collections import namedtuple  # noqa: E402

_T = namedtuple("_T", ["shard_idx", "x"])


def _echo_task(t):
    """Return the task value with the stage context it was executed under (odd values fail)."""
    if isinstance(t, _T):
        if t.x % 2:
            return TaskError(t.x, "odd")
        sh = stage_shard(t.shard_idx)
        return t.x, (sh.label, sh.cmf, type(sh.cache).__name__), stage_extra("tag"), os.getpid()
    return t, None, stage_extra("tag"), os.getpid()


def _worker_shard_count(_):
    """How many shards does this worker hold?"""
    from dreamer.utils.stage_pool import _STAGE_STATE
    return len(_STAGE_STATE["shards"])


def _head_waits_for_the_rest(t):
    """Task 0 returns only after every other task has finished (marker files); 3 and 5 fail.

    Deterministic replacement of a sleep: with an ordered stream the other tasks are
    never all submitted while task 0 runs, so task 0 would time out and arrive first.
    """
    i, folder, n = t
    if i == 0:
        deadline = time.monotonic() + 30
        while len(os.listdir(folder)) < n - 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        return 0
    open(os.path.join(folder, str(i)), "w").close()
    return TaskError(i, "odd") if i in (3, 5) else i


def _maybe_fail_task(x):
    """Fail (by returning a TaskError) on odd inputs."""
    if x % 2:
        return TaskError(x, "odd")
    return x * 10


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_cmf():
    """1F1(z=1) — a minimal 2-symbol CMF."""
    return rt_pFq(1, 1, sp.Integer(1))


@pytest.fixture
def symbols(simple_cmf):
    return list(simple_cmf.matrices.keys())


@pytest.fixture
def simple_shard(simple_cmf, symbols):
    """A bounded shard with two hyperplanes and an interior point at (1,1)."""
    zero = Position({s: sp.Integer(0) for s in symbols})
    hps = [Hyperplane(symbols[0], symbols), Hyperplane(symbols[1], symbols)]
    interior = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
    return Shard(simple_cmf, e, hps, [1, 1], zero, interior)


@pytest.fixture
def two_workers(monkeypatch):
    """Allow a real 2-process stage pool for this test."""
    monkeypatch.setattr(sys_config, "STAGE_POOL_WORKERS", 2)
    monkeypatch.setattr(sys_config, "TOTAL_CORES", 2)


def _rows(path):
    """All JSON rows of a JSONL file as a sorted list of canonical strings."""
    with open(path) as f:
        return sorted(json.dumps(json.loads(ln), sort_keys=True) for ln in f if ln.strip())


# ---------------------------------------------------------------------------
# Core budget
# ---------------------------------------------------------------------------

def test_resolve_stage_workers(monkeypatch):
    """STAGE_POOL_WORKERS caps the core budget; unset / non-positive means the full budget; floor 1."""
    for cap, budget, expected in ((None, 8, 8), (-3, 8, 8), (3, 8, 3), (20, 8, 8), (None, 0, 1)):
        monkeypatch.setattr(sys_config, "STAGE_POOL_WORKERS", cap)
        assert resolve_stage_workers(budget) == expected, (cap, budget)


# ---------------------------------------------------------------------------
# StagePool
# ---------------------------------------------------------------------------

def test_serial_pool_context_errors_and_cleanup():
    """Serial pool: in-process, ordered, stage context visible, task errors isolated, state cleared."""
    shard = _FakeShard("shard-A", "CMF")
    with StagePool([shard], workers=1, extra={"tag": "T"}) as pool:
        assert not pool.parallel
        out = list(pool.imap(_echo_task, [_T(0, x) for x in (0, 1, 2)]))
        assert list(pool.imap(_echo_task, [])) == []
        assert list(pool.imap_unordered(_maybe_fail_task, [0, 2, 4])) == [0, 20, 40]
    assert out[0][0] == 0 and out[2][0] == 2
    assert isinstance(out[1], TaskError) and out[1].key == 1
    assert all(o[1] == ("shard-A", "CMF", "FrequencyList") and o[2] == "T" for o in (out[0], out[2]))
    assert {out[0][3], out[2][3]} == {os.getpid()}
    with pytest.raises(KeyError):
        stage_shard(0)


@pytest.mark.timeout(180)
def test_parallel_pool_order_context_errors_and_shard_bound(two_workers, monkeypatch):
    """2 processes: results in task order with the right shard/extra; errors isolated; workers
    hold only the shards they used (a 9D CMF has >300k shards); STAGE_POOL_CHUNKSIZE=3 gives the
    same ordered results and the same TaskError keys as chunksize 1."""
    shards = [_FakeShard(f"s{i}", "CMF-1") for i in range(500)]
    tasks = [_T((i // 2) % 2, i) for i in range(20)]
    with StagePool(shards, extra={"tag": "T"}) as pool:
        assert pool.parallel and pool.workers == 2
        out = list(pool.imap(_echo_task, tasks))
        counts = list(pool.imap(_worker_shard_count, range(4)))
        monkeypatch.setattr(sys_config, "STAGE_POOL_CHUNKSIZE", 3)
        chunked = list(pool.imap(_echo_task, tasks))
        chunked_unordered = list(pool.imap_unordered(_maybe_fail_task, range(11)))
    strip_pid = [o if isinstance(o, TaskError) else o[:3] for o in out]
    assert [o if isinstance(o, TaskError) else o[:3] for o in chunked] == strip_pid
    assert sorted(o.key for o in chunked_unordered if isinstance(o, TaskError)) == [1, 3, 5, 7, 9]
    assert sorted(o for o in chunked_unordered if not isinstance(o, TaskError)) == [0, 20, 40, 60, 80, 100]
    assert [o.key for o in out if isinstance(o, TaskError)] == list(range(1, 20, 2))
    good = [(t, o) for t, o in zip(tasks, out) if not isinstance(o, TaskError)]
    assert [o[0] for _, o in good] == list(range(0, 20, 2))      # delivery is in task order
    for t, o in good:
        assert o[1] == (shards[t.shard_idx].label, "CMF-1", "FrequencyList") and o[2] == "T"
    assert os.getpid() not in {o[3] for _, o in good}             # ran in worker processes
    assert max(counts) <= 2


@pytest.mark.timeout(180)
def test_unordered_slow_head_task_does_not_block_the_others(two_workers, tmp_path):
    """R58 (b): imap_unordered keeps submitting while task 0 runs; error keys are kept."""
    n = 12
    with StagePool([]) as pool:
        out = list(pool.imap_unordered(_head_waits_for_the_rest, [(i, str(tmp_path), n) for i in range(n)]))
    assert out[-1] == 0                                           # ordered imap would yield task 0 first
    assert sorted(o.key for o in out if isinstance(o, TaskError)) == [3, 5]
    assert sorted(o for o in out if not isinstance(o, TaskError)) == [i for i in range(n) if i not in (3, 5)]


# ---------------------------------------------------------------------------
# BufferedJsonlWriter
# ---------------------------------------------------------------------------

class TestBufferedJsonlWriter:
    def test_batches_opens_and_keeps_line_order(self, tmp_path, monkeypatch):
        """One file open per batch (not per line), remainder flushed on close, lines in order."""
        path = str(tmp_path / "a.jsonl")
        opens = [0]
        real_open = builtins.open

        def counting_open(p, mode="r", *a, **k):
            if str(p) == path and "a" in mode:
                opens[0] += 1
            return real_open(p, mode, *a, **k)

        monkeypatch.setattr(builtins, "open", counting_open)
        with BufferedJsonlWriter(batch_size=4, flush_timeout=1e9) as w:
            for i in range(10):
                w.write_line(path, json.dumps({"i": i}))
            assert opens[0] == 2           # two full batches flushed
        assert opens[0] == 3               # remainder flushed on close
        with real_open(path) as f:
            assert [json.loads(x)["i"] for x in f] == list(range(10))

    def test_timeout_flush_parent_dirs_and_no_empty_files(self, tmp_path):
        """A timeout flushes every path, missing parents are created, no writes create no file."""
        with BufferedJsonlWriter():
            pass
        assert list(tmp_path.iterdir()) == []
        a, b = str(tmp_path / "a.jsonl"), str(tmp_path / "deep" / "dir" / "b.jsonl")
        w = BufferedJsonlWriter(batch_size=1000, flush_timeout=0.0)
        w.write_line(a, "{}")
        w.write_line(b, "{}")  # timeout elapsed → flushes both paths
        assert os.path.exists(a) and os.path.exists(b)
        w.close()

    def test_rows_buffered_before_a_raising_stage_are_flushed(self, tmp_path):
        """A stage that raises inside ``with BufferedJsonlWriter()`` still gets every row written before the error
        onto disk (the analyzer / search / Tier-3 stages rely on this to resume after a crash)."""
        path = str(tmp_path / "crash.jsonl")
        with pytest.raises(RuntimeError, match="stage died"):
            with BufferedJsonlWriter(batch_size=1000, flush_timeout=1e9) as w:
                for i in range(3):
                    w.write_line(path, json.dumps({"i": i}))
                raise RuntimeError("stage died")
        with open(path) as f:
            assert [json.loads(x)["i"] for x in f] == [0, 1, 2]

    def test_write_jsonl_line_compat_drops_structural_patch(self, tmp_path):
        """A patch carrying only the row identity is dropped; real patches are written."""
        path = str(tmp_path / "p.jsonl")
        with BufferedJsonlWriter() as w:
            write_jsonl_line({"trajectory_id": "t", "constant": "e"}, w.sink(path))  # no-op patch
            write_jsonl_line({"trajectory_id": "t", "constant": "e", "x": 1}, w.sink(path))
        with open(path) as f:
            assert [json.loads(x) for x in f] == [{"trajectory_id": "t", "constant": "e", "x": 1}]


# ---------------------------------------------------------------------------
# run_tier1_task — known answer against the direct serial walk
# ---------------------------------------------------------------------------

class TestRunTier1Task:
    def _task(self, shard, symbols, constants):
        cmf_id, shard_id, enc = derive_cmf_and_shard_ids(shard)
        traj = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(2)})
        start = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
        return Tier1Task("k", 0, traj, start, constants, cmf_id, shard_id, enc), traj, start

    def test_matches_direct_walk(self, simple_shard, symbols):
        """Pool task rows and trajectory matrix equal a direct serial walk of the same trajectory."""
        task, traj, start = self._task(simple_shard, symbols, (e,))
        with StagePool([simple_shard], workers=1):
            res = run_tier1_task(task, want_matrix=True)
        assert isinstance(res, Tier1Result) and res.key == "k"

        handler = TrajectoryAttributesHandler.from_cmf(
            simple_shard.cmf, traj, start, constant=None, searchable=simple_shard,
        )
        expected = build_trajectory_dtos(
            handler, cmf_id=task.cmf_id, shard_id=task.shard_id,
            cmf_name=simple_shard.cmf_name, shard_encoding_str=task.shard_encoding_str,
            start=start, direction=traj, constants=[e],
        )
        assert [d.to_json_line() for d in res.dtos] == [d.to_json_line() for d in expected]
        assert res.matrix == handler.trajectory_matrix

    def test_no_constants_and_failure(self, simple_shard, symbols):
        """No constants gives the matrix only; a raising walk becomes a keyed TaskError."""
        task, _, _ = self._task(simple_shard, symbols, ())
        with StagePool([simple_shard], workers=1):
            res = run_tier1_task(task, want_matrix=True)
        assert res.dtos == [] and res.matrix is not None

        class _Boom:
            @staticmethod
            def from_cmf(*a, **k):
                raise RuntimeError("boom")

        task, _, _ = self._task(simple_shard, symbols, (e,))
        with StagePool([simple_shard], workers=1):
            res = run_tier1_task(task, handler_cls=_Boom)
        assert isinstance(res, TaskError) and res.key == "k" and "boom" in res.message


# ---------------------------------------------------------------------------
# Stage equivalence: serial vs 2-process pool
# ---------------------------------------------------------------------------

def _run_analyzer(shard, out_dir, monkeypatch):
    from dreamer.analysis.analyzers.serial_scan.analyzer_mod import AnalyzerModV1
    from dreamer.configs.analysis import analysis_config

    monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(out_dir))
    monkeypatch.setattr(sys_config, "EXPORT_CMFS", None)
    monkeypatch.setattr(analysis_config, "IDENTIFY_THRESHOLD", -1)
    monkeypatch.setattr(analysis_config, "STORE_TRAJECTORIES_SEPARATELY", False)
    return AnalyzerModV1({e: [shard]}).execute()


@pytest.mark.timeout(300)
class TestStageEquivalence:
    def test_analyzer_parallel_matches_serial_and_rerun_reuses_cache(self, simple_shard, tmp_path, monkeypatch):
        """Analyzer rows/priorities are identical serial vs 2 processes; a fully cached rerun creates no pool."""
        import dreamer.analysis.analyzers.serial_scan.analyzer_mod as am

        _, shard_id, _ = derive_cmf_and_shard_ids(simple_shard)
        serial_dir, par_dir = tmp_path / "serial", tmp_path / "parallel"

        serial = _run_analyzer(simple_shard, serial_dir, monkeypatch)
        monkeypatch.setattr(sys_config, "STAGE_POOL_WORKERS", 2)
        monkeypatch.setattr(sys_config, "TOTAL_CORES", 2)
        parallel = _run_analyzer(simple_shard, par_dir, monkeypatch)

        serial_text = (serial_dir / f"{shard_id}.jsonl").read_text()
        assert _rows(serial_dir / f"{shard_id}.jsonl"), "analysis wrote no rows"
        # Ordered delivery ⇒ identical file order too.
        assert serial_text == (par_dir / f"{shard_id}.jsonl").read_text()
        assert {c.name: len(v) for c, v in serial.items()} == {c.name: len(v) for c, v in parallel.items()}

        def _no_pool(*a, **k):
            raise AssertionError("pool must not be created when everything is cached")

        monkeypatch.setattr(am, "StagePool", _no_pool)
        _run_analyzer(simple_shard, serial_dir, monkeypatch)
        assert (serial_dir / f"{shard_id}.jsonl").read_text() == serial_text

    def test_analyzer_consumes_unordered_but_writes_rows_in_task_order(self, simple_shard, tmp_path, monkeypatch):
        """R58: the analysis takes results as they finish; the shard file must not depend on arrival order."""
        _, shard_id, _ = derive_cmf_and_shard_ids(simple_shard)
        _run_analyzer(simple_shard, tmp_path / "base", monkeypatch)
        base = (tmp_path / "base" / f"{shard_id}.jsonl").read_text()
        assert len(base.splitlines()) > 1

        called = []

        def reversed_unordered(self, fn, tasks):
            called.append(True)
            return iter(list(self.imap(fn, tasks))[::-1])    # worst-case arrival order

        monkeypatch.setattr(StagePool, "imap_unordered", reversed_unordered, raising=False)
        _run_analyzer(simple_shard, tmp_path / "rev", monkeypatch)
        assert called, "the analysis must use StagePool.imap_unordered"
        assert (tmp_path / "rev" / f"{shard_id}.jsonl").read_text() == base

    def test_search_parallel_matches_serial(self, simple_shard, tmp_path, monkeypatch):
        """Hedgehog search writes the same rows in the same order serial vs 2 processes."""
        from dreamer.configs import config
        from dreamer.search.searchers.hedgehog_scan_mod import SearcherModV1

        _, shard_id, _ = derive_cmf_and_shard_ids(simple_shard)
        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
        monkeypatch.setattr(config.analysis, "STORE_TRAJECTORIES_SEPARATELY", False)

        outs = {}
        for name, workers in (("serial", 1), ("parallel", 2)):
            out = tmp_path / name
            monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(out))
            monkeypatch.setattr(sys_config, "STAGE_POOL_WORKERS", workers)
            monkeypatch.setattr(sys_config, "TOTAL_CORES", 2)
            SearcherModV1({e: [simple_shard]}, use_LIReC=False).execute()
            outs[name] = out / f"{shard_id}.jsonl"
        assert _rows(outs["serial"]), "search wrote no rows"
        assert outs["serial"].read_text() == outs["parallel"].read_text()

    def test_tier3_parallel_matches_serial(self, simple_shard, tmp_path, monkeypatch):
        """Tier-3 post-process writes one patch per row, identical serial vs 2 processes."""
        from dreamer.configs import config
        from dreamer.post_process.tier3_post_process_mod import Tier3PostProcessModV1

        cmf_id, shard_id, _ = derive_cmf_and_shard_ids(simple_shard)
        monkeypatch.setattr(config.post_process, "TIER3_ATTRIBUTES", ("traj_size",))
        base = [
            {"trajectory_id": f"t{i}", "cmf_id": cmf_id, "shard_id": shard_id,
             "constant": e.name, "start_point": [1, 1], "direction": [1, i]}
            for i in (1, 2, 3)
        ]
        outs = {}
        for name, workers in (("serial", 1), ("parallel", 2)):
            out = tmp_path / name
            out.mkdir()
            path = out / f"{shard_id}.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in base))
            monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(out))
            monkeypatch.setattr(sys_config, "STAGE_POOL_WORKERS", workers)
            monkeypatch.setattr(sys_config, "TOTAL_CORES", 2)
            Tier3PostProcessModV1({e: [simple_shard]}).execute()
            outs[name] = path.read_text()
        patches = outs["serial"].splitlines()[len(base):]
        assert len(patches) == len(base)
        assert all("traj_size" in json.loads(p) for p in patches), patches
        assert outs["serial"] == outs["parallel"]


# ---------------------------------------------------------------------------
# Failure paths
# ---------------------------------------------------------------------------

@pytest.mark.timeout(180)
class TestFailurePaths:
    def test_pool_terminated_and_state_cleared_on_exception(self, two_workers):
        """An exception inside the ``with`` block terminates the workers, shuts the
        manager down and clears the stage state (no leaked processes)."""
        with pytest.raises(RuntimeError):
            with StagePool([_FakeShard("shard-A", "CMF")]) as pool:
                assert list(pool.imap(_echo_task, [_T(0, 2), _T(0, 4)]))[0][0] == 2   # workers started
                procs = list(pool._pool._executor._processes.values())
                assert procs
                raise RuntimeError("producer failed")
        assert pool._pool is None and pool._manager is None
        assert all(not p.is_alive() for p in procs)
        with pytest.raises(KeyError):
            stage_shard(0)

    def test_analyzer_skips_failed_walks(self, simple_shard, tmp_path, monkeypatch):
        """A walk that raises inside a task is logged and skipped: no rows are
        written for it and the stage still completes (mirrors the serial path)."""
        def boom(*a, **k):
            raise RuntimeError("walk failed")

        monkeypatch.setattr(TrajectoryAttributesHandler, "from_cmf", boom)
        result = _run_analyzer(simple_shard, tmp_path, monkeypatch)
        _, shard_id, _ = derive_cmf_and_shard_ids(simple_shard)
        assert not (tmp_path / f"{shard_id}.jsonl").exists() or _rows(tmp_path / f"{shard_id}.jsonl") == []
        assert result == {e: []}

    def test_search_skips_failed_walks(self, simple_shard, tmp_path, monkeypatch):
        """``SearcherModV1`` logs and skips a failing trajectory instead of aborting."""
        from dreamer.configs import config
        from dreamer.search.searchers.hedgehog_scan_mod import SearcherModV1

        def boom(*a, **k):
            raise RuntimeError("walk failed")

        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
        monkeypatch.setattr(config.analysis, "STORE_TRAJECTORIES_SEPARATELY", False)
        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
        monkeypatch.setattr(TrajectoryAttributesHandler, "from_cmf", boom)
        SearcherModV1({e: [simple_shard]}, use_LIReC=False).execute()
        _, shard_id, _ = derive_cmf_and_shard_ids(simple_shard)
        path = tmp_path / f"{shard_id}.jsonl"
        assert not path.exists() or _rows(path) == []
