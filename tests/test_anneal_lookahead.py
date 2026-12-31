"""Tests for the speculative look-ahead of simulated annealing.

The look-ahead (``WalkPrefetcher`` + ``evaluate_batch(prefetcher=, speculate=)``)
must change only **when** walks run, never what the search does.  These tests pin:

  - ``WalkPrefetcher``: capacity / all-or-nothing groups, skipping of known
    directions, take-once semantics, eviction, and that speculative results are
    never committed (no sink, no ``seen`` row) until requested.
  - ``evaluate_batch`` with a prefetcher returns the same values and commits the
    same sink items in the same order as without one.
  - ``lookahead_enabled`` policy (off / on / auto thresholds) and the
    speculative candidate groups and their order.
  - **End-to-end equivalence**: simulated annealing on a real 2F1 log(2) shard
    (d_flat = 3), with real walks, emits the identical sequence of rows, the
    identical ``seen`` cache and leaves its RNG in the identical state with the
    look-ahead on and off — at low temperature, so rejections, Metropolis draws
    and length doubling run — while the look-ahead actually serves walks
    (guards against a vacuous pass).
  - The same equivalence through ``SimulatedAnnealingMod`` on a real 2-process
    eval pool (byte-identical JSONL).

The in-process ``_InlinePool`` runs every task synchronously in the test process
(after the real ``_pool_init``), so the walks are real but deterministic.
"""

import os

import numpy as np
import pytest
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e, log
from dreamer.configs import config
from dreamer.configs.search import LEGACY_ANNEAL_SETTINGS
from dreamer.configs.system import sys_config
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.extraction.shard import Shard
from dreamer.search.methods.annealing import annealing_scan as an
from dreamer.search.methods.annealing.annealing_scan import (
    SimulatedAnnealingSearch,
    _next_step_groups,
    _ranked_next_groups,
    lookahead_enabled,
)
from dreamer.search.methods.flatland import parallel_eval as pe
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
from dreamer.search.methods.flatland.parallel_eval import WalkPrefetcher, evaluate_batch
from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids


# ---------------------------------------------------------------------------
# In-process pool double
# ---------------------------------------------------------------------------

class _Done:
    """A finished ``AsyncResult`` stand-in."""

    def __init__(self, value):
        self._value = value
        self.got = False
        self.discarded = False

    def ready(self):
        return True

    def get(self):
        self.got = True
        return self._value

    def discard(self):
        self.discarded = True


class _Pending(_Done):
    """An ``AsyncResult`` stand-in that reports not-ready until released."""

    def __init__(self, value):
        super().__init__(value)
        self.released = False

    def ready(self):
        return self.released


class _InlinePool:
    """Runs pool tasks synchronously in-process (real ``_pool_walk``).

    :param shard, start: handed to the real ``_pool_init`` once, like a pool
        initializer would in each worker.
    :param processes: reported worker count (drives look-ahead capacity).
    :param pending: when True, ``apply_async`` results report not-ready until
        ``release_all`` (exercises the capacity accounting).
    """

    def __init__(self, shard, start, processes=8, pending=False):
        pe._pool_init(config.export_configurations(), shard, start)
        self._processes = processes
        self.pending = pending
        self.async_results = []
        self.calls = 0

    def apply_async(self, fn, args):
        self.calls += 1
        res = (_Pending if self.pending else _Done)(fn(*args))
        self.async_results.append(res)
        return res

    def imap_unordered(self, fn, iterable, chunksize=1):
        for a in iterable:
            self.calls += 1
            yield fn(a)

    def release_all(self):
        for r in self.async_results:
            r.released = True

    def close(self):
        pass

    def join(self):
        pass


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_shard():
    """1F1(z=1) bounded shard (x >= 0, y >= 0) with interior point (1, 1)."""
    cmf = rt_pFq(1, 1, sp.Integer(1))
    syms = list(cmf.matrices.keys())
    zero = Position({s: sp.Integer(0) for s in syms})
    hps = [Hyperplane(syms[0], syms), Hyperplane(syms[1], syms)]
    interior = Position({syms[0]: sp.Integer(1), syms[1]: sp.Integer(1)})
    return Shard(cmf, e, hps, [1, 1], zero, interior)


@pytest.fixture
def shard():
    return _make_shard()


def _ctx(shard, sink_items, seen=None):
    """Build an ``eval_ctx`` collecting sink items into *sink_items*."""
    geom = FlatlandGeometry(shard)
    cmf_id, shard_id, enc = derive_cmf_and_shard_ids(shard)
    return dict(
        geom=geom, shard=shard, start=shard.get_interior_point(), constant=e,
        cmf_id=cmf_id, shard_id=shard_id, shard_encoding_str=enc,
        sink=sink_items.append, seen_trajectories={} if seen is None else seen,
        handler_cache={},
    )


def _lines(items):
    """Sink items → their DTO JSON lines (the exact rows that would be written)."""
    return [dto.to_json_line() for _m, _v, dto in items]


def _vec(*xs):
    return np.array(xs, dtype=np.int64)


# ---------------------------------------------------------------------------
# WalkPrefetcher
# ---------------------------------------------------------------------------

class TestWalkPrefetcher:
    def test_speculation_is_not_committed(self, shard):
        """Speculative walks run but produce no sink item and no ``seen`` row; empty groups submit nothing."""
        sink = []
        ctx = _ctx(shard, sink)
        pool = _InlinePool(shard, ctx["start"], processes=8)
        pf = WalkPrefetcher(pool, ctx)
        pf.speculate([])
        pf.speculate([[]])
        assert pf.stats["submitted"] == 0
        pf.speculate([[_vec(1, 2), _vec(2, 1)]])
        assert pf.stats["submitted"] == 2 and pool.calls == 2
        assert sink == [] and ctx["seen_trajectories"] == {}

    def test_capacity_accounting(self, shard):
        """Speculation fills only idle workers: groups start partially and in order, every task in flight counts
        (also the step's own walks, via ``idle_slots``), and the worker count is read live (slow start)."""
        ctx = _ctx(shard, [])
        pool = _InlinePool(shard, ctx["start"], processes=3, pending=True)
        pf = WalkPrefetcher(pool, ctx)
        first = [_vec(1, 2), _vec(2, 1), _vec(1, 3), _vec(3, 1)]
        assert pf.speculate([first, [_vec(2, 3), _vec(3, 2)]]) == 3
        assert pf.outstanding() == 3 and pf.free_slots() == 0
        assert pf.speculate([[_vec(1, 4), _vec(4, 1)]]) == 0   # no idle worker
        pool.release_all()
        assert pf.outstanding() == 0 and pf.free_slots() == 3
        # The unstarted rest of the first group comes first when slots free up.
        assert pf.speculate([first, [_vec(2, 3)]]) == 2
        assert pf.stats["submitted"] == 5

        busy = _InlinePool(shard, ctx["start"], processes=8)
        busy.idle_slots = lambda: 1            # 7 of 8 workers busy with the step
        assert WalkPrefetcher(busy, ctx).speculate([[_vec(1, 2), _vec(2, 1), _vec(1, 3)]]) == 1

        growing = _InlinePool(shard, ctx["start"], processes=2)
        pf = WalkPrefetcher(growing, ctx)
        growing._processes = 12
        assert pf.workers == 12

    def test_skips_known_and_duplicate_directions(self, shard):
        """Already-started, primitive-equal and already-scored directions are not walked again."""
        sink = []
        ctx = _ctx(shard, sink)
        pool = _InlinePool(shard, ctx["start"], processes=16)
        pf = WalkPrefetcher(pool, ctx)
        pf.speculate([[_vec(1, 2), _vec(2, 4)]])   # (2,4) is the same primitive ray
        assert pf.stats["submitted"] == 1
        pf.speculate([[_vec(1, 2)]])               # already started
        assert pf.stats["submitted"] == 1
        evaluate_batch([_vec(1, 3), _vec(3, 1)], eval_ctx=ctx, pool=pool)  # scored → seen
        pf.speculate([[_vec(1, 3), _vec(3, 1)]])
        assert pf.stats["submitted"] == 1

    def test_take_once_and_eviction(self, shard):
        """``take`` pops the entry; unclaimed finished entries age out after ``max_age`` steps."""
        ctx = _ctx(shard, [])
        pool = _InlinePool(shard, ctx["start"], processes=16)
        pf = WalkPrefetcher(pool, ctx, max_age=1)
        pf.speculate([[_vec(1, 2)]])
        tid = next(iter(pf._entries))
        assert pf.has(tid)
        payload = pf.take(tid)
        assert not pf.has(tid) and not isinstance(payload, pe.WalkError)
        pf.speculate([[_vec(2, 1)]])
        pf.speculate([])
        pf.speculate([])                            # refills within a step do not age entries
        assert len(pf._entries) == 1
        pf.next_step()
        pf.next_step()                              # step advanced past max_age
        assert pf._entries == {} and pf.stats["dropped"] == 1


class TestEvaluateBatchWithPrefetcher:
    def test_prefetched_commit_matches_direct(self):
        """Values, sink rows (order + content) and ``seen`` are identical whether the
        walks were prefetched or dispatched directly."""
        batch = [_vec(1, 2), _vec(2, 1), _vec(1, 1), _vec(2, 4)]

        sink_a = []
        shard_a = _make_shard()
        ctx_a = _ctx(shard_a, sink_a)
        pool_a = _InlinePool(shard_a, ctx_a["start"])
        direct = evaluate_batch(batch, eval_ctx=ctx_a, pool=pool_a)

        sink_b = []
        shard_b = _make_shard()
        ctx_b = _ctx(shard_b, sink_b)
        pool_b = _InlinePool(shard_b, ctx_b["start"])
        pf = WalkPrefetcher(pool_b, ctx_b)
        pf.speculate([batch[:2]])
        assert sink_b == []
        via_pf = evaluate_batch(batch, eval_ctx=ctx_b, pool=pool_b, prefetcher=pf)

        assert pf.stats["taken"] == 2
        assert via_pf == direct
        assert _lines(sink_b) == _lines(sink_a)
        assert ctx_b["seen_trajectories"] == ctx_a["seen_trajectories"]

    def test_speculate_only_when_batch_fully_cached(self, shard):
        """A batch with nothing to walk still forwards its speculation."""
        sink = []
        ctx = _ctx(shard, sink)
        pool = _InlinePool(shard, ctx["start"])
        evaluate_batch([_vec(1, 2), _vec(2, 1)], eval_ctx=ctx, pool=pool)
        pf = WalkPrefetcher(pool, ctx)
        evaluate_batch([_vec(1, 2), _vec(2, 1)], eval_ctx=ctx, pool=pool,
                       prefetcher=pf, speculate=[[_vec(1, 3)]])
        assert pf.stats["submitted"] == 1 and len(sink) == 2


# ---------------------------------------------------------------------------
# Policy + candidate generation
# ---------------------------------------------------------------------------

class _P:
    def __init__(self, n):
        self._processes = n


class TestLookaheadPolicy:
    @pytest.mark.parametrize("mode, workers, d, expected", [
        ("off", 100, 3, False),
        ("on", 1, 3, False),        # single worker = serial → nothing idle
        ("auto", 11, 11, False),    # needs more than d_flat workers
        ("AUTO", 12, 11, True),     # case-insensitive
    ])
    def test_modes(self, monkeypatch, mode, workers, d, expected):
        """``ANNEAL_LOOKAHEAD`` off / on / auto: auto turns on only with more workers than d_flat."""
        monkeypatch.setattr(config.search, "ANNEAL_LOOKAHEAD", mode)
        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
        assert lookahead_enabled(_P(workers), d) is expected

    def test_edges(self, monkeypatch):
        """auto ignores Tier-2 and uses the pool's requested (not slow-start) size; no pool disables; bad mode raises."""
        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", (("eigenvalues", "if_identified"),))
        monkeypatch.setattr(config.search, "ANNEAL_LOOKAHEAD", "auto")
        assert lookahead_enabled(_P(80), 3) is True
        pool = _P(2)
        pool._requested = 18
        assert lookahead_enabled(pool, 7) is True
        monkeypatch.setattr(config.search, "ANNEAL_LOOKAHEAD", "on")
        assert lookahead_enabled(None, 3) is False
        monkeypatch.setattr(config.search, "ANNEAL_LOOKAHEAD", "sometimes")
        with pytest.raises(ValueError):
            lookahead_enabled(_P(8), 3)


def test_next_step_groups_cover_accept_and_reject_branches(shard):
    """One group per in-cone neighbour (accept branch) plus the doubled position's neighbours (reject branch),
    all tabu-free; no doubling group when doubling is not allowed; nothing beyond the length cap."""
    geom = FlatlandGeometry(shard)
    cur = _vec(2, 3)
    nbs = [c for c in geom.perturbations(cur, reduce=False) if geom.is_inside(c)]
    groups = _next_step_groups(cur, nbs, [cur.tobytes()], geom, 1e9, "linf", doubling_allowed=True)
    assert len(groups) == len(nbs) + 1
    tabu = {cur.tobytes()} | {n.tobytes() for n in nbs}
    for g in groups:
        assert all(geom.is_inside(c) and c.tobytes() not in tabu for c in g)
    doubled = {c.tobytes() for c in geom.perturbations(cur * 2, reduce=False) if geom.is_inside(c)}
    assert {c.tobytes() for c in groups[-1]} == doubled - tabu
    assert len(_next_step_groups(cur, nbs, [], geom, 1e9, "linf", doubling_allowed=False)) == len(nbs)
    assert _next_step_groups(cur, nbs, [], geom, 0.5, "linf", doubling_allowed=True) == []


def test_ranked_next_groups_order():
    """Speculation order: neighbour order when nothing is known; the best known neighbour first; doubling second
    when the best known is worse than the current position, else last."""
    cands = [(0, ["g0"]), (1, ["g1"]), (2, ["g2"]), (-1, ["gd"])]
    partial = [(-1.0, True), None, (0.5, True)]
    assert _ranked_next_groups(cands, cur_delta=0.0)([None, None, None]) == [["g0"], ["g1"], ["g2"], ["gd"]]
    assert _ranked_next_groups(cands, cur_delta=0.0)(partial) == [["g2"], ["g1"], ["g0"], ["gd"]]
    assert _ranked_next_groups(cands, cur_delta=1.0)(partial) == [["g2"], ["gd"], ["g1"], ["g0"]]
    assert _ranked_next_groups(cands[:3], cur_delta=1.0)([(0.2, True), None, None]) == [["g0"], ["g1"], ["g2"]]


def test_speculation_is_reranked_as_walks_finish(shard):
    """``speculate`` as a callable is consulted after the step's walks are
    queued and again after each finishes, with the results known so far;
    the batch's values and committed rows equal the plain path."""
    batch = [_vec(1, 2), _vec(2, 1), _vec(1, 3)]
    ref_sink = []
    ref_ctx = _ctx(shard, ref_sink)
    ref = evaluate_batch(batch, eval_ctx=ref_ctx,
                         pool=_InlinePool(shard, ref_ctx["start"], processes=8))

    sink = []
    ctx = _ctx(shard, sink)
    pool = _InlinePool(shard, ctx["start"], processes=8, pending=True)
    pf = WalkPrefetcher(pool, ctx)
    seen_partials = []

    def speculate(partial):
        seen_partials.append(list(partial))
        return [[_vec(3, 1)], [_vec(2, 3)]]

    out = evaluate_batch(batch, eval_ctx=ctx, pool=pool, prefetcher=pf, speculate=speculate)
    assert out == ref
    assert _lines(sink) == _lines(ref_sink)                 # same rows, same order
    assert seen_partials[0] == [None, None, None]           # before any walk finished
    known = [sum(p is not None for p in part) for part in seen_partials]
    assert known == sorted(known) and known[-1] == 3       # filled in as walks finished
    assert pf.stats["submitted"] == 2                       # both speculative walks started
    assert ctx["seen_trajectories"].keys() == ref_ctx["seen_trajectories"].keys()


def test_evicted_walk_leaves_no_consolidation_row_file(tmp_path, monkeypatch):
    """Audit 2026-12-24 #5 (C1), ledger R102: a speculative walk writes its shard-consolidation row file in the worker
    (``build_trajectory_dtos``); when the prefetcher drops it unclaimed, its row is never written, so its row file is
    removed too.  The file of a walk that was claimed stays.  Real walks on the 2F1 log(2) shard."""
    from dreamer.search.searchers import shard_consolidation as sc
    _shallow_identification(monkeypatch)
    monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
    shard = _log2_shard(monkeypatch)
    monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
    monkeypatch.setattr(config.search, "CONSOLIDATE_SHARD_FORMS", True)
    ctx = _ctx(shard, [])
    ctx["constant"] = LOG2
    out = os.path.join(str(tmp_path), f"{ctx['shard_id']}.jsonl")
    sc.start_consolidation(out)
    pool = _InlinePool(shard, ctx["start"], processes=16)
    pf = WalkPrefetcher(pool, ctx, max_age=0)
    pf.speculate([[_vec(1, 1, 1), _vec(1, 1, 2)]])       # both identify log(2)
    files = sorted(os.listdir(sc.consolidation_dir(out)))
    assert len(files) == 2, "the speculative walks recorded no columns — test is vacuous"
    kept = next(iter(pf._entries))
    pf.take(kept)
    pf.next_step()
    pf.next_step()
    assert pf.stats["dropped"] == 1
    assert os.listdir(sc.consolidation_dir(out)) == [f"{sc._safe(kept)}__{sc._safe(LOG2.name)}.pkl"]


# ---------------------------------------------------------------------------
# End-to-end: identical SA with the look-ahead on and off
# ---------------------------------------------------------------------------

LOG2 = log(2)


def _log2_shard(monkeypatch):
    """A real 2F1(z=-1) shard for log(2) — the ``examples/main_example.py`` CMF.

    Extracted fresh (heuristic, seeded ⇒ deterministic) so every run gets its own
    Shard object and an empty (p, q) cache; the shard with interior point
    (1, 1, 3) identifies log(2) on all sampled trajectories (d_flat = 3).
    """
    from dreamer.extraction.extractor import ShardExtractor
    from dreamer.loading import BaseCMF
    from ramanujantools.cmf import pFq as _rt_pFq

    monkeypatch.setattr(config.search, "DEFAULT_USES_INV_T", False)
    monkeypatch.setattr(config.extraction, "STRATEGY", "heuristic")
    monkeypatch.setattr(config.extraction, "IGNORE_DUPLICATE_SEARCHABLES", True)
    monkeypatch.setattr(config.extraction, "LOAD_SHARD_CACHE", False)
    monkeypatch.setattr(sys_config, "EXPORT_CMFS", None)
    # BaseCMF: a native type-2 walk (a type-2 pFq formatter is converted to type 1, R1).
    shards = ShardExtractor([LOG2], BaseCMF(LOG2, "pFq_2_1_-1", _rt_pFq(2, 1, -1)).to_cmf()).extract()
    for sh in shards:
        if tuple(int(v) for v in sh.get_interior_point().values()) == (1, 1, 3):
            return sh
    raise AssertionError("expected log(2) shard with interior (1, 1, 3) not found")


def _shallow_identification(monkeypatch):
    """Identify at fit depth 200 instead of the production ladder: equivalence needs real, deterministic walks
    and identifications, not production precision (the δ values themselves are checked elsewhere)."""
    monkeypatch.setattr(config.identification, "DEPTH_LADDER", (200,))
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", 30)


def _run_sa(mode, monkeypatch, *, t0, iters=8, processes=8, schedule="legacy"):
    """Run one SA search (real walks, inline pool); return its observable outputs.  ``schedule='legacy'``: the
    pre-R87 schedule, *t0* and *iters* accepted moves; ``'target'``: the default schedule kept cool (rejections,
    resolution steps and kicks happen) with a walk budget of ``5 * iters``."""
    _shallow_identification(monkeypatch)
    if schedule == "legacy":
        for knob, value in LEGACY_ANNEAL_SETTINGS.items():
            monkeypatch.setattr(config.search, knob, value)
    else:
        for knob, value in (("ANNEAL_SCHEDULE", "target"), ("ANNEAL_WALK_BUDGET", 5 * iters),
                            ("ANNEAL_P0", 1e-3), ("ANNEAL_P_END", 1e-4), ("ANNEAL_SCALE_MODE", "next"),
                            ("ANNEAL_MAX_DOUBLINGS", 2), ("ANNEAL_KICKS", 2)):
            monkeypatch.setattr(config.search, knob, value)
    monkeypatch.setattr(config.search, "ANNEAL_LOOKAHEAD", mode)
    monkeypatch.setattr(config.search, "ANNEAL_MAX_ITERS", iters)
    monkeypatch.setattr(config.search, "ANNEAL_T0", t0)
    monkeypatch.setattr(config.search, "ANNEAL_TMIN", 1e-12)  # let low-T0 runs actually step
    monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
    monkeypatch.setattr(config.search, "ANNEAL_MAX_TOTAL_STEPS", 16)  # bound the reject regime
    shard = _log2_shard(monkeypatch)
    sink = []
    seen = {}
    geom = FlatlandGeometry(shard)
    start = shard.get_interior_point()
    cmf_id, shard_id, enc = derive_cmf_and_shard_ids(shard)
    pool = _InlinePool(shard, start, processes=processes)
    method = SimulatedAnnealingSearch(shard, LOG2, use_LIReC=True)
    # Count Metropolis draws (one per worse best-neighbour) so the test can assert
    # the reject / length-doubling branch really ran in the low-temperature regime.
    draws = [0]
    real_derive = an.derive_py_random

    def counting_derive(*parts):
        rng = real_derive(*parts)
        real_random = rng.random

        def random():
            draws[0] += 1
            return real_random()

        rng.random = random
        return rng

    monkeypatch.setattr(an, "derive_py_random", counting_derive)
    method.run(
        constant=LOG2, cmf_id=cmf_id, shard_id=shard_id, shard_encoding_str=enc,
        sink=sink.append, seen_trajectories=seen, handler_cache={},
        geom=geom, start=start, pool=pool,
    )
    return _lines(sink), seen, method._rng_py.getstate(), method.lookahead_stats, draws[0]


@pytest.mark.parametrize("schedule", ["legacy", "target"])
def test_annealing_identical_with_and_without_lookahead(monkeypatch, schedule):
    """SA on a real log(2) shard at low temperature (rejections, Metropolis draws, resolution steps; kicks with the
    'target' schedule) emits the same rows in the same order, the same ``seen`` cache and the same RNG state with
    the look-ahead on and off."""
    rows_off, seen_off, rng_off, stats_off, draws_off = _run_sa("off", monkeypatch, t0=1e-3, schedule=schedule)
    rows_on, seen_on, rng_on, stats_on, draws_on = _run_sa("on", monkeypatch, t0=1e-3, schedule=schedule)
    assert stats_off is None and stats_on is not None
    assert draws_off > 0, "low-T run made no Metropolis draw — reject branch untested"
    assert draws_on == draws_off
    assert rows_off, "SA emitted no rows — test is vacuous"
    assert rows_on == rows_off            # same rows, same order
    assert seen_on == seen_off
    assert rng_on == rng_off              # same number of Metropolis draws
    assert stats_on["taken"] > 0, "look-ahead never served a walk — test is vacuous"


def test_annealing_mod_real_pool_lookahead_matches(tmp_path, monkeypatch):
    """Through ``SimulatedAnnealingMod`` on a real 2-process eval pool, the JSONL
    written with the look-ahead on is byte-identical to the one written with it off."""
    from dreamer.search.searchers.annealing_mod import SimulatedAnnealingMod

    monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
    _shallow_identification(monkeypatch)
    for knob, value in LEGACY_ANNEAL_SETTINGS.items():   # a short run: 4 accepted moves
        monkeypatch.setattr(config.search, knob, value)
    monkeypatch.setattr(config.search, "ANNEAL_MAX_ITERS", 4)
    monkeypatch.setattr(config.search, "ANNEAL_NUM_EVAL_WORKERS", 2)
    monkeypatch.setattr(sys_config, "TOTAL_CORES", 2)
    monkeypatch.setattr(config.analysis, "STORE_TRAJECTORIES_SEPARATELY", False)
    texts = {}
    # Both micro-climb schedules write the micro-climb's rows in deterministic chunks (R91): byte-identical files.
    for mode, lookahead, schedule in (("off", "off", "async"), ("on", "on", "async"), ("rounds", "on", "rounds")):
        out = tmp_path / mode
        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(out))
        monkeypatch.setattr(config.search, "ANNEAL_LOOKAHEAD", lookahead)
        monkeypatch.setattr(config.search, "MICRO_CLIMB_SCHEDULE", schedule)
        shard = _log2_shard(monkeypatch)
        SimulatedAnnealingMod({LOG2: [shard]}, use_LIReC=True).execute()
        _, shard_id, _ = derive_cmf_and_shard_ids(shard)
        texts[mode] = (out / f"{shard_id}.jsonl").read_text()
    assert texts["off"].strip(), "no rows written — test is vacuous"
    assert texts["on"] == texts["off"]
    assert texts["rounds"] == texts["off"]


def test_claimed_entry_survives_eviction_during_same_batch(shard):
    """Regression: an old prefetched walk requested by a batch must not be evicted
    by the speculation that the same batch submits (claim-before-speculate)."""
    ctx = _ctx(shard, [])
    pool = _InlinePool(shard, ctx["start"], processes=16)
    pf = WalkPrefetcher(pool, ctx, max_age=0)
    pf.speculate([[_vec(1, 2)]])           # gen 1; the batch's speculate → gen 2 evicts gen < 2
    out = evaluate_batch([_vec(1, 2), _vec(2, 1)], eval_ctx=ctx, pool=pool,
                         prefetcher=pf, speculate=[[_vec(1, 3)]])
    assert len(out) == 2 and pf.stats["taken"] == 1


# ---------------------------------------------------------------------------
# Audit 2026-12-24 finding #13 (A1), ledger R102: dropped speculation is discarded from the pool
# ---------------------------------------------------------------------------

def test_evicted_and_leftover_walks_are_discarded_from_the_pool(shard):
    """An evicted walk's handle is discarded (the pool drops its reference and result); a claimed one is not; at the
    end of a method run every walk still held is discarded too."""
    ctx = _ctx(shard, [])
    pool = _InlinePool(shard, ctx["start"], processes=16)
    pf = WalkPrefetcher(pool, ctx, max_age=0)
    pf.speculate([[_vec(1, 2), _vec(2, 1)]])
    kept = next(iter(pf._entries))
    pf.take(kept)
    pf.next_step()
    pf.next_step()
    assert pf.stats["dropped"] == 1
    assert [(h.got, h.discarded) for h in pool.async_results] == [(True, False), (False, True)]
    pf.speculate([[_vec(1, 3)]])
    pf.discard_all()
    assert pf._entries == {} and pool.async_results[-1].discarded


def test_annealing_run_leaves_no_unclaimed_walk_in_the_pool(monkeypatch):
    """SA on the real log(2) shard with the look-ahead on: when the run ends, every speculative walk was either
    claimed (``get``) or discarded — none stays held by the pool for the rest of the shard."""
    made = []
    real = an.WalkPrefetcher

    def recording(*a, **k):
        pf = real(*a, **k)
        made.append(pf)
        return pf
    monkeypatch.setattr(an, "WalkPrefetcher", recording)
    _rows, _seen, _rng, stats, _draws = _run_sa("on", monkeypatch, t0=1e-3)
    assert len(made) == 2 and stats["submitted"] > stats["taken"], "no unclaimed speculation — test is vacuous"
    handles = made[0].pool.async_results
    assert all(pf._entries == {} for pf in made)            # the seeding and the step prefetcher
    assert all(h.got or h.discarded for h in handles)


def test_failed_annealing_run_releases_its_speculation(tmp_path, monkeypatch):
    """A constant's SA run that raises mid-search (here: the 4th batch evaluation) still discards the speculation it
    holds: the shard's eval pool is shared by every constant, the micro-climb and the consolidation pass, so the
    release belongs in a ``finally``, not only at the normal end of the run."""
    from dreamer.search.searchers import annealing_mod as am
    _shallow_identification(monkeypatch)
    monkeypatch.setattr(config.search, "ANNEAL_LOOKAHEAD", "on")
    monkeypatch.setattr(config.search, "ANNEAL_MAX_ITERS", 8)
    monkeypatch.setattr(config.search, "ANNEAL_T0", 1e-3)
    monkeypatch.setattr(config.search, "ANNEAL_TMIN", 1e-12)
    monkeypatch.setattr(config.search, "ANNEAL_MAX_TOTAL_STEPS", 16)
    monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
    monkeypatch.setattr(config.analysis, "STORE_TRAJECTORIES_SEPARATELY", False)
    monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
    shard = _log2_shard(monkeypatch)
    pools = []

    def inline_pool(sh, start, workers):
        pools.append(_InlinePool(sh, start, processes=8))
        return pools[-1], None
    monkeypatch.setattr(am, "make_shared_eval_pool", inline_pool)
    made = []
    real_pf = an.WalkPrefetcher

    def recording(*a, **k):
        made.append(real_pf(*a, **k))
        return made[-1]
    monkeypatch.setattr(an, "WalkPrefetcher", recording)
    real_eval = an.evaluate_batch
    calls = [0]

    def failing(*a, **k):
        calls[0] += 1
        if calls[0] == 4:
            raise RuntimeError("walk evaluation failed")
        return real_eval(*a, **k)
    monkeypatch.setattr(an, "evaluate_batch", failing)
    with pytest.raises(RuntimeError, match="walk evaluation failed"):
        am.run_annealing_shard(shard, [LOG2], use_LIReC=True)
    assert len(made) == 2 and sum(pf.stats["submitted"] - pf.stats["taken"] for pf in made) > 0, "vacuous"
    assert all(pf._entries == {} for pf in made)
    assert all(h.got or h.discarded for h in pools[0].async_results)
