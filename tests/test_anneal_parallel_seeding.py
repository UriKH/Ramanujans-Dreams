"""R106 (C): simulated annealing walks its seed candidates on the idle eval workers.

Only *when* a candidate is walked changes.  Candidates are still committed one at a time in queue order and the first
one that identifies wins, so the seed, the rows and the walk-budget count are those of the serial search.
"""

import numpy as np
import pytest

from dreamer import e
from dreamer.configs import config
from dreamer.search.methods.annealing import annealing_scan as an
from dreamer.search.methods.annealing.annealing_scan import SimulatedAnnealingSearch
from test_anneal_lookahead import _InlinePool, _ctx, _lines, _make_shard

#: Flatland seed candidates of the 1F1 shard (all inside the cone, distinct rays), in queue order.
QUEUE = [(1, 1), (2, 1), (1, 2), (3, 1), (1, 3), (3, 2), (2, 3), (4, 1)]


@pytest.fixture
def shard():
    return _make_shard()


def _method(shard, ctx, pool):
    """An SA search with QUEUE as its seed candidates, set up as :meth:`run` sets it up."""
    method = SimulatedAnnealingSearch(shard, e, use_LIReC=False)
    method._queried, method._used_rays, method._reservoir_queued = set(), set(), True
    method._seed_queue = [np.array(z, dtype=np.int64) for z in QUEUE]
    method._start_seeding(pool, ctx)
    return method


def _select(method, ctx):
    return tuple(int(x) for x in method._select_seed(ctx["geom"], ctx, "sid", e, 1_000.0, "linf"))


def _reject_first(monkeypatch, shard, n):
    """Report the first *n* candidates of QUEUE as not identified, on both evaluation paths."""
    ctx = _ctx(shard, [])
    rejected = {SimulatedAnnealingSearch._ray_id(np.array(z, dtype=np.int64), ctx) for z in QUEUE[:n]}
    serial, batch = an.evaluate_in_flatland, an.evaluate_batch

    def fake_serial(z, **kw):
        score, _ = serial(z, **kw)
        return score, SimulatedAnnealingSearch._ray_id(z, kw) not in rejected

    def fake_batch(z_list, **kw):
        out = batch(z_list, **kw)
        return [(s, SimulatedAnnealingSearch._ray_id(z, kw["eval_ctx"]) not in rejected)
                for z, (s, _) in zip(z_list, out)]

    monkeypatch.setattr(an, "evaluate_in_flatland", fake_serial)
    monkeypatch.setattr(an, "evaluate_batch", fake_batch)


def test_same_seed_rows_and_count_as_serial(shard, monkeypatch):
    _reject_first(monkeypatch, shard, 3)
    out = []
    for processes in (None, 4):
        sink, seen = [], {}
        ctx = _ctx(shard, sink, seen)
        pool = None if processes is None else _InlinePool(shard, ctx["start"], processes=processes)
        method = _method(shard, ctx, pool)
        seed = _select(method, ctx)
        out.append((seed, _lines(sink), set(seen), method._queried, [tuple(z) for z in method._seed_queue]))
    assert out[0] == out[1]
    assert out[1][0] == QUEUE[3]


def test_candidates_are_walked_ahead_on_the_pool(shard, monkeypatch):
    """4 workers: the first candidate identifies, 3 more were walked beside it and stay uncommitted."""
    _reject_first(monkeypatch, shard, 0)      # every candidate identifies
    sink = []
    ctx = _ctx(shard, sink)
    pool = _InlinePool(shard, ctx["start"], processes=4)
    method = _method(shard, ctx, pool)
    assert _select(method, ctx) == QUEUE[0]
    assert pool.calls == 4
    assert len(sink) == 1 and len(method._queried) == 1


def test_a_reseed_reuses_the_walks_started_ahead(shard, monkeypatch):
    _reject_first(monkeypatch, shard, 0)      # every candidate identifies
    sink = []
    ctx = _ctx(shard, sink)
    pool = _InlinePool(shard, ctx["start"], processes=4)
    method = _method(shard, ctx, pool)
    _select(method, ctx)
    assert _select(method, ctx) == QUEUE[1]
    assert pool.calls == 5          # candidate 2 came from the first call's walks; only candidate 5 is new
    assert len(sink) == 2


def test_lookahead_off_walks_one_at_a_time(shard, monkeypatch):
    _reject_first(monkeypatch, shard, 0)      # every candidate identifies
    monkeypatch.setattr(config.search, "ANNEAL_LOOKAHEAD", "off")
    ctx = _ctx(shard, [])
    pool = _InlinePool(shard, ctx["start"], processes=4)
    method = _method(shard, ctx, pool)
    assert _select(method, ctx) == QUEUE[0]
    assert pool.calls == 0


def test_discard_lookahead_frees_the_seed_walks(shard, monkeypatch):
    _reject_first(monkeypatch, shard, 0)      # every candidate identifies
    ctx = _ctx(shard, [])
    pool = _InlinePool(shard, ctx["start"], processes=4)
    method = _method(shard, ctx, pool)
    _select(method, ctx)
    held = method._seed_prefetcher
    method.discard_lookahead()
    assert not held._entries
