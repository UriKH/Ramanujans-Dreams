"""
Tests for the two large-machine efficiency features:

1. **Shared ``(p, q)`` cache** — :class:`FrequencyList` with an optional
   cross-process ``shared_log`` (local cache + shared append log).  A value
   appended in one list becomes visible to another sharing the same log after a
   :meth:`~FrequencyList.find` sync, without local duplication, and the
   ``shared_log=None`` path is unchanged.  (The real ``Manager`` round trip is in
   ``tests/test_memory_bounds.py``.)

2. **Single global core budget** —
   :func:`dreamer.utils.multi_processing.search_worker_budget` is the whole machine (it used to reserve
   Tier-2 cores when Tier-2 was active), and
   :func:`dreamer.search.methods.flatland.parallel_eval.resolve_eval_workers`
   treats the per-method knobs as optional caps against that budget.
"""

from dreamer.configs import config
from dreamer.utils.storage.frequency_list import FrequencyList
from dreamer.utils import multi_processing as mpc
from dreamer.search.methods.flatland.parallel_eval import resolve_eval_workers


# ---------------------------------------------------------------------------
# Shared FrequencyList
# ---------------------------------------------------------------------------

class TestSharedFrequencyList:
    def test_value_propagates_across_lists(self):
        """A value appended in list A is found by list B sharing the log; a miss still folds in every entry."""
        log = []  # plain list satisfies the proxy contract (append + iteration)
        a = FrequencyList(max_size=10, shared_log=log)
        b = FrequencyList(max_size=10, shared_log=log)

        a.append(((1, 2), (3,)))
        assert all(item[0] != ((1, 2), (3,)) for item in b.items)   # not local yet ...
        assert b.find(lambda v: v == ((1, 2), (3,))) == ((1, 2), (3,))   # ... find() syncs first
        assert any(item[0] == ((1, 2), (3,)) for item in b.items)
        a.append((2,))
        assert b.find(lambda v: v == (99,)) is None
        assert b._synced_len == 2 and {item[0] for item in b.items} == {((1, 2), (3,)), (2,)}

    def test_no_local_duplication_or_double_publish(self):
        """Re-appending a synced value neither duplicates locally nor in the log."""
        log = []
        a = FrequencyList(max_size=10, shared_log=log)
        b = FrequencyList(max_size=10, shared_log=log)

        a.append(("p", "q"))
        b.find(lambda v: v == ("p", "q"))  # syncs ("p","q") into b
        b.append(("p", "q"))
        assert sum(item[0] == ("p", "q") for item in b.items) == 1
        assert log.count(("p", "q")) == 1

    def test_shared_log_none_is_unchanged_behaviour(self):
        """Without a shared log the cache dedups and evicts the coldest item as before."""
        fl = FrequencyList(max_size=2)
        fl.append((1,))
        fl.append((1,))  # dedup
        assert len(fl.items) == 1
        fl.append((2,))
        fl.append((3,))  # evicts least-frequent (the last/coldest item)
        assert len(fl.items) == 2
        assert fl._synced_len == 0  # never touched


# ---------------------------------------------------------------------------
# Core budget
# ---------------------------------------------------------------------------

def test_search_budget_reserves_nothing_for_tier2(monkeypatch):
    """Tier-2 runs inside the walk tasks (no separate queue since 2026-10-10): the search gets all cores."""
    monkeypatch.setattr(mpc.sys_config, "TOTAL_CORES", 10)
    for tier2 in ((), ("eigenvalues",)):
        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", tier2)
        assert mpc.search_worker_budget() == 10


def test_resolve_eval_workers_caps_at_budget(monkeypatch):
    """Per-method eval worker knobs are optional caps: 0/None = full budget, larger values capped."""
    monkeypatch.setattr("dreamer.search.methods.flatland.parallel_eval.search_worker_budget", lambda: 6)
    assert resolve_eval_workers(0) == 6
    assert resolve_eval_workers(None) == 6
    assert resolve_eval_workers(2) == 2
    assert resolve_eval_workers(100) == 6
