"""R55: the eigen rungs skip LLL weights this search already ran.

The rungs (one LLL call per exact eigen level) often fall on a weight the derived schedule already ran: the same
weight on the same column gives the same lattice and the same accepted candidates, so the repeat only costs time.
Measured on 245 pFq rays (160 with several eigen levels): −13 % LLL calls, identical reason, δ and form on every ray.
"""
from dreamer.utils.identification import pipeline as pl


def _search():
    """A _Search without a column: its generator returns nothing, so only the calls are counted."""
    s = object.__new__(pl._Search)
    s.seen, s.lattices = {}, 0
    s.weights_run = set()
    s._generate = lambda weight: []
    return s


def test_rungs_skip_weights_already_run_and_every_call_is_recorded():
    """A rung on a weight already run is skipped (only with ``skip_run``); every LLL weight is recorded."""
    s = _search()
    s.lll(100)
    s.ladder([100, 200, 300], skip_run=True)
    assert s.lattices == 3                       # 100 (before), 200, 300 — not 100 twice
    assert s.weights_run == {100, 200, 300}
    s = _search()
    s.lll(100)
    s.ladder([100, 200])
    assert s.lattices == 3                       # without skip_run every weight runs
