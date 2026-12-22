"""RD ↔ runmon: the monitor's simulated-annealing progress estimate uses RD's SA schedule.

``runmon.estimators`` re-implements the temperature schedule to turn an SA
search's state into a progress fraction; it must agree with the project's
``dreamer.search.methods.annealing.annealing_scan._get_temp``, or the monitor
reports a wrong ETA.  (runmon's own estimator tests belong in the RD-RunMon repo.)
"""

import pytest

from dreamer.search.methods.annealing.annealing_scan import _get_temp
from runmon import estimators as es


def test_schedule_matches_project_sa():
    """runmon's schedule equals RD's SA temperature for every schedule, and its inverse recovers k."""
    for schedule in es.SCHEDULES:
        for k in (0, 1, 37, 10_000):
            assert es.schedule_temperature(k, 1.7, schedule) == pytest.approx(_get_temp(1.7, k, schedule))
        for k in (1, 499):
            T = es.schedule_temperature(k, 1.0, schedule)
            assert es.schedule_inverse(T, 1.0, schedule) == pytest.approx(k, rel=1e-9)
    assert es.k_at_temperature(1e-4, 1.0, "linear") == 9999
    assert _get_temp(1.0, 9999, "linear") <= 1e-4 < _get_temp(1.0, 9998, "linear")
