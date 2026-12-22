"""Tests for ``Logger.watchdog`` — the background hang-detection context manager.

The watchdog spawns a monitoring-only daemon thread that emits a WARNING while a
wrapped procedure is *still running* past a threshold, so a true stall is located
even though the call never returns.  These tests use very short thresholds so the
suite stays fast.
"""

import threading
import time

from dreamer.configs.logging import logging_config
from dreamer.utils.logger import Logger


def _capture(monkeypatch):
    """Patch ``Logger.log`` to record ``(msg, level)`` for every emitted line.

    ``list.append`` is atomic in CPython, so it is safe to collect from the
    watchdog's monitor thread without an explicit lock.
    """
    records = []

    def _log(self, msg_prefix='', in_function=False, add_stack_trace=False):
        records.append((self.msg, self.level))

    monkeypatch.setattr(Logger, 'log', _log)
    return records


def _warnings(records):
    return [msg for msg, level in records if level == Logger.Levels.warning]


def _wait_for(predicate, timeout=3.0):
    """Busy-wait (releasing the GIL) until *predicate* is true or *timeout* elapses.

    Used instead of a fixed sleep so the firing tests are not sensitive to how
    quickly the monitor daemon thread gets scheduled (cold-import GIL contention
    can otherwise delay its first tick past a short fixed sleep).
    """
    deadline = time.time() + timeout
    while not predicate() and time.time() < deadline:
        time.sleep(0.01)
    return predicate()


def test_watchdog_fires_with_lazy_detail_and_repeats(monkeypatch):
    """An overrunning block warns (label + lazily built detail) and re-warns with repeat=True; its thread stops."""
    monkeypatch.setattr(logging_config, 'WATCHDOG_ENABLED', True)
    records = _capture(monkeypatch)
    calls = []

    def detail():
        calls.append(1)
        return 'traj_id=abc start=(1,) direction=(2,)'

    before = {t.name for t in threading.enumerate()}
    with Logger.watchdog('slow op', 0.05, detail=detail, repeat=True):
        _wait_for(lambda: len(_warnings(records)) >= 2)

    warns = _warnings(records)
    assert len(warns) >= 2 and calls
    assert any('slow op' in w and 'traj_id=abc' in w and 'still running after' in w for w in warns)
    assert _wait_for(lambda: not any(t.name.startswith('watchdog:slow op')
                                     for t in set(threading.enumerate()) if t.name not in before), 1.0)


def test_watchdog_repeat_false_fires_once(monkeypatch):
    """With repeat=False the watchdog warns exactly once however long the block runs."""
    monkeypatch.setattr(logging_config, 'WATCHDOG_ENABLED', True)
    records = _capture(monkeypatch)

    with Logger.watchdog('stuck', 0.05, detail='x', repeat=False):
        _wait_for(lambda: len(_warnings(records)) >= 1)
        time.sleep(0.3)               # several more intervals

    assert len(_warnings(records)) == 1


def test_watchdog_silent_when_fast_disabled_or_nonpositive(monkeypatch):
    """No warning (and no detail built) for a fast block, WATCHDOG_ENABLED=False, or a threshold <= 0."""
    monkeypatch.setattr(logging_config, 'WATCHDOG_ENABLED', True)
    records = _capture(monkeypatch)
    calls = []

    def detail():
        calls.append(1)
        return 'expensive'

    with Logger.watchdog('fast op', 5.0, detail=detail):
        pass
    for threshold in (0, -1):
        with Logger.watchdog('slow op', threshold, detail='x'):
            time.sleep(0.1)
    monkeypatch.setattr(logging_config, 'WATCHDOG_ENABLED', False)
    with Logger.watchdog('slow op', 0.05, detail='x'):
        time.sleep(0.15)

    assert _warnings(records) == [] and calls == []
