"""R58 (a): a trajectory whose symbolic matrix is not built within a limit is skipped, with an event.

A single hard trajectory (Meijer-G G^{4,2}_{4,4}, L1 = 64: > 30 min in ramanujantools' symbolic
``_trajectory_matrix_inner``) kept a whole analysis stage waiting.  The limit lives in
:func:`dreamer.utils.time_limit.time_limit` (SIGALRM, in the worker's main thread) and is applied by
``TrajectoryAttributesHandler.from_cmf`` — the one place analysis, search and post-process build matrices.
Expiry raises :class:`TrajectoryMatrixTimeout` (an ordinary ``Exception``, so every caller's existing
"this trajectory failed" handling skips it) after a WARNING ``trajectory_matrix_timeout`` event.
"""

import signal
import threading
import time

import pytest
import sympy as sp
from ramanujantools import Position

from dreamer.configs.system import sys_config
from dreamer.utils.logger import Logger
from dreamer.utils.storage.trajectory_attributes import (
    TrajectoryAttributesHandler,
    TrajectoryMatrixTimeout,
)
from dreamer.utils.time_limit import TimeLimitExceeded, time_limit

pytestmark = pytest.mark.timeout(60)


def _busy(seconds):
    """Pure-Python work for about *seconds* (what sympy's symbolic build is made of)."""
    end = time.monotonic() + seconds
    x = 0
    while time.monotonic() < end:
        x += 1
    return x


# ---------------------------------------------------------------------------------------------- time_limit

class TestTimeLimit:
    def test_interrupts_python_work(self):
        t0 = time.monotonic()
        with pytest.raises(TimeLimitExceeded):
            with time_limit(0.3):
                _busy(30)
        assert time.monotonic() - t0 < 5

    def test_is_not_swallowed_by_except_exception(self):
        """sympy has broad ``except Exception`` blocks; the limit must pass through them."""
        t0 = time.monotonic()
        with pytest.raises(TimeLimitExceeded):
            with time_limit(0.3):
                while True:
                    try:
                        _busy(30)
                    except Exception:  # noqa: BLE001 — what library code does
                        pass
        assert time.monotonic() - t0 < 5

    def test_fast_body_is_untouched_and_timer_disarmed(self):
        before = signal.getitimer(signal.ITIMER_REAL)[0]       # the test-runner's own timeout timer
        handler = signal.getsignal(signal.SIGALRM)
        with time_limit(30):
            pass
        after = signal.getitimer(signal.ITIMER_REAL)[0]
        assert signal.getsignal(signal.SIGALRM) is handler
        assert 0 < after <= before and before - after < 5       # outer timer restored, not cancelled

    def test_none_or_nonpositive_means_no_limit(self):
        for limit in (None, 0, -1):
            with time_limit(limit):
                _busy(0.05)

    def test_an_earlier_outer_timer_still_fires(self):
        """Nested in someone else's timer (the test runner's): the outer one is not lost."""

        class _Outer(Exception):
            pass

        def _raise(*_):
            raise _Outer()

        old_handler = signal.signal(signal.SIGALRM, _raise)
        old_timer = signal.setitimer(signal.ITIMER_REAL, 0.3)
        try:
            with pytest.raises(_Outer):
                with time_limit(30):
                    _busy(30)
        finally:
            signal.setitimer(signal.ITIMER_REAL, *old_timer)
            signal.signal(signal.SIGALRM, old_handler)

    def test_worker_thread_runs_without_limit_and_warns_once(self, monkeypatch):
        import dreamer.utils.time_limit as tl

        events = []
        monkeypatch.setattr(Logger, "event", classmethod(
            lambda cls, kind, msg, level=None, **f: events.append((kind, level))))
        monkeypatch.setattr(tl, "_warned_unavailable", False)
        done = []

        def run():
            for _ in range(2):
                with time_limit(0.05):
                    _busy(0.2)                                    # exceeds the limit, no exception off the main thread
            done.append(True)

        t = threading.Thread(target=run)
        t.start()
        t.join(30)
        assert done == [True]
        assert [k for k, _ in events] == ["time_limit_unavailable"]


# ---------------------------------------------------------------------------------------------- from_cmf

class _FakeShard:
    cmf_name = "fake-cmf"
    shard_id = "fake-shard"


class _SlowCMF:
    """Stands in for an RT CMF whose symbolic matrix build is far too slow."""

    def __init__(self, seconds):
        self.seconds = seconds

    def dim(self):
        return 2

    def trajectory_matrix(self, trajectory, start):
        _busy(self.seconds)
        raise RuntimeError("the build was supposed to be interrupted")


@pytest.fixture
def events(monkeypatch):
    out = []
    monkeypatch.setattr(Logger, "event", classmethod(
        lambda cls, kind, msg, level=None, **f: out.append({"kind": kind, "msg": msg, "level": level, **f})))
    return out


class TestFromCmfLimit:
    def test_default_limit_is_ten_minutes(self):
        assert sys_config.TRAJECTORY_MATRIX_TIMEOUT_SECONDS == 600.0

    def test_timeout_raises_an_ordinary_exception_and_emits_a_warning_event(self, monkeypatch, events):
        monkeypatch.setattr(sys_config, "TRAJECTORY_MATRIX_TIMEOUT_SECONDS", 0.3)
        traj = Position({sp.Symbol("a"): 9, sp.Symbol("b"): -1})
        start = Position({sp.Symbol("a"): -1, sp.Symbol("b"): 2})
        t0 = time.monotonic()
        with pytest.raises(TrajectoryMatrixTimeout) as info:
            TrajectoryAttributesHandler.from_cmf(_SlowCMF(30), traj, start, searchable=_FakeShard())
        assert time.monotonic() - t0 < 5
        assert isinstance(info.value, Exception)                          # ordinary: every caller's failure handling skips it
        timeouts = [e for e in events if e["kind"] == "trajectory_matrix_timeout"]
        assert len(timeouts) == 1
        e = timeouts[0]
        assert e["level"] == Logger.Levels.warning
        assert e["limit_s"] == 0.3 and e["shard"] == "fake-shard"
        assert "9" in str(e["direction"]) and "-1" in str(e["start"])

    def test_no_limit_when_disabled(self, monkeypatch, events):
        monkeypatch.setattr(sys_config, "TRAJECTORY_MATRIX_TIMEOUT_SECONDS", None)
        with pytest.raises(RuntimeError, match="supposed to be interrupted"):
            TrajectoryAttributesHandler.from_cmf(_SlowCMF(0.3), Position({}), Position({}))
        assert not [e for e in events if e["kind"] == "trajectory_matrix_timeout"]

    def test_a_build_within_the_limit_is_not_touched(self, monkeypatch, events):
        monkeypatch.setattr(sys_config, "TRAJECTORY_MATRIX_TIMEOUT_SECONDS", 30)
        with pytest.raises(RuntimeError, match="supposed to be interrupted"):
            TrajectoryAttributesHandler.from_cmf(_SlowCMF(0.1), Position({}), Position({}))
        assert not [e for e in events if e["kind"] == "trajectory_matrix_timeout"]
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 0                 # the runner's own timer is back


class TestTimeoutIsSkippedByTheStages:
    def test_tier1_task_returns_a_task_error_and_the_next_task_runs(self, monkeypatch):
        """``run_tier1_task`` turns the timeout into a TaskError; the stream carries on."""
        from dreamer.utils.stage_pool import StagePool, TaskError, Tier1Task, run_tier1_task

        class _Shard:
            cmf = None
            cmf_name = "c"

        class _Handler:
            @staticmethod
            def from_cmf(cmf, traj, start, **k):
                if traj == "slow":
                    raise TrajectoryMatrixTimeout("matrix build exceeded 600 s")
                return object()

        def task(key, traj):
            return Tier1Task(key, 0, traj, "s", ("const",), "cid", "sid", "enc", ())

        shard = _Shard()
        with StagePool([shard], workers=1) as pool:
            out = [run_tier1_task(t, handler_cls=_Handler, build_dtos=lambda *a, **k: [])
                   for t in (task("k1", "slow"), task("k2", "fast"))]
        assert isinstance(out[0], TaskError) and out[0].key == "k1" and "exceeded" in out[0].message
        assert not isinstance(out[1], TaskError)
