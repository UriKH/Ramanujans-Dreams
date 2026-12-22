"""A wall-clock limit for a block of pure-Python work, inside the process that runs it (R58).

A pool worker cannot be killed from outside without losing the pool, so a computation that must not run
longer than N seconds limits itself: a ``SIGALRM`` timer raises :class:`TimeLimitExceeded` in the running
code.  Python delivers the signal between bytecodes, so any pure-Python work is interrupted — including
sympy's symbolic matrix products, the case this exists for.  A single long call into C (one huge integer
multiplication, one FLINT call) is only interrupted when it returns; that bounds the overshoot by that call.

:class:`TimeLimitExceeded` derives from :class:`BaseException` on purpose: library code (sympy, ramanujantools)
has broad ``except Exception`` blocks that would swallow an ordinary exception and keep computing.  The caller
catches it at the limit's own ``with`` block and converts it to an ordinary exception.

Only the main thread of a process can receive the signal.  Pool workers run tasks in their main thread; anywhere
else (a helper thread, a platform without ``SIGALRM``) :func:`time_limit` runs the block **without** a limit and
emits one ``time_limit_unavailable`` warning event per process.

A limit nests with other users of the timer (the test runner's per-test timeout, an outer :func:`time_limit`):
the previous handler and the time left on the previous timer are restored on exit, and when the outer timer
would fire first, the outer handler runs.
"""
import signal
import threading
import time
from contextlib import contextmanager
from typing import Iterator, Optional


class TimeLimitExceeded(BaseException):
    """Raised inside a :func:`time_limit` block when its limit passes (not an ``Exception``, see the module doc)."""

    def __init__(self, seconds: float):
        """
        :param seconds: The limit that passed (kept as ``self.seconds``).
        """
        super().__init__(f"time limit of {seconds:g} s exceeded")
        self.seconds = seconds


_warned_unavailable = False


def _warn_unavailable(seconds: float) -> None:
    """
    One warning event per process: the limit cannot be enforced here.
    :param seconds: The limit that is not enforced.
    """
    global _warned_unavailable
    if _warned_unavailable:
        return
    _warned_unavailable = True
    from dreamer.utils.logger import Logger
    Logger.event(
        "time_limit_unavailable",
        f"A {seconds:g} s time limit cannot be enforced here (needs SIGALRM in the main thread of the process): "
        f"running without a limit.",
        Logger.Levels.warning, limit_s=seconds,
    )


@contextmanager
def time_limit(seconds: Optional[float]) -> Iterator[None]:
    """
    Raise :class:`TimeLimitExceeded` in the body when it runs longer than *seconds*.
    Without ``SIGALRM`` or outside the main thread the body runs unlimited (one warning event per process).
    :param seconds: The limit; ``None`` or ``<= 0`` means no limit.
    :raises TimeLimitExceeded: When the body is still running after *seconds*.
    """
    if seconds is None or seconds <= 0:
        yield
        return
    if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        _warn_unavailable(seconds)
        yield
        return

    started = time.monotonic()
    outer_left, outer_interval = signal.getitimer(signal.ITIMER_REAL)
    outer_deadline = started + outer_left if outer_left > 0 else None
    own_deadline = started + seconds
    outer_first = outer_deadline is not None and outer_deadline <= own_deadline
    active = [True]
    old_handler = signal.getsignal(signal.SIGALRM)

    def _on_alarm(signum, frame):
        """
        SIGALRM handler: raise our limit, or pass the signal to the outer handler when its timer was the earlier one.
        :param signum: The signal number.
        :param frame: The interrupted frame.
        """
        if not active[0]:
            return                                    # the body finished; a late tick is not an error
        if outer_first and callable(old_handler):
            return old_handler(signum, frame)         # someone else's earlier timer, not ours
        raise TimeLimitExceeded(seconds)

    signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, min(seconds, outer_left) if outer_first else seconds)
    try:
        yield
    finally:
        active[0] = False
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        if outer_deadline is not None:
            signal.setitimer(signal.ITIMER_REAL, max(outer_deadline - time.monotonic(), 1e-3), outer_interval)
